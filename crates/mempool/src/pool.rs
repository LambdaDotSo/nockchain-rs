//! Fee-rate-ordered, pre-validated, O(1)-conflict mempool with sub-millisecond
//! candidate block assembly.
//!
//! Key guarantees:
//! - Every admitted transaction is decoded, sized (`size_bits`), Tip5-ID verified,
//!   min-fee verified, and Cheetah-Schnorr verified ONCE at admission.
//! - Candidate block building (`select_candidate_txs`) NEVER re-verifies signatures
//!   or re-jams transactions; it selects highest fee-rate (`fee / size_bits`) non-conflicting
//!   transactions that fit inside `max_txs_budget_bits` in **< 1 ms** even under a
//!   32 x 500-input multisig flood.
//! - Bounded count, bounded RAM bytes, TTL eviction, optional RBF with strict fee bump,
//!   and O(1) conflict invalidation on block commit.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::{Duration, Instant};

use nockr_consensus::validator::{
    check_v0_timelock_range, validate_spend0_lock, validate_spend_against_utxo,
    validate_v0_stateless, validate_v1_seed_output_sources, verify_v0_signatures_checked,
};
use nockr_primitives::constants::{
    BYTHOS_PHASE_HEIGHT, LOGOS_DUAL_PUZZLE_HEIGHT, MAX_HOON_COMPAT_SINGLE_TX_BITS,
    MAX_HOON_COMPAT_TX_ENCODED_POSITIONS, V1_PHASE_HEIGHT,
};
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    is_validated_tx_v1_wrapper, LockPrimitive, Note, NoteName, RawTx, SpendV1, TxError,
    ValidatedTxV1,
};
use nockr_storage::{MdbxReadSnapshot, NockrStore, StoredUtxo};
use parking_lot::RwLock;

use crate::cooldown::TxCooldownCache;
use crate::error::MempoolError;

/// Configuration for [`Mempool`].
#[derive(Clone, Debug)]
pub struct MempoolConfig {
    /// Maximum number of queued transactions.
    pub max_tx_count: usize,
    /// Maximum cumulative raw byte size of queued transactions.
    pub max_total_bytes: usize,
    /// Maximum bit size of any single admitted transaction (strictly `< MAX_BLOCK_SIZE_BITS`).
    pub max_single_tx_bits: u64,
    /// Transaction expiration window.
    pub tx_ttl: Duration,
    /// Minimum fee bump percentage required for Replace-By-Fee (0 disables RBF).
    pub rbf_min_bump_percent: u64,
    /// Per-txid resend/gossip cooldown window.
    pub resend_cooldown: Duration,
    /// Maximum entries in cooldown tracker.
    pub max_cooldown_entries: usize,
    /// Whether to require all input UTXOs to exist in `NockrStore` on admission.
    pub require_live_utxos: bool,
    /// Maximum total Cheetah Schnorr signature entries permitted in a single mempool transaction
    /// (policy cap preventing permissionless CPU amplification; default 4,096 cleanly supports
    /// 500-input 3-of-4 multisig sweeps at 1,500 signatures).
    pub max_sigs_per_tx: usize,
}

impl Default for MempoolConfig {
    fn default() -> Self {
        Self {
            max_tx_count: 4_096,
            max_total_bytes: 64 * 1024 * 1024,
            // Reserve full ZK proof ceiling (2,000,000 bits) + 64,000 bits for block header/tx-id overhead
            // (strictly below legacy Hoon `heard-tx`'s ~13,999,512-bit ceiling).
            max_single_tx_bits: MAX_HOON_COMPAT_SINGLE_TX_BITS,
            tx_ttl: Duration::from_secs(12 * 3600),
            rbf_min_bump_percent: 25,
            resend_cooldown: Duration::from_secs(30),
            max_cooldown_entries: 16_384,
            require_live_utxos: true,
            max_sigs_per_tx: 4_096,
        }
    }
}

/// Pre-validated, pre-sized mempool entry ready for instant candidate inclusion.
#[derive(Clone, Debug)]
pub struct MempoolEntry {
    pub tx_id: Digest,
    pub raw_jam_bytes: Vec<u8>,
    pub size_bits: u64,
    pub fee: u64,
    pub input_names: Vec<NoteName>,
    pub sigs_verified: usize,
    /// Tightest upper height bound across all `abs.max` / `rel.max` timelocks of this tx's
    /// inputs (if any), enabling O(N) zero-decode eviction when chain tip advances past it.
    pub max_valid_height: Option<u64>,
    pub admitted_at: Instant,
}

impl MempoolEntry {
    /// Fee rate in `nicks per 1,000 bits` (scaled integer for exact deterministic comparison).
    #[inline]
    pub fn fee_rate_per_kbit(&self) -> u128 {
        let sz = self.size_bits.max(1) as u128;
        ((self.fee as u128) * 1_000) / sz
    }
}

/// Deterministic ordering key for the fee-rate priority set (ordered ascending so
/// `.iter().rev()` yields highest fee-rate first, and `.first()` yields lowest for eviction!).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct PriorityKey {
    fee: u64,
    size_bits: u64,
    tx_id: Digest,
}

impl Ord for PriorityKey {
    fn cmp(&self, other: &Self) -> Ordering {
        // Exact rational comparison `self.fee / self.size_bits` vs `other.fee / other.size_bits`
        // via 128-bit cross-multiplication (zero float drift!).
        let lhs = (self.fee as u128) * (other.size_bits.max(1) as u128);
        let rhs = (other.fee as u128) * (self.size_bits.max(1) as u128);
        lhs.cmp(&rhs)
            .then_with(|| self.fee.cmp(&other.fee))
            .then_with(|| other.size_bits.cmp(&self.size_bits))
            .then_with(|| self.tx_id.to_key_bytes().cmp(&other.tx_id.to_key_bytes()))
    }
}

impl PartialOrd for PriorityKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Telemetry snapshot of mempool state.
#[derive(Copy, Clone, Debug, Default)]
pub struct MempoolStats {
    pub tx_count: usize,
    pub total_bytes: usize,
    pub total_bits: u64,
    pub total_fees: u64,
    pub tracked_inputs: usize,
}

/// Candidate selection output for miners (`< 1 ms`).
#[derive(Clone, Debug)]
pub struct CandidateSelection {
    pub txs: Vec<MempoolEntry>,
    pub total_bits: u64,
    pub total_fees: u64,
    pub skipped_oversize: usize,
}

struct PoolInner {
    entries: HashMap<Digest, MempoolEntry>,
    priority: BTreeSet<PriorityKey>,
    /// O(1) conflict index: spent `NoteName` -> owning `tx_id`.
    spent_by: HashMap<NoteName, Digest>,
    /// Tracks stored transactions that carry malleable non-canonical v1 payloads
    /// (eligible for zero-Schnorr monotonic shrinking if a strictly smaller valid
    /// same-`tx_id` variant arrives). Empty during normal operation.
    malleable_txs: HashSet<Digest>,
    total_bytes: usize,
    total_bits: u64,
    total_fees: u64,
    /// Monotonic counter bumped on every block commit, reorg, or clear to detect concurrent
    /// tip/state changes between unlocked signature verification and `self.inner.write()`.
    state_epoch: u64,
}

impl PoolInner {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            priority: BTreeSet::new(),
            spent_by: HashMap::new(),
            malleable_txs: HashSet::new(),
            total_bytes: 0,
            total_bits: 0,
            total_fees: 0,
            state_epoch: 0,
        }
    }

    fn insert(&mut self, entry: MempoolEntry) {
        let key = PriorityKey {
            fee: entry.fee,
            size_bits: entry.size_bits,
            tx_id: entry.tx_id,
        };
        for name in &entry.input_names {
            self.spent_by.insert(*name, entry.tx_id);
        }
        self.total_bytes += entry.raw_jam_bytes.len();
        self.total_bits = self.total_bits.saturating_add(entry.size_bits);
        self.total_fees = self.total_fees.saturating_add(entry.fee);
        self.priority.insert(key);
        self.entries.insert(entry.tx_id, entry);
    }

    fn insert_with_malleable(&mut self, entry: MempoolEntry, malleable: bool) {
        let tx_id = entry.tx_id;
        self.insert(entry);
        if malleable {
            self.malleable_txs.insert(tx_id);
        } else {
            self.malleable_txs.remove(&tx_id);
        }
    }

    fn remove(&mut self, tx_id: &Digest) -> Option<MempoolEntry> {
        let entry = self.entries.remove(tx_id)?;
        self.malleable_txs.remove(tx_id);
        let key = PriorityKey {
            fee: entry.fee,
            size_bits: entry.size_bits,
            tx_id: entry.tx_id,
        };
        self.priority.remove(&key);
        for name in &entry.input_names {
            if self.spent_by.get(name) == Some(tx_id) {
                self.spent_by.remove(name);
            }
        }
        self.total_bytes = self.total_bytes.saturating_sub(entry.raw_jam_bytes.len());
        self.total_bits = self.total_bits.saturating_sub(entry.size_bits);
        self.total_fees = self.total_fees.saturating_sub(entry.fee);
        Some(entry)
    }
}

/// Thread-safe, high-throughput, DoS-hardened Nockchain transaction mempool.
pub struct Mempool {
    config: MempoolConfig,
    inner: RwLock<PoolInner>,
    cooldown: TxCooldownCache,
}

impl Mempool {
    pub fn new(config: MempoolConfig) -> Self {
        let cooldown = TxCooldownCache::new(config.resend_cooldown, config.max_cooldown_entries);
        Self {
            config,
            inner: RwLock::new(PoolInner::new()),
            cooldown,
        }
    }

    pub fn config(&self) -> &MempoolConfig {
        &self.config
    }

    pub fn cooldown(&self) -> &TxCooldownCache {
        &self.cooldown
    }

    /// Admit a raw transaction jam at the store's live canonical tip height (`tip + 1`, falling
    /// back to `default_height` on an empty store), ensuring `candidate_height` and live UTXO
    /// validation originate from a consistent MVCC snapshot.
    pub fn admit_raw_tx_at_tip(
        &self,
        raw_jam_bytes: Vec<u8>,
        store: &NockrStore,
        default_height: u64,
    ) -> Result<MempoolEntry, MempoolError> {
        let candidate_height = store
            .tip()?
            .map_or(default_height, |(h, _)| h.saturating_add(1));
        self.admit_raw_tx_inner(raw_jam_bytes, candidate_height, Some(store), true)
    }

    /// Fully validate and admit a raw transaction jam (accepts either raw-tx or validated-tx wire form).
    ///
    /// Performs ALL expensive cryptographic validation (cue, canonical re-jam sizing, Tip5 ID,
    /// min-fee, and Rayon-parallel Cheetah Schnorr verification) OUTSIDE the pool write lock!
    pub fn admit_raw_tx(
        &self,
        raw_jam_bytes: Vec<u8>,
        candidate_height: u64,
        store: Option<&NockrStore>,
    ) -> Result<MempoolEntry, MempoolError> {
        self.admit_raw_tx_inner(raw_jam_bytes, candidate_height, store, false)
    }

    fn admit_raw_tx_inner(
        &self,
        raw_jam_bytes: Vec<u8>,
        candidate_height: u64,
        store: Option<&NockrStore>,
        track_live_tip_height: bool,
    ) -> Result<MempoolEntry, MempoolError> {
        // 1. Cheap byte-length guard before cueing.
        let max_bytes = ((self.config.max_single_tx_bits / 8) as usize).saturating_add(4096);
        if raw_jam_bytes.len() > max_bytes {
            return Err(MempoolError::TxTooLarge(
                Digest::ZERO,
                (raw_jam_bytes.len() as u64) * 8,
                self.config.max_single_tx_bits,
            ));
        }

        // 2. Decode with strict Hoon-compatible mempool wire DoS budgets BEFORE `jam`/`compute_id`.
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &raw_jam_bytes, CueBudget::MEMPOOL_TX, true)?;

        // O(1) duplicate fast-path BEFORE full `RawTx` decode, treap Tip5, `unpack7_canonical`,
        // or canonical re-`jam`: only short-circuit when the exact wire bytes match the stored
        // entry so variant/forged payloads claiming an existing `tx_id` never receive an Ack.
        if let Ok(declared_id) = nockr_primitives::tx::extract_tx_id_from_noun(&arena, root) {
            if let Some(existing) = self.get(&declared_id) {
                if existing.raw_jam_bytes == raw_jam_bytes {
                    return Err(MempoolError::AlreadyKnown(declared_id));
                }
            }
        }

        let allow_v0 = candidate_height < V1_PHASE_HEIGHT;
        let allow_v1 = candidate_height >= V1_PHASE_HEIGHT;

        let (raw_tx, canonical_jam_bytes, size_bits, encoded_positions) =
            if allow_v1 && is_validated_tx_v1_wrapper(&arena, root) {
                let (v1, raw_id) = ValidatedTxV1::decode_raw_only_for_mempool(&arena, root)?;
                let rejam = jam(&arena, raw_id)?;
                (
                    RawTx::V1(v1),
                    rejam.bytes,
                    rejam.bit_len as u64,
                    rejam.encoded_positions,
                )
            } else {
                let raw = RawTx::decode_noun_for_mempool(&arena, root, allow_v0, allow_v1)?;
                let rejam = jam(&arena, root)?;
                (
                    raw,
                    rejam.bytes,
                    rejam.bit_len as u64,
                    rejam.encoded_positions,
                )
            };

        let tx_id = raw_tx.id();

        // 3. Handle already-known `tx_id` BEFORE running expensive Schnorr cryptography:
        //    - Identical canonical bytes -> benign `AlreadyKnown` (idempotent Ack on RPC).
        //    - Forged body failing `compute_id() == tx_id` -> punitive `TxIdMismatch`.
        //    - Genuine same-`tx_id` variant:
        //      * If the stored entry carries a malleable non-canonical v1 payload and the
        //        incoming variant is strictly smaller, perform zero-Schnorr monotonic
        //        shrinking in place (matching deterministic canonical form or passing
        //        `is_valid_unsigned_shrink` + output validation).
        //      * Otherwise return non-punitive `MempoolError::VariantPayload(tx_id)` so honest
        //        peers relaying alternate valid variants are never penalized or banned.
        let existing_state = {
            let g = self.inner.read();
            g.entries
                .get(&tx_id)
                .map(|e| (e.clone(), g.malleable_txs.contains(&tx_id)))
        };
        if let Some((existing, existing_malleable)) = existing_state {
            if existing.raw_jam_bytes == canonical_jam_bytes {
                return Err(MempoolError::AlreadyKnown(tx_id));
            }
            let computed = raw_tx.compute_id()?;
            if computed != tx_id {
                return Err(MempoolError::Tx(TxError::TxIdMismatch {
                    declared: tx_id,
                    computed,
                }));
            }
            if existing_malleable && size_bits < existing.size_bits {
                if let RawTx::V1(ref incoming_v1) = raw_tx {
                    if let Some(shrunk) = self.try_monotonic_shrink_existing(
                        tx_id,
                        &existing,
                        incoming_v1,
                        &canonical_jam_bytes,
                        size_bits,
                        candidate_height,
                    ) {
                        return Ok(shrunk);
                    }
                }
            }
            return Err(MempoolError::VariantPayload(tx_id));
        }

        // 4. Reject oversize txs (bits or Hoon P2P encoded jam positions) BEFORE Schnorr cryptography!
        if size_bits > self.config.max_single_tx_bits {
            return Err(MempoolError::TxTooLarge(
                tx_id,
                size_bits,
                self.config.max_single_tx_bits,
            ));
        }
        if encoded_positions > MAX_HOON_COMPAT_TX_ENCODED_POSITIONS {
            return Err(MempoolError::PolicyRejected(
                "transaction encoded jam position count exceeds Hoon P2P compatibility limit",
            ));
        }

        // 4a. Enforce per-tx mempool signature policy cap, reject non-canonical malleable v1
        // payloads, and reject superfluous `witness.pkh` / superfluous or mismatched `witness.hax`
        // entries BEFORE any MDBX lookups or cryptography.
        let mut declared_sigs: usize = 0;
        let early_input_names: Vec<NoteName> = match &raw_tx {
            RawTx::V1(v1) => {
                if v1.has_malleable_noncanonical() {
                    return Err(MempoolError::PolicyRejected(
                        "non-canonical malleable v1 payload rejected by mempool policy",
                    ));
                }
                for (_, spend) in &v1.spends {
                    match spend {
                        SpendV1::Witness { witness, .. } => {
                            let pkh_count = witness.pkh.len();
                            if pkh_count > 0
                                && !witness
                                    .lmp
                                    .spend_condition()
                                    .0
                                    .iter()
                                    .any(|p| matches!(p, LockPrimitive::Pkh { .. }))
                            {
                                return Err(MempoolError::PolicyRejected(
                                    "superfluous pkh witness entries without %pkh spend condition",
                                ));
                            }
                            if !witness.hax.is_empty() {
                                let required_hax: HashSet<Digest> = witness
                                    .lmp
                                    .spend_condition()
                                    .0
                                    .iter()
                                    .filter_map(|p| match p {
                                        LockPrimitive::Hax { hashes } => {
                                            Some(hashes.iter().copied())
                                        }
                                        _ => None,
                                    })
                                    .flatten()
                                    .collect();
                                for entry in &witness.hax {
                                    if !required_hax.contains(&entry.hash) {
                                        return Err(MempoolError::PolicyRejected(
                                            "superfluous hax witness entry not referenced by %hax spend condition",
                                        ));
                                    }
                                    if entry.hashable_digest != entry.hash {
                                        return Err(MempoolError::PolicyRejected(
                                            "mismatched hax witness preimage digest",
                                        ));
                                    }
                                }
                            }
                            declared_sigs = declared_sigs.saturating_add(pkh_count);
                        }
                        SpendV1::Legacy { signature, .. } => {
                            declared_sigs = declared_sigs.saturating_add(signature.len());
                        }
                    }
                    if declared_sigs > self.config.max_sigs_per_tx {
                        return Err(MempoolError::PolicyRejected(
                            "transaction signature count exceeds mempool policy limit",
                        ));
                    }
                }
                v1.spends.iter().map(|(n, _)| *n).collect()
            }
            RawTx::V0(v0) => {
                for (_, _, spend) in &v0.inputs {
                    declared_sigs =
                        declared_sigs.saturating_add(spend.signature.as_ref().map_or(0, Vec::len));
                    if declared_sigs > self.config.max_sigs_per_tx {
                        return Err(MempoolError::PolicyRejected(
                            "transaction signature count exceeds mempool policy limit",
                        ));
                    }
                }
                v0.inputs.iter().map(|(n, _, _)| *n).collect()
            }
        };

        // Early read-only pool/RBF/capacity preflight before MDBX UTXO fetches and full Tip5
        // tx_id hashing (authoritative write-lock check still runs in Step 6).
        let early_fee = raw_tx.total_fee()?;
        let incoming_bytes = canonical_jam_bytes.len();
        if self.config.max_tx_count == 0 || incoming_bytes > self.config.max_total_bytes {
            return Err(MempoolError::PoolFull);
        }
        {
            let g = self.inner.read();
            self.preflight_pool_admission(
                &g,
                tx_id,
                &canonical_jam_bytes,
                early_fee,
                size_bits,
                incoming_bytes,
                &early_input_names,
            )?;
        }

        // 4b. Read `state_epoch` BEFORE opening ONE single MDBX snapshot, derive `tip_before`
        // from that SAME snapshot (never mixing split snapshots or swallowing storage errors,
        // snapshot), and fetch all input UTXOs once BEFORE Tip5/fee/crypto.
        let epoch_before = self.inner.read().state_epoch;
        let mut live_snap: Option<MdbxReadSnapshot<'_>> = None;
        let mut prefetched_utxos: Option<Vec<StoredUtxo>> = None;
        let tip_before = if let Some(st) = store {
            let snap = st.read_snapshot()?;
            let tip = snap.tip()?;
            if self.config.require_live_utxos {
                match &raw_tx {
                    RawTx::V1(v1) => {
                        if v1.spends.is_empty() {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "transaction must have at least one spend",
                            )));
                        }
                        let mut utxos = Vec::with_capacity(v1.spends.len());
                        for (name, _) in &v1.spends {
                            let Some(utxo) = snap.get_utxo(name)? else {
                                return Err(MempoolError::MissingUtxo {
                                    tx_id,
                                    note: Box::new(*name),
                                });
                            };
                            utxos.push(utxo);
                        }
                        prefetched_utxos = Some(utxos);
                    }
                    RawTx::V0(v0) => {
                        if v0.inputs.is_empty() {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "v0 transaction must have at least one input",
                            )));
                        }
                        let mut utxos = Vec::with_capacity(v0.inputs.len());
                        for (name, _, _) in &v0.inputs {
                            let Some(utxo) = snap.get_utxo(name)? else {
                                return Err(MempoolError::MissingUtxo {
                                    tx_id,
                                    note: Box::new(*name),
                                });
                            };
                            utxos.push(utxo);
                        }
                        prefetched_utxos = Some(utxos);
                    }
                }
                live_snap = Some(snap);
            }
            tip
        } else {
            None
        };
        if track_live_tip_height
            && tip_before.is_some_and(|(h, _)| h.saturating_add(1) != candidate_height)
        {
            // Tip moved between `admit_raw_tx_at_tip`'s initial tip read and Step 4b's atomic
            // MVCC snapshot; return non-punitive `TipChanged` BEFORE running timelock/crypto so
            // a freshly-valid tx at the new height is never falsely rejected.
            return Err(MempoolError::TipChanged);
        }

        // 5. Verify Tip5 tx_id, fee floor, inputs, and Cheetah Schnorr witnesses!
        let computed = raw_tx.compute_id()?;
        if computed != tx_id {
            return Err(MempoolError::Tx(nockr_primitives::tx::TxError::TxIdMismatch {
                declared: tx_id,
                computed,
            }));
        }

        let fee = raw_tx.total_fee()?;
        let sigs_verified: usize;
        let input_names: Vec<NoteName>;
        let mut max_valid_height: Option<u64> = None;

        match &raw_tx {
            RawTx::V1(v1) => {
                if candidate_height < V1_PHASE_HEIGHT {
                    return Err(MempoolError::Tx(TxError::Malformed(
                        "v1 transactions are not accepted before v1 activation",
                    )));
                }
                if v1.spends.is_empty() {
                    return Err(MempoolError::Tx(TxError::Malformed(
                        "transaction must have at least one spend",
                    )));
                }
                for (_, spend) in &v1.spends {
                    if spend.seeds().is_empty() {
                        return Err(MempoolError::Tx(TxError::Malformed(
                            "v1 spend must have at least one seed",
                        )));
                    }
                }
                let min_fee = v1.calculate_min_fee(candidate_height)?;
                if fee < min_fee {
                    return Err(MempoolError::FeeTooLow(tx_id, fee, min_fee));
                }
                input_names = v1.spends.iter().map(|(n, _)| *n).collect();
                let mut seen_inputs: HashSet<NoteName> = HashSet::with_capacity(input_names.len());
                for name in &input_names {
                    if !seen_inputs.insert(*name) {
                        return Err(MempoolError::Tx(TxError::Malformed(
                            "duplicate input note in transaction",
                        )));
                    }
                }
                // Derive outputs and enforce `SeedV1.output_source` (`tx-engine-1.hoon:1427-1436`).
                let outputs = v1.build_outputs(candidate_height)?;
                validate_v1_seed_output_sources(tx_id, v1, &outputs).map_err(|_| {
                    MempoolError::Tx(TxError::Malformed(
                        "v1 seed output_source does not match derived output note last-name",
                    ))
                })?;

                let mut origin_pages: Option<HashMap<NoteName, u64>> = None;
                if let (Some(utxos), Some(snap)) = (&prefetched_utxos, live_snap.take()) {
                    let mut origins = HashMap::with_capacity(v1.spends.len());
                    for ((name, spend), utxo) in v1.spends.iter().zip(utxos.iter()) {
                        // Verify spend/note version match, exact `spend-0` lock + parent-hash rules,
                        // and post-Logos `%1` parent-hash binding.
                        match (&utxo.note, spend) {
                            (Note::V1(_), SpendV1::Legacy { .. })
                            | (Note::V0(_), SpendV1::Witness { .. }) => {
                                return Err(MempoolError::Tx(TxError::Malformed(
                                    "spend version does not match UTXO version",
                                )));
                            }
                            (Note::V0(note_v0), SpendV1::Legacy { signature, .. }) => {
                                // Exact `spend-0` rules (`tx-engine-1.hoon:974-1003`):
                                // verify pubkey membership, m-of-n threshold (incl. m > n),
                                // and parent_hash binding at ALL v1 heights!
                                validate_spend0_lock(note_v0, signature)
                                    .map_err(|reason| MempoolError::Tx(TxError::LockFailed(reason)))?;
                                let note_hash = note_v0.hash_digest()?;
                                for seed in spend.seeds() {
                                    if seed.parent_hash != note_hash {
                                        return Err(MempoolError::Tx(TxError::Malformed(
                                            "spend-0 seed parent_hash does not match spent v0 note hash",
                                        )));
                                    }
                                }
                            }
                            (Note::V1(note_v1), SpendV1::Witness { .. }) => {
                                if candidate_height >= LOGOS_DUAL_PUZZLE_HEIGHT {
                                    let note_hash = note_v1.hash_digest()?;
                                    for seed in spend.seeds() {
                                        if seed.parent_hash != note_hash {
                                            return Err(MempoolError::Tx(TxError::Malformed(
                                                "seed parent_hash does not match spent UTXO hash",
                                            )));
                                        }
                                    }
                                }
                            }
                        }

                        let utxo_assets = utxo.note.assets();
                        let mut gifts = 0u64;
                        for seed in spend.seeds() {
                            gifts = gifts.checked_add(seed.gift).ok_or(MempoolError::Tx(
                                TxError::Malformed("seed gift arithmetic overflow"),
                            ))?;
                        }
                        let total_out = gifts.checked_add(spend.fee()).ok_or(
                            MempoolError::Tx(TxError::Malformed(
                                "seed gifts + fee arithmetic overflow",
                            )),
                        )?;
                        if total_out != utxo_assets {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "value conservation violation against live UTXO",
                            )));
                        }
                        origins.insert(*name, utxo.note.origin_page());
                    }

                    // Enforce `v1-output-already-exists` against live UTXOs (`add-outputs`
                    // executes BEFORE `consume-inputs`, so output colliding with an input
                    // of this same tx is also rejected!).
                    for out_note in &outputs {
                        if snap.utxo_exists(&out_note.name)? {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "v1 output note already exists in live UTXO set",
                            )));
                        }
                    }
                    origin_pages = Some(origins);
                    // Drop `snap` explicitly before unlocked signature verification!
                }

                // Compute tightest upper height bound (`abs.max` and `rel.max`) for O(N) eviction.
                for (name, spend) in &v1.spends {
                    if let Some(lmp) = spend.witness_lmp() {
                        let origin = origin_pages.as_ref().and_then(|m| m.get(name).copied());
                        for prim in &lmp.spend_condition().0 {
                            if let LockPrimitive::Tim { rel, abs } = prim {
                                if let Some(amax) = abs.max {
                                    max_valid_height = Some(
                                        max_valid_height.map_or(amax, |cur| cur.min(amax)),
                                    );
                                }
                                if let (Some(rmax), Some(orig)) = (rel.max, origin) {
                                    let lim = orig.saturating_add(rmax);
                                    max_valid_height = Some(
                                        max_valid_height.map_or(lim, |cur| cur.min(lim)),
                                    );
                                }
                            }
                        }
                    }
                }

                // Cheap read-only admission preflight (`AlreadyKnown`, `InputConflict`/RBF,
                // `PoolFull`) BEFORE running expensive parallel Cheetah Schnorr verification!
                let incoming_bytes = canonical_jam_bytes.len();
                if self.config.max_tx_count == 0 || incoming_bytes > self.config.max_total_bytes {
                    return Err(MempoolError::PoolFull);
                }
                {
                    let g = self.inner.read();
                    self.preflight_pool_admission(
                        &g,
                        tx_id,
                        &canonical_jam_bytes,
                        fee,
                        size_bits,
                        incoming_bytes,
                        &input_names,
                    )?;
                }

                sigs_verified = v1.verify_all_witnesses_parallel(
                    candidate_height,
                    origin_pages.as_ref(),
                )?;
            }
            RawTx::V0(v0) => {
                if candidate_height >= V1_PHASE_HEIGHT {
                    return Err(MempoolError::Tx(TxError::Malformed(
                        "v0 transactions are not accepted after v1 activation",
                    )));
                }
                // Full v0 stateless checks: non-empty inputs, total_fees == sum(spend.fee),
                // parent_hash binding, conservation, timelock_range == roll_timelocks,
                // no duplicate SeedV0, and SeedV0.output_source!
                validate_v0_stateless(tx_id, v0, candidate_height).map_err(|_| {
                    MempoolError::Tx(TxError::Malformed(
                        "v0 transaction failed fee/conservation/parent-hash/timelock validation",
                    ))
                })?;
                if !check_v0_timelock_range(&v0.timelock_range, candidate_height) {
                    return Err(MempoolError::Tx(TxError::LockFailed(
                        "v0 transaction timelock not satisfied at candidate height",
                    )));
                }
                input_names = v0.inputs.iter().map(|(n, _, _)| *n).collect();
                // Check live UTXO equality and output collisions on the single prefetched snapshot
                // BEFORE burning Schnorr signature crypto, then drop `snap`.
                if let (Some(utxos), Some(snap)) = (&prefetched_utxos, live_snap.take()) {
                    for ((_, tx_note, _), utxo) in v0.inputs.iter().zip(utxos.iter()) {
                        let Note::V0(live_v0) = &utxo.note else {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "v0 spend cannot spend v1 note",
                            )));
                        };
                        if live_v0 != tx_note {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "v0 input embedded note does not match live UTXO",
                            )));
                        }
                    }
                    let outputs = v0.build_outputs(candidate_height)?;
                    for out_note in &outputs {
                        if snap.utxo_exists(&out_note.name)? {
                            return Err(MempoolError::Tx(TxError::Malformed(
                                "v0 output note already exists in live UTXO set",
                            )));
                        }
                    }
                }
                let incoming_bytes = canonical_jam_bytes.len();
                if self.config.max_tx_count == 0 || incoming_bytes > self.config.max_total_bytes {
                    return Err(MempoolError::PoolFull);
                }
                {
                    let g = self.inner.read();
                    self.preflight_pool_admission(
                        &g,
                        tx_id,
                        &canonical_jam_bytes,
                        fee,
                        size_bits,
                        incoming_bytes,
                        &input_names,
                    )?;
                }
                sigs_verified = verify_v0_signatures_checked(tx_id, v0).map_err(|_| {
                    MempoolError::Tx(TxError::LockFailed(
                        "v0 Cheetah Schnorr signature verification failed",
                    ))
                })?;
                max_valid_height = Some(
                    v0.timelock_range
                        .max
                        .map_or(V1_PHASE_HEIGHT - 1, |m| m.min(V1_PHASE_HEIGHT - 1)),
                );
            }
        }

        // 5b + 6. Guard against TOCTOU tip/epoch moves both during unlocked signature verification
        // AND before acquiring `self.inner.write()`, then insert with 100% ATOMIC
        // read-only eviction planning.
        let incoming_bytes = canonical_jam_bytes.len();
        if self.config.max_tx_count == 0 || incoming_bytes > self.config.max_total_bytes {
            return Err(MempoolError::PoolFull);
        }

        const MAX_EPOCH_RETRIES: usize = 4;
        let mut checked_tip = tip_before;
        let mut checked_epoch = epoch_before;
        let mut retries = 0usize;
        let mut g = loop {
            if let Some(st) = store {
                // ALWAYS read `state_epoch` BEFORE opening a single MVCC snapshot and derive
                // `tip_now` from that SAME snapshot so `(height, UTXO set)` never skew.
                let epoch_now = self.inner.read().state_epoch;
                let snap = st.read_snapshot()?;
                let tip_now = snap.tip()?;
                if tip_now != checked_tip || epoch_now != checked_epoch {
                    if let Some((new_h, _)) = tip_now {
                        let next_h = new_h.saturating_add(1);
                        if self.config.require_live_utxos {
                            for name in &input_names {
                                if !snap.utxo_exists(name)? {
                                    return Err(MempoolError::MissingUtxo {
                                        tx_id,
                                        note: Box::new(*name),
                                    });
                                }
                            }
                            match is_mempool_tx_valid_after_reorg(
                                &canonical_jam_bytes,
                                fee,
                                next_h,
                                &snap,
                            ) {
                                Some(refreshed_max) => {
                                    max_valid_height = refreshed_max;
                                }
                                None => {
                                    return Err(MempoolError::Tx(TxError::LockFailed(
                                        "transaction invalidated by intervening tip change",
                                    )));
                                }
                            }
                        } else if max_valid_height.is_some_and(|max_h| next_h > max_h) {
                            return Err(MempoolError::Tx(TxError::LockFailed(
                                "transaction timelock expired after intervening tip advance",
                            )));
                        }
                    } else if self.config.require_live_utxos {
                        for name in &input_names {
                            if !snap.utxo_exists(name)? {
                                return Err(MempoolError::MissingUtxo {
                                    tx_id,
                                    note: Box::new(*name),
                                });
                            }
                        }
                    }
                    checked_tip = tip_now;
                    checked_epoch = epoch_now;
                }
                drop(snap);
            }

            let guard = self.inner.write();
            if store.is_some() && guard.state_epoch != checked_epoch {
                drop(guard);
                retries += 1;
                if retries >= MAX_EPOCH_RETRIES {
                    return Err(MempoolError::TipChanged);
                }
                continue;
            }
            break guard;
        };

        let entry = MempoolEntry {
            tx_id,
            raw_jam_bytes: canonical_jam_bytes,
            size_bits,
            fee,
            input_names,
            sigs_verified,
            max_valid_height,
            admitted_at: Instant::now(),
        };

        if let Some(existing) = g.entries.get(&tx_id) {
            if existing.raw_jam_bytes == entry.raw_jam_bytes {
                return Err(MempoolError::AlreadyKnown(tx_id));
            }
            return Err(MempoolError::VariantPayload(tx_id));
        }

        let incoming_key = PriorityKey {
            fee: entry.fee,
            size_bits: entry.size_bits,
            tx_id: entry.tx_id,
        };

        // Check for conflicting inputs against queued txs (read-only).
        let mut conflicting_ids: HashSet<Digest> = HashSet::new();
        let mut first_conflict: Option<(Digest, NoteName)> = None;
        for name in &entry.input_names {
            if let Some(&existing_id) = g.spent_by.get(name) {
                conflicting_ids.insert(existing_id);
                if first_conflict.is_none() {
                    first_conflict = Some((existing_id, *name));
                }
            }
        }

        if let Some((cid, note)) = first_conflict {
            if self.config.rbf_min_bump_percent == 0 {
                return Err(MempoolError::InputConflict {
                    tx_id,
                    conflicting_tx: Box::new(cid),
                    note: Box::new(note),
                });
            }
            // RBF requires BOTH:
            // 1. Strict fee-rate increase over EVERY conflicting entry (`incoming_rate > conflict_rate`,
            //    verified via exact 128-bit cross-multiplication, which also implies `incoming_key > conflict_key`), AND
            // 2. Absolute fee >= sum(conflicting fees) * (100 + rbf_min_bump_percent) / 100 + 1!
            let mut old_fee_sum: u128 = 0;
            let inc_fee = entry.fee as u128;
            let inc_bits = entry.size_bits.max(1) as u128;
            for old_id in &conflicting_ids {
                if let Some(old_entry) = g.entries.get(old_id) {
                    old_fee_sum = old_fee_sum.saturating_add(old_entry.fee as u128);
                    let old_bits = old_entry.size_bits.max(1) as u128;
                    let strict_rate_increase = inc_fee.saturating_mul(old_bits)
                        > (old_entry.fee as u128).saturating_mul(inc_bits);
                    if !strict_rate_increase {
                        return Err(MempoolError::InputConflict {
                            tx_id,
                            conflicting_tx: Box::new(cid),
                            note: Box::new(note),
                        });
                    }
                }
            }
            let bump_factor = 100u128.saturating_add(self.config.rbf_min_bump_percent as u128);
            let required_fee = (old_fee_sum.saturating_mul(bump_factor) / 100).saturating_add(1);
            if inc_fee < required_fee {
                return Err(MempoolError::InputConflict {
                    tx_id,
                    conflicting_tx: Box::new(cid),
                    note: Box::new(note),
                });
            }
        }

        // Read-only capacity eviction simulation BEFORE mutating `g`:
        // compute exact remaining count/bytes after removing `conflicting_ids`, then plan
        // lowest fee-rate capacity evictions needed to fit `entry`. If `incoming_key` cannot
        // strictly beat enough entries to fit, abort with `PoolFull` and ZERO mutations to `g`!
        let mut sim_count = g.entries.len();
        let mut sim_bytes = g.total_bytes;
        for old_id in &conflicting_ids {
            if let Some(old_entry) = g.entries.get(old_id) {
                sim_count = sim_count.saturating_sub(1);
                sim_bytes = sim_bytes.saturating_sub(old_entry.raw_jam_bytes.len());
            }
        }

        let mut extra_evictions: Vec<Digest> = Vec::new();
        if sim_count.saturating_add(1) > self.config.max_tx_count
            || sim_bytes.saturating_add(incoming_bytes) > self.config.max_total_bytes
        {
            for candidate_key in g.priority.iter() {
                if sim_count.saturating_add(1) <= self.config.max_tx_count
                    && sim_bytes.saturating_add(incoming_bytes) <= self.config.max_total_bytes
                {
                    break;
                }
                if conflicting_ids.contains(&candidate_key.tx_id) {
                    continue;
                }
                if incoming_key <= *candidate_key {
                    return Err(MempoolError::PoolFull);
                }
                let Some(victim) = g.entries.get(&candidate_key.tx_id) else {
                    continue;
                };
                sim_count = sim_count.saturating_sub(1);
                sim_bytes = sim_bytes.saturating_sub(victim.raw_jam_bytes.len());
                extra_evictions.push(candidate_key.tx_id);
            }
            if sim_count.saturating_add(1) > self.config.max_tx_count
                || sim_bytes.saturating_add(incoming_bytes) > self.config.max_total_bytes
            {
                return Err(MempoolError::PoolFull);
            }
        }

        // Commit phase: ONLY reached once the complete eviction plan succeeded!
        for old_id in conflicting_ids {
            let _ = g.remove(&old_id);
        }
        for victim_id in extra_evictions {
            let _ = g.remove(&victim_id);
        }
        g.insert_with_malleable(entry.clone(), false);
        Ok(entry)
    }

    /// Attempt zero-Schnorr monotonic shrinking of an already-stored malleable non-canonical v1
    /// transaction when a strictly smaller same-`tx_id` variant arrives.
    fn try_monotonic_shrink_existing(
        &self,
        tx_id: Digest,
        existing: &MempoolEntry,
        incoming_v1: &nockr_primitives::tx::RawTxV1,
        incoming_jam_bytes: &[u8],
        incoming_size_bits: u64,
        candidate_height: u64,
    ) -> Option<MempoolEntry> {
        let mut stored_arena = NounArena::new();
        let stored_root = cue_with_budget(
            &mut stored_arena,
            &existing.raw_jam_bytes,
            CueBudget::CONSENSUS_TX,
            true,
        )
        .ok()?;
        let stored_v1 =
            nockr_primitives::tx::RawTxV1::decode_noun(&stored_arena, stored_root).ok()?;
        if !stored_v1.has_malleable_noncanonical() {
            return None;
        }

        // Fast path: incoming exactly matches the deterministic canonical form of `stored_v1`.
        let mut replacement: Option<(Vec<u8>, u64, bool)> = None;
        if let Ok((canon_stored, canon_bytes, canon_bits)) = stored_v1
            .canonicalize_with_jam(existing.raw_jam_bytes.clone(), existing.size_bits)
        {
            if incoming_jam_bytes == canon_bytes.as_slice() && canon_bits < existing.size_bits {
                replacement = Some((
                    canon_bytes,
                    canon_bits,
                    canon_stored.has_malleable_noncanonical(),
                ));
            }
        }

        // Fallback path for jam-backref variants: monotonically shrink non-canonical stored txs
        // when every signed spend, witness, and fee matches identically (zero Schnorr verify)
        // and outputs remain consensus-valid.
        if replacement.is_none() && incoming_v1.is_valid_unsigned_shrink(&stored_v1) {
            if let Ok(outputs) = incoming_v1.build_outputs(candidate_height) {
                if incoming_v1.validate_seed_output_sources(&outputs).is_ok() {
                    let (next_v1, next_bytes, next_bits) = incoming_v1
                        .canonicalize_with_jam(incoming_jam_bytes.to_vec(), incoming_size_bits)
                        .unwrap_or_else(|_| {
                            (
                                incoming_v1.clone(),
                                incoming_jam_bytes.to_vec(),
                                incoming_size_bits,
                            )
                        });
                    if next_bits < existing.size_bits {
                        replacement = Some((
                            next_bytes,
                            next_bits,
                            next_v1.has_malleable_noncanonical(),
                        ));
                    }
                }
            }
        }

        let (new_bytes, new_bits, new_malleable) = replacement?;
        let mut g = self.inner.write();
        let cur = g.entries.get(&tx_id)?;
        if !g.malleable_txs.contains(&tx_id) || new_bits >= cur.size_bits {
            return None;
        }
        let next_total_bytes = g
            .total_bytes
            .saturating_sub(cur.raw_jam_bytes.len())
            .saturating_add(new_bytes.len());
        if next_total_bytes > self.config.max_total_bytes {
            return None;
        }

        let old_key = PriorityKey {
            fee: cur.fee,
            size_bits: cur.size_bits,
            tx_id,
        };
        let old_bytes_len = cur.raw_jam_bytes.len();
        let old_bits = cur.size_bits;
        g.priority.remove(&old_key);

        let updated = {
            let entry = g.entries.get_mut(&tx_id)?;
            entry.raw_jam_bytes = new_bytes;
            entry.size_bits = new_bits;
            entry.clone()
        };
        let new_key = PriorityKey {
            fee: updated.fee,
            size_bits: updated.size_bits,
            tx_id,
        };
        g.priority.insert(new_key);
        g.total_bytes = g
            .total_bytes
            .saturating_sub(old_bytes_len)
            .saturating_add(updated.raw_jam_bytes.len());
        g.total_bits = g
            .total_bits
            .saturating_sub(old_bits)
            .saturating_add(updated.size_bits);
        if new_malleable {
            g.malleable_txs.insert(tx_id);
        } else {
            g.malleable_txs.remove(&tx_id);
        }
        Some(updated)
    }

    /// Read-only check for `AlreadyKnown`, `InputConflict` / RBF bump requirements, and
    /// `PoolFull` capacity thresholds so rejected transactions fail BEFORE Schnorr crypto.
    #[allow(clippy::too_many_arguments)]
    fn preflight_pool_admission(
        &self,
        g: &PoolInner,
        tx_id: Digest,
        incoming_jam_bytes: &[u8],
        fee: u64,
        size_bits: u64,
        incoming_bytes: usize,
        input_names: &[NoteName],
    ) -> Result<(), MempoolError> {
        if let Some(existing) = g.entries.get(&tx_id) {
            if existing.raw_jam_bytes == incoming_jam_bytes {
                return Err(MempoolError::AlreadyKnown(tx_id));
            }
            return Err(MempoolError::VariantPayload(tx_id));
        }

        let incoming_key = PriorityKey {
            fee,
            size_bits,
            tx_id,
        };

        let mut conflicting_ids: HashSet<Digest> = HashSet::new();
        let mut first_conflict: Option<(Digest, NoteName)> = None;
        for name in input_names {
            if let Some(&existing_id) = g.spent_by.get(name) {
                conflicting_ids.insert(existing_id);
                if first_conflict.is_none() {
                    first_conflict = Some((existing_id, *name));
                }
            }
        }

        if let Some((cid, note)) = first_conflict {
            if self.config.rbf_min_bump_percent == 0 {
                return Err(MempoolError::InputConflict {
                    tx_id,
                    conflicting_tx: Box::new(cid),
                    note: Box::new(note),
                });
            }
            let mut old_fee_sum: u128 = 0;
            let inc_fee = fee as u128;
            let inc_bits = size_bits.max(1) as u128;
            for old_id in &conflicting_ids {
                if let Some(old_entry) = g.entries.get(old_id) {
                    old_fee_sum = old_fee_sum.saturating_add(old_entry.fee as u128);
                    let old_bits = old_entry.size_bits.max(1) as u128;
                    if inc_fee.saturating_mul(old_bits)
                        <= (old_entry.fee as u128).saturating_mul(inc_bits)
                    {
                        return Err(MempoolError::InputConflict {
                            tx_id,
                            conflicting_tx: Box::new(cid),
                            note: Box::new(note),
                        });
                    }
                }
            }
            let bump_factor = 100u128.saturating_add(self.config.rbf_min_bump_percent as u128);
            let required_fee = (old_fee_sum.saturating_mul(bump_factor) / 100).saturating_add(1);
            if inc_fee < required_fee {
                return Err(MempoolError::InputConflict {
                    tx_id,
                    conflicting_tx: Box::new(cid),
                    note: Box::new(note),
                });
            }
        }

        let mut sim_count = g.entries.len();
        let mut sim_bytes = g.total_bytes;
        for old_id in &conflicting_ids {
            if let Some(old_entry) = g.entries.get(old_id) {
                sim_count = sim_count.saturating_sub(1);
                sim_bytes = sim_bytes.saturating_sub(old_entry.raw_jam_bytes.len());
            }
        }

        if sim_count.saturating_add(1) > self.config.max_tx_count
            || sim_bytes.saturating_add(incoming_bytes) > self.config.max_total_bytes
        {
            for candidate_key in g.priority.iter() {
                if sim_count.saturating_add(1) <= self.config.max_tx_count
                    && sim_bytes.saturating_add(incoming_bytes) <= self.config.max_total_bytes
                {
                    break;
                }
                if conflicting_ids.contains(&candidate_key.tx_id) {
                    continue;
                }
                if incoming_key <= *candidate_key {
                    return Err(MempoolError::PoolFull);
                }
                let Some(victim) = g.entries.get(&candidate_key.tx_id) else {
                    continue;
                };
                sim_count = sim_count.saturating_sub(1);
                sim_bytes = sim_bytes.saturating_sub(victim.raw_jam_bytes.len());
            }
            if sim_count.saturating_add(1) > self.config.max_tx_count
                || sim_bytes.saturating_add(incoming_bytes) > self.config.max_total_bytes
            {
                return Err(MempoolError::PoolFull);
            }
        }
        Ok(())
    }

    /// Select the highest fee-rate non-conflicting transactions that fit within
    /// `max_txs_budget_bits` (pure O(N) integer scan, zero signature verification, **< 1 ms**).
    pub fn select_candidate_txs(&self, max_txs_budget_bits: u64) -> CandidateSelection {
        let g = self.inner.read();
        let mut selected = Vec::new();
        let mut used_bits = 0u64;
        let mut total_fees = 0u64;
        let mut skipped_oversize = 0usize;

        for key in g.priority.iter().rev() {
            let Some(entry) = g.entries.get(&key.tx_id) else {
                continue;
            };
            if used_bits.saturating_add(entry.size_bits) > max_txs_budget_bits {
                skipped_oversize += 1;
                continue;
            }
            used_bits += entry.size_bits;
            total_fees = total_fees.saturating_add(entry.fee);
            selected.push(entry.clone());
        }

        CandidateSelection {
            txs: selected,
            total_bits: used_bits,
            total_fees,
            skipped_oversize,
        }
    }

    /// Remove committed transactions AND any queued transactions that double-spend inputs
    /// consumed in the newly committed block. Returns count of evicted entries.
    ///
    /// For full tip-advance eviction including `abs.max` / `rel.max` timelock expiration at
    /// `new_tip_height + 1`, prefer [`Self::on_block_committed_at_height`].
    pub fn on_block_committed(
        &self,
        committed_tx_ids: &[Digest],
        spent_names: &[NoteName],
    ) -> usize {
        self.on_block_committed_inner(committed_tx_ids, spent_names, None)
    }

    /// Remove committed transactions, any queued transactions that double-spend inputs
    /// consumed in the newly committed block, AND any queued transactions whose effective
    /// `abs.max` or `rel.max` timelock (`max_valid_height`) is now expired at
    /// `new_tip_height + 1` (pure O(N) zero-decode scan). Returns total evicted entries.
    pub fn on_block_committed_at_height(
        &self,
        committed_tx_ids: &[Digest],
        spent_names: &[NoteName],
        new_tip_height: u64,
    ) -> usize {
        self.on_block_committed_inner(committed_tx_ids, spent_names, Some(new_tip_height))
    }

    /// Remove all queued transactions (used when chain state reverts to empty / genesis-less).
    pub fn clear(&self) -> usize {
        let mut g = self.inner.write();
        let n = g.entries.len();
        g.entries.clear();
        g.priority.clear();
        g.spent_by.clear();
        g.malleable_txs.clear();
        g.total_bytes = 0;
        g.total_bits = 0;
        g.total_fees = 0;
        g.state_epoch = g.state_epoch.wrapping_add(1);
        n
    }

    /// Reconcile the mempool after a chain reorganization to `new_tip_height`:
    /// 1. Removes all transactions in `new_committed_tx_ids`.
    /// 2. Removes any queued transaction spending a note in `new_spent_names` or
    ///    `reverted_created_names` (UTXOs created only on the orphaned fork).
    /// 3. Re-validates all remaining queued transactions against a lock-free `store` snapshot
    ///    at `new_tip_height + 1`, purging any tx whose inputs no longer exist in `store`,
    ///    whose `min`/`max` timelocks (or protocol-fund maturity / Bythos LMP gating) are
    ///    unsatisfied, whose outputs collide with live UTXOs, or whose fee is below `min_fee`
    ///    at `new_tip_height + 1`.
    ///
    /// Returns total count of evicted entries.
    pub fn on_reorg(
        &self,
        reverted_created_names: &[NoteName],
        new_committed_tx_ids: &[Digest],
        new_spent_names: &[NoteName],
        new_tip_height: u64,
        store: &NockrStore,
    ) -> usize {
        let next_candidate_height = new_tip_height.saturating_add(1);
        let mut removed = 0usize;

        struct ReorgCandidate {
            tx_id: Digest,
            raw_jam_bytes: Vec<u8>,
            fee: u64,
            input_names: Vec<NoteName>,
            max_valid_height: Option<u64>,
        }

        // Phase 1: Fast O(k) direct evictions under brief write lock + snapshot remaining entries.
        let remaining: Vec<ReorgCandidate> = {
            let mut g = self.inner.write();
            g.state_epoch = g.state_epoch.wrapping_add(1);
            for tx_id in new_committed_tx_ids {
                if g.remove(tx_id).is_some() {
                    removed += 1;
                }
            }
            for name in new_spent_names.iter().chain(reverted_created_names.iter()) {
                if let Some(conflicting_id) = g.spent_by.get(name).copied() {
                    if g.remove(&conflicting_id).is_some() {
                        removed += 1;
                    }
                }
            }
            g.entries
                .values()
                .map(|e| ReorgCandidate {
                    tx_id: e.tx_id,
                    raw_jam_bytes: e.raw_jam_bytes.clone(),
                    fee: e.fee,
                    input_names: e.input_names.clone(),
                    max_valid_height: e.max_valid_height,
                })
                .collect()
        };

        if remaining.is_empty() {
            return removed;
        }

        // Phase 2: Re-validate remaining entries against post-reorg MDBX snapshot OUTSIDE write lock!
        // Recompute each surviving tx's effective `max_valid_height` from live post-reorg UTXO
        // `origin_page` values (never trusting stale pre-reorg bounds when a snapshot is available).
        let snap_res = store.read_snapshot();
        let mut invalid_ids: Vec<Digest> = Vec::new();
        let mut refreshed_bounds: Vec<(Digest, Option<u64>)> = Vec::new();
        for cand in remaining {
            if let Ok(ref snap) = snap_res {
                let mut all_inputs_live = true;
                for name in &cand.input_names {
                    if !matches!(snap.get_utxo(name), Ok(Some(_))) {
                        all_inputs_live = false;
                        break;
                    }
                }
                if !all_inputs_live {
                    invalid_ids.push(cand.tx_id);
                    continue;
                }
                match is_mempool_tx_valid_after_reorg(
                    &cand.raw_jam_bytes,
                    cand.fee,
                    next_candidate_height,
                    snap,
                ) {
                    Some(new_max_valid_height) => {
                        if new_max_valid_height != cand.max_valid_height {
                            refreshed_bounds.push((cand.tx_id, new_max_valid_height));
                        }
                    }
                    None => invalid_ids.push(cand.tx_id),
                }
            } else if cand
                .max_valid_height
                .is_some_and(|max_h| next_candidate_height > max_h)
            {
                invalid_ids.push(cand.tx_id);
            }
        }

        // Phase 3: Evict invalidated transactions and persist refreshed `max_valid_height` bounds
        // for surviving entries under brief write lock.
        if !invalid_ids.is_empty() || !refreshed_bounds.is_empty() {
            let mut g = self.inner.write();
            for id in invalid_ids {
                if g.remove(&id).is_some() {
                    removed += 1;
                }
            }
            for (id, new_max_valid_height) in refreshed_bounds {
                if let Some(entry) = g.entries.get_mut(&id) {
                    entry.max_valid_height = new_max_valid_height;
                }
            }
        }
        removed
    }

    /// O(N) zero-decode eviction of queued transactions whose `max_valid_height < next_candidate_height`.
    pub fn evict_expired_timelocks(&self, next_candidate_height: u64) -> usize {
        let mut g = self.inner.write();
        let expired: Vec<Digest> = g
            .entries
            .values()
            .filter(|e| {
                e.max_valid_height
                    .is_some_and(|max_h| next_candidate_height > max_h)
            })
            .map(|e| e.tx_id)
            .collect();
        let mut removed = 0usize;
        for id in expired {
            if g.remove(&id).is_some() {
                removed += 1;
            }
        }
        removed
    }

    fn on_block_committed_inner(
        &self,
        committed_tx_ids: &[Digest],
        spent_names: &[NoteName],
        new_tip_height: Option<u64>,
    ) -> usize {
        let mut g = self.inner.write();
        g.state_epoch = g.state_epoch.wrapping_add(1);
        let mut removed = 0usize;

        for tx_id in committed_tx_ids {
            if g.remove(tx_id).is_some() {
                removed += 1;
            }
        }
        for name in spent_names {
            if let Some(conflicting_id) = g.spent_by.get(name).copied() {
                if g.remove(&conflicting_id).is_some() {
                    removed += 1;
                }
            }
        }
        if let Some(tip_h) = new_tip_height {
            let next_candidate_height = tip_h.saturating_add(1);
            let expired: Vec<Digest> = g
                .entries
                .values()
                .filter(|e| {
                    e.max_valid_height
                        .is_some_and(|max_h| next_candidate_height > max_h)
                })
                .map(|e| e.tx_id)
                .collect();
            for id in expired {
                if g.remove(&id).is_some() {
                    removed += 1;
                }
            }
        }
        removed
    }

    /// Purge transactions older than `config.tx_ttl`.
    pub fn purge_expired(&self) -> usize {
        let now = Instant::now();
        let mut g = self.inner.write();
        let expired: Vec<Digest> = g
            .entries
            .values()
            .filter(|e| now.saturating_duration_since(e.admitted_at) >= self.config.tx_ttl)
            .map(|e| e.tx_id)
            .collect();
        let count = expired.len();
        for id in expired {
            let _ = g.remove(&id);
        }
        count
    }

    pub fn contains(&self, tx_id: &Digest) -> bool {
        self.inner.read().entries.contains_key(tx_id)
    }

    pub fn get(&self, tx_id: &Digest) -> Option<MempoolEntry> {
        self.inner.read().entries.get(tx_id).cloned()
    }

    pub fn all_tx_ids(&self) -> Vec<Digest> {
        self.inner
            .read()
            .priority
            .iter()
            .rev()
            .map(|k| k.tx_id)
            .collect()
    }

    pub fn stats(&self) -> MempoolStats {
        let g = self.inner.read();
        MempoolStats {
            tx_count: g.entries.len(),
            total_bytes: g.total_bytes,
            total_bits: g.total_bits,
            total_fees: g.total_fees,
            tracked_inputs: g.spent_by.len(),
        }
    }
}

/// Re-validate a queued mempool transaction against a post-reorg `MdbxReadSnapshot` at
/// `next_candidate_height` (checking live inputs, version phase, `min_fee`, `min`/`max`
/// timelocks, `014-aletheia` maturity, Bythos LMP gating, and output collisions).
///
/// Returns `Some(refreshed_max_valid_height)` when valid (recomputed from post-reorg live
/// UTXO `origin_page` values) or `None` if the transaction must be evicted.
fn is_mempool_tx_valid_after_reorg(
    raw_jam_bytes: &[u8],
    fee: u64,
    next_candidate_height: u64,
    snap: &MdbxReadSnapshot<'_>,
) -> Option<Option<u64>> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, raw_jam_bytes, CueBudget::MEMPOOL_TX, true).ok()?;
    let allow_v0 = next_candidate_height < V1_PHASE_HEIGHT;
    let allow_v1 = next_candidate_height >= V1_PHASE_HEIGHT;
    let raw_tx = if allow_v1 && is_validated_tx_v1_wrapper(&arena, root) {
        let (v1, _) = ValidatedTxV1::decode_raw_only(&arena, root).ok()?;
        RawTx::V1(v1)
    } else {
        RawTx::decode_noun_with_gates(&arena, root, allow_v0, allow_v1).ok()?
    };

    match raw_tx {
        RawTx::V1(v1) => {
            if next_candidate_height < V1_PHASE_HEIGHT {
                return None;
            }
            if v1.has_malleable_noncanonical() {
                return None;
            }
            let min_fee = v1.calculate_min_fee(next_candidate_height).ok()?;
            if fee < min_fee {
                return None;
            }
            let mut max_valid_height: Option<u64> = None;
            for (name, spend) in &v1.spends {
                if let Some(lmp) = spend.witness_lmp() {
                    if lmp.is_full() && next_candidate_height < BYTHOS_PHASE_HEIGHT {
                        return None;
                    }
                }
                let utxo = snap.get_utxo(name).ok()??;
                validate_spend_against_utxo(v1.id, &utxo, spend, next_candidate_height).ok()?;
                if let Some(lmp) = spend.witness_lmp() {
                    let origin = utxo.note.origin_page();
                    for prim in &lmp.spend_condition().0 {
                        if let LockPrimitive::Tim { rel, abs } = prim {
                            if let Some(amax) = abs.max {
                                max_valid_height = Some(
                                    max_valid_height.map_or(amax, |cur| cur.min(amax)),
                                );
                            }
                            if let Some(rmax) = rel.max {
                                let lim = origin.saturating_add(rmax);
                                max_valid_height = Some(
                                    max_valid_height.map_or(lim, |cur| cur.min(lim)),
                                );
                            }
                        }
                    }
                }
            }
            let outputs = v1.build_outputs(next_candidate_height).ok()?;
            for out in &outputs {
                if !matches!(snap.get_utxo(&out.name), Ok(None)) {
                    return None;
                }
            }
            Some(max_valid_height)
        }
        RawTx::V0(v0) => {
            if next_candidate_height >= V1_PHASE_HEIGHT {
                return None;
            }
            if !check_v0_timelock_range(&v0.timelock_range, next_candidate_height) {
                return None;
            }
            for (name, tx_note, _) in &v0.inputs {
                let utxo = snap.get_utxo(name).ok()??;
                let Note::V0(live_v0) = &utxo.note else {
                    return None;
                };
                if live_v0 != tx_note {
                    return None;
                }
            }
            let outputs = v0.build_outputs(next_candidate_height).ok()?;
            for out in &outputs {
                if !matches!(snap.get_utxo(&out.name), Ok(None)) {
                    return None;
                }
            }
            Some(Some(
                v0.timelock_range
                    .max
                    .map_or(V1_PHASE_HEIGHT - 1, |m| m.min(V1_PHASE_HEIGHT - 1)),
            ))
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use nockr_primitives::belt::Belt;
    use nockr_primitives::block::PuzzleKind;
    use nockr_primitives::cheetah::sign_affine;
    use nockr_primitives::constants::{MAX_BLOCK_SIZE_BITS, MAX_ZK_PROOF_SIZE_BITS};
    use nockr_primitives::jam::jam;
    use nockr_primitives::noun::NounArena;
    use nockr_primitives::tip5::Digest;
    use nockr_primitives::tx::{
        hash_cheetah_pubkey, BigNum, LegacySigEntry, LockMerkleProof, LockPrimitive, LockV0,
        MerkleProof, Note, NoteData, NoteName, NoteV0, NoteV1, PkhSigEntry, RawTxV0, RawTxV1,
        SeedV0, SeedV1, Source, SpendCondition, SpendV0, SpendV1, TimeLockIntent, TimeLockRange,
        Witness,
    };
    use nockr_storage::{
        BlockBundle, NockrStore, PuzzleAsertRecord, StorageConfig, StorageMode, StoredHeader,
        StoredUtxo,
    };

    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "nockr_mempool_audit_{tag}_{}_{}",
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_digest(seed: u64) -> Digest {
        Digest([
            Belt::from_reduced(seed),
            Belt::from_reduced(seed + 1),
            Belt::from_reduced(seed + 2),
            Belt::from_reduced(seed + 3),
            Belt::from_reduced(seed + 4),
        ])
    }

    fn seed_store(tag: &str, height: u64, utxos: Vec<StoredUtxo>) -> (TestDir, NockrStore) {
        let dir = TestDir::new(tag);
        let store = NockrStore::open(StorageConfig::new(&dir.0).with_mode(StorageMode::Archive))
            .expect("open store");
        let hdr = StoredHeader {
            height,
            version: if height >= V1_PHASE_HEIGHT { 1 } else { 0 },
            digest: test_digest(10_000 + height),
            parent: test_digest(9_999 + height),
            timestamp: 9_223_372_093_700_000_000,
            epoch_counter: 1,
            target: BigNum::from_u64(1000),
            accumulated_work: BigNum::from_u64(1000),
            puzzle_kind: PuzzleKind::Zk,
            tx_count: 0,
            tx_ids: Vec::new(),
            coinbase_total: 0,
            fee_total: 0,
            msg: Vec::new(),
        };
        store
            .commit_block(BlockBundle {
                header: hdr,
                raw_header_jam: vec![0],
                raw_pow_jam: None,
                raw_txs: Vec::new(),
                spent_names: Vec::new(),
                created_utxos: utxos,
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: true,
            })
            .expect("commit seed utxos");
        (dir, store)
    }

    fn jam_raw_tx_v1(v1: &RawTxV1) -> Vec<u8> {
        let mut arena = NounArena::new();
        let root = v1.encode_noun(&mut arena).expect("encode v1");
        jam(&arena, root).expect("jam v1").bytes
    }

    fn encode_raw_tx_v0_jam(v0: &RawTxV0) -> Vec<u8> {
        use nockr_primitives::tx::{encode_cheetah_point, encode_schnorr_sig};
        use nockr_primitives::zoon::{OrderedKey, ZTree};

        let mut arena = NounArena::new();
        let mut inputs_tree = ZTree::Empty;
        for (name, note, spend) in &v0.inputs {
            let k_n = name.encode_noun(&mut arena);
            let ok = OrderedKey::from_noun(&arena, k_n).expect("ok");

            let ver = arena.atom_u64(0);
            let orig = arena.atom_u64(note.origin_page);
            let tl = note.timelock.encode_noun(&mut arena);
            let head = arena.tuple(&[ver, orig, tl]);
            let nn = note.name.encode_noun(&mut arena);
            let sig = note.sig.encode_noun(&mut arena).expect("sig");
            let src = note.source.encode_noun(&mut arena);
            let assets = arena.atom_u64(note.assets);
            let note_n = arena.tuple(&[head, nn, sig, src, assets]);

            let spend_sig_n = match &spend.signature {
                None => arena.atom_u64(0),
                Some(entries) => {
                    let mut st = ZTree::Empty;
                    for e in entries {
                        let pk_n = encode_cheetah_point(&mut arena, &e.pubkey);
                        let eok = OrderedKey::from_noun(&arena, pk_n).expect("pk ok");
                        (st, _) = st.insert(&arena, eok, *e);
                    }
                    let m = st.encode_noun(&mut arena, &|a, e| {
                        let pk = encode_cheetah_point(a, &e.pubkey);
                        let sg = encode_schnorr_sig(a, &e.sig);
                        a.cell(pk, sg)
                    });
                    let z = arena.atom_u64(0);
                    arena.cell(z, m)
                }
            };
            let mut seeds_tree = ZTree::Empty;
            for s in &spend.seeds {
                let sn = s.encode_noun(&mut arena).expect("seed");
                let sok = OrderedKey::from_noun(&arena, sn).expect("seed ok");
                (seeds_tree, _) = seeds_tree.insert(&arena, sok, s.clone());
            }
            let seeds_n = seeds_tree
                .try_encode_noun(&mut arena, &mut |a, s| s.encode_noun(a))
                .expect("seeds_n");
            let fee_n = arena.atom_u64(spend.fee);
            let spend_n = arena.tuple(&[spend_sig_n, seeds_n, fee_n]);
            let inp_n = arena.cell(note_n, spend_n);
            let entry_n = arena.cell(k_n, inp_n);
            (inputs_tree, _) = inputs_tree.insert(&arena, ok, entry_n);
        }
        let inputs_n = inputs_tree.encode_noun(&mut arena, &|_, &id| id);
        let id_n = arena.encode_digest(&v0.id);
        let tl_n = v0.timelock_range.encode_noun(&mut arena);
        let fees_n = arena.atom_u64(v0.total_fees);
        let root = arena.tuple(&[id_n, inputs_n, tl_n, fees_n]);
        jam(&arena, root).expect("jam v0").bytes
    }

    fn build_signed_witness_tx(
        note: &NoteV1,
        sk: &[u32; 8],
        sc: SpendCondition,
        dest_lock_root: Digest,
        gift: u64,
        fee: u64,
        output_source: Option<Source>,
    ) -> RawTxV1 {
        let sc_hash = sc.hash_digest().expect("sc hash");
        let seed = SeedV1 {
            output_source,
            lock_root: dest_lock_root,
            note_data: NoteData::empty(),
            gift,
            parent_hash: note.hash_digest().expect("note hash"),
        };
        let placeholder_witness = Witness {
            lmp: LockMerkleProof::Stub {
                spend_condition: sc.clone(),
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            },
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 1,
        };
        let sig_hash = SpendV1::Witness {
            witness: placeholder_witness,
            seeds: vec![seed.clone()],
            fee,
        }
        .sig_hash()
        .expect("sig_hash");
        let (pubkey, sig) = sign_affine(sk, &sig_hash).expect("sign");
        let pkh = hash_cheetah_pubkey(&pubkey).expect("pkh");
        let witness = Witness {
            lmp: LockMerkleProof::Stub {
                spend_condition: sc,
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            },
            pkh: vec![PkhSigEntry { pkh, pubkey, sig }],
            hax: Vec::new(),
            tim: 0,
            leaf_count: 1,
        };
        let spend = SpendV1::Witness {
            witness,
            seeds: vec![seed],
            fee,
        };
        let mut raw = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(note.name, spend)],
        };
        raw.id = raw.compute_id().expect("tx id");
        raw
    }

    #[test]
    fn rejects_spoofed_spend_v1_legacy_and_accepts_valid_owner() {
        let owner_sk = [11u32, 22, 33, 44, 55, 66, 77, 88];
        let attacker_sk = [99u32, 88, 77, 66, 55, 44, 33, 22];
        let (owner_pk, _) = sign_affine(&owner_sk, &Digest::ZERO).expect("owner pk");
        let lock_v0 = LockV0 {
            m: 1,
            pubkeys: vec![owner_pk],
        };
        let src = Source {
            hash: test_digest(700),
            is_coinbase: false,
        };
        let tl = TimeLockIntent(None);
        let v0_note = NoteV0 {
            origin_page: 38_000,
            timelock: tl,
            name: NoteName::v0(&lock_v0, &src, &tl).expect("v0 name"),
            sig: lock_v0,
            source: src,
            assets: 50_000_000,
        };
        let v0_hash = v0_note.hash_digest().expect("v0 hash");
        let (_dir, store) = seed_store(
            "legacy_spoof",
            39_005,
            vec![StoredUtxo {
                name: v0_note.name,
                note: Note::V0(v0_note.clone()),
                created_height: 38_000,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let pool = Mempool::new(MempoolConfig::default());

        // Build SpendV1::Legacy signed by ATTACKER (valid Schnorr sig, but NOT in note_v0.sig!).
        let fee = 10_000_000u64;
        let seed = SeedV1 {
            output_source: None,
            lock_root: test_digest(801),
            note_data: NoteData::empty(),
            gift: v0_note.assets - fee,
            parent_hash: v0_hash,
        };
        let sig_hash = SpendV1::Legacy {
            signature: Vec::new(),
            signature_leaf_count: 1,
            seeds: vec![seed.clone()],
            fee,
        }
        .sig_hash()
        .expect("sig_hash");

        let (attacker_pk, attacker_sig) = sign_affine(&attacker_sk, &sig_hash).expect("atk sign");
        let mut spoofed_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                v0_note.name,
                SpendV1::Legacy {
                    signature: vec![LegacySigEntry {
                        pubkey: attacker_pk,
                        sig: attacker_sig,
                    }],
                    signature_leaf_count: 1,
                    seeds: vec![seed.clone()],
                    fee,
                },
            )],
        };
        spoofed_tx.id = spoofed_tx.compute_id().expect("spoofed id");
        let err = pool
            .admit_raw_tx(jam_raw_tx_v1(&spoofed_tx), 39_010, Some(&store))
            .expect_err("spoofed SpendV1::Legacy signed by wrong key MUST be rejected");
        assert!(
            matches!(err, MempoolError::Tx(TxError::LockFailed(_))),
            "expected LockFailed, got {err:?}"
        );
        assert_eq!(pool.stats().tx_count, 0);

        // Same spend signed by rightful owner MUST be admitted!
        let (owner_pk2, owner_sig) = sign_affine(&owner_sk, &sig_hash).expect("owner sign");
        let mut valid_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                v0_note.name,
                SpendV1::Legacy {
                    signature: vec![LegacySigEntry {
                        pubkey: owner_pk2,
                        sig: owner_sig,
                    }],
                    signature_leaf_count: 1,
                    seeds: vec![seed],
                    fee,
                },
            )],
        };
        valid_tx.id = valid_tx.compute_id().expect("valid id");
        let admitted = pool
            .admit_raw_tx(jam_raw_tx_v1(&valid_tx), 39_010, Some(&store))
            .expect("rightful owner SpendV1::Legacy must be admitted");
        assert_eq!(admitted.tx_id, valid_tx.id);
        assert_eq!(pool.stats().tx_count, 1);
    }

    #[test]
    fn evicts_expired_abs_max_and_rel_max_txs_on_block_committed() {
        let sk_a = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let sk_b = [2u32, 3, 4, 5, 6, 7, 8, 9];
        let (pk_a, _) = sign_affine(&sk_a, &Digest::ZERO).expect("pk_a");
        let (pk_b, _) = sign_affine(&sk_b, &Digest::ZERO).expect("pk_b");
        let pkh_a = hash_cheetah_pubkey(&pk_a).expect("pkh_a");
        let pkh_b = hash_cheetah_pubkey(&pk_b).expect("pkh_b");

        // Note A: expires after abs.max = 60_005!
        let sc_a = SpendCondition(vec![
            LockPrimitive::Pkh {
                m: 1,
                hashes: vec![pkh_a],
            },
            LockPrimitive::Tim {
                rel: TimeLockRange {
                    min: None,
                    max: None,
                },
                abs: TimeLockRange {
                    min: None,
                    max: Some(60_005),
                },
            },
        ]);
        let note_a = NoteV1 {
            origin_page: 59_000,
            name: NoteName::v1(
                sc_a.hash_digest().expect("sc_a"),
                &Source {
                    hash: test_digest(1001),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };

        // Note B: expires after rel.max = 100 (origin 60_000 -> max_valid_height = 60_100).
        let sc_b = SpendCondition(vec![
            LockPrimitive::Pkh {
                m: 1,
                hashes: vec![pkh_b],
            },
            LockPrimitive::Tim {
                rel: TimeLockRange {
                    min: None,
                    max: Some(100),
                },
                abs: TimeLockRange {
                    min: None,
                    max: None,
                },
            },
        ]);
        let note_b = NoteV1 {
            origin_page: 60_000,
            name: NoteName::v1(
                sc_b.hash_digest().expect("sc_b"),
                &Source {
                    hash: test_digest(1002),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };

        let (_dir, store) = seed_store(
            "timelock_evict",
            60_000,
            vec![
                StoredUtxo {
                    name: note_a.name,
                    note: Note::V1(note_a.clone()),
                    created_height: note_a.origin_page,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note_b.name,
                    note: Note::V1(note_b.clone()),
                    created_height: note_b.origin_page,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        let pool = Mempool::new(MempoolConfig::default());
        let fee = 10_000_000u64;
        let tx_a = build_signed_witness_tx(
            &note_a,
            &sk_a,
            sc_a,
            test_digest(2001),
            note_a.assets - fee,
            fee,
            None,
        );
        let tx_b = build_signed_witness_tx(
            &note_b,
            &sk_b,
            sc_b,
            test_digest(2002),
            note_b.assets - fee,
            fee,
            None,
        );

        let entry_a = pool
            .admit_raw_tx(jam_raw_tx_v1(&tx_a), 60_001, Some(&store))
            .expect("admit tx_a");
        let entry_b = pool
            .admit_raw_tx(jam_raw_tx_v1(&tx_b), 60_001, Some(&store))
            .expect("admit tx_b");
        assert_eq!(entry_a.max_valid_height, Some(60_005));
        assert_eq!(entry_b.max_valid_height, Some(60_100));
        assert_eq!(pool.stats().tx_count, 2);

        // Tip advances to 60_004 -> next candidate is 60_005 <= 60_005 -> neither evicted!
        assert_eq!(pool.on_block_committed_at_height(&[], &[], 60_004), 0);
        assert!(pool.contains(&tx_a.id));
        assert!(pool.contains(&tx_b.id));

        // Tip advances to 60_005 -> next candidate is 60_006 > 60_005 -> tx_a evicted, tx_b kept!
        assert_eq!(pool.on_block_committed_at_height(&[], &[], 60_005), 1);
        assert!(!pool.contains(&tx_a.id));
        assert!(pool.contains(&tx_b.id));

        // Tip advances to 60_100 -> next candidate is 60_101 > 60_100 -> tx_b evicted!
        assert_eq!(pool.on_block_committed_at_height(&[], &[], 60_100), 1);
        assert!(!pool.contains(&tx_b.id));
        assert_eq!(pool.stats().tx_count, 0);
    }

    #[test]
    fn rejects_empty_seeds_bad_output_source_and_existing_output() {
        let sk = [3u32, 4, 5, 6, 7, 8, 9, 10];
        let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("pk");
        let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
        let sc = SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh],
        }]);
        let note = NoteV1 {
            origin_page: 59_000,
            name: NoteName::v1(
                sc.hash_digest().expect("sc"),
                &Source {
                    hash: test_digest(3001),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let fee = 10_000_000u64;

        // 1. SeedV1.output_source mismatch -> rejected!
        let bad_os_tx = build_signed_witness_tx(
            &note,
            &sk,
            sc.clone(),
            test_digest(3002),
            note.assets - fee,
            fee,
            Some(Source {
                hash: test_digest(9_999),
                is_coinbase: false,
            }),
        );

        // 2. Output already exists in live UTXOs -> rejected!
        let valid_tx = build_signed_witness_tx(
            &note,
            &sk,
            sc.clone(),
            test_digest(3003),
            note.assets - fee,
            fee,
            None,
        );
        let pre_existing_out = valid_tx.build_outputs(60_001).expect("outputs")[0].clone();

        let (_dir, store) = seed_store(
            "mempool_c7_c8",
            60_000,
            vec![
                StoredUtxo {
                    name: note.name,
                    note: Note::V1(note.clone()),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: pre_existing_out.name,
                    note: Note::V1(pre_existing_out),
                    created_height: 59_999,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        let pool = Mempool::new(MempoolConfig::default());
        assert!(
            pool.admit_raw_tx(jam_raw_tx_v1(&bad_os_tx), 60_001, Some(&store))
                .is_err(),
            "SeedV1.output_source mismatch must be rejected"
        );
        assert!(
            pool.admit_raw_tx(jam_raw_tx_v1(&valid_tx), 60_001, Some(&store))
                .is_err(),
            "output-already-exists must be rejected"
        );

        // 3. Empty seeds (C8) -> rejected even without store!
        let empty_seeds_spend = SpendV1::Legacy {
            signature: Vec::new(),
            signature_leaf_count: 1,
            seeds: Vec::new(),
            fee: note.assets,
        };
        let mut empty_seeds_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(note.name, empty_seeds_spend)],
        };
        empty_seeds_tx.id = empty_seeds_tx.compute_id().expect("id");
        assert!(
            pool.admit_raw_tx(jam_raw_tx_v1(&empty_seeds_tx), 60_001, None)
                .is_err(),
            "empty spend.seeds() must be rejected"
        );
    }

    #[test]
    fn v0_admission_verifies_signatures_conservation_and_total_fees() {
        let sk = [15u32, 16, 17, 18, 19, 20, 21, 22];
        let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("pk");
        let lock = LockV0 {
            m: 1,
            pubkeys: vec![pk],
        };
        let src = Source {
            hash: test_digest(4001),
            is_coinbase: false,
        };
        let tl = TimeLockIntent(None);
        let note = NoteV0 {
            origin_page: 100,
            timelock: tl,
            name: NoteName::v0(&lock, &src, &tl).expect("name"),
            sig: lock.clone(),
            source: src,
            assets: 1_000_000,
        };
        let note_hash = note.hash_digest().expect("hash");
        let seed = SeedV0 {
            output_source: None,
            recipient: lock,
            timelock_intent: tl,
            gift: 900_000,
            parent_hash: note_hash,
        };
        let unsigned_spend = SpendV0 {
            signature: None,
            seeds: vec![seed],
            fee: 100_000,
        };
        let sig_hash = unsigned_spend.sig_hash().expect("sig_hash");
        let (pk2, sig) = sign_affine(&sk, &sig_hash).expect("sign");
        let signed_spend = SpendV0 {
            signature: Some(vec![LegacySigEntry { pubkey: pk2, sig }]),
            ..unsigned_spend
        };

        // 1. Inflated total_fees != sum(spend.fee) -> rejected!
        let mut inflated_fee_v0 = RawTxV0 {
            id: Digest::ZERO,
            inputs: vec![(note.name, note.clone(), signed_spend.clone())],
            timelock_range: TimeLockRange::default(),
            total_fees: 999_999,
        };
        inflated_fee_v0.id = inflated_fee_v0.compute_id().expect("id");

        // 2. Bad Schnorr signature (bit-flipped sig) -> rejected!
        let mut bad_sig = sig;
        bad_sig.chal[0] = Belt::from_reduced(bad_sig.chal[0].as_u64() ^ 1);
        let bad_sig_spend = SpendV0 {
            signature: Some(vec![LegacySigEntry {
                pubkey: pk2,
                sig: bad_sig,
            }]),
            ..signed_spend.clone()
        };
        let mut bad_sig_v0 = RawTxV0 {
            id: Digest::ZERO,
            inputs: vec![(note.name, note.clone(), bad_sig_spend)],
            timelock_range: TimeLockRange::default(),
            total_fees: 100_000,
        };
        bad_sig_v0.id = bad_sig_v0.compute_id().expect("id");

        // 3. Valid v0 tx -> admitted!
        let mut valid_v0 = RawTxV0 {
            id: Digest::ZERO,
            inputs: vec![(note.name, note.clone(), signed_spend)],
            timelock_range: TimeLockRange::default(),
            total_fees: 100_000,
        };
        valid_v0.id = valid_v0.compute_id().expect("id");

        let (_dir, store) = seed_store(
            "mempool_v0",
            200,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V0(note),
                created_height: 100,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let pool = Mempool::new(MempoolConfig::default());
        assert!(pool
            .admit_raw_tx(encode_raw_tx_v0_jam(&inflated_fee_v0), 201, Some(&store))
            .is_err());
        assert!(pool
            .admit_raw_tx(encode_raw_tx_v0_jam(&bad_sig_v0), 201, Some(&store))
            .is_err());
        let admitted = pool
            .admit_raw_tx(encode_raw_tx_v0_jam(&valid_v0), 201, Some(&store))
            .expect("valid v0 tx must be admitted");
        assert_eq!(admitted.tx_id, valid_v0.id);
    }

    fn make_bloated_note_data(leaf_count: u64) -> NoteData {
        use std::collections::BTreeMap;
        use nockr_primitives::tx::{tas, NoteDataValue};

        let mut arena = NounArena::new();
        let mut cur = arena.atom_u64(1);
        for i in 1..leaf_count {
            let leaf = arena.atom_u64(i + 1);
            cur = arena.cell(leaf, cur);
        }
        let jammed = jam(&arena, cur).expect("jam nd").bytes;
        let hashable_digest = arena
            .hashable_noun_digest(cur, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
            .expect("hash nd");
        let mut entries = BTreeMap::new();
        entries.insert(
            tas(b"pad"),
            NoteDataValue {
                jammed: jammed.into(),
                leaf_count,
                hashable_digest,
            },
        );
        NoteData { entries }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_signed_witness_tx_with_nd(
        note: &NoteV1,
        sk: &[u32; 8],
        sc: SpendCondition,
        dest_lock_root: Digest,
        gift: u64,
        fee: u64,
        note_data: NoteData,
    ) -> RawTxV1 {
        let sc_hash = sc.hash_digest().expect("sc hash");
        let seed = SeedV1 {
            output_source: None,
            lock_root: dest_lock_root,
            note_data,
            gift,
            parent_hash: note.hash_digest().expect("note hash"),
        };
        let placeholder_witness = Witness {
            lmp: LockMerkleProof::Stub {
                spend_condition: sc.clone(),
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            },
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 1,
        };
        let sig_hash = SpendV1::Witness {
            witness: placeholder_witness,
            seeds: vec![seed.clone()],
            fee,
        }
        .sig_hash()
        .expect("sig_hash");
        let (pubkey, sig) = sign_affine(sk, &sig_hash).expect("sign");
        let pkh = hash_cheetah_pubkey(&pubkey).expect("pkh");
        let witness = Witness {
            lmp: LockMerkleProof::Stub {
                spend_condition: sc,
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            },
            pkh: vec![PkhSigEntry { pkh, pubkey, sig }],
            hax: Vec::new(),
            tim: 0,
            leaf_count: 1,
        };
        let spend = SpendV1::Witness {
            witness,
            seeds: vec![seed],
            fee,
        };
        let mut raw = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(note.name, spend)],
        };
        raw.id = raw.compute_id().expect("tx id");
        raw
    }

    #[test]
    fn pass2a_4_default_max_single_tx_bits_and_atomic_rbf_and_capacity_eviction() {
        // 1. Default max_single_tx_bits reserves full ZK proof ceiling + 64k header headroom.
        assert_eq!(
            MempoolConfig::default().max_single_tx_bits,
            MAX_BLOCK_SIZE_BITS - MAX_ZK_PROOF_SIZE_BITS - 64_000
        );
        assert_eq!(MempoolConfig::default().max_single_tx_bits, 13_936_000);

        let sk1 = [71u32, 72, 73, 74, 75, 76, 77, 78];
        let sk2 = [81u32, 82, 83, 84, 85, 86, 87, 88];
        let sk3 = [91u32, 92, 93, 94, 95, 96, 97, 98];
        let mk_note = |sk: &[u32; 8], seed_id: u64, assets: u64| {
            let (pk, _) = sign_affine(sk, &Digest::ZERO).expect("pk");
            let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
            let sc = SpendCondition(vec![LockPrimitive::Pkh {
                m: 1,
                hashes: vec![pkh],
            }]);
            let note = NoteV1 {
                origin_page: 59_000,
                name: NoteName::v1(
                    sc.hash_digest().expect("sc"),
                    &Source {
                        hash: test_digest(seed_id),
                        is_coinbase: false,
                    },
                ),
                note_data: NoteData::empty(),
                assets,
            };
            (sc, note)
        };

        let (sc1, note1) = mk_note(&sk1, 5001, 500_000_000);
        let (sc2, note2) = mk_note(&sk2, 5002, 500_000_000);
        let (sc3, note3) = mk_note(&sk3, 5003, 500_000_000);

        let (_dir, store) = seed_store(
            "pass2a_4_atomic",
            60_000,
            vec![
                StoredUtxo {
                    name: note1.name,
                    note: Note::V1(note1.clone()),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note2.name,
                    note: Note::V1(note2.clone()),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note3.name,
                    note: Note::V1(note3.clone()),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        // --- Subtest A: Fee-rate-decreasing RBF MUST be rejected even with >= 1.25x+1 absolute fee! ---
        let tx_a = build_signed_witness_tx(
            &note1,
            &sk1,
            sc1.clone(),
            test_digest(6001),
            note1.assets - 40_000_000,
            40_000_000,
            None,
        );
        let jam_a = jam_raw_tx_v1(&tx_a);

        // Replacement A_bloated: fee = 60_000_000 (> 40M * 1.25 + 1 = 50_000_001),
        // but 400-leaf NoteData makes size > 2x larger -> STRICTLY LOWER fee-rate!
        let tx_a_bloated = build_signed_witness_tx_with_nd(
            &note1,
            &sk1,
            sc1.clone(),
            test_digest(6002),
            note1.assets - 60_000_000,
            60_000_000,
            make_bloated_note_data(400),
        );
        let jam_a_bloated = jam_raw_tx_v1(&tx_a_bloated);
        assert!(jam_a_bloated.len() * 2 > jam_a.len() * 3);

        let pool_rate = Mempool::new(MempoolConfig::default());
        let e_a = pool_rate
            .admit_raw_tx(jam_a.clone(), 60_001, Some(&store))
            .expect("admit tx_a");
        let err_rate = pool_rate
            .admit_raw_tx(jam_a_bloated, 60_001, Some(&store))
            .expect_err("fee-rate-decreasing RBF MUST be rejected");
        assert!(
            matches!(err_rate, MempoolError::InputConflict { .. }),
            "expected InputConflict on fee-rate decrease, got {err_rate:?}"
        );
        assert!(pool_rate.contains(&tx_a.id), "original tx_a must remain intact");

        // --- Subtest B: Failed RBF near capacity MUST NOT delete victim tx! ---
        // Victim A: fee 10_000_000 (compact). High-fee B: fee 200_000_000 (compact).
        // Replacement A_big: fee 30_000_000 (> 10M * 1.25 + 1 AND higher fee-rate than A),
        // slightly larger (100-leaf NoteData) so replacing A exceeds max_total_bytes, while
        // its fee-rate is STILL below High-fee B -> must fail PoolFull with Victim A STILL in pool!
        let tx_victim = build_signed_witness_tx(
            &note1,
            &sk1,
            sc1.clone(),
            test_digest(6010),
            note1.assets - 10_000_000,
            10_000_000,
            None,
        );
        let jam_victim = jam_raw_tx_v1(&tx_victim);

        let tx_high = build_signed_witness_tx(
            &note2,
            &sk2,
            sc2.clone(),
            test_digest(6011),
            note2.assets - 200_000_000,
            200_000_000,
            None,
        );
        let jam_high = jam_raw_tx_v1(&tx_high);

        let tx_rbf_bigger = build_signed_witness_tx_with_nd(
            &note1,
            &sk1,
            sc1.clone(),
            test_digest(6012),
            note1.assets - 50_000_000,
            50_000_000,
            make_bloated_note_data(60),
        );
        let jam_rbf_bigger = jam_raw_tx_v1(&tx_rbf_bigger);
        assert!(jam_rbf_bigger.len() > jam_victim.len() + 40);
        // Verify fee_rate(victim) < fee_rate(rbf_bigger) < fee_rate(high)!
        assert!(50_000_000u128 * (jam_victim.len() as u128) > 10_000_000u128 * (jam_rbf_bigger.len() as u128));
        assert!(50_000_000u128 * (jam_high.len() as u128) < 200_000_000u128 * (jam_rbf_bigger.len() as u128));

        let cap_bytes = jam_victim.len() + jam_high.len() + 20;
        let pool_rbf = Mempool::new(MempoolConfig {
            max_total_bytes: cap_bytes,
            ..Default::default()
        });
        pool_rbf
            .admit_raw_tx(jam_victim.clone(), 60_001, Some(&store))
            .expect("admit victim");
        pool_rbf
            .admit_raw_tx(jam_high.clone(), 60_001, Some(&store))
            .expect("admit high");
        assert_eq!(pool_rbf.stats().tx_count, 2);

        let err_rbf_cap = pool_rbf
            .admit_raw_tx(jam_rbf_bigger, 60_001, Some(&store))
            .expect_err("RBF exceeding byte budget against higher-rate peer MUST return PoolFull");
        assert!(matches!(err_rbf_cap, MempoolError::PoolFull));
        // CRITICAL: Victim A was NOT deleted!
        assert!(
            pool_rbf.contains(&tx_victim.id),
            "failed RBF near capacity MUST NOT delete victim tx"
        );
        assert!(pool_rbf.contains(&tx_high.id));
        assert_eq!(pool_rbf.stats().tx_count, 2);
        assert_eq!(pool_rbf.stats().total_bytes, jam_victim.len() + jam_high.len());

        // --- Subtest C: Failed large-tx capacity admission MUST NOT evict low-fee victims! ---
        // Low-fee C (note1, fee 10M, compact) + High-fee D (note2, fee 200M, compact).
        // Incoming Large L (note3, fee 60M, bloated so size > size(C) + 20, fee-rate beats C
        // but loses to D) -> cannot fit without evicting D, so MUST fail PoolFull AND leave C intact!
        let tx_large = build_signed_witness_tx_with_nd(
            &note3,
            &sk3,
            sc3,
            test_digest(6020),
            note3.assets - 60_000_000,
            60_000_000,
            make_bloated_note_data(60),
        );
        let jam_large = jam_raw_tx_v1(&tx_large);
        assert!(jam_large.len() > jam_victim.len() + 20);
        assert!(60_000_000u128 * (jam_victim.len() as u128) > 10_000_000u128 * (jam_large.len() as u128));
        assert!(60_000_000u128 * (jam_high.len() as u128) < 200_000_000u128 * (jam_large.len() as u128));

        let err_large = pool_rbf
            .admit_raw_tx(jam_large, 60_001, Some(&store))
            .expect_err("large tx unable to evict high-fee peer MUST return PoolFull");
        assert!(matches!(err_large, MempoolError::PoolFull));
        // CRITICAL: Low-fee victim C was NOT evicted!
        assert!(
            pool_rbf.contains(&tx_victim.id),
            "failed large-tx capacity admission MUST NOT evict low-fee victim"
        );
        assert!(pool_rbf.contains(&tx_high.id));
        assert_eq!(pool_rbf.stats().tx_count, 2);
        assert_eq!(pool_rbf.stats().total_bytes, jam_victim.len() + jam_high.len());

        // Sanity: valid compact RBF with strictly higher fee-rate & >= 1.25x+1 fee succeeds!
        let tx_a_good_rbf = build_signed_witness_tx(
            &note1,
            &sk1,
            sc1,
            test_digest(6030),
            note1.assets - 55_000_000,
            55_000_000,
            None,
        );
        let replaced = pool_rate
            .admit_raw_tx(jam_raw_tx_v1(&tx_a_good_rbf), 60_001, Some(&store))
            .expect("strictly higher fee-rate & >= 1.25x+1 fee RBF must succeed");
        assert_eq!(replaced.tx_id, tx_a_good_rbf.id);
        assert!(!pool_rate.contains(&e_a.tx_id));
        assert!(pool_rate.contains(&tx_a_good_rbf.id));
    }

    #[test]
    fn pass2a_4_on_reorg_purges_reverted_fork_utxos_and_immature_timelock_txs() {
        let sk1 = [101u32, 102, 103, 104, 105, 106, 107, 108];
        let sk2 = [111u32, 112, 113, 114, 115, 116, 117, 118];
        let sk3 = [121u32, 122, 123, 124, 125, 126, 127, 128];
        let (pk1, _) = sign_affine(&sk1, &Digest::ZERO).expect("pk1");
        let (pk2, _) = sign_affine(&sk2, &Digest::ZERO).expect("pk2");
        let (pk3, _) = sign_affine(&sk3, &Digest::ZERO).expect("pk3");
        let pkh1 = hash_cheetah_pubkey(&pk1).expect("pkh1");
        let pkh2 = hash_cheetah_pubkey(&pk2).expect("pkh2");
        let pkh3 = hash_cheetah_pubkey(&pk3).expect("pkh3");

        let sc_reverted = SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh1],
        }]);
        let sc_abs_min = SpendCondition(vec![
            LockPrimitive::Pkh {
                m: 1,
                hashes: vec![pkh2],
            },
            LockPrimitive::Tim {
                rel: TimeLockRange::default(),
                abs: TimeLockRange {
                    min: Some(60_010),
                    max: None,
                },
            },
        ]);
        let sc_survivor = SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh3],
        }]);

        let note_reverted = NoteV1 {
            origin_page: 60_005,
            name: NoteName::v1(
                sc_reverted.hash_digest().expect("sc1"),
                &Source {
                    hash: test_digest(7001),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let note_abs_min = NoteV1 {
            origin_page: 59_000,
            name: NoteName::v1(
                sc_abs_min.hash_digest().expect("sc2"),
                &Source {
                    hash: test_digest(7002),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let note_survivor = NoteV1 {
            origin_page: 59_000,
            name: NoteName::v1(
                sc_survivor.hash_digest().expect("sc3"),
                &Source {
                    hash: test_digest(7003),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };

        // Store BEFORE reorg at height 60_010 has all 3 notes.
        let (_dir_pre, store_pre) = seed_store(
            "reorg_pre",
            60_010,
            vec![
                StoredUtxo {
                    name: note_reverted.name,
                    note: Note::V1(note_reverted.clone()),
                    created_height: 60_005,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note_abs_min.name,
                    note: Note::V1(note_abs_min.clone()),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note_survivor.name,
                    note: Note::V1(note_survivor.clone()),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        let fee = 10_000_000u64;
        let tx_reverted = build_signed_witness_tx(
            &note_reverted,
            &sk1,
            sc_reverted,
            test_digest(7101),
            note_reverted.assets - fee,
            fee,
            None,
        );
        let tx_abs_min = build_signed_witness_tx(
            &note_abs_min,
            &sk2,
            sc_abs_min,
            test_digest(7102),
            note_abs_min.assets - fee,
            fee,
            None,
        );
        let tx_survivor = build_signed_witness_tx(
            &note_survivor,
            &sk3,
            sc_survivor,
            test_digest(7103),
            note_survivor.assets - fee,
            fee,
            None,
        );

        let pool = Mempool::new(MempoolConfig::default());
        pool.admit_raw_tx(jam_raw_tx_v1(&tx_reverted), 60_011, Some(&store_pre))
            .expect("admit tx_reverted");
        pool.admit_raw_tx(jam_raw_tx_v1(&tx_abs_min), 60_011, Some(&store_pre))
            .expect("admit tx_abs_min");
        pool.admit_raw_tx(jam_raw_tx_v1(&tx_survivor), 60_011, Some(&store_pre))
            .expect("admit tx_survivor");
        assert_eq!(pool.stats().tx_count, 3);

        // Post-reorg store at height 60_008 (next candidate height 60_009 < abs.min 60_010!):
        // `note_reverted` does NOT exist on the winning fork, while `note_abs_min` and
        // `note_survivor` still exist!
        let (_dir_post, store_post) = seed_store(
            "reorg_post",
            60_008,
            vec![
                StoredUtxo {
                    name: note_abs_min.name,
                    note: Note::V1(note_abs_min),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note_survivor.name,
                    note: Note::V1(note_survivor),
                    created_height: 59_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        let evicted = pool.on_reorg(
            &[note_reverted.name],
            &[],
            &[],
            60_008,
            &store_post,
        );
        assert_eq!(evicted, 2, "must evict reverted-fork spender AND newly-immature abs.min tx");
        assert!(!pool.contains(&tx_reverted.id));
        assert!(!pool.contains(&tx_abs_min.id));
        assert!(pool.contains(&tx_survivor.id));
        assert_eq!(pool.stats().tx_count, 1);
    }

    #[test]
    fn pass3a_low1_on_reorg_refreshes_max_valid_height_and_rbf_bump_saturates() {
        let sk1 = [201u32, 202, 203, 204, 205, 206, 207, 208];
        let sk2 = [211u32, 212, 213, 214, 215, 216, 217, 218];
        let (pk1, _) = sign_affine(&sk1, &Digest::ZERO).expect("pk1");
        let (pk2, _) = sign_affine(&sk2, &Digest::ZERO).expect("pk2");
        let pkh1 = hash_cheetah_pubkey(&pk1).expect("pkh1");
        let pkh2 = hash_cheetah_pubkey(&pk2).expect("pkh2");

        // Two notes with relative max timelock `rel.max = 10`.
        let sc_tighten = SpendCondition(vec![
            LockPrimitive::Pkh {
                m: 1,
                hashes: vec![pkh1],
            },
            LockPrimitive::Tim {
                rel: TimeLockRange {
                    min: None,
                    max: Some(10),
                },
                abs: TimeLockRange::default(),
            },
        ]);
        let sc_extend = SpendCondition(vec![
            LockPrimitive::Pkh {
                m: 1,
                hashes: vec![pkh2],
            },
            LockPrimitive::Tim {
                rel: TimeLockRange {
                    min: None,
                    max: Some(10),
                },
                abs: TimeLockRange::default(),
            },
        ]);

        // Pre-reorg:
        // - `note_tighten` mined at origin_page = 60_005 -> max_valid_height = 60_015
        // - `note_extend` mined at origin_page = 60_000 -> max_valid_height = 60_010
        let note_tighten_pre = NoteV1 {
            origin_page: 60_005,
            name: NoteName::v1(
                sc_tighten.hash_digest().expect("sc_tighten"),
                &Source {
                    hash: test_digest(8001),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let note_extend_pre = NoteV1 {
            origin_page: 60_000,
            name: NoteName::v1(
                sc_extend.hash_digest().expect("sc_extend"),
                &Source {
                    hash: test_digest(8002),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };

        let (_dir_pre, store_pre) = seed_store(
            "reorg_refresh_pre",
            60_009,
            vec![
                StoredUtxo {
                    name: note_tighten_pre.name,
                    note: Note::V1(note_tighten_pre.clone()),
                    created_height: 60_005,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note_extend_pre.name,
                    note: Note::V1(note_extend_pre.clone()),
                    created_height: 60_000,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        let fee = 10_000_000u64;
        let tx_tighten = build_signed_witness_tx(
            &note_tighten_pre,
            &sk1,
            sc_tighten.clone(),
            test_digest(8101),
            note_tighten_pre.assets - fee,
            fee,
            None,
        );
        let tx_extend = build_signed_witness_tx(
            &note_extend_pre,
            &sk2,
            sc_extend,
            test_digest(8102),
            note_extend_pre.assets - fee,
            fee,
            None,
        );

        let pool = Mempool::new(MempoolConfig {
            rbf_min_bump_percent: u64::MAX,
            ..MempoolConfig::default()
        });
        let e_tighten = pool
            .admit_raw_tx(jam_raw_tx_v1(&tx_tighten), 60_010, Some(&store_pre))
            .expect("admit tx_tighten");
        let e_extend = pool
            .admit_raw_tx(jam_raw_tx_v1(&tx_extend), 60_010, Some(&store_pre))
            .expect("admit tx_extend");
        assert_eq!(e_tighten.max_valid_height, Some(60_015));
        assert_eq!(e_extend.max_valid_height, Some(60_010));

        // Verify extreme `rbf_min_bump_percent = u64::MAX` saturates cleanly without overflow.
        let tx_rbf_attempt = build_signed_witness_tx(
            &note_tighten_pre,
            &sk1,
            sc_tighten,
            test_digest(8103),
            note_tighten_pre.assets - (fee + 5_000_000),
            fee + 5_000_000,
            None,
        );
        let rbf_err = pool
            .admit_raw_tx(jam_raw_tx_v1(&tx_rbf_attempt), 60_010, Some(&store_pre))
            .expect_err("u64::MAX bump percent must cleanly reject RBF without overflow");
        assert!(matches!(rbf_err, MempoolError::InputConflict { .. }));

        // Post-reorg at tip = 60_010 (next_candidate_height = 60_011):
        // - `note_tighten` shifted EARLIER to origin_page = 60_002 -> new max_valid_height = 60_012
        //   (still valid at 60_011, must refresh from 60_015 down to 60_012!)
        // - `note_extend` shifted LATER to origin_page = 60_004 -> new max_valid_height = 60_014
        //   (old cached max_valid_height = 60_010 < 60_011, yet valid on new fork! Must survive
        //    and refresh from 60_010 up to 60_014!)
        let mut note_tighten_post = note_tighten_pre;
        note_tighten_post.origin_page = 60_002;
        let mut note_extend_post = note_extend_pre;
        note_extend_post.origin_page = 60_004;

        let (_dir_post, store_post) = seed_store(
            "reorg_refresh_post",
            60_010,
            vec![
                StoredUtxo {
                    name: note_tighten_post.name,
                    note: Note::V1(note_tighten_post),
                    created_height: 60_002,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                StoredUtxo {
                    name: note_extend_post.name,
                    note: Note::V1(note_extend_post),
                    created_height: 60_004,
                    created_tx_id: None,
                    is_coinbase: false,
                },
            ],
        );

        let evicted = pool.on_reorg(&[], &[], &[], 60_010, &store_post);
        assert_eq!(evicted, 0, "both txs remain valid on post-reorg fork at height 60_011");

        let refreshed_tighten = pool.get(&tx_tighten.id).expect("tx_tighten survived");
        let refreshed_extend = pool.get(&tx_extend.id).expect("tx_extend survived");
        assert_eq!(
            refreshed_tighten.max_valid_height,
            Some(60_012),
            "on_reorg must tighten max_valid_height when input origin_page shifts earlier"
        );
        assert_eq!(
            refreshed_extend.max_valid_height,
            Some(60_014),
            "on_reorg must extend max_valid_height when input origin_page shifts later"
        );

        // Advancing tip to 60_012 (next_candidate_height = 60_013) must now evict `tx_tighten`
        // (max 60_012) while keeping `tx_extend` (max 60_014)!
        let expired = pool.on_block_committed_at_height(&[], &[], 60_012);
        assert_eq!(expired, 1);
        assert!(!pool.contains(&tx_tighten.id));
        assert!(pool.contains(&tx_extend.id));
    }

    #[test]
    fn rejects_superfluous_pkh_witness_max_sigs_per_tx_and_clamps_v0_expiry() {
        let sk1 = [11u32, 22, 33, 44, 55, 66, 77, 88];
        let sk2 = [12u32, 23, 34, 45, 56, 67, 78, 89];
        let (pk1, _) = sign_affine(&sk1, &Digest::ZERO).expect("pk1");
        let (pk2, _) = sign_affine(&sk2, &Digest::ZERO).expect("pk2");
        let pkh1 = hash_cheetah_pubkey(&pk1).expect("pkh1");
        let pkh2 = hash_cheetah_pubkey(&pk2).expect("pkh2");

        // 1. Superfluous `witness.pkh` on a `%tim`-only spend (no `%pkh` primitive) MUST be
        //    rejected as `PolicyRejected` before running signature verification!
        let tim_only_sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let tim_only_root = tim_only_sc.hash_digest().expect("tim_only_root");
        let tim_note = NoteV1 {
            origin_page: 60_000,
            name: NoteName::v1(
                tim_only_root,
                &Source {
                    hash: test_digest(9101),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let fee = 10_000_000u64;
        let seed_tim = SeedV1 {
            output_source: None,
            lock_root: test_digest(9102),
            note_data: NoteData::empty(),
            gift: tim_note.assets - fee,
            parent_hash: tim_note.hash_digest().expect("tim_note hash"),
        };
        let lmp_tim = LockMerkleProof::Full {
            spend_condition: tim_only_sc,
            axis: 1,
            proof: MerkleProof {
                root: tim_only_root,
                path: vec![],
            },
        };
        let sig_hash_tim = SpendV1::Witness {
            witness: Witness {
                lmp: lmp_tim.clone(),
                pkh: vec![],
                hax: vec![],
                tim: 0,
                leaf_count: 1,
            },
            seeds: vec![seed_tim.clone()],
            fee,
        }
        .sig_hash()
        .expect("sig_hash_tim");
        let (pk1_s, sig1_s) = sign_affine(&sk1, &sig_hash_tim).expect("sign tim");
        let mut superfluous_pkh_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                tim_note.name,
                SpendV1::Witness {
                    witness: Witness {
                        lmp: lmp_tim,
                        pkh: vec![PkhSigEntry {
                            pkh: pkh1,
                            pubkey: pk1_s,
                            sig: sig1_s,
                        }],
                        hax: vec![],
                        tim: 0,
                        leaf_count: 1,
                    },
                    seeds: vec![seed_tim],
                    fee,
                },
            )],
        };
        superfluous_pkh_tx.id = superfluous_pkh_tx.compute_id().expect("id");

        let pool_strict = Mempool::new(MempoolConfig {
            require_live_utxos: false,
            max_sigs_per_tx: 1,
            ..MempoolConfig::default()
        });
        let err_superfluous = pool_strict
            .admit_raw_tx(jam_raw_tx_v1(&superfluous_pkh_tx), 60_010, None)
            .expect_err("superfluous pkh witness on %tim-only spend must be policy-rejected");
        assert!(
            matches!(err_superfluous, MempoolError::PolicyRejected(_)),
            "expected PolicyRejected for superfluous pkh witness, got {err_superfluous:?}"
        );

        // 2. Transaction exceeding `max_sigs_per_tx` (2 sigs > limit 1) MUST be policy-rejected!
        let multisig_sc = SpendCondition(vec![LockPrimitive::Pkh {
            m: 2,
            hashes: vec![pkh1, pkh2],
        }]);
        let ms_root = multisig_sc.hash_digest().expect("ms_root");
        let ms_note = NoteV1 {
            origin_page: 60_000,
            name: NoteName::v1(
                ms_root,
                &Source {
                    hash: test_digest(9103),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let seed_ms = SeedV1 {
            output_source: None,
            lock_root: test_digest(9104),
            note_data: NoteData::empty(),
            gift: ms_note.assets - fee,
            parent_hash: ms_note.hash_digest().expect("ms_note hash"),
        };
        let lmp_ms = LockMerkleProof::Full {
            spend_condition: multisig_sc,
            axis: 1,
            proof: MerkleProof {
                root: ms_root,
                path: vec![],
            },
        };
        let sig_hash_ms = SpendV1::Witness {
            witness: Witness {
                lmp: lmp_ms.clone(),
                pkh: vec![],
                hax: vec![],
                tim: 0,
                leaf_count: 1,
            },
            seeds: vec![seed_ms.clone()],
            fee,
        }
        .sig_hash()
        .expect("sig_hash_ms");
        let (pk1_m, sig1_m) = sign_affine(&sk1, &sig_hash_ms).expect("sig1");
        let (pk2_m, sig2_m) = sign_affine(&sk2, &sig_hash_ms).expect("sig2");
        let mut two_sig_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                ms_note.name,
                SpendV1::Witness {
                    witness: Witness {
                        lmp: lmp_ms,
                        pkh: vec![
                            PkhSigEntry {
                                pkh: pkh1,
                                pubkey: pk1_m,
                                sig: sig1_m,
                            },
                            PkhSigEntry {
                                pkh: pkh2,
                                pubkey: pk2_m,
                                sig: sig2_m,
                            },
                        ],
                        hax: vec![],
                        tim: 0,
                        leaf_count: 1,
                    },
                    seeds: vec![seed_ms],
                    fee,
                },
            )],
        };
        two_sig_tx.id = two_sig_tx.compute_id().expect("id");
        let err_cap = pool_strict
            .admit_raw_tx(jam_raw_tx_v1(&two_sig_tx), 60_010, None)
            .expect_err("2-sig tx must be rejected when max_sigs_per_tx == 1");
        assert!(
            matches!(err_cap, MempoolError::PolicyRejected(_)),
            "expected PolicyRejected for max_sigs_per_tx cap, got {err_cap:?}"
        );

        // 3. `RawTx::V0` admitted pre-v1 MUST have `max_valid_height` clamped to
        //    `V1_PHASE_HEIGHT - 1` (38_999) and auto-evict when tip reaches 38_999!
        let lock_v0 = LockV0 {
            m: 1,
            pubkeys: vec![pk1],
        };
        let src_v0 = Source {
            hash: test_digest(9105),
            is_coinbase: false,
        };
        let tl = TimeLockIntent(None);
        let note_v0 = NoteV0 {
            origin_page: 100,
            timelock: tl,
            name: NoteName::v0(&lock_v0, &src_v0, &tl).expect("v0 name"),
            sig: lock_v0.clone(),
            source: src_v0,
            assets: 1_000_000,
        };
        let seed_v0 = SeedV0 {
            output_source: None,
            recipient: lock_v0,
            timelock_intent: tl,
            gift: 900_000,
            parent_hash: note_v0.hash_digest().expect("v0 hash"),
        };
        let unsigned_v0 = SpendV0 {
            signature: None,
            seeds: vec![seed_v0],
            fee: 100_000,
        };
        let sh_v0 = unsigned_v0.sig_hash().expect("sh_v0");
        let (pk_v0, sig_v0) = sign_affine(&sk1, &sh_v0).expect("sign v0");
        let mut raw_v0 = RawTxV0 {
            id: Digest::ZERO,
            inputs: vec![(
                note_v0.name,
                note_v0.clone(),
                SpendV0 {
                    signature: Some(vec![LegacySigEntry {
                        pubkey: pk_v0,
                        sig: sig_v0,
                    }]),
                    ..unsigned_v0
                },
            )],
            timelock_range: TimeLockRange::default(),
            total_fees: 100_000,
        };
        raw_v0.id = raw_v0.compute_id().expect("v0 id");

        let (_dir_v0, store_v0) = seed_store(
            "v0_expiry_clamp",
            200,
            vec![StoredUtxo {
                name: note_v0.name,
                note: Note::V0(note_v0),
                created_height: 100,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let pool_v0 = Mempool::new(MempoolConfig::default());
        let admitted_v0 = pool_v0
            .admit_raw_tx(encode_raw_tx_v0_jam(&raw_v0), 201, Some(&store_v0))
            .expect("admit valid v0 tx");
        assert_eq!(
            admitted_v0.max_valid_height,
            Some(V1_PHASE_HEIGHT - 1),
            "RawTx::V0 max_valid_height must be clamped to V1_PHASE_HEIGHT - 1"
        );
        let evicted_v0 = pool_v0.on_block_committed_at_height(&[], &[], V1_PHASE_HEIGHT - 1);
        assert_eq!(
            evicted_v0, 1,
            "v0 tx must be auto-evicted once tip reaches V1_PHASE_HEIGHT - 1"
        );
        assert!(!pool_v0.contains(&raw_v0.id));
    }

    #[test]
    fn mempool_enforces_s1_s2_s3_s6_hoon_compat_caps() {
        use nockr_primitives::tx::HaxPreimage;

        let make_hax_tx = |preimage_arena: &NounArena, pre_id: nockr_primitives::noun::NounId, fee: u64| {
            let pre_jam = jam(preimage_arena, pre_id).expect("jam preimage");
            let pre_hash = preimage_arena
                .hashable_noun_digest(pre_id, CueBudget::CONSENSUS_TX.max_logical_nodes)
                .expect("hash preimage");
            let sc = SpendCondition(vec![LockPrimitive::Hax {
                hashes: vec![pre_hash],
            }]);
            let sc_hash = sc.hash_digest().expect("sc hash");
            let src = Source {
                hash: test_digest(9501),
                is_coinbase: false,
            };
            let note = NoteV1 {
                origin_page: 54_500,
                name: NoteName::v1(sc_hash, &src),
                note_data: NoteData::empty(),
                assets: fee + 1_000_000,
            };
            let seed = SeedV1 {
                output_source: None,
                lock_root: test_digest(9502),
                note_data: NoteData::empty(),
                gift: 1_000_000,
                parent_hash: note.hash_digest().expect("note hash"),
            };
            let lmp = LockMerkleProof::Stub {
                spend_condition: sc,
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            };
            let mut tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    note.name,
                    SpendV1::Witness {
                        witness: Witness {
                            lmp,
                            pkh: Vec::new(),
                            hax: vec![HaxPreimage {
                                hash: pre_hash,
                                jammed: pre_jam.bytes.into(),
                                hashable_digest: pre_hash,
                            }],
                            tim: 0,
                            leaf_count: 1,
                        },
                        seeds: vec![seed],
                        fee,
                    },
                )],
            };
            tx.id = tx.compute_id().expect("tx id");
            let mut tx_arena = NounArena::new();
            let root = tx.encode_noun(&mut tx_arena).expect("encode tx");
            jam(&tx_arena, root).expect("jam tx")
        };

        let mut cfg = MempoolConfig::default();
        cfg.require_live_utxos = false;
        let pool = Mempool::new(cfg);

        // S1 & S3 depth envelope headroom: 65,520-deep bare tx (depth > 65,000 MEMPOOL_TX cap,
        // which would overflow upstream 65,536 when wrapped in `[%heard-tx raw-tx]`) MUST be
        // rejected at mempool wire depth cap!
        let mut s1_arena = NounArena::new();
        let zero = s1_arena.atom_u64(0);
        let mut deep = zero;
        for _ in 0..65_520 {
            deep = s1_arena.cell(zero, deep);
        }
        let s1_jam = make_hax_tx(&s1_arena, deep, 300_000_000);
        let s1_err = pool
            .admit_raw_tx(s1_jam.bytes, 55_001, None)
            .expect_err("S1/S3 narrow-window deep tx must be rejected by mempool");
        assert!(
            matches!(s1_err, MempoolError::Jam(_)),
            "expected Jam DepthExceeded for S1/S3 depth headroom, got {s1_err:?}"
        );

        // S2: default max_single_tx_bits strictly below Hoon heard-tx ~13,999,512 ceiling.
        assert_eq!(
            MempoolConfig::default().max_single_tx_bits,
            MAX_HOON_COMPAT_SINGLE_TX_BITS
        );
        assert!(MAX_HOON_COMPAT_SINGLE_TX_BITS < 13_999_512);

        // S3 encoded positions (> 999,000): construct a valid tx staying under per-hax (250k),
        // cumulative-hax (500k), and per-tx key-logical (1M) budgets via 2 HAX preimages
        // (110k cells each => 440k positions) + overwritten NoteData (285k cells => 570k
        // positions) => >1,000,000 total encoded positions while <13.936M bits!
        {
            use nockr_primitives::tx::{tas, NoteDataValue};
            use std::collections::BTreeMap;

            let mut s3_arena = NounArena::new();
            let z3 = s3_arena.atom_u64(0);
            let make_wide_chain = |arena: &mut NounArena, tag: u64, outer_n: usize, inner_n: usize| {
                let z = arena.atom_u64(0);
                let mut outer = z;
                for k in 0..outer_n {
                    let mut c = arena.atom_u64(tag * 100_000 + (k as u64) + 1);
                    for _ in 0..inner_n {
                        c = arena.cell(z, c);
                    }
                    outer = arena.cell(c, outer);
                }
                outer
            };
            // Each HAX preimage: 220 chains of 500 cells = 110,220 cells => 220,441 logical nodes (< 250k).
            let hax1 = make_wide_chain(&mut s3_arena, 1, 220, 500);
            let hax2 = make_wide_chain(&mut s3_arena, 2, 220, 500);
            // NoteData: 560 chains of 500 cells = 280,560 cells => 561,121 logical nodes (< 1M).
            let nd_big = make_wide_chain(&mut s3_arena, 3, 560, 500);

            let h1_jam = jam(&s3_arena, hax1).expect("jam hax1");
            let h1_hash = s3_arena
                .hashable_noun_digest(hax1, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
                .expect("hash hax1");
            let h2_jam = jam(&s3_arena, hax2).expect("jam hax2");
            let h2_hash = s3_arena
                .hashable_noun_digest(hax2, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
                .expect("hash hax2");
            let nd_jam = jam(&s3_arena, nd_big).expect("jam nd");
            let nd_hash = s3_arena
                .hashable_noun_digest(nd_big, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
                .expect("hash nd");
            let z_jam = jam(&s3_arena, z3).expect("jam 0");
            let z_hash = s3_arena
                .hashable_noun_digest(z3, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
                .expect("hash 0");

            let mut nd_entries = BTreeMap::new();
            nd_entries.insert(
                tas(b"x"),
                NoteDataValue {
                    jammed: nd_jam.bytes.into(),
                    leaf_count: 280_561,
                    hashable_digest: nd_hash,
                },
            );
            let mut z_entries = BTreeMap::new();
            z_entries.insert(
                tas(b"x"),
                NoteDataValue {
                    jammed: z_jam.bytes.into(),
                    leaf_count: 1,
                    hashable_digest: z_hash,
                },
            );

            let sc = SpendCondition(vec![LockPrimitive::Hax {
                hashes: vec![h1_hash, h2_hash],
            }]);
            let sc_hash = sc.hash_digest().expect("sc hash");
            let src = Source {
                hash: test_digest(9550),
                is_coinbase: false,
            };
            let fee = 3_000_000_000u64;
            let note = NoteV1 {
                origin_page: 54_500,
                name: NoteName::v1(sc_hash, &src),
                note_data: NoteData::empty(),
                assets: fee + 2_000_000,
            };
            let p_hash = note.hash_digest().expect("note hash");
            let shared_lr = test_digest(9551);
            let s1 = SeedV1 {
                output_source: None,
                lock_root: shared_lr,
                note_data: NoteData { entries: nd_entries },
                gift: 1_000_000,
                parent_hash: p_hash,
            };
            let s2 = SeedV1 {
                output_source: None,
                lock_root: shared_lr,
                note_data: NoteData { entries: z_entries },
                gift: 1_000_000,
                parent_hash: p_hash,
            };
            let lmp = LockMerkleProof::Stub {
                spend_condition: sc,
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            };
            let mut tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    note.name,
                    SpendV1::Witness {
                        witness: Witness {
                            lmp,
                            pkh: Vec::new(),
                            hax: vec![
                                HaxPreimage {
                                    hash: h1_hash,
                                    jammed: h1_jam.bytes.into(),
                                    hashable_digest: h1_hash,
                                },
                                HaxPreimage {
                                    hash: h2_hash,
                                    jammed: h2_jam.bytes.into(),
                                    hashable_digest: h2_hash,
                                },
                            ],
                            tim: 0,
                            leaf_count: 1,
                        },
                        seeds: vec![s1, s2],
                        fee,
                    },
                )],
            };
            tx.id = tx.compute_id().expect("tx id");
            let mut tx_arena = NounArena::new();
            let root = tx.encode_noun(&mut tx_arena).expect("encode s3 tx");
            let s3_jam = jam(&tx_arena, root).expect("jam s3 tx");
            assert!(
                s3_jam.encoded_positions > 1_000_000,
                "S3 vector must exceed Hoon NETWORK_CUE_MAX_NODES (1M), got {}",
                s3_jam.encoded_positions
            );
            assert!(
                (s3_jam.bit_len as u64) < MAX_HOON_COMPAT_SINGLE_TX_BITS,
                "S3 vector must fit under bit limit, got {} bits",
                s3_jam.bit_len
            );
            let s3_err = pool
                .admit_raw_tx(s3_jam.bytes, 55_001, None)
                .expect_err("S3 >999k-position tx must be rejected by mempool");
            assert!(
                matches!(s3_err, MempoolError::PolicyRejected(_)),
                "expected PolicyRejected for S3 encoded positions, got {s3_err:?}"
            );
        }

        // S6: 19-level shared binary DAG hax preimage (1,048,575 logical nodes > 250k mempool cap)
        //     MUST be rejected by mempool (while accepted by BlockValidator!).
        let mut s6_arena = NounArena::new();
        let mut dag = s6_arena.atom_u64(0);
        for _ in 0..19 {
            dag = s6_arena.cell(dag, dag);
        }
        let s6_jam = make_hax_tx(&s6_arena, dag, 2_500_000_000);
        let s6_err = pool
            .admit_raw_tx(s6_jam.bytes, 55_001, None)
            .expect_err("S6 >250k logical-node DAG tx must be rejected by mempool policy");
        assert!(
            matches!(s6_err, MempoolError::Tx(_)),
            "expected Tx error for S6 mempool policy, got {s6_err:?}"
        );

        // Variant payload claiming an already-mempooled tx_id MUST NOT return AlreadyKnown (Ack).
        let mut ok_arena = NounArena::new();
        let ok_pre = ok_arena.atom_u64(42);
        let ok_jam = make_hax_tx(&ok_arena, ok_pre, 10_000_000);
        let admitted = pool
            .admit_raw_tx(ok_jam.bytes.clone(), 55_001, None)
            .expect("admit valid baseline hax tx");
        assert!(matches!(
            pool.admit_raw_tx(ok_jam.bytes.clone(), 55_001, None),
            Err(MempoolError::AlreadyKnown(id)) if id == admitted.tx_id
        ));
        // Mutate the preimage (same declared tx_id, different body) -> MUST NOT return AlreadyKnown!
        let mut var_arena = NounArena::new();
        let var_root = cue_with_budget(&mut var_arena, &ok_jam.bytes, CueBudget::MEMPOOL_TX, true)
            .expect("cue baseline");
        let mut var_tx = RawTxV1::decode_noun(&var_arena, var_root).expect("decode baseline");
        if let SpendV1::Witness { ref mut witness, .. } = var_tx.spends[0].1 {
            witness.tim = 99;
        }
        let mut enc_var = NounArena::new();
        let var_enc_root = var_tx.encode_noun(&mut enc_var).expect("encode variant");
        let var_jam = jam(&enc_var, var_enc_root).expect("jam variant").bytes;
        let var_err = pool
            .admit_raw_tx(var_jam, 55_001, None)
            .expect_err("variant payload with same declared tx_id must be rejected");
        assert!(
            matches!(var_err, MempoolError::Tx(TxError::Malformed(_))),
            "forged body with invalid tim must fail punitively with Malformed, got {var_err:?}"
        );
        // Structurally valid forged body (fee bumped without recomputing tx_id) must fail
        // punitively with `TxIdMismatch` (not `AlreadyKnown` and not `VariantPayload`).
        let mut forged_tx = RawTxV1::decode_noun(&var_arena, var_root).expect("decode baseline");
        if let SpendV1::Witness { ref mut fee, .. } = forged_tx.spends[0].1 {
            *fee += 1;
        }
        let mut enc_forged = NounArena::new();
        let forged_root = forged_tx.encode_noun(&mut enc_forged).expect("encode forged");
        let forged_jam = jam(&enc_forged, forged_root).expect("jam forged").bytes;
        let forged_err = pool
            .admit_raw_tx(forged_jam, 55_001, None)
            .expect_err("forged body claiming known tx_id must be rejected");
        assert!(
            matches!(forged_err, MempoolError::Tx(TxError::TxIdMismatch { .. })),
            "structurally valid forged body claiming known tx_id must fail with TxIdMismatch, got {forged_err:?}"
        );
    }

    #[test]
    fn mempool_malleable_policy_non_punitive_variants_and_zero_schnorr_shrinking() {
        use nockr_primitives::constants::FUND_NOTE_FIRSTNAME;
        use nockr_primitives::tx::hash_seeds_v1;

        let tim_sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let tim_root = tim_sc.hash_digest().expect("tim root");
        let lmp = LockMerkleProof::Full {
            spend_condition: tim_sc.clone(),
            axis: 1,
            proof: MerkleProof {
                root: tim_root,
                path: Vec::new(),
            },
        };
        let mut wit = Witness {
            lmp,
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 0,
        };
        wit.leaf_count = wit.compute_leaf_count().expect("leaf count");

        let fee = 1_000_000u64;
        let note_name = NoteName {
            first: NoteName::v1_first_from_lock_root(tim_root),
            last: test_digest(88_001),
        };
        let s0 = SeedV1 {
            output_source: None,
            lock_root: test_digest(88_002),
            note_data: NoteData::empty(),
            gift: 5_000_000,
            parent_hash: test_digest(88_003),
        };
        let src = Source {
            hash: hash_seeds_v1(std::slice::from_ref(&s0), false).expect("src hash"),
            is_coinbase: false,
        };
        let s1 = SeedV1 {
            output_source: Some(src),
            ..s0.clone()
        };

        let mut small_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                note_name,
                SpendV1::Witness {
                    witness: wit.clone(),
                    seeds: vec![s0.clone()],
                    fee,
                },
            )],
        };
        small_tx.id = small_tx.compute_id().expect("small id");
        let mut bloated_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                note_name,
                SpendV1::Witness {
                    witness: wit,
                    seeds: vec![s1],
                    fee,
                },
            )],
        };
        bloated_tx.id = bloated_tx.compute_id().expect("bloated id");
        assert_eq!(small_tx.id, bloated_tx.id);

        let small_jam = jam_raw_tx_v1(&small_tx);
        let bloated_jam = jam_raw_tx_v1(&bloated_tx);
        assert!(small_jam.len() < bloated_jam.len());

        let pool = Mempool::new(MempoolConfig {
            require_live_utxos: false,
            ..MempoolConfig::default()
        });

        // 1. Fresh mempool admission rejects bloated unsigned tx with non-punitive PolicyRejected.
        let err = pool
            .admit_raw_tx(bloated_jam.clone(), 60_001, None)
            .expect_err("bloated unsigned tx must be rejected by mempool policy");
        assert!(
            matches!(err, MempoolError::PolicyRejected(_)),
            "expected PolicyRejected, got {err:?}"
        );

        // 2. Fund-note stub with axis != 1 is also rejected with non-punitive PolicyRejected.
        let fund_name = NoteName {
            first: *FUND_NOTE_FIRSTNAME,
            last: test_digest(88_010),
        };
        for bad_axis in [0u64, 99u64] {
            let mut fw = Witness {
                lmp: LockMerkleProof::Stub {
                    spend_condition: tim_sc.clone(),
                    axis: bad_axis,
                    proof: MerkleProof {
                        root: Digest::ZERO,
                        path: Vec::new(),
                    },
                },
                pkh: Vec::new(),
                hax: Vec::new(),
                tim: 0,
                leaf_count: 0,
            };
            fw.leaf_count = fw.compute_leaf_count().expect("fw leaves");
            let mut fund_tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    fund_name,
                    SpendV1::Witness {
                        witness: fw,
                        seeds: vec![s0.clone()],
                        fee,
                    },
                )],
            };
            fund_tx.id = fund_tx.compute_id().expect("fund id");
            let ferr = pool
                .admit_raw_tx(jam_raw_tx_v1(&fund_tx), 60_001, None)
                .expect_err("non-canonical fund stub axis must be rejected");
            assert!(matches!(ferr, MempoolError::PolicyRejected(_)));
        }

        // 3. Admit small_tx cleanly; relaying bloated_tx afterwards yields non-punitive
        //    VariantPayload (neither AlreadyKnown nor punitive TxError::Malformed).
        let admitted = pool
            .admit_raw_tx(small_jam.clone(), 60_001, None)
            .expect("admit canonical small_tx");
        let var_err = pool
            .admit_raw_tx(bloated_jam.clone(), 60_001, None)
            .expect_err("bloated variant for known canonical tx must not replace");
        assert!(
            matches!(var_err, MempoolError::VariantPayload(id) if id == small_tx.id),
            "expected non-punitive VariantPayload, got {var_err:?}"
        );
        assert_eq!(
            pool.get(&small_tx.id).expect("stored").raw_jam_bytes,
            small_jam
        );

        // 4. Pre-existing non-canonical stored entry shrinks monotonically in place to small_tx
        //    with zero signature re-verification when small_tx arrives!
        let legacy_pool = Mempool::new(MempoolConfig {
            require_live_utxos: false,
            ..MempoolConfig::default()
        });
        let bloated_bits = {
            let mut a = NounArena::new();
            let r = bloated_tx.encode_noun(&mut a).expect("encode");
            jam(&a, r).expect("jam").bit_len as u64
        };
        {
            let mut g = legacy_pool.inner.write();
            g.insert_with_malleable(
                MempoolEntry {
                    tx_id: bloated_tx.id,
                    raw_jam_bytes: bloated_jam.clone(),
                    size_bits: bloated_bits,
                    fee,
                    input_names: vec![note_name],
                    sigs_verified: 0,
                    max_valid_height: None,
                    admitted_at: Instant::now(),
                },
                true,
            );
        }
        let shrunk = legacy_pool
            .admit_raw_tx(small_jam.clone(), 60_001, None)
            .expect("smaller canonical variant must monotonically shrink stored entry");
        assert_eq!(shrunk.raw_jam_bytes, small_jam);
        assert_eq!(shrunk.size_bits, admitted.size_bits);
        assert!(shrunk.size_bits < bloated_bits);
        let stored_after = legacy_pool.get(&small_tx.id).expect("stored after shrink");
        assert_eq!(stored_after.raw_jam_bytes, small_jam);
        assert_eq!(legacy_pool.stats().total_bytes, small_jam.len());
        assert_eq!(legacy_pool.stats().total_bits, admitted.size_bits);
        // Once canonical, subsequent bloated relay returns non-punitive VariantPayload.
        assert!(matches!(
            legacy_pool.admit_raw_tx(bloated_jam, 60_001, None),
            Err(MempoolError::VariantPayload(id)) if id == small_tx.id
        ));
    }

    #[test]
    fn mempool_rejects_superfluous_and_mismatched_witness_hax_entries() {
        use nockr_primitives::tx::HaxPreimage;
        let mut pre_arena = NounArena::new();
        let pre1_id = pre_arena.atom_u64(42);
        let pre1_jam = jam(&pre_arena, pre1_id).expect("jam pre1").bytes;
        let pre1_hash = pre_arena
            .hashable_noun_digest(pre1_id, CueBudget::CONSENSUS_TX.max_logical_nodes)
            .expect("hash pre1");

        let pre2_id = pre_arena.atom_u64(99);
        let pre2_jam = jam(&pre_arena, pre2_id).expect("jam pre2").bytes;
        let pre2_hash = pre_arena
            .hashable_noun_digest(pre2_id, CueBudget::CONSENSUS_TX.max_logical_nodes)
            .expect("hash pre2");

        let build_tx = |sc: SpendCondition, hax: Vec<HaxPreimage>| -> Vec<u8> {
            let fee = 10_000_000u64;
            let sc_hash = sc.hash_digest().expect("sc hash");
            let src = Source {
                hash: test_digest(9601),
                is_coinbase: false,
            };
            let note = NoteV1 {
                origin_page: 54_500,
                name: NoteName::v1(sc_hash, &src),
                note_data: NoteData::empty(),
                assets: fee + 1_000_000,
            };
            let seed = SeedV1 {
                output_source: None,
                lock_root: test_digest(9602),
                note_data: NoteData::empty(),
                gift: 1_000_000,
                parent_hash: note.hash_digest().expect("note hash"),
            };
            let lmp = LockMerkleProof::Stub {
                spend_condition: sc,
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            };
            let mut witness = Witness {
                lmp,
                pkh: Vec::new(),
                hax,
                tim: 0,
                leaf_count: 0,
            };
            witness.leaf_count = witness.compute_leaf_count().expect("leaf count");
            let mut tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    note.name,
                    SpendV1::Witness {
                        witness,
                        seeds: vec![seed],
                        fee,
                    },
                )],
            };
            tx.id = tx.compute_id().expect("tx id");
            let mut tx_arena = NounArena::new();
            let root = tx.encode_noun(&mut tx_arena).expect("encode tx");
            jam(&tx_arena, root).expect("jam tx").bytes
        };

        let pool = Mempool::new(MempoolConfig {
            require_live_utxos: false,
            ..MempoolConfig::default()
        });

        // 1. Pure `%tim` spend carrying a superfluous `witness.hax` entry must be rejected.
        let tim_sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let tx_superfluous_tim = build_tx(
            tim_sc,
            vec![HaxPreimage {
                hash: pre1_hash,
                jammed: pre1_jam.clone().into(),
                hashable_digest: pre1_hash,
            }],
        );
        let err1 = pool
            .admit_raw_tx(tx_superfluous_tim, 60_001, None)
            .expect_err("superfluous witness.hax on %tim spend must be rejected");
        assert!(matches!(err1, MempoolError::PolicyRejected(_)));

        // 2. `%hax` spend carrying an extra unreferenced `witness.hax` entry must be rejected.
        let hax_sc = SpendCondition(vec![LockPrimitive::Hax {
            hashes: vec![pre1_hash],
        }]);
        let tx_extra_hax = build_tx(
            hax_sc.clone(),
            vec![
                HaxPreimage {
                    hash: pre1_hash,
                    jammed: pre1_jam.clone().into(),
                    hashable_digest: pre1_hash,
                },
                HaxPreimage {
                    hash: pre2_hash,
                    jammed: pre2_jam.clone().into(),
                    hashable_digest: pre2_hash,
                },
            ],
        );
        let err2 = pool
            .admit_raw_tx(tx_extra_hax, 60_001, None)
            .expect_err("unreferenced witness.hax entry on %hax spend must be rejected");
        assert!(matches!(err2, MempoolError::PolicyRejected(_)));

        // 3. `%hax` spend with mismatched preimage digest must be rejected by policy.
        let tx_mismatched_hax = build_tx(
            hax_sc.clone(),
            vec![HaxPreimage {
                hash: pre1_hash,
                jammed: pre2_jam.into(),
                hashable_digest: pre2_hash,
            }],
        );
        let err3 = pool
            .admit_raw_tx(tx_mismatched_hax, 60_001, None)
            .expect_err("mismatched witness.hax preimage must be rejected");
        assert!(matches!(err3, MempoolError::PolicyRejected(_)));

        // 4. Valid `%hax` spend with exact referenced matching preimage must be admitted.
        let tx_valid_hax = build_tx(
            hax_sc,
            vec![HaxPreimage {
                hash: pre1_hash,
                jammed: pre1_jam.into(),
                hashable_digest: pre1_hash,
            }],
        );
        pool.admit_raw_tx(tx_valid_hax, 60_001, None)
            .expect("valid referenced matching witness.hax must be admitted");
    }
}
