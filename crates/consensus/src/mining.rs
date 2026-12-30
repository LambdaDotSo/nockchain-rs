//! Mainnet-parity ZK-PoW & AI-PoW candidate block template builder (`CandidateBlockBuilder`),
//! Hoon-compatible `%mine-zk` / `%mine-ai` effect noun encoders, `[%command ...]` miner poke
//! decoders, and canonical solved-block assembly.
//!
//! Designed with zero dependency on `nockr-mempool` (accepting [`CandidateTxInput`] slices),
//! `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`, and zero consensus changes.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use nockr_primitives::belt::Belt;
use nockr_primitives::block::{BlockError, CoinbaseSplit, Page, PowArtifact, PuzzleKind};
use nockr_primitives::constants::{
    block_emission_nicks, required_zk_proof_version, AI_POW_MAX_ATOM_BYTES, ASERT_PHASE_HEIGHT,
    BYTHOS_PHASE_HEIGHT, LOGOS_DUAL_PUZZLE_HEIGHT, MAX_BLOCK_ID_SIZE_BITS, MAX_BLOCK_SIZE_BITS,
    MAX_COINBASE_SPLIT, MAX_HOON_COMPAT_SINGLE_TX_BITS, MAX_HOON_COMPAT_TX_ENCODED_POSITIONS,
    MAX_ZK_PROOF_SIZE_BITS, POW_LEN, PROTOCOL_FUND_ADDRESS, V1_PHASE_HEIGHT,
};
use nockr_primitives::jam::{blake3_jam, cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::{NounArena, NounError, NounId, DEFAULT_MAX_LOGICAL_NODES};
use nockr_primitives::tip5::{hash_leaf_belt, hash_pair, Digest};
use nockr_primitives::tx::{BigNum, Note, NoteName, NoteV1, RawTx, ValidatedTxV1};
use nockr_primitives::zoon::{OrderedKey, ZTree};
use nockr_storage::{MdbxReadSnapshot, NockrStore, StoredUtxo};
use num_bigint::BigUint;
use tracing::debug;

use crate::ai_pow::target_to_le_32_saturating;
use crate::asert::{
    active_asert_anchor, block_work_at, compute_asert_target, compute_legacy_epoch_target,
    expected_legacy_epoch_counter, median_time_past, resets_dual_puzzle_state,
};
use crate::error::ConsensusError;
use crate::validator::{validate_spend_against_utxo, validate_v1_seed_output_sources};

/// Exact `%mine-ai` candidate version atom (`AI_POW_MINE_CANDIDATE_VERSION = 4`).
pub const AI_POW_MINE_CANDIDATE_VERSION: u64 = 4;

/// Proof headroom reserved for AI-PoW templates (`1_200_000 * 8 = 9_600_000` bits) so full
/// MoE AI-PoW proofs (up to `1 MiB` nonce + `150 KB` compact certificate) never
/// cause `OversizedBlock` after mining under a saturated mempool!
pub const AI_POW_TEMPLATE_PROOF_RESERVE_BITS: u64 = 1_200_000 * 8;

/// Conservative per-transaction header `tx_ids` `z-set` bit overhead estimate used during
/// greedy transaction selection before the exact final `compute_size_without_txs` check.
const ESTIMATED_TX_ID_HEADER_BITS: u64 = 512;

/// Operator/miner configuration for candidate block production.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MiningConfig {
    /// Whether mining template generation and effect emission are active.
    pub enabled: bool,
    /// Coinbase payout shares: `(v1_lock_root_pkh, relative_weight)`.
    /// Single-recipient mining uses `vec![(pkh, 1)]` (or weight `100`).
    /// Must be non-empty (`1..=MAX_COINBASE_SPLIT`) with positive weights and MUST NOT
    /// contain `PROTOCOL_FUND_ADDRESS` when mining post-Aletheia blocks.
    pub mining_shares: Vec<(Digest, u64)>,
    /// Build and emit `%mine-zk` templates for ZK-PoW miners (default `true`).
    pub enable_zk: bool,
    /// Build and emit `%mine-ai` templates for AI-PoW miners post-Logos (default `true`).
    pub enable_ai: bool,
}

impl Default for MiningConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mining_shares: Vec::new(),
            enable_zk: true,
            enable_ai: true,
        }
    }
}

impl MiningConfig {
    /// Validate that payout shares obey Nockchain `validate:shares:v1` + `014-aletheia` rules.
    pub fn validate_shares(&self, height: u64) -> Result<(), ConsensusError> {
        validate_mining_shares(&self.mining_shares, height)
    }
}

/// Validate a slice of v1 mining shares `(lock_root_pkh, relative_weight)`.
pub fn validate_mining_shares(
    shares: &[(Digest, u64)],
    height: u64,
) -> Result<(), ConsensusError> {
    if shares.is_empty() {
        return Err(ConsensusError::InvalidCoinbase {
            height,
            reason: "mining_shares must not be empty".into(),
        });
    }
    if shares.len() > MAX_COINBASE_SPLIT {
        return Err(ConsensusError::InvalidCoinbase {
            height,
            reason: format!(
                "mining_shares has {} entries > max {MAX_COINBASE_SPLIT}",
                shares.len()
            ),
        });
    }
    let fund_addr = *PROTOCOL_FUND_ADDRESS;
    let mut seen: HashSet<Digest> = HashSet::with_capacity(shares.len());
    for &(pkh, weight) in shares {
        if weight == 0 {
            return Err(ConsensusError::InvalidCoinbase {
                height,
                reason: "mining share weight must be nonzero".into(),
            });
        }
        if !seen.insert(pkh) {
            return Err(ConsensusError::InvalidCoinbase {
                height,
                reason: format!("duplicate mining share lock root {pkh}"),
            });
        }
        if height >= ASERT_PHASE_HEIGHT && pkh == fund_addr {
            return Err(ConsensusError::InvalidCoinbase {
                height,
                reason: "mining_shares must not include PROTOCOL_FUND_ADDRESS".into(),
            });
        }
    }
    Ok(())
}

/// Pre-validated mempool transaction summary passed into [`CandidateBlockBuilder::build_template`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateTxInput {
    pub tx_id: Digest,
    pub fee: u64,
    pub size_bits: u64,
    pub raw_jam: Vec<u8>,
}

/// Ready-to-mine candidate block template for either ZK-PoW or AI-PoW.
#[derive(Clone, Debug)]
pub struct BlockTemplate {
    pub puzzle_kind: PuzzleKind,
    /// Exact mainnet-valid unsigned candidate `Page` (`pow: None`).
    pub page: Page,
    /// Canonical `page.block_commitment()` (5-belt Tip5 digest).
    pub block_commitment: Digest,
    /// Exact 32-byte `BLAKE3(jam(block_commitment))` for AI-PoW.
    pub ai_pow_commit_32: [u8; 32],
    /// Saturating 32-byte little-endian difficulty target (`target_to_le_32_saturating`).
    pub target_le_32: [u8; 32],
    /// Required PoW puzzle length (`POW_LEN = 64`).
    pub pow_len: u64,
    /// Selected `(tx_id, raw_tx_jam)` pairs committed in `page.tx_ids`.
    pub txs: Vec<(Digest, Vec<u8>)>,
    /// Total transaction fees included in `page.coinbase`.
    pub total_fees: u64,
    /// Exact sum of canonical jammed transaction sizes in bits (`sum(tx.size_bits)`).
    pub txs_size_bits: u64,
    /// Exact candidate block size in bits (`compute_size_without_txs + txs_size_bits`),
    /// guaranteed `<= MAX_BLOCK_SIZE_BITS`.
    pub block_size_bits: u64,
    /// Unique template identifier (`== block_commitment`).
    pub template_id: Digest,
}

/// Decoded miner command from private gRPC `NockAppService::Poke`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MinerPoke {
    /// `[%command %pow %dumb-zkpow prf dig bc nonce]`
    SubmitZkPow {
        block_commitment: Digest,
        pow_jam: Vec<u8>,
        nonce: Option<Digest>,
    },
    /// `[%command %pow %ai-pow nonce cert]`
    SubmitAiPow {
        /// Optional 5-belt block commitment if provided out-of-band.
        block_commitment: Option<Digest>,
        /// Optional 32-byte `BLAKE3(jam(block_commitment))` extracted from the AI-PoW artifact.
        ai_pow_commit_32: Option<[u8; 32]>,
        /// Canonical jammed `[%ai-pow nonce cert]` artifact noun.
        pow_jam: Vec<u8>,
        /// Optional opaque nonce bytes from `nonce=[len data]`.
        nonce: Option<Vec<u8>>,
    },
    /// `[%command %enable-mining flag]` (`0` = true, `1` = false).
    EnableMining(bool),
    /// `[%command %set-mining-key v0 v1]` or `[%command %set-mining-key-advanced v0 v1]`.
    SetMiningShares(Vec<(Digest, u64)>),
}

/// Zero-unsafe, mainnet-parity candidate block builder.
pub struct CandidateBlockBuilder;

impl CandidateBlockBuilder {
    /// Build a complete, consensus-valid unsigned [`BlockTemplate`] extending the current
    /// canonical tip of `store` for `puzzle_kind`.
    ///
    /// Performs full stateless witness + Cheetah Schnorr verification in addition to stateful UTXO,
    /// fee, lock, and block-size validation so standalone callers passing untrusted
    /// [`CandidateTxInput`]s can never assemble an unmineable block template.
    pub fn build_template(
        store: &NockrStore,
        config: &MiningConfig,
        puzzle_kind: PuzzleKind,
        now_nockchain_secs: u64,
        candidate_txs: &[CandidateTxInput],
    ) -> Result<BlockTemplate, ConsensusError> {
        Self::build_template_inner(store, config, puzzle_kind, now_nockchain_secs, candidate_txs, true)
    }

    /// Same as [`Self::build_template`], skipping redundant Cheetah Schnorr re-verification for
    /// transactions that ALREADY passed full `verify_all_witnesses_parallel` during `Mempool`
    /// admission (avoiding multi-hundred-millisecond signature verification inside `commit_lock`
    /// under a 500-input multisig mempool flood). Stateful UTXO, fee, height-gated LMP, timelock,
    /// maturity, and `BlockValidator` post-solve verification remain unconditionally enforced.
    pub fn build_template_preverified(
        store: &NockrStore,
        config: &MiningConfig,
        puzzle_kind: PuzzleKind,
        now_nockchain_secs: u64,
        candidate_txs: &[CandidateTxInput],
    ) -> Result<BlockTemplate, ConsensusError> {
        Self::build_template_inner(store, config, puzzle_kind, now_nockchain_secs, candidate_txs, false)
    }

    fn build_template_inner(
        store: &NockrStore,
        config: &MiningConfig,
        puzzle_kind: PuzzleKind,
        now_nockchain_secs: u64,
        candidate_txs: &[CandidateTxInput],
        verify_witnesses: bool,
    ) -> Result<BlockTemplate, ConsensusError> {
        // Single lock-free MVCC read snapshot for tip, parent header, and ASERT state!
        let snap = store.read_snapshot()?;
        let Some((_tip_height, tip_hash)) = snap.tip()? else {
            return Err(ConsensusError::InvalidParent {
                height: 1,
                parent: Digest::ZERO,
            });
        };
        let Some(parent_hdr) = snap.get_header_by_hash(&tip_hash)? else {
            return Err(ConsensusError::InvalidParent {
                height: 1,
                parent: tip_hash,
            });
        };

        let height = parent_hdr.height + 1;
        if height < V1_PHASE_HEIGHT {
            return Err(ConsensusError::InvalidVersion { height, version: 1 });
        }
        if puzzle_kind == PuzzleKind::Ai && height < LOGOS_DUAL_PUZZLE_HEIGHT {
            return Err(ConsensusError::InvalidAiPow {
                height,
                reason: format!("AI-PoW is not active below height {LOGOS_DUAL_PUZZLE_HEIGHT}"),
            });
        }
        config.validate_shares(height)?;

        let Some(parent_asert) = snap.get_asert_state(&tip_hash)? else {
            return Err(ConsensusError::InvalidParent {
                height,
                parent: tip_hash,
            });
        };
        let parent_has_full_mtp =
            parent_hdr.height < 11 || parent_asert.recent_timestamps.len() >= 11;
        let mtp = median_time_past(&parent_asert.recent_timestamps);

        // `consensus.hoon:859`: `gte timestamp min-timestamp` -> `now_nockchain_secs.max(mtp)`
        // (NEVER `mtp + 1`, which would exceed `now + MAX_FUTURE_TIMESTAMP_SECS` when `mtp == now + 7200`).
        let timestamp = now_nockchain_secs.max(mtp);
        // Validate basedness of timestamp.
        let _ = Belt::new(timestamp).map_err(BlockError::Field)?;

        let epoch_counter = expected_legacy_epoch_counter(height, parent_hdr.epoch_counter);

        // Exact target calculation matching `validator.rs` and `consensus.hoon:491-553`.
        let target_atom = compute_candidate_target(
            height,
            epoch_counter,
            puzzle_kind,
            &parent_hdr.target.0,
            parent_hdr.height,
            &parent_asert,
            parent_has_full_mtp,
            mtp,
        )?;
        let target = BigNum(target_atom);

        // Exact cross-puzzle accumulated work matching `validator.rs`.
        let block_work = block_work_at(height, puzzle_kind, &target.0);
        let accumulated_work = BigNum(&parent_hdr.accumulated_work.0 + &block_work);

        let emission = block_emission_nicks(height);
        let proof_reserve_bits = match puzzle_kind {
            PuzzleKind::Zk => MAX_ZK_PROOF_SIZE_BITS,
            PuzzleKind::Ai => AI_POW_TEMPLATE_PROOF_RESERVE_BITS,
        };

        // Order candidate transactions by descending fee-rate (exact 128-bit cross-multiplication,
        // matching `Mempool::PriorityKey` tie-breaking), deduplicate by `tx_id`, and validate
        // EVERY candidate v1 transaction statefully against `snap` + intra-block
        // `batch_created`/`batch_spent` using the exact same rules as `validator.rs` (cleanly
        // skipping any invalid/stale/expired tx so it can NEVER poison the mined template!).
        let mut selected: Vec<(&CandidateTxInput, Option<Vec<u8>>)> = Vec::new();
        let mut total_fees: u64 = 0;

        if !candidate_txs.is_empty() {
            let mut ordered_indices: Vec<usize> = Vec::with_capacity(candidate_txs.len());
            let mut seen_tx_ids: HashSet<Digest> = HashSet::with_capacity(candidate_txs.len());
            for (idx, tx) in candidate_txs.iter().enumerate() {
                if seen_tx_ids.insert(tx.tx_id) {
                    ordered_indices.push(idx);
                }
            }
            ordered_indices
                .sort_by(|&a, &b| cmp_candidate_tx_desc(&candidate_txs[a], &candidate_txs[b]));

            let mut batch_created: HashMap<NoteName, StoredUtxo> = HashMap::new();
            let mut batch_spent: HashSet<NoteName> = HashSet::new();

            // Tight upper bound on empty header + puzzle-specific proof reservation before exact check below.
            let mut est_bits = MAX_BLOCK_ID_SIZE_BITS + proof_reserve_bits + 4_096;
            for idx in ordered_indices {
                let tx = &candidate_txs[idx];
                if tx.size_bits > MAX_HOON_COMPAT_SINGLE_TX_BITS {
                    continue;
                }
                let needed = tx.size_bits.saturating_add(ESTIMATED_TX_ID_HEADER_BITS);
                if est_bits.saturating_add(needed) > MAX_BLOCK_SIZE_BITS {
                    continue;
                }
                let Some(next_fees) = total_fees.checked_add(tx.fee) else {
                    continue;
                };
                let prepared = match validate_candidate_v1_tx_stateful(
                    tx,
                    height,
                    &snap,
                    &batch_created,
                    &batch_spent,
                    verify_witnesses,
                ) {
                    Ok(p) => p,
                    Err(reason) => {
                        debug!(
                            tx_id = %tx.tx_id,
                            height,
                            reason = %reason,
                            "skipping invalid/stale candidate transaction in block template"
                        );
                        continue;
                    }
                };

                // Apply intra-block UTXO diff: add outputs FIRST, then consume inputs.
                for out_note in prepared.outputs {
                    batch_created.insert(
                        out_note.name,
                        StoredUtxo {
                            name: out_note.name,
                            note: Note::V1(out_note),
                            created_height: height,
                            created_tx_id: Some(tx.tx_id),
                            is_coinbase: false,
                        },
                    );
                }
                for in_name in prepared.inputs {
                    if batch_created.remove(&in_name).is_none() {
                        batch_spent.insert(in_name);
                    }
                }
                est_bits = est_bits.saturating_add(needed);
                total_fees = next_fees;
                selected.push((tx, prepared.canonical_raw_jam));
            }
        }
        drop(snap);

        let mut page = Page {
            version: 1,
            digest: Digest::ZERO,
            pow: None,
            parent: parent_hdr.digest,
            tx_ids: Vec::new(),
            coinbase: CoinbaseSplit::V1(Vec::new()),
            timestamp,
            epoch_counter,
            target,
            accumulated_work,
            height,
            msg: Vec::new(),
        };

        // Finalize exact coinbase, single-pass header size (with puzzle-specific proof headroom)
        // + block_commitment (sharing ZTree & NounArena work across size and Tip5 hashing for
        // sub-millisecond template construction).
        let mut txs_bits: u64 = selected
            .iter()
            .fold(0u64, |acc, (tx, _)| acc.saturating_add(tx.size_bits));

        let (block_size_bits, block_commitment) = loop {
            page.tx_ids = selected.iter().map(|(tx, _)| tx.tx_id).collect();
            page.tx_ids.sort_by_key(|d| d.to_key_bytes());
            page.coinbase =
                build_coinbase_split_v1(height, emission, total_fees, &config.mining_shares)?;
            let (exact_header_bits, commitment) =
                compute_unsigned_header_size_and_commitment(&page, proof_reserve_bits)?;
            let exact_total_bits = exact_header_bits.saturating_add(txs_bits);
            if exact_total_bits <= MAX_BLOCK_SIZE_BITS {
                break (exact_total_bits, commitment);
            }
            let Some((dropped, _)) = selected.pop() else {
                return Err(ConsensusError::OversizedBlock {
                    actual_bits: exact_total_bits,
                    max_bits: MAX_BLOCK_SIZE_BITS,
                });
            };
            txs_bits = txs_bits.saturating_sub(dropped.size_bits);
            total_fees = total_fees.saturating_sub(dropped.fee);
        };

        let ai_pow_commit_32 = {
            let mut tmp = NounArena::new();
            let n = tmp.encode_digest(&block_commitment);
            blake3_jam(&tmp, n)?
        };
        let target_le_32 = target_to_le_32_saturating(&page.target.0);
        // Exact `Page::compute_digest()` when `pow == None`: `hash_pair(hash_leaf_belt(0), commit)`.
        page.digest = hash_pair(hash_leaf_belt(Belt::ZERO), block_commitment);

        let txs: Vec<(Digest, Vec<u8>)> = selected
            .into_iter()
            .map(|(tx, canonical_jam)| {
                (tx.tx_id, canonical_jam.unwrap_or_else(|| tx.raw_jam.clone()))
            })
            .collect();

        Ok(BlockTemplate {
            puzzle_kind,
            page,
            block_commitment,
            ai_pow_commit_32,
            target_le_32,
            pow_len: POW_LEN,
            txs,
            total_fees,
            txs_size_bits: txs_bits,
            block_size_bits,
            template_id: block_commitment,
        })
    }
}

struct PreparedCandidateTx {
    inputs: Vec<NoteName>,
    outputs: Vec<NoteV1>,
    /// Present whenever the caller supplied a `ValidatedTxV1`-wrapped jam or non-canonical bare
    /// jam so `BlockTemplate.txs` always persists canonical bare `RawTxV1` bytes matching `size_bits`.
    canonical_raw_jam: Option<Vec<u8>>,
}

/// Returns `true` iff `parent_tx_id` strictly precedes `child_tx_id` in canonical Hoon
/// `~(tap z-in page.tx_ids)` order (descending `gor-tip`, so `child <gor parent`).
fn precedes_in_canonical_tap_order(parent_tx_id: &Digest, child_tx_id: &Digest) -> bool {
    if parent_tx_id == child_tx_id {
        return false;
    }
    let mut arena = NounArena::new();
    let p_n = arena.encode_digest(parent_tx_id);
    let c_n = arena.encode_digest(child_tx_id);
    let p_key = OrderedKey::from_digest(p_n, parent_tx_id);
    let c_key = OrderedKey::from_digest(c_n, child_tx_id);
    c_key.gor(&p_key, &arena)
}

/// Fully validate a candidate v1 transaction statefully against `(batch_created UNION (snap MINUS batch_spent))`
/// at `height`, matching every rule enforced by `validator.rs`:
/// - strict cue, `v1.compute_id() == v1.id`, exact `jam(raw_tx).bit_len == tx.size_bits`
/// - `v1.validate_basic()` (non-empty spends/seeds, unique inputs, based fields, canonical limbs)
/// - `v1.total_fee() == tx.fee` and `tx.fee >= v1.calculate_min_fee(height)`
/// - `v1.build_outputs(height)` (including `NOTE_DATA_MAX_WORDS` and Hoon `assets-check` duplicate-seed rejection)
/// - `validate_v1_seed_output_sources`
/// - live input UTXO existence in `(batch_created OR snap minus batch_spent)` (plus canonical `tap`
///   ordering check for intra-block chained outputs!)
/// - `validate_spend_against_utxo`: spend/note version pairing, `SpendV1::Legacy` lock + `parent_hash`,
///   `SpendV1::Witness` post-Logos `parent_hash`, value conservation, `%tim` `rel`/`abs` timelocks,
///   and `014-aletheia` 100-block fund maturity (`>= 170_000`)
/// - `lmp.is_full()` rejected pre-Bythos (`< 54_000`)
/// - `output-already-exists` collision check against `batch_created`, `snap minus batch_spent`,
///   and this tx's own inputs (`add-outputs` executes BEFORE `consume-inputs`).
fn validate_candidate_v1_tx_stateful(
    tx: &CandidateTxInput,
    height: u64,
    snap: &MdbxReadSnapshot<'_>,
    batch_created: &HashMap<NoteName, StoredUtxo>,
    batch_spent: &HashSet<NoteName>,
    verify_witnesses: bool,
) -> Result<PreparedCandidateTx, String> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, &tx.raw_jam, CueBudget::MEMPOOL_TX, true)
        .map_err(|e| format!("cue failed: {e}"))?;
    let (raw_tx, actual_size_bits, encoded_positions, canonical_raw_jam) =
        if nockr_primitives::tx::is_validated_tx_v1_wrapper(&arena, root) {
            let (v1, raw_id) = ValidatedTxV1::decode_raw_only_for_mempool(&arena, root)
                .map_err(|e| format!("decode failed: {e}"))?;
            let rejam = jam(&arena, raw_id).map_err(|e| format!("rejam failed: {e}"))?;
            (
                RawTx::V1(v1),
                rejam.bit_len as u64,
                rejam.encoded_positions,
                Some(rejam.bytes),
            )
        } else {
            let raw = RawTx::decode_noun_for_mempool(&arena, root, false, true)
                .map_err(|e| format!("decode failed: {e}"))?;
            let rejam = jam(&arena, root).map_err(|e| format!("rejam failed: {e}"))?;
            let canonical_override = (rejam.bytes != tx.raw_jam).then_some(rejam.bytes);
            (
                raw,
                rejam.bit_len as u64,
                rejam.encoded_positions,
                canonical_override,
            )
        };
    if actual_size_bits > MAX_HOON_COMPAT_SINGLE_TX_BITS {
        return Err(format!(
            "tx size {actual_size_bits} bits exceeds Hoon heard-tx compatibility cap {MAX_HOON_COMPAT_SINGLE_TX_BITS}"
        ));
    }
    if encoded_positions > MAX_HOON_COMPAT_TX_ENCODED_POSITIONS {
        return Err(format!(
            "tx encoded jam positions {encoded_positions} exceeds Hoon P2P cap {MAX_HOON_COMPAT_TX_ENCODED_POSITIONS}"
        ));
    }
    let RawTx::V1(v1) = raw_tx else {
        return Err("non-v1 transaction rejected in v1 candidate template".into());
    };
    if v1.has_malleable_noncanonical() {
        return Err("non-canonical malleable v1 payload rejected from candidate template".into());
    }
    if v1.id != tx.tx_id {
        return Err("declared tx_id mismatch".into());
    }
    let computed_id = v1
        .compute_id()
        .map_err(|e| format!("compute_id failed: {e}"))?;
    if computed_id != v1.id {
        return Err(format!("tx_id mismatch: computed {computed_id} != {}", v1.id));
    }
    if actual_size_bits != tx.size_bits {
        return Err(format!(
            "size_bits mismatch: jam bit_len {actual_size_bits} != declared {}",
            tx.size_bits
        ));
    }
    v1.validate_basic()
        .map_err(|e| format!("validate_basic failed: {e}"))?;

    let actual_fee = v1
        .total_fee()
        .map_err(|e| format!("total_fee failed: {e}"))?;
    if actual_fee != tx.fee {
        return Err(format!(
            "fee mismatch: actual {actual_fee} != declared {}",
            tx.fee
        ));
    }
    let min_fee = v1
        .calculate_min_fee(height)
        .map_err(|e| format!("calculate_min_fee failed: {e}"))?;
    if actual_fee < min_fee {
        return Err(format!("fee {actual_fee} < min_fee {min_fee}"));
    }

    let outputs = v1
        .build_outputs(height)
        .map_err(|e| format!("build_outputs failed: {e}"))?;
    validate_v1_seed_output_sources(v1.id, &v1, &outputs)
        .map_err(|e| format!("seed output_source check failed: {e}"))?;

    let mut inputs: Vec<NoteName> = Vec::with_capacity(v1.spends.len());
    let mut tx_input_set: HashSet<NoteName> = HashSet::with_capacity(v1.spends.len());
    let mut input_origin_pages: HashMap<NoteName, u64> = HashMap::with_capacity(v1.spends.len());
    for (name, spend) in &v1.spends {
        if !tx_input_set.insert(*name) {
            return Err("duplicate input note in transaction".into());
        }
        if let Some(lmp) = spend.witness_lmp() {
            if lmp.is_full() && height < BYTHOS_PHASE_HEIGHT {
                return Err("full LMP not active before Bythos".into());
            }
        }
        let utxo = if let Some(u) = batch_created.get(name) {
            if let Some(parent_tx_id) = u.created_tx_id {
                if !precedes_in_canonical_tap_order(&parent_tx_id, &v1.id) {
                    return Err(format!(
                        "intra-block chained tx {} precedes parent tx {} in canonical tap order",
                        v1.id, parent_tx_id
                    ));
                }
            }
            u.clone()
        } else if batch_spent.contains(name) {
            return Err(format!("input {}:{} already spent in template", name.first, name.last));
        } else {
            let Some(u) = snap
                .get_utxo(name)
                .map_err(|e| format!("snapshot UTXO lookup error: {e}"))?
            else {
                return Err(format!("missing live input UTXO {}:{}", name.first, name.last));
            };
            u
        };
        validate_spend_against_utxo(v1.id, &utxo, spend, height)
            .map_err(|e| format!("stateful spend check failed: {e}"))?;
        input_origin_pages.insert(*name, utxo.note.origin_page());
        inputs.push(*name);
    }

    if verify_witnesses {
        v1.verify_all_witnesses_parallel(height, Some(&input_origin_pages))
            .map_err(|e| format!("witness verification failed: {e}"))?;
    }

    // Enforce `v1-output-already-exists` (`add-outputs` runs BEFORE `consume-inputs`):
    // reject any output colliding with `batch_created`, live `(snap MINUS batch_spent)`,
    // or an input of THIS same transaction.
    for out_note in &outputs {
        if batch_created.contains_key(&out_note.name) || tx_input_set.contains(&out_note.name) {
            return Err(format!(
                "v1-output-already-exists (in-block): {}:{}",
                out_note.name.first, out_note.name.last
            ));
        }
        if !batch_spent.contains(&out_note.name)
            && snap
                .get_utxo(&out_note.name)
                .map_err(|e| format!("snapshot output check error: {e}"))?
                .is_some()
        {
            return Err(format!(
                "v1-output-already-exists (live UTXO): {}:{}",
                out_note.name.first, out_note.name.last
            ));
        }
    }

    Ok(PreparedCandidateTx {
        inputs,
        outputs,
        canonical_raw_jam,
    })
}

/// Compute exact candidate target matching `validator.rs` & `consensus.hoon:491-553`.
///
/// Fails closed with an explicit `ConsensusError` if ASERT anchor state (or pre-ASERT epoch
/// start MTP) is missing for the active phase; never silently fabricates a target from `mtp`!
#[allow(clippy::too_many_arguments)]
fn compute_candidate_target(
    height: u64,
    epoch_counter: u64,
    puzzle_kind: PuzzleKind,
    parent_target: &BigUint,
    parent_height: u64,
    parent_asert: &nockr_storage::PuzzleAsertRecord,
    parent_has_full_mtp: bool,
    mtp: u64,
) -> Result<BigUint, ConsensusError> {
    if height < ASERT_PHASE_HEIGHT {
        if epoch_counter == 0 {
            if !parent_asert.has_epoch_start
                || !parent_has_full_mtp
                || mtp < parent_asert.epoch_start_mtp
            {
                return Err(ConsensusError::InvalidZkPow {
                    height,
                    reason: format!(
                        "missing pre-ASERT epoch-start MTP state for retarget at height {height}"
                    ),
                });
            }
            let epoch_duration = mtp - parent_asert.epoch_start_mtp;
            return Ok(compute_legacy_epoch_target(parent_target, epoch_duration));
        }
        return Ok(parent_target.clone());
    }

    if height < LOGOS_DUAL_PUZZLE_HEIGHT {
        let anc = active_asert_anchor(PuzzleKind::Zk, height).ok_or_else(|| {
            ConsensusError::InvalidZkPow {
                height,
                reason: "missing ZK ASERT anchor schedule".into(),
            }
        })?;
        if !parent_has_full_mtp {
            return Err(ConsensusError::InvalidZkPow {
                height,
                reason: format!(
                    "missing full 11-block MTP window for ZK ASERT template at height {height}"
                ),
            });
        }
        let anchor_min_ts = anc
            .fixed_min_timestamp
            .or(parent_asert.zk_anchor_mtp)
            .ok_or_else(|| ConsensusError::InvalidZkPow {
                height,
                reason: format!(
                    "missing ZK ASERT anchor MTP state for active phase at height {height}"
                ),
            })?;
        return Ok(compute_asert_target(
            &anc.anchor_target,
            anchor_min_ts,
            anc.activation_height - 1,
            mtp,
            height,
            anc.ideal_block_time,
            anc.half_life,
            &anc.max_target,
        ));
    }

    let anc = active_asert_anchor(puzzle_kind, height).ok_or_else(|| match puzzle_kind {
        PuzzleKind::Zk => ConsensusError::InvalidZkPow {
            height,
            reason: "missing ZK ASERT anchor schedule".into(),
        },
        PuzzleKind::Ai => ConsensusError::InvalidAiPow {
            height,
            reason: "missing AI ASERT anchor schedule".into(),
        },
    })?;
    let (prev_zk_count, prev_ai_count, prev_zk_mtp, prev_ai_mtp) =
        if resets_dual_puzzle_state(height) || parent_height < LOGOS_DUAL_PUZZLE_HEIGHT {
            (0u64, 0u64, None, None)
        } else {
            (
                parent_asert.zk_count,
                parent_asert.ai_count,
                parent_asert.last_zk_mtp,
                parent_asert.last_ai_mtp,
            )
        };
    let cached_anchor = match puzzle_kind {
        PuzzleKind::Zk => parent_asert.zk_anchor_mtp,
        PuzzleKind::Ai => parent_asert.ai_anchor_mtp,
    };
    let anchor_min_ts = anc
        .fixed_min_timestamp
        .or(cached_anchor)
        .ok_or_else(|| match puzzle_kind {
            PuzzleKind::Zk => ConsensusError::InvalidZkPow {
                height,
                reason: format!(
                    "missing ZK ASERT anchor MTP state for active phase at height {height}"
                ),
            },
            PuzzleKind::Ai => ConsensusError::InvalidAiPow {
                height,
                reason: format!(
                    "missing AI ASERT anchor MTP state for active phase at height {height}"
                ),
            },
        })?;
    let (virtual_height, latest_min_ts) = match puzzle_kind {
        PuzzleKind::Zk => (prev_zk_count + 1, prev_zk_mtp.unwrap_or(anchor_min_ts)),
        PuzzleKind::Ai => (prev_ai_count + 1, prev_ai_mtp.unwrap_or(anchor_min_ts)),
    };
    Ok(compute_asert_target(
        &anc.anchor_target,
        anchor_min_ts,
        0,
        latest_min_ts,
        virtual_height,
        anc.ideal_block_time,
        anc.half_life,
        &anc.max_target,
    ))
}

/// Exact port of Hoon `new:coinbase-split:v1` + `new-with-fund-share:coinbase-split:v1`
/// (`tx-engine-1.hoon:826-925`).
pub fn build_coinbase_split_v1(
    height: u64,
    emission: u64,
    fees: u64,
    mining_shares: &[(Digest, u64)],
) -> Result<CoinbaseSplit, ConsensusError> {
    validate_mining_shares(mining_shares, height)?;

    // Post-tail-end (`height > 16_144_876`) with zero tx fees: total reward is 0 -> empty split!
    if emission == 0 && fees == 0 {
        return Ok(CoinbaseSplit::V1(Vec::new()));
    }

    let (fund_coins, miner_pool) = if height >= ASERT_PHASE_HEIGHT {
        let fund = emission / 5;
        let subsidy_miner = emission.saturating_sub(fund);
        let pool = subsidy_miner
            .checked_add(fees)
            .ok_or_else(|| ConsensusError::InvalidCoinbase {
                height,
                reason: "miner coinbase + fees overflow".into(),
            })?;
        (fund, pool)
    } else {
        let pool = emission
            .checked_add(fees)
            .ok_or_else(|| ConsensusError::InvalidCoinbase {
                height,
                reason: "coinbase emission + fees overflow".into(),
            })?;
        (0u64, pool)
    };

    // Fast path for single share (avoids constructing a treap when there is only 1 recipient).
    let mut split: Vec<(Digest, u64, u64)> = if mining_shares.len() == 1 {
        vec![(mining_shares[0].0, mining_shares[0].1, miner_pool)]
    } else {
        // Order shares identically to Hoon `~(tap z-by shares)`.
        let mut arena = NounArena::new();
        let mut share_tree: ZTree<(Digest, u64)> = ZTree::Empty;
        for &(pkh, weight) in mining_shares {
            let k_n = arena.encode_digest(&pkh);
            let ok = OrderedKey::from_noun(&arena, k_n).map_err(BlockError::Zoon)?;
            (share_tree, _) = share_tree.insert(&arena, ok, (pkh, weight));
        }
        let tapped = share_tree.into_tap();

        let total_shares: u128 = tapped.iter().map(|(_, w)| *w as u128).sum();
        let mut acc: Vec<(Digest, u64, u64)> =
            tapped.iter().map(|&(h, w)| (h, w, 0u64)).collect();
        let mut remaining = miner_pool;
        let mut depth = 0u64;

        while remaining > 0 {
            if depth > 2 {
                acc[0].2 = acc[0].2.saturating_add(remaining);
                break;
            }
            let mut distributed = 0u64;
            for item in &mut acc {
                let share_coins = (((item.1 as u128) * (remaining as u128)) / total_shares) as u64;
                item.2 = item.2.saturating_add(share_coins);
                distributed = distributed.saturating_add(share_coins);
            }
            if distributed == 0 {
                acc[0].2 = acc[0].2.saturating_add(remaining);
                break;
            }
            remaining = remaining.saturating_sub(distributed);
            depth += 1;
        }
        acc
    };

    let mut entries: Vec<(Digest, u64)> = Vec::with_capacity(split.len() + 1);
    for (pkh, _, coins) in split.drain(..) {
        if coins == 0 {
            return Err(ConsensusError::InvalidCoinbase {
                height,
                reason: format!("share allocation for {pkh} rounded to zero nicks"),
            });
        }
        entries.push((pkh, coins));
    }
    if fund_coins > 0 {
        entries.push((*PROTOCOL_FUND_ADDRESS, fund_coins));
    }
    entries.sort_by_key(|(pkh, _)| pkh.to_key_bytes());
    Ok(CoinbaseSplit::V1(entries))
}

fn cmp_candidate_tx_desc(a: &CandidateTxInput, b: &CandidateTxInput) -> Ordering {
    let lhs = (b.fee as u128) * (a.size_bits.max(1) as u128);
    let rhs = (a.fee as u128) * (b.size_bits.max(1) as u128);
    lhs.cmp(&rhs)
        .then_with(|| b.fee.cmp(&a.fee))
        .then_with(|| a.size_bits.cmp(&b.size_bits))
        .then_with(|| a.tx_id.to_key_bytes().cmp(&b.tx_id.to_key_bytes()))
}

/// Single-pass computation of BOTH exact candidate header bit budget (using `proof_reserve_bits`:
/// `MAX_ZK_PROOF_SIZE_BITS` for ZK, `AI_POW_TEMPLATE_PROOF_RESERVE_BITS` for AI) AND exact
/// `Page::block_commitment()` sharing the `tx_ids` treap, `coinbase` treap, and `NounArena`
/// allocations (cuts Tip5 hashing in half for `< 1 ms` candidate assembly).
fn compute_unsigned_header_size_and_commitment(
    page: &Page,
    proof_reserve_bits: u64,
) -> Result<(u64, Digest), ConsensusError> {
    let mut arena = NounArena::with_capacity(256 + page.tx_ids.len() * 16, 128);

    let parent_n = arena.encode_digest(&page.parent);

    let mut tx_tree: ZTree<Digest> = ZTree::Empty;
    for tid in &page.tx_ids {
        let n = arena.encode_digest(tid);
        let ok = OrderedKey::from_noun(&arena, n).map_err(BlockError::Zoon)?;
        (tx_tree, _) = tx_tree.insert(&arena, ok, *tid);
    }
    let tx_ids_n = tx_tree.encode_noun(&mut arena, &|a, d| a.encode_digest(d));
    let tx_ids_h = tx_tree.hash_tree(&|d| *d);

    let (cb_n, cb_h) = match &page.coinbase {
        CoinbaseSplit::V1(entries) => {
            let mut cb_tree: ZTree<(Digest, Belt)> = ZTree::Empty;
            for &(h, coins) in entries {
                let c_belt = Belt::new(coins).map_err(BlockError::Field)?;
                let k_n = arena.encode_digest(&h);
                let ok = OrderedKey::from_noun(&arena, k_n).map_err(BlockError::Zoon)?;
                (cb_tree, _) = cb_tree.insert(&arena, ok, (h, c_belt));
            }
            let cb_noun = cb_tree.encode_noun(&mut arena, &|a, (h, c)| {
                let kn = a.encode_digest(h);
                let cn = a.atom_u64(c.as_u64());
                a.cell(kn, cn)
            });
            let cb_digest = cb_tree.hash_tree(&|(h, c)| hash_pair(*h, hash_leaf_belt(*c)));
            (cb_noun, cb_digest)
        }
        CoinbaseSplit::V0(_) => {
            let cb_noun = page.coinbase.encode_noun(&mut arena)?;
            let cb_digest = page.coinbase.hash_untagged()?;
            (cb_noun, cb_digest)
        }
    };

    let ts_belt = Belt::new(page.timestamp).map_err(BlockError::Field)?;
    let ts_n = arena.atom_u64(page.timestamp);
    let ts_h = hash_leaf_belt(ts_belt);

    let ec_belt = Belt::new(page.epoch_counter).map_err(BlockError::Field)?;
    let ec_n = arena.atom_u64(page.epoch_counter);
    let ec_h = hash_leaf_belt(ec_belt);

    let tgt_n = page.target.encode_noun(&mut arena);
    let tgt_h = arena.hash_noun_varlen(tgt_n, DEFAULT_MAX_LOGICAL_NODES)?;

    let wrk_n = page.accumulated_work.encode_noun(&mut arena);
    let wrk_h = arena.hash_noun_varlen(wrk_n, DEFAULT_MAX_LOGICAL_NODES)?;

    let hgt_belt = Belt::new(page.height).map_err(BlockError::Field)?;
    let hgt_n = arena.atom_u64(page.height);
    let hgt_h = hash_leaf_belt(hgt_belt);

    let (msg_n, msg_h) = if page.msg.is_empty() {
        (arena.atom_u64(0), hash_leaf_belt(Belt::ZERO))
    } else {
        let msg_ids: Vec<NounId> = page.msg.iter().map(|b| arena.atom_u64(b.as_u64())).collect();
        let n = arena.list(&msg_ids);
        let h = arena.hash_noun_varlen(n, DEFAULT_MAX_LOGICAL_NODES)?;
        (n, h)
    };

    let body_tail = arena.tuple(&[
        parent_n, tx_ids_n, cb_n, ts_n, ec_n, tgt_n, wrk_n, hgt_n, msg_n,
    ]);
    let tail_bits = jam(&arena, body_tail)?.bit_len as u64;
    let header_bits = MAX_BLOCK_ID_SIZE_BITS + proof_reserve_bits + tail_bits;

    let tail = hash_pair(hgt_h, msg_h);
    let tail = hash_pair(wrk_h, tail);
    let tail = hash_pair(tgt_h, tail);
    let tail = hash_pair(ec_h, tail);
    let tail = hash_pair(ts_h, tail);
    let tail = hash_pair(cb_h, tail);
    let tail = hash_pair(tx_ids_h, tail);
    let commitment = hash_pair(page.parent, tail);

    Ok((header_bits, commitment))
}

// =========================================================================
// Hoon-compatible Mining Effect Encoders & Miner Poke Decoders
// =========================================================================

/// Encode a ZK-PoW mining effect matching `hoon/apps/dumbnet/inner.hoon:1170-1178`
/// and `nockchain-mining-common::MiningCandidate::from_effect_slab`:
/// `[%mine-zk version block-commitment target pow-len]`.
pub fn encode_zk_mine_effect(tpl: &BlockTemplate) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let head = arena.cord("mine-zk");
    let version = arena.atom_u64(required_zk_proof_version(tpl.page.height));
    let commit = arena.encode_digest(&tpl.block_commitment);
    let target = tpl.page.target.encode_noun(&mut arena);
    let pow_len = arena.atom_u64(tpl.pow_len);
    let root = arena.tuple(&[head, version, commit, target, pow_len]);
    Ok(jam(&arena, root)?.bytes)
}

/// Encode an AI-PoW mining effect matching `hoon/apps/dumbnet/inner.hoon:1183`,
/// `nockchain-mining-common::MiningCandidate::from_effect_slab`, and `ai-pow-miner`:
/// `[%mine-ai %4 block-commitment target pow-len candidate-height]`.
pub fn encode_ai_mine_effect(tpl: &BlockTemplate) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let head = arena.cord("mine-ai");
    let version = arena.atom_u64(AI_POW_MINE_CANDIDATE_VERSION);
    let commit = arena.encode_digest(&tpl.block_commitment);
    let target = tpl.page.target.encode_noun(&mut arena);
    let pow_len = arena.atom_u64(tpl.pow_len);
    let height = arena.atom_u64(tpl.page.height);
    let root = arena.tuple(&[head, version, commit, target, pow_len, height]);
    Ok(jam(&arena, root)?.bytes)
}

/// Decode a jammed miner `Poke` command payload into [`MinerPoke`].
///
/// Supports the exact noun shapes produced by `zk-pow-miner`, `ai-pow-miner`, and
/// `nockchain-mining-common::NodeClient`:
/// - `[%command %pow %dumb-zkpow prf dig bc nonce]`
/// - `[%command %pow %ai-pow nonce cert]`
/// - `[%command %enable-mining flag]` (loobean: `0` = true, `1` = false)
/// - `[%command %set-mining-key v0_b58 v1_b58]`
/// - `[%command %set-mining-key-advanced v0_list v1_list]`
pub fn decode_miner_poke(payload_jam: &[u8]) -> Result<MinerPoke, ConsensusError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, payload_jam, CueBudget::DEFAULT_WIRE, true)?;

    let (outer_head, cmd_id) = arena.as_cell(root)?;
    let outer_tag = arena.as_atom_bytes_le(outer_head)?;
    if outer_tag.as_slice() != b"command" {
        return Err(ConsensusError::Noun(NounError::Malformed(
            "miner poke root head must be %command",
        )));
    }

    let (cmd_tag_id, cmd_body_id) = arena.as_cell(cmd_id)?;
    let cmd_tag = arena.as_atom_bytes_le(cmd_tag_id)?;

    match cmd_tag.as_slice() {
        b"enable-mining" => {
            let enabled = arena.as_loobean(cmd_body_id)?;
            Ok(MinerPoke::EnableMining(enabled))
        }
        b"set-mining-key" => {
            let (_v0_id, v1_id) = arena.as_cell(cmd_body_id)?;
            let v1_bytes = arena.as_atom_bytes_le(v1_id)?;
            let v1_str = std::str::from_utf8(&v1_bytes).map_err(|_| {
                ConsensusError::Noun(NounError::Malformed("set-mining-key v1 must be UTF-8"))
            })?;
            let pkh = Digest::from_base58(v1_str).map_err(|_| {
                ConsensusError::Noun(NounError::Malformed(
                    "set-mining-key v1 is not a valid base58 digest",
                ))
            })?;
            let shares = vec![(pkh, 100)];
            validate_mining_shares(&shares, ASERT_PHASE_HEIGHT)?;
            Ok(MinerPoke::SetMiningShares(shares))
        }
        b"set-mining-key-advanced" => {
            let (_v0_list_id, v1_list_id) = arena.as_cell(cmd_body_id)?;
            let v1_items = arena.as_list(v1_list_id, MAX_COINBASE_SPLIT + 1)?;
            let mut shares = Vec::with_capacity(v1_items.len());
            for item_id in v1_items {
                let (share_id, pkh_id) = arena.as_cell(item_id)?;
                let weight = arena.as_u64(share_id)?;
                let pkh_bytes = arena.as_atom_bytes_le(pkh_id)?;
                let pkh_str = std::str::from_utf8(&pkh_bytes).map_err(|_| {
                    ConsensusError::Noun(NounError::Malformed(
                        "set-mining-key-advanced pkh must be UTF-8",
                    ))
                })?;
                let pkh = Digest::from_base58(pkh_str).map_err(|_| {
                    ConsensusError::Noun(NounError::Malformed(
                        "set-mining-key-advanced pkh is not valid base58",
                    ))
                })?;
                shares.push((pkh, weight));
            }
            validate_mining_shares(&shares, ASERT_PHASE_HEIGHT)?;
            Ok(MinerPoke::SetMiningShares(shares))
        }
        b"pow" => {
            let (pv_tag_id, pv_tail_id) = arena.as_cell(cmd_body_id)?;
            let pv_tag = arena.as_atom_bytes_le(pv_tag_id)?;
            match pv_tag.as_slice() {
                b"dumb-zkpow" => {
                    let [prf_id, _dig_id, bc_id, nonce_id] = arena.as_tuple::<4>(pv_tail_id)?;
                    let block_commitment = arena.as_digest(bc_id)?;
                    let nonce = Some(arena.as_digest(nonce_id)?);
                    let pow_jam = jam(&arena, prf_id)?.bytes;
                    Ok(MinerPoke::SubmitZkPow {
                        block_commitment,
                        pow_jam,
                        nonce,
                    })
                }
                b"ai-pow" => {
                    let (nonce_id, _cert_id) = arena.as_cell(pv_tail_id)?;
                    let nonce = decode_optional_sized_bytes(&arena, nonce_id);
                    let pow_jam = jam(&arena, cmd_body_id)?.bytes;
                    let ai_pow_commit_32 =
                        try_extract_ai_pow_commit_32(&pow_jam, nonce.as_deref());
                    Ok(MinerPoke::SubmitAiPow {
                        block_commitment: None,
                        ai_pow_commit_32,
                        pow_jam,
                        nonce,
                    })
                }
                _ => Err(ConsensusError::Noun(NounError::Malformed(
                    "unsupported %pow variant (expected %dumb-zkpow or %ai-pow)",
                ))),
            }
        }
        _ => Err(ConsensusError::Noun(NounError::Malformed(
            "unsupported %command tag in miner poke",
        ))),
    }
}

/// Best-effort extraction of `nock_block_commitment` (`[u8; 32]`) from BOTH Dense (`AIP1`)
/// AND MoE (`AIM1`) Pearl-merge `[%ai-pow nonce cert]` artifacts so slightly-stale AI
/// submissions still resolve against the recent template ring buffer.
///
/// Fast-paths directly on the `AIP1`/`AIM1` nonce statement prefix (`[magic:4][len:u16][stmt]`)
/// without needing to deserialize the full 150 KB recursive STARK certificate, and falls back
/// to full artifact decoding for any non-standard framing. Returns `None` for non-Pearl or
/// synthetic artifacts.
fn try_extract_ai_pow_commit_32(pow_jam: &[u8], nonce: Option<&[u8]>) -> Option<[u8; 32]> {
    if let Some(nonce_bytes) = nonce {
        if let Some(commit) = try_extract_ai_pow_commit_32_from_nonce(nonce_bytes) {
            return Some(commit);
        }
    }
    let limits = crate::ai_pow_artifact::CertificateNounLimits::default();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ai_pow_artifact::decode_ai_pow_pearl_merge_artifact_jam_with_rules(
            pow_jam,
            limits,
            ai_pow_zk::proof_rules::ProofRules::Hardened,
        )
        .or_else(|_| {
            crate::ai_pow_artifact::decode_ai_pow_pearl_merge_artifact_jam_with_rules(
                pow_jam,
                limits,
                ai_pow_zk::proof_rules::ProofRules::Legacy,
            )
        })
    }));
    match res {
        Ok(Ok(artifact)) => Some(artifact.statement.aux.nock_block_commitment),
        _ => None,
    }
}

/// Extract `nock_block_commitment` from either a Dense (`AIP1`) or MoE (`AIM1`) nonce prefix.
fn try_extract_ai_pow_commit_32_from_nonce(nonce: &[u8]) -> Option<[u8; 32]> {
    if nonce.len() < 6 {
        return None;
    }
    let magic = &nonce[0..4];
    if magic != crate::ai_pow_artifact::AI_POW_NONCE_MAGIC
        && magic != crate::ai_pow_artifact::AI_POW_NONCE_MAGIC_MOE
    {
        return None;
    }
    let statement_len = u16::from_le_bytes([nonce[4], nonce[5]]) as usize;
    let statement_end = 6usize.checked_add(statement_len)?;
    if statement_end > nonce.len() {
        return None;
    }
    let parsed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ai_pow_artifact::PearlMergePublicStatementShape::from_wire_bytes(
            &nonce[6..statement_end],
        )
    }));
    match parsed {
        Ok(Ok(statement)) => Some(statement.aux.nock_block_commitment),
        _ => None,
    }
}

/// Decode Hoon `[len=@ data=@]` opaque byte slice if present (up to `AI_POW_MAX_ATOM_BYTES`
/// so large MoE `AIM1` nonces carrying `routing_data` are never silently truncated).
fn decode_optional_sized_bytes(arena: &NounArena, id: NounId) -> Option<Vec<u8>> {
    let (len_id, data_id) = arena.as_cell(id).ok()?;
    let len = usize::try_from(arena.as_u64(len_id).ok()?).ok()?;
    if len > AI_POW_MAX_ATOM_BYTES {
        return None;
    }
    let mut bytes = arena.as_atom_bytes_le(data_id).ok()?;
    if bytes.len() > len {
        return None;
    }
    bytes.resize(len, 0);
    Some(bytes)
}

/// Encode a canonical full `Page` noun (with optional jammed `pow_jam`) into an existing arena.
pub fn encode_page_noun(
    arena: &mut NounArena,
    page: &Page,
    pow_jam: Option<&[u8]>,
) -> Result<NounId, ConsensusError> {
    let digest_n = arena.encode_digest(&page.digest);
    let pow_n = match pow_jam {
        None => arena.atom_u64(0),
        Some(bytes) => {
            let p_id = cue_with_budget(arena, bytes, CueBudget::DEFAULT_WIRE, true)?;
            let zero = arena.atom_u64(0);
            arena.cell(zero, p_id)
        }
    };
    let tail = page.encode_body_tail_noun(arena)?;
    let pow_and_tail = arena.cell(pow_n, tail);
    let body = arena.cell(digest_n, pow_and_tail);
    if page.version == 1 {
        let v1 = arena.atom_u64(1);
        Ok(arena.cell(v1, body))
    } else {
        Ok(body)
    }
}

/// Encode a complete canonical jammed `Page` with optional jammed `pow_jam`.
pub fn encode_page_jam(
    page: &Page,
    pow_jam: Option<&[u8]>,
) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let root = encode_page_noun(&mut arena, page, pow_jam)?;
    Ok(jam(&arena, root)?.bytes)
}

/// Solved block tuple `(solved_page, full_header_jam_with_pow, raw_txs_jam)`.
pub type AssembledSolvedBlock = (Page, Vec<u8>, Vec<Vec<u8>>);

/// Attach a solved PoW artifact jam to a [`BlockTemplate`], recompute its exact canonical
/// `Page::compute_digest()`, and return `(solved_page, full_header_jam, raw_txs_jam)`.
///
/// The returned `full_header_jam` carries the inline `pow` noun so it is ready both for
/// [`crate::validator::BlockValidator::validate_block`] and P2P block gossip!
pub fn assemble_solved_block(
    tpl: &BlockTemplate,
    pow_jam: Vec<u8>,
) -> Result<AssembledSolvedBlock, ConsensusError> {
    let mut pow_arena = NounArena::new();
    let pow_root = cue_with_budget(&mut pow_arena, &pow_jam, CueBudget::DEFAULT_WIRE, true)?;
    let pow = PowArtifact::decode_noun(&pow_arena, pow_root)?;

    if pow.puzzle_kind() != tpl.puzzle_kind {
        return Err(ConsensusError::Block(BlockError::Malformed(
            "submitted PoW puzzle kind does not match block template puzzle kind",
        )));
    }
    match &pow {
        PowArtifact::InvalidZk { .. } => {
            return Err(ConsensusError::InvalidZkPow {
                height: tpl.page.height,
                reason: "submitted ZK-PoW failed structural form:proof mold".into(),
            });
        }
        PowArtifact::Zk(zk) => {
            if zk.puzzle_commitment != tpl.block_commitment {
                return Err(ConsensusError::InvalidZkPow {
                    height: tpl.page.height,
                    reason: format!(
                        "submitted ZK-PoW commitment {} != template commitment {}",
                        zk.puzzle_commitment, tpl.block_commitment
                    ),
                });
            }
        }
        PowArtifact::Ai(_) => {}
    }

    let canonical_pow_jam = pow.raw_jam().to_vec();
    let mut page = tpl.page.clone();
    page.pow = Some(pow);
    let actual_header_bits = page.compute_size_without_txs()?;
    let actual_total_bits = actual_header_bits.saturating_add(tpl.txs_size_bits);
    if actual_total_bits > MAX_BLOCK_SIZE_BITS {
        return Err(ConsensusError::OversizedBlock {
            actual_bits: actual_total_bits,
            max_bits: MAX_BLOCK_SIZE_BITS,
        });
    }
    page.digest = page.compute_digest()?;

    let header_jam = encode_page_jam(&page, Some(&canonical_pow_jam))?;
    let txs_jam: Vec<Vec<u8>> = tpl.txs.iter().map(|(_, raw)| raw.clone()).collect();
    Ok((page, header_jam, txs_jam))
}

// =========================================================================
// Convenience Poke Encoders (for clients & integration tests)
// =========================================================================

/// Encode `[%command %enable-mining flag]` as canonical JAM bytes.
pub fn encode_enable_mining_poke(enable: bool) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let cmd = arena.cord("command");
    let tag = arena.cord("enable-mining");
    let flag = arena.atom_u64(if enable { 0 } else { 1 });
    let root = arena.tuple(&[cmd, tag, flag]);
    Ok(jam(&arena, root)?.bytes)
}

/// Encode `[%command %set-mining-key-advanced ~ v1_shares]` as canonical JAM bytes.
pub fn encode_set_mining_key_advanced_poke(
    v1_shares: &[(Digest, u64)],
) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let cmd = arena.cord("command");
    let tag = arena.cord("set-mining-key-advanced");
    let v0_empty = arena.atom_u64(0);
    let mut v1_items = Vec::with_capacity(v1_shares.len());
    for &(pkh, share) in v1_shares {
        let share_n = arena.atom_u64(share);
        let pkh_n = arena.cord(&pkh.to_base58());
        v1_items.push(arena.cell(share_n, pkh_n));
    }
    let v1_list = arena.list(&v1_items);
    let root = arena.tuple(&[cmd, tag, v0_empty, v1_list]);
    Ok(jam(&arena, root)?.bytes)
}

/// Encode `[%command %pow %dumb-zkpow prf dig bc nonce]` as canonical JAM bytes.
pub fn encode_zk_pow_poke(
    pow_jam: &[u8],
    pow_hash: &BigNum,
    block_commitment: Digest,
    nonce: Digest,
) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let cmd = arena.cord("command");
    let pow = arena.cord("pow");
    let kind = arena.cord("dumb-zkpow");
    let prf = cue_with_budget(&mut arena, pow_jam, CueBudget::DEFAULT_WIRE, true)?;
    let dig = arena.atom_biguint(&pow_hash.0);
    let bc = arena.encode_digest(&block_commitment);
    let nonce_n = arena.encode_digest(&nonce);
    let root = arena.tuple(&[cmd, pow, kind, prf, dig, bc, nonce_n]);
    Ok(jam(&arena, root)?.bytes)
}

/// Encode `[%command %pow %ai-pow nonce cert]` from a jammed `[%ai-pow nonce cert]` artifact.
pub fn encode_ai_pow_poke(ai_pow_artifact_jam: &[u8]) -> Result<Vec<u8>, ConsensusError> {
    let mut arena = NounArena::new();
    let cmd = arena.cord("command");
    let pow = arena.cord("pow");
    let artifact = cue_with_budget(&mut arena, ai_pow_artifact_jam, CueBudget::DEFAULT_WIRE, true)?;
    let root = arena.tuple(&[cmd, pow, artifact]);
    Ok(jam(&arena, root)?.bytes)
}

#[cfg(test)]
mod tests {
    use nockr_primitives::belt::Belt;

    use super::*;

    fn test_pkh(seed: u64) -> Digest {
        Digest([
            Belt::from_reduced(seed),
            Belt::from_reduced(seed + 1),
            Belt::from_reduced(seed + 2),
            Belt::from_reduced(seed + 3),
            Belt::from_reduced(seed + 4),
        ])
    }

    #[test]
    fn coinbase_split_post_aletheia_passes_validator_for_single_and_dual_shares() {
        let h = 198_701;
        let emission = block_emission_nicks(h);
        let fees = 123_457;
        let fund = emission / 5;

        // Single miner share.
        let pkh_a = test_pkh(10);
        let cb1 = build_coinbase_split_v1(h, emission, fees, &[(pkh_a, 1)]).expect("cb1");
        let page1 = Page {
            version: 1,
            digest: Digest::ZERO,
            pow: None,
            parent: Digest::ZERO,
            tx_ids: Vec::new(),
            coinbase: cb1.clone(),
            timestamp: 1,
            epoch_counter: 1,
            target: BigNum::from_u64(1),
            accumulated_work: BigNum::from_u64(1),
            height: h,
            msg: Vec::new(),
        };
        crate::validator::validate_coinbase(&page1, fees).expect("validate_coinbase single");
        if let CoinbaseSplit::V1(entries) = cb1 {
            assert_eq!(entries.len(), 2);
            let fund_amt = entries
                .iter()
                .find(|(k, _)| *k == *PROTOCOL_FUND_ADDRESS)
                .map(|(_, c)| *c);
            let miner_amt = entries.iter().find(|(k, _)| *k == pkh_a).map(|(_, c)| *c);
            assert_eq!(fund_amt, Some(fund));
            assert_eq!(miner_amt, Some((emission - fund) + fees));
        } else {
            panic!("expected V1 coinbase");
        }

        // Dual miner shares with non-divisible weights (1:2) so remainder must be handled cleanly.
        let pkh_b = test_pkh(20);
        let cb2 =
            build_coinbase_split_v1(h, emission, fees, &[(pkh_a, 1), (pkh_b, 2)]).expect("cb2");
        let mut page2 = page1;
        page2.coinbase = cb2;
        crate::validator::validate_coinbase(&page2, fees).expect("validate_coinbase dual");

        // Post-tail-end (`height > 16_144_876`) with emission == 0 && fees == 0 returns empty V1 split!
        let post_tail_h = 16_144_877u64;
        assert_eq!(block_emission_nicks(post_tail_h), 0);
        let cb_empty =
            build_coinbase_split_v1(post_tail_h, 0, 0, &[(pkh_a, 1), (pkh_b, 2)])
                .expect("post-tail zero emission + zero fees must return empty V1 split");
        assert_eq!(cb_empty, CoinbaseSplit::V1(Vec::new()));
        let mut page_empty = page2;
        page_empty.height = post_tail_h;
        page_empty.coinbase = cb_empty;
        crate::validator::validate_coinbase(&page_empty, 0)
            .expect("validate_coinbase empty post-tail");
    }

    #[test]
    fn poke_round_trip_enable_shares_and_pow() {
        let pkh_a = test_pkh(100);
        let pkh_b = test_pkh(200);

        let en_true = encode_enable_mining_poke(true).expect("encode enable true");
        assert_eq!(
            decode_miner_poke(&en_true).expect("decode"),
            MinerPoke::EnableMining(true)
        );
        let en_false = encode_enable_mining_poke(false).expect("encode enable false");
        assert_eq!(
            decode_miner_poke(&en_false).expect("decode"),
            MinerPoke::EnableMining(false)
        );

        let shares_jam =
            encode_set_mining_key_advanced_poke(&[(pkh_a, 70), (pkh_b, 30)]).expect("encode");
        assert_eq!(
            decode_miner_poke(&shares_jam).expect("decode"),
            MinerPoke::SetMiningShares(vec![(pkh_a, 70), (pkh_b, 30)])
        );

        // Synthetic AI-PoW artifact [%ai-pow [2 0xbeef] 0].
        let mut a = NounArena::new();
        let ai_tag = a.cord("ai-pow");
        let n_len = a.atom_u64(2);
        let n_dat = a.atom_u64(0xbeef);
        let nonce_cell = a.cell(n_len, n_dat);
        let cert = a.atom_u64(0);
        let art = a.tuple(&[ai_tag, nonce_cell, cert]);
        let art_jam = jam(&a, art).expect("jam").bytes;
        let ai_poke = encode_ai_pow_poke(&art_jam).expect("encode ai poke");
        match decode_miner_poke(&ai_poke).expect("decode ai poke") {
            MinerPoke::SubmitAiPow {
                pow_jam, nonce, ..
            } => {
                assert_eq!(pow_jam, art_jam);
                assert_eq!(nonce, Some(vec![0xef, 0xbe]));
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn effect_encoders_and_assemble_solved_block_round_trip() {
        use nockr_primitives::block::TAS_PUZZLE;
        use nockr_primitives::jam::blake3_jam;

        let pkh = test_pkh(77);
        let cb = build_coinbase_split_v1(198_701, block_emission_nicks(198_701), 0, &[(pkh, 1)])
            .expect("cb");
        let target = BigNum(BigUint::from(1u8) << 180);
        let page = Page {
            version: 1,
            digest: Digest::ZERO,
            pow: None,
            parent: test_pkh(55),
            tx_ids: Vec::new(),
            coinbase: cb,
            timestamp: 9_223_372_093_700_000_000,
            epoch_counter: 1,
            target: target.clone(),
            accumulated_work: BigNum::from_u64(1_000),
            height: 198_701,
            msg: Vec::new(),
        };
        let block_commitment = page.block_commitment().expect("commit");
        let ai_pow_commit_32 = page.ai_pow_commit_32().expect("ai commit");
        let target_le_32 = target_to_le_32_saturating(&page.target.0);
        let zk_tpl = BlockTemplate {
            puzzle_kind: PuzzleKind::Zk,
            page: page.clone(),
            block_commitment,
            ai_pow_commit_32,
            target_le_32,
            pow_len: POW_LEN,
            txs: Vec::new(),
            total_fees: 0,
            txs_size_bits: 0,
            block_size_bits: page.compute_size_without_txs().expect("sz"),
            template_id: block_commitment,
        };
        let ai_tpl = BlockTemplate {
            puzzle_kind: PuzzleKind::Ai,
            ..zk_tpl.clone()
        };

        // Verify %mine-zk effect noun layout.
        let zk_eff = encode_zk_mine_effect(&zk_tpl).expect("zk eff");
        let mut a = NounArena::new();
        let root = cue_with_budget(&mut a, &zk_eff, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let [h, v, c, t, pl] = a.as_tuple::<5>(root).expect("5-tuple");
        assert_eq!(a.as_atom_bytes_le(h).expect("h"), b"mine-zk");
        assert_eq!(a.as_u64(v).expect("v"), 5);
        assert_eq!(a.as_digest(c).expect("c"), block_commitment);
        assert_eq!(BigNum::decode_noun(&a, t).expect("t"), target);
        assert_eq!(a.as_u64(pl).expect("pl"), POW_LEN);

        // Verify %mine-ai effect noun layout.
        let ai_eff = encode_ai_mine_effect(&ai_tpl).expect("ai eff");
        let mut a2 = NounArena::new();
        let root2 = cue_with_budget(&mut a2, &ai_eff, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let [h2, v2, c2, t2, pl2, ht2] = a2.as_tuple::<6>(root2).expect("6-tuple");
        assert_eq!(a2.as_atom_bytes_le(h2).expect("h2"), b"mine-ai");
        assert_eq!(a2.as_u64(v2).expect("v2"), AI_POW_MINE_CANDIDATE_VERSION);
        assert_eq!(a2.as_digest(c2).expect("c2"), block_commitment);
        assert_eq!(blake3_jam(&a2, c2).expect("b3"), ai_pow_commit_32);
        assert_eq!(BigNum::decode_noun(&a2, t2).expect("t2"), target);
        assert_eq!(a2.as_u64(pl2).expect("pl2"), POW_LEN);
        assert_eq!(a2.as_u64(ht2).expect("ht2"), 198_701);

        // Assemble solved ZK block & verify digest + cross-puzzle rejection.
        let mut pa = NounArena::new();
        let ver = pa.atom_u64(5);
        let p_tag = pa.atom_u64(TAS_PUZZLE);
        let cn = pa.encode_digest(&block_commitment);
        let nn = pa.encode_digest(&test_pkh(999));
        let ln = pa.atom_u64(POW_LEN);
        let prod = pa.atom_u64(0);
        let pobj = pa.tuple(&[p_tag, cn, nn, ln, prod]);
        let objs = pa.list(&[pobj]);
        let z = pa.atom_u64(0);
        let zk_pow_root = pa.tuple(&[ver, objs, z, z]);
        let zk_pow_jam = jam(&pa, zk_pow_root).expect("jam zk pow").bytes;

        let (solved_page, full_hdr_jam, _) =
            assemble_solved_block(&zk_tpl, zk_pow_jam.clone()).expect("assemble zk");
        let decoded = Page::decode_jam(&full_hdr_jam).expect("decode full hdr");
        assert_eq!(decoded.digest, solved_page.digest);
        assert_eq!(decoded.compute_digest().expect("recompute"), solved_page.digest);
        assert!(assemble_solved_block(&ai_tpl, zk_pow_jam).is_err());
    }
}
