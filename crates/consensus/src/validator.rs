//! Full Nockchain block & transaction consensus validator (`BlockValidator`).
//!
//! Enforces every Nockchain consensus rule across all historical and active eras:
//! - Genesis & sparse checkpoints
//! - Version gating (`v0` `< 39_000`, `v1` `>= 39_000`)
//! - Header `block_id` recomputation & parent linkage
//! - Median-Time-Past (`MTP`) and max-future-timestamp (`+7200s`) checks
//! - Exact pre-ASERT epoch retargeting & post-ASERT dual-puzzle `aserti3-2d` targets
//! - Exact cross-puzzle `block_work_at` & `accumulated_work`
//! - Exact coinbase emission schedule + `014-aletheia` 80/20 protocol-fund split (`>= 65_500`)
//! - Exact block size limit (`<= 16_000_000` bits including proof reservation)
//! - Rayon-parallel transaction structural, Tip5 ID, fee, note-data, witness, Cheetah Schnorr,
//!   parent-hash binding (`>= 126_000`), and `014-aletheia` recovery/maturity (`>= 170_000`) validation
//! - Sequential UTXO conservation, double-spend rejection, and relative/absolute timelock enforcement
//! - **REAL** cryptographic PoW verification (Plonky3 recursive STARK for `%ai-pow`,
//!   FRI + DEEP-ALI STARK for ZK-PoW `v0/v1/v2/v3/v5`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use nockr_primitives::belt::Belt;
use nockr_primitives::block::{BlockError, CoinbaseSplit, Page, PowArtifact, PuzzleKind};
use nockr_primitives::cheetah::{batch_verify_belt_schnorr_parallel, CheetahPoint, SchnorrVerifyItem};
use nockr_primitives::constants::{
    block_emission_nicks, checkpoint_at, ASERT_PHASE_HEIGHT, BLOCKS_PER_EPOCH,
    COINBASE_TIMELOCK_MIN, CONSENSUS_BATCH_PHASE_HEIGHT, FUND_NOTE_FIRSTNAME, GENESIS_TARGET_ATOM,
    LOGOS_DUAL_PUZZLE_HEIGHT, MAX_AI_TARGET_ATOM, MAX_BLOCK_SIZE_BITS, MAX_COINBASE_SPLIT,
    MAX_FUTURE_TIMESTAMP_SECS, MAX_TARGET_ATOM, PROTOCOL_FUND_ADDRESS, URBIT_EPOCH_UNIX_OFFSET_SECS,
    V1_PHASE_HEIGHT,
};
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    extract_tx_id_from_noun, is_validated_tx_v1_wrapper, LegacySigEntry, LockPrimitive, Note,
    NoteName, NoteV0, NoteV1, RawTx, RawTxV0, RawTxV1, SpendV0, SpendV1, TimeLockIntent,
    TimeLockRange, ValidatedTxV1,
};
use nockr_primitives::zoon::{OrderedKey, ZTree};
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StoredHeader, StoredUtxo,
};
use num_bigint::BigUint;
use rayon::prelude::*;

use crate::ai_pow::{AiPowAccelMode, AiPowVerifier};
use crate::asert::{
    active_asert_anchor, block_work_at, compute_asert_target, compute_legacy_epoch_target,
    expected_legacy_epoch_counter, median_time_past, push_recent_timestamp,
    resets_dual_puzzle_state,
};
use crate::error::ConsensusError;
use crate::zk_pow::verify_zk_pow_structural_metadata;

/// Current local wall-clock timestamp converted to Nockchain Urbit `@da` seconds
/// (`Unix seconds + URBIT_EPOCH_UNIX_OFFSET_SECS`).
pub fn current_nockchain_secs() -> u64 {
    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    URBIT_EPOCH_UNIX_OFFSET_SECS.saturating_add(unix_secs)
}

/// Verification options for [`BlockValidator`].
#[derive(Clone, Debug)]
pub struct ValidationConfig {
    /// Enforce real cryptographic STARK / Plonky3 PoW verification (MUST be `true` in production!).
    pub verify_pow: bool,
    /// Enforce mainnet checkpoints (all 8 sparse checkpoints + all 28,500 dense legacy AI
    /// checkpoints `126_000..154_500`).
    pub enforce_checkpoints: bool,
    /// Enforce the `+7200s` (`MAX_FUTURE_TIMESTAMP_SECS`) future-timestamp cap on every
    /// non-genesis block validation (default `true`!).
    pub enforce_future_timestamp: bool,
    /// Optional deterministic wall-clock override (in Nockchain `@da` seconds) for offline/test
    /// replay. When `None` and `enforce_future_timestamp == true`, [`current_nockchain_secs`]
    /// is queried dynamically from `SystemTime::now()` on every block validation.
    pub now_nockchain_secs: Option<u64>,
    /// Optional directory for caching derived AI-PoW Plonky3 verifier setup buckets.
    pub ai_pow_cache_dir: Option<PathBuf>,
    /// Maximum concurrent Plonky3 recursive STARK verifications (`1` = low-RAM default;
    /// `2..=6` = faster parallel AI-PoW catch-up on servers with ample RAM).
    pub ai_verify_concurrency: usize,
    /// Acceleration backend for the Layer-0 preprocessed program commitment
    /// (`Auto` = Tier 2 GPU when available else Tier 1 fast CPU/SIMD, `CpuFast`, `Gpu`, `Reference`).
    pub ai_accel: AiPowAccelMode,
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            verify_pow: true,
            enforce_checkpoints: true,
            enforce_future_timestamp: true,
            now_nockchain_secs: None,
            ai_pow_cache_dir: None,
            ai_verify_concurrency: 1,
            ai_accel: AiPowAccelMode::Auto,
        }
    }
}

/// Result of full block validation, including the ready-to-commit [`BlockBundle`].
#[derive(Debug)]
pub struct ValidatedBlock {
    pub page: Page,
    pub puzzle_kind: PuzzleKind,
    pub total_fees: u64,
    pub block_size_bits: u64,
    pub total_sigs_verified: usize,
    pub bundle: BlockBundle,
}

/// Raw block triple `(raw_header_jam, optional_raw_pow_jam, raw_txs_jam)`.
pub type RawBlockInput = (Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>);

/// Pre-validated stateless cryptographic result for a single block (safe to compute
/// concurrently across CPU cores via Rayon before sequential UTXO commit!).
#[derive(Debug)]
pub struct StatelessValidatedBlock {
    pub page: Page,
    pub puzzle_kind: PuzzleKind,
    pub compact_header_jam: Vec<u8>,
    pub raw_pow_jam: Option<Vec<u8>>,
    pub total_fees: u64,
    pub block_size_bits: u64,
    pub total_sigs_verified: usize,
    decoded_txs: Vec<DecodedTxWork>,
    ordered_raw_txs: Vec<(Digest, Vec<u8>)>,
}

impl StatelessValidatedBlock {
    /// Number of decoded and statlessly validated transactions included in this block body.
    pub fn decoded_tx_count(&self) -> usize {
        self.decoded_txs.len()
    }
}

/// Opaque prevalidated block header returned by [`BlockValidator::prevalidate_header_against_parent_keep`].
///
/// Private fields prevent external callers from forging `pow_verified = true`, letting live gossip
/// skip redundant double PoW STARK verification when transactions arrive after a header precheck.
pub struct PrevalidatedHeader {
    decoded: DecodedBlockHeader,
    pow_verified: bool,
}

impl PrevalidatedHeader {
    pub fn page(&self) -> &Page {
        &self.decoded.page
    }
}

struct DecodedBlockHeader {
    page: Page,
    puzzle_kind: PuzzleKind,
    block_commitment: Option<Digest>,
    compact_header_jam: Vec<u8>,
    effective_pow_jam: Option<Vec<u8>>,
    raw_txs_jam: Vec<Vec<u8>>,
}

#[derive(Debug)]
struct DecodedTxWork {
    tx_id: Digest,
    raw_bytes: Vec<u8>,
    size_bits: u64,
    fee: u64,
    sigs_verified: usize,
    raw_v0: Option<RawTxV0>,
    raw_v1: Option<RawTxV1>,
    outputs_v0: Vec<NoteV0>,
    outputs_v1: Vec<NoteV1>,
}

/// Complete, zero-trust Nockchain block & transaction validator.
pub struct BlockValidator {
    config: ValidationConfig,
    ai_verifier: Arc<AiPowVerifier>,
}

impl BlockValidator {
    pub fn new(config: ValidationConfig) -> Result<Self, ConsensusError> {
        let ai_verifier = Arc::new(AiPowVerifier::with_options(
            config.ai_pow_cache_dir.clone(),
            config.ai_verify_concurrency.max(1),
            config.ai_accel,
        )?);
        Ok(Self {
            config,
            ai_verifier,
        })
    }

    pub fn ai_verifier(&self) -> &AiPowVerifier {
        &self.ai_verifier
    }

    /// Validate a standalone raw block `(header_jam, pow_jam, raw_txs)` against the current
    /// `NockrStore` state, returning a validated [`ValidatedBlock`] ready for `store.commit_block`.
    pub fn validate_block(
        &self,
        store: &NockrStore,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        raw_txs_jam: Vec<Vec<u8>>,
        allow_bootstrap_anchor: bool,
    ) -> Result<ValidatedBlock, ConsensusError> {
        let pre = self.prevalidate_block_stateless(raw_header_jam, raw_pow_jam, raw_txs_jam)?;
        self.finalize_prevalidated_block(store, pre, allow_bootstrap_anchor)
    }

    /// Run ALL expensive stateless cryptographic verification for a batch of blocks in parallel
    /// across CPU cores with **zero deadlock and zero Rayon thread starvation**:
    ///
    /// - **Stage 1 (Rayon):** Decode headers, checkpoints, `block_id`, and classify `%zk` vs `%ai`.
    /// - **Stage 2 (Rayon):** Verify ALL `%zk` STARK proofs and transactions across all CPU cores.
    /// - **Stage 3 (Dedicated bounded workers, NEVER blocking Rayon threads):** Verify `%ai`
    ///   Plonky3 recursive STARKs capped at `ai_verify_concurrency` (`1` = sequential on caller
    ///   thread for ~1.08 GiB RAM; `2..=6` = bounded `std::thread::scope` workers).
    pub fn prevalidate_blocks_parallel(
        &self,
        blocks: Vec<RawBlockInput>,
    ) -> Result<Vec<StatelessValidatedBlock>, ConsensusError> {
        let total = blocks.len();
        if total == 0 {
            return Ok(Vec::new());
        }

        // Stage 1: Cheap parallel header decode + classification (zero locks).
        let decoded: Vec<DecodedBlockHeader> = blocks
            .into_par_iter()
            .map(|(hdr, pow, txs)| self.decode_and_check_header(hdr, pow, txs))
            .collect::<Result<Vec<_>, _>>()?;

        let mut zk_jobs: Vec<(usize, DecodedBlockHeader)> = Vec::new();
        let mut ai_jobs: Vec<(usize, DecodedBlockHeader)> = Vec::new();
        for (idx, item) in decoded.into_iter().enumerate() {
            if item.puzzle_kind == PuzzleKind::Ai {
                ai_jobs.push((idx, item));
            } else {
                zk_jobs.push((idx, item));
            }
        }

        let mut slots: Vec<Option<StatelessValidatedBlock>> = (0..total).map(|_| None).collect();

        // Stage 2: Full Rayon parallelism for all ZK-PoW STARK blocks (zero contention!).
        if !zk_jobs.is_empty() {
            let zk_results: Vec<(usize, StatelessValidatedBlock)> = zk_jobs
                .into_par_iter()
                .map(|(idx, job)| Ok((idx, self.verify_decoded_block(job)?)))
                .collect::<Result<Vec<_>, ConsensusError>>()?;
            for (idx, val) in zk_results {
                slots[idx] = Some(val);
            }
        }

        // Stage 3: Bounded AI-PoW verification off the global Rayon pool so no Rayon worker
        // thread ever blocks on a mutex/condvar while Plonky3 or tx verification runs!
        // Reuse batch-scoped `2 × 88 MiB` L0 buffers across blocks, freeing them
        // automatically when this batch completes so idle RSS stays minimal.
        if !ai_jobs.is_empty() {
            let workers = self.config.ai_verify_concurrency.max(1).min(ai_jobs.len());
            let l0_pool = parking_lot::Mutex::new(
                Vec::<crate::fast_l0_commit::L0ScratchBuffers>::with_capacity(workers),
            );
            if workers == 1 {
                for (idx, job) in ai_jobs {
                    slots[idx] = Some(self.verify_decoded_block_inner(job, false, Some(&l0_pool))?);
                }
            } else {
                let job_slots: Vec<parking_lot::Mutex<Option<(usize, DecodedBlockHeader)>>> = ai_jobs
                    .into_iter()
                    .map(|j| parking_lot::Mutex::new(Some(j)))
                    .collect();
                let next_idx = AtomicUsize::new(0);
                let aborted = AtomicBool::new(false);
                let out_results: parking_lot::Mutex<Vec<(usize, StatelessValidatedBlock)>> =
                    parking_lot::Mutex::new(Vec::with_capacity(job_slots.len()));
                let first_err: parking_lot::Mutex<Option<ConsensusError>> =
                    parking_lot::Mutex::new(None);

                std::thread::scope(|s| {
                    for _ in 0..workers {
                        s.spawn(|| loop {
                            if aborted.load(Ordering::Relaxed) {
                                break;
                            }
                            let i = next_idx.fetch_add(1, Ordering::Relaxed);
                            if i >= job_slots.len() {
                                break;
                            }
                            let Some((orig_idx, job)) = job_slots[i].lock().take() else {
                                continue;
                            };
                            match self.verify_decoded_block_inner(job, false, Some(&l0_pool)) {
                                Ok(val) => out_results.lock().push((orig_idx, val)),
                                Err(e) => {
                                    aborted.store(true, Ordering::Relaxed);
                                    let mut err_guard = first_err.lock();
                                    if err_guard.is_none() {
                                        *err_guard = Some(e);
                                    }
                                    break;
                                }
                            }
                        });
                    }
                });

                if let Some(err) = first_err.into_inner() {
                    return Err(err);
                }
                for (idx, val) in out_results.into_inner() {
                    slots[idx] = Some(val);
                }
            }
        }

        Ok(slots.into_iter().flatten().collect())
    }

    /// Perform all stateless cryptographic validation for a single block (header decode,
    /// version gating, checkpoints, inline OR external PoW STARK/Plonky3 verification,
    /// `block_id` recomputation, tx Tip5 ID / fee / Cheetah Schnorr verification, block size,
    /// and coinbase/014-aletheia split).
    pub fn prevalidate_block_stateless(
        &self,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        raw_txs_jam: Vec<Vec<u8>>,
    ) -> Result<StatelessValidatedBlock, ConsensusError> {
        let decoded = self.decode_and_check_header(raw_header_jam, raw_pow_jam, raw_txs_jam)?;
        self.verify_decoded_block(decoded)
    }

    /// Perform full stateless header + cryptographic PoW validation WITHOUT requiring transaction
    /// bodies (used by tip discovery and competing-fork pre-chase filtering).
    ///
    /// Explicitly runs every stage in order so no header error can ever bypass PoW verification:
    /// 1. `decode_and_check_header` (strict wire decode, version, `msg.len() < 20`, epoch,
    ///    checkpoints, genesis invariants, live future-timestamp cap, `digest` recomputation,
    ///    `MissingPow`, `MAX_AI_TARGET_ATOM`).
    /// 2. Full cryptographic ZK-PoW STARK or AI-PoW Plonky3 verification when `verify_pow` is enabled.
    /// 3. `tx_ids` uniqueness + `compute_size_without_txs <= MAX_BLOCK_SIZE_BITS`.
    /// 4. Exact coinbase / `014-aletheia` 80/20 split check (`fees = 0` when `tx_ids.is_empty()`,
    ///    or `implied_fees = total_cb - emission` when `!tx_ids.is_empty()`).
    pub fn prevalidate_header_and_pow(
        &self,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
    ) -> Result<Page, ConsensusError> {
        self.prevalidate_header_against_parent(raw_header_jam, raw_pow_jam, None, None, true, true)
    }

    /// Prevalidate a wire block header against an optional canonical parent header + ASERT state
    /// BEFORE running expensive cryptographic PoW STARK verification or fetching transactions.
    ///
    /// Runs all O(1) structural, checkpoint, coinbase, header-size, and (when `parent_hdr` is
    /// provided) exact parent-derived `epoch_counter`, `timestamp >= mtp`, exact ASERT/legacy
    /// `target`, and exact `accumulated_work` checks BEFORE touching ZK-PoW / AI-PoW STARK
    /// verification. When `verify_pow_crypto` is `true`, also verifies cryptographic PoW
    /// against that exact canonical target.
    pub fn prevalidate_header_against_parent(
        &self,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        parent_hdr: Option<&StoredHeader>,
        parent_asert: Option<&PuzzleAsertRecord>,
        allow_bootstrap_anchor: bool,
        verify_pow_crypto: bool,
    ) -> Result<Page, ConsensusError> {
        let kept = self.prevalidate_header_against_parent_keep(
            raw_header_jam,
            raw_pow_jam,
            parent_hdr,
            parent_asert,
            allow_bootstrap_anchor,
            verify_pow_crypto,
        )?;
        Ok(kept.decoded.page)
    }

    /// Same as [`Self::prevalidate_header_against_parent`], returning an opaque
    /// [`PrevalidatedHeader`] that can be passed directly into [`Self::prevalidate_txs_with_header`]
    /// so cryptographic PoW STARK verification is never executed twice on live gossip blocks.
    pub fn prevalidate_header_against_parent_keep(
        &self,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        parent_hdr: Option<&StoredHeader>,
        parent_asert: Option<&PuzzleAsertRecord>,
        allow_bootstrap_anchor: bool,
        verify_pow_crypto: bool,
    ) -> Result<PrevalidatedHeader, ConsensusError> {
        let decoded = self.decode_and_check_header(raw_header_jam, raw_pow_jam, Vec::new())?;
        let page = &decoded.page;
        let puzzle_kind = decoded.puzzle_kind;

        // Reject duplicate tx_ids in header and enforce base header size cap in O(1).
        let mut seen_tx_ids: HashSet<Digest> = HashSet::with_capacity(page.tx_ids.len());
        for &id in &page.tx_ids {
            if !seen_tx_ids.insert(id) {
                return Err(ConsensusError::TxSetMismatch(format!(
                    "duplicate tx_id {id} in header"
                )));
            }
        }
        let header_size_bits = page.compute_size_without_txs()?;
        if header_size_bits > MAX_BLOCK_SIZE_BITS {
            return Err(ConsensusError::OversizedBlock {
                actual_bits: header_size_bits,
                max_bits: MAX_BLOCK_SIZE_BITS,
            });
        }

        let implied_fees = if page.tx_ids.is_empty() {
            0u64
        } else {
            let mut total_cb = 0u64;
            match &page.coinbase {
                CoinbaseSplit::V0(entries) => {
                    for (_, c) in entries {
                        total_cb = total_cb.checked_add(*c).ok_or_else(|| {
                            ConsensusError::InvalidCoinbase {
                                height: page.height,
                                reason: "coinbase sum overflow".into(),
                            }
                        })?;
                    }
                }
                CoinbaseSplit::V1(entries) => {
                    for (_, c) in entries {
                        total_cb = total_cb.checked_add(*c).ok_or_else(|| {
                            ConsensusError::InvalidCoinbase {
                                height: page.height,
                                reason: "coinbase sum overflow".into(),
                            }
                        })?;
                    }
                }
            }
            let emission = block_emission_nicks(page.height);
            total_cb
                .checked_sub(emission)
                .ok_or_else(|| ConsensusError::InvalidCoinbase {
                    height: page.height,
                    reason: format!("coinbase {total_cb} < block emission {emission}"),
                })?
        };
        validate_coinbase(page, implied_fees)?;

        // Enforce exact parent-derived linkage, epoch counter, MTP, target, and accumulated work
        // BEFORE running expensive STARK verification.
        if let Some(parent) = parent_hdr {
            let _ = self.validate_page_against_parent(
                page,
                puzzle_kind,
                parent,
                parent_asert,
                allow_bootstrap_anchor,
            )?;
        } else if page.height > 0 && !allow_bootstrap_anchor {
            return Err(ConsensusError::InvalidParent {
                height: page.height,
                parent: page.parent,
            });
        }

        let mut pow_verified = false;
        let require_pow_check = page.height > 0
            || !self.config.enforce_checkpoints
            || decoded.effective_pow_jam.is_some();
        if verify_pow_crypto && self.config.verify_pow && require_pow_check {
            let pow_bytes = decoded
                .effective_pow_jam
                .as_deref()
                .ok_or(ConsensusError::MissingPow {
                    height: page.height,
                })?;
            let commit = match decoded.block_commitment {
                Some(c) => c,
                None => page.block_commitment()?,
            };
            match puzzle_kind {
                PuzzleKind::Zk => {
                    let _ = crate::zk_pow::verify_page_zk_pow_with_commitment(page, pow_bytes, commit)?;
                }
                PuzzleKind::Ai => {
                    let _ = self
                        .ai_verifier
                        .verify_page_ai_pow_with_commitment(page, pow_bytes, commit, None)?;
                }
            }
            pow_verified = true;
        }

        Ok(PrevalidatedHeader {
            decoded,
            pow_verified,
        })
    }

    /// Complete stateless validation for a [`PrevalidatedHeader`] + transaction bodies without
    /// re-cueing the header or re-verifying PoW STARKs when `header.pow_verified` is already true.
    pub fn prevalidate_txs_with_header(
        &self,
        mut header: PrevalidatedHeader,
        raw_txs_jam: Vec<Vec<u8>>,
    ) -> Result<StatelessValidatedBlock, ConsensusError> {
        header.decoded.raw_txs_jam = raw_txs_jam;
        self.verify_decoded_block_inner(header.decoded, header.pow_verified, None)
    }

    /// Stage 1: Cheap header/PoW structural decode, version/epoch/msg/checkpoint/`block_id` checks.
    fn decode_and_check_header(
        &self,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        raw_txs_jam: Vec<Vec<u8>>,
    ) -> Result<DecodedBlockHeader, ConsensusError> {
        // 1. Decode wire header/page with strict DoS budgets (`u.pow`, when present, MUST be a cell).
        let mut page_arena = NounArena::new();
        let page_root =
            cue_with_budget(&mut page_arena, &raw_header_jam, CueBudget::DEFAULT_WIRE, true)?;
        let mut page = Page::decode_wire_noun(&page_arena, page_root)?;

        // 2. Version gating (`v0` `< 39_000`, `v1` `>= 39_000`) + header msg/epoch bounds.
        let expected_ver = if page.height >= V1_PHASE_HEIGHT { 1 } else { 0 };
        if page.version != expected_ver {
            return Err(ConsensusError::InvalidVersion {
                height: page.height,
                version: page.version,
            });
        }
        if page.height > 0 && page.msg.len() >= 20 {
            return Err(ConsensusError::Block(BlockError::Malformed(
                "page msg length must be < 20",
            )));
        }
        if page.epoch_counter >= BLOCKS_PER_EPOCH {
            return Err(ConsensusError::EpochCounterMismatch {
                height: page.height,
                expected: page.epoch_counter % BLOCKS_PER_EPOCH,
                actual: page.epoch_counter,
            });
        }

        // 3. Mainnet checkpoint pinning (all 8 sparse checkpoints + all 28,500 dense legacy AI
        //    checkpoints 126_000..154_500 per consensus.hoon:91-102, 147-163).
        if self.config.enforce_checkpoints {
            if let Some(expected) = checkpoint_at(page.height) {
                if page.digest != expected {
                    return Err(ConsensusError::CheckpointMismatch {
                        height: page.height,
                        expected,
                        actual: page.digest,
                    });
                }
            }
        }

        // 3b. Genesis block structural invariants (`inner.hoon:1427-1507`), enforced even when
        //     `enforce_checkpoints == false`!
        if page.height == 0 {
            let _ = Belt::new(page.timestamp).map_err(BlockError::Field)?;
            if !page.tx_ids.is_empty() || !raw_txs_jam.is_empty() {
                return Err(ConsensusError::TxSetMismatch(
                    "genesis block must contain zero transactions".into(),
                ));
            }
            if page.epoch_counter != 0 {
                return Err(ConsensusError::EpochCounterMismatch {
                    height: 0,
                    expected: 0,
                    actual: page.epoch_counter,
                });
            }
            match &page.coinbase {
                CoinbaseSplit::V0(entries) if entries.is_empty() => {}
                _ => {
                    return Err(ConsensusError::InvalidCoinbase {
                        height: 0,
                        reason: "genesis coinbase must be an empty V0 split".into(),
                    });
                }
            }
            if page.target.0 != *GENESIS_TARGET_ATOM {
                return Err(ConsensusError::TargetMismatch {
                    height: 0,
                    expected: GENESIS_TARGET_ATOM.clone(),
                    actual: page.target.0.clone(),
                });
            }
            let expected_genesis_work =
                block_work_at(0, PuzzleKind::Zk, &GENESIS_TARGET_ATOM);
            if page.accumulated_work.0 != expected_genesis_work {
                return Err(ConsensusError::AccumulatedWorkMismatch {
                    height: 0,
                    expected: expected_genesis_work,
                    actual: page.accumulated_work.0.clone(),
                });
            }
        } else if self.config.enforce_future_timestamp {
            // Early future-timestamp cap (`consensus.hoon:862`) before expensive PoW verification!
            let now_secs = self
                .config
                .now_nockchain_secs
                .unwrap_or_else(current_nockchain_secs);
            let max_allowed = now_secs.saturating_add(MAX_FUTURE_TIMESTAMP_SECS);
            if page.timestamp > max_allowed {
                return Err(ConsensusError::InvalidTimestamp {
                    timestamp: page.timestamp,
                    mtp: 0,
                    max_allowed,
                });
            }
        }

        // 4. Decode PoW artifact & recompute canonical `block_id` (supports BOTH external
        //    `raw_pow_jam` AND inline mainnet P2P `page.pow`!).
        let (puzzle_kind, block_commitment, effective_pow_jam, compact_header_jam) =
            if let Some(pow_bytes) = raw_pow_jam {
                // Reject headers that carry inline `pow` alongside external `raw_pow_jam` so a
                // malicious `/nock/sync/3` peer can never poison `headers.seg` or bloat pruned
                // headers with unvalidated inline PoW bytes.
                if page.pow.is_some() {
                    return Err(ConsensusError::Block(
                        nockr_primitives::block::BlockError::Malformed(
                            "raw_header_jam must not include inline pow when raw_pow_jam is supplied",
                        ),
                    ));
                }
                let mut pow_arena = NounArena::new();
                let pow_root =
                    cue_with_budget(&mut pow_arena, &pow_bytes, CueBudget::DEFAULT_WIRE, true)?;
                let pow = PowArtifact::decode_noun(&pow_arena, pow_root)?;
                let kind = pow.puzzle_kind();

                page.pow = Some(pow);
                let (recomputed_digest, commit) = page.compute_digest_with_commitment()?;
                if recomputed_digest != page.digest {
                    return Err(ConsensusError::DigestMismatch {
                        declared: page.digest,
                        computed: recomputed_digest,
                    });
                }
                (kind, Some(commit), Some(pow_bytes), raw_header_jam)
            } else if let Some(inline_pow) = page.pow.as_ref() {
                let kind = inline_pow.puzzle_kind();
                let pow_bytes = inline_pow.raw_jam().to_vec();

                let (recomputed_digest, commit) = page.compute_digest_with_commitment()?;
                if recomputed_digest != page.digest {
                    return Err(ConsensusError::DigestMismatch {
                        declared: page.digest,
                        computed: recomputed_digest,
                    });
                }

                // Split compact PoW-stripped header (~250B) from proof (~150-250KB) so
                // Tier-2 `headers.seg` stays tiny and `Pruned` mode reclaims ~95% disk space!
                let stripped_header = page.encode_header_without_pow_jam()?;
                (kind, Some(commit), Some(pow_bytes), stripped_header)
            } else if page.height == 0 && (!self.config.verify_pow || self.config.enforce_checkpoints)
            {
                let (recomputed_digest, commit) = page.compute_digest_with_commitment()?;
                if recomputed_digest != page.digest {
                    return Err(ConsensusError::DigestMismatch {
                        declared: page.digest,
                        computed: recomputed_digest,
                    });
                }
                (PuzzleKind::Zk, Some(commit), None, raw_header_jam)
            } else if self.config.verify_pow {
                return Err(ConsensusError::MissingPow {
                    height: page.height,
                });
            } else {
                (PuzzleKind::Zk, None, None, raw_header_jam)
            };

        // Enforce AI-PoW activation & minable target domain (`consensus.hoon:791-817`)
        // and height-gated ZK proof version / `puzzle_len` / `bpcan` even when `verify_pow = false`.
        if puzzle_kind == PuzzleKind::Ai {
            if page.height == 0 {
                return Err(ConsensusError::InvalidAiPow {
                    height: 0,
                    reason: "%ai-pow is forbidden on genesis block".into(),
                });
            }
            if page.height < LOGOS_DUAL_PUZZLE_HEIGHT {
                return Err(ConsensusError::InvalidAiPow {
                    height: page.height,
                    reason: format!(
                        "%ai-pow is forbidden before Logos height {LOGOS_DUAL_PUZZLE_HEIGHT}"
                    ),
                });
            }
            if page.target.0 > *MAX_AI_TARGET_ATOM {
                return Err(ConsensusError::InvalidAiPow {
                    height: page.height,
                    reason: format!(
                        "ai-pow target {} exceeds max_ai_target_atom {}",
                        page.target.0, *MAX_AI_TARGET_ATOM
                    ),
                });
            }
            if let Some(PowArtifact::Ai(ai)) = &page.pow {
                if !ai.resource_ok {
                    return Err(ConsensusError::InvalidAiPow {
                        height: page.height,
                        reason: "ai-pow artifact failed ai-pow-artifact-resource-ok".into(),
                    });
                }
            }
        } else {
            if page.height > 0 && (page.target.0 == BigUint::from(0u8) || page.target.0 > *MAX_TARGET_ATOM) {
                return Err(ConsensusError::InvalidZkPow {
                    height: page.height,
                    reason: format!(
                        "zk-pow target {} out of valid domain [1, max_target_atom]",
                        page.target.0
                    ),
                });
            }
            if let Some(pow_art) = &page.pow {
                match pow_art {
                    PowArtifact::Zk(zk) => {
                        verify_zk_pow_structural_metadata(page.height, zk)?;
                    }
                    PowArtifact::InvalidZk { .. } => {
                        return Err(ConsensusError::InvalidZkPow {
                            height: page.height,
                            reason: "ZK-PoW proof failed structural form:proof mold".into(),
                        });
                    }
                    PowArtifact::Ai(_) => {}
                }
            }
        }

        Ok(DecodedBlockHeader {
            page,
            puzzle_kind,
            block_commitment,
            compact_header_jam,
            effective_pow_jam,
            raw_txs_jam,
        })
    }

    /// Stage 2/3: Cryptographic PoW verification (ZK STARK or Plonky3 AI-PoW) + parallel tx
    /// validation + block size + coinbase/014-aletheia validation.
    fn verify_decoded_block(
        &self,
        decoded: DecodedBlockHeader,
    ) -> Result<StatelessValidatedBlock, ConsensusError> {
        self.verify_decoded_block_inner(decoded, false, None)
    }

    fn verify_decoded_block_inner(
        &self,
        decoded: DecodedBlockHeader,
        pow_already_verified: bool,
        l0_pool: Option<&parking_lot::Mutex<Vec<crate::fast_l0_commit::L0ScratchBuffers>>>,
    ) -> Result<StatelessValidatedBlock, ConsensusError> {
        let DecodedBlockHeader {
            page,
            puzzle_kind,
            block_commitment,
            compact_header_jam,
            effective_pow_jam,
            raw_txs_jam,
        } = decoded;

        let require_pow_check =
            page.height > 0 || !self.config.enforce_checkpoints || effective_pow_jam.is_some();
        if !pow_already_verified && self.config.verify_pow && require_pow_check {
            let pow_bytes = effective_pow_jam.as_deref().ok_or(ConsensusError::MissingPow {
                height: page.height,
            })?;
            let commit = match block_commitment {
                Some(c) => c,
                None => page.block_commitment()?,
            };
            match puzzle_kind {
                PuzzleKind::Zk => {
                    let _ =
                        crate::zk_pow::verify_page_zk_pow_with_commitment(&page, pow_bytes, commit)?;
                }
                PuzzleKind::Ai => {
                    let _ = self.ai_verifier.verify_page_ai_pow_with_commitment(
                        &page,
                        pow_bytes,
                        commit,
                        l0_pool,
                    )?;
                }
            }
        }

        // 5. Preflight header tx_id set uniqueness and body count BEFORE decoding or verifying any
        //    transactions, preventing uncommitted/duplicate tx payloads from burning
        //    CPU verification work before header commitment matching.
        let header_tx_set: HashSet<Digest> = page.tx_ids.iter().copied().collect();
        if header_tx_set.len() != page.tx_ids.len() {
            return Err(ConsensusError::TxSetMismatch(
                "duplicate tx_id entries in page.tx_ids".into(),
            ));
        }
        if raw_txs_jam.len() > page.tx_ids.len() {
            return Err(ConsensusError::TxSetMismatch(format!(
                "block body has {} txs, header commits to {}",
                raw_txs_jam.len(),
                page.tx_ids.len()
            )));
        }

        // 6. Decode and cryptographically validate ALL committed transactions in parallel via Rayon!
        let height = page.height;
        let allow_v0 = height < V1_PHASE_HEIGHT;
        let allow_v1 = height >= V1_PHASE_HEIGHT;
        let seen_declared_tx_ids =
            std::sync::Mutex::new(HashSet::<Digest>::with_capacity(raw_txs_jam.len()));
        let decoded_txs: Vec<DecodedTxWork> = raw_txs_jam
            .into_par_iter()
            .map(|tx_bytes| -> Result<DecodedTxWork, ConsensusError> {
                let mut arena = NounArena::new();
                let root =
                    cue_with_budget(&mut arena, &tx_bytes, CueBudget::CONSENSUS_TX, true)?;

                // O(1) header-only tx_id preflight: reject uncommitted or duplicate tx blobs
                // BEFORE full decode, `compute_id`, or Schnorr verification!
                let declared_tx_id = extract_tx_id_from_noun(&arena, root)?;
                if !header_tx_set.contains(&declared_tx_id) {
                    return Err(ConsensusError::TxSetMismatch(format!(
                        "transaction {declared_tx_id} not committed in page.tx_ids"
                    )));
                }
                {
                    let mut seen = seen_declared_tx_ids
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if !seen.insert(declared_tx_id) {
                        return Err(ConsensusError::TxSetMismatch(format!(
                            "duplicate transaction {declared_tx_id} in block"
                        )));
                    }
                }

                // Accept either raw-tx `[%1 id spends]` or validated tx `[%1 raw-tx size outputs]`,
                // dispatching structurally in O(1), decoding ONLY `raw-tx` (never discarded
                // `outputs`), and always persisting canonical bare `raw-tx` jam bytes.
                let (raw_tx, canonical_raw_bytes, raw_size_bits) =
                    if allow_v1 && is_validated_tx_v1_wrapper(&arena, root) {
                        let (v1, raw_id) = ValidatedTxV1::decode_raw_only(&arena, root)?;
                        let rejam = jam(&arena, raw_id)?;
                        (RawTx::V1(v1), rejam.bytes, rejam.bit_len as u64)
                    } else {
                        let raw =
                            RawTx::decode_noun_with_gates(&arena, root, allow_v0, allow_v1)?;
                        let rejam = jam(&arena, root)?;
                        (raw, rejam.bytes, rejam.bit_len as u64)
                    };

                let tx_id = raw_tx.id();
                let computed = raw_tx.compute_id()?;
                if computed != tx_id {
                    return Err(ConsensusError::InvalidTransaction {
                        tx_id,
                        reason: format!("tx id mismatch: computed {computed}"),
                    });
                }

                let fee = raw_tx.total_fee()?;
                let mut raw_v0 = None;
                let mut raw_v1 = None;
                let mut outputs_v0 = Vec::new();
                let mut outputs_v1 = Vec::new();
                let mut final_raw_bytes = canonical_raw_bytes;
                let mut final_size_bits = raw_size_bits;
                let sigs_verified = match raw_tx {
                    RawTx::V1(v1) => {
                        if height < V1_PHASE_HEIGHT {
                            return Err(ConsensusError::InvalidTransaction {
                                tx_id,
                                reason: "v1 transaction forbidden at v0 height".into(),
                            });
                        }
                        if v1.spends.is_empty() {
                            return Err(ConsensusError::InvalidTransaction {
                                tx_id,
                                reason: "v1 transaction must have at least one spend".into(),
                            });
                        }
                        for (_, spend) in &v1.spends {
                            if spend.seeds().is_empty() {
                                return Err(ConsensusError::InvalidTransaction {
                                    tx_id,
                                    reason: "v1 spend must have at least one seed".into(),
                                });
                            }
                        }
                        let min_fee = v1.calculate_min_fee(height)?;
                        if fee < min_fee {
                            return Err(ConsensusError::InvalidTransaction {
                                tx_id,
                                reason: format!("fee {fee} < min_fee {min_fee}"),
                            });
                        }
                        // Validate original body and outputs FIRST (never repairing invalid pins).
                        let outputs = v1.build_outputs(height)?;
                        validate_v1_seed_output_sources(tx_id, &v1, &outputs)?;
                        let sigs = v1.verify_all_witnesses_parallel(height, None)?;
                        // Deterministically canonicalize un-hashed, unsigned v1 fields so block
                        // sizing (`MAX_BLOCK_SIZE_BITS`) and persisted raw tx bytes are confluent
                        // across all valid same-`tx_id` wire variants.
                        let (canon_v1, canon_bytes, canon_bits) =
                            v1.canonicalize_with_jam(final_raw_bytes, final_size_bits)?;
                        let canon_outputs = if canon_v1 == v1 {
                            outputs
                        } else {
                            canon_v1.build_outputs(height)?
                        };
                        final_raw_bytes = canon_bytes;
                        final_size_bits = canon_bits;
                        raw_v1 = Some(canon_v1);
                        outputs_v1 = canon_outputs;
                        sigs
                    }
                    RawTx::V0(v0) => {
                        if height >= V1_PHASE_HEIGHT {
                            return Err(ConsensusError::InvalidTransaction {
                                tx_id,
                                reason: "v0 transaction forbidden at v1 height".into(),
                            });
                        }
                        let outputs = validate_v0_stateless_with_outputs(tx_id, &v0, height)?;
                        let sigs = verify_v0_signatures_checked(tx_id, &v0)?;
                        raw_v0 = Some(v0);
                        outputs_v0 = outputs;
                        sigs
                    }
                };

                Ok(DecodedTxWork {
                    tx_id,
                    raw_bytes: final_raw_bytes,
                    size_bits: final_size_bits,
                    fee,
                    sigs_verified,
                    raw_v0,
                    raw_v1,
                    outputs_v0,
                    outputs_v1,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        // 7. Reorder transactions into the EXACT canonical `~(tap z-in page.tx_ids)` order
        //    (`consensus.hoon:952-955`, `zoon.hoon:245-251`) so intra-block TX chaining executes
        //    identically to Hoon!
        let canonical_tx_order = canonical_tx_id_tap_order(&page.tx_ids)?;
        let mut by_id: HashMap<Digest, DecodedTxWork> = HashMap::with_capacity(decoded_txs.len());
        let mut total_fees: u64 = 0;
        let mut total_sigs_verified: usize = 0;
        let mut block_size_bits = page.compute_size_without_txs()?;

        for dt in decoded_txs {
            if !header_tx_set.contains(&dt.tx_id) {
                return Err(ConsensusError::TxSetMismatch(format!(
                    "transaction {} not committed in page.tx_ids",
                    dt.tx_id
                )));
            }
            if by_id.contains_key(&dt.tx_id) {
                return Err(ConsensusError::TxSetMismatch(format!(
                    "duplicate transaction {} in block",
                    dt.tx_id
                )));
            }
            total_fees = total_fees
                .checked_add(dt.fee)
                .ok_or_else(|| ConsensusError::InvalidCoinbase {
                    height,
                    reason: "fee sum overflow".into(),
                })?;
            block_size_bits = block_size_bits.saturating_add(dt.size_bits);
            total_sigs_verified += dt.sigs_verified;
            by_id.insert(dt.tx_id, dt);
        }

        let mut ordered_decoded_txs: Vec<DecodedTxWork> = Vec::with_capacity(by_id.len());
        let mut ordered_raw_txs: Vec<(Digest, Vec<u8>)> = Vec::with_capacity(by_id.len());
        for tid in canonical_tx_order {
            if let Some(dt) = by_id.remove(&tid) {
                ordered_raw_txs.push((dt.tx_id, dt.raw_bytes.clone()));
                ordered_decoded_txs.push(dt);
            }
        }
        let decoded_txs = ordered_decoded_txs;

        // 7. Enforce exact max block size (`<= 16_000_000` bits).
        if block_size_bits > MAX_BLOCK_SIZE_BITS {
            return Err(ConsensusError::OversizedBlock {
                actual_bits: block_size_bits,
                max_bits: MAX_BLOCK_SIZE_BITS,
            });
        }

        // 8. Validate coinbase emission & `014-aletheia` 80/20 protocol-fund split (`>= 65_500`).
        validate_coinbase(&page, total_fees)?;

        Ok(StatelessValidatedBlock {
            page,
            puzzle_kind,
            compact_header_jam,
            raw_pow_jam: effective_pow_jam,
            total_fees,
            block_size_bits,
            total_sigs_verified,
            decoded_txs,
            ordered_raw_txs,
        })
    }

    /// Perform fast sequential stateful validation (parent linkage, MTP, accumulated work,
    /// full tx-set completeness, UTXO conservation & timelocks) against `store`.
    pub fn finalize_prevalidated_block(
        &self,
        store: &NockrStore,
        pre: StatelessValidatedBlock,
        allow_bootstrap_anchor: bool,
    ) -> Result<ValidatedBlock, ConsensusError> {
        let snap = store.read_snapshot()?;
        let parent_hdr = if pre.page.height > 0 {
            snap.get_header_by_hash(&pre.page.parent)?
        } else {
            None
        };
        let parent_asert = match &parent_hdr {
            Some(parent) => snap.get_asert_state(&parent.digest)?,
            None => None,
        };
        self.finalize_prevalidated_block_with_parent(
            &snap,
            parent_hdr.as_ref(),
            parent_asert.as_ref(),
            pre,
            allow_bootstrap_anchor,
        )
    }

    /// Perform sequential stateful validation across a contiguous batch of prevalidated blocks
    /// extending the current canonical tip under ONE read-only MVCC snapshot and an in-memory
    /// [`UtxoOverlay`], ready for atomic batched persistence.
    ///
    /// On any validation error, `store` is 100% untouched. Once a tip exists (either before the
    /// batch or after committing block 0 of an anchor batch), every subsequent block enforces
    /// strict sequential `height == prev_h + 1 && parent == prev_hash` linkage and clears
    /// `bundle.allow_bootstrap_anchor = false`.
    pub fn finalize_prevalidated_batch(
        &self,
        store: &NockrStore,
        prevalidated: Vec<StatelessValidatedBlock>,
        allow_bootstrap_anchor: bool,
    ) -> Result<Vec<ValidatedBlock>, ConsensusError> {
        if prevalidated.is_empty() {
            return Ok(Vec::new());
        }
        let snap = store.read_snapshot()?;
        let initial_tip = snap.tip()?;
        let mut current_parent_hdr = match initial_tip {
            Some((h, _)) => snap.get_header_by_height(h)?,
            None => None,
        };
        let mut current_parent_asert = match &current_parent_hdr {
            Some(p) => snap.get_asert_state(&p.digest)?,
            None => None,
        };
        let mut overlay = UtxoOverlay::new(&snap);
        let mut out = Vec::with_capacity(prevalidated.len());

        for pre in prevalidated {
            if pre.decoded_tx_count() != pre.page.tx_ids.len() {
                return Err(ConsensusError::TxSetMismatch(format!(
                    "block body has {} txs, header commits to {}",
                    pre.decoded_tx_count(),
                    pre.page.tx_ids.len()
                )));
            }
            if let Some(parent) = &current_parent_hdr {
                if pre.page.height != parent.height.saturating_add(1)
                    || pre.page.parent != parent.digest
                {
                    return Err(ConsensusError::InvalidParent {
                        height: pre.page.height,
                        parent: pre.page.parent,
                    });
                }
            }
            let had_tip = current_parent_hdr.is_some();
            let mut validated = self.finalize_prevalidated_block_with_parent(
                &overlay,
                current_parent_hdr.as_ref(),
                current_parent_asert.as_ref(),
                pre,
                allow_bootstrap_anchor,
            )?;
            if had_tip {
                validated.bundle.allow_bootstrap_anchor = false;
            }
            for name in &validated.bundle.spent_names {
                overlay.remove(name);
            }
            for utxo in &validated.bundle.created_utxos {
                overlay.insert(utxo.clone());
            }
            current_parent_hdr = Some(validated.bundle.header.clone());
            current_parent_asert = Some(validated.bundle.asert_record.clone());
            out.push(validated);
        }
        Ok(out)
    }

    /// Validate an entire competing fork branch sequentially against the exact historical state
    /// at `common_ancestor` using ONE read-only MVCC snapshot and an in-memory UTXO/header/ASERT
    /// overlay, touching ZERO bytes of MDBX or `StaticFiles`!
    ///
    /// Reconstructs the exact UTXO set at `common_ancestor` by walking canonical `UndoBlock`s
    /// backward from the current canonical tip down to `common_ancestor + 1` in-memory (newest to
    /// oldest, applying `created_names` removal then `spent_utxos` restoration per block), then
    /// sequentially runs the exact stateful block validator across every block in `prevalidated`.
    ///
    /// If ANY block fails validation, returns `Err` with `store` 100% untouched. On success,
    /// returns `Vec<ValidatedBlock>` ready for atomic `store.apply_reorg(common_ancestor, bundles)`.
    pub fn validate_competing_branch_against_ancestor(
        &self,
        store: &NockrStore,
        common_ancestor: u64,
        prevalidated: Vec<StatelessValidatedBlock>,
    ) -> Result<Vec<ValidatedBlock>, ConsensusError> {
        let snap = store.read_snapshot()?;
        let Some((tip_height, tip_hash)) = snap.tip()? else {
            return Err(nockr_storage::StorageError::InvalidReorg(
                "cannot validate competing branch against empty store".into(),
            )
            .into());
        };
        if common_ancestor > tip_height {
            return Err(nockr_storage::StorageError::InvalidReorg(format!(
                "common ancestor {common_ancestor} > current tip {tip_height}"
            ))
            .into());
        }

        let Some(mut current_parent_hdr) = snap.get_header_by_height(common_ancestor)? else {
            return Err(nockr_storage::StorageError::InvalidReorg(format!(
                "missing canonical header at common ancestor height {common_ancestor}"
            ))
            .into());
        };
        let Some(mut current_parent_asert) = snap.get_asert_state(&current_parent_hdr.digest)?
        else {
            return Err(nockr_storage::StorageError::InvalidReorg(format!(
                "missing ASERT state at common ancestor height {common_ancestor} ({})",
                current_parent_hdr.digest
            ))
            .into());
        };

        // Reconstruct exact UTXO set at `common_ancestor` in memory by walking UndoBlocks
        // backward from `tip_height` down to `common_ancestor + 1` (newest to oldest).
        let mut overlay = UtxoOverlay::new(&snap);
        let mut cur_h = tip_height;
        let mut expected_hash = tip_hash;
        while cur_h > common_ancestor {
            let Some(undo) = snap.get_undo_block(cur_h)? else {
                return Err(nockr_storage::StorageError::InvalidReorg(format!(
                    "missing undo log at height {cur_h} (exceeds pruned undo horizon)"
                ))
                .into());
            };
            if undo.block_hash != expected_hash {
                return Err(nockr_storage::StorageError::InvalidReorg(format!(
                    "undo block hash mismatch at height {cur_h}: expected {expected_hash}, got {}",
                    undo.block_hash
                ))
                .into());
            }
            // Match `revert_to_height_in_txn` (`mdbx.rs:736-749`) verbatim:
            // 1. Remove UTXOs created by block `cur_h`.
            for name in &undo.created_names {
                overlay.remove(name);
            }
            // 2. Restore UTXOs spent by block `cur_h`.
            for utxo in &undo.spent_utxos {
                overlay.insert(utxo.clone());
            }
            match (undo.prev_tip_height, undo.prev_tip_hash) {
                (Some(prev_h), Some(prev_hash)) if prev_h < cur_h => {
                    cur_h = prev_h;
                    expected_hash = prev_hash;
                }
                _ => {
                    return Err(nockr_storage::StorageError::InvalidReorg(format!(
                        "undo chain terminated at height {cur_h} before reaching common ancestor {common_ancestor}"
                    ))
                    .into());
                }
            }
        }
        if cur_h != common_ancestor || expected_hash != current_parent_hdr.digest {
            return Err(nockr_storage::StorageError::InvalidReorg(format!(
                "undo walk landed at ({cur_h}, {expected_hash}) != common ancestor ({common_ancestor}, {})",
                current_parent_hdr.digest
            ))
            .into());
        }

        let mut validated_branch = Vec::with_capacity(prevalidated.len());
        for pre in prevalidated {
            let validated = self.finalize_prevalidated_block_with_parent(
                &overlay,
                Some(&current_parent_hdr),
                Some(&current_parent_asert),
                pre,
                false,
            )?;
            // Advance the in-memory overlay identically to `mdbx::commit_block_in_txn`:
            // delete parent-epoch spent UTXOs first, then insert net created UTXOs.
            for name in &validated.bundle.spent_names {
                overlay.remove(name);
            }
            for utxo in &validated.bundle.created_utxos {
                overlay.insert(utxo.clone());
            }
            current_parent_hdr = validated.bundle.header.clone();
            current_parent_asert = validated.bundle.asert_record.clone();
            validated_branch.push(validated);
        }

        Ok(validated_branch)
    }

    /// Validate exact parent linkage, `epoch_counter`, MTP (`timestamp >= mtp`), future
    /// timestamp bound, exact ASERT/legacy `target`, and exact cross-puzzle `accumulated_work`,
    /// returning the updated [`PuzzleAsertRecord`] for `page`.
    fn validate_page_against_parent(
        &self,
        page: &Page,
        puzzle_kind: PuzzleKind,
        parent: &StoredHeader,
        parent_asert_opt: Option<&PuzzleAsertRecord>,
        allow_bootstrap_anchor: bool,
    ) -> Result<PuzzleAsertRecord, ConsensusError> {
        if page.parent != parent.digest || page.height != parent.height + 1 {
            return Err(ConsensusError::InvalidParent {
                height: page.height,
                parent: page.parent,
            });
        }

        // Exact epoch_counter progression (`consensus.hoon:824-835`).
        let expected_ec = expected_legacy_epoch_counter(page.height, parent.epoch_counter);
        if page.epoch_counter != expected_ec {
            return Err(ConsensusError::EpochCounterMismatch {
                height: page.height,
                expected: expected_ec,
                actual: page.epoch_counter,
            });
        }

        let parent_asert = match parent_asert_opt {
            Some(rec) => rec.clone(),
            None if allow_bootstrap_anchor => PuzzleAsertRecord::default(),
            None => {
                return Err(ConsensusError::InvalidParent {
                    height: page.height,
                    parent: page.parent,
                });
            }
        };
        let parent_has_full_mtp =
            parent.height < 11 || parent_asert.recent_timestamps.len() >= 11;
        let mtp = median_time_past(&parent_asert.recent_timestamps);
        // `consensus.hoon:859`: `gte timestamp min-timestamp` -> reject strictly `< mtp`!
        if !parent_asert.recent_timestamps.is_empty() && page.timestamp < mtp {
            return Err(ConsensusError::InvalidTimestamp {
                timestamp: page.timestamp,
                mtp,
                max_allowed: u64::MAX,
            });
        }
        if self.config.enforce_future_timestamp {
            let now_secs = self
                .config
                .now_nockchain_secs
                .unwrap_or_else(current_nockchain_secs);
            let max_allowed = now_secs.saturating_add(MAX_FUTURE_TIMESTAMP_SECS);
            if page.timestamp > max_allowed {
                return Err(ConsensusError::InvalidTimestamp {
                    timestamp: page.timestamp,
                    mtp,
                    max_allowed,
                });
            }
        }

        // Dual-puzzle branch-local state (`derived.hoon:78-93`, `consensus.hoon:474-553`).
        let (prev_zk_count, prev_ai_count, prev_zk_mtp, prev_ai_mtp) =
            if resets_dual_puzzle_state(page.height) || parent.height < LOGOS_DUAL_PUZZLE_HEIGHT {
                (0u64, 0u64, None, None)
            } else {
                (
                    parent_asert.zk_count,
                    parent_asert.ai_count,
                    parent_asert.last_zk_mtp,
                    parent_asert.last_ai_mtp,
                )
            };

        // Exact target equality (`consensus.hoon:873-884`):
        // - Pre-ASERT (`1..65_499`): constant within epoch, retargets at `epoch_counter == 0`.
        // - Single-puzzle ZK ASERT (`65_500..125_999`): `compute-target-asert`.
        // - Dual-puzzle ZK/AI ASERT (`>= 126_000`): branch-local per-puzzle virtual height.
        if page.height < ASERT_PHASE_HEIGHT {
            if page.epoch_counter == 0 {
                if parent_asert.has_epoch_start && parent_has_full_mtp {
                    if mtp < parent_asert.epoch_start_mtp {
                        return Err(ConsensusError::InvalidTimestamp {
                            timestamp: mtp,
                            mtp: parent_asert.epoch_start_mtp,
                            max_allowed: u64::MAX,
                        });
                    }
                    let epoch_duration = mtp - parent_asert.epoch_start_mtp;
                    let expected_target =
                        compute_legacy_epoch_target(&parent.target.0, epoch_duration);
                    if page.target.0 != expected_target {
                        return Err(ConsensusError::TargetMismatch {
                            height: page.height,
                            expected: expected_target,
                            actual: page.target.0.clone(),
                        });
                    }
                } else if !allow_bootstrap_anchor {
                    return Err(ConsensusError::InvalidZkPow {
                        height: page.height,
                        reason: format!(
                            "missing epoch-start MTP / full MTP window for retarget at height {}",
                            page.height
                        ),
                    });
                }
            } else if page.target.0 != parent.target.0 {
                return Err(ConsensusError::TargetMismatch {
                    height: page.height,
                    expected: parent.target.0.clone(),
                    actual: page.target.0.clone(),
                });
            }
        } else if page.height < LOGOS_DUAL_PUZZLE_HEIGHT {
            if let Some(anc) = active_asert_anchor(PuzzleKind::Zk, page.height) {
                let anchor_ts = anc.fixed_min_timestamp.or(parent_asert.zk_anchor_mtp);
                match (anchor_ts, parent_has_full_mtp) {
                    (Some(anchor_min_ts), true) => {
                        let expected_target = compute_asert_target(
                            &anc.anchor_target,
                            anchor_min_ts,
                            anc.activation_height - 1,
                            mtp,
                            page.height,
                            anc.ideal_block_time,
                            anc.half_life,
                            &anc.max_target,
                        );
                        if page.target.0 != expected_target {
                            return Err(ConsensusError::TargetMismatch {
                                height: page.height,
                                expected: expected_target,
                                actual: page.target.0.clone(),
                            });
                        }
                    }
                    _ if !allow_bootstrap_anchor => {
                        return Err(ConsensusError::InvalidZkPow {
                            height: page.height,
                            reason: format!(
                                "missing ZK ASERT anchor MTP or full MTP window at height {}",
                                page.height
                            ),
                        });
                    }
                    _ => {}
                }
            }
        } else if let Some(anc) = active_asert_anchor(puzzle_kind, page.height) {
            let anchor_ts = anc.fixed_min_timestamp.or(match puzzle_kind {
                PuzzleKind::Zk => parent_asert.zk_anchor_mtp,
                PuzzleKind::Ai => parent_asert.ai_anchor_mtp,
            });
            match anchor_ts {
                Some(anchor_min_ts) => {
                    let (virtual_height, latest_min_ts) = match puzzle_kind {
                        PuzzleKind::Zk => {
                            (prev_zk_count + 1, prev_zk_mtp.unwrap_or(anchor_min_ts))
                        }
                        PuzzleKind::Ai => {
                            (prev_ai_count + 1, prev_ai_mtp.unwrap_or(anchor_min_ts))
                        }
                    };
                    let expected_target = compute_asert_target(
                        &anc.anchor_target,
                        anchor_min_ts,
                        0,
                        latest_min_ts,
                        virtual_height,
                        anc.ideal_block_time,
                        anc.half_life,
                        &anc.max_target,
                    );
                    if page.target.0 != expected_target {
                        return Err(ConsensusError::TargetMismatch {
                            height: page.height,
                            expected: expected_target,
                            actual: page.target.0.clone(),
                        });
                    }
                }
                None if !allow_bootstrap_anchor => {
                    return Err(match puzzle_kind {
                        PuzzleKind::Zk => ConsensusError::InvalidZkPow {
                            height: page.height,
                            reason: format!(
                                "missing ZK ASERT anchor MTP state at height {}",
                                page.height
                            ),
                        },
                        PuzzleKind::Ai => ConsensusError::InvalidAiPow {
                            height: page.height,
                            reason: format!(
                                "missing AI ASERT anchor MTP state at height {}",
                                page.height
                            ),
                        },
                    });
                }
                None => {}
            }
        }

        // Exact cross-puzzle `accumulated_work = parent.accumulated_work + block_work_at(...)`!
        let block_work = block_work_at(page.height, puzzle_kind, &page.target.0);
        let expected_acc_work = &parent.accumulated_work.0 + &block_work;
        if page.accumulated_work.0 != expected_acc_work {
            return Err(ConsensusError::AccumulatedWorkMismatch {
                height: page.height,
                expected: expected_acc_work,
                actual: page.accumulated_work.0.clone(),
            });
        }

        let mut asert_record = parent_asert.clone();
        asert_record.recent_timestamps =
            push_recent_timestamp(&parent_asert.recent_timestamps, page.timestamp);
        let block_has_full_mtp =
            page.height < 11 || asert_record.recent_timestamps.len() >= 11;
        let block_mtp = median_time_past(&asert_record.recent_timestamps);

        // Update pre-ASERT epoch start tracking (`consensus.hoon:735-743`).
        if page.epoch_counter == 0 {
            asert_record.has_epoch_start = parent_has_full_mtp;
            asert_record.epoch_start_mtp = mtp;
        } else {
            asert_record.has_epoch_start = parent_asert.has_epoch_start;
            asert_record.epoch_start_mtp = parent_asert.epoch_start_mtp;
        }

        // Update dynamic ASERT anchor MTP cache for children (`consensus.hoon:555-577`).
        asert_record.zk_anchor_mtp = next_dynamic_anchor_mtp(
            PuzzleKind::Zk,
            page.height,
            block_has_full_mtp,
            block_mtp,
            parent_has_full_mtp,
            mtp,
            parent_asert.zk_anchor_mtp,
        );
        asert_record.ai_anchor_mtp = next_dynamic_anchor_mtp(
            PuzzleKind::Ai,
            page.height,
            block_has_full_mtp,
            block_mtp,
            parent_has_full_mtp,
            mtp,
            parent_asert.ai_anchor_mtp,
        );

        // Update post-AI branch-local puzzle counts & head MTPs (`derived.hoon:78-93`).
        if page.height >= LOGOS_DUAL_PUZZLE_HEIGHT {
            match puzzle_kind {
                PuzzleKind::Zk => {
                    asert_record.zk_count = prev_zk_count + 1;
                    asert_record.ai_count = prev_ai_count;
                    asert_record.last_zk_mtp = block_has_full_mtp.then_some(block_mtp);
                    asert_record.last_ai_mtp = prev_ai_mtp;
                }
                PuzzleKind::Ai => {
                    asert_record.zk_count = prev_zk_count;
                    asert_record.ai_count = prev_ai_count + 1;
                    asert_record.last_zk_mtp = prev_zk_mtp;
                    asert_record.last_ai_mtp = block_has_full_mtp.then_some(block_mtp);
                }
            }
        }
        match puzzle_kind {
            PuzzleKind::Zk => {
                asert_record.last_zk_height = Some(page.height);
                asert_record.last_zk_hash = Some(page.digest);
            }
            PuzzleKind::Ai => {
                asert_record.last_ai_height = Some(page.height);
                asert_record.last_ai_hash = Some(page.digest);
            }
        }
        Ok(asert_record)
    }

    /// Core sequential stateful validation parameterized over any read-only [`UtxoView`]
    /// (live `MdbxReadSnapshot` or ancestor-reconstructed in-memory [`UtxoOverlay`]).
    fn finalize_prevalidated_block_with_parent<V: UtxoView>(
        &self,
        base_utxos: &V,
        parent_hdr: Option<&StoredHeader>,
        parent_asert_opt: Option<&PuzzleAsertRecord>,
        pre: StatelessValidatedBlock,
        allow_bootstrap_anchor: bool,
    ) -> Result<ValidatedBlock, ConsensusError> {
        let StatelessValidatedBlock {
            page,
            puzzle_kind,
            compact_header_jam,
            raw_pow_jam,
            total_fees,
            block_size_bits,
            total_sigs_verified,
            decoded_txs,
            ordered_raw_txs,
        } = pre;
        let height = page.height;

        if decoded_txs.len() != page.tx_ids.len() {
            return Err(ConsensusError::TxSetMismatch(format!(
                "block body has {} txs, header commits to {}",
                decoded_txs.len(),
                page.tx_ids.len()
            )));
        }

        // Parent linkage, timestamp/MTP (`>=` per consensus.hoon:859!), and accumulated work checks.
        let mut asert_record = PuzzleAsertRecord::default();
        if let Some(parent) = parent_hdr {
            asert_record = self.validate_page_against_parent(
                &page,
                puzzle_kind,
                parent,
                parent_asert_opt,
                allow_bootstrap_anchor,
            )?;
        } else if page.height > 0 && !allow_bootstrap_anchor {
            return Err(ConsensusError::InvalidParent {
                height: page.height,
                parent: page.parent,
            });
        } else {
            asert_record.recent_timestamps = vec![page.timestamp];
            if page.height == 0 {
                asert_record.has_epoch_start = true;
                asert_record.epoch_start_mtp = page.timestamp;
            }
        }

        // Sequential UTXO execution in EXACT canonical `~(tap z-in page.tx_ids)` order
        // (`consensus.hoon:952-982`, `tx-engine.hoon:1414-1538`):
        // - Mutable in-block working UTXO overlay over `base_utxos` supports intra-block
        //   TX chaining (`tx1` creates X, `tx2` spends X in the same block).
        // - Within EVERY transaction: `add-outputs` runs FIRST (rejecting `output-already-exists`
        //   even if colliding with an input of the SAME tx!), and `consume-inputs` runs SECOND.
        // - Net state diff (`spent_names`, `created_utxos`) commits cleanly to MDBX and rolls back
        //   100% identically via `UndoBlock` on chain reorgs!
        let mut created_in_block: HashMap<NoteName, StoredUtxo> = HashMap::new();
        let mut spent_from_parent: HashSet<NoteName> = HashSet::new();
        let mut spent_from_parent_order: Vec<NoteName> = Vec::new();
        let mut all_spent_in_block: HashSet<NoteName> = HashSet::new();

        for dt in decoded_txs {
            if let Some(v0) = &dt.raw_v0 {
                // 1. Validate every input against current working balance (overlay + parent snapshot).
                let mut seen_tx_inputs: HashSet<NoteName> = HashSet::with_capacity(v0.inputs.len());
                let mut merged_tl = TimeLockRange::default();
                for (name, tx_note, spend) in &v0.inputs {
                    if !seen_tx_inputs.insert(*name) {
                        return Err(ConsensusError::DoubleSpendInBlock {
                            first: name.first,
                            last: name.last,
                        });
                    }
                    let live_utxo = lookup_working_utxo(
                        base_utxos,
                        &created_in_block,
                        &spent_from_parent,
                        name,
                    )?;
                    if let Some(utxo) = live_utxo {
                        validate_v0_spend_against_utxo(dt.tx_id, &utxo, tx_note, spend, height)?;
                    } else if all_spent_in_block.contains(name) {
                        return Err(ConsensusError::DoubleSpendInBlock {
                            first: name.first,
                            last: name.last,
                        });
                    } else if !allow_bootstrap_anchor {
                        return Err(ConsensusError::MissingUtxo {
                            tx_id: dt.tx_id,
                            first: name.first,
                            last: name.last,
                        });
                    } else {
                        // Anchor mode fallback: still verify conservation & timelock against embedded note.
                        validate_v0_value_and_timelock(
                            dt.tx_id,
                            tx_note.assets,
                            tx_note.origin_page,
                            &tx_note.timelock,
                            spend,
                            height,
                        )?;
                    }
                    merged_tl = merge_v0_timelock_range(
                        merged_tl,
                        fix_absolute_v0_timelock(&tx_note.timelock, tx_note.origin_page),
                    );
                }
                if !check_v0_timelock_range(&merged_tl, height) {
                    return Err(ConsensusError::InvalidTransaction {
                        tx_id: dt.tx_id,
                        reason: format!("v0-timelock-failed at height {height}"),
                    });
                }

                // 2. FIRST (`add-outputs`, `tx-engine.hoon:1423-1426, 1444-1453`):
                //    Reuse outputs already built & validated in Stage 2.
                for out_note in dt.outputs_v0 {
                    if working_utxo_exists(
                        base_utxos,
                        &created_in_block,
                        &spent_from_parent,
                        &out_note.name,
                    )? {
                        return Err(ConsensusError::InvalidTransaction {
                            tx_id: dt.tx_id,
                            reason: format!(
                                "v0-output-already-exists: {}:{}",
                                out_note.name.first, out_note.name.last
                            ),
                        });
                    }
                    created_in_block.insert(
                        out_note.name,
                        StoredUtxo {
                            name: out_note.name,
                            note: Note::V0(out_note),
                            created_height: height,
                            created_tx_id: Some(dt.tx_id),
                            is_coinbase: false,
                        },
                    );
                }

                // 3. SECOND (`consume-inputs`, `tx-engine.hoon:1428-1431, 1455-1476`):
                for (name, _, _) in &v0.inputs {
                    all_spent_in_block.insert(*name);
                    if created_in_block.remove(name).is_some() {
                        // Intra-block chained note: created & spent within this same block.
                    } else if !spent_from_parent.contains(name) && base_utxos.utxo_exists(name)? {
                        spent_from_parent.insert(*name);
                        spent_from_parent_order.push(*name);
                    }
                }
                continue;
            }

            let Some(v1) = &dt.raw_v1 else {
                continue;
            };

            // 1. Validate every spend against current working balance (`validate-with-context:spends`).
            let mut seen_tx_inputs: HashSet<NoteName> = HashSet::with_capacity(v1.spends.len());
            for (name, spend) in &v1.spends {
                if !seen_tx_inputs.insert(*name) {
                    return Err(ConsensusError::DoubleSpendInBlock {
                        first: name.first,
                        last: name.last,
                    });
                }
                let live_utxo = lookup_working_utxo(
                    base_utxos,
                    &created_in_block,
                    &spent_from_parent,
                    name,
                )?;
                if let Some(utxo) = live_utxo {
                    validate_spend_against_utxo(dt.tx_id, &utxo, spend, height)?;
                } else if all_spent_in_block.contains(name) {
                    return Err(ConsensusError::DoubleSpendInBlock {
                        first: name.first,
                        last: name.last,
                    });
                } else if !allow_bootstrap_anchor {
                    return Err(ConsensusError::MissingUtxo {
                        tx_id: dt.tx_id,
                        first: name.first,
                        last: name.last,
                    });
                }
            }

            // 2. FIRST (`add-outputs`, `tx-engine.hoon:1495-1497, 1509-1521`):
            //    Reuse outputs already built & validated in Stage 2, inserting BEFORE
            //    consuming inputs so colliding with a live UTXO or same-tx input fails cleanly!
            for out_note in dt.outputs_v1 {
                if working_utxo_exists(
                    base_utxos,
                    &created_in_block,
                    &spent_from_parent,
                    &out_note.name,
                )? {
                    return Err(ConsensusError::InvalidTransaction {
                        tx_id: dt.tx_id,
                        reason: format!(
                            "v1-output-already-exists: {}:{}",
                            out_note.name.first, out_note.name.last
                        ),
                    });
                }
                created_in_block.insert(
                    out_note.name,
                    StoredUtxo {
                        name: out_note.name,
                        note: Note::V1(out_note),
                        created_height: height,
                        created_tx_id: Some(dt.tx_id),
                        is_coinbase: false,
                    },
                );
            }

            // 3. SECOND (`consume-inputs`, `tx-engine.hoon:1499-1501, 1523-1536`):
            for (name, _) in &v1.spends {
                all_spent_in_block.insert(*name);
                if created_in_block.remove(name).is_some() {
                    // Intra-block chained note: created by earlier tx in this block and consumed here.
                } else if !spent_from_parent.contains(name) && base_utxos.utxo_exists(name)? {
                    spent_from_parent.insert(*name);
                    spent_from_parent_order.push(*name);
                }
            }
        }

        // Add coinbase UTXOs (`v0` heights 1..38_999 AND `v1` heights >= 39_000) AFTER txs,
        // matching `consensus.hoon` so no tx in block H can spend block H's own coinbase.
        let mut created_utxos: Vec<StoredUtxo> = Vec::with_capacity(created_in_block.len() + 3);
        for cb_note in page.coinbase.derive_v0_coinbase_notes(page.height, page.parent)? {
            if cb_note.assets == 0 {
                continue;
            }
            if working_utxo_exists(
                base_utxos,
                &created_in_block,
                &spent_from_parent,
                &cb_note.name,
            )? {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: format!(
                        "coinbase note already exists: {}:{}",
                        cb_note.name.first, cb_note.name.last
                    ),
                });
            }
            created_utxos.push(StoredUtxo {
                name: cb_note.name,
                note: Note::V0(cb_note),
                created_height: page.height,
                created_tx_id: None,
                is_coinbase: true,
            });
        }
        for cb_note in page.coinbase.derive_v1_coinbase_notes(page.height, page.parent)? {
            if cb_note.assets == 0 {
                continue;
            }
            if working_utxo_exists(
                base_utxos,
                &created_in_block,
                &spent_from_parent,
                &cb_note.name,
            )? {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: format!(
                        "coinbase note already exists: {}:{}",
                        cb_note.name.first, cb_note.name.last
                    ),
                });
            }
            created_utxos.push(StoredUtxo {
                name: cb_note.name,
                note: Note::V1(cb_note),
                created_height: page.height,
                created_tx_id: None,
                is_coinbase: true,
            });
        }

        let mut net_tx_outputs: Vec<StoredUtxo> = created_in_block.into_values().collect();
        net_tx_outputs.sort_by_key(|u| u.name);
        created_utxos.extend(net_tx_outputs);
        let spent_names = spent_from_parent_order;

        let header = StoredHeader::from_page(&page, puzzle_kind, total_fees);
        let bundle = BlockBundle {
            header,
            raw_header_jam: compact_header_jam,
            raw_pow_jam,
            raw_txs: ordered_raw_txs,
            spent_names,
            created_utxos,
            asert_record,
            allow_bootstrap_anchor,
        };

        Ok(ValidatedBlock {
            page,
            puzzle_kind,
            total_fees,
            block_size_bits,
            total_sigs_verified,
            bundle,
        })
    }
}

/// Compute dynamic ASERT anchor MTP carried forward for children (`consensus.hoon:555-577`).
fn next_dynamic_anchor_mtp(
    puzzle: PuzzleKind,
    height: u64,
    block_has_full_mtp: bool,
    block_mtp: u64,
    parent_has_full_mtp: bool,
    parent_mtp: u64,
    parent_cached: Option<u64>,
) -> Option<u64> {
    let child_anc = active_asert_anchor(puzzle, height + 1)?;
    if child_anc.fixed_min_timestamp.is_some() {
        return None;
    }
    let anchor_h = child_anc.activation_height - 1;
    if height == anchor_h {
        block_has_full_mtp.then_some(block_mtp)
    } else if height == anchor_h + 1 {
        parent_has_full_mtp.then_some(parent_mtp)
    } else {
        parent_cached
    }
}

/// Validate block coinbase emission, entry count caps, non-zero coins, and
/// `014-aletheia` 80/20 protocol-fund split (`>= 65_500`, `consensus.hoon:990-1072`).
pub fn validate_coinbase(page: &Page, total_fees: u64) -> Result<(), ConsensusError> {
    let height = page.height;
    let emission = block_emission_nicks(height);
    let expected_reward = emission
        .checked_add(total_fees)
        .ok_or_else(|| ConsensusError::InvalidCoinbase {
            height,
            reason: "emission + fees overflow".into(),
        })?;

    let (total_cb, fund_entry) = match &page.coinbase {
        CoinbaseSplit::V0(entries) => {
            if height >= V1_PHASE_HEIGHT {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: "v0 coinbase split forbidden at v1 height".into(),
                });
            }
            if entries.len() > MAX_COINBASE_SPLIT {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: format!(
                        "v0 coinbase split has {} entries > max {MAX_COINBASE_SPLIT}",
                        entries.len()
                    ),
                });
            }
            let mut sum = 0u64;
            for (_, c) in entries {
                if *c == 0 {
                    return Err(ConsensusError::InvalidCoinbase {
                        height,
                        reason: "zero-coin entry in v0 coinbase split".into(),
                    });
                }
                sum = sum.checked_add(*c).ok_or_else(|| ConsensusError::InvalidCoinbase {
                    height,
                    reason: "coinbase overflow".into(),
                })?;
            }
            (sum, None)
        }
        CoinbaseSplit::V1(entries) => {
            if height < V1_PHASE_HEIGHT {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: "v1 coinbase split forbidden at v0 height".into(),
                });
            }
            let max_entries = if height >= ASERT_PHASE_HEIGHT {
                MAX_COINBASE_SPLIT + 1
            } else {
                MAX_COINBASE_SPLIT
            };
            if entries.len() > max_entries {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: format!(
                        "v1 coinbase split has {} entries > max {max_entries}",
                        entries.len()
                    ),
                });
            }
            let mut sum = 0u64;
            let mut fund = None;
            let fund_addr = *PROTOCOL_FUND_ADDRESS;
            for (lock_root, c) in entries {
                if *c == 0 {
                    return Err(ConsensusError::InvalidCoinbase {
                        height,
                        reason: "zero-coin entry in v1 coinbase split".into(),
                    });
                }
                sum = sum.checked_add(*c).ok_or_else(|| ConsensusError::InvalidCoinbase {
                    height,
                    reason: "coinbase overflow".into(),
                })?;
                if *lock_root == fund_addr {
                    fund = Some(*c);
                }
            }
            (sum, fund)
        }
    };

    if total_cb != expected_reward {
        return Err(ConsensusError::InvalidCoinbase {
            height,
            reason: format!(
                "coinbase {total_cb} != emission({emission}) + fees({total_fees}) = {expected_reward}"
            ),
        });
    }

    // `014-aletheia` (height >= 65_500): protocol fund must receive exactly floor(emission / 5),
    // or be absent when floor(emission / 5) == 0 (`consensus.hoon:1061-1072`).
    if height >= ASERT_PHASE_HEIGHT {
        let required_fund = emission / 5;
        if required_fund == 0 {
            if fund_entry.is_some() {
                return Err(ConsensusError::InvalidCoinbase {
                    height,
                    reason: "protocol-fund slot must be absent when emission/5 == 0".into(),
                });
            }
        } else if fund_entry != Some(required_fund) {
            return Err(ConsensusError::InvalidCoinbase {
                height,
                reason: format!(
                    "014-aletheia protocol-fund share {fund_entry:?} != required floor(emission/5) ({required_fund})"
                ),
            });
        }
    }
    Ok(())
}

/// Validate a single spend against its live UTXO (value conservation, parent-hash binding,
/// timelocks, and `014-aletheia` protocol-fund recovery maturity).
pub fn validate_spend_against_utxo(
    tx_id: Digest,
    utxo: &StoredUtxo,
    spend: &SpendV1,
    candidate_height: u64,
) -> Result<(), ConsensusError> {
    let seeds = spend.seeds();
    if seeds.is_empty() {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v1 spend must have at least one seed".into(),
        });
    }

    // 0. Enforce spend/note version pairing + `spend-0` / `spend-1` rules.
    match (&utxo.note, spend) {
        (Note::V1(_), SpendV1::Legacy { .. }) => {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: "legacy spend cannot spend v1 note".into(),
            });
        }
        (Note::V0(_), SpendV1::Witness { .. }) => {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: "witness spend cannot spend v0 note".into(),
            });
        }
        (Note::V0(note_v0), SpendV1::Legacy { signature, .. }) => {
            // Exact `verify-without-signatures:spend-0` (`tx-engine-1.hoon:984-1003`):
            // - Enforce `seed.parent_hash == hash(note_v0)` at ALL v1 heights (`>= V1_PHASE_HEIGHT`)!
            // - Enforce m-of-n + pubkey membership (with the `m > n` edge case: accept
            //   `unique.len() < m` iff `unique == note_v0.sig.pubkeys`).
            // - NEVER enforce `note_v0.timelock` on `spend-0` (matches `tx-engine-1.hoon:974-1003, 1240-1248`)!
            let note_hash = note_v0.hash_digest()?;
            for seed in seeds {
                if seed.parent_hash != note_hash {
                    return Err(ConsensusError::InvalidTransaction {
                        tx_id,
                        reason: format!(
                            "spend-0 seed parent_hash {} != spent v0 note hash {}",
                            seed.parent_hash, note_hash
                        ),
                    });
                }
            }
            validate_spend0_lock(note_v0, signature).map_err(|reason| {
                ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: reason.to_string(),
                }
            })?;
        }
        (Note::V1(note_v1), SpendV1::Witness { .. }) => {
            // Parent-hash binding for `%1` spends (`tx-engine-1.hoon:1254-1256`):
            // enforced at `>= LOGOS_DUAL_PUZZLE_HEIGHT` (`126_000`).
            if candidate_height >= LOGOS_DUAL_PUZZLE_HEIGHT {
                let note_hash = note_v1.hash_digest()?;
                for seed in seeds {
                    if seed.parent_hash != note_hash {
                        return Err(ConsensusError::InvalidTransaction {
                            tx_id,
                            reason: format!(
                                "seed parent_hash {} != spent note hash {}",
                                seed.parent_hash, note_hash
                            ),
                        });
                    }
                }
            }
        }
    }

    let utxo_assets = match &utxo.note {
        Note::V0(n) => n.assets,
        Note::V1(n) => n.assets,
    };
    let utxo_origin = match &utxo.note {
        Note::V0(n) => n.origin_page,
        Note::V1(n) => n.origin_page,
    };

    let fee = spend.fee();

    // 1. Exact value conservation: sum(seed.gift) + fee == utxo.assets.
    let mut gifts_sum: u64 = 0;
    for seed in seeds {
        gifts_sum = gifts_sum
            .checked_add(seed.gift)
            .ok_or_else(|| ConsensusError::InvalidTransaction {
                tx_id,
                reason: "seed gift overflow".into(),
            })?;
    }
    let total_out = gifts_sum
        .checked_add(fee)
        .ok_or_else(|| ConsensusError::InvalidTransaction {
            tx_id,
            reason: "seed gifts + fee overflow".into(),
        })?;
    if total_out != utxo_assets {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: format!(
                "value conservation violation: inputs={utxo_assets}, outputs+fee={total_out}"
            ),
        });
    }

    // 2. Enforce `%tim` relative & absolute timelocks on `SpendV1::Witness`
    //    for ALL v1 heights (`candidate_height >= V1_PHASE_HEIGHT`, `tx-engine-1.hoon:2187-2203, 2299-2308`)
    //    AND `014-aletheia` protocol-fund maturity (`>= 170_000`).
    if let Some(lmp) = spend.witness_lmp() {
        for prim in &lmp.spend_condition().0 {
            if let LockPrimitive::Tim { rel, abs } = prim {
                if let Some(rmin) = rel.min {
                    let req = u128::from(utxo_origin) + u128::from(rmin);
                    if u128::from(candidate_height) < req {
                        return Err(ConsensusError::InvalidTransaction {
                            tx_id,
                            reason: format!(
                                "immature relative timelock: height {candidate_height} < {req}"
                            ),
                        });
                    }
                }
                if let Some(rmax) = rel.max {
                    let lim = u128::from(utxo_origin) + u128::from(rmax);
                    if u128::from(candidate_height) > lim {
                        return Err(ConsensusError::InvalidTransaction {
                            tx_id,
                            reason: format!(
                                "expired relative timelock: height {candidate_height} > {lim}"
                            ),
                        });
                    }
                }
                if let Some(amin) = abs.min {
                    if candidate_height < amin {
                        return Err(ConsensusError::InvalidTransaction {
                            tx_id,
                            reason: format!(
                                "immature absolute timelock: height {candidate_height} < {amin}"
                            ),
                        });
                    }
                }
                if let Some(amax) = abs.max {
                    if candidate_height > amax {
                        return Err(ConsensusError::InvalidTransaction {
                            tx_id,
                            reason: format!(
                                "expired absolute timelock: height {candidate_height} > {amax}"
                            ),
                        });
                    }
                }
            }
        }

        // `014-aletheia` protocol-fund note maturity at candidate_height >= 170_000.
        if candidate_height >= CONSENSUS_BATCH_PHASE_HEIGHT
            && utxo.name.first == *FUND_NOTE_FIRSTNAME
        {
            let mature_at = u128::from(utxo_origin) + u128::from(COINBASE_TIMELOCK_MIN);
            if u128::from(candidate_height) < mature_at {
                return Err(ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: format!(
                        "protocol-fund note immature: height {candidate_height} < {mature_at}"
                    ),
                });
            }
        }
    }

    Ok(())
}

/// Exact `spend-0` (`SpendV1::Legacy`) lock membership & threshold check matching
/// `tx-engine-1.hoon:992-1003`:
/// - Every signer pubkey must belong to `note_v0.sig.pubkeys`.
/// - If `unique.len() < note_v0.sig.m`, accept ONLY IF `unique == note_v0.sig.pubkeys`
///   (`m > n` multisig recovery edge case).
pub fn validate_spend0_lock(
    note_v0: &NoteV0,
    signature: &[LegacySigEntry],
) -> Result<(), &'static str> {
    let allowed: HashSet<CheetahPoint> = note_v0.sig.pubkeys.iter().copied().collect();
    let mut unique: HashSet<CheetahPoint> = HashSet::with_capacity(signature.len());
    for entry in signature {
        if !allowed.contains(&entry.pubkey) {
            return Err("legacy spend signer not in v0 note lock");
        }
        unique.insert(entry.pubkey);
    }
    if (unique.len() as u64) < note_v0.sig.m && unique != allowed {
        return Err("legacy spend below m-of-n threshold");
    }
    Ok(())
}

/// Validate `SeedV1.output_source` against derived v1 outputs (`tx-engine-1.hoon:1426-1436`).
pub fn validate_v1_seed_output_sources(
    tx_id: Digest,
    v1: &RawTxV1,
    outputs: &[NoteV1],
) -> Result<(), ConsensusError> {
    v1.validate_seed_output_sources(outputs)
        .map_err(|_| ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v1 seed output_source does not match derived output note last-name".into(),
        })
}

/// Validate `SeedV0.output_source` against derived v0 outputs (`tx-engine-0.hoon:2497-2501`).
pub fn validate_v0_seed_output_sources(
    tx_id: Digest,
    v0: &RawTxV0,
    outputs: &[NoteV0],
) -> Result<(), ConsensusError> {
    let mut src_by_lock: HashMap<Digest, nockr_primitives::tx::Source> =
        HashMap::with_capacity(outputs.len());
    for out in outputs {
        src_by_lock.insert(out.sig.hash_digest()?, out.source);
    }
    for (_, _, spend) in &v0.inputs {
        for seed in &spend.seeds {
            if let Some(os) = seed.output_source {
                let lock_h = seed.recipient.hash_digest()?;
                if src_by_lock.get(&lock_h) != Some(&os) {
                    return Err(ConsensusError::InvalidTransaction {
                        tx_id,
                        reason: "v0 seed output_source does not match derived output note source"
                            .into(),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Exact port of `new:timelock-range` (`tx-engine-0.hoon:1353-1361`): maps `Some(0)` to `None`.
pub fn normalize_v0_timelock_range(range: TimeLockRange) -> TimeLockRange {
    TimeLockRange::new_v0_normalized(range.min, range.max)
}

/// Exact port of `merge:timelock-range` (`tx-engine-0.hoon:1376-1401`).
pub fn merge_v0_timelock_range(a: TimeLockRange, b: TimeLockRange) -> TimeLockRange {
    let empty = TimeLockRange {
        min: None,
        max: None,
    };
    if a == empty {
        return b;
    }
    if b == empty {
        return a;
    }
    let min = match (a.min, b.min) {
        (None, None) => None,
        (None, Some(x)) | (Some(x), None) => Some(x),
        (Some(x), Some(y)) => Some(x.max(y)),
    };
    let max = match (a.max, b.max) {
        (None, None) => None,
        (None, Some(x)) | (Some(x), None) => Some(x),
        (Some(x), Some(y)) => Some(x.min(y)),
    };
    normalize_v0_timelock_range(TimeLockRange { min, max })
}

/// Exact port of `fix-absolute:timelock:v0` (`tx-engine-0.hoon:1317-1329`).
pub fn fix_absolute_v0_timelock(tl: &TimeLockIntent, origin_page: u64) -> TimeLockRange {
    let Some((abs, rel)) = tl.0 else {
        return TimeLockRange::default();
    };
    let empty = TimeLockRange::default();
    let absolutification = if rel == empty {
        empty
    } else {
        normalize_v0_timelock_range(TimeLockRange {
            min: rel.min.map(|r| r.saturating_add(origin_page)),
            max: rel.max.map(|r| r.saturating_add(origin_page)),
        })
    };
    merge_v0_timelock_range(absolutification, abs)
}

/// Exact port of `check:timelock-range` (`tx-engine-0.hoon:1364-1374`).
pub fn check_v0_timelock_range(range: &TimeLockRange, page_num: u64) -> bool {
    let empty = TimeLockRange::default();
    if *range == empty {
        return true;
    }
    let min_ok = range.min.is_none_or(|m| page_num >= m);
    let max_ok = range.max.is_none_or(|m| page_num <= m);
    min_ok && max_ok
}

/// Exact port of `roll-timelocks:inputs:v0` (`tx-engine-0.hoon:921-928`).
pub fn roll_v0_timelocks(inputs: &[(NoteName, NoteV0, SpendV0)]) -> TimeLockRange {
    let mut acc = TimeLockRange::default();
    for (_, note, _) in inputs {
        acc = merge_v0_timelock_range(
            acc,
            fix_absolute_v0_timelock(&note.timelock, note.origin_page),
        );
    }
    acc
}

/// Stateless v0 transaction checks matching `tx-engine-0.hoon:931-946, 1033-1035, 1170-1192, 2193-2220`:
/// - `!v0.inputs.is_empty()` and `name == tx_note.name`
/// - `v0.total_fees == checked_sum(spend.fee)`
/// - `v0.timelock_range == roll_v0_timelocks(&v0.inputs)`
/// - `seed.parent_hash == hash(tx_note)` on every v0 seed
/// - No duplicate identical `SeedV0` across inputs
/// - `SeedV0.output_source` matches derived output note source
fn validate_v0_stateless_with_outputs(
    tx_id: Digest,
    v0: &RawTxV0,
    height: u64,
) -> Result<Vec<NoteV0>, ConsensusError> {
    if v0.inputs.is_empty() {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v0 transaction must have at least one input".into(),
        });
    }
    let mut fee_sum: u64 = 0;
    let mut seen_inputs: HashSet<NoteName> = HashSet::with_capacity(v0.inputs.len());
    let mut seen_v0_seeds: HashSet<Vec<u8>> = HashSet::new();

    for (name, tx_note, spend) in &v0.inputs {
        if !seen_inputs.insert(*name) {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: "duplicate input note in v0 transaction".into(),
            });
        }
        if *name != tx_note.name {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: "v0 input key name does not match embedded note name".into(),
            });
        }
        fee_sum = fee_sum
            .checked_add(spend.fee)
            .ok_or_else(|| ConsensusError::InvalidTransaction {
                tx_id,
                reason: "v0 spend fee sum overflow".into(),
            })?;
        let note_hash = tx_note.hash_digest()?;
        let mut gifts_sum: u64 = 0;
        for seed in &spend.seeds {
            if seed.parent_hash != note_hash {
                return Err(ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: format!(
                        "v0 seed parent_hash {} != embedded note hash {}",
                        seed.parent_hash, note_hash
                    ),
                });
            }
            gifts_sum = gifts_sum.checked_add(seed.gift).ok_or_else(|| {
                ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: "v0 seed gift overflow".into(),
                }
            })?;
            let mut tmp = NounArena::new();
            let sn = seed.encode_noun(&mut tmp)?;
            let key = jam(&tmp, sn)?.bytes;
            if !seen_v0_seeds.insert(key) {
                return Err(ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: "duplicate identical SeedV0 across inputs".into(),
                });
            }
        }
        let total_out = gifts_sum.checked_add(spend.fee).ok_or_else(|| {
            ConsensusError::InvalidTransaction {
                tx_id,
                reason: "v0 seed gifts + fee overflow".into(),
            }
        })?;
        if total_out != tx_note.assets {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: format!(
                    "v0 value conservation violation: inputs={}, outputs+fee={total_out}",
                    tx_note.assets
                ),
            });
        }
    }

    if fee_sum != v0.total_fees {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: format!(
                "v0 total_fees mismatch: declared {} != sum(spend.fee) {fee_sum}",
                v0.total_fees
            ),
        });
    }

    let expected_tl = roll_v0_timelocks(&v0.inputs);
    if v0.timelock_range != expected_tl {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: format!(
                "v0 timelock_range {:?} != roll_timelocks {:?}",
                v0.timelock_range, expected_tl
            ),
        });
    }

    let outputs = v0.build_outputs(height)?;
    validate_v0_seed_output_sources(tx_id, v0, &outputs)?;
    Ok(outputs)
}

/// Stateless v0 transaction validation (discarding outputs; public helper for mempool/tests).
pub fn validate_v0_stateless(
    tx_id: Digest,
    v0: &RawTxV0,
    height: u64,
) -> Result<(), ConsensusError> {
    let _ = validate_v0_stateless_with_outputs(tx_id, v0, height)?;
    Ok(())
}

/// Verify ALL v0 spend Cheetah Schnorr signatures & `m`-of-`n` pubkey thresholds, checking
/// the boolean result of `batch_verify_belt_schnorr_parallel`!
pub fn verify_v0_signatures_checked(
    tx_id: Digest,
    v0: &RawTxV0,
) -> Result<usize, ConsensusError> {
    let mut batch: Vec<SchnorrVerifyItem> = Vec::new();
    for (_, note, spend) in &v0.inputs {
        let Some(sigs) = &spend.signature else {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: "v0 spend missing signature map".into(),
            });
        };
        let allowed: HashSet<CheetahPoint> = note.sig.pubkeys.iter().copied().collect();
        let mut unique_signers: HashSet<CheetahPoint> = HashSet::with_capacity(sigs.len());
        let sig_hash = spend.sig_hash()?;
        for entry in sigs {
            if !allowed.contains(&entry.pubkey) {
                return Err(ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: "v0 signer pubkey not in note lock".into(),
                });
            }
            if !unique_signers.insert(entry.pubkey) {
                return Err(ConsensusError::InvalidTransaction {
                    tx_id,
                    reason: "duplicate signer in v0 spend".into(),
                });
            }
            batch.push(SchnorrVerifyItem {
                pubkey: entry.pubkey,
                message: sig_hash,
                sig: entry.sig,
            });
        }
        if (unique_signers.len() as u64) < note.sig.m {
            return Err(ConsensusError::InvalidTransaction {
                tx_id,
                reason: "v0 spend below m-of-n threshold".into(),
            });
        }
    }
    let count = batch.len();
    let valid = batch_verify_belt_schnorr_parallel(&batch)
        .map_err(nockr_primitives::tx::TxError::Cheetah)?;
    if !valid {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v0 Cheetah Schnorr signature verification failed".into(),
        });
    }
    Ok(count)
}

/// Exact Hoon `~(tap z-in tx-ids)` traversal (`zoon.hoon:245-251`: `right, node, left`).
fn canonical_tx_id_tap_order(tx_ids: &[Digest]) -> Result<Vec<Digest>, ConsensusError> {
    if tx_ids.len() <= 1 {
        return Ok(tx_ids.to_vec());
    }
    let mut arena = NounArena::with_capacity(tx_ids.len() * 16 + 16, 16);
    let mut tree: ZTree<Digest> = ZTree::Empty;
    for tid in tx_ids {
        let n = arena.encode_digest(tid);
        let ok = OrderedKey::from_noun(&arena, n).map_err(BlockError::Zoon)?;
        (tree, _) = tree.insert(&arena, ok, *tid);
    }
    Ok(tree.into_tap())
}

/// Read-only UTXO view abstracted over both a live `MdbxReadSnapshot` and an in-memory
/// ancestor-reconstructed `UtxoOverlay`.
trait UtxoView {
    fn get_utxo(&self, name: &NoteName) -> Result<Option<StoredUtxo>, ConsensusError>;

    fn utxo_exists(&self, name: &NoteName) -> Result<bool, ConsensusError> {
        Ok(self.get_utxo(name)?.is_some())
    }
}

impl UtxoView for nockr_storage::MdbxReadSnapshot<'_> {
    fn get_utxo(&self, name: &NoteName) -> Result<Option<StoredUtxo>, ConsensusError> {
        Ok(nockr_storage::MdbxReadSnapshot::get_utxo(self, name)?)
    }

    fn utxo_exists(&self, name: &NoteName) -> Result<bool, ConsensusError> {
        Ok(nockr_storage::MdbxReadSnapshot::utxo_exists(self, name)?)
    }
}

/// Read-only in-memory UTXO overlay over a single MVCC `MdbxReadSnapshot`.
/// Invariant: `added` and `removed` are always strictly disjoint.
struct UtxoOverlay<'a, 'db> {
    snap: &'a nockr_storage::MdbxReadSnapshot<'db>,
    added: HashMap<NoteName, StoredUtxo>,
    removed: HashSet<NoteName>,
}

impl<'a, 'db> UtxoOverlay<'a, 'db> {
    fn new(snap: &'a nockr_storage::MdbxReadSnapshot<'db>) -> Self {
        Self {
            snap,
            added: HashMap::new(),
            removed: HashSet::new(),
        }
    }

    fn insert(&mut self, utxo: StoredUtxo) {
        self.removed.remove(&utxo.name);
        self.added.insert(utxo.name, utxo);
    }

    fn remove(&mut self, name: &NoteName) {
        self.added.remove(name);
        self.removed.insert(*name);
    }
}

impl UtxoView for UtxoOverlay<'_, '_> {
    fn get_utxo(&self, name: &NoteName) -> Result<Option<StoredUtxo>, ConsensusError> {
        if let Some(u) = self.added.get(name) {
            return Ok(Some(u.clone()));
        }
        if self.removed.contains(name) {
            return Ok(None);
        }
        Ok(self.snap.get_utxo(name)?)
    }

    fn utxo_exists(&self, name: &NoteName) -> Result<bool, ConsensusError> {
        if self.added.contains_key(name) {
            return Ok(true);
        }
        if self.removed.contains(name) {
            return Ok(false);
        }
        Ok(self.snap.utxo_exists(name)?)
    }
}

/// Look up a note in the current in-block working UTXO balance:
/// `(created_in_block) UNION (base_utxos MINUS spent_from_parent)`.
fn lookup_working_utxo<V: UtxoView>(
    base_utxos: &V,
    created_in_block: &HashMap<NoteName, StoredUtxo>,
    spent_from_parent: &HashSet<NoteName>,
    name: &NoteName,
) -> Result<Option<StoredUtxo>, ConsensusError> {
    if let Some(u) = created_in_block.get(name) {
        return Ok(Some(u.clone()));
    }
    if spent_from_parent.contains(name) {
        return Ok(None);
    }
    base_utxos.get_utxo(name)
}

/// Check whether a `NoteName` currently exists in the in-block working UTXO balance.
fn working_utxo_exists<V: UtxoView>(
    base_utxos: &V,
    created_in_block: &HashMap<NoteName, StoredUtxo>,
    spent_from_parent: &HashSet<NoteName>,
    name: &NoteName,
) -> Result<bool, ConsensusError> {
    if created_in_block.contains_key(name) {
        return Ok(true);
    }
    if spent_from_parent.contains(name) {
        return Ok(false);
    }
    base_utxos.utxo_exists(name)
}

/// Validate a v0 spend against its live `Note::V0` UTXO (`tx-engine-0.hoon:2430`).
fn validate_v0_spend_against_utxo(
    tx_id: Digest,
    utxo: &StoredUtxo,
    tx_note: &NoteV0,
    spend: &SpendV0,
    candidate_height: u64,
) -> Result<(), ConsensusError> {
    let Note::V0(note_v0) = &utxo.note else {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v0 spend cannot spend v1 note".into(),
        });
    };
    if tx_note != note_v0 {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v0 input embedded note does not match live UTXO".into(),
        });
    }
    validate_v0_value_and_timelock(
        tx_id,
        note_v0.assets,
        note_v0.origin_page,
        &note_v0.timelock,
        spend,
        candidate_height,
    )
}

fn validate_v0_value_and_timelock(
    tx_id: Digest,
    utxo_assets: u64,
    utxo_origin: u64,
    timelock: &TimeLockIntent,
    spend: &SpendV0,
    candidate_height: u64,
) -> Result<(), ConsensusError> {
    let mut gifts_sum: u64 = 0;
    for seed in &spend.seeds {
        gifts_sum = gifts_sum
            .checked_add(seed.gift)
            .ok_or_else(|| ConsensusError::InvalidTransaction {
                tx_id,
                reason: "v0 seed gift overflow".into(),
            })?;
    }
    let total_out = gifts_sum
        .checked_add(spend.fee)
        .ok_or_else(|| ConsensusError::InvalidTransaction {
            tx_id,
            reason: "v0 seed gifts + fee overflow".into(),
        })?;
    if total_out != utxo_assets {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: format!(
                "v0 value conservation violation: inputs={utxo_assets}, outputs+fee={total_out}"
            ),
        });
    }
    let range = fix_absolute_v0_timelock(timelock, utxo_origin);
    if !check_v0_timelock_range(&range, candidate_height) {
        return Err(ConsensusError::InvalidTransaction {
            tx_id,
            reason: format!(
                "v0 timelock violation at height {candidate_height}: required range {range:?}"
            ),
        });
    }
    Ok(())
}

/// Fork-choice comparison (`compare-heaviness`): returns `true` iff `candidate_work > current_work`.
#[inline]
pub fn is_heavier_chain(candidate_work: &BigUint, current_work: &BigUint) -> bool {
    candidate_work > current_work
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use nockr_primitives::cheetah::sign_affine;
    use nockr_primitives::tx::{
        hash_cheetah_pubkey, BigNum, LockMerkleProof, MerkleProof, NoteData, PkhSigEntry, SeedV1,
        Source, SpendCondition, Witness,
    };

    use super::*;

    fn test_digest(seed: u64) -> Digest {
        Digest([
            Belt::from_reduced(seed),
            Belt::from_reduced(seed + 1),
            Belt::from_reduced(seed + 2),
            Belt::from_reduced(seed + 3),
            Belt::from_reduced(seed + 4),
        ])
    }

    #[test]
    fn pass3a_low3_validated_tx_wrapper_persists_canonical_bare_raw_tx_bytes() {
        let height = 40_000u64;
        let sk = [31u32, 32, 33, 34, 35, 36, 37, 38];
        let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("derive pubkey");
        let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
        let sc = SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh],
        }]);
        let sc_hash = sc.hash_digest().expect("sc hash");

        let input_note = NoteV1 {
            origin_page: 39_500,
            name: NoteName::v1(
                sc_hash,
                &Source {
                    hash: test_digest(9001),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };
        let fee = 10_000_000u64;
        let seed = SeedV1 {
            output_source: None,
            lock_root: test_digest(9002),
            note_data: NoteData::empty(),
            gift: input_note.assets - fee,
            parent_hash: input_note.hash_digest().expect("note hash"),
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
        let (pubkey, sig) = sign_affine(&sk, &sig_hash).expect("sign");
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
        let mut raw_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                input_note.name,
                SpendV1::Witness {
                    witness,
                    seeds: vec![seed],
                    fee,
                },
            )],
        };
        raw_tx.id = raw_tx.compute_id().expect("tx id");

        // Build BOTH canonical bare `raw-tx` jam AND a `ValidatedTxV1` wrapper `[%1 raw-tx size ~]`.
        let mut arena = NounArena::new();
        let raw_id = raw_tx.encode_noun(&mut arena).expect("encode raw_tx");
        let bare_jam = jam(&arena, raw_id).expect("jam bare raw_tx");

        let ver_n = arena.atom_u64(1);
        let size_n = arena.atom_u64(bare_jam.bit_len as u64);
        let outputs_n = arena.atom_u64(0);
        let wrapper_id = arena.tuple(&[ver_n, raw_id, size_n, outputs_n]);
        let wrapper_jam = jam(&arena, wrapper_id).expect("jam ValidatedTxV1 wrapper").bytes;
        assert_ne!(
            wrapper_jam, bare_jam.bytes,
            "wrapper jam must differ from bare raw-tx jam"
        );

        let mut page = Page {
            version: 1,
            digest: Digest::ZERO,
            pow: None,
            parent: test_digest(9100),
            tx_ids: vec![raw_tx.id],
            coinbase: CoinbaseSplit::V1(vec![(
                test_digest(9101),
                block_emission_nicks(height) + fee,
            )]),
            timestamp: URBIT_EPOCH_UNIX_OFFSET_SECS + 1_750_000_000,
            epoch_counter: 1,
            target: BigNum::from_u64(1000),
            accumulated_work: BigNum::from_u64(1000),
            height,
            msg: Vec::new(),
        };
        page.digest = page.compute_digest().expect("page digest");
        let raw_header_jam = page.encode_header_without_pow_jam().expect("encode header");

        let validator = BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: false,
            ..ValidationConfig::default()
        })
        .expect("validator");

        // Feed the `ValidatedTxV1`-wrapped bytes into `prevalidate_block_stateless`.
        let pre = validator
            .prevalidate_block_stateless(raw_header_jam, None, vec![wrapper_jam])
            .expect("prevalidate_block_stateless must accept ValidatedTxV1 wrapper");

        assert_eq!(pre.ordered_raw_txs.len(), 1);
        assert_eq!(pre.ordered_raw_txs[0].0, raw_tx.id);
        assert_eq!(
            pre.ordered_raw_txs[0].1, bare_jam.bytes,
            "persisted raw_txs must contain canonical bare raw-tx jam bytes, NOT ValidatedTxV1 wrapper"
        );

        // Confirm persisted bytes decode strictly as bare `RawTx::V1` and NOT as `ValidatedTxV1`.
        let mut check_arena = NounArena::new();
        let check_root =
            cue_with_budget(&mut check_arena, &pre.ordered_raw_txs[0].1, CueBudget::DEFAULT_WIRE, true)
                .expect("cue persisted tx");
        assert!(
            ValidatedTxV1::decode_noun(&check_arena, check_root).is_err(),
            "persisted bytes must not be ValidatedTxV1 wrapper"
        );
        let decoded = RawTx::decode_noun(&check_arena, check_root).expect("decode bare RawTx");
        assert_eq!(decoded.id(), raw_tx.id);
    }

    #[test]
    fn pass4_high1_msg_len_20_with_tx_ids_and_missing_pow_rejected_by_prevalidate_header_and_pow() {
        let height = 200_000u64;
        let emission = block_emission_nicks(height);
        let fund_share = emission / 5;
        let miner_share = emission - fund_share + 1; // implied_fees = 1
        let miner_pkh = Digest::from_u64s([9, 8, 7, 6, 5]).expect("miner pkh");
        let coinbase = CoinbaseSplit::V1(vec![(*PROTOCOL_FUND_ADDRESS, fund_share), (miner_pkh, miner_share)]);

        // Craft an invalid pow-less genesis-bypass payload: msg.len() == 20, !tx_ids.is_empty(), pow = None.
        let mut forged = Page {
            digest: Digest::ZERO,
            pow: None,
            parent: Digest::ZERO,
            tx_ids: vec![Digest::from_u64s([1, 2, 3, 4, 5]).expect("dummy tx id")],
            coinbase,
            timestamp: current_nockchain_secs(),
            epoch_counter: 0,
            target: BigNum::from_u64(1),
            accumulated_work: BigNum::from_u64(u64::MAX),
            height,
            version: 1,
            msg: vec![Belt::ZERO; 20],
        };
        forged.digest = forged.compute_digest().expect("forged digest");
        let forged_jam = forged
            .encode_header_without_pow_jam()
            .expect("encode forged header");

        let validator = BlockValidator::new(ValidationConfig {
            verify_pow: true,
            enforce_checkpoints: true,
            ..ValidationConfig::default()
        })
        .expect("validator");

        // Must be rejected on msg.len() >= 20 as BlockError::Malformed (NEVER InvalidCoinbase, NEVER Ok!).
        let err = validator
            .prevalidate_header_and_pow(forged_jam, None)
            .expect_err("forged msg.len()=20 header must be rejected");
        assert!(
            matches!(err, ConsensusError::Block(BlockError::Malformed(_))),
            "expected Block(Malformed) for msg.len() >= 20, got {err:?}"
        );

        // Even with msg.len() == 0 and valid coinbase, pow = None MUST be rejected as MissingPow!
        let mut missing_pow = forged;
        missing_pow.msg.clear();
        missing_pow.digest = missing_pow.compute_digest().expect("missing_pow digest");
        let missing_pow_jam = missing_pow
            .encode_header_without_pow_jam()
            .expect("encode missing_pow header");
        let err2 = validator
            .prevalidate_header_and_pow(missing_pow_jam, None)
            .expect_err("missing PoW must be rejected even with !tx_ids.is_empty()");
        assert!(
            matches!(err2, ConsensusError::MissingPow { height: 200_000 }),
            "expected MissingPow, got {err2:?}"
        );
    }
}
