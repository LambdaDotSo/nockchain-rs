//! Reth-style decoupled 4-stage sync pipeline (`StagedSyncPipeline`).
//!
//! 1. **Header & Structure Precheck:** Decode & verify version/checkpoint/linkage.
//! 2. **Parallel PoW + Tx Verification:** Verify ZK-PoW STARKs, AI-PoW Plonky3 certs,
//!    Tip5 tx IDs, fees, and Cheetah Schnorr signatures concurrently across CPU cores
//!    via Rayon (`BlockValidator::prevalidate_blocks_parallel`).
//! 3. **Sequential State Validation:** Parent linkage, MTP, dual-puzzle work, coinbase,
//!    and UTXO conservation in strict height order.
//! 4. **Sequential UTXO Commit:** Commit ordered `BlockBundle`s atomically into `NockrStore`
//!    and evict included/conflicting transactions from `Mempool`.

use std::sync::Arc;
use std::time::Instant;

use nockr_consensus::{BlockValidator, ConsensusError};
use nockr_mempool::Mempool;
use nockr_primitives::block::PuzzleKind;
use nockr_primitives::tip5::Digest;
use nockr_storage::NockrStore;
use parking_lot::RwLock;

use crate::error::P2pError;
use crate::mainnet_wire::MAINNET_MAX_RANGE_LEN;
use crate::protocol::WireBlock;

/// Current high-level sync stage for metrics & RPC status reporting.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum SyncStage {
    #[default]
    Idle,
    DownloadingHeaders,
    VerifyingPowAndTxs,
    CommittingState,
    Synced,
}

/// Live telemetry snapshot of the staged sync pipeline.
#[derive(Clone, Debug, Default)]
pub struct SyncProgress {
    pub stage: SyncStage,
    pub current_height: u64,
    pub highest_seen_height: u64,
    pub blocks_committed_total: u64,
    pub last_batch_blocks_per_sec: f64,
}

/// Detailed timing and throughput telemetry for a single ingested batch.
#[derive(Clone, Debug, Default)]
pub struct BatchIngestMetrics {
    pub committed: usize,
    pub skipped_existing: usize,
    pub zk_blocks: usize,
    pub ai_blocks: usize,
    pub tx_count: usize,
    pub sig_count: usize,
    pub pow_and_tx_verify_ms: f64,
    pub commit_ms: f64,
    pub max_committed_height: Option<u64>,
    pub new_tip: Option<(u64, Digest)>,
}

/// Coordinates staged validation & commit of incoming block batches.
pub struct StagedSyncPipeline {
    store: Arc<NockrStore>,
    validator: Arc<BlockValidator>,
    mempool: Arc<Mempool>,
    progress: RwLock<SyncProgress>,
    allow_bootstrap_anchor: bool,
}

impl StagedSyncPipeline {
    pub fn new(
        store: Arc<NockrStore>,
        validator: Arc<BlockValidator>,
        mempool: Arc<Mempool>,
        allow_bootstrap_anchor: bool,
    ) -> Self {
        let start_h = store
            .tip()
            .ok()
            .flatten()
            .map(|(h, _)| h)
            .unwrap_or(0);
        Self {
            store,
            validator,
            mempool,
            progress: RwLock::new(SyncProgress {
                stage: SyncStage::Idle,
                current_height: start_h,
                highest_seen_height: start_h,
                blocks_committed_total: 0,
                last_batch_blocks_per_sec: 0.0,
            }),
            allow_bootstrap_anchor,
        }
    }

    pub fn progress(&self) -> SyncProgress {
        self.progress.read().clone()
    }

    pub fn note_peer_tip(&self, peer_height: u64) {
        let mut p = self.progress.write();
        if peer_height > p.highest_seen_height {
            p.highest_seen_height = peer_height;
        }
    }

    /// Validate and atomically commit an ordered batch of [`WireBlock`]s using
    /// Rayon-parallel PoW/tx prevalidation followed by sequential UTXO commit.
    ///
    /// Returns `(committed_count, new_tip)`.
    pub fn ingest_batch(
        &self,
        blocks: Vec<WireBlock>,
    ) -> Result<(usize, Option<(u64, Digest)>), P2pError> {
        let m = self.ingest_batch_with_metrics(blocks)?;
        Ok((m.committed, m.new_tip))
    }
}

/// Result of unlocked Stage 2 parallel stateless verification, ready to be
/// finalized and committed under `reorg_lock` without blocking gossip/mining during PoW verify.
pub struct PrevalidatedBatch {
    prevalidated: Vec<nockr_consensus::StatelessValidatedBlock>,
    skipped_existing: usize,
    reference_tip: Option<(u64, Digest)>,
    first_linked_to_reference_tip: bool,
    batch_internally_linked: bool,
    pow_and_tx_verify_ms: f64,
    started_at: Instant,
}

impl PrevalidatedBatch {
    /// Returns `true` when every block in the batch passed stateless PoW/tx validation and formed
    /// a contiguous parent-linked chain (used to route valid competing forks to Elders reorg
    /// recovery without banning honest peers).
    pub fn is_internally_linked(&self) -> bool {
        self.batch_internally_linked
    }
}

fn page_links_to_tip(
    page: &nockr_primitives::block::Page,
    tip: Option<(u64, Digest)>,
    allow_bootstrap_anchor: bool,
) -> bool {
    match tip {
        // Matches `finalize_prevalidated_batch` (`validator.rs:1082-1091`): once a tip exists,
        // parent digest and height+1 MUST match strictly even when `allow_bootstrap_anchor` is true.
        Some((h, d)) => page.height == h.saturating_add(1) && page.parent == d,
        None => page.height == 0 || allow_bootstrap_anchor,
    }
}

impl StagedSyncPipeline {
    /// Stage 2 (unlocked): sort, validate uniqueness, pre-filter already-committed blocks, and
    /// run full parallel stateless PoW + tx verification WITHOUT holding `reorg_lock`.
    pub fn prevalidate_batch_unlocked(
        &self,
        blocks: Vec<WireBlock>,
    ) -> Result<PrevalidatedBatch, P2pError> {
        self.prevalidate_batch_unlocked_against_tip(blocks, None)
    }

    /// Same as [`Self::prevalidate_batch_unlocked`], accepting an optional `fetch_tip` snapshot
    /// captured right before the network range fetch/prefetch so a benign tip move while the batch
    /// was in flight over the network is also classified as non-punitive `P2pError::TipMoved`
    pub fn prevalidate_batch_unlocked_against_tip(
        &self,
        mut blocks: Vec<WireBlock>,
        fetch_tip: Option<Option<(u64, Digest)>>,
    ) -> Result<PrevalidatedBatch, P2pError> {
        let started_at = Instant::now();
        if blocks.is_empty() {
            return Ok(PrevalidatedBatch {
                prevalidated: Vec::new(),
                skipped_existing: 0,
                reference_tip: None,
                first_linked_to_reference_tip: false,
                batch_internally_linked: true,
                pow_and_tx_verify_ms: 0.0,
                started_at,
            });
        }
        if blocks.len() > usize::from(MAINNET_MAX_RANGE_LEN) {
            return Err(P2pError::Codec(format!(
                "batch size {} exceeds MAINNET_MAX_RANGE_LEN ({})",
                blocks.len(),
                MAINNET_MAX_RANGE_LEN
            )));
        }
        blocks.sort_by_key(|b| b.height);
        for w in blocks.windows(2) {
            if w[0].height == w[1].height {
                return Err(P2pError::Codec(format!(
                    "duplicate block height {} in batch",
                    w[0].height
                )));
            }
        }
        {
            let mut p = self.progress.write();
            p.stage = SyncStage::VerifyingPowAndTxs;
            if let Some(last) = blocks.last() {
                if last.height > p.highest_seen_height {
                    p.highest_seen_height = last.height;
                }
            }
        }

        // Capture a single consistent MVCC snapshot for `tip_before` and the
        // already-committed prefix filter so concurrent tip moves never ban honest sync peers.
        let (tip_before, to_verify, skipped_existing, last_skipped_canonical) = {
            let snap = self.store.read_snapshot()?;
            let tip_before = snap.tip()?;
            let mut to_verify: Vec<WireBlock> = Vec::with_capacity(blocks.len());
            let mut skipped_existing = 0usize;
            let mut last_skipped_canonical: Option<(u64, Digest)> = None;
            for blk in blocks {
                if let Some(existing) = snap.get_header_by_height(blk.height)? {
                    if existing.digest == blk.digest {
                        skipped_existing += 1;
                        last_skipped_canonical = Some((blk.height, blk.digest));
                        continue;
                    }
                }
                to_verify.push(blk);
            }
            (tip_before, to_verify, skipped_existing, last_skipped_canonical)
        };

        if to_verify.is_empty() {
            return Ok(PrevalidatedBatch {
                prevalidated: Vec::new(),
                skipped_existing,
                reference_tip: tip_before,
                first_linked_to_reference_tip: true,
                batch_internally_linked: true,
                pow_and_tx_verify_ms: 0.0,
                started_at,
            });
        }

        let claimed_meta: Vec<(u64, Digest)> =
            to_verify.iter().map(|b| (b.height, b.digest)).collect();
        let raw_inputs: Vec<_> = to_verify
            .into_iter()
            .map(|b| (b.raw_header_jam, b.raw_pow_jam, b.raw_txs_jam))
            .collect();

        // Stage 2: Parallel stateless cryptographic validation (ALL ZK-PoW STARKs,
        // AI-PoW Plonky3 certs, Tip5 IDs, and Cheetah Schnorr sigs across CPU cores!).
        let t_verify = Instant::now();
        let prevalidated = self
            .validator
            .prevalidate_blocks_parallel(raw_inputs)
            .map_err(|e: ConsensusError| P2pError::Consensus(Box::new(e)))?;
        let pow_and_tx_verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;

        for (pre, (claimed_h, claimed_d)) in prevalidated.iter().zip(claimed_meta.iter()) {
            if pre.page.height != *claimed_h || pre.page.digest != *claimed_d {
                return Err(P2pError::Codec(format!(
                    "WireBlock metadata mismatch: claimed ({claimed_h}, {claimed_d}), decoded ({}, {})",
                    pre.page.height, pre.page.digest
                )));
            }
        }

        // Verify strict intra-batch continuity BEFORE marking the batch eligible for non-punitive
        // `TipMoved` so a peer sending `[honest B1, disconnected bogus B2]` cannot evade banning!
        let batch_internally_linked = prevalidated.windows(2).all(|w| {
            w[1].page.height == w[0].page.height.saturating_add(1)
                && w[1].page.parent == w[0].page.digest
        });
        let (reference_tip, first_linked_to_reference_tip) = if !batch_internally_linked {
            (tip_before, false)
        } else if let Some(pre0) = prevalidated.first() {
            if page_links_to_tip(&pre0.page, tip_before, self.allow_bootstrap_anchor) {
                (tip_before, true)
            } else if let Some(ft) = fetch_tip {
                if ft != tip_before
                    && page_links_to_tip(&pre0.page, ft, self.allow_bootstrap_anchor)
                {
                    (ft, true)
                } else if ft != tip_before
                    && last_skipped_canonical.is_some_and(|(lsh, _)| {
                        ft.is_none_or(|(fh, _)| lsh > fh)
                            && page_links_to_tip(
                                &pre0.page,
                                last_skipped_canonical,
                                self.allow_bootstrap_anchor,
                            )
                    })
                {
                    // Partial-prefix race: our canonical tip moved while the batch was in flight,
                    // committing a prefix of this batch (`last_skipped_canonical`) followed by a
                    // competing sibling at `pre0.page.height`.
                    (last_skipped_canonical, true)
                } else {
                    (tip_before, false)
                }
            } else {
                (tip_before, false)
            }
        } else {
            (tip_before, false)
        };

        Ok(PrevalidatedBatch {
            prevalidated,
            skipped_existing,
            reference_tip,
            first_linked_to_reference_tip,
            batch_internally_linked,
            pow_and_tx_verify_ms,
            started_at,
        })
    }

    /// Stage 3 & 4 (locked under `reorg_lock`): re-filter any prefix already committed while
    /// Stage 2 ran unlocked, finalize sequentially under ONE MVCC snapshot, and commit atomically
    /// in ONE batched Tier-2 + Tier-1 write.
    pub fn commit_prevalidated_batch(
        &self,
        batch: PrevalidatedBatch,
    ) -> Result<BatchIngestMetrics, P2pError> {
        let PrevalidatedBatch {
            prevalidated,
            mut skipped_existing,
            reference_tip,
            first_linked_to_reference_tip,
            batch_internally_linked: _,
            pow_and_tx_verify_ms,
            started_at,
        } = batch;

        // Re-filter blocks committed by concurrent live gossip or local mining while unlocked.
        let (tip_now, remaining) = {
            let snap = self.store.read_snapshot()?;
            let tip_now = snap.tip()?;
            let mut remaining = Vec::with_capacity(prevalidated.len());
            for pre in prevalidated {
                if let Some(existing) = snap.get_header_by_height(pre.page.height)? {
                    if existing.digest == pre.page.digest {
                        skipped_existing += 1;
                        continue;
                    }
                }
                remaining.push(pre);
            }
            (tip_now, remaining)
        };

        if remaining.is_empty() {
            {
                let mut p = self.progress.write();
                if let Some((h, _)) = tip_now {
                    p.current_height = h;
                }
                p.stage = if p.current_height >= p.highest_seen_height {
                    SyncStage::Synced
                } else {
                    SyncStage::Idle
                };
            }
            return Ok(BatchIngestMetrics {
                skipped_existing,
                pow_and_tx_verify_ms,
                max_committed_height: None,
                new_tip: tip_now,
                ..Default::default()
            });
        }

        // If the canonical tip moved concurrently (during network fetch or unlocked Stage 2) and
        // the internally-linked batch validly extended `reference_tip` but no longer links to
        // `tip_now`, return non-punitive `P2pError::TipMoved` instead of banning an honest peer.
        if first_linked_to_reference_tip
            && tip_now != reference_tip
            && !page_links_to_tip(&remaining[0].page, tip_now, self.allow_bootstrap_anchor)
        {
            return Err(P2pError::TipMoved);
        }

        {
            let mut p = self.progress.write();
            p.stage = SyncStage::CommittingState;
        }

        let t_commit = Instant::now();
        let validated_batch = self
            .validator
            .finalize_prevalidated_batch(&self.store, remaining, self.allow_bootstrap_anchor)
            .map_err(|e: ConsensusError| P2pError::Consensus(Box::new(e)))?;

        let committed = validated_batch.len();
        let mut zk_blocks = 0usize;
        let mut ai_blocks = 0usize;
        let mut tx_count = 0usize;
        let mut sig_count = 0usize;
        let mut max_committed_height: Option<u64> = None;
        let mut all_tx_ids: Vec<Digest> = Vec::new();
        let mut all_spent: Vec<nockr_primitives::tx::NoteName> = Vec::new();
        let mut bundles = Vec::with_capacity(validated_batch.len());

        for validated in validated_batch {
            match validated.puzzle_kind {
                PuzzleKind::Zk => zk_blocks += 1,
                PuzzleKind::Ai => ai_blocks += 1,
            }
            tx_count += validated.bundle.raw_txs.len();
            sig_count += validated.total_sigs_verified;
            all_tx_ids.extend(validated.bundle.raw_txs.iter().map(|(id, _)| *id));
            all_spent.extend(validated.bundle.spent_names.iter().copied());
            let height = validated.bundle.header.height;
            max_committed_height =
                Some(max_committed_height.map_or(height, |cur| cur.max(height)));
            bundles.push(validated.bundle);
        }

        self.store.commit_blocks_batch(bundles)?;
        if let Some(last_h) = max_committed_height {
            let _ = self
                .mempool
                .on_block_committed_at_height(&all_tx_ids, &all_spent, last_h);
            let mut p = self.progress.write();
            p.current_height = last_h;
            p.blocks_committed_total = p.blocks_committed_total.saturating_add(committed as u64);
        }
        let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;

        let elapsed = started_at.elapsed().as_secs_f64().max(1e-6);
        let tip = self.store.tip()?;
        {
            let mut p = self.progress.write();
            p.last_batch_blocks_per_sec = committed as f64 / elapsed;
            p.stage = if p.current_height >= p.highest_seen_height {
                SyncStage::Synced
            } else {
                SyncStage::Idle
            };
        }

        Ok(BatchIngestMetrics {
            committed,
            skipped_existing,
            zk_blocks,
            ai_blocks,
            tx_count,
            sig_count,
            pow_and_tx_verify_ms,
            commit_ms,
            max_committed_height,
            new_tip: tip,
        })
    }

    /// Validate and commit a batch of [`WireBlock`]s, returning detailed stage timings.
    pub fn ingest_batch_with_metrics(
        &self,
        blocks: Vec<WireBlock>,
    ) -> Result<BatchIngestMetrics, P2pError> {
        let pre = self.prevalidate_batch_unlocked(blocks)?;
        self.commit_prevalidated_batch(pre)
    }
}
