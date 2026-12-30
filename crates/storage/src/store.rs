//! Unified Reth-style 2-tier storage engine (`NockrStore`) coordinating:
//! - Tier 1: `libmdbx` hot mutable MVCC state (`LiveUtxos`, `LockRootUtxoIndex`, headers, undo logs, ASERT)
//! - Tier 2: Append-only Zstd-compressed `StaticFiles` (`headers`, `txs`, `proofs`)
//! - Crash-atomic `reorg.wal` coordination & startup reconciliation between Tier 1 and Tier 2
//! - `ExExHub`: Reorg-aware atomic execution-extension event stream

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::NoteName;
use parking_lot::{Mutex, RwLock};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::error::StorageError;
use crate::exex::{ExExHub, ExExNotification};
use crate::mdbx::{
    decode_val, encode_val, MdbxReadSnapshot, MdbxStore, TBL_CANONICAL_HEADERS, TBL_LIVE_UTXOS,
    TBL_REORG_UNDO_LOGS, TBL_TX_INDEX,
};
use crate::static_files::{sync_dir, StaticFileStore};
use crate::types::{
    BlockBundle, DbSyncMode, PruneReport, PuzzleAsertRecord, StorageConfig, StorageMode,
    StorageStats, StoredHeader, StoredUtxo, TxLocation, UndoBlock,
};

const REORG_WAL_FILE: &str = "reorg.wal";
const REORG_WAL_TMP_FILE: &str = "reorg.wal.tmp";
const REORG_WAL_MAGIC: [u8; 4] = *b"NKRW";
const REORG_WAL_VERSION: u32 = 1;
const REORG_WAL_HEADER_LEN: usize = 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ReorgWalEntry {
    height: u64,
    raw_header_jam: Vec<u8>,
    raw_txs_encoded: Vec<u8>,
    raw_pow_jam: Option<Vec<u8>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ReorgWalPayload {
    common_ancestor_height: u64,
    old_tip_height: u64,
    old_tip_hash: Digest,
    new_tip_height: u64,
    new_tip_hash: Digest,
    entries: Vec<ReorgWalEntry>,
}

fn build_reorg_wal_payload(
    common_ancestor_height: u64,
    old_tip: (u64, Digest),
    new_chain: &[BlockBundle],
) -> Result<ReorgWalPayload, StorageError> {
    let last = new_chain
        .last()
        .ok_or_else(|| StorageError::InvalidReorg("new_chain for reorg must be non-empty".into()))?;
    let mut entries = Vec::with_capacity(new_chain.len());
    for bundle in new_chain {
        let raw_txs_encoded = encode_val(&bundle.raw_txs)?;
        entries.push(ReorgWalEntry {
            height: bundle.header.height,
            raw_header_jam: bundle.raw_header_jam.clone(),
            raw_txs_encoded,
            raw_pow_jam: bundle.raw_pow_jam.clone(),
        });
    }
    Ok(ReorgWalPayload {
        common_ancestor_height,
        old_tip_height: old_tip.0,
        old_tip_hash: old_tip.1,
        new_tip_height: last.header.height,
        new_tip_hash: last.header.digest,
        entries,
    })
}

fn write_reorg_wal_atomic(
    data_dir: &Path,
    payload: &ReorgWalPayload,
) -> Result<(), StorageError> {
    let encoded = encode_val(payload)?;
    let payload_len = encoded.len() as u64;

    let mut header = [0u8; REORG_WAL_HEADER_LEN];
    header[0..4].copy_from_slice(&REORG_WAL_MAGIC);
    header[4..8].copy_from_slice(&REORG_WAL_VERSION.to_le_bytes());
    header[8..16].copy_from_slice(&payload_len.to_le_bytes());
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&header[0..16]);
    hasher.update(&encoded);
    let crc = hasher.finalize();
    header[16..20].copy_from_slice(&crc.to_le_bytes());

    let wal_path = data_dir.join(REORG_WAL_FILE);
    let tmp_path = data_dir.join(REORG_WAL_TMP_FILE);

    let write_res: Result<(), StorageError> = (|| {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        f.write_all(&header)?;
        f.write_all(&encoded)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, &wal_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(StorageError::Io(err));
    }
    sync_dir(data_dir)?;
    Ok(())
}

fn read_reorg_wal(wal_path: &Path) -> Result<ReorgWalPayload, StorageError> {
    let bytes = fs::read(wal_path)?;
    if bytes.len() < REORG_WAL_HEADER_LEN {
        return Err(StorageError::CorruptSegment {
            segment: REORG_WAL_FILE,
            reason: format!(
                "truncated WAL header: {} bytes < {REORG_WAL_HEADER_LEN}",
                bytes.len()
            ),
        });
    }
    if bytes[0..4] != REORG_WAL_MAGIC {
        return Err(StorageError::CorruptSegment {
            segment: REORG_WAL_FILE,
            reason: "invalid reorg.wal magic".into(),
        });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != REORG_WAL_VERSION {
        return Err(StorageError::CorruptSegment {
            segment: REORG_WAL_FILE,
            reason: format!("unsupported reorg.wal version {version}"),
        });
    }
    let payload_len = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let actual_payload = &bytes[REORG_WAL_HEADER_LEN..];
    if actual_payload.len() as u64 != payload_len {
        return Err(StorageError::CorruptSegment {
            segment: REORG_WAL_FILE,
            reason: format!(
                "reorg.wal payload length {} != header length {payload_len}",
                actual_payload.len()
            ),
        });
    }
    let expected_crc = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&bytes[0..16]);
    hasher.update(actual_payload);
    let actual_crc = hasher.finalize();
    if actual_crc != expected_crc {
        return Err(StorageError::CorruptSegment {
            segment: REORG_WAL_FILE,
            reason: format!(
                "reorg.wal CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ),
        });
    }
    decode_val(actual_payload)
}

fn remove_reorg_wal(data_dir: &Path) -> Result<(), StorageError> {
    let mut removed = false;
    for name in [REORG_WAL_FILE, REORG_WAL_TMP_FILE] {
        let p = data_dir.join(name);
        match fs::remove_file(&p) {
            Ok(()) => removed = true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(StorageError::Io(err)),
        }
    }
    if removed {
        sync_dir(data_dir)?;
    }
    Ok(())
}

fn apply_wal_entries_to_static_files(
    static_files: &StaticFileStore,
    wal: &ReorgWalPayload,
) -> Result<(), StorageError> {
    let truncate_from = wal.common_ancestor_height.checked_add(1).ok_or_else(|| {
        StorageError::InvalidReorg("common_ancestor_height overflow in reorg.wal".into())
    })?;
    static_files.truncate_from(truncate_from)?;
    for entry in &wal.entries {
        static_files
            .headers
            .put(entry.height, &entry.raw_header_jam)?;
        static_files.txs.put(entry.height, &entry.raw_txs_encoded)?;
        if let Some(pow_jam) = &entry.raw_pow_jam {
            static_files.proofs.put(entry.height, pow_jam)?;
        }
    }
    static_files.sync_all()?;
    Ok(())
}

/// Write a durable `reorg.wal` using the exact production framing (intended for crash-recovery
/// integration tests simulating a crash between MDBX commit and StaticFiles replay).
#[doc(hidden)]
pub fn stage_reorg_wal_for_test(
    data_dir: &Path,
    common_ancestor_height: u64,
    old_tip: (u64, Digest),
    new_chain: &[BlockBundle],
) -> Result<(), StorageError> {
    let payload = build_reorg_wal_payload(common_ancestor_height, old_tip, new_chain)?;
    write_reorg_wal_atomic(data_dir, &payload)
}

/// Unified thread-safe storage engine for `nockr`.
///
/// All read methods operate directly on lock-free `libmdbx` MVCC snapshots (zero contention
/// with block ingestion). Write operations serialize through `write_lock` to keep Tier-1
/// MDBX and Tier-2 Zstd `StaticFiles` strictly consistent across commits and reorgs.
pub struct NockrStore {
    config: StorageConfig,
    mdbx: MdbxStore,
    static_files: StaticFileStore,
    exex: ExExHub,
    /// Serializes all mutations across Tier-1 MDBX and Tier-2 StaticFiles.
    /// Strict lock ordering: `write_lock` -> `reorg_rw_gate` -> `mdbx` / `static_files`.
    write_lock: Mutex<()>,
    /// Shared/exclusive gate eliminating torn reads between Tier-1 MDBX and Tier-2
    /// `StaticFiles` across `revert_to_height` and `apply_reorg`.
    reorg_rw_gate: RwLock<()>,
    /// Set when a post-MDBX-commit Tier-2 static-file update fails; refuses all further
    /// mutations and Tier-2 reads until `NockrStore::open` replays `reorg.wal` / reconciles Tier-2 segments.
    poisoned: AtomicBool,
    /// Exclusive OS advisory lock on `<data_dir>/nockr.lock` held for the lifetime of this store
    /// so concurrent CLI or node processes can never race `StaticFiles`, `reorg.wal`, or compaction.
    _dir_lock: fs::File,
}

/// Decoded `(tx_id, raw_tx_jam)` records for a single block.
pub type RawBlockTxs = Vec<(Digest, Vec<u8>)>;

impl NockrStore {
    /// Open or initialize a `NockrStore` at `config.data_dir`.
    ///
    /// Performs automatic crash recovery and Tier-1 / Tier-2 startup reconciliation:
    /// 1. Cleans up any leftover `reorg.wal.tmp` from an interrupted WAL write.
    /// 2. If `reorg.wal` exists: replays the new-branch static blobs if MDBX committed the
    ///    WAL's target tip, or discards the WAL if MDBX remained on the old tip.
    /// 3. Truncates any orphan `StaticFiles` records strictly above the canonical MDBX tip
    ///    (or from height `0` if MDBX is empty).
    /// 4. Verifies that the canonical MDBX tip header and transactions are readable and
    ///    CRC32-valid in `StaticFiles`.
    pub fn open(config: StorageConfig) -> Result<Self, StorageError> {
        fs::create_dir_all(&config.data_dir)?;
        let lock_path = config.data_dir.join("nockr.lock");
        let dir_lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        match dir_lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(StorageError::DatabaseLocked {
                    path: config.data_dir.display().to_string(),
                });
            }
            Err(fs::TryLockError::Error(err)) => return Err(StorageError::Io(err)),
        }

        let mdbx = MdbxStore::open(&config)?;
        let static_files = StaticFileStore::open(&config.data_dir, config.zstd_level)?;

        // Clean up any partial `reorg.wal.tmp` left by a crash before atomic WAL rename.
        let wal_tmp = config.data_dir.join(REORG_WAL_TMP_FILE);
        if wal_tmp.try_exists()? {
            match fs::remove_file(&wal_tmp) {
                Ok(()) => {
                    let _ = sync_dir(&config.data_dir);
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(StorageError::Io(err)),
            }
        }

        // Recover any pending `reorg.wal` left by a crash during `apply_reorg`.
        let wal_path = config.data_dir.join(REORG_WAL_FILE);
        if wal_path.try_exists()? {
            let wal = read_reorg_wal(&wal_path)?;
            let current_tip = mdbx.read_snapshot()?.tip()?;
            if current_tip == Some((wal.new_tip_height, wal.new_tip_hash)) {
                tracing::info!(
                    common_ancestor = wal.common_ancestor_height,
                    new_tip_height = wal.new_tip_height,
                    entries = wal.entries.len(),
                    "replaying committed reorg.wal into StaticFiles on startup"
                );
                apply_wal_entries_to_static_files(&static_files, &wal)?;
            } else {
                tracing::info!(
                    ?current_tip,
                    wal_new_tip_height = wal.new_tip_height,
                    "discarding uncommitted reorg.wal on startup"
                );
            }
            remove_reorg_wal(&config.data_dir)?;
        }

        // Reconcile Tier-2 `StaticFiles` against canonical Tier-1 MDBX tip.
        let (tip, pruned_below_height) = {
            let snap = mdbx.read_snapshot()?;
            (snap.tip()?, snap.pruned_below()?)
        };
        match tip {
            None => {
                // Remove any uncommitted genesis or orphan static blobs.
                static_files.truncate_from(0)?;
            }
            Some((tip_height, tip_hash)) => {
                let truncate_from = tip_height.checked_add(1).ok_or_else(|| {
                    StorageError::CorruptSegment {
                        segment: "meta",
                        reason: "canonical tip_height overflow".into(),
                    }
                })?;
                // Truncate any orphan records above canonical MDBX tip (from a crash between
                // `static_files.put` and MDBX commit, or between MDBX revert and truncation).
                static_files.truncate_from(truncate_from)?;

                // Verify that the canonical tip header and txs are present and CRC32-valid!
                if static_files.headers.get(tip_height)?.is_none() {
                    return Err(StorageError::CorruptSegment {
                        segment: "headers",
                        reason: format!(
                            "canonical MDBX tip height {tip_height} ({tip_hash}) is missing from StaticFiles (pruned_below={pruned_below_height})"
                        ),
                    });
                }
                if static_files.txs.get(tip_height)?.is_none() {
                    return Err(StorageError::CorruptSegment {
                        segment: "txs",
                        reason: format!(
                            "canonical MDBX tip height {tip_height} ({tip_hash}) is missing transactions in StaticFiles (pruned_below={pruned_below_height})"
                        ),
                    });
                }
            }
        }

        let exex = ExExHub::new(config.exex_channel_capacity);
        Ok(Self {
            config,
            mdbx,
            static_files,
            exex,
            write_lock: Mutex::new(()),
            reorg_rw_gate: RwLock::new(()),
            poisoned: AtomicBool::new(false),
            _dir_lock: dir_lock,
        })
    }

    fn check_not_poisoned(&self) -> Result<(), StorageError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(StorageError::CorruptSegment {
                segment: "store",
                reason: "store poisoned after post-commit static file failure; reopen required to replay WAL".into(),
            });
        }
        Ok(())
    }

    /// Returns `true` if a post-MDBX-commit static-file failure poisoned this store handle
    /// and a reopen is required to safely replay `reorg.wal` / reconcile static segments.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn config(&self) -> &StorageConfig {
        &self.config
    }

    /// Acquire a lock-free, point-in-time MVCC read snapshot of Tier-1 state.
    pub fn read_snapshot(&self) -> Result<MdbxReadSnapshot<'_>, StorageError> {
        self.mdbx.read_snapshot()
    }

    /// Subscribe to reorg-aware `ExExNotification` events.
    pub fn subscribe_exex(&self) -> broadcast::Receiver<Arc<ExExNotification>> {
        self.exex.subscribe()
    }

    /// Current canonical chain tip `(height, block_hash)`.
    pub fn tip(&self) -> Result<Option<(u64, Digest)>, StorageError> {
        self.mdbx.read_snapshot()?.tip()
    }

    /// Persist a known header (canonical or side-branch) indexed by block hash.
    pub fn put_known_header(&self, header: &StoredHeader) -> Result<(), StorageError> {
        self.check_not_poisoned()?;
        let _guard = self.write_lock.lock();
        self.check_not_poisoned()?;
        self.mdbx.put_known_header(header)
    }

    /// Atomically commit one validated block into Tier-2 `StaticFiles` and Tier-1 `libmdbx`,
    /// then broadcast an [`ExExNotification::ChainCommitted`].
    pub fn commit_block(&self, bundle: BlockBundle) -> Result<(), StorageError> {
        self.check_not_poisoned()?;
        let _guard = self.write_lock.lock();
        self.check_not_poisoned()?;
        let height = bundle.header.height;

        // Pre-check linkage against current MDBX tip BEFORE touching Tier-2 StaticFiles
        // so an invalid/stale height can never overwrite or truncate committed history.
        let prev_tip = self.mdbx.read_snapshot()?.tip()?;
        if let Some((prev_h, prev_hash)) = prev_tip {
            // Unconditionally forbid rolling the canonical tip backward or overwriting an
            // already-committed height via `commit_block` (reorgs MUST go through `apply_reorg`).
            if height <= prev_h {
                return Err(StorageError::HeightMismatch {
                    expected: prev_h.saturating_add(1),
                    actual: height,
                });
            }
            if !bundle.allow_bootstrap_anchor {
                let expected_h = prev_h.checked_add(1).ok_or(StorageError::HeightMismatch {
                    expected: u64::MAX,
                    actual: height,
                })?;
                if height != expected_h {
                    return Err(StorageError::HeightMismatch {
                        expected: expected_h,
                        actual: height,
                    });
                }
                if bundle.header.parent != prev_hash {
                    return Err(StorageError::ParentMismatch {
                        height,
                        expected: prev_hash,
                        actual: bundle.header.parent,
                    });
                }
            }
        } else if height != 0 && !bundle.allow_bootstrap_anchor {
            return Err(StorageError::HeightMismatch {
                expected: 0,
                actual: height,
            });
        }

        let rollback_from = match prev_tip {
            Some((prev_h, _)) => prev_h.checked_add(1),
            None => Some(0),
        };
        let rollback_static = || {
            if let Some(from) = rollback_from {
                if height >= from {
                    let _reorg_write = self.reorg_rw_gate.write();
                    if self.static_files.truncate_from(from).is_err() {
                        // Fail closed: if rollback truncation fails mid-way,
                        // poison the store so subsequent writes/reads require safe reopen recovery.
                        self.poisoned.store(true, Ordering::Release);
                    }
                }
            }
        };

        let tx_ids: Vec<Digest> = bundle.raw_txs.iter().map(|(id, _)| *id).collect();
        let txs_encoded = encode_val(&bundle.raw_txs)?;

        // 1. Append Tier-2 StaticFiles FIRST and durably `sync_all()` when `Durable` BEFORE
        //    committing Tier-1 MDBX, so MDBX NEVER persists a block whose static blobs are
        //    not already on disk!
        if let Err(err) = self.static_files.headers.put(height, &bundle.raw_header_jam) {
            rollback_static();
            return Err(err);
        }
        if let Err(err) = self.static_files.txs.put(height, &txs_encoded) {
            rollback_static();
            return Err(err);
        }
        if let Some(pow_jam) = &bundle.raw_pow_jam {
            if let Err(err) = self.static_files.proofs.put(height, pow_jam) {
                rollback_static();
                return Err(err);
            }
        }
        if self.config.sync_mode == DbSyncMode::Durable {
            if let Err(err) = self.static_files.sync_all() {
                rollback_static();
                return Err(err);
            }
        }

        // 2. Atomically commit Tier-1 hot state (UTXOs, lock-root index, headers, undo, ASERT, tx_index).
        if let Err(err) = self.mdbx.commit_block_atomic(
            &bundle.header,
            &tx_ids,
            &bundle.spent_names,
            &bundle.created_utxos,
            &bundle.asert_record,
            &self.config.mode,
            bundle.allow_bootstrap_anchor,
        ) {
            // Roll back the static-file append on Tier-1 failure so both tiers stay identical.
            rollback_static();
            return Err(err);
        }

        // 3. Notify ExEx consumers only after both tiers are durable.
        self.exex.publish(ExExNotification::ChainCommitted {
            tip_height: bundle.header.height,
            tip_hash: bundle.header.digest,
            headers: vec![bundle.header],
            created_utxos: bundle.created_utxos,
            spent_names: bundle.spent_names,
        });

        Ok(())
    }

    /// Atomically commit an entire contiguous batch of validated blocks into Tier-2 `StaticFiles`
    /// and Tier-1 `libmdbx` using ONE static `sync_all()` barrier and ONE MDBX RW transaction
    /// (~64x fewer `fsync` barriers and CoW page rewrites during durable sync while
    /// preserving identical crash-recovery semantics).
    pub fn commit_blocks_batch(&self, bundles: Vec<BlockBundle>) -> Result<(), StorageError> {
        if bundles.is_empty() {
            return Ok(());
        }
        if bundles.len() == 1 {
            if let Some(single) = bundles.into_iter().next() {
                return self.commit_block(single);
            }
            return Ok(());
        }

        self.check_not_poisoned()?;

        // Quick unlocked linkage pre-check against current MVCC tip so invalid batches skip
        // parallel Zstd compression work completely; re-checked authoritatively under `write_lock`.
        let check_batch_linkage = |prev_tip: Option<(u64, Digest)>| -> Result<(), StorageError> {
            let mut expected_prev = prev_tip;
            for bundle in &bundles {
                let height = bundle.header.height;
                if let Some((prev_h, prev_hash)) = expected_prev {
                    if height <= prev_h {
                        return Err(StorageError::HeightMismatch {
                            expected: prev_h.saturating_add(1),
                            actual: height,
                        });
                    }
                    if !bundle.allow_bootstrap_anchor {
                        let expected_h =
                            prev_h.checked_add(1).ok_or(StorageError::HeightMismatch {
                                expected: u64::MAX,
                                actual: height,
                            })?;
                        if height != expected_h {
                            return Err(StorageError::HeightMismatch {
                                expected: expected_h,
                                actual: height,
                            });
                        }
                        if bundle.header.parent != prev_hash {
                            return Err(StorageError::ParentMismatch {
                                height,
                                expected: prev_hash,
                                actual: bundle.header.parent,
                            });
                        }
                    }
                } else if height != 0 && !bundle.allow_bootstrap_anchor {
                    return Err(StorageError::HeightMismatch {
                        expected: 0,
                        actual: height,
                    });
                }
                expected_prev = Some((height, bundle.header.digest));
            }
            Ok(())
        };
        check_batch_linkage(self.mdbx.read_snapshot()?.tip()?)?;

        // Pre-encode bincode txs + CRC32 + Zstd-3 compress ALL blocks in parallel across Rayon
        // workers BEFORE acquiring `write_lock`.
        let prepared: Vec<_> = bundles
            .par_iter()
            .map(|bundle| {
                let height = bundle.header.height;
                let hdr_rec = self
                    .static_files
                    .headers
                    .prepare_record(height, &bundle.raw_header_jam)?;
                let txs_encoded = encode_val(&bundle.raw_txs)?;
                let tx_rec = self
                    .static_files
                    .txs
                    .prepare_record(height, &txs_encoded)?;
                let proof_rec = match &bundle.raw_pow_jam {
                    Some(pow_jam) => Some(self.static_files.proofs.prepare_record(height, pow_jam)?),
                    None => None,
                };
                Ok::<_, StorageError>((hdr_rec, tx_rec, proof_rec))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut hdr_recs = Vec::with_capacity(prepared.len());
        let mut tx_recs = Vec::with_capacity(prepared.len());
        let mut proof_recs = Vec::with_capacity(prepared.len());
        for (h, t, p) in prepared {
            hdr_recs.push(h);
            tx_recs.push(t);
            if let Some(pr) = p {
                proof_recs.push(pr);
            }
        }

        let _guard = self.write_lock.lock();
        self.check_not_poisoned()?;

        // Authoritative linkage check under `write_lock` before touching Tier-2 `StaticFiles`.
        let prev_tip = self.mdbx.read_snapshot()?.tip()?;
        check_batch_linkage(prev_tip)?;

        let rollback_from = match prev_tip {
            Some((prev_h, _)) => prev_h.checked_add(1),
            None => Some(0),
        };
        let rollback_static = || {
            if let Some(from) = rollback_from {
                let _reorg_write = self.reorg_rw_gate.write();
                if self.static_files.truncate_from(from).is_err() {
                    // Fail closed: poison the store on partial static rollback failure.
                    self.poisoned.store(true, Ordering::Release);
                }
            }
        };

        // 1. Coalesced batched Tier-2 writes (3 lock acquisitions, 6 syscalls) + ONE `sync_all()`.
        if let Err(err) = self.static_files.headers.put_precompressed_batch(&hdr_recs) {
            rollback_static();
            return Err(err);
        }
        if let Err(err) = self.static_files.txs.put_precompressed_batch(&tx_recs) {
            rollback_static();
            return Err(err);
        }
        if !proof_recs.is_empty() {
            if let Err(err) = self.static_files.proofs.put_precompressed_batch(&proof_recs) {
                rollback_static();
                return Err(err);
            }
        }
        if self.config.sync_mode == DbSyncMode::Durable {
            if let Err(err) = self.static_files.sync_all() {
                rollback_static();
                return Err(err);
            }
        }

        // 2. Atomically commit all blocks into Tier-1 MDBX inside ONE RW transaction.
        if let Err(err) = self.mdbx.commit_blocks_atomic(&bundles, &self.config.mode) {
            rollback_static();
            return Err(err);
        }

        // 3. Emit ONE batched ExEx notification after both tiers are durable, netting intra-batch
        //    create-then-spend UTXOs so downstream indexers receive a clean disjoint net diff
        //    matching single-block semantics.
        let mut headers = Vec::with_capacity(bundles.len());
        let mut net_created: std::collections::BTreeMap<NoteName, StoredUtxo> =
            std::collections::BTreeMap::new();
        let mut spent_names = Vec::new();
        let mut tip_height = 0u64;
        let mut tip_hash = Digest::ZERO;
        for b in bundles {
            tip_height = b.header.height;
            tip_hash = b.header.digest;
            headers.push(b.header);
            for spent in b.spent_names {
                if net_created.remove(&spent).is_none() {
                    spent_names.push(spent);
                }
            }
            for created in b.created_utxos {
                net_created.insert(created.name, created);
            }
        }
        let created_utxos: Vec<StoredUtxo> = net_created.into_values().collect();
        self.exex.publish(ExExNotification::ChainCommitted {
            tip_height,
            tip_hash,
            headers,
            created_utxos,
            spent_names,
        });

        Ok(())
    }

    /// Atomically revert all canonical blocks strictly above `target_height`.
    pub fn revert_to_height(&self, target_height: u64) -> Result<Vec<UndoBlock>, StorageError> {
        self.check_not_poisoned()?;
        let _guard = self.write_lock.lock();
        self.check_not_poisoned()?;

        let (reverted, new_tip) = {
            let _reorg_write = self.reorg_rw_gate.write();
            let reverted = self.mdbx.revert_to_height(target_height)?;
            if reverted.is_empty() {
                return Ok(reverted);
            }

            let new_tip = reverted
                .last()
                .and_then(|u| u.prev_tip_height.zip(u.prev_tip_hash));
            let truncate_from = match new_tip {
                Some((h, _)) => match h.checked_add(1) {
                    Some(next) => next,
                    None => {
                        self.poisoned.store(true, Ordering::Release);
                        return Err(StorageError::InvalidReorg(
                            "reverted tip height overflow".into(),
                        ));
                    }
                },
                None => 0,
            };

            // Truncate Tier-2 static files to match the new canonical tip and fsync when Durable.
            // If this fails AFTER MDBX already reverted, poison this handle so no further commits
            // can leave stale orphan static blobs behind before reopen reconciles both tiers.
            let static_res = self.static_files.truncate_from(truncate_from).and_then(|()| {
                if self.config.sync_mode == DbSyncMode::Durable {
                    self.static_files.sync_all()
                } else {
                    Ok(())
                }
            });
            if let Err(err) = static_res {
                self.poisoned.store(true, Ordering::Release);
                return Err(err);
            }
            (reverted, new_tip)
        };

        // Net intra-branch create-then-spend across reverted blocks (`reverted` is newest-to-oldest)
        // so `restored_utxos` and `removed_names` are strictly disjoint.
        let reverted_heights: Vec<u64> = reverted.iter().map(|u| u.height).collect();
        let mut net_restored: std::collections::BTreeMap<NoteName, StoredUtxo> =
            std::collections::BTreeMap::new();
        let mut removed_names = Vec::new();
        for u in &reverted {
            for name in &u.created_names {
                if net_restored.remove(name).is_none() {
                    removed_names.push(*name);
                }
            }
            for utxo in &u.spent_utxos {
                net_restored.insert(utxo.name, utxo.clone());
            }
        }
        let restored_utxos: Vec<StoredUtxo> = net_restored.into_values().collect();

        self.exex.publish(ExExNotification::ChainReverted {
            new_tip_height: new_tip.map(|(h, _)| h),
            new_tip_hash: new_tip.map(|(_, hash)| hash),
            reverted_heights,
            restored_utxos,
            removed_names,
        });

        Ok(reverted)
    }

    /// Crash-atomically execute a chain reorganization:
    /// 1. Stage and durably fsync `<data_dir>/reorg.wal` containing the competing branch static blobs.
    /// 2. Execute BOTH the rollback to `common_ancestor_height` AND all `new_chain` block commits
    ///    inside ONE single libmdbx write transaction (if any bundle fails validation, ZERO state
    ///    in MDBX or `StaticFiles` is mutated!).
    /// 3. Truncate and write the new branch static payloads into `StaticFiles` and `sync_all()`.
    /// 4. Remove `reorg.wal` + `sync_dir()`.
    /// 5. Broadcast a single [`ExExNotification::ChainReorged`] only after durability is complete.
    pub fn apply_reorg(
        &self,
        common_ancestor_height: u64,
        new_chain: Vec<BlockBundle>,
    ) -> Result<(), StorageError> {
        self.check_not_poisoned()?;
        if new_chain.is_empty() {
            return Err(StorageError::InvalidReorg(
                "new_chain for reorg must be non-empty".into(),
            ));
        }
        if common_ancestor_height == u64::MAX {
            return Err(StorageError::InvalidReorg(
                "common_ancestor_height overflow".into(),
            ));
        }
        let _guard = self.write_lock.lock();
        self.check_not_poisoned()?;

        let (old_tip_height, old_tip_hash) = self
            .mdbx
            .read_snapshot()?
            .tip()?
            .ok_or_else(|| StorageError::InvalidReorg("cannot reorg an empty chain".into()))?;
        if common_ancestor_height > old_tip_height {
            return Err(StorageError::InvalidReorg(format!(
                "common ancestor {common_ancestor_height} > current tip {old_tip_height}"
            )));
        }

        // Step 1: Build and durably persist `<data_dir>/reorg.wal` BEFORE mutating MDBX or StaticFiles.
        let wal_payload =
            build_reorg_wal_payload(common_ancestor_height, (old_tip_height, old_tip_hash), &new_chain)?;
        if wal_payload.new_tip_height == old_tip_height && wal_payload.new_tip_hash == old_tip_hash {
            return Err(StorageError::InvalidReorg(
                "new_chain tip is identical to current canonical tip".into(),
            ));
        }
        write_reorg_wal_atomic(&self.config.data_dir, &wal_payload)?;

        // Critical swap window: hold `reorg_rw_gate.write()` strictly AFTER `write_lock`
        // across BOTH Tier-1 MDBX commit (Step 2) AND Tier-2 StaticFiles apply+sync (Step 3)
        // so concurrent readers NEVER observe a torn `(new_mdbx_header, old_static_blob)` state.
        let step2_and_3: Result<Vec<UndoBlock>, (bool, StorageError)> = {
            let _reorg_write = self.reorg_rw_gate.write();

            // Step 2: Execute rollback + all new-branch commits inside ONE single MDBX write transaction.
            match self.mdbx.apply_reorg_atomic(
                common_ancestor_height,
                &new_chain,
                &self.config.mode,
            ) {
                Ok((reverted, _committed_hashes)) => {
                    // Step 3: Truncate old fork and write new-branch static blobs durably (`sync_all()`).
                    // If this fails AFTER MDBX committed, poison this store handle and keep `reorg.wal`
                    // intact on disk so no subsequent commit can advance MDBX past the pending WAL
                    // before restart replays it cleanly in `NockrStore::open`.
                    if let Err(err) =
                        apply_wal_entries_to_static_files(&self.static_files, &wal_payload)
                    {
                        self.poisoned.store(true, Ordering::Release);
                        Err((true, err))
                    } else {
                        Ok(reverted)
                    }
                }
                Err(err) => Err((false, err)),
            }
        };

        let reverted = match step2_and_3 {
            Ok(reverted) => reverted,
            Err((mdbx_committed, err)) => {
                if !mdbx_committed {
                    // Single MDBX txn aborted cleanly: ZERO mutations in MDBX or StaticFiles.
                    let _ = remove_reorg_wal(&self.config.data_dir);
                }
                return Err(err);
            }
        };

        // Step 4: Remove `reorg.wal` + `sync_dir` now that both tiers are durable at `new_tip`.
        // Both MDBX and StaticFiles have already committed durably; if cleanup fails, warn and
        // proceed so callers still reconcile mempool and publish `ChainReorged` (WAL replay on
        // reopen is idempotent).
        if let Err(err) = remove_reorg_wal(&self.config.data_dir) {
            tracing::warn!(
                error = %err,
                new_tip_height = wal_payload.new_tip_height,
                new_tip_hash = %wal_payload.new_tip_hash,
                "failed to remove reorg.wal after durable reorg commit; WAL replay on reopen is idempotent"
            );
        }

        // Net intra-branch create-then-spend across `new_chain` (oldest-to-newest) so
        // `created_utxos` and `spent_names` are strictly disjoint.
        let new_tip_height = wal_payload.new_tip_height;
        let new_tip_hash = wal_payload.new_tip_hash;
        let mut committed_headers = Vec::with_capacity(new_chain.len());
        let mut net_created: std::collections::BTreeMap<NoteName, StoredUtxo> =
            std::collections::BTreeMap::new();
        let mut spent_names = Vec::new();
        for bundle in new_chain {
            committed_headers.push(bundle.header);
            for spent in bundle.spent_names {
                if net_created.remove(&spent).is_none() {
                    spent_names.push(spent);
                }
            }
            for created in bundle.created_utxos {
                net_created.insert(created.name, created);
            }
        }
        let created_utxos: Vec<StoredUtxo> = net_created.into_values().collect();

        // Step 5: Broadcast ExEx notification ONLY after the reorg is fully durable.
        self.exex.publish(ExExNotification::ChainReorged {
            common_ancestor_height,
            old_tip_height,
            old_tip_hash,
            new_tip_height,
            new_tip_hash,
            reverted_heights: reverted.into_iter().map(|u| u.height).collect(),
            committed_headers,
            created_utxos,
            spent_names,
        });

        Ok(())
    }

    /// Prune expired undo logs and old Zstd proofs (in `Pruned` mode) and reclaim physical disk space.
    pub fn compact_and_prune(&self) -> Result<PruneReport, StorageError> {
        self.check_not_poisoned()?;
        let _guard = self.write_lock.lock();
        self.check_not_poisoned()?;
        let Some((tip_height, _)) = self.mdbx.read_snapshot()?.tip()? else {
            return Ok(PruneReport::default());
        };

        let StorageMode::Pruned {
            keep_undo_blocks,
            keep_proofs_blocks,
        } = self.config.mode
        else {
            self.static_files.sync_all()?;
            self.mdbx.sync_flush()?;
            return Ok(PruneReport::default());
        };

        let undo_cutoff = tip_height.saturating_sub(keep_undo_blocks);
        let proofs_cutoff = tip_height.saturating_sub(keep_proofs_blocks);

        let pruned_undo_logs = self.mdbx.prune_undo_below(undo_cutoff, true)?;
        let (pruned_proofs, bytes_reclaimed) =
            self.static_files.proofs.prune_and_compact(proofs_cutoff)?;
        self.static_files.sync_all()?;
        self.mdbx.sync_flush()?;

        Ok(PruneReport {
            pruned_undo_logs,
            pruned_proofs,
            bytes_reclaimed,
        })
    }

    // ---- Lock-free Tier-1 & O(1) Tier-2 Readers ----

    pub fn get_utxo(&self, name: &NoteName) -> Result<Option<StoredUtxo>, StorageError> {
        self.mdbx.read_snapshot()?.get_utxo(name)
    }

    pub fn get_utxos_by_first_name(
        &self,
        first_name: &Digest,
        limit: usize,
        after_last: Option<&Digest>,
    ) -> Result<Vec<StoredUtxo>, StorageError> {
        self.mdbx
            .read_snapshot()?
            .get_utxos_by_first_name(first_name, limit, after_last)
    }

    pub fn get_header_by_height(&self, height: u64) -> Result<Option<StoredHeader>, StorageError> {
        self.mdbx.read_snapshot()?.get_header_by_height(height)
    }

    pub fn get_header_by_hash(&self, hash: &Digest) -> Result<Option<StoredHeader>, StorageError> {
        self.mdbx.read_snapshot()?.get_header_by_hash(hash)
    }

    pub fn get_height_by_hash(&self, hash: &Digest) -> Result<Option<u64>, StorageError> {
        self.mdbx.read_snapshot()?.get_height_by_hash(hash)
    }

    pub fn get_headers_range(
        &self,
        start_height: u64,
        limit: usize,
    ) -> Result<Vec<StoredHeader>, StorageError> {
        self.mdbx
            .read_snapshot()?
            .get_headers_range(start_height, limit)
    }

    pub fn get_asert_state(&self, hash: &Digest) -> Result<Option<PuzzleAsertRecord>, StorageError> {
        self.mdbx.read_snapshot()?.get_asert_state(hash)
    }

    pub fn get_tx_location(&self, tx_id: &Digest) -> Result<Option<TxLocation>, StorageError> {
        self.mdbx.read_snapshot()?.get_tx_location(tx_id)
    }

    fn get_block_txs_jam_unlocked(&self, height: u64) -> Result<Option<RawBlockTxs>, StorageError> {
        let Some(raw) = self.static_files.txs.get(height)? else {
            return Ok(None);
        };
        let txs: RawBlockTxs = decode_val(&raw)?;
        Ok(Some(txs))
    }

    /// O(1) static-file read of canonical raw block header jam at `height`.
    /// Gated on canonical Tier-1 MDBX membership so uncommitted mid-batch Tier-2 blobs are never
    /// visible to concurrent readers.
    pub fn get_header_jam(&self, height: u64) -> Result<Option<Vec<u8>>, StorageError> {
        self.check_not_poisoned()?;
        let _r = self.reorg_rw_gate.read();
        self.check_not_poisoned()?;
        if self
            .mdbx
            .read_snapshot()?
            .get_header_by_height(height)?
            .is_none()
        {
            return Ok(None);
        }
        self.static_files.headers.get(height)
    }

    /// O(1) static-file read of canonical PoW jam at `height` (`None` if pruned or absent).
    pub fn get_pow_jam(&self, height: u64) -> Result<Option<Vec<u8>>, StorageError> {
        self.check_not_poisoned()?;
        let _r = self.reorg_rw_gate.read();
        self.check_not_poisoned()?;
        if self
            .mdbx
            .read_snapshot()?
            .get_header_by_height(height)?
            .is_none()
        {
            return Ok(None);
        }
        self.static_files.proofs.get(height)
    }

    /// O(1) static-file read of all `(tx_id, raw_tx_jam)` records in block `height`.
    pub fn get_block_txs_jam(&self, height: u64) -> Result<Option<RawBlockTxs>, StorageError> {
        self.check_not_poisoned()?;
        let _r = self.reorg_rw_gate.read();
        self.check_not_poisoned()?;
        if self
            .mdbx
            .read_snapshot()?
            .get_header_by_height(height)?
            .is_none()
        {
            return Ok(None);
        }
        self.get_block_txs_jam_unlocked(height)
    }

    /// Atomically read selected parts of a canonical block under a single `reorg_rw_gate.read()`
    /// guard: avoids decompressing unused `headers`/`proofs`/`txs` static segments and
    /// preserves `(tx_id, raw_tx)` pairs when `want_txs` is true.
    #[allow(clippy::type_complexity)]
    pub fn read_canonical_block_parts(
        &self,
        height: u64,
        want_header_jam: bool,
        want_pow: bool,
        want_txs: bool,
    ) -> Result<
        Option<(
            StoredHeader,
            Option<Vec<u8>>,
            Option<Vec<u8>>,
            Option<Vec<(Digest, Vec<u8>)>>,
        )>,
        StorageError,
    > {
        self.check_not_poisoned()?;
        let _r = self.reorg_rw_gate.read();
        self.check_not_poisoned()?;
        let Some(header) = self.mdbx.read_snapshot()?.get_header_by_height(height)? else {
            return Ok(None);
        };
        let raw_header_jam = if want_header_jam {
            Some(self.static_files.headers.get(height)?.ok_or_else(|| {
                StorageError::CorruptSegment {
                    segment: "headers",
                    reason: format!(
                        "canonical header {} at height {height} missing from headers static segment",
                        header.digest
                    ),
                }
            })?)
        } else {
            None
        };
        let raw_pow_jam = if want_pow {
            self.static_files.proofs.get(height)?
        } else {
            None
        };
        let raw_txs = if want_txs {
            Some(self.get_block_txs_jam_unlocked(height)?.ok_or_else(|| {
                StorageError::CorruptSegment {
                    segment: "txs",
                    reason: format!(
                        "canonical block {} at height {height} missing from txs static segment",
                        header.digest
                    ),
                }
            })?)
        } else {
            None
        };
        Ok(Some((header, raw_header_jam, raw_pow_jam, raw_txs)))
    }

    /// Atomically read a canonical block's Tier-1 `StoredHeader` alongside its Tier-2 static
    /// blobs `(header, raw_header_jam, raw_pow_jam, raw_txs)` under a single `reorg_rw_gate.read()`
    /// guard so concurrent P2P/RPC readers NEVER observe a torn `(new_mdbx_header, old_static_blob)`.
    #[allow(clippy::type_complexity)]
    pub fn read_canonical_block_blobs(
        &self,
        height: u64,
    ) -> Result<Option<(StoredHeader, Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>)>, StorageError> {
        let Some((header, hdr_opt, pow_opt, txs_opt)) =
            self.read_canonical_block_parts(height, true, true, true)?
        else {
            return Ok(None);
        };
        let raw_header_jam = hdr_opt.unwrap_or_default();
        let raw_txs = txs_opt
            .unwrap_or_default()
            .into_iter()
            .map(|(_, raw_tx)| raw_tx)
            .collect();
        Ok(Some((header, raw_header_jam, pow_opt, raw_txs)))
    }

    /// Lookup a single raw transaction jam by `tx_id` via `tx_index` + O(1) static-file seek.
    pub fn get_tx_by_id(&self, tx_id: &Digest) -> Result<Option<(TxLocation, Vec<u8>)>, StorageError> {
        self.check_not_poisoned()?;
        let _r = self.reorg_rw_gate.read();
        self.check_not_poisoned()?;
        let Some(loc) = self.mdbx.read_snapshot()?.get_tx_location(tx_id)? else {
            return Ok(None);
        };
        let Some(txs) = self.get_block_txs_jam_unlocked(loc.height)? else {
            return Ok(None);
        };
        if let Some((id, bytes)) = txs.get(loc.tx_index as usize) {
            if id == tx_id {
                return Ok(Some((loc, bytes.clone())));
            }
        }
        // Fallback linear scan within block in case index order differed.
        for (id, bytes) in txs {
            if &id == tx_id {
                return Ok(Some((loc, bytes)));
            }
        }
        Ok(None)
    }

    /// Collect comprehensive storage utilization and Zstd compression telemetry.
    pub fn stats(&self) -> Result<StorageStats, StorageError> {
        let _r = self.reorg_rw_gate.read();
        let snap = self.mdbx.read_snapshot()?;
        let tip = snap.tip()?;
        let live_utxo_count = snap.table_entry_count(TBL_LIVE_UTXOS)?;
        let canonical_header_count = snap.table_entry_count(TBL_CANONICAL_HEADERS)?;
        let undo_log_count = snap.table_entry_count(TBL_REORG_UNDO_LOGS)?;
        let tx_index_count = snap.table_entry_count(TBL_TX_INDEX)?;
        let pruned_below_height = snap.pruned_below()?;

        let mdbx_file_bytes = self.mdbx.db_file_bytes();
        let h_st = self.static_files.headers.stats();
        let t_st = self.static_files.txs.stats();
        let p_st = self.static_files.proofs.stats();

        let static_headers_bytes = h_st.seg_bytes + h_st.idx_bytes;
        let static_txs_bytes = t_st.seg_bytes + t_st.idx_bytes;
        let static_proofs_bytes = p_st.seg_bytes + p_st.idx_bytes;
        let total_disk_bytes =
            mdbx_file_bytes + static_headers_bytes + static_txs_bytes + static_proofs_bytes;

        let raw_history_bytes = h_st.raw_bytes + t_st.raw_bytes + p_st.raw_bytes;
        let compressed_history_bytes = h_st.comp_bytes + t_st.comp_bytes + p_st.comp_bytes;
        let compression_ratio = if compressed_history_bytes > 0 {
            raw_history_bytes as f64 / compressed_history_bytes as f64
        } else {
            1.0
        };

        Ok(StorageStats {
            tip_height: tip.map(|(h, _)| h),
            tip_hash: tip.map(|(_, hash)| hash),
            live_utxo_count,
            canonical_header_count,
            undo_log_count,
            tx_index_count,
            mdbx_file_bytes,
            static_headers_bytes,
            static_txs_bytes,
            static_proofs_bytes,
            total_disk_bytes,
            raw_history_bytes,
            compressed_history_bytes,
            compression_ratio,
            pruned_below_height,
            mode: self.config.mode.clone(),
        })
    }

    pub fn flush(&self) -> Result<(), StorageError> {
        let _guard = self.write_lock.lock();
        self.static_files.sync_all()?;
        self.mdbx.sync_flush()?;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use nockr_primitives::belt::Belt;
    use nockr_primitives::block::PuzzleKind;
    use nockr_primitives::tx::BigNum;
    use tempfile::tempdir;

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

    fn make_header(height: u64, seed: u64, parent: Digest) -> StoredHeader {
        StoredHeader {
            height,
            version: 1,
            digest: test_digest(seed),
            parent,
            timestamp: 9_223_372_093_700_000_000 + height * 600,
            epoch_counter: height,
            target: BigNum::from_u64(1000),
            accumulated_work: BigNum::from_u64((height + 1) * 1000),
            puzzle_kind: PuzzleKind::Zk,
            tx_count: 1,
            tx_ids: vec![test_digest(seed + 100)],
            coinbase_total: 0,
            fee_total: 0,
            msg: Vec::new(),
        }
    }

    fn make_bundle(header: StoredHeader, tx_id: Digest) -> BlockBundle {
        BlockBundle {
            raw_header_jam: format!("hdr_{}", header.height).into_bytes(),
            raw_pow_jam: Some(vec![header.height as u8; 64]),
            raw_txs: vec![(tx_id, format!("tx_{}", header.height).into_bytes())],
            spent_names: Vec::new(),
            created_utxos: Vec::new(),
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
            header,
        }
    }

    #[test]
    fn poisoned_store_rejects_all_tier2_reads_and_revert_derives_tip_from_undo() {
        let dir = tempdir().expect("tempdir");
        let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Archive);
        let store = NockrStore::open(cfg).expect("open store");

        let h0 = make_header(0, 10, Digest::ZERO);
        let tx0 = test_digest(110);
        let h1 = make_header(1, 20, h0.digest);
        let tx1 = test_digest(120);
        let h2 = make_header(2, 30, h1.digest);
        let tx2 = test_digest(130);

        store.commit_block(make_bundle(h0.clone(), tx0)).expect("commit h0");
        store.commit_block(make_bundle(h1.clone(), tx1)).expect("commit h1");
        store.commit_block(make_bundle(h2.clone(), tx2)).expect("commit h2");

        // `commit_block` MUST reject rolling the tip backward or overwriting an existing
        // height (`height <= prev_h`), even if `allow_bootstrap_anchor == true`.
        let mut rollback_bundle = make_bundle(h1.clone(), tx1);
        rollback_bundle.allow_bootstrap_anchor = true;
        assert!(
            matches!(
                store.commit_block(rollback_bundle),
                Err(StorageError::HeightMismatch {
                    expected: 3,
                    actual: 1,
                })
            ),
            "commit_block must forbid tip rollback even with allow_bootstrap_anchor=true"
        );
        assert_eq!(store.tip().expect("tip intact"), Some((2, h2.digest)));

        // Verify `revert_to_height` derives `new_tip` from `reverted.last()` accurately.
        let mut rx = store.subscribe_exex();
        let undone = store.revert_to_height(1).expect("revert to 1");
        assert_eq!(undone.len(), 1);
        assert_eq!(undone[0].height, 2);
        assert_eq!(store.tip().expect("tip"), Some((1, h1.digest)));
        let notif = rx.try_recv().expect("ChainReverted event");
        assert!(
            matches!(
                notif.as_ref(),
                ExExNotification::ChainReverted {
                    new_tip_height: Some(1),
                    new_tip_hash: Some(hash),
                    reverted_heights,
                    ..
                } if *hash == h1.digest && reverted_heights == &vec![2]
            ),
            "expected ChainReverted at height 1, got {notif:?}"
        );

        // Poison the store and verify EVERY Tier-2 read method refuses to serve potentially
        // mismatched Tier-1/Tier-2 data!
        store.poisoned.store(true, Ordering::Release);
        assert!(store.is_poisoned());

        let assert_poisoned = |res: Result<(), StorageError>, op: &str| {
            assert!(
                matches!(
                    res,
                    Err(StorageError::CorruptSegment {
                        segment: "store",
                        ref reason,
                    }) if reason.contains("poisoned")
                ),
                "{op}: expected poisoned CorruptSegment, got {res:?}"
            );
        };

        assert_poisoned(
            store.read_canonical_block_blobs(1).map(|_| ()),
            "read_canonical_block_blobs",
        );
        assert_poisoned(store.get_header_jam(1).map(|_| ()), "get_header_jam");
        assert_poisoned(store.get_pow_jam(1).map(|_| ()), "get_pow_jam");
        assert_poisoned(store.get_block_txs_jam(1).map(|_| ()), "get_block_txs_jam");
        assert_poisoned(store.get_tx_by_id(&tx1).map(|_| ()), "get_tx_by_id");
    }
}
