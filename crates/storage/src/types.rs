//! Core storage models, configuration, and telemetry types.

use std::path::PathBuf;

use nockr_primitives::block::{Page, PuzzleKind};
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{BigNum, Note, NoteName};
use serde::{Deserialize, Serialize};

/// Operating profile balancing disk footprint against historical queryability.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum StorageMode {
    /// Ultra-compact full-node / miner mode:
    /// - Retains full live UTXO set and all canonical headers forever.
    /// - Retains reorg undo logs for `keep_undo_blocks` (default 256).
    /// - Retains Zstd-compressed proofs for `keep_proofs_blocks` (default 256)
    ///   and prunes older proofs once past finality/checkpoints.
    /// - Skips persistent archive `tx_index` outside the undo window.
    Pruned {
        keep_undo_blocks: u64,
        keep_proofs_blocks: u64,
    },
    /// Full archive / explorer mode:
    /// - Retains all headers, transactions, proofs, and full `tx_id -> (height, idx)` index.
    Archive,
}

impl Default for StorageMode {
    fn default() -> Self {
        Self::Pruned {
            keep_undo_blocks: 256,
            keep_proofs_blocks: 256,
        }
    }
}

/// Durability level for storage commits (Tier-1 libmdbx + Tier-2 StaticFiles).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum DbSyncMode {
    /// Full POSIX `fsync`/`fdatasync` on every commit (default; crash-durable).
    #[default]
    Durable,
    /// Flush data pages on commit, rely on OS for meta sync (explicit fast-sync / benchmark opt-in).
    SafeNoSync,
}

/// Storage configuration for [`crate::NockrStore`].
#[derive(Clone, Debug)]
pub struct StorageConfig {
    pub data_dir: PathBuf,
    pub mode: StorageMode,
    /// Upper virtual address space limit for libmdbx mmap (does not pre-allocate disk!).
    pub max_db_size_bytes: isize,
    /// Zstd compression level for cold static-file segments (1..=19, default 3).
    pub zstd_level: i32,
    pub sync_mode: DbSyncMode,
    /// Broadcast channel capacity for ExEx notifications.
    pub exex_channel_capacity: usize,
}

impl StorageConfig {
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            mode: StorageMode::default(),
            // 64 GiB virtual mmap ceiling (grows lazily from 4 MiB in 16 MiB steps).
            max_db_size_bytes: 64 * 1024 * 1024 * 1024,
            zstd_level: 3,
            sync_mode: DbSyncMode::Durable,
            exex_channel_capacity: 1024,
        }
    }

    pub fn with_mode(mut self, mode: StorageMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_zstd_level(mut self, level: i32) -> Self {
        self.zstd_level = level.clamp(1, 19);
        self
    }

    pub fn with_sync_mode(mut self, sync_mode: DbSyncMode) -> Self {
        self.sync_mode = sync_mode;
        self
    }
}

/// Compact canonical block header stored in Tier-1 MDBX (`canonical_headers` & `header_by_hash`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StoredHeader {
    pub height: u64,
    pub version: u32,
    pub digest: Digest,
    pub parent: Digest,
    /// Raw Nockchain timestamp atom (`@da` seconds since Urbit epoch).
    pub timestamp: u64,
    pub epoch_counter: u64,
    pub target: BigNum,
    pub accumulated_work: BigNum,
    pub puzzle_kind: PuzzleKind,
    pub tx_count: u32,
    /// Committed transaction IDs in this block (stored inline in MDBX so `GetBlocks` serves
    /// paginated headers with zero Zstd `txs.seg` decompression!).
    #[serde(default)]
    pub tx_ids: Vec<Digest>,
    pub coinbase_total: u64,
    pub fee_total: u64,
    pub msg: Vec<u64>,
}

impl StoredHeader {
    /// Construct a compact header from a decoded `Page`.
    pub fn from_page(page: &Page, puzzle_kind: PuzzleKind, fee_total: u64) -> Self {
        let coinbase_total = match &page.coinbase {
            nockr_primitives::block::CoinbaseSplit::V0(v) => {
                v.iter().fold(0u64, |acc, (_, c)| acc.saturating_add(*c))
            }
            nockr_primitives::block::CoinbaseSplit::V1(v) => {
                v.iter().fold(0u64, |acc, (_, c)| acc.saturating_add(*c))
            }
        };
        Self {
            height: page.height,
            version: page.version,
            digest: page.digest,
            parent: page.parent,
            timestamp: page.timestamp,
            epoch_counter: page.epoch_counter,
            target: page.target.clone(),
            accumulated_work: page.accumulated_work.clone(),
            puzzle_kind,
            tx_count: page.tx_ids.len() as u32,
            tx_ids: page.tx_ids.clone(),
            coinbase_total,
            fee_total,
            msg: page.msg.iter().map(|b| b.as_u64()).collect(),
        }
    }

    /// Unix timestamp in seconds (clamped at 0 for pre-epoch genesis if any).
    pub fn unix_timestamp(&self) -> u64 {
        self.timestamp
            .saturating_sub(nockr_primitives::constants::URBIT_EPOCH_UNIX_OFFSET_SECS)
    }
}

/// Live UTXO entry stored in Tier-1 MDBX (`live_utxos`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StoredUtxo {
    pub name: NoteName,
    pub note: Note,
    pub created_height: u64,
    pub created_tx_id: Option<Digest>,
    pub is_coinbase: bool,
}

/// Reorg undo entry stored in Tier-1 MDBX (`reorg_undo_logs`) keyed by height.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UndoBlock {
    pub height: u64,
    pub block_hash: Digest,
    pub parent_hash: Digest,
    pub created_names: Vec<NoteName>,
    pub spent_utxos: Vec<StoredUtxo>,
    pub tx_ids: Vec<Digest>,
    pub prev_tip_height: Option<u64>,
    pub prev_tip_hash: Option<Digest>,
}

/// Per-puzzle branch-local ASERT anchor snapshot cached at each block hash.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PuzzleAnchorSnapshot {
    pub anchor_height: u64,
    pub anchor_parent_mtp: u64,
    pub anchor_target: BigNum,
}

/// Branch-local ASERT + median-time-past state at a specific block hash.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PuzzleAsertRecord {
    pub zk_anchor: Option<PuzzleAnchorSnapshot>,
    pub ai_anchor: Option<PuzzleAnchorSnapshot>,
    /// True iff pre-ASERT epoch start tracking (`epoch_start_mtp`) is valid on this branch.
    #[serde(default)]
    pub has_epoch_start: bool,
    /// MTP of the block preceding the start of the current pre-ASERT epoch
    /// (`min-timestamps[epoch-start[bid]]` in `consensus.hoon:657-668, 735-743`).
    #[serde(default)]
    pub epoch_start_mtp: u64,
    /// Cached dynamic anchor MTP (`activation_height - 1`) for the active `%zk` ASERT regime
    /// governing children of this block (`asert-anchor-min-timestamps[%zk]`).
    #[serde(default)]
    pub zk_anchor_mtp: Option<u64>,
    /// Cached dynamic anchor MTP (`activation_height - 1`) for the active `%ai` ASERT regime
    /// governing children of this block (`asert-anchor-min-timestamps[%ai]`).
    #[serde(default)]
    pub ai_anchor_mtp: Option<u64>,
    /// Post-AI branch-local `%zk` block count in current dual-puzzle ASERT regime.
    #[serde(default)]
    pub zk_count: u64,
    /// Post-AI branch-local `%ai` block count in current dual-puzzle ASERT regime.
    #[serde(default)]
    pub ai_count: u64,
    /// MTP of the latest `%zk` block in the current dual-puzzle ASERT regime (`zk-head`).
    #[serde(default)]
    pub last_zk_mtp: Option<u64>,
    /// MTP of the latest `%ai` block in the current dual-puzzle ASERT regime (`ai-head`).
    #[serde(default)]
    pub last_ai_mtp: Option<u64>,
    pub last_zk_height: Option<u64>,
    pub last_zk_hash: Option<Digest>,
    pub last_ai_height: Option<u64>,
    pub last_ai_hash: Option<Digest>,
    /// Up to 11 most recent block timestamps ending at this block (oldest -> newest)
    /// for O(1) median-of-11 MTP computation without walking parent headers.
    pub recent_timestamps: Vec<u64>,
}

/// Transaction location pointer in `tx_index`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TxLocation {
    pub height: u64,
    pub tx_index: u32,
    pub block_hash: Digest,
}

/// Complete, validated block bundle ready for atomic commit into [`crate::NockrStore`].
#[derive(Clone, Debug)]
pub struct BlockBundle {
    pub header: StoredHeader,
    /// Canonical jammed block header/page bytes (stored Zstd-compressed in `headers.seg`).
    pub raw_header_jam: Vec<u8>,
    /// Canonical jammed PoW bytes if present (stored Zstd-compressed in `proofs.seg`).
    pub raw_pow_jam: Option<Vec<u8>>,
    /// Ordered list of `(tx_id, raw_tx_jam_bytes)` in the block (stored Zstd-compressed in `txs.seg`).
    pub raw_txs: Vec<(Digest, Vec<u8>)>,
    /// Note names consumed by transactions in this block.
    pub spent_names: Vec<NoteName>,
    /// New notes produced by coinbase + transactions in this block.
    pub created_utxos: Vec<StoredUtxo>,
    /// Branch-local ASERT/MTP snapshot at this block.
    pub asert_record: PuzzleAsertRecord,
    /// When `true`, allows bootstrapping at a non-zero height (e.g., fixture tests or snapshot sync).
    pub allow_bootstrap_anchor: bool,
}

/// Storage utilization and compression telemetry.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StorageStats {
    pub tip_height: Option<u64>,
    pub tip_hash: Option<Digest>,
    pub live_utxo_count: u64,
    pub canonical_header_count: u64,
    pub undo_log_count: u64,
    pub tx_index_count: u64,
    pub mdbx_file_bytes: u64,
    pub static_headers_bytes: u64,
    pub static_txs_bytes: u64,
    pub static_proofs_bytes: u64,
    pub total_disk_bytes: u64,
    pub raw_history_bytes: u64,
    pub compressed_history_bytes: u64,
    pub compression_ratio: f64,
    pub pruned_below_height: u64,
    pub mode: StorageMode,
}

/// Summary returned by [`crate::NockrStore::compact_and_prune`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PruneReport {
    pub pruned_undo_logs: u64,
    pub pruned_proofs: u64,
    pub bytes_reclaimed: u64,
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use nockr_primitives::tx::{NoteData, NoteDataValue, SharedBytes};
    use serde::{Deserialize, Serialize};

    use super::*;

    #[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
    struct LegacyNoteDataValue {
        jammed: Vec<u8>,
        leaf_count: u64,
        hashable_digest: Digest,
    }

    #[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
    struct LegacyNoteData {
        entries: BTreeMap<u64, LegacyNoteDataValue>,
    }

    /// Verify `SharedBytes` (`Arc<[u8]>`) serializes bit-for-bit identically to legacy
    /// `Vec<u8>` under `bincode::config::standard()` so MDBX `StoredUtxo` compatibility is exact.
    #[test]
    fn shared_bytes_bincode_wire_parity_with_vec_u8() {
        let cfg = bincode::config::standard();
        let d1 = Digest::from_u64s([11, 22, 33, 44, 55]).expect("d1");
        let d2 = Digest::from_u64s([66, 77, 88, 99, 100]).expect("d2");

        let mut new_entries = BTreeMap::new();
        new_entries.insert(
            0x6b63_6f6c, // %lock
            NoteDataValue {
                jammed: SharedBytes::from(vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01]),
                leaf_count: 7,
                hashable_digest: d1,
            },
        );
        new_entries.insert(
            0x6d65_6d6f, // %memo
            NoteDataValue {
                jammed: SharedBytes::from(Vec::<u8>::new()),
                leaf_count: 1,
                hashable_digest: d2,
            },
        );
        let new_nd = NoteData {
            entries: new_entries,
        };

        let mut legacy_entries = BTreeMap::new();
        legacy_entries.insert(
            0x6b63_6f6c,
            LegacyNoteDataValue {
                jammed: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01],
                leaf_count: 7,
                hashable_digest: d1,
            },
        );
        legacy_entries.insert(
            0x6d65_6d6f,
            LegacyNoteDataValue {
                jammed: Vec::new(),
                leaf_count: 1,
                hashable_digest: d2,
            },
        );
        let legacy_nd = LegacyNoteData {
            entries: legacy_entries,
        };

        let new_bytes = bincode::serde::encode_to_vec(&new_nd, cfg).expect("encode NoteData");
        let legacy_bytes =
            bincode::serde::encode_to_vec(&legacy_nd, cfg).expect("encode LegacyNoteData");
        assert_eq!(
            new_bytes, legacy_bytes,
            "SharedBytes bincode wire representation MUST be byte-for-byte identical to Vec<u8>"
        );

        let (decoded_new, n1): (NoteData, usize) =
            bincode::serde::decode_from_slice(&legacy_bytes, cfg)
                .expect("decode legacy bytes into NoteData");
        assert_eq!(n1, legacy_bytes.len());
        assert_eq!(decoded_new, new_nd);

        let (decoded_legacy, n2): (LegacyNoteData, usize) =
            bincode::serde::decode_from_slice(&new_bytes, cfg)
                .expect("decode NoteData bytes into LegacyNoteData");
        assert_eq!(n2, new_bytes.len());
        assert_eq!(decoded_legacy, legacy_nd);
    }
}
