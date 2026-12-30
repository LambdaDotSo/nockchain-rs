//! `nockr-storage`: Reth-style 2-tier storage engine for Nockchain.
//!
//! - **Tier 1 (Hot Mutable State):** `libmdbx` zero-copy mmap MVCC B+Tree (`LiveUtxos`,
//!   `LockRootUtxoIndex`, `CanonicalHeaders`, `BlockHashToHeight`, `ReorgUndoLogs`,
//!   `AsertState`, `TxIndex`).
//! - **Tier 2 (Cold Immutable History):** Append-only Zstd-compressed `StaticFiles`
//!   (`headers`, `txs`, `proofs`) with fixed-width `.idx` random-access offset tables
//!   and CRC32 integrity verification.
//! - **Execution Extensions (`ExEx`):** Atomic, reorg-aware broadcast notifications.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod error;
pub mod exex;
pub mod mdbx;
pub mod static_files;
pub mod store;
pub mod types;

pub use error::StorageError;
pub use exex::{ExExHub, ExExNotification};
pub use mdbx::{decode_note_name_key, encode_note_name_key, MdbxReadSnapshot, MdbxStore};
pub use static_files::{SegmentStats, StaticFileStore, StaticSegment};
pub use store::NockrStore;
pub use types::{
    BlockBundle, DbSyncMode, PruneReport, PuzzleAnchorSnapshot, PuzzleAsertRecord, StorageConfig,
    StorageMode, StorageStats, StoredHeader, StoredUtxo, TxLocation, UndoBlock,
};
