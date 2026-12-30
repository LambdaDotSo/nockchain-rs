//! Storage error types for `nockr-storage`.

use nockr_primitives::tip5::Digest;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("libmdbx error: {0}")]
    Mdbx(#[from] libmdbx::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Codec(String),

    #[error("static file segment {segment} is corrupt: {reason}")]
    CorruptSegment {
        segment: &'static str,
        reason: String,
    },

    #[error(
        "CRC32 checksum mismatch in {segment} at height {height}: expected {expected:#010x}, got {actual:#010x}"
    )]
    ChecksumMismatch {
        segment: &'static str,
        height: u64,
        expected: u32,
        actual: u32,
    },

    #[error("height mismatch: expected {expected}, got {actual}")]
    HeightMismatch { expected: u64, actual: u64 },

    #[error("parent hash mismatch at height {height}: expected {expected}, got {actual}")]
    ParentMismatch {
        height: u64,
        expected: Digest,
        actual: Digest,
    },

    #[error("UTXO not found when spending: {first}:{last}")]
    MissingUtxo { first: Digest, last: Digest },

    #[error("duplicate UTXO creation: {first}:{last}")]
    DuplicateUtxo { first: Digest, last: Digest },

    #[error("reorg rollback error: {0}")]
    InvalidReorg(String),

    #[error("record not found: {0}")]
    NotFound(String),

    #[error("database directory is locked by another running process: {path} (stop the running node or query its HTTP/gRPC endpoints)")]
    DatabaseLocked { path: String },
}
