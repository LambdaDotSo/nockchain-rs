//! Consensus validation error types for `nockr-consensus`.

use nockr_primitives::block::BlockError;
use nockr_primitives::jam::JamError;
use nockr_primitives::noun::NounError;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::TxError;
use nockr_storage::StorageError;
use num_bigint::BigUint;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConsensusError {
    #[error("noun decode error: {0}")]
    Noun(#[from] NounError),

    #[error("jam decode/encode error: {0}")]
    Jam(#[from] JamError),

    #[error("block decode error: {0}")]
    Block(#[from] BlockError),

    #[error("transaction error: {0}")]
    Tx(#[from] TxError),

    #[error("storage error: {0}")]
    Storage(#[from] StorageError),

    #[error("checkpoint mismatch at height {height}: expected {expected}, got {actual}")]
    CheckpointMismatch {
        height: u64,
        expected: Digest,
        actual: Digest,
    },

    #[error("invalid block version {version} at height {height}")]
    InvalidVersion { height: u64, version: u32 },

    #[error("block digest mismatch: header declares {declared}, computed {computed}")]
    DigestMismatch { declared: Digest, computed: Digest },

    #[error("parent not found or mismatch at height {height}: {parent}")]
    InvalidParent { height: u64, parent: Digest },

    #[error("timestamp {timestamp} violates consensus bounds (mtp={mtp}, max={max_allowed})")]
    InvalidTimestamp {
        timestamp: u64,
        mtp: u64,
        max_allowed: u64,
    },

    #[error("target mismatch at height {height}: expected {expected}, got {actual}")]
    TargetMismatch {
        height: u64,
        expected: BigUint,
        actual: BigUint,
    },

    #[error("accumulated work mismatch at height {height}: expected {expected}, got {actual}")]
    AccumulatedWorkMismatch {
        height: u64,
        expected: BigUint,
        actual: BigUint,
    },

    #[error("epoch counter mismatch at height {height}: expected {expected}, got {actual}")]
    EpochCounterMismatch {
        height: u64,
        expected: u64,
        actual: u64,
    },

    #[error("invalid coinbase at height {height}: {reason}")]
    InvalidCoinbase { height: u64, reason: String },

    #[error("block size {actual_bits} bits exceeds max {max_bits} bits")]
    OversizedBlock { actual_bits: u64, max_bits: u64 },

    #[error("block transaction set mismatch: {0}")]
    TxSetMismatch(String),

    #[error("double-spend within block on note {first}:{last}")]
    DoubleSpendInBlock { first: Digest, last: Digest },

    #[error("missing UTXO {first}:{last} referenced by tx {tx_id}")]
    MissingUtxo {
        tx_id: Digest,
        first: Digest,
        last: Digest,
    },

    #[error("tx {tx_id} failed UTXO / timelock / value validation: {reason}")]
    InvalidTransaction { tx_id: Digest, reason: String },

    #[error("proof-of-work missing at height {height}")]
    MissingPow { height: u64 },

    #[error("invalid ZK-PoW STARK proof at height {height}: {reason}")]
    InvalidZkPow { height: u64, reason: String },

    #[error("invalid AI-PoW recursive STARK proof at height {height}: {reason}")]
    InvalidAiPow { height: u64, reason: String },

    #[error("AI-PoW verifier setup fault (non-deterministic local error): {0}")]
    AiPowSetupFault(String),
}
