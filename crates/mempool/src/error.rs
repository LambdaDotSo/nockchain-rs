//! Error types for `nockr-mempool`.

use nockr_primitives::jam::JamError;
use nockr_primitives::noun::NounError;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{NoteName, TxError};
use nockr_storage::StorageError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MempoolError {
    #[error("noun decode error: {0}")]
    Noun(#[from] NounError),

    #[error("jam decode/encode error: {0}")]
    Jam(#[from] JamError),

    #[error("transaction validation error: {0}")]
    Tx(#[from] TxError),

    #[error("storage error: {0}")]
    Storage(#[from] StorageError),

    #[error("transaction {0} already in mempool")]
    AlreadyKnown(Digest),

    #[error("ignoring variant payload for already-known transaction {0}")]
    VariantPayload(Digest),

    #[error("transaction {0} exceeds maximum allowed single-tx bit size ({1} > {2})")]
    TxTooLarge(Digest, u64, u64),

    #[error("transaction {0} fee {1} below minimum {2}")]
    FeeTooLow(Digest, u64, u64),

    #[error("transaction {tx_id} conflicts with mempool tx {conflicting_tx} on note {}:{}", note.first, note.last)]
    InputConflict {
        tx_id: Digest,
        conflicting_tx: Box<Digest>,
        note: Box<NoteName>,
    },

    #[error("transaction {tx_id} references unknown/spent UTXO {}:{}", note.first, note.last)]
    MissingUtxo { tx_id: Digest, note: Box<NoteName> },

    #[error("mempool is full and incoming fee rate is below eviction floor")]
    PoolFull,

    #[error("transaction rejected by local mempool policy: {0}")]
    PolicyRejected(&'static str),

    #[error("canonical tip changed concurrently during mempool admission; retry")]
    TipChanged,
}
