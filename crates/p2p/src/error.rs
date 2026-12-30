//! Error types for `nockr-p2p`.

use libp2p::PeerId;
use nockr_consensus::ConsensusError;
use nockr_mempool::MempoolError;
use nockr_storage::StorageError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum P2pError {
    #[error("libp2p transport error: {0}")]
    Transport(String),

    #[error("protocol/codec error: {0}")]
    Codec(String),

    #[error("payload exceeds maximum allowed size ({actual} > {max} bytes)")]
    PayloadTooLarge { actual: usize, max: usize },

    #[error("peer {0} is banned")]
    PeerBanned(PeerId),

    #[error("peer {0} exceeded rate/bandwidth limit")]
    RateLimited(PeerId),

    #[error("consensus validation failed: {0}")]
    Consensus(Box<ConsensusError>),

    #[error("canonical tip moved concurrently while batch was prevalidating")]
    TipMoved,

    #[error("storage error: {0}")]
    Storage(#[from] StorageError),

    #[error("mempool error: {0}")]
    Mempool(#[from] MempoolError),

    #[error("channel closed: {0}")]
    ChannelClosed(&'static str),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
