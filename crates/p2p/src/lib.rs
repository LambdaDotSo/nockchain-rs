//! `nockr-p2p`: Dual-protocol `libp2p` QUIC v1 networking (`/nockchain-2-req-res`
//! live mainnet CBOR + EquiX AND `/nock/sync/3` Zstd fast-path), staged sync pipeline,
//! and anti-DoS peer reputation scoring.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod error;
pub mod identity;
pub mod mainnet_wire;
pub mod node;
pub mod protocol;
pub mod scoring;
pub mod staged_sync;

pub use error::P2pError;
pub use identity::{
    load_or_create_keypair, PeerBook, PersistedPeer, IDENTITY_KEY_FILENAME, MAX_PERSISTED_PEERS,
    PEER_BOOK_FILENAME,
};
pub use mainnet_wire::{
    BatchErrorClass, BatchRequestItem, BatchResultItem, BatchResultStatus, BundledBlockWithTxs,
    BundledTxEnvelope, DecodedHeardBlock, DecodedHeardElders, DecodedMainnetRequest, EnvelopeKind,
    MainnetCborCodec, NockchainRequest, NockchainResponse, ResponseEnvelope, HEARD_ELDERS_MAX_IDS,
    MAINNET_MAX_RANGE_LEN, MAINNET_REQ_RES_PROTOCOL,
};
pub use node::{
    spawn_p2p_node, MainnetSyncOptions, MainnetSyncReport, P2pConfig, P2pHandle, P2pStats,
};
pub use protocol::{
    SyncRequest, SyncResponse, WireBlock, ZstdSyncCodec, LEGACY_IDENTIFY_PROTOCOL,
    LEGACY_KAD_PROTOCOL, LEGACY_REQ_RES_PROTOCOL, NOCKR_SYNC_PROTOCOL, NOCKR_SYNC_PROTOCOL_STR,
};
pub use scoring::{PeerScorer, PeerScorerConfig, ScoreAction, BAN_SCORE_THRESHOLD};
pub use staged_sync::{BatchIngestMetrics, StagedSyncPipeline, SyncProgress, SyncStage};
