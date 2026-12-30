//! `nockr-mempool`: Fee-rate-ordered, pre-validated, DoS-hardened transaction mempool.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod cooldown;
pub mod error;
pub mod pool;

pub use cooldown::TxCooldownCache;
pub use error::MempoolError;
pub use pool::{
    CandidateSelection, Mempool, MempoolConfig, MempoolEntry, MempoolStats,
};
