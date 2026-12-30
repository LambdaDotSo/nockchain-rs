//! `nockr-consensus`: Zero-trust native Rust consensus engine for Nockchain.
//!
//! Cryptographically verifies:
//! - Every AI-PoW Plonky3 recursive STARK certificate (`%legacy`, `%hardened`, `%consrule`)
//! - Every ZK-PoW FRI/DEEP-ALI STARK proof (`v0`, `v1`, `v2`, `v3`, `v5`)
//! - Exact `aserti3-2d` & dual-puzzle difficulty/work parity
//! - Parallel Cheetah Schnorr transaction validation, UTXO conservation, timelocks, and
//!   `014-aletheia` protocol-fund rules.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod ai_pow;
pub mod ai_pow_artifact;
pub mod asert;
pub mod error;
pub mod fast_l0_commit;
#[cfg(feature = "gpu")]
pub mod gpu_l0_commit;
pub mod mining;
pub mod validator;
pub mod zk_pow;

pub use ai_pow::{
    target_to_le_32_saturating, AiPowAccelMode, AiPowShapeKey, AiPowVerifier, VerifiedAiPow,
};
pub use asert::{
    active_asert_anchor, asert_poly_factor, block_work_at, compute_asert_target,
    compute_legacy_epoch_target, expected_legacy_epoch_counter, is_plausible_parentless_zk_target,
    median_time_past, push_recent_timestamp, AsertAnchorSpec,
};
pub use error::ConsensusError;
pub use mining::{
    BlockTemplate, CandidateBlockBuilder, CandidateTxInput, MinerPoke, MiningConfig,
};
pub use validator::{
    is_heavier_chain, validate_coinbase, BlockValidator, PrevalidatedHeader,
    StatelessValidatedBlock, ValidatedBlock, ValidationConfig,
};
pub use zk_pow::{verify_page_zk_pow, verify_zk_pow_jam, VerifiedZkPow};
