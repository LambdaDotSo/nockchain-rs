//! REAL cryptographic AI-PoW Plonky3 recursive STARK verifier (`%legacy` / `%hardened` / `%consrule`).
//!
//! Never mocks or trusts AI-PoW blocks:
//! 1. Selects verification rules strictly from block height (`< 154_500 => Legacy`,
//!    `154_500..170_000 => Hardened`, `>= 170_000 => ConsensusBatch`).
//! 2. Decodes `[%ai-pow nonce cert]` with bounded limits (`CertificateNounLimits`).
//! 3. Validates Pearl admission envelope + MoE routing multiplicity (`>= 170_000`) +
//!    canonical unused FRI witnesses (`>= 154_500`).
//! 4. Re-derives the trusted 32-byte block commitment (`BLAKE3(jam(block_commitment))`)
//!    and saturating 32-byte LE target directly from the block header.
//! 5. Loads (or derives on demand & persists with BLAKE3 integrity in `<cache_dir>`) the
//!    proof-independent canonical `AiPowCompactBatchVerifierContext` for `(rules, trace_height, sx_bound)`.
//! 6. Runs the full Plonky3 recursive STARK verifier inside `catch_unwind` so a crafted/corrupt
//!    certificate yields a deterministic rejection. In every mode (`Auto`, `CpuFast`,
//!    `Gpu`, `Reference`), every Dense (`AIP1`) and MoE (`AIM1`) precheck runs identically via
//!    `ai_pow_artifact` + `precheck_ai_pow_statement_and_schedule`, the canonical 5-element L0
//!    preprocessed program commitment is computed bit-for-bit identically via Tier 2 GPU (`wgpu`),
//!    Tier 1 streaming CPU/SIMD (`fast_l0_commit`), or reference `ai_pow_zk`, and the compact L2
//!    proof is verified via
//!    `ai_pow_zk::recursion::verify_compact_batch_recursive_certificate_with_context`.

#[cfg(panic = "abort")]
compile_error!("nockr-consensus requires panic = unwind for catch_unwind safety");

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use ai_pow::matmul::TileState;
use ai_pow::params::{
    MatmulParams, AI_POW_MAX_TRACE_HEIGHT, PEARL_K_MAX, PEARL_STRIPE_MAX, PEARL_TRACE_BOUND,
    STRIPE_MAX,
};
use ai_pow::pearl_compat::{
    moe_expert_b_cols_global, pearl_jackpot_hash, verify_pearl_aux_inclusion_with_limits,
    verify_pearl_compatible_work_committed, verify_pearl_moe_compatible_work_with_limits,
    PearlIncompleteBlockHeader, PearlPublicProofParams,
};
use ai_pow::zk_bridge::{
    expected_layer0_rows_for_strip_schedule, pearl_dense_canonical_trace_height,
    zk_params_from_matmul,
};
use ai_pow_zk::canonical::{
    canonical_program_for_strip_schedule_with_rules, BlockPublic, StripIndexSchedule,
};
use ai_pow_zk::circuit::CircuitConfig;
use ai_pow_zk::composite_public::CompositePublicInputs;
use ai_pow_zk::proof_rules::{ProofRules, VerificationRules};
use ai_pow_zk::recursion::{
    canonical_l0_program_commitment_vals, compact_batch_verifier_key_digest_from_bytes,
    compact_batch_verifier_key_digest_to_bytes, derive_compact_verifier_context_for_shape,
    verify_compact_batch_recursive_certificate_with_context, AiPowCompactBatchRecursiveCertificate,
    AiPowCompactBatchVerifierContext, AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES,
};
use nockr_primitives::block::Page;
use nockr_primitives::constants::{ai_pow_rules_at, AiPowRules, LOGOS_DUAL_PUZZLE_HEIGHT};
use num_bigint::BigUint;
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::ai_pow_artifact::{
    ai_pow_compact_recursive_certificate_from_node,
    decode_ai_pow_pearl_merge_artifact_jam_with_rules, production_verifier_setup_buckets,
    reference_moe_trace_height, validate_ai_pow_block_artifact_admission, CertificateNounLimits,
    PearlMergeAiPowArtifactShape, AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST,
    AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST,
};
use crate::error::ConsensusError;
use crate::fast_l0_commit::{fast_l0_commitment_reusing, L0ScratchBuffers, DIGEST_ELEMS};

/// Protocol constant matching `AI_POW_VERIFY_MAX_PATTERN_LEN` in `ai-pow-jets`.
pub const AI_POW_VERIFY_MAX_PATTERN_LEN: usize = 4096;

/// Acceleration backend selection for computing the canonical Layer-0 preprocessed
/// program commitment during AI-PoW recursive STARK verification.
///
/// Every mode produces 100% bit-for-bit identical consensus accept/reject outcomes.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum AiPowAccelMode {
    /// Prefer Tier 2 portable `wgpu` GPU (when built with `--features nockchain-rs/gpu` and an
    /// adapter is available), transparently falling back to Tier 1 streaming CPU/SIMD (`CpuFast`).
    #[default]
    Auto,
    /// Tier 1 fast zero-unsafe CPU/SIMD streaming L0 commitment (`fast_l0_commit`).
    CpuFast,
    /// Tier 2 portable `wgpu` Metal/Vulkan/DX12 GPU L0 commitment (`gpu_l0_commit`).
    /// Fails deterministically if GPU support is not enabled or no adapter is present.
    Gpu,
    /// Upstream `ai_pow_zk` reference L0 program commitment evaluation path.
    Reference,
}

/// Canonical shape key uniquely identifying a Plonky3 recursive verifier setup bucket.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct AiPowShapeKey {
    pub rules: ProofRules,
    pub trace_height: usize,
    pub sx_bound: bool,
}

impl AiPowShapeKey {
    pub fn from_zk_params(
        zk_params: &ai_pow_zk::ZkParams,
        trace_height: usize,
        rules: ProofRules,
    ) -> Option<Self> {
        if zk_params.noise_rank == 0 {
            return None;
        }
        let num_stripes = (zk_params.k / zk_params.noise_rank) as usize;
        Some(Self {
            rules,
            trace_height,
            sx_bound: num_stripes <= STRIPE_MAX,
        })
    }

    fn cache_filename(&self) -> String {
        let rules_tag = match self.rules {
            ProofRules::Legacy => "legacy",
            ProofRules::Hardened => "hardened",
        };
        let sx_tag = if self.sx_bound { "sxb1" } else { "sxb0" };
        format!("vk_{rules_tag}_h{}_{sx_tag}.bin", self.trace_height)
    }
}

/// Number of canonical production AI-PoW verifier setup buckets:
/// `2` proof rule sets (`Legacy`, `Hardened`) × `7` trace heights (`2^13..=2^19`) × `2` layouts (`sx_bound`).
pub const CANONICAL_PRODUCTION_BUCKET_COUNT: usize = 28;

const TABLE_DIGEST_DOMAIN_V0: &[u8] = b"ai-pow-v0-verifier-setup-table-digest\0";
const TABLE_DIGEST_DOMAIN_V1: &[u8] = b"ai-pow-v1-verifier-setup-table-digest\0";

/// Process-wide table mapping each of the 28 canonical production `(ProofRules, trace_height, sx_bound)`
/// keys to its canonical representative `ZkParams` from `ai_pow_artifact::production_verifier_setup_buckets()`.
///
/// Setup derivation MUST ONLY ever use these canonical representative `ZkParams`, NEVER untrusted
/// `artifact.certificate.zk_params` (which could carry crafted zero-difficulty/small-trace parameters
/// or rectangular tile dimensions that cannot build a square `(0..tile) x (0..tile)` setup schedule).
pub fn canonical_production_buckets() -> &'static HashMap<AiPowShapeKey, ai_pow_zk::ZkParams> {
    static CANONICAL_BUCKETS: OnceLock<HashMap<AiPowShapeKey, ai_pow_zk::ZkParams>> =
        OnceLock::new();
    CANONICAL_BUCKETS.get_or_init(|| {
        let mut map = HashMap::with_capacity(CANONICAL_PRODUCTION_BUCKET_COUNT);
        for shape in production_verifier_setup_buckets() {
            let trace_height_res = if shape.dense {
                pearl_dense_canonical_trace_height(&shape.params, 0, 0).map_err(|e| e.to_string())
            } else {
                reference_moe_trace_height(&shape.params, shape.hw, shape.e, shape.top_k)
            };
            let Ok(trace_height) = trace_height_res else {
                continue;
            };
            let zk_params = zk_params_from_matmul(&shape.params);
            for rules in [ProofRules::Legacy, ProofRules::Hardened] {
                if let Some(key) = AiPowShapeKey::from_zk_params(&zk_params, trace_height, rules) {
                    map.entry(key).or_insert(zk_params);
                }
            }
        }
        map
    })
}

/// Returns `true` iff `shape_key` is one of the 28 canonical production verifier setup buckets.
#[inline]
pub fn is_canonical_production_bucket(shape_key: AiPowShapeKey) -> bool {
    canonical_production_buckets().contains_key(&shape_key)
}

/// Look up the canonical representative `ZkParams` for one of the 28 canonical production buckets.
/// Returns `None` (`NoSuchBucket`) for any non-canonical shape (e.g., `trace_height < 2^13`).
#[inline]
pub fn canonical_bucket_zk_params(shape_key: AiPowShapeKey) -> Option<ai_pow_zk::ZkParams> {
    canonical_production_buckets().get(&shape_key).copied()
}

/// Cross-check a complete 28-bucket `(shape_key, 40-byte verifier-key digest)` table against
/// BOTH pinned consensus table fingerprints:
/// - `AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST` (14 `Legacy` buckets)
/// - `AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST` (all 28 `Legacy` + `Hardened` buckets)
pub fn verify_canonical_setup_table_digests(
    setups: &[(
        AiPowShapeKey,
        [u8; AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES],
    )],
) -> Result<([u8; 32], [u8; 32]), ConsensusError> {
    if setups.len() != CANONICAL_PRODUCTION_BUCKET_COUNT {
        return Err(ConsensusError::AiPowSetupFault(format!(
            "verifier setup table has {} entries; expected all {CANONICAL_PRODUCTION_BUCKET_COUNT} canonical buckets",
            setups.len()
        )));
    }
    let mut seen: HashSet<AiPowShapeKey> = HashSet::with_capacity(setups.len());
    let mut canonical_fps: Vec<(
        AiPowShapeKey,
        [u8; AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES],
    )> = Vec::with_capacity(setups.len());

    for &(key, digest) in setups {
        if !is_canonical_production_bucket(key) {
            return Err(ConsensusError::AiPowSetupFault(format!(
                "non-canonical bucket shape key {key:?} in verifier setup table"
            )));
        }
        if !seen.insert(key) {
            return Err(ConsensusError::AiPowSetupFault(format!(
                "duplicate bucket shape key {key:?} in verifier setup table"
            )));
        }
        canonical_fps.push((key, digest));
    }

    // Require exact coverage of all 28 canonical (rules, 2^13..=2^19, sx_bound) keys.
    for rules in [ProofRules::Legacy, ProofRules::Hardened] {
        for log2 in 13u32..=19 {
            for sx_bound in [false, true] {
                let req = AiPowShapeKey {
                    rules,
                    trace_height: 1usize << log2,
                    sx_bound,
                };
                if !seen.contains(&req) {
                    return Err(ConsensusError::AiPowSetupFault(format!(
                        "missing canonical verifier setup bucket {req:?}"
                    )));
                }
            }
        }
    }

    // 1. V0 Legacy table digest (`ai-pow-jets/src/table_digest.rs:hash_legacy_fingerprints`).
    let mut legacy: Vec<_> = canonical_fps
        .iter()
        .filter(|(k, _)| k.rules == ProofRules::Legacy)
        .copied()
        .collect();
    legacy.sort_by_key(|(k, _)| *k);
    let mut h_v0 = blake3::Hasher::new();
    h_v0.update(TABLE_DIGEST_DOMAIN_V0);
    h_v0.update(&(legacy.len() as u64).to_le_bytes());
    for (k, d) in &legacy {
        h_v0.update(&(k.trace_height as u64).to_le_bytes());
        h_v0.update(&[u8::from(k.sx_bound)]);
        h_v0.update(d);
    }
    let v0_digest = *h_v0.finalize().as_bytes();
    if v0_digest != AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST {
        return Err(ConsensusError::AiPowSetupFault(format!(
            "historical AI-PoW v0 verifier setup table digest mismatch: {} != {}",
            hex32(&v0_digest),
            hex32(&AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST)
        )));
    }

    // 2. V1 Combined table digest (`ai-pow-jets/src/table_digest.rs:hash_table_fingerprints`).
    canonical_fps.sort_by_key(|(k, _)| *k);
    let mut h_v1 = blake3::Hasher::new();
    h_v1.update(TABLE_DIGEST_DOMAIN_V1);
    h_v1.update(&(canonical_fps.len() as u64).to_le_bytes());
    for (k, d) in &canonical_fps {
        h_v1.update(&[match k.rules {
            ProofRules::Legacy => 0,
            ProofRules::Hardened => 1,
        }]);
        h_v1.update(&(k.trace_height as u64).to_le_bytes());
        h_v1.update(&[u8::from(k.sx_bound)]);
        h_v1.update(d);
    }
    let v1_digest = *h_v1.finalize().as_bytes();
    if v1_digest != AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST {
        return Err(ConsensusError::AiPowSetupFault(format!(
            "versioned AI-PoW v1 verifier setup table digest mismatch: {} != {}",
            hex32(&v1_digest),
            hex32(&AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST)
        )));
    }

    Ok((v0_digest, v1_digest))
}

fn hex32(b: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in b {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

const CACHED_SETUP_FORMAT_VERSION: u32 = 2;
const CACHED_SETUP_CHECKSUM_DOMAIN: &[u8] = b"nockr-ai-pow-cached-setup-v2\0";

/// On-disk cached verifier setup (fully bound to format version, bucket shape,
/// pinned v0/v1 setup table digests, verifier key digest, and serialized context
/// via BLAKE3).
#[derive(Serialize, Deserialize)]
struct CachedSetupFile {
    format_version: u32,
    rules: ProofRules,
    trace_height: usize,
    sx_bound: bool,
    table_v0_digest: [u8; 32],
    table_v1_digest: [u8; 32],
    blake3_checksum: [u8; 32],
    digest_bytes: Vec<u8>,
    context_bytes: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn compute_cached_setup_checksum(
    format_version: u32,
    rules: ProofRules,
    trace_height: usize,
    sx_bound: bool,
    table_v0_digest: &[u8; 32],
    table_v1_digest: &[u8; 32],
    digest_bytes: &[u8],
    context_bytes: &[u8],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(CACHED_SETUP_CHECKSUM_DOMAIN);
    hasher.update(&format_version.to_le_bytes());
    hasher.update(&[match rules {
        ProofRules::Legacy => 0u8,
        ProofRules::Hardened => 1u8,
    }]);
    hasher.update(&(trace_height as u64).to_le_bytes());
    hasher.update(&[u8::from(sx_bound)]);
    hasher.update(table_v0_digest);
    hasher.update(table_v1_digest);
    hasher.update(&(digest_bytes.len() as u64).to_le_bytes());
    hasher.update(digest_bytes);
    hasher.update(&(context_bytes.len() as u64).to_le_bytes());
    hasher.update(context_bytes);
    *hasher.finalize().as_bytes()
}

/// Resident verifier setup for one `(rules, trace_height, sx_bound)` bucket.
pub struct AiPowVerifierBucket {
    pub shape_key: AiPowShapeKey,
    pub context: AiPowCompactBatchVerifierContext,
    pub digest_bytes: Vec<u8>,
}

/// Counting concurrency gate (zero unsafe, zero async overhead) capping the number
/// of simultaneous Plonky3 recursive STARK verifications to bound peak scratch RAM.
struct ConcurrencyGate {
    state: Mutex<usize>,
    cvar: Condvar,
}

impl ConcurrencyGate {
    fn new(permits: usize) -> Self {
        Self {
            state: Mutex::new(permits.max(1)),
            cvar: Condvar::new(),
        }
    }

    fn acquire(&self) -> ConcurrencyPermit<'_> {
        let mut avail = self.state.lock();
        while *avail == 0 {
            self.cvar.wait(&mut avail);
        }
        *avail -= 1;
        ConcurrencyPermit { gate: self }
    }
}

struct ConcurrencyPermit<'a> {
    gate: &'a ConcurrencyGate,
}

impl Drop for ConcurrencyPermit<'_> {
    fn drop(&mut self) {
        let mut avail = self.gate.state.lock();
        *avail += 1;
        self.gate.cvar.notify_one();
    }
}

/// Thread-safe, disk-cached, lazy-deriving AI-PoW Plonky3 verifier engine.
///
/// Unlike legacy `nockchain` (which requires pre-building all 28 buckets up-front and
/// keeping gigabytes in memory), `AiPowVerifier` derives each `(rules, trace_height, sx_bound)`
/// setup bucket once on first encounter (singleflight), verifies its canonical key digest,
/// caches it on disk with BLAKE3 integrity, and bounds concurrent Plonky3 verifications
/// via `verify_concurrency` so operators can tune RAM vs catch-up speed.
pub struct AiPowVerifier {
    cache_dir: Option<PathBuf>,
    accel_mode: AiPowAccelMode,
    buckets: Mutex<HashMap<AiPowShapeKey, Arc<AiPowVerifierBucket>>>,
    /// Singleflight mutex preventing concurrent Rayon workers from redundantly
    /// deriving the same cold Plonky3 verifier setup bucket.
    derive_lock: Mutex<()>,
    /// Configurable concurrency cap on active Plonky3 recursive STARK verifications.
    verify_gate: ConcurrencyGate,
}

impl AiPowVerifier {
    /// Create a verifier with an optional persistent on-disk setup cache directory,
    /// default low-RAM concurrency (`1`), and `AiPowAccelMode::Auto`.
    pub fn new(cache_dir: Option<PathBuf>) -> Result<Self, ConsensusError> {
        Self::with_options(cache_dir, 1, AiPowAccelMode::Auto)
    }

    /// Create a verifier with explicit `verify_concurrency` (`>= 1`) and `AiPowAccelMode::Auto`.
    pub fn with_concurrency(
        cache_dir: Option<PathBuf>,
        verify_concurrency: usize,
    ) -> Result<Self, ConsensusError> {
        Self::with_options(cache_dir, verify_concurrency, AiPowAccelMode::Auto)
    }

    /// Create a verifier with explicit `verify_concurrency` (`>= 1`) and `AiPowAccelMode`.
    pub fn with_options(
        cache_dir: Option<PathBuf>,
        verify_concurrency: usize,
        accel_mode: AiPowAccelMode,
    ) -> Result<Self, ConsensusError> {
        ai_pow_zk::runtime::prepare()
            .map_err(|e| ConsensusError::AiPowSetupFault(e.to_string()))?;
        if let Some(dir) = &cache_dir {
            fs::create_dir_all(dir)
                .map_err(|e| ConsensusError::AiPowSetupFault(format!("create cache dir: {e}")))?;
        }
        Ok(Self {
            cache_dir,
            accel_mode,
            buckets: Mutex::new(HashMap::new()),
            derive_lock: Mutex::new(()),
            verify_gate: ConcurrencyGate::new(verify_concurrency.max(1)),
        })
    }

    /// Configured acceleration mode.
    pub const fn accel_mode(&self) -> AiPowAccelMode {
        self.accel_mode
    }

    /// Name of the active L0 commitment backend that will execute on this host.
    pub fn active_backend_name(&self) -> &'static str {
        match self.accel_mode {
            AiPowAccelMode::Reference => "reference",
            AiPowAccelMode::CpuFast => "cpu-fast",
            AiPowAccelMode::Gpu => {
                #[cfg(feature = "gpu")]
                {
                    if crate::gpu_l0_commit::gpu_available() {
                        "gpu-wgpu"
                    } else {
                        "gpu-unavailable"
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    "gpu-disabled"
                }
            }
            AiPowAccelMode::Auto => {
                #[cfg(feature = "gpu")]
                {
                    if crate::gpu_l0_commit::gpu_available() {
                        "gpu-wgpu"
                    } else {
                        "cpu-fast"
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    "cpu-fast"
                }
            }
        }
    }

    /// Number of verifier setup buckets currently resident in memory.
    pub fn resident_bucket_count(&self) -> usize {
        self.buckets.lock().len()
    }

    /// Validate all resident verifier setup buckets (re-checking each context's internal
    /// setup binding and proof rules) and cross-check the complete 28-bucket table against
    /// `AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST` and `AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST`.
    pub fn verify_resident_setup_table_digests(&self) -> Result<([u8; 32], [u8; 32]), ConsensusError> {
        let arcs: Vec<Arc<AiPowVerifierBucket>> =
            self.buckets.lock().values().cloned().collect();
        let mut entries = Vec::with_capacity(arcs.len());
        for bucket in &arcs {
            if bucket.context.proof_rules() != bucket.shape_key.rules {
                return Err(ConsensusError::AiPowSetupFault(format!(
                    "resident bucket {:?} proof rules mismatch ({:?})",
                    bucket.shape_key,
                    bucket.context.proof_rules()
                )));
            }
            let bound = bucket.context.validate_setup_binding().map_err(|e| {
                ConsensusError::AiPowSetupFault(format!(
                    "resident bucket {:?} setup binding invalid: {e:?}",
                    bucket.shape_key
                ))
            })?;
            let bound_bytes = compact_batch_verifier_key_digest_to_bytes(&bound);
            if bucket.digest_bytes.as_slice() != bound_bytes.as_slice() {
                return Err(ConsensusError::AiPowSetupFault(format!(
                    "resident bucket {:?} cached digest disagrees with bound context digest",
                    bucket.shape_key
                )));
            }
            entries.push((bucket.shape_key, bound_bytes));
        }
        verify_canonical_setup_table_digests(&entries)
    }

    /// Obtain (from RAM cache, disk cache, or deterministic canonical derivation) the
    /// Plonky3 recursive verifier context for `shape_key`.
    ///
    /// NEVER accepts untrusted `artifact.certificate.zk_params`: only the 28 canonical
    /// production buckets from `ai_pow_artifact::production_verifier_setup_buckets()` are
    /// admitted, and any other `shape_key` is rejected deterministically as `InvalidAiPow`
    /// (`NoSuchBucket`). Both disk deserialization and derivation are wrapped in `catch_unwind`.
    fn get_or_derive_bucket(
        &self,
        height: u64,
        shape_key: AiPowShapeKey,
    ) -> Result<Arc<AiPowVerifierBucket>, ConsensusError> {
        // 0. Strict 28-bucket canonical whitelist (never derive from untrusted params!).
        let Some(canonical_zk_params) = canonical_bucket_zk_params(shape_key) else {
            return Err(ConsensusError::InvalidAiPow {
                height,
                reason: format!(
                    "NoSuchBucket: shape {shape_key:?} is not in the 28 canonical production buckets"
                ),
            });
        };

        // 1. Fast check: already resident in memory.
        if let Some(existing) = self.buckets.lock().get(&shape_key).cloned() {
            return Ok(existing);
        }

        // Singleflight: only one worker loads from disk or derives a cold setup bucket at a time,
        // avoiding N-way memory/CPU duplication when a batch contains multiple same-shape AI blocks!
        let _singleflight = self.derive_lock.lock();
        if let Some(existing) = self.buckets.lock().get(&shape_key).cloned() {
            return Ok(existing);
        }

        // 2. Try loading BLAKE3- & binding-verified setup from disk cache inside `catch_unwind`.
        if let Some(dir) = &self.cache_dir {
            let path = dir.join(shape_key.cache_filename());
            if path.exists() {
                match catch_unwind(AssertUnwindSafe(|| load_bucket_from_disk(&path, shape_key))) {
                    Ok(Ok(bucket)) => {
                        let arc = Arc::new(bucket);
                        let mut guard = self.buckets.lock();
                        return Ok(guard
                            .entry(shape_key)
                            .or_insert_with(|| Arc::clone(&arc))
                            .clone());
                    }
                    Ok(Err(err)) => {
                        warn!(
                            path = %path.display(),
                            shape = ?shape_key,
                            error = %err,
                            "cached AI-PoW setup rejected; deterministically re-deriving from canonical bucket"
                        );
                    }
                    Err(_) => {
                        warn!(
                            path = %path.display(),
                            shape = ?shape_key,
                            "cached AI-PoW setup load panicked; deterministically re-deriving from canonical bucket"
                        );
                    }
                }
            }
        }

        // 3. Deterministically derive the canonical Plonky3 verifier setup from the pinned
        //    canonical representative `(canonical_zk_params, trace_height, rules)` inside `catch_unwind`.
        info!(
            rules = ?shape_key.rules,
            trace_height = shape_key.trace_height,
            sx_bound = shape_key.sx_bound,
            "deriving canonical AI-PoW Plonky3 recursive verifier setup bucket"
        );
        let derived = catch_unwind(AssertUnwindSafe(|| {
            let context = derive_compact_verifier_context_for_shape(
                &canonical_zk_params,
                shape_key.trace_height,
                shape_key.rules,
            )
            .map_err(|e| format!("derive context failed: {e:?}"))?;
            if context.proof_rules() != shape_key.rules {
                return Err(format!(
                    "derived context proof rules {:?} != expected {:?}",
                    context.proof_rules(),
                    shape_key.rules
                ));
            }
            let bound_digest = context
                .validate_setup_binding()
                .map_err(|e| format!("derived context setup binding invalid: {e:?}"))?;
            let digest_bytes = compact_batch_verifier_key_digest_to_bytes(&bound_digest).to_vec();
            Ok::<(AiPowCompactBatchVerifierContext, Vec<u8>), String>((context, digest_bytes))
        }));

        let (context, digest_bytes) = match derived {
            Ok(Ok(v)) => v,
            Ok(Err(reason)) => return Err(ConsensusError::AiPowSetupFault(reason)),
            Err(_) => {
                return Err(ConsensusError::AiPowSetupFault(format!(
                    "canonical AI-PoW setup derivation panicked for {shape_key:?}"
                )));
            }
        };

        // Persist atomically to disk cache if configured.
        if let Some(dir) = &self.cache_dir {
            let path = dir.join(shape_key.cache_filename());
            if let Err(err) = save_bucket_to_disk(&path, shape_key, &context, &digest_bytes) {
                warn!(
                    path = %path.display(),
                    shape = ?shape_key,
                    error = %err,
                    "failed to persist canonical AI-PoW setup cache"
                );
            }
        }

        let arc = Arc::new(AiPowVerifierBucket {
            shape_key,
            context,
            digest_bytes,
        });
        let mut guard = self.buckets.lock();
        Ok(guard
            .entry(shape_key)
            .or_insert_with(|| Arc::clone(&arc))
            .clone())
    }

    /// Cryptographically verify a real `%ai-pow` recursive STARK block artifact!
    pub fn verify_ai_pow_jam(
        &self,
        height: u64,
        pow_jam_bytes: &[u8],
        block_commit_32: [u8; 32],
        target: &BigUint,
    ) -> Result<VerifiedAiPow, ConsensusError> {
        self.verify_ai_pow_jam_with_pool(height, pow_jam_bytes, block_commit_32, target, None)
    }

    pub(crate) fn verify_ai_pow_jam_with_pool(
        &self,
        height: u64,
        pow_jam_bytes: &[u8],
        block_commit_32: [u8; 32],
        target: &BigUint,
        l0_pool: Option<&Mutex<Vec<L0ScratchBuffers>>>,
    ) -> Result<VerifiedAiPow, ConsensusError> {
        if height < LOGOS_DUAL_PUZZLE_HEIGHT {
            return Err(ConsensusError::InvalidAiPow {
                height,
                reason: format!(
                    "%ai-pow is not active below height {LOGOS_DUAL_PUZZLE_HEIGHT}"
                ),
            });
        }

        let ver_rules = verification_rules_at(height);
        let proof_rules = ver_rules.proof_rules();
        let target_32 = target_to_le_32_saturating(target);
        let limits = CertificateNounLimits::default();

        // Phase 1: Decode + admission + trace_height cap + canonical FRI witnesses +
        // 28-bucket whitelist check + FULL cheap Dense/MoE statement/aux/target/schedule/params
        // precheck inside `catch_unwind` BEFORE touching `derive_lock` or disk!
        let pre = catch_unwind(AssertUnwindSafe(|| {
            let artifact = decode_ai_pow_pearl_merge_artifact_jam_with_rules(
                pow_jam_bytes,
                limits,
                proof_rules,
            )
            .map_err(|e| format!("artifact decode failed: {e}"))?;

            validate_ai_pow_block_artifact_admission(&artifact, ver_rules)
                .map_err(|e| format!("admission check failed: {e}"))?;

            if artifact.certificate.trace_height > AI_POW_MAX_TRACE_HEIGHT {
                return Err(format!(
                    "trace height {} exceeds consensus cap {AI_POW_MAX_TRACE_HEIGHT}",
                    artifact.certificate.trace_height
                ));
            }

            let shape_key = AiPowShapeKey::from_zk_params(
                &artifact.certificate.zk_params,
                artifact.certificate.trace_height,
                proof_rules,
            )
            .ok_or_else(|| "zero noise_rank in certificate zk_params".to_string())?;

            if !is_canonical_production_bucket(shape_key) {
                return Err(format!(
                    "NoSuchBucket: shape {shape_key:?} is not in the 28 canonical production buckets"
                ));
            }

            let compact_cert =
                ai_pow_compact_recursive_certificate_from_node(&artifact.certificate.certificate)
                    .map_err(|e| format!("compact cert decode failed: {e}"))?;
            if proof_rules == ProofRules::Hardened && !compact_cert.has_canonical_pow_witnesses() {
                return Err("noncanonical unused FRI witnesses".into());
            }

            // Cheap Dense/MoE statement, aux inclusion, target difficulty, strip schedule,
            // commitments, public inputs, and native jackpot precheck BEFORE bucket lookup!
            let (is_moe, strip_schedule, bp) = precheck_ai_pow_statement_and_schedule(
                &artifact,
                &block_commit_32,
                &target_32,
                AI_POW_VERIFY_MAX_PATTERN_LEN,
                proof_rules,
            )?;

            Ok(PrecheckedAiPow {
                artifact,
                compact_cert,
                shape_key,
                is_moe,
                strip_schedule,
                bp,
            })
        }));

        let pre = match pre {
            Ok(Ok(v)) => v,
            Ok(Err(reason)) => return Err(ConsensusError::InvalidAiPow { height, reason }),
            Err(_) => {
                return Err(ConsensusError::InvalidAiPow {
                    height,
                    reason: "AI-PoW artifact precheck panicked on crafted input".into(),
                })
            }
        };

        // Phase 2: Resolve canonical Plonky3 verifier setup bucket (proof-independent,
        // derived ONLY from the pinned canonical representative ZkParams for `pre.shape_key`!).
        let bucket = self.get_or_derive_bucket(height, pre.shape_key)?;

        // Phase 3: Full Plonky3 recursive STARK cryptographic verification inside `catch_unwind`,
        // gated by `verify_gate` (`--ai-verify-concurrency`) to keep transient scratch RAM bounded.
        let accel_mode = self.accel_mode;
        let shape_key = pre.shape_key;
        let verify_res: Result<Result<(bool, Option<L0ScratchBuffers>), AccelVerifyError>, _> = {
            let _verify_permit = self.verify_gate.acquire();
            let scratch_bufs = l0_pool
                .and_then(|pool| pool.lock().pop())
                .unwrap_or_default();
            catch_unwind(AssertUnwindSafe(move || {
                verify_prechecked_ai_pow_accelerated(
                    pre,
                    &bucket.context,
                    &bucket.digest_bytes,
                    proof_rules,
                    accel_mode,
                    scratch_bufs,
                )
            }))
        };

        match verify_res {
            Ok(Ok((is_moe, returned_bufs))) => {
                if let (Some(pool), Some(bufs)) = (l0_pool, returned_bufs) {
                    pool.lock().push(bufs);
                }
                Ok(VerifiedAiPow {
                    is_moe,
                    shape_key,
                    rules: ai_pow_rules_at(height),
                })
            }
            Ok(Err(AccelVerifyError::SetupFault(msg))) => {
                Err(ConsensusError::AiPowSetupFault(msg))
            }
            Ok(Err(AccelVerifyError::Invalid(e))) => Err(ConsensusError::InvalidAiPow {
                height,
                reason: format!("Plonky3 recursive STARK verification failed: {e}"),
            }),
            Err(_) => Err(ConsensusError::InvalidAiPow {
                height,
                reason: "Plonky3 recursive STARK verifier panicked".into(),
            }),
        }
    }

    /// Verify an AI-PoW block directly from a decoded `Page` + raw `pow_jam_bytes`.
    pub fn verify_page_ai_pow(
        &self,
        page: &Page,
        pow_jam_bytes: &[u8],
    ) -> Result<VerifiedAiPow, ConsensusError> {
        let commit_32 = page.ai_pow_commit_32()?;
        self.verify_ai_pow_jam(page.height, pow_jam_bytes, commit_32, &page.target.0)
    }

    /// Verify an AI-PoW block using a precomputed `block_commitment` and optional batch-scoped
    /// L0 scratch buffer pool.
    pub(crate) fn verify_page_ai_pow_with_commitment(
        &self,
        page: &Page,
        pow_jam_bytes: &[u8],
        block_commitment: nockr_primitives::tip5::Digest,
        l0_pool: Option<&Mutex<Vec<L0ScratchBuffers>>>,
    ) -> Result<VerifiedAiPow, ConsensusError> {
        let commit_32 = Page::ai_pow_commit_32_from_commitment(block_commitment)?;
        self.verify_ai_pow_jam_with_pool(
            page.height,
            pow_jam_bytes,
            commit_32,
            &page.target.0,
            l0_pool,
        )
    }
}

/// Summary returned after real Plonky3 AI-PoW verification succeeds.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct VerifiedAiPow {
    pub is_moe: bool,
    pub shape_key: AiPowShapeKey,
    pub rules: AiPowRules,
}

struct PrecheckedAiPow {
    artifact: PearlMergeAiPowArtifactShape,
    compact_cert: AiPowCompactBatchRecursiveCertificate,
    shape_key: AiPowShapeKey,
    is_moe: bool,
    strip_schedule: StripIndexSchedule,
    bp: BlockPublic,
}

enum AccelVerifyError {
    Invalid(String),
    SetupFault(String),
}

/// Cheap Dense (`AIP1`) and MoE (`AIM1`) statement, aux inclusion, target difficulty,
/// params, strip-schedule, commitments, public inputs, and native jackpot precheck.
///
/// Runs BEFORE `get_or_derive_bucket` so an untrusted peer with junk PoW or failed
/// target NEVER touches `derive_lock` or disk.
fn precheck_ai_pow_statement_and_schedule(
    artifact: &PearlMergeAiPowArtifactShape,
    candidate_nock_block_commitment: &[u8; 32],
    nockchain_target: &[u8; 32],
    max_pattern_len: usize,
    rules: ProofRules,
) -> Result<(bool, StripIndexSchedule, BlockPublic), String> {
    // (1) Common Pearl aux inclusion + candidate Nockchain block commitment binding.
    let statement = &artifact.statement;
    let header = PearlIncompleteBlockHeader::from_bytes(&statement.block_header)
        .map_err(|e| e.to_string())?;
    verify_pearl_aux_inclusion_with_limits(
        &header,
        &statement.expected_aux_commitment,
        &artifact.aux_inclusion,
        rules.into(),
    )
    .map_err(|e| e.to_string())?;
    if statement.aux.nock_block_commitment != *candidate_nock_block_commitment {
        return Err("Nockchain aux block commitment mismatch".into());
    }
    let aux_commitment = statement.aux.commitment().map_err(|e| e.to_string())?;
    if aux_commitment != statement.expected_aux_commitment {
        return Err("Nockchain aux commitment mismatch".into());
    }

    let cert = &artifact.certificate;

    if let Some(moe_art) = &artifact.moe {
        // ==================== MoE (AIM1) PRECHECK PATH ====================
        let public_params =
            PearlPublicProofParams::from_public_data_allowing_moe(header, &statement.public_data)
                .map_err(|e| e.to_string())?;
        let work = verify_pearl_moe_compatible_work_with_limits(
            &public_params,
            &moe_art.moe,
            &moe_art.routing_data,
            nockchain_target,
            max_pattern_len,
            rules.into(),
        )
        .map_err(|e| e.to_string())?;

        // Bind authenticated statement jackpot hash to proven PI.
        if digest_words_to_bytes(&cert.public_inputs.hash_jackpot) != public_params.hash_jackpot {
            return Err("jackpot hash mismatch".into());
        }

        // Reconstruct MatmulParams from authenticated statement dims and require exact agreement.
        let total_b_cols = public_params.total_b_cols().map_err(|e| e.to_string())?;
        if cert.zk_params.m != public_params.m
            || cert.zk_params.n != total_b_cols
            || cert.zk_params.k != public_params.mining_config.common_dim
            || cert.zk_params.noise_rank != u32::from(public_params.mining_config.rank)
        {
            return Err(
                "compact certificate zk_params disagree with authenticated MoE statement dims"
                    .into(),
            );
        }
        if cert.zk_params.difficulty_bits != 0 {
            return Err("difficulty_bits must be 0; Nockchain target is verifier-supplied".into());
        }
        let h = public_params.h().map_err(|e| e.to_string())?;
        if cert.zk_params.tile != h {
            return Err("MoE certificate zk_params.tile mismatch".into());
        }
        if cert.found_idx != 0 {
            return Err("MoE certificate found_idx must be 0".into());
        }
        let params = MatmulParams {
            m: public_params.m,
            k: public_params.mining_config.common_dim,
            n: total_b_cols,
            noise_rank: u32::from(public_params.mining_config.rank),
            tile: cert.zk_params.tile,
            spot_checks: 1,
            difficulty_bits: 0,
        };
        validate_pearl_merge_recursive_params(&params)?;

        if cert.commitments.h_a_chunk != work.commitments.h_a {
            return Err("MoE commitments.h-a-chunk mismatch".into());
        }
        if cert.commitments.h_b_chunk != work.commitments.h_b {
            return Err("MoE commitments.h-b-chunk mismatch".into());
        }

        let cfg = public_params
            .mining_config
            .moe()
            .ok_or_else(|| "missing MoE mining config".to_string())?;
        let b_cols_global = moe_expert_b_cols_global(
            &public_params.mining_config,
            cfg.e,
            public_params.n,
            moe_art.moe.expert_idx,
            public_params.t_cols,
            max_pattern_len,
        )
        .map_err(|e| e.to_string())?;
        let strip_schedule = StripIndexSchedule::from_indices(
            &cert.zk_params,
            moe_art.moe.outer_indices.clone(),
            b_cols_global,
        )?;
        let expected_trace_height =
            expected_layer0_rows_for_strip_schedule(&params, &strip_schedule)
                .map_err(|e| e.to_string())?
                .required_trace_len();
        if expected_trace_height as u64 > PEARL_TRACE_BOUND {
            return Err("MoE expected trace height exceeds PEARL_TRACE_BOUND".into());
        }
        if cert.trace_height != expected_trace_height {
            return Err("MoE certificate trace_height mismatch".into());
        }

        // Native jackpot check (Hardened rules).
        verify_native_jackpot(&cert.public_inputs, &work.commitments.s_a, rules)?;

        // Bind public input slots (mirrors verify_pearl_moe_compact_recursive_certificate_with_rules).
        if cert.public_inputs.commitment_hash != digest_words(&work.commitments.s_a) {
            return Err("MoE public-inputs.commitment-hash mismatch".into());
        }
        if cert.public_inputs.hash_a != digest_words(&work.commitments.h_a) {
            return Err("MoE public-inputs.hash-a mismatch".into());
        }
        if cert.public_inputs.hash_b != digest_words(&work.commitments.h_b) {
            return Err("MoE public-inputs.hash-b mismatch".into());
        }
        if cert.public_inputs.job_key != digest_words(&work.commitments.kappa) {
            return Err("MoE public-inputs.job-key mismatch".into());
        }

        let bp = BlockPublic {
            tile_i: 0,
            tile_j: 0,
            kappa: work.commitments.kappa,
            s_a: work.commitments.s_a,
            s_b: work.commitments.s_b,
        };
        Ok((true, strip_schedule, bp))
    } else {
        // =================== Dense (AIP1) PRECHECK PATH ===================
        let public_params = PearlPublicProofParams::from_public_data(header, &statement.public_data)
            .map_err(|e| e.to_string())?;
        let work = verify_pearl_compatible_work_committed(
            &public_params,
            nockchain_target,
            max_pattern_len,
        )
        .map_err(|e| e.to_string())?;

        // Exact metadata checks matching `precheck_pearl_merge_certificate_metadata(..., false)`.
        if cert.zk_params.m != public_params.m {
            return Err("dense params.m mismatch".into());
        }
        if cert.zk_params.k != public_params.mining_config.common_dim {
            return Err("dense params.k mismatch".into());
        }
        if cert.zk_params.n != public_params.n {
            return Err("dense params.n mismatch".into());
        }
        if cert.zk_params.noise_rank != u32::from(public_params.mining_config.rank) {
            return Err("dense params.noise-rank mismatch".into());
        }
        if cert.zk_params.difficulty_bits != 0 {
            return Err("dense params.difficulty-bits must be 0".into());
        }
        let h = public_params.h().map_err(|e| e.to_string())?;
        if cert.zk_params.tile != h {
            return Err("dense unsupported tile shape".into());
        }
        let params = MatmulParams {
            m: public_params.m,
            k: public_params.mining_config.common_dim,
            n: public_params.n,
            noise_rank: u32::from(public_params.mining_config.rank),
            tile: h,
            spot_checks: 1,
            difficulty_bits: 0,
        };
        validate_pearl_merge_recursive_params(&params)?;
        if cert.zk_params != zk_params_from_matmul(&params) {
            return Err("dense zk_params mismatch".into());
        }

        let strip_schedule = StripIndexSchedule::from_indices(
            &cert.zk_params,
            work.ticket.a_rows.clone(),
            work.ticket.b_cols.clone(),
        )?;
        let expected_found_idx = pearl_merge_legacy_found_idx(&public_params, &params).unwrap_or(0);
        if cert.found_idx != expected_found_idx {
            return Err("dense found-idx mismatch".into());
        }
        let expected_trace_height =
            expected_layer0_rows_for_strip_schedule(&params, &strip_schedule)
                .map_err(|e| e.to_string())?
                .required_trace_len();
        if expected_trace_height as u64 > PEARL_TRACE_BOUND {
            return Err("dense trace height exceeds PEARL_TRACE_BOUND".into());
        }
        if cert.trace_height != expected_trace_height {
            return Err("dense trace-height mismatch".into());
        }
        if cert.commitments.h_a_chunk != work.commitments.h_a {
            return Err("dense commitments.h-a-chunk mismatch".into());
        }
        if cert.commitments.h_b_chunk != work.commitments.h_b {
            return Err("dense commitments.h-b-chunk mismatch".into());
        }

        // Bind authenticated public inputs (raw `jackpot` tile PI is proof-bound
        // on the matrix-free compact path; `hash_jackpot` ties difficulty to the proof).
        if cert.public_inputs.hash_a != digest_words(&work.commitments.h_a) {
            return Err("dense public-inputs.hash-a mismatch".into());
        }
        if cert.public_inputs.hash_b != digest_words(&work.commitments.h_b) {
            return Err("dense public-inputs.hash-b mismatch".into());
        }
        if cert.public_inputs.job_key != digest_words(&work.commitments.kappa) {
            return Err("dense public-inputs.job-key mismatch".into());
        }
        if cert.public_inputs.commitment_hash != digest_words(&work.commitments.s_a) {
            return Err("dense public-inputs.commitment-hash mismatch".into());
        }
        if cert.public_inputs.hash_jackpot != digest_words(&work.ticket.jackpot_hash) {
            return Err("dense public-inputs.hash-jackpot mismatch".into());
        }

        // Native jackpot check (Hardened rules).
        verify_native_jackpot(&cert.public_inputs, &work.commitments.s_a, rules)?;

        if cert.zk_params.tile == 0 {
            return Err("dense zero tile".into());
        }
        let col_tiles = cert.zk_params.n / cert.zk_params.tile;
        if col_tiles == 0 {
            return Err("dense zero col_tiles".into());
        }
        let bp = BlockPublic {
            tile_i: cert.found_idx / col_tiles,
            tile_j: cert.found_idx % col_tiles,
            kappa: work.commitments.kappa,
            s_a: work.commitments.s_a,
            s_b: work.commitments.s_b,
        };
        Ok((false, strip_schedule, bp))
    }
}

/// Complete accelerated Plonky3 verification on a prechecked artifact: checks verifier setup
/// digests, computes canonical L0 commitment (with isolated GPU fault handling), and runs the
/// compact L2 recursive STARK verifier.
fn verify_prechecked_ai_pow_accelerated(
    pre: PrecheckedAiPow,
    compact_context: &AiPowCompactBatchVerifierContext,
    expected_verifier_key_digest_bytes: &[u8],
    rules: ProofRules,
    accel_mode: AiPowAccelMode,
    scratch_bufs: L0ScratchBuffers,
) -> Result<(bool, Option<L0ScratchBuffers>), AccelVerifyError> {
    let expected_digest =
        compact_batch_verifier_key_digest_from_bytes(expected_verifier_key_digest_bytes)
            .map_err(|e| AccelVerifyError::SetupFault(format!("verifier-key digest encoding: {e}")))?;
    if compact_context.proof_rules() != rules {
        return Err(AccelVerifyError::SetupFault(
            "verifier setup proof rules mismatch".into(),
        ));
    }
    if compact_context.verifier_key_digest() != &expected_digest {
        return Err(AccelVerifyError::SetupFault(
            "compact verifier-key digest mismatch (verifier-context)".into(),
        ));
    }
    if pre.compact_cert.verifier_key_digest() != &expected_digest {
        return Err(AccelVerifyError::Invalid(
            "compact verifier-key digest mismatch (certificate)".into(),
        ));
    }

    let cert = &pre.artifact.certificate;
    let (l0_commitment, returned_bufs) = compute_l0_commitment_accelerated(
        accel_mode,
        &cert.zk_params,
        &pre.strip_schedule,
        &pre.bp,
        cert.trace_height,
        rules,
        scratch_bufs,
    )?;

    verify_compact_batch_recursive_certificate_with_context(
        compact_context,
        pre.compact_cert,
        &cert.public_inputs,
        &l0_commitment,
    )
    .map_err(|e| AccelVerifyError::Invalid(e.to_string()))?;

    Ok((pre.is_moe, returned_bufs))
}

fn compute_l0_commitment_accelerated(
    accel_mode: AiPowAccelMode,
    zk_params: &ai_pow_zk::ZkParams,
    strip_schedule: &StripIndexSchedule,
    bp: &BlockPublic,
    trace_height: usize,
    rules: ProofRules,
    scratch_bufs: L0ScratchBuffers,
) -> Result<([ai_pow_zk::Val; DIGEST_ELEMS], Option<L0ScratchBuffers>), AccelVerifyError> {
    match accel_mode {
        AiPowAccelMode::CpuFast => {
            let (digest, bufs) = fast_l0_commitment_reusing(
                zk_params,
                strip_schedule,
                bp,
                trace_height,
                rules,
                scratch_bufs,
            )
            .map_err(AccelVerifyError::Invalid)?;
            Ok((digest, Some(bufs)))
        }
        AiPowAccelMode::Gpu => {
            #[cfg(feature = "gpu")]
            {
                let _ = scratch_bufs;
                let gpu_res = catch_unwind(AssertUnwindSafe(|| {
                    crate::gpu_l0_commit::gpu_l0_commitment(
                        zk_params,
                        strip_schedule,
                        bp,
                        trace_height,
                        rules,
                    )
                }));
                match gpu_res {
                    Ok(Ok(comm)) => Ok((comm, None)),
                    Ok(Err(err)) => Err(AccelVerifyError::SetupFault(format!(
                        "GPU L0 commitment failed: {err}"
                    ))),
                    Err(_) => Err(AccelVerifyError::SetupFault(
                        "GPU L0 commitment panicked".into(),
                    )),
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (zk_params, strip_schedule, bp, trace_height, rules, scratch_bufs);
                Err(AccelVerifyError::SetupFault(
                    "AiPowAccelMode::Gpu requested, but nockr-consensus was compiled without feature `gpu`".into(),
                ))
            }
        }
        AiPowAccelMode::Auto => {
            #[cfg(feature = "gpu")]
            {
                let gpu_res = catch_unwind(AssertUnwindSafe(|| {
                    crate::gpu_l0_commit::gpu_l0_commitment(
                        zk_params,
                        strip_schedule,
                        bp,
                        trace_height,
                        rules,
                    )
                }));
                match gpu_res {
                    Ok(Ok(comm)) => Ok((comm, None)),
                    Ok(Err(err)) => {
                        warn!(
                            error = %err,
                            "GPU L0 commitment failed; falling back to Tier 1 CpuFast"
                        );
                        let (digest, bufs) = fast_l0_commitment_reusing(
                            zk_params,
                            strip_schedule,
                            bp,
                            trace_height,
                            rules,
                            scratch_bufs,
                        )
                        .map_err(AccelVerifyError::Invalid)?;
                        Ok((digest, Some(bufs)))
                    }
                    Err(_) => {
                        warn!("GPU L0 commitment panicked; falling back to Tier 1 CpuFast");
                        let (digest, bufs) = fast_l0_commitment_reusing(
                            zk_params,
                            strip_schedule,
                            bp,
                            trace_height,
                            rules,
                            scratch_bufs,
                        )
                        .map_err(AccelVerifyError::Invalid)?;
                        Ok((digest, Some(bufs)))
                    }
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                let (digest, bufs) = fast_l0_commitment_reusing(
                    zk_params,
                    strip_schedule,
                    bp,
                    trace_height,
                    rules,
                    scratch_bufs,
                )
                .map_err(AccelVerifyError::Invalid)?;
                Ok((digest, Some(bufs)))
            }
        }
        AiPowAccelMode::Reference => {
            let _ = scratch_bufs;
            let program = canonical_program_for_strip_schedule_with_rules(
                zk_params,
                strip_schedule,
                bp,
                trace_height,
                rules,
            )
            .map_err(|e| AccelVerifyError::Invalid(format!("canonical L0 program: {e:?}")))?;
            let profile = CircuitConfig::for_layer0_trace(trace_height);
            let vals = canonical_l0_program_commitment_vals(zk_params, &profile, &program);
            let digest: [ai_pow_zk::Val; DIGEST_ELEMS] = vals
                .try_into()
                .map_err(|_| AccelVerifyError::Invalid("unexpected L0 commitment length".into()))?;
            Ok((digest, None))
        }
    }
}

fn validate_pearl_merge_recursive_params(params: &MatmulParams) -> Result<(), String> {
    if params.m == 0 || params.n == 0 {
        return Err("unsupported recursive params: zero m or n".into());
    }
    if params.k == 0 || params.k > PEARL_K_MAX {
        return Err("unsupported recursive params: k out of bounds".into());
    }
    if params.noise_rank < 2
        || params.noise_rank > params.k
        || !params.noise_rank.is_power_of_two()
        || !params.k.is_multiple_of(params.noise_rank)
    {
        return Err("unsupported recursive params: invalid noise_rank".into());
    }
    if (params.k / params.noise_rank) as usize > PEARL_STRIPE_MAX {
        return Err("unsupported recursive params: stripe count exceeds PEARL_STRIPE_MAX".into());
    }
    Ok(())
}

fn pearl_merge_legacy_found_idx(
    public_params: &PearlPublicProofParams,
    params: &MatmulParams,
) -> Option<u32> {
    let h = public_params.h().ok()?;
    let w = public_params.w().ok()?;
    if h != params.tile || w != params.tile {
        return None;
    }
    if !public_params.t_rows.is_multiple_of(params.tile)
        || !public_params.t_cols.is_multiple_of(params.tile)
    {
        return None;
    }
    let col_tiles = public_params.n / params.tile;
    if col_tiles == 0 {
        return None;
    }
    (public_params.t_rows / params.tile)
        .checked_mul(col_tiles)
        .and_then(|base| base.checked_add(public_params.t_cols / params.tile))
}

fn verify_native_jackpot(
    inputs: &CompositePublicInputs,
    s_a: &[u8; 32],
    rules: ProofRules,
) -> Result<(), String> {
    if rules == ProofRules::Hardened {
        let tile = TileState(core::array::from_fn(|i| inputs.jackpot[i] as i32));
        if pearl_jackpot_hash(&tile, s_a) != digest_words_to_bytes(&inputs.hash_jackpot) {
            return Err("native jackpot hash mismatch".into());
        }
    }
    Ok(())
}

fn digest_words_to_bytes(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, word) in words.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn digest_words(bytes: &[u8; 32]) -> [u32; 8] {
    core::array::from_fn(|i| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    })
}

fn verification_rules_at(height: u64) -> VerificationRules {
    match ai_pow_rules_at(height) {
        AiPowRules::Legacy => VerificationRules::Legacy,
        AiPowRules::Hardened => VerificationRules::Hardened,
        AiPowRules::ConsensusBatch => VerificationRules::ConsensusBatch,
    }
}

/// Convert a target `BigUint` to 32-byte little-endian, saturating at `2^256 - 1`
/// (exact parity with `ai-pow-jets/src/lib.rs:target_atom_to_32_saturating`).
pub fn target_to_le_32_saturating(target: &BigUint) -> [u8; 32] {
    let bytes = target.to_bytes_le();
    if bytes.len() > 32 {
        return [0xffu8; 32];
    }
    let mut out = [0u8; 32];
    out[..bytes.len()].copy_from_slice(&bytes);
    out
}

fn save_bucket_to_disk(
    path: &Path,
    shape_key: AiPowShapeKey,
    context: &AiPowCompactBatchVerifierContext,
    digest_bytes: &[u8],
) -> Result<(), String> {
    let context_bytes = bincode::serde::encode_to_vec(context, bincode::config::standard())
        .map_err(|e| e.to_string())?;
    let table_v0_digest = AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST;
    let table_v1_digest = AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST;
    let blake3_checksum = compute_cached_setup_checksum(
        CACHED_SETUP_FORMAT_VERSION,
        shape_key.rules,
        shape_key.trace_height,
        shape_key.sx_bound,
        &table_v0_digest,
        &table_v1_digest,
        digest_bytes,
        &context_bytes,
    );
    let file_obj = CachedSetupFile {
        format_version: CACHED_SETUP_FORMAT_VERSION,
        rules: shape_key.rules,
        trace_height: shape_key.trace_height,
        sx_bound: shape_key.sx_bound,
        table_v0_digest,
        table_v1_digest,
        blake3_checksum,
        digest_bytes: digest_bytes.to_vec(),
        context_bytes,
    };
    let encoded = bincode::serde::encode_to_vec(&file_obj, bincode::config::standard())
        .map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("bin.{}.tmp", std::process::id()));
    let write_res: Result<(), String> = (|| {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        file.write_all(&encoded).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    Ok(())
}

fn load_bucket_from_disk(
    path: &Path,
    shape_key: AiPowShapeKey,
) -> Result<AiPowVerifierBucket, String> {
    if !is_canonical_production_bucket(shape_key) {
        return Err(format!(
            "refusing to load non-canonical AI-PoW setup bucket {shape_key:?}"
        ));
    }
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    let (file_obj, consumed): (CachedSetupFile, usize) =
        bincode::serde::decode_from_slice(&raw, bincode::config::standard())
            .map_err(|e| e.to_string())?;
    if consumed != raw.len() {
        return Err(format!(
            "trailing bytes in cached AI-PoW setup file ({consumed} != {})",
            raw.len()
        ));
    }
    if file_obj.format_version != CACHED_SETUP_FORMAT_VERSION {
        return Err(format!(
            "cached AI-PoW setup format_version {} != expected {CACHED_SETUP_FORMAT_VERSION}",
            file_obj.format_version
        ));
    }
    if file_obj.rules != shape_key.rules
        || file_obj.trace_height != shape_key.trace_height
        || file_obj.sx_bound != shape_key.sx_bound
    {
        return Err(format!(
            "cached AI-PoW setup shape mismatch: file=({:?}, {}, {}) != expected=({:?}, {}, {})",
            file_obj.rules,
            file_obj.trace_height,
            file_obj.sx_bound,
            shape_key.rules,
            shape_key.trace_height,
            shape_key.sx_bound,
        ));
    }
    if file_obj.table_v0_digest != AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST
        || file_obj.table_v1_digest != AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST
    {
        return Err("cached AI-PoW setup table digest mismatch (stale setup cache)".into());
    }
    let actual_checksum = compute_cached_setup_checksum(
        file_obj.format_version,
        file_obj.rules,
        file_obj.trace_height,
        file_obj.sx_bound,
        &file_obj.table_v0_digest,
        &file_obj.table_v1_digest,
        &file_obj.digest_bytes,
        &file_obj.context_bytes,
    );
    if actual_checksum != file_obj.blake3_checksum {
        return Err("BLAKE3 checksum mismatch on cached AI-PoW setup".into());
    }
    let (context, ctx_consumed): (AiPowCompactBatchVerifierContext, usize) =
        bincode::serde::decode_from_slice(&file_obj.context_bytes, bincode::config::standard())
            .map_err(|e| e.to_string())?;
    if ctx_consumed != file_obj.context_bytes.len() {
        return Err(format!(
            "trailing bytes in cached AI-PoW setup context ({ctx_consumed} != {})",
            file_obj.context_bytes.len()
        ));
    }
    if context.proof_rules() != shape_key.rules {
        return Err(format!(
            "cached AI-PoW setup proof rules {:?} != expected {:?}",
            context.proof_rules(),
            shape_key.rules
        ));
    }
    // Re-verify full internal setup binding (metadata + FRI shape + common preprocessed data).
    let bound_digest = context
        .validate_setup_binding()
        .map_err(|e| format!("cached AI-PoW setup binding invalid: {e:?}"))?;
    let recomputed_digest = compact_batch_verifier_key_digest_to_bytes(&bound_digest).to_vec();
    if recomputed_digest != file_obj.digest_bytes {
        return Err("verifier key digest mismatch on cached AI-PoW setup".into());
    }
    Ok(AiPowVerifierBucket {
        shape_key,
        context,
        digest_bytes: file_obj.digest_bytes,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn write_cached_file(path: &Path, obj: &CachedSetupFile) {
        let encoded =
            bincode::serde::encode_to_vec(obj, bincode::config::standard()).expect("encode");
        fs::write(path, encoded).expect("write");
    }

    fn make_synthetic_cached_setup(shape_key: AiPowShapeKey) -> CachedSetupFile {
        let digest_bytes = vec![0x11u8; AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES];
        let context_bytes = vec![0x22u8; 32];
        let blake3_checksum = compute_cached_setup_checksum(
            CACHED_SETUP_FORMAT_VERSION,
            shape_key.rules,
            shape_key.trace_height,
            shape_key.sx_bound,
            &AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST,
            &AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST,
            &digest_bytes,
            &context_bytes,
        );
        CachedSetupFile {
            format_version: CACHED_SETUP_FORMAT_VERSION,
            rules: shape_key.rules,
            trace_height: shape_key.trace_height,
            sx_bound: shape_key.sx_bound,
            table_v0_digest: AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST,
            table_v1_digest: AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST,
            blake3_checksum,
            digest_bytes,
            context_bytes,
        }
    }

    #[test]
    fn cached_setup_v2_rejects_version_shape_table_digest_and_checksum_mismatches() {
        let shape = AiPowShapeKey {
            rules: ProofRules::Hardened,
            trace_height: 8192,
            sx_bound: true,
        };
        assert!(is_canonical_production_bucket(shape));

        let dir = std::env::temp_dir().join(format!(
            "nockr_ai_pow_cache_v2_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join(shape.cache_filename());

        // 1. Wrong format_version rejected.
        let mut wrong_ver = make_synthetic_cached_setup(shape);
        wrong_ver.format_version = 1;
        wrong_ver.blake3_checksum = compute_cached_setup_checksum(
            wrong_ver.format_version,
            wrong_ver.rules,
            wrong_ver.trace_height,
            wrong_ver.sx_bound,
            &wrong_ver.table_v0_digest,
            &wrong_ver.table_v1_digest,
            &wrong_ver.digest_bytes,
            &wrong_ver.context_bytes,
        );
        write_cached_file(&path, &wrong_ver);
        let err = load_bucket_from_disk(&path, shape)
            .err()
            .expect("wrong format_version must fail");
        assert!(err.contains("format_version"), "unexpected err: {err}");

        // 2. Swapped/renamed bucket file (`trace_height`, `sx_bound`, or `rules` mismatch) rejected!
        for swapped_shape in [
            AiPowShapeKey {
                rules: ProofRules::Hardened,
                trace_height: 16384,
                sx_bound: true,
            },
            AiPowShapeKey {
                rules: ProofRules::Hardened,
                trace_height: 8192,
                sx_bound: false,
            },
            AiPowShapeKey {
                rules: ProofRules::Legacy,
                trace_height: 8192,
                sx_bound: true,
            },
        ] {
            let swapped = make_synthetic_cached_setup(swapped_shape);
            write_cached_file(&path, &swapped);
            let err = load_bucket_from_disk(&path, shape)
                .err()
                .expect("swapped bucket must fail");
            assert!(err.contains("shape mismatch"), "unexpected err: {err}");
        }

        // 3. Stale table_v0_digest or table_v1_digest rejected!
        let mut stale_v0 = make_synthetic_cached_setup(shape);
        stale_v0.table_v0_digest[0] ^= 0xff;
        write_cached_file(&path, &stale_v0);
        let err = load_bucket_from_disk(&path, shape)
            .err()
            .expect("stale v0 table digest must fail");
        assert!(err.contains("table digest mismatch"), "unexpected err: {err}");

        let mut stale_v1 = make_synthetic_cached_setup(shape);
        stale_v1.table_v1_digest[31] ^= 0xff;
        write_cached_file(&path, &stale_v1);
        let err = load_bucket_from_disk(&path, shape)
            .err()
            .expect("stale v1 table digest must fail");
        assert!(err.contains("table digest mismatch"), "unexpected err: {err}");

        // 4. Tampered digest_bytes (even with intact metadata and context_bytes) rejected by BLAKE3!
        let mut tampered_digest = make_synthetic_cached_setup(shape);
        tampered_digest.digest_bytes[0] ^= 1;
        write_cached_file(&path, &tampered_digest);
        let err = load_bucket_from_disk(&path, shape)
            .err()
            .expect("tampered digest_bytes must fail BLAKE3 checksum");
        assert!(err.contains("BLAKE3 checksum"), "unexpected err: {err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
