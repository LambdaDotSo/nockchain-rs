//! Native, zero-unsafe AI-PoW `%ai-pow` artifact codec, admission validator, and canonical
//! 28-bucket verifier-setup enumerator.
//!
//! Replaces `ai-pow-miner` and `ai-pow-jets` in `nockr-consensus` with 100% bit-for-bit
//! consensus parity over `nockr-primitives::NounArena` and pure `ai-pow` / `ai-pow-zk`:
//! - Strict preflight + iterative `NounArena` cue + canonical `jam` round-trip check.
//! - Full Dense (`AIP1`) and MoE (`AIM1`) Pearl-merge nonce wire codec with bounded allocation.
//! - Full iterative `AiProofNode` decoder and resource limiter (`CertificateNounLimits`).
//! - Exact `Legacy`, `Hardened`, and `ConsensusBatch` admission validation.
//! - Exact 28-bucket canonical verifier setup enumerator and pinned `v0` / `v1` BLAKE3 table
//!   digests.

use std::collections::BTreeMap;

use ai_pow::params::{MatmulParams, AI_POW_MAX_TRACE_HEIGHT, STRIPE_MAX};
use ai_pow::pearl_compat::{
    verify_pearl_moe_routing_multiplicity, PearlAdmissionLimits, PearlAuxInclusionProof,
    PearlCompatError, PearlIncompleteBlockHeader, PearlMergePublicStatement, PearlMiningConfig,
    PearlMoeParams, PearlNockchainAux, PearlPeriodicPattern, PearlPublicProofParams,
    PEARL_AUX_INCLUSION_MAX_COINBASE_TX_BYTES, PEARL_AUX_INCLUSION_MAX_MERKLE_BRANCH,
    PEARL_INCOMPLETE_BLOCK_HEADER_SIZE, PEARL_MERGE_PUBLIC_STATEMENT_MAX_SIZE,
    PEARL_MINING_CONFIG_SIZE, PEARL_MMA_INT7XINT7_TO_INT32, PEARL_MOE_MAX_NUM_EXPERTS,
    PEARL_MOE_MAX_OUTER_INDICES, PEARL_MOE_MAX_ROUTING_ENTRIES, PEARL_MOE_NONCE_MAX_ATOM_BYTES,
    PEARL_PUBLIC_PROOF_PARAMS_SIZE,
};
use ai_pow::pearl_moe_routing::build_routing_data;
use ai_pow::zk_bridge::{
    expected_layer0_rows_for_strip_schedule, pearl_moe_canonical_trace_height, ZkPublicCommitments,
};
use ai_pow_zk::canonical::StripIndexSchedule;
use ai_pow_zk::proof_rules::{ProofRules, VerificationRules};
use ai_pow_zk::recursion::{
    compact_batch_recursive_certificate_len_within_limit,
    decode_compact_batch_recursive_certificate, encode_compact_batch_recursive_certificate,
    AiPowCompactBatchRecursiveCertificate,
};
use ai_pow_zk::{CompositePublicInputs, ZkParams};
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget, JamError};
use nockr_primitives::noun::{NounArena, NounId};

const AI_POW_CERT_VERSION: u64 = 1;
const GOLDILOCKS_MODULUS: u64 = 0xffff_ffff_0000_0001;

/// Magic tag for a dense Pearl-merge `ai-pow-nonce`.
pub const AI_POW_NONCE_MAGIC: [u8; 4] = *b"AIP1";

/// Upper bound on a dense `ai-pow-nonce`.
pub const AI_POW_NONCE_MAX_SIZE: usize = 4
    + 2
    + PEARL_MERGE_PUBLIC_STATEMENT_MAX_SIZE
    + 4
    + PEARL_AUX_INCLUSION_MAX_COINBASE_TX_BYTES
    + 1
    + 32 * PEARL_AUX_INCLUSION_MAX_MERKLE_BRANCH;

/// Magic tag for a MoE (`GROUPED_GEMM`) `ai-pow-nonce`.
pub const AI_POW_NONCE_MAGIC_MOE: [u8; 4] = *b"AIM1";

/// Upper bound on a MoE `ai-pow-nonce` (dense envelope + MoE tail + routing block).
pub const AI_POW_NONCE_MOE_MAX_SIZE: usize = AI_POW_NONCE_MAX_SIZE
    + 2
    + PEARL_MOE_MAX_NUM_EXPERTS * 4
    + 32
    + 1
    + PEARL_MOE_MAX_OUTER_INDICES * 4
    + 4
    + PEARL_MOE_MAX_ROUTING_ENTRIES * 4;

/// Committed BLAKE3 digest of the canonical **v0** (14 `Legacy` buckets) AI-PoW verifier-setup
/// table, matching `ai-pow-jets::table_digest::AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST`.
pub const AI_POW_V0_VERIFIER_SETUP_TABLE_DIGEST: [u8; 32] = [
    0x57, 0xfb, 0x17, 0x3a, 0xd5, 0xc7, 0x0c, 0x63, 0x82, 0xaa, 0xb7, 0xdd, 0x84, 0xdd, 0x0b, 0xf0,
    0xf6, 0x69, 0x12, 0xe8, 0x47, 0x2b, 0xa4, 0x29, 0xb2, 0xd3, 0x24, 0x39, 0x81, 0xce, 0x46, 0xd7,
];

/// Committed BLAKE3 digest of the canonical **v1** (all 28 `Legacy` + `Hardened` buckets) AI-PoW
/// verifier-setup table, matching `ai-pow-jets::table_digest::AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST`.
pub const AI_POW_V1_VERIFIER_SETUP_TABLE_DIGEST: [u8; 32] = [
    0x86, 0xb3, 0x9d, 0x69, 0xb0, 0x36, 0xbe, 0x80, 0xf2, 0x28, 0x32, 0x5b, 0xc0, 0xba, 0x4c, 0xd7,
    0x3e, 0xa3, 0xa3, 0xcc, 0xc6, 0x6e, 0xa8, 0x0f, 0xbc, 0x25, 0x86, 0x14, 0xe1, 0x41, 0xba, 0xb6,
];

/// Encode a <= 8-byte ASCII tag into its canonical Nock cord (`@tas`) `u64`.
const fn cord_u64(s: &[u8]) -> u64 {
    assert!(s.len() <= 8);
    let mut out = 0u64;
    let mut i = s.len();
    while i > 0 {
        i -= 1;
        out = (out << 8) | (s[i] as u64);
    }
    out
}

const TAG_AI_POW: u64 = cord_u64(b"ai-pow");
const TAG_N: u64 = cord_u64(b"n");
const TAG_B: u64 = cord_u64(b"b");
const TAG_U: u64 = cord_u64(b"u");
const TAG_I: u64 = cord_u64(b"i");
const TAG_EXT2: u64 = cord_u64(b"ext2");
const TAG_EXT2S: u64 = cord_u64(b"ext2s");
const TAG_BYTES: u64 = cord_u64(b"bytes");
const TAG_U64S: u64 = cord_u64(b"u64s");
const TAG_I64S: u64 = cord_u64(b"i64s");
const TAG_SEQ: u64 = cord_u64(b"seq");
const TAG_MAP: u64 = cord_u64(b"map");
const TAG_NONE: u64 = cord_u64(b"none");
const TAG_SOME: u64 = cord_u64(b"some");

#[derive(Debug, thiserror::Error)]
pub enum CertificateNounError {
    #[error("recursive certificate serialization: {0}")]
    Serialize(String),
    #[error("recursive certificate deserialization: {0}")]
    Deserialize(String),
    #[error("recursive certificate noun has invalid shape: {0}")]
    Shape(&'static str),
    #[error("recursive certificate proof-node is not canonical")]
    NonCanonicalProofNode,
    #[error("unsupported AI-PoW certificate version {0}")]
    UnsupportedVersion(u64),
    #[error("recursive certificate noun exceeds {0} limit")]
    LimitExceeded(&'static str),
    #[error("{tag} declares {declared} bytes but atom contains {actual} bytes")]
    PackedLengthMismatch {
        tag: &'static str,
        declared: usize,
        actual: usize,
    },
    #[error("recursive certificate noun has invalid proof-node tag {0}")]
    InvalidTag(u64),
    #[error("integer field {field} is out of range")]
    IntegerOutOfRange { field: &'static str },
    #[error("field element {field} is not canonical")]
    NonCanonicalField { field: &'static str },
    #[error("Pearl merge statement is invalid: {0}")]
    PearlMergeStatement(#[from] PearlCompatError),
    #[error("jammed AI-PoW artifact is {actual} bytes, exceeding {limit} byte limit")]
    JammedLengthExceeded { limit: usize, actual: usize },
    #[error("jammed AI-PoW artifact cue failed: {0}")]
    Cue(String),
    #[error("jammed AI-PoW artifact is not canonical jam")]
    NonCanonicalJam,
}

impl From<JamError> for CertificateNounError {
    fn from(e: JamError) -> Self {
        Self::Cue(e.to_string())
    }
}

/// Resource limits for decoding the structured certificate noun.
///
/// Exact parity with `ai_pow_miner::certificate_noun::CertificateNounLimits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertificateNounLimits {
    pub max_depth: usize,
    pub max_total_nodes: usize,
    pub max_list_items: usize,
    pub max_atom_bytes: usize,
    pub max_packed_items: usize,
    /// Maximum jammed artifact bytes accepted before cueing untrusted input.
    pub max_jam_bytes: usize,
    /// Maximum cumulative decoded atom bytes across the whole proof tree.
    pub max_total_atom_bytes: usize,
}

impl Default for CertificateNounLimits {
    fn default() -> Self {
        Self {
            max_depth: 256,
            max_total_nodes: 1_000_000,
            max_list_items: 1_000_000,
            max_atom_bytes: PEARL_MOE_NONCE_MAX_ATOM_BYTES,
            max_packed_items: 1_000_000,
            max_jam_bytes: 4 << 20,
            max_total_atom_bytes: 64 << 20,
        }
    }
}

/// Generic Hoon-compatible tree used for recursive certificate internals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AiProofNode {
    Unit,
    Bool(bool),
    U64(u64),
    I64(i64),
    Ext2([u64; 2]),
    Ext2s(Vec<[u64; 2]>),
    Bytes(Vec<u8>),
    U64s(Vec<u64>),
    I64s(Vec<i64>),
    Seq(Vec<AiProofNode>),
    Map(Vec<(AiProofNode, AiProofNode)>),
    None,
    Some(Box<AiProofNode>),
}

/// Decoded top-level `ai-pow-certificate` shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiPowCertificateShape {
    pub version: u64,
    pub zk_params: ZkParams,
    pub found_idx: u32,
    pub trace_height: usize,
    pub commitments: ZkPublicCommitments,
    pub public_inputs: CompositePublicInputs,
    pub certificate: AiProofNode,
}

/// Rust-side structured view of the Pearl-compatible public statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PearlMergePublicStatementShape {
    pub block_header: [u8; PEARL_INCOMPLETE_BLOCK_HEADER_SIZE],
    pub public_data: [u8; PEARL_PUBLIC_PROOF_PARAMS_SIZE],
    pub expected_aux_commitment: [u8; 32],
    pub aux: PearlNockchainAux,
}

impl PearlMergePublicStatementShape {
    pub fn from_wire_statement(
        statement: &PearlMergePublicStatement,
    ) -> Result<Self, CertificateNounError> {
        Ok(Self {
            block_header: statement.block_header,
            public_data: statement.public_data,
            expected_aux_commitment: statement.expected_aux_commitment,
            aux: PearlNockchainAux::from_bytes(&statement.aux_bytes)?,
        })
    }

    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, CertificateNounError> {
        let statement = PearlMergePublicStatement::from_bytes(bytes)?;
        Self::from_wire_statement(&statement)
    }

    pub fn to_wire_statement(&self) -> Result<PearlMergePublicStatement, CertificateNounError> {
        Ok(PearlMergePublicStatement {
            block_header: self.block_header,
            public_data: self.public_data,
            expected_aux_commitment: self.expected_aux_commitment,
            aux_bytes: self.aux.to_bytes()?,
        })
    }

    pub fn to_wire_bytes(&self) -> Result<Vec<u8>, CertificateNounError> {
        Ok(self.to_wire_statement()?.to_bytes()?)
    }
}

/// MoE (`GROUPED_GEMM`) contents carried alongside a Pearl statement in an `AIM1` nonce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PearlMergeMoeArtifact {
    pub moe: PearlMoeParams,
    pub routing_data: Vec<u32>,
}

/// Decoded canonical `%ai-pow` block artifact after parsing the opaque nonce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PearlMergeAiPowArtifactShape {
    pub statement: PearlMergePublicStatementShape,
    pub aux_inclusion: PearlAuxInclusionProof,
    pub certificate: AiPowCertificateShape,
    pub moe: Option<PearlMergeMoeArtifact>,
}

struct PearlMergeAiPowNonceShape {
    statement: PearlMergePublicStatementShape,
    aux_inclusion: PearlAuxInclusionProof,
}

struct PearlMergeAiPowNonceMoeShape {
    statement: PearlMergePublicStatementShape,
    aux_inclusion: PearlAuxInclusionProof,
    moe: PearlMergeMoeArtifact,
}

fn read_u16_le(buf: &[u8], offset: usize, err_msg: &'static str) -> Result<u16, CertificateNounError> {
    let end = offset
        .checked_add(2)
        .ok_or(CertificateNounError::Shape(err_msg))?;
    let slice = buf
        .get(offset..end)
        .ok_or(CertificateNounError::Shape(err_msg))?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| CertificateNounError::Shape(err_msg))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], offset: usize, err_msg: &'static str) -> Result<u32, CertificateNounError> {
    let end = offset
        .checked_add(4)
        .ok_or(CertificateNounError::Shape(err_msg))?;
    let slice = buf
        .get(offset..end)
        .ok_or(CertificateNounError::Shape(err_msg))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| CertificateNounError::Shape(err_msg))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_32_bytes(
    buf: &[u8],
    offset: usize,
    err_msg: &'static str,
) -> Result<[u8; 32], CertificateNounError> {
    let end = offset
        .checked_add(32)
        .ok_or(CertificateNounError::Shape(err_msg))?;
    let slice = buf
        .get(offset..end)
        .ok_or(CertificateNounError::Shape(err_msg))?;
    slice
        .try_into()
        .map_err(|_| CertificateNounError::Shape(err_msg))
}

fn moe_expert_count_from_core(
    core: &[u8; PEARL_PUBLIC_PROOF_PARAMS_SIZE],
) -> Result<usize, CertificateNounError> {
    let cfg = PearlMiningConfig::from_bytes(&core[0..PEARL_MINING_CONFIG_SIZE])?;
    Ok(cfg.moe().map_or(0, |m| m.e as usize))
}

fn decode_pearl_merge_ai_pow_nonce_with_rules(
    nonce: &[u8],
    rules: ProofRules,
) -> Result<PearlMergeAiPowNonceShape, CertificateNounError> {
    let admission = PearlAdmissionLimits::from(rules);
    if nonce.len() > admission.dense_nonce_max_bytes() {
        return Err(CertificateNounError::LimitExceeded("ai-pow nonce bytes"));
    }
    if nonce.len() < 4 + 2 + 4 + 1 {
        return Err(CertificateNounError::Shape("ai-pow nonce is too short"));
    }
    if nonce[0..4] != AI_POW_NONCE_MAGIC {
        return Err(CertificateNounError::Shape("ai-pow nonce magic"));
    }

    let mut offset = 4usize;
    let statement_len = read_u16_le(nonce, offset, "ai-pow nonce statement length")? as usize;
    offset += 2;
    let statement_end =
        offset
            .checked_add(statement_len)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow nonce statement bytes",
            ))?;
    if statement_end > nonce.len() {
        return Err(CertificateNounError::Shape("ai-pow nonce statement length"));
    }
    let statement = PearlMergePublicStatementShape::from_wire_bytes(&nonce[offset..statement_end])?;
    offset = statement_end;

    if nonce.len().saturating_sub(offset) < 4 + 1 {
        return Err(CertificateNounError::Shape("ai-pow nonce coinbase length"));
    }
    let coinbase_len = read_u32_le(nonce, offset, "ai-pow nonce coinbase length")? as usize;
    offset += 4;
    if coinbase_len > PEARL_AUX_INCLUSION_MAX_COINBASE_TX_BYTES {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow nonce coinbase bytes",
        ));
    }
    let coinbase_end =
        offset
            .checked_add(coinbase_len)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow nonce coinbase bytes",
            ))?;
    if coinbase_end > nonce.len() {
        return Err(CertificateNounError::Shape("ai-pow nonce coinbase length"));
    }
    let coinbase_tx = nonce[offset..coinbase_end].to_vec();
    offset = coinbase_end;

    let Some(&branch_len_byte) = nonce.get(offset) else {
        return Err(CertificateNounError::Shape("ai-pow nonce branch length"));
    };
    let branch_len = branch_len_byte as usize;
    offset += 1;
    if branch_len > admission.max_merkle_branch() {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow nonce merkle branch",
        ));
    }
    let branch_bytes = branch_len
        .checked_mul(32)
        .ok_or(CertificateNounError::LimitExceeded(
            "ai-pow nonce merkle branch",
        ))?;
    let expected_end =
        offset
            .checked_add(branch_bytes)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow nonce merkle branch",
            ))?;
    if expected_end != nonce.len() {
        return Err(CertificateNounError::Shape("ai-pow nonce trailing bytes"));
    }
    let mut merkle_branch = Vec::with_capacity(branch_len);
    for i in 0..branch_len {
        merkle_branch.push(read_32_bytes(
            nonce,
            offset + i * 32,
            "ai-pow nonce merkle branch",
        )?);
    }

    Ok(PearlMergeAiPowNonceShape {
        statement,
        aux_inclusion: PearlAuxInclusionProof {
            coinbase_tx,
            merkle_branch,
        },
    })
}

fn decode_pearl_merge_ai_pow_nonce_moe_with_rules(
    nonce: &[u8],
    rules: ProofRules,
) -> Result<PearlMergeAiPowNonceMoeShape, CertificateNounError> {
    let admission = PearlAdmissionLimits::from(rules);
    if nonce.len() > admission.moe_nonce_max_bytes() {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow MoE nonce bytes",
        ));
    }
    if nonce.len() < 4 + 2 + 4 + 1 {
        return Err(CertificateNounError::Shape("ai-pow MoE nonce is too short"));
    }
    if nonce[0..4] != AI_POW_NONCE_MAGIC_MOE {
        return Err(CertificateNounError::Shape("ai-pow MoE nonce magic"));
    }

    let mut offset = 4usize;
    let statement_len = read_u16_le(nonce, offset, "ai-pow MoE nonce statement length")? as usize;
    offset += 2;
    let statement_end =
        offset
            .checked_add(statement_len)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow MoE nonce statement bytes",
            ))?;
    if statement_end > nonce.len() {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce statement length",
        ));
    }
    let statement = PearlMergePublicStatementShape::from_wire_bytes(&nonce[offset..statement_end])?;
    offset = statement_end;

    if nonce.len().saturating_sub(offset) < 4 + 1 {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce coinbase length",
        ));
    }
    let coinbase_len = read_u32_le(nonce, offset, "ai-pow MoE nonce coinbase length")? as usize;
    offset += 4;
    if coinbase_len > PEARL_AUX_INCLUSION_MAX_COINBASE_TX_BYTES {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow MoE nonce coinbase bytes",
        ));
    }
    let coinbase_end =
        offset
            .checked_add(coinbase_len)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow MoE nonce coinbase bytes",
            ))?;
    if coinbase_end > nonce.len() {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce coinbase length",
        ));
    }
    let coinbase_tx = nonce[offset..coinbase_end].to_vec();
    offset = coinbase_end;

    let Some(&branch_len_byte) = nonce.get(offset) else {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce branch length",
        ));
    };
    let branch_len = branch_len_byte as usize;
    offset += 1;
    if branch_len > admission.max_merkle_branch() {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow MoE nonce merkle branch",
        ));
    }
    let branch_bytes = branch_len
        .checked_mul(32)
        .ok_or(CertificateNounError::LimitExceeded(
            "ai-pow MoE nonce merkle branch",
        ))?;
    let branch_end =
        offset
            .checked_add(branch_bytes)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow MoE nonce merkle branch",
            ))?;
    if branch_end > nonce.len() {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce branch length",
        ));
    }
    let mut merkle_branch = Vec::with_capacity(branch_len);
    for i in 0..branch_len {
        merkle_branch.push(read_32_bytes(
            nonce,
            offset + i * 32,
            "ai-pow MoE nonce merkle branch",
        )?);
    }
    offset = branch_end;

    let e = moe_expert_count_from_core(&statement.public_data)?;
    if e == 0 {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce core is not GROUPED_GEMM (e == 0)",
        ));
    }
    if e > PEARL_MOE_MAX_NUM_EXPERTS {
        return Err(CertificateNounError::LimitExceeded("ai-pow MoE experts"));
    }
    let tail_fixed = 2usize
        + e.checked_mul(4)
            .ok_or(CertificateNounError::LimitExceeded("ai-pow MoE experts"))?
        + 32
        + 1;
    if nonce.len().saturating_sub(offset) < tail_fixed {
        return Err(CertificateNounError::Shape("ai-pow MoE nonce tail"));
    }
    let expert_idx = read_u16_le(nonce, offset, "ai-pow MoE nonce tail")?;
    offset += 2;
    if (expert_idx as usize) >= e {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE expert_idx out of range",
        ));
    }
    let mut routing_offsets = Vec::with_capacity(e);
    for _ in 0..e {
        routing_offsets.push(read_u32_le(nonce, offset, "ai-pow MoE nonce tail")?);
        offset += 4;
    }
    let hash_routing = read_32_bytes(nonce, offset, "ai-pow MoE nonce tail")?;
    offset += 32;
    let outer_count = nonce[offset] as usize;
    offset += 1;
    if outer_count > PEARL_MOE_MAX_OUTER_INDICES {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow MoE outer indices",
        ));
    }
    let outer_bytes = outer_count
        .checked_mul(4)
        .ok_or(CertificateNounError::LimitExceeded(
            "ai-pow MoE outer indices",
        ))?;
    if nonce.len().saturating_sub(offset) < outer_bytes + 4 {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce outer/routing length",
        ));
    }
    let mut outer_indices = Vec::with_capacity(outer_count);
    for _ in 0..outer_count {
        outer_indices.push(read_u32_le(
            nonce,
            offset,
            "ai-pow MoE nonce outer/routing length",
        )?);
        offset += 4;
    }
    let routing_len = read_u32_le(nonce, offset, "ai-pow MoE nonce outer/routing length")? as usize;
    offset += 4;
    if routing_len > admission.max_routing_entries() {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow MoE routing_data",
        ));
    }
    let routing_bytes = routing_len
        .checked_mul(4)
        .ok_or(CertificateNounError::LimitExceeded(
            "ai-pow MoE routing_data",
        ))?;
    let routing_end =
        offset
            .checked_add(routing_bytes)
            .ok_or(CertificateNounError::LimitExceeded(
                "ai-pow MoE routing_data",
            ))?;
    if routing_end != nonce.len() {
        return Err(CertificateNounError::Shape(
            "ai-pow MoE nonce trailing bytes",
        ));
    }
    let mut routing_data = Vec::with_capacity(routing_len);
    for i in 0..routing_len {
        routing_data.push(read_u32_le(
            nonce,
            offset + i * 4,
            "ai-pow MoE routing_data",
        )?);
    }

    Ok(PearlMergeAiPowNonceMoeShape {
        statement,
        aux_inclusion: PearlAuxInclusionProof {
            coinbase_tx,
            merkle_branch,
        },
        moe: PearlMergeMoeArtifact {
            moe: PearlMoeParams {
                expert_idx,
                routing_offsets,
                hash_routing,
                outer_indices,
            },
            routing_data,
        },
    })
}

/// Bit-level preflight for a jammed `%ai-pow` artifact before arena allocation.
///
/// Mirrors canonical Nock `++cue` bit framing:
/// - `0` + `rub_size` + `atom_bits` payload -> atom
/// - `10` -> cell (head, tail)
/// - `11` + `rub_size` + `backref_bits` payload -> backreference (`offset < node_start`)
fn preflight_ai_pow_artifact_jam(
    jammed: &[u8],
    limits: CertificateNounLimits,
) -> Result<(), CertificateNounError> {
    let total_bits = jammed
        .len()
        .checked_mul(8)
        .ok_or(CertificateNounError::LimitExceeded("jam bytes"))?;
    let mut cursor = 0usize;
    let mut total_nodes = 0usize;
    let mut stack = vec![1usize];

    while let Some(depth) = stack.pop() {
        if depth > limits.max_depth {
            return Err(CertificateNounError::LimitExceeded("jam noun depth"));
        }
        total_nodes = total_nodes
            .checked_add(1)
            .ok_or(CertificateNounError::LimitExceeded("jam noun count"))?;
        if total_nodes > limits.max_total_nodes {
            return Err(CertificateNounError::LimitExceeded("jam noun count"));
        }

        let node_start = cursor;
        let first = bit_at(jammed, cursor).ok_or_else(|| {
            CertificateNounError::Cue("unexpected end of jammed bitstream".to_string())
        })?;
        cursor += 1;
        if first {
            let second = bit_at(jammed, cursor).ok_or_else(|| {
                CertificateNounError::Cue("unexpected end of jammed bitstream".to_string())
            })?;
            cursor += 1;
            if second {
                let backref_bits =
                    rub_size_usize(&mut cursor, jammed, total_bits, "jam backref size")?;
                if backref_bits > usize::BITS as usize {
                    return Err(CertificateNounError::LimitExceeded("jam backref"));
                }
                if total_bits < cursor.saturating_add(backref_bits) {
                    return Err(CertificateNounError::Cue(
                        "unexpected end of jammed bitstream".to_string(),
                    ));
                }
                let mut backref = 0usize;
                for bit in 0..backref_bits {
                    let b = bit_at(jammed, cursor + bit).ok_or_else(|| {
                        CertificateNounError::Cue("unexpected end of jammed bitstream".to_string())
                    })?;
                    if b {
                        backref |= 1usize << bit;
                    }
                }
                cursor = cursor
                    .checked_add(backref_bits)
                    .ok_or(CertificateNounError::LimitExceeded("jam backref"))?;
                if backref >= node_start {
                    return Err(CertificateNounError::Cue(
                        "bad backreference in jammed artifact".to_string(),
                    ));
                }
            } else {
                let child_depth = depth
                    .checked_add(1)
                    .ok_or(CertificateNounError::LimitExceeded("jam noun depth"))?;
                stack.push(child_depth);
                stack.push(child_depth);
            }
        } else {
            let atom_bits = rub_size_usize(&mut cursor, jammed, total_bits, "jam atom size")?;
            let atom_bytes = atom_bits.saturating_add(7) / 8;
            if atom_bytes > limits.max_atom_bytes {
                return Err(CertificateNounError::LimitExceeded("jam atom bytes"));
            }
            cursor = cursor
                .checked_add(atom_bits)
                .ok_or(CertificateNounError::LimitExceeded("jam atom size"))?;
            if cursor > total_bits {
                return Err(CertificateNounError::Cue(
                    "unexpected end of jammed bitstream".to_string(),
                ));
            }
        }
    }

    Ok(())
}

/// Decode a Nock `++mat` / `++rub` length prefix, returning the number of payload bits to read.
fn rub_size_usize(
    cursor: &mut usize,
    jammed: &[u8],
    total_bits: usize,
    field: &'static str,
) -> Result<usize, CertificateNounError> {
    let Some(idx) = first_one(jammed, *cursor, total_bits) else {
        return Err(CertificateNounError::Cue(
            "unexpected end of jammed bitstream".to_string(),
        ));
    };
    if idx == 0 {
        *cursor = (*cursor)
            .checked_add(1)
            .ok_or(CertificateNounError::LimitExceeded(field))?;
        return Ok(0);
    }

    let size_bits = idx - 1;
    if size_bits >= usize::BITS as usize {
        return Err(CertificateNounError::LimitExceeded(field));
    }
    *cursor = (*cursor)
        .checked_add(idx + 1)
        .ok_or(CertificateNounError::LimitExceeded(field))?;
    if total_bits < (*cursor).saturating_add(size_bits) {
        return Err(CertificateNounError::Cue(
            "unexpected end of jammed bitstream".to_string(),
        ));
    }

    let mut value = 1usize << size_bits;
    for bit in 0..size_bits {
        let b = bit_at(jammed, *cursor + bit).ok_or_else(|| {
            CertificateNounError::Cue("unexpected end of jammed bitstream".to_string())
        })?;
        if b {
            value |= 1usize << bit;
        }
    }
    *cursor = (*cursor)
        .checked_add(size_bits)
        .ok_or(CertificateNounError::LimitExceeded(field))?;
    Ok(value)
}

fn first_one(jammed: &[u8], start: usize, total_bits: usize) -> Option<usize> {
    let mut offset = 0usize;
    let mut cursor = start;
    while cursor < total_bits {
        if bit_at(jammed, cursor)? {
            return Some(offset);
        }
        offset += 1;
        cursor += 1;
    }
    None
}

fn bit_at(jammed: &[u8], bit: usize) -> Option<bool> {
    let byte = *jammed.get(bit / 8)?;
    Some(((byte >> (bit % 8)) & 1) == 1)
}

fn cue_reference_artifact_jam(
    jammed: &[u8],
    limits: CertificateNounLimits,
) -> Result<(NounArena, NounId), CertificateNounError> {
    if jammed.is_empty() {
        return Err(CertificateNounError::Cue(
            "unexpected end of jammed bitstream".to_string(),
        ));
    }
    if jammed.len() > limits.max_jam_bytes {
        return Err(CertificateNounError::JammedLengthExceeded {
            limit: limits.max_jam_bytes,
            actual: jammed.len(),
        });
    }
    preflight_ai_pow_artifact_jam(jammed, limits)?;

    let budget = CueBudget {
        max_input_bytes: limits.max_jam_bytes,
        max_physical_nodes: limits.max_total_nodes,
        max_logical_nodes: limits.max_total_nodes as u64,
        max_atom_bytes: limits.max_total_atom_bytes,
        max_depth: u32::try_from(limits.max_depth).unwrap_or(u32::MAX),
    };
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, jammed, budget, true)?;
    let rejammed = jam(&arena, root)?;
    if rejammed.bytes.as_slice() != jammed {
        return Err(CertificateNounError::NonCanonicalJam);
    }
    Ok((arena, root))
}

/// Decode and validate a jammed Hoon `%ai-pow` block artifact with height-selected rules.
///
/// Expected noun shape: `[%ai-pow [nonce_len nonce_data] ai_pow_certificate]`.
pub fn decode_ai_pow_pearl_merge_artifact_jam_with_rules(
    jammed: &[u8],
    limits: CertificateNounLimits,
    rules: ProofRules,
) -> Result<PearlMergeAiPowArtifactShape, CertificateNounError> {
    let (arena, root) = cue_reference_artifact_jam(jammed, limits)?;
    decode_ai_pow_pearl_merge_artifact_noun_with_rules(&arena, root, limits, rules)
}

/// Decode and validate a `%ai-pow` block artifact noun already residing in a `NounArena`.
pub fn decode_ai_pow_pearl_merge_artifact_noun_with_rules(
    arena: &NounArena,
    root: NounId,
    limits: CertificateNounLimits,
    rules: ProofRules,
) -> Result<PearlMergeAiPowArtifactShape, CertificateNounError> {
    let admission = PearlAdmissionLimits::from(rules);
    let fields = tuple::<3>(arena, root, "ai-pow artifact")?;
    let tag = expect_u64(arena, fields[0], "ai-pow artifact tag")?;
    if tag != TAG_AI_POW {
        return Err(CertificateNounError::Shape("expected %ai-pow artifact"));
    }
    let nonce = expect_declared_bounded_bytes(
        arena,
        fields[1],
        1,
        admission.moe_nonce_max_bytes(),
        "ai-pow nonce",
        limits,
    )?;
    let (statement, aux_inclusion, moe) =
        if nonce.len() >= 4 && nonce[0..4] == AI_POW_NONCE_MAGIC_MOE {
            let parsed = decode_pearl_merge_ai_pow_nonce_moe_with_rules(&nonce, rules)?;
            (parsed.statement, parsed.aux_inclusion, Some(parsed.moe))
        } else {
            let parsed = decode_pearl_merge_ai_pow_nonce_with_rules(&nonce, rules)?;
            (parsed.statement, parsed.aux_inclusion, None)
        };
    Ok(PearlMergeAiPowArtifactShape {
        statement,
        aux_inclusion,
        certificate: decode_ai_pow_certificate_noun(arena, fields[2], limits)?,
        moe,
    })
}

fn decode_ai_pow_certificate_noun(
    arena: &NounArena,
    root: NounId,
    limits: CertificateNounLimits,
) -> Result<AiPowCertificateShape, CertificateNounError> {
    let fields = tuple::<7>(arena, root, "ai-pow-certificate")?;
    let version = expect_u64(arena, fields[0], "version")?;
    if version != AI_POW_CERT_VERSION {
        return Err(CertificateNounError::UnsupportedVersion(version));
    }
    let zk_params = decode_params(arena, fields[1])?;
    let found_idx = u32::try_from(expect_u64(arena, fields[2], "found-idx")?)
        .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "found-idx" })?;
    let trace_height = usize::try_from(expect_u64(arena, fields[3], "trace-height")?).map_err(
        |_| CertificateNounError::IntegerOutOfRange {
            field: "trace-height",
        },
    )?;
    let commitments = decode_commitments(arena, fields[4], limits)?;
    let public_inputs = decode_public_inputs(arena, fields[5], limits)?;
    let mut state = DecodeState::new(limits);
    let certificate = decode_proof_node_iterative(arena, fields[6], &mut state)?;
    Ok(AiPowCertificateShape {
        version,
        zk_params,
        found_idx,
        trace_height,
        commitments,
        public_inputs,
        certificate,
    })
}

fn decode_params(arena: &NounArena, noun: NounId) -> Result<ZkParams, CertificateNounError> {
    let fields = tuple::<6>(arena, noun, "zk-params")?;
    Ok(ZkParams {
        m: u32::try_from(expect_u64(arena, fields[0], "params.m")?)
            .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "params.m" })?,
        k: u32::try_from(expect_u64(arena, fields[1], "params.k")?)
            .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "params.k" })?,
        n: u32::try_from(expect_u64(arena, fields[2], "params.n")?)
            .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "params.n" })?,
        noise_rank: u32::try_from(expect_u64(arena, fields[3], "params.noise-rank")?).map_err(
            |_| CertificateNounError::IntegerOutOfRange {
                field: "params.noise-rank",
            },
        )?,
        tile: u32::try_from(expect_u64(arena, fields[4], "params.tile")?)
            .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "params.tile" })?,
        difficulty_bits: u32::try_from(expect_u64(arena, fields[5], "params.difficulty-bits")?)
            .map_err(|_| CertificateNounError::IntegerOutOfRange {
                field: "params.difficulty-bits",
            })?,
    })
}

fn decode_commitments(
    arena: &NounArena,
    noun: NounId,
    limits: CertificateNounLimits,
) -> Result<ZkPublicCommitments, CertificateNounError> {
    let fields = tuple::<2>(arena, noun, "ai-pow-commitments")?;
    Ok(ZkPublicCommitments {
        h_a_chunk: expect_fixed_bytes(arena, fields[0], "commitments.h-a-chunk", limits)?,
        h_b_chunk: expect_fixed_bytes(arena, fields[1], "commitments.h-b-chunk", limits)?,
    })
}

fn decode_public_inputs(
    arena: &NounArena,
    noun: NounId,
    limits: CertificateNounLimits,
) -> Result<CompositePublicInputs, CertificateNounError> {
    let fields = tuple::<7>(arena, noun, "ai-pow-public-inputs")?;
    let cumsum_fields = tuple::<4>(arena, fields[0], "public-inputs.cumsum")?;
    let jackpot_fields = tuple::<16>(arena, fields[1], "public-inputs.jackpot")?;
    let mut jackpot = [0u32; 16];
    for (dst, &field) in jackpot.iter_mut().zip(jackpot_fields.iter()) {
        *dst = u32::try_from(expect_u64(arena, field, "jackpot")?)
            .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "jackpot" })?;
    }
    Ok(CompositePublicInputs {
        cumsum: [
            i32::try_from(expect_i64(arena, cumsum_fields[0], "cumsum.0", limits)?)
                .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "cumsum.0" })?,
            i32::try_from(expect_i64(arena, cumsum_fields[1], "cumsum.1", limits)?)
                .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "cumsum.1" })?,
            i32::try_from(expect_i64(arena, cumsum_fields[2], "cumsum.2", limits)?)
                .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "cumsum.2" })?,
            i32::try_from(expect_i64(arena, cumsum_fields[3], "cumsum.3", limits)?)
                .map_err(|_| CertificateNounError::IntegerOutOfRange { field: "cumsum.3" })?,
        ],
        jackpot,
        hash_a: decode_digest_words(arena, fields[2], "hash-a", limits)?,
        hash_b: decode_digest_words(arena, fields[3], "hash-b", limits)?,
        job_key: decode_digest_words(arena, fields[4], "job-key", limits)?,
        commitment_hash: decode_digest_words(arena, fields[5], "commitment-hash", limits)?,
        hash_jackpot: decode_digest_words(arena, fields[6], "hash-jackpot", limits)?,
    })
}

fn decode_digest_words(
    arena: &NounArena,
    noun: NounId,
    field: &'static str,
    limits: CertificateNounLimits,
) -> Result<[u32; 8], CertificateNounError> {
    let bytes = expect_fixed_bytes::<32>(arena, noun, field, limits)?;
    Ok(core::array::from_fn(|i| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    }))
}

struct DecodeState {
    limits: CertificateNounLimits,
    total_nodes: usize,
    total_atom_bytes: usize,
}

impl DecodeState {
    fn new(limits: CertificateNounLimits) -> Self {
        Self {
            limits,
            total_nodes: 0,
            total_atom_bytes: 0,
        }
    }

    fn enter(&mut self, depth: usize) -> Result<(), CertificateNounError> {
        if depth > self.limits.max_depth {
            return Err(CertificateNounError::LimitExceeded("proof-node depth"));
        }
        self.total_nodes = self
            .total_nodes
            .checked_add(1)
            .ok_or(CertificateNounError::LimitExceeded("proof-node count"))?;
        if self.total_nodes > self.limits.max_total_nodes {
            return Err(CertificateNounError::LimitExceeded("proof-node count"));
        }
        Ok(())
    }

    fn charge_atom_bytes(&mut self, n: usize) -> Result<(), CertificateNounError> {
        self.total_atom_bytes = self
            .total_atom_bytes
            .checked_add(n)
            .ok_or(CertificateNounError::LimitExceeded("cumulative atom bytes"))?;
        if self.total_atom_bytes > self.limits.max_total_atom_bytes {
            return Err(CertificateNounError::LimitExceeded("cumulative atom bytes"));
        }
        Ok(())
    }
}

enum ProofDecodeFrame {
    Eval { noun: NounId, depth: usize },
    FinishSome,
    FinishSeq { count: usize },
    FinishMap { pairs: usize },
}

/// 100% iterative `AiProofNode` decoder with exact upstream limit/shape parity.
fn decode_proof_node_iterative(
    arena: &NounArena,
    root: NounId,
    state: &mut DecodeState,
) -> Result<AiProofNode, CertificateNounError> {
    let mut frames = vec![ProofDecodeFrame::Eval {
        noun: root,
        depth: 0,
    }];
    let mut values: Vec<AiProofNode> = Vec::new();

    while let Some(frame) = frames.pop() {
        match frame {
            ProofDecodeFrame::Eval { noun, depth } => {
                state.enter(depth)?;
                let (head, tail) = arena.as_cell(noun).map_err(|_| {
                    CertificateNounError::Shape("proof node must be a tagged cell")
                })?;
                let tag = expect_u64(arena, head, "proof-node tag")?;
                match tag {
                    TAG_N => {
                        expect_nil(arena, tail, "unit proof-node tail")?;
                        values.push(AiProofNode::Unit);
                    }
                    TAG_B => match expect_u64(arena, tail, "bool proof-node value")? {
                        0 => values.push(AiProofNode::Bool(false)),
                        1 => values.push(AiProofNode::Bool(true)),
                        _ => {
                            return Err(CertificateNounError::Shape(
                                "bool proof-node value must be 0 or 1",
                            ))
                        }
                    },
                    TAG_U => {
                        values.push(AiProofNode::U64(expect_u64(
                            arena,
                            tail,
                            "u64 proof-node value",
                        )?));
                    }
                    TAG_I => {
                        values.push(AiProofNode::I64(expect_i64(
                            arena,
                            tail,
                            "i64 proof-node value",
                            state.limits,
                        )?));
                    }
                    TAG_EXT2 => {
                        values.push(AiProofNode::Ext2(expect_ext2(
                            arena,
                            tail,
                            "ext2",
                            state.limits,
                        )?));
                    }
                    TAG_EXT2S => {
                        let fields = tuple::<2>(arena, tail, "ext2s proof-node")?;
                        let len = expect_len(
                            arena,
                            fields[0],
                            "ext2s length",
                            state.limits.max_packed_items,
                        )?;
                        let byte_len = len
                            .checked_mul(16)
                            .ok_or(CertificateNounError::LimitExceeded("ext2s bytes"))?;
                        let bytes = expect_declared_bytes(
                            arena,
                            fields[1],
                            byte_len,
                            "ext2s",
                            state.limits,
                        )?;
                        state.charge_atom_bytes(bytes.len())?;
                        let mut out = Vec::with_capacity(len);
                        for chunk in bytes.chunks_exact(16) {
                            let c0 = u64::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                chunk[6], chunk[7],
                            ]);
                            let c1 = u64::from_le_bytes([
                                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13],
                                chunk[14], chunk[15],
                            ]);
                            expect_goldilocks(c0, "ext2s.c0")?;
                            expect_goldilocks(c1, "ext2s.c1")?;
                            out.push([c0, c1]);
                        }
                        values.push(AiProofNode::Ext2s(out));
                    }
                    TAG_BYTES => {
                        let fields = tuple::<2>(arena, tail, "bytes proof-node")?;
                        let len = expect_len(
                            arena,
                            fields[0],
                            "bytes length",
                            state.limits.max_packed_items,
                        )?;
                        let bytes =
                            expect_declared_bytes(arena, fields[1], len, "bytes", state.limits)?;
                        state.charge_atom_bytes(bytes.len())?;
                        values.push(AiProofNode::Bytes(bytes));
                    }
                    TAG_U64S => {
                        let fields = tuple::<2>(arena, tail, "u64s proof-node")?;
                        let len = expect_len(
                            arena,
                            fields[0],
                            "u64s length",
                            state.limits.max_packed_items,
                        )?;
                        let byte_len = len
                            .checked_mul(8)
                            .ok_or(CertificateNounError::LimitExceeded("u64s bytes"))?;
                        let bytes = expect_declared_bytes(
                            arena,
                            fields[1],
                            byte_len,
                            "u64s",
                            state.limits,
                        )?;
                        state.charge_atom_bytes(bytes.len())?;
                        let out = bytes
                            .chunks_exact(8)
                            .map(|c| {
                                u64::from_le_bytes([
                                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                ])
                            })
                            .collect();
                        values.push(AiProofNode::U64s(out));
                    }
                    TAG_I64S => {
                        let fields = tuple::<2>(arena, tail, "i64s proof-node")?;
                        let len = expect_len(
                            arena,
                            fields[0],
                            "i64s length",
                            state.limits.max_packed_items,
                        )?;
                        let byte_len = len
                            .checked_mul(8)
                            .ok_or(CertificateNounError::LimitExceeded("i64s bytes"))?;
                        let bytes = expect_declared_bytes(
                            arena,
                            fields[1],
                            byte_len,
                            "i64s",
                            state.limits,
                        )?;
                        state.charge_atom_bytes(bytes.len())?;
                        let out = bytes
                            .chunks_exact(8)
                            .map(|c| {
                                i64::from_le_bytes([
                                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                ])
                            })
                            .collect();
                        values.push(AiProofNode::I64s(out));
                    }
                    TAG_SEQ => {
                        let child_depth = depth
                            .checked_add(1)
                            .ok_or(CertificateNounError::LimitExceeded("proof-node depth"))?;
                        let mut items = Vec::new();
                        let mut cur = tail;
                        while !is_nil(arena, cur) {
                            if items.len() >= state.limits.max_list_items {
                                return Err(CertificateNounError::LimitExceeded(
                                    "proof-node list length",
                                ));
                            }
                            let (h, t) = arena.as_cell(cur).map_err(|_| {
                                CertificateNounError::Shape("improper proof-node list")
                            })?;
                            items.push(h);
                            cur = t;
                        }
                        frames.push(ProofDecodeFrame::FinishSeq { count: items.len() });
                        for item in items.into_iter().rev() {
                            frames.push(ProofDecodeFrame::Eval {
                                noun: item,
                                depth: child_depth,
                            });
                        }
                    }
                    TAG_MAP => {
                        let child_depth = depth
                            .checked_add(1)
                            .ok_or(CertificateNounError::LimitExceeded("proof-node depth"))?;
                        let mut entries = Vec::new();
                        let mut cur = tail;
                        while !is_nil(arena, cur) {
                            if entries.len() >= state.limits.max_list_items {
                                return Err(CertificateNounError::LimitExceeded(
                                    "proof-node map length",
                                ));
                            }
                            let (h, t) = arena.as_cell(cur).map_err(|_| {
                                CertificateNounError::Shape("improper proof-node map")
                            })?;
                            let pair = tuple::<2>(arena, h, "proof-node map entry")?;
                            entries.push((pair[0], pair[1]));
                            cur = t;
                        }
                        frames.push(ProofDecodeFrame::FinishMap {
                            pairs: entries.len(),
                        });
                        for (k, v) in entries.into_iter().rev() {
                            frames.push(ProofDecodeFrame::Eval {
                                noun: v,
                                depth: child_depth,
                            });
                            frames.push(ProofDecodeFrame::Eval {
                                noun: k,
                                depth: child_depth,
                            });
                        }
                    }
                    TAG_NONE => {
                        expect_nil(arena, tail, "none proof-node tail")?;
                        values.push(AiProofNode::None);
                    }
                    TAG_SOME => {
                        let child_depth = depth
                            .checked_add(1)
                            .ok_or(CertificateNounError::LimitExceeded("proof-node depth"))?;
                        frames.push(ProofDecodeFrame::FinishSome);
                        frames.push(ProofDecodeFrame::Eval {
                            noun: tail,
                            depth: child_depth,
                        });
                    }
                    other => return Err(CertificateNounError::InvalidTag(other)),
                }
            }
            ProofDecodeFrame::FinishSome => {
                let inner = values.pop().ok_or(CertificateNounError::Shape(
                    "proof-node stack underflow",
                ))?;
                values.push(AiProofNode::Some(Box::new(inner)));
            }
            ProofDecodeFrame::FinishSeq { count } => {
                let start = values.len().checked_sub(count).ok_or(
                    CertificateNounError::Shape("proof-node stack underflow"),
                )?;
                let seq = values.split_off(start);
                values.push(AiProofNode::Seq(seq));
            }
            ProofDecodeFrame::FinishMap { pairs } => {
                let needed = pairs
                    .checked_mul(2)
                    .ok_or(CertificateNounError::LimitExceeded("proof-node map length"))?;
                let start = values.len().checked_sub(needed).ok_or(
                    CertificateNounError::Shape("proof-node stack underflow"),
                )?;
                let flat = values.split_off(start);
                let mut map = Vec::with_capacity(pairs);
                let mut it = flat.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    map.push((k, v));
                }
                values.push(AiProofNode::Map(map));
            }
        }
    }

    if values.len() != 1 {
        return Err(CertificateNounError::Shape("proof-node stack mismatch"));
    }
    values
        .pop()
        .ok_or(CertificateNounError::Shape("proof-node stack mismatch"))
}

fn validate_proof_node_limits(
    node: &AiProofNode,
    limits: CertificateNounLimits,
) -> Result<(), CertificateNounError> {
    let mut total_nodes = 0usize;
    let mut stack = vec![(node, 0usize)];
    while let Some((node, depth)) = stack.pop() {
        if depth > limits.max_depth {
            return Err(CertificateNounError::LimitExceeded("proof-node depth"));
        }
        total_nodes = total_nodes
            .checked_add(1)
            .ok_or(CertificateNounError::LimitExceeded("proof-node count"))?;
        if total_nodes > limits.max_total_nodes {
            return Err(CertificateNounError::LimitExceeded("proof-node count"));
        }

        match node {
            AiProofNode::Unit
            | AiProofNode::Bool(_)
            | AiProofNode::U64(_)
            | AiProofNode::I64(_)
            | AiProofNode::None => {}
            AiProofNode::Ext2(value) => {
                expect_goldilocks(value[0], "ext2.c0")?;
                expect_goldilocks(value[1], "ext2.c1")?;
            }
            AiProofNode::Ext2s(values) => {
                if values.len() > limits.max_packed_items {
                    return Err(CertificateNounError::LimitExceeded("ext2s length"));
                }
                values
                    .len()
                    .checked_mul(16)
                    .filter(|bytes| *bytes <= limits.max_atom_bytes)
                    .ok_or(CertificateNounError::LimitExceeded("atom bytes"))?;
                for value in values {
                    expect_goldilocks(value[0], "ext2s.c0")?;
                    expect_goldilocks(value[1], "ext2s.c1")?;
                }
            }
            AiProofNode::Bytes(bytes) => {
                if bytes.len() > limits.max_packed_items {
                    return Err(CertificateNounError::LimitExceeded("bytes length"));
                }
                if bytes.len() > limits.max_atom_bytes {
                    return Err(CertificateNounError::LimitExceeded("atom bytes"));
                }
            }
            AiProofNode::U64s(values) => {
                if values.len() > limits.max_packed_items {
                    return Err(CertificateNounError::LimitExceeded("u64s length"));
                }
                values
                    .len()
                    .checked_mul(8)
                    .filter(|bytes| *bytes <= limits.max_atom_bytes)
                    .ok_or(CertificateNounError::LimitExceeded("atom bytes"))?;
            }
            AiProofNode::I64s(values) => {
                if values.len() > limits.max_packed_items {
                    return Err(CertificateNounError::LimitExceeded("i64s length"));
                }
                values
                    .len()
                    .checked_mul(8)
                    .filter(|bytes| *bytes <= limits.max_atom_bytes)
                    .ok_or(CertificateNounError::LimitExceeded("atom bytes"))?;
            }
            AiProofNode::Seq(items) => {
                if items.len() > limits.max_list_items {
                    return Err(CertificateNounError::LimitExceeded(
                        "proof-node list length",
                    ));
                }
                let child_depth = depth
                    .checked_add(1)
                    .ok_or(CertificateNounError::LimitExceeded("proof-node depth"))?;
                for item in items {
                    stack.push((item, child_depth));
                }
            }
            AiProofNode::Map(items) => {
                if items.len() > limits.max_list_items {
                    return Err(CertificateNounError::LimitExceeded("proof-node map length"));
                }
                let child_depth = depth
                    .checked_add(1)
                    .ok_or(CertificateNounError::LimitExceeded("proof-node depth"))?;
                for (key, value) in items {
                    stack.push((key, child_depth));
                    stack.push((value, child_depth));
                }
            }
            AiProofNode::Some(inner) => {
                let child_depth = depth
                    .checked_add(1)
                    .ok_or(CertificateNounError::LimitExceeded("proof-node depth"))?;
                stack.push((inner, child_depth));
            }
        }
    }
    Ok(())
}

/// Reconstruct the compact final-layer batch-STARK certificate from a decoded proof node.
pub fn ai_pow_compact_recursive_certificate_from_node(
    node: &AiProofNode,
) -> Result<AiPowCompactBatchRecursiveCertificate, CertificateNounError> {
    ai_pow_compact_recursive_certificate_from_node_with_limits(
        node,
        CertificateNounLimits::default(),
    )
}

/// Reconstruct a compact recursive certificate enforcing resource limits and canonical postcard
/// round-trip encoding.
pub fn ai_pow_compact_recursive_certificate_from_node_with_limits(
    node: &AiProofNode,
    limits: CertificateNounLimits,
) -> Result<AiPowCompactBatchRecursiveCertificate, CertificateNounError> {
    validate_proof_node_limits(node, limits)?;
    let AiProofNode::Bytes(bytes) = node else {
        return Err(CertificateNounError::Shape(
            "compact recursive certificate must be bytes",
        ));
    };
    if !compact_batch_recursive_certificate_len_within_limit(bytes.len()) {
        return Err(CertificateNounError::LimitExceeded(
            "compact recursive certificate bytes",
        ));
    }
    let certificate = decode_compact_batch_recursive_certificate(bytes)
        .map_err(|e| CertificateNounError::Deserialize(e.to_string()))?;
    let canonical = encode_compact_batch_recursive_certificate(&certificate)
        .map_err(|e| CertificateNounError::Serialize(e.to_string()))?;
    if canonical != *bytes {
        return Err(CertificateNounError::NonCanonicalProofNode);
    }
    Ok(certificate)
}

fn validate_pearl_artifact_admission(
    artifact: &PearlMergeAiPowArtifactShape,
    rules: ProofRules,
) -> Result<(), CertificateNounError> {
    let admission = PearlAdmissionLimits::from(rules);
    if artifact.aux_inclusion.merkle_branch.len() > admission.max_merkle_branch() {
        return Err(CertificateNounError::LimitExceeded(
            "ai-pow nonce merkle branch",
        ));
    }
    if let Some(moe) = &artifact.moe {
        if moe.routing_data.len() > admission.max_routing_entries() {
            return Err(CertificateNounError::LimitExceeded(
                "ai-pow MoE routing_data",
            ));
        }
    }
    Ok(())
}

/// Consensus admission validation shared across `Legacy`, `Hardened`, and `ConsensusBatch`.
pub fn validate_ai_pow_block_artifact_admission(
    artifact: &PearlMergeAiPowArtifactShape,
    rules: VerificationRules,
) -> Result<(), CertificateNounError> {
    validate_pearl_artifact_admission(artifact, rules.proof_rules())?;
    if rules == VerificationRules::ConsensusBatch {
        if let Some(moe) = &artifact.moe {
            let header = PearlIncompleteBlockHeader::from_bytes(&artifact.statement.block_header)?;
            let public = PearlPublicProofParams::from_public_data_allowing_moe(
                header,
                &artifact.statement.public_data,
            )?;
            verify_pearl_moe_routing_multiplicity(
                &public.mining_config,
                public.m,
                &moe.routing_data,
                PearlAdmissionLimits::CONSENSUS_BATCH,
            )?;
        }
    }
    Ok(())
}

fn tuple<const N: usize>(
    arena: &NounArena,
    noun: NounId,
    name: &'static str,
) -> Result<[NounId; N], CertificateNounError> {
    arena
        .as_tuple::<N>(noun)
        .map_err(|_| CertificateNounError::Shape(name))
}

fn expect_u64(
    arena: &NounArena,
    noun: NounId,
    field: &'static str,
) -> Result<u64, CertificateNounError> {
    arena
        .as_u64(noun)
        .map_err(|_| CertificateNounError::IntegerOutOfRange { field })
}

fn expect_len(
    arena: &NounArena,
    noun: NounId,
    field: &'static str,
    max: usize,
) -> Result<usize, CertificateNounError> {
    let len = usize::try_from(expect_u64(arena, noun, field)?)
        .map_err(|_| CertificateNounError::IntegerOutOfRange { field })?;
    if len > max {
        return Err(CertificateNounError::LimitExceeded(field));
    }
    Ok(len)
}

fn expect_i64(
    arena: &NounArena,
    noun: NounId,
    field: &'static str,
    limits: CertificateNounLimits,
) -> Result<i64, CertificateNounError> {
    let bytes = expect_declared_bytes(arena, noun, 8, field, limits)?;
    let arr: [u8; 8] = bytes
        .try_into()
        .map_err(|_| CertificateNounError::Shape(field))?;
    Ok(i64::from_le_bytes(arr))
}

fn expect_ext2(
    arena: &NounArena,
    noun: NounId,
    field: &'static str,
    limits: CertificateNounLimits,
) -> Result<[u64; 2], CertificateNounError> {
    let bytes = expect_declared_bytes(arena, noun, 16, field, limits)?;
    let c0 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let c1 = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    expect_goldilocks(c0, "ext2.c0")?;
    expect_goldilocks(c1, "ext2.c1")?;
    Ok([c0, c1])
}

fn expect_goldilocks(value: u64, field: &'static str) -> Result<(), CertificateNounError> {
    if value < GOLDILOCKS_MODULUS {
        Ok(())
    } else {
        Err(CertificateNounError::NonCanonicalField { field })
    }
}

fn expect_fixed_bytes<const N: usize>(
    arena: &NounArena,
    noun: NounId,
    tag: &'static str,
    limits: CertificateNounLimits,
) -> Result<[u8; N], CertificateNounError> {
    let bytes = expect_declared_bytes(arena, noun, N, tag, limits)?;
    bytes
        .try_into()
        .map_err(|_| CertificateNounError::Shape(tag))
}

fn expect_declared_bounded_bytes(
    arena: &NounArena,
    noun: NounId,
    min: usize,
    max: usize,
    tag: &'static str,
    limits: CertificateNounLimits,
) -> Result<Vec<u8>, CertificateNounError> {
    let fields = tuple::<2>(arena, noun, tag)?;
    let declared = usize::try_from(expect_u64(arena, fields[0], tag)?)
        .map_err(|_| CertificateNounError::IntegerOutOfRange { field: tag })?;
    if declared < min || declared > max {
        return Err(CertificateNounError::PackedLengthMismatch {
            tag,
            declared: max,
            actual: declared,
        });
    }
    if max > limits.max_atom_bytes {
        return Err(CertificateNounError::LimitExceeded("atom bytes"));
    }
    let actual_bits = arena
        .atom_bit_len(fields[1])
        .map_err(|_| CertificateNounError::Shape("expected atom bytes"))?;
    let actual = actual_bits.div_ceil(8);
    if actual > declared {
        return Err(CertificateNounError::PackedLengthMismatch {
            tag,
            declared,
            actual,
        });
    }
    if actual > limits.max_atom_bytes {
        return Err(CertificateNounError::LimitExceeded("atom bytes"));
    }
    let mut out = arena
        .as_atom_bytes_le(fields[1])
        .map_err(|_| CertificateNounError::Shape("expected atom bytes"))?;
    out.resize(declared, 0);
    Ok(out)
}

fn expect_declared_bytes(
    arena: &NounArena,
    noun: NounId,
    declared: usize,
    tag: &'static str,
    limits: CertificateNounLimits,
) -> Result<Vec<u8>, CertificateNounError> {
    if declared > limits.max_atom_bytes {
        return Err(CertificateNounError::LimitExceeded("atom bytes"));
    }
    let actual_bits = arena
        .atom_bit_len(noun)
        .map_err(|_| CertificateNounError::Shape("expected atom bytes"))?;
    let actual = actual_bits.div_ceil(8);
    if actual > declared {
        return Err(CertificateNounError::PackedLengthMismatch {
            tag,
            declared,
            actual,
        });
    }
    if actual > limits.max_atom_bytes {
        return Err(CertificateNounError::LimitExceeded("atom bytes"));
    }
    let mut out = arena
        .as_atom_bytes_le(noun)
        .map_err(|_| CertificateNounError::Shape("expected atom bytes"))?;
    out.resize(declared, 0);
    Ok(out)
}

fn expect_nil(
    arena: &NounArena,
    noun: NounId,
    field: &'static str,
) -> Result<(), CertificateNounError> {
    if is_nil(arena, noun) {
        Ok(())
    } else {
        Err(CertificateNounError::Shape(field))
    }
}

fn is_nil(arena: &NounArena, noun: NounId) -> bool {
    arena.as_u64(noun).is_ok_and(|v| v == 0)
}

// =========================================================================
// Canonical 28-Bucket Production Verifier Setup Enumerator
// (Exact parity with `ai-pow-jets/src/setup.rs:production_verifier_setup_buckets`)
// =========================================================================

/// One canonical production verifier setup bucket representative.
#[derive(Clone, Copy, Debug)]
pub struct VerifierSetupBucketShape {
    pub params: MatmulParams,
    pub hw: u32,
    pub e: usize,
    pub top_k: usize,
    pub dense: bool,
}

fn setup_pattern(len: u32) -> PearlPeriodicPattern {
    PearlPeriodicPattern {
        shape: [(1, len), (len, 1), (len, 1)],
    }
}

/// Predict the Layer-0 trace height of a reference MoE block at `(params, hw, e, top_k)` without
/// proving or synthesizing matrices. Exact parity with `ai_pow_jets::setup::reference_moe_trace_height`.
pub fn reference_moe_trace_height(
    params: &MatmulParams,
    hw: u32,
    e: usize,
    top_k: usize,
) -> Result<usize, String> {
    let m = params.m as usize;
    let n = params.n as usize;
    if e == 0 || !n.is_multiple_of(e) {
        return Err(format!("n={n} not divisible by e={e}"));
    }
    let n_e = n / e;
    let config = PearlMiningConfig {
        common_dim: params.k,
        rank: params.noise_rank as u16,
        mma_type: PEARL_MMA_INT7XINT7_TO_INT32,
        rows_pattern: setup_pattern(hw),
        cols_pattern: setup_pattern(hw),
        reserved: PearlMiningConfig::moe_trailer(e as u16, top_k as u16),
    };
    let topk: Vec<u32> = (0..m).map(|t| (t % e) as u32).collect();
    let routing = build_routing_data(&topk, m, top_k, e).map_err(|e| format!("routing: {e:?}"))?;
    let inner = config
        .rows_pattern
        .indices_with_offset_bounded(0, 4096)
        .map_err(|e| format!("inner: {e:?}"))?;
    let local_b = config
        .cols_pattern
        .indices_with_offset_bounded(0, 4096)
        .map_err(|e| format!("local_b: {e:?}"))?;
    pearl_moe_canonical_trace_height(params, &routing, 0, &inner, &local_b, n_e)
        .map_err(|e| format!("moe reference trace height: {e:?}"))
}

/// Enumerate the 14 canonical production `(trace_height, sx_bound)` geometry representatives
/// (expanding to 28 buckets across `Legacy` and `Hardened`).
///
/// Exact parity with `ai_pow_jets::setup::production_verifier_setup_buckets`.
pub fn production_verifier_setup_buckets() -> Vec<VerifierSetupBucketShape> {
    const E: usize = 2;
    const TOP_K: usize = 1;
    let mut by_bucket: BTreeMap<(usize, bool), VerifierSetupBucketShape> = BTreeMap::new();

    for &hw in &[8u32, 12, 16, 24, 32, 48, 64, 96, 128] {
        let mn = E as u32 * hw;
        for &r in &[32u32, 64, 128, 256, 512, 1024] {
            for &num_stripes in &[16u32, 32, 48, 64, 96, 128, 192, 256, 384, 512] {
                let k = num_stripes * r;
                let params = MatmulParams {
                    m: mn,
                    k,
                    n: mn,
                    noise_rank: r,
                    tile: hw,
                    spot_checks: 1,
                    difficulty_bits: 0,
                };
                if params.validate_prod_envelope().is_err() {
                    continue;
                }
                if let Ok(th) = reference_moe_trace_height(&params, hw, E, TOP_K) {
                    if th > AI_POW_MAX_TRACE_HEIGHT || params.noise_rank == 0 {
                        continue;
                    }
                    let sx_bound = ((params.k / params.noise_rank) as usize) <= STRIPE_MAX;
                    by_bucket
                        .entry((th, sx_bound))
                        .or_insert(VerifierSetupBucketShape {
                            params,
                            hw,
                            e: E,
                            top_k: TOP_K,
                            dense: false,
                        });
                }
            }
        }
    }

    // Dense representative covering `(2^13, false)` (`m=n=tile=6, k=2112, r=32`, 66 stripes > 64).
    let dense_params = MatmulParams {
        m: 6,
        k: 2112,
        n: 6,
        noise_rank: 32,
        tile: 6,
        spot_checks: 1,
        difficulty_bits: 0,
    };
    if dense_params.validate_prod_envelope().is_ok() {
        let dense_th = expected_layer0_rows_for_strip_schedule(
            &dense_params,
            &StripIndexSchedule {
                a_indices: (0..6).collect(),
                b_indices: (0..6).collect(),
            },
        )
        .map(|b| b.required_trace_len())
        .unwrap_or(0);
        if dense_th > 0 && dense_th <= AI_POW_MAX_TRACE_HEIGHT && dense_params.noise_rank > 0 {
            let sx_bound = ((dense_params.k / dense_params.noise_rank) as usize) <= STRIPE_MAX;
            by_bucket
                .entry((dense_th, sx_bound))
                .or_insert(VerifierSetupBucketShape {
                    params: dense_params,
                    hw: 0,
                    e: 0,
                    top_k: 0,
                    dense: true,
                });
        }
    }

    by_bucket.into_values().collect()
}

// =========================================================================
// Native `NounArena` Certificate Encoder (for tests & tooling)
// =========================================================================

fn digest_words_to_bytes(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, word) in words.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Encode an `AiProofNode` into a `NounArena`.
pub fn encode_proof_node(arena: &mut NounArena, node: &AiProofNode) -> NounId {
    match node {
        AiProofNode::Unit => {
            let t = arena.atom_u64(TAG_N);
            let z = arena.atom_u64(0);
            arena.cell(t, z)
        }
        AiProofNode::Bool(v) => {
            let t = arena.atom_u64(TAG_B);
            let b = arena.atom_u64(u64::from(*v));
            arena.cell(t, b)
        }
        AiProofNode::U64(v) => {
            let t = arena.atom_u64(TAG_U);
            let n = arena.atom_u64(*v);
            arena.cell(t, n)
        }
        AiProofNode::I64(v) => {
            let t = arena.atom_u64(TAG_I);
            let d = arena.atom_bytes_le(&v.to_le_bytes());
            arena.cell(t, d)
        }
        AiProofNode::Ext2(v) => {
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&v[0].to_le_bytes());
            buf[8..16].copy_from_slice(&v[1].to_le_bytes());
            let t = arena.atom_u64(TAG_EXT2);
            let d = arena.atom_bytes_le(&buf);
            arena.cell(t, d)
        }
        AiProofNode::Ext2s(vals) => {
            let mut buf = Vec::with_capacity(vals.len() * 16);
            for v in vals {
                buf.extend_from_slice(&v[0].to_le_bytes());
                buf.extend_from_slice(&v[1].to_le_bytes());
            }
            let t = arena.atom_u64(TAG_EXT2S);
            let l = arena.atom_u64(vals.len() as u64);
            let d = arena.atom_bytes_le(&buf);
            arena.tuple(&[t, l, d])
        }
        AiProofNode::Bytes(bytes) => {
            let t = arena.atom_u64(TAG_BYTES);
            let l = arena.atom_u64(bytes.len() as u64);
            let d = arena.atom_bytes_le(bytes);
            arena.tuple(&[t, l, d])
        }
        AiProofNode::U64s(vals) => {
            let mut buf = Vec::with_capacity(vals.len() * 8);
            for v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let t = arena.atom_u64(TAG_U64S);
            let l = arena.atom_u64(vals.len() as u64);
            let d = arena.atom_bytes_le(&buf);
            arena.tuple(&[t, l, d])
        }
        AiProofNode::I64s(vals) => {
            let mut buf = Vec::with_capacity(vals.len() * 8);
            for v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let t = arena.atom_u64(TAG_I64S);
            let l = arena.atom_u64(vals.len() as u64);
            let d = arena.atom_bytes_le(&buf);
            arena.tuple(&[t, l, d])
        }
        AiProofNode::Seq(items) => {
            let encoded: Vec<NounId> = items.iter().map(|i| encode_proof_node(arena, i)).collect();
            let list = arena.list(&encoded);
            let t = arena.atom_u64(TAG_SEQ);
            arena.cell(t, list)
        }
        AiProofNode::Map(entries) => {
            let pairs: Vec<NounId> = entries
                .iter()
                .map(|(k, v)| {
                    let kn = encode_proof_node(arena, k);
                    let vn = encode_proof_node(arena, v);
                    arena.cell(kn, vn)
                })
                .collect();
            let list = arena.list(&pairs);
            let t = arena.atom_u64(TAG_MAP);
            arena.cell(t, list)
        }
        AiProofNode::None => {
            let t = arena.atom_u64(TAG_NONE);
            let z = arena.atom_u64(0);
            arena.cell(t, z)
        }
        AiProofNode::Some(inner) => {
            let v = encode_proof_node(arena, inner);
            let t = arena.atom_u64(TAG_SOME);
            arena.cell(t, v)
        }
    }
}

/// Encode a Hoon `ai-pow-certificate` 7-tuple into a `NounArena`.
pub fn encode_ai_pow_certificate_noun(
    arena: &mut NounArena,
    zk_params: &ZkParams,
    found_idx: u32,
    trace_height: usize,
    commitments: &ZkPublicCommitments,
    pis: &CompositePublicInputs,
    certificate: &AiProofNode,
) -> NounId {
    let ver = arena.atom_u64(AI_POW_CERT_VERSION);
    let p_m = arena.atom_u64(u64::from(zk_params.m));
    let p_k = arena.atom_u64(u64::from(zk_params.k));
    let p_n = arena.atom_u64(u64::from(zk_params.n));
    let p_r = arena.atom_u64(u64::from(zk_params.noise_rank));
    let p_t = arena.atom_u64(u64::from(zk_params.tile));
    let p_d = arena.atom_u64(u64::from(zk_params.difficulty_bits));
    let params = arena.tuple(&[p_m, p_k, p_n, p_r, p_t, p_d]);

    let found = arena.atom_u64(u64::from(found_idx));
    let height = arena.atom_u64(trace_height as u64);

    let h_a = arena.atom_bytes_le(&commitments.h_a_chunk);
    let h_b = arena.atom_bytes_le(&commitments.h_b_chunk);
    let comm = arena.cell(h_a, h_b);

    let c0 = arena.atom_bytes_le(&(i64::from(pis.cumsum[0])).to_le_bytes());
    let c1 = arena.atom_bytes_le(&(i64::from(pis.cumsum[1])).to_le_bytes());
    let c2 = arena.atom_bytes_le(&(i64::from(pis.cumsum[2])).to_le_bytes());
    let c3 = arena.atom_bytes_le(&(i64::from(pis.cumsum[3])).to_le_bytes());
    let cumsum = arena.tuple(&[c0, c1, c2, c3]);

    let jp: Vec<NounId> = pis
        .jackpot
        .iter()
        .map(|&w| arena.atom_u64(u64::from(w)))
        .collect();
    let jackpot = arena.tuple(&jp);

    let pi_ha = arena.atom_bytes_le(&digest_words_to_bytes(&pis.hash_a));
    let pi_hb = arena.atom_bytes_le(&digest_words_to_bytes(&pis.hash_b));
    let pi_jk = arena.atom_bytes_le(&digest_words_to_bytes(&pis.job_key));
    let pi_ch = arena.atom_bytes_le(&digest_words_to_bytes(&pis.commitment_hash));
    let pi_hj = arena.atom_bytes_le(&digest_words_to_bytes(&pis.hash_jackpot));
    let public_inputs = arena.tuple(&[cumsum, jackpot, pi_ha, pi_hb, pi_jk, pi_ch, pi_hj]);

    let cert_node = encode_proof_node(arena, certificate);
    arena.tuple(&[ver, params, found, height, comm, public_inputs, cert_node])
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bucket_sweep_covers_all_14_geometries() {
        let buckets = production_verifier_setup_buckets();
        assert_eq!(buckets.len(), 14);
        let mut seen = std::collections::BTreeSet::new();
        for b in &buckets {
            let th = if b.dense {
                ai_pow::zk_bridge::pearl_dense_canonical_trace_height(&b.params, 0, 0)
                    .expect("dense th")
            } else {
                reference_moe_trace_height(&b.params, b.hw, b.e, b.top_k).expect("moe th")
            };
            let sx = ((b.params.k / b.params.noise_rank) as usize) <= STRIPE_MAX;
            assert!(seen.insert((th, sx)), "duplicate bucket ({th}, {sx})");
        }
        for log2 in 13u32..=19 {
            for sx in [false, true] {
                assert!(
                    seen.contains(&(1usize << log2, sx)),
                    "missing bucket (2^{log2}, {sx})"
                );
            }
        }
    }

    #[test]
    fn decode_rejects_malformed_truncated_and_trailing_nonce_bytes() {
        // Empty jam rejected.
        assert!(decode_ai_pow_pearl_merge_artifact_jam_with_rules(
            &[],
            CertificateNounLimits::default(),
            ProofRules::Hardened,
        )
        .is_err());

        // Oversized jam rejected before cue.
        let tiny_limits = CertificateNounLimits {
            max_jam_bytes: 4,
            ..CertificateNounLimits::default()
        };
        assert!(matches!(
            decode_ai_pow_pearl_merge_artifact_jam_with_rules(
                &[0u8; 8],
                tiny_limits,
                ProofRules::Hardened,
            ),
            Err(CertificateNounError::JammedLengthExceeded { .. })
        ));

        // Short / bad-magic dense and MoE nonces rejected.
        assert!(decode_pearl_merge_ai_pow_nonce_with_rules(b"AIP1", ProofRules::Hardened).is_err());
        assert!(
            decode_pearl_merge_ai_pow_nonce_with_rules(b"BAD!01234567890", ProofRules::Hardened)
                .is_err()
        );
        assert!(
            decode_pearl_merge_ai_pow_nonce_moe_with_rules(b"AIM1", ProofRules::Hardened).is_err()
        );
        assert!(decode_pearl_merge_ai_pow_nonce_moe_with_rules(
            b"BAD!01234567890",
            ProofRules::Hardened
        )
        .is_err());
    }

    #[test]
    fn certificate_noun_roundtrip_with_nested_proof_nodes() {
        let zk_params = ZkParams {
            m: 16,
            k: 512,
            n: 16,
            noise_rank: 32,
            tile: 8,
            difficulty_bits: 0,
        };
        let commitments = ZkPublicCommitments {
            h_a_chunk: [0x11; 32],
            h_b_chunk: [0x22; 32],
        };
        let mut pis = CompositePublicInputs::zero();
        pis.cumsum = [-1, 0, 42, -99999];
        pis.jackpot = core::array::from_fn(|i| i as u32 * 17);
        let node = AiProofNode::Seq(vec![
            AiProofNode::Unit,
            AiProofNode::Bool(true),
            AiProofNode::U64(12345),
            AiProofNode::I64(-777),
            AiProofNode::Ext2([1, GOLDILOCKS_MODULUS - 1]),
            AiProofNode::Bytes(vec![0, 1, 2, 0, 0]),
            AiProofNode::None,
            AiProofNode::Some(Box::new(AiProofNode::Map(vec![(
                AiProofNode::U64(1),
                AiProofNode::U64s(vec![10, 20, 30]),
            )]))),
        ]);

        let mut arena = NounArena::new();
        let cert_id = encode_ai_pow_certificate_noun(
            &mut arena,
            &zk_params,
            7,
            8192,
            &commitments,
            &pis,
            &node,
        );
        let decoded = decode_ai_pow_certificate_noun(
            &arena,
            cert_id,
            CertificateNounLimits::default(),
        )
        .expect("decode cert");
        assert_eq!(decoded.version, 1);
        assert_eq!(decoded.zk_params, zk_params);
        assert_eq!(decoded.found_idx, 7);
        assert_eq!(decoded.trace_height, 8192);
        assert_eq!(decoded.commitments, commitments);
        assert_eq!(decoded.public_inputs, pis);
        assert_eq!(decoded.certificate, node);
    }

    #[test]
    fn preflight_handles_high_offset_backreferences_followed_by_large_proof() {
        // Regression test for live mainnet block 202483:
        // When `commitments.h_a_chunk == public_inputs.hash_a` and
        // `commitments.h_b_chunk == public_inputs.hash_b` appear after a ~580-byte nonce,
        // canonical Nock `jam` emits multi-bit `11` backreferences at bit offsets > 4096
        // immediately before the large recursive STARK proof atom.
        let zk_params = ZkParams {
            m: 16,
            k: 512,
            n: 16,
            noise_rank: 32,
            tile: 8,
            difficulty_bits: 16,
        };
        let hash_a_bytes: [u8; 32] =
            core::array::from_fn(|i| 0xa1u8.wrapping_add((i as u8).wrapping_mul(7)));
        let hash_b_bytes: [u8; 32] =
            core::array::from_fn(|i| 0x5du8.wrapping_add((i as u8).wrapping_mul(11)));
        let commitments = ZkPublicCommitments {
            h_a_chunk: hash_a_bytes,
            h_b_chunk: hash_b_bytes,
        };
        let bytes_to_words = |b: &[u8; 32]| -> [u32; 8] {
            core::array::from_fn(|i| {
                u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
            })
        };
        let mut pis = CompositePublicInputs::zero();
        pis.cumsum = [-17, 42, -3, 999];
        pis.jackpot = core::array::from_fn(|i| (i as u32 + 1) * 13);
        pis.hash_a = bytes_to_words(&hash_a_bytes);
        pis.hash_b = bytes_to_words(&hash_b_bytes);
        pis.job_key = [0x1122_3344; 8];
        pis.commitment_hash = [0x5566_7788; 8];
        pis.hash_jackpot = [0x99aa_bbcc; 8];

        let big_proof: Vec<u8> = (0..16_384).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        let node = AiProofNode::Bytes(big_proof);

        let mut arena = NounArena::new();
        let tag = arena.atom_u64(TAG_AI_POW);
        // ~580-byte nonce places `commitments` at bit offset > 4600, triggering 13-bit backrefs.
        let fake_nonce: Vec<u8> = (0..581).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
        let nonce_len = arena.atom_u64(fake_nonce.len() as u64);
        let nonce_atom = arena.atom_bytes_le(&fake_nonce);
        let nonce_pair = arena.cell(nonce_len, nonce_atom);
        let cert_id = encode_ai_pow_certificate_noun(
            &mut arena,
            &zk_params,
            3,
            524_288,
            &commitments,
            &pis,
            &node,
        );
        let root = arena.tuple(&[tag, nonce_pair, cert_id]);
        let jammed = jam(&arena, root).expect("jam artifact");

        // Must pass preflight AND full canonical cue round-trip.
        let limits = CertificateNounLimits::default();
        preflight_ai_pow_artifact_jam(&jammed.bytes, limits).expect("preflight with backrefs");
        let (decoded_arena, decoded_root) =
            cue_reference_artifact_jam(&jammed.bytes, limits).expect("cue reference jam");
        let outer = tuple::<3>(&decoded_arena, decoded_root, "outer").expect("outer tuple");
        let decoded_cert = decode_ai_pow_certificate_noun(&decoded_arena, outer[2], limits)
            .expect("decode cert");
        assert_eq!(decoded_cert.commitments, commitments);
        assert_eq!(decoded_cert.public_inputs, pis);
        assert_eq!(decoded_cert.certificate, node);

        // Root self-backref (`11` + `1` => backref to offset 0 at node_start 0) must fail.
        assert!(preflight_ai_pow_artifact_jam(&[0b0000_0111], limits).is_err());
        // Truncated backref payload (`11` + `001` len=2, missing 2 payload bits) must fail.
        assert!(preflight_ai_pow_artifact_jam(&[0b0001_0011], limits).is_err());
    }
}
