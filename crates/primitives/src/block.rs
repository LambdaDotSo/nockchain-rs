//! Nockchain v0 & v1 block (`page` / `local-page`), `pow` (ZK & AI), coinbase splits,
//! exact `block-commitment`, `block-id`, `proof-to-pow`, and `compute-size-without-txs`.

use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::belt::{Belt, FieldError};
use crate::constants::{
    AI_POW_MAX_ARTIFACT_JAM_BYTES, AI_POW_MAX_ATOM_BYTES, AI_POW_MAX_COMPACT_CERT_BYTES,
    MAX_BLOCK_ID_SIZE_BITS, MAX_ZK_PROOF_SIZE_BITS,
};
use crate::jam::{blake3_jam, cue_with_budget, jam, CueBudget, JamError};
use crate::noun::{NounArena, NounError, NounId, DEFAULT_MAX_LOGICAL_NODES};
use crate::tip5::{hash_leaf_belt, hash_pair, hash_varlen, Digest, Tip5Sponge};
use crate::tx::{tas, BigNum, LockV0, NoteName, Source, TxError};
use crate::zoon::{decode_zmap_tap, decode_zset_tap, OrderedKey, ZTree, ZoonError};

pub const TAS_AI_POW: u64 = tas(b"ai-pow");
pub const TAS_BYTES: u64 = tas(b"bytes");
pub const TAS_PUZZLE: u64 = tas(b"puzzle");
pub const TAS_HEIGHTS: u64 = tas(b"heights");
pub const TAS_M_ROOT: u64 = tas(b"m-root");
pub const TAS_TERMS: u64 = tas(b"terms");
pub const TAS_POLY: u64 = tas(b"poly");
pub const TAS_EVALS: u64 = tas(b"evals");
pub const TAS_COMP_M: u64 = tas(b"comp-m");
pub const TAS_CODEWORD: u64 = tas(b"codeword");
pub const TAS_M_PATH: u64 = tas(b"m-path");
pub const TAS_M_MPATH: u64 = tas(b"m-mpath"); // CRITICAL: double 'm' in four.hoon:213!
pub const TAS_M_PATHBF: u64 = tas(b"m-pathbf");
pub const TAS_ZKBLK_V3: u64 = tas(b"zkblk-v3");
pub const TAS_ZKBLK_V5: u64 = tas(b"zkblk-v5");
pub const TAS_ZKPOW_V3: u64 = tas(b"zkpow-v3");
pub const TAS_ZKPOW_V5: u64 = tas(b"zkpow-v5");

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BlockError {
    #[error("noun error: {0}")]
    Noun(#[from] NounError),
    #[error("jam error: {0}")]
    Jam(#[from] JamError),
    #[error("zoon error: {0}")]
    Zoon(#[from] ZoonError),
    #[error("field error: {0}")]
    Field(#[from] FieldError),
    #[error("tx error: {0}")]
    Tx(#[from] TxError),
    #[error("malformed block/proof: {0}")]
    Malformed(&'static str),
}

/// Which PoW puzzle produced a block.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum PuzzleKind {
    Zk,
    Ai,
}

/// Raw packed array (`bpoly` / `fpoly`) with `step` (`1` for bpoly, `3` for fpoly), `len`, and `dat`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedArray {
    pub step: u64,
    pub len: u64,
    pub dat_le: Vec<u8>,
}

impl PackedArray {
    pub fn decode_noun(arena: &NounArena, id: NounId, step: u64) -> Result<Self, BlockError> {
        let (len_id, dat_id) = arena.as_cell(id)?;
        let len = arena.as_u64(len_id)?;
        let dat_le = arena.as_atom_bytes_le(dat_id)?;
        Ok(Self { step, len, dat_le })
    }

    /// Unpack `PackedArray` elements matching Hoon `bpoly-to-list` (`one.hoon:1104-1109`):
    /// requires `len != 0`, rips all 64-bit words from `dat_le`, and drops the top sentinel word
    /// (`(snip (rip 6 dat.bp))`, returning `[]` when `dat == 0`).
    pub fn to_belts(&self) -> Result<Vec<Belt>, BlockError> {
        if self.len == 0 {
            return Err(BlockError::Malformed("packed array len must be non-zero"));
        }
        if self.dat_le.is_empty() {
            return Ok(Vec::new());
        }
        let num_words = self.dat_le.len().div_ceil(8);
        let count = num_words - 1;
        if count > 2_000_000 {
            return Err(BlockError::Malformed("packed array exceeds limit"));
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let start = i * 8;
            let mut buf = [0u8; 8];
            let avail = (self.dat_le.len() - start).min(8);
            buf[..avail].copy_from_slice(&self.dat_le[start..start + avail]);
            out.push(Belt::new(u64::from_le_bytes(buf))?);
        }
        Ok(out)
    }

    /// Canonical `cank` check (`one.hoon:492-497`): exact top sentinel bit `1 << (64 * step * len)`.
    pub fn is_canonical_cank(&self) -> bool {
        let Some(total_words) = self.step.checked_mul(self.len) else {
            return false;
        };
        let Some(expected_bits) = total_words.checked_mul(64).and_then(|b| b.checked_add(1)) else {
            return false;
        };
        let Some(&last) = self.dat_le.last() else {
            return false;
        };
        let actual_bits = ((self.dat_le.len() - 1) as u64) * 8 + (8 - last.leading_zeros() as u64);
        actual_bits == expected_bits
    }

    /// Canonical `bpcan` check (`one.hoon:1023-1033`): no trailing zero belts (unless `len == 1`).
    pub fn is_canonical_bpcan(&self) -> Result<bool, BlockError> {
        if self.step != 1 || !self.is_canonical_cank() || self.len == 0 {
            return Ok(false);
        }
        let belts = self.to_belts()?;
        if belts.len() == 1 {
            return Ok(true);
        }
        Ok(!belts.last().map(|b| b.is_zero()).unwrap_or(true))
    }

    /// Exact `hashable-mary` Tip5 digest (`three.hoon:367-419`):
    /// `hash_hashable([leaf+step, leaf+len, hash+hash_varlen(all_belts)])`.
    pub fn hash_mary(&self) -> Result<Digest, BlockError> {
        let belts = self.to_belts()?;
        let data_h = hash_varlen(&belts);
        Ok(hash_pair(
            hash_leaf_belt(Belt::new(self.step)?),
            hash_pair(hash_leaf_belt(Belt::new(self.len)?), data_h),
        ))
    }
}

/// Decoded header-level ZK-PoW proof object for `hash-proof-for-block`, `proof-to-pow`,
/// `check-pow-puzzle`, and `bpcan`.
#[derive(Clone, Debug)]
pub struct ZkProofSummary {
    pub version: u64,
    pub puzzle_commitment: Digest,
    pub puzzle_nonce: Digest,
    pub puzzle_len: u64,
    /// Exact `hash-proof-for-block(proof)` used in `block-id`.
    pub block_proof_digest: Digest,
    /// Exact `proof-to-pow(proof)` atom compared against `target`.
    pub pow_atom: BigUint,
    /// Whether every `%poly` object satisfies `bpcan` (required `height >= 112_500`).
    pub all_polys_canonical: bool,
    /// Whether every packed array (`%codeword`, `%evals`, `%terms`, `%poly`, `%m-path`, `%m-pathbf`)
    /// satisfies `cank` (`one.hoon:492-497`, required in hardened `v3`/`v5` proofs `>= 119_400`).
    pub all_arrays_cank: bool,
    /// Whether every `noun-digest` across all `proof-data` objects satisfies `proof-digest-based`
    /// (`< PRIME` on all 5 limbs, `four.hoon:75-104`, required in hardened `v3`/`v5` proofs `>= 119_400`).
    pub all_objects_based: bool,
    /// Raw jammed bytes of the proof (passed verbatim to the full STARK verifier!).
    pub raw_jam: Vec<u8>,
}

/// Check Hoon `+$ noun-digest [belt belt belt belt belt]` where `+$ belt @` (`one.hoon:13`):
/// a 5-atom right-nested tuple `[a b c d e]` (does not fail on `>= PRIME` inside `soft` molds).
/// Returns `Ok(true)` if all 5 atoms are `< PRIME` (`proof-digest-based` in `four.hoon:75-80`),
/// or `Ok(false)` if any atom is `>= PRIME`.
fn check_digest_mold(arena: &NounArena, id: NounId) -> Result<bool, BlockError> {
    let elems = arena.as_tuple::<5>(id)?;
    if !elems.iter().all(|&e| arena.is_atom(e)) {
        return Err(BlockError::Malformed("ZK proof digest element must be an atom"));
    }
    Ok(elems.iter().all(|&e| arena.as_belt(e).is_ok()))
}

/// Check Hoon `+$ bpoly`/`+$ fpoly` `[len=@ dat=@ux]` mold without failing on `len >= 2^64`.
/// Returns `Some(PackedArray)` when `len` fits in `u64`, or `None` when `len >= 2^64` (valid
/// under the Hoon `@` mold, fails `cank`/`bpcan`).
fn decode_packed_array_mold(
    arena: &NounArena,
    id: NounId,
    step: u64,
) -> Result<Option<PackedArray>, BlockError> {
    let (len_id, dat_id) = arena.as_cell(id)?;
    if !arena.is_atom(len_id) || !arena.is_atom(dat_id) {
        return Err(BlockError::Malformed("ZK packed array fields must be atoms"));
    }
    let Ok(len) = arena.as_u64(len_id) else {
        return Ok(None);
    };
    let dat_le = arena.as_atom_bytes_le(dat_id)?;
    Ok(Some(PackedArray { step, len, dat_le }))
}

/// Validate a `proof-data` object against `four.hoon:11-22` without computing Tip5 hashes
/// (used for `v5` trailing objects `objects[1..]` whose hashes do not enter `block-id`,
/// while accurately enforcing Hoon's `((soft form:proof) u.pow.pag)` mold, `bpcan`, `cank`,
/// and `proof-digest-based`).
fn validate_proof_object_mold(
    arena: &NounArena,
    obj_id: NounId,
) -> Result<(bool, bool, bool), BlockError> {
    let (tag_id, body_id) = arena.as_cell(obj_id)?;
    let tag = arena.as_u64(tag_id)?;
    let mut poly_canonical = true;
    let mut array_cank = true;
    let mut objects_based = true;
    match tag {
        TAS_M_ROOT => {
            objects_based &= check_digest_mold(arena, body_id)?;
        }
        TAS_PUZZLE => {
            let [c_id, n_id, len_id, _p_id] = arena.as_tuple::<4>(body_id)?;
            objects_based &= check_digest_mold(arena, c_id)?;
            objects_based &= check_digest_mold(arena, n_id)?;
            if !arena.is_atom(len_id) {
                return Err(BlockError::Malformed("ZK %puzzle len must be an atom"));
            }
        }
        TAS_COMP_M => {
            let (root_id, num_id) = arena.as_cell(body_id)?;
            objects_based &= check_digest_mold(arena, root_id)?;
            if !arena.is_atom(num_id) {
                return Err(BlockError::Malformed("ZK %comp-m num must be an atom"));
            }
        }
        TAS_HEIGHTS => {
            let heights = arena.as_list(body_id, 4_096)?;
            for hid in heights {
                if !arena.is_atom(hid) {
                    return Err(BlockError::Malformed("ZK %heights entry must be an atom"));
                }
            }
        }
        TAS_CODEWORD | TAS_EVALS => {
            array_cank = decode_packed_array_mold(arena, body_id, 3)?
                .is_some_and(|fp| fp.is_canonical_cank());
        }
        TAS_TERMS => {
            array_cank = decode_packed_array_mold(arena, body_id, 1)?
                .is_some_and(|bp| bp.is_canonical_cank());
        }
        TAS_POLY => {
            if let Some(bp) = decode_packed_array_mold(arena, body_id, 1)? {
                array_cank = bp.is_canonical_cank();
                poly_canonical = bp.is_canonical_bpcan().unwrap_or(false);
            } else {
                array_cank = false;
                poly_canonical = false;
            }
        }
        TAS_M_PATHBF => {
            let (leaf_id, path_id) = arena.as_cell(body_id)?;
            array_cank = decode_packed_array_mold(arena, leaf_id, 1)?
                .is_some_and(|bp| bp.is_canonical_cank());
            let path_ids = arena.as_list(path_id, 64)?;
            for pid in path_ids {
                objects_based &= check_digest_mold(arena, pid)?;
            }
        }
        TAS_M_PATH => {
            let (leaf_id, path_id) = arena.as_cell(body_id)?;
            array_cank = decode_packed_array_mold(arena, leaf_id, 3)?
                .is_some_and(|fp| fp.is_canonical_cank());
            let path_ids = arena.as_list(path_id, 64)?;
            for pid in path_ids {
                objects_based &= check_digest_mold(arena, pid)?;
            }
        }
        _ => return Err(BlockError::Malformed("unknown ZK proof-data tag")),
    }
    Ok((poly_canonical, array_cank, objects_based))
}

/// Hash a list of digests `[%list (turn ds |=(d hash+d))]` (`hashable-noun-digests:tip5`).
fn hash_noun_digests_list(digests: &[Digest]) -> Result<Digest, BlockError> {
    let mut tmp = NounArena::new();
    let ids: Vec<NounId> = digests.iter().map(|d| tmp.encode_digest(d)).collect();
    let list_n = tmp.list(&ids);
    Ok(tmp.hash_noun_varlen(list_n, DEFAULT_MAX_LOGICAL_NODES)?)
}

/// Exact `hash-proof-data` (`hoon/common/ztd/four.hoon:193-220`).
fn hash_proof_object(arena: &NounArena, obj_id: NounId) -> Result<(Digest, bool, bool), BlockError> {
    let (tag_id, body_id) = arena.as_cell(obj_id)?;
    let tag = arena.as_u64(tag_id)?;
    let mut poly_canonical = true;
    let mut array_cank = true;
    let digest = match tag {
        TAS_M_ROOT => {
            let root = arena.as_digest(body_id)?;
            hash_pair(hash_leaf_belt(Belt::from_reduced(TAS_M_ROOT)), root)
        }
        TAS_PUZZLE => {
            let [c_id, n_id, len_id, p_id] = arena.as_tuple::<4>(body_id)?;
            let c = arena.as_digest(c_id)?;
            let n = arena.as_digest(n_id)?;
            let len = arena.as_u64(len_id)?;
            let p_h = arena.hash_noun_varlen(p_id, DEFAULT_MAX_LOGICAL_NODES)?;
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_PUZZLE)),
                hash_pair(
                    c,
                    hash_pair(n, hash_pair(hash_leaf_belt(Belt::new(len)?), p_h)),
                ),
            )
        }
        TAS_COMP_M => {
            let (root_id, num_id) = arena.as_cell(body_id)?;
            let root = arena.as_digest(root_id)?;
            let num = arena.as_u64(num_id)?;
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_COMP_M)),
                hash_pair(root, hash_leaf_belt(Belt::new(num)?)),
            )
        }
        TAS_HEIGHTS => {
            let heights = arena.as_list(body_id, 4_096)?;
            for hid in heights {
                if !arena.is_atom(hid) {
                    return Err(BlockError::Malformed("ZK %heights entry must be an atom"));
                }
            }
            let h_h = arena.hash_noun_varlen(body_id, DEFAULT_MAX_LOGICAL_NODES)?;
            hash_pair(hash_leaf_belt(Belt::from_reduced(TAS_HEIGHTS)), h_h)
        }
        TAS_CODEWORD => {
            let fp = PackedArray::decode_noun(arena, body_id, 3)?;
            array_cank = fp.is_canonical_cank();
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_CODEWORD)),
                fp.hash_mary()?,
            )
        }
        TAS_EVALS => {
            let fp = PackedArray::decode_noun(arena, body_id, 3)?;
            array_cank = fp.is_canonical_cank();
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_EVALS)),
                fp.hash_mary()?,
            )
        }
        TAS_TERMS => {
            let bp = PackedArray::decode_noun(arena, body_id, 1)?;
            array_cank = bp.is_canonical_cank();
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_TERMS)),
                bp.hash_mary()?,
            )
        }
        TAS_POLY => {
            let bp = PackedArray::decode_noun(arena, body_id, 1)?;
            array_cank = bp.is_canonical_cank();
            poly_canonical = bp.is_canonical_bpcan()?;
            hash_pair(hash_leaf_belt(Belt::from_reduced(TAS_POLY)), bp.hash_mary()?)
        }
        TAS_M_PATHBF => {
            let (leaf_id, path_id) = arena.as_cell(body_id)?;
            let bp = PackedArray::decode_noun(arena, leaf_id, 1)?;
            array_cank = bp.is_canonical_cank();
            let path_ids = arena.as_list(path_id, 64)?;
            let mut path = Vec::with_capacity(path_ids.len());
            for pid in path_ids {
                path.push(arena.as_digest(pid)?);
            }
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_M_PATHBF)),
                hash_pair(bp.hash_mary()?, hash_noun_digests_list(&path)?),
            )
        }
        TAS_M_PATH => {
            let (leaf_id, path_id) = arena.as_cell(body_id)?;
            let fp = PackedArray::decode_noun(arena, leaf_id, 3)?;
            array_cank = fp.is_canonical_cank();
            let path_ids = arena.as_list(path_id, 64)?;
            let mut path = Vec::with_capacity(path_ids.len());
            for pid in path_ids {
                path.push(arena.as_digest(pid)?);
            }
            // CRITICAL: four.hoon:213 uses %m-mpath (double 'm')!
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_M_MPATH)),
                hash_pair(fp.hash_mary()?, hash_noun_digests_list(&path)?),
            )
        }
        _ => return Err(BlockError::Malformed("unknown ZK proof-data tag")),
    };
    Ok((digest, poly_canonical, array_cank))
}

fn absorb_proof_digests(digests: &[Digest]) -> Digest {
    let mut sponge = Tip5Sponge::new_variable();
    for d in digests {
        sponge.absorb(&d.0);
    }
    sponge.digest()
}

impl ZkProofSummary {
    pub fn decode_noun(arena: &NounArena, id: NounId, raw_jam: Vec<u8>) -> Result<Self, BlockError> {
        let [ver_id, objs_id, hashes_id, read_idx_id] = arena.as_tuple::<4>(id)?;
        let version = arena.as_u64(ver_id)?;
        if !matches!(version, 0 | 1 | 2 | 3 | 5) {
            return Err(BlockError::Malformed("unsupported ZK proof version"));
        }
        // `read-index=@` in `four.hoon:34..58`; any atom satisfies the mold, while v3 hashes it as a Belt.
        if !arena.is_atom(read_idx_id) {
            return Err(BlockError::Malformed("ZK proof read_index must be an atom"));
        }
        // `hashes=(list noun-digest:tip5)` in `four.hoon:33..58` is mold-checked for ALL versions
        // so `((soft form:proof) u.pow.pag)` matches `tx-engine-1.hoon:308-311`.
        let hash_ids = arena.as_list(hashes_id, 4_096)?;
        for &hid in &hash_ids {
            check_digest_mold(arena, hid)?;
        }

        let obj_ids = arena.as_list(objs_id, 4_096)?;
        if obj_ids.is_empty() {
            return Err(BlockError::Malformed("ZK proof has empty objects list"));
        }

        // Object 0 must be [%puzzle commitment nonce len p].
        let (p_tag, p_body) = arena.as_cell(obj_ids[0])?;
        if arena.as_u64(p_tag)? != TAS_PUZZLE {
            return Err(BlockError::Malformed("ZK proof object[0] must be %puzzle"));
        }
        let [c_id, n_id, len_id, _] = arena.as_tuple::<4>(p_body)?;
        let puzzle_commitment = arena.as_digest(c_id)?;
        let puzzle_nonce = arena.as_digest(n_id)?;
        let puzzle_len = arena.as_u64(len_id)?;

        // For v5, block-id and pow only depend on object 0, but we validate the full `proof-data`
        // mold (`((soft form:proof) u.pow.pag)`), `bpcan`, `cank`, and `proof-digest-based` across
        // all objects.
        let mut all_polys_canonical = true;
        let mut all_arrays_cank = true;
        let mut all_objects_based = true;
        let mut obj_digests = Vec::with_capacity(if version == 5 { 1 } else { obj_ids.len() });

        if version == 5 {
            let (d0, poly_ok, cank_ok) = hash_proof_object(arena, obj_ids[0])?;
            all_polys_canonical &= poly_ok;
            all_arrays_cank &= cank_ok;
            obj_digests.push(d0);
            for &oid in &obj_ids[1..] {
                let (poly_ok, cank_ok, based_ok) = validate_proof_object_mold(arena, oid)?;
                all_polys_canonical &= poly_ok;
                all_arrays_cank &= cank_ok;
                all_objects_based &= based_ok;
            }
        } else {
            for &oid in &obj_ids {
                let (d, poly_ok, cank_ok) = hash_proof_object(arena, oid)?;
                all_polys_canonical &= poly_ok;
                all_arrays_cank &= cank_ok;
                obj_digests.push(d);
            }
        }

        // Compute `proof-to-pow` (`four.hoon:109-128`).
        let pow_prefix_len = if version == 5 { 1 } else { 7.min(obj_digests.len()) };
        let raw_pow = absorb_proof_digests(&obj_digests[..pow_prefix_len]);
        let pow_digest = match version {
            3 => hash_pair(hash_leaf_belt(Belt::from_reduced(TAS_ZKPOW_V3)), raw_pow),
            5 => hash_pair(hash_leaf_belt(Belt::from_reduced(TAS_ZKPOW_V5)), raw_pow),
            _ => raw_pow,
        };
        let pow_atom = pow_digest.to_atom();

        // Compute `hash-proof-for-block` (`four.hoon:148-167`).
        let block_proof_digest = if version == 5 {
            hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_ZKBLK_V5)),
                hash_pair(hash_leaf_belt(Belt::from_reduced(5)), raw_pow),
            )
        } else {
            let full_digest = absorb_proof_digests(&obj_digests);
            if version == 3 {
                let read_index = arena.as_u64(read_idx_id)?;
                let mut hashes = Vec::with_capacity(hash_ids.len());
                for hid in hash_ids {
                    hashes.push(arena.as_digest(hid)?);
                }
                let hashes_h = hash_noun_digests_list(&hashes)?;
                hash_pair(
                    hash_leaf_belt(Belt::from_reduced(TAS_ZKBLK_V3)),
                    hash_pair(
                        hash_leaf_belt(Belt::from_reduced(3)),
                        hash_pair(
                            full_digest,
                            hash_pair(hashes_h, hash_leaf_belt(Belt::new(read_index)?)),
                        ),
                    ),
                )
            } else {
                full_digest
            }
        };

        Ok(Self {
            version,
            puzzle_commitment,
            puzzle_nonce,
            puzzle_len,
            block_proof_digest,
            pow_atom,
            all_polys_canonical,
            all_arrays_cank,
            all_objects_based,
            raw_jam,
        })
    }
}

/// Raw AI-PoW artifact `[%ai-pow nonce cert]` with precomputed jam bytes & bit-size.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AiPowArtifactRaw {
    /// Canonical jammed bytes of `[%ai-pow nonce cert]`.
    pub raw_jam: Vec<u8>,
    /// Exact bit length `(met 0 (jam u.pow))`.
    pub jam_bit_len: u64,
    /// Whether `ai-pow-artifact-resource-ok` passes.
    pub resource_ok: bool,
}

impl AiPowArtifactRaw {
    pub fn from_noun(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        let out = jam(arena, id)?;
        let resource_ok = check_ai_pow_resource_ok(arena, id);
        Ok(Self {
            raw_jam: out.bytes,
            jam_bit_len: out.bit_len as u64,
            resource_ok,
        })
    }

    /// Exact `hash-belts-list(rip 5 (jam u.pow))` (`tx-engine-1.hoon:306`), streamed directly
    /// into a stack Tip5 sponge with zero heap allocation.
    pub fn rip5_hash(&self) -> Digest {
        crate::tip5::hash_varlen_iter(self.raw_jam.chunks(4).map(|chunk| {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            Belt::from_reduced(u32::from_le_bytes(buf) as u64)
        }))
    }
}

/// Exact `ai-pow-artifact-resource-ok` (`tx-engine-1.hoon:90-119`):
/// - `root` is `[%ai-pow [nonce=[len=@ud data=@] cert=ai-pow-certificate-envelope]]`
/// - `nonce`: `len > 0`, `met3(data) <= len <= AI_POW_MAX_ATOM_BYTES` (`1_048_576`)
/// - `cert`: `[version=@ud params=[m k n noise-rank tile diff] found-idx=@ud trace-height=@ud commitments=* public-inputs=* inner-cert]`
/// - `inner-cert`: `[%bytes len=@ud data=@]` with `met3(data) <= len < AI_POW_MAX_COMPACT_CERT_BYTES` (`150_000`).
///
/// Full structural decoding and node/depth limits belong to the AI-PoW verifier (`CertificateNounLimits`),
/// not `resource_ok`, so `block-id` and `compute-size-without-txs` match `tx-engine-1.hoon` identically.
fn check_ai_pow_resource_ok(arena: &NounArena, root: NounId) -> bool {
    // 1. Validate `[%ai-pow [nonce cert]]` envelope (`tx-engine-1.hoon:67-79, 105-119`).
    let Ok((tag_id, body_id)) = arena.as_cell(root) else {
        return false;
    };
    if arena.as_u64(tag_id) != Ok(TAS_AI_POW) {
        return false;
    }
    let Ok((nonce_id, cert_id)) = arena.as_cell(body_id) else {
        return false;
    };

    // Validate `nonce = [len=@ud data=@]`:
    // `(gth len.nonce 0)`, `(lte (met 3 data.nonce) len.nonce)`, `(lte len.nonce 1_048_576)`.
    let Ok((nonce_len_id, nonce_data_id)) = arena.as_cell(nonce_id) else {
        return false;
    };
    let Ok(nonce_len) = arena.as_u64(nonce_len_id) else {
        return false;
    };
    let Ok(nonce_data_bits) = arena.atom_bit_len(nonce_data_id) else {
        return false;
    };
    let nonce_data_bytes = nonce_data_bits.div_ceil(8) as u64;
    if nonce_len == 0
        || nonce_data_bytes > nonce_len
        || nonce_len > AI_POW_MAX_ATOM_BYTES as u64
    {
        return false;
    }

    // Validate `ai-pow-certificate-envelope`:
    // `[version=@ud params=[6 atoms] found-idx=@ud trace-height=@ud commitments=* public-inputs=* inner-cert]`
    let Ok([ver_id, params_id, found_idx_id, trace_height_id, _commitments_id, _public_inputs_id, inner_cert_id]) =
        arena.as_tuple::<7>(cert_id)
    else {
        return false;
    };
    if !arena.is_atom(ver_id)
        || !arena.is_atom(found_idx_id)
        || !arena.is_atom(trace_height_id)
    {
        return false;
    }
    let Ok(params) = arena.as_tuple::<6>(params_id) else {
        return false;
    };
    if !params.iter().all(|&p| arena.is_atom(p)) {
        return false;
    }

    // Validate `ai-pow-compact-certificate-ok` (`tx-engine-1.hoon:95-103`):
    // `inner-cert` must be `[%bytes len=@ud data=@]` with `(lte (met 3 data) len)` and `(lth len 150_000)`.
    let Ok([bytes_tag_id, cert_len_id, cert_data_id]) = arena.as_tuple::<3>(inner_cert_id) else {
        return false;
    };
    if arena.as_u64(bytes_tag_id) != Ok(TAS_BYTES) {
        return false;
    }
    let Ok(cert_len) = arena.as_u64(cert_len_id) else {
        return false;
    };
    let Ok(cert_data_bits) = arena.atom_bit_len(cert_data_id) else {
        return false;
    };
    let cert_data_bytes = cert_data_bits.div_ceil(8) as u64;
    cert_data_bytes <= cert_len && cert_len < AI_POW_MAX_COMPACT_CERT_BYTES as u64
}

/// Decoded `pow` field of a block page.
#[derive(Clone, Debug)]
pub enum PowArtifact {
    Zk(ZkProofSummary),
    /// Non-`%ai-pow` PoW noun that fails `((soft form:proof) u.pow.pag)` (`tx-engine-1.hoon:308-310`).
    /// Preserved so `Page::compute_digest()` produces the exact Hoon fallback `[leaf+~ leaf+0]`,
    /// while consensus PoW verification always rejects it.
    InvalidZk { raw_jam: Vec<u8> },
    Ai(AiPowArtifactRaw),
}

impl PowArtifact {
    pub fn puzzle_kind(&self) -> PuzzleKind {
        match self {
            Self::Zk(_) | Self::InvalidZk { .. } => PuzzleKind::Zk,
            Self::Ai(_) => PuzzleKind::Ai,
        }
    }

    /// Canonical jammed bytes of the PoW artifact (ZK STARK proof or `[%ai-pow nonce cert]`).
    pub fn raw_jam(&self) -> &[u8] {
        match self {
            Self::Zk(zk) => &zk.raw_jam,
            Self::InvalidZk { raw_jam } => raw_jam,
            Self::Ai(ai) => &ai.raw_jam,
        }
    }

    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        let is_ai_pow = arena
            .as_cell(id)
            .ok()
            .is_some_and(|(head, _)| arena.is_atom(head) && arena.as_u64(head) == Ok(TAS_AI_POW));
        if is_ai_pow {
            Ok(Self::Ai(AiPowArtifactRaw::from_noun(arena, id)?))
        } else {
            let raw_jam = jam(arena, id)?.bytes;
            match ZkProofSummary::decode_noun(arena, id, raw_jam.clone()) {
                Ok(zk) => Ok(Self::Zk(zk)),
                Err(_) => Ok(Self::InvalidZk { raw_jam }),
            }
        }
    }

    pub fn decode_jam(bytes: &[u8]) -> Result<Self, BlockError> {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, bytes, CueBudget::DEFAULT_WIRE, false)?;
        Self::decode_noun(&arena, root)
    }

    /// Hashable head of `hashable-digest` (`tx-engine-1.hoon:303-311`).
    pub fn hash_for_block_id(&self) -> Digest {
        match self {
            Self::Zk(zk) => hash_pair(hash_leaf_belt(Belt::ZERO), zk.block_proof_digest),
            Self::InvalidZk { .. } => {
                hash_pair(hash_leaf_belt(Belt::ZERO), hash_leaf_belt(Belt::ZERO))
            }
            Self::Ai(ai) => {
                let tag_h = hash_leaf_belt(Belt::from_reduced(TAS_AI_POW));
                if ai.resource_ok {
                    hash_pair(tag_h, ai.rip5_hash())
                } else {
                    hash_pair(tag_h, hash_leaf_belt(Belt::ZERO))
                }
            }
        }
    }

    /// Size in bits charged to `compute-size-without-txs` (`tx-engine-1.hoon:121-129, 331-347`).
    ///
    /// When `resource_ok == false` or `jam_bit_len > ai-pow-max-artifact-jam-size`, returns
    /// `4_194_304 * 8` (`ai-pow-max-artifact-jam-size`) matching Hoon bit-for-bit!
    pub fn size_bits(&self) -> u64 {
        match self {
            Self::Zk(_) | Self::InvalidZk { .. } => MAX_ZK_PROOF_SIZE_BITS,
            Self::Ai(ai) => {
                let max_bits = (AI_POW_MAX_ARTIFACT_JAM_BYTES as u64) * 8;
                if !ai.resource_ok || ai.jam_bit_len > max_bits {
                    max_bits
                } else {
                    ai.jam_bit_len
                }
            }
        }
    }
}

/// Untagged coinbase split (v0: `(z-map sig coins)`, v1: `(z-map hash coins)`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoinbaseSplit {
    V0(Vec<(LockV0, u64)>),
    V1(Vec<(Digest, u64)>),
}

impl CoinbaseSplit {
    pub fn decode_v0(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        let pairs = decode_zmap_tap(arena, id, 16)?;
        let mut out = Vec::with_capacity(pairs.len());
        for (sig_id, coins_id) in pairs {
            out.push((
                LockV0::decode_noun(arena, sig_id)?,
                arena.as_belt(coins_id)?.as_u64(),
            ));
        }
        Ok(Self::V0(out))
    }

    pub fn decode_v1(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        let pairs = decode_zmap_tap(arena, id, 16)?;
        let mut out = Vec::with_capacity(pairs.len());
        for (h_id, coins_id) in pairs {
            out.push((arena.as_digest(h_id)?, arena.as_belt(coins_id)?.as_u64()));
        }
        Ok(Self::V1(out))
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, BlockError> {
        match self {
            Self::V0(entries) => {
                let mut tree = ZTree::Empty;
                for (sig, coins) in entries {
                    let k_n = sig.encode_noun(arena)?;
                    let ok = OrderedKey::from_noun(arena, k_n)?;
                    (tree, _) = tree.insert(arena, ok, (sig.clone(), *coins));
                }
                let out = tree.try_encode_noun(arena, &mut |a, (sig, coins)| {
                    let kn = sig.encode_noun(a)?;
                    let cn = a.atom_u64(*coins);
                    Ok::<NounId, TxError>(a.cell(kn, cn))
                })?;
                Ok(out)
            }
            Self::V1(entries) => {
                let mut tree = ZTree::Empty;
                for (h, coins) in entries {
                    let k_n = arena.encode_digest(h);
                    let ok = OrderedKey::from_digest(k_n, h);
                    (tree, _) = tree.insert(arena, ok, (*h, *coins));
                }
                Ok(tree.encode_noun(arena, &|a, (h, coins)| {
                    let kn = a.encode_digest(h);
                    let cn = a.atom_u64(*coins);
                    a.cell(kn, cn)
                }))
            }
        }
    }

    /// Untagged `hash:coinbase-split` used inside `hashable-block-commitment`!
    pub fn hash_untagged(&self) -> Result<Digest, BlockError> {
        let mut tmp = NounArena::new();
        match self {
            Self::V0(entries) => {
                let mut tree = ZTree::Empty;
                for (sig, coins) in entries {
                    let k_n = sig.encode_noun(&mut tmp)?;
                    let ok = OrderedKey::from_noun(&tmp, k_n)?;
                    let entry_h = hash_pair(sig.hash_digest()?, hash_leaf_belt(Belt::new(*coins)?));
                    (tree, _) = tree.insert(&tmp, ok, entry_h);
                }
                Ok(tree.hash_tree(&|h| *h))
            }
            Self::V1(entries) => {
                let mut tree = ZTree::Empty;
                for (h, coins) in entries {
                    let k_n = tmp.encode_digest(h);
                    let ok = OrderedKey::from_digest(k_n, h);
                    let entry_h = hash_pair(*h, hash_leaf_belt(Belt::new(*coins)?));
                    (tree, _) = tree.insert(&tmp, ok, entry_h);
                }
                Ok(tree.hash_tree(&|h| *h))
            }
        }
    }

    pub fn total_coins(&self) -> Result<u64, BlockError> {
        let mut sum = 0u64;
        match self {
            Self::V0(entries) => {
                for (_, c) in entries {
                    sum = sum
                        .checked_add(*c)
                        .ok_or(BlockError::Malformed("coinbase total overflow"))?;
                }
            }
            Self::V1(entries) => {
                for (_, c) in entries {
                    sum = sum
                        .checked_add(*c)
                        .ok_or(BlockError::Malformed("coinbase total overflow"))?;
                }
            }
        }
        Ok(sum)
    }

    /// Derive v0 coinbase notes (`tx-engine-0.hoon:1729-1768`, heights `1..38_999`):
    /// - `height < 4_383`: `first-month-coinbase-timelock` (`rel.min = Some(4_383)`)
    /// - `height >= 4_383`: `coinbase-timelock` (`rel.min = Some(100)`)
    /// - `source = [parent_block_id, is_coinbase = true]`
    pub fn derive_v0_coinbase_notes(
        &self,
        height: u64,
        parent: Digest,
    ) -> Result<Vec<crate::tx::NoteV0>, BlockError> {
        if height == 0 {
            return Ok(Vec::new());
        }
        let Self::V0(entries) = self else {
            return Ok(Vec::new());
        };
        const FIRST_MONTH_COINBASE_MIN: u64 = 4_383;
        let rel_min = if height < FIRST_MONTH_COINBASE_MIN {
            FIRST_MONTH_COINBASE_MIN
        } else {
            crate::constants::COINBASE_TIMELOCK_MIN
        };
        let timelock = crate::tx::TimeLockIntent(Some((
            crate::tx::TimeLockRange::default(),
            crate::tx::TimeLockRange {
                min: Some(rel_min),
                max: None,
            },
        )));
        let source = Source {
            hash: parent,
            is_coinbase: true,
        };
        let mut notes = Vec::with_capacity(entries.len());
        for (lock_v0, assets) in entries {
            let name = NoteName::v0(lock_v0, &source, &timelock)?;
            notes.push(crate::tx::NoteV0 {
                origin_page: height,
                timelock,
                name,
                sig: lock_v0.clone(),
                source,
                assets: *assets,
            });
        }
        Ok(notes)
    }

    /// Derive v1 coinbase notes (`tx-engine-1.hoon:2356-2392`):
    /// `src = [parent_block_id, is_coinbase = true]`, `note_data = empty`, `name = NoteName::v1(lock_root, &src)`.
    pub fn derive_v1_coinbase_notes(
        &self,
        height: u64,
        parent: Digest,
    ) -> Result<Vec<crate::tx::NoteV1>, BlockError> {
        let Self::V1(entries) = self else {
            return Ok(Vec::new());
        };
        let src = Source {
            hash: parent,
            is_coinbase: true,
        };
        let mut notes = Vec::with_capacity(entries.len());
        for &(lock_root, assets) in entries {
            // Note: coinbase notes in v1 wrap lock_root inside `[%pkh m=1 {lock_root}] + [%tim rel=[100 ~]]`
            // to form the actual coinbase note's lock-root!
            let cb_sc = crate::tx::SpendCondition(vec![
                crate::tx::LockPrimitive::Pkh {
                    m: 1,
                    hashes: vec![lock_root],
                },
                crate::tx::LockPrimitive::Tim {
                    rel: crate::tx::TimeLockRange {
                        min: Some(crate::constants::COINBASE_TIMELOCK_MIN),
                        max: None,
                    },
                    abs: crate::tx::TimeLockRange::default(),
                },
            ]);
            let cb_lock_root = cb_sc.hash_digest()?;
            let name = NoteName::v1(cb_lock_root, &src);
            notes.push(crate::tx::NoteV1 {
                origin_page: height,
                name,
                note_data: crate::tx::NoteData::empty(),
                assets,
            });
        }
        Ok(notes)
    }
}

/// Decoded block page header (supports both v0 and v1 pages, and both `page` & `local-page`).
#[derive(Clone, Debug)]
pub struct Page {
    pub version: u32,
    pub digest: Digest,
    pub pow: Option<PowArtifact>,
    pub parent: Digest,
    pub tx_ids: Vec<Digest>,
    pub coinbase: CoinbaseSplit,
    pub timestamp: u64,
    pub epoch_counter: u64,
    pub target: BigNum,
    pub accumulated_work: BigNum,
    pub height: u64,
    pub msg: Vec<Belt>,
}

impl Page {
    /// Internal shared decoder parameterized by whether `local-page` atom `u.pow` is permitted.
    fn decode_noun_inner(
        arena: &NounArena,
        id: NounId,
        allow_local_atom_pow: bool,
    ) -> Result<Self, BlockError> {
        let (head, tail) = arena.as_cell(id)?;
        let (version, body) = if arena.is_atom(head) {
            let v = arena.as_u64(head)?;
            if v != 1 {
                return Err(BlockError::Malformed("unsupported page version"));
            }
            (1u32, tail)
        } else {
            (0u32, id)
        };

        let [digest_id, pow_id, parent_id, txids_id, cb_id, ts_id, ec_id, target_id, work_id, height_id, msg_id] =
            arena.as_tuple::<11>(body)?;

        let digest = arena.as_digest(digest_id)?;
        let pow = match arena.as_unit(pow_id)? {
            None => None,
            Some(p_id) => {
                if arena.is_atom(p_id) {
                    if !allow_local_atom_pow {
                        return Err(BlockError::Malformed(
                            "wire page pow must be a cell (local-page atom pow rejected)",
                        ));
                    }
                    // local-page stores jammed pow bytes as an atom!
                    let raw = arena.as_atom_bytes_le(p_id)?;
                    Some(PowArtifact::decode_jam(&raw)?)
                } else {
                    Some(PowArtifact::decode_noun(arena, p_id)?)
                }
            }
        };

        let parent = arena.as_digest(parent_id)?;
        let tx_nodes = decode_zset_tap(arena, txids_id, 100_000)?;
        let mut tx_ids = Vec::with_capacity(tx_nodes.len());
        for tn in tx_nodes {
            tx_ids.push(arena.as_digest(tn)?);
        }

        let coinbase = if version == 0 {
            CoinbaseSplit::decode_v0(arena, cb_id)?
        } else {
            CoinbaseSplit::decode_v1(arena, cb_id)?
        };

        let timestamp = arena.as_belt(ts_id)?.as_u64();
        let epoch_counter = arena.as_belt(ec_id)?.as_u64();
        let target = BigNum::decode_noun(arena, target_id)?;
        let accumulated_work = BigNum::decode_noun(arena, work_id)?;
        let height = arena.as_belt(height_id)?.as_u64();

        let msg_ids = arena.as_list(msg_id, 64)?;
        let mut msg = Vec::with_capacity(msg_ids.len());
        for mid in msg_ids {
            msg.push(arena.as_belt(mid)?);
        }

        Ok(Self {
            version,
            digest,
            pow,
            parent,
            tx_ids,
            coinbase,
            timestamp,
            epoch_counter,
            target,
            accumulated_work,
            height,
            msg,
        })
    }

    /// Strictly decode a wire `page:t` noun (`u.pow`, when present, MUST be a cell;
    /// rejects `local-page` atom `u.pow`).
    pub fn decode_wire_noun(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        Self::decode_noun_inner(arena, id, false)
    }

    /// Strictly decode a jammed wire `page:t` (`u.pow`, when present, MUST be a cell,
    /// and trailing nonzero bits are rejected).
    pub fn decode_wire_jam(bytes: &[u8]) -> Result<Self, BlockError> {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, bytes, CueBudget::DEFAULT_WIRE, true)?;
        Self::decode_wire_noun(&arena, root)
    }

    /// Decode a `local-page` OR full `page` noun (accepts `(unit @)` jammed pow atom
    /// used by local snapshot imports).
    pub fn decode_local_noun(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        Self::decode_noun_inner(arena, id, true)
    }

    /// Decode either a full `page` OR a `local-page` (delegates to [`Self::decode_local_noun`]
    /// for local snapshot/fixture callers; wire callers MUST use [`Self::decode_wire_noun`]).
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, BlockError> {
        Self::decode_local_noun(arena, id)
    }

    pub fn decode_jam(bytes: &[u8]) -> Result<Self, BlockError> {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, bytes, CueBudget::DEFAULT_WIRE, false)?;
        Self::decode_noun(&arena, root)
    }

    /// Encode the body tail `[parent tx-ids coinbase timestamp epoch-counter target work height msg]`.
    pub fn encode_body_tail_noun(&self, arena: &mut NounArena) -> Result<NounId, BlockError> {
        let parent = arena.encode_digest(&self.parent);
        let mut tx_tree = ZTree::Empty;
        for tid in &self.tx_ids {
            let n = arena.encode_digest(tid);
            let ok = OrderedKey::from_digest(n, tid);
            (tx_tree, _) = tx_tree.insert(arena, ok, *tid);
        }
        let tx_ids = tx_tree.encode_noun(arena, &|a, d| a.encode_digest(d));
        let coinbase = self.coinbase.encode_noun(arena)?;
        let ts = arena.atom_u64(self.timestamp);
        let ec = arena.atom_u64(self.epoch_counter);
        let tgt = self.target.encode_noun(arena);
        let wrk = self.accumulated_work.encode_noun(arena);
        let hgt = arena.atom_u64(self.height);
        let msg_ids: Vec<NounId> = self.msg.iter().map(|b| arena.atom_u64(b.as_u64())).collect();
        let msg = arena.list(&msg_ids);
        Ok(arena.tuple(&[parent, tx_ids, coinbase, ts, ec, tgt, wrk, hgt, msg]))
    }

    /// Exact `block-commitment:page:t` (5-belt Tip5 digest) matching `tx-engine-{0,1}.hoon`.
    pub fn block_commitment(&self) -> Result<Digest, BlockError> {
        let mut tmp = NounArena::new();
        let mut tx_tree = ZTree::Empty;
        for tid in &self.tx_ids {
            let n = tmp.encode_digest(tid);
            let ok = OrderedKey::from_digest(n, tid);
            (tx_tree, _) = tx_tree.insert(&tmp, ok, *tid);
        }
        let tx_ids_h = tx_tree.hash_tree(&|d| *d);
        let cb_h = self.coinbase.hash_untagged()?;
        let ts_h = hash_leaf_belt(Belt::new(self.timestamp)?);
        let ec_h = hash_leaf_belt(Belt::new(self.epoch_counter)?);

        let tgt_n = self.target.encode_noun(&mut tmp);
        let tgt_h = tmp.hash_noun_varlen(tgt_n, DEFAULT_MAX_LOGICAL_NODES)?;

        let wrk_n = self.accumulated_work.encode_noun(&mut tmp);
        let wrk_h = tmp.hash_noun_varlen(wrk_n, DEFAULT_MAX_LOGICAL_NODES)?;

        let hgt_h = hash_leaf_belt(Belt::new(self.height)?);

        let msg_ids: Vec<NounId> = self.msg.iter().map(|b| tmp.atom_u64(b.as_u64())).collect();
        let msg_n = tmp.list(&msg_ids);
        let msg_h = tmp.hash_noun_varlen(msg_n, DEFAULT_MAX_LOGICAL_NODES)?;

        // Right-associated 9-tuple:
        // [parent, tx_ids, coinbase, ts, ec, target, work, height, msg]
        let tail = hash_pair(hgt_h, msg_h);
        let tail = hash_pair(wrk_h, tail);
        let tail = hash_pair(tgt_h, tail);
        let tail = hash_pair(ec_h, tail);
        let tail = hash_pair(ts_h, tail);
        let tail = hash_pair(cb_h, tail);
        let tail = hash_pair(tx_ids_h, tail);
        Ok(hash_pair(self.parent, tail))
    }

    /// Exact 32-byte AI-PoW commitment `BLAKE3(jam(block_commitment_noun))`
    /// matching `ai-pow-jets::commit_from_noun`.
    pub fn ai_pow_commit_32(&self) -> Result<[u8; 32], BlockError> {
        let commit = self.block_commitment()?;
        Self::ai_pow_commit_32_from_commitment(commit)
    }

    /// Derive the 32-byte AI-PoW commitment directly from a precomputed [`Self::block_commitment`].
    pub fn ai_pow_commit_32_from_commitment(commit: Digest) -> Result<[u8; 32], BlockError> {
        let mut tmp = NounArena::new();
        let n = tmp.encode_digest(&commit);
        Ok(blake3_jam(&tmp, n)?)
    }

    /// Compute both `(digest, block_commitment)` in a single pass so callers validating PoW never
    /// recompute `block_commitment()` twice.
    pub fn compute_digest_with_commitment(&self) -> Result<(Digest, Digest), BlockError> {
        let commit = self.block_commitment()?;
        let pow_h = match &self.pow {
            None => hash_leaf_belt(Belt::ZERO),
            Some(p) => p.hash_for_block_id(),
        };
        Ok((hash_pair(pow_h, commit), commit))
    }

    /// Exact `compute-digest:page:t` (`block-id`) matching `tx-engine-{0,1}.hoon`.
    pub fn compute_digest(&self) -> Result<Digest, BlockError> {
        Ok(self.compute_digest_with_commitment()?.0)
    }

    /// Encode a compact PoW-stripped canonical header jam (`pow = 0` / `~`) for
    /// Tier-2 `headers.seg` storage so pruning `proofs.seg` reclaims ~95% of disk space.
    pub fn encode_header_without_pow_jam(&self) -> Result<Vec<u8>, BlockError> {
        let mut tmp = NounArena::new();
        let digest_n = tmp.encode_digest(&self.digest);
        let pow_none = tmp.atom_u64(0);
        let tail = self.encode_body_tail_noun(&mut tmp)?;
        let pow_and_tail = tmp.cell(pow_none, tail);
        let body = tmp.cell(digest_n, pow_and_tail);
        let root = if self.version == 1 {
            let v1 = tmp.atom_u64(1);
            tmp.cell(v1, body)
        } else {
            body
        };
        Ok(jam(&tmp, root)?.bytes)
    }

    /// Exact `compute-size-without-txs:page:t` in bits (`tx-engine-1.hoon:331-347`).
    pub fn compute_size_without_txs(&self) -> Result<u64, BlockError> {
        let mut tmp = NounArena::new();
        let tail = self.encode_body_tail_noun(&mut tmp)?;
        let tail_bits = jam(&tmp, tail)?.bit_len as u64;
        let pow_bits = match &self.pow {
            None => MAX_ZK_PROOF_SIZE_BITS,
            Some(p) => p.size_bits(),
        };
        Ok(MAX_BLOCK_ID_SIZE_BITS + pow_bits + tail_bits)
    }
}
