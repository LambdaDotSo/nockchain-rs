//! REAL cryptographic ZK-PoW STARK verifier (`v0 / v1 / v2 / v3 / v5`).
//!
//! Never mocks or trusts proofs: executes the full FRI + DEEP-ALI + Tip5 Merkle STARK
//! verifier (`zkvm_jetpack::form::verify::verify`) on the jammed proof bytes, verifies
//! proof version gating, canonical polynomial representation (`bpcan`), `pow_len == 1`,
//! exact `commitment == page.block_commitment()`, and `proof_to_pow <= target`.
//!
//! Runs inside `std::panic::catch_unwind` so a hostile/malformed proof can never crash
//! the node and instead yields a deterministic `ConsensusError::InvalidZkPow`.

use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use nockr_primitives::belt::Belt;
use nockr_primitives::block::{Page, PowArtifact, ZkProofSummary};
use nockr_primitives::constants::{
    required_zk_proof_version, CANONICAL_POW_POLY_HEIGHT, POW_LEN, PROOF_V3_START_HEIGHT,
};
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockvm::ext::NounExt;
use nockvm::mem::{Arena, NockStack};
use noun_serde::NounDecode;
use num_bigint::BigUint;
use zkvm_jetpack::form::proof::{Proof, ProofData, ProofVersion};
use zkvm_jetpack::form::verify::{verify as zkvm_verify, VerifyArgs};

use crate::error::ConsensusError;

/// Result of a successful cryptographic ZK-PoW verification.
#[derive(Clone, Debug)]
pub struct VerifiedZkPow {
    pub version: u64,
    pub commitment: Digest,
    pub nonce: Digest,
    pub pow_hash: Digest,
    pub pow_atom: BigUint,
}

/// 64 MiB per-thread reusable NockStack `Arena` (`8M * 8-byte words`): >500x larger than any
/// valid ZK-PoW proof while eliminating ~150k per-block `mmap`/`munmap` TLB shootdowns across
/// Rayon workers. Checked out uniquely per call via `NockStack::from_arena` (100%
/// safe, zero `unsafe`), returned to the thread-local on normal exit, and discarded on panic so
/// a corrupted arena is never reused.
const ZK_PROOF_STACK_WORDS: usize = 8 * 1024 * 1024;

thread_local! {
    static ZK_PROOF_ARENA: RefCell<Option<Arc<Arena>>> = const { RefCell::new(None) };
}

/// Cryptographically verify a ZK-PoW block proof against `expected_commitment`, `target`,
/// and `height` (which pins the exact required STARK proof version `0/1/2/3/5`).
pub fn verify_zk_pow_jam(
    height: u64,
    pow_jam_bytes: &[u8],
    expected_commitment: Digest,
    target: &BigUint,
) -> Result<VerifiedZkPow, ConsensusError> {
    // 1. Cheap budgeted pre-decode & structural checks in safe `NounArena` BEFORE touching NockStack.
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, pow_jam_bytes, CueBudget::DEFAULT_WIRE, true)
        .map_err(|e| ConsensusError::InvalidZkPow {
            height,
            reason: format!("proof cue failed: {e}"),
        })?;
    let pow = PowArtifact::decode_noun(&arena, root).map_err(|e| ConsensusError::InvalidZkPow {
        height,
        reason: format!("proof decode failed: {e}"),
    })?;
    let zk = match pow {
        PowArtifact::Zk(zk) => zk,
        PowArtifact::InvalidZk { .. } => {
            return Err(ConsensusError::InvalidZkPow {
                height,
                reason: "ZK-PoW proof failed structural form:proof mold".into(),
            })
        }
        PowArtifact::Ai(_) => {
            return Err(ConsensusError::InvalidZkPow {
                height,
                reason: "expected ZK-PoW proof, found %ai-pow artifact".into(),
            })
        }
    };
    verify_zk_pow_with_summary(height, &zk, pow_jam_bytes, expected_commitment, target)
}

/// Verify a ZK-PoW proof using an already-decoded [`ZkProofSummary`], eliminating redundant
/// `cue` + `PowArtifact::decode_noun` + `jam` + Tip5 proof-object hashing.
pub fn verify_zk_pow_with_summary(
    height: u64,
    zk: &ZkProofSummary,
    pow_jam_bytes: &[u8],
    expected_commitment: Digest,
    target: &BigUint,
) -> Result<VerifiedZkPow, ConsensusError> {
    verify_zk_pow_prechecks(height, zk, expected_commitment, target)?;

    // 2. Full cryptographic STARK verification via `zkvm_jetpack::form::verify::verify`
    //    inside a panic boundary (zero PMA, zero Hoon VM: pure STARK verifier), reusing a
    //    bounded thread-local 64 MiB `Arena` cleanly reset via safe `NockStack::from_arena`.
    let expected_version = expected_proof_version(height);
    let stark_res = ZK_PROOF_ARENA.with(|cell| {
        let maybe_arena = cell.borrow_mut().take();
        let arena = match maybe_arena {
            Some(a) => a,
            None => match Arena::allocate(ZK_PROOF_STACK_WORDS) {
                Ok(a) => a,
                Err(e) => {
                    return Ok(Err(format!("failed to allocate ZK-PoW arena: {e:?}")));
                }
            },
        };
        let (mut stack, _) = match NockStack::from_arena(arena, 0) {
            Ok(pair) => pair,
            Err(e) => {
                return Ok(Err(format!("failed to initialize ZK-PoW NockStack: {e:?}")));
            }
        };
        let res = catch_unwind(AssertUnwindSafe(|| -> Result<([u64; 5], [u64; 5]), String> {
            let noun = <nockvm::noun::Noun as NounExt>::cue_bytes_slice(&mut stack, pow_jam_bytes)
                .map_err(|e| format!("nockvm cue failed: {e:?}"))?;
            let space = stack.noun_space();
            let proof = Proof::from_noun(&noun, &space)
                .map_err(|e| format!("zkvm Proof::from_noun failed: {e:?}"))?;
            if proof.version != expected_version {
                return Err(format!(
                    "STARK proof version {:?} != expected {:?}",
                    proof.version, expected_version
                ));
            }
            validate_proof_openings(&proof)?;
            let vr = zkvm_verify(VerifyArgs {
                proof,
                table_override: None,
                verifier_eny: 0,
            })
            .map_err(|e| format!("STARK verify failed: {e:?}"))?;
            Ok((vr.commitment, vr.nonce))
        }));
        if res.is_ok() {
            let reusable = Arc::clone(stack.arena());
            drop(stack);
            *cell.borrow_mut() = Some(reusable);
        }
        // On panic (`Err`), drop `stack` + `Arena` rather than reusing potentially inconsistent state.
        res
    });

    let (verified_commit_limbs, verified_nonce_limbs) = match stark_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(reason)) => return Err(ConsensusError::InvalidZkPow { height, reason }),
        Err(_) => {
            return Err(ConsensusError::InvalidZkPow {
                height,
                reason: "STARK verifier panicked on hostile proof".into(),
            })
        }
    };

    // 3. Cross-check STARK verifier's extracted commitment & nonce against our header commitment!
    let verified_commit = limbs_to_digest(verified_commit_limbs, height, "commitment")?;
    let verified_nonce = limbs_to_digest(verified_nonce_limbs, height, "nonce")?;
    if verified_commit != expected_commitment {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: format!(
                "STARK verified commitment {verified_commit} != block commitment {expected_commitment}"
            ),
        });
    }
    if verified_nonce != zk.puzzle_nonce {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: "STARK verified nonce != decoded proof nonce".into(),
        });
    }

    Ok(VerifiedZkPow {
        version: zk.version,
        commitment: verified_commit,
        nonce: verified_nonce,
        pow_hash: zk.block_proof_digest,
        pow_atom: zk.pow_atom.clone(),
    })
}

/// Verify a ZK-PoW directly against a `Page` + raw `pow_jam_bytes`.
pub fn verify_page_zk_pow(
    page: &Page,
    pow_jam_bytes: &[u8],
) -> Result<VerifiedZkPow, ConsensusError> {
    let commit = page.block_commitment()?;
    verify_page_zk_pow_with_commitment(page, pow_jam_bytes, commit)
}

/// Verify a ZK-PoW using a precomputed `block_commitment`, only reusing the
/// decoded `page.pow` summary when `pow_jam_bytes == zk.raw_jam`.
pub(crate) fn verify_page_zk_pow_with_commitment(
    page: &Page,
    pow_jam_bytes: &[u8],
    commit: Digest,
) -> Result<VerifiedZkPow, ConsensusError> {
    if let Some(PowArtifact::Zk(zk)) = &page.pow {
        if pow_jam_bytes == zk.raw_jam.as_slice() {
            return verify_zk_pow_with_summary(page.height, zk, pow_jam_bytes, commit, &page.target.0);
        }
    }
    verify_zk_pow_jam(page.height, pow_jam_bytes, commit, &page.target.0)
}

/// Enforce height-gated ZK-PoW structural metadata (`version`, `puzzle_len`, `bpcan`) regardless
/// of whether full cryptographic STARK verification is enabled.
pub(crate) fn verify_zk_pow_structural_metadata(
    height: u64,
    zk: &ZkProofSummary,
) -> Result<(), ConsensusError> {
    let req_ver = required_zk_proof_version(height);
    if zk.version != req_ver {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: format!(
                "proof version {} != required {} at height {}",
                zk.version, req_ver, height
            ),
        });
    }
    if zk.puzzle_len != POW_LEN {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: format!("puzzle len {} != required {}", zk.puzzle_len, POW_LEN),
        });
    }
    if height >= CANONICAL_POW_POLY_HEIGHT && !zk.all_polys_canonical {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: "proof contains non-canonical polynomial (failed bpcan)".into(),
        });
    }
    // `proof-arrays-valid` (`cank` on all packed proof arrays + `proof-digest-based` on all
    // proof digests) activates strictly on hardened proof versions `%3` / `%5`
    // (`height >= PROOF_V3_START_HEIGHT = 119_400`, matching `verifier.hoon:55-58` and
    // `four.hoon:82-104`).
    if height >= PROOF_V3_START_HEIGHT && !zk.all_arrays_cank {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: "hardened v3/v5 proof contains non-canonical packed array (failed cank)".into(),
        });
    }
    if height >= PROOF_V3_START_HEIGHT && !zk.all_objects_based {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: "hardened v3/v5 proof contains non-based digest limb (>= PRIME)".into(),
        });
    }
    Ok(())
}

fn verify_zk_pow_prechecks(
    height: u64,
    zk: &ZkProofSummary,
    expected_commitment: Digest,
    target: &BigUint,
) -> Result<(), ConsensusError> {
    verify_zk_pow_structural_metadata(height, zk)?;
    if zk.puzzle_commitment != expected_commitment {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: format!(
                "proof commitment {} != block commitment {}",
                zk.puzzle_commitment, expected_commitment
            ),
        });
    }
    if &zk.pow_atom > target {
        return Err(ConsensusError::InvalidZkPow {
            height,
            reason: format!(
                "proof_to_pow {} exceeds target {}",
                zk.pow_atom, target
            ),
        });
    }
    Ok(())
}

fn expected_proof_version(height: u64) -> ProofVersion {
    match required_zk_proof_version(height) {
        0 => ProofVersion::V0,
        1 => ProofVersion::V1,
        2 => ProofVersion::V2,
        3 => ProofVersion::V3,
        _ => ProofVersion::V5,
    }
}

/// Pre-validate proof stream metadata and DEEP composition opening lengths before running the
/// STARK verifier. Ensures `read_index == 0`, `hashes` is empty, and every DEEP composition
/// opening (`comp_leaf`) supplies at least `num_comp_pieces` elements on all proof versions
/// (`V0..=V2`) and exact length on hardened versions (`V3`, `V5`).
pub(crate) fn validate_proof_openings(proof: &Proof) -> Result<(), String> {
    if proof.read_index != 0 {
        return Err(format!("non-zero proof read_index {}", proof.read_index));
    }
    if !proof.hashes.is_empty() {
        return Err("proof carries non-empty cached hashes".into());
    }
    let Some(num_comp_pieces) = proof.objects.iter().find_map(|obj| match obj {
        ProofData::CompM { num, .. } => Some(*num),
        _ => None,
    }) else {
        return Err("proof missing composition commitment object".into());
    };
    let expected_comp_len = usize::try_from(num_comp_pieces)
        .map_err(|_| "composition opening length overflow".to_string())?;
    let hardened = matches!(proof.version, ProofVersion::V3 | ProofVersion::V5);

    // Every DEEP query emits 4 consecutive `ProofData::MPathBf` objects:
    // `(base_leaf, ext_leaf, mega_leaf, comp_leaf)`.
    let mut mpathbf_idx = 0usize;
    for obj in &proof.objects {
        if let ProofData::MPathBf(path) = obj {
            if mpathbf_idx % 4 == 3 {
                let actual_len = path.leaf.0.len();
                if actual_len < expected_comp_len
                    || (hardened && actual_len != expected_comp_len)
                {
                    return Err(format!(
                        "composition opening length mismatch: got {actual_len}, expected {} {expected_comp_len}",
                        if hardened { "==" } else { ">=" }
                    ));
                }
            }
            mpathbf_idx += 1;
        }
    }
    if !mpathbf_idx.is_multiple_of(4) {
        return Err("unaligned DEEP MPathBf opening tuple count".into());
    }
    Ok(())
}

fn limbs_to_digest(
    limbs: [u64; 5],
    height: u64,
    label: &str,
) -> Result<Digest, ConsensusError> {
    let mut out = [Belt::ZERO; 5];
    for (i, v) in limbs.into_iter().enumerate() {
        out[i] = Belt::new(v).map_err(|_| ConsensusError::InvalidZkPow {
            height,
            reason: format!("non-based {label} limb {v}"),
        })?;
    }
    Ok(Digest(out))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use nockchain_math::belt::Belt as MathBelt;
    use nockchain_math::poly::PolyVec;
    use zkvm_jetpack::form::proof::{Proof, ProofData, ProofPathBf, ProofVersion};

    use super::validate_proof_openings;

    fn make_proof_with_comp_len(version: ProofVersion, num_comp_pieces: u64, comp_len: usize) -> Proof {
        let mk_mpathbf = |len: usize| {
            ProofData::MPathBf(ProofPathBf {
                leaf: PolyVec(vec![MathBelt::new_const(1); len]),
                path: Vec::new(),
            })
        };
        Proof {
            version,
            objects: vec![
                ProofData::CompM {
                    p: [1, 2, 3, 4, 5],
                    num: num_comp_pieces,
                },
                mk_mpathbf(8),
                mk_mpathbf(8),
                mk_mpathbf(8),
                mk_mpathbf(comp_len),
            ],
            hashes: Vec::new(),
            read_index: 0,
        }
    }

    #[test]
    fn validate_proof_openings_enforces_comp_leaf_length_across_all_versions() {
        for version in [
            ProofVersion::V0,
            ProofVersion::V1,
            ProofVersion::V2,
            ProofVersion::V3,
            ProofVersion::V5,
        ] {
            // Exact length passes on every version.
            validate_proof_openings(&make_proof_with_comp_len(version, 4, 4))
                .expect("exact comp_leaf length must pass");

            // Truncated `comp_leaf` MUST fail on every version including V0..=V2.
            let err = validate_proof_openings(&make_proof_with_comp_len(version, 4, 3))
                .expect_err("truncated comp_leaf must be rejected");
            assert!(err.contains("composition opening length mismatch"));

            // Over-length `comp_leaf` is tolerated on historical V0..=V2 and rejected on V3/V5.
            let extra = validate_proof_openings(&make_proof_with_comp_len(version, 4, 5));
            if matches!(version, ProofVersion::V3 | ProofVersion::V5) {
                assert!(extra.is_err(), "hardened {version:?} must reject extra comp_leaf elements");
            } else {
                assert!(extra.is_ok(), "legacy {version:?} preserves >= num_comp_pieces semantics");
            }
        }

        // Non-zero read_index and non-empty cached hashes must fail.
        let mut bad_idx = make_proof_with_comp_len(ProofVersion::V2, 4, 4);
        bad_idx.read_index = 1;
        assert!(validate_proof_openings(&bad_idx).is_err());

        let mut bad_hashes = make_proof_with_comp_len(ProofVersion::V2, 4, 4);
        bad_hashes.hashes.push([1, 2, 3, 4, 5]);
        assert!(validate_proof_openings(&bad_hashes).is_err());

        // Unaligned MPathBf tuple count must fail.
        let mut unaligned = make_proof_with_comp_len(ProofVersion::V2, 4, 4);
        unaligned.objects.pop();
        assert!(validate_proof_openings(&unaligned).is_err());
    }

    #[test]
    fn deep_puzzle_noun_decodes_iteratively_without_stack_overflow() {
        use nockr_primitives::block::TAS_PUZZLE;
        use nockr_primitives::constants::{POW_LEN, ZK_POW_V5_PHASE_HEIGHT};
        use nockr_primitives::jam::jam;
        use nockr_primitives::noun::NounArena;
        use nockr_primitives::tip5::Digest;
        use num_bigint::BigUint;

        // Run on a constrained 2 MiB thread stack so any recursive `do_dyck_word` /
        // `do_leaf_sequence` traversal in `Proof::from_noun` would immediately SIGSEGV.
        let handle = std::thread::Builder::new()
            .name("r1-deep-puzzle-test".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let mut arena = NounArena::new();
                let zero = arena.atom_u64(0);
                // 60,000-deep right-nested cell spine (within DEFAULT_WIRE.max_depth = 65_536).
                let mut deep_p = zero;
                for _ in 0..60_000 {
                    deep_p = arena.cell(zero, deep_p);
                }

                let commit = Digest::from_u64s([1, 2, 3, 4, 5]).expect("commit");
                let nonce = Digest::from_u64s([6, 7, 8, 9, 10]).expect("nonce");
                let ver = arena.atom_u64(5);
                let p_tag = arena.atom_u64(TAS_PUZZLE);
                let c_n = arena.encode_digest(&commit);
                let n_n = arena.encode_digest(&nonce);
                let len_n = arena.atom_u64(POW_LEN);
                let p_body = arena.tuple(&[c_n, n_n, len_n, deep_p]);
                let obj0 = arena.cell(p_tag, p_body);
                let objs = arena.list(&[obj0]);
                let prf = arena.tuple(&[ver, objs, zero, zero]);
                let pow_jam = jam(&arena, prf).expect("jam deep v5 proof").bytes;

                // Use a huge target so prechecks pass and execution reaches `Proof::from_noun`
                // and `zkvm_verify` directly.
                let max_target = BigUint::from(1u8) << 320;
                let err = super::verify_zk_pow_jam(
                    ZK_POW_V5_PHASE_HEIGHT,
                    &pow_jam,
                    commit,
                    &max_target,
                )
                .expect_err("hostile deep puzzle proof must fail deterministically");
                assert!(
                    matches!(err, crate::error::ConsensusError::InvalidZkPow { .. }),
                    "expected InvalidZkPow, got: {err:?}"
                );
            })
            .expect("spawn 2 MiB test thread");
        handle.join().expect("deep puzzle decode must not crash thread");
    }
}
