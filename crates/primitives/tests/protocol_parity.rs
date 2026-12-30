#![forbid(unsafe_code)]

//! Protocol parity and adversarial regression tests for `nockr-primitives`:
//! - `ai-pow-artifact-resource-ok` exact Hoon envelope parity (no extra depth/DAG/atom caps)
//! - `ZkProofSummary` full `form:proof` mold checks and `[leaf+~ leaf+0]` fallback digest
//! - `PowArtifact::decode_noun` handles head atoms >= `2^64` via soft fallback
//! - `PackedArray::to_belts` `(snip (rip 6 dat))` parity for legacy trailing words, `dat == 0`, and `len == 0`
//! - `cue_with_budget` bounded descent against `0x55` (`10`-tag) heap amplification
//! - `u128` relative timelock addition without `u64::saturating_add` wraparound.

use std::collections::HashMap;

use nockr_primitives::belt::Belt;
use nockr_primitives::block::{
    AiPowArtifactRaw, PackedArray, PowArtifact, ZkProofSummary, TAS_AI_POW, TAS_BYTES, TAS_M_ROOT,
    TAS_POLY, TAS_PUZZLE,
};
use nockr_primitives::cheetah::{
    batch_verify_belt_schnorr_parallel, sign_affine, SchnorrVerifyItem,
};
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget, JamError};
use nockr_primitives::noun::{NounArena, NounError};
use nockr_primitives::tip5::{hash_leaf_belt, hash_pair, Digest};
use nockr_primitives::tx::{
    LockMerkleProof, LockPrimitive, MerkleProof, NoteName, RawTxV1, SeedV1, SpendCondition,
    SpendV1, TimeLockRange, Witness,
};
use nockr_primitives::zoon::{OrderedKey, ZTree};

#[test]
fn ai_pow_resource_ok_matches_hoon_on_deep_and_dag_commitments() {
    let mut arena = NounArena::new();

    // Build a 140-deep spine inside `commitments` (> old 128 cap, still <= 256 CertificateNounLimits)
    // and a shared 17-level DAG inside `public_inputs` (2^17 = 131_072 logical cells > old 65_536 cap).
    let mut deep = arena.atom_u64(0);
    for _ in 0..140 {
        let z = arena.atom_u64(0);
        deep = arena.cell(z, deep);
    }
    let mut dag = arena.atom_u64(1);
    for _ in 0..17 {
        dag = arena.cell(dag, dag);
    }

    let tag = arena.atom_u64(TAS_AI_POW);
    let nonce_len = arena.atom_u64(16);
    let nonce_data = arena.atom_bytes_le(&[0xaa; 16]);
    let nonce = arena.cell(nonce_len, nonce_data);

    let ver = arena.atom_u64(1);
    let p = arena.atom_u64(64);
    let params = arena.tuple(&[p, p, p, p, p, p]);
    let found_idx = arena.atom_u64(0);
    let trace_height = arena.atom_u64(8192);
    let b_tag = arena.atom_u64(TAS_BYTES);
    let b_len = arena.atom_u64(32);
    let b_dat = arena.atom_bytes_le(&[0xbb; 32]);
    let inner_cert = arena.tuple(&[b_tag, b_len, b_dat]);
    let cert = arena.tuple(&[ver, params, found_idx, trace_height, deep, dag, inner_cert]);
    let body = arena.cell(nonce, cert);
    let root = arena.cell(tag, body);

    let ai = AiPowArtifactRaw::from_noun(&arena, root).expect("from_noun");
    assert!(
        ai.resource_ok,
        "Hoon ai-pow-artifact-resource-ok checks only envelope/nonce/compact-cert bounds"
    );
    let fallback = hash_pair(
        hash_leaf_belt(Belt::from_reduced(TAS_AI_POW)),
        hash_leaf_belt(Belt::ZERO),
    );
    let pow = PowArtifact::Ai(ai.clone());
    assert_ne!(pow.hash_for_block_id(), fallback);
    assert_eq!(pow.size_bits(), ai.jam_bit_len);
}

#[test]
fn zk_proof_v5_malformed_hashes_trailing_object_and_huge_head_atom() {
    let mut arena = NounArena::new();
    let v5 = arena.atom_u64(5);
    let p_tag = arena.atom_u64(TAS_PUZZLE);
    let d_zero = arena.encode_digest(&Digest::ZERO);
    let p_len = arena.atom_u64(64);
    let p_blob = arena.atom_u64(0);
    let puzzle_body = arena.tuple(&[d_zero, d_zero, p_len, p_blob]);
    let obj0 = arena.cell(p_tag, puzzle_body);

    // Case 1: invalid trailing object `[%m-root 0]` (0 is not a 5-belt digest)
    let m_root_tag = arena.atom_u64(TAS_M_ROOT);
    let zero = arena.atom_u64(0);
    let bad_obj1 = arena.cell(m_root_tag, zero);
    let objs_bad_trailing = arena.list(&[obj0, bad_obj1]);
    let empty_hashes = arena.atom_u64(0);
    let read_idx = arena.atom_u64(0);
    let prf_bad_obj = arena.tuple(&[v5, objs_bad_trailing, empty_hashes, read_idx]);

    let raw1 = jam(&arena, prf_bad_obj).expect("jam").bytes;
    assert!(
        ZkProofSummary::decode_noun(&arena, prf_bad_obj, raw1).is_err(),
        "v5 malformed trailing object must fail form:proof mold"
    );
    let pow1 = PowArtifact::decode_noun(&arena, prf_bad_obj).expect("soft decode");
    assert!(matches!(pow1, PowArtifact::InvalidZk { .. }));
    let hoon_soft_fallback = hash_pair(hash_leaf_belt(Belt::ZERO), hash_leaf_belt(Belt::ZERO));
    assert_eq!(pow1.hash_for_block_id(), hoon_soft_fallback);

    // Case 2: non-list `hashes = 42`
    let objs_ok = arena.list(&[obj0]);
    let bad_hashes = arena.atom_u64(42);
    let prf_bad_hashes = arena.tuple(&[v5, objs_ok, bad_hashes, read_idx]);
    let raw2 = jam(&arena, prf_bad_hashes).expect("jam").bytes;
    assert!(
        ZkProofSummary::decode_noun(&arena, prf_bad_hashes, raw2).is_err(),
        "v5 non-list hashes must fail form:proof mold"
    );
    let pow2 = PowArtifact::decode_noun(&arena, prf_bad_hashes).expect("soft decode");
    assert!(matches!(pow2, PowArtifact::InvalidZk { .. }));
    assert_eq!(pow2.hash_for_block_id(), hoon_soft_fallback);

    // Case 3: valid v5 proof with read_index >= 2^64 (valid `@` in four.hoon:46)
    let huge_read_idx = arena.atom_bytes_le(&[0xff; 16]);
    let prf_huge_idx = arena.tuple(&[v5, objs_ok, empty_hashes, huge_read_idx]);
    let raw3 = jam(&arena, prf_huge_idx).expect("jam").bytes;
    assert!(
        ZkProofSummary::decode_noun(&arena, prf_huge_idx, raw3).is_ok(),
        "v5 read_index is an arbitrary atom @ and does not enter hash-proof-for-block"
    );

    // Case 4: head atom >= 2^64 must NOT short-circuit PowArtifact::decode_noun with Err;
    // it falls through to the ZK soft-mold fallback (`InvalidZk`).
    let huge_head = arena.atom_bytes_le(&[0xfe; 16]);
    let huge_head_cell = arena.cell(huge_head, zero);
    let pow4 = PowArtifact::decode_noun(&arena, huge_head_cell).expect("soft fallback on huge head");
    assert!(matches!(pow4, PowArtifact::InvalidZk { .. }));
    assert_eq!(pow4.hash_for_block_id(), hoon_soft_fallback);

    // Case 5: soft mold accepts a non-canonical `%poly` (len=2 with trailing zero word -> !bpcan,
    // plus non-cank array) and flags `all_polys_canonical = false` / `all_arrays_cank = false`
    // rather than crashing during `form:proof` decode.
    let v2 = arena.atom_u64(2);
    let poly_tag = arena.atom_u64(TAS_POLY);
    let poly_len = arena.atom_u64(2);
    let mut non_can_dat = Vec::new();
    non_can_dat.extend_from_slice(&11u64.to_le_bytes());
    non_can_dat.extend_from_slice(&0u64.to_le_bytes());
    non_can_dat.extend_from_slice(&0u64.to_le_bytes());
    non_can_dat.push(1u8); // sentinel after 3 words while len == 2 -> !cank and !bpcan
    let poly_dat = arena.atom_bytes_le(&non_can_dat);
    let poly_pair = arena.cell(poly_len, poly_dat);
    let obj_poly = arena.cell(poly_tag, poly_pair);
    let objs_poly = arena.list(&[obj0, obj_poly]);
    let prf_noncan = arena.tuple(&[v2, objs_poly, empty_hashes, read_idx]);
    let raw5 = jam(&arena, prf_noncan).expect("jam").bytes;
    let zk5 = ZkProofSummary::decode_noun(&arena, prf_noncan, raw5)
        .expect("soft form:proof mold must accept non-canonical bpoly");
    assert!(!zk5.all_polys_canonical);
    assert!(!zk5.all_arrays_cank);
    assert!(zk5.all_objects_based);

    // Case 6: v5 trailing object with non-based digest limb (`>= PRIME`) still satisfies the
    // soft `form:proof` mold (preserving `block-id` parity) but flags `all_objects_based = false`.
    let non_based = arena.atom_u64(nockr_primitives::belt::PRIME);
    let non_based_digest = arena.tuple(&[non_based, zero, zero, zero, zero]);
    let bad_based_obj1 = arena.cell(m_root_tag, non_based_digest);
    let objs_non_based = arena.list(&[obj0, bad_based_obj1]);
    let prf_non_based = arena.tuple(&[v5, objs_non_based, empty_hashes, read_idx]);
    let raw6 = jam(&arena, prf_non_based).expect("jam").bytes;
    let zk6 = ZkProofSummary::decode_noun(&arena, prf_non_based, raw6)
        .expect("soft form:proof mold must accept non-based v5 trailing digest");
    assert!(zk6.all_polys_canonical);
    assert!(zk6.all_arrays_cank);
    assert!(
        !zk6.all_objects_based,
        "v5 trailing digest with limb >= PRIME must set all_objects_based = false"
    );
}

#[test]
fn packed_array_to_belts_matches_hoon_snip_rip_6() {
    // 1. len == 0 must fail (?> !=(len.bp 0))
    let zero_len = PackedArray {
        step: 1,
        len: 0,
        dat_le: vec![1],
    };
    assert!(zero_len.to_belts().is_err());

    // 2. Legacy array with 1 extra trailing word before sentinel: (snip (rip 6 dat)) includes all 3 words
    let mut dat = Vec::new();
    dat.extend_from_slice(&11u64.to_le_bytes());
    dat.extend_from_slice(&22u64.to_le_bytes());
    dat.extend_from_slice(&33u64.to_le_bytes());
    dat.push(1u8); // sentinel at bit 192
    let legacy = PackedArray {
        step: 1,
        len: 2,
        dat_le: dat,
    };
    let belts = legacy.to_belts().expect("legacy belts");
    assert_eq!(belts, vec![Belt::from_reduced(11), Belt::from_reduced(22), Belt::from_reduced(33)]);
    assert!(!legacy.is_canonical_cank());

    // 3. Direct 1-word atom: (snip (rip 6 5)) == ~
    let direct = PackedArray {
        step: 1,
        len: 2,
        dat_le: vec![5],
    };
    assert_eq!(direct.to_belts().expect("direct"), Vec::<Belt>::new());

    // 4. Zero atom (`dat == 0`): `(snip (rip 6 0)) == (snip ~) == ~` in pure Hoon.
    let zero_dat = PackedArray {
        step: 1,
        len: 1,
        dat_le: Vec::new(),
    };
    assert_eq!(zero_dat.to_belts().expect("dat == 0"), Vec::<Belt>::new());
    assert!(!zero_dat.is_canonical_cank());
}

#[test]
fn cue_with_budget_rejects_repeated_cell_tag_bomb_immediately() {
    // 1 MiB of 0x55 = 4_194_304 consecutive `10` cell tags.
    // Must fail with DepthExceeded / PhysicalBudgetExceeded before allocating unbounded tasks.
    let bomb = vec![0x55u8; 1024 * 1024];
    let mut arena = NounArena::new();
    let budget = CueBudget {
        max_input_bytes: 2 * 1024 * 1024,
        max_physical_nodes: 2_000_000,
        max_logical_nodes: 2_000_000,
        max_atom_bytes: 2 * 1024 * 1024,
        max_depth: 1024,
    };
    let err = cue_with_budget(&mut arena, &bomb, budget, true).expect_err("must reject 0x55 bomb");
    assert!(
        matches!(
            err,
            JamError::Noun(NounError::DepthExceeded { .. })
                | JamError::Noun(NounError::PhysicalBudgetExceeded { .. })
        ),
        "expected budget error on 0x55 bomb, got: {err:?}"
    );
}

#[test]
fn relative_timelock_does_not_saturate_at_u64_max() {
    // origin_page = u64::MAX - 10, rel.min = 100 -> true requirement is u64::MAX + 90.
    // At block_height = u64::MAX, Hoon rejects (u64::MAX < u64::MAX + 90).
    let sc = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange {
            min: Some(100),
            max: None,
        },
        abs: TimeLockRange::default(),
    }]);
    let sc_hash = sc.hash_digest().expect("sc_hash");
    let lmp = LockMerkleProof::Stub {
        spend_condition: sc,
        axis: 1,
        proof: MerkleProof {
            root: sc_hash,
            path: vec![],
        },
    };
    let first = NoteName::v1_first_from_lock_root(sc_hash);
    let note_name = NoteName {
        first,
        last: Digest([Belt::from_reduced(1), Belt::from_reduced(2), Belt::from_reduced(3), Belt::from_reduced(4), Belt::from_reduced(5)]),
    };
    let seed = SeedV1 {
        output_source: None,
        lock_root: Digest([Belt::from_reduced(7), Belt::from_reduced(8), Belt::from_reduced(9), Belt::from_reduced(10), Belt::from_reduced(11)]),
        note_data: Default::default(),
        gift: 1_000,
        parent_hash: Digest::ZERO,
    };
    let tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            note_name,
            SpendV1::Witness {
                witness: Witness {
                    lmp,
                    pkh: vec![],
                    hax: vec![],
                    tim: 0,
                    leaf_count: 1,
                },
                seeds: vec![seed],
                fee: 256,
            },
        )],
    };
    let mut origins = HashMap::new();
    origins.insert(note_name, u64::MAX - 10);
    let res = tx.verify_all_witnesses_parallel(u64::MAX, Some(&origins));
    assert!(
        res.is_err(),
        "relative timelock sum exceeding u64::MAX must reject at block_height = u64::MAX"
    );
}

#[test]
fn ztree_linear_spine_10k_is_fully_iterative_on_2mib_stack() {
    // Adversarial monotone linear-spine treap (depth = 10,000) executed on a constrained 2 MiB
    // thread stack. Any recursive insert/hash/encode/clone/eq/debug/tap/drop would overflow.
    let handle = std::thread::Builder::new()
        .name("ztree-2mib-stack".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            const N: u64 = 10_000;
            let mut arena = NounArena::new();
            let mut tree: ZTree<u64> = ZTree::Empty;
            for i in 1..=N {
                let noun = arena.atom_u64(i);
                // Strictly increasing `tip` and `double_tip` forces every new node onto the
                // rightmost spine with zero rotations, producing an exact depth-10,000 chain.
                let d = Digest([Belt::from_reduced(i), Belt::ZERO, Belt::ZERO, Belt::ZERO, Belt::ZERO]);
                let key = OrderedKey {
                    noun,
                    tip: d,
                    double_tip: d,
                };
                let (next, added) = tree.insert(&arena, key, i);
                assert!(added);
                tree = next;
            }
            assert_eq!(tree.len(), N as usize);

            let cloned = tree.clone();
            assert_eq!(tree, cloned);
            assert!(!format!("{tree:?}").is_empty());

            let h1 = tree.hash_tree(&|&v| hash_leaf_belt(Belt::from_reduced(v)));
            let h2 = cloned.hash_tree(&|&v| hash_leaf_belt(Belt::from_reduced(v)));
            assert_eq!(h1, h2);

            let enc1 = tree.encode_noun(&mut arena, &|a, &v| a.atom_u64(v));
            let enc2 = tree
                .try_encode_noun::<(), _>(&mut arena, &mut |a, &v| Ok(a.atom_u64(v)))
                .expect("try_encode_noun");
            assert!(arena.nouns_equal(enc1, enc2));

            let tapped = tree.tap();
            assert_eq!(tapped.len(), N as usize);
            assert_eq!(*tapped[0], N);
            assert_eq!(*tapped[N as usize - 1], 1);

            let owned_tap = cloned.into_tap();
            assert_eq!(owned_tap.len(), N as usize);
            assert_eq!(owned_tap[0], N);
            assert_eq!(owned_tap[N as usize - 1], 1);

            drop(tree);
        })
        .expect("spawn 2 MiB stack test thread");
    handle
        .join()
        .expect("10,000-deep linear-spine ZTree must not overflow a 2 MiB stack");
}

#[test]
fn batch_verify_belt_schnorr_parallel_fast_fails_first_invalid_sig() {
    let sk = [7u32, 11, 13, 17, 19, 23, 29, 31];
    let msg = Digest([Belt::from_reduced(10), Belt::from_reduced(20), Belt::from_reduced(30), Belt::from_reduced(40), Belt::from_reduced(50)]);
    let (pk, sig) = sign_affine(&sk, &msg).expect("sign");

    let valid_item = SchnorrVerifyItem {
        pubkey: pk,
        message: msg,
        sig,
    };
    let mut bad_sig = sig;
    bad_sig.chal[0] = Belt::from_reduced(bad_sig.chal[0].as_u64() ^ 1);
    let invalid_item = SchnorrVerifyItem {
        pubkey: pk,
        message: msg,
        sig: bad_sig,
    };

    assert!(batch_verify_belt_schnorr_parallel(&[valid_item; 8]).expect("all valid"));

    let mut head_bad = vec![valid_item; 8];
    head_bad[0] = invalid_item;
    assert!(
        !batch_verify_belt_schnorr_parallel(&head_bad).expect("fast-fail head invalid"),
        "invalid first signature must fail immediately"
    );

    let mut tail_bad = vec![valid_item; 8];
    tail_bad[7] = invalid_item;
    assert!(
        !batch_verify_belt_schnorr_parallel(&tail_bad).expect("tail invalid"),
        "invalid trailing signature must fail batch verification"
    );
}
