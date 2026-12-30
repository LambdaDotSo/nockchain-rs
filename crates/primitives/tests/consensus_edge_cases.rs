//! Adversarial & consensus edge-case regression tests for `nockr-primitives`.
//!
//! Covers findings C1, C2, C3, C4, C8, C9, C10, C11, C13, C14-primitives, H2, H3, H6, M1,
//! plus spot-checks of all 28,500 dense legacy AI-PoW checkpoints (`126_000..154_500`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use nockr_primitives::belt::{Belt, PRIME};
use nockr_primitives::block::{
    AiPowArtifactRaw, CoinbaseSplit, Page, PowArtifact, TAS_AI_POW, TAS_BYTES,
};
use nockr_primitives::cheetah::{
    belt_schnorr_t8_to_biguint, sign_affine, verify_belt_schnorr, CheetahError, A_GEN, A_ID,
    BELT_SCHNORR_LIMB_LIMIT,
};
use nockr_primitives::constants::{
    checkpoint_at, legacy_ai_checkpoint_at, AI_POW_MAX_ARTIFACT_JAM_BYTES,
    AI_POW_MAX_ATOM_BYTES, AI_POW_MAX_COMPACT_CERT_BYTES, BYTHOS_PHASE_HEIGHT,
    FUND_MULTISIG_PKHS_B58, FUND_NOTE_FIRSTNAME, LEGACY_AI_CHECKPOINT_COUNT,
    LEGACY_AI_CHECKPOINT_END_EXCL, LEGACY_AI_CHECKPOINT_START, PROTOCOL_FUND_ADDRESS,
};
use nockr_primitives::jam::jam;
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::{hash_leaf_belt, hash_pair, Digest};
use nockr_primitives::tx::{
    decode_schnorr_sig, encode_cheetah_point, encode_schnorr_sig, hash_cheetah_pubkey, tas,
    BigNum, LegacySigEntry, LockMerkleProof, LockPrimitive, LockV0, MerkleProof, NoteData,
    NoteDataValue, NoteName, NoteV0, PkhSigEntry, RawTxV0, RawTxV1, SeedV0, SeedV1, Source,
    SpendCondition, SpendV0, SpendV1, TimeLockIntent, TimeLockRange, TxError, Witness, TAS_BN,
    TAS_PKH,
};
use nockr_primitives::zoon::{
    decode_zmap_tap, decode_zset_tap, validate_ztree_canonical, OrderedKey, ZTree, ZoonError,
};
use serde::Deserialize;

fn make_digest(seed: u64) -> Digest {
    hash_leaf_belt(Belt::new(seed).expect("seed belt"))
}

fn make_note_data_u64(key: u64, value: u64) -> NoteData {
    let mut arena = NounArena::new();
    let v_id = arena.atom_u64(value);
    let jammed = jam(&arena, v_id).expect("jam").bytes;
    let hashable_digest = hash_leaf_belt(Belt::new(value).expect("value belt"));
    let mut entries = BTreeMap::new();
    entries.insert(
        key,
        NoteDataValue {
            jammed: jammed.into(),
            leaf_count: 1,
            hashable_digest,
        },
    );
    NoteData { entries }
}

fn make_note_data_cell_leaves(key: u64, leaf_count: u64) -> NoteData {
    assert!(leaf_count >= 1);
    let mut arena = NounArena::new();
    let mut cur = arena.atom_u64(1);
    for i in 1..leaf_count {
        let leaf = arena.atom_u64(i + 1);
        cur = arena.cell(leaf, cur);
    }
    let jammed = jam(&arena, cur).expect("jam").bytes;
    let hashable_digest = arena
        .hashable_noun_digest(cur, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
        .expect("hashable");
    let mut entries = BTreeMap::new();
    entries.insert(
        key,
        NoteDataValue {
            jammed: jammed.into(),
            leaf_count,
            hashable_digest,
        },
    );
    NoteData { entries }
}

fn make_signed_v1_spend(
    sc: SpendCondition,
    signers: &[([u32; 8], bool)], // (sk_limbs, corrupt_sig)
    seeds: Vec<SeedV1>,
    fee: u64,
) -> (NoteName, SpendV1) {
    let sc_hash = sc.hash_digest().expect("sc hash");
    let lmp = LockMerkleProof::Stub {
        spend_condition: sc,
        axis: 1,
        proof: MerkleProof {
            root: sc_hash,
            path: Vec::new(),
        },
    };
    let name = NoteName::v1(
        sc_hash,
        &Source {
            hash: make_digest(777),
            is_coinbase: false,
        },
    );
    let tmp_spend = SpendV1::Witness {
        witness: Witness {
            lmp: lmp.clone(),
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 10,
        },
        seeds: seeds.clone(),
        fee,
    };
    let sig_hash = tmp_spend.sig_hash().expect("sig_hash");

    let mut pkh_entries = Vec::new();
    for &(sk, corrupt) in signers {
        let (pubkey, mut sig) = sign_affine(&sk, &sig_hash).expect("sign");
        if corrupt {
            sig.sig[0] = Belt::from_reduced(sig.sig[0].as_u64() ^ 1);
        }
        let pkh = hash_cheetah_pubkey(&pubkey).expect("pkh");
        pkh_entries.push(PkhSigEntry { pkh, pubkey, sig });
    }

    (
        name,
        SpendV1::Witness {
            witness: Witness {
                lmp,
                pkh: pkh_entries,
                hax: Vec::new(),
                tim: 0,
                leaf_count: 10,
            },
            seeds,
            fee,
        },
    )
}

fn make_simple_seed_v1(lock_root: Digest, gift: u64, parent_hash: Digest) -> SeedV1 {
    SeedV1 {
        output_source: None,
        lock_root,
        note_data: NoteData::empty(),
        gift,
        parent_hash,
    }
}

// ============================================================================
// [C1 & C2] Canonical treap validation on z-set and z-map decoders
// ============================================================================

#[test]
fn c1_duplicate_pkh_hashes_multisig_bypass_rejected_on_decode() {
    // Construct a raw `[%pkh m=2 set=[h [h ~ ~] ~]]` with duplicate PKH `h` trying to satisfy 2-of-2.
    let mut arena = NounArena::new();
    let h = make_digest(42);
    let h_n = arena.encode_digest(&h);
    let z = arena.atom_u64(0);
    let child = arena.tuple(&[h_n, z, z]);
    let dup_tree = arena.tuple(&[h_n, child, z]);
    let tag = arena.atom_u64(TAS_PKH);
    let m = arena.atom_u64(2);
    let body = arena.cell(m, dup_tree);
    let pkh_noun = arena.cell(tag, body);

    let err = LockPrimitive::decode_noun(&arena, pkh_noun)
        .expect_err("duplicate PKH in z-set MUST be rejected on decode");
    assert!(
        matches!(err, TxError::Zoon(ZoonError::DuplicateKey)),
        "expected ZoonError::DuplicateKey, got {err:?}"
    );
}

#[test]
fn c1_non_canonical_treap_gor_and_mor_violations_rejected() {
    let mut arena = NounArena::new();
    let d1 = make_digest(10);
    let d2 = make_digest(20);
    let n1 = arena.encode_digest(&d1);
    let n2 = arena.encode_digest(&d2);
    let k1 = OrderedKey::from_noun(&arena, n1).expect("k1");
    let k2 = OrderedKey::from_noun(&arena, n2).expect("k2");
    let z = arena.atom_u64(0);

    // Order so `lo <gor hi`.
    let (lo_k, hi_k) = if k1.gor(&k2, &arena) {
        (k1, k2)
    } else {
        (k2, k1)
    };

    // 1. BST (`gor-tip`) violation: place `hi` in the LEFT child of `lo`.
    let left_hi = arena.tuple(&[hi_k.noun, z, z]);
    let bad_gor_tree = arena.tuple(&[lo_k.noun, left_hi, z]);
    let err = decode_zset_tap(&arena, bad_gor_tree, 16)
        .expect_err("gor-tip BST violation MUST be rejected");
    assert_eq!(err, ZoonError::NonCanonicalOrder);

    // 2. Heap (`mor-tip`) violation: choose root with LARGER `mor-tip` than its child, while preserving BST `gor-tip`!
    let (parent_mor_bad, child_mor_bad, on_left) = if lo_k.mor(&hi_k, &arena) {
        // `lo <mor hi`, so `hi` as root with `lo` as LEFT child satisfies BST (`lo <gor hi`)
        // but VIOLATES heap (`mor(hi, lo)` is false)!
        (hi_k.noun, lo_k.noun, true)
    } else {
        // `hi <mor lo`, so `lo` as root with `hi` as RIGHT child satisfies BST (`lo <gor hi`)
        // but VIOLATES heap (`mor(lo, hi)` is false)!
        (lo_k.noun, hi_k.noun, false)
    };
    let child_node = arena.tuple(&[child_mor_bad, z, z]);
    let bad_mor_tree = if on_left {
        arena.tuple(&[parent_mor_bad, child_node, z])
    } else {
        arena.tuple(&[parent_mor_bad, z, child_node])
    };
    let err = decode_zset_tap(&arena, bad_mor_tree, 16)
        .expect_err("mor-tip heap violation MUST be rejected");
    assert_eq!(err, ZoonError::NonCanonicalOrder);

    // Also rejected inside CoinbaseSplit::decode_v1 (z-map)!
    let v100 = arena.atom_u64(100);
    let p_root = arena.cell(parent_mor_bad, v100);
    let p_child = arena.cell(child_mor_bad, v100);
    let p_child_node = arena.tuple(&[p_child, z, z]);
    let bad_map = if on_left {
        arena.tuple(&[p_root, p_child_node, z])
    } else {
        arena.tuple(&[p_root, z, p_child_node])
    };
    let cb_err = CoinbaseSplit::decode_v1(&arena, bad_map)
        .expect_err("non-canonical z-map in CoinbaseSplit MUST be rejected");
    assert!(matches!(
        cb_err,
        nockr_primitives::block::BlockError::Zoon(ZoonError::NonCanonicalOrder)
    ));

    // Confirm canonical tree built via ZTree::insert passes AND taps in descending `gor-tip` order!
    let mut tree = ZTree::Empty;
    (tree, _) = tree.insert(&arena, lo_k, lo_k.noun);
    (tree, _) = tree.insert(&arena, hi_k, hi_k.noun);
    let canon_noun = tree.encode_noun(&mut arena, &|_, &nid| nid);
    validate_ztree_canonical(&arena, canon_noun, 16, |_, n| Ok(n)).expect("canonical ok");
    let tapped = decode_zset_tap(&arena, canon_noun, 16).expect("tap ok");
    assert_eq!(tapped, vec![hi_k.noun, lo_k.noun]);
}

#[test]
fn c2_duplicate_seed_v1_gift_inflation_rejected_on_decode() {
    let mut arena = NounArena::new();
    let seed = make_simple_seed_v1(make_digest(1), 500, make_digest(2));
    let seed_n = seed.encode_noun(&mut arena).expect("encode seed");
    let z = arena.atom_u64(0);
    // Malicious `(z-set seed)` containing the same seed twice to inflate output gift!
    let child = arena.tuple(&[seed_n, z, z]);
    let dup_seeds = arena.tuple(&[seed_n, child, z]);

    // Build `[%0 signature=~ seeds=dup_seeds fee=10]`.
    let tag0 = arena.atom_u64(0);
    let sig_empty = arena.atom_u64(0);
    let fee = arena.atom_u64(10);
    let body = arena.tuple(&[sig_empty, dup_seeds, fee]);
    let spend_noun = arena.cell(tag0, body);

    let err = SpendV1::decode_noun(&arena, spend_noun)
        .expect_err("duplicate SeedV1 in SpendV1.seeds MUST be rejected on decode");
    assert!(
        matches!(err, TxError::Zoon(ZoonError::DuplicateKey)),
        "expected DuplicateKey, got {err:?}"
    );
}

#[test]
fn c1_zmap_duplicate_keys_rejected_in_notedata_and_page_txids() {
    let mut arena = NounArena::new();
    let k = arena.atom_u64(tas(b"lock"));
    let v1 = arena.atom_u64(1);
    let v2 = arena.atom_u64(2);
    let p1 = arena.cell(k, v1);
    let p2 = arena.cell(k, v2);
    let z = arena.atom_u64(0);
    let child = arena.tuple(&[p2, z, z]);
    let dup_map = arena.tuple(&[p1, child, z]);

    let err = NoteData::decode_noun(&arena, dup_map)
        .expect_err("duplicate NoteData key MUST be rejected");
    assert!(matches!(err, TxError::Zoon(ZoonError::DuplicateKey)));

    let err2 = decode_zmap_tap(&arena, dup_map, 16)
        .expect_err("duplicate z-map key MUST be rejected");
    assert_eq!(err2, ZoonError::DuplicateKey);

    // Duplicate tx_id in a Page must also fail Page::decode_noun.
    let txid = make_digest(99);
    let txid_n = arena.encode_digest(&txid);
    let tx_child = arena.tuple(&[txid_n, z, z]);
    let dup_txids = arena.tuple(&[txid_n, tx_child, z]);

    let ver1 = arena.atom_u64(1);
    let dig_n = arena.encode_digest(&make_digest(100));
    let pow_n = arena.atom_u64(0);
    let par_n = arena.encode_digest(&make_digest(101));
    let cb_n = arena.atom_u64(0);
    let ts_n = arena.atom_u64(1);
    let ec_n = arena.atom_u64(0);
    let bn_n = BigNum::from_u64(1).encode_noun(&mut arena);
    let hgt_n = arena.atom_u64(1);
    let msg_n = arena.atom_u64(0);
    let body = arena.tuple(&[
        dig_n, pow_n, par_n, dup_txids, cb_n, ts_n, ec_n, bn_n, bn_n, hgt_n, msg_n,
    ]);
    let page_n = arena.cell(ver1, body);
    let perr = Page::decode_noun(&arena, page_n)
        .expect_err("duplicate tx_id in Page.tx_ids MUST be rejected");
    assert!(matches!(
        perr,
        nockr_primitives::block::BlockError::Zoon(ZoonError::DuplicateKey)
    ));
}

// ============================================================================
// [C3] Exact LockPrimitive::Pkh & unconditional witness.pkh verification
// ============================================================================

#[test]
fn c3_pkh_rejects_excess_sigs_extraneous_key_and_tim_only_bad_sig() {
    let sk1 = [1, 2, 3, 4, 5, 6, 7, 8];
    let sk2 = [9, 10, 11, 12, 13, 14, 15, 16];
    let sk3 = [17, 18, 19, 20, 21, 22, 23, 24];
    let dummy_msg = make_digest(1);
    let (pk1, _) = sign_affine(&sk1, &dummy_msg).expect("pk1");
    let (pk2, _) = sign_affine(&sk2, &dummy_msg).expect("pk2");
    let pkh1 = hash_cheetah_pubkey(&pk1).expect("pkh1");
    let pkh2 = hash_cheetah_pubkey(&pk2).expect("pkh2");
    let seed = make_simple_seed_v1(make_digest(50), 100, make_digest(51));

    // 1-of-2 PKH lock.
    let sc_1of2 = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh1, pkh2],
    }]);

    // Sanity: exact 1-of-2 valid signature succeeds!
    let (name_ok, spend_ok) = make_signed_v1_spend(sc_1of2.clone(), &[(sk1, false)], vec![seed.clone()], 10);
    let tx_ok = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_ok, spend_ok)],
    };
    assert_eq!(
        tx_ok
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .expect("valid 1-of-2 must pass"),
        1
    );

    // Case A: witness.pkh.len() == 2 > m == 1 (even though BOTH signatures are valid and allowed!) -> REJECTED!
    let (name_over, spend_over) =
        make_signed_v1_spend(sc_1of2.clone(), &[(sk1, false), (sk2, false)], vec![seed.clone()], 10);
    let tx_over = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_over, spend_over)],
    };
    assert!(
        tx_over
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "witness.pkh.len() > m MUST be rejected (tx-engine-1.hoon:2107)"
    );

    // Case B: witness.pkh.len() == 1 == m, but key sk3 is NOT in `hashes` (extraneous key) -> REJECTED!
    let (name_ext, spend_ext) =
        make_signed_v1_spend(sc_1of2, &[(sk3, false)], vec![seed.clone()], 10);
    let tx_ext = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_ext, spend_ext)],
    };
    assert!(
        tx_ext
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "extraneous PKH not in lock hashes MUST be rejected (tx-engine-1.hoon:2109)"
    );

    // Case C: `%tim`-only condition (no `%pkh` primitive at all!) with an INVALID signature in witness.pkh -> REJECTED!
    let sc_tim_only = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange {
            min: Some(1),
            max: None,
        },
    }]);
    let (name_tim, spend_tim_bad_sig) =
        make_signed_v1_spend(sc_tim_only.clone(), &[(sk1, true)], vec![seed.clone()], 10);
    let tx_tim_bad = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_tim, spend_tim_bad_sig)],
    };
    assert!(
        tx_tim_bad
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "invalid signature in witness.pkh MUST be rejected even on %tim-only spend condition"
    );

    // Case D (Pass 2A #5): `%tim`-only condition with a VALID Schnorr sig under an arbitrary
    // map key (`entry.pkh != hash(entry.pubkey)`) PASSES because `verify-signatures:spend-1` /
    // `signatures:pkh-signature` (`tx-engine-1.hoon:2240-2250`) verifies `[pk sig-hash sig]`
    // ignoring the map key, while `h == hash(pk)` is enforced strictly inside `pkh:check`
    // (`tx-engine-1.hoon:2111-2115`)!
    let (name_tim2, mut spend_tim_arb_key) =
        make_signed_v1_spend(sc_tim_only, &[(sk1, false)], vec![seed.clone()], 10);
    if let SpendV1::Witness { witness, .. } = &mut spend_tim_arb_key {
        witness.pkh[0].pkh = pkh2; // arbitrary map key != hash(pk1), but sig is valid!
    }
    let tx_tim_arb_key = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_tim2, spend_tim_arb_key)],
    };
    assert_eq!(
        tx_tim_arb_key
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .expect("%tim-only with valid sig under arbitrary map key MUST pass (tx-engine-1.hoon:2240-2250)"),
        1
    );

    // Case E (Pass 2A #5): `%pkh` condition with mismatched `entry.pkh != hash(entry.pubkey)`
    // (even though `entry.pkh` is in lock's `hashes` AND sig is valid under `entry.pubkey`!) -> REJECTED!
    let sc_pkh_only = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh2],
    }]);
    let (name_pkh_bad, mut spend_pkh_mismatch) =
        make_signed_v1_spend(sc_pkh_only, &[(sk1, false)], vec![seed], 10);
    if let SpendV1::Witness { witness, .. } = &mut spend_pkh_mismatch {
        witness.pkh[0].pkh = pkh2; // in `hashes`, valid sig for pk1, but hash(pk1) != pkh2!
    }
    let tx_pkh_mismatch = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_pkh_bad, spend_pkh_mismatch)],
    };
    assert!(
        tx_pkh_mismatch
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "%pkh lock MUST reject mismatched entry.pkh != hash(entry.pubkey) (tx-engine-1.hoon:2111-2115)"
    );
}

// ============================================================================
// [C4 & C8] Empty SpendCondition and empty SpendV1.seeds rejected
// ============================================================================

#[test]
fn c4_empty_spend_condition_rejected() {
    let empty_sc = SpendCondition(Vec::new());
    let sc_hash = empty_sc.hash_digest().expect("hash");
    let seed = make_simple_seed_v1(make_digest(11), 100, make_digest(12));
    let lmp = LockMerkleProof::Stub {
        spend_condition: empty_sc,
        axis: 1,
        proof: MerkleProof {
            root: sc_hash,
            path: Vec::new(),
        },
    };
    let name = NoteName::v1(
        sc_hash,
        &Source {
            hash: make_digest(13),
            is_coinbase: false,
        },
    );

    assert!(
        !lmp.check_authorization_leaf(),
        "empty SpendCondition must fail check_authorization_leaf"
    );
    assert!(
        !lmp.verify(name.first).expect("verify"),
        "empty SpendCondition must fail LockMerkleProof::verify"
    );

    let tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            name,
            SpendV1::Witness {
                witness: Witness {
                    lmp,
                    pkh: Vec::new(),
                    hax: Vec::new(),
                    tim: 0,
                    leaf_count: 10,
                },
                seeds: vec![seed],
                fee: 10,
            },
        )],
    };
    assert!(
        tx.verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "empty SpendCondition MUST be rejected in verify_all_witnesses_parallel"
    );
}

#[test]
fn c8_empty_spend_v1_seeds_rejected() {
    let sc_tim = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange::default(),
    }]);
    let (name, spend_empty_seeds) = make_signed_v1_spend(sc_tim, &[], Vec::new(), 10);
    assert!(
        spend_empty_seeds.validate_basic().is_err(),
        "empty SpendV1.seeds MUST fail validate_basic"
    );
    let tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name, spend_empty_seeds)],
    };
    assert!(
        tx.validate_basic().is_err(),
        "RawTxV1 with empty SpendV1.seeds MUST fail validate_basic"
    );
    assert!(
        tx.verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "RawTxV1 with empty SpendV1.seeds MUST fail verify_all_witnesses_parallel"
    );

    // Also test SpendV1::Legacy with empty seeds.
    let legacy_empty = SpendV1::Legacy {
        signature: Vec::new(),
        signature_leaf_count: 1,
        seeds: Vec::new(),
        fee: 10,
    };
    assert!(
        legacy_empty.validate_basic().is_err(),
        "empty Legacy SpendV1.seeds MUST fail validate_basic"
    );
}

// ============================================================================
// [C9] Exact NoteData merge order matching Hoon `~(tap ...)`
// ============================================================================

#[test]
fn c9_note_data_merge_order_matches_hoon_tap_order() {
    let shared_lock_root = make_digest(500);
    let key = tas(b"meta");

    // Create two seeds targeting the SAME `lock_root` with the SAME `NoteData` key `meta`
    // but DIFFERENT values AND different leaf counts (1 leaf vs 15 leaves).
    let seed_a = SeedV1 {
        output_source: None,
        lock_root: shared_lock_root,
        note_data: make_note_data_cell_leaves(key, 1),
        gift: 100,
        parent_hash: make_digest(601),
    };
    let seed_b = SeedV1 {
        output_source: None,
        lock_root: shared_lock_root,
        note_data: make_note_data_cell_leaves(key, 15),
        gift: 200,
        parent_hash: make_digest(602),
    };

    // Determine exact Hoon `~(tap z-in ...)` order by inserting both seeds into a canonical `ZTree`.
    let mut arena = NounArena::new();
    let n_a = seed_a.encode_noun(&mut arena).expect("enc a");
    let n_b = seed_b.encode_noun(&mut arena).expect("enc b");
    let ok_a = OrderedKey::from_noun(&arena, n_a).expect("ok a");
    let ok_b = OrderedKey::from_noun(&arena, n_b).expect("ok b");
    let mut zset = ZTree::Empty;
    (zset, _) = zset.insert(&arena, ok_a, &seed_a);
    (zset, _) = zset.insert(&arena, ok_b, &seed_b);
    let hoon_tap: Vec<&SeedV1> = zset.into_tap();
    assert_eq!(hoon_tap.len(), 2);

    // In Hoon `roll ~(tap z-in seeds)` with `~(uni z-by existing incoming)`, the LAST seed
    // in `tap` order (i.e. `hoon_tap[1]`) overwrites `hoon_tap[0]`!
    let expected_winning_val = hoon_tap[1].note_data.entries[&key].clone();
    let expected_losing_val = hoon_tap[0].note_data.entries[&key].clone();
    assert_ne!(
        expected_winning_val.leaf_count,
        expected_losing_val.leaf_count
    );

    let sc = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange::default(),
    }]);

    // Build TWO RawTxV1 instances with seeds pushed in OPPOSITE Vec orders (`[a, b]` vs `[b, a]`):
    // BOTH MUST produce the exact same Hoon `tap`-order winner in BOTH `build_outputs` AND `calculate_min_fee`!
    let (name1, sp_ab) =
        make_signed_v1_spend(sc.clone(), &[], vec![seed_a.clone(), seed_b.clone()], 1_000_000);
    let (name2, sp_ba) =
        make_signed_v1_spend(sc, &[], vec![seed_b, seed_a], 1_000_000);

    let tx_ab = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name1, sp_ab)],
    };
    let tx_ba = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name2, sp_ba)],
    };

    let out_ab = tx_ab.build_outputs(BYTHOS_PHASE_HEIGHT).expect("out_ab");
    let out_ba = tx_ba.build_outputs(BYTHOS_PHASE_HEIGHT).expect("out_ba");
    assert_eq!(out_ab.len(), 1);
    assert_eq!(out_ab, out_ba);
    assert_eq!(
        out_ab[0].note_data.entries[&key], expected_winning_val,
        "build_outputs MUST match Hoon ~(tap ...) overwrite order"
    );

    // Post-Bythos `calculate_min_fee` merges NoteData by lock_root and MUST agree bit-for-bit!
    let fee_ab = tx_ab
        .calculate_min_fee(BYTHOS_PHASE_HEIGHT)
        .expect("fee_ab");
    let fee_ba = tx_ba
        .calculate_min_fee(BYTHOS_PHASE_HEIGHT)
        .expect("fee_ba");
    assert_eq!(fee_ab, fee_ba);
    // Verify the exact fee uses `expected_winning_val.leaf_count` (words = 1 + 1 + leaf_count).
    let expected_seed_words = 2 + expected_winning_val.leaf_count;
    let expected_witness_words = tx_ab.spends[0].1.witness_leaf_count();
    let expected_fee = expected_seed_words * nockr_primitives::constants::BASE_FEE_NICKS
        + (expected_witness_words * nockr_primitives::constants::BASE_FEE_NICKS)
            / nockr_primitives::constants::INPUT_FEE_DIVISOR;
    assert_eq!(fee_ab, expected_fee);

    // Also verify cross-spend `~(tap z-by spends)` order when two distinct spends each emit one seed
    // targeting `shared_lock_root` with colliding `NoteData` key `meta`!
    let sc2 = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange::default(),
    }]);
    let name_x = NoteName::v1(
        sc2.hash_digest().expect("sc2"),
        &Source {
            hash: make_digest(701),
            is_coinbase: false,
        },
    );
    let name_y = NoteName::v1(
        sc2.hash_digest().expect("sc2"),
        &Source {
            hash: make_digest(702),
            is_coinbase: false,
        },
    );
    let seed_x = SeedV1 {
        output_source: None,
        lock_root: shared_lock_root,
        note_data: make_note_data_u64(key, 111),
        gift: 100,
        parent_hash: make_digest(703),
    };
    let seed_y = SeedV1 {
        output_source: None,
        lock_root: shared_lock_root,
        note_data: make_note_data_u64(key, 222),
        gift: 100,
        parent_hash: make_digest(704),
    };
    let mut sp_arena = NounArena::new();
    let nx_id = name_x.encode_noun(&mut sp_arena);
    let ny_id = name_y.encode_noun(&mut sp_arena);
    let ok_x = OrderedKey::from_noun(&sp_arena, nx_id).expect("ok_x");
    let ok_y = OrderedKey::from_noun(&sp_arena, ny_id).expect("ok_y");
    let mut sp_tree = ZTree::Empty;
    (sp_tree, _) = sp_tree.insert(&sp_arena, ok_x, &seed_x);
    (sp_tree, _) = sp_tree.insert(&sp_arena, ok_y, &seed_y);
    let sp_tap = sp_tree.into_tap();
    let expected_cross_val = sp_tap[1].note_data.entries[&key].clone();

    let make_sp = |s: SeedV1| SpendV1::Witness {
        witness: Witness {
            lmp: LockMerkleProof::Stub {
                spend_condition: sc2.clone(),
                axis: 1,
                proof: MerkleProof {
                    root: sc2.hash_digest().expect("sc2"),
                    path: Vec::new(),
                },
            },
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 10,
        },
        seeds: vec![s],
        fee: 100,
    };
    let tx_xy = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_x, make_sp(seed_x.clone())), (name_y, make_sp(seed_y.clone()))],
    };
    let tx_yx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_y, make_sp(seed_y)), (name_x, make_sp(seed_x))],
    };
    let out_xy = tx_xy.build_outputs(BYTHOS_PHASE_HEIGHT).expect("out_xy");
    let out_yx = tx_yx.build_outputs(BYTHOS_PHASE_HEIGHT).expect("out_yx");
    assert_eq!(out_xy, out_yx);
    assert_eq!(out_xy[0].note_data.entries[&key], expected_cross_val);
}

// ============================================================================
// [C10] Enforce based:belt-schnorr (< 2^32 limbs)
// ============================================================================

#[test]
fn c10_schnorr_sig_limb_ge_2_32_rejected() {
    let sk = [3, 4, 5, 6, 7, 8, 9, 10];
    let msg = make_digest(123);
    let (pk, valid_sig) = sign_affine(&sk, &msg).expect("sign");
    assert!(valid_sig.is_based());
    assert!(verify_belt_schnorr(&pk, &msg, &valid_sig).expect("valid"));

    // Corrupt a `chal` limb to `2^32` (valid Belt < PRIME, but INVALID `based:belt-schnorr`!).
    let mut bad_chal = valid_sig;
    bad_chal.chal[3] = Belt::new(BELT_SCHNORR_LIMB_LIMIT).expect("2^32 < PRIME");
    assert!(!bad_chal.is_based());
    assert!(matches!(
        belt_schnorr_t8_to_biguint(&bad_chal.chal),
        Err(CheetahError::NonCanonicalLimb(BELT_SCHNORR_LIMB_LIMIT))
    ));
    assert!(matches!(
        verify_belt_schnorr(&pk, &msg, &bad_chal),
        Err(CheetahError::NonCanonicalLimb(BELT_SCHNORR_LIMB_LIMIT))
    ));

    let mut arena = NounArena::new();
    let bad_chal_n = encode_schnorr_sig(&mut arena, &bad_chal);
    assert!(matches!(
        decode_schnorr_sig(&arena, bad_chal_n),
        Err(TxError::Cheetah(CheetahError::NonCanonicalLimb(
            BELT_SCHNORR_LIMB_LIMIT
        )))
    ));

    // Corrupt a `sig` limb to `2^32 + 7`.
    let mut bad_resp = valid_sig;
    bad_resp.sig[7] = Belt::new(BELT_SCHNORR_LIMB_LIMIT + 7).expect("belt");
    assert!(!bad_resp.is_based());
    assert!(matches!(
        verify_belt_schnorr(&pk, &msg, &bad_resp),
        Err(CheetahError::NonCanonicalLimb(_))
    ));
    let bad_resp_n = encode_schnorr_sig(&mut arena, &bad_resp);
    assert!(matches!(
        decode_schnorr_sig(&arena, bad_resp_n),
        Err(TxError::Cheetah(CheetahError::NonCanonicalLimb(_)))
    ));
}

// ============================================================================
// [C11, H2, H3, M1] NoteData key >= PRIME, Witness.tim != 0, BigNum trailing 0, Stub.axis >= PRIME
// ============================================================================

#[test]
fn c11_notedata_key_ge_prime_rejected() {
    let mut arena = NounArena::new();
    let bad_key = arena.atom_u64(PRIME); // == PRIME, NOT based!
    let val = arena.atom_u64(1);
    let pair = arena.cell(bad_key, val);
    let z = arena.atom_u64(0);
    let tree = arena.tuple(&[pair, z, z]);

    assert!(
        NoteData::decode_noun(&arena, tree).is_err(),
        "NoteData key >= PRIME MUST be rejected on decode"
    );

    // Also rejected in `NoteData::hash_digest` if constructed directly in Rust!
    let nd = make_note_data_u64(PRIME, 1);
    assert!(
        nd.hash_digest().is_err(),
        "NoteData::hash_digest MUST reject key >= PRIME"
    );
}

#[test]
fn h2_witness_nonzero_tim_rejected() {
    let sc = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange::default(),
    }]);
    let sc_hash = sc.hash_digest().expect("sc hash");
    let lmp = LockMerkleProof::Stub {
        spend_condition: sc,
        axis: 1,
        proof: MerkleProof {
            root: sc_hash,
            path: Vec::new(),
        },
    };
    let bad_witness = Witness {
        lmp,
        pkh: Vec::new(),
        hax: Vec::new(),
        tim: 1, // MUST be 0 (~)
        leaf_count: 10,
    };

    // 1. Rejected on noun decode.
    let mut arena = NounArena::new();
    let wit_n = bad_witness.encode_noun(&mut arena).expect("encode");
    assert!(
        Witness::decode_noun(&arena, wit_n).is_err(),
        "Witness.tim != 0 MUST be rejected on decode"
    );

    // 2. Rejected on validate_basic / verify_all_witnesses_parallel even if Rust-constructed!
    let name = NoteName::v1(
        sc_hash,
        &Source {
            hash: make_digest(200),
            is_coinbase: false,
        },
    );
    let tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            name,
            SpendV1::Witness {
                witness: bad_witness,
                seeds: vec![make_simple_seed_v1(make_digest(201), 50, make_digest(202))],
                fee: 10,
            },
        )],
    };
    assert!(
        tx.verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "Witness.tim != 0 MUST be rejected in verify_all_witnesses_parallel"
    );
}

#[test]
fn h3_bignum_trailing_zero_limbs_rejected() {
    let mut arena = NounArena::new();
    let tag = arena.atom_u64(TAS_BN);

    // Canonical zero `[%bn ~[0]]` -> OK.
    let l0 = arena.atom_u64(0);
    let zero_list = arena.list(&[l0]);
    let bn_zero = arena.cell(tag, zero_list);
    assert_eq!(
        BigNum::decode_noun(&arena, bn_zero).expect("canonical 0"),
        BigNum::zero()
    );

    // Canonical `2^32` `[%bn ~[0 1]]` -> OK (leading zero limb is low limb, high limb is 1!).
    let l1 = arena.atom_u64(1);
    let two32_list = arena.list(&[l0, l1]);
    let bn_two32 = arena.cell(tag, two32_list);
    assert_eq!(
        BigNum::decode_noun(&arena, bn_two32).expect("canonical 2^32"),
        BigNum::from_u64(1u64 << 32)
    );

    // Non-canonical `[%bn ~[1 0]]` -> REJECTED!
    let bad_list1 = arena.list(&[l1, l0]);
    let bad_bn1 = arena.cell(tag, bad_list1);
    assert!(
        BigNum::decode_noun(&arena, bad_bn1).is_err(),
        "[%bn ~[1 0]] trailing zero limb MUST be rejected"
    );

    // Non-canonical `[%bn ~[0 0]]` -> REJECTED!
    let bad_list2 = arena.list(&[l0, l0]);
    let bad_bn2 = arena.cell(tag, bad_list2);
    assert!(
        BigNum::decode_noun(&arena, bad_bn2).is_err(),
        "[%bn ~[0 0]] trailing zero limb MUST be rejected"
    );
}

#[test]
fn m1_stub_lmp_axis_ge_prime_rejected_even_during_fund_recovery() {
    let fund_pkhs: Vec<Digest> = FUND_MULTISIG_PKHS_B58
        .iter()
        .map(|s| Digest::from_base58(s).expect("fund pkh"))
        .collect();
    let fund_sc = SpendCondition(vec![LockPrimitive::Pkh {
        m: 3,
        hashes: fund_pkhs,
    }]);
    assert_eq!(
        fund_sc.hash_digest().expect("fund sc hash"),
        *PROTOCOL_FUND_ADDRESS
    );

    let bad_stub = LockMerkleProof::Stub {
        spend_condition: fund_sc,
        axis: PRIME, // == PRIME, NOT based!
        proof: MerkleProof {
            root: Digest::ZERO,
            path: Vec::new(),
        },
    };

    // 1. Rejected on decode_noun.
    let mut arena = NounArena::new();
    let stub_n = bad_stub.encode_noun(&mut arena).expect("encode stub");
    assert!(
        LockMerkleProof::decode_noun(&arena, stub_n).is_err(),
        "Stub LMP axis >= PRIME MUST be rejected on decode"
    );

    // 2. Rejected on hash_digest.
    assert!(
        bad_stub.hash_digest().is_err(),
        "Stub LMP axis >= PRIME MUST be rejected in hash_digest"
    );

    // 3. Rejected in verify_all_witnesses_parallel EVEN on a protocol-fund recovery note!
    let fund_note_name = NoteName {
        first: *FUND_NOTE_FIRSTNAME,
        last: make_digest(888),
    };
    let tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            fund_note_name,
            SpendV1::Witness {
                witness: Witness {
                    lmp: bad_stub,
                    pkh: Vec::new(),
                    hax: Vec::new(),
                    tim: 0,
                    leaf_count: 10,
                },
                seeds: vec![make_simple_seed_v1(make_digest(889), 100, make_digest(890))],
                fee: 10,
            },
        )],
    };
    assert!(
        tx.verify_all_witnesses_parallel(198_708, None).is_err(),
        "Stub LMP axis >= PRIME MUST be rejected even during protocol-fund recovery"
    );
}

// ============================================================================
// [C13 & C14-primitives] RawTxV0 forged signature, based:sig, TimeLockRange,
// empty inputs, duplicate SeedV0, and reconcile/convert-from-intent
// ============================================================================

#[test]
fn c13_forged_raw_tx_v0_signature_returns_invalid_signature() {
    let sk = [31, 32, 33, 34, 35, 36, 37, 38];
    let dummy = make_digest(1);
    let (pk, _) = sign_affine(&sk, &dummy).expect("pk");
    let lock = LockV0 {
        m: 1,
        pubkeys: vec![pk],
    };
    let src = Source {
        hash: make_digest(300),
        is_coinbase: false,
    };
    let tl = TimeLockIntent(None);
    let name = NoteName::v0(&lock, &src, &tl).expect("name");
    let note = NoteV0 {
        origin_page: 10,
        timelock: tl,
        name,
        sig: lock.clone(),
        source: src,
        assets: 1000,
    };
    let seed = SeedV0 {
        output_source: None,
        recipient: lock,
        timelock_intent: TimeLockIntent(None),
        gift: 900,
        parent_hash: note.hash_digest().expect("note hash"),
    };
    let mut spend = SpendV0 {
        signature: None,
        seeds: vec![seed],
        fee: 100,
    };
    let sig_hash = spend.sig_hash().expect("sig_hash");
    let (pk_check, valid_sig) = sign_affine(&sk, &sig_hash).expect("sign");
    assert_eq!(pk_check, pk);

    // Genuine signature passes.
    spend.signature = Some(vec![LegacySigEntry {
        pubkey: pk,
        sig: valid_sig,
    }]);
    let valid_tx = RawTxV0 {
        id: Digest::ZERO,
        inputs: vec![(name, note.clone(), spend.clone())],
        timelock_range: TimeLockRange::default(),
        total_fees: 100,
    };
    assert_eq!(valid_tx.verify_signatures_parallel().expect("valid v0"), 1);

    // Forged signature MUST return `Err(TxError::InvalidSignature)`!
    let mut forged_sig = valid_sig;
    forged_sig.sig[0] = Belt::from_reduced(forged_sig.sig[0].as_u64() ^ 1);
    spend.signature = Some(vec![LegacySigEntry {
        pubkey: pk,
        sig: forged_sig,
    }]);
    let forged_tx = RawTxV0 {
        id: Digest::ZERO,
        inputs: vec![(name, note, spend)],
        timelock_range: TimeLockRange::default(),
        total_fees: 100,
    };
    let err = forged_tx
        .verify_signatures_parallel()
        .expect_err("forged RawTxV0 signature MUST fail");
    assert_eq!(err, TxError::InvalidSignature);
}

#[test]
fn c14_timelock_range_v0_normalization_vs_verbatim_decode_and_v0_invariants() {
    // 1. Exact Hoon `new:timelock-range` (`tx-engine-0.hoon:1353-1361`) & `convert-from-intent`
    //    (`tx-engine-0.hoon:1310-1314`, `CORE-M1`):
    //    - `new:timelock-range` maps single `Some(0)` -> `None`, and on `(Some(0), Some(0))`
    //      substitutes original sample `min = Some(0)` on line 1360 -> `[Some(0), None]`.
    //    - `TimeLockRange::decode_noun` and `convert-from-intent` preserve `Some(0)` verbatim;
    //      `convert-from-intent` collapses ONLY `[~ [~ ~] [~ ~]]` -> `~`.
    assert_eq!(
        TimeLockRange::new_v0_normalized(Some(0), Some(0)),
        TimeLockRange {
            min: Some(0),
            max: None
        }
    );
    assert_eq!(
        TimeLockRange::new_v0_normalized(Some(10), Some(0)),
        TimeLockRange {
            min: Some(10),
            max: None
        }
    );
    assert_eq!(
        TimeLockRange::new_v0_normalized(Some(0), Some(20)),
        TimeLockRange {
            min: None,
            max: Some(20)
        }
    );

    let mut arena = NounArena::new();
    let raw_range = TimeLockRange {
        min: Some(10),
        max: Some(0),
    };
    let raw_range_n = raw_range.encode_noun(&mut arena);
    let decoded = TimeLockRange::decode_noun(&arena, raw_range_n).expect("decode range");
    assert_eq!(
        decoded, raw_range,
        "TimeLockRange::decode_noun MUST preserve Some(0) verbatim (NEVER strip to None!)"
    );

    let intent_empty = TimeLockIntent(Some((TimeLockRange::default(), TimeLockRange::default())));
    assert_eq!(intent_empty.into_canonical_timelock(), TimeLockIntent(None));
    let intent_zeros = TimeLockIntent(Some((
        TimeLockRange {
            min: Some(0),
            max: Some(0),
        },
        TimeLockRange {
            min: None,
            max: Some(0),
        },
    )));
    assert_eq!(
        intent_zeros.into_canonical_timelock(),
        intent_zeros,
        "convert-from-intent preserves [~ 0] bounds verbatim (tx-engine-0.hoon:1310-1314)"
    );

    // 2. LockV0::decode_noun enforces m <= 255, pubkeys.len() <= 255, and !pt.inf.
    let z = arena.atom_u64(0);
    let pk_n = encode_cheetah_point(&mut arena, &A_GEN);
    let single_pk_set = arena.tuple(&[pk_n, z, z]);
    let m_256 = arena.atom_u64(256);
    let bad_m_lock = arena.cell(m_256, single_pk_set);
    assert!(
        LockV0::decode_noun(&arena, bad_m_lock).is_err(),
        "LockV0 m > 255 MUST be rejected"
    );

    let inf_n = encode_cheetah_point(&mut arena, &A_ID);
    let inf_set = arena.tuple(&[inf_n, z, z]);
    let m_1 = arena.atom_u64(1);
    let bad_inf_lock = arena.cell(m_1, inf_set);
    assert!(
        LockV0::decode_noun(&arena, bad_inf_lock).is_err(),
        "LockV0 point-at-infinity pubkey MUST be rejected"
    );
    let too_many_pks = LockV0 {
        m: 1,
        pubkeys: vec![A_GEN; 256],
    };
    assert!(
        too_many_pks.validate_based().is_err(),
        "LockV0 with 256 pubkeys (> 255) MUST be rejected"
    );

    // 3. RawTxV0 empty inputs rejected.
    let empty_v0 = RawTxV0 {
        id: Digest::ZERO,
        inputs: Vec::new(),
        timelock_range: TimeLockRange::default(),
        total_fees: 0,
    };
    assert!(
        empty_v0.build_outputs(100).is_err(),
        "empty RawTxV0.inputs MUST fail build_outputs"
    );
    assert!(
        empty_v0.verify_signatures_parallel().is_err(),
        "empty RawTxV0.inputs MUST fail verify_signatures_parallel"
    );

    // 4. Duplicate identical SeedV0 across two inputs MUST be rejected in build_outputs!
    let lock = LockV0 {
        m: 1,
        pubkeys: vec![A_GEN],
    };
    let n1 = NoteName::v0(
        &lock,
        &Source {
            hash: make_digest(401),
            is_coinbase: false,
        },
        &TimeLockIntent(None),
    )
    .expect("n1");
    let n2 = NoteName::v0(
        &lock,
        &Source {
            hash: make_digest(402),
            is_coinbase: false,
        },
        &TimeLockIntent(None),
    )
    .expect("n2");
    let note1 = NoteV0 {
        origin_page: 1,
        timelock: TimeLockIntent(None),
        name: n1,
        sig: lock.clone(),
        source: Source {
            hash: make_digest(401),
            is_coinbase: false,
        },
        assets: 100,
    };
    let note2 = NoteV0 {
        origin_page: 2,
        timelock: TimeLockIntent(None),
        name: n2,
        sig: lock.clone(),
        source: Source {
            hash: make_digest(402),
            is_coinbase: false,
        },
        assets: 100,
    };
    let dup_seed = SeedV0 {
        output_source: None,
        recipient: lock,
        timelock_intent: TimeLockIntent(None),
        gift: 90,
        parent_hash: make_digest(403),
    };
    let tx_dup_seed = RawTxV0 {
        id: Digest::ZERO,
        inputs: vec![
            (
                n1,
                note1,
                SpendV0 {
                    signature: None,
                    seeds: vec![dup_seed.clone()],
                    fee: 10,
                },
            ),
            (
                n2,
                note2,
                SpendV0 {
                    signature: None,
                    seeds: vec![dup_seed],
                    fee: 10,
                },
            ),
        ],
        timelock_range: TimeLockRange::default(),
        total_fees: 20,
    };
    assert!(
        tx_dup_seed.build_outputs(100).is_err(),
        "duplicate identical SeedV0 across two inputs MUST be rejected (tx-engine-0.hoon:1033-1035)"
    );
}

// ============================================================================
// [H6] Exact ai-pow-artifact-resource-ok & PowArtifact::size_bits
// ============================================================================

fn build_ai_pow_noun(
    arena: &mut NounArena,
    nonce_len: u64,
    nonce_data: &[u8],
    cert_tag: u64,
    cert_len: u64,
    cert_data: &[u8],
) -> nockr_primitives::noun::NounId {
    let tag = arena.atom_u64(TAS_AI_POW);
    let n_len = arena.atom_u64(nonce_len);
    let n_dat = arena.atom_bytes_le(nonce_data);
    let nonce = arena.cell(n_len, n_dat);

    let version = arena.atom_u64(1);
    let p0 = arena.atom_u64(64);
    let p1 = arena.atom_u64(64);
    let p2 = arena.atom_u64(64);
    let p3 = arena.atom_u64(4);
    let p4 = arena.atom_u64(16);
    let p5 = arena.atom_u64(20);
    let params = arena.tuple(&[p0, p1, p2, p3, p4, p5]);
    let found_idx = arena.atom_u64(0);
    let trace_height = arena.atom_u64(1024);
    let commitments = arena.atom_u64(0);
    let public_inputs = arena.atom_u64(0);

    let c_tag = arena.atom_u64(cert_tag);
    let c_len = arena.atom_u64(cert_len);
    let c_dat = arena.atom_bytes_le(cert_data);
    let inner_cert = arena.tuple(&[c_tag, c_len, c_dat]);

    let cert = arena.tuple(&[
        version,
        params,
        found_idx,
        trace_height,
        commitments,
        public_inputs,
        inner_cert,
    ]);
    let body = arena.cell(nonce, cert);
    arena.cell(tag, body)
}

#[test]
fn h6_ai_pow_artifact_resource_ok_and_size_bits() {
    let expected_fallback_hash = hash_pair(
        hash_leaf_belt(Belt::from_reduced(TAS_AI_POW)),
        hash_leaf_belt(Belt::ZERO),
    );
    let expected_max_bits = (AI_POW_MAX_ARTIFACT_JAM_BYTES as u64) * 8;

    // 1. Valid compact AI-PoW envelope passes resource_ok and charges actual jam_bit_len.
    let mut arena = NounArena::new();
    let valid_n = build_ai_pow_noun(&mut arena, 32, &[0xab; 32], TAS_BYTES, 64, &[0xcd; 64]);
    let valid_pow = PowArtifact::decode_noun(&arena, valid_n).expect("valid ai-pow");
    match &valid_pow {
        PowArtifact::Ai(ai) => {
            assert!(ai.resource_ok, "valid compact AI-PoW must pass resource_ok");
            assert_eq!(valid_pow.size_bits(), ai.jam_bit_len);
            assert_ne!(valid_pow.hash_for_block_id(), expected_fallback_hash);
        }
        PowArtifact::Zk(_) | PowArtifact::InvalidZk { .. } => panic!("expected Ai"),
    }

    // 2. Malformed cases -> `resource_ok == false`, hashes `[%ai-pow 0]`, `size_bits() == 4_194_304 * 8`!
    let bad_cases: Vec<(&str, nockr_primitives::noun::NounId)> = vec![
        (
            "nonce len == 0",
            build_ai_pow_noun(&mut arena, 0, &[], TAS_BYTES, 16, &[1; 16]),
        ),
        (
            "nonce met3(data) > len",
            build_ai_pow_noun(&mut arena, 4, &[0xff; 5], TAS_BYTES, 16, &[1; 16]),
        ),
        (
            "nonce len > 1_048_576",
            build_ai_pow_noun(
                &mut arena,
                AI_POW_MAX_ATOM_BYTES as u64 + 1,
                &[1],
                TAS_BYTES,
                16,
                &[1; 16],
            ),
        ),
        (
            "cert missing %bytes tag",
            build_ai_pow_noun(&mut arena, 16, &[1; 16], tas(b"seq"), 16, &[1; 16]),
        ),
        (
            "cert len == 150_000 (not strictly < 150_000)",
            build_ai_pow_noun(
                &mut arena,
                16,
                &[1; 16],
                TAS_BYTES,
                AI_POW_MAX_COMPACT_CERT_BYTES as u64,
                &[1],
            ),
        ),
        (
            "cert met3(data) > len",
            build_ai_pow_noun(&mut arena, 16, &[1; 16], TAS_BYTES, 4, &[0xff; 5]),
        ),
        (
            "bare [%ai-pow 0] non-envelope",
            {
                let t = arena.atom_u64(TAS_AI_POW);
                let z = arena.atom_u64(0);
                arena.cell(t, z)
            },
        ),
    ];

    for (label, bad_n) in bad_cases {
        let ai = AiPowArtifactRaw::from_noun(&arena, bad_n).expect("from_noun");
        assert!(!ai.resource_ok, "{label}: MUST fail resource_ok");
        let pow = PowArtifact::Ai(ai);
        assert_eq!(
            pow.hash_for_block_id(),
            expected_fallback_hash,
            "{label}: MUST hash [%ai-pow 0]"
        );
        assert_eq!(
            pow.size_bits(),
            expected_max_bits,
            "{label}: MUST return 4_194_304 * 8 bits"
        );
    }
}

// ============================================================================
// Dense 28,500 Legacy AI-PoW Checkpoints Spot-Checks
// ============================================================================

#[derive(Deserialize)]
struct GoldenBlockHeader {
    height: u64,
    id: String,
}

#[test]
fn legacy_ai_checkpoints_28500_spot_check_and_golden_126000_match() {
    assert_eq!(LEGACY_AI_CHECKPOINT_START, 126_000);
    assert_eq!(LEGACY_AI_CHECKPOINT_END_EXCL, 154_500);
    assert_eq!(LEGACY_AI_CHECKPOINT_COUNT, 28_500);

    // Out-of-range boundaries return None.
    assert_eq!(legacy_ai_checkpoint_at(125_999), None);
    assert_eq!(legacy_ai_checkpoint_at(154_500), None);
    assert_eq!(legacy_ai_checkpoint_at(0), None);
    assert_eq!(legacy_ai_checkpoint_at(u64::MAX), None);

    // Load golden block 126_000 and verify exact digest match!
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let raw = std::fs::read_to_string(&path).expect("read golden_blocks.json");
    let blocks: Vec<GoldenBlockHeader> = serde_json::from_str(&raw).expect("parse golden_blocks");
    let b126k = blocks
        .iter()
        .find(|b| b.height == 126_000)
        .expect("golden block 126_000 present");
    let expected_126k = Digest::from_base58(&b126k.id).expect("b126k digest");
    assert_eq!(
        legacy_ai_checkpoint_at(126_000),
        Some(expected_126k),
        "legacy_ai_checkpoint_at(126_000) MUST match golden mainnet block 126_000"
    );
    assert_eq!(checkpoint_at(126_000), Some(expected_126k));

    // Verify last entry `154_499` is valid and non-zero.
    let cp_last = legacy_ai_checkpoint_at(154_499).expect("154_499 checkpoint must exist");
    assert_ne!(cp_last, Digest::ZERO);
    assert_eq!(checkpoint_at(154_499), Some(cp_last));

    // Verify ALL 28,500 entries decode cleanly and are non-zero.
    let mut count = 0usize;
    for h in LEGACY_AI_CHECKPOINT_START..LEGACY_AI_CHECKPOINT_END_EXCL {
        let d = legacy_ai_checkpoint_at(h)
            .unwrap_or_else(|| panic!("missing legacy AI checkpoint at height {h}"));
        assert_ne!(d, Digest::ZERO, "zero digest at height {h}");
        count += 1;
    }
    assert_eq!(count, 28_500);
}

// ============================================================================
// [Pass 2A #1] TimeLockRange::decode_noun preserves [~ 0], distinct Tip5 hash,
// and %tim upper-bound checks for abs.max = Some(0) / rel.max = Some(0)
// ============================================================================

#[test]
fn pass2a_1_timelock_some_zero_hash_and_tim_upper_bounds() {
    let mut arena = NounArena::new();

    // 1. `[~ 0]` vs `~` round-trip verbatim through decode_noun and hash distinctly!
    let range_none = TimeLockRange {
        min: None,
        max: None,
    };
    let range_min_zero = TimeLockRange {
        min: Some(0),
        max: None,
    };
    let range_max_zero = TimeLockRange {
        min: None,
        max: Some(0),
    };
    let range_both_zero = TimeLockRange {
        min: Some(0),
        max: Some(0),
    };

    for r in [range_none, range_min_zero, range_max_zero, range_both_zero] {
        let n = r.encode_noun(&mut arena);
        let dec = TimeLockRange::decode_noun(&arena, n).expect("decode verbatim");
        assert_eq!(dec, r);
    }

    let h_leaf_0 = hash_leaf_belt(Belt::ZERO);
    let h_some_0 = hash_pair(h_leaf_0, h_leaf_0);
    assert_ne!(h_leaf_0, h_some_0);
    assert_eq!(
        range_none.hash_digest().expect("h none"),
        hash_pair(h_leaf_0, h_leaf_0)
    );
    assert_eq!(
        range_min_zero.hash_digest().expect("h min 0"),
        hash_pair(h_some_0, h_leaf_0)
    );
    assert_eq!(
        range_max_zero.hash_digest().expect("h max 0"),
        hash_pair(h_leaf_0, h_some_0)
    );
    assert_eq!(
        range_both_zero.hash_digest().expect("h both 0"),
        hash_pair(h_some_0, h_some_0)
    );
    assert_ne!(
        range_max_zero.hash_digest().expect("h max 0"),
        range_none.hash_digest().expect("h none")
    );

    // 2. `%tim` with `abs.max = Some(0)` MUST reject at any height > 0 and pass at height == 0!
    let seed = make_simple_seed_v1(make_digest(901), 100, make_digest(902));
    let sc_abs_zero = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange {
            min: None,
            max: Some(0),
        },
    }]);
    let (name_abs, spend_abs) =
        make_signed_v1_spend(sc_abs_zero, &[], vec![seed.clone()], 10);
    let tx_abs = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_abs, spend_abs)],
    };
    // Also verify noun round-trip preserves `abs.max == Some(0)`!
    let tx_abs_n = tx_abs.encode_noun(&mut arena).expect("enc tx_abs");
    let tx_abs_dec = RawTxV1::decode_noun(&arena, tx_abs_n).expect("dec tx_abs");
    assert!(
        tx_abs_dec.verify_all_witnesses_parallel(1, None).is_err(),
        "abs.max = Some(0) MUST reject at height 1 (> 0)"
    );
    assert!(
        tx_abs_dec
            .verify_all_witnesses_parallel(BYTHOS_PHASE_HEIGHT, None)
            .is_err(),
        "abs.max = Some(0) MUST reject at Bythos height (> 0)"
    );
    assert_eq!(
        tx_abs_dec
            .verify_all_witnesses_parallel(0, None)
            .expect("abs.max = Some(0) passes at height 0"),
        0
    );

    // 3. `%tim` with `rel.max = Some(0)` MUST reject at `height > since` and pass at `height == since`!
    let sc_rel_zero = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange {
            min: None,
            max: Some(0),
        },
        abs: TimeLockRange::default(),
    }]);
    let (name_rel, spend_rel) = make_signed_v1_spend(sc_rel_zero, &[], vec![seed], 10);
    let tx_rel = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(name_rel, spend_rel)],
    };
    let tx_rel_n = tx_rel.encode_noun(&mut arena).expect("enc tx_rel");
    let tx_rel_dec = RawTxV1::decode_noun(&arena, tx_rel_n).expect("dec tx_rel");

    let mut origins = std::collections::HashMap::new();
    origins.insert(name_rel, 60_000u64);
    assert!(
        tx_rel_dec
            .verify_all_witnesses_parallel(60_001, Some(&origins))
            .is_err(),
        "rel.max = Some(0) MUST reject at height > since (60_001 > 60_000 + 0)"
    );
    assert_eq!(
        tx_rel_dec
            .verify_all_witnesses_parallel(60_000, Some(&origins))
            .expect("rel.max = Some(0) passes at height == since (60_000 <= 60_000 + 0)"),
        0
    );
}

// ============================================================================
// [Pass 2A #2] RawTxV1::build_outputs Hoon validate:output assets-check
// ============================================================================

#[test]
fn pass2a_2_v1_build_outputs_rejects_duplicate_seed_allows_distinct_output_source() {
    let shared_lock_root = make_digest(910);
    let sc = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange::default(),
    }]);
    let sc_hash = sc.hash_digest().expect("sc hash");
    let name_a = NoteName::v1(
        sc_hash,
        &Source {
            hash: make_digest(911),
            is_coinbase: false,
        },
    );
    let name_b = NoteName::v1(
        sc_hash,
        &Source {
            hash: make_digest(912),
            is_coinbase: false,
        },
    );
    let make_spend = |seed: SeedV1| SpendV1::Witness {
        witness: Witness {
            lmp: LockMerkleProof::Stub {
                spend_condition: sc.clone(),
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            },
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 10,
        },
        seeds: vec![seed],
        fee: 100,
    };

    // 1. Two spends with IDENTICAL `SeedV1` (gift = 500 > 0) -> MUST be rejected!
    let identical_seed = SeedV1 {
        output_source: None,
        lock_root: shared_lock_root,
        note_data: NoteData::empty(),
        gift: 500,
        parent_hash: make_digest(913),
    };
    let tx_dup = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![
            (name_a, make_spend(identical_seed.clone())),
            (name_b, make_spend(identical_seed.clone())),
        ],
    };
    let err = tx_dup
        .build_outputs(BYTHOS_PHASE_HEIGHT)
        .expect_err("duplicate identical SeedV1 with gift > 0 across two spends MUST be rejected");
    assert_eq!(err, TxError::ValueConservation);

    // 2. Two spends with identical `SeedV1` EXCEPT differing `output_source` -> MUST PASS!
    let seed_with_os = SeedV1 {
        output_source: Some(Source {
            hash: make_digest(914),
            is_coinbase: false,
        }),
        ..identical_seed.clone()
    };
    let tx_diff_os = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![
            (name_a, make_spend(identical_seed)),
            (name_b, make_spend(seed_with_os)),
        ],
    };
    let outs = tx_diff_os
        .build_outputs(BYTHOS_PHASE_HEIGHT)
        .expect("two seeds differing only in output_source MUST pass assets-check");
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].assets, 1_000);

    // 3. Duplicate identical `SeedV1` with `gift == 0` -> dedup_gift (0) == total_gift (0) -> PASSES!
    let zero_seed = SeedV1 {
        output_source: None,
        lock_root: shared_lock_root,
        note_data: NoteData::empty(),
        gift: 0,
        parent_hash: make_digest(915),
    };
    let tx_zero_dup = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![
            (name_a, make_spend(zero_seed.clone())),
            (name_b, make_spend(zero_seed)),
        ],
    };
    let zero_outs = tx_zero_dup
        .build_outputs(BYTHOS_PHASE_HEIGHT)
        .expect("duplicate zero-gift seed satisfies dedup_gift == total_gift");
    assert_eq!(zero_outs.len(), 1);
    assert_eq!(zero_outs[0].assets, 0);
}

// ============================================================================
// [Pass 2A #7] Strict Page::decode_wire_noun vs Page::decode_local_noun
// ============================================================================

#[test]
fn pass2a_7_page_decode_wire_rejects_local_atom_pow_while_local_accepts() {
    let mut arena = NounArena::new();

    // Build a valid compact AI-PoW cell noun and its jammed bytes.
    let ai_pow_cell = build_ai_pow_noun(&mut arena, 32, &[0xab; 32], TAS_BYTES, 64, &[0xcd; 64]);
    let ai_pow_jam = jam(&arena, ai_pow_cell).expect("jam ai_pow").bytes;
    let ai_pow_atom = arena.atom_bytes_le(&ai_pow_jam);

    let z = arena.atom_u64(0);
    let ver1 = arena.atom_u64(1);
    let dig_n = arena.encode_digest(&make_digest(920));
    let par_n = arena.encode_digest(&make_digest(921));
    let bn_n = BigNum::from_u64(1000).encode_noun(&mut arena);
    let ts_n = arena.atom_u64(10);
    let ec_n = arena.atom_u64(1);
    let hgt_n = arena.atom_u64(130_000);

    // 1. `local-page`: `pow = [~ atom]`
    let local_pow_unit = arena.cell(z, ai_pow_atom);
    let local_body = arena.tuple(&[
        dig_n,
        local_pow_unit,
        par_n,
        z,
        z,
        ts_n,
        ec_n,
        bn_n,
        bn_n,
        hgt_n,
        z,
    ]);
    let local_page_n = arena.cell(ver1, local_body);
    let local_page_jam = jam(&arena, local_page_n).expect("jam local page").bytes;

    assert!(
        Page::decode_wire_noun(&arena, local_page_n).is_err(),
        "Page::decode_wire_noun MUST reject local-page atom u.pow"
    );
    assert!(
        Page::decode_wire_jam(&local_page_jam).is_err(),
        "Page::decode_wire_jam MUST reject local-page atom u.pow"
    );
    let decoded_local = Page::decode_local_noun(&arena, local_page_n)
        .expect("Page::decode_local_noun MUST accept local-page atom u.pow");
    assert!(matches!(decoded_local.pow, Some(PowArtifact::Ai(_))));
    let decoded_compat = Page::decode_noun(&arena, local_page_n)
        .expect("Page::decode_noun delegates to decode_local_noun");
    assert!(matches!(decoded_compat.pow, Some(PowArtifact::Ai(_))));

    // 2. Wire `page:t`: `pow = [~ cell]` -> ACCEPTED by BOTH wire & local decoders!
    let wire_pow_unit = arena.cell(z, ai_pow_cell);
    let wire_body = arena.tuple(&[
        dig_n,
        wire_pow_unit,
        par_n,
        z,
        z,
        ts_n,
        ec_n,
        bn_n,
        bn_n,
        hgt_n,
        z,
    ]);
    let wire_page_n = arena.cell(ver1, wire_body);
    let wire_page_jam = jam(&arena, wire_page_n).expect("jam wire page").bytes;

    let decoded_wire = Page::decode_wire_noun(&arena, wire_page_n)
        .expect("Page::decode_wire_noun MUST accept wire page cell u.pow");
    assert!(matches!(decoded_wire.pow, Some(PowArtifact::Ai(_))));
    let decoded_wire_j = Page::decode_wire_jam(&wire_page_jam)
        .expect("Page::decode_wire_jam MUST accept wire page cell u.pow");
    assert!(matches!(decoded_wire_j.pow, Some(PowArtifact::Ai(_))));

    // 3. Wire `page:t` with `pow = ~` (None, e.g. genesis / PoW-stripped header) -> ACCEPTED!
    let none_body = arena.tuple(&[dig_n, z, par_n, z, z, ts_n, ec_n, bn_n, bn_n, hgt_n, z]);
    let none_page_n = arena.cell(ver1, none_body);
    let decoded_none = Page::decode_wire_noun(&arena, none_page_n)
        .expect("Page::decode_wire_noun MUST accept pow = ~");
    assert!(decoded_none.pow.is_none());
}
