#![forbid(unsafe_code)]

//! Consensus & mining adversarial regression tests:
//! - Genesis (`height == 0`) requires PoW when `verify_pow == true && !enforce_checkpoints`
//!   across ALL 3 validation entrypoints (`prevalidate_header_and_pow`,
//!   `prevalidate_header_and_pow_with_parent`, and `verify_decoded_block`).
//! - `verify_pow == false` still enforces ZK proof version, pre-Logos `%ai-pow` cutoff, and
//!   malformed `form:proof` rejection.
//! - `all_arrays_cank` is gated strictly at `PROOF_V3_START_HEIGHT` (`119_400`), NOT
//!   `CANONICAL_POW_POLY_HEIGHT` (`112_500`), matching upstream Hoon `check-proof-version-and-canonical`.
//! - `CandidateBlockBuilder::build_template` verifies v1 witnesses (rejecting `%brn` / invalid LMP /
//!   forged sigs) even when fed unvalidated transactions directly outside `Mempool`.
//! - `assemble_solved_block` rejects mismatched ZK commitments and `PowArtifact::InvalidZk`.

use nockr_consensus::asert::block_work_at;
use nockr_consensus::error::ConsensusError;
use nockr_consensus::mining::{
    assemble_solved_block, encode_page_jam, CandidateBlockBuilder, CandidateTxInput, MiningConfig,
};
use nockr_consensus::validator::{BlockValidator, ValidationConfig};
use nockr_primitives::belt::Belt;
use nockr_primitives::block::{
    CoinbaseSplit, Page, PowArtifact, PuzzleKind, TAS_AI_POW, TAS_BYTES, TAS_PUZZLE, TAS_TERMS,
};
use nockr_primitives::constants::{
    block_emission_nicks, CANONICAL_POW_POLY_HEIGHT, GENESIS_TARGET_ATOM, LOGOS_DUAL_PUZZLE_HEIGHT,
    PROOF_V3_START_HEIGHT, PROTOCOL_FUND_ADDRESS, V1_PHASE_HEIGHT,
};
use nockr_primitives::jam::jam;
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    BigNum, LockMerkleProof, LockPrimitive, MerkleProof, Note, NoteData, NoteName, NoteV1, RawTxV1,
    SeedV1, SpendCondition, SpendV1, Witness,
};
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StorageConfig, StorageMode, StoredHeader,
    StoredUtxo,
};
use tempfile::tempdir;

fn test_digest(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed),
        Belt::from_reduced(seed + 1),
        Belt::from_reduced(seed + 2),
        Belt::from_reduced(seed + 3),
        Belt::from_reduced(seed + 4),
    ])
}

fn build_synthetic_zk_pow(version: u64, commitment: Digest, nonce: Digest) -> Vec<u8> {
    let mut arena = NounArena::new();
    let ver = arena.atom_u64(version);
    let p_tag = arena.atom_u64(TAS_PUZZLE);
    let c = arena.encode_digest(&commitment);
    let n = arena.encode_digest(&nonce);
    let len = arena.atom_u64(64);
    let p_blob = arena.atom_u64(0);
    let p_body = arena.tuple(&[c, n, len, p_blob]);
    let obj0 = arena.cell(p_tag, p_body);
    let objs = arena.list(&[obj0]);
    let hashes = arena.atom_u64(0);
    let read_idx = arena.atom_u64(0);
    let root = arena.tuple(&[ver, objs, hashes, read_idx]);
    jam(&arena, root).expect("jam zk pow").bytes
}

/// Build a ZK proof with a non-`cank` `%terms` packed array (extra trailing word past `len`),
/// matching the exact Hoon distinction between `canonical-pow-polynomials` (`%poly` `bpcan`
/// enforced at `112_500`) and `check-canonical` (`cank` on all arrays enforced at `>= 119_400`).
fn build_non_cank_terms_zk_pow(version: u64, commitment: Digest, nonce: Digest) -> Vec<u8> {
    let mut arena = NounArena::new();
    let ver = arena.atom_u64(version);
    let p_tag = arena.atom_u64(TAS_PUZZLE);
    let c = arena.encode_digest(&commitment);
    let n = arena.encode_digest(&nonce);
    let len = arena.atom_u64(64);
    let p_blob = arena.atom_u64(0);
    let p_body = arena.tuple(&[c, n, len, p_blob]);
    let obj0 = arena.cell(p_tag, p_body);

    // `%terms` with len = 1, dat has 2 belts + sentinel -> `is_canonical_cank() == false`,
    // while `%poly` is absent so `all_polys_canonical == true`.
    let terms_tag = arena.atom_u64(TAS_TERMS);
    let terms_len = arena.atom_u64(1);
    let mut dat = Vec::new();
    dat.extend_from_slice(&11u64.to_le_bytes());
    dat.extend_from_slice(&22u64.to_le_bytes());
    dat.push(1u8);
    let terms_dat = arena.atom_bytes_le(&dat);
    let terms_pair = arena.cell(terms_len, terms_dat);
    let obj1 = arena.cell(terms_tag, terms_pair);

    let objs = arena.list(&[obj0, obj1]);
    let hashes = arena.atom_u64(0);
    let read_idx = arena.atom_u64(0);
    let root = arena.tuple(&[ver, objs, hashes, read_idx]);
    jam(&arena, root).expect("jam non-cank zk pow").bytes
}

fn build_synthetic_ai_pow() -> Vec<u8> {
    let mut arena = NounArena::new();
    let tag = arena.atom_u64(TAS_AI_POW);
    let n_len = arena.atom_u64(16);
    let n_dat = arena.atom_bytes_le(&[0xaa; 16]);
    let nonce = arena.cell(n_len, n_dat);
    let ver = arena.atom_u64(1);
    let p = arena.atom_u64(64);
    let params = arena.tuple(&[p, p, p, p, p, p]);
    let z = arena.atom_u64(0);
    let th = arena.atom_u64(8192);
    let bt = arena.atom_u64(TAS_BYTES);
    let bl = arena.atom_u64(16);
    let bd = arena.atom_bytes_le(&[0xbb; 16]);
    let inner = arena.tuple(&[bt, bl, bd]);
    let cert = arena.tuple(&[ver, params, z, th, z, z, inner]);
    let body = arena.cell(nonce, cert);
    let root = arena.cell(tag, body);
    jam(&arena, root).expect("jam ai pow").bytes
}

#[test]
fn genesis_requires_pow_without_checkpoints_across_all_validation_paths() {
    let validator_strict = BlockValidator::new(ValidationConfig {
        verify_pow: true,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    let mut g_no_pow = Page {
        version: 0,
        digest: Digest::ZERO,
        pow: None,
        parent: Digest::ZERO,
        tx_ids: vec![],
        coinbase: CoinbaseSplit::V0(vec![]),
        timestamp: 1_747_872_901,
        epoch_counter: 0,
        target: BigNum(GENESIS_TARGET_ATOM.clone()),
        accumulated_work: BigNum(block_work_at(0, PuzzleKind::Zk, &GENESIS_TARGET_ATOM)),
        height: 0,
        msg: vec![Belt::from_reduced(1); 4],
    };
    g_no_pow.digest = g_no_pow.compute_digest().expect("digest");
    let hdr_no_pow = encode_page_jam(&g_no_pow, None).expect("encode");

    // Path 1: prevalidate_header_and_pow
    let err1 = validator_strict
        .prevalidate_header_and_pow(hdr_no_pow.clone(), None)
        .expect_err("prevalidate_header_and_pow must require genesis PoW");
    assert!(
        matches!(err1, ConsensusError::MissingPow { height: 0 }),
        "expected MissingPow at height 0, got: {err1:?}"
    );

    // Path 2: prevalidate_header_against_parent
    let err2 = validator_strict
        .prevalidate_header_against_parent(hdr_no_pow.clone(), None, None, None, false, true)
        .expect_err("prevalidate_header_against_parent must require genesis PoW");
    assert!(
        matches!(err2, ConsensusError::MissingPow { height: 0 }),
        "expected MissingPow on with_parent path, got: {err2:?}"
    );

    // Path 3: validate_block (which calls prevalidate_block_stateless -> verify_decoded_block_inner)
    let dir = tempdir().expect("tempdir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open store");
    let err3 = validator_strict
        .validate_block(&store, hdr_no_pow, None, vec![], false)
        .expect_err("validate_block must require genesis PoW");
    assert!(
        matches!(err3, ConsensusError::MissingPow { height: 0 }),
        "expected MissingPow on full validation path, got: {err3:?}"
    );
}

#[test]
fn verify_pow_false_enforces_zk_version_pre_logos_and_exact_cank_activation_height() {
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    // 1. Wrong ZK proof version (v0 at height 40_000 where v2 is required) must fail even with verify_pow=false.
    let mut page = Page {
        version: 1,
        digest: Digest::ZERO,
        pow: None,
        parent: test_digest(10),
        tx_ids: vec![],
        coinbase: CoinbaseSplit::V1(vec![(test_digest(20), 16_384 * 65_536)]),
        timestamp: 1_762_000_000,
        epoch_counter: 100,
        target: BigNum(GENESIS_TARGET_ATOM.clone()),
        accumulated_work: BigNum::from_u64(1_000),
        height: 40_000,
        msg: vec![],
    };
    let commit = page.block_commitment().expect("commit");
    let wrong_ver_pow = build_synthetic_zk_pow(0, commit, test_digest(30));
    page.pow = Some(PowArtifact::decode_jam(&wrong_ver_pow).expect("pow"));
    page.digest = page.compute_digest().expect("digest");
    let hdr_jam = encode_page_jam(&page, Some(&wrong_ver_pow)).expect("encode");
    let err = validator
        .prevalidate_header_and_pow(hdr_jam, None)
        .expect_err("wrong ZK version must fail");
    assert!(
        matches!(err, ConsensusError::InvalidZkPow { .. }),
        "expected InvalidZkPow for wrong proof version when verify_pow=false, got: {err:?}"
    );

    // 2. Pre-Logos %ai-pow (height < 126_000) must fail even with verify_pow=false.
    let mut pre_logos = Page {
        version: 1,
        digest: Digest::ZERO,
        pow: None,
        parent: test_digest(11),
        tx_ids: vec![],
        coinbase: CoinbaseSplit::V1(vec![(test_digest(21), 2_048 * 65_536)]),
        timestamp: 1_785_000_000,
        epoch_counter: 0,
        target: BigNum::from_u64(1_000),
        accumulated_work: BigNum::from_u64(1_000),
        height: LOGOS_DUAL_PUZZLE_HEIGHT - 1,
        msg: vec![],
    };
    let ai_pow_jam = build_synthetic_ai_pow();
    pre_logos.pow = Some(PowArtifact::decode_jam(&ai_pow_jam).expect("ai"));
    pre_logos.digest = pre_logos.compute_digest().expect("digest");
    let pre_logos_hdr = encode_page_jam(&pre_logos, Some(&ai_pow_jam)).expect("encode");
    let err2 = validator
        .prevalidate_header_and_pow(pre_logos_hdr, None)
        .expect_err("pre-Logos AI-PoW must fail");
    assert!(
        matches!(err2, ConsensusError::InvalidAiPow { .. }),
        "expected InvalidAiPow below Logos height when verify_pow=false, got: {err2:?}"
    );

    // 2b. Post-Logos `%ai-pow` that fails `ai-pow-artifact-resource-ok` (`!ai.resource_ok`)
    //     must be rejected in `decode_and_check_header` before Plonky3 verification and even
    //     when `verify_pow = false`.
    let bad_ai_pow_jam = {
        let mut arena = NounArena::new();
        let tag = arena.atom_u64(nockr_primitives::block::TAS_AI_POW);
        let zero = arena.atom_u64(0);
        let root = arena.cell(tag, zero);
        nockr_primitives::jam::jam(&arena, root).expect("jam").bytes
    };
    let bad_ai_art = PowArtifact::decode_jam(&bad_ai_pow_jam).expect("decode bad ai");
    assert!(matches!(&bad_ai_art, PowArtifact::Ai(ai) if !ai.resource_ok));
    let mut bad_ai_page = pre_logos;
    bad_ai_page.height = LOGOS_DUAL_PUZZLE_HEIGHT;
    bad_ai_page.pow = Some(bad_ai_art);
    bad_ai_page.digest = bad_ai_page.compute_digest().expect("digest");
    let bad_ai_hdr = encode_page_jam(&bad_ai_page, Some(&bad_ai_pow_jam)).expect("encode");
    let err2b = validator
        .prevalidate_header_and_pow(bad_ai_hdr, None)
        .expect_err("post-Logos !ai.resource_ok must fail");
    assert!(
        matches!(err2b, ConsensusError::InvalidAiPow { .. }),
        "expected InvalidAiPow for !ai.resource_ok when verify_pow=false, got: {err2b:?}"
    );

    // 3. Exact Hoon `cank` activation boundary:
    //    - In `112_500..=119_399` (v2 proofs after `CANONICAL_POW_POLY_HEIGHT`), ONLY `bpcan` is
    //      enforced; non-`cank` arrays with canonical `bpcan` polynomials MUST PASS!
    //    - At `>= 119_400` (`PROOF_V3_START_HEIGHT`, v3 proofs), `all_arrays_cank` MUST FAIL!
    let v2_em = block_emission_nicks(CANONICAL_POW_POLY_HEIGHT);
    let v2_fund = v2_em / 5;
    let mut v2_page = Page {
        version: 1,
        digest: Digest::ZERO,
        pow: None,
        parent: test_digest(12),
        tx_ids: vec![],
        coinbase: CoinbaseSplit::V1(vec![
            (*PROTOCOL_FUND_ADDRESS, v2_fund),
            (test_digest(22), v2_em - v2_fund),
        ]),
        timestamp: 1_780_000_000,
        epoch_counter: 0,
        target: BigNum::from_u64(1_000),
        accumulated_work: BigNum::from_u64(1_000),
        height: CANONICAL_POW_POLY_HEIGHT,
        msg: vec![],
    };
    let v2_commit = v2_page.block_commitment().expect("v2 commit");
    let v2_pow_jam = build_non_cank_terms_zk_pow(2, v2_commit, test_digest(31));
    v2_page.pow = Some(PowArtifact::decode_jam(&v2_pow_jam).expect("v2 pow"));
    v2_page.digest = v2_page.compute_digest().expect("v2 digest");
    let v2_hdr = encode_page_jam(&v2_page, Some(&v2_pow_jam)).expect("encode v2");
    validator
        .prevalidate_header_and_pow(v2_hdr, None)
        .expect("v2 proof at 112_500..119_399 with non-cank %terms array must pass");

    let v3_em = block_emission_nicks(PROOF_V3_START_HEIGHT);
    let v3_fund = v3_em / 5;
    let mut v3_page = v2_page;
    v3_page.height = PROOF_V3_START_HEIGHT;
    v3_page.coinbase = CoinbaseSplit::V1(vec![
        (*PROTOCOL_FUND_ADDRESS, v3_fund),
        (test_digest(22), v3_em - v3_fund),
    ]);
    v3_page.pow = None;
    let v3_commit = v3_page.block_commitment().expect("v3 commit");
    let v3_pow_jam = build_non_cank_terms_zk_pow(3, v3_commit, test_digest(32));
    v3_page.pow = Some(PowArtifact::decode_jam(&v3_pow_jam).expect("v3 pow"));
    v3_page.digest = v3_page.compute_digest().expect("v3 digest");
    let v3_hdr = encode_page_jam(&v3_page, Some(&v3_pow_jam)).expect("encode v3");
    let v3_err = validator
        .prevalidate_header_and_pow(v3_hdr, None)
        .expect_err("v3 proof at >= 119_400 with non-cank array must be rejected");
    assert!(
        matches!(v3_err, ConsensusError::InvalidZkPow { .. }),
        "expected InvalidZkPow on non-cank v3 proof at 119_400, got: {v3_err:?}"
    );

    // 4. Hardened v5 proof with non-based digest limb (`>= PRIME`) in `objects[1..]` must be
    //    rejected by `verify_zk_pow_structural_metadata` even when `verify_pow = false`.
    let v5_height = nockr_primitives::constants::ZK_POW_V5_PHASE_HEIGHT;
    let v5_em = block_emission_nicks(v5_height);
    let v5_fund = v5_em / 5;
    let mut v5_page = v3_page;
    v5_page.height = v5_height;
    v5_page.coinbase = CoinbaseSplit::V1(vec![
        (*PROTOCOL_FUND_ADDRESS, v5_fund),
        (test_digest(22), v5_em - v5_fund),
    ]);
    v5_page.pow = None;
    let v5_commit = v5_page.block_commitment().expect("v5 commit");
    let v5_pow_jam = {
        let mut arena = NounArena::new();
        let ver = arena.atom_u64(5);
        let p_tag = arena.atom_u64(nockr_primitives::block::TAS_PUZZLE);
        let c = arena.encode_digest(&v5_commit);
        let n = arena.encode_digest(&test_digest(33));
        let len = arena.atom_u64(64);
        let p = arena.atom_u64(0);
        let p_body = arena.tuple(&[c, n, len, p]);
        let obj0 = arena.cell(p_tag, p_body);

        let m_root_tag = arena.atom_u64(nockr_primitives::block::TAS_M_ROOT);
        let non_based = arena.atom_u64(nockr_primitives::belt::PRIME);
        let z = arena.atom_u64(0);
        let bad_digest = arena.tuple(&[non_based, z, z, z, z]);
        let obj1 = arena.cell(m_root_tag, bad_digest);

        let objs = arena.list(&[obj0, obj1]);
        let hashes = arena.atom_u64(0);
        let read_idx = arena.atom_u64(0);
        let prf = arena.tuple(&[ver, objs, hashes, read_idx]);
        nockr_primitives::jam::jam(&arena, prf).expect("jam").bytes
    };
    v5_page.pow = Some(PowArtifact::decode_jam(&v5_pow_jam).expect("v5 pow"));
    v5_page.digest = v5_page.compute_digest().expect("v5 digest");
    let v5_hdr = encode_page_jam(&v5_page, Some(&v5_pow_jam)).expect("encode v5");
    let v5_err = validator
        .prevalidate_header_and_pow(v5_hdr, None)
        .expect_err("v5 proof with non-based trailing digest must be rejected");
    assert!(
        matches!(v5_err, ConsensusError::InvalidZkPow { .. }),
        "expected InvalidZkPow on non-based v5 trailing digest, got: {v5_err:?}"
    );
}

#[test]
fn candidate_block_builder_rejects_unverified_burn_tx_and_mismatched_zk_commit() {
    let dir = tempdir().expect("tempdir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open store");

    // Create a burned note (%brn) that satisfies value conservation and fees,
    // then feed it directly to CandidateBlockBuilder without going through Mempool.
    let burn_sc = SpendCondition(vec![LockPrimitive::Burn]);
    let burn_hash = burn_sc.hash_digest().expect("burn hash");
    let burn_first = NoteName::v1_first_from_lock_root(burn_hash);
    let burn_name = NoteName {
        first: burn_first,
        last: test_digest(777),
    };
    let burn_utxo = StoredUtxo {
        name: burn_name,
        note: Note::V1(NoteV1 {
            origin_page: V1_PHASE_HEIGHT,
            name: burn_name,
            note_data: NoteData::empty(),
            assets: 1_000_000,
        }),
        created_height: V1_PHASE_HEIGHT,
        created_tx_id: None,
        is_coinbase: false,
    };

    let parent_h = 40_000u64;
    let target = GENESIS_TARGET_ATOM.clone();
    let work = block_work_at(parent_h, PuzzleKind::Zk, &target);
    let parent_hdr = StoredHeader {
        height: parent_h,
        version: 1,
        digest: test_digest(9000),
        parent: test_digest(8999),
        timestamp: 1_762_000_000,
        epoch_counter: parent_h % 2016,
        target: BigNum(target),
        accumulated_work: BigNum(work),
        puzzle_kind: PuzzleKind::Zk,
        tx_count: 0,
        tx_ids: vec![],
        coinbase_total: 0,
        fee_total: 0,
        msg: vec![],
    };
    store
        .commit_block(BlockBundle {
            header: parent_hdr,
            raw_header_jam: vec![0x02],
            raw_pow_jam: None,
            raw_txs: vec![],
            spent_names: vec![],
            created_utxos: vec![burn_utxo],
            asert_record: PuzzleAsertRecord {
                recent_timestamps: vec![1_762_000_000; 11],
                epoch_start_mtp: 1_761_000_000,
                ..Default::default()
            },
            allow_bootstrap_anchor: true,
        })
        .expect("seed parent");

    let mut burn_tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            burn_name,
            SpendV1::Witness {
                witness: Witness {
                    lmp: LockMerkleProof::Stub {
                        spend_condition: burn_sc,
                        axis: 1,
                        proof: MerkleProof {
                            root: burn_hash,
                            path: vec![],
                        },
                    },
                    pkh: vec![],
                    hax: vec![],
                    tim: 0,
                    leaf_count: 1,
                },
                seeds: vec![SeedV1 {
                    output_source: None,
                    lock_root: test_digest(888),
                    note_data: NoteData::empty(),
                    gift: 900_000,
                    parent_hash: Digest::ZERO,
                }],
                fee: 100_000,
            },
        )],
    };
    burn_tx.id = burn_tx.compute_id().expect("tx id");
    let mut arena = NounArena::new();
    let root = burn_tx.encode_noun(&mut arena).expect("encode tx");
    let jammed = jam(&arena, root).expect("jam tx");

    let cfg = MiningConfig {
        enabled: true,
        mining_shares: vec![(test_digest(500), 1)],
        enable_zk: true,
        enable_ai: false,
    };
    let candidate = CandidateTxInput {
        tx_id: burn_tx.id,
        raw_jam: jammed.bytes,
        size_bits: jammed.bit_len as u64,
        fee: 100_000,
    };
    let tpl = CandidateBlockBuilder::build_template(
        &store,
        &cfg,
        PuzzleKind::Zk,
        1_762_000_200,
        &[candidate],
    )
    .expect("build_template");
    assert!(
        tpl.txs.is_empty(),
        "CandidateBlockBuilder must skip %brn / witness-invalid txs directly"
    );

    // assemble_solved_block must reject a ZK proof committing to the wrong block commitment.
    let bad_zk = build_synthetic_zk_pow(2, test_digest(12345), test_digest(54321));
    assert!(
        assemble_solved_block(&tpl, bad_zk).is_err(),
        "assemble_solved_block must reject mismatched ZK commitment"
    );

    // assemble_solved_block must reject a malformed ZK proof (`PowArtifact::InvalidZk`).
    let mut bad_arena = NounArena::new();
    let invalid_zk_atom = bad_arena.atom_u64(42);
    let invalid_zk_jam = jam(&bad_arena, invalid_zk_atom).expect("jam").bytes;
    assert!(
        assemble_solved_block(&tpl, invalid_zk_jam).is_err(),
        "assemble_solved_block must reject PowArtifact::InvalidZk"
    );

    assert_ne!(*PROTOCOL_FUND_ADDRESS, Digest::ZERO);
}
