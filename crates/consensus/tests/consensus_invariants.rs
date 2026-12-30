#![forbid(unsafe_code)]

//! Comprehensive audit-hardening regression suite covering every Critical, High, and Medium
//! consensus, AI-PoW bucket-pinning, GPU fault-isolation, mining-template, and fast-L0 fix.
//!
//! (Mempool Regression #8: spoofed `SpendV1::Legacy` and `abs.max`/`rel.max` timelock eviction
//! on `on_block_committed_at_height` is additionally verified inside `nockr-mempool`'s own
//! unit tests since `nockr-mempool` depends on `nockr-consensus`.)

use std::collections::BTreeSet;

use ai_pow::pearl_compat::{
    PearlAuxInclusionProof, PearlNockchainAux, PEARL_INCOMPLETE_BLOCK_HEADER_SIZE,
    PEARL_PUBLIC_PROOF_PARAMS_SIZE,
};
use ai_pow::zk_bridge::ZkPublicCommitments;
use nockr_consensus::ai_pow_artifact::{
    encode_ai_pow_certificate_noun, AiProofNode, PearlMergePublicStatementShape,
    AI_POW_NONCE_MAGIC, AI_POW_NONCE_MAGIC_MOE,
};
use ai_pow_zk::canonical::{BlockPublic, StripIndexSchedule};
use ai_pow_zk::composite_public::CompositePublicInputs;
use ai_pow_zk::params::ZkParams;
use ai_pow_zk::proof_rules::ProofRules;
use ai_pow_zk::recursion::AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES;
use nockr_consensus::ai_pow::{
    canonical_production_buckets, is_canonical_production_bucket,
    verify_canonical_setup_table_digests, AiPowAccelMode, AiPowShapeKey, AiPowVerifier,
    CANONICAL_PRODUCTION_BUCKET_COUNT,
};
use nockr_consensus::asert::{
    block_work_at, expected_legacy_epoch_counter, push_recent_timestamp,
};
use nockr_consensus::error::ConsensusError;
use nockr_consensus::fast_l0_commit::build_canonical_program_fast;
use nockr_consensus::mining::{
    decode_miner_poke, encode_page_jam, encode_set_mining_key_advanced_poke,
    CandidateBlockBuilder, CandidateTxInput, MinerPoke, MiningConfig,
    AI_POW_TEMPLATE_PROOF_RESERVE_BITS,
};
use nockr_consensus::validator::{
    current_nockchain_secs, roll_v0_timelocks, BlockValidator, ValidationConfig,
};
use nockr_primitives::belt::Belt;
use nockr_primitives::block::{CoinbaseSplit, Page, PuzzleKind};
use nockr_primitives::cheetah::sign_affine;
use nockr_primitives::constants::{
    block_emission_nicks, checkpoint_at, ASERT_PHASE_HEIGHT, FUND_NOTE_FIRSTNAME,
    GENESIS_TARGET_ATOM, LOGOS_DUAL_PUZZLE_HEIGHT, MAX_FUTURE_TIMESTAMP_SECS,
    MAX_HOON_COMPAT_SINGLE_TX_BITS, MAX_HOON_COMPAT_TX_ENCODED_POSITIONS, PROTOCOL_FUND_ADDRESS,
    V1_PHASE_HEIGHT,
};
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    encode_cheetah_point, encode_schnorr_sig, hash_cheetah_pubkey, BigNum, HaxPreimage,
    LegacySigEntry, LockMerkleProof, LockPrimitive, LockV0, MerkleProof, Note, NoteData, NoteName,
    NoteV0, NoteV1, PkhSigEntry, RawTxV0, RawTxV1, SeedV0, SeedV1, Source, SpendCondition,
    SpendV0, SpendV1, TimeLockIntent, TimeLockRange, Witness,
};
use nockr_primitives::zoon::{OrderedKey, ZTree};
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StorageConfig, StorageMode, StoredHeader,
    StoredUtxo,
};
use num_bigint::BigUint;
use tempfile::TempDir;

// =========================================================================
// Helpers
// =========================================================================

fn test_digest(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed),
        Belt::from_reduced(seed + 1),
        Belt::from_reduced(seed + 2),
        Belt::from_reduced(seed + 3),
        Belt::from_reduced(seed + 4),
    ])
}

fn open_test_store() -> (TempDir, NockrStore) {
    let dir = TempDir::new().expect("create temp dir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open NockrStore");
    (dir, store)
}

fn jam_raw_tx_v1(v1: &RawTxV1) -> Vec<u8> {
    let mut arena = NounArena::new();
    let root = v1.encode_noun(&mut arena).expect("encode RawTxV1");
    jam(&arena, root).expect("jam RawTxV1").bytes
}

fn jam_raw_tx_v1_with_bits(v1: &RawTxV1) -> (Vec<u8>, u64) {
    let mut arena = NounArena::new();
    let root = v1.encode_noun(&mut arena).expect("encode RawTxV1");
    let out = jam(&arena, root).expect("jam RawTxV1");
    (out.bytes, out.bit_len as u64)
}

fn jam_raw_tx_v0(v0: &RawTxV0) -> Vec<u8> {
    let mut arena = NounArena::new();
    let mut inputs_tree = ZTree::Empty;
    for (name, note, spend) in &v0.inputs {
        let k_n = name.encode_noun(&mut arena);
        let ok = OrderedKey::from_noun(&arena, k_n).expect("input name key");

        let ver = arena.atom_u64(0);
        let orig = arena.atom_u64(note.origin_page);
        let tl = note.timelock.encode_noun(&mut arena);
        let head = arena.tuple(&[ver, orig, tl]);
        let nn = note.name.encode_noun(&mut arena);
        let sig = note.sig.encode_noun(&mut arena).expect("encode LockV0");
        let src = note.source.encode_noun(&mut arena);
        let assets = arena.atom_u64(note.assets);
        let note_n = arena.tuple(&[head, nn, sig, src, assets]);

        let spend_sig_n = match &spend.signature {
            None => arena.atom_u64(0),
            Some(entries) => {
                let mut st = ZTree::Empty;
                for e in entries {
                    let pk_n = encode_cheetah_point(&mut arena, &e.pubkey);
                    let eok = OrderedKey::from_noun(&arena, pk_n).expect("pk key");
                    (st, _) = st.insert(&arena, eok, *e);
                }
                let m = st.encode_noun(&mut arena, &|a, e| {
                    let pk = encode_cheetah_point(a, &e.pubkey);
                    let sg = encode_schnorr_sig(a, &e.sig);
                    a.cell(pk, sg)
                });
                let z = arena.atom_u64(0);
                arena.cell(z, m)
            }
        };

        let mut seeds_tree = ZTree::Empty;
        for s in &spend.seeds {
            let sn = s.encode_noun(&mut arena).expect("encode SeedV0");
            let sok = OrderedKey::from_noun(&arena, sn).expect("seed key");
            (seeds_tree, _) = seeds_tree.insert(&arena, sok, s.clone());
        }
        let seeds_n = seeds_tree
            .try_encode_noun(&mut arena, &mut |a, s| s.encode_noun(a))
            .expect("encode seeds tree");
        let fee_n = arena.atom_u64(spend.fee);
        let spend_n = arena.tuple(&[spend_sig_n, seeds_n, fee_n]);
        let inp_n = arena.cell(note_n, spend_n);
        let entry_n = arena.cell(k_n, inp_n);
        (inputs_tree, _) = inputs_tree.insert(&arena, ok, entry_n);
    }
    let inputs_n = inputs_tree.encode_noun(&mut arena, &|_, &id| id);
    let id_n = arena.encode_digest(&v0.id);
    let tl_n = v0.timelock_range.encode_noun(&mut arena);
    let fees_n = arena.atom_u64(v0.total_fees);
    let root = arena.tuple(&[id_n, inputs_n, tl_n, fees_n]);
    jam(&arena, root).expect("jam RawTxV0").bytes
}

/// Exact Hoon `~(tap z-in tx-ids)` traversal order (`right, node, left`).
fn tap_order(ids: &[Digest]) -> Vec<Digest> {
    let mut arena = NounArena::new();
    let mut tree = ZTree::Empty;
    for &id in ids {
        let n = arena.encode_digest(&id);
        let key = OrderedKey::from_noun(&arena, n).expect("ordered key");
        (tree, _) = tree.insert(&arena, key, id);
    }
    tree.into_tap()
}

/// Seed a canonical parent block at `height` with valid ASERT/MTP record & live UTXOs.
fn seed_parent_block(
    store: &NockrStore,
    height: u64,
    timestamp: u64,
    target_u64: u64,
    epoch_counter: u64,
    utxos: Vec<StoredUtxo>,
) -> StoredHeader {
    let digest = test_digest(50_000 + height);
    let parent = test_digest(49_999 + height);
    let target = BigNum::from_u64(target_u64);
    let work = block_work_at(height, PuzzleKind::Zk, &target.0);
    let hdr = StoredHeader {
        height,
        version: if height >= V1_PHASE_HEIGHT { 1 } else { 0 },
        digest,
        parent,
        timestamp,
        epoch_counter,
        target: target.clone(),
        accumulated_work: BigNum(work),
        puzzle_kind: PuzzleKind::Zk,
        tx_count: 0,
        tx_ids: Vec::new(),
        coinbase_total: 0,
        fee_total: 0,
        msg: Vec::new(),
    };
    let mtp_seed = timestamp.saturating_sub(600);
    let mut recent = Vec::new();
    for _ in 0..11 {
        recent = push_recent_timestamp(&recent, mtp_seed);
    }
    let asert_record = PuzzleAsertRecord {
        recent_timestamps: recent,
        has_epoch_start: true,
        epoch_start_mtp: mtp_seed,
        zk_anchor_mtp: Some(mtp_seed),
        ai_anchor_mtp: Some(mtp_seed),
        ..PuzzleAsertRecord::default()
    };
    store
        .commit_block(BlockBundle {
            header: hdr.clone(),
            raw_header_jam: vec![0],
            raw_pow_jam: None,
            raw_txs: Vec::new(),
            spent_names: Vec::new(),
            created_utxos: utxos,
            asert_record,
            allow_bootstrap_anchor: true,
        })
        .expect("commit seeded parent block");
    hdr
}

/// Build an unsigned-PoW candidate v1 `Page` extending `parent_hdr` (with exact coinbase,
/// target, accumulated_work, epoch_counter, and digest) suitable for `verify_pow: false`.
fn build_v1_page_extending(
    parent_hdr: &StoredHeader,
    timestamp: u64,
    tx_ids: Vec<Digest>,
    total_fees: u64,
) -> (Page, Vec<u8>) {
    let height = parent_hdr.height + 1;
    assert!(height >= V1_PHASE_HEIGHT && height < ASERT_PHASE_HEIGHT);
    let epoch_counter = expected_legacy_epoch_counter(height, parent_hdr.epoch_counter);
    let target = parent_hdr.target.clone();
    let block_work = block_work_at(height, PuzzleKind::Zk, &target.0);
    let accumulated_work = BigNum(&parent_hdr.accumulated_work.0 + &block_work);
    let reward = block_emission_nicks(height).saturating_add(total_fees);
    let coinbase = CoinbaseSplit::V1(vec![(test_digest(900_001), reward)]);
    let mut page = Page {
        version: 1,
        digest: Digest::ZERO,
        pow: None,
        parent: parent_hdr.digest,
        tx_ids,
        coinbase,
        timestamp,
        epoch_counter,
        target,
        accumulated_work,
        height,
        msg: Vec::new(),
    };
    page.digest = page.compute_digest().expect("compute v1 page digest");
    let raw_jam = encode_page_jam(&page, None).expect("encode v1 page jam");
    (page, raw_jam)
}

/// Build an unsigned-PoW candidate v0 `Page` extending `parent_hdr` (`height < V1_PHASE_HEIGHT`).
fn build_v0_page_extending(
    parent_hdr: &StoredHeader,
    timestamp: u64,
    tx_ids: Vec<Digest>,
    total_fees: u64,
    miner_lock: LockV0,
) -> (Page, Vec<u8>) {
    let height = parent_hdr.height + 1;
    assert!(height > 0 && height < V1_PHASE_HEIGHT);
    let epoch_counter = expected_legacy_epoch_counter(height, parent_hdr.epoch_counter);
    let target = parent_hdr.target.clone();
    let block_work = block_work_at(height, PuzzleKind::Zk, &target.0);
    let accumulated_work = BigNum(&parent_hdr.accumulated_work.0 + &block_work);
    let reward = block_emission_nicks(height).saturating_add(total_fees);
    let coinbase = CoinbaseSplit::V0(vec![(miner_lock, reward)]);
    let mut page = Page {
        version: 0,
        digest: Digest::ZERO,
        pow: None,
        parent: parent_hdr.digest,
        tx_ids,
        coinbase,
        timestamp,
        epoch_counter,
        target,
        accumulated_work,
        height,
        msg: Vec::new(),
    };
    page.digest = page.compute_digest().expect("compute v0 page digest");
    let raw_jam = encode_page_jam(&page, None).expect("encode v0 page jam");
    (page, raw_jam)
}

fn build_signed_witness_tx(
    note: &NoteV1,
    sk: &[u32; 8],
    sc: SpendCondition,
    dest_lock_root: Digest,
    gift: u64,
    fee: u64,
    output_source: Option<Source>,
) -> RawTxV1 {
    let sc_hash = sc.hash_digest().expect("sc hash");
    let seed = SeedV1 {
        output_source,
        lock_root: dest_lock_root,
        note_data: NoteData::empty(),
        gift,
        parent_hash: note.hash_digest().expect("note hash"),
    };
    let placeholder_witness = Witness {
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
        leaf_count: 1,
    };
    let sig_hash = SpendV1::Witness {
        witness: placeholder_witness,
        seeds: vec![seed.clone()],
        fee,
    }
    .sig_hash()
    .expect("sig_hash");
    let (pubkey, sig) = sign_affine(sk, &sig_hash).expect("sign");
    let pkh = hash_cheetah_pubkey(&pubkey).expect("pkh");
    let witness = Witness {
        lmp: LockMerkleProof::Stub {
            spend_condition: sc,
            axis: 1,
            proof: MerkleProof {
                root: sc_hash,
                path: Vec::new(),
            },
        },
        pkh: vec![PkhSigEntry { pkh, pubkey, sig }],
        hax: Vec::new(),
        tim: 0,
        leaf_count: 1,
    };
    let spend = SpendV1::Witness {
        witness,
        seeds: vec![seed],
        fee,
    };
    let mut raw = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(note.name, spend)],
    };
    raw.id = raw.compute_id().expect("tx id");
    raw
}

/// Construct a wire-valid jammed `[%ai-pow [nonce_len nonce_bytes] cert]` artifact with caller-chosen
/// `zk_params` and `trace_height`, suitable for testing `AiPowVerifier::verify_ai_pow_jam`.
fn craft_ai_pow_artifact_jam(
    zk_params: &ZkParams,
    trace_height: usize,
    nock_block_commitment: [u8; 32],
    magic: [u8; 4],
    extra_tail: &[u8],
) -> Vec<u8> {
    let aux = PearlNockchainAux {
        nockchain_chain_id: b"nockchain-mainnet".to_vec(),
        nock_block_commitment,
        nockchain_target_epoch_or_height: 155_000,
        extra_domain_data: Vec::new(),
    };
    let expected_aux_commitment = aux.commitment().expect("aux commitment");
    let statement = PearlMergePublicStatementShape {
        block_header: [0u8; PEARL_INCOMPLETE_BLOCK_HEADER_SIZE],
        public_data: [0u8; PEARL_PUBLIC_PROOF_PARAMS_SIZE],
        expected_aux_commitment,
        aux,
    };
    let aux_inclusion = PearlAuxInclusionProof {
        coinbase_tx: vec![1, 0, 0, 0, 0, 0, 0, 0],
        merkle_branch: Vec::new(),
    };
    let stmt_bytes = statement.to_wire_bytes().expect("encode statement");
    let mut nonce_bytes = Vec::with_capacity(
        4 + 2 + stmt_bytes.len() + 4 + aux_inclusion.coinbase_tx.len() + 1 + extra_tail.len(),
    );
    nonce_bytes.extend_from_slice(&magic);
    nonce_bytes.extend_from_slice(&(stmt_bytes.len() as u16).to_le_bytes());
    nonce_bytes.extend_from_slice(&stmt_bytes);
    nonce_bytes.extend_from_slice(&(aux_inclusion.coinbase_tx.len() as u32).to_le_bytes());
    nonce_bytes.extend_from_slice(&aux_inclusion.coinbase_tx);
    nonce_bytes.push(0u8); // 0 merkle branch hashes
    nonce_bytes.extend_from_slice(extra_tail);

    let commitments = ZkPublicCommitments {
        h_a_chunk: [0x11; 32],
        h_b_chunk: [0x22; 32],
    };
    let pis = CompositePublicInputs::zero();
    let mut arena = NounArena::new();
    let tag = arena.cord("ai-pow");
    let nonce_len = arena.atom_u64(nonce_bytes.len() as u64);
    let nonce_data = arena.atom_bytes_le(&nonce_bytes);
    let nonce_pair = arena.cell(nonce_len, nonce_data);
    let cert_root = encode_ai_pow_certificate_noun(
        &mut arena,
        zk_params,
        0,
        trace_height,
        &commitments,
        &pis,
        &AiProofNode::Bytes(vec![0u8; 8]),
    );
    let root = arena.tuple(&[tag, nonce_pair, cert_root]);
    jam(&arena, root).expect("jam ai-pow artifact").bytes
}

// =========================================================================
// 1. AI-PoW Zero-Difficulty Crafted zk_params + 28-Bucket Pinning
// =========================================================================

#[test]
fn test_1_ai_pow_zero_difficulty_crafted_zk_params_rejected_without_panic() {
    // Verify canonical 28-bucket whitelist shape count and exact height coverage (2^13..=2^19).
    let canonical = canonical_production_buckets();
    assert_eq!(canonical.len(), CANONICAL_PRODUCTION_BUCKET_COUNT);
    assert_eq!(canonical.len(), 28);
    let heights: BTreeSet<usize> = canonical.keys().map(|k| k.trace_height).collect();
    let expected_heights: BTreeSet<usize> = (13..=19).map(|p| 1usize << p).collect();
    assert_eq!(heights, expected_heights);

    // Crafted zero-difficulty zk_params: m=65536, n=65536, k=1024, noise_rank=16, tile=2, trace_height=512.
    let crafted_params = ZkParams {
        m: 65_536,
        n: 65_536,
        k: 1_024,
        noise_rank: 16,
        tile: 2,
        difficulty_bits: 0,
    };
    let commit_32 = [0x42u8; 32];
    let pow_jam = craft_ai_pow_artifact_jam(
        &crafted_params,
        512,
        commit_32,
        AI_POW_NONCE_MAGIC,
        &[],
    );

    let cache_dir = TempDir::new().expect("cache temp dir");
    let verifier = AiPowVerifier::with_options(
        Some(cache_dir.path().to_path_buf()),
        1,
        AiPowAccelMode::Auto,
    )
    .expect("init verifier");

    let err = verifier
        .verify_ai_pow_jam(160_000, &pow_jam, commit_32, &BigUint::from(1u64 << 30))
        .expect_err("crafted zero-difficulty zk_params MUST return InvalidAiPow (NoSuchBucket)");
    match err {
        ConsensusError::InvalidAiPow { height, reason } => {
            assert_eq!(height, 160_000);
            assert!(
                reason.contains("NoSuchBucket"),
                "expected NoSuchBucket rejection, got: {reason}"
            );
        }
        other => panic!("expected ConsensusError::InvalidAiPow, got {other:?}"),
    }

    // Precheck & whitelist MUST reject before touching derive_lock or disk cache!
    assert_eq!(verifier.resident_bucket_count(), 0);
    assert_eq!(
        std::fs::read_dir(cache_dir.path())
            .expect("read cache dir")
            .count(),
        0,
        "disk cache must remain untouched on rejected untrusted artifact"
    );

    // Also prove a canonical-shape artifact with junk compact cert / failed precheck
    // is rejected in Phase 1 BEFORE bucket derivation!
    let canonical_shape_params = ZkParams {
        m: 65_536,
        n: 65_536,
        k: 1_024,
        noise_rank: 16,
        tile: 16,
        difficulty_bits: 0,
    };
    let junk_canonical_jam = craft_ai_pow_artifact_jam(
        &canonical_shape_params,
        8192,
        commit_32,
        AI_POW_NONCE_MAGIC,
        &[],
    );
    let err2 = verifier
        .verify_ai_pow_jam(
            160_000,
            &junk_canonical_jam,
            commit_32,
            &BigUint::from(1u64 << 30),
        )
        .expect_err("junk canonical-shape artifact MUST fail in Phase 1 before bucket lookup");
    assert!(
        matches!(err2, ConsensusError::InvalidAiPow { .. }),
        "expected InvalidAiPow, got {err2:?}"
    );
    assert_eq!(
        verifier.resident_bucket_count(),
        0,
        "junk PoW must NEVER trigger bucket derivation"
    );
    assert_eq!(
        std::fs::read_dir(cache_dir.path())
            .expect("read cache dir")
            .count(),
        0
    );

    // Cross-check `verify_canonical_setup_table_digests` rejects incomplete & bogus tables!
    let incomplete_err = verify_canonical_setup_table_digests(&[])
        .expect_err("empty setup table must be rejected");
    assert!(matches!(incomplete_err, ConsensusError::AiPowSetupFault(_)));

    let bogus_entries: Vec<(
        AiPowShapeKey,
        [u8; AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES],
    )> = canonical
        .keys()
        .copied()
        .map(|k| (k, [0xAAu8; AI_POW_COMPACT_BATCH_VERIFIER_KEY_DIGEST_BYTES]))
        .collect();
    let mismatch_err = verify_canonical_setup_table_digests(&bogus_entries)
        .expect_err("tampered 28-bucket setup table digest must be rejected");
    assert!(matches!(mismatch_err, ConsensusError::AiPowSetupFault(_)));
}

// =========================================================================
// 2. AI-PoW trace_height < 8192 Rejected as NoSuchBucket
// =========================================================================

#[test]
fn test_2_ai_pow_trace_height_below_8192_rejected_as_no_such_bucket() {
    for rules in [ProofRules::Legacy, ProofRules::Hardened] {
        for sx_bound in [false, true] {
            for bad_h in [0usize, 16, 512, 2048, 4096, 1 << 20] {
                assert!(
                    !is_canonical_production_bucket(AiPowShapeKey {
                        rules,
                        trace_height: bad_h,
                        sx_bound,
                    }),
                    "non-canonical trace_height {bad_h} must not be in canonical buckets"
                );
            }
            for good_exp in 13..=19 {
                assert!(
                    is_canonical_production_bucket(AiPowShapeKey {
                        rules,
                        trace_height: 1usize << good_exp,
                        sx_bound,
                    }),
                    "canonical trace_height 2^{good_exp} must be whitelisted"
                );
            }
        }
    }

    let params = ZkParams {
        m: 65_536,
        n: 65_536,
        k: 1_024,
        noise_rank: 16,
        tile: 8,
        difficulty_bits: 0,
    };
    let commit_32 = [0x99u8; 32];
    let pow_jam =
        craft_ai_pow_artifact_jam(&params, 4096, commit_32, AI_POW_NONCE_MAGIC, &[]);
    let verifier = AiPowVerifier::new(None).expect("verifier");
    let err = verifier
        .verify_ai_pow_jam(160_000, &pow_jam, commit_32, &BigUint::from(1u64 << 30))
        .expect_err("trace_height 4096 (< 8192) MUST be rejected");
    match err {
        ConsensusError::InvalidAiPow { reason, .. } => {
            assert!(
                reason.contains("NoSuchBucket"),
                "expected NoSuchBucket, got: {reason}"
            );
        }
        other => panic!("expected InvalidAiPow, got {other:?}"),
    }
    assert_eq!(verifier.resident_bucket_count(), 0);
}

// =========================================================================
// 3. Dense Legacy AI Checkpoint Enforcement at 126,000 and 154,499 (C15)
// =========================================================================

#[test]
fn test_3_dense_legacy_ai_checkpoints_enforced_at_126000_and_154499() {
    let expected_126k =
        checkpoint_at(126_000).expect("dense legacy AI checkpoint MUST exist at 126_000");
    let expected_154499 =
        checkpoint_at(154_499).expect("dense legacy AI checkpoint MUST exist at 154_499");
    assert_ne!(expected_126k, Digest::ZERO);
    assert_ne!(expected_154499, Digest::ZERO);

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: true,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    for (height, expected) in [(126_000u64, expected_126k), (154_499u64, expected_154499)] {
        let mut wrong_page = Page {
            version: 1,
            digest: Digest::ZERO,
            pow: None,
            parent: test_digest(height - 1),
            tx_ids: Vec::new(),
            coinbase: CoinbaseSplit::V1(vec![(
                test_digest(123),
                block_emission_nicks(height),
            )]),
            timestamp: 9_223_372_093_700_000_000,
            epoch_counter: 1,
            target: BigNum::from_u64(1_000_000),
            accumulated_work: BigNum::from_u64(1_000_000),
            height,
            msg: Vec::new(),
        };
        wrong_page.digest = wrong_page.compute_digest().expect("digest");
        assert_ne!(wrong_page.digest, expected);
        let raw_jam = encode_page_jam(&wrong_page, None).expect("encode");

        let err = validator
            .prevalidate_block_stateless(raw_jam, None, Vec::new())
            .expect_err("wrong digest at dense checkpoint height MUST fail");
        match err {
            ConsensusError::CheckpointMismatch {
                height: h,
                expected: exp,
                actual: act,
            } => {
                assert_eq!(h, height);
                assert_eq!(exp, expected);
                assert_eq!(act, wrong_page.digest);
            }
            other => panic!("expected CheckpointMismatch at {height}, got {other:?}"),
        }
    }
}

// =========================================================================
// 4. Dynamic Wall-Clock +7200s Future-Timestamp Rejection (C16)
// =========================================================================

#[test]
fn test_4_dynamic_wall_clock_future_timestamp_rejected() {
    let (_dir, store) = open_test_store();
    let now = current_nockchain_secs();
    let parent = seed_parent_block(&store, 40_000, now - 600, 10_000, 10, Vec::new());

    // Default `ValidationConfig` has `enforce_future_timestamp: true` and `now_nockchain_secs: None`.
    assert!(ValidationConfig::default().enforce_future_timestamp);
    assert!(ValidationConfig::default().now_nockchain_secs.is_none());

    let validator_live = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: true,
        now_nockchain_secs: None,
        ..Default::default()
    })
    .expect("live validator");

    // 1. Future block `now + 10_000` (> MAX_FUTURE_TIMESTAMP_SECS = 7200) MUST be rejected!
    let (_future_page, future_jam) =
        build_v1_page_extending(&parent, now + 10_000, Vec::new(), 0);
    let err = validator_live
        .validate_block(&store, future_jam.clone(), None, Vec::new(), false)
        .expect_err("block 10_000s in the future MUST be rejected");
    assert!(
        matches!(err, ConsensusError::InvalidTimestamp { .. }),
        "expected InvalidTimestamp, got {err:?}"
    );

    // 2. Same future block accepted ONLY when `enforce_future_timestamp: false`.
    let validator_disabled = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        now_nockchain_secs: None,
        ..Default::default()
    })
    .expect("disabled future validator");
    validator_disabled
        .validate_block(&store, future_jam, None, Vec::new(), false)
        .expect("future block accepted when enforce_future_timestamp == false");

    // 3. Deterministic clock override: `now_override + 7201` rejected, `now_override + 7200` accepted!
    let fixed_now = now;
    let validator_fixed = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: true,
        now_nockchain_secs: Some(fixed_now),
        ..Default::default()
    })
    .expect("fixed validator");
    let (_, too_far_jam) = build_v1_page_extending(
        &parent,
        fixed_now + MAX_FUTURE_TIMESTAMP_SECS + 1,
        Vec::new(),
        0,
    );
    assert!(matches!(
        validator_fixed.validate_block(&store, too_far_jam, None, Vec::new(), false),
        Err(ConsensusError::InvalidTimestamp { .. })
    ));

    let (_, boundary_jam) = build_v1_page_extending(
        &parent,
        fixed_now + MAX_FUTURE_TIMESTAMP_SECS,
        Vec::new(),
        0,
    );
    validator_fixed
        .validate_block(&store, boundary_jam, None, Vec::new(), false)
        .expect("boundary timestamp `now + 7200` must pass");

    // 4. Current wall-clock timestamp passes live validator!
    let (_, now_jam) = build_v1_page_extending(&parent, now, Vec::new(), 0);
    validator_live
        .validate_block(&store, now_jam, None, Vec::new(), false)
        .expect("current wall-clock block must pass live validator");
}

// =========================================================================
// 5. Intra-Block TX Chaining + output-already-exists + Canonical tap Order (C6)
// =========================================================================

#[test]
fn test_5_intra_block_tx_chaining_tap_order_and_output_already_exists() {
    let sk_u0 = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let sk_x = [9u32, 10, 11, 12, 13, 14, 15, 16];
    let (pk_u0, _) = sign_affine(&sk_u0, &Digest::ZERO).expect("pk_u0");
    let (pk_x, _) = sign_affine(&sk_x, &Digest::ZERO).expect("pk_x");
    let pkh_u0 = hash_cheetah_pubkey(&pk_u0).expect("pkh_u0");
    let pkh_x = hash_cheetah_pubkey(&pk_x).expect("pkh_x");

    let sc_u0 = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh_u0],
    }]);
    let sc_x = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh_x],
    }]);
    let lock_root_u0 = sc_u0.hash_digest().expect("lr u0");
    let lock_root_x = sc_x.hash_digest().expect("lr x");
    let lock_root_y = test_digest(7777);

    let u0 = NoteV1 {
        origin_page: 39_900,
        name: NoteName::v1(
            lock_root_u0,
            &Source {
                hash: test_digest(500),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 100_000_000,
    };

    // Find a (tx1, tx2) pair where tx1 precedes tx2 in canonical `~(tap z-in tx_ids)` order,
    // AND a (tx1_rev, tx2_rev) pair where tx2_rev precedes tx1_rev in `tap` order!
    let mut forward_pair: Option<(RawTxV1, NoteV1, RawTxV1, NoteV1)> = None;
    let mut reverse_pair: Option<(RawTxV1, NoteV1, RawTxV1, NoteV1)> = None;
    for nonce in 0u64..128 {
        let fee1 = 10_000_000 + nonce * 65_536;
        let gift1 = u0.assets - fee1;
        let tx1 = build_signed_witness_tx(&u0, &sk_u0, sc_u0.clone(), lock_root_x, gift1, fee1, None);
        let outs1 = tx1.build_outputs(40_001).expect("outs1");
        assert_eq!(outs1.len(), 1);
        let note_x = outs1[0].clone();

        let fee2 = 10_000_000u64;
        let gift2 = note_x.assets - fee2;
        let tx2 = build_signed_witness_tx(
            &note_x,
            &sk_x,
            sc_x.clone(),
            lock_root_y,
            gift2,
            fee2,
            None,
        );
        let outs2 = tx2.build_outputs(40_001).expect("outs2");
        assert_eq!(outs2.len(), 1);
        let note_y = outs2[0].clone();

        let order = tap_order(&[tx1.id, tx2.id]);
        if order == vec![tx1.id, tx2.id] && forward_pair.is_none() {
            forward_pair = Some((tx1, note_x, tx2, note_y));
        } else if order == vec![tx2.id, tx1.id] && reverse_pair.is_none() {
            reverse_pair = Some((tx1, note_x, tx2, note_y));
        }
        if forward_pair.is_some() && reverse_pair.is_some() {
            break;
        }
    }
    let (tx1, note_x, tx2, note_y) = forward_pair.expect("found forward tap-order chained pair");
    let (rev_tx1, _, rev_tx2, _) = reverse_pair.expect("found reverse tap-order pair");

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    // Part A: Intra-block chaining ACCEPTED when tx1 precedes tx2 in `tap` order (even if
    // raw_txs_jam is supplied in reverse order `[tx2, tx1]`, validator MUST execute in `tap` order!).
    {
        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            40_000,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: u0.name,
                note: Note::V1(u0.clone()),
                created_height: u0.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let total_fees = tx1.total_fee().expect("f1") + tx2.total_fee().expect("f2");
        let (_page, hdr_jam) = build_v1_page_extending(
            &parent,
            parent.timestamp + 60,
            vec![tx2.id, tx1.id],
            total_fees,
        );
        let validated = validator
            .validate_block(
                &store,
                hdr_jam,
                None,
                vec![jam_raw_tx_v1(&tx2), jam_raw_tx_v1(&tx1)],
                false,
            )
            .expect("intra-block tx chaining in canonical tap order MUST succeed");

        // Net UTXO diff: U0 is spent, X is transient (neither spent_names nor created_utxos), Y is created!
        assert_eq!(validated.bundle.spent_names, vec![u0.name]);
        assert!(
            !validated.bundle.created_utxos.iter().any(|u| u.name == note_x.name),
            "ephemeral chained note X must not remain in live UTXOs"
        );
        assert!(
            validated.bundle.created_utxos.iter().any(|u| u.name == note_y.name),
            "final output note Y must be in live UTXOs"
        );

        store
            .commit_block(validated.bundle)
            .expect("commit chained block");
        assert!(store.get_utxo(&u0.name).expect("get u0").is_none());
        assert!(store.get_utxo(&note_x.name).expect("get x").is_none());
        assert!(store.get_utxo(&note_y.name).expect("get y").is_some());

        // Reorg rollback MUST restore U0 identically and erase Y (and keep X absent)!
        store.revert_to_height(40_000).expect("revert chained block");
        assert!(store.get_utxo(&u0.name).expect("u0 after reorg").is_some());
        assert!(store.get_utxo(&note_x.name).expect("x after reorg").is_none());
        assert!(store.get_utxo(&note_y.name).expect("y after reorg").is_none());
    }

    // Part B: Reversed `tap` order (tx2 runs before tx1) MUST be REJECTED!
    {
        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            40_000,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: u0.name,
                note: Note::V1(u0.clone()),
                created_height: u0.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let total_fees = rev_tx1.total_fee().expect("rf1") + rev_tx2.total_fee().expect("rf2");
        let (_page, hdr_jam) = build_v1_page_extending(
            &parent,
            parent.timestamp + 60,
            vec![rev_tx1.id, rev_tx2.id],
            total_fees,
        );
        let err = validator
            .validate_block(
                &store,
                hdr_jam,
                None,
                vec![jam_raw_tx_v1(&rev_tx1), jam_raw_tx_v1(&rev_tx2)],
                false,
            )
            .expect_err("reversed canonical tap order MUST fail with missing input");
        assert!(
            matches!(err, ConsensusError::MissingUtxo { .. }),
            "expected MissingUtxo when child precedes parent in tap order, got {err:?}"
        );
    }

    // Part C: `output-already-exists` collision against parent live UTXO MUST be REJECTED!
    {
        let (_dir, store) = open_test_store();
        let pre_existing_x = StoredUtxo {
            name: note_x.name,
            note: Note::V1(note_x.clone()),
            created_height: 39_999,
            created_tx_id: None,
            is_coinbase: false,
        };
        let parent = seed_parent_block(
            &store,
            40_000,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![
                StoredUtxo {
                    name: u0.name,
                    note: Note::V1(u0.clone()),
                    created_height: u0.origin_page,
                    created_tx_id: None,
                    is_coinbase: false,
                },
                pre_existing_x,
            ],
        );
        let fee1 = tx1.total_fee().expect("f1");
        let (_page, hdr_jam) =
            build_v1_page_extending(&parent, parent.timestamp + 60, vec![tx1.id], fee1);
        let err = validator
            .validate_block(&store, hdr_jam, None, vec![jam_raw_tx_v1(&tx1)], false)
            .expect_err("output colliding with existing live UTXO MUST be rejected");
        match err {
            ConsensusError::InvalidTransaction { reason, .. } => {
                assert!(
                    reason.contains("output-already-exists"),
                    "expected output-already-exists, got: {reason}"
                );
            }
            other => panic!("expected InvalidTransaction(output-already-exists), got {other:?}"),
        }
    }
}

// =========================================================================
// 6. V1 %tim Relative Timelock Enforced at Height 40,000 (Pre-Bythos, C5)
// =========================================================================

#[test]
fn test_6_v1_tim_relative_timelock_enforced_pre_bythos_at_height_40000() {
    let sk = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("pk");
    let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
    let sc = SpendCondition(vec![
        LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh],
        },
        LockPrimitive::Tim {
            rel: TimeLockRange {
                min: Some(100),
                max: None,
            },
            abs: TimeLockRange {
                min: None,
                max: None,
            },
        },
    ]);
    let note = NoteV1 {
        origin_page: 39_950,
        name: NoteName::v1(
            sc.hash_digest().expect("sc hash"),
            &Source {
                hash: test_digest(600),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 50_000_000,
    };
    let fee = 10_000_000u64;
    let tx = build_signed_witness_tx(
        &note,
        &sk,
        sc,
        test_digest(601),
        note.assets - fee,
        fee,
        None,
    );
    let tx_jam = jam_raw_tx_v1(&tx);

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    // Height 40,000 (< 39,950 + 100 = 40,050 AND pre-Bythos < 54,000): MUST be REJECTED!
    {
        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            39_999,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: note.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let (_, hdr_jam) =
            build_v1_page_extending(&parent, parent.timestamp + 60, vec![tx.id], fee);
        let err = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam.clone()], false)
            .expect_err("immature %tim relative timelock MUST be rejected at height 40,000");
        assert!(
            matches!(err, ConsensusError::InvalidTransaction { .. }),
            "expected InvalidTransaction on immature %tim timelock, got {err:?}"
        );
    }

    // Height 40,050 (== 39,950 + 100): MUST be ACCEPTED!
    {
        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            40_049,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: note.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let (_, hdr_jam) =
            build_v1_page_extending(&parent, parent.timestamp + 60, vec![tx.id], fee);
        validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam], false)
            .expect("mature %tim relative timelock at height 40,050 MUST be accepted");
    }
}

// =========================================================================
// 7. SpendV1::Legacy (spend-0) at Height 39,010 (C12)
// =========================================================================

#[test]
fn test_7_spend_v1_legacy_ignores_v0_timelock_enforces_parent_hash_and_m_gt_n() {
    let sk1 = [21u32, 22, 23, 24, 25, 26, 27, 28];
    let sk2 = [31u32, 32, 33, 34, 35, 36, 37, 38];
    let (pk1, _) = sign_affine(&sk1, &Digest::ZERO).expect("pk1");
    let (pk2, _) = sign_affine(&sk2, &Digest::ZERO).expect("pk2");

    // Immature v0 note (origin 38_990 + rel.min 100 = 39_090 > 39_010)!
    // Under tx-engine-1.hoon:974-1003,1240-1248, spend-0 NEVER checks note_v0.timelock!
    let lock_1_of_1 = LockV0 {
        m: 1,
        pubkeys: vec![pk1],
    };
    let tl_immature = TimeLockIntent(Some((
        TimeLockRange {
            min: None,
            max: None,
        },
        TimeLockRange {
            min: Some(100),
            max: None,
        },
    )));
    let src = Source {
        hash: test_digest(7001),
        is_coinbase: true,
    };
    let v0_immature = NoteV0 {
        origin_page: 38_990,
        timelock: tl_immature,
        name: NoteName::v0(&lock_1_of_1, &src, &tl_immature).expect("v0 name"),
        sig: lock_1_of_1,
        source: src,
        assets: 50_000_000,
    };
    let v0_hash = v0_immature.hash_digest().expect("v0 hash");

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    let fee = 10_000_000u64;
    let build_legacy_tx = |note: &NoteV0, parent_hash: Digest, signers: &[&[u32; 8]]| -> RawTxV1 {
        let seed = SeedV1 {
            output_source: None,
            lock_root: test_digest(7010),
            note_data: NoteData::empty(),
            gift: note.assets - fee,
            parent_hash,
        };
        let sig_hash = SpendV1::Legacy {
            signature: Vec::new(),
            signature_leaf_count: signers.len() as u64,
            seeds: vec![seed.clone()],
            fee,
        }
        .sig_hash()
        .expect("legacy sig_hash");
        let sigs: Vec<LegacySigEntry> = signers
            .iter()
            .map(|sk| {
                let (pubkey, sig) = sign_affine(sk, &sig_hash).expect("sign legacy");
                LegacySigEntry { pubkey, sig }
            })
            .collect();
        let mut raw = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                note.name,
                SpendV1::Legacy {
                    signature: sigs,
                    signature_leaf_count: signers.len() as u64,
                    seeds: vec![seed],
                    fee,
                },
            )],
        };
        raw.id = raw.compute_id().expect("legacy tx id");
        raw
    };

    // 7A. Immature v0 note spent via SpendV1::Legacy at height 39_010 -> ACCEPTED!
    {
        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            39_009,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: v0_immature.name,
                note: Note::V0(v0_immature.clone()),
                created_height: v0_immature.origin_page,
                created_tx_id: None,
                is_coinbase: true,
            }],
        );
        let ok_tx = build_legacy_tx(&v0_immature, v0_hash, &[&sk1]);
        let (_, hdr_jam) =
            build_v1_page_extending(&parent, parent.timestamp + 60, vec![ok_tx.id], fee);
        validator
            .validate_block(&store, hdr_jam, None, vec![jam_raw_tx_v1(&ok_tx)], false)
            .expect("SpendV1::Legacy spending immature v0 note at height 39_010 MUST be accepted");
    }

    // 7B. Wrong parent_hash on SpendV1::Legacy at height 39_010 (pre-126_000!) -> REJECTED!
    {
        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            39_009,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: v0_immature.name,
                note: Note::V0(v0_immature.clone()),
                created_height: v0_immature.origin_page,
                created_tx_id: None,
                is_coinbase: true,
            }],
        );
        let bad_parent_tx = build_legacy_tx(&v0_immature, test_digest(999_999), &[&sk1]);
        let (_, hdr_jam) = build_v1_page_extending(
            &parent,
            parent.timestamp + 60,
            vec![bad_parent_tx.id],
            fee,
        );
        let err = validator
            .validate_block(
                &store,
                hdr_jam,
                None,
                vec![jam_raw_tx_v1(&bad_parent_tx)],
                false,
            )
            .expect_err("wrong parent_hash on SpendV1::Legacy at height 39_010 MUST be rejected");
        assert!(
            matches!(err, ConsensusError::InvalidTransaction { .. }),
            "expected InvalidTransaction on parent_hash mismatch, got {err:?}"
        );
    }

    // 7C. m > n edge case (`m = 3, pubkeys = [pk1, pk2]`): all n sign -> ACCEPTED; < n -> REJECTED!
    {
        let lock_m_gt_n = LockV0 {
            m: 3,
            pubkeys: vec![pk1, pk2],
        };
        let tl_none = TimeLockIntent(None);
        let src_mn = Source {
            hash: test_digest(7020),
            is_coinbase: false,
        };
        let v0_mn = NoteV0 {
            origin_page: 38_000,
            timelock: tl_none,
            name: NoteName::v0(&lock_m_gt_n, &src_mn, &tl_none).expect("v0_mn name"),
            sig: lock_m_gt_n,
            source: src_mn,
            assets: 50_000_000,
        };
        let v0_mn_hash = v0_mn.hash_digest().expect("v0_mn hash");

        let (_dir, store) = open_test_store();
        let parent = seed_parent_block(
            &store,
            39_009,
            current_nockchain_secs() - 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: v0_mn.name,
                note: Note::V0(v0_mn.clone()),
                created_height: v0_mn.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );

        // Only 1 of 2 signers -> REJECTED!
        let partial_tx = build_legacy_tx(&v0_mn, v0_mn_hash, &[&sk1]);
        let (_, bad_hdr) =
            build_v1_page_extending(&parent, parent.timestamp + 60, vec![partial_tx.id], fee);
        assert!(
            validator
                .validate_block(&store, bad_hdr, None, vec![jam_raw_tx_v1(&partial_tx)], false)
                .is_err(),
            "m>n with only 1 of 2 pubkeys signing MUST be rejected"
        );

        // All 2 of 2 pubkeys sign (exact `unique == allowed` per tx-engine-1.hoon:993-1000) -> ACCEPTED!
        let full_tx = build_legacy_tx(&v0_mn, v0_mn_hash, &[&sk1, &sk2]);
        let (_, ok_hdr) =
            build_v1_page_extending(&parent, parent.timestamp + 60, vec![full_tx.id], fee);
        validator
            .validate_block(&store, ok_hdr, None, vec![jam_raw_tx_v1(&full_tx)], false)
            .expect("m>n with all allowed pubkeys signing MUST be accepted");
    }
}

// =========================================================================
// 9. SeedV1.output_source Mismatch (C7) & Empty Seeds (C8)
// =========================================================================

#[test]
fn test_9_seed_v1_output_source_mismatch_and_empty_seeds_rejected() {
    let sk = [41u32, 42, 43, 44, 45, 46, 47, 48];
    let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("pk");
    let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
    let sc = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh],
    }]);
    let note = NoteV1 {
        origin_page: 39_500,
        name: NoteName::v1(
            sc.hash_digest().expect("sc"),
            &Source {
                hash: test_digest(9001),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 50_000_000,
    };

    let (_dir, store) = open_test_store();
    let parent = seed_parent_block(
        &store,
        40_000,
        current_nockchain_secs() - 600,
        10_000,
        10,
        vec![StoredUtxo {
            name: note.name,
            note: Note::V1(note.clone()),
            created_height: note.origin_page,
            created_tx_id: None,
            is_coinbase: false,
        }],
    );
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    let fee = 10_000_000u64;
    let bad_src_tx = build_signed_witness_tx(
        &note,
        &sk,
        sc.clone(),
        test_digest(9010),
        note.assets - fee,
        fee,
        Some(Source {
            hash: test_digest(99_999),
            is_coinbase: false,
        }),
    );
    let (_, bad_hdr) =
        build_v1_page_extending(&parent, parent.timestamp + 60, vec![bad_src_tx.id], fee);
    let err = validator
        .validate_block(
            &store,
            bad_hdr,
            None,
            vec![jam_raw_tx_v1(&bad_src_tx)],
            false,
        )
        .expect_err("SeedV1.output_source mismatch MUST be rejected");
    match err {
        ConsensusError::InvalidTransaction { reason, .. } => {
            assert!(
                reason.contains("output_source"),
                "expected output_source error, got: {reason}"
            );
        }
        other => panic!("expected InvalidTransaction, got {other:?}"),
    }

    // C8: Empty spend.seeds() MUST be rejected!
    let sc_hash = sc.hash_digest().expect("sc hash");
    let empty_witness = Witness {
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
        leaf_count: 1,
    };
    let empty_sig_hash = SpendV1::Witness {
        witness: empty_witness,
        seeds: Vec::new(),
        fee: note.assets,
    }
    .sig_hash()
    .expect("empty sig_hash");
    let (epk, esig) = sign_affine(&sk, &empty_sig_hash).expect("sign empty");
    let mut empty_seeds_tx = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            note.name,
            SpendV1::Witness {
                witness: Witness {
                    lmp: LockMerkleProof::Stub {
                        spend_condition: sc,
                        axis: 1,
                        proof: MerkleProof {
                            root: sc_hash,
                            path: Vec::new(),
                        },
                    },
                    pkh: vec![PkhSigEntry {
                        pkh,
                        pubkey: epk,
                        sig: esig,
                    }],
                    hax: Vec::new(),
                    tim: 0,
                    leaf_count: 1,
                },
                seeds: Vec::new(),
                fee: note.assets,
            },
        )],
    };
    empty_seeds_tx.id = empty_seeds_tx.compute_id().expect("empty id");
    let (_, empty_hdr) = build_v1_page_extending(
        &parent,
        parent.timestamp + 60,
        vec![empty_seeds_tx.id],
        note.assets,
    );
    let err_empty = validator
        .validate_block(
            &store,
            empty_hdr,
            None,
            vec![jam_raw_tx_v1(&empty_seeds_tx)],
            false,
        )
        .expect_err("empty spend.seeds() MUST be rejected");
    assert!(
        matches!(err_empty, ConsensusError::InvalidTransaction { .. }),
        "expected InvalidTransaction for empty seeds, got {err_empty:?}"
    );
}

// =========================================================================
// 10. V0 Consensus Hardening (C14) & Genesis Structural Validation (M2)
// =========================================================================

#[test]
fn test_10_v0_consensus_rules_and_genesis_structural_validation() {
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    // --- M2: Genesis structural checks enforced even when enforce_checkpoints == false! ---
    let make_genesis = |target: BigNum,
                        epoch_counter: u64,
                        coinbase: CoinbaseSplit,
                        tx_ids: Vec<Digest>,
                        accumulated_work: BigNum| {
        let mut g = Page {
            version: 0,
            digest: Digest::ZERO,
            pow: None,
            parent: Digest::ZERO,
            tx_ids,
            coinbase,
            timestamp: 9_223_372_093_700_000_000,
            epoch_counter,
            target,
            accumulated_work,
            height: 0,
            msg: Vec::new(),
        };
        g.digest = g.compute_digest().expect("genesis digest");
        encode_page_jam(&g, None).expect("genesis jam")
    };
    let gen_target = BigNum(GENESIS_TARGET_ATOM.clone());
    let gen_work = BigNum(block_work_at(0, PuzzleKind::Zk, &GENESIS_TARGET_ATOM));

    // Valid structural genesis passes!
    let ok_gen = make_genesis(
        gen_target.clone(),
        0,
        CoinbaseSplit::V0(Vec::new()),
        Vec::new(),
        gen_work.clone(),
    );
    validator
        .prevalidate_block_stateless(ok_gen, None, Vec::new())
        .expect("structurally valid genesis must pass");

    // Wrong target, non-zero epoch_counter, non-empty coinbase, wrong work -> ALL REJECTED!
    let bad_target = make_genesis(
        BigNum::from_u64(42),
        0,
        CoinbaseSplit::V0(Vec::new()),
        Vec::new(),
        gen_work.clone(),
    );
    assert!(validator
        .prevalidate_block_stateless(bad_target, None, Vec::new())
        .is_err());

    let bad_epoch = make_genesis(
        gen_target.clone(),
        1,
        CoinbaseSplit::V0(Vec::new()),
        Vec::new(),
        gen_work.clone(),
    );
    assert!(validator
        .prevalidate_block_stateless(bad_epoch, None, Vec::new())
        .is_err());

    let bad_work = make_genesis(
        gen_target.clone(),
        0,
        CoinbaseSplit::V0(Vec::new()),
        Vec::new(),
        BigNum::from_u64(1),
    );
    assert!(validator
        .prevalidate_block_stateless(bad_work, None, Vec::new())
        .is_err());

    let (miner_pk, _) = sign_affine(&[5u32; 8], &Digest::ZERO).expect("miner pk");
    let miner_lock = LockV0 {
        m: 1,
        pubkeys: vec![miner_pk],
    };
    let bad_cb = make_genesis(
        gen_target,
        0,
        CoinbaseSplit::V0(vec![(miner_lock.clone(), 100)]),
        Vec::new(),
        gen_work,
    );
    assert!(validator
        .prevalidate_block_stateless(bad_cb, None, Vec::new())
        .is_err());

    // --- C14: V0 (< 39,000) total_fees inflation, parent_hash, timelock_range ---
    let sk = [51u32, 52, 53, 54, 55, 56, 57, 58];
    let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("pk");
    let lock = LockV0 {
        m: 1,
        pubkeys: vec![pk],
    };
    let src = Source {
        hash: test_digest(10_001),
        is_coinbase: false,
    };
    let tl = TimeLockIntent(None);
    let note = NoteV0 {
        origin_page: 29_000,
        timelock: tl,
        name: NoteName::v0(&lock, &src, &tl).expect("v0 name"),
        sig: lock.clone(),
        source: src,
        assets: 50_000_000,
    };
    let note_hash = note.hash_digest().expect("note hash");

    let build_v0 = |parent_hash: Digest, total_fees_override: u64, tl_range: TimeLockRange| {
        let fee = 5_000_000u64;
        let seed = SeedV0 {
            output_source: None,
            recipient: lock.clone(),
            timelock_intent: TimeLockIntent(None),
            gift: note.assets - fee,
            parent_hash,
        };
        let spend_unsigned = SpendV0 {
            signature: None,
            seeds: vec![seed.clone()],
            fee,
        };
        let sh = spend_unsigned.sig_hash().expect("v0 sig_hash");
        let (spk, ssig) = sign_affine(&sk, &sh).expect("sign v0");
        let spend = SpendV0 {
            signature: Some(vec![LegacySigEntry {
                pubkey: spk,
                sig: ssig,
            }]),
            seeds: vec![seed],
            fee,
        };
        let mut raw = RawTxV0 {
            id: Digest::ZERO,
            inputs: vec![(note.name, note.clone(), spend)],
            timelock_range: tl_range,
            total_fees: total_fees_override,
        };
        raw.id = raw.compute_id().expect("v0 tx id");
        raw
    };

    let (_dir, store) = open_test_store();
    let parent = seed_parent_block(
        &store,
        30_000,
        current_nockchain_secs() - 600,
        10_000,
        10,
        vec![StoredUtxo {
            name: note.name,
            note: Note::V0(note.clone()),
            created_height: note.origin_page,
            created_tx_id: None,
            is_coinbase: false,
        }],
    );

    // Valid v0 block ACCEPTED!
    let ok_v0 = build_v0(note_hash, 5_000_000, TimeLockRange::default());
    assert_eq!(roll_v0_timelocks(&ok_v0.inputs), TimeLockRange::default());
    let (_, ok_hdr) = build_v0_page_extending(
        &parent,
        parent.timestamp + 60,
        vec![ok_v0.id],
        5_000_000,
        miner_lock.clone(),
    );
    validator
        .validate_block(&store, ok_hdr, None, vec![jam_raw_tx_v0(&ok_v0)], false)
        .expect("valid v0 block must pass");

    // Inflated v0.total_fees (coinbase inflation attack!) -> REJECTED!
    let inflated_v0 = build_v0(note_hash, 999_999_999, TimeLockRange::default());
    let (_, inf_hdr) = build_v0_page_extending(
        &parent,
        parent.timestamp + 60,
        vec![inflated_v0.id],
        999_999_999,
        miner_lock.clone(),
    );
    assert!(
        validator
            .validate_block(&store, inf_hdr, None, vec![jam_raw_tx_v0(&inflated_v0)], false)
            .is_err(),
        "inflated v0.total_fees MUST be rejected"
    );

    // Wrong seed.parent_hash -> REJECTED!
    let bad_ph_v0 = build_v0(test_digest(555_555), 5_000_000, TimeLockRange::default());
    let (_, ph_hdr) = build_v0_page_extending(
        &parent,
        parent.timestamp + 60,
        vec![bad_ph_v0.id],
        5_000_000,
        miner_lock.clone(),
    );
    assert!(
        validator
            .validate_block(&store, ph_hdr, None, vec![jam_raw_tx_v0(&bad_ph_v0)], false)
            .is_err(),
        "wrong v0 seed.parent_hash MUST be rejected"
    );

    // Wrong v0.timelock_range -> REJECTED!
    let bad_tl_v0 = build_v0(
        note_hash,
        5_000_000,
        TimeLockRange {
            min: Some(12_345),
            max: None,
        },
    );
    let (_, tl_hdr) = build_v0_page_extending(
        &parent,
        parent.timestamp + 60,
        vec![bad_tl_v0.id],
        5_000_000,
        miner_lock,
    );
    assert!(
        validator
            .validate_block(&store, tl_hdr, None, vec![jam_raw_tx_v0(&bad_tl_v0)], false)
            .is_err(),
        "mismatched v0.timelock_range MUST be rejected"
    );
}

// =========================================================================
// 11. Mining Hardening (H4, M3, L1, H1, Dense AIP1 & MoE AIM1 Commit Extract)
// =========================================================================

#[test]
fn test_11_mining_template_h4_m3_l1_h1_and_moe_commit_extraction() {
    // --- L1: PROTOCOL_FUND_ADDRESS rejected in BOTH set-mining-key & set-mining-key-advanced ---
    let fund_b58 = PROTOCOL_FUND_ADDRESS.to_base58();
    let mut arena = NounArena::new();
    let cmd = arena.cord("command");
    let tag = arena.cord("set-mining-key");
    let v0_s = arena.cord("unused");
    let v1_s = arena.cord(&fund_b58);
    let poke_root = arena.tuple(&[cmd, tag, v0_s, v1_s]);
    let set_key_jam = jam(&arena, poke_root).expect("jam set-mining-key").bytes;
    assert!(
        matches!(
            decode_miner_poke(&set_key_jam),
            Err(ConsensusError::InvalidCoinbase { .. })
        ),
        "set-mining-key with PROTOCOL_FUND_ADDRESS MUST be rejected"
    );

    let adv_jam = encode_set_mining_key_advanced_poke(&[(*PROTOCOL_FUND_ADDRESS, 100)])
        .expect("encode set-mining-key-advanced");
    assert!(
        matches!(
            decode_miner_poke(&adv_jam),
            Err(ConsensusError::InvalidCoinbase { .. })
        ),
        "set-mining-key-advanced with PROTOCOL_FUND_ADDRESS MUST be rejected"
    );

    // --- Dense (AIP1) AND large MoE (AIM1 > 4096B) ai_pow_commit_32 extraction ---
    let expected_commit = [0xABu8; 32];
    let dummy_params = ZkParams {
        m: 65_536,
        n: 65_536,
        k: 1_024,
        noise_rank: 16,
        tile: 16,
        difficulty_bits: 0,
    };
    for (magic, tail) in [
        (AI_POW_NONCE_MAGIC, Vec::new()),
        // Large > 8 KiB MoE routing tail proves the old 4096-byte nonce cap no longer drops AIM1!
        (AI_POW_NONCE_MAGIC_MOE, vec![0x5Au8; 8_192]),
    ] {
        let art_jam =
            craft_ai_pow_artifact_jam(&dummy_params, 8192, expected_commit, magic, &tail);
        let mut p_arena = NounArena::new();
        let c_tag = p_arena.cord("command");
        let pow_tag = p_arena.cord("pow");
        let art_root = cue_with_budget(&mut p_arena, &art_jam, CueBudget::DEFAULT_WIRE, true)
            .expect("cue art");
        let full_cmd = p_arena.tuple(&[c_tag, pow_tag, art_root]);
        let full_cmd_jam = jam(&p_arena, full_cmd).expect("jam poke").bytes;

        match decode_miner_poke(&full_cmd_jam).expect("decode SubmitAiPow poke") {
            MinerPoke::SubmitAiPow {
                ai_pow_commit_32, ..
            } => {
                assert_eq!(
                    ai_pow_commit_32,
                    Some(expected_commit),
                    "must extract exact ai_pow_commit_32 for magic {magic:?}"
                );
            }
            other => panic!("expected SubmitAiPow, got {other:?}"),
        }
    }

    // --- H4: Missing ASERT anchor MTP MUST return explicit ConsensusError (no silent fallback) ---
    let mining_cfg = MiningConfig {
        enabled: true,
        mining_shares: vec![(test_digest(42_000), 100)],
        enable_zk: true,
        enable_ai: true,
    };
    {
        // Dynamic-anchor phase (Logos >= 126_000): missing `zk_anchor_mtp` & `ai_anchor_mtp` -> explicit Err!
        let (_dir, store) = open_test_store();
        let hdr = StoredHeader {
            height: LOGOS_DUAL_PUZZLE_HEIGHT + 5,
            version: 1,
            digest: test_digest(80_005),
            parent: test_digest(80_004),
            timestamp: 9_223_372_093_700_000_000,
            epoch_counter: 1,
            target: BigNum::from_u64(10_000),
            accumulated_work: BigNum::from_u64(10_000),
            puzzle_kind: PuzzleKind::Zk,
            tx_count: 0,
            tx_ids: Vec::new(),
            coinbase_total: 0,
            fee_total: 0,
            msg: Vec::new(),
        };
        let mut missing_anchor_asert = PuzzleAsertRecord::default();
        missing_anchor_asert.recent_timestamps = vec![hdr.timestamp - 600; 11];
        store
            .commit_block(BlockBundle {
                header: hdr,
                raw_header_jam: vec![0],
                raw_pow_jam: None,
                raw_txs: Vec::new(),
                spent_names: Vec::new(),
                created_utxos: Vec::new(),
                asert_record: missing_anchor_asert,
                allow_bootstrap_anchor: true,
            })
            .expect("commit tip with missing dynamic anchor");

        let zk_err = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            9_223_372_093_700_000_600,
            &[],
        )
        .expect_err("missing ZK dynamic ASERT anchor MTP MUST return explicit ConsensusError");
        assert!(
            matches!(zk_err, ConsensusError::InvalidZkPow { .. }),
            "expected InvalidZkPow on missing ZK anchor, got {zk_err:?}"
        );

        let ai_err = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Ai,
            9_223_372_093_700_000_600,
            &[],
        )
        .expect_err("missing AI dynamic ASERT anchor MTP MUST return explicit ConsensusError");
        assert!(
            matches!(ai_err, ConsensusError::InvalidAiPow { .. }),
            "expected InvalidAiPow on missing AI anchor, got {ai_err:?}"
        );
    }
    {
        // Fixed-anchor ASERT phase (65,500+): missing 11-block MTP window MUST also return explicit Err!
        let (_dir, store) = open_test_store();
        let hdr = StoredHeader {
            height: ASERT_PHASE_HEIGHT + 5,
            version: 1,
            digest: test_digest(80_015),
            parent: test_digest(80_014),
            timestamp: 9_223_372_093_700_000_000,
            epoch_counter: 1,
            target: BigNum::from_u64(10_000),
            accumulated_work: BigNum::from_u64(10_000),
            puzzle_kind: PuzzleKind::Zk,
            tx_count: 0,
            tx_ids: Vec::new(),
            coinbase_total: 0,
            fee_total: 0,
            msg: Vec::new(),
        };
        let mut short_mtp_asert = PuzzleAsertRecord::default();
        short_mtp_asert.recent_timestamps = vec![hdr.timestamp - 600; 3]; // < 11!
        store
            .commit_block(BlockBundle {
                header: hdr,
                raw_header_jam: vec![0],
                raw_pow_jam: None,
                raw_txs: Vec::new(),
                spent_names: Vec::new(),
                created_utxos: Vec::new(),
                asert_record: short_mtp_asert,
                allow_bootstrap_anchor: true,
            })
            .expect("commit tip with short MTP window");

        let err = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            9_223_372_093_700_000_600,
            &[],
        )
        .expect_err("short MTP window MUST return explicit ConsensusError");
        assert!(
            matches!(err, ConsensusError::InvalidZkPow { .. }),
            "expected InvalidZkPow on short MTP window, got {err:?}"
        );
    }

    // --- M3 (timestamp = now.max(mtp), NOT mtp + 1) & H1 (disjoint inputs in template) ---
    {
        let sk = [61u32, 62, 63, 64, 65, 66, 67, 68];
        let (pk, _) = sign_affine(&sk, &Digest::ZERO).expect("pk");
        let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
        let sc = SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh],
        }]);
        let note = NoteV1 {
            origin_page: 39_500,
            name: NoteName::v1(
                sc.hash_digest().expect("sc"),
                &Source {
                    hash: test_digest(88_001),
                    is_coinbase: false,
                },
            ),
            note_data: NoteData::empty(),
            assets: 50_000_000,
        };

        let (_dir, store) = open_test_store();
        let mtp = 9_223_372_093_700_000_000u64;
        let _parent = seed_parent_block(
            &store,
            40_000,
            mtp + 600,
            10_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: note.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        // `seed_parent_block` fills `recent_timestamps` with `timestamp - 600 == mtp`.
        // Pass `now < mtp`: M3 requires `page.timestamp == mtp` (NOT `mtp + 1`!).
        let tx_high_fee = build_signed_witness_tx(
            &note,
            &sk,
            sc.clone(),
            test_digest(88_100),
            note.assets - 20_000_000,
            20_000_000,
            None,
        );
        let tx_low_fee_conflict = build_signed_witness_tx(
            &note,
            &sk,
            sc,
            test_digest(88_200),
            note.assets - 10_000_000,
            10_000_000,
            None,
        );
        let (raw_high, bits_high) = jam_raw_tx_v1_with_bits(&tx_high_fee);
        let (raw_low, bits_low) = jam_raw_tx_v1_with_bits(&tx_low_fee_conflict);
        let candidates = vec![
            CandidateTxInput {
                tx_id: tx_low_fee_conflict.id,
                fee: 10_000_000,
                size_bits: bits_low,
                raw_jam: raw_low,
            },
            CandidateTxInput {
                tx_id: tx_high_fee.id,
                fee: 20_000_000,
                size_bits: bits_high,
                raw_jam: raw_high,
            },
        ];

        let tpl = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            mtp - 500,
            &candidates,
        )
        .expect("build_template");
        // M3 check: exact `mtp`, NOT `mtp + 1`!
        assert_eq!(tpl.page.timestamp, mtp);
        // H1 check: ONLY the higher-fee tx was selected; conflicting double-spend was dropped!
        assert_eq!(tpl.txs.len(), 1);
        assert_eq!(tpl.txs[0].0, tx_high_fee.id);
        assert_eq!(tpl.total_fees, 20_000_000);
    }
}

// =========================================================================
// 12. Checked Arithmetic in fast_l0_commit & GPU Bounds Safety
// =========================================================================

#[test]
fn test_12_fast_l0_commit_checked_arithmetic_and_gpu_bounds() {
    let params = ZkParams {
        m: 64,
        n: 64,
        k: 128,
        noise_rank: 16,
        tile: 16,
        difficulty_bits: 0,
    };
    let bp = BlockPublic {
        tile_i: 0,
        tile_j: 0,
        kappa: [0; 32],
        s_a: [0; 32],
        s_b: [0; 32],
    };

    // Empty schedule -> clean Err (no panic!)
    let empty_sched = StripIndexSchedule {
        a_indices: Vec::new(),
        b_indices: vec![0, 1, 2, 3],
    };
    assert!(build_canonical_program_fast(
        &params,
        &empty_sched,
        &bp,
        8192,
        ProofRules::Hardened
    )
    .is_err());

    // Out-of-bounds strip index >= params.m -> clean Err (no panic!)
    let oob_sched = StripIndexSchedule {
        a_indices: vec![0, 1, 2, 999],
        b_indices: vec![0, 1, 2, 3],
    };
    assert!(build_canonical_program_fast(
        &params,
        &oob_sched,
        &bp,
        8192,
        ProofRules::Hardened
    )
    .is_err());

    // Non-power-of-two / too small trace_len -> clean Err (no panic!)
    let valid_sched = StripIndexSchedule {
        a_indices: vec![0, 1, 2, 3],
        b_indices: vec![0, 1, 2, 3],
    };
    assert!(build_canonical_program_fast(
        &params,
        &valid_sched,
        &bp,
        100,
        ProofRules::Hardened
    )
    .is_err());

    #[cfg(feature = "gpu")]
    {
        use p3_goldilocks::Goldilocks;
        use p3_matrix::dense::RowMajorMatrix;
        // Invalid matrix height (not power of two) returns clean Err without panicking or leaving buffers mapped!
        let bad_prog = RowMajorMatrix::new(vec![Goldilocks::default(); 3 * 22], 22);
        let gpu_res = nockr_consensus::gpu_l0_commit::gpu_l0_commitment_from_program(bad_prog);
        assert!(gpu_res.is_err());
    }
}

// =========================================================================
// 13. CandidateBlockBuilder Stateful TX Validation
//     and AI-PoW Proof Headroom (9,600,000 bits)
// =========================================================================

#[test]
fn test_13_mining_template_stateful_validation_and_ai_pow_proof_headroom() {
    let sk_ok = [131u32, 132, 133, 134, 135, 136, 137, 138];
    let sk_immature = [141u32, 142, 143, 144, 145, 146, 147, 148];
    let sk_bad_val = [151u32, 152, 153, 154, 155, 156, 157, 158];
    let sk_missing = [161u32, 162, 163, 164, 165, 166, 167, 168];

    let make_pkh_sc = |sk: &[u32; 8]| {
        let (pk, _) = sign_affine(sk, &Digest::ZERO).expect("pk");
        let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
        SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh],
        }])
    };

    let sc_ok = make_pkh_sc(&sk_ok);
    let (pk_imm, _) = sign_affine(&sk_immature, &Digest::ZERO).expect("pk_imm");
    let pkh_imm = hash_cheetah_pubkey(&pk_imm).expect("pkh_imm");
    let sc_immature = SpendCondition(vec![
        LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh_imm],
        },
        LockPrimitive::Tim {
            rel: TimeLockRange {
                min: Some(100),
                max: None,
            },
            abs: TimeLockRange::default(),
        },
    ]);
    let sc_bad_val = make_pkh_sc(&sk_bad_val);
    let sc_missing = make_pkh_sc(&sk_missing);

    let note_ok = NoteV1 {
        origin_page: 39_500,
        name: NoteName::v1(
            sc_ok.hash_digest().expect("sc_ok"),
            &Source {
                hash: test_digest(13_001),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 50_000_000,
    };
    let note_immature = NoteV1 {
        origin_page: 39_990, // mature only at 40_090 > 40_001!
        name: NoteName::v1(
            sc_immature.hash_digest().expect("sc_imm"),
            &Source {
                hash: test_digest(13_002),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 50_000_000,
    };
    let note_bad_val = NoteV1 {
        origin_page: 39_500,
        name: NoteName::v1(
            sc_bad_val.hash_digest().expect("sc_bad_val"),
            &Source {
                hash: test_digest(13_003),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 50_000_000,
    };
    let note_missing = NoteV1 {
        origin_page: 39_500,
        name: NoteName::v1(
            sc_missing.hash_digest().expect("sc_missing"),
            &Source {
                hash: test_digest(13_004),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 50_000_000,
    };

    let (_dir, store) = open_test_store();
    let now = current_nockchain_secs();
    let _parent = seed_parent_block(
        &store,
        40_000,
        now - 600,
        10_000,
        10,
        vec![
            StoredUtxo {
                name: note_ok.name,
                note: Note::V1(note_ok.clone()),
                created_height: note_ok.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            },
            StoredUtxo {
                name: note_immature.name,
                note: Note::V1(note_immature.clone()),
                created_height: note_immature.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            },
            StoredUtxo {
                name: note_bad_val.name,
                note: Note::V1(note_bad_val.clone()),
                created_height: note_bad_val.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            },
            // note_missing intentionally NOT seeded in store!
        ],
    );

    let fee = 10_000_000u64;
    let tx_ok = build_signed_witness_tx(
        &note_ok,
        &sk_ok,
        sc_ok.clone(),
        test_digest(13_101),
        note_ok.assets - fee,
        fee,
        None,
    );
    let tx_immature = build_signed_witness_tx(
        &note_immature,
        &sk_immature,
        sc_immature,
        test_digest(13_102),
        note_immature.assets - fee,
        fee,
        None,
    );
    // Conservation violation: gift + fee = 60M != 50M!
    let tx_bad_val = build_signed_witness_tx(
        &note_bad_val,
        &sk_bad_val,
        sc_bad_val,
        test_digest(13_103),
        note_bad_val.assets,
        fee,
        None,
    );
    let tx_missing = build_signed_witness_tx(
        &note_missing,
        &sk_missing,
        sc_missing,
        test_digest(13_104),
        note_missing.assets - fee,
        fee,
        None,
    );
    // Exact tx_ok but with bogus `size_bits` mismatch!
    let (raw_ok, bits_ok) = jam_raw_tx_v1_with_bits(&tx_ok);
    let (raw_imm, bits_imm) = jam_raw_tx_v1_with_bits(&tx_immature);
    let (raw_bad_val, bits_bad_val) = jam_raw_tx_v1_with_bits(&tx_bad_val);
    let (raw_missing, bits_missing) = jam_raw_tx_v1_with_bits(&tx_missing);

    let mining_cfg = MiningConfig {
        enabled: true,
        mining_shares: vec![(test_digest(42_001), 100)],
        enable_zk: true,
        enable_ai: true,
    };

    let candidates = vec![
        // Invalid/stale txs with higher fees that MUST be skipped cleanly!
        CandidateTxInput {
            tx_id: tx_missing.id,
            fee: fee + 1, // also fee mismatch + missing UTXO
            size_bits: bits_missing,
            raw_jam: raw_missing,
        },
        CandidateTxInput {
            tx_id: tx_immature.id,
            fee,
            size_bits: bits_imm,
            raw_jam: raw_imm,
        },
        CandidateTxInput {
            tx_id: tx_bad_val.id,
            fee,
            size_bits: bits_bad_val,
            raw_jam: raw_bad_val,
        },
        // Valid tx!
        CandidateTxInput {
            tx_id: tx_ok.id,
            fee,
            size_bits: bits_ok,
            raw_jam: raw_ok.clone(),
        },
    ];

    let tpl = CandidateBlockBuilder::build_template(
        &store,
        &mining_cfg,
        PuzzleKind::Zk,
        now,
        &candidates,
    )
    .expect("template builds cleanly skipping all invalid txs");
    assert_eq!(tpl.txs.len(), 1, "ONLY the valid tx may be included");
    assert_eq!(tpl.txs[0].0, tx_ok.id);
    assert_eq!(tpl.total_fees, fee);

    // Also verify mismatched `size_bits` alone causes the tx to be skipped!
    let bad_bits_candidates = vec![CandidateTxInput {
        tx_id: tx_ok.id,
        fee,
        size_bits: bits_ok + 1,
        raw_jam: raw_ok,
    }];
    let tpl_empty = CandidateBlockBuilder::build_template(
        &store,
        &mining_cfg,
        PuzzleKind::Zk,
        now,
        &bad_bits_candidates,
    )
    .expect("template skips size_bits-mismatched tx cleanly");
    assert!(tpl_empty.txs.is_empty());

    // Verify PuzzleKind::Ai reserves AI_POW_TEMPLATE_PROOF_RESERVE_BITS (9_600_000 bits).
    let (_dir_ai, store_ai) = open_test_store();
    let _parent_ai = seed_parent_block(
        &store_ai,
        LOGOS_DUAL_PUZZLE_HEIGHT + 5,
        now - 600,
        10_000,
        10,
        Vec::new(),
    );
    let tpl_zk = CandidateBlockBuilder::build_template(
        &store_ai,
        &mining_cfg,
        PuzzleKind::Zk,
        now,
        &[],
    )
    .expect("post-Logos ZK template");
    let tpl_ai = CandidateBlockBuilder::build_template(
        &store_ai,
        &mining_cfg,
        PuzzleKind::Ai,
        now,
        &[],
    )
    .expect("post-Logos AI template");
    assert_eq!(AI_POW_TEMPLATE_PROOF_RESERVE_BITS, 9_600_000);
    assert!(
        tpl_ai.block_size_bits > AI_POW_TEMPLATE_PROOF_RESERVE_BITS,
        "AI template must reserve 9,600,000 bits for H=524,288 MoE AI-PoW proof headroom (got {})",
        tpl_ai.block_size_bits
    );
    assert!(
        tpl_ai.block_size_bits > tpl_zk.block_size_bits + 7_500_000,
        "AI template headroom ({}) must exceed ZK template ({}) by ~7.6M bits",
        tpl_ai.block_size_bits,
        tpl_zk.block_size_bits
    );
}

// =========================================================================
// 14. Pass 2B C1 & H1 Enabler: Read-Only Ancestor Overlay Competing-Branch
//     Validator (`validate_competing_branch_against_ancestor`)
// =========================================================================

#[test]
fn test_14_validate_competing_branch_against_ancestor_read_only_with_chained_tx() {
    let sk_u0 = [171u32, 172, 173, 174, 175, 176, 177, 178];
    let sk_u1 = [181u32, 182, 183, 184, 185, 186, 187, 188];
    let sk_x = [191u32, 192, 193, 194, 195, 196, 197, 198];
    let sk_y = [201u32, 202, 203, 204, 205, 206, 207, 208];
    let sk_a_old = [211u32, 212, 213, 214, 215, 216, 217, 218];
    let sk_b_old = [221u32, 222, 223, 224, 225, 226, 227, 228];

    let mk_sc = |sk: &[u32; 8]| {
        let (pk, _) = sign_affine(sk, &Digest::ZERO).expect("pk");
        let pkh = hash_cheetah_pubkey(&pk).expect("pkh");
        let sc = SpendCondition(vec![LockPrimitive::Pkh {
            m: 1,
            hashes: vec![pkh],
        }]);
        let lr = sc.hash_digest().expect("lr");
        (sc, lr)
    };
    let (sc_u0, lr_u0) = mk_sc(&sk_u0);
    let (sc_u1, lr_u1) = mk_sc(&sk_u1);
    let (sc_x, lr_x) = mk_sc(&sk_x);
    let (sc_y, lr_y) = mk_sc(&sk_y);
    let (sc_a_old, lr_a_old) = mk_sc(&sk_a_old);
    let (sc_b_old, lr_b_old) = mk_sc(&sk_b_old);

    let u0 = NoteV1 {
        origin_page: 39_900,
        name: NoteName::v1(
            lr_u0,
            &Source {
                hash: test_digest(14_001),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 100_000_000,
    };
    let u1 = NoteV1 {
        origin_page: 39_900,
        name: NoteName::v1(
            lr_u1,
            &Source {
                hash: test_digest(14_002),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 100_000_000,
    };

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    let (_dir, store) = open_test_store();
    let base_ts = current_nockchain_secs() - 3_600;
    let ancestor = seed_parent_block(
        &store,
        40_000,
        base_ts,
        10_000,
        10,
        vec![
            StoredUtxo {
                name: u0.name,
                note: Note::V1(u0.clone()),
                created_height: u0.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            },
            StoredUtxo {
                name: u1.name,
                note: Note::V1(u1.clone()),
                created_height: u1.origin_page,
                created_tx_id: None,
                is_coinbase: false,
            },
        ],
    );

    // Commit canonical old fork:
    // - Block 40_001 (old): spends U0 -> A_old
    // - Block 40_002 (old): spends A_old -> B_old (exercises H+1 created / H+2 spent undo math!)
    let tx_old_1 = build_signed_witness_tx(
        &u0,
        &sk_u0,
        sc_u0.clone(),
        lr_a_old,
        u0.assets - 10_000_000,
        10_000_000,
        None,
    );
    let note_a_old = tx_old_1.build_outputs(40_001).expect("a_old")[0].clone();
    let (_, old_hdr_1) = build_v1_page_extending(
        &ancestor,
        base_ts + 60,
        vec![tx_old_1.id],
        10_000_000,
    );
    let val_old_1 = validator
        .validate_block(&store, old_hdr_1, None, vec![jam_raw_tx_v1(&tx_old_1)], false)
        .expect("validate old 40_001");
    let old_hdr_1_stored = val_old_1.bundle.header.clone();
    store.commit_block(val_old_1.bundle).expect("commit old 40_001");

    let tx_old_2 = build_signed_witness_tx(
        &note_a_old,
        &sk_a_old,
        sc_a_old,
        lr_b_old,
        note_a_old.assets - 10_000_000,
        10_000_000,
        None,
    );
    let note_b_old = tx_old_2.build_outputs(40_002).expect("b_old")[0].clone();
    let (_, old_hdr_2) = build_v1_page_extending(
        &old_hdr_1_stored,
        base_ts + 120,
        vec![tx_old_2.id],
        10_000_000,
    );
    let val_old_2 = validator
        .validate_block(&store, old_hdr_2, None, vec![jam_raw_tx_v1(&tx_old_2)], false)
        .expect("validate old 40_002");
    let old_tip_hash = val_old_2.bundle.header.digest;
    store.commit_block(val_old_2.bundle).expect("commit old 40_002");

    // Verify store state before competing-branch validation:
    // U0 is SPENT, A_old is SPENT, B_old is LIVE, U1 is LIVE.
    assert_eq!(store.tip().expect("tip"), Some((40_002, old_tip_hash)));
    assert!(store.get_utxo(&u0.name).expect("u0").is_none());
    assert!(store.get_utxo(&note_a_old.name).expect("a_old").is_none());
    assert!(store.get_utxo(&note_b_old.name).expect("b_old").is_some());
    assert!(store.get_utxo(&u1.name).expect("u1").is_some());

    // Build an intra-block chained pair (tx1: U0 -> X, tx2: X -> Y) in canonical tap order for fork block 40_001'!
    let mut chained: Option<(RawTxV1, NoteV1, RawTxV1, NoteV1)> = None;
    for nonce in 0u64..128 {
        let f1 = 10_000_000 + nonce * 65_536;
        let tx1 = build_signed_witness_tx(&u0, &sk_u0, sc_u0.clone(), lr_x, u0.assets - f1, f1, None);
        let note_x = tx1.build_outputs(40_001).expect("note_x")[0].clone();
        let f2 = 10_000_000u64;
        let tx2 = build_signed_witness_tx(&note_x, &sk_x, sc_x.clone(), lr_y, note_x.assets - f2, f2, None);
        let note_y = tx2.build_outputs(40_001).expect("note_y")[0].clone();
        if tap_order(&[tx1.id, tx2.id]) == vec![tx1.id, tx2.id] {
            chained = Some((tx1, note_x, tx2, note_y));
            break;
        }
    }
    let (fork_tx1, fork_note_x, fork_tx2, fork_note_y) =
        chained.expect("found forward tap-order chained pair");

    // Competing block 40_001': intra-block chained U0 -> X -> Y!
    let fork_fee_1 = fork_tx1.total_fee().expect("f1") + fork_tx2.total_fee().expect("f2");
    let (fork_page_1, fork_hdr_1_jam) = build_v1_page_extending(
        &ancestor,
        base_ts + 70,
        vec![fork_tx1.id, fork_tx2.id],
        fork_fee_1,
    );
    let fork_hdr_1_stored = StoredHeader::from_page(&fork_page_1, PuzzleKind::Zk, fork_fee_1);

    // Competing block 40_002': spends Y (created in 40_001') -> Z!
    let fork_tx3 = build_signed_witness_tx(
        &fork_note_y,
        &sk_y,
        sc_y,
        test_digest(14_500),
        fork_note_y.assets - 10_000_000,
        10_000_000,
        None,
    );
    let fork_note_z = fork_tx3.build_outputs(40_002).expect("note_z")[0].clone();
    let (fork_page_2, fork_hdr_2_jam) = build_v1_page_extending(
        &fork_hdr_1_stored,
        base_ts + 140,
        vec![fork_tx3.id],
        10_000_000,
    );
    let fork_hdr_2_stored = StoredHeader::from_page(&fork_page_2, PuzzleKind::Zk, 10_000_000);

    // Competing block 40_003': spends U1 -> W (heavier 3-block branch!).
    let fork_tx4 = build_signed_witness_tx(
        &u1,
        &sk_u1,
        sc_u1,
        test_digest(14_600),
        u1.assets - 10_000_000,
        10_000_000,
        None,
    );
    let fork_note_w = fork_tx4.build_outputs(40_003).expect("note_w")[0].clone();
    let (_, fork_hdr_3_jam) = build_v1_page_extending(
        &fork_hdr_2_stored,
        base_ts + 210,
        vec![fork_tx4.id],
        10_000_000,
    );

    // 1. Validate INVALID competing branch where block 2 tries to spend `B_old` (only exists on old fork!).
    let bad_tx_spend_old_fork = build_signed_witness_tx(
        &note_b_old,
        &sk_b_old,
        sc_b_old,
        test_digest(14_999),
        note_b_old.assets - 10_000_000,
        10_000_000,
        None,
    );
    let (_, bad_fork_hdr_2_jam) = build_v1_page_extending(
        &fork_hdr_1_stored,
        base_ts + 145,
        vec![bad_tx_spend_old_fork.id],
        10_000_000,
    );
    let bad_pre = validator
        .prevalidate_blocks_parallel(vec![
            (
                fork_hdr_1_jam.clone(),
                None,
                vec![jam_raw_tx_v1(&fork_tx2), jam_raw_tx_v1(&fork_tx1)],
            ),
            (
                bad_fork_hdr_2_jam,
                None,
                vec![jam_raw_tx_v1(&bad_tx_spend_old_fork)],
            ),
        ])
        .expect("stateless prevalidation of bad branch succeeds");
    let bad_err = validator
        .validate_competing_branch_against_ancestor(&store, 40_000, bad_pre)
        .expect_err("competing block 2 spending old-fork UTXO B_old MUST fail");
    assert!(
        matches!(bad_err, ConsensusError::MissingUtxo { .. }),
        "expected MissingUtxo when spending old-fork note B_old, got {bad_err:?}"
    );
    // CRITICAL: store MUST be 100% untouched!
    assert_eq!(store.tip().expect("tip"), Some((40_002, old_tip_hash)));
    assert!(store.get_utxo(&u0.name).expect("u0").is_none());
    assert!(store.get_utxo(&note_b_old.name).expect("b_old").is_some());
    assert!(store.get_utxo(&fork_note_y.name).expect("y").is_none());

    // 2. Validate VALID 3-block competing branch including intra-block chained tx -> MUST SUCCEED
    //    WITHOUT modifying a single byte of `store`!
    let good_pre = validator
        .prevalidate_blocks_parallel(vec![
            (
                fork_hdr_1_jam,
                None,
                vec![jam_raw_tx_v1(&fork_tx2), jam_raw_tx_v1(&fork_tx1)],
            ),
            (fork_hdr_2_jam, None, vec![jam_raw_tx_v1(&fork_tx3)]),
            (fork_hdr_3_jam, None, vec![jam_raw_tx_v1(&fork_tx4)]),
        ])
        .expect("stateless prevalidation of good branch succeeds");
    let validated_branch = validator
        .validate_competing_branch_against_ancestor(&store, 40_000, good_pre)
        .expect("valid competing branch with intra-block chained tx MUST validate cleanly");
    assert_eq!(validated_branch.len(), 3);
    assert_eq!(validated_branch[0].bundle.spent_names, vec![u0.name]);
    assert!(!validated_branch[0]
        .bundle
        .created_utxos
        .iter()
        .any(|u| u.name == fork_note_x.name));
    assert!(validated_branch[0]
        .bundle
        .created_utxos
        .iter()
        .any(|u| u.name == fork_note_y.name));
    assert_eq!(validated_branch[1].bundle.spent_names, vec![fork_note_y.name]);
    assert!(validated_branch[1]
        .bundle
        .created_utxos
        .iter()
        .any(|u| u.name == fork_note_z.name));
    assert_eq!(validated_branch[2].bundle.spent_names, vec![u1.name]);
    assert!(validated_branch[2]
        .bundle
        .created_utxos
        .iter()
        .any(|u| u.name == fork_note_w.name));

    // CRITICAL: store STILL 100% untouched before apply_reorg!
    assert_eq!(store.tip().expect("tip"), Some((40_002, old_tip_hash)));
    assert!(store.get_utxo(&u0.name).expect("u0").is_none());
    assert!(store.get_utxo(&note_b_old.name).expect("b_old").is_some());
    assert!(store.get_utxo(&fork_note_z.name).expect("z").is_none());
    assert!(store.get_utxo(&fork_note_w.name).expect("w").is_none());

    // 3. Apply the pre-validated bundles via single-txn atomic `store.apply_reorg`!
    let new_tip_hash = validated_branch[2].bundle.header.digest;
    let bundles: Vec<BlockBundle> = validated_branch.into_iter().map(|v| v.bundle).collect();
    store
        .apply_reorg(40_000, bundles)
        .expect("apply_reorg with overlay-validated bundles MUST commit cleanly");
    assert_eq!(store.tip().expect("tip"), Some((40_003, new_tip_hash)));
    assert!(store.get_utxo(&u0.name).expect("u0").is_none());
    assert!(store.get_utxo(&u1.name).expect("u1").is_none());
    assert!(store.get_utxo(&note_a_old.name).expect("a_old").is_none());
    assert!(store.get_utxo(&note_b_old.name).expect("b_old").is_none());
    assert!(store.get_utxo(&fork_note_x.name).expect("x").is_none());
    assert!(store.get_utxo(&fork_note_y.name).expect("y").is_none());
    assert!(store.get_utxo(&fork_note_z.name).expect("z").is_some());
    assert!(store.get_utxo(&fork_note_w.name).expect("w").is_some());
}

// =========================================================================
// 15. Pass 2A #7: BlockValidator Rejects local-page Atom u.pow on Wire Path
// =========================================================================

#[test]
fn test_15_validator_rejects_local_page_atom_pow_on_wire_decode() {
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    let mut arena = NounArena::new();
    let z = arena.atom_u64(0);
    let ver1 = arena.atom_u64(1);
    let dig_n = arena.encode_digest(&test_digest(15_001));
    // Synthetic atom `pow = [~ atom]` (local-page format, FORBIDDEN on wire `page:t`!)
    let fake_pow_atom = arena.atom_bytes_le(&[0xde, 0xad, 0xbe, 0xef]);
    let pow_unit = arena.cell(z, fake_pow_atom);
    let par_n = arena.encode_digest(&test_digest(15_002));
    let bn_n = BigNum::from_u64(1000).encode_noun(&mut arena);
    let ts_n = arena.atom_u64(9_223_372_093_700_000_000);
    let ec_n = arena.atom_u64(1);
    let hgt_n = arena.atom_u64(130_000);
    let body = arena.tuple(&[
        dig_n, pow_unit, par_n, z, z, ts_n, ec_n, bn_n, bn_n, hgt_n, z,
    ]);
    let local_page_n = arena.cell(ver1, body);
    let local_page_jam = jam(&arena, local_page_n).expect("jam").bytes;

    let err = validator
        .prevalidate_block_stateless(local_page_jam, None, Vec::new())
        .expect_err("wire validator MUST reject local-page atom u.pow");
    assert!(
        matches!(err, ConsensusError::Block(_)),
        "expected ConsensusError::Block on atom u.pow, got {err:?}"
    );
}

#[test]
fn rejects_inline_pow_when_external_pow_supplied() {
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");

    // Craft a wire v1 header containing a fake inline `[0 [%ai-pow 0]]` cell AND simultaneously
    // pass external `raw_pow_jam = Some(...)`: MUST reject so `headers.seg` can never be poisoned.
    let mut arena = NounArena::new();
    let z = arena.atom_u64(0);
    let ver1 = arena.atom_u64(1);
    let dig_n = arena.encode_digest(&test_digest(16_001));
    let ai_tag = arena.cord("ai-pow");
    let fake_inline_pow = arena.cell(ai_tag, z);
    let pow_unit = arena.cell(z, fake_inline_pow);
    let par_n = arena.encode_digest(&test_digest(16_002));
    let bn_n = BigNum::from_u64(1000).encode_noun(&mut arena);
    let ts_n = arena.atom_u64(9_223_372_093_700_000_000);
    let ec_n = arena.atom_u64(1);
    let hgt_n = arena.atom_u64(130_000);
    let body = arena.tuple(&[
        dig_n, pow_unit, par_n, z, z, ts_n, ec_n, bn_n, bn_n, hgt_n, z,
    ]);
    let poisoned_hdr_n = arena.cell(ver1, body);
    let poisoned_hdr_jam = jam(&arena, poisoned_hdr_n).expect("jam poisoned hdr").bytes;
    let ext_pow_jam = jam(&arena, fake_inline_pow).expect("jam ext pow").bytes;

    let err = validator
        .prevalidate_block_stateless(poisoned_hdr_jam, Some(ext_pow_jam), Vec::new())
        .expect_err("inline pow alongside external raw_pow_jam MUST be rejected");
    assert!(
        err.to_string().contains("must not include inline pow"),
        "unexpected inline-pow rejection error: {err}"
    );
}

#[test]
fn fork_safety_s1_s2_s3_s4_s5_s6_cross_client_vectors() {
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..Default::default()
    })
    .expect("validator");
    let mining_cfg = MiningConfig {
        enabled: true,
        mining_shares: vec![(test_digest(17_001), 1)],
        enable_zk: true,
        enable_ai: true,
    };

    // Helper: build a valid post-Bythos v1 spend unlocked by a `%hax` preimage.
    let build_hax_spend =
        |seed_tag: u64, pre_arena: &NounArena, pre_id: nockr_primitives::noun::NounId, fee: u64| {
            let pre_jam = jam(pre_arena, pre_id).expect("jam preimage");
            let pre_hash = pre_arena
                .hashable_noun_digest(pre_id, CueBudget::CONSENSUS_TX.max_logical_nodes)
                .expect("hash preimage");
            let sc = SpendCondition(vec![LockPrimitive::Hax {
                hashes: vec![pre_hash],
            }]);
            let sc_hash = sc.hash_digest().expect("sc hash");
            let src = Source {
                hash: test_digest(seed_tag),
                is_coinbase: false,
            };
            let note = NoteV1 {
                origin_page: 54_500,
                name: NoteName::v1(sc_hash, &src),
                note_data: NoteData::empty(),
                assets: fee + 1_000_000,
            };
            let seed = SeedV1 {
                output_source: None,
                lock_root: test_digest(seed_tag + 1),
                note_data: NoteData::empty(),
                gift: 1_000_000,
                parent_hash: note.hash_digest().expect("note hash"),
            };
            let lmp = LockMerkleProof::Stub {
                spend_condition: sc,
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            };
            let mut tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    note.name,
                    SpendV1::Witness {
                        witness: Witness {
                            lmp,
                            pkh: Vec::new(),
                            hax: vec![HaxPreimage {
                                hash: pre_hash,
                                jammed: pre_jam.bytes.into(),
                                hashable_digest: pre_hash,
                            }],
                            tim: 0,
                            leaf_count: 1,
                        },
                        seeds: vec![seed],
                        fee,
                    },
                )],
            };
            tx.id = tx.compute_id().expect("tx id");
            let mut tx_arena = NounArena::new();
            let root = tx.encode_noun(&mut tx_arena).expect("encode tx");
            let out = jam(&tx_arena, root).expect("jam tx");
            (note, tx, out)
        };

    // ---------------------------------------------------------------------
    // S1: 65,537-cell right-nested hax preimage (depth = 65,537, ~4,096 NOCK min fee)
    //     - BlockValidator MUST accept (no fork vs legacy <= 2d3287f Hoon miners).
    //     - CandidateBlockBuilder MUST NOT mine it (100% compatible with master@9caa041c).
    // ---------------------------------------------------------------------
    {
        let mut pre_arena = NounArena::new();
        let zero = pre_arena.atom_u64(0);
        let mut deep = zero;
        for _ in 0..65_537 {
            deep = pre_arena.cell(zero, deep);
        }
        // 65,538 preimage leaves + ~30 overhead leaves -> ~269M nicks (~4,105 NOCK).
        let fee = 300_000_000u64;
        let (note, tx, tx_jam) = build_hax_spend(17_100, &pre_arena, deep, fee);

        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );

        let cand = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            base_ts + 60,
            &[CandidateTxInput {
                tx_id: tx.id,
                raw_jam: tx_jam.bytes.clone(),
                size_bits: tx_jam.bit_len as u64,
                fee,
            }],
        )
        .expect("build candidate");
        assert!(
            cand.page.tx_ids.is_empty(),
            "S1: CandidateBlockBuilder MUST NOT mine a 65,537-deep tx"
        );

        let (_, hdr_jam) = build_v1_page_extending(&parent, base_ts + 60, vec![tx.id], fee);
        let validated = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam.bytes], false)
            .expect("S1: BlockValidator MUST accept a committed 65,537-deep hax block");
        store.commit_block(validated.bundle).expect("commit S1 block");
        assert!(store.get_utxo(&note.name).expect("utxo").is_none());
    }

    // ---------------------------------------------------------------------
    // S2: Oversized single tx (> MAX_HOON_COMPAT_SINGLE_TX_BITS) & %ai-pow reserve
    //     - CandidateBlockBuilder MUST skip any tx > 13,936,000 bits on both ZK and AI.
    // ---------------------------------------------------------------------
    {
        let mut pre_arena = NounArena::new();
        let a = pre_arena.atom_u64(42);
        let (note, tx, tx_jam) = build_hax_spend(17_200, &pre_arena, a, 10_000_000);
        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let _parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );

        assert_eq!(AI_POW_TEMPLATE_PROOF_RESERVE_BITS, 9_600_000);
        assert!(MAX_HOON_COMPAT_SINGLE_TX_BITS < 13_999_512);
        let cand_oversize = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            base_ts + 60,
            &[CandidateTxInput {
                tx_id: tx.id,
                raw_jam: tx_jam.bytes,
                size_bits: MAX_HOON_COMPAT_SINGLE_TX_BITS + 1,
                fee: 10_000_000,
            }],
        )
        .expect("build candidate");
        assert!(
            cand_oversize.page.tx_ids.is_empty(),
            "S2: CandidateBlockBuilder MUST reject tx declaring > MAX_HOON_COMPAT_SINGLE_TX_BITS"
        );
    }

    // ---------------------------------------------------------------------
    // S3: > 1,000,000 encoded jam positions (1,000 distinct 500-cell chains =>
    //     1,001,999 positions, depth 1,500 <= 65,536, ~2.02M bits << 13.936M)
    //     - CandidateBlockBuilder MUST reject it (cannot stall Hoon at NETWORK_CUE_MAX_NODES).
    //     - BlockValidator MUST still accept it cleanly.
    // ---------------------------------------------------------------------
    {
        let mut pre_arena = NounArena::new();
        let zero = pre_arena.atom_u64(0);
        let mut outer = zero;
        for k in 0u64..1_000 {
            let mut chain = pre_arena.atom_u64(k + 1);
            for _ in 0..500 {
                chain = pre_arena.cell(zero, chain);
            }
            outer = pre_arena.cell(chain, outer);
        }
        // 501,000 leaves * 4,096 nicks/leaf ~= 2.053B nicks (~31,320 NOCK).
        let fee = 2_500_000_000u64;
        let (note, tx, tx_jam) = build_hax_spend(17_300, &pre_arena, outer, fee);
        assert!(
            tx_jam.encoded_positions > 1_000_000
                && tx_jam.encoded_positions > MAX_HOON_COMPAT_TX_ENCODED_POSITIONS
        );
        assert!((tx_jam.bit_len as u64) < 3_000_000);

        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );

        let cand = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            base_ts + 60,
            &[CandidateTxInput {
                tx_id: tx.id,
                raw_jam: tx_jam.bytes.clone(),
                size_bits: tx_jam.bit_len as u64,
                fee,
            }],
        )
        .expect("build candidate");
        assert!(
            cand.page.tx_ids.is_empty(),
            "S3: CandidateBlockBuilder MUST NOT mine a >999k-position tx"
        );

        let (_, hdr_jam) = build_v1_page_extending(&parent, base_ts + 60, vec![tx.id], fee);
        let validated = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam.bytes], false)
            .expect("S3: BlockValidator MUST accept committed >1M-position block");
        store.commit_block(validated.bundle).expect("commit S3 block");
        assert!(store.get_utxo(&note.name).expect("utxo").is_none());
    }

    // ---------------------------------------------------------------------
    // S4: 200,001-primitive SpendCondition (depth > 200,001, > old 200,000 cap)
    //     - BlockValidator MUST accept (no fork vs legacy <= 2d3287f Hoon miners).
    //     - CandidateBlockBuilder MUST NOT mine it (depth > 65,536).
    // ---------------------------------------------------------------------
    {
        let sc = SpendCondition(vec![
            LockPrimitive::Tim {
                rel: TimeLockRange::default(),
                abs: TimeLockRange::default(),
            };
            200_001
        ]);
        let sc_hash = sc.hash_digest().expect("sc hash");
        let src = Source {
            hash: test_digest(17_400),
            is_coinbase: false,
        };
        // 200,001 * 5 leaves = 1,000,005 leaves * 4,096 nicks/leaf ~= 4.097B nicks.
        let fee = 4_500_000_000u64;
        let note = NoteV1 {
            origin_page: 54_500,
            name: NoteName::v1(sc_hash, &src),
            note_data: NoteData::empty(),
            assets: fee + 1_000_000,
        };
        let seed = SeedV1 {
            output_source: None,
            lock_root: test_digest(17_401),
            note_data: NoteData::empty(),
            gift: 1_000_000,
            parent_hash: note.hash_digest().expect("note hash"),
        };
        let lmp = LockMerkleProof::Stub {
            spend_condition: sc,
            axis: 1,
            proof: MerkleProof {
                root: sc_hash,
                path: Vec::new(),
            },
        };
        let mut tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                note.name,
                SpendV1::Witness {
                    witness: Witness {
                        lmp,
                        pkh: Vec::new(),
                        hax: Vec::new(),
                        tim: 0,
                        leaf_count: 1,
                    },
                    seeds: vec![seed],
                    fee,
                },
            )],
        };
        tx.id = tx.compute_id().expect("tx id");
        let mut tx_arena = NounArena::new();
        let root = tx.encode_noun(&mut tx_arena).expect("encode S4 tx");
        let tx_jam = jam(&tx_arena, root).expect("jam S4 tx");

        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );

        let cand = CandidateBlockBuilder::build_template(
            &store,
            &mining_cfg,
            PuzzleKind::Zk,
            base_ts + 60,
            &[CandidateTxInput {
                tx_id: tx.id,
                raw_jam: tx_jam.bytes.clone(),
                size_bits: tx_jam.bit_len as u64,
                fee,
            }],
        )
        .expect("build candidate");
        assert!(
            cand.page.tx_ids.is_empty(),
            "S4: CandidateBlockBuilder MUST NOT mine a 200,001-primitive SpendCondition"
        );

        let (_, hdr_jam) = build_v1_page_extending(&parent, base_ts + 60, vec![tx.id], fee);
        let validated = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam.bytes], false)
            .expect("S4: BlockValidator MUST accept committed 200,001-primitive SpendCondition");
        store.commit_block(validated.bundle).expect("commit S4 block");
        assert!(store.get_utxo(&note.name).expect("utxo").is_none());
    }

    // ---------------------------------------------------------------------
    // S5: 014-aletheia fund-recovery witness with > 4,096 dummy MerkleProof.path hashes
    //     - Consensus decode MUST accept 5,000 dummy hashes (<= 500,000).
    //     - Mempool decode MUST reject (> 64).
    // ---------------------------------------------------------------------
    {
        let dummy_path: Vec<Digest> = (0u64..5_000).map(|i| test_digest(20_000 + i)).collect();
        let fund_name = NoteName {
            first: *FUND_NOTE_FIRSTNAME,
            last: test_digest(17_500),
        };
        let sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let lmp = LockMerkleProof::Stub {
            spend_condition: sc,
            axis: 7, // non-canonical stub axis allowed for fund-recovery spends
            proof: MerkleProof {
                root: *PROTOCOL_FUND_ADDRESS,
                path: dummy_path,
            },
        };
        let seed = SeedV1 {
            output_source: None,
            lock_root: test_digest(17_501),
            note_data: NoteData::empty(),
            gift: 1_000_000,
            parent_hash: test_digest(17_502),
        };
        let mut tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                fund_name,
                SpendV1::Witness {
                    witness: Witness {
                        lmp,
                        pkh: Vec::new(),
                        hax: Vec::new(),
                        tim: 0,
                        leaf_count: 1,
                    },
                    seeds: vec![seed],
                    fee: 200_000_000,
                },
            )],
        };
        tx.id = tx.compute_id().expect("S5 tx id");
        let mut tx_arena = NounArena::new();
        let root = tx.encode_noun(&mut tx_arena).expect("encode S5 tx");
        let tx_jam = jam(&tx_arena, root).expect("jam S5 tx").bytes;

        let mut decode_arena = NounArena::new();
        let dec_root = cue_with_budget(&mut decode_arena, &tx_jam, CueBudget::CONSENSUS_TX, true)
            .expect("cue S5 tx");
        let decoded_cons = RawTxV1::decode_noun(&decode_arena, dec_root)
            .expect("S5: consensus decode MUST accept 5,000-hash MerkleProof.path");
        let SpendV1::Witness { witness, .. } = &decoded_cons.spends[0].1 else {
            panic!("expected witness spend");
        };
        assert_eq!(witness.lmp.proof().path.len(), 5_000);
        assert!(
            RawTxV1::decode_noun_for_mempool(&decode_arena, dec_root).is_err(),
            "S5: mempool decode MUST reject 5,000-hash MerkleProof.path (> 64)"
        );
    }

    // ---------------------------------------------------------------------
    // S6 (aligned with upstream `nockchain@9caa041c` `based-noun` `1 << 20`):
    //   - Depth-19 shared binary DAG hax preimage (1,048,575 logical nodes <= 1,048,576):
    //     BlockValidator MUST accept it in O(physical nodes); mempool/miner MUST reject (>250k).
    //   - Depth-20 shared binary DAG hax preimage (2,097,151 logical nodes > 1,048,576):
    //     MUST be rejected by BlockValidator (matching upstream `based-noun` `1 << 20`).
    //   - Depth-25 DAG (>16M logical nodes) MUST fail closed at cue time in O(1).
    // ---------------------------------------------------------------------
    {
        let mut pre_arena = NounArena::new();
        let mut dag19 = pre_arena.atom_u64(0);
        for _ in 0..19 {
            dag19 = pre_arena.cell(dag19, dag19);
        }
        assert_eq!(pre_arena.logical_nodes(dag19), (1u64 << 20) - 1);
        // 2^19 = 524,288 leaves * 4,096 nicks/leaf = 2,147,483,648 nicks.
        let fee19 = 2_500_000_000u64;
        let (note, tx, tx_jam) = build_hax_spend(17_600, &pre_arena, dag19, fee19);

        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );

        // Miner/mempool MUST reject the 1,048,575-node hax DAG (exceeds mempool 250k cap).
        let tpl_s6 = CandidateBlockBuilder::build_template(
            &store,
            &MiningConfig {
                enabled: true,
                enable_zk: true,
                enable_ai: false,
                mining_shares: vec![(test_digest(17_601), 1)],
            },
            PuzzleKind::Zk,
            base_ts + 60,
            &[CandidateTxInput {
                tx_id: tx.id,
                fee: fee19,
                size_bits: tx_jam.bit_len as u64,
                raw_jam: tx_jam.bytes.clone(),
            }],
        )
        .expect("template skips over-cap hax DAG tx");
        assert!(
            tpl_s6.txs.is_empty(),
            "S6: CandidateBlockBuilder MUST NOT mine a boundary 1M-node hax DAG tx"
        );

        let (_, hdr_jam) = build_v1_page_extending(&parent, base_ts + 60, vec![tx.id], fee19);
        let validated = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam.bytes], false)
            .expect("S6: BlockValidator MUST accept committed 1,048,575-node shared hax DAG");
        store.commit_block(validated.bundle).expect("commit S6 block");
        assert!(store.get_utxo(&note.name).expect("utxo").is_none());

        // Depth-20 DAG (2,097,151 > 1,048,576 upstream `based-noun` cap) MUST be rejected!
        let dag20 = pre_arena.cell(dag19, dag19);
        assert_eq!(pre_arena.logical_nodes(dag20), (1u64 << 21) - 1);
        let fee20 = 5_000_000_000u64;
        let (note20, tx20, tx20_jam) = build_hax_spend(17_602, &pre_arena, dag20, fee20);
        let (_dir20, store20) = open_test_store();
        let parent20 = seed_parent_block(
            &store20,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note20.name,
                note: Note::V1(note20.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let (_, hdr20_jam) = build_v1_page_extending(&parent20, base_ts + 60, vec![tx20.id], fee20);
        assert!(
            validator
                .validate_block(&store20, hdr20_jam, None, vec![tx20_jam.bytes], false)
                .is_err(),
            "S6: BlockValidator MUST reject >1,048,576-node hax preimage (matching upstream based-noun)"
        );

        // 25-level DAG (67M logical nodes > 16M cap) MUST still fail closed in O(1).
        let mut bomb_arena = NounArena::new();
        let mut bomb = bomb_arena.atom_u64(0);
        for _ in 0..25 {
            bomb = bomb_arena.cell(bomb, bomb);
        }
        let bomb_jam = jam(&bomb_arena, bomb).expect("jam 25-level DAG").bytes;
        let mut check_arena = NounArena::new();
        assert!(
            cue_with_budget(&mut check_arena, &bomb_jam, CueBudget::CONSENSUS_TX, true).is_err(),
            "S6: >16M logical-node DAG MUST still be rejected by CONSENSUS_TX"
        );
    }

    // ---------------------------------------------------------------------
    // S3 narrow envelope window (depth 65,525 bare => 65,536 bare / 65,537 wrapped):
    //   - CandidateBlockBuilder MUST reject it (`CueBudget::MEMPOOL_TX.max_depth = 65_000`)
    //     so a nockchain-rs miner never produces a tx whose `[%heard-tx raw-tx]` wrapper
    //     exceeds upstream `NETWORK_CUE_MAX_DEPTH = 65_536`.
    // ---------------------------------------------------------------------
    {
        let mut pre_arena = NounArena::new();
        let z = pre_arena.atom_u64(0);
        let mut spine = z;
        for _ in 0..65_520 {
            spine = pre_arena.cell(z, spine);
        }
        let fee = 300_000_000u64;
        let (note, tx, tx_jam) = build_hax_spend(17_650, &pre_arena, spine, fee);
        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let _parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let tpl = CandidateBlockBuilder::build_template(
            &store,
            &MiningConfig {
                enabled: true,
                enable_zk: true,
                enable_ai: false,
                mining_shares: vec![(test_digest(17_651), 1)],
            },
            PuzzleKind::Zk,
            base_ts + 60,
            &[CandidateTxInput {
                tx_id: tx.id,
                fee,
                size_bits: tx_jam.bit_len as u64,
                raw_jam: tx_jam.bytes.clone(),
            }],
        )
        .expect("template skips narrow-window deep tx");
        assert!(
            tpl.txs.is_empty(),
            "S3: CandidateBlockBuilder MUST reject bare tx with depth > 65,000 (wrapper headroom)"
        );
    }

    // ---------------------------------------------------------------------
    // Item 3 (multi-key per-tx logical-node sum is MEMPOOL-ONLY):
    //   Two SeedV1 keys each carrying ~600,000 logical nodes (each <= upstream 1 << 20
    //   dfs_dyck budget: 3*L - 2 ~ 900,000 <= 1,048,576; per-tx SUM ~ 1,200,000 > 1,048,576),
    //   overwritten in canonical tap order by a 3rd seed setting note_data[%x] = 0.
    //   - RawTxV1::decode_noun_for_mempool MUST reject (per-tx 1M sum enforced in mempool).
    //   - BlockValidator MUST accept (per-tx 1M sum is disabled in consensus).
    // ---------------------------------------------------------------------
    {
        use nockr_primitives::tx::{tas, NoteDataValue};
        use std::collections::BTreeMap;

        // Build two distinct 18-level-plus balanced trees of L = 300,000 leaves
        // (logical_nodes = 599,999, depth <= 19, dfs_dyck = 3*300,000 - 2 = 899,998 <= 1,048,576).
        let build_balanced_leaves = |arena: &mut NounArena, leaf_val: u64, leaves: usize| -> nockr_primitives::noun::NounId {
            // Compose from exact power-of-two shared subtrees so jam stays tiny (< 2 KB)!
            let mut pows = Vec::with_capacity(20);
            let mut cur = arena.atom_u64(leaf_val);
            pows.push(cur);
            for _ in 0..19 {
                cur = arena.cell(cur, cur);
                pows.push(cur);
            }
            let mut acc: Option<nockr_primitives::noun::NounId> = None;
            for bit in 0..20 {
                if (leaves >> bit) & 1 == 1 {
                    acc = Some(match acc {
                        None => pows[bit],
                        Some(prev) => arena.cell(prev, pows[bit]),
                    });
                }
            }
            acc.expect("non-zero leaves")
        };

        let mut nd_arena = NounArena::new();
        let tree_a = build_balanced_leaves(&mut nd_arena, 1, 300_000);
        let tree_b = build_balanced_leaves(&mut nd_arena, 2, 300_000);
        let z = nd_arena.atom_u64(0);
        assert_eq!(nd_arena.logical_nodes(tree_a), 599_999);
        assert_eq!(nd_arena.logical_nodes(tree_b), 599_999);

        let make_nd = |arena: &NounArena, id: nockr_primitives::noun::NounId, leaves: u64| {
            let jammed = jam(arena, id).expect("jam nd").bytes;
            let digest = arena
                .hashable_noun_digest(id, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
                .expect("hash nd");
            let mut entries = BTreeMap::new();
            entries.insert(
                tas(b"x"),
                NoteDataValue {
                    jammed: jammed.into(),
                    leaf_count: leaves,
                    hashable_digest: digest,
                },
            );
            NoteData { entries }
        };
        let nd_a = make_nd(&nd_arena, tree_a, 300_000);
        let nd_b = make_nd(&nd_arena, tree_b, 300_000);
        let nd_zero = make_nd(&nd_arena, z, 1);

        let sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let sc_hash = sc.hash_digest().expect("sc hash");
        let src = Source {
            hash: test_digest(17_680),
            is_coinbase: false,
        };
        let shared_lock_root = test_digest(17_681);
        let fee = 10_000_000u64;

        let mut chosen: Option<(NoteV1, RawTxV1, Vec<u8>)> = None;
        for nonce in 0u64..128 {
            let g1 = 100_000u64;
            let g2 = 200_000u64;
            let g3 = 300_000u64 + nonce;
            let note = NoteV1 {
                origin_page: 54_500,
                name: NoteName::v1(sc_hash, &src),
                note_data: NoteData::empty(),
                assets: fee + g1 + g2 + g3,
            };
            let parent_hash = note.hash_digest().expect("note hash");
            let s1 = SeedV1 {
                output_source: None,
                lock_root: shared_lock_root,
                note_data: nd_a.clone(),
                gift: g1,
                parent_hash,
            };
            let s2 = SeedV1 {
                output_source: None,
                lock_root: shared_lock_root,
                note_data: nd_b.clone(),
                gift: g2,
                parent_hash,
            };
            let s3 = SeedV1 {
                output_source: None,
                lock_root: shared_lock_root,
                note_data: nd_zero.clone(),
                gift: g3,
                parent_hash,
            };
            let lmp = LockMerkleProof::Stub {
                spend_condition: sc.clone(),
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            };
            let mut tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    note.name,
                    SpendV1::Witness {
                        witness: Witness {
                            lmp,
                            pkh: Vec::new(),
                            hax: Vec::new(),
                            tim: 0,
                            leaf_count: 1,
                        },
                        seeds: vec![s1, s2, s3],
                        fee,
                    },
                )],
            };
            if let Ok(min_f) = tx.calculate_min_fee(55_001) {
                if min_f <= fee && tx.build_outputs(55_001).is_ok() {
                    tx.id = tx.compute_id().expect("tx id");
                    let mut tx_arena = NounArena::new();
                    let root = tx.encode_noun(&mut tx_arena).expect("encode multi-key tx");
                    let tx_jam = jam(&tx_arena, root).expect("jam multi-key tx").bytes;
                    chosen = Some((note, tx, tx_jam));
                    break;
                }
            }
        }
        let (note, tx, tx_jam) =
            chosen.expect("found seed ordering where zero overwrites both 600k keys");

        // Mempool decode MUST reject (per-tx sum 1.2M > 1,048,576)!
        let mut mp_arena = NounArena::new();
        let mp_root = cue_with_budget(&mut mp_arena, &tx_jam, CueBudget::MEMPOOL_TX, true)
            .expect("cue multi-key tx");
        assert!(
            RawTxV1::decode_noun_for_mempool(&mp_arena, mp_root).is_err(),
            "Item 3: mempool MUST enforce per-tx 1M key-logical sum on two 600k keys"
        );

        // Consensus BlockValidator MUST accept (per-tx sum is mempool-only)!
        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let (_, hdr_jam) = build_v1_page_extending(&parent, base_ts + 60, vec![tx.id], fee);
        let validated = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam], false)
            .expect("Item 3: BlockValidator MUST accept Hoon-valid tx with two 600k-node keys");
        store
            .commit_block(validated.bundle)
            .expect("commit multi-key block");
        assert!(store.get_utxo(&note.name).expect("utxo").is_none());
    }

    // ---------------------------------------------------------------------
    // Deep NoteData overwritten by a second seed sharing the same lock_root:
    //   Seed 1 carries depth-65,537 note_data[%x], overwritten in canonical tap order by
    //   Seed 2 carrying note_data[%x] = 0 (post-merge words = 3 <= 2,048).
    //   `NoteData::encode_noun_cached` MUST use `CONSENSUS_TX` so `compute_id`,
    //   `calculate_min_fee`, and `build_outputs` validate cleanly without DepthExceeded.
    // ---------------------------------------------------------------------
    {
        use nockr_primitives::tx::{tas, NoteDataValue};
        use std::collections::BTreeMap;

        let mut nd_arena = NounArena::new();
        let z = nd_arena.atom_u64(0);
        let mut deep_nd = z;
        for _ in 0..65_537 {
            deep_nd = nd_arena.cell(z, deep_nd);
        }
        let deep_jam = jam(&nd_arena, deep_nd).expect("jam deep note_data").bytes;
        let deep_hash = nd_arena
            .hashable_noun_digest(deep_nd, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
            .expect("hash deep note_data");
        let zero_jam = jam(&nd_arena, z).expect("jam 0").bytes;
        let zero_hash = nd_arena
            .hashable_noun_digest(z, nockr_primitives::noun::DEFAULT_MAX_LOGICAL_NODES)
            .expect("hash 0");

        let mut entries_deep = BTreeMap::new();
        entries_deep.insert(
            tas(b"x"),
            NoteDataValue {
                jammed: deep_jam.into(),
                leaf_count: 65_538,
                hashable_digest: deep_hash,
            },
        );
        let mut entries_zero = BTreeMap::new();
        entries_zero.insert(
            tas(b"x"),
            NoteDataValue {
                jammed: zero_jam.into(),
                leaf_count: 1,
                hashable_digest: zero_hash,
            },
        );

        let sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let sc_hash = sc.hash_digest().expect("sc hash");
        let src = Source {
            hash: test_digest(17_700),
            is_coinbase: false,
        };
        let shared_lock_root = test_digest(17_701);
        let fee = 10_000_000u64;

        let mut chosen: Option<(NoteV1, RawTxV1, Vec<u8>)> = None;
        for nonce in 0u64..128 {
            let g1 = 500_000u64;
            let g2 = 500_000u64 + nonce;
            let note = NoteV1 {
                origin_page: 54_500,
                name: NoteName::v1(sc_hash, &src),
                note_data: NoteData::empty(),
                assets: fee + g1 + g2,
            };
            let parent_hash = note.hash_digest().expect("note hash");
            let s1 = SeedV1 {
                output_source: None,
                lock_root: shared_lock_root,
                note_data: NoteData {
                    entries: entries_deep.clone(),
                },
                gift: g1,
                parent_hash,
            };
            let s2 = SeedV1 {
                output_source: None,
                lock_root: shared_lock_root,
                note_data: NoteData {
                    entries: entries_zero.clone(),
                },
                gift: g2,
                parent_hash,
            };
            let lmp = LockMerkleProof::Stub {
                spend_condition: sc.clone(),
                axis: 1,
                proof: MerkleProof {
                    root: sc_hash,
                    path: Vec::new(),
                },
            };
            let mut tx = RawTxV1 {
                id: Digest::ZERO,
                spends: vec![(
                    note.name,
                    SpendV1::Witness {
                        witness: Witness {
                            lmp,
                            pkh: Vec::new(),
                            hax: Vec::new(),
                            tim: 0,
                            leaf_count: 1,
                        },
                        seeds: vec![s1, s2],
                        fee,
                    },
                )],
            };
            if let Ok(min_f) = tx.calculate_min_fee(55_001) {
                if min_f <= fee {
                    tx.id = tx.compute_id().expect("tx id");
                    let mut tx_arena = NounArena::new();
                    let root = tx.encode_noun(&mut tx_arena).expect("encode overwritten deep tx");
                    let tx_jam = jam(&tx_arena, root).expect("jam overwritten deep tx").bytes;
                    chosen = Some((note, tx, tx_jam));
                    break;
                }
            }
        }
        let (note, tx, tx_jam) = chosen.expect("found seed ordering where zero overwrites deep");

        let (_dir, store) = open_test_store();
        let base_ts = 9_223_372_093_700_000_000u64;
        let parent = seed_parent_block(
            &store,
            55_000,
            base_ts,
            1_000_000,
            10,
            vec![StoredUtxo {
                name: note.name,
                note: Note::V1(note.clone()),
                created_height: 54_500,
                created_tx_id: None,
                is_coinbase: false,
            }],
        );
        let (_, hdr_jam) = build_v1_page_extending(&parent, base_ts + 60, vec![tx.id], fee);
        let validated = validator
            .validate_block(&store, hdr_jam, None, vec![tx_jam], false)
            .expect("BlockValidator MUST accept committed tx with overwritten depth-65,537 NoteData");
        store
            .commit_block(validated.bundle)
            .expect("commit overwritten deep NoteData block");
        assert!(store.get_utxo(&note.name).expect("utxo").is_none());
    }
}

#[test]
fn v1_block_validation_canonicalizes_unsigned_malleable_variants_and_rejects_bad_pins() {
    use nockr_consensus::{CandidateBlockBuilder, CandidateTxInput, MiningConfig};
    use nockr_primitives::tx::{hash_seeds_v1, LockMerkleProof, LockPrimitive, MerkleProof, SeedV1, Source, SpendCondition, SpendV1, TimeLockRange, Witness};

    let tim_sc = SpendCondition(vec![LockPrimitive::Tim {
        rel: TimeLockRange::default(),
        abs: TimeLockRange::default(),
    }]);
    let tim_root = tim_sc.hash_digest().expect("tim root");
    let note = NoteV1 {
        origin_page: 54_500,
        name: NoteName {
            first: NoteName::v1_first_from_lock_root(tim_root),
            last: test_digest(91_001),
        },
        note_data: NoteData::empty(),
        assets: 10_000_000,
    };
    let parent_hash = note.hash_digest().expect("note hash");
    let fee = 1_000_000u64;
    let lmp = LockMerkleProof::Full {
        spend_condition: tim_sc,
        axis: 1,
        proof: MerkleProof {
            root: tim_root,
            path: Vec::new(),
        },
    };
    let mut wit = Witness {
        lmp,
        pkh: Vec::new(),
        hax: Vec::new(),
        tim: 0,
        leaf_count: 0,
    };
    wit.leaf_count = wit.compute_leaf_count().expect("leaf count");

    let s0 = SeedV1 {
        output_source: None,
        lock_root: test_digest(91_002),
        note_data: NoteData::empty(),
        gift: note.assets - fee,
        parent_hash,
    };
    let good_src = Source {
        hash: hash_seeds_v1(std::slice::from_ref(&s0), false).expect("src hash"),
        is_coinbase: false,
    };
    let bad_src = Source {
        hash: good_src.hash,
        is_coinbase: true,
    };

    let build_tx = |seed: SeedV1| -> (RawTxV1, Vec<u8>, u64) {
        let mut tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                note.name,
                SpendV1::Witness {
                    witness: wit.clone(),
                    seeds: vec![seed],
                    fee,
                },
            )],
        };
        tx.id = tx.compute_id().expect("tx id");
        let mut arena = NounArena::new();
        let root = tx.encode_noun(&mut arena).expect("encode");
        let j = jam(&arena, root).expect("jam");
        (tx, j.bytes, j.bit_len as u64)
    };

    let (small_tx, small_jam, small_bits) = build_tx(s0.clone());
    let (bloated_tx, bloated_jam, bloated_bits) = build_tx(SeedV1 {
        output_source: Some(good_src),
        ..s0.clone()
    });
    let (bad_pin_tx, bad_pin_jam, _) = build_tx(SeedV1 {
        output_source: Some(bad_src),
        ..s0
    });
    assert_eq!(small_tx.id, bloated_tx.id);
    assert_eq!(small_tx.id, bad_pin_tx.id);
    assert!(small_bits < bloated_bits);

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        enforce_future_timestamp: false,
        ..ValidationConfig::default()
    })
    .expect("validator");

    let base_ts = 9_223_372_093_700_000_000u64;
    let seed_utxo = StoredUtxo {
        name: note.name,
        note: Note::V1(note.clone()),
        created_height: 54_500,
        created_tx_id: None,
        is_coinbase: false,
    };

    // Both small and bloated valid variants validate to identical canonical bytes and block size.
    let (_d1, store_small) = open_test_store();
    let parent1 = seed_parent_block(&store_small, 55_000, base_ts, 1_000_000, 10, vec![seed_utxo.clone()]);
    let (_, hdr1) = build_v1_page_extending(&parent1, base_ts + 60, vec![small_tx.id], fee);
    let val_small = validator
        .validate_block(&store_small, hdr1, None, vec![small_jam.clone()], false)
        .expect("small variant validates");

    let (_d2, store_bloated) = open_test_store();
    let parent2 = seed_parent_block(&store_bloated, 55_000, base_ts, 1_000_000, 10, vec![seed_utxo.clone()]);
    let (_, hdr2) = build_v1_page_extending(&parent2, base_ts + 60, vec![bloated_tx.id], fee);
    let val_bloated = validator
        .validate_block(&store_bloated, hdr2, None, vec![bloated_jam.clone()], false)
        .expect("bloated valid variant validates and canonicalizes");

    assert_eq!(val_bloated.block_size_bits, val_small.block_size_bits);
    assert_eq!(val_bloated.bundle.raw_txs, vec![(small_tx.id, small_jam)]);

    // Invalid output_source pin must be rejected (never repaired by canonicalization).
    let (_d3, store_bad) = open_test_store();
    let parent3 = seed_parent_block(&store_bad, 55_000, base_ts, 1_000_000, 10, vec![seed_utxo]);
    let (_, hdr3) = build_v1_page_extending(&parent3, base_ts + 60, vec![bad_pin_tx.id], fee);
    assert!(
        validator
            .validate_block(&store_bad, hdr3, None, vec![bad_pin_jam], false)
            .is_err(),
        "invalid output_source pin must fail block validation"
    );

    // CandidateBlockBuilder must skip non-canonical malleable payloads.
    let tpl = CandidateBlockBuilder::build_template(
        &store_bad,
        &MiningConfig {
            enabled: true,
            enable_zk: true,
            enable_ai: false,
            mining_shares: vec![(test_digest(91_099), 1)],
        },
        PuzzleKind::Zk,
        base_ts + 60,
        &[CandidateTxInput {
            tx_id: bloated_tx.id,
            fee,
            size_bits: bloated_bits,
            raw_jam: bloated_jam,
        }],
    )
    .expect("template skips non-canonical malleable tx");
    assert!(
        tpl.txs.is_empty(),
        "miner template must not select non-canonical malleable v1 payload"
    );
}
