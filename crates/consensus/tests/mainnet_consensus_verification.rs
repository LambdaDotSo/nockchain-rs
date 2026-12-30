//! End-to-end REAL cryptographic verification of mainnet blocks in `nockr-consensus`:
//! 1. Exact cross-puzzle `block_work_at` & `accumulated_work` parity on real consecutive
//!    mainnet AI/ZK transitions (`198699 -> 198700 -> 198701 -> 198702` and `198707 -> 198708 -> 198709`).
//! 2. Exact coinbase emission & `014-aletheia` 80/20 protocol-fund split validation across all 20 blocks.
//! 3. REAL ZK-PoW STARK verification (`zkvm_jetpack::form::verify::verify`) on ALL 4 real mainnet
//!    ZK-PoW v5 blocks (`198701, 198702, 198705, 198707`) + adversarial tamper rejections.
//! 4. REAL AI-PoW Plonky3 recursive STARK verification on ALL 5 real mainnet AI-PoW blocks
//!    (`198699, 198700, 198708, 198709, 198736`) + adversarial tamper rejections (wrong commitment,
//!    tightened target, mutated cert bytes, disk cache hit verification!).
//! 5. Full `BlockValidator::validate_block` pipeline into `NockrStore`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use base64::Engine;
use nockr_consensus::{
    block_work_at, validate_coinbase, verify_page_zk_pow, verify_zk_pow_jam, AiPowVerifier,
    BlockValidator, ConsensusError, ValidationConfig,
};
use nockr_primitives::block::{Page, PowArtifact, PuzzleKind};
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_storage::{NockrStore, StorageConfig, StorageMode};
use num_bigint::BigUint;
use serde::Deserialize;
use tempfile::tempdir;

#[derive(Deserialize)]
struct FixtureTx {
    fee: u64,
    jam_b64: String,
}

#[derive(Deserialize)]
struct FixtureBlock {
    height: u64,
    jam_b64: String,
    pow_jam_b64: Option<String>,
    txs: Vec<FixtureTx>,
}

fn load_golden_blocks() -> Vec<FixtureBlock> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let raw = std::fs::read_to_string(&path).expect("read golden_blocks.json");
    serde_json::from_str(&raw).expect("parse golden_blocks.json")
}

#[test]
fn mainnet_exact_dual_puzzle_accumulated_work_and_coinbase_parity() {
    let blocks = load_golden_blocks();
    let b64 = base64::engine::general_purpose::STANDARD;

    let mut pages_by_height: HashMap<u64, (Page, Option<PuzzleKind>)> = HashMap::new();
    for fb in &blocks {
        let hdr_bytes = b64.decode(&fb.jam_b64).expect("hdr b64");
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &hdr_bytes, CueBudget::DEFAULT_WIRE, true)
            .expect("cue page");
        let page = Page::decode_noun(&arena, root).expect("decode page");

        let total_fees: u64 = fb.txs.iter().map(|t| t.fee).sum();
        validate_coinbase(&page, total_fees)
            .unwrap_or_else(|e| panic!("height {} coinbase validation failed: {e}", fb.height));

        let pkind = fb.pow_jam_b64.as_ref().map(|pb| {
            let bytes = b64.decode(pb).expect("pow b64");
            let mut pa = NounArena::new();
            let pr = cue_with_budget(&mut pa, &bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
            PowArtifact::decode_noun(&pa, pr).expect("decode pow").puzzle_kind()
        });

        pages_by_height.insert(fb.height, (page, pkind));
    }

    // Verify exact cross-puzzle `accumulated_work` deltas on ALL consecutive mainnet transitions!
    let consecutive_pairs = [
        (0u64, 1u64),
        (1, 2),
        (38_999, 39_000),
        (198_699, 198_700), // AI -> AI
        (198_700, 198_701), // AI -> ZK
        (198_701, 198_702), // ZK -> ZK
        (198_707, 198_708), // ZK -> AI
        (198_708, 198_709), // AI -> AI
    ];
    for (prev_h, cur_h) in consecutive_pairs {
        let (prev_page, _) = &pages_by_height[&prev_h];
        let (cur_page, cur_kind) = &pages_by_height[&cur_h];
        assert_eq!(cur_page.parent, prev_page.digest, "parent link {prev_h}->{cur_h}");
        let kind = cur_kind.unwrap_or(PuzzleKind::Zk);
        let work = block_work_at(cur_h, kind, &cur_page.target.0);
        let expected_acc = &prev_page.accumulated_work.0 + &work;
        assert_eq!(
            cur_page.accumulated_work.0, expected_acc,
            "EXACT accumulated_work mismatch on mainnet transition {prev_h}->{cur_h} ({kind:?})"
        );
        eprintln!(
            "[WORK PARITY OK] {prev_h} -> {cur_h} ({kind:?}): +{} work units (EXACT match!)",
            work
        );
    }
}

#[test]
fn real_zk_pow_stark_verification_on_mainnet_v5_blocks_and_tamper_rejection() {
    let blocks = load_golden_blocks();
    let b64 = base64::engine::general_purpose::STANDARD;

    let mut verified_count = 0usize;
    for fb in &blocks {
        let Some(pow_b64) = &fb.pow_jam_b64 else {
            continue;
        };
        let hdr_bytes = b64.decode(&fb.jam_b64).expect("hdr");
        let pow_bytes = b64.decode(pow_b64).expect("pow");

        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &hdr_bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let page = Page::decode_noun(&arena, root).expect("page");

        let mut pa = NounArena::new();
        let pr = cue_with_budget(&mut pa, &pow_bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let pow = PowArtifact::decode_noun(&pa, pr).expect("pow");
        if pow.puzzle_kind() != PuzzleKind::Zk {
            continue;
        }

        let t0 = Instant::now();
        let res = verify_page_zk_pow(&page, &pow_bytes)
            .unwrap_or_else(|e| panic!("height {} REAL ZK-PoW STARK verify failed: {e}", fb.height));
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[REAL ZK-PoW STARK OK] height={} v{} verified in {:.2} ms (pow_hash={})",
            fb.height, res.version, ms, res.pow_hash
        );
        verified_count += 1;

        // Adversarial 1: tampered commitment MUST be rejected!
        let mut bad_commit = res.commitment;
        bad_commit.0[0] = bad_commit.0[0] + nockr_primitives::belt::Belt::ONE;
        let err = verify_zk_pow_jam(fb.height, &pow_bytes, bad_commit, &page.target.0)
            .expect_err("tampered commitment must fail");
        assert!(matches!(err, ConsensusError::InvalidZkPow { .. }));

        // Adversarial 2: impossibly tight target (1) MUST be rejected!
        let err = verify_zk_pow_jam(fb.height, &pow_bytes, res.commitment, &BigUint::from(1u8))
            .expect_err("target=1 must fail");
        assert!(matches!(err, ConsensusError::InvalidZkPow { .. }));

        // Adversarial 3: wrong version era height (height=100 expects v0, not v5) MUST be rejected!
        let err = verify_zk_pow_jam(100, &pow_bytes, res.commitment, &page.target.0)
            .expect_err("wrong height era must fail");
        assert!(matches!(err, ConsensusError::InvalidZkPow { .. }));

        // Adversarial 4: bit-flipped STARK proof bytes MUST be rejected!
        let mut tampered_bytes = pow_bytes.clone();
        let flip_idx = tampered_bytes.len() / 2;
        tampered_bytes[flip_idx] ^= 0xFF;
        let err = verify_zk_pow_jam(fb.height, &tampered_bytes, res.commitment, &page.target.0)
            .expect_err("tampered STARK proof must fail");
        assert!(matches!(err, ConsensusError::InvalidZkPow { .. }));
    }

    assert_eq!(verified_count, 4, "expected 4 real mainnet ZK-PoW v5 blocks verified");
}

#[test]
fn real_ai_pow_plonky3_recursive_stark_verification_on_mainnet_blocks_and_tamper_rejection() {
    let blocks = load_golden_blocks();
    let b64 = base64::engine::general_purpose::STANDARD;
    let cache_dir = tempdir().expect("cache dir");
    let verifier = AiPowVerifier::new(Some(cache_dir.path().to_path_buf()))
        .expect("init AiPowVerifier");

    let mut verified_count = 0usize;
    let mut last_valid: Option<(u64, Page, Vec<u8>)> = None;

    for fb in &blocks {
        let Some(pow_b64) = &fb.pow_jam_b64 else {
            continue;
        };
        let hdr_bytes = b64.decode(&fb.jam_b64).expect("hdr");
        let pow_bytes = b64.decode(pow_b64).expect("pow");

        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &hdr_bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let page = Page::decode_noun(&arena, root).expect("page");

        let mut pa = NounArena::new();
        let pr = cue_with_budget(&mut pa, &pow_bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let pow = PowArtifact::decode_noun(&pa, pr).expect("pow");
        if pow.puzzle_kind() != PuzzleKind::Ai {
            continue;
        }

        let t0 = Instant::now();
        let res = verifier
            .verify_page_ai_pow(&page, &pow_bytes)
            .unwrap_or_else(|e| {
                panic!(
                    "height {} REAL AI-PoW Plonky3 recursive STARK verify failed: {e}",
                    fb.height
                )
            });
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[REAL AI-PoW PLONKY3 OK] height={} moe={} rules={:?} shape=({:?}, H={}, sxb={}) verified in {:.2} ms",
            fb.height,
            res.is_moe,
            res.rules,
            res.shape_key.rules,
            res.shape_key.trace_height,
            res.shape_key.sx_bound,
            ms
        );
        verified_count += 1;
        last_valid = Some((fb.height, page, pow_bytes));
    }

    assert_eq!(verified_count, 5, "expected ALL 5 real mainnet AI-PoW blocks verified cryptographically!");

    // Adversarial security checks against a real verified AI-PoW block!
    let (h, page, pow_bytes) = last_valid.expect("at least one AI-PoW block");
    let real_commit = page.ai_pow_commit_32().expect("commit_32");

    // 1. Flipped block commitment MUST fail!
    let mut bad_commit = real_commit;
    bad_commit[0] ^= 0x01;
    let err = verifier
        .verify_ai_pow_jam(h, &pow_bytes, bad_commit, &page.target.0)
        .expect_err("wrong block commitment must fail Plonky3 verification");
    assert!(matches!(err, ConsensusError::InvalidAiPow { .. }));

    // 2. Impossibly tight target (1) MUST fail!
    let err = verifier
        .verify_ai_pow_jam(h, &pow_bytes, real_commit, &BigUint::from(1u8))
        .expect_err("target=1 must fail jackpot check");
    assert!(matches!(err, ConsensusError::InvalidAiPow { .. }));

    // 3. Pre-activation height (< 126_000) MUST fail!
    let err = verifier
        .verify_ai_pow_jam(100_000, &pow_bytes, real_commit, &page.target.0)
        .expect_err("pre-Logos height must reject %ai-pow");
    assert!(matches!(err, ConsensusError::InvalidAiPow { .. }));

    // 4. Bit-flipped certificate bytes MUST fail!
    let mut bad_bytes = pow_bytes.clone();
    let mid = bad_bytes.len() / 2;
    bad_bytes[mid] ^= 0xAA;
    let err = verifier
        .verify_ai_pow_jam(h, &bad_bytes, real_commit, &page.target.0)
        .expect_err("corrupted Plonky3 certificate must fail");
    assert!(matches!(err, ConsensusError::InvalidAiPow { .. }));

    // 5. Cold reload from disk cache MUST verify in milliseconds without re-deriving setup!
    let verifier_reloaded =
        AiPowVerifier::new(Some(cache_dir.path().to_path_buf())).expect("reload verifier");
    let t_reload = Instant::now();
    verifier_reloaded
        .verify_page_ai_pow(&page, &pow_bytes)
        .expect("disk-cached setup must verify");
    eprintln!(
        "[AI-PoW DISK CACHE RELOAD OK] cold load + full Plonky3 verify in {:.2} ms",
        t_reload.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn full_block_validator_end_to_end_on_consecutive_mainnet_blocks() {
    let blocks = load_golden_blocks();
    let b64 = base64::engine::general_purpose::STANDARD;
    let dir = tempdir().expect("store dir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open store");
    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: true,
        enforce_checkpoints: true,
        now_nockchain_secs: None,
        ai_pow_cache_dir: Some(dir.path().join("ai_pow_vk_cache")),
        ..Default::default()
    })
    .expect("init validator");

    // Ingest real consecutive mainnet sequence: 198699 (AI) -> 198700 (AI + 277-input multisig!) -> 198701 (ZK v5) -> 198702 (ZK v5)!
    for target_h in [198_699u64, 198_700, 198_701, 198_702] {
        let fb = blocks
            .iter()
            .find(|b| b.height == target_h)
            .expect("golden block");
        let hdr_bytes = b64.decode(&fb.jam_b64).expect("hdr");
        let pow_bytes = fb.pow_jam_b64.as_ref().map(|s| b64.decode(s).expect("pow"));
        let txs_bytes: Vec<Vec<u8>> = fb
            .txs
            .iter()
            .map(|t| b64.decode(&t.jam_b64).expect("tx"))
            .collect();

        let t0 = Instant::now();
        let validated = validator
            .validate_block(&store, hdr_bytes, pow_bytes, txs_bytes, true)
            .unwrap_or_else(|e| panic!("block {target_h} validation failed: {e}"));
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[E2E VALIDATED] height={} ({:?}) txs={} sigs={} size={} bits in {:.2} ms",
            target_h,
            validated.puzzle_kind,
            validated.bundle.raw_txs.len(),
            validated.total_sigs_verified,
            validated.block_size_bits,
            ms
        );
        store.commit_block(validated.bundle).expect("commit block");
    }

    assert_eq!(
        store.tip().expect("tip").map(|(h, _)| h),
        Some(198_702),
        "tip must be at 198702 after 4 consecutive real AI+ZK mainnet blocks"
    );
}
