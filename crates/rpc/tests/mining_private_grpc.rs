//! End-to-end integration tests for Feature #1:
//! - Mainnet-parity `CandidateBlockBuilder` (post-Aletheia `>= 65_500`, post-Logos `>= 126_000`)
//! - Drop-in private gRPC `nockchain.private.v1.NockAppService` (`WatchEffects`, `Peek`, `Poke`)
//! - Typed `nockr.v3.NockrStreamService` mining RPCs (`GetBlockTemplate`, `SubmitSolvedBlock`,
//!   `SubscribeBlockTemplates`) with full consensus validation, atomic store commit, broadcast hook,
//!   and automatic `height + 1` template streaming.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine;
use futures::StreamExt;
use nockr_consensus::asert::{active_asert_anchor, block_work_at, compute_asert_target, median_time_past};
use nockr_consensus::mining::{
    encode_enable_mining_poke, encode_set_mining_key_advanced_poke, encode_zk_pow_poke,
    CandidateBlockBuilder, CandidateTxInput, MiningConfig, AI_POW_MINE_CANDIDATE_VERSION,
};
use nockr_consensus::{validate_coinbase, BlockValidator, ValidationConfig};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_primitives::belt::Belt;
use nockr_primitives::block::{CoinbaseSplit, Page, PuzzleKind, TAS_PUZZLE};
use nockr_primitives::cheetah::sign_affine;
use nockr_primitives::constants::{
    block_emission_nicks, required_zk_proof_version, MAX_BLOCK_SIZE_BITS, POW_LEN,
    PROTOCOL_FUND_ADDRESS, URBIT_EPOCH_UNIX_OFFSET_SECS,
};
use nockr_primitives::jam::{blake3_jam, cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    hash_cheetah_pubkey, BigNum, LockMerkleProof, LockPrimitive, MerkleProof, Note, NoteData,
    NoteName, NoteV1, PkhSigEntry, RawTxV1, SeedV1, SpendCondition, SpendV1, Witness,
};
use nockr_rpc::proto::nockchain::common::v1 as pb_v1;
use nockr_rpc::proto::nockchain::private::v1 as pb_priv;
use nockr_rpc::proto::nockr::v3 as pb_v3;
use nockr_rpc::{
    spawn_rpc_servers, BlockBroadcastHook, MiningCoordinator, RpcConfig, RpcContext,
};
use nockr_storage::{NockrStore, StorageConfig, StorageMode, StoredUtxo};
use serde::Deserialize;
use tempfile::TempDir;

#[derive(Deserialize)]
struct FixtureTx {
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
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir.join("../../fixtures/mainnet/golden_blocks.json");
    let raw = std::fs::read_to_string(&fixture_path).expect("read golden_blocks.json");
    serde_json::from_str(&raw).expect("parse golden_blocks.json")
}

fn seed_store_with_heights(heights: &[u64]) -> (TempDir, Arc<NockrStore>) {
    seed_store_with_heights_and_utxos(heights, &[])
}

fn seed_store_with_heights_and_utxos(
    heights: &[u64],
    extra_utxos: &[StoredUtxo],
) -> (TempDir, Arc<NockrStore>) {
    let fixtures = load_golden_blocks();
    let dir = TempDir::new().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(
            StorageConfig::new(dir.path()).with_mode(StorageMode::Archive),
        )
        .expect("open NockrStore"),
    );
    let bootstrap_validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: true,
        now_nockchain_secs: None,
        ai_pow_cache_dir: None,
        ai_verify_concurrency: 1,
        ..Default::default()
    })
    .expect("bootstrap validator");

    let b64 = base64::engine::general_purpose::STANDARD;
    for (idx, &target_h) in heights.iter().enumerate() {
        let fb = fixtures
            .iter()
            .find(|b| b.height == target_h)
            .unwrap_or_else(|| panic!("fixture height {target_h} not found"));
        let hdr = b64.decode(&fb.jam_b64).expect("decode hdr b64");
        let pow = fb
            .pow_jam_b64
            .as_ref()
            .map(|s| b64.decode(s).expect("decode pow b64"));
        let txs: Vec<Vec<u8>> = fb
            .txs
            .iter()
            .map(|t| b64.decode(&t.jam_b64).expect("decode tx b64"))
            .collect();
        let validated = bootstrap_validator
            .validate_block(&store, hdr, pow, txs, true)
            .expect("validate fixture block");
        let mut bundle = validated.bundle;
        if idx + 1 == heights.len() && !extra_utxos.is_empty() {
            bundle.created_utxos.extend(extra_utxos.iter().cloned());
        }
        if bundle.asert_record.recent_timestamps.len() < 11 {
            bundle.asert_record.recent_timestamps = (0..11)
                .rev()
                .map(|i| bundle.header.timestamp.saturating_sub(i * 150))
                .collect();
        }
        let anchor_mtp = bundle.header.timestamp.saturating_sub(3_600);
        if bundle.asert_record.zk_anchor_mtp.is_none() {
            bundle.asert_record.zk_anchor_mtp = Some(anchor_mtp);
        }
        if bundle.asert_record.ai_anchor_mtp.is_none() {
            bundle.asert_record.ai_anchor_mtp = Some(anchor_mtp);
        }
        store.commit_block(bundle).expect("commit fixture block");
    }
    (dir, store)
}

fn build_live_v1_utxo_and_signed_tx(
    origin_height: u64,
    sk: &[u32; 8],
    last_seed: u64,
    dest_lock_root: Digest,
    assets: u64,
    fee: u64,
) -> (StoredUtxo, CandidateTxInput) {
    let (pubkey, _) = sign_affine(sk, &Digest::ZERO).expect("derive pubkey");
    let pkh = hash_cheetah_pubkey(&pubkey).expect("pkh");
    let sc = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh],
    }]);
    let sc_hash = sc.hash_digest().expect("sc hash");
    let name = NoteName {
        first: NoteName::v1_first_from_lock_root(sc_hash),
        last: test_pkh(last_seed),
    };
    let note_v1 = NoteV1 {
        origin_page: origin_height,
        name,
        note_data: NoteData::empty(),
        assets,
    };
    let utxo = StoredUtxo {
        name,
        note: Note::V1(note_v1.clone()),
        created_height: origin_height,
        created_tx_id: None,
        is_coinbase: false,
    };

    let gift = assets.checked_sub(fee).expect("assets >= fee");
    let seed = SeedV1 {
        output_source: None,
        lock_root: dest_lock_root,
        note_data: NoteData::empty(),
        gift,
        parent_hash: note_v1.hash_digest().expect("note hash"),
    };
    let stub_lmp = LockMerkleProof::Stub {
        spend_condition: sc,
        axis: 1,
        proof: MerkleProof {
            root: sc_hash,
            path: Vec::new(),
        },
    };
    let placeholder_witness = Witness {
        lmp: stub_lmp.clone(),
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
    let (signer_pk, sig) = sign_affine(sk, &sig_hash).expect("sign");
    let witness = Witness {
        lmp: stub_lmp,
        pkh: vec![PkhSigEntry {
            pkh,
            pubkey: signer_pk,
            sig,
        }],
        hax: Vec::new(),
        tim: 0,
        leaf_count: 1,
    };
    let mut raw = RawTxV1 {
        id: Digest::ZERO,
        spends: vec![(
            name,
            SpendV1::Witness {
                witness,
                seeds: vec![seed],
                fee,
            },
        )],
    };
    raw.id = raw.compute_id().expect("tx id");

    let mut arena = NounArena::new();
    let root = raw.encode_noun(&mut arena).expect("encode raw tx v1");
    let jammed = jam(&arena, root).expect("jam raw tx v1");
    let cand = CandidateTxInput {
        tx_id: raw.id,
        fee,
        size_bits: jammed.bit_len as u64,
        raw_jam: jammed.bytes,
    };
    (utxo, cand)
}

fn test_pkh(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed),
        Belt::from_reduced(seed + 11),
        Belt::from_reduced(seed + 22),
        Belt::from_reduced(seed + 33),
        Belt::from_reduced(seed + 44),
    ])
}

fn encode_peek_path(segments: &[PeekSeg<'_>]) -> Vec<u8> {
    let mut arena = NounArena::new();
    let ids: Vec<_> = segments
        .iter()
        .map(|seg| match seg {
            PeekSeg::Cord(s) => arena.cord(s),
            PeekSeg::U64(n) => arena.atom_u64(*n),
        })
        .collect();
    let list = arena.list(&ids);
    jam(&arena, list).expect("jam peek path").bytes
}

enum PeekSeg<'a> {
    Cord(&'a str),
    U64(u64),
}

fn build_synthetic_zk_pow_jam(version: u64, commitment: Digest, nonce: Digest) -> Vec<u8> {
    let mut arena = NounArena::new();
    let ver = arena.atom_u64(version);
    let p_tag = arena.atom_u64(TAS_PUZZLE);
    let c_n = arena.encode_digest(&commitment);
    let n_n = arena.encode_digest(&nonce);
    let len_n = arena.atom_u64(POW_LEN);
    let prod_n = arena.atom_u64(0);
    let puzzle_obj = arena.tuple(&[p_tag, c_n, n_n, len_n, prod_n]);
    let objects = arena.list(&[puzzle_obj]);
    let hashes = arena.atom_u64(0);
    let read_idx = arena.atom_u64(0);
    let root = arena.tuple(&[ver, objects, hashes, read_idx]);
    jam(&arena, root).expect("jam synthetic zk pow").bytes
}

fn build_synthetic_ai_pow_jam() -> Vec<u8> {
    // Use a real mainnet `%ai-pow` artifact from fixture height 198_700 so exact
    // `ai-pow-artifact-resource-ok` structural & size bounds pass (`tx-engine-1.hoon:90-119`).
    let fixtures = load_golden_blocks();
    let fb = fixtures
        .iter()
        .find(|b| b.height == 198_700)
        .expect("fixture 198700");
    let b64 = base64::engine::general_purpose::STANDARD;
    b64.decode(fb.pow_jam_b64.as_deref().expect("198700 ai pow_jam_b64"))
        .expect("decode 198700 ai pow")
}

fn miner_wire(source: &str, verb: &str) -> pb_v1::Wire {
    pb_v1::Wire {
        source: source.to_string(),
        version: 1,
        tags: vec![pb_v1::WireTag {
            value: Some(pb_v1::wire_tag::Value::Text(verb.to_string())),
        }],
    }
}

#[test]
fn candidate_block_builder_mainnet_parity() {
    let miner_a = test_pkh(1_001);
    let miner_b = test_pkh(2_002);
    let cfg = MiningConfig {
        enabled: true,
        mining_shares: vec![(miner_a, 3), (miner_b, 1)],
        enable_zk: true,
        enable_ai: true,
    };

    // Unbacked mainnet fixture tx (inputs not in anchor store) MUST be cleanly skipped by
    // stateful `CandidateBlockBuilder`, while live-UTXO-backed signed v1 txs are included!
    let fixtures = load_golden_blocks();
    let b64 = base64::engine::general_purpose::STANDARD;
    let tx_pool = Mempool::new(MempoolConfig {
        require_live_utxos: false,
        ..Default::default()
    });
    let stale_fb = fixtures
        .iter()
        .find(|b| b.height == 198_707)
        .expect("fixture tx block 198707");
    let stale_raw = b64
        .decode(&stale_fb.txs[0].jam_b64)
        .expect("decode fixture tx");
    let stale_entry = tx_pool
        .admit_raw_tx(stale_raw, 198_707, None)
        .expect("admit real fixture v1 tx");
    let stale_unbacked_tx = CandidateTxInput {
        tx_id: stale_entry.tx_id,
        fee: stale_entry.fee,
        size_bits: stale_entry.size_bits,
        raw_jam: stale_entry.raw_jam_bytes,
    };

    let sk_1 = [11u32, 22, 33, 44, 55, 66, 77, 88];
    let sk_2 = [21u32, 32, 43, 54, 65, 76, 87, 98];

    // 1. Post-Aletheia (`65_500` -> `65_501`) and canonical-poly (`112_500` -> `112_501`):
    //    ZK template builds with exact ASERT target, exact 80/20 protocol-fund split, and AI is rejected pre-Logos.
    for &anchor_h in &[65_500u64, 112_500u64] {
        let (utxo_1, cand_1) = build_live_v1_utxo_and_signed_tx(
            anchor_h,
            &sk_1,
            anchor_h + 10_001,
            test_pkh(91_001),
            10_000_000,
            2_000_000,
        );
        let (utxo_2, cand_2) = build_live_v1_utxo_and_signed_tx(
            anchor_h,
            &sk_2,
            anchor_h + 10_002,
            test_pkh(91_002),
            12_000_000,
            3_000_000,
        );
        let expected_fees = cand_1.fee + cand_2.fee;
        let expected_txs_bits = cand_1.size_bits + cand_2.size_bits;
        let sample_txs = vec![stale_unbacked_tx.clone(), cand_1, cand_2];

        let (_dir, store) = seed_store_with_heights_and_utxos(&[anchor_h], &[utxo_1, utxo_2]);
        let (_, tip_hash) = store.tip().expect("tip").expect("some tip");
        let parent_hdr = store
            .get_header_by_hash(&tip_hash)
            .expect("get hdr")
            .expect("parent hdr");
        let parent_asert = store
            .get_asert_state(&tip_hash)
            .expect("asert")
            .unwrap_or_default();
        let mtp = median_time_past(&parent_asert.recent_timestamps);
        let now_secs = parent_hdr.timestamp + 60;

        let started = Instant::now();
        let zk_tpl = CandidateBlockBuilder::build_template(
            &store,
            &cfg,
            PuzzleKind::Zk,
            now_secs,
            &sample_txs,
        )
        .expect("build post-Aletheia ZK template");
        let elapsed = started.elapsed();

        assert_eq!(zk_tpl.page.height, anchor_h + 1);
        assert_eq!(zk_tpl.page.parent, parent_hdr.digest);
        assert_eq!(zk_tpl.total_fees, expected_fees);
        assert_eq!(zk_tpl.txs.len(), 2);
        assert_eq!(
            zk_tpl.block_commitment,
            zk_tpl.page.block_commitment().expect("exact commitment")
        );
        assert_eq!(
            zk_tpl.ai_pow_commit_32,
            zk_tpl.page.ai_pow_commit_32().expect("exact ai commit")
        );
        assert_eq!(
            zk_tpl.page.digest,
            zk_tpl.page.compute_digest().expect("exact digest")
        );
        assert_eq!(
            zk_tpl.block_size_bits,
            zk_tpl.page.compute_size_without_txs().expect("hdr bits") + expected_txs_bits
        );
        assert!(zk_tpl.block_size_bits <= MAX_BLOCK_SIZE_BITS);
        println!(
            "[bench] ZK template build at h={} elapsed={:?}",
            anchor_h + 1,
            elapsed
        );
        assert!(
            elapsed < Duration::from_millis(5),
            "ZK template build at h={} took {:?} (>= 5ms)",
            anchor_h + 1,
            elapsed
        );

        // Exact 014-aletheia 80/20 coinbase validation!
        validate_coinbase(&zk_tpl.page, zk_tpl.total_fees).expect("validate_coinbase ZK");
        let emission = block_emission_nicks(anchor_h + 1);
        if let CoinbaseSplit::V1(entries) = &zk_tpl.page.coinbase {
            let fund = entries
                .iter()
                .find(|(k, _)| *k == *PROTOCOL_FUND_ADDRESS)
                .map(|(_, c)| *c);
            assert_eq!(fund, Some(emission / 5));
        } else {
            panic!("expected V1 coinbase");
        }

        // Exact ASERT target parity!
        let anc = active_asert_anchor(PuzzleKind::Zk, anchor_h + 1).expect("zk anchor");
        let anc_ts = anc
            .fixed_min_timestamp
            .or(parent_asert.zk_anchor_mtp)
            .unwrap_or(mtp);
        let expected_target = compute_asert_target(
            &anc.anchor_target,
            anc_ts,
            anc.activation_height - 1,
            mtp,
            anchor_h + 1,
            anc.ideal_block_time,
            anc.half_life,
            &anc.max_target,
        );
        assert_eq!(zk_tpl.page.target.0, expected_target);

        // Exact accumulated work parity!
        let expected_work = &parent_hdr.accumulated_work.0
            + &block_work_at(anchor_h + 1, PuzzleKind::Zk, &zk_tpl.page.target.0);
        assert_eq!(zk_tpl.page.accumulated_work.0, expected_work);

        // Pre-Logos AI-PoW must be rejected cleanly.
        assert!(CandidateBlockBuilder::build_template(
            &store,
            &cfg,
            PuzzleKind::Ai,
            now_secs,
            &sample_txs,
        )
        .is_err());
    }

    // 2. Post-Logos (`126_000` -> `126_001` and `198_700` -> `198_701`):
    //    Build BOTH ZK and AI templates and verify exact ASERT target, cross-puzzle work,
    //    80/20 coinbase + fees, block size, and < 5ms latency!
    for &anchor_h in &[126_000u64, 198_700u64] {
        let (utxo_1, cand_1) = build_live_v1_utxo_and_signed_tx(
            anchor_h,
            &sk_1,
            anchor_h + 20_001,
            test_pkh(92_001),
            10_000_000,
            2_000_000,
        );
        let (utxo_2, cand_2) = build_live_v1_utxo_and_signed_tx(
            anchor_h,
            &sk_2,
            anchor_h + 20_002,
            test_pkh(92_002),
            12_000_000,
            3_000_000,
        );
        let expected_fees = cand_1.fee + cand_2.fee;
        let sample_txs = vec![stale_unbacked_tx.clone(), cand_1, cand_2];

        let (_dir, store) = seed_store_with_heights_and_utxos(&[anchor_h], &[utxo_1, utxo_2]);
        let (_, tip_hash) = store.tip().expect("tip").expect("some tip");
        let parent_hdr = store
            .get_header_by_hash(&tip_hash)
            .expect("get hdr")
            .expect("parent hdr");
        let parent_asert = store
            .get_asert_state(&tip_hash)
            .expect("asert")
            .unwrap_or_default();
        let mtp = median_time_past(&parent_asert.recent_timestamps);
        let now_secs = parent_hdr.timestamp + 60;

        for puzzle in [PuzzleKind::Zk, PuzzleKind::Ai] {
            let started = Instant::now();
            let tpl = CandidateBlockBuilder::build_template(
                &store,
                &cfg,
                puzzle,
                now_secs,
                &sample_txs,
            )
            .expect("build post-Logos template");
            let elapsed = started.elapsed();

            assert_eq!(tpl.puzzle_kind, puzzle);
            assert_eq!(tpl.page.height, anchor_h + 1);
            assert_eq!(tpl.page.parent, parent_hdr.digest);
            assert_eq!(tpl.total_fees, expected_fees);
            assert_eq!(tpl.template_id, tpl.block_commitment);
            assert_eq!(
                tpl.block_commitment,
                tpl.page.block_commitment().expect("exact commitment")
            );
            assert_eq!(
                tpl.ai_pow_commit_32,
                tpl.page.ai_pow_commit_32().expect("exact ai commit")
            );
            assert_eq!(
                tpl.page.digest,
                tpl.page.compute_digest().expect("exact digest")
            );
            assert_eq!(tpl.pow_len, POW_LEN);
            assert!(tpl.block_size_bits <= MAX_BLOCK_SIZE_BITS);
            println!(
                "[bench] {puzzle:?} template build at h={} elapsed={:?}",
                anchor_h + 1,
                elapsed
            );
            assert!(
                elapsed < Duration::from_millis(5),
                "{puzzle:?} template build at h={} took {:?} (>= 5ms)",
                anchor_h + 1,
                elapsed
            );

            validate_coinbase(&tpl.page, tpl.total_fees).expect("validate_coinbase");

            let anc = active_asert_anchor(puzzle, anchor_h + 1).expect("anchor");
            let anc_ts = anc
                .fixed_min_timestamp
                .or(match puzzle {
                    PuzzleKind::Zk => parent_asert.zk_anchor_mtp,
                    PuzzleKind::Ai => parent_asert.ai_anchor_mtp,
                })
                .unwrap_or(mtp);
            let (vh, latest_ts) = match puzzle {
                PuzzleKind::Zk => (
                    parent_asert.zk_count + 1,
                    parent_asert.last_zk_mtp.unwrap_or(anc_ts),
                ),
                PuzzleKind::Ai => (
                    parent_asert.ai_count + 1,
                    parent_asert.last_ai_mtp.unwrap_or(anc_ts),
                ),
            };
            let expected_target = compute_asert_target(
                &anc.anchor_target,
                anc_ts,
                0,
                latest_ts,
                vh,
                anc.ideal_block_time,
                anc.half_life,
                &anc.max_target,
            );
            assert_eq!(tpl.page.target.0, expected_target);

            let expected_work = &parent_hdr.accumulated_work.0
                + &block_work_at(anchor_h + 1, puzzle, &tpl.page.target.0);
            assert_eq!(tpl.page.accumulated_work.0, expected_work);
        }
    }
}

#[tokio::test]
async fn private_grpc_watch_effects_peek_and_poke() {
    let (_dir, store) = seed_store_with_heights(&[198_700]);
    let (_, tip_hash_before) = store.tip().expect("tip").expect("some tip");
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));
    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: true,
            enforce_checkpoints: false,
            now_nockchain_secs: None,
            ai_pow_cache_dir: None,
            ai_verify_concurrency: 1,
            ..Default::default()
        })
        .expect("validator"),
    );

    let initial_pkh = test_pkh(4_001);
    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: true,
            mining_shares: vec![(initial_pkh, 100)],
            enable_zk: true,
            enable_ai: true,
        },
        None,
    );

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            private_grpc_bind_addr: Some(SocketAddr::from(([127, 0, 0, 1], 0))),
            mining: Some(Arc::clone(&mining)),
            ..Default::default()
        },
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    let priv_addr = handle.private_grpc_addr.expect("private_grpc_addr bound");
    let priv_url = format!("http://{priv_addr}");

    let mut client =
        pb_priv::nock_app_service_client::NockAppServiceClient::connect(priv_url.clone())
            .await
            .expect("connect NockAppServiceClient");

    // 1. WatchEffects with head_filter = [b"mine-ai"] receives exact %mine-ai effect noun!
    let mut ai_stream = client
        .watch_effects(pb_priv::WatchEffectsRequest {
            pid: 1,
            head_filter: vec![b"mine-ai".to_vec()],
        })
        .await
        .expect("watch_effects mine-ai")
        .into_inner();

    let ai_eff = tokio::time::timeout(Duration::from_secs(3), ai_stream.next())
        .await
        .expect("ai effect timeout")
        .expect("ai stream item")
        .expect("ai effect ok");
    let active_ai = mining
        .active_template(PuzzleKind::Ai)
        .expect("active AI template");
    {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &ai_eff.effect, CueBudget::DEFAULT_WIRE, true)
            .expect("cue ai effect");
        let [head_id, ver_id, commit_id, target_id, pow_len_id, height_id] =
            arena.as_tuple::<6>(root).expect("6-tuple mine-ai effect");
        assert_eq!(arena.as_atom_bytes_le(head_id).expect("head"), b"mine-ai");
        assert_eq!(arena.as_u64(ver_id).expect("ver"), AI_POW_MINE_CANDIDATE_VERSION);
        assert_eq!(arena.as_digest(commit_id).expect("commit"), active_ai.block_commitment);
        assert_eq!(blake3_jam(&arena, commit_id).expect("b3"), active_ai.ai_pow_commit_32);
        assert_eq!(BigNum::decode_noun(&arena, target_id).expect("target"), active_ai.page.target);
        assert_eq!(arena.as_u64(pow_len_id).expect("pow_len"), POW_LEN);
        assert_eq!(arena.as_u64(height_id).expect("height"), 198_701);
    }

    // 2. WatchEffects with head_filter = [b"mine-zk"] receives exact %mine-zk effect noun!
    let mut zk_client =
        pb_priv::nock_app_service_client::NockAppServiceClient::connect(priv_url.clone())
            .await
            .expect("connect zk client");
    let mut zk_stream = zk_client
        .watch_effects(pb_priv::WatchEffectsRequest {
            pid: 1,
            head_filter: vec![b"mine-zk".to_vec()],
        })
        .await
        .expect("watch_effects mine-zk")
        .into_inner();

    let zk_eff = tokio::time::timeout(Duration::from_secs(3), zk_stream.next())
        .await
        .expect("zk effect timeout")
        .expect("zk stream item")
        .expect("zk effect ok");
    let active_zk = mining
        .active_template(PuzzleKind::Zk)
        .expect("active ZK template");
    {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &zk_eff.effect, CueBudget::DEFAULT_WIRE, true)
            .expect("cue zk effect");
        let [head_id, ver_id, commit_id, target_id, pow_len_id] =
            arena.as_tuple::<5>(root).expect("5-tuple mine-zk effect");
        assert_eq!(arena.as_atom_bytes_le(head_id).expect("head"), b"mine-zk");
        assert_eq!(
            arena.as_u64(ver_id).expect("ver"),
            required_zk_proof_version(198_701)
        );
        assert_eq!(arena.as_digest(commit_id).expect("commit"), active_zk.block_commitment);
        assert_eq!(BigNum::decode_noun(&arena, target_id).expect("target"), active_zk.page.target);
        assert_eq!(arena.as_u64(pow_len_id).expect("pow_len"), POW_LEN);
    }

    // 3. Peek [%heaviest-block ~], [%heavy ~], [%block 198_700 ~], [%mining-pubkeys ~].
    let peek_resp = client
        .peek(pb_priv::PeekRequest {
            pid: 1,
            path: encode_peek_path(&[PeekSeg::Cord("heaviest-block")]),
        })
        .await
        .expect("peek heaviest-block")
        .into_inner();
    let peek_data = match peek_resp.result {
        Some(pb_priv::peek_response::Result::Data(d)) => d,
        other => panic!("expected Peek Data, got {other:?}"),
    };
    {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &peek_data, CueBudget::DEFAULT_WIRE, true)
            .expect("cue peek heaviest-block");
        let outer = arena.as_unit(root).expect("outer unit").expect("outer some");
        let page_id = arena.as_unit(outer).expect("inner unit").expect("inner some");
        let page = Page::decode_noun(&arena, page_id).expect("decode peeked Page");
        assert_eq!(page.height, 198_700);
        assert_eq!(page.digest, tip_hash_before);
    }

    let heavy_resp = client
        .peek(pb_priv::PeekRequest {
            pid: 1,
            path: encode_peek_path(&[PeekSeg::Cord("heavy")]),
        })
        .await
        .expect("peek heavy")
        .into_inner();
    if let Some(pb_priv::peek_response::Result::Data(d)) = heavy_resp.result {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &d, CueBudget::CONTROL_FRAME, true).expect("cue");
        let u1 = arena.as_unit(root).expect("u1").expect("some");
        let u2 = arena.as_unit(u1).expect("u2").expect("some");
        let bid_id = arena.as_unit(u2).expect("u3").expect("some");
        assert_eq!(arena.as_digest(bid_id).expect("digest"), tip_hash_before);
    } else {
        panic!("expected Data for %heavy peek");
    }

    let blk_resp = client
        .peek(pb_priv::PeekRequest {
            pid: 1,
            path: encode_peek_path(&[PeekSeg::Cord("block"), PeekSeg::U64(198_700)]),
        })
        .await
        .expect("peek block by height")
        .into_inner();
    assert!(matches!(
        blk_resp.result,
        Some(pb_priv::peek_response::Result::Data(_))
    ));

    let pk_resp = client
        .peek(pb_priv::PeekRequest {
            pid: 1,
            path: encode_peek_path(&[PeekSeg::Cord("mining-pubkeys")]),
        })
        .await
        .expect("peek mining-pubkeys")
        .into_inner();
    assert!(matches!(
        pk_resp.result,
        Some(pb_priv::peek_response::Result::Data(_))
    ));

    // 4. Poke %set-mining-key-advanced updates shares and emits fresh effect with new commitment!
    let new_pkh = test_pkh(5_555);
    let set_key_payload =
        encode_set_mining_key_advanced_poke(&[(new_pkh, 100)]).expect("encode set key");
    let poke_resp = client
        .poke(pb_priv::PokeRequest {
            pid: 1,
            wire: Some(miner_wire("ai-pow-miner", "setpubkey")),
            payload: set_key_payload,
        })
        .await
        .expect("poke set-mining-key-advanced")
        .into_inner();
    assert_eq!(
        poke_resp.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );

    let updated_ai_eff = tokio::time::timeout(Duration::from_secs(3), ai_stream.next())
        .await
        .expect("updated ai effect timeout")
        .expect("updated ai stream item")
        .expect("updated ai effect ok");
    {
        let mut arena = NounArena::new();
        let root = cue_with_budget(
            &mut arena,
            &updated_ai_eff.effect,
            CueBudget::DEFAULT_WIRE,
            true,
        )
        .expect("cue updated ai effect");
        let [_head, _ver, commit_id, _tgt, _pl, _h] = arena.as_tuple::<6>(root).expect("6-tuple");
        let updated_commit = arena.as_digest(commit_id).expect("commit");
        assert_ne!(
            updated_commit, active_ai.block_commitment,
            "changing payout PKH must change block commitment and emit fresh effect"
        );
    }

    // 5. Poke %enable-mining(false) then %enable-mining(true) emits a fresh candidate!
    let dis_resp = client
        .poke(pb_priv::PokeRequest {
            pid: 1,
            wire: Some(miner_wire("zk-pow-miner", "enable")),
            payload: encode_enable_mining_poke(false).expect("encode disable"),
        })
        .await
        .expect("poke disable")
        .into_inner();
    assert_eq!(
        dis_resp.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );
    assert!(!mining.config().enabled);

    let en_resp = client
        .poke(pb_priv::PokeRequest {
            pid: 1,
            wire: Some(miner_wire("zk-pow-miner", "enable")),
            payload: encode_enable_mining_poke(true).expect("encode enable"),
        })
        .await
        .expect("poke enable")
        .into_inner();
    assert_eq!(
        en_resp.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );
    assert!(mining.config().enabled);

    // Drain fresh ZK effect emitted upon re-enable.
    let reenabled_zk = tokio::time::timeout(Duration::from_secs(3), zk_stream.next())
        .await
        .expect("reenabled zk effect timeout")
        .expect("item")
        .expect("ok");
    assert!(!reenabled_zk.effect.is_empty());

    // 6. Poke with an invalid ZK PoW returns structured ErrorStatus (no panic, tip untouched!).
    let cur_zk = mining.active_template(PuzzleKind::Zk).expect("active zk");
    let fake_pow = build_synthetic_zk_pow_jam(
        required_zk_proof_version(cur_zk.page.height),
        cur_zk.block_commitment,
        test_pkh(777),
    );
    let bad_pow_poke = encode_zk_pow_poke(
        &fake_pow,
        &BigNum::from_u64(1),
        cur_zk.block_commitment,
        test_pkh(777),
    )
    .expect("encode bad zk pow poke");
    let bad_resp = client
        .poke(pb_priv::PokeRequest {
            pid: 1,
            wire: Some(miner_wire("zk-pow-miner", "mined")),
            payload: bad_pow_poke,
        })
        .await
        .expect("poke bad pow transport ok")
        .into_inner();
    match bad_resp.result {
        Some(pb_priv::poke_response::Result::Error(err)) => {
            assert_eq!(err.code, pb_v1::ErrorCode::PokeFailed as i32);
            assert!(!err.message.is_empty());
        }
        other => panic!("expected ErrorStatus for invalid PoW, got {other:?}"),
    }
    assert_eq!(
        store.tip().expect("tip after invalid pow"),
        Some((198_700, tip_hash_before))
    );

    handle.shutdown();
}

#[tokio::test]
async fn v3_mining_rpcs_and_template_submit_flow() {
    let (_dir, store) = seed_store_with_heights(&[198_700]);
    let (_, tip_198700_hash) = store.tip().expect("tip").expect("some tip");
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

    // Synthetic PoW submission test: verify_pow = false while keeping ALL other consensus
    // validation (parent linkage, MTP, ASERT target, accumulated_work, 014-aletheia coinbase,
    // block size, digest recomputation, UTXO commit) 100% enforced!
    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: false,
            now_nockchain_secs: Some(URBIT_EPOCH_UNIX_OFFSET_SECS + 2_500_000_000),
            ai_pow_cache_dir: None,
            ai_verify_concurrency: 1,
            ..Default::default()
        })
        .expect("validator"),
    );

    let broadcasted: Arc<Mutex<Vec<(Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let hook_ref = Arc::clone(&broadcasted);
    let broadcast_hook: BlockBroadcastHook = Arc::new(move |hdr, pow, txs| {
        hook_ref
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((hdr, pow, txs));
    });

    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: true,
            mining_shares: vec![(test_pkh(8_888), 100)],
            enable_zk: true,
            enable_ai: true,
        },
        Some(broadcast_hook),
    );

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            private_grpc_bind_addr: Some(SocketAddr::from(([127, 0, 0, 1], 0))),
            mining: Some(Arc::clone(&mining)),
            ..Default::default()
        },
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    let priv_addr = handle.private_grpc_addr.expect("private_grpc_addr bound");
    let grpc_url = format!("http://{priv_addr}");
    let mut v3_client =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(grpc_url.clone())
            .await
            .expect("connect v3 client on private gRPC listener");

    // 1. GetBlockTemplate for both ZK and AI!
    let zk_tpl = v3_client
        .get_block_template(pb_v3::GetBlockTemplateRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
        })
        .await
        .expect("get ZK template")
        .into_inner();
    assert_eq!(zk_tpl.height, 198_701);
    assert_eq!(zk_tpl.parent_hash_b58, tip_198700_hash.to_base58());
    assert_eq!(zk_tpl.ai_pow_commit_hex.len(), 64);
    assert!(!zk_tpl.target_hex.is_empty());
    assert!(!zk_tpl.effect_jam.is_empty());
    assert!(!zk_tpl.header_without_pow_jam.is_empty());

    let ai_tpl = v3_client
        .get_block_template(pb_v3::GetBlockTemplateRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Ai as i32,
        })
        .await
        .expect("get AI template")
        .into_inner();
    assert_eq!(ai_tpl.height, 198_701);
    assert_eq!(ai_tpl.parent_hash_b58, tip_198700_hash.to_base58());

    // 2. Open SubscribeBlockTemplates stream (filtering to ZK) and receive initial height 198_701 template.
    let mut sub_client =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(grpc_url)
            .await
            .expect("connect sub client");
    let mut tpl_stream = sub_client
        .subscribe_block_templates(pb_v3::SubscribeBlockTemplatesRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
        })
        .await
        .expect("subscribe_block_templates")
        .into_inner();

    let first_streamed = tokio::time::timeout(Duration::from_secs(3), tpl_stream.next())
        .await
        .expect("initial template timeout")
        .expect("initial template item")
        .expect("initial template ok");
    assert_eq!(first_streamed.height, 198_701);
    assert_eq!(
        first_streamed.block_commitment_b58,
        zk_tpl.block_commitment_b58
    );

    // 3. SubmitSolvedBlock with a synthetic ZK PoW noun -> validates, commits atomically,
    //    bumps tip to 198_701, fires P2P broadcast hook, and streams fresh 198_702 template!
    let zk_commit = Digest::from_base58(&zk_tpl.block_commitment_b58).expect("zk commit digest");
    let dummy_zk_pow = build_synthetic_zk_pow_jam(
        required_zk_proof_version(198_701),
        zk_commit,
        test_pkh(12_345),
    );
    let submit_zk = v3_client
        .submit_solved_block(pb_v3::SubmitSolvedBlockRequest {
            block_commitment_b58: zk_tpl.block_commitment_b58.clone(),
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            pow_jam: dummy_zk_pow,
        })
        .await
        .expect("submit_solved_block ZK")
        .into_inner();
    assert!(
        submit_zk.accepted,
        "ZK solved block rejected: {}",
        submit_zk.error
    );
    assert_eq!(submit_zk.height, 198_701);
    assert!(!submit_zk.block_hash_b58.is_empty());

    let (new_tip_h, new_tip_hash) = store.tip().expect("tip").expect("some tip");
    assert_eq!(new_tip_h, 198_701);
    assert_eq!(new_tip_hash.to_base58(), submit_zk.block_hash_b58);
    assert_eq!(
        broadcasted.lock().unwrap_or_else(|e| e.into_inner()).len(),
        1,
        "P2P broadcast hook must fire on committed mined block"
    );

    // Subscriber immediately receives brand-new height + 1 (198_702) template!
    let next_streamed = tokio::time::timeout(Duration::from_secs(3), tpl_stream.next())
        .await
        .expect("next template timeout")
        .expect("next template item")
        .expect("next template ok");
    assert_eq!(next_streamed.height, 198_702);
    assert_eq!(next_streamed.parent_hash_b58, submit_zk.block_hash_b58);

    // 4. SubmitSolvedBlock with a synthetic AI PoW noun for height 198_702 -> bumps tip to 198_702
    //    and streams height 198_703!
    let ai_198702 = v3_client
        .get_block_template(pb_v3::GetBlockTemplateRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Ai as i32,
        })
        .await
        .expect("get AI 198702 template")
        .into_inner();
    assert_eq!(ai_198702.height, 198_702);
    assert_eq!(ai_198702.parent_hash_b58, submit_zk.block_hash_b58);

    let submit_ai = v3_client
        .submit_solved_block(pb_v3::SubmitSolvedBlockRequest {
            block_commitment_b58: ai_198702.block_commitment_b58.clone(),
            puzzle_kind: pb_v3::MiningPuzzleKind::Ai as i32,
            pow_jam: build_synthetic_ai_pow_jam(),
        })
        .await
        .expect("submit_solved_block AI")
        .into_inner();
    assert!(
        submit_ai.accepted,
        "AI solved block rejected: {}",
        submit_ai.error
    );
    assert_eq!(submit_ai.height, 198_702);
    assert_eq!(
        store.tip().expect("tip").map(|(h, d)| (h, d.to_base58())),
        Some((198_702, submit_ai.block_hash_b58.clone()))
    );
    assert_eq!(
        broadcasted.lock().unwrap_or_else(|e| e.into_inner()).len(),
        2
    );

    let third_streamed = tokio::time::timeout(Duration::from_secs(3), tpl_stream.next())
        .await
        .expect("198703 template timeout")
        .expect("198703 template item")
        .expect("198703 template ok");
    assert_eq!(third_streamed.height, 198_703);
    assert_eq!(third_streamed.parent_hash_b58, submit_ai.block_hash_b58);

    handle.shutdown();
}

/// Regression test for `CORE-H2`: when a lighter sibling block (AI-PoW) wins the race at height H,
/// submitting a still-cached strictly heavier locally-mined sibling block (ZK-PoW on the same
/// parent `H - 1`) MUST trigger an atomic reorg + P2P broadcast instead of `InvalidParent`, while
/// submitting a lighter sibling against a heavier canonical tip MUST still be rejected.
#[tokio::test]
async fn submit_solved_pow_heavier_sibling_triggers_atomic_reorg() {
    let (_dir, store) = seed_store_with_heights(&[198_700]);
    let (_, tip_198700_hash) = store.tip().expect("tip").expect("some tip");
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: false,
            now_nockchain_secs: Some(URBIT_EPOCH_UNIX_OFFSET_SECS + 2_500_000_000),
            ai_pow_cache_dir: None,
            ai_verify_concurrency: 1,
            ..Default::default()
        })
        .expect("validator"),
    );

    let broadcasted: Arc<Mutex<Vec<(Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let hook_ref = Arc::clone(&broadcasted);
    let broadcast_hook: BlockBroadcastHook = Arc::new(move |hdr, pow, txs| {
        hook_ref
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((hdr, pow, txs));
    });

    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: true,
            mining_shares: vec![(test_pkh(9_999), 100)],
            enable_zk: true,
            enable_ai: true,
        },
        Some(broadcast_hook),
    );

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            private_grpc_bind_addr: Some(SocketAddr::from(([127, 0, 0, 1], 0))),
            mining: Some(Arc::clone(&mining)),
            ..Default::default()
        },
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    let priv_addr = handle.private_grpc_addr.expect("private_grpc_addr bound");
    let grpc_url = format!("http://{priv_addr}");
    let mut v3_client =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(grpc_url)
            .await
            .expect("connect v3 client");

    // Fetch BOTH AI and ZK templates on parent 198_700 and determine which puzzle yields
    // strictly greater accumulated work at this height/difficulty.
    let ai_tpl = v3_client
        .get_block_template(pb_v3::GetBlockTemplateRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Ai as i32,
        })
        .await
        .expect("get AI template")
        .into_inner();
    let zk_tpl = v3_client
        .get_block_template(pb_v3::GetBlockTemplateRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
        })
        .await
        .expect("get ZK template")
        .into_inner();
    assert_eq!(ai_tpl.height, 198_701);
    assert_eq!(zk_tpl.height, 198_701);
    assert_eq!(ai_tpl.parent_hash_b58, tip_198700_hash.to_base58());
    assert_eq!(zk_tpl.parent_hash_b58, tip_198700_hash.to_base58());

    let ai_work = mining
        .active_template(PuzzleKind::Ai)
        .expect("active AI tpl")
        .page
        .accumulated_work
        .0
        .clone();
    let zk_work = mining
        .active_template(PuzzleKind::Zk)
        .expect("active ZK tpl")
        .page
        .accumulated_work
        .0
        .clone();
    assert_ne!(
        ai_work, zk_work,
        "dual-puzzle AI and ZK templates at 198_701 must have distinct accumulated work"
    );

    let zk_commit = Digest::from_base58(&zk_tpl.block_commitment_b58).expect("zk commit");
    let zk_req = pb_v3::SubmitSolvedBlockRequest {
        block_commitment_b58: zk_tpl.block_commitment_b58.clone(),
        puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
        pow_jam: build_synthetic_zk_pow_jam(
            required_zk_proof_version(198_701),
            zk_commit,
            test_pkh(77_777),
        ),
    };
    let ai_req = pb_v3::SubmitSolvedBlockRequest {
        block_commitment_b58: ai_tpl.block_commitment_b58.clone(),
        puzzle_kind: pb_v3::MiningPuzzleKind::Ai as i32,
        pow_jam: build_synthetic_ai_pow_jam(),
    };
    let (lighter_req, heavier_req) = if ai_work < zk_work {
        (ai_req, zk_req)
    } else {
        (zk_req, ai_req)
    };

    // 1. Commit the lighter sibling first at 198_701 (simulating a lighter peer/miner block winning first).
    let submit_lighter = v3_client
        .submit_solved_block(lighter_req.clone())
        .await
        .expect("submit lighter sibling")
        .into_inner();
    assert!(
        submit_lighter.accepted,
        "lighter submit failed: {}",
        submit_lighter.error
    );
    let lighter_hdr = store
        .get_header_by_height(198_701)
        .expect("get lighter hdr")
        .expect("lighter hdr present");
    assert_eq!(lighter_hdr.digest.to_base58(), submit_lighter.block_hash_b58);

    // 2. Submit the still-cached strictly heavier sibling built on parent 198_700 -> MUST atomically reorg!
    let submit_heavier = v3_client
        .submit_solved_block(heavier_req)
        .await
        .expect("submit heavier sibling")
        .into_inner();
    assert!(
        submit_heavier.accepted,
        "CORE-H2: heavier sibling MUST reorg lighter tip instead of rejecting: {}",
        submit_heavier.error
    );
    assert_eq!(submit_heavier.height, 198_701);
    assert_ne!(
        submit_heavier.block_hash_b58,
        submit_lighter.block_hash_b58
    );

    let (tip_h, tip_d) = store.tip().expect("tip").expect("some tip");
    assert_eq!(tip_h, 198_701);
    assert_eq!(tip_d.to_base58(), submit_heavier.block_hash_b58);
    let heavier_hdr = store
        .get_header_by_height(198_701)
        .expect("get heavier hdr")
        .expect("heavier hdr present");
    assert!(
        heavier_hdr.accumulated_work.0 > lighter_hdr.accumulated_work.0,
        "heavier canonical tip must have strictly greater accumulated work than orphaned sibling"
    );
    assert_eq!(
        broadcasted.lock().unwrap_or_else(|e| e.into_inner()).len(),
        2,
        "P2P broadcast hook must fire for the winning heavier sibling reorg"
    );

    // 3. Re-submitting the lighter sibling against the heavier tip MUST be rejected!
    let submit_lighter_again = v3_client
        .submit_solved_block(lighter_req)
        .await
        .expect("submit lighter sibling again")
        .into_inner();
    assert!(
        !submit_lighter_again.accepted,
        "lighter sibling MUST be rejected against heavier canonical tip"
    );
    assert_eq!(
        store.tip().expect("tip").map(|(h, d)| (h, d.to_base58())),
        Some((198_701, submit_heavier.block_hash_b58))
    );

    handle.shutdown();
}
