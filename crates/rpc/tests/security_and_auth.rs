//! Security, authentication, and anti-DoS integration tests for `nockr-rpc` and `nockr-p2p`:
//! 1. Public gRPC port (`grpc_addr`) ALWAYS rejects `GetBlockTemplate`, `SubmitSolvedBlock`,
//!    and `SubscribeBlockTemplates` with `Code::PermissionDenied` even when mining is enabled.
//! 2. Private gRPC port (`private_grpc_addr`) enforces bearer tokens with constant-time checks:
//!    - missing / wrong / non-Bearer token -> `Code::Unauthenticated`
//!    - restricted miner token -> allowed on `WatchEffects` (`pid=1`, `mine-zk`/`mine-ai`),
//!      `%pow` pokes, `GetBlockTemplate`, `SubmitSolvedBlock`, `SubscribeBlockTemplates`, but
//!      REJECTED with `Code::PermissionDenied` on `Peek` and admin pokes (`%enable-mining`,
//!      `%set-mining-key*`)
//!    - operator/admin token -> allowed on ALL private endpoints including admin pokes!
//! 3. `BatchGetBalances` strictly caps returned addresses (`<= 64`) and `MAX_STREAM_SUBSCRIBERS`
//!    (`128`) strictly caps concurrent streaming subscriptions with immediate release on drop.
//! 4. `PeerScorer` strictly caps `tracked_peers_len() <= max_tracked_peers` even under a
//!    >10,000 banned ephemeral `PeerId` flood.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine;
use futures::StreamExt;
use nockr_consensus::mining::{
    assemble_solved_block, encode_enable_mining_poke, encode_set_mining_key_advanced_poke,
    encode_zk_pow_poke, CandidateBlockBuilder, MiningConfig,
};
use nockr_consensus::{BlockValidator, ValidationConfig};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_p2p::scoring::{PeerId, PeerScorer, PeerScorerConfig, ScoreAction};
use nockr_primitives::belt::Belt;
use nockr_primitives::block::{PuzzleKind, TAS_PUZZLE};
use nockr_primitives::constants::{
    required_zk_proof_version, FUND_NOTE_FIRSTNAME, POW_LEN, URBIT_EPOCH_UNIX_OFFSET_SECS,
};
use nockr_primitives::jam::jam;
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{BigNum, Note, NoteData, NoteName, NoteV1};
use nockr_rpc::convert::{
    digest_to_pb, name_to_pb, pb_raw_tx_v2_to_canonical_jam, MAX_PB_NOTE_DATA_ENTRIES_PER_SEED,
    MAX_PB_SPENDS, MAX_PB_TOTAL_NOTE_DATA_ENTRIES,
};
use nockr_rpc::grpc::{
    NockchainBlockServiceImpl, NockchainMetricsServiceImpl, NockchainServiceImpl,
    NockrStreamServiceImpl, MAX_CONCURRENT_PUBLIC_GRPC_READS,
};
use nockr_rpc::proto::nockchain::common::v1 as pb_v1;
use nockr_rpc::proto::nockchain::common::v2 as pb_v2;
use nockr_rpc::proto::nockchain::private::v1 as pb_priv;
use nockr_rpc::proto::nockchain::public::v2 as pb_pub;
use nockr_rpc::proto::nockr::v3 as pb_v3;
use nockr_rpc::server::{
    bounded_grpc_incoming, BoundedHttpListener, BoundedHttpStream, MAX_PUBLIC_GRPC_CONNECTIONS,
};
use nockr_rpc::{spawn_rpc_servers, MiningCoordinator, RpcConfig, RpcContext};
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StorageConfig, StorageMode, StoredHeader,
    StoredUtxo,
};
use serde::Deserialize;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tonic::metadata::MetadataValue;
use tonic::{Code, Request};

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

fn seed_store_198700() -> (TempDir, Arc<NockrStore>) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir.join("../../fixtures/mainnet/golden_blocks.json");
    let raw = std::fs::read_to_string(&fixture_path).expect("read golden_blocks.json");
    let fixtures: Vec<FixtureBlock> = serde_json::from_str(&raw).expect("parse golden_blocks.json");

    let dir = TempDir::new().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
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
    let fb = fixtures
        .iter()
        .find(|b| b.height == 198_700)
        .expect("fixture 198700");
    let hdr = b64.decode(&fb.jam_b64).expect("hdr");
    let pow = fb
        .pow_jam_b64
        .as_ref()
        .map(|s| b64.decode(s).expect("pow"));
    let txs: Vec<Vec<u8>> = fb
        .txs
        .iter()
        .map(|t| b64.decode(&t.jam_b64).expect("tx"))
        .collect();
    let validated = bootstrap_validator
        .validate_block(&store, hdr, pow, txs, true)
        .expect("validate fixture 198700");
    let mut bundle = validated.bundle;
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
    store
        .commit_block(bundle)
        .expect("commit fixture 198700");
    (dir, store)
}

fn test_pkh(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed),
        Belt::from_reduced(seed + 13),
        Belt::from_reduced(seed + 26),
        Belt::from_reduced(seed + 39),
        Belt::from_reduced(seed + 52),
    ])
}

fn encode_peek_heavy() -> Vec<u8> {
    let mut arena = NounArena::new();
    let seg = arena.cord("heavy");
    let list = arena.list(&[seg]);
    jam(&arena, list).expect("jam peek heavy").bytes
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

fn miner_wire(verb: &str) -> pb_v1::Wire {
    pb_v1::Wire {
        source: "security-test".to_string(),
        version: 1,
        tags: vec![pb_v1::WireTag {
            value: Some(pb_v1::wire_tag::Value::Text(verb.to_string())),
        }],
    }
}

fn with_bearer<T>(msg: T, token: &str) -> Request<T> {
    let mut req = Request::new(msg);
    let val = MetadataValue::try_from(format!("Bearer {token}")).expect("metadata value");
    req.metadata_mut().insert("authorization", val);
    req
}

#[tokio::test]
async fn public_grpc_rejects_mining_rpcs_even_when_mining_enabled() {
    let (_dir, store) = seed_store_198700();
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

    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: true,
            mining_shares: vec![(test_pkh(111), 100)],
            enable_zk: true,
            enable_ai: true,
        },
        None,
    );

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_mining(Arc::clone(&mining)),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    let pub_url = format!("http://{}", handle.grpc_addr);
    let mut pub_v3 =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(pub_url)
            .await
            .expect("connect public v3 client");

    // All three mining RPCs MUST return Code::PermissionDenied on the public port!
    let err_tpl = pub_v3
        .get_block_template(pb_v3::GetBlockTemplateRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
        })
        .await
        .expect_err("public GetBlockTemplate must be rejected");
    assert_eq!(err_tpl.code(), Code::PermissionDenied);

    let err_submit = pub_v3
        .submit_solved_block(pb_v3::SubmitSolvedBlockRequest {
            block_commitment_b58: String::new(),
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            pow_jam: vec![0x01],
        })
        .await
        .expect_err("public SubmitSolvedBlock must be rejected");
    assert_eq!(err_submit.code(), Code::PermissionDenied);

    let err_sub = pub_v3
        .subscribe_block_templates(pb_v3::SubscribeBlockTemplatesRequest {
            puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
        })
        .await
        .expect_err("public SubscribeBlockTemplates must be rejected");
    assert_eq!(err_sub.code(), Code::PermissionDenied);

    // Non-mining public v3 RPCs continue working normally without auth,
    // and BatchGetBalances strictly caps returned addresses at 64.
    let status = pub_v3
        .get_node_status(pb_v3::GetNodeStatusRequest {})
        .await
        .expect("public GetNodeStatus must succeed")
        .into_inner();
    assert_eq!(status.tip_height, 198_700);

    let addr = FUND_NOTE_FIRSTNAME.to_base58();
    let batch = pub_v3
        .batch_get_balances(pb_v3::BatchGetBalancesRequest {
            first_names_b58: vec![addr; 100],
            max_notes_per_address: 50_000,
        })
        .await
        .expect("public BatchGetBalances must succeed")
        .into_inner();
    assert_eq!(
        batch.balances.len(),
        64,
        "BatchGetBalances must cap addresses at MAX_BATCH_ADDRESSES (64)"
    );

    handle.shutdown();
}

#[tokio::test]
async fn private_grpc_enforces_operator_and_miner_bearer_tokens() {
    let (_dir, store) = seed_store_198700();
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

    let shared_commit_lock = Arc::new(tokio::sync::Mutex::new(()));
    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: true,
            mining_shares: vec![(test_pkh(222), 100)],
            enable_zk: true,
            enable_ai: true,
        },
        None,
    )
    .with_commit_lock(shared_commit_lock);

    let admin_token = "op-secret-admin-token-0123456789";
    let miner_token = "miner-restricted-token-9876543210";

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_mining(Arc::clone(&mining))
        .with_private_auth_token(admin_token)
        .with_private_miner_token(miner_token),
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

    let mut priv_app =
        pb_priv::nock_app_service_client::NockAppServiceClient::connect(priv_url.clone())
            .await
            .expect("connect private NockAppService");
    let mut priv_v3 =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(priv_url.clone())
            .await
            .expect("connect private NockrStreamService");

    // 1. Missing token -> Code::Unauthenticated on ALL private endpoints!
    assert_eq!(
        priv_app
            .peek(pb_priv::PeekRequest {
                pid: 1,
                path: encode_peek_heavy(),
            })
            .await
            .expect_err("missing token Peek")
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        priv_app
            .poke(pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("enable")),
                payload: encode_enable_mining_poke(false).expect("encode disable"),
            })
            .await
            .expect_err("missing token Poke")
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        priv_app
            .watch_effects(pb_priv::WatchEffectsRequest {
                pid: 1,
                head_filter: vec![b"mine-zk".to_vec()],
            })
            .await
            .expect_err("missing token WatchEffects")
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        priv_v3
            .get_block_template(pb_v3::GetBlockTemplateRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            })
            .await
            .expect_err("missing token GetBlockTemplate")
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        priv_v3
            .submit_solved_block(pb_v3::SubmitSolvedBlockRequest {
                block_commitment_b58: String::new(),
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
                pow_jam: vec![0x01],
            })
            .await
            .expect_err("missing token SubmitSolvedBlock")
            .code(),
        Code::Unauthenticated
    );
    assert_eq!(
        priv_v3
            .subscribe_block_templates(pb_v3::SubscribeBlockTemplatesRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            })
            .await
            .expect_err("missing token SubscribeBlockTemplates")
            .code(),
        Code::Unauthenticated
    );

    // 2. Wrong token & non-Bearer scheme -> Code::Unauthenticated!
    assert_eq!(
        priv_app
            .peek(with_bearer(
                pb_priv::PeekRequest {
                    pid: 1,
                    path: encode_peek_heavy(),
                },
                "totally-wrong-token",
            ))
            .await
            .expect_err("wrong token Peek")
            .code(),
        Code::Unauthenticated
    );
    let mut bad_scheme_req = Request::new(pb_v3::GetBlockTemplateRequest {
        puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
    });
    bad_scheme_req.metadata_mut().insert(
        "authorization",
        MetadataValue::try_from(format!("Basic {admin_token}")).expect("meta"),
    );
    assert_eq!(
        priv_v3
            .get_block_template(bad_scheme_req)
            .await
            .expect_err("non-Bearer scheme rejected")
            .code(),
        Code::Unauthenticated
    );

    // 3. Restricted MINER token:
    //    - REJECTED with Code::PermissionDenied on Peek and admin pokes (%enable-mining, %set-mining-key*)!
    //    - SUCCEEDS on WatchEffects (pid=1, mine-zk/mine-ai), GetBlockTemplate, SubscribeBlockTemplates,
    //      SubmitSolvedBlock, and %pow pokes!
    assert_eq!(
        priv_app
            .peek(with_bearer(
                pb_priv::PeekRequest {
                    pid: 1,
                    path: encode_peek_heavy(),
                },
                miner_token,
            ))
            .await
            .expect_err("miner token Peek must be denied")
            .code(),
        Code::PermissionDenied
    );

    let mut eff_stream = priv_app
        .watch_effects(with_bearer(
            pb_priv::WatchEffectsRequest {
                pid: 1,
                head_filter: vec![b"mine-zk".to_vec()],
            },
            miner_token,
        ))
        .await
        .expect("miner token WatchEffects must succeed")
        .into_inner();
    let eff = tokio::time::timeout(Duration::from_secs(3), eff_stream.next())
        .await
        .expect("effect timeout")
        .expect("effect item")
        .expect("effect ok");
    assert!(!eff.effect.is_empty());

    let tpl = priv_v3
        .get_block_template(with_bearer(
            pb_v3::GetBlockTemplateRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            },
            miner_token,
        ))
        .await
        .expect("miner token GetBlockTemplate must succeed")
        .into_inner();
    assert_eq!(tpl.height, 198_701);

    let mut tpl_sub = priv_v3
        .subscribe_block_templates(with_bearer(
            pb_v3::SubscribeBlockTemplatesRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            },
            miner_token,
        ))
        .await
        .expect("miner token SubscribeBlockTemplates must succeed")
        .into_inner();
    let first_tpl = tokio::time::timeout(Duration::from_secs(3), tpl_sub.next())
        .await
        .expect("tpl stream timeout")
        .expect("tpl item")
        .expect("tpl ok");
    assert_eq!(first_tpl.height, 198_701);

    // Miner token submits solved block 198_701 via v3 SubmitSolvedBlock -> succeeds!
    let c1 = Digest::from_base58(&tpl.block_commitment_b58).expect("c1");
    let pow1 = build_synthetic_zk_pow_jam(required_zk_proof_version(198_701), c1, test_pkh(901));
    let sub1 = priv_v3
        .submit_solved_block(with_bearer(
            pb_v3::SubmitSolvedBlockRequest {
                block_commitment_b58: tpl.block_commitment_b58.clone(),
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
                pow_jam: pow1,
            },
            miner_token,
        ))
        .await
        .expect("miner token SubmitSolvedBlock must succeed")
        .into_inner();
    assert!(sub1.accepted, "submit1 error: {}", sub1.error);
    assert_eq!(sub1.height, 198_701);

    // Miner token submits solved block 198_702 via private NockAppService %pow Poke -> succeeds!
    let tpl2 = priv_v3
        .get_block_template(with_bearer(
            pb_v3::GetBlockTemplateRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            },
            miner_token,
        ))
        .await
        .expect("get template 198702")
        .into_inner();
    assert_eq!(tpl2.height, 198_702);
    let c2 = Digest::from_base58(&tpl2.block_commitment_b58).expect("c2");
    let pow2 = build_synthetic_zk_pow_jam(required_zk_proof_version(198_702), c2, test_pkh(902));
    let pow2_poke =
        encode_zk_pow_poke(&pow2, &BigNum::from_u64(1), c2, test_pkh(902)).expect("pow poke");
    let pow_poke_resp = priv_app
        .poke(with_bearer(
            pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("mined")),
                payload: pow2_poke,
            },
            miner_token,
        ))
        .await
        .expect("miner token %pow Poke must succeed")
        .into_inner();
    assert_eq!(
        pow_poke_resp.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );
    assert_eq!(store.tip().expect("tip").map(|(h, _)| h), Some(198_702));

    // Miner token MUST be rejected with Code::PermissionDenied on admin pokes!
    let err_enable = priv_app
        .poke(with_bearer(
            pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("enable")),
                payload: encode_enable_mining_poke(false).expect("encode disable"),
            },
            miner_token,
        ))
        .await
        .expect_err("miner token %enable-mining must be PermissionDenied");
    assert_eq!(err_enable.code(), Code::PermissionDenied);
    assert!(
        mining.config().enabled,
        "mining state must remain untouched after denied miner admin poke"
    );

    let err_set_key = priv_app
        .poke(with_bearer(
            pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("setpubkey")),
                payload: encode_set_mining_key_advanced_poke(&[(test_pkh(777), 100)])
                    .expect("encode set key"),
            },
            miner_token,
        ))
        .await
        .expect_err("miner token %set-mining-key-advanced must be PermissionDenied");
    assert_eq!(err_set_key.code(), Code::PermissionDenied);

    // 4. Operator/ADMIN token succeeds on ALL endpoints including admin pokes!
    let set_key_ok = priv_app
        .poke(with_bearer(
            pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("setpubkey")),
                payload: encode_set_mining_key_advanced_poke(&[(test_pkh(777), 100)])
                    .expect("encode set key"),
            },
            admin_token,
        ))
        .await
        .expect("admin token %set-mining-key-advanced must succeed")
        .into_inner();
    assert_eq!(
        set_key_ok.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );

    let dis_ok = priv_app
        .poke(with_bearer(
            pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("enable")),
                payload: encode_enable_mining_poke(false).expect("encode disable"),
            },
            admin_token,
        ))
        .await
        .expect("admin token %enable-mining(false) must succeed")
        .into_inner();
    assert_eq!(
        dis_ok.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );
    assert!(!mining.config().enabled);

    let en_ok = priv_app
        .poke(with_bearer(
            pb_priv::PokeRequest {
                pid: 1,
                wire: Some(miner_wire("enable")),
                payload: encode_enable_mining_poke(true).expect("encode enable"),
            },
            admin_token,
        ))
        .await
        .expect("admin token %enable-mining(true) must succeed")
        .into_inner();
    assert_eq!(
        en_ok.result,
        Some(pb_priv::poke_response::Result::Acknowledged(true))
    );
    assert!(mining.config().enabled);

    let admin_tpl = priv_v3
        .get_block_template(with_bearer(
            pb_v3::GetBlockTemplateRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            },
            admin_token,
        ))
        .await
        .expect("admin token GetBlockTemplate must succeed")
        .into_inner();
    assert_eq!(admin_tpl.height, 198_703);

    handle.shutdown();
}

#[tokio::test]
async fn stream_subscriber_cap_enforced_and_released_on_disconnect() {
    let (_dir, store) = seed_store_198700();
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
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

    let pub_url = format!("http://{}", handle.grpc_addr);
    // Use 4 separate TCP/HTTP2 connections (since concurrency_limit_per_connection = 64)
    // to saturate all 128 global stream subscriber slots!
    let mut clients = Vec::with_capacity(4);
    for _ in 0..4 {
        clients.push(
            pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(pub_url.clone())
                .await
                .expect("connect v3"),
        );
    }

    let mut active_streams = Vec::with_capacity(128);
    for i in 0..128 {
        let stream = clients[i % 4]
            .subscribe_blocks(pb_v3::SubscribeBlocksRequest {
                include_utxo_diffs: false,
            })
            .await
            .unwrap_or_else(|e| panic!("subscriber {i} should succeed: {e}"))
            .into_inner();
        active_streams.push(stream);
    }

    // 129th subscriber MUST be rejected with Code::ResourceExhausted!
    let overflow_err = clients[0]
        .subscribe_blocks(pb_v3::SubscribeBlocksRequest {
            include_utxo_diffs: false,
        })
        .await
        .expect_err("129th subscriber must fail with ResourceExhausted");
    assert_eq!(overflow_err.code(), Code::ResourceExhausted);

    // Drop one stream; permit must be released promptly without waiting for a new block!
    drop(active_streams.pop());
    let mut recovered = false;
    for _ in 0..40 {
        if clients[0]
            .subscribe_blocks(pb_v3::SubscribeBlocksRequest {
                include_utxo_diffs: false,
            })
            .await
            .is_ok()
        {
            recovered = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        recovered,
        "dropping a subscriber stream must release its permit promptly"
    );

    drop(active_streams);
    handle.shutdown();
}

#[test]
fn peer_scorer_caps_table_under_12000_banned_ephemeral_peers() {
    let cap = 512;
    let scorer = PeerScorer::new(PeerScorerConfig {
        max_tracked_peers: cap,
        ban_duration: Duration::from_secs(3600),
        ..Default::default()
    });

    for _ in 0..12_000 {
        let p = PeerId::random();
        assert!(scorer.record(p, ScoreAction::InvalidPow));
        assert!(
            scorer.tracked_peers_len() <= cap,
            "PeerScorer exceeded max_tracked_peers ({} > {cap})",
            scorer.tracked_peers_len()
        );
    }
    assert_eq!(scorer.tracked_peers_len(), cap);
}

async fn http_get_raw(addr: SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("tcp connect http");
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.expect("http write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.expect("http read");
    resp
}

#[tokio::test]
async fn public_stream_exhaustion_does_not_block_private_mining_streams() {
    let (_dir, store) = seed_store_198700();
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

    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: true,
            mining_shares: vec![(test_pkh(333), 100)],
            enable_zk: true,
            enable_ai: true,
        },
        None,
    );

    let miner_token = "isolated-miner-token-xyz-0123456789";
    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_mining(Arc::clone(&mining))
        .with_private_miner_token(miner_token),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    let pub_url = format!("http://{}", handle.grpc_addr);
    let mut pub_clients = Vec::with_capacity(4);
    for _ in 0..4 {
        pub_clients.push(
            pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(pub_url.clone())
                .await
                .expect("connect public v3"),
        );
    }

    // Exhaust ALL 128 public `:5556` SubscribeBlocks slots!
    let mut pub_streams = Vec::with_capacity(128);
    for i in 0..128 {
        let s = pub_clients[i % 4]
            .subscribe_blocks(pb_v3::SubscribeBlocksRequest {
                include_utxo_diffs: false,
            })
            .await
            .unwrap_or_else(|e| panic!("public subscriber {i} must succeed: {e}"))
            .into_inner();
        pub_streams.push(s);
    }

    // Verify public `:5556` is genuinely saturated (129th rejected).
    let pub_overflow = pub_clients[0]
        .subscribe_blocks(pb_v3::SubscribeBlocksRequest {
            include_utxo_diffs: false,
        })
        .await
        .expect_err("129th public stream must fail with ResourceExhausted");
    assert_eq!(pub_overflow.code(), Code::ResourceExhausted);

    // While all 128 public streams remain open, authenticated private `:5555`
    // WatchEffects AND SubscribeBlockTemplates MUST succeed cleanly (C3)!
    let priv_addr = handle.private_grpc_addr.expect("private addr");
    let priv_url = format!("http://{priv_addr}");

    let mut priv_app =
        pb_priv::nock_app_service_client::NockAppServiceClient::connect(priv_url.clone())
            .await
            .expect("connect private NockAppService");
    let mut eff_stream = priv_app
        .watch_effects(with_bearer(
            pb_priv::WatchEffectsRequest {
                pid: 1,
                head_filter: vec![b"mine-zk".to_vec()],
            },
            miner_token,
        ))
        .await
        .expect("private WatchEffects must NOT be blocked by public stream exhaustion")
        .into_inner();
    let eff = tokio::time::timeout(Duration::from_secs(3), eff_stream.next())
        .await
        .expect("effect timeout")
        .expect("effect item")
        .expect("effect ok");
    assert!(!eff.effect.is_empty());

    let mut priv_v3 =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(priv_url)
            .await
            .expect("connect private NockrStreamService");
    let mut tpl_stream = priv_v3
        .subscribe_block_templates(with_bearer(
            pb_v3::SubscribeBlockTemplatesRequest {
                puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
            },
            miner_token,
        ))
        .await
        .expect("private SubscribeBlockTemplates must NOT be blocked by public stream exhaustion")
        .into_inner();
    let tpl = tokio::time::timeout(Duration::from_secs(3), tpl_stream.next())
        .await
        .expect("tpl timeout")
        .expect("tpl item")
        .expect("tpl ok");
    assert_eq!(tpl.height, 198_701);

    drop(eff_stream);
    drop(tpl_stream);
    drop(pub_streams);
    handle.shutdown();
}

#[tokio::test]
async fn get_block_details_rejects_orphaned_reorged_block_id() {
    let (_dir, store) = seed_store_198700();
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));
    let (_, tip_hash) = store.tip().expect("tip").expect("some tip");
    let parent_hdr = store
        .get_header_by_hash(&tip_hash)
        .expect("parent hdr")
        .expect("some parent hdr");
    let now_secs = parent_hdr.timestamp.saturating_add(120);

    let validator = BlockValidator::new(ValidationConfig {
        verify_pow: false,
        enforce_checkpoints: false,
        now_nockchain_secs: Some(now_secs.saturating_add(60)),
        ai_pow_cache_dir: None,
        ai_verify_concurrency: 1,
        ..Default::default()
    })
    .expect("validator");

    // Build two distinct competing valid blocks at height 198_701 extending 198_700.
    let cfg_orphan = MiningConfig {
        enabled: true,
        mining_shares: vec![(test_pkh(5_001), 100)],
        enable_zk: true,
        enable_ai: false,
    };
    let cfg_canon = MiningConfig {
        enabled: true,
        mining_shares: vec![(test_pkh(5_002), 100)],
        enable_zk: true,
        enable_ai: false,
    };

    let tpl_a =
        CandidateBlockBuilder::build_template(&store, &cfg_orphan, PuzzleKind::Zk, now_secs, &[])
            .expect("build orphan candidate");
    let pow_a = build_synthetic_zk_pow_jam(
        required_zk_proof_version(198_701),
        tpl_a.block_commitment,
        test_pkh(6_001),
    );
    let (_, hdr_jam_a, txs_a) = assemble_solved_block(&tpl_a, pow_a).expect("assemble orphan");
    let val_a = validator
        .validate_block(&store, hdr_jam_a, None, txs_a, false)
        .expect("validate orphan block");
    let orphan_hash = val_a.bundle.header.digest;

    let tpl_b = CandidateBlockBuilder::build_template(
        &store,
        &cfg_canon,
        PuzzleKind::Zk,
        now_secs.saturating_add(1),
        &[],
    )
    .expect("build canonical candidate");
    let pow_b = build_synthetic_zk_pow_jam(
        required_zk_proof_version(198_701),
        tpl_b.block_commitment,
        test_pkh(6_002),
    );
    let (_, hdr_jam_b, txs_b) = assemble_solved_block(&tpl_b, pow_b).expect("assemble canon");
    let val_b = validator
        .validate_block(&store, hdr_jam_b, None, txs_b, false)
        .expect("validate canon block");
    let canonical_hash = val_b.bundle.header.digest;
    assert_ne!(orphan_hash, canonical_hash);

    // Commit block A, then reorg height 198_701 over to block B so block A becomes orphaned!
    store.commit_block(val_a.bundle).expect("commit orphan block");
    store
        .apply_reorg(198_700, vec![val_b.bundle])
        .expect("reorg to canonical block");

    // Reorg purges reverted orphan headers from both header_by_hash and canonical hash->height.
    assert!(
        store
            .get_header_by_hash(&orphan_hash)
            .expect("get_header_by_hash")
            .is_none(),
        "reverted orphan header must be purged from header_by_hash table"
    );
    assert!(
        store
            .get_height_by_hash(&orphan_hash)
            .expect("get_height_by_hash")
            .is_none(),
        "orphan hash must NOT be present in canonical hash->height index"
    );

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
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

    let grpc_url = format!("http://{}", handle.grpc_addr);
    let mut blk_client =
        pb_pub::nockchain_block_service_client::NockchainBlockServiceClient::connect(grpc_url)
            .await
            .expect("connect block service");

    // Canonical block hash succeeds cleanly.
    let canon_resp = blk_client
        .get_block_details(pb_pub::GetBlockDetailsRequest {
            selector: Some(pb_pub::get_block_details_request::Selector::BlockId(
                pb_v1::Base58Hash {
                    hash: canonical_hash.to_base58(),
                },
            )),
        })
        .await
        .expect("canonical GetBlockDetails must succeed")
        .into_inner();
    assert!(matches!(
        canon_resp.result,
        Some(pb_pub::get_block_details_response::Result::Details(ref d)) if d.height == 198_701
    ));

    // Orphaned / reorged-out block hash MUST return gRPC Code::NotFound (M3)!
    let orphan_err = blk_client
        .get_block_details(pb_pub::GetBlockDetailsRequest {
            selector: Some(pb_pub::get_block_details_request::Selector::BlockId(
                pb_v1::Base58Hash {
                    hash: orphan_hash.to_base58(),
                },
            )),
        })
        .await
        .expect_err("orphaned BlockId must fail with Code::NotFound");
    assert_eq!(orphan_err.code(), Code::NotFound);

    handle.shutdown();
}

#[tokio::test]
async fn private_grpc_non_loopback_without_auth_fails_closed() {
    let (_dir, store) = seed_store_198700();
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

    // Binding private gRPC to non-loopback `0.0.0.0:0` without bearer tokens MUST fail closed!
    let err = match spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([0, 0, 0, 0], 0))),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    {
        Ok(h) => {
            h.shutdown();
            panic!("non-loopback unauthenticated private gRPC must fail closed");
        }
        Err(e) => e,
    };
    assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);

    // Even with a strong bearer token, plaintext non-loopback binding fails closed unless
    // the explicit escape hatch is set (prevents exposing plaintext tokens on the network).
    let err_plaintext = match spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([0, 0, 0, 0], 0)))
        .with_private_auth_token("strong-non-loopback-token-0123456789"),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    {
        Ok(h) => {
            h.shutdown();
            panic!("plaintext non-loopback private gRPC must fail closed without escape hatch");
        }
        Err(e) => e,
    };
    assert_eq!(err_plaintext.kind(), std::io::ErrorKind::PermissionDenied);

    // Tokens shorter than 32 bytes MUST fail closed with InvalidInput.
    let err_short = match spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_private_auth_token("too-short-token"),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    {
        Ok(h) => {
            h.shutdown();
            panic!("private gRPC token shorter than 32 bytes must fail closed");
        }
        Err(e) => e,
    };
    assert_eq!(err_short.kind(), std::io::ErrorKind::InvalidInput);

    // Colliding admin & miner/bridge-reader tokens MUST fail closed with InvalidInput.
    let shared_tok = "colliding-token-value-0123456789abcd";
    let err_collide = match spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_private_auth_token(shared_tok)
        .with_private_bridge_reader_token(shared_tok),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    {
        Ok(h) => {
            h.shutdown();
            panic!("colliding private gRPC tokens must fail closed");
        }
        Err(e) => e,
    };
    assert_eq!(err_collide.kind(), std::io::ErrorKind::InvalidInput);

    // BridgeReader role: allowed on Peek, denied on Poke, WatchEffects, and v3 mining.
    let bridge_tok = "bridge-reader-secret-token-0123456789";
    let ok_bridge = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_private_auth_token("admin-secret-token-value-0123456789ab")
        .with_private_bridge_reader_token(bridge_tok),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("loopback private gRPC with distinct 32+-byte admin + bridge-reader tokens");
    let bridge_url = format!("http://{}", ok_bridge.private_grpc_addr.expect("priv addr"));
    let mut bridge_app =
        pb_priv::nock_app_service_client::NockAppServiceClient::connect(bridge_url.clone())
            .await
            .expect("connect bridge app");
    let mut bridge_v3 =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(bridge_url)
            .await
            .expect("connect bridge v3");
    let mut peek_req = tonic::Request::new(pb_priv::PeekRequest {
        pid: 1,
        path: Vec::new(),
    });
    peek_req
        .metadata_mut()
        .insert("x-nockchain-private-token", bridge_tok.parse().expect("hdr"));
    // Empty path returns an application InvalidRequest response (not Unauthenticated/PermissionDenied).
    assert!(bridge_app.peek(peek_req).await.is_ok());

    let mut poke_req = tonic::Request::new(pb_priv::PokeRequest {
        pid: 1,
        wire: None,
        payload: Vec::new(),
    });
    poke_req
        .metadata_mut()
        .insert("x-nockchain-private-token", bridge_tok.parse().expect("hdr"));
    assert_eq!(
        bridge_app
            .poke(poke_req)
            .await
            .expect_err("BridgeReader must be denied Poke")
            .code(),
        tonic::Code::PermissionDenied
    );

    let mut watch_req = tonic::Request::new(pb_priv::WatchEffectsRequest {
        pid: 1,
        head_filter: vec![b"mine-zk".to_vec()],
    });
    watch_req
        .metadata_mut()
        .insert("x-nockchain-private-token", bridge_tok.parse().expect("hdr"));
    assert_eq!(
        bridge_app
            .watch_effects(watch_req)
            .await
            .expect_err("BridgeReader must be denied WatchEffects")
            .code(),
        tonic::Code::PermissionDenied
    );

    let mut tmpl_req = tonic::Request::new(pb_v3::GetBlockTemplateRequest {
        puzzle_kind: pb_v3::MiningPuzzleKind::Zk as i32,
    });
    tmpl_req
        .metadata_mut()
        .insert("x-nockchain-private-token", bridge_tok.parse().expect("hdr"));
    assert_eq!(
        bridge_v3
            .get_block_template(tmpl_req)
            .await
            .expect_err("BridgeReader must be denied v3 GetBlockTemplate")
            .code(),
        tonic::Code::PermissionDenied
    );
    ok_bridge.shutdown();

    // Empty-string and whitespace/padded tokens MUST fail closed with InvalidInput
    // (never silently downgrade loopback private gRPC to UnconfiguredOpen).
    for bad_tok in [
        "".to_string(),
        " ".repeat(32),
        "valid-prefix-token-0123456789abc ".to_string(),
        "valid-prefix-token-0123456789abc\n".to_string(),
    ] {
        let err_bad = match spawn_rpc_servers(
            RpcConfig {
                grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                ..Default::default()
            }
            .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
            .with_private_auth_token(bad_tok),
            RpcContext {
                store: Arc::clone(&store),
                mempool: Arc::clone(&mempool),
                p2p: None,
            },
        )
        .await
        {
            Ok(h) => {
                h.shutdown();
                panic!("empty or whitespace private gRPC token must fail closed");
            }
            Err(e) => e,
        };
        assert_eq!(err_bad.kind(), std::io::ErrorKind::InvalidInput);
    }

    // Explicit escape hatch also permits non-loopback without tokens when intentionally opted in.
    let ok_escape = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([0, 0, 0, 0], 0)))
        .with_allow_unauthenticated_non_loopback_private_grpc(true),
        RpcContext {
            store,
            mempool,
            p2p: None,
        },
    )
    .await
    .expect("explicit escape hatch must allow non-loopback private gRPC");
    ok_escape.shutdown();
}

#[tokio::test]
async fn http_utxos_truncation_indicator_and_concurrency_cap() {
    let dir = TempDir::new().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("open store"),
    );
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

    let first_truncated = test_pkh(4_242);
    let first_small = test_pkh(4_243);
    let mut created_utxos = Vec::with_capacity(1_008);
    for i in 0..1_005u64 {
        let name = NoteName {
            first: first_truncated,
            last: test_pkh(100_000 + i),
        };
        created_utxos.push(StoredUtxo {
            name,
            note: Note::V1(NoteV1 {
                origin_page: 1,
                name,
                note_data: NoteData::default(),
                assets: 100,
            }),
            created_height: 1,
            created_tx_id: None,
            is_coinbase: false,
        });
    }
    for i in 0..3u64 {
        let name = NoteName {
            first: first_small,
            last: test_pkh(200_000 + i),
        };
        created_utxos.push(StoredUtxo {
            name,
            note: Note::V1(NoteV1 {
                origin_page: 1,
                name,
                note_data: NoteData::default(),
                assets: 100,
            }),
            created_height: 1,
            created_tx_id: None,
            is_coinbase: false,
        });
    }

    store
        .commit_block(BlockBundle {
            header: StoredHeader {
                height: 1,
                version: 1,
                digest: test_pkh(999_001),
                parent: test_pkh(999_000),
                timestamp: URBIT_EPOCH_UNIX_OFFSET_SECS + 1_750_000_000,
                epoch_counter: 1,
                target: BigNum::from_u64(1_000),
                accumulated_work: BigNum::from_u64(1_000),
                puzzle_kind: PuzzleKind::Zk,
                tx_count: 0,
                tx_ids: Vec::new(),
                coinbase_total: 0,
                fee_total: 0,
                msg: Vec::new(),
            },
            raw_header_jam: vec![0x02],
            raw_pow_jam: None,
            raw_txs: Vec::new(),
            spent_names: Vec::new(),
            created_utxos,
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: true,
        })
        .expect("commit block with 1008 utxos");

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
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

    // 1. Small address (3 UTXOs): truncated == false!
    let small_raw = http_get_raw(
        handle.http_addr,
        &format!("/v1/utxos/{}", first_small.to_base58()),
    )
    .await;
    assert!(small_raw.starts_with("HTTP/1.1 200 OK"), "small resp: {small_raw}");
    let small_body = small_raw
        .split_once("\r\n\r\n")
        .expect("http body separator")
        .1;
    let small_json: serde_json::Value = serde_json::from_str(small_body).expect("parse small json");
    assert_eq!(small_json["count"], 3);
    assert_eq!(small_json["total_nicks"], 300);
    assert_eq!(small_json["truncated"], false);

    // 2. Large address (1,005 UTXOs): returns 1,000 items with truncated == true!
    let large_raw = http_get_raw(
        handle.http_addr,
        &format!("/v1/utxos/{}", first_truncated.to_base58()),
    )
    .await;
    assert!(large_raw.starts_with("HTTP/1.1 200 OK"), "large resp: {large_raw}");
    let large_body = large_raw
        .split_once("\r\n\r\n")
        .expect("http body separator")
        .1;
    let large_json: serde_json::Value = serde_json::from_str(large_body).expect("parse large json");
    assert_eq!(large_json["count"], 1_000);
    assert_eq!(large_json["total_nicks"], 100_000);
    assert_eq!(large_json["truncated"], true);

    handle.shutdown();

    // 3. Concurrency cap enforcement: when HTTP DB concurrency semaphore is saturated,
    //    requests MUST immediately return `503 Service Unavailable` and recover upon release!
    let sem = Arc::new(Semaphore::new(1));
    let held_permit = Arc::clone(&sem)
        .acquire_owned()
        .await
        .expect("acquire single permit");
    let router = nockr_rpc::http::build_http_router_with_concurrency(
        RpcContext {
            store,
            mempool,
            p2p: None,
        },
        Arc::clone(&sem),
    );
    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind test http listener");
    let test_http_addr = listener.local_addr().expect("local addr");
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .await;
    });

    let saturated_health = http_get_raw(test_http_addr, "/healthz").await;
    assert!(
        saturated_health.starts_with("HTTP/1.1 503"),
        "expected 503 when saturated, got: {saturated_health}"
    );
    let saturated_utxos = http_get_raw(
        test_http_addr,
        &format!("/v1/utxos/{}", first_small.to_base58()),
    )
    .await;
    assert!(
        saturated_utxos.starts_with("HTTP/1.1 503"),
        "expected 503 on /v1/utxos when saturated, got: {saturated_utxos}"
    );

    // Release permit -> immediate recovery to 200 OK!
    drop(held_permit);
    let recovered_health = http_get_raw(test_http_addr, "/healthz").await;
    assert!(
        recovered_health.starts_with("HTTP/1.1 200 OK"),
        "expected 200 after permit release, got: {recovered_health}"
    );

    let _ = stop_tx.send(());
}

fn minimal_pb_seed(entries: Vec<pb_v2::NoteDataEntry>) -> pb_v2::Seed {
    pb_v2::Seed {
        output_source: None,
        lock_root: Some(digest_to_pb(test_pkh(1))),
        note_data: Some(pb_v2::NoteData { entries }),
        gift: Some(pb_v1::Nicks { value: 100 }),
        parent_hash: Some(digest_to_pb(test_pkh(2))),
    }
}

fn minimal_pb_spend_entry(seed_idx: u64, seeds: Vec<pb_v2::Seed>) -> pb_v2::SpendEntry {
    pb_v2::SpendEntry {
        name: Some(name_to_pb(NoteName {
            first: test_pkh(10 + seed_idx),
            last: test_pkh(20 + seed_idx),
        })),
        spend: Some(pb_v2::Spend {
            spend_kind: Some(pb_v2::spend::SpendKind::Witness(pb_v2::WitnessSpend {
                witness: Some(pb_v2::Witness {
                    lock_merkle_proof: Some(pb_v2::LockMerkleProof {
                        spend_condition: Some(pb_v2::SpendCondition {
                            primitives: Vec::new(),
                        }),
                        axis: 1,
                        proof: Some(pb_v2::MerkleProof {
                            root: Some(digest_to_pb(test_pkh(3))),
                            path: Vec::new(),
                        }),
                        lmp_version: Some(0x6c6c_7566),
                    }),
                    pkh_signature: None,
                    hax: Vec::new(),
                }),
                seeds,
                fee: Some(pb_v1::Nicks { value: 1 }),
            })),
        }),
    }
}

fn minimal_pb_raw_tx(spends: Vec<pb_v2::SpendEntry>) -> pb_v2::RawTransaction {
    pb_v2::RawTransaction {
        version: Some(pb_v1::NoteVersion { value: 1 }),
        id: Some(digest_to_pb(test_pkh(99))),
        spends,
    }
}

fn jammed_zero_atom() -> Vec<u8> {
    let mut arena = NounArena::new();
    let z = arena.atom_u64(0);
    jam(&arena, z).expect("jam zero").bytes
}

fn jammed_dag_bomb(depth: u32) -> Vec<u8> {
    let mut arena = NounArena::new();
    let mut cur = arena.atom_u64(0);
    for _ in 0..depth {
        cur = arena.cell(cur, cur);
    }
    jam(&arena, cur).expect("jam dag bomb").bytes
}

#[test]
fn pb_raw_tx_v2_rejects_excessive_note_data_duplicate_keys_and_dag_bombs_fast() {
    let valid_zero_jam = jammed_zero_atom();

    // 1a. >1,024 total NoteDataEntry items spread across multiple seeds (each <= 128 per-seed cap)
    //     MUST be rejected in < 20 ms!
    let mut multi_seeds = Vec::new();
    let per_seed = MAX_PB_NOTE_DATA_ENTRIES_PER_SEED;
    let seed_count = (MAX_PB_TOTAL_NOTE_DATA_ENTRIES / per_seed) + 1;
    for s_idx in 0..seed_count {
        let mut entries = Vec::with_capacity(per_seed);
        for k_idx in 0..per_seed {
            entries.push(pb_v2::NoteDataEntry {
                key: format!("k{s_idx}_{k_idx}"),
                blob: valid_zero_jam.clone(),
            });
        }
        multi_seeds.push(minimal_pb_seed(entries));
    }
    let tx_total_overflow = minimal_pb_raw_tx(vec![minimal_pb_spend_entry(0, multi_seeds)]);
    let t0 = Instant::now();
    let err_total = pb_raw_tx_v2_to_canonical_jam(&tx_total_overflow)
        .expect_err("total note_data entries > 1,024 must be rejected");
    let elapsed_total = t0.elapsed();
    assert!(
        err_total.contains("note_data")
            && err_total.contains(&MAX_PB_TOTAL_NOTE_DATA_ENTRIES.to_string()),
        "unexpected error: {err_total}"
    );
    assert!(
        elapsed_total < Duration::from_millis(100),
        "rejecting >MAX_PB_TOTAL_NOTE_DATA_ENTRIES note_data entries took {elapsed_total:?} (>= 100 ms)"
    );

    // 1b. >1,024 NoteDataEntry items inside a single seed MUST be rejected in < 20 ms!
    let single_seed_overflow_entries: Vec<pb_v2::NoteDataEntry> = (0..1_025)
        .map(|i| pb_v2::NoteDataEntry {
            key: format!("e{i}"),
            blob: valid_zero_jam.clone(),
        })
        .collect();
    let tx_single_overflow = minimal_pb_raw_tx(vec![minimal_pb_spend_entry(
        0,
        vec![minimal_pb_seed(single_seed_overflow_entries)],
    )]);
    let t1 = Instant::now();
    let err_single = pb_raw_tx_v2_to_canonical_jam(&tx_single_overflow)
        .expect_err("single seed > 128 note_data entries must be rejected");
    let elapsed_single = t1.elapsed();
    assert!(
        err_single.contains("per-seed limit"),
        "unexpected per-seed error: {err_single}"
    );
    assert!(
        elapsed_single < Duration::from_millis(20),
        "rejecting single-seed overflow took {elapsed_single:?} (>= 20 ms)"
    );

    // 2. Duplicate note_data keys MUST be rejected BEFORE calling `cue_with_budget` in < 20 ms!
    //    Place deliberately invalid jam bytes in the duplicate entry to prove `cue_with_budget`
    //    is NEVER invoked on the duplicate!
    let dup_entries = vec![
        pb_v2::NoteDataEntry {
            key: "lock".to_string(),
            blob: valid_zero_jam.clone(),
        },
        pb_v2::NoteDataEntry {
            key: "lock".to_string(),
            blob: vec![0xFF, 0xFF, 0xFF, 0xFF],
        },
    ];
    let tx_dup = minimal_pb_raw_tx(vec![minimal_pb_spend_entry(
        0,
        vec![minimal_pb_seed(dup_entries)],
    )]);
    let t2 = Instant::now();
    let err_dup =
        pb_raw_tx_v2_to_canonical_jam(&tx_dup).expect_err("duplicate note_data key must fail");
    let elapsed_dup = t2.elapsed();
    assert!(
        err_dup.contains("duplicate note_data key"),
        "duplicate key must fail before cue_with_budget, got: {err_dup}"
    );
    assert!(
        elapsed_dup < Duration::from_millis(20),
        "rejecting duplicate key took {elapsed_dup:?} (>= 20 ms)"
    );

    // Also verify trailing-NUL canonical @tas key collision is rejected before cue_with_budget.
    let nul_dup_entries = vec![
        pb_v2::NoteDataEntry {
            key: "tag".to_string(),
            blob: valid_zero_jam,
        },
        pb_v2::NoteDataEntry {
            key: "tag\0".to_string(),
            blob: vec![0xFF, 0xFF, 0xFF],
        },
    ];
    let tx_nul_dup = minimal_pb_raw_tx(vec![minimal_pb_spend_entry(
        0,
        vec![minimal_pb_seed(nul_dup_entries)],
    )]);
    let err_nul_dup = pb_raw_tx_v2_to_canonical_jam(&tx_nul_dup)
        .expect_err("canonical @tas duplicate note_data key must fail");
    assert!(
        err_nul_dup.contains("duplicate note_data key"),
        "expected duplicate key error, got: {err_nul_dup}"
    );

    // 3. Cumulative logical-node cap across multiple tiny DAG-bomb blobs MUST stop amplification
    //    at `MAX_PB_CUMULATIVE_LOGICAL_NODES` (1,048,576), shared across `hax` and `note_data`!
    //    Depth 17 => 2^18 - 1 = 262,143 logical nodes; depth 18 => 2^19 - 1 = 524,287 logical nodes.
    //    3 × depth-17 (786,429) leaves 262,147 remaining, so the 4th depth-18 entry (~25 bytes,
    //    19 physical nodes) MUST hit `LogicalBudgetExceeded` inside `cue_with_budget`!
    let dag_bomb_17 = jammed_dag_bomb(17);
    let dag_bomb_18 = jammed_dag_bomb(18);
    assert!(dag_bomb_17.len() < 64 && dag_bomb_18.len() < 64, "DAG bomb blobs should be tiny");
    let bomb_entries = vec![
        pb_v2::NoteDataEntry {
            key: "b0".to_string(),
            blob: dag_bomb_17.clone(),
        },
        pb_v2::NoteDataEntry {
            key: "b1".to_string(),
            blob: dag_bomb_17.clone(),
        },
        pb_v2::NoteDataEntry {
            key: "b2".to_string(),
            blob: dag_bomb_17.clone(),
        },
        pb_v2::NoteDataEntry {
            key: "b3".to_string(),
            blob: dag_bomb_18.clone(),
        },
    ];
    let tx_bomb = minimal_pb_raw_tx(vec![minimal_pb_spend_entry(
        0,
        vec![minimal_pb_seed(bomb_entries)],
    )]);
    let t3 = Instant::now();
    let err_bomb = pb_raw_tx_v2_to_canonical_jam(&tx_bomb)
        .expect_err("cumulative DAG bombs exceeding 1,048,576 logical nodes must fail");
    let elapsed_bomb = t3.elapsed();
    assert!(
        err_bomb.contains("logical noun expansion") && err_bomb.contains("262147"),
        "expected logical budget error with remaining 262147, got: {err_bomb}"
    );
    assert!(
        elapsed_bomb < Duration::from_millis(50),
        "rejecting cumulative DAG bomb took {elapsed_bomb:?}"
    );

    // Also prove the cumulative logical-node counter is SHARED across `witness.hax` and `note_data`!
    let mut shared_spend = minimal_pb_spend_entry(
        0,
        vec![minimal_pb_seed(vec![pb_v2::NoteDataEntry {
            key: "nd0".to_string(),
            blob: dag_bomb_18,
        }])],
    );
    if let Some(pb_v2::Spend {
        spend_kind: Some(pb_v2::spend::SpendKind::Witness(ref mut w)),
    }) = shared_spend.spend
    {
        if let Some(ref mut wit) = w.witness {
            wit.hax = vec![
                pb_v2::HaxPreimage {
                    hash: Some(digest_to_pb(test_pkh(71))),
                    value: dag_bomb_17.clone(),
                },
                pb_v2::HaxPreimage {
                    hash: Some(digest_to_pb(test_pkh(72))),
                    value: dag_bomb_17.clone(),
                },
                pb_v2::HaxPreimage {
                    hash: Some(digest_to_pb(test_pkh(73))),
                    value: dag_bomb_17,
                },
            ];
        }
    }
    let tx_shared_bomb = minimal_pb_raw_tx(vec![shared_spend]);
    let err_shared = pb_raw_tx_v2_to_canonical_jam(&tx_shared_bomb)
        .expect_err("shared hax + note_data logical nodes exceeding 1,048,576 must fail");
    assert!(
        err_shared.contains("logical noun expansion") && err_shared.contains("262147"),
        "expected shared logical budget error, got: {err_shared}"
    );

    // 4. Spend count cap (> MAX_PB_SPENDS = 4,096) rejected in < 20 ms!
    let too_many_spends: Vec<pb_v2::SpendEntry> = (0..=MAX_PB_SPENDS)
        .map(|i| minimal_pb_spend_entry(i as u64, Vec::new()))
        .collect();
    let tx_many_spends = minimal_pb_raw_tx(too_many_spends);
    let t4 = Instant::now();
    let err_spends = pb_raw_tx_v2_to_canonical_jam(&tx_many_spends)
        .expect_err("> 4,096 spends must be rejected");
    let elapsed_spends = t4.elapsed();
    assert!(
        err_spends.contains("spend count") && err_spends.contains("4096"),
        "unexpected spends error: {err_spends}"
    );
    assert!(
        elapsed_spends < Duration::from_millis(20),
        "rejecting >4,096 spends took {elapsed_spends:?}"
    );
}

#[tokio::test]
async fn public_grpc_read_concurrency_cap_and_batch_get_balances_dedup() {
    assert_eq!(MAX_CONCURRENT_PUBLIC_GRPC_READS, 64);
    assert_eq!(MAX_PUBLIC_GRPC_CONNECTIONS, 256);

    let dir = TempDir::new().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("open store"),
    );
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

    // Seed 1,005 UTXOs under `heavy_addr` (100 nicks each) + 3 UTXOs under `small_addr` (250 nicks each).
    let heavy_addr = test_pkh(7_100);
    let small_addr = test_pkh(7_200);
    let mut created_utxos = Vec::with_capacity(1_008);
    for i in 0..1_005u64 {
        let name = NoteName {
            first: heavy_addr,
            last: test_pkh(300_000 + i),
        };
        created_utxos.push(StoredUtxo {
            name,
            note: Note::V1(NoteV1 {
                origin_page: 1,
                name,
                note_data: NoteData::default(),
                assets: 100,
            }),
            created_height: 1,
            created_tx_id: None,
            is_coinbase: false,
        });
    }
    for i in 0..3u64 {
        let name = NoteName {
            first: small_addr,
            last: test_pkh(400_000 + i),
        };
        created_utxos.push(StoredUtxo {
            name,
            note: Note::V1(NoteV1 {
                origin_page: 1,
                name,
                note_data: NoteData::default(),
                assets: 250,
            }),
            created_height: 1,
            created_tx_id: None,
            is_coinbase: false,
        });
    }
    store
        .commit_block(BlockBundle {
            header: StoredHeader {
                height: 1,
                version: 1,
                digest: test_pkh(888_001),
                parent: test_pkh(888_000),
                timestamp: URBIT_EPOCH_UNIX_OFFSET_SECS + 1_750_000_000,
                epoch_counter: 1,
                target: BigNum::from_u64(1_000),
                accumulated_work: BigNum::from_u64(1_000),
                puzzle_kind: PuzzleKind::Zk,
                tx_count: 0,
                tx_ids: Vec::new(),
                coinbase_total: 0,
                fee_total: 0,
                msg: Vec::new(),
            },
            raw_header_jam: vec![0x02],
            raw_pow_jam: None,
            raw_txs: Vec::new(),
            spent_names: Vec::new(),
            created_utxos,
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: true,
        })
        .expect("commit block with 1008 utxos");

    // Mount all 4 public gRPC services behind a shared 1-permit read concurrency semaphore
    // and the bounded public gRPC connection limiter.
    let read_sem = Arc::new(Semaphore::new(1));
    let sub_sem = Arc::new(Semaphore::new(16));
    let ctx = RpcContext {
        store: Arc::clone(&store),
        mempool: Arc::clone(&mempool),
        p2p: None,
    };

    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind test grpc listener");
    let grpc_addr = listener.local_addr().expect("grpc local addr");
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();

    let svc_wallet = pb_pub::nockchain_service_server::NockchainServiceServer::new(
        NockchainServiceImpl::with_read_concurrency(ctx.clone(), Arc::clone(&read_sem)),
    );
    let svc_blocks = pb_pub::nockchain_block_service_server::NockchainBlockServiceServer::new(
        NockchainBlockServiceImpl::with_read_concurrency(ctx.clone(), Arc::clone(&read_sem)),
    );
    let svc_metrics = pb_pub::nockchain_metrics_service_server::NockchainMetricsServiceServer::new(
        NockchainMetricsServiceImpl::with_read_concurrency(ctx.clone(), Arc::clone(&read_sem)),
    );
    let svc_v3 = pb_v3::nockr_stream_service_server::NockrStreamServiceServer::new(
        NockrStreamServiceImpl::new_public_with_concurrency(
            ctx,
            sub_sem,
            Arc::clone(&read_sem),
        ),
    );
    let incoming = bounded_grpc_incoming(listener, 16);
    tokio::spawn(async move {
        let _ = tonic::transport::Server::builder()
            .add_service(svc_wallet)
            .add_service(svc_blocks)
            .add_service(svc_metrics)
            .add_service(svc_v3)
            .serve_with_incoming_shutdown(incoming, async {
                let _ = stop_rx.await;
            })
            .await;
    });

    let url = format!("http://{grpc_addr}");
    let mut wallet_client =
        pb_pub::nockchain_service_client::NockchainServiceClient::connect(url.clone())
            .await
            .expect("connect wallet");
    let mut block_client =
        pb_pub::nockchain_block_service_client::NockchainBlockServiceClient::connect(url.clone())
            .await
            .expect("connect block");
    let mut metrics_client =
        pb_pub::nockchain_metrics_service_client::NockchainMetricsServiceClient::connect(
            url.clone(),
        )
        .await
        .expect("connect metrics");
    let mut v3_client =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(url)
            .await
            .expect("connect v3");

    // 1. Saturate the global public gRPC DB-read semaphore -> EVERY public DB-read RPC MUST
    //    immediately fail with `Code::ResourceExhausted`!
    let held_permit = Arc::clone(&read_sem)
        .acquire_owned()
        .await
        .expect("acquire single read permit");

    let unknown_tx_b58 = test_pkh(999_999).to_base58();
    let heavy_b58 = heavy_addr.to_base58();
    let small_b58 = small_addr.to_base58();

    let assert_exhausted = |err: tonic::Status, name: &str| {
        assert_eq!(
            err.code(),
            Code::ResourceExhausted,
            "{name} must return ResourceExhausted when read semaphore is saturated; got {err:?}"
        );
        assert!(
            err.message().contains("server read concurrency limit reached"),
            "{name} unexpected message: {}",
            err.message()
        );
    };

    assert_exhausted(
        wallet_client
            .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
                selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                    pb_v1::Base58Hash {
                        hash: heavy_b58.clone(),
                    },
                )),
                page: None,
            })
            .await
            .expect_err("wallet_get_balance saturated"),
        "wallet_get_balance",
    );
    assert_exhausted(
        wallet_client
            .transaction_accepted(pb_pub::TransactionAcceptedRequest {
                tx_id: Some(pb_v1::Base58Hash {
                    hash: unknown_tx_b58.clone(),
                }),
            })
            .await
            .expect_err("transaction_accepted saturated"),
        "transaction_accepted",
    );
    assert_exhausted(
        block_client
            .get_blocks(pb_pub::GetBlocksRequest { page: None })
            .await
            .expect_err("get_blocks saturated"),
        "get_blocks",
    );
    assert_exhausted(
        block_client
            .get_block_details(pb_pub::GetBlockDetailsRequest {
                selector: Some(pb_pub::get_block_details_request::Selector::Height(1)),
            })
            .await
            .expect_err("get_block_details saturated"),
        "get_block_details",
    );
    assert_exhausted(
        block_client
            .get_transaction_block(pb_pub::GetTransactionBlockRequest {
                tx_id: Some(pb_v1::Base58Hash {
                    hash: unknown_tx_b58.clone(),
                }),
            })
            .await
            .expect_err("get_transaction_block saturated"),
        "get_transaction_block",
    );
    assert_exhausted(
        block_client
            .get_transaction_details(pb_pub::GetTransactionDetailsRequest {
                tx_id: Some(pb_v1::Base58Hash {
                    hash: unknown_tx_b58,
                }),
            })
            .await
            .expect_err("get_transaction_details saturated"),
        "get_transaction_details",
    );
    assert_exhausted(
        metrics_client
            .get_explorer_metrics(pb_pub::GetExplorerMetricsRequest {})
            .await
            .expect_err("get_explorer_metrics saturated"),
        "get_explorer_metrics",
    );
    assert_exhausted(
        v3_client
            .batch_get_balances(pb_v3::BatchGetBalancesRequest {
                first_names_b58: vec![heavy_b58.clone()],
                max_notes_per_address: 100,
            })
            .await
            .expect_err("batch_get_balances saturated"),
        "batch_get_balances",
    );
    assert_exhausted(
        v3_client
            .get_node_status(pb_v3::GetNodeStatusRequest {})
            .await
            .expect_err("get_node_status saturated"),
        "get_node_status",
    );

    // 2. Release permit -> immediate recovery across all services!
    drop(held_permit);
    let status = v3_client
        .get_node_status(pb_v3::GetNodeStatusRequest {})
        .await
        .expect("get_node_status must recover after permit release")
        .into_inner();
    assert_eq!(status.tip_height, 1);

    let metrics = metrics_client
        .get_explorer_metrics(pb_pub::GetExplorerMetricsRequest {})
        .await
        .expect("get_explorer_metrics must recover")
        .into_inner();
    assert!(matches!(
        metrics.result,
        Some(pb_pub::get_explorer_metrics_response::Result::Metrics(ref m)) if m.cache_height == 1
    ));

    // 3. BatchGetBalances with 64 repeated addresses returns exact deduplicated summaries
    //    preserving 1-to-1 positional ordering!
    let mut repeated_64 = Vec::with_capacity(64);
    for i in 0..64 {
        if i == 7 || i == 53 {
            repeated_64.push(small_b58.clone());
        } else {
            repeated_64.push(heavy_b58.clone());
        }
    }
    let batch_resp = v3_client
        .batch_get_balances(pb_v3::BatchGetBalancesRequest {
            first_names_b58: repeated_64,
            max_notes_per_address: 1_000,
        })
        .await
        .expect("batch_get_balances with 64 repeated addresses must succeed")
        .into_inner();
    assert_eq!(batch_resp.snapshot_height, 1);
    assert_eq!(batch_resp.balances.len(), 64);
    for (i, summary) in batch_resp.balances.iter().enumerate() {
        if i == 7 || i == 53 {
            assert_eq!(summary.first_name_b58, small_b58);
            assert_eq!(summary.utxo_count, 3);
            assert_eq!(summary.total_nicks, 750);
            assert!(!summary.truncated);
        } else {
            assert_eq!(summary.first_name_b58, heavy_b58);
            assert_eq!(summary.utxo_count, 1_000);
            assert_eq!(summary.total_nicks, 100_000);
            assert!(summary.truncated);
        }
    }

    let _ = stop_tx.send(());
}

#[tokio::test]
async fn bounded_http_stream_drops_trickle_slowloris_on_max_lifetime() {
    // Part 1: Direct `BoundedHttpStream` test with `idle_timeout = 5s >> max_lifetime = 250ms`
    // against a client trickling 1 byte every 30ms (continuously resetting the idle timer!).
    let raw_listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind direct stream listener");
    let direct_addr = raw_listener.local_addr().expect("direct local addr");

    let trickle_client = tokio::spawn(async move {
        let mut client = TcpStream::connect(direct_addr)
            .await
            .expect("connect direct");
        for _ in 0..100 {
            if client.write_all(b"x").await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    });

    let (server_tcp, _) = raw_listener.accept().await.expect("accept direct");
    let sem = Arc::new(Semaphore::new(1));
    let permit = Arc::clone(&sem)
        .acquire_owned()
        .await
        .expect("acquire permit");
    let mut bounded = BoundedHttpStream::new(
        server_tcp,
        permit,
        Duration::from_secs(5),
        Duration::from_millis(250),
    );

    let start = Instant::now();
    let mut buf = [0u8; 64];
    let mut total_bytes_read = 0usize;
    let err = loop {
        match bounded.read(&mut buf).await {
            Ok(0) => panic!("unexpected EOF before max_lifetime timeout"),
            Ok(n) => {
                total_bytes_read += n;
            }
            Err(e) => break e,
        }
    };
    let elapsed = start.elapsed();
    assert!(
        total_bytes_read > 0,
        "client must have trickled at least 1 byte before max_lifetime expired"
    );
    assert_eq!(
        err.kind(),
        std::io::ErrorKind::TimedOut,
        "expected TimedOut on max_lifetime, got {err:?}"
    );
    assert!(
        elapsed >= Duration::from_millis(200) && elapsed < Duration::from_secs(2),
        "non-resettable max_lifetime (250ms) must fire well before 5s idle timeout; took {elapsed:?}"
    );
    drop(bounded);
    assert_eq!(
        sem.available_permits(),
        1,
        "dropping BoundedHttpStream must release its connection permit"
    );
    let _ = trickle_client.await;

    // Part 2: End-to-end `axum::serve(BoundedHttpListener)` with 2 connection slots saturated by
    // 2 trickle Slowloris clients sending 1 header byte every 40ms (`idle = 5s`, `lifetime = 350ms`).
    // A legitimate `/healthz` client MUST succeed once the 350ms hard lifetime evicts the attackers!
    let (_dir, store) = seed_store_198700();
    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));
    let router = nockr_rpc::http::build_http_router(RpcContext {
        store,
        mempool,
        p2p: None,
    });
    let http_tcp = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind bounded http listener");
    let http_addr = http_tcp.local_addr().expect("http local addr");
    let bounded_listener = BoundedHttpListener::new(
        http_tcp,
        2,
        Duration::from_secs(5),
        Duration::from_millis(350),
    );
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(bounded_listener, router)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .await;
    });

    // Launch 2 trickle Slowloris clients saturating both HTTP connection slots.
    let mut slowloris_tasks = Vec::new();
    for _ in 0..2 {
        slowloris_tasks.push(tokio::spawn(async move {
            let mut s = TcpStream::connect(http_addr).await.expect("connect slowloris");
            let _ = s.write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n").await;
            for _ in 0..100 {
                if s.write_all(b"X-Slow: 1\r\n").await.is_err() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
        }));
    }

    // Give both slowloris connections a moment to occupy the 2 slots.
    tokio::time::sleep(Duration::from_millis(80)).await;

    let t_legit = Instant::now();
    let legit_resp = tokio::time::timeout(Duration::from_secs(3), http_get_raw(http_addr, "/healthz"))
        .await
        .expect("legitimate HTTP request must not be blocked past hard connection lifetime");
    let legit_elapsed = t_legit.elapsed();
    assert!(
        legit_resp.starts_with("HTTP/1.1 200 OK"),
        "expected 200 OK after slowloris eviction, got: {legit_resp}"
    );
    assert!(
        legit_elapsed < Duration::from_secs(3),
        "legitimate HTTP client waited too long ({legit_elapsed:?}) behind trickle slowloris"
    );

    let _ = stop_tx.send(());
    for t in slowloris_tasks {
        t.abort();
    }
}

#[tokio::test]
async fn v0_pubkey_balance_legacy_notes_spends_and_rpc_limits() {
    use nockr_primitives::cheetah::{ch_add_affine, ch_double_affine, A_GEN};
    use nockr_primitives::jam::{cue_with_budget, CueBudget};
    use nockr_primitives::tx::{
        LockV0, NoteV0, RawTx, Source, SpendV1, TimeLockIntent, TimeLockRange,
    };
    use nockr_rpc::convert::stored_utxo_to_balance_entry;
    use nockr_rpc::proto::nockchain::public::v2::nockchain_service_server::NockchainService;

    let pk_a = A_GEN;
    let pk_b = ch_double_affine(&A_GEN).expect("2*G");
    let pk_c = ch_add_affine(&pk_b, &A_GEN).expect("3*G");
    let pk_a_b58 = pk_a.into_base58().expect("pk_a b58");

    let name_1 = NoteName {
        first: test_pkh(11),
        last: test_pkh(12),
    };
    let name_2 = NoteName {
        first: test_pkh(21),
        last: test_pkh(22),
    };
    let name_2of3 = NoteName {
        first: test_pkh(31),
        last: test_pkh(32),
    };

    let make_v0 = |name: NoteName, assets: u64, m: u64, pks: Vec<nockr_primitives::cheetah::CheetahPoint>| {
        StoredUtxo {
            name,
            note: Note::V0(NoteV0 {
                origin_page: 42,
                timelock: TimeLockIntent(Some((
                    TimeLockRange {
                        min: Some(10),
                        max: Some(100),
                    },
                    TimeLockRange {
                        min: None,
                        max: Some(50),
                    },
                ))),
                name,
                sig: LockV0 { m, pubkeys: pks },
                source: Source {
                    hash: test_pkh(77),
                    is_coinbase: true,
                },
                assets,
            }),
            created_height: 42,
            created_tx_id: None,
            is_coinbase: true,
        }
    };

    let u1 = make_v0(name_1, 1_111, 1, vec![pk_a]);
    let u2 = make_v0(name_2, 2_222, 1, vec![pk_a, pk_b]);
    let u_multi = make_v0(name_2of3, 3_333, 2, vec![pk_a, pk_b, pk_c]);

    // 1. `RPC-H2`: `Note::V0` MUST serialize as `NoteVersion::Legacy(NoteLegacy)` (NOT V1!).
    let bal_entry = stored_utxo_to_balance_entry(&u1);
    let note_pb = bal_entry.note.expect("note pb");
    match note_pb.note_version.expect("note_version") {
        pb_v2::note::NoteVersion::Legacy(leg) => {
            assert_eq!(leg.version.expect("ver").value, 0);
            assert_eq!(leg.origin_page.expect("origin").value, 42);
            assert_eq!(leg.assets.expect("assets").value, 1_111);
            let lock = leg.lock.expect("lock");
            assert_eq!(lock.keys_required, 1);
            assert_eq!(lock.schnorr_pubkeys.len(), 1);
            match leg.timelock.expect("timelock").value.expect("tl intent") {
                pb_v1::time_lock_intent::Value::AbsoluteAndRelative(ar) => {
                    assert_eq!(
                        ar.absolute.as_ref().and_then(|r| r.min.as_ref()).map(|h| h.value),
                        Some(10)
                    );
                    assert_eq!(
                        ar.relative.as_ref().and_then(|r| r.max.as_ref()).map(|d| d.value),
                        Some(50)
                    );
                }
                other => panic!("expected AbsoluteAndRelative, got {other:?}"),
            }
            assert!(leg.source.expect("source").coinbase);
        }
        other => panic!("Note::V0 MUST encode as NoteVersion::Legacy, got {other:?}"),
    }

    // 2. `RPC-H1`: `WalletGetBalance(Selector::Address)` queries live v0 pubkey index with cursor pagination.
    let dir = TempDir::new().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("open store"),
    );
    let hdr0 = StoredHeader {
        height: 0,
        digest: test_pkh(100),
        parent: Digest::ZERO,
        timestamp: 1,
        epoch_counter: 0,
        target: BigNum::from_u64(1),
        accumulated_work: BigNum::from_u64(1),
        tx_count: 0,
        tx_ids: Vec::new(),
        coinbase_total: 0,
        fee_total: 0,
        msg: Vec::new(),
        version: 0,
        puzzle_kind: PuzzleKind::Zk,
    };
    store
        .commit_block(BlockBundle {
            header: hdr0,
            raw_header_jam: vec![0x01],
            raw_pow_jam: None,
            raw_txs: vec![],
            spent_names: vec![],
            created_utxos: vec![u1.clone(), u2.clone(), u_multi.clone()],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit genesis");

    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));
    let svc = NockchainServiceImpl::new(RpcContext {
        store,
        mempool,
        p2p: None,
    });

    // Page 1 (limit=1)
    let r1 = svc
        .wallet_get_balance(Request::new(pb_pub::WalletGetBalanceRequest {
            selector: Some(pb_pub::wallet_get_balance_request::Selector::Address(
                pb_v1::Base58Pubkey {
                    key: pk_a_b58.clone(),
                },
            )),
            page: Some(pb_v1::PageRequest {
                client_page_items_limit: 1,
                page_token: String::new(),
                max_bytes: 0,
            }),
        }))
        .await
        .expect("page 1")
        .into_inner();
    let bal1 = match r1.result {
        Some(pb_pub::wallet_get_balance_response::Result::Balance(b)) => b,
        other => panic!("expected Balance, got {other:?}"),
    };
    assert_eq!(bal1.notes.len(), 1);
    let token = bal1.page.expect("page").next_page_token;
    assert!(token.contains(':'), "address page token must be first:last, got {token}");

    // Page 2 using `token`
    let r2 = svc
        .wallet_get_balance(Request::new(pb_pub::WalletGetBalanceRequest {
            selector: Some(pb_pub::wallet_get_balance_request::Selector::Address(
                pb_v1::Base58Pubkey {
                    key: pk_a_b58.clone(),
                },
            )),
            page: Some(pb_v1::PageRequest {
                client_page_items_limit: 10,
                page_token: token,
                max_bytes: 0,
            }),
        }))
        .await
        .expect("page 2")
        .into_inner();
    let bal2 = match r2.result {
        Some(pb_pub::wallet_get_balance_response::Result::Balance(b)) => b,
        other => panic!("expected Balance page 2, got {other:?}"),
    };
    assert_eq!(bal2.notes.len(), 1, "only 2 indexable v0 notes total (2-of-3 excluded)");
    assert!(bal2.page.expect("page 2").next_page_token.is_empty());

    // Passing a digest hash instead of a base58 Cheetah pubkey MUST return InvalidRequest.
    let r_bad = svc
        .wallet_get_balance(Request::new(pb_pub::WalletGetBalanceRequest {
            selector: Some(pb_pub::wallet_get_balance_request::Selector::Address(
                pb_v1::Base58Pubkey {
                    key: test_pkh(11).to_base58(),
                },
            )),
            page: None,
        }))
        .await
        .expect("bad address")
        .into_inner();
    assert!(matches!(
        r_bad.result,
        Some(pb_pub::wallet_get_balance_response::Result::Error(e))
            if e.code == pb_v1::ErrorCode::InvalidRequest as i32
    ));

    // 3. `RPC-H2`: `SpendKind::Legacy` round-trips cleanly through `pb_raw_tx_v2_to_canonical_jam`.
    let cheetah_to_pb = |pt: &nockr_primitives::cheetah::CheetahPoint| pb_v1::CheetahPoint {
        x: Some(pb_v1::SixBelt {
            belt_1: Some(pb_v1::Belt { value: pt.x.0[0].as_u64() }),
            belt_2: Some(pb_v1::Belt { value: pt.x.0[1].as_u64() }),
            belt_3: Some(pb_v1::Belt { value: pt.x.0[2].as_u64() }),
            belt_4: Some(pb_v1::Belt { value: pt.x.0[3].as_u64() }),
            belt_5: Some(pb_v1::Belt { value: pt.x.0[4].as_u64() }),
            belt_6: Some(pb_v1::Belt { value: pt.x.0[5].as_u64() }),
        }),
        y: Some(pb_v1::SixBelt {
            belt_1: Some(pb_v1::Belt { value: pt.y.0[0].as_u64() }),
            belt_2: Some(pb_v1::Belt { value: pt.y.0[1].as_u64() }),
            belt_3: Some(pb_v1::Belt { value: pt.y.0[2].as_u64() }),
            belt_4: Some(pb_v1::Belt { value: pt.y.0[3].as_u64() }),
            belt_5: Some(pb_v1::Belt { value: pt.y.0[4].as_u64() }),
            belt_6: Some(pb_v1::Belt { value: pt.y.0[5].as_u64() }),
        }),
        inf: pt.inf,
    };
    let eight_belt_pb = |base: u64| pb_v1::EightBelt {
        belt_1: Some(pb_v1::Belt { value: base }),
        belt_2: Some(pb_v1::Belt { value: base + 1 }),
        belt_3: Some(pb_v1::Belt { value: base + 2 }),
        belt_4: Some(pb_v1::Belt { value: base + 3 }),
        belt_5: Some(pb_v1::Belt { value: base + 4 }),
        belt_6: Some(pb_v1::Belt { value: base + 5 }),
        belt_7: Some(pb_v1::Belt { value: base + 6 }),
        belt_8: Some(pb_v1::Belt { value: base + 7 }),
    };

    let legacy_tx = minimal_pb_raw_tx(vec![pb_v2::SpendEntry {
        name: Some(name_to_pb(name_1)),
        spend: Some(pb_v2::Spend {
            spend_kind: Some(pb_v2::spend::SpendKind::Legacy(pb_v2::LegacySpend {
                signature: Some(pb_v1::Signature {
                    entries: vec![pb_v1::SignatureEntry {
                        schnorr_pubkey: Some(pb_v1::SchnorrPubkey {
                            value: Some(cheetah_to_pb(&pk_a)),
                        }),
                        signature: Some(pb_v1::SchnorrSignature {
                            chal: Some(eight_belt_pb(10)),
                            sig: Some(eight_belt_pb(20)),
                        }),
                    }],
                }),
                seeds: vec![minimal_pb_seed(vec![])],
                fee: Some(pb_v1::Nicks { value: 77 }),
            })),
        }),
    }]);
    let (_, leg_jam) =
        pb_raw_tx_v2_to_canonical_jam(&legacy_tx).expect("LegacySpend pb conversion must succeed");
    let mut a = NounArena::new();
    let root = cue_with_budget(&mut a, &leg_jam, CueBudget::DEFAULT_WIRE, true).expect("cue");
    match RawTx::decode_noun(&a, root).expect("decode legacy spend tx") {
        RawTx::V1(v1) => {
            assert_eq!(v1.spends.len(), 1);
            match &v1.spends[0].1 {
                SpendV1::Legacy {
                    signature,
                    seeds,
                    fee,
                    ..
                } => {
                    assert_eq!(signature.len(), 1);
                    assert_eq!(signature[0].pubkey, pk_a);
                    assert_eq!(seeds.len(), 1);
                    assert_eq!(*fee, 77);
                }
                other => panic!("expected SpendV1::Legacy, got {other:?}"),
            }
        }
        other => panic!("expected RawTx::V1, got {other:?}"),
    }

    // 4. `RPC-M1`: 500-input 3-of-4 multisig (1,500 PKH sigs) passes `pb_raw_tx_v2_to_canonical_jam`,
    //    and non-`%full` `lmp_version: Some(0)` is rejected.
    let mut multisig_spends = Vec::with_capacity(500);
    for idx in 0u64..500 {
        let mut entry = minimal_pb_spend_entry(idx, vec![minimal_pb_seed(vec![])]);
        if let Some(pb_v2::spend::SpendKind::Witness(ref mut w)) =
            entry.spend.as_mut().and_then(|s| s.spend_kind.as_mut())
        {
            if let Some(ref mut wit) = w.witness {
                wit.pkh_signature = Some(pb_v2::PkhSignature {
                    entries: vec![
                        pb_v2::PkhSignatureEntry {
                            hash: Some(digest_to_pb(test_pkh(1))),
                            pubkey: Some(pb_v1::SchnorrPubkey {
                                value: Some(cheetah_to_pb(&pk_a)),
                            }),
                            signature: Some(pb_v1::SchnorrSignature {
                                chal: Some(eight_belt_pb(1)),
                                sig: Some(eight_belt_pb(2)),
                            }),
                        },
                        pb_v2::PkhSignatureEntry {
                            hash: Some(digest_to_pb(test_pkh(2))),
                            pubkey: Some(pb_v1::SchnorrPubkey {
                                value: Some(cheetah_to_pb(&pk_b)),
                            }),
                            signature: Some(pb_v1::SchnorrSignature {
                                chal: Some(eight_belt_pb(3)),
                                sig: Some(eight_belt_pb(4)),
                            }),
                        },
                        pb_v2::PkhSignatureEntry {
                            hash: Some(digest_to_pb(test_pkh(3))),
                            pubkey: Some(pb_v1::SchnorrPubkey {
                                value: Some(cheetah_to_pb(&pk_c)),
                            }),
                            signature: Some(pb_v1::SchnorrSignature {
                                chal: Some(eight_belt_pb(5)),
                                sig: Some(eight_belt_pb(6)),
                            }),
                        },
                    ],
                });
            }
        }
        multisig_spends.push(entry);
    }
    let tx_500 = minimal_pb_raw_tx(multisig_spends);
    pb_raw_tx_v2_to_canonical_jam(&tx_500)
        .expect("500-input 3-of-4 multisig (1,500 sigs) MUST pass RPC-M1 cap");

    let mut bad_lmp_entry = minimal_pb_spend_entry(0, vec![minimal_pb_seed(vec![])]);
    if let Some(pb_v2::spend::SpendKind::Witness(ref mut w)) =
        bad_lmp_entry.spend.as_mut().and_then(|s| s.spend_kind.as_mut())
    {
        if let Some(ref mut lmp) = w.witness.as_mut().and_then(|wit| wit.lock_merkle_proof.as_mut()) {
            lmp.lmp_version = Some(0); // invalid (only %full = 0x6c6c7566 allowed)
        }
    }
    let err_lmp = pb_raw_tx_v2_to_canonical_jam(&minimal_pb_raw_tx(vec![bad_lmp_entry]))
        .expect_err("non-%full lmp_version MUST be rejected");
    assert!(
        err_lmp.contains("lmp_version"),
        "unexpected lmp_version error: {err_lmp}"
    );

    // 5. `bignum_to_pb` matches upstream `"0x0"` (empty `raw_bytes`) and `"0x..."` hex.
    let z_pb = nockr_rpc::convert::bignum_to_pb(&BigNum::from_u64(0));
    assert_eq!(z_pb.display, "0");
    assert_eq!(z_pb.hex, "0x0");
    assert!(z_pb.raw_bytes.is_empty());
    let nz_pb = nockr_rpc::convert::bignum_to_pb(&BigNum::from_u64(0x1234));
    assert_eq!(nz_pb.display, "4660");
    assert!(nz_pb.hex.starts_with("0x"));
    assert_eq!(nz_pb.raw_bytes, vec![0x34, 0x12]);
}
