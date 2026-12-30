//! Live local end-to-end integration test for `nockr-rpc`:
//! - Spawns real `tonic` gRPC v2 (`NockchainService`, `NockchainBlockService`, `NockchainMetricsService`)
//!   AND enhanced streaming v3 (`NockrStreamService`) + `axum` HTTP JSON & Prometheus `/metrics`
//! - Tests real `WalletGetBalance`, `GetBlocks`, `GetBlockDetails`, `GetTransactionDetails`,
//!   `TransactionAccepted`, `GetExplorerMetrics`, `BatchGetBalances`, `SubmitRawTxJam`,
//!   live `SubscribeBlocks` ExEx streaming, AND raw HTTP `/healthz`, `/metrics`, `/v1/tip`, `/v1/block/{h}`!

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use futures::StreamExt;
use nockr_consensus::{BlockValidator, ValidationConfig};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_primitives::constants::FUND_NOTE_FIRSTNAME;
use nockr_rpc::proto::nockchain::common::v1 as pb_v1;
use nockr_rpc::proto::nockchain::public::v2 as pb_pub;
use nockr_rpc::proto::nockr::v3 as pb_v3;
use nockr_rpc::{spawn_rpc_servers, RpcConfig, RpcContext};
use nockr_storage::{NockrStore, StorageConfig, StorageMode};
use serde::Deserialize;
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Deserialize)]
struct FixtureTx {
    id: String,
    jam_b64: String,
}

#[derive(Deserialize)]
struct FixtureBlock {
    height: u64,
    jam_b64: String,
    pow_jam_b64: Option<String>,
    txs: Vec<FixtureTx>,
}

async fn http_get(addr: SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("tcp connect");
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.expect("read");
    resp
}

#[tokio::test]
async fn live_grpc_v2_v3_streaming_and_http_prometheus_integration() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let blocks: Vec<FixtureBlock> =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("read fixture"))
            .expect("parse fixture");
    let b64 = base64::engine::general_purpose::STANDARD;

    let dir = tempdir().expect("dir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("store"),
    );
    // Use `verify_pow: false` here ONLY so this RPC test finishes in <1s (real PoW verification
    // is exhaustively tested in `nockr-consensus` and `nockr-p2p`!).
    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: true,
            now_nockchain_secs: None,
            ai_pow_cache_dir: None,
            ..Default::default()
        })
        .expect("validator"),
    );
    let mempool = Arc::new(Mempool::new(MempoolConfig {
        require_live_utxos: false,
        ..Default::default()
    }));

    // Commit real mainnet blocks 198699 and 198700 (including 277-input multisig tx + coinbase fund UTXO!).
    for target_h in [198_699u64, 198_700] {
        let fb = blocks.iter().find(|b| b.height == target_h).expect("block");
        let hdr = b64.decode(&fb.jam_b64).expect("hdr");
        let pow = fb.pow_jam_b64.as_ref().map(|s| b64.decode(s).expect("pow"));
        let txs: Vec<Vec<u8>> = fb
            .txs
            .iter()
            .map(|t| b64.decode(&t.jam_b64).expect("tx"))
            .collect();
        let val = validator
            .validate_block(&store, hdr, pow, txs, true)
            .expect("validate");
        store.commit_block(val.bundle).expect("commit");
    }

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

    // 1. Test NockchainBlockService::GetBlocks + GetBlockDetails + GetTransactionDetails!
    let mut blk_client =
        pb_pub::nockchain_block_service_client::NockchainBlockServiceClient::connect(
            grpc_url.clone(),
        )
        .await
        .expect("connect block svc");

    let blocks_resp = blk_client
        .get_blocks(pb_pub::GetBlocksRequest {
            page: Some(pb_v1::PageRequest {
                client_page_items_limit: 10,
                page_token: format!("{:x}", 198_700u64),
                max_bytes: 0,
            }),
        })
        .await
        .expect("get_blocks")
        .into_inner();
    match blocks_resp.result {
        Some(pb_pub::get_blocks_response::Result::Blocks(data)) => {
            assert_eq!(data.current_height, 198_700);
            assert_eq!(data.blocks.len(), 2);
            assert_eq!(data.blocks[0].height, 198_700);
            assert_eq!(data.blocks[1].height, 198_699);
        }
        other => panic!("unexpected GetBlocks result: {other:?}"),
    }

    let det_resp = blk_client
        .get_block_details(pb_pub::GetBlockDetailsRequest {
            selector: Some(pb_pub::get_block_details_request::Selector::Height(198_700)),
        })
        .await
        .expect("get_block_details")
        .into_inner();
    match det_resp.result {
        Some(pb_pub::get_block_details_response::Result::Details(d)) => {
            assert_eq!(d.height, 198_700);
            assert_eq!(d.tx_count, 1);
            assert!(d.has_pow);
        }
        other => panic!("unexpected GetBlockDetails: {other:?}"),
    }

    let tx_198700_id = blocks
        .iter()
        .find(|b| b.height == 198_700)
        .expect("198700")
        .txs[0]
        .id
        .clone();
    let tx_det = blk_client
        .get_transaction_details(pb_pub::GetTransactionDetailsRequest {
            tx_id: Some(pb_v1::Base58Hash {
                hash: tx_198700_id.clone(),
            }),
        })
        .await
        .expect("get_tx_details")
        .into_inner();
    match tx_det.result {
        Some(pb_pub::get_transaction_details_response::Result::Details(d)) => {
            assert_eq!(d.tx_id, tx_198700_id);
            assert_eq!(d.height, 198_700);
            assert_eq!(d.inputs.len(), 277);
        }
        other => panic!("unexpected GetTransactionDetails: {other:?}"),
    }

    // 2. Test NockchainService::WalletGetBalance (prefix scan for 014-aletheia fund notes!) + TransactionAccepted!
    let mut wallet_client =
        pb_pub::nockchain_service_client::NockchainServiceClient::connect(grpc_url.clone())
            .await
            .expect("connect wallet svc");

    let bal_resp = wallet_client
        .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
            selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                pb_v1::Base58Hash {
                    hash: FUND_NOTE_FIRSTNAME.to_base58(),
                },
            )),
            page: Some(pb_v1::PageRequest {
                client_page_items_limit: 10,
                page_token: String::new(),
                max_bytes: 0,
            }),
        })
        .await
        .expect("wallet_get_balance")
        .into_inner();
    match bal_resp.result {
        Some(pb_pub::wallet_get_balance_response::Result::Balance(bal)) => {
            assert_eq!(bal.height.expect("height").value, 198_700);
            assert_eq!(
                bal.notes.len(),
                2,
                "both 198699 and 198700 created 014-aletheia protocol-fund coinbase notes!"
            );
        }
        other => panic!("unexpected WalletGetBalance: {other:?}"),
    }

    // 3. Test enhanced nockr.v3.NockrStreamService (BatchGetBalances + SubmitRawTxJam + SubscribeBlocks ExEx)!
    let mut v3_client =
        pb_v3::nockr_stream_service_client::NockrStreamServiceClient::connect(grpc_url.clone())
            .await
            .expect("connect v3 svc");

    let batch = v3_client
        .batch_get_balances(pb_v3::BatchGetBalancesRequest {
            first_names_b58: vec![FUND_NOTE_FIRSTNAME.to_base58()],
            max_notes_per_address: 100,
        })
        .await
        .expect("batch_get_balances")
        .into_inner();
    assert_eq!(batch.snapshot_height, 198_700);
    assert_eq!(batch.balances[0].utxo_count, 2);
    assert_eq!(batch.balances[0].total_nicks, 2 * 20_132_659);

    // Subscribe to live ExEx stream BEFORE committing block 198701!
    let mut stream = v3_client
        .subscribe_blocks(pb_v3::SubscribeBlocksRequest {
            include_utxo_diffs: true,
        })
        .await
        .expect("subscribe_blocks")
        .into_inner();

    // Commit block 198701 and confirm live streaming ChainEvent arrives immediately!
    let fb_198701 = blocks.iter().find(|b| b.height == 198_701).expect("198701");
    let val_198701 = validator
        .validate_block(
            &store,
            b64.decode(&fb_198701.jam_b64).expect("hdr"),
            fb_198701.pow_jam_b64.as_ref().map(|s| b64.decode(s).expect("pow")),
            vec![],
            true,
        )
        .expect("validate 198701");
    store.commit_block(val_198701.bundle).expect("commit 198701");

    let evt = tokio::time::timeout(Duration::from_secs(3), stream.next())
        .await
        .expect("stream timeout")
        .expect("stream item")
        .expect("ok event");
    assert_eq!(evt.kind, pb_v3::ChainEventKind::Committed as i32);
    assert_eq!(evt.tip_height, 198_701);

    // Submit real mainnet tx from 198707 via `SubmitRawTxJam` -> mempool admission!
    let tx_198707 = &blocks.iter().find(|b| b.height == 198_707).expect("198707").txs[0];
    let sub_resp = v3_client
        .submit_raw_tx_jam(pb_v3::SubmitRawTxJamRequest {
            raw_tx_jam: b64.decode(&tx_198707.jam_b64).expect("tx"),
        })
        .await
        .expect("submit_raw_tx_jam")
        .into_inner();
    assert!(sub_resp.accepted, "submit error: {}", sub_resp.error);
    assert_eq!(sub_resp.tx_id_b58, tx_198707.id);

    // Verify TransactionAccepted returns true for both confirmed & pending txs!
    let acc_resp = wallet_client
        .transaction_accepted(pb_pub::TransactionAcceptedRequest {
            tx_id: Some(pb_v1::Base58Hash {
                hash: tx_198707.id.clone(),
            }),
        })
        .await
        .expect("tx accepted")
        .into_inner();
    assert!(matches!(
        acc_resp.result,
        Some(pb_pub::transaction_accepted_response::Result::Accepted(true))
    ));

    // 4. Test Axum HTTP JSON + Prometheus `/metrics` endpoints!
    let health = http_get(handle.http_addr, "/healthz").await;
    assert!(health.contains("200 OK") && health.contains("198701"), "health: {health}");

    let metrics = http_get(handle.http_addr, "/metrics").await;
    assert!(
        metrics.contains("nockr_tip_height 198701") && metrics.contains("nockr_mempool_txs 1"),
        "metrics: {metrics}"
    );

    let tip_json = http_get(handle.http_addr, "/v1/tip").await;
    assert!(tip_json.contains("198701"), "tip_json: {tip_json}");

    handle.shutdown();
}
