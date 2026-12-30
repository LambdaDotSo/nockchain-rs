//! Live 2-node local QUIC v1 P2P integration test!
//!
//! Spins up Node A (seeded with real mainnet blocks `198699..198702` including AI-PoW Plonky3
//! certificates, ZK-PoW v5 STARK proofs, and a 277-input 3-of-4 multisig tx) and Node B
//! (completely empty storage), connects them over real local UDP QUIC v1, executes `/nock/sync/3`
//! Zstd range sync + full zero-trust PoW/tx validation, and tests `Inv`/`GetData` tx relay!

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use nockr_consensus::{BlockValidator, ValidationConfig};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_p2p::{spawn_p2p_node, P2pConfig};
use nockr_storage::{NockrStore, StorageConfig, StorageMode};
use serde::Deserialize;
use tempfile::tempdir;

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

#[tokio::test]
async fn two_node_local_quic_sync_real_mainnet_ai_and_zk_blocks_and_tx_inv_relay() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let blocks: Vec<FixtureBlock> =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("read fixture"))
            .expect("parse fixture");
    let b64 = base64::engine::general_purpose::STANDARD;

    // Shared AI-PoW disk setup cache so both nodes load Plonky3 setup in milliseconds!
    let shared_vk_dir = tempdir().expect("vk cache dir");

    // --- Node A (Seed) ---
    let dir_a = tempdir().expect("dir_a");
    let store_a = Arc::new(
        NockrStore::open(StorageConfig::new(dir_a.path()).with_mode(StorageMode::Archive))
            .expect("store_a"),
    );
    let validator_a = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: true,
            enforce_checkpoints: true,
            now_nockchain_secs: None,
            ai_pow_cache_dir: Some(shared_vk_dir.path().to_path_buf()),
            ..Default::default()
        })
        .expect("validator_a"),
    );
    let mempool_a = Arc::new(Mempool::new(MempoolConfig {
        require_live_utxos: false,
        ..Default::default()
    }));

    // Seed Node A with 4 consecutive real mainnet blocks: 198699 (AI), 198700 (AI+multisig), 198701 (ZK v5), 198702 (ZK v5)!
    for target_h in [198_699u64, 198_700, 198_701, 198_702] {
        let fb = blocks.iter().find(|b| b.height == target_h).expect("block");
        let hdr = b64.decode(&fb.jam_b64).expect("hdr");
        let pow = fb.pow_jam_b64.as_ref().map(|s| b64.decode(s).expect("pow"));
        let txs: Vec<Vec<u8>> = fb
            .txs
            .iter()
            .map(|t| b64.decode(&t.jam_b64).expect("tx"))
            .collect();
        let val = validator_a
            .validate_block(&store_a, hdr, pow, txs, true)
            .expect("seed validate");
        store_a.commit_block(val.bundle).expect("seed commit");
    }
    assert_eq!(store_a.tip().expect("tip_a").map(|(h, _)| h), Some(198_702));

    let node_a = spawn_p2p_node(
        P2pConfig {
            listen_addrs: vec!["/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma")],
            allow_bootstrap_anchor: true,
            ..Default::default()
        },
        Arc::clone(&store_a),
        Arc::clone(&validator_a),
        Arc::clone(&mempool_a),
    )
    .await
    .expect("spawn node_a");

    // --- Node B (Fresh Syncer) ---
    let dir_b = tempdir().expect("dir_b");
    let store_b = Arc::new(
        NockrStore::open(StorageConfig::new(dir_b.path()).with_mode(StorageMode::Archive))
            .expect("store_b"),
    );
    let validator_b = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: true,
            enforce_checkpoints: true,
            now_nockchain_secs: None,
            ai_pow_cache_dir: Some(shared_vk_dir.path().to_path_buf()),
            ..Default::default()
        })
        .expect("validator_b"),
    );
    let mempool_b = Arc::new(Mempool::new(MempoolConfig {
        require_live_utxos: false,
        ..Default::default()
    }));

    let node_b = spawn_p2p_node(
        P2pConfig {
            listen_addrs: vec!["/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma")],
            allow_bootstrap_anchor: true,
            ..Default::default()
        },
        Arc::clone(&store_b),
        Arc::clone(&validator_b),
        Arc::clone(&mempool_b),
    )
    .await
    .expect("spawn node_b");

    // Wait for Node A listen addr, dial over real QUIC v1, and wait for connection.
    let addr_a = node_a.listen_addrs().into_iter().next().expect("addr_a");
    let peer_a = node_a.local_peer_id();
    node_b.dial(addr_a).await.expect("dial node_a");

    for _ in 0..40 {
        if node_b.connected_peers().contains(&peer_a) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        node_b.connected_peers().contains(&peer_a),
        "Node B must connect to Node A over local UDP QUIC v1"
    );

    // Execute full `/nock/sync/3` Zstd range sync + REAL Plonky3 AI-PoW + REAL ZK-PoW v5 verification!
    let synced = node_b
        .sync_from_peer(peer_a, Some(198_699))
        .await
        .expect("sync_from_peer");
    assert_eq!(synced, 4, "Node B must sync and cryptographically verify all 4 blocks");
    assert_eq!(
        store_b.tip().expect("tip_b"),
        store_a.tip().expect("tip_a"),
        "Node B canonical tip must match Node A bit-for-bit!"
    );

    // Test Inv/GetData tx relay from Node A -> Node B using real mainnet tx from height 198707!
    let fb_198707 = blocks.iter().find(|b| b.height == 198_707).expect("198707");
    let tx_bytes = b64.decode(&fb_198707.txs[0].jam_b64).expect("tx_bytes");
    let entry = mempool_a
        .admit_raw_tx(tx_bytes, 198_707, None)
        .expect("admit on A");
    let delivered = node_a
        .relay_tx_inv_to_peer(node_b.local_peer_id(), entry.tx_id, entry.raw_jam_bytes.clone())
        .await
        .expect("relay_tx_inv");
    assert!(delivered, "Node B should request and admit announced tx");
    assert!(mempool_b.contains(&entry.tx_id), "Node B mempool must contain relayed tx");

    // Second Inv for same tx MUST return false (Node B does not request duplicate bytes!).
    let dup = node_a
        .relay_tx_inv_to_peer(node_b.local_peer_id(), entry.tx_id, entry.raw_jam_bytes)
        .await
        .expect("dup inv");
    assert!(!dup, "Inv/GetData must suppress duplicate tx transfer!");

    node_b.shutdown().await;
    node_a.shutdown().await;
}
