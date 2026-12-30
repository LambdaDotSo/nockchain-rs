#![forbid(unsafe_code)]

//! P2P interoperability and anti-DoS regression tests:
//! - CBOR response & request container budgets reject empty-string heap amplification bombs,
//!   tag-chain depth bombs, and stray break codes while STILL accepting full 64-block mainnet
//!   ranges with > 16,384 CBOR items (e.g. 64 blocks x 60 txs/block = 3,840 txs)
//! - `PeerScorer` IP abuse exclusion resists rotating-PeerId transport floods AND canonicalizes
//!   IPv4-mapped IPv6 (`::ffff:a.b.c.d`) into the native IPv4 bucket
//! - `PeerBook` preserves verified outbound dial addresses against untrusted `Identify` while
//!   allowing `record_seen_with_priority(..., true)` to promote validated listen addresses ahead
//!   of an inbound ephemeral source port.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use libp2p::{Multiaddr, PeerId};
use nockr_consensus::{
    is_plausible_parentless_zk_target, BlockValidator, ConsensusError, ValidationConfig,
};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_p2p::identity::PeerBook;
use nockr_p2p::mainnet_wire::{
    validate_cbor_request_budget, validate_cbor_response_budget, BatchResultItem,
    BatchResultStatus, BundledBlockWithTxs, BundledTxEnvelope, NockchainResponse, ResponseEnvelope,
};
use nockr_p2p::node::consensus_error_penalty;
use nockr_p2p::scoring::{PeerScorer, PeerScorerConfig, ScoreAction};
use nockr_p2p::{spawn_p2p_node, P2pConfig};
use nockr_primitives::constants::{GENESIS_TARGET_ATOM, MAX_TARGET_ATOM};
use nockr_storage::{NockrStore, StorageConfig, StorageMode};
use serde::Deserialize;
use serde_bytes::ByteBuf;
use tempfile::tempdir;

#[test]
fn cbor_budgets_reject_bombs_and_allow_large_legitimate_64_block_range() {
    // 1. Definite-length CBOR array of 100_000 empty strings (0x60): ~100 KB wire -> ~2.4 MB+ Vec<String>.
    let mut bomb = Vec::with_capacity(100_005);
    bomb.push(0x9a); // major 4 (array), 4-byte count
    bomb.extend_from_slice(&100_000u32.to_be_bytes());
    bomb.resize(bomb.len() + 100_000, 0x60);
    assert!(
        validate_cbor_response_budget(&bomb).is_err(),
        "100k-item empty-string CBOR array must be rejected before deserialization"
    );

    // 2. Indefinite-length CBOR array of 100_000 empty strings must also fail 4 MiB budget.
    let mut indef_bomb = Vec::with_capacity(100_002);
    indef_bomb.push(0x9f); // indefinite array
    indef_bomb.resize(1 + 100_000, 0x60);
    indef_bomb.push(0xff);
    assert!(
        validate_cbor_response_budget(&indef_bomb).is_err(),
        "indefinite empty-string CBOR bomb must be rejected"
    );

    // 3. Nested major-6 CBOR tag chain (depth 32 > 16) must fail depth budget.
    let mut tag_bomb = vec![0xc0u8; 32];
    tag_bomb.push(0x00);
    assert!(
        validate_cbor_response_budget(&tag_bomb).is_err(),
        "deep major-6 tag chain must fail depth budget"
    );

    // 4. Stray 0xff break code and invalid ai == 31 on integer must be rejected.
    assert!(validate_cbor_response_budget(&[0xff]).is_err());
    assert!(validate_cbor_response_budget(&[0x1f]).is_err());

    // 5. Inbound request CBOR budget must reject 5_000-item request bombs.
    let mut req_bomb = Vec::with_capacity(5_005);
    req_bomb.push(0x9a);
    req_bomb.extend_from_slice(&5_000u32.to_be_bytes());
    req_bomb.resize(req_bomb.len() + 5_000, 0x60);
    assert!(
        validate_cbor_request_budget(&req_bomb).is_err(),
        "5k-item CBOR request bomb must be rejected"
    );

    // 6. Legitimate large byte string (6 MiB) inside a small container must still pass.
    let mut ok = Vec::with_capacity(6 * 1024 * 1024 + 8);
    ok.push(0x81); // 1-element array
    ok.push(0x5a); // major 2 (byte string), 4-byte length
    ok.extend_from_slice(&(6u32 * 1024 * 1024).to_be_bytes());
    ok.resize(ok.len() + 6 * 1024 * 1024, 0xab);
    assert!(
        validate_cbor_response_budget(&ok).is_ok(),
        "legitimate 6 MiB raw payload inside small CBOR envelope must pass"
    );

    // 7. Legitimate 64-block mainnet range with 60 txs/block (3,840 txs -> ~19,900 CBOR items,
    //    well above 16,384) MUST PASS so high-tx mainnet blocks never stall range sync!
    let blocks: Vec<BundledBlockWithTxs> = (0..64u32)
        .map(|i| BundledBlockWithTxs {
            block_id: format!("blk-{i:04}"),
            block_message: ByteBuf::from(vec![0xaa; 64]),
            tx_envelopes: (0..60u32)
                .map(|j| BundledTxEnvelope {
                    tx_id: format!("tx-{i:04}-{j:03}"),
                    message: ByteBuf::from(vec![0xbb; 32]),
                })
                .collect(),
            unincluded_tx_ids: Vec::new(),
        })
        .collect();
    let resp = NockchainResponse::BatchResult {
        results: vec![BatchResultItem {
            item_id: 1,
            status: BatchResultStatus::Result,
            error: None,
            envelope: Some(ResponseEnvelope::heard_block_range_with_txs(blocks)),
        }],
    };
    let encoded = cbor4ii::serde::to_vec(Vec::new(), &resp).expect("encode cbor");
    assert!(
        validate_cbor_response_budget(&encoded).is_ok(),
        "legitimate 64-block range with 60 txs/block (>16,384 CBOR items) must pass budget"
    );
}

#[test]
fn peer_scorer_ip_abuse_excludes_rotating_peer_ids_and_ipv4_mapped_ipv6() {
    let scorer = PeerScorer::new(PeerScorerConfig::default());
    let ip_v4 = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 77));
    let ip_v6_mapped = IpAddr::V6(Ipv6Addr::new(0, 0, 0, 0, 0, 0xffff, 0xc633, 0x644d));
    assert!(!scorer.is_ip_banned(&ip_v4));
    assert!(!scorer.is_ip_banned(&ip_v6_mapped));
    assert!(scorer.try_add_ip_connection(ip_v4));
    assert_eq!(scorer.ip_connection_count(&ip_v6_mapped), 1);
    scorer.remove_ip_connection(ip_v6_mapped);
    assert_eq!(scorer.ip_connection_count(&ip_v4), 0);

    let mut banned = false;
    for i in 0..8 {
        let target = if i % 2 == 0 { ip_v4 } else { ip_v6_mapped };
        if scorer.record_ip_abuse(target) {
            banned = true;
        }
    }
    assert!(
        banned,
        "repeated IP transport abuse must trigger temporary IP exclusion"
    );
    assert!(scorer.is_ip_banned(&ip_v4));
    assert!(
        scorer.is_ip_banned(&ip_v6_mapped),
        "IPv4-mapped IPv6 must share the native IPv4 ban bucket"
    );
    assert!(
        !scorer.try_add_ip_connection(ip_v4),
        "excluded IP must be rejected even with a fresh PeerId"
    );
    assert!(
        !scorer.try_add_ip_connection(ip_v6_mapped),
        "excluded IPv4-mapped IPv6 must also be rejected"
    );
}

#[test]
fn peer_book_preserves_verified_primary_addr_and_promotes_inbound_listen_addr() {
    let mut book = PeerBook::default();
    let peer = PeerId::random();
    let trusted: Multiaddr = "/ip4/203.0.113.10/udp/33416/quic-v1".parse().expect("ma");
    let spoofed: Multiaddr = "/ip4/198.51.100.99/udp/33416/quic-v1".parse().expect("ma");

    // Default `record_seen` (promote_new = false) preserves verified outbound dial address at addrs[0].
    book.record_seen_with_priority(peer, &[trusted.clone()], Some("honest/1".into()), true);
    book.record_seen(peer, &[spoofed.clone()], Some("honest/1".into()));

    let (_, addrs) = book
        .dial_candidates(10)
        .into_iter()
        .find(|(p, _)| *p == peer)
        .expect("entry");
    assert_eq!(
        addrs.first(),
        Some(&trusted),
        "existing verified dial address must remain primary"
    );

    // For an inbound-first peer initially observed on an ephemeral source port, promoting the
    // validated listen address (`promote_new = true`) places the real listen port at `addrs[0]`.
    let inbound_peer = PeerId::random();
    let ephemeral: Multiaddr = "/ip4/203.0.113.20/udp/54321/quic-v1".parse().expect("ma");
    let listen: Multiaddr = "/ip4/203.0.113.20/udp/33416/quic-v1".parse().expect("ma");
    book.record_seen(inbound_peer, &[ephemeral], None);
    book.record_seen_with_priority(inbound_peer, &[listen.clone()], Some("nockr/1".into()), true);
    let (_, inbound_addrs) = book
        .dial_candidates(10)
        .into_iter()
        .find(|(p, _)| *p == inbound_peer)
        .expect("inbound entry");
    assert_eq!(
        inbound_addrs.first(),
        Some(&listen),
        "validated listen addr must promote ahead of ephemeral inbound source port"
    );
}

#[test]
fn consensus_error_penalty_exempts_ai_setup_fault_and_bounds_timestamp_skew() {
    assert_eq!(
        consensus_error_penalty(&ConsensusError::AiPowSetupFault("local gpu oom".into())),
        None,
        "local AI-PoW setup/runtime fault must never penalize honest peers"
    );
    assert_eq!(
        consensus_error_penalty(&ConsensusError::InvalidTimestamp {
            timestamp: 100,
            mtp: 90,
            max_allowed: 95,
        }),
        Some(ScoreAction::MalformedFrame),
        "mild timestamp skew must use bounded MalformedFrame penalty, not instant -100 ban"
    );
    assert_eq!(
        consensus_error_penalty(&ConsensusError::InvalidZkPow {
            height: 10,
            reason: "bad stark".into(),
        }),
        Some(ScoreAction::InvalidPow)
    );
}

#[test]
fn parentless_zk_target_plausibility_rejects_trivial_max_target_and_allows_bounded_drift() {
    // 1. Empty store (no local ref): GENESIS_TARGET_ATOM accepted, MAX_TARGET_ATOM rejected.
    assert!(is_plausible_parentless_zk_target(
        &GENESIS_TARGET_ATOM,
        None
    ));
    assert!(
        !is_plausible_parentless_zk_target(&MAX_TARGET_ATOM, None),
        "trivial MAX_TARGET_ATOM parentless ZK header must be rejected"
    );
    let zero_target = &*GENESIS_TARGET_ATOM - &*GENESIS_TARGET_ATOM;
    assert!(!is_plausible_parentless_zk_target(&zero_target, None));

    // 2. Synced tip with live reference target (~MAX_TARGET_ATOM >> 45):
    //    allows up to 2^10 (1024x) easing (~5 days zero blocks), rejects 2^11 easing.
    let live_ref = &*MAX_TARGET_ATOM >> 45usize;
    assert!(is_plausible_parentless_zk_target(
        &(&live_ref << 10usize),
        Some(&live_ref)
    ));
    assert!(
        !is_plausible_parentless_zk_target(&(&live_ref << 11usize), Some(&live_ref)),
        "parentless ZK target > 1024x easier than local reference must be rejected"
    );
    assert!(!is_plausible_parentless_zk_target(
        &MAX_TARGET_ATOM,
        Some(&live_ref)
    ));
}

#[tokio::test]
async fn broadcast_block_strips_inline_pow_so_push_block_peers_accept_without_penalty() {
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

    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let blocks: Vec<FixtureBlock> =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("read fixture"))
            .expect("parse fixture");
    let b64 = base64::engine::general_purpose::STANDARD;

    let b198700 = blocks.iter().find(|b| b.height == 198_700).expect("198700");
    let b198701 = blocks.iter().find(|b| b.height == 198_701).expect("198701");

    let dir_a = tempdir().expect("dir_a");
    let dir_b = tempdir().expect("dir_b");
    let store_a = Arc::new(
        NockrStore::open(StorageConfig::new(dir_a.path()).with_mode(StorageMode::Archive))
            .expect("store_a"),
    );
    let store_b = Arc::new(
        NockrStore::open(StorageConfig::new(dir_b.path()).with_mode(StorageMode::Archive))
            .expect("store_b"),
    );
    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: false,
            enforce_future_timestamp: false,
            ..Default::default()
        })
        .expect("validator"),
    );

    // Seed both nodes at identical parent block 198_700.
    for store in [&store_a, &store_b] {
        let hdr = b64.decode(&b198700.jam_b64).expect("hdr0");
        let pow = b198700
            .pow_jam_b64
            .as_ref()
            .map(|s| b64.decode(s).expect("pow0"));
        let txs: Vec<Vec<u8>> = b198700
            .txs
            .iter()
            .map(|t| b64.decode(&t.jam_b64).expect("tx0"))
            .collect();
        let val = validator
            .validate_block(store, hdr, pow, txs, true)
            .expect("validate 198700");
        store.commit_block(val.bundle).expect("commit 198700");
    }

    let node_a = spawn_p2p_node(
        P2pConfig {
            listen_addrs: vec!["/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma")],
            allow_bootstrap_anchor: true,
            ..Default::default()
        },
        Arc::clone(&store_a),
        Arc::clone(&validator),
        Arc::new(Mempool::new(MempoolConfig::default())),
    )
    .await
    .expect("node_a");
    let node_b = spawn_p2p_node(
        P2pConfig {
            listen_addrs: vec!["/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma")],
            allow_bootstrap_anchor: true,
            ..Default::default()
        },
        Arc::clone(&store_b),
        Arc::clone(&validator),
        Arc::new(Mempool::new(MempoolConfig::default())),
    )
    .await
    .expect("node_b");

    let addr_b = node_b.listen_addrs().into_iter().next().expect("addr_b");
    node_a.dial(addr_b).await.expect("dial b");
    for _ in 0..50 {
        if !node_a.connected_peers().is_empty() && !node_b.connected_peers().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Deliberately pass BOTH an inline-PoW header jam AND `Some(pow_jam)` into `broadcast_block`
    // (the exact regression pattern from `MiningCoordinator`), and verify Node B commits block
    // 198_701 cleanly with zero `MalformedFrame` penalty on Node A!
    let hdr1 = b64.decode(&b198701.jam_b64).expect("hdr1");
    let pow1 = b198701
        .pow_jam_b64
        .as_ref()
        .map(|s| b64.decode(s).expect("pow1"));
    let txs1: Vec<Vec<u8>> = b198701
        .txs
        .iter()
        .map(|t| b64.decode(&t.jam_b64).expect("tx1"))
        .collect();
    let full_heard = nockr_p2p::mainnet_wire::encode_heard_block_with_pow_message(
        &hdr1,
        pow1.as_deref(),
    )
    .expect("encode full heard");
    let full_page_with_inline_pow =
        nockr_p2p::mainnet_wire::decode_heard_block_message(&full_heard)
            .expect("decode full heard")
            .page_jam;

    node_a
        .broadcast_block(full_page_with_inline_pow, pow1, txs1)
        .await
        .expect("broadcast_block must normalize WireBlock cleanly");

    let mut synced = false;
    for _ in 0..80 {
        if store_b.tip().expect("tip_b").map(|(h, _)| h) == Some(198_701) {
            synced = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(synced, "Node B must accept broadcast block 198_701");
    assert!(
        !node_b.scorer().is_banned(&node_a.local_peer_id()),
        "Node A must NOT be penalized or banned after broadcast_block"
    );

    node_a.shutdown().await;
    node_b.shutdown().await;
}
