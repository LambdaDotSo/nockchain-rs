//! Comprehensive local QUIC v1 loopback integration tests for:
//! 1. Persistent Ed25519 P2P identity (`p2p_identity.key` with `0o600` perms) & atomic `peers.json`
//! 2. Full inbound legacy `/nockchain-2-req-res` seeding (`BlockByHeight`, `BlockRangeWithTxs`, `TxById`, `Elders`)
//! 3. Live two-node `%heard-block` tip-following gossip & clean `follow_tip` shutdown
//! 4. Automatic heavier-fork P2P reorg & invalid fork rejection (both mid-reorg rollback and stateless reject)

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use futures::{AsyncRead, AsyncWrite, StreamExt};
use libp2p::request_response::{
    self, Event as RrEvent, Message as RrMessage, ProtocolSupport,
};
use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
use libp2p::swarm::{NetworkBehaviour, SwarmEvent};
use libp2p::{identify, ping, Multiaddr, PeerId, StreamProtocol, SwarmBuilder};
use nockr_consensus::asert::{expected_legacy_epoch_counter, push_recent_timestamp};
use nockr_consensus::mining::encode_page_jam;
use nockr_consensus::validator::current_nockchain_secs;
use nockr_consensus::{block_work_at, BlockValidator, ValidationConfig};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_p2p::mainnet_wire::{
    decode_mainnet_request_message, encode_block_by_height_req, encode_block_range_with_txs_req,
    encode_heard_block_with_pow_message, encode_heard_tx_message,
};
use nockr_p2p::node::{MAX_CONCURRENT_INBOUND_REQUESTS, MAX_CONCURRENT_RR_STREAMS};
use nockr_p2p::protocol::INBOUND_READ_BODY_TIMEOUT;
use nockr_p2p::{
    spawn_p2p_node, BatchErrorClass, BatchRequestItem, BatchResultItem, BatchResultStatus,
    BundledBlockWithTxs, DecodedMainnetRequest, EnvelopeKind, MainnetCborCodec, MainnetSyncOptions,
    NockchainRequest, NockchainResponse, P2pConfig, P2pHandle, PeerBook, PeerScorer,
    PeerScorerConfig, ResponseEnvelope, ScoreAction, SyncRequest, SyncResponse, WireBlock,
    ZstdSyncCodec, IDENTITY_KEY_FILENAME, LEGACY_IDENTIFY_PROTOCOL, MAINNET_MAX_RANGE_LEN,
    MAINNET_REQ_RES_PROTOCOL, NOCKR_SYNC_PROTOCOL, PEER_BOOK_FILENAME,
};
use nockr_primitives::belt::Belt;
use nockr_primitives::block::{CoinbaseSplit, Page, PuzzleKind};
use nockr_primitives::cheetah::sign_affine;
use nockr_primitives::constants::block_emission_nicks;
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    hash_cheetah_pubkey, BigNum, LockMerkleProof, LockPrimitive, MerkleProof, Note, NoteData,
    NoteName, NoteV1, PkhSigEntry, RawTx, RawTxV1, SeedV1, Source, SpendCondition, SpendV1,
    ValidatedTxV1, Witness,
};
use nockr_primitives::zoon::{OrderedKey, ZTree};
use nockr_storage::{
    BlockBundle, ExExNotification, NockrStore, PuzzleAsertRecord, StorageConfig, StorageMode,
    StoredHeader, StoredUtxo,
};
use serde::Deserialize;
use serde_bytes::ByteBuf;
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

fn load_golden_blocks() -> Vec<FixtureBlock> {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let raw = std::fs::read_to_string(&fixture_path).expect("read golden_blocks.json");
    serde_json::from_str(&raw).expect("parse golden_blocks.json")
}

fn decode_fixture_block(fb: &FixtureBlock) -> (Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>) {
    let b64 = base64::engine::general_purpose::STANDARD;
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
    (hdr, pow, txs)
}

fn make_test_validator(verify_pow: bool, enforce_checkpoints: bool) -> Arc<BlockValidator> {
    Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow,
            enforce_checkpoints,
            now_nockchain_secs: None,
            ai_pow_cache_dir: None,
            ai_verify_concurrency: 1,
            ..Default::default()
        })
        .expect("BlockValidator::new"),
    )
}

fn make_test_mempool() -> Arc<Mempool> {
    Arc::new(Mempool::new(MempoolConfig {
        require_live_utxos: false,
        ..Default::default()
    }))
}

fn make_local_config(
    data_dir: Option<PathBuf>,
    allow_bootstrap_anchor: bool,
) -> P2pConfig {
    P2pConfig {
        listen_addrs: vec!["/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma")],
        bootnodes: Vec::new(),
        allow_bootstrap_anchor,
        data_dir,
        ..Default::default()
    }
}

async fn wait_for_connected(node: &P2pHandle, peer: PeerId) {
    for _ in 0..80 {
        if node.connected_peers().contains(&peer) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for connection to {peer}");
}

async fn wait_for_mainnet_identified(node: &P2pHandle, peer: PeerId) {
    for _ in 0..80 {
        if node.mainnet_peers().contains(&peer) && node.connected_peers().contains(&peer) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for Identify on {peer}");
}

async fn wait_for_tip(store: &NockrStore, expected_height: u64, expected_digest: Digest) -> bool {
    for _ in 0..120 {
        if let Ok(Some((h, d))) = store.tip() {
            if h == expected_height && d == expected_digest {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

/// Canonicalize any raw/validated tx jam via `NounArena` cue + canonical `jam` so byte-equality
/// comparisons are independent of legacy `ValidatedTxV1` wrappers or backreference ordering.
fn canonicalize_tx_jam(raw_jam: &[u8]) -> (Digest, Vec<u8>) {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, raw_jam, CueBudget::DEFAULT_WIRE, true).expect("cue tx");
    let (tx_id, canon_node) = if let Ok((vtx, raw_id)) = ValidatedTxV1::decode_noun(&arena, root) {
        (vtx.raw_tx.id, raw_id)
    } else {
        let raw = RawTx::decode_noun(&arena, root).expect("decode RawTx");
        assert_eq!(raw.compute_id().expect("compute_id"), raw.id());
        (raw.id(), root)
    };
    let canon = jam(&arena, canon_node).expect("canonical re-jam").bytes;
    (tx_id, canon)
}

/// Build a self-consistent synthetic genesis block (height 0, `pow = None`) from a mainnet template.
fn build_synthetic_genesis(mainnet_g0: &Page) -> (Page, Vec<u8>) {
    let mut page = mainnet_g0.clone();
    page.pow = None;
    page.digest = page.compute_digest().expect("genesis compute_digest");
    let jam_bytes = page
        .encode_header_without_pow_jam()
        .expect("encode genesis jam");
    (page, jam_bytes)
}

/// Build a consensus-valid synthetic v0 child block on top of `parent` (for `verify_pow = false`).
fn build_synthetic_v0_child(
    parent: &Page,
    coinbase_template: &CoinbaseSplit,
    branch_tag: u64,
    ts_delta: u64,
) -> (Page, Vec<u8>) {
    let height = parent.height + 1;
    let emission = block_emission_nicks(height);
    let coinbase = match coinbase_template {
        CoinbaseSplit::V0(entries) => {
            let lock = entries[0].0.clone();
            CoinbaseSplit::V0(vec![(lock, emission)])
        }
        CoinbaseSplit::V1(_) => panic!("expected v0 coinbase template"),
    };
    let target = parent.target.clone();
    let work = &parent.accumulated_work.0 + &block_work_at(height, PuzzleKind::Zk, &target.0);
    let mut page = Page {
        version: 0,
        digest: Digest::ZERO,
        pow: None,
        parent: parent.digest,
        tx_ids: Vec::new(),
        coinbase,
        timestamp: parent.timestamp + ts_delta,
        epoch_counter: parent.epoch_counter + 1,
        target,
        accumulated_work: BigNum(work),
        height,
        msg: vec![Belt::from_reduced(branch_tag)],
    };
    page.digest = page.compute_digest().expect("compute_digest");
    let jam = page
        .encode_header_without_pow_jam()
        .expect("encode_header_without_pow_jam");
    (page, jam)
}

#[tokio::test]
async fn persistent_identity_and_peer_book_survive_restart() {
    let data_dir_a = tempdir().expect("data_dir_a");
    let db_dir_a = tempdir().expect("db_dir_a");
    let db_dir_b = tempdir().expect("db_dir_b");

    let store_a = Arc::new(
        NockrStore::open(StorageConfig::new(db_dir_a.path()).with_mode(StorageMode::Archive))
            .expect("store_a"),
    );
    let store_b = Arc::new(
        NockrStore::open(StorageConfig::new(db_dir_b.path()).with_mode(StorageMode::Archive))
            .expect("store_b"),
    );
    let validator = make_test_validator(false, false);

    // 1. Spawn Node A with `data_dir` and verify Ed25519 key file + 0o600 permissions.
    let node_a = spawn_p2p_node(
        make_local_config(Some(data_dir_a.path().to_path_buf()), true),
        Arc::clone(&store_a),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn node_a");
    let peer_a_initial = node_a.local_peer_id();

    let key_path = data_dir_a.path().join(IDENTITY_KEY_FILENAME);
    assert!(key_path.exists(), "p2p_identity.key must be created");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&key_path)
            .expect("key metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "p2p_identity.key must have 0600 permissions");
    }

    // 2. Spawn Node B and connect Node A -> Node B so Node A records Node B's listen addr + Identify.
    let node_b = spawn_p2p_node(
        make_local_config(None, true),
        Arc::clone(&store_b),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn node_b");
    let peer_b = node_b.local_peer_id();
    let addr_b = node_b.listen_addrs().into_iter().next().expect("addr_b");

    node_a.dial(addr_b).await.expect("dial node_b");
    wait_for_mainnet_identified(&node_a, peer_b).await;

    // Wait for Identify to populate Node B's agent_version in Node A's PeerBook.
    for _ in 0..40 {
        let snap = node_a.peer_book_snapshot();
        if snap
            .iter()
            .any(|p| p.peer_id == peer_b.to_string() && p.agent_version.is_some() && !p.addrs.is_empty())
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 3. Gracefully shut down Node A -> flushes `peers.json` atomically before returning!
    node_a.shutdown().await;

    let peers_path = data_dir_a.path().join(PEER_BOOK_FILENAME);
    assert!(peers_path.exists(), "peers.json must be flushed on shutdown");
    let persisted = PeerBook::load(&peers_path).expect("load peers.json");
    assert!(
        persisted.contains(&peer_b),
        "peers.json must contain Node B"
    );

    // 4. Restart Node A with the SAME `data_dir` and NO bootnodes.
    let node_a_restarted = spawn_p2p_node(
        make_local_config(Some(data_dir_a.path().to_path_buf()), true),
        Arc::clone(&store_a),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("restart node_a");

    assert_eq!(
        node_a_restarted.local_peer_id(),
        peer_a_initial,
        "restarted node MUST preserve exact Ed25519 PeerId"
    );
    assert!(
        node_a_restarted
            .peer_book_snapshot()
            .iter()
            .any(|p| p.peer_id == peer_b.to_string()),
        "restarted node MUST reload persisted PeerBook"
    );

    // Node A should automatically redial Node B from `peers.json` without any bootnodes!
    wait_for_connected(&node_a_restarted, peer_b).await;

    node_a_restarted.shutdown().await;
    node_b.shutdown().await;
}

#[tokio::test]
async fn inbound_legacy_req_res_seeding() {
    let blocks = load_golden_blocks();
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
    let validator = make_test_validator(false, true);
    let mempool_a = make_test_mempool();
    let mempool_b = make_test_mempool();

    // Seed Node A with real mainnet blocks 198699..=198702 (198700 contains a real 277-input multisig tx!).
    let mut expected_digests = Vec::new();
    let mut expected_198700_tx_bytes = Vec::new();
    for target_h in [198_699u64, 198_700, 198_701, 198_702] {
        let fb = blocks.iter().find(|b| b.height == target_h).expect("fixture block");
        let (hdr, pow, txs) = decode_fixture_block(fb);
        if target_h == 198_700 {
            expected_198700_tx_bytes = txs[0].clone();
        }
        let val = validator
            .validate_block(&store_a, hdr, pow, txs, true)
            .expect("validate fixture block");
        expected_digests.push(val.bundle.header.digest);
        store_a.commit_block(val.bundle).expect("commit fixture block");
    }
    let block_198700_tx_id = store_a
        .get_header_by_height(198_700)
        .expect("hdr 198700")
        .expect("present")
        .tx_ids[0];

    // Also admit a real mainnet mempool transaction (from height 198707) into Node A's Mempool.
    let fb_198707 = blocks.iter().find(|b| b.height == 198_707).expect("198707");
    let (_, _, txs_198707) = decode_fixture_block(fb_198707);
    let mempool_entry = mempool_a
        .admit_raw_tx(txs_198707[0].clone(), 198_707, None)
        .expect("admit mempool tx on A");

    let node_a = spawn_p2p_node(
        make_local_config(None, true),
        Arc::clone(&store_a),
        Arc::clone(&validator),
        Arc::clone(&mempool_a),
    )
    .await
    .expect("spawn node_a");
    let node_b = spawn_p2p_node(
        make_local_config(None, true),
        Arc::clone(&store_b),
        Arc::clone(&validator),
        Arc::clone(&mempool_b),
    )
    .await
    .expect("spawn node_b");

    let peer_a = node_a.local_peer_id();
    let peer_b = node_b.local_peer_id();
    let addr_a = node_a.listen_addrs().into_iter().next().expect("addr_a");
    node_b.dial(addr_a).await.expect("dial A");
    wait_for_mainnet_identified(&node_b, peer_a).await;

    // 1. `BlockByHeight`: verify header + re-embedded PoW + digest match bit-for-bit!
    let blk_198700 = node_b
        .mainnet_fetch_block_by_height(peer_a, 198_700)
        .await
        .expect("fetch BlockByHeight")
        .expect("height 198700 must exist");
    assert_eq!(blk_198700.height, 198_700);
    assert_eq!(blk_198700.digest, expected_digests[1]);
    assert_eq!(blk_198700.tx_ids, vec![block_198700_tx_id]);
    let decoded_page = Page::decode_jam(&blk_198700.page_jam).expect("decode served page");
    assert!(
        decoded_page.pow.is_some(),
        "served legacy page MUST re-embed PoW artifact from proofs.seg"
    );
    assert_eq!(
        decoded_page.compute_digest().expect("recompute digest"),
        expected_digests[1],
        "re-embedded page digest MUST match canonical block_id"
    );
    assert!(
        node_b
            .mainnet_fetch_block_by_height(peer_a, 999_999)
            .await
            .expect("missing height")
            .is_none(),
        "unknown height must return NotFound"
    );

    // 2. `BlockRangeWithTxs`: verify all 4 blocks + bundled tx bytes!
    let (range_blocks, wire_bytes) = node_b
        .mainnet_fetch_block_range(peer_a, 198_699, 4)
        .await
        .expect("fetch BlockRangeWithTxs");
    assert!(wire_bytes > 0);
    assert_eq!(range_blocks.len(), 4);
    for (idx, wb) in range_blocks.iter().enumerate() {
        assert_eq!(wb.height, 198_699 + idx as u64);
        assert_eq!(wb.digest, expected_digests[idx]);
    }
    assert_eq!(range_blocks[1].raw_txs_jam.len(), 1);
    let (served_range_tx_id, served_range_tx_canon) =
        canonicalize_tx_jam(&range_blocks[1].raw_txs_jam[0]);
    let (expected_tx_id, expected_tx_canon) = canonicalize_tx_jam(&expected_198700_tx_bytes);
    assert_eq!(served_range_tx_id, block_198700_tx_id);
    assert_eq!(served_range_tx_id, expected_tx_id);
    assert_eq!(served_range_tx_canon, expected_tx_canon);

    // 3. `TxById`: verify lookup from BOTH Mempool AND NockrStore!
    let served_mempool_tx = node_b
        .mainnet_fetch_tx_by_id(peer_a, mempool_entry.tx_id)
        .await
        .expect("fetch mempool tx")
        .expect("mempool tx must be found");
    let (mem_id, mem_canon) = canonicalize_tx_jam(&served_mempool_tx);
    let (_, expected_mem_canon) = canonicalize_tx_jam(&mempool_entry.raw_jam_bytes);
    assert_eq!(mem_id, mempool_entry.tx_id);
    assert_eq!(mem_canon, expected_mem_canon);

    let served_stored_tx = node_b
        .mainnet_fetch_tx_by_id(peer_a, block_198700_tx_id)
        .await
        .expect("fetch stored tx")
        .expect("committed block tx must be found");
    let (stored_id, stored_canon) = canonicalize_tx_jam(&served_stored_tx);
    assert_eq!(stored_id, block_198700_tx_id);
    assert_eq!(stored_canon, expected_tx_canon);

    assert!(
        node_b
            .mainnet_fetch_tx_by_id(
                peer_a,
                Digest::from_u64s([7, 7, 7, 7, 7]).expect("valid digest")
            )
            .await
            .expect("missing tx")
            .is_none()
    );

    // 4. `Elders`: with only 4 blocks above a non-zero anchor (oldest_height = 198_699 > 0),
    //    `nockchain` (`inner.hoon:1355-1367`) bans any peer returning `< 24` parent hashes above
    //    height 0, so `nockchain-rs` MUST return `NotFound` (`None`) instead of a short elders list.
    assert!(
        node_b
            .mainnet_fetch_elders(peer_a, expected_digests[3])
            .await
            .expect("fetch Elders")
            .is_none(),
        "anchor-truncated elders (< 24 above height 0) must return NotFound to avoid %liar-peer ban"
    );
    assert!(
        node_b
            .mainnet_fetch_elders(peer_a, Digest::ZERO)
            .await
            .expect("fetch tip Elders")
            .is_none()
    );

    // 5. Malformed request item must return Decode error and penalize peer score!
    let score_before = node_a.scorer().score(&peer_b);
    let bad_res = node_b
        .mainnet_send_batch(
            peer_a,
            vec![BatchRequestItem {
                item_id: 77,
                message: ByteBuf::from(vec![0xff, 0xee, 0xdd]),
            }],
        )
        .await
        .expect("send malformed item");
    assert_eq!(bad_res.len(), 1);
    assert_eq!(bad_res[0].status, BatchResultStatus::Error);
    assert_eq!(bad_res[0].error, Some(BatchErrorClass::Decode));
    assert!(
        node_a.scorer().score(&peer_b) < score_before,
        "malformed request item must decrement peer score"
    );

    node_b.shutdown().await;
    node_a.shutdown().await;
}

#[tokio::test]
async fn live_two_node_tip_follow_gossip() {
    let blocks = load_golden_blocks();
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
    // Validate real mainnet blocks 198699..=198701 (198700 includes a real 277-input multisig tx,
    // which Node B must chase live via `/nockchain-2-req-res` `TxById` after receiving `%heard-block`!).
    let validator = make_test_validator(false, true);

    let (b699_hdr, b699_pow, b699_txs) =
        decode_fixture_block(blocks.iter().find(|b| b.height == 198_699).expect("198699"));
    let (b700_hdr, b700_pow, b700_txs) =
        decode_fixture_block(blocks.iter().find(|b| b.height == 198_700).expect("198700"));
    let (b701_hdr, b701_pow, b701_txs) =
        decode_fixture_block(blocks.iter().find(|b| b.height == 198_701).expect("198701"));

    // Both Node A and Node B start at shared real mainnet anchor block 198_699.
    let val_699_a = validator
        .validate_block(&store_a, b699_hdr.clone(), b699_pow.clone(), b699_txs.clone(), true)
        .expect("validate 198699 on A");
    store_a.commit_block(val_699_a.bundle).expect("commit 198699 on A");

    let val_699_b = validator
        .validate_block(&store_b, b699_hdr, b699_pow, b699_txs, true)
        .expect("validate 198699 on B");
    store_b.commit_block(val_699_b.bundle).expect("commit 198699 on B");

    let mempool_a = make_test_mempool();
    let mempool_b = make_test_mempool();
    let node_a = spawn_p2p_node(
        make_local_config(None, true),
        Arc::clone(&store_a),
        Arc::clone(&validator),
        Arc::clone(&mempool_a),
    )
    .await
    .expect("spawn node_a");
    let node_b = spawn_p2p_node(
        make_local_config(None, true),
        Arc::clone(&store_b),
        Arc::clone(&validator),
        Arc::clone(&mempool_b),
    )
    .await
    .expect("spawn node_b");

    let peer_a = node_a.local_peer_id();
    let peer_b = node_b.local_peer_id();
    let addr_a = node_a.listen_addrs().into_iter().next().expect("addr_a");
    node_b.dial(addr_a).await.expect("dial A");
    wait_for_mainnet_identified(&node_b, peer_a).await;
    wait_for_mainnet_identified(&node_a, peer_b).await;

    // Node A commits real mainnet block 198_700 (with its 277-input multisig tx!) and broadcasts it!
    let val_700 = validator
        .validate_block(&store_a, b700_hdr.clone(), b700_pow.clone(), b700_txs.clone(), true)
        .expect("validate 198700 on A");
    let b700_digest = val_700.bundle.header.digest;
    store_a.commit_block(val_700.bundle).expect("commit 198700 on A");
    node_a
        .broadcast_block(b700_hdr, b700_pow, b700_txs)
        .await
        .expect("broadcast block 198700");

    assert!(
        wait_for_tip(&store_b, 198_700, b700_digest).await,
        "Node B must automatically fetch missing tx, validate, and commit live gossiped block 198700"
    );

    // Start `sync_from_mainnet` in live `follow_tip` mode on Node B, then broadcast block 198_701!
    let node_b_sync = node_b.clone();
    let follow_task = tokio::spawn(async move {
        node_b_sync
            .sync_from_mainnet(MainnetSyncOptions {
                start_height: None,
                max_blocks: None,
                batch_size: 8,
                peer_wait_timeout: Duration::from_secs(5),
                follow_tip: true,
            })
            .await
    });

    // Give sync loop a moment to enter the live follow-tip select loop.
    tokio::time::sleep(Duration::from_millis(700)).await;

    let val_701 = validator
        .validate_block(&store_a, b701_hdr.clone(), b701_pow.clone(), b701_txs.clone(), true)
        .expect("validate 198701 on A");
    let b701_digest = val_701.bundle.header.digest;
    store_a.commit_block(val_701.bundle).expect("commit 198701 on A");
    node_a
        .broadcast_block(b701_hdr, b701_pow, b701_txs)
        .await
        .expect("broadcast block 198701");

    assert!(
        wait_for_tip(&store_b, 198_701, b701_digest).await,
        "Node B must automatically follow block 198701 in real time"
    );
    assert_eq!(store_b.tip().expect("tip_b"), store_a.tip().expect("tip_a"));

    // Also prove live `%heard-tx` AuthenticatedGossip admission on Node B!
    let fb_198707 = blocks.iter().find(|b| b.height == 198_707).expect("198707");
    let (_, _, txs_198707) = decode_fixture_block(fb_198707);
    let (gossip_tx_id, _) = canonicalize_tx_jam(&txs_198707[0]);
    let heard_tx_msg = encode_heard_tx_message(&txs_198707[0])
        .expect("encode heard-tx")
        .into_vec();
    let tx_acked = node_a
        .mainnet_send_gossip(peer_b, heard_tx_msg)
        .await
        .expect("send heard-tx gossip");
    assert!(tx_acked, "Node B must ack EquiX-signed %heard-tx gossip");
    let mut tx_admitted = false;
    for _ in 0..80 {
        if mempool_b.contains(&gossip_tx_id) {
            tx_admitted = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        tx_admitted,
        "Node B must validate and admit live %heard-tx gossip into Mempool"
    );

    // Shutting down Node B MUST cleanly terminate `sync_from_mainnet` follow-tip loop!
    node_b.shutdown().await;
    let follow_report = tokio::time::timeout(Duration::from_secs(5), follow_task)
        .await
        .expect("follow_tip loop must exit promptly on shutdown")
        .expect("follow_tip task join")
        .expect("follow_tip returned Ok");
    assert_eq!(follow_report.end_height, 198_701);

    node_a.shutdown().await;
}

#[tokio::test]
async fn automatic_heavier_fork_reorg_and_invalid_fork_rejection() {
    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let (b1_tpl_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 1).expect("h1"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode mainnet g0 template");
    let (genesis_page, g_hdr) = build_synthetic_genesis(&mainnet_g0);
    let b1_tpl_page = Page::decode_jam(&b1_tpl_hdr).expect("decode b1 template");
    let cb_template = b1_tpl_page.coinbase;

    // Build deterministic competing branches off shared genesis (height 0):
    // - Branch A (on Node B): height 1 (work = W_0 + W_blk)
    // - Branch B (on Node A): heights 1..=2 (work = W_0 + 2 * W_blk > Branch A!)
    // - Invalid Branch C (on Node C): valid C1, C2 + statefully INVALID C3 (inflated work / bad target)
    // - Invalid Block D (on Node D): statelessly INVALID D1 (bogus coinbase + inflated work)
    let (a1_page, a1_jam) = build_synthetic_v0_child(&genesis_page, &cb_template, 101, 60);
    let (b1_page, b1_jam) = build_synthetic_v0_child(&genesis_page, &cb_template, 201, 65);
    let (b2_page, b2_jam) = build_synthetic_v0_child(&b1_page, &cb_template, 202, 65);
    assert_ne!(a1_page.digest, b1_page.digest);
    assert!(b2_page.accumulated_work.0 > a1_page.accumulated_work.0);

    let validator = make_test_validator(false, false);

    let dir_a = tempdir().expect("dir_a");
    let dir_b = tempdir().expect("dir_b");
    let dir_c = tempdir().expect("dir_c");
    let dir_d = tempdir().expect("dir_d");

    let store_a = Arc::new(
        NockrStore::open(StorageConfig::new(dir_a.path()).with_mode(StorageMode::Archive))
            .expect("store_a"),
    );
    let store_b = Arc::new(
        NockrStore::open(StorageConfig::new(dir_b.path()).with_mode(StorageMode::Archive))
            .expect("store_b"),
    );
    let store_c = Arc::new(
        NockrStore::open(StorageConfig::new(dir_c.path()).with_mode(StorageMode::Archive))
            .expect("store_c"),
    );
    let store_d = Arc::new(
        NockrStore::open(StorageConfig::new(dir_d.path()).with_mode(StorageMode::Archive))
            .expect("store_d"),
    );

    // Seed genesis onto all 4 stores.
    for st in [&store_a, &store_b, &store_c, &store_d] {
        let vg = validator
            .validate_block(st, g_hdr.clone(), None, Vec::new(), false)
            .expect("genesis validate");
        st.commit_block(vg.bundle).expect("genesis commit");
    }

    // Node B commits Branch A (height 1).
    let va1 = validator
        .validate_block(&store_b, a1_jam, None, Vec::new(), false)
        .expect("validate A1");
    store_b.commit_block(va1.bundle).expect("commit A1");
    assert_eq!(store_b.tip().expect("tip_b"), Some((1, a1_page.digest)));

    // Node A commits heavier Branch B (heights 1..=2).
    let vb1 = validator
        .validate_block(&store_a, b1_jam, None, Vec::new(), false)
        .expect("validate B1");
    store_a.commit_block(vb1.bundle).expect("commit B1");
    let vb2 = validator
        .validate_block(&store_a, b2_jam.clone(), None, Vec::new(), false)
        .expect("validate B2");
    store_a.commit_block(vb2.bundle).expect("commit B2");
    assert_eq!(store_a.tip().expect("tip_a"), Some((2, b2_page.digest)));

    let node_a = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_a),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn node_a");
    let node_b = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_b),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn node_b");

    let peer_a = node_a.local_peer_id();
    let peer_b = node_b.local_peer_id();
    let addr_b = node_b.listen_addrs().into_iter().next().expect("addr_b");
    node_a.dial(addr_b.clone()).await.expect("dial B from A");
    wait_for_mainnet_identified(&node_a, peer_b).await;
    wait_for_mainnet_identified(&node_b, peer_a).await;

    // --- PART 1: Valid heavier competing fork -> Automatic P2P Reorg! ---
    // Node A announces ONLY B2 (tip of Branch B); Node B must automatically discover
    // common_ancestor = 0 via Elders, fetch B1, revert A1, commit [B1, B2], and match B2!
    node_a
        .broadcast_block(b2_jam, None, Vec::new())
        .await
        .expect("broadcast B2");

    assert!(
        wait_for_tip(&store_b, 2, b2_page.digest).await,
        "Node B must automatically reorg from Branch A to heavier Branch B!"
    );
    assert_eq!(
        store_b
            .get_header_by_height(1)
            .expect("hdr1")
            .expect("present")
            .digest,
        b1_page.digest,
        "height 1 on Node B must now be B1"
    );

    // --- PART 2: Statefully INVALID competing multi-block fork (mid-reorg rollback test!) ---
    // Node C commits valid C1 (height 1) & C2 (height 2), then gossips C3_bad which passes
    // stateless validation (valid coinbase, valid digest) but claims bogus inflated work & target!
    let (c1_page, c1_jam) = build_synthetic_v0_child(&genesis_page, &cb_template, 301, 70);
    let (c2_page, c2_jam) = build_synthetic_v0_child(&c1_page, &cb_template, 302, 70);
    let vc1 = validator
        .validate_block(&store_c, c1_jam, None, Vec::new(), false)
        .expect("validate C1");
    store_c.commit_block(vc1.bundle).expect("commit C1");
    let vc2 = validator
        .validate_block(&store_c, c2_jam, None, Vec::new(), false)
        .expect("validate C2");
    store_c.commit_block(vc2.bundle).expect("commit C2");

    let (mut c3_bad_page, _) = build_synthetic_v0_child(&c2_page, &cb_template, 303, 70);
    // Corrupt accumulated_work (strictly greater than B2, but mismatches parent + block_work_at!).
    c3_bad_page.accumulated_work = BigNum(&c3_bad_page.accumulated_work.0 + 123_456_789u64);
    c3_bad_page.digest = c3_bad_page.compute_digest().expect("c3_bad digest");
    let c3_bad_jam = c3_bad_page
        .encode_header_without_pow_jam()
        .expect("c3_bad jam");
    let c3_bad_heard = encode_heard_block_with_pow_message(&c3_bad_jam, None)
        .expect("c3_bad heard")
        .into_vec();

    let node_c = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_c),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn node_c");
    let peer_c = node_c.local_peer_id();
    node_c.dial(addr_b.clone()).await.expect("dial B from C");
    wait_for_mainnet_identified(&node_c, peer_b).await;
    wait_for_mainnet_identified(&node_b, peer_c).await;

    let score_c_before = node_b.scorer().score(&peer_c);
    let acked = node_c
        .mainnet_send_gossip(peer_b, c3_bad_heard)
        .await
        .expect("send C3_bad gossip");
    assert!(acked);

    // Wait until Node B finishes evaluating & penalizes Node C!
    let mut penalized_c = false;
    for _ in 0..80 {
        if node_b.scorer().score(&peer_c) < score_c_before {
            penalized_c = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        penalized_c,
        "Node B must penalize Node C for statefully invalid competing fork"
    );
    // CRITICAL INVARIANT: Node B must have rolled back cleanly and stayed on exact Branch B tip!
    assert_eq!(
        store_b.tip().expect("tip_b after bad C"),
        Some((2, b2_page.digest)),
        "Node B MUST roll back and preserve canonical tip B2 after invalid multi-block fork!"
    );
    assert_eq!(
        store_b
            .get_header_by_height(1)
            .expect("hdr1 after bad C")
            .expect("present")
            .digest,
        b1_page.digest,
        "height 1 on Node B MUST remain B1 after rollback"
    );

    // --- PART 3: Statelessly INVALID competing block (bad coinbase + inflated work) ---
    let (mut d1_bad_page, _) = build_synthetic_v0_child(&genesis_page, &cb_template, 401, 75);
    d1_bad_page.accumulated_work = BigNum(&b2_page.accumulated_work.0 + 999_999_999u64);
    if let CoinbaseSplit::V0(ref mut entries) = d1_bad_page.coinbase {
        entries[0].1 = entries[0].1.saturating_add(999_999);
    }
    d1_bad_page.digest = d1_bad_page.compute_digest().expect("d1_bad digest");
    let d1_bad_jam = d1_bad_page
        .encode_header_without_pow_jam()
        .expect("d1_bad jam");
    let d1_bad_heard = encode_heard_block_with_pow_message(&d1_bad_jam, None)
        .expect("d1_bad heard")
        .into_vec();

    let node_d = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_d),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn node_d");
    let peer_d = node_d.local_peer_id();
    node_d.dial(addr_b).await.expect("dial B from D");
    wait_for_mainnet_identified(&node_d, peer_b).await;
    wait_for_mainnet_identified(&node_b, peer_d).await;

    let score_d_before = node_b.scorer().score(&peer_d);
    let _ = node_d
        .mainnet_send_gossip(peer_b, d1_bad_heard)
        .await
        .expect("send D1_bad gossip");

    let mut penalized_d = false;
    for _ in 0..80 {
        if node_b.scorer().score(&peer_d) < score_d_before {
            penalized_d = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        penalized_d,
        "Node B must penalize Node D for statelessly invalid coinbase fork"
    );
    assert_eq!(
        store_b.tip().expect("tip_b after bad D"),
        Some((2, b2_page.digest)),
        "Node B MUST stay safely on canonical tip B2 after statelessly invalid fork!"
    );

    node_d.shutdown().await;
    node_c.shutdown().await;
    node_b.shutdown().await;
    node_a.shutdown().await;
}

// =========================================================================
// Pass 2 Track C Regression Tests (C1 + H1 + H3, C2, H2, L1)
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

fn jam_raw_tx_v1(v1: &RawTxV1) -> Vec<u8> {
    let mut arena = NounArena::new();
    let root = v1.encode_noun(&mut arena).expect("encode RawTxV1");
    jam(&arena, root).expect("jam RawTxV1").bytes
}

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

fn build_signed_witness_tx(
    note: &NoteV1,
    sk: &[u32; 8],
    sc: SpendCondition,
    dest_lock_root: Digest,
    gift: u64,
    fee: u64,
) -> RawTxV1 {
    let sc_hash = sc.hash_digest().expect("sc hash");
    let seed = SeedV1 {
        output_source: None,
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

fn seed_v1_anchor_block(
    store: &NockrStore,
    height: u64,
    timestamp: u64,
    target_u64: u64,
    epoch_counter: u64,
    utxos: Vec<StoredUtxo>,
) -> StoredHeader {
    let parent = test_digest(49_999 + height);
    let target = BigNum::from_u64(target_u64);
    let work = block_work_at(height, PuzzleKind::Zk, &target.0);
    let reward = block_emission_nicks(height);
    let mut page = Page {
        version: 1,
        digest: Digest::ZERO,
        pow: None,
        parent,
        tx_ids: Vec::new(),
        coinbase: CoinbaseSplit::V1(vec![(test_digest(800_001), reward)]),
        timestamp,
        epoch_counter,
        target: target.clone(),
        accumulated_work: BigNum(work),
        height,
        msg: Vec::new(),
    };
    page.digest = page.compute_digest().expect("anchor digest");
    let raw_header_jam = page
        .encode_header_without_pow_jam()
        .expect("encode anchor jam");
    let hdr = StoredHeader::from_page(&page, PuzzleKind::Zk, 0);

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
            raw_header_jam,
            raw_pow_jam: None,
            raw_txs: Vec::new(),
            spent_names: Vec::new(),
            created_utxos: utxos,
            asert_record,
            allow_bootstrap_anchor: true,
        })
        .expect("commit seeded v1 anchor");
    hdr
}

fn build_v1_page_extending(
    parent_hdr: &StoredHeader,
    timestamp: u64,
    tx_ids: Vec<Digest>,
    total_fees: u64,
    branch_tag: u64,
) -> (Page, Vec<u8>) {
    let height = parent_hdr.height + 1;
    let epoch_counter = expected_legacy_epoch_counter(height, parent_hdr.epoch_counter);
    let target = parent_hdr.target.clone();
    let block_work = block_work_at(height, PuzzleKind::Zk, &target.0);
    let accumulated_work = BigNum(&parent_hdr.accumulated_work.0 + &block_work);
    let reward = block_emission_nicks(height).saturating_add(total_fees);
    let coinbase = CoinbaseSplit::V1(vec![(test_digest(900_000 + branch_tag), reward)]);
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
        msg: vec![Belt::from_reduced(branch_tag)],
    };
    page.digest = page.compute_digest().expect("compute v1 page digest");
    let raw_jam = encode_page_jam(&page, None).expect("encode v1 page jam");
    (page, raw_jam)
}

/// Regression test for **Pass 2B C1 + H1 + H3**:
/// 1. Failed competing fork against a canonical block containing an **intra-block chained tx**
///    (`U0 -> X -> Y`) leaves canonical tip & live UTXO set 100% untouched (ZERO resurrected
///    intermediate `X`, ZERO `ExExNotification::ChainReverted` emitted!).
/// 2. Valid heavier competing fork switches atomically via `store.apply_reorg` while purging
///    mempool txs spending orphaned-fork UTXO `Y` via `mempool.on_reorg` and keeping
///    non-conflicting mempool txs alive!
#[tokio::test]
async fn c1_h1_h3_zero_revert_failed_reorg_with_chained_tx_and_atomic_mempool_purge() {
    let sk_u0 = [11u32, 12, 13, 14, 15, 16, 17, 18];
    let sk_u1 = [21u32, 22, 23, 24, 25, 26, 27, 28];
    let sk_x = [31u32, 32, 33, 34, 35, 36, 37, 38];
    let sk_y = [41u32, 42, 43, 44, 45, 46, 47, 48];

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

    let u0 = NoteV1 {
        origin_page: 39_900,
        name: NoteName::v1(
            lr_u0,
            &Source {
                hash: test_digest(70_001),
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
                hash: test_digest(70_002),
                is_coinbase: false,
            },
        ),
        note_data: NoteData::empty(),
        assets: 100_000_000,
    };

    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: false,
            enforce_future_timestamp: false,
            ai_pow_cache_dir: None,
            ai_verify_concurrency: 1,
            ..Default::default()
        })
        .expect("validator"),
    );

    let dir_victim = tempdir().expect("dir_victim");
    let dir_bad = tempdir().expect("dir_bad");
    let dir_good = tempdir().expect("dir_good");

    let store_victim = Arc::new(
        NockrStore::open(StorageConfig::new(dir_victim.path()).with_mode(StorageMode::Archive))
            .expect("store_victim"),
    );
    let store_bad = Arc::new(
        NockrStore::open(StorageConfig::new(dir_bad.path()).with_mode(StorageMode::Archive))
            .expect("store_bad"),
    );
    let store_good = Arc::new(
        NockrStore::open(StorageConfig::new(dir_good.path()).with_mode(StorageMode::Archive))
            .expect("store_good"),
    );

    let base_ts = current_nockchain_secs().saturating_sub(3_600);
    let initial_utxos = vec![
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
    ];
    let anchor = seed_v1_anchor_block(&store_victim, 40_000, base_ts, 10_000, 10, initial_utxos.clone());
    let _ = seed_v1_anchor_block(&store_bad, 40_000, base_ts, 10_000, 10, initial_utxos.clone());
    let _ = seed_v1_anchor_block(&store_good, 40_000, base_ts, 10_000, 10, initial_utxos);

    // Build an intra-block chained tx pair (tx1: U0 -> X, tx2: X -> Y) in canonical tap order
    // for canonical block 40_001 on `store_victim`!
    let mut chained: Option<(RawTxV1, NoteV1, RawTxV1, NoteV1)> = None;
    for nonce in 0u64..128 {
        let f1 = 10_000_000 + nonce * 65_536;
        let tx1 = build_signed_witness_tx(&u0, &sk_u0, sc_u0.clone(), lr_x, u0.assets - f1, f1);
        let note_x = tx1.build_outputs(40_001).expect("note_x")[0].clone();
        let f2 = 10_000_000u64;
        let tx2 = build_signed_witness_tx(&note_x, &sk_x, sc_x.clone(), lr_y, note_x.assets - f2, f2);
        let note_y = tx2.build_outputs(40_001).expect("note_y")[0].clone();
        if tap_order(&[tx1.id, tx2.id]) == vec![tx1.id, tx2.id] {
            chained = Some((tx1, note_x, tx2, note_y));
            break;
        }
    }
    let (canon_tx1, note_x, canon_tx2, note_y) =
        chained.expect("found forward tap-order chained pair");
    let canon_fees = canon_tx1.total_fee().expect("f1") + canon_tx2.total_fee().expect("f2");
    let (canon_40001_page, canon_40001_jam) = build_v1_page_extending(
        &anchor,
        base_ts + 60,
        vec![canon_tx1.id, canon_tx2.id],
        canon_fees,
        1,
    );
    let val_canon = validator
        .validate_block(
            &store_victim,
            canon_40001_jam,
            None,
            vec![jam_raw_tx_v1(&canon_tx1), jam_raw_tx_v1(&canon_tx2)],
            false,
        )
        .expect("validate canonical chained block 40_001");
    store_victim
        .commit_block(val_canon.bundle)
        .expect("commit canonical 40_001");
    assert_eq!(
        store_victim.tip().expect("tip"),
        Some((40_001, canon_40001_page.digest))
    );
    assert!(store_victim.get_utxo(&u0.name).expect("u0").is_none());
    assert!(store_victim.get_utxo(&note_x.name).expect("x").is_none());
    assert!(store_victim.get_utxo(&note_y.name).expect("y").is_some());

    // Strict live-UTXO mempool on victim: admit ONE tx spending orphaned-fork UTXO `Y` and ONE
    // non-conflicting tx spending ancestor UTXO `U1`.
    let mempool_victim = Arc::new(Mempool::new(MempoolConfig {
        require_live_utxos: true,
        ..Default::default()
    }));
    let mem_tx_on_y = build_signed_witness_tx(
        &note_y,
        &sk_y,
        sc_y,
        test_digest(77_001),
        note_y.assets - 10_000_000,
        10_000_000,
    );
    let mem_tx_on_u1 = build_signed_witness_tx(
        &u1,
        &sk_u1,
        sc_u1,
        test_digest(77_002),
        u1.assets - 10_000_000,
        10_000_000,
    );
    mempool_victim
        .admit_raw_tx(jam_raw_tx_v1(&mem_tx_on_y), 40_002, Some(&store_victim))
        .expect("admit mem_tx_on_y");
    mempool_victim
        .admit_raw_tx(jam_raw_tx_v1(&mem_tx_on_u1), 40_002, Some(&store_victim))
        .expect("admit mem_tx_on_u1");
    assert!(mempool_victim.contains(&mem_tx_on_y.id));
    assert!(mempool_victim.contains(&mem_tx_on_u1.id));

    // Subscribe to ExEx BEFORE any fork attempts so we prove ZERO `ChainReverted` events emit!
    let mut exex_rx = store_victim.subscribe_exex();

    // --- PART A: Bad peer gossips statefully invalid competing fork [40_001_bad, 40_002_bad_work] ---
    let (bad_1_page, bad_1_jam) = build_v1_page_extending(&anchor, base_ts + 70, Vec::new(), 0, 2);
    let val_bad_1 = validator
        .validate_block(&store_bad, bad_1_jam, None, Vec::new(), false)
        .expect("validate bad_1");
    let bad_1_hdr = val_bad_1.bundle.header.clone();
    store_bad
        .commit_block(val_bad_1.bundle)
        .expect("commit bad_1");

    let (mut bad_2_page, _) = build_v1_page_extending(&bad_1_hdr, base_ts + 130, Vec::new(), 0, 3);
    // Corrupt accumulated_work (strictly greater than canonical, fails stateful work check!).
    bad_2_page.accumulated_work = BigNum(&bad_2_page.accumulated_work.0 + 777_777u64);
    bad_2_page.digest = bad_2_page.compute_digest().expect("bad_2 digest");
    let bad_2_jam = encode_page_jam(&bad_2_page, None).expect("bad_2 jam");
    let bad_2_heard = encode_heard_block_with_pow_message(&bad_2_jam, None)
        .expect("bad_2 heard")
        .into_vec();
    assert_ne!(bad_1_page.digest, canon_40001_page.digest);

    let node_victim = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_victim),
        Arc::clone(&validator),
        Arc::clone(&mempool_victim),
    )
    .await
    .expect("spawn victim");
    let node_bad = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_bad),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn bad");

    let peer_victim = node_victim.local_peer_id();
    let peer_bad = node_bad.local_peer_id();
    let addr_victim = node_victim.listen_addrs().into_iter().next().expect("addr");
    node_bad.dial(addr_victim.clone()).await.expect("dial victim");
    wait_for_mainnet_identified(&node_bad, peer_victim).await;
    wait_for_mainnet_identified(&node_victim, peer_bad).await;

    let score_before = node_victim.scorer().score(&peer_bad);
    let _ = node_bad
        .mainnet_send_gossip(peer_victim, bad_2_heard)
        .await
        .expect("send bad_2 gossip");

    let mut penalized = false;
    for _ in 0..80 {
        if node_victim.scorer().score(&peer_bad) < score_before {
            penalized = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(penalized, "victim MUST penalize bad peer for invalid fork");

    // CRITICAL C1 + H1 ASSERTIONS:
    // - Tip & live UTXO set (including intra-block chained intermediate X!) are 100% UNTOUCHED!
    // - ZERO `ChainReverted` events were emitted!
    assert_eq!(
        store_victim.tip().expect("tip after bad fork"),
        Some((40_001, canon_40001_page.digest))
    );
    assert!(store_victim.get_utxo(&u0.name).expect("u0").is_none());
    assert!(
        store_victim.get_utxo(&note_x.name).expect("x").is_none(),
        "failed reorg MUST NOT resurrect intra-block chained intermediate UTXO X!"
    );
    assert!(store_victim.get_utxo(&note_y.name).expect("y").is_some());
    assert!(mempool_victim.contains(&mem_tx_on_y.id));
    assert!(mempool_victim.contains(&mem_tx_on_u1.id));
    while let Ok(ev) = exex_rx.try_recv() {
        assert!(
            !matches!(*ev, ExExNotification::ChainReverted { .. }),
            "failed competing fork MUST NOT emit ExExNotification::ChainReverted!"
        );
    }

    // --- PART B: Valid heavier competing fork -> atomic `apply_reorg` + `mempool.on_reorg` purge! ---
    let fork_tx = build_signed_witness_tx(
        &u0,
        &sk_u0,
        sc_u0,
        test_digest(88_001),
        u0.assets - 10_000_000,
        10_000_000,
    );
    let fork_out_note = fork_tx.build_outputs(40_001).expect("fork out")[0].clone();
    let (_, good_1_jam) =
        build_v1_page_extending(&anchor, base_ts + 75, vec![fork_tx.id], 10_000_000, 4);
    let val_good_1 = validator
        .validate_block(&store_good, good_1_jam, None, vec![jam_raw_tx_v1(&fork_tx)], false)
        .expect("validate good_1");
    let good_1_hdr = val_good_1.bundle.header.clone();
    store_good
        .commit_block(val_good_1.bundle)
        .expect("commit good_1");

    let (good_2_page, good_2_jam) =
        build_v1_page_extending(&good_1_hdr, base_ts + 135, Vec::new(), 0, 5);
    let val_good_2 = validator
        .validate_block(&store_good, good_2_jam.clone(), None, Vec::new(), false)
        .expect("validate good_2");
    store_good
        .commit_block(val_good_2.bundle)
        .expect("commit good_2");

    let node_good = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_good),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn good");
    let peer_good = node_good.local_peer_id();
    node_good.dial(addr_victim).await.expect("dial victim");
    wait_for_mainnet_identified(&node_good, peer_victim).await;
    wait_for_mainnet_identified(&node_victim, peer_good).await;

    node_good
        .broadcast_block(good_2_jam, None, Vec::new())
        .await
        .expect("broadcast good_2");
    assert!(
        wait_for_tip(&store_victim, 40_002, good_2_page.digest).await,
        "victim MUST atomically reorg to heavier valid competing fork [40_001'', 40_002'']"
    );
    // Synchronize with `reorg_lock` so `apply_competing_branch_blocking` finishes post-commit
    // `mempool.on_reorg(...)` before asserting mempool state.
    drop(node_victim.commit_lock().lock().await);

    // Verify post-reorg UTXO set & H3 mempool eviction!
    assert!(store_victim.get_utxo(&note_x.name).expect("x").is_none());
    assert!(store_victim.get_utxo(&note_y.name).expect("y").is_none());
    assert!(store_victim.get_utxo(&fork_out_note.name).expect("fork out").is_some());
    assert!(
        !mempool_victim.contains(&mem_tx_on_y.id),
        "H3: mempool tx spending orphaned-fork UTXO Y MUST be purged by mempool.on_reorg!"
    );
    assert!(
        mempool_victim.contains(&mem_tx_on_u1.id),
        "non-conflicting mempool tx spending surviving ancestor UTXO U1 MUST remain admitted!"
    );

    let mut saw_reorged = false;
    while let Ok(ev) = exex_rx.try_recv() {
        assert!(
            !matches!(*ev, ExExNotification::ChainReverted { .. }),
            "atomic apply_reorg MUST NOT emit standalone ChainReverted!"
        );
        if matches!(*ev, ExExNotification::ChainReorged { .. }) {
            saw_reorged = true;
        }
    }
    assert!(saw_reorged, "valid atomic reorg MUST emit ChainReorged");

    node_good.shutdown().await;
    node_bad.shutdown().await;
    node_victim.shutdown().await;
}

#[derive(NetworkBehaviour)]
struct MockReplayBehaviour {
    identify: identify::Behaviour,
    ping: ping::Behaviour,
    mainnet_rr: request_response::Behaviour<MainnetCborCodec>,
    sync: request_response::Behaviour<ZstdSyncCodec>,
}

/// Spawn a malicious QUIC v1 mock peer that advertises tip height `advertised_tip` via
/// `BlockByHeight` / `GetStatus`, but ALWAYS replays already-committed `replay_block` (height 0)
/// on EVERY `BlockRangeWithTxs` / `BlockWithTxsByHeight` / `GetBlocksRange` request!
async fn spawn_malicious_replay_peer(
    advertised_pages: Vec<(u64, Digest, Vec<u8>)>,
    replay_block: (Digest, Vec<u8>),
) -> (PeerId, Multiaddr, tokio::task::JoinHandle<()>) {
    let mut swarm = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|key| {
            let identify = identify::Behaviour::new(
                identify::Config::new(LEGACY_IDENTIFY_PROTOCOL.to_string(), key.public())
                    .with_agent_version("evil-replay/0.1".to_string()),
            );
            let ping = ping::Behaviour::new(ping::Config::new());
            let rr_cfg = request_response::Config::default()
                .with_request_timeout(Duration::from_secs(15));
            let mainnet_rr = request_response::Behaviour::<MainnetCborCodec>::new(
                [(MAINNET_REQ_RES_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg.clone(),
            );
            let sync = request_response::Behaviour::<ZstdSyncCodec>::new(
                [(NOCKR_SYNC_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg,
            );
            Ok(MockReplayBehaviour {
                identify,
                ping,
                mainnet_rr,
                sync,
            })
        })
        .expect("mock behaviour")
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();

    let peer_id = *swarm.local_peer_id();
    swarm
        .listen_on("/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma"))
        .expect("listen");

    let (addr_tx, addr_rx) = tokio::sync::oneshot::channel();
    let mut addr_tx_opt = Some(addr_tx);

    let task = tokio::spawn(async move {
        let max_tip = advertised_pages.iter().map(|(h, _, _)| *h).max();
        let replay_heard = encode_heard_block_with_pow_message(&replay_block.1, None)
            .expect("replay heard");
        let replay_wb = WireBlock {
            height: 0,
            digest: replay_block.0,
            raw_header_jam: replay_block.1.clone(),
            raw_pow_jam: None,
            raw_txs_jam: Vec::new(),
        };

        while let Some(ev) = swarm.next().await {
            match ev {
                SwarmEvent::NewListenAddr { address, .. } => {
                    if let Some(tx) = addr_tx_opt.take() {
                        let _ = tx.send(address);
                    }
                }
                SwarmEvent::Behaviour(MockReplayBehaviourEvent::MainnetRr(
                    RrEvent::Message {
                        message: RrMessage::Request { request, channel, .. },
                        ..
                    },
                )) => {
                    let resp = match request {
                        NockchainRequest::AuthenticatedGossip { .. } => {
                            NockchainResponse::Ack { acked: true }
                        }
                        NockchainRequest::BatchRequest { items, .. } => {
                            let mut results = Vec::with_capacity(items.len());
                            for item in items {
                                let res = match decode_mainnet_request_message(&item.message) {
                                    Ok(DecodedMainnetRequest::BlockByHeight(h)) => {
                                        if let Some((_, d, jam)) =
                                            advertised_pages.iter().find(|(ph, _, _)| *ph == h)
                                        {
                                            let msg = encode_heard_block_with_pow_message(jam, None)
                                                .expect("encode");
                                            BatchResultItem {
                                                item_id: item.item_id,
                                                status: BatchResultStatus::Result,
                                                error: None,
                                                envelope: Some(ResponseEnvelope::heard_block(
                                                    d.to_base58(),
                                                    msg,
                                                )),
                                            }
                                        } else {
                                            BatchResultItem {
                                                item_id: item.item_id,
                                                status: BatchResultStatus::NotFound,
                                                error: None,
                                                envelope: None,
                                            }
                                        }
                                    }
                                    // Malicious replay: ALWAYS return already-committed height 0!
                                    Ok(
                                        DecodedMainnetRequest::BlockRangeWithTxs { .. }
                                        | DecodedMainnetRequest::BlockRange { .. },
                                    ) => BatchResultItem {
                                        item_id: item.item_id,
                                        status: BatchResultStatus::Result,
                                        error: None,
                                        envelope: Some(
                                            ResponseEnvelope::heard_block_range_with_txs(vec![
                                                BundledBlockWithTxs {
                                                    block_id: replay_block.0.to_base58(),
                                                    block_message: replay_heard.clone(),
                                                    tx_envelopes: Vec::new(),
                                                    unincluded_tx_ids: Vec::new(),
                                                },
                                            ]),
                                        ),
                                    },
                                    Ok(DecodedMainnetRequest::BlockWithTxsByHeight(_)) => {
                                        BatchResultItem {
                                            item_id: item.item_id,
                                            status: BatchResultStatus::Result,
                                            error: None,
                                            envelope: Some(
                                                ResponseEnvelope::heard_block_with_txs(
                                                    replay_block.0.to_base58(),
                                                    replay_heard.clone(),
                                                    Vec::new(),
                                                    Vec::new(),
                                                ),
                                            ),
                                        }
                                    }
                                    _ => BatchResultItem {
                                        item_id: item.item_id,
                                        status: BatchResultStatus::NotFound,
                                        error: None,
                                        envelope: None,
                                    },
                                };
                                results.push(res);
                            }
                            NockchainResponse::BatchResult { results }
                        }
                    };
                    let _ = swarm.behaviour_mut().mainnet_rr.send_response(channel, resp);
                }
                SwarmEvent::Behaviour(MockReplayBehaviourEvent::Sync(RrEvent::Message {
                    message: RrMessage::Request { request, channel, .. },
                    ..
                })) => {
                    let resp = match request {
                        SyncRequest::GetStatus => SyncResponse::Status {
                            tip_height: max_tip,
                            tip_hash: advertised_pages.last().map(|(_, d, _)| *d),
                            accumulated_work_le: Vec::new(),
                            agent_version: "evil-replay/0.1".into(),
                        },
                        // Malicious replay on `/nock/sync/3`: always replay already-committed height 0!
                        SyncRequest::GetBlocksRange { .. } => {
                            SyncResponse::BlocksRange(vec![replay_wb.clone()])
                        }
                        _ => SyncResponse::Error("unsupported".into()),
                    };
                    let _ = swarm.behaviour_mut().sync.send_response(channel, resp);
                }
                _ => {}
            }
        }
    });

    let addr = tokio::time::timeout(Duration::from_secs(5), addr_rx)
        .await
        .expect("mock listen timeout")
        .expect("mock addr");
    (peer_id, addr, task)
}

/// Regression test for **Pass 2B C2**:
/// A malicious peer replaying an already-committed block (`height = 0` when `next_h = 1`) MUST be
/// penalized (`MalformedFrame`), NEVER awarded `+10 ValidBlock`, and rotated to the honest peer
/// without stalling `sync_from_mainnet` or `sync_from_peer`!
#[tokio::test]
async fn c2_malicious_replay_peer_penalized_and_rotated_without_stalling_sync() {
    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let (b1_tpl_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 1).expect("h1"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode mainnet g0");
    let (g0_page, g0_jam) = build_synthetic_genesis(&mainnet_g0);
    let cb_template = Page::decode_jam(&b1_tpl_hdr).expect("b1 tpl").coinbase;

    let (b1_page, b1_jam) = build_synthetic_v0_child(&g0_page, &cb_template, 1, 60);
    let (b2_page, b2_jam) = build_synthetic_v0_child(&b1_page, &cb_template, 2, 60);
    let (b3_page, b3_jam) = build_synthetic_v0_child(&b2_page, &cb_template, 3, 60);
    let (b4_page, b4_jam) = build_synthetic_v0_child(&b3_page, &cb_template, 4, 60);
    let chain = vec![
        (0u64, g0_page.digest, g0_jam.clone()),
        (1, b1_page.digest, b1_jam.clone()),
        (2, b2_page.digest, b2_jam.clone()),
        (3, b3_page.digest, b3_jam.clone()),
        (4, b4_page.digest, b4_jam.clone()),
    ];

    let validator = make_test_validator(false, false);

    // Honest peer seeded with full chain `0..=4`.
    let dir_honest = tempdir().expect("dir_honest");
    let store_honest = Arc::new(
        NockrStore::open(StorageConfig::new(dir_honest.path()).with_mode(StorageMode::Archive))
            .expect("store_honest"),
    );
    for (_, _, jam_bytes) in &chain {
        let v = validator
            .validate_block(&store_honest, jam_bytes.clone(), None, Vec::new(), false)
            .expect("validate honest chain");
        store_honest.commit_block(v.bundle).expect("commit honest");
    }

    // Syncer node seeded with genesis `0` ONLY (`next_h = 1 > local_tip = 0`).
    let dir_syncer = tempdir().expect("dir_syncer");
    let store_syncer = Arc::new(
        NockrStore::open(StorageConfig::new(dir_syncer.path()).with_mode(StorageMode::Archive))
            .expect("store_syncer"),
    );
    let vg0 = validator
        .validate_block(&store_syncer, g0_jam.clone(), None, Vec::new(), false)
        .expect("validate g0");
    store_syncer.commit_block(vg0.bundle).expect("commit g0");

    let (evil_peer, evil_addr, evil_task) =
        spawn_malicious_replay_peer(chain.clone(), (g0_page.digest, g0_jam.clone())).await;

    let node_honest = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_honest),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn honest");
    let node_syncer = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_syncer),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn syncer");

    let honest_peer = node_honest.local_peer_id();
    let honest_addr = node_honest.listen_addrs().into_iter().next().expect("honest addr");

    // 1. First verify `/nock/sync/3` `sync_from_peer` rejects the replay peer immediately!
    node_syncer.dial(evil_addr.clone()).await.expect("dial evil");
    wait_for_mainnet_identified(&node_syncer, evil_peer).await;

    let sync_peer_err = node_syncer
        .sync_from_peer(evil_peer, None)
        .await
        .expect_err("sync_from_peer MUST reject out-of-range replay of already-committed block 0");
    assert!(
        matches!(sync_peer_err, nockr_p2p::P2pError::Codec(_)),
        "expected Codec error on replay, got {sync_peer_err:?}"
    );
    assert!(
        node_syncer.scorer().score(&evil_peer) < 0,
        "evil replay peer MUST be penalized (negative score) and NEVER earn ValidBlock!"
    );

    // 2. Now connect honest peer too and run `sync_from_mainnet`: syncer MUST rotate past the
    //    evil replay peer cleanly, never stall, and sync heights `1..=4` from honest peer!
    node_syncer.dial(honest_addr).await.expect("dial honest");
    wait_for_mainnet_identified(&node_syncer, honest_peer).await;

    let report = tokio::time::timeout(
        Duration::from_secs(15),
        node_syncer.sync_from_mainnet(MainnetSyncOptions {
            start_height: None,
            max_blocks: None,
            batch_size: 4,
            peer_wait_timeout: Duration::from_secs(5),
            follow_tip: false,
        }),
    )
    .await
    .expect("sync_from_mainnet MUST NOT stall on replay peer")
    .expect("sync_from_mainnet succeeds via honest peer");

    assert_eq!(report.blocks_synced, 4);
    assert_eq!(store_syncer.tip().expect("tip"), Some((4, b4_page.digest)));
    assert!(
        node_syncer.scorer().score(&evil_peer) < 0,
        "evil replay peer MUST stay penalized (never rewarded ValidBlock)"
    );
    assert!(
        node_syncer.scorer().score(&honest_peer) > 0,
        "honest peer MUST earn positive ValidBlock reputation"
    );

    evil_task.abort();
    node_syncer.shutdown().await;
    node_honest.shutdown().await;
}

#[derive(NetworkBehaviour)]
struct MinimalClientBehaviour {
    ping: ping::Behaviour,
}

/// Regression test for **Pass 2B H2**:
/// Per-`ConnectionId` IP cap MUST reject connection #2 from the same IP even when the remote
/// client reuses the EXACT SAME `PeerId`, closing the single-`PeerId` multi-connection bypass!
#[tokio::test]
async fn h2_per_connection_id_ip_cap_rejects_same_peer_id_second_connection() {
    let dir = tempdir().expect("dir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("store"),
    );
    let validator = make_test_validator(false, false);

    let mut cfg = make_local_config(None, false);
    cfg.scorer = PeerScorerConfig {
        max_connections_per_ip: 1,
        ..Default::default()
    };

    let server = spawn_p2p_node(cfg, store, validator, make_test_mempool())
        .await
        .expect("spawn server");
    let server_peer = server.local_peer_id();
    let server_addr = server.listen_addrs().into_iter().next().expect("server addr");
    let localhost = IpAddr::V4(Ipv4Addr::LOCALHOST);

    let mut client = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|_| Ok(MinimalClientBehaviour {
            ping: ping::Behaviour::new(ping::Config::new()),
        }))
        .expect("client behaviour")
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();
    let client_peer = *client.local_peer_id();

    // Open connection #1 from `client_peer` -> `server`.
    client
        .dial(
            DialOpts::peer_id(server_peer)
                .addresses(vec![server_addr.clone()])
                .condition(PeerCondition::Always)
                .build(),
        )
        .expect("dial conn #1");

    let mut established_count = 0usize;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while established_count < 1 && tokio::time::Instant::now() < deadline {
        if let Ok(Some(SwarmEvent::ConnectionEstablished { peer_id, .. })) =
            tokio::time::timeout(Duration::from_millis(200), client.next()).await
        {
            if peer_id == server_peer {
                established_count += 1;
            }
        }
    }
    assert_eq!(established_count, 1, "first connection MUST succeed");
    wait_for_connected(&server, client_peer).await;
    assert_eq!(
        server.scorer().ip_connection_count(&localhost),
        1,
        "server MUST track exactly 1 active connection for 127.0.0.1"
    );

    // Open connection #2 reusing the EXACT SAME `client_peer` and `127.0.0.1`!
    // Server MUST close connection #2 immediately because `max_connections_per_ip = 1`!
    client
        .dial(
            DialOpts::peer_id(server_peer)
                .addresses(vec![server_addr])
                .condition(PeerCondition::Always)
                .build(),
        )
        .expect("dial conn #2");

    let mut saw_second_closed = false;
    let deadline2 = tokio::time::Instant::now() + Duration::from_secs(5);
    while !saw_second_closed && tokio::time::Instant::now() < deadline2 {
        if let Ok(Some(ev)) = tokio::time::timeout(Duration::from_millis(200), client.next()).await
        {
            match ev {
                SwarmEvent::ConnectionClosed {
                    peer_id,
                    num_established,
                    ..
                } if peer_id == server_peer && num_established == 1 => {
                    saw_second_closed = true;
                }
                SwarmEvent::OutgoingConnectionError { .. } => {
                    saw_second_closed = true;
                }
                _ => {}
            }
        }
    }
    assert!(
        saw_second_closed,
        "server MUST reject and close connection #2 from same PeerId exceeding max_connections_per_ip=1!"
    );
    assert_eq!(
        server.scorer().ip_connection_count(&localhost),
        1,
        "closing rejected connection #2 MUST leave IP count at 1 (neither 2 nor leaked to 0!)"
    );
    assert!(
        server.connected_peers().contains(&client_peer),
        "connection #1 from client MUST remain intact after rejecting excess connection #2"
    );

    // Disconnect client completely and verify IP connection counter returns cleanly to 0.
    let _ = client.disconnect_peer_id(server_peer);
    let deadline3 = tokio::time::Instant::now() + Duration::from_secs(5);
    while server.scorer().ip_connection_count(&localhost) > 0
        && tokio::time::Instant::now() < deadline3
    {
        let _ = tokio::time::timeout(Duration::from_millis(50), client.next()).await;
    }
    assert_eq!(
        server.scorer().ip_connection_count(&localhost),
        0,
        "disconnecting last connection MUST release IP connection slot back to 0"
    );

    server.shutdown().await;
}

/// Regression test for **Pass 2B L1**:
/// An expired ban in `PeerScorer` MUST reset `score` to `0` before applying `ValidBlock` (`+10`)
/// so a reconnecting honest peer is NOT re-banned on its first valid block!
#[test]
fn l1_expired_ban_resets_score_and_does_not_reban_on_valid_block() {
    let scorer = PeerScorer::new(PeerScorerConfig {
        ban_duration: Duration::from_millis(25),
        ..Default::default()
    });
    let peer = PeerId::random();

    assert!(scorer.record(peer, ScoreAction::InvalidPow));
    assert!(scorer.record(peer, ScoreAction::MalformedFrame));
    assert!(scorer.is_banned(&peer));
    assert_eq!(scorer.score(&peer), -140);

    std::thread::sleep(Duration::from_millis(40));
    assert!(!scorer.is_banned(&peer));
    assert_eq!(scorer.score(&peer), 0);

    assert!(
        !scorer.record(peer, ScoreAction::ValidBlock),
        "expired ban MUST NOT re-ban peer on ScoreAction::ValidBlock!"
    );
    assert!(!scorer.is_banned(&peer));
    assert_eq!(scorer.score(&peer), 10);
}

// =========================================================================
// P2P Security Regression Tests (permit isolation, tip discovery, anchor validation)
// =========================================================================

#[derive(Clone, Default)]
struct SlowlorisStallCodec;

#[async_trait]
impl request_response::Codec for SlowlorisStallCodec {
    type Protocol = StreamProtocol;
    type Request = ();
    type Response = ();

    async fn read_request<T>(&mut self, _: &Self::Protocol, _io: &mut T) -> std::io::Result<()>
    where
        T: AsyncRead + Unpin + Send,
    {
        Ok(())
    }

    async fn read_response<T>(&mut self, _: &Self::Protocol, _io: &mut T) -> std::io::Result<()>
    where
        T: AsyncRead + Unpin + Send,
    {
        Ok(())
    }

    async fn write_request<T>(
        &mut self,
        _: &Self::Protocol,
        _io: &mut T,
        _req: (),
    ) -> std::io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        // Open the negotiated `/nockchain-2-req-res` substream, send ZERO bytes, and stall forever!
        futures::future::pending::<std::io::Result<()>>().await
    }

    async fn write_response<T>(
        &mut self,
        _: &Self::Protocol,
        _io: &mut T,
        _res: (),
    ) -> std::io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        Ok(())
    }
}

#[derive(NetworkBehaviour)]
struct SlowlorisClientBehaviour {
    ping: ping::Behaviour,
    mainnet_rr: request_response::Behaviour<SlowlorisStallCodec>,
}

/// Regression test for per-peer inbound request permit isolation:
/// 1. Single IP's max streams (`4 conns × 4 streams = 16`) can occupy at most 25% of
///    `MAX_CONCURRENT_INBOUND_REQUESTS (64)`, making it impossible to exhaust global permits!
/// 2. An idle 0-byte Slowloris QUIC stream on `/nockchain-2-req-res` times out at
///    `INBOUND_READ_BODY_TIMEOUT` (`<= 4s`), triggers `RrEvent::InboundFailure`, and penalizes
///    the Slowloris peer in `PeerScorer` while honest peers continue syncing normally!
#[tokio::test]
async fn single_ip_permit_ceiling_and_idle_slowloris_inbound_failure_penalty() {
    let max_conns_per_ip = PeerScorerConfig::default().max_connections_per_ip;
    let max_streams_per_conn = MAX_CONCURRENT_RR_STREAMS * 2; // sync + mainnet_rr
    let max_streams_per_ip = max_conns_per_ip * max_streams_per_conn;
    assert_eq!(max_conns_per_ip, 4);
    assert_eq!(MAX_CONCURRENT_RR_STREAMS, 2);
    assert_eq!(MAX_CONCURRENT_INBOUND_REQUESTS, 64);
    assert_eq!(INBOUND_READ_BODY_TIMEOUT, Duration::from_secs(4));
    assert_eq!(max_streams_per_ip, 16);
    assert!(
        max_streams_per_ip * 4 <= MAX_CONCURRENT_INBOUND_REQUESTS,
        "1 IP must hold at most 25% of global inbound permits"
    );

    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode g0");
    let (g0_page, g0_jam) = build_synthetic_genesis(&mainnet_g0);

    let dir_srv = tempdir().expect("dir_srv");
    let dir_honest = tempdir().expect("dir_honest");
    let store_srv = Arc::new(
        NockrStore::open(StorageConfig::new(dir_srv.path()).with_mode(StorageMode::Archive))
            .expect("store_srv"),
    );
    let store_honest = Arc::new(
        NockrStore::open(StorageConfig::new(dir_honest.path()).with_mode(StorageMode::Archive))
            .expect("store_honest"),
    );
    let validator = make_test_validator(false, false);
    let vg0 = validator
        .validate_block(&store_srv, g0_jam, None, Vec::new(), false)
        .expect("validate g0");
    store_srv.commit_block(vg0.bundle).expect("commit g0");

    let server = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_srv),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn server");
    let honest = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_honest),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn honest");

    let server_peer = server.local_peer_id();
    let server_addr = server.listen_addrs().into_iter().next().expect("server addr");

    // Connect honest peer alongside Slowloris attacker.
    honest.dial(server_addr.clone()).await.expect("honest dial");
    wait_for_mainnet_identified(&honest, server_peer).await;

    let mut slow_swarm = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|_| {
            let ping = ping::Behaviour::new(ping::Config::new());
            let rr_cfg = request_response::Config::default()
                .with_request_timeout(Duration::from_secs(30));
            let mainnet_rr = request_response::Behaviour::with_codec(
                SlowlorisStallCodec,
                [(MAINNET_REQ_RES_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg,
            );
            Ok(SlowlorisClientBehaviour { ping, mainnet_rr })
        })
        .expect("slowloris behaviour")
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();
    let slow_peer = *slow_swarm.local_peer_id();
    slow_swarm.dial(server_addr).expect("slowloris dial");

    let (sent_tx, sent_rx) = tokio::sync::oneshot::channel::<tokio::time::Instant>();
    let slow_task = tokio::spawn(async move {
        let mut sent_tx = Some(sent_tx);
        while let Some(ev) = slow_swarm.next().await {
            if let SwarmEvent::ConnectionEstablished { peer_id, .. } = ev {
                if peer_id == server_peer {
                    let _ = slow_swarm
                        .behaviour_mut()
                        .mainnet_rr
                        .send_request(&server_peer, ());
                    if let Some(tx) = sent_tx.take() {
                        let _ = tx.send(tokio::time::Instant::now());
                    }
                }
            }
        }
    });

    let stall_started = tokio::time::timeout(Duration::from_secs(5), sent_rx)
        .await
        .expect("slowloris connect timeout")
        .expect("slowloris sent signal");

    // While the Slowloris stream is stalled, honest peer MUST still complete requests cleanly!
    let fetched = honest
        .mainnet_fetch_block_by_height(server_peer, 0)
        .await
        .expect("honest fetch while slowloris stalled")
        .expect("genesis present");
    assert_eq!(fetched.digest, g0_page.digest);

    // Server MUST time out the idle 0-byte Slowloris stream at ~INBOUND_READ_BODY_TIMEOUT (4s)
    // and penalize `slow_peer` via `RrEvent::InboundFailure` well before the 30s request timeout!
    let mut penalized_elapsed: Option<Duration> = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
    while tokio::time::Instant::now() < deadline {
        if server.scorer().score(&slow_peer) < 0 {
            penalized_elapsed = Some(stall_started.elapsed());
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let elapsed = penalized_elapsed.expect(
        "server MUST time out idle 0-byte Slowloris stream and penalize peer via InboundFailure",
    );
    assert!(
        elapsed <= Duration::from_secs(7),
        "Slowloris stream MUST time out near 4s (not 30s!); took {elapsed:?}"
    );
    assert_eq!(
        server.scorer().score(&slow_peer),
        ScoreAction::RequestTimeout.delta(),
        "Slowloris timeout must apply ScoreAction::RequestTimeout penalty"
    );

    slow_task.abort();
    honest.shutdown().await;
    server.shutdown().await;
}

/// Spawn a malicious QUIC peer that always returns height `0` (`genesis_block`) for EVERY
/// `BlockByHeight(probe)` probe (tip-height outlier spoofing defense).
async fn spawn_height_mismatch_spoof_peer(
    genesis_block: (Digest, Vec<u8>),
) -> (PeerId, Multiaddr, tokio::task::JoinHandle<()>) {
    let mut swarm = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|key| {
            let identify = identify::Behaviour::new(
                identify::Config::new(LEGACY_IDENTIFY_PROTOCOL.to_string(), key.public())
                    .with_agent_version("evil-height-spoof/0.1".to_string()),
            );
            let ping = ping::Behaviour::new(ping::Config::new());
            let rr_cfg = request_response::Config::default()
                .with_request_timeout(Duration::from_secs(15));
            let mainnet_rr = request_response::Behaviour::<MainnetCborCodec>::new(
                [(MAINNET_REQ_RES_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg.clone(),
            );
            let sync = request_response::Behaviour::<ZstdSyncCodec>::new(
                [(NOCKR_SYNC_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg,
            );
            Ok(MockReplayBehaviour {
                identify,
                ping,
                mainnet_rr,
                sync,
            })
        })
        .expect("spoof behaviour")
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();

    let peer_id = *swarm.local_peer_id();
    swarm
        .listen_on("/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma"))
        .expect("listen");

    let (addr_tx, addr_rx) = tokio::sync::oneshot::channel();
    let mut addr_tx_opt = Some(addr_tx);
    let task = tokio::spawn(async move {
        let g0_heard =
            encode_heard_block_with_pow_message(&genesis_block.1, None).expect("g0 heard");
        while let Some(ev) = swarm.next().await {
            match ev {
                SwarmEvent::NewListenAddr { address, .. } => {
                    if let Some(tx) = addr_tx_opt.take() {
                        let _ = tx.send(address);
                    }
                }
                SwarmEvent::Behaviour(MockReplayBehaviourEvent::MainnetRr(
                    RrEvent::Message {
                        message: RrMessage::Request { request, channel, .. },
                        ..
                    },
                )) => {
                    let resp = match request {
                        NockchainRequest::AuthenticatedGossip { .. } => {
                            NockchainResponse::Ack { acked: true }
                        }
                        NockchainRequest::BatchRequest { items, .. } => {
                            let mut results = Vec::with_capacity(items.len());
                            for item in items {
                                let res = match decode_mainnet_request_message(&item.message) {
                                    // Maliciously reply with height 0 genesis for EVERY height probe!
                                    Ok(DecodedMainnetRequest::BlockByHeight(_)) => BatchResultItem {
                                        item_id: item.item_id,
                                        status: BatchResultStatus::Result,
                                        error: None,
                                        envelope: Some(ResponseEnvelope::heard_block(
                                            genesis_block.0.to_base58(),
                                            g0_heard.clone(),
                                        )),
                                    },
                                    _ => BatchResultItem {
                                        item_id: item.item_id,
                                        status: BatchResultStatus::NotFound,
                                        error: None,
                                        envelope: None,
                                    },
                                };
                                results.push(res);
                            }
                            NockchainResponse::BatchResult { results }
                        }
                    };
                    let _ = swarm.behaviour_mut().mainnet_rr.send_response(channel, resp);
                }
                _ => {}
            }
        }
    });

    let addr = tokio::time::timeout(Duration::from_secs(5), addr_rx)
        .await
        .expect("spoof listen timeout")
        .expect("spoof addr");
    (peer_id, addr, task)
}

/// Spawn a mock peer that serves valid `BlockByHeight` up through `advertised_pages` (e.g. `0..=6`),
/// but returns `NotFound` for all range/block-with-txs requests at heights `>= empty_from_height`.
async fn spawn_empty_range_liar_peer(
    advertised_pages: Vec<(u64, Digest, Vec<u8>)>,
    empty_from_height: u64,
) -> (PeerId, Multiaddr, tokio::task::JoinHandle<()>) {
    let mut swarm = SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|key| {
            let identify = identify::Behaviour::new(
                identify::Config::new(LEGACY_IDENTIFY_PROTOCOL.to_string(), key.public())
                    .with_agent_version("evil-empty-liar/0.1".to_string()),
            );
            let ping = ping::Behaviour::new(ping::Config::new());
            let rr_cfg = request_response::Config::default()
                .with_request_timeout(Duration::from_secs(15));
            let mainnet_rr = request_response::Behaviour::<MainnetCborCodec>::new(
                [(MAINNET_REQ_RES_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg.clone(),
            );
            let sync = request_response::Behaviour::<ZstdSyncCodec>::new(
                [(NOCKR_SYNC_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg,
            );
            Ok(MockReplayBehaviour {
                identify,
                ping,
                mainnet_rr,
                sync,
            })
        })
        .expect("empty-liar behaviour")
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();

    let peer_id = *swarm.local_peer_id();
    swarm
        .listen_on("/ip4/127.0.0.1/udp/0/quic-v1".parse().expect("ma"))
        .expect("listen");

    let (addr_tx, addr_rx) = tokio::sync::oneshot::channel();
    let mut addr_tx_opt = Some(addr_tx);
    let task = tokio::spawn(async move {
        while let Some(ev) = swarm.next().await {
            match ev {
                SwarmEvent::NewListenAddr { address, .. } => {
                    if let Some(tx) = addr_tx_opt.take() {
                        let _ = tx.send(address);
                    }
                }
                SwarmEvent::Behaviour(MockReplayBehaviourEvent::MainnetRr(
                    RrEvent::Message {
                        message: RrMessage::Request { request, channel, .. },
                        ..
                    },
                )) => {
                    let resp = match request {
                        NockchainRequest::AuthenticatedGossip { .. } => {
                            NockchainResponse::Ack { acked: true }
                        }
                        NockchainRequest::BatchRequest { items, .. } => {
                            let mut results = Vec::with_capacity(items.len());
                            for item in items {
                                let res = match decode_mainnet_request_message(&item.message) {
                                    Ok(DecodedMainnetRequest::BlockByHeight(h)) => {
                                        if let Some((_, d, jam)) =
                                            advertised_pages.iter().find(|(ph, _, _)| *ph == h)
                                        {
                                            let msg =
                                                encode_heard_block_with_pow_message(jam, None)
                                                    .expect("encode");
                                            BatchResultItem {
                                                item_id: item.item_id,
                                                status: BatchResultStatus::Result,
                                                error: None,
                                                envelope: Some(ResponseEnvelope::heard_block(
                                                    d.to_base58(),
                                                    msg,
                                                )),
                                            }
                                        } else {
                                            BatchResultItem {
                                                item_id: item.item_id,
                                                status: BatchResultStatus::NotFound,
                                                error: None,
                                                envelope: None,
                                            }
                                        }
                                    }
                                    Ok(
                                        DecodedMainnetRequest::BlockRangeWithTxs {
                                            start_height,
                                            ..
                                        }
                                        | DecodedMainnetRequest::BlockRange { start_height, .. },
                                    ) if start_height >= empty_from_height => BatchResultItem {
                                        item_id: item.item_id,
                                        status: BatchResultStatus::NotFound,
                                        error: None,
                                        envelope: None,
                                    },
                                    _ => BatchResultItem {
                                        item_id: item.item_id,
                                        status: BatchResultStatus::NotFound,
                                        error: None,
                                        envelope: None,
                                    },
                                };
                                results.push(res);
                            }
                            NockchainResponse::BatchResult { results }
                        }
                    };
                    let _ = swarm.behaviour_mut().mainnet_rr.send_response(channel, resp);
                }
                _ => {}
            }
        }
    });

    let addr = tokio::time::timeout(Duration::from_secs(5), addr_rx)
        .await
        .expect("empty-liar listen timeout")
        .expect("empty-liar addr");
    (peer_id, addr, task)
}

/// Regression test for Byzantine tip-height outlier filtering:
/// 1. `discover_mainnet_tip` rejects & penalizes a peer returning height `0` on high probes
///    (`65_536`, `134_217_727`, etc.) without poisoning `target_tip` or `highest_seen_height`!
/// 2. `sync_from_mainnet` penalizes a peer that claims a higher tip but returns `NotFound`/empty
///    ranges, does NOT demote honest peers, and exits catch-up cleanly at the honest tip!
#[tokio::test]
async fn discover_mainnet_tip_rejects_mismatched_heights_and_recovers_from_empty_liar() {
    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let (b1_tpl_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 1).expect("h1"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode mainnet g0");
    let (g0_page, g0_jam) = build_synthetic_genesis(&mainnet_g0);
    let cb_template = Page::decode_jam(&b1_tpl_hdr).expect("b1 tpl").coinbase;

    let (b1_page, b1_jam) = build_synthetic_v0_child(&g0_page, &cb_template, 11, 60);
    let (b2_page, b2_jam) = build_synthetic_v0_child(&b1_page, &cb_template, 12, 60);
    let (b3_page, b3_jam) = build_synthetic_v0_child(&b2_page, &cb_template, 13, 60);
    let (b4_page, b4_jam) = build_synthetic_v0_child(&b3_page, &cb_template, 14, 60);
    let (b5_page, b5_jam) = build_synthetic_v0_child(&b4_page, &cb_template, 15, 60);
    let (b6_page, b6_jam) = build_synthetic_v0_child(&b5_page, &cb_template, 16, 60);

    let honest_chain = vec![
        (0u64, g0_page.digest, g0_jam.clone()),
        (1, b1_page.digest, b1_jam),
        (2, b2_page.digest, b2_jam),
        (3, b3_page.digest, b3_jam),
        (4, b4_page.digest, b4_jam),
    ];
    let mut extended_chain = honest_chain.clone();
    extended_chain.push((5, b5_page.digest, b5_jam));
    extended_chain.push((6, b6_page.digest, b6_jam));

    let validator = make_test_validator(false, false);

    let dir_honest = tempdir().expect("dir_honest");
    let store_honest = Arc::new(
        NockrStore::open(StorageConfig::new(dir_honest.path()).with_mode(StorageMode::Archive))
            .expect("store_honest"),
    );
    for (_, _, jam_bytes) in &honest_chain {
        let v = validator
            .validate_block(&store_honest, jam_bytes.clone(), None, Vec::new(), false)
            .expect("validate honest");
        store_honest.commit_block(v.bundle).expect("commit honest");
    }

    let dir_syncer = tempdir().expect("dir_syncer");
    let store_syncer = Arc::new(
        NockrStore::open(StorageConfig::new(dir_syncer.path()).with_mode(StorageMode::Archive))
            .expect("store_syncer"),
    );
    let vg0 = validator
        .validate_block(&store_syncer, g0_jam.clone(), None, Vec::new(), false)
        .expect("validate g0");
    store_syncer.commit_block(vg0.bundle).expect("commit g0");

    // Part 1: Peer returning height 0 for high probes MUST be rejected & penalized immediately!
    let (spoof_peer, spoof_addr, spoof_task) =
        spawn_height_mismatch_spoof_peer((g0_page.digest, g0_jam.clone())).await;
    let node_honest = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_honest),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn honest");
    let node_syncer = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_syncer),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn syncer");

    let honest_peer = node_honest.local_peer_id();
    let honest_addr = node_honest.listen_addrs().into_iter().next().expect("honest addr");

    node_syncer.dial(spoof_addr).await.expect("dial spoof");
    wait_for_mainnet_identified(&node_syncer, spoof_peer).await;

    let err = node_syncer
        .discover_mainnet_tip(spoof_peer)
        .await
        .expect_err("discover_mainnet_tip MUST reject height-0 mismatch on high probe");
    assert!(
        matches!(err, nockr_p2p::P2pError::Codec(_)),
        "expected Codec error on height mismatch, got {err:?}"
    );
    assert!(
        node_syncer.scorer().score(&spoof_peer) < 0,
        "height-spoofing peer MUST be penalized with MalformedFrame"
    );
    assert_eq!(
        node_syncer.sync_progress().highest_seen_height,
        0,
        "spoofed height probe MUST NOT poison highest_seen_height"
    );

    // Part 2: Connect honest peer (tip 4) AND empty-range liar (claims tip 6, returns NotFound >= 5).
    // `sync_from_mainnet` MUST sync 1..=4 cleanly, penalize the empty-range liar at next_h=5,
    // keep the honest peer positive, and exit catch-up cleanly at tip 4!
    let (liar_peer, liar_addr, liar_task) =
        spawn_empty_range_liar_peer(extended_chain, 5).await;
    node_syncer.dial(honest_addr).await.expect("dial honest");
    node_syncer.dial(liar_addr).await.expect("dial liar");
    wait_for_mainnet_identified(&node_syncer, honest_peer).await;
    wait_for_mainnet_identified(&node_syncer, liar_peer).await;

    let report = tokio::time::timeout(
        Duration::from_secs(15),
        node_syncer.sync_from_mainnet(MainnetSyncOptions {
            start_height: None,
            max_blocks: None,
            batch_size: 4,
            peer_wait_timeout: Duration::from_secs(5),
            follow_tip: false,
        }),
    )
    .await
    .expect("sync_from_mainnet must not stall")
    .expect("sync_from_mainnet must exit catch-up cleanly at honest tip");

    assert_eq!(report.blocks_synced, 4);
    assert_eq!(report.end_height, 4);
    assert_eq!(report.mainnet_tip_height, 4);
    assert_eq!(store_syncer.tip().expect("tip"), Some((4, b4_page.digest)));
    assert!(
        node_syncer.scorer().score(&liar_peer) < 0,
        "peer claiming tip 6 but returning empty range at 5 MUST be penalized"
    );
    assert!(
        node_syncer.scorer().score(&honest_peer) > 0,
        "honest peer at tip 4 MUST retain positive score"
    );

    liar_task.abort();
    spoof_task.abort();
    node_syncer.shutdown().await;
    node_honest.shutdown().await;
}

/// Regression test for concurrent P2P block-sync exclusion:
/// A single `BatchRequest` containing multiple `BlockRangeWithTxs` items + `BlockByHeight` items
/// MUST enforce a cumulative cap of `<= MAINNET_MAX_RANGE_LEN (128)` total blocks served across
/// the entire `BatchRequest` (eliminating `64 × 128` amplification per EquiX PoW!).
#[tokio::test]
async fn batch_request_enforces_cumulative_128_block_cap() {
    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let (b1_tpl_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 1).expect("h1"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode mainnet g0");
    let (mut cur_page, cur_jam) = build_synthetic_genesis(&mainnet_g0);
    let cb_template = Page::decode_jam(&b1_tpl_hdr).expect("b1 tpl").coinbase;

    let validator = make_test_validator(false, false);
    let dir_srv = tempdir().expect("dir_srv");
    let dir_cli = tempdir().expect("dir_cli");
    let store_srv = Arc::new(
        NockrStore::open(StorageConfig::new(dir_srv.path()).with_mode(StorageMode::Archive))
            .expect("store_srv"),
    );
    let store_cli = Arc::new(
        NockrStore::open(StorageConfig::new(dir_cli.path()).with_mode(StorageMode::Archive))
            .expect("store_cli"),
    );

    // Seed 140 synthetic blocks (heights 0..=139) onto server.
    let vg0 = validator
        .validate_block(&store_srv, cur_jam, None, Vec::new(), false)
        .expect("validate g0");
    store_srv.commit_block(vg0.bundle).expect("commit g0");
    for idx in 1u64..140 {
        let (next_page, next_jam) = build_synthetic_v0_child(&cur_page, &cb_template, idx, 60);
        let v = validator
            .validate_block(&store_srv, next_jam, None, Vec::new(), false)
            .expect("validate synthetic block");
        store_srv.commit_block(v.bundle).expect("commit synthetic block");
        cur_page = next_page;
    }

    let server = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_srv),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn server");
    let client = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_cli),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn client");

    let server_peer = server.local_peer_id();
    let server_addr = server.listen_addrs().into_iter().next().expect("server addr");
    client.dial(server_addr).await.expect("dial server");
    wait_for_mainnet_identified(&client, server_peer).await;

    // Request 4 ranges of 50 blocks each (200 blocks requested!) + 1 BlockByHeight(0) in ONE BatchRequest!
    let items = vec![
        BatchRequestItem {
            item_id: 1,
            message: encode_block_range_with_txs_req(0, 50).expect("range 1"),
        },
        BatchRequestItem {
            item_id: 2,
            message: encode_block_range_with_txs_req(50, 50).expect("range 2"),
        },
        BatchRequestItem {
            item_id: 3,
            message: encode_block_range_with_txs_req(100, 50).expect("range 3"),
        },
        BatchRequestItem {
            item_id: 4,
            message: encode_block_range_with_txs_req(0, 50).expect("range 4"),
        },
        BatchRequestItem {
            item_id: 5,
            message: encode_block_by_height_req(0).expect("block 0"),
        },
    ];

    let results = client
        .mainnet_send_batch(server_peer, items)
        .await
        .expect("send batch");
    assert_eq!(results.len(), 5);

    let count_item_blocks = |res: &BatchResultItem| -> usize {
        match (&res.status, &res.envelope) {
            (BatchResultStatus::Result, Some(env))
                if env.kind == EnvelopeKind::HeardBlockRangeWithTxs =>
            {
                env.range_blocks.as_ref().map_or(0, Vec::len)
            }
            (BatchResultStatus::Result, Some(env))
                if env.kind == EnvelopeKind::HeardBlock
                    || env.kind == EnvelopeKind::HeardBlockWithTxs =>
            {
                1
            }
            _ => 0,
        }
    };

    let c1 = count_item_blocks(&results[0]);
    let c2 = count_item_blocks(&results[1]);
    let c3 = count_item_blocks(&results[2]);
    let c4 = count_item_blocks(&results[3]);
    let c5 = count_item_blocks(&results[4]);
    let total_served = c1 + c2 + c3 + c4 + c5;

    assert_eq!(c1, 50, "item 1 should serve 50 blocks");
    assert_eq!(c2, 50, "item 2 should serve 50 blocks");
    assert_eq!(c3, 28, "item 3 MUST truncate to remaining 28 blocks (128 cap)");
    assert_eq!(c4, 0, "item 4 MUST be capped once 128 blocks served");
    assert_eq!(results[3].status, BatchResultStatus::NotFound);
    assert_eq!(c5, 0, "item 5 BlockByHeight MUST be capped once 128 blocks served");
    assert_eq!(results[4].status, BatchResultStatus::NotFound);
    assert_eq!(
        total_served,
        usize::from(MAINNET_MAX_RANGE_LEN),
        "total blocks served across entire BatchRequest MUST NOT exceed 128"
    );

    client.shutdown().await;
    server.shutdown().await;
}

/// Regression test for unlinked block rejection and anchor bounds:
/// 1. A competing heavier block carrying non-empty fake `tx_ids` AND an invalid header digest /
///    coinbase MUST immediately ban the announcing peer (`ScoreAction::InvalidPow`) BEFORE
///    chasing missing txs or ancestors!
/// 2. Untrusted gossip MUST NOT poison `sync_progress().highest_seen_height` before verification!
#[tokio::test]
async fn invalid_competing_fake_tx_block_banned_before_chase_and_no_tip_poison() {
    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let (b1_tpl_hdr, _, _) = decode_fixture_block(blocks.iter().find(|b| b.height == 1).expect("h1"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode g0");
    let (g0_page, g0_jam) = build_synthetic_genesis(&mainnet_g0);
    let cb_template = Page::decode_jam(&b1_tpl_hdr).expect("b1 tpl").coinbase;
    let (a1_page, a1_jam) = build_synthetic_v0_child(&g0_page, &cb_template, 501, 60);

    let validator = make_test_validator(false, false);
    let dir_victim = tempdir().expect("dir_victim");
    let dir_evil = tempdir().expect("dir_evil");
    let store_victim = Arc::new(
        NockrStore::open(StorageConfig::new(dir_victim.path()).with_mode(StorageMode::Archive))
            .expect("store_victim"),
    );
    let store_evil = Arc::new(
        NockrStore::open(StorageConfig::new(dir_evil.path()).with_mode(StorageMode::Archive))
            .expect("store_evil"),
    );

    for st in [&store_victim, &store_evil] {
        let vg = validator
            .validate_block(st, g0_jam.clone(), None, Vec::new(), false)
            .expect("validate g0");
        st.commit_block(vg.bundle).expect("commit g0");
    }
    let va1 = validator
        .validate_block(&store_victim, a1_jam, None, Vec::new(), false)
        .expect("validate a1");
    store_victim.commit_block(va1.bundle).expect("commit a1");

    let victim = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_victim),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn victim");
    let evil = spawn_p2p_node(
        make_local_config(None, false),
        Arc::clone(&store_evil),
        Arc::clone(&validator),
        make_test_mempool(),
    )
    .await
    .expect("spawn evil");

    let victim_peer = victim.local_peer_id();
    let evil_peer = evil.local_peer_id();
    let victim_addr = victim.listen_addrs().into_iter().next().expect("victim addr");
    evil.dial(victim_addr).await.expect("dial victim");
    wait_for_mainnet_identified(&evil, victim_peer).await;
    wait_for_mainnet_identified(&victim, evil_peer).await;

    // Craft a competing heavier block at height 50 with a non-empty fake `tx_ids` AND a forged
    // (non-matching) digest; verifies `if blk.tx_ids.is_empty()` cannot be bypassed the `if blk.tx_ids.is_empty()` guard!
    let mut forged = a1_page.clone();
    forged.height = 50;
    forged.parent = test_digest(555_001);
    forged.tx_ids = vec![test_digest(999_999)];
    forged.accumulated_work = BigNum(&a1_page.accumulated_work.0 + 999_999_999u64);
    forged.digest = test_digest(888_888); // deliberately bogus digest!
    let forged_jam = forged
        .encode_header_without_pow_jam()
        .expect("encode forged jam");
    let forged_heard = encode_heard_block_with_pow_message(&forged_jam, None)
        .expect("encode forged heard")
        .into_vec();

    let acked = evil
        .mainnet_send_gossip(victim_peer, forged_heard)
        .await
        .expect("send forged gossip");
    assert!(acked);

    // Victim MUST ban `evil_peer` immediately (no 10s tx-fetch stall!) without poisoning tip!
    let mut banned = false;
    for _ in 0..40 {
        if victim.scorer().is_banned(&evil_peer) {
            banned = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        banned,
        "victim MUST immediately ban peer for invalid competing fake-tx block before ancestor chase"
    );
    assert!(
        victim.sync_progress().highest_seen_height <= 1,
        "untrusted gossip block at height 50 MUST NOT poison highest_seen_height (got {})",
        victim.sync_progress().highest_seen_height
    );
    assert_eq!(store_victim.tip().expect("tip"), Some((1, a1_page.digest)));

    evil.shutdown().await;
    victim.shutdown().await;
}

#[tokio::test]
async fn tip_moved_non_punitive_and_zstd_wlog_cap() {
    use futures::io::Cursor;
    use libp2p::request_response::Codec;
    use nockr_p2p::protocol::{NOCKR_SYNC_PROTOCOL, WireBlock, ZstdSyncCodec};
    use nockr_p2p::staged_sync::StagedSyncPipeline;
    use nockr_p2p::P2pError;
    use std::io::Write;
    use tokio::sync::Semaphore;

    // 1. Prevalidate block B1 extending genesis G0 unlocked; concurrently commit a
    //    competing sibling B1' at height 1; `commit_prevalidated_batch` MUST return non-punitive
    //    `P2pError::TipMoved` (NOT `P2pError::Consensus`) so honest sync peers are never banned!
    let blocks = load_golden_blocks();
    let (raw_g0_hdr, _, _) =
        decode_fixture_block(blocks.iter().find(|b| b.height == 0).expect("h0"));
    let (b1_tpl_hdr, _, _) =
        decode_fixture_block(blocks.iter().find(|b| b.height == 1).expect("h1"));
    let mainnet_g0 = Page::decode_jam(&raw_g0_hdr).expect("decode g0");
    let (g0_page, g0_jam) = build_synthetic_genesis(&mainnet_g0);
    let cb_template = Page::decode_jam(&b1_tpl_hdr).expect("b1 tpl").coinbase;

    let dir = tempdir().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("open store"),
    );
    let validator = make_test_validator(false, false);
    let mempool = make_test_mempool();

    let vg0 = validator
        .validate_block(&store, g0_jam, None, Vec::new(), false)
        .expect("validate g0");
    store.commit_block(vg0.bundle).expect("commit g0");

    let (b1_page, b1_jam) = build_synthetic_v0_child(&g0_page, &cb_template, 601, 60);
    let (b1_alt_page, b1_alt_jam) = build_synthetic_v0_child(&g0_page, &cb_template, 602, 65);
    assert_ne!(b1_page.digest, b1_alt_page.digest);

    let pipeline = StagedSyncPipeline::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        false,
    );
    let pre = pipeline
        .prevalidate_batch_unlocked(vec![WireBlock {
            height: b1_page.height,
            digest: b1_page.digest,
            raw_header_jam: b1_jam,
            raw_pow_jam: None,
            raw_txs_jam: Vec::new(),
        }])
        .expect("prevalidate b1 against g0");

    // Simulate concurrent live gossip committing competing sibling `b1_alt` before `commit_prevalidated_batch`.
    let vb1_alt = validator
        .validate_block(&store, b1_alt_jam, None, Vec::new(), false)
        .expect("validate b1_alt");
    store.commit_block(vb1_alt.bundle).expect("commit b1_alt");

    let err = pipeline
        .commit_prevalidated_batch(pre)
        .expect_err("concurrent sibling tip move must abort commit cleanly");
    assert!(
        matches!(err, P2pError::TipMoved),
        "concurrent tip move MUST return non-punitive P2pError::TipMoved, got {err:?}"
    );

    // 1b. A peer supplying `[honest B2 extending B1', disconnected bogus B3]` MUST NOT
    //     evade banning via `P2pError::TipMoved` when `B2` gets committed concurrently!
    let (b2_good_page, b2_good_jam) = build_synthetic_v0_child(&b1_alt_page, &cb_template, 603, 60);
    let (b3_bogus_page, b3_bogus_jam) = build_synthetic_v0_child(&b1_page, &cb_template, 604, 65);
    // Make `b3_bogus` at height 3 with a disconnected parent (not `b2_good_page.digest`):
    let mut b3_disc = b3_bogus_page.clone();
    b3_disc.height = 3;
    b3_disc.parent = test_digest(777_777);
    b3_disc.digest = b3_disc.compute_digest().expect("b3_disc digest");
    let b3_disc_jam = b3_disc.encode_header_without_pow_jam().expect("b3_disc jam");
    let _ = b3_bogus_jam;

    let pre_mixed = pipeline
        .prevalidate_batch_unlocked(vec![
            WireBlock {
                height: b2_good_page.height,
                digest: b2_good_page.digest,
                raw_header_jam: b2_good_jam.clone(),
                raw_pow_jam: None,
                raw_txs_jam: Vec::new(),
            },
            WireBlock {
                height: b3_disc.height,
                digest: b3_disc.digest,
                raw_header_jam: b3_disc_jam,
                raw_pow_jam: None,
                raw_txs_jam: Vec::new(),
            },
        ])
        .expect("prevalidate mixed batch");
    // Concurrently commit honest `b2_good`:
    let vb2_good = validator
        .validate_block(&store, b2_good_jam, None, Vec::new(), false)
        .expect("validate b2_good");
    store.commit_block(vb2_good.bundle).expect("commit b2_good");
    let err_mixed = pipeline
        .commit_prevalidated_batch(pre_mixed)
        .expect_err("disconnected second block MUST fail with Consensus, NOT TipMoved");
    assert!(
        matches!(err_mixed, P2pError::Consensus(_)),
        "internally disconnected batch MUST return punitive P2pError::Consensus, got {err_mixed:?}"
    );

    // 1c. With `allow_bootstrap_anchor = true` and a live tip at height 2,
    //     (i) an unlinked block at height 3 (`parent != b2_good`) MUST fail with `Consensus` (NOT `TipMoved`),
    //     (ii) a valid block fetched against `fetch_tip = Some((1, b1_alt))` while tip moved in flight
    //     to `(2, b2_good)` MUST return non-punitive `P2pError::TipMoved`!
    let anchor_pipeline = StagedSyncPipeline::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        true,
    );
    let mut unlinked_h3 = build_synthetic_v0_child(&b2_good_page, &cb_template, 605, 60).0;
    unlinked_h3.parent = test_digest(888_888);
    unlinked_h3.digest = unlinked_h3.compute_digest().expect("unlinked_h3 digest");
    let unlinked_h3_jam = unlinked_h3
        .encode_header_without_pow_jam()
        .expect("unlinked_h3 jam");
    let pre_unlinked = anchor_pipeline
        .prevalidate_batch_unlocked(vec![WireBlock {
            height: unlinked_h3.height,
            digest: unlinked_h3.digest,
            raw_header_jam: unlinked_h3_jam,
            raw_pow_jam: None,
            raw_txs_jam: Vec::new(),
        }])
        .expect("prevalidate unlinked_h3");
    let err_unlinked = anchor_pipeline
        .commit_prevalidated_batch(pre_unlinked)
        .expect_err("unlinked h3 under bootstrap anchor must fail");
    assert!(
        matches!(err_unlinked, P2pError::Consensus(_)),
        "unlinked block under allow_bootstrap_anchor MUST return Consensus, got {err_unlinked:?}"
    );

    // In-flight tip move: `b2_sib` extended `b1_alt` when fetched, tip moved to `b2_good` before prevalidate.
    let (b2_sib_page, b2_sib_jam) = build_synthetic_v0_child(&b1_alt_page, &cb_template, 606, 65);
    let pre_inflight = anchor_pipeline
        .prevalidate_batch_unlocked_against_tip(
            vec![WireBlock {
                height: b2_sib_page.height,
                digest: b2_sib_page.digest,
                raw_header_jam: b2_sib_jam,
                raw_pow_jam: None,
                raw_txs_jam: Vec::new(),
            }],
            Some(Some((b1_alt_page.height, b1_alt_page.digest))),
        )
        .expect("prevalidate in-flight b2_sib");
    let err_inflight = anchor_pipeline
        .commit_prevalidated_batch(pre_inflight)
        .expect_err("in-flight tip move must return TipMoved");
    assert!(
        matches!(err_inflight, P2pError::TipMoved),
        "batch valid against fetch_tip before in-flight move MUST return TipMoved, got {err_inflight:?}"
    );

    // 2. A tiny Zstd frame declaring `windowLog = 27` (128 MiB > 8 MiB request cap)
    //    MUST be rejected immediately by `ZstdSyncCodec::read_request`!
    let mut enc = zstd::stream::write::Encoder::new(Vec::new(), 1).expect("zstd enc");
    enc.window_log(27).expect("set wlog=27");
    enc.write_all(b"tiny payload").expect("write");
    let comp = enc.finish().expect("finish");
    let mut wire = Vec::with_capacity(8 + comp.len());
    wire.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    wire.extend_from_slice(&(12u32).to_le_bytes());
    wire.extend_from_slice(&comp);

    let sem = Arc::new(Semaphore::new(1));
    let mut codec = ZstdSyncCodec::new(Arc::clone(&sem));
    let mut cur = Cursor::new(wire);
    let err_wlog = codec
        .read_request(&NOCKR_SYNC_PROTOCOL, &mut cur)
        .await
        .expect_err("windowLog=27 frame MUST be rejected by request window_log_max(23)");
    assert_eq!(err_wlog.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(
        sem.available_permits(),
        1,
        "owned permit moved into spawn_blocking must be released cleanly on error"
    );
}
