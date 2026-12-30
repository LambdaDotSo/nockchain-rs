//! Live dual-protocol `libp2p` QUIC v1 P2P network engine (`P2pNode` + `P2pHandle`).
//!
//! Runs a non-blocking Tokio swarm with:
//! - QUIC v1 + DNS transport (`/ip4/.../udp/.../quic-v1`, `/dnsaddr/...`)
//! - Live Nockchain mainnet `/nockchain-2-req-res` CBOR + EquiX wire protocol
//! - Native `/nock/sync/3` Zstd-compressed range sync & `Inv`/`GetData` tx relay
//! - Mainnet discovery & identity (`/nockchain-1-kad`, `/nockchain-1-identify`, `ping`)
//! - Per-peer & per-IP DoS protection (`PeerScorer`)
//! - Pipelined prefetch + Rayon parallel PoW/tx [`StagedSyncPipeline`]

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::{AsyncRead, AsyncWrite, StreamExt};
use libp2p::kad::store::MemoryStore;
use libp2p::multiaddr::Protocol;
use libp2p::request_response::{
    self, Event as RrEvent, InboundFailure, Message as RrMessage, OutboundFailure,
    OutboundRequestId, ProtocolSupport, ResponseChannel,
};
use libp2p::swarm::{ConnectionId, NetworkBehaviour, SwarmEvent};
use libp2p::{identify, kad, ping, Multiaddr, PeerId, Swarm, SwarmBuilder};
use nockr_consensus::{
    active_asert_anchor, is_plausible_parentless_zk_target, BlockValidator, ConsensusError,
    PrevalidatedHeader,
};
use nockr_mempool::{Mempool, MempoolError};
use nockr_primitives::block::{CoinbaseSplit, Page, PuzzleKind};
use nockr_primitives::constants::{checkpoint_at, HARDEN_PHASE_HEIGHT, V1_PHASE_HEIGHT};
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{BigNum, NoteName};
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StorageError, StorageMode, StoredHeader,
};
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot, watch, Notify, Semaphore};
use tracing::{debug, info, warn};

use crate::error::P2pError;
use crate::identity::{
    load_or_create_keypair, PeerBook, PersistedPeer, PEER_BOOK_FILENAME,
};
use crate::mainnet_wire::{
    build_batch_request, build_gossip_request, decode_gossip_message, decode_heard_block_message,
    decode_heard_elders_message, decode_heard_tx_message, decode_mainnet_request_message,
    encode_block_by_height_req, encode_block_range_with_txs_req,
    encode_block_with_txs_by_height_req, encode_elders_by_id_req,
    encode_heard_block_with_pow_message, encode_heard_elders_message, encode_heard_tx_message,
    encode_raw_tx_by_id_req, verify_inbound_pow, BatchErrorClass, BatchRequestItem,
    BatchResultItem, BatchResultStatus, BundledBlockWithTxs, BundledTxEnvelope, DecodedGossip,
    DecodedHeardBlock, DecodedHeardElders, DecodedMainnetRequest, EnvelopeKind, MainnetCborCodec,
    NockchainRequest, NockchainResponse, ResponseEnvelope, HEARD_ELDERS_MAX_IDS,
    MAINNET_MAX_RANGE_LEN, MAINNET_REQ_RES_PROTOCOL,
};
use crate::protocol::{
    SyncRequest, SyncResponse, WireBlock, ZstdSyncCodec, LEGACY_IDENTIFY_PROTOCOL,
    LEGACY_KAD_PROTOCOL, MAX_BLOCKS_PER_RANGE_REQUEST, MAX_DECOMPRESSED_FRAME_BYTES,
    MAX_HEADERS_PER_REQUEST, MAX_SYNC_RESPONSE_BYTES, MAX_TX_INV_ITEMS, NOCKR_SYNC_PROTOCOL,
};
use crate::scoring::{PeerScorer, PeerScorerConfig, ScoreAction};
use crate::staged_sync::{BatchIngestMetrics, StagedSyncPipeline, SyncProgress};

/// RAII wrapper around a spawned Tokio prefetch task that aborts the task automatically on drop
/// (covering early `?` returns, loop exits, and outer future cancellation).
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> AbortOnDrop<T> {
    fn new(handle: tokio::task::JoinHandle<T>) -> Self {
        Self(handle)
    }

    fn abort(&self) {
        self.0.abort();
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl<T> std::future::Future for AbortOnDrop<T> {
    type Output = Result<T, tokio::task::JoinError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.0).poll(cx)
    }
}

/// Configuration for [`P2pNode`].
#[derive(Clone, Debug)]
pub struct P2pConfig {
    pub listen_addrs: Vec<Multiaddr>,
    pub bootnodes: Vec<Multiaddr>,
    pub agent_version: String,
    pub scorer: PeerScorerConfig,
    /// Allow syncing chains bootstrapped at non-zero height (e.g., anchor/tip-window sync).
    pub allow_bootstrap_anchor: bool,
    /// Optional directory for persistent Ed25519 identity (`p2p_identity.key`) and peer book
    /// (`peers.json`). When `None`, the node uses an ephemeral keypair and in-memory peer book.
    pub data_dir: Option<PathBuf>,
}

impl Default for P2pConfig {
    fn default() -> Self {
        let addr: Multiaddr = "/ip4/0.0.0.0/udp/0/quic-v1"
            .parse()
            .unwrap_or_else(|_| Multiaddr::empty());
        Self {
            listen_addrs: vec![addr],
            bootnodes: Vec::new(),
            agent_version: concat!("nockchain-rs/", env!("CARGO_PKG_VERSION")).to_string(),
            scorer: PeerScorerConfig::default(),
            allow_bootstrap_anchor: false,
            data_dir: None,
        }
    }
}

/// Options controlling a live mainnet sync / benchmark run.
#[derive(Clone, Debug)]
pub struct MainnetSyncOptions {
    /// First height to sync (`None` = resume after local tip, or `0` if DB is empty).
    pub start_height: Option<u64>,
    /// Maximum number of blocks to sync before returning (`None` = sync to tip and follow live).
    pub max_blocks: Option<u64>,
    /// Blocks requested per `BlockRangeWithTxs` batch (clamped to `1..=128`).
    pub batch_size: u8,
    /// Timeout waiting for at least one mainnet peer to connect.
    pub peer_wait_timeout: Duration,
    /// Keep following new tip blocks after catching up (ignored if `max_blocks` is set).
    pub follow_tip: bool,
}

impl Default for MainnetSyncOptions {
    fn default() -> Self {
        Self {
            start_height: None,
            max_blocks: None,
            batch_size: 32,
            peer_wait_timeout: Duration::from_secs(30),
            follow_tip: true,
        }
    }
}

/// Complete live mainnet sync & benchmark telemetry report.
#[derive(Clone, Debug, Default, Serialize)]
pub struct MainnetSyncReport {
    pub start_height: u64,
    pub end_height: u64,
    pub mainnet_tip_height: u64,
    pub blocks_synced: u64,
    pub skipped_existing: u64,
    pub zk_blocks: u64,
    pub ai_blocks: u64,
    pub txs_verified: u64,
    pub sigs_verified: u64,
    pub wire_bytes_downloaded: u64,
    pub elapsed_secs: f64,
    pub download_secs: f64,
    pub pow_verify_secs: f64,
    pub commit_secs: f64,
    pub blocks_per_sec: f64,
    pub total_disk_bytes: u64,
    pub mdbx_file_bytes: u64,
    pub static_total_bytes: u64,
    pub compression_ratio: f64,
    pub live_utxo_count: u64,
    pub connected_peers: usize,
    pub mainnet_peers: usize,
}

/// Live P2P telemetry snapshot.
#[derive(Clone, Debug, Default)]
pub struct P2pStats {
    pub local_peer_id: String,
    pub listen_addrs: Vec<String>,
    pub connected_peers: usize,
    pub mainnet_peers: usize,
    pub sync_progress: SyncProgress,
}

#[derive(NetworkBehaviour)]
struct NockrBehaviour {
    identify: identify::Behaviour,
    ping: ping::Behaviour,
    kad: kad::Behaviour<MemoryStore>,
    sync: request_response::Behaviour<InboundTrackedCodec<ZstdSyncCodec>>,
    mainnet_rr: request_response::Behaviour<InboundTrackedCodec<MainnetCborCodec>>,
}

/// Internal request envelope that surfaces `Codec::read_request` errors (such as the 4s Slowloris
/// `TimedOut` deadline and corrupt/truncated wire frames) through `RrEvent::Message` with the exact
/// `PeerId`. Necessary because `libp2p-request-response` 0.28 drops `InboundStreamFailed` events
/// that occur before `read_request` yields a request.
#[derive(Debug)]
enum InboundWireRequest<R> {
    Ok(R),
    ReadError(std::io::ErrorKind),
}

#[derive(Clone)]
struct InboundTrackedCodec<C> {
    inner: C,
}

impl<C> InboundTrackedCodec<C> {
    fn new(inner: C) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl<C> request_response::Codec for InboundTrackedCodec<C>
where
    C: request_response::Codec + Send + Sync,
    C::Protocol: Send + Sync,
    C::Request: Send,
    C::Response: Send,
{
    type Protocol = C::Protocol;
    type Request = InboundWireRequest<C::Request>;
    type Response = C::Response;

    async fn read_request<T>(
        &mut self,
        protocol: &Self::Protocol,
        io: &mut T,
    ) -> std::io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        match self.inner.read_request(protocol, io).await {
            Ok(req) => Ok(InboundWireRequest::Ok(req)),
            Err(err) => match err.kind() {
                std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::InvalidData
                | std::io::ErrorKind::UnexpectedEof
                | std::io::ErrorKind::WouldBlock => Ok(InboundWireRequest::ReadError(err.kind())),
                _ => Err(err),
            },
        }
    }

    async fn read_response<T>(
        &mut self,
        protocol: &Self::Protocol,
        io: &mut T,
    ) -> std::io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        self.inner.read_response(protocol, io).await
    }

    async fn write_request<T>(
        &mut self,
        protocol: &Self::Protocol,
        io: &mut T,
        req: Self::Request,
    ) -> std::io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        match req {
            InboundWireRequest::Ok(inner) => self.inner.write_request(protocol, io, inner).await,
            InboundWireRequest::ReadError(kind) => Err(std::io::Error::new(
                kind,
                "cannot serialize inbound read error as outbound request",
            )),
        }
    }

    async fn write_response<T>(
        &mut self,
        protocol: &Self::Protocol,
        io: &mut T,
        res: Self::Response,
    ) -> std::io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        self.inner.write_response(protocol, io, res).await
    }
}

/// Safe response payload cap under the 10 MB `/nockchain-2-req-res` CBOR frame limit.
const MAINNET_RESPONSE_BUDGET_BYTES: usize = 8_500_000;

/// Maximum blocks fetched/reverted in a single automatic fork reorg.
const MAX_AUTO_REORG_DEPTH: u64 = 256;

/// Maximum entries tracked in the live block gossip suppression cache.
const MAX_RECENT_GOSSIP_BLOCKS: usize = 2_048;

/// TTL for suppressing duplicate block re-gossip.
const BLOCK_GOSSIP_DEDUP_TTL: Duration = Duration::from_secs(60);

/// Periodic fallback tip-poll cadence when following the live chain tip.
const LIVE_TIP_POLL_INTERVAL: Duration = Duration::from_secs(15);

/// Periodic peer book persistence & expired-cooldown maintenance cadence.
const PEER_BOOK_FLUSH_INTERVAL: Duration = Duration::from_secs(60);

/// Periodic peer-redial & Kademlia bootstrap refresh cadence when healthy peer count drops low.
const PEER_REDIAL_INTERVAL: Duration = Duration::from_secs(20);

/// Target minimum healthy (non-cooldown, unbanned) mainnet peer count below which periodic
/// redial + Kademlia refresh triggers. Keeping >= 8 prevents NAT'd nodes from starving down
/// to a few slow/stale peers after `idle_connection_timeout` closes idle links.
const MIN_HEALTHY_PEERS: usize = 8;

/// Hard ceiling on entries stored in `SharedState::cooldown_peers`.
const MAX_COOLDOWN_PEERS: usize = 1_024;

/// Maximum consecutive consensus batch failures in `sync_from_mainnet` before aborting
/// when no healthy unbanned peers remain.
const MAX_CONSECUTIVE_CONSENSUS_FAILURES: usize = 8;

/// Global cap on concurrent inbound P2P requests across `/nock/sync/3` and `/nockchain-2-req-res`.
/// With `max_connections_per_ip = 4` and `MAX_CONCURRENT_RR_STREAMS = 2` per protocol (4 streams/conn),
/// a single IP can occupy at most `4 * 4 = 16` permits (`25%` of `64`).
pub const MAX_CONCURRENT_INBOUND_REQUESTS: usize = crate::protocol::MAX_CONCURRENT_INBOUND_REQUESTS;

/// Cap on concurrent heavy CPU/disk inbound requests offloaded to `spawn_blocking`.
const MAX_CONCURRENT_INBOUND_CPU_TASKS: usize = 16;

/// Maximum simultaneous established connections allowed per single `PeerId`.
const MAX_CONNECTIONS_PER_PEER: usize = 2;

/// Maximum total simultaneous established inbound connections across all peers.
const MAX_ESTABLISHED_INBOUND: usize = 128;

/// Maximum concurrent request-response streams per connection per protocol
/// (`/nock/sync/3` and `/nockchain-2-req-res`, so `<= 4` streams/connection total).
pub const MAX_CONCURRENT_RR_STREAMS: usize = 2;

/// Strict per-peer relay timeout in `broadcast_tx_excluding` so one slow peer never stalls tx relay.
const TX_RELAY_PEER_TIMEOUT: Duration = Duration::from_secs(3);

enum Command {
    Dial {
        addr: Multiaddr,
        reply: oneshot::Sender<Result<(), P2pError>>,
    },
    SendSyncRequest {
        peer: PeerId,
        request: SyncRequest,
        reply: oneshot::Sender<Result<SyncResponse, P2pError>>,
    },
    SendMainnetRequest {
        peer: PeerId,
        request: NockchainRequest,
        reply: oneshot::Sender<Result<NockchainResponse, P2pError>>,
    },
    DisconnectPeer {
        peer: PeerId,
    },
    RedialPeers,
    Shutdown {
        done: oneshot::Sender<()>,
    },
}

struct InboundBlockGossip {
    peer: PeerId,
    block: DecodedHeardBlock,
    inline_txs: Option<Vec<Vec<u8>>>,
}

struct InboundTxGossip {
    peer: PeerId,
    raw_tx_jam: Vec<u8>,
}

/// Separate bounded gossip queues for blocks vs transactions so unpenalized `MissingUtxo` tx
/// floods can never fill the block queue or starve live `[%heard-block]` ingestion.
#[derive(Clone)]
struct GossipQueues {
    block_tx: mpsc::Sender<InboundBlockGossip>,
    tx_tx: mpsc::Sender<InboundTxGossip>,
}

/// Hard overall wall-clock budget for chasing a competing fork's transactions and ancestors so a
/// slow/hostile peer cannot lock `orphan_permits` across multi-round timeouts.
const COMPETING_BRANCH_TOTAL_DEADLINE: Duration = Duration::from_secs(30);

/// Bounded FIFO + TTL replay cache for inbound EquiX-authenticated `/nockchain-2-req-res` requests.
const EQUIX_REPLAY_CACHE_CAP: usize = 16_384;
/// Per-peer quota inside the EquiX replay cache so one abusive peer cannot evict honest peers.
const EQUIX_REPLAY_PER_PEER_CAP: usize = 1_024;
/// TTL for EquiX replay entries (60 seconds).
const EQUIX_REPLAY_TTL: Duration = Duration::from_secs(60);
/// Maximum peer-announced `Identify` listen addresses added to Kademlia per peer.
const MAX_IDENTIFY_KAD_ADDRS_PER_PEER: usize = 4;

struct EquixReplayCache {
    global_order: VecDeque<(Instant, PeerId, [u8; 32])>,
    per_peer: HashMap<PeerId, VecDeque<(Instant, [u8; 32])>>,
    seen: HashMap<[u8; 32], Instant>,
}

impl EquixReplayCache {
    fn new() -> Self {
        Self {
            global_order: VecDeque::with_capacity(256),
            per_peer: HashMap::new(),
            seen: HashMap::with_capacity(256),
        }
    }

    fn prune_expired(&mut self, now: Instant) {
        while let Some(&(ts, old_peer, old_k)) = self.global_order.front() {
            if now.saturating_duration_since(ts) < EQUIX_REPLAY_TTL {
                break;
            }
            self.global_order.pop_front();
            if self.seen.get(&old_k) == Some(&ts) {
                self.seen.remove(&old_k);
                if let Some(q) = self.per_peer.get_mut(&old_peer) {
                    if q.front() == Some(&(ts, old_k)) {
                        q.pop_front();
                    }
                    if q.is_empty() {
                        self.per_peer.remove(&old_peer);
                    }
                }
            }
        }
        // Keep stale tombstones in `global_order` bounded under high single-peer churn.
        if self.global_order.len() > EQUIX_REPLAY_CACHE_CAP.saturating_mul(2) {
            self.global_order
                .retain(|(ts, _, k)| self.seen.get(k) == Some(ts));
        }
    }

    /// Check if `key` is already live in the replay cache using a timestamp sampled under lock.
    fn contains_now(&mut self, key: &[u8; 32]) -> bool {
        self.contains_at(key, Instant::now())
    }

    /// Check if `key` is already live in the replay cache at `now` (checked BEFORE EquiX verify).
    fn contains_at(&mut self, key: &[u8; 32], now: Instant) -> bool {
        self.prune_expired(now);
        self.seen
            .get(key)
            .is_some_and(|&ts| now.saturating_duration_since(ts) < EQUIX_REPLAY_TTL)
    }

    /// Record `key` after EquiX verification succeeds using a monotonic timestamp sampled under lock.
    fn insert_now(&mut self, peer: PeerId, key: [u8; 32]) -> bool {
        self.insert_at(peer, key, Instant::now())
    }

    /// Record `key` at `now` after EquiX verification succeeds; returns `false` if replayed.
    fn insert_at(&mut self, peer: PeerId, key: [u8; 32], now: Instant) -> bool {
        self.prune_expired(now);
        if self
            .seen
            .get(&key)
            .is_some_and(|&ts| now.saturating_duration_since(ts) < EQUIX_REPLAY_TTL)
        {
            return false;
        }
        let peer_q = self.per_peer.entry(peer).or_default();
        while peer_q.len() >= EQUIX_REPLAY_PER_PEER_CAP {
            if let Some((old_ts, old_k)) = peer_q.pop_front() {
                if self.seen.get(&old_k) == Some(&old_ts) {
                    self.seen.remove(&old_k);
                }
            }
        }
        peer_q.push_back((now, key));

        while self.seen.len() >= EQUIX_REPLAY_CACHE_CAP {
            let Some((ts, old_peer, old_k)) = self.global_order.pop_front() else {
                break;
            };
            if self.seen.get(&old_k) == Some(&ts) {
                self.seen.remove(&old_k);
                if let Some(q) = self.per_peer.get_mut(&old_peer) {
                    if q.front() == Some(&(ts, old_k)) {
                        q.pop_front();
                    }
                    if q.is_empty() {
                        self.per_peer.remove(&old_peer);
                    }
                }
            }
        }

        self.seen.insert(key, now);
        self.global_order.push_back((now, peer, key));
        true
    }
}

/// Compute the EquiX replay key for `(peer, request)` EXCLUDING the EquiX solution bytes (`pow`)
/// so a peer cannot replay multiple EquiX solutions for the same `(nonce, payload)` preimage.
fn equix_request_replay_key(peer: &PeerId, req: &NockchainRequest) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"nockr:equix-replay:v2");
    let peer_bytes = peer.to_bytes();
    hasher.update(&(peer_bytes.len() as u32).to_le_bytes());
    hasher.update(&peer_bytes);
    match req {
        NockchainRequest::AuthenticatedGossip { nonce, message, .. } => {
            hasher.update(&[0]);
            hasher.update(&nonce.to_le_bytes());
            hasher.update(&(message.len() as u64).to_le_bytes());
            hasher.update(message);
        }
        NockchainRequest::BatchRequest { nonce, items, .. } => {
            hasher.update(&[1]);
            hasher.update(&nonce.to_le_bytes());
            hasher.update(&(items.len() as u32).to_le_bytes());
            for item in items {
                hasher.update(&item.item_id.to_le_bytes());
                hasher.update(&(item.message.len() as u64).to_le_bytes());
                hasher.update(&item.message);
            }
        }
    }
    *hasher.finalize().as_bytes()
}

pub(crate) fn is_routable_ip(ip: IpAddr) -> bool {
    match crate::scoring::canonical_ip(ip) {
        IpAddr::V4(v4) => {
            let oct = v4.octets();
            let is_cgnat = oct[0] == 100 && (oct[1] & 0b1100_0000) == 64;
            !v4.is_loopback()
                && !v4.is_private()
                && !v4.is_link_local()
                && !v4.is_unspecified()
                && !v4.is_broadcast()
                && !v4.is_documentation()
                && !v4.is_multicast()
                && !is_cgnat
        }
        IpAddr::V6(v6) => {
            let seg = v6.segments();
            let is_doc = seg[0] == 0x2001 && seg[1] == 0x0db8;
            !v6.is_loopback()
                && !v6.is_unspecified()
                && !v6.is_multicast()
                && !v6.is_unique_local()
                && !v6.is_unicast_link_local()
                && !is_doc
        }
    }
}

fn is_local_dns_name(host: &str) -> bool {
    let lower = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if lower.is_empty()
        || lower == "localhost"
        || lower.ends_with(".localhost")
        || lower.ends_with(".local")
        || lower.ends_with(".internal")
        || lower.ends_with(".home.arpa")
        || !lower.contains('.')
    {
        return true;
    }
    if let Ok(ip) = lower.parse::<IpAddr>() {
        return !is_routable_ip(ip);
    }
    false
}

pub(crate) fn is_allowed_identify_addr(addr: &Multiaddr, allow_local_addrs: bool) -> bool {
    if allow_local_addrs {
        return true;
    }
    let mut has_host = false;
    for proto in addr.iter() {
        match proto {
            Protocol::Ip4(ip) => {
                has_host = true;
                if !is_routable_ip(IpAddr::V4(ip)) {
                    return false;
                }
            }
            Protocol::Ip6(ip) => {
                has_host = true;
                if !is_routable_ip(IpAddr::V6(ip)) {
                    return false;
                }
            }
            Protocol::Dns(h) | Protocol::Dns4(h) | Protocol::Dns6(h) | Protocol::Dnsaddr(h) => {
                has_host = true;
                if is_local_dns_name(h.as_ref()) {
                    return false;
                }
            }
            _ => {}
        }
    }
    has_host
}

struct MainnetInboundReply {
    channel: ResponseChannel<NockchainResponse>,
    response: NockchainResponse,
    banned_peer: Option<PeerId>,
    ip_abuse_peer: Option<PeerId>,
    ip_abuse_ips: Vec<IpAddr>,
}

struct SharedState {
    local_peer_id: PeerId,
    listen_addrs: RwLock<Vec<Multiaddr>>,
    connected_peers: RwLock<HashSet<PeerId>>,
    mainnet_peers: RwLock<HashSet<PeerId>>,
    sync_peers: RwLock<HashSet<PeerId>>,
    /// Recently responsive mainnet peers prioritized first during sync.
    preferred_peers: RwLock<Vec<PeerId>>,
    /// Peers currently in short cooldown after timing out or failing a request.
    cooldown_peers: RwLock<HashMap<PeerId, Instant>>,
    peer_book: RwLock<PeerBook>,
    recent_gossip_blocks: RwLock<HashMap<Digest, Instant>>,
    equix_replay: Mutex<EquixReplayCache>,
    reorg_lock: Arc<tokio::sync::Mutex<()>>,
    orphan_permits: Arc<Semaphore>,
    shutdown_tx: watch::Sender<bool>,
    tip_notify: Notify,
    allow_bootstrap_anchor: bool,
    enforce_checkpoints: bool,
    verify_pow: bool,
}

/// Cloneable async control handle to a running [`P2pNode`].
#[derive(Clone)]
pub struct P2pHandle {
    cmd_tx: mpsc::Sender<Command>,
    shared: Arc<SharedState>,
    scorer: Arc<PeerScorer>,
    pipeline: Arc<StagedSyncPipeline>,
    validator: Arc<BlockValidator>,
    mempool: Arc<Mempool>,
    store: Arc<NockrStore>,
}

impl P2pHandle {
    pub fn local_peer_id(&self) -> PeerId {
        self.shared.local_peer_id
    }

    /// Trigger an immediate non-blocking redial of bootnodes + persisted peers + Kademlia refresh.
    pub async fn redial_peers(&self) {
        let _ = self.cmd_tx.send(Command::RedialPeers).await;
    }

    /// Non-blocking best-effort redial trigger usable from synchronous callbacks (e.g. signal or lifecycle callbacks).
    pub fn try_redial_peers(&self) {
        let _ = self.cmd_tx.try_send(Command::RedialPeers);
    }

    /// Shared canonical chain commit/reorg lock serialized across initial sync,
    /// live gossip, automatic fork reorgs, and local block mining submissions.
    pub fn commit_lock(&self) -> Arc<tokio::sync::Mutex<()>> {
        Arc::clone(&self.shared.reorg_lock)
    }

    pub fn listen_addrs(&self) -> Vec<Multiaddr> {
        self.shared.listen_addrs.read().clone()
    }

    pub fn connected_peers(&self) -> Vec<PeerId> {
        self.shared.connected_peers.read().iter().copied().collect()
    }

    /// Connected peers verified via Identify to speak `/nockchain-2-req-res`,
    /// ordered with recently responsive peers first and cooling-down peers last.
    pub fn mainnet_peers(&self) -> Vec<PeerId> {
        let now = Instant::now();
        let raw: HashSet<PeerId> = {
            let mp = self.shared.mainnet_peers.read();
            if !mp.is_empty() {
                mp.clone()
            } else {
                self.shared.connected_peers.read().clone()
            }
        };
        let preferred = self.shared.preferred_peers.read().clone();
        let cooldown = self.shared.cooldown_peers.read();

        let mut ordered = Vec::with_capacity(raw.len());
        let mut seen = HashSet::with_capacity(raw.len());

        // 1. Preferred responsive peers not in cooldown and not banned.
        for p in preferred {
            if raw.contains(&p)
                && !self.scorer.is_banned(&p)
                && cooldown.get(&p).is_none_or(|&until| until <= now)
                && seen.insert(p)
            {
                ordered.push(p);
            }
        }
        // 2. Other active mainnet peers not in cooldown and not banned.
        for &p in &raw {
            if !self.scorer.is_banned(&p)
                && cooldown.get(&p).is_none_or(|&until| until <= now)
                && seen.insert(p)
            {
                ordered.push(p);
            }
        }
        // 3. Fallback to cooling-down (still unbanned) peers only if no others exist.
        for &p in &raw {
            if !self.scorer.is_banned(&p) && seen.insert(p) {
                ordered.push(p);
            }
        }
        ordered
    }

    fn mark_peer_responsive(&self, peer: PeerId) {
        self.shared.cooldown_peers.write().remove(&peer);
        let mut pref = self.shared.preferred_peers.write();
        pref.retain(|&p| p != peer);
        pref.insert(0, peer);
        if pref.len() > 32 {
            pref.truncate(32);
        }
    }

    fn mark_peer_slow(&self, peer: PeerId) {
        self.shared.preferred_peers.write().retain(|&p| p != peer);
        let now = Instant::now();
        let mut cooldown = self.shared.cooldown_peers.write();
        prune_cooldown_peers(&mut cooldown, now);
        if !cooldown.contains_key(&peer) && cooldown.len() >= MAX_COOLDOWN_PEERS {
            if let Some(oldest) = cooldown
                .iter()
                .min_by_key(|(_, &until)| until)
                .map(|(&k, _)| k)
            {
                cooldown.remove(&oldest);
            }
        }
        cooldown.insert(peer, now + Duration::from_secs(45));
    }

    pub fn scorer(&self) -> &PeerScorer {
        &self.scorer
    }

    pub fn sync_progress(&self) -> SyncProgress {
        self.pipeline.progress()
    }

    /// Snapshot of peers currently recorded in the node's [`PeerBook`].
    pub fn peer_book_snapshot(&self) -> Vec<PersistedPeer> {
        self.shared.peer_book.read().peers_ordered()
    }

    pub fn stats(&self) -> P2pStats {
        P2pStats {
            local_peer_id: self.shared.local_peer_id.to_string(),
            listen_addrs: self
                .shared
                .listen_addrs
                .read()
                .iter()
                .map(ToString::to_string)
                .collect(),
            connected_peers: self.shared.connected_peers.read().len(),
            mainnet_peers: self.shared.mainnet_peers.read().len(),
            sync_progress: self.pipeline.progress(),
        }
    }

    pub async fn dial(&self, addr: Multiaddr) -> Result<(), P2pError> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(Command::Dial { addr, reply: tx })
            .await
            .map_err(|_| P2pError::ChannelClosed("p2p command channel"))?;
        rx.await
            .map_err(|_| P2pError::ChannelClosed("p2p dial reply"))?
    }

    pub async fn request(
        &self,
        peer: PeerId,
        request: SyncRequest,
    ) -> Result<SyncResponse, P2pError> {
        if self.scorer.is_banned(&peer) {
            return Err(P2pError::PeerBanned(peer));
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(Command::SendSyncRequest {
                peer,
                request,
                reply: tx,
            })
            .await
            .map_err(|_| P2pError::ChannelClosed("p2p command channel"))?;
        rx.await
            .map_err(|_| P2pError::ChannelClosed("p2p request reply"))?
    }

    /// Send an EquiX-authenticated `/nockchain-2-req-res` `BatchRequest` to a live mainnet peer.
    pub async fn mainnet_send_batch(
        &self,
        peer: PeerId,
        items: Vec<BatchRequestItem>,
    ) -> Result<Vec<BatchResultItem>, P2pError> {
        if self.scorer.is_banned(&peer) {
            return Err(P2pError::PeerBanned(peer));
        }
        let expected_items = items.len();
        let local_id = self.shared.local_peer_id;
        let req = tokio::task::spawn_blocking(move || build_batch_request(&local_id, &peer, items))
            .await
            .map_err(|e| P2pError::Transport(format!("equix worker failed: {e}")))??;

        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(Command::SendMainnetRequest {
                peer,
                request: req,
                reply: tx,
            })
            .await
            .map_err(|_| P2pError::ChannelClosed("p2p command channel"))?;

        let resp = rx
            .await
            .map_err(|_| P2pError::ChannelClosed("p2p mainnet reply"))??;
        match resp {
            NockchainResponse::BatchResult { results } => {
                if results.len() > expected_items {
                    return Err(P2pError::Codec(format!(
                        "peer returned {} batch results for {} requested items",
                        results.len(),
                        expected_items
                    )));
                }
                Ok(results)
            }
            NockchainResponse::Ack { .. } => Err(P2pError::Codec(
                "unexpected Ack response to BatchRequest".into(),
            )),
        }
    }

    /// Send an EquiX-authenticated `/nockchain-2-req-res` `AuthenticatedGossip` message to `peer`.
    pub async fn mainnet_send_gossip(
        &self,
        peer: PeerId,
        message: Vec<u8>,
    ) -> Result<bool, P2pError> {
        if self.scorer.is_banned(&peer) {
            return Err(P2pError::PeerBanned(peer));
        }
        let local_id = self.shared.local_peer_id;
        let req =
            tokio::task::spawn_blocking(move || build_gossip_request(&local_id, &peer, message))
                .await
                .map_err(|e| P2pError::Transport(format!("equix gossip worker failed: {e}")))??;

        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(Command::SendMainnetRequest {
                peer,
                request: req,
                reply: tx,
            })
            .await
            .map_err(|_| P2pError::ChannelClosed("p2p command channel"))?;

        let resp = rx
            .await
            .map_err(|_| P2pError::ChannelClosed("p2p mainnet gossip reply"))??;
        match resp {
            NockchainResponse::Ack { acked } => Ok(acked),
            NockchainResponse::BatchResult { .. } => Err(P2pError::Codec(
                "unexpected BatchResult response to AuthenticatedGossip".into(),
            )),
        }
    }

    /// Fetch a single block bundled with all its transactions at `height` over `/nockchain-2-req-res`.
    pub async fn mainnet_fetch_block_with_txs_by_height(
        &self,
        peer: PeerId,
        height: u64,
    ) -> Result<Option<WireBlock>, P2pError> {
        let msg = encode_block_with_txs_by_height_req(height)?;
        let results = self
            .mainnet_send_batch(
                peer,
                vec![BatchRequestItem {
                    item_id: 1,
                    message: msg,
                }],
            )
            .await?;
        let Some(item) = results.into_iter().next() else {
            return Ok(None);
        };
        match item.status {
            BatchResultStatus::Result => {
                let Some(env) = item.envelope else {
                    return Ok(None);
                };
                if env.kind != EnvelopeKind::HeardBlockWithTxs {
                    return Err(P2pError::Codec(format!(
                        "expected HeardBlockWithTxs envelope, got {:?}",
                        env.kind
                    )));
                }
                let bundle = BundledBlockWithTxs {
                    block_id: env.block_id.unwrap_or_default(),
                    block_message: env.message,
                    tx_envelopes: env.tx_envelopes.unwrap_or_default(),
                    unincluded_tx_ids: env.unincluded_tx_ids.unwrap_or_default(),
                };
                let (mut blocks, _) = self.convert_mainnet_bundles(peer, vec![bundle]).await?;
                Ok(blocks.pop())
            }
            BatchResultStatus::NotFound | BatchResultStatus::Ack => Ok(None),
            BatchResultStatus::Error => Err(P2pError::Codec(format!(
                "peer error fetching block-with-txs at height {height}: {:?}",
                item.error
            ))),
        }
    }

    /// Fetch a single raw transaction jam by `tx_id` over `/nockchain-2-req-res`.
    pub async fn mainnet_fetch_tx_by_id(
        &self,
        peer: PeerId,
        tx_id: Digest,
    ) -> Result<Option<Vec<u8>>, P2pError> {
        let msg = encode_raw_tx_by_id_req(tx_id)?;
        let results = self
            .mainnet_send_batch(
                peer,
                vec![BatchRequestItem {
                    item_id: 1,
                    message: msg,
                }],
            )
            .await?;
        let Some(item) = results.into_iter().next() else {
            return Ok(None);
        };
        match item.status {
            BatchResultStatus::Result => {
                let Some(env) = item.envelope else {
                    return Ok(None);
                };
                if env.kind != EnvelopeKind::HeardTx {
                    return Err(P2pError::Codec(format!(
                        "expected HeardTx envelope, got {:?}",
                        env.kind
                    )));
                }
                let raw_msg = env.message.into_vec();
                let decoded = tokio::task::spawn_blocking(move || decode_heard_tx_message(&raw_msg))
                    .await
                    .map_err(|e| P2pError::Codec(format!("tx decode worker failed: {e}")))??;
                Ok(Some(decoded))
            }
            BatchResultStatus::NotFound | BatchResultStatus::Ack => Ok(None),
            BatchResultStatus::Error => Err(P2pError::Codec(format!(
                "peer error fetching tx {tx_id}: {:?}",
                item.error
            ))),
        }
    }

    /// Batch-fetch multiple raw transactions by ID over `/nockchain-2-req-res`.
    async fn mainnet_fetch_txs_by_id(
        &self,
        peer: PeerId,
        tx_ids: &[Digest],
    ) -> Result<HashMap<Digest, Vec<u8>>, P2pError> {
        let mut out = HashMap::with_capacity(tx_ids.len());
        for chunk in tx_ids.chunks(32) {
            let mut items = Vec::with_capacity(chunk.len());
            for (idx, &tid) in chunk.iter().enumerate() {
                items.push(BatchRequestItem {
                    item_id: (idx as u32) + 1,
                    message: encode_raw_tx_by_id_req(tid)?,
                });
            }
            let results = self.mainnet_send_batch(peer, items).await?;
            let mut seen_idx = vec![false; chunk.len()];
            let mut raw_envelopes: Vec<(Digest, Vec<u8>)> =
                Vec::with_capacity(results.len().min(chunk.len()));
            for res in results {
                let idx = res.item_id.saturating_sub(1) as usize;
                let Some(&tid) = chunk.get(idx) else {
                    continue;
                };
                if seen_idx[idx] {
                    continue;
                }
                if res.status == BatchResultStatus::Result {
                    if let Some(env) = res.envelope {
                        if env.kind == EnvelopeKind::HeardTx {
                            seen_idx[idx] = true;
                            raw_envelopes.push((tid, env.message.into_vec()));
                        }
                    }
                }
            }
            if !raw_envelopes.is_empty() {
                let decoded = tokio::task::spawn_blocking(move || {
                    let mut pairs = Vec::with_capacity(raw_envelopes.len());
                    for (tid, msg) in raw_envelopes {
                        if let Ok(raw_jam) = decode_heard_tx_message(&msg) {
                            pairs.push((tid, raw_jam));
                        }
                    }
                    pairs
                })
                .await
                .map_err(|e| P2pError::Codec(format!("batch tx decode worker failed: {e}")))?;
                for (tid, raw_jam) in decoded {
                    out.insert(tid, raw_jam);
                }
            }
        }
        Ok(out)
    }

    /// Query up to 24 ancestor block IDs (`Elders`) from `peer` starting at `block_id`
    /// (pass `Digest::ZERO` to probe a `nockr` peer's current canonical tip).
    pub async fn mainnet_fetch_elders(
        &self,
        peer: PeerId,
        block_id: Digest,
    ) -> Result<Option<DecodedHeardElders>, P2pError> {
        let msg = encode_elders_by_id_req(block_id, &self.shared.local_peer_id)?;
        let results = self
            .mainnet_send_batch(
                peer,
                vec![BatchRequestItem {
                    item_id: 1,
                    message: msg,
                }],
            )
            .await?;
        let Some(item) = results.into_iter().next() else {
            return Ok(None);
        };
        match item.status {
            BatchResultStatus::Result => {
                let Some(env) = item.envelope else {
                    return Ok(None);
                };
                if env.kind != EnvelopeKind::HeardElders {
                    return Err(P2pError::Codec(format!(
                        "expected HeardElders envelope, got {:?}",
                        env.kind
                    )));
                }
                Ok(Some(decode_heard_elders_message(&env.message)?))
            }
            BatchResultStatus::NotFound | BatchResultStatus::Ack => Ok(None),
            BatchResultStatus::Error => Err(P2pError::Codec(format!(
                "peer error fetching elders for {block_id}: {:?}",
                item.error
            ))),
        }
    }

    /// Query a single block header+PoW at `height` over live mainnet `/nockchain-2-req-res`.
    pub async fn mainnet_fetch_block_by_height(
        &self,
        peer: PeerId,
        height: u64,
    ) -> Result<Option<DecodedHeardBlock>, P2pError> {
        let msg = encode_block_by_height_req(height)?;
        let results = self
            .mainnet_send_batch(
                peer,
                vec![BatchRequestItem {
                    item_id: 1,
                    message: msg,
                }],
            )
            .await?;
        let Some(item) = results.into_iter().next() else {
            return Ok(None);
        };
        match item.status {
            BatchResultStatus::Result => {
                let Some(env) = item.envelope else {
                    return Ok(None);
                };
                if env.kind != EnvelopeKind::HeardBlock {
                    return Err(P2pError::Codec(format!(
                        "expected HeardBlock envelope, got {:?}",
                        env.kind
                    )));
                }
                Ok(Some(decode_heard_block_message(&env.message)?))
            }
            BatchResultStatus::NotFound => Ok(None),
            BatchResultStatus::Error => Err(P2pError::Codec(format!(
                "peer error fetching height {height}: {:?}",
                item.error
            ))),
            BatchResultStatus::Ack => Ok(None),
        }
    }

    /// Discover a live mainnet peer's tip height via fast exponential + binary search on `BlockByHeight`
    /// (with `Elders(Digest::ZERO)` fallback for anchor-bootstrapped `nockr` peers).
    ///
    /// Every intermediate probe verifies `height`, strict wire header digest, checkpoint match, and
    /// PoW presence (when enabled), and the final discovered tip block undergoes full stateless
    /// header + PoW verification before being accepted.
    pub async fn discover_mainnet_tip(&self, peer: PeerId) -> Result<Option<u64>, P2pError> {
        let (mut lo, mut lo_blk) =
            if let Some(genesis_blk) = self.mainnet_fetch_block_by_height(peer, 0).await? {
                if let Err(reason) = verify_probe_block_header(
                    &genesis_blk,
                    0,
                    self.shared.enforce_checkpoints,
                    false,
                ) {
                    warn!(
                        %peer,
                        %reason,
                        "peer returned invalid genesis probe during tip discovery; penalizing"
                    );
                    self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                    return Err(P2pError::Codec(format!(
                        "invalid genesis probe from {peer}: {reason}"
                    )));
                }
                (0u64, genesis_blk)
            } else {
                // Path A (`Elders` fallback for anchor-bootstrapped peers):
                // NEVER blindly trust `oldest_height + len - 1`: fetch and verify the claimed tip block!
                if let Ok(Some(elders)) = self.mainnet_fetch_elders(peer, Digest::ZERO).await {
                    if !elders.block_ids.is_empty() {
                        let claimed_tip = elders
                            .oldest_height
                            .saturating_add((elders.block_ids.len() - 1) as u64);
                        let Some(tip_blk) = self
                            .mainnet_fetch_block_by_height(peer, claimed_tip)
                            .await?
                        else {
                            warn!(
                                %peer,
                                claimed_tip,
                                "peer claimed tip via Elders but failed to serve block at claimed height; penalizing"
                            );
                            self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                            return Err(P2pError::Codec(format!(
                                "peer {peer} claimed tip {claimed_tip} via Elders but returned NotFound"
                            )));
                        };
                        let validator = Arc::clone(&self.validator);
                        let check_parentless_zk =
                            self.shared.verify_pow && self.shared.enforce_checkpoints;
                        let ref_zk_ctx = if check_parentless_zk {
                            self.local_reference_zk_context()
                        } else {
                            None
                        };
                        let verify_res = tokio::task::spawn_blocking(move || {
                            verify_block_header_and_pow_bounded(
                                &validator,
                                &tip_blk,
                                Some(claimed_tip),
                                check_parentless_zk,
                                ref_zk_ctx.as_ref(),
                            )
                        })
                        .await
                        .map_err(|e| {
                            P2pError::Transport(format!("tip verification worker failed: {e}"))
                        })?;
                        if let Err((action, reason)) = verify_res {
                            warn!(
                                %peer,
                                claimed_tip,
                                %reason,
                                "Elders-discovered tip block failed header/PoW verification"
                            );
                            if let Some(act) = action {
                                self.penalize_peer(peer, act).await;
                            }
                            return Err(P2pError::Codec(format!(
                                "peer {peer} Elders tip {claimed_tip} invalid: {reason}"
                            )));
                        }
                        return Ok(Some(claimed_tip));
                    }
                }
                // Path B: Anchor-synced peers with `< 24` blocks omit `Elders` (per `nockchain`
                // `inner.hoon:1355-1367`); probe our local tip height as the lower bound instead.
                let Some((local_h, _)) = self.store.tip()? else {
                    return Ok(None);
                };
                if local_h == 0 {
                    return Ok(None);
                }
                let Some(anchor_blk) = self.mainnet_fetch_block_by_height(peer, local_h).await?
                else {
                    return Ok(None);
                };
                if let Err(reason) = verify_probe_block_header(
                    &anchor_blk,
                    local_h,
                    self.shared.enforce_checkpoints,
                    self.shared.verify_pow,
                ) {
                    warn!(
                        %peer,
                        local_h,
                        %reason,
                        "peer returned invalid anchor probe during tip discovery; penalizing"
                    );
                    self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                    return Err(P2pError::Codec(format!(
                        "invalid anchor probe from {peer} at height {local_h}: {reason}"
                    )));
                }
                (local_h, anchor_blk)
            };

        // Exponential probe starting at 65_536 from genesis (resolving typical mainnet in ~2 probes),
        // or step-doubling `lo + 1, lo + 2, lo + 4, ...` for anchor-bootstrapped peers so small
        // deltas resolve in O(log(delta)) RTTs instead of overshooting to `2 * lo`.
        let anchor_mode = lo > 0;
        let mut step: u64 = 1;
        let mut probe: u64 = if anchor_mode {
            lo.saturating_add(step)
        } else {
            65_536
        };
        let mut hi: u64;
        loop {
            match self.mainnet_fetch_block_by_height(peer, probe).await? {
                Some(blk) => {
                    if let Err(reason) = verify_probe_block_header(
                        &blk,
                        probe,
                        self.shared.enforce_checkpoints,
                        self.shared.verify_pow,
                    ) {
                        warn!(
                            %peer,
                            probe,
                            returned_height = blk.height,
                            %reason,
                            "peer returned invalid probe block during tip discovery; penalizing"
                        );
                        self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                        return Err(P2pError::Codec(format!(
                            "invalid tip-discovery probe from {peer} at height {probe}: {reason}"
                        )));
                    }
                    lo = probe;
                    lo_blk = blk;
                    if anchor_mode {
                        step = step.saturating_mul(2);
                        probe = lo.saturating_add(step);
                    } else {
                        probe = probe.saturating_mul(2);
                    }
                    if probe > 100_000_000 {
                        hi = probe;
                        break;
                    }
                }
                None => {
                    hi = probe;
                    break;
                }
            }
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            match self.mainnet_fetch_block_by_height(peer, mid).await? {
                Some(blk) => {
                    if let Err(reason) = verify_probe_block_header(
                        &blk,
                        mid,
                        self.shared.enforce_checkpoints,
                        self.shared.verify_pow,
                    ) {
                        warn!(
                            %peer,
                            probe = mid,
                            returned_height = blk.height,
                            %reason,
                            "peer returned invalid binary-search probe during tip discovery; penalizing"
                        );
                        self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                        return Err(P2pError::Codec(format!(
                            "invalid tip-discovery block from {peer} at height {mid}: {reason}"
                        )));
                    }
                    lo = mid;
                    lo_blk = blk;
                }
                None => {
                    hi = mid;
                }
            }
        }

        // Verify the final discovered tip block's header digest, checkpoint, parentless ZK target
        // plausibility (when mainnet checkpoints + PoW are active), and cryptographic PoW!
        let validator = Arc::clone(&self.validator);
        let check_parentless_zk = self.shared.verify_pow && self.shared.enforce_checkpoints;
        let ref_zk_ctx = if check_parentless_zk {
            self.local_reference_zk_context()
        } else {
            None
        };
        let verify_res = tokio::task::spawn_blocking(move || {
            verify_block_header_and_pow_bounded(
                &validator,
                &lo_blk,
                Some(lo),
                check_parentless_zk,
                ref_zk_ctx.as_ref(),
            )
        })
        .await
        .map_err(|e| P2pError::Transport(format!("tip verification worker failed: {e}")))?;
        if let Err((action, reason)) = verify_res {
            warn!(
                %peer,
                tip = lo,
                %reason,
                "discovered tip block failed header/PoW verification"
            );
            if let Some(act) = action {
                self.penalize_peer(peer, act).await;
            }
            return Err(P2pError::Codec(format!(
                "peer {peer} discovered tip {lo} failed verification: {reason}"
            )));
        }

        Ok(Some(lo))
    }

    /// Fetch a contiguous range `[start_height .. start_height + len)` of full blocks with all
    /// transactions from a live mainnet peer over `/nockchain-2-req-res`.
    ///
    /// Uses `BlockRangeWithTxs` (single round-trip!), chases any `unincluded_tx_ids` via
    /// `RawTransactionById`, and falls back automatically to batched `BlockWithTxsByHeight`
    /// if a peer does not serve ranges.
    pub async fn mainnet_fetch_block_range(
        &self,
        peer: PeerId,
        start_height: u64,
        len: u8,
    ) -> Result<(Vec<WireBlock>, u64), P2pError> {
        let clamped = len.clamp(1, MAINNET_MAX_RANGE_LEN);
        let range_msg = encode_block_range_with_txs_req(start_height, clamped)?;
        let results = self
            .mainnet_send_batch(
                peer,
                vec![BatchRequestItem {
                    item_id: 1,
                    message: range_msg,
                }],
            )
            .await?;

        if let Some(item) = results.into_iter().next() {
            if item.status == BatchResultStatus::Result {
                if let Some(env) = item.envelope {
                    if env.kind == EnvelopeKind::HeardBlockRangeWithTxs {
                        if let Some(bundles) = env.range_blocks {
                            return self.convert_mainnet_bundles(peer, bundles).await;
                        }
                    }
                }
            } else if item.status == BatchResultStatus::NotFound {
                return Ok((Vec::new(), 0));
            }
        }

        // Fallback: batched `BlockWithTxsByHeight` for older peers without range support.
        let fallback_len = clamped.min(8);
        let mut items = Vec::with_capacity(usize::from(fallback_len));
        for i in 0..fallback_len {
            let h = start_height.saturating_add(u64::from(i));
            items.push(BatchRequestItem {
                item_id: u32::from(i) + 1,
                message: encode_block_with_txs_by_height_req(h)?,
            });
        }
        let fb_results = self.mainnet_send_batch(peer, items).await?;
        let mut bundles = Vec::new();
        for res in fb_results {
            if res.status == BatchResultStatus::Result {
                if let Some(env) = res.envelope {
                    if env.kind == EnvelopeKind::HeardBlockWithTxs {
                        bundles.push(BundledBlockWithTxs {
                            block_id: env.block_id.unwrap_or_default(),
                            block_message: env.message,
                            tx_envelopes: env.tx_envelopes.unwrap_or_default(),
                            unincluded_tx_ids: env.unincluded_tx_ids.unwrap_or_default(),
                        });
                    }
                }
            }
        }
        self.convert_mainnet_bundles(peer, bundles).await
    }

    async fn convert_mainnet_bundles(
        &self,
        peer: PeerId,
        bundles: Vec<BundledBlockWithTxs>,
    ) -> Result<(Vec<WireBlock>, u64), P2pError> {
        struct UnwrappedBundle {
            parts: crate::mainnet_wire::UnwrappedHeardBlockParts,
            raw_txs_jam: Vec<Vec<u8>>,
            unincluded_tx_ids: Vec<String>,
            blk_bytes: u64,
        }

        if bundles.len() > usize::from(MAINNET_MAX_RANGE_LEN) {
            return Err(P2pError::Codec(format!(
                "peer returned {} bundles exceeding max range length {}",
                bundles.len(),
                MAINNET_MAX_RANGE_LEN
            )));
        }

        // Offload multi-block single-pass `cue` + split `jam` unwrapping off the Tokio async
        // reactor onto one bounded blocking worker: validates header tx_ids bounds BEFORE
        // allocating or decoding any tx envelopes and avoids unbounded multi-core pre-PoW
        // `CONSENSUS_TX` heap fan-out.
        let unwrapped: Vec<UnwrappedBundle> =
            tokio::task::spawn_blocking(move || {
                let mut out = Vec::with_capacity(bundles.len());
                for b in bundles {
                    let mut blk_bytes = b.block_message.len() as u64;
                    let parts =
                        crate::mainnet_wire::unwrap_heard_block_to_wire_parts(&b.block_message)?;
                    let total_claimed = b
                        .tx_envelopes
                        .len()
                        .saturating_add(b.unincluded_tx_ids.len());
                    if b.tx_envelopes.len() > parts.tx_ids.len()
                        || b.unincluded_tx_ids.len() > parts.tx_ids.len()
                        || total_claimed > parts.tx_ids.len()
                    {
                        return Err(P2pError::Codec(format!(
                            "bundle at height {} claims {} included + {} unincluded txs but header commits {}",
                            parts.height,
                            b.tx_envelopes.len(),
                            b.unincluded_tx_ids.len(),
                            parts.tx_ids.len()
                        )));
                    }
                    let mut raw_txs_jam = Vec::with_capacity(total_claimed);
                    for tx_env in b.tx_envelopes {
                        blk_bytes = blk_bytes.saturating_add(tx_env.message.len() as u64);
                        raw_txs_jam.push(decode_heard_tx_message(&tx_env.message)?);
                    }
                    out.push(UnwrappedBundle {
                        parts,
                        raw_txs_jam,
                        unincluded_tx_ids: b.unincluded_tx_ids,
                        blk_bytes,
                    });
                }
                Ok::<Vec<UnwrappedBundle>, P2pError>(out)
            })
            .await
            .map_err(|e| P2pError::Codec(format!("bundle decode worker failed: {e}")))??;

        let mut wire_bytes: u64 = 0;
        let mut out = Vec::with_capacity(unwrapped.len());

        for UnwrappedBundle {
            parts,
            mut raw_txs_jam,
            unincluded_tx_ids,
            blk_bytes,
        } in unwrapped
        {
            wire_bytes = wire_bytes.saturating_add(blk_bytes);

            // Chase any transactions omitted from the bundle under the peer's response cap,
            // chunked into batches of 32 (`<= MAINNET_MAX_BATCH_ITEMS`) via `mainnet_fetch_txs_by_id`.
            // Cross-check against the header's committed `tx_ids` BEFORE issuing any outbound
            // EquiX-authenticated fetch so a malicious peer cannot stall sync with fake IDs.
            if !unincluded_tx_ids.is_empty() {
                if unincluded_tx_ids.len() > parts.tx_ids.len()
                    || raw_txs_jam.len().saturating_add(unincluded_tx_ids.len()) > parts.tx_ids.len()
                {
                    return Err(P2pError::Codec(format!(
                        "bundle at height {} claims {} included + {} unincluded txs but header commits {}",
                        parts.height,
                        raw_txs_jam.len(),
                        unincluded_tx_ids.len(),
                        parts.tx_ids.len()
                    )));
                }
                let committed_tx_ids: HashSet<Digest> = parts.tx_ids.iter().copied().collect();
                let mut unincluded_digests = Vec::with_capacity(unincluded_tx_ids.len());
                let mut seen_unincluded = HashSet::with_capacity(unincluded_tx_ids.len());
                for tid_b58 in &unincluded_tx_ids {
                    let tid = Digest::from_base58(tid_b58)
                        .map_err(|e| P2pError::Codec(format!("bad unincluded tx_id: {e}")))?;
                    if !committed_tx_ids.contains(&tid) {
                        return Err(P2pError::Codec(format!(
                            "bundle unincluded tx_id {tid} is not committed in header at height {}",
                            parts.height
                        )));
                    }
                    if seen_unincluded.insert(tid) {
                        unincluded_digests.push(tid);
                    }
                }
                let mut fetched = self
                    .mainnet_fetch_txs_by_id(peer, &unincluded_digests)
                    .await?;
                for tid in unincluded_digests {
                    let Some(raw_tx) = fetched.remove(&tid) else {
                        return Err(P2pError::Codec(format!(
                            "peer failed to serve unincluded tx {tid}"
                        )));
                    };
                    wire_bytes = wire_bytes.saturating_add(raw_tx.len() as u64);
                    raw_txs_jam.push(raw_tx);
                }
            }

            out.push(WireBlock {
                height: parts.height,
                digest: parts.digest,
                raw_header_jam: parts.raw_header_jam,
                raw_pow_jam: parts.raw_pow_jam,
                raw_txs_jam,
            });
        }
        Ok((out, wire_bytes))
    }

    /// Run live pipelined mainnet synchronization (downloads next batch concurrently while
    /// Rayon verifies all ZK-PoW STARKs, AI-PoW Plonky3 certs, and Cheetah Schnorr sigs in
    /// the current batch!), returning a complete [`MainnetSyncReport`].
    pub async fn sync_from_mainnet(
        &self,
        opts: MainnetSyncOptions,
    ) -> Result<MainnetSyncReport, P2pError> {
        let t_start = Instant::now();
        let mut shutdown_rx = self.shared.shutdown_tx.subscribe();

        // 1. Wait until at least one mainnet-capable peer connects (re-dialing immediately if low).
        if self.mainnet_peers().len() < MIN_HEALTHY_PEERS {
            self.redial_peers().await;
        }
        let wait_deadline = Instant::now() + opts.peer_wait_timeout;
        let mut last_redial = Instant::now();
        loop {
            if *shutdown_rx.borrow() {
                return Ok(MainnetSyncReport::default());
            }
            if !self.mainnet_peers().is_empty() {
                break;
            }
            if last_redial.elapsed() >= Duration::from_secs(5) {
                self.redial_peers().await;
                last_redial = Instant::now();
            }
            if Instant::now() >= wait_deadline {
                return Err(P2pError::Transport(
                    "timed out waiting for a live mainnet peer connection".into(),
                ));
            }
            tokio::select! {
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        return Ok(MainnetSyncReport::default());
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(150)) => {}
            }
        }
        // Brief settle so Identify & additional bootnodes join before choosing peers.
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Ok(MainnetSyncReport::default());
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(400)) => {}
        }

        // 2. Race tip discovery concurrently across connected mainnet peers and take the
        //    HIGHEST reported tip across up to 4 responding peers (within 2.0s of the first
        //    reply) so a single stale/lagging peer can never cap sync height!
        let tip_deadline = Instant::now() + opts.peer_wait_timeout.max(Duration::from_secs(20));
        let mut tried_peers: HashSet<PeerId> = HashSet::new();
        let mut observed_tips: Vec<(PeerId, u64)> = Vec::new();

        while observed_tips.len() < 4 && Instant::now() < tip_deadline {
            if *shutdown_rx.borrow() {
                return Ok(MainnetSyncReport::default());
            }
            let candidates: Vec<PeerId> = self
                .mainnet_peers()
                .into_iter()
                .filter(|p| !tried_peers.contains(p))
                .take(8)
                .collect();
            if candidates.is_empty() {
                if !observed_tips.is_empty() {
                    break;
                }
                tokio::select! {
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            return Ok(MainnetSyncReport::default());
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(300)) => {}
                }
                continue;
            }
            for &p in &candidates {
                tried_peers.insert(p);
            }
            let probe_timeout = opts
                .peer_wait_timeout
                .clamp(Duration::from_secs(8), Duration::from_secs(60));
            let mut join_set = tokio::task::JoinSet::new();
            for peer in candidates {
                let h = self.clone();
                join_set.spawn(async move {
                    let res = tokio::time::timeout(
                        probe_timeout,
                        h.discover_mainnet_tip(peer),
                    )
                    .await;
                    (peer, res)
                });
            }
            let mut settle_deadline: Option<Instant> = None;
            loop {
                if *shutdown_rx.borrow() {
                    join_set.abort_all();
                    return Ok(MainnetSyncReport::default());
                }
                let next_fut = join_set.join_next();
                let joined = if let Some(sd) = settle_deadline {
                    let rem = sd.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(rem, next_fut).await {
                        Ok(Some(j)) => j,
                        Ok(None) | Err(_) => break,
                    }
                } else {
                    match next_fut.await {
                        Some(j) => j,
                        None => break,
                    }
                };
                let Ok((peer, timed)) = joined else {
                    continue;
                };
                match timed {
                    Ok(Ok(Some(tip))) => {
                        observed_tips.push((peer, tip));
                        if settle_deadline.is_none() {
                            settle_deadline = Some(Instant::now() + Duration::from_secs(2));
                        }
                        if observed_tips.len() >= 4 {
                            break;
                        }
                    }
                    Ok(Ok(None)) => {
                        self.mark_peer_slow(peer);
                    }
                    Ok(Err(e)) => {
                        self.mark_peer_slow(peer);
                        debug!(%peer, error = %e, "tip probe failed on peer");
                    }
                    Err(_) => {
                        self.mark_peer_slow(peer);
                        debug!(%peer, "tip probe timed out after 8s");
                    }
                }
            }
            join_set.abort_all();
            if !observed_tips.is_empty() {
                break;
            }
        }
        let (mut target_tip, slow_ref_tip) = select_consensus_target_tip(&observed_tips)
            .ok_or_else(|| {
                P2pError::Transport("no connected mainnet peer answered tip discovery".into())
            })?;
        // Latch `highest_seen_height` ONLY from the quorum-selected tip (never from an isolated
        // outlier peer inside `discover_mainnet_tip`).
        self.pipeline.note_peer_tip(target_tip);
        for (peer, tip) in &observed_tips {
            if slow_ref_tip.is_none_or(|ref_tip| tip.saturating_add(16) >= ref_tip) {
                self.mark_peer_responsive(*peer);
            } else {
                self.mark_peer_slow(*peer);
                debug!(
                    %peer,
                    peer_tip = *tip,
                    ref_tip = slow_ref_tip.unwrap_or(target_tip),
                    "deprioritizing stale mainnet peer"
                );
            }
        }
        let mut claimed_tips: HashMap<PeerId, u64> = observed_tips.iter().copied().collect();
        info!(
            tip_height = target_tip,
            responders = observed_tips.len(),
            "discovered live mainnet chain tip"
        );

        let initial_tip_h = self.store.tip()?.map(|(h, _)| h);
        let start_height = match opts.start_height {
            Some(h) => h,
            None => match initial_tip_h {
                Some(h) => h.saturating_add(1),
                None => 0,
            },
        };
        let mut end_cap = match opts.max_blocks {
            Some(n) if n > 0 => start_height
                .saturating_add(n.saturating_sub(1))
                .min(target_tip),
            Some(_) => return Ok(MainnetSyncReport::default()),
            None => target_tip,
        };

        let mut report = MainnetSyncReport {
            start_height,
            end_height: initial_tip_h.unwrap_or(start_height),
            mainnet_tip_height: target_tip,
            ..Default::default()
        };

        let batch_size = opts.batch_size.clamp(1, MAINNET_MAX_RANGE_LEN);
        let mut next_h = start_height;
        let mut peer_cursor: usize = 0;

        // Pipelined prefetch slot: `(expected_start_height, expected_parent_tip, AbortOnDrop)`
        // downloads the next contiguous batch concurrently while Rayon verifies the current batch!
        type PrefetchResult = Result<FetchRangeOutcome, P2pError>;
        type MainnetPrefetch = (u64, Option<(u64, Digest)>, AbortOnDrop<PrefetchResult>);
        let mut prefetched: Option<MainnetPrefetch> = None;
        let mut consecutive_consensus_failures: usize = 0;

        while next_h <= end_cap {
            if *shutdown_rx.borrow() {
                info!(height = next_h, "sync_from_mainnet stopping cooperatively on shutdown");
                drop(prefetched.take());
                break;
            }
            let remaining = end_cap.saturating_sub(next_h).saturating_add(1);
            let req_len = remaining.min(u64::from(batch_size)) as u8;

            // Obtain current batch (either from matching prefetch task or fresh download).
            // Discard prefetched batches for stale heights, banned peers, empty outcomes, or errors.
            let fetched_opt = if let Some((pf_start, pf_tip, mut handle)) = prefetched.take() {
                if pf_start != next_h {
                    handle.abort();
                    None
                } else {
                    let awaited = tokio::select! {
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                handle.abort();
                                info!(height = next_h, "sync_from_mainnet stopping cooperatively while awaiting prefetch");
                                break;
                            }
                            (&mut handle).await
                        }
                        res = &mut handle => res,
                    };
                    match awaited {
                        Ok(Ok(FetchRangeOutcome::Blocks {
                            peer,
                            blocks,
                            wire_bytes,
                            dl_secs,
                        })) if !self.scorer.is_banned(&peer) => {
                            Some((peer, blocks, wire_bytes, dl_secs, pf_tip))
                        }
                        Ok(Ok(FetchRangeOutcome::Blocks {
                            peer: banned_peer, ..
                        })) => {
                            debug!(%banned_peer, height = next_h, "discarding prefetched batch from banned peer");
                            None
                        }
                        Ok(Ok(FetchRangeOutcome::AllPeersEmpty { .. })) => {
                            debug!(height = next_h, "prefetch saw all peers empty; re-checking synchronously");
                            None
                        }
                        Ok(Err(e)) => {
                            debug!(height = next_h, error = %e, "prefetch failed; re-fetching from healthy peer");
                            None
                        }
                        Err(e) => {
                            debug!(height = next_h, error = %e, "prefetch task cancelled/aborted; re-fetching");
                            None
                        }
                    }
                }
            } else {
                None
            };
            let (used_peer, mut blocks, wire_bytes, dl_secs, batch_fetch_tip) = match fetched_opt {
                Some(batch) => batch,
                None => {
                    let sync_fetch_tip = self.store.tip()?;
                    let fetch_fut = self.fetch_range_with_retry(next_h, req_len, &mut peer_cursor);
                    let outcome = tokio::select! {
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                info!(height = next_h, "sync_from_mainnet stopping cooperatively during range fetch");
                                break;
                            }
                            continue;
                        }
                        res = fetch_fut => res?,
                    };
                    match outcome {
                        FetchRangeOutcome::Blocks {
                            peer,
                            blocks,
                            wire_bytes,
                            dl_secs,
                        } => (peer, blocks, wire_bytes, dl_secs, sync_fetch_tip),
                        FetchRangeOutcome::AllPeersEmpty { empty_peers } => {
                            // Penalize any peer that previously claimed `tip >= next_h` but
                            // returned empty/`NotFound` when asked to serve `next_h`!
                            let empty_set: HashSet<PeerId> = empty_peers.into_iter().collect();
                            let liars: Vec<(PeerId, u64)> = claimed_tips
                                .iter()
                                .filter(|(p, &claimed_h)| {
                                    claimed_h >= next_h && empty_set.contains(p)
                                })
                                .map(|(&p, &h)| (p, h))
                                .collect();
                            for (liar, claimed_h) in liars {
                                warn!(
                                    %liar,
                                    claimed_tip = claimed_h,
                                    next_h,
                                    "peer claimed tip >= next_h but returned empty range; penalizing"
                                );
                                self.penalize_peer(liar, ScoreAction::MalformedFrame).await;
                                self.mark_peer_slow(liar);
                                claimed_tips.remove(&liar);
                            }

                            let active_unbanned: HashSet<PeerId> = self
                                .mainnet_peers()
                                .into_iter()
                                .filter(|p| !self.scorer.is_banned(p))
                                .collect();
                            let remaining_max_tip = claimed_tips
                                .iter()
                                .filter(|(p, _)| {
                                    active_unbanned.contains(p) && !empty_set.contains(p)
                                })
                                .map(|(_, &h)| h)
                                .max()
                                .or_else(|| {
                                    claimed_tips
                                        .iter()
                                        .filter(|(p, _)| active_unbanned.contains(p))
                                        .map(|(_, &h)| h)
                                        .max()
                                });
                            let local_tip = self.store.tip()?.map(|(h, _)| h);
                            let caught_up_to_honest = match (local_tip, remaining_max_tip) {
                                (Some(lt), Some(rmt)) => lt >= rmt,
                                (Some(_), None) => true,
                                (None, Some(rmt)) => next_h > rmt,
                                (None, None) => false,
                            };
                            if caught_up_to_honest {
                                let effective_tip =
                                    local_tip.unwrap_or_else(|| next_h.saturating_sub(1));
                                target_tip = effective_tip;
                                report.mainnet_tip_height = effective_tip;
                                info!(
                                    local_tip = ?local_tip,
                                    remaining_max_tip = ?remaining_max_tip,
                                    next_h,
                                    "all honest unbanned peers agree chain is at tip; exiting initial catch-up cleanly"
                                );
                                break;
                            }

                            consecutive_consensus_failures =
                                consecutive_consensus_failures.saturating_add(1);
                            if let Some(rmt) = remaining_max_tip {
                                target_tip = rmt;
                                report.mainnet_tip_height = rmt;
                                if opts.max_blocks.is_none() {
                                    end_cap = rmt;
                                }
                            }
                            peer_cursor = peer_cursor.wrapping_add(1);
                            if consecutive_consensus_failures >= MAX_CONSECUTIVE_CONSENSUS_FAILURES
                                || remaining_max_tip.is_none()
                            {
                                return Err(P2pError::Codec(format!(
                                    "all peers returned empty range at height {next_h}"
                                )));
                            }
                            continue;
                        }
                    }
                }
            };

            // Strictly validate returned heights `[next_h .. next_h + req_len)` BEFORE
            // scheduling prefetch or running ingestion so malicious peers cannot replay
            // already-committed blocks (`height < next_h`) to stall sync or farm ValidBlock!
            let batch_max_h = match validate_fetched_range(&mut blocks, next_h, u64::from(req_len)) {
                Ok(max_h) => max_h,
                Err(reason) => {
                    consecutive_consensus_failures =
                        consecutive_consensus_failures.saturating_add(1);
                    self.penalize_peer(used_peer, ScoreAction::MalformedFrame)
                        .await;
                    self.mark_peer_slow(used_peer);
                    drop(prefetched.take());
                    peer_cursor = peer_cursor.wrapping_add(1);
                    let has_healthy_peers = self
                        .mainnet_peers()
                        .into_iter()
                        .any(|p| p != used_peer && !self.scorer.is_banned(&p));
                    warn!(
                        %used_peer,
                        height = next_h,
                        consecutive_consensus_failures,
                        has_healthy_peers,
                        %reason,
                        "peer supplied out-of-range block batch during sync; penalized peer and rotating"
                    );
                    if (consecutive_consensus_failures >= MAX_CONSECUTIVE_CONSENSUS_FAILURES
                        && !has_healthy_peers)
                        || consecutive_consensus_failures
                            >= MAX_CONSECUTIVE_CONSENSUS_FAILURES.saturating_mul(2)
                    {
                        return Err(P2pError::Codec(format!(
                            "peer {used_peer} supplied out-of-range block batch at height {next_h}: {reason}"
                        )));
                    }
                    continue;
                }
            };

            if *shutdown_rx.borrow() {
                info!(height = next_h, "sync_from_mainnet stopping cooperatively before commit");
                drop(prefetched.take());
                break;
            }

            let after_h = batch_max_h.saturating_add(1);

            // Immediately spawn prefetch for the NEXT contiguous batch while Rayon verifies this one!
            if after_h <= end_cap {
                let next_rem = end_cap.saturating_sub(after_h).saturating_add(1);
                let next_len = next_rem.min(u64::from(batch_size)) as u8;
                let expected_pf_tip = blocks.last().map(|b| (b.height, b.digest));
                let handle_clone = self.clone();
                let mut next_cursor = peer_cursor;
                prefetched = Some((
                    after_h,
                    expected_pf_tip,
                    AbortOnDrop::new(tokio::spawn(async move {
                        handle_clone
                            .fetch_range_with_retry(after_h, next_len, &mut next_cursor)
                            .await
                    })),
                ));
            }

            // Stage 2 (unlocked): Run parallel PoW STARK / Plonky3 + tx validation BEFORE
            // acquiring `reorg_lock` so live gossip, local mining, compaction, and shutdown are
            // NEVER stalled during multi-second AI-PoW batch verification.
            let pipeline_pre = Arc::clone(&self.pipeline);
            let pre_res = tokio::task::spawn_blocking(move || {
                pipeline_pre
                    .prevalidate_batch_unlocked_against_tip(blocks, Some(batch_fetch_tip))
            })
            .await
            .map_err(|e| P2pError::Transport(format!("sync verify worker panicked: {e}")))?;

            let mut batch_internally_linked = false;
            let ingest_res = match pre_res {
                Ok(pre_batch) => {
                    batch_internally_linked = pre_batch.is_internally_linked();
                    let pipeline_commit = Arc::clone(&self.pipeline);
                    let commit_guard = self.shared.reorg_lock.lock().await;
                    let res = tokio::task::spawn_blocking(move || {
                        pipeline_commit.commit_prevalidated_batch(pre_batch)
                    })
                    .await
                    .map_err(|e| P2pError::Transport(format!("sync commit worker panicked: {e}")))?;
                    drop(commit_guard);
                    res
                }
                Err(e) => Err(e),
            };

            let batch_metrics: BatchIngestMetrics = match ingest_res {
                Ok(m) => m,
                Err(P2pError::TipMoved) => {
                    // Benign concurrent reorg/gossip tip move during network fetch or Stage 2
                    // ZERO peer penalty; cancel stale prefetch, rotate
                    // peer cursor, refresh `next_h` from live tip, and retry cleanly.
                    drop(prefetched.take());
                    peer_cursor = peer_cursor.wrapping_add(1);
                    if let Ok(Some((cur_h, _))) = self.store.tip() {
                        next_h = cur_h.saturating_add(1);
                    }
                    continue;
                }
                Err(P2pError::Consensus(ce))
                    if batch_internally_linked
                        && matches!(&*ce, ConsensusError::InvalidParent { .. }) =>
                {
                    // All PoWs in the batch verified and parent links are internally contiguous,
                    // meaning our local tip is on a competing/orphaned fork relative to `used_peer`.
                    // Do NOT ban the honest peer: route through Elders fork resolution / reorg!
                    drop(prefetched.take());
                    let tip_before_reorg = self.store.tip().ok().flatten();
                    warn!(
                        %used_peer,
                        height = next_h,
                        error = %ce,
                        "sync batch passed PoW but diverged from local tip; attempting Elders fork recovery"
                    );
                    if let Ok(Ok(Some(div_blk))) = tokio::time::timeout(
                        Duration::from_secs(8),
                        self.mainnet_fetch_block_by_height(used_peer, next_h),
                    )
                    .await
                    {
                        self.handle_live_gossip_block(used_peer, div_blk, None).await;
                    }
                    let tip_after_reorg = self.store.tip().ok().flatten();
                    if tip_after_reorg != tip_before_reorg {
                        consecutive_consensus_failures = 0;
                        if let Some((cur_h, _)) = tip_after_reorg {
                            next_h = cur_h.saturating_add(1);
                        }
                        continue;
                    }
                    consecutive_consensus_failures =
                        consecutive_consensus_failures.saturating_add(1);
                    peer_cursor = peer_cursor.wrapping_add(1);
                    let has_healthy_peers = self
                        .mainnet_peers()
                        .into_iter()
                        .any(|p| p != used_peer && !self.scorer.is_banned(&p));
                    if (consecutive_consensus_failures >= MAX_CONSECUTIVE_CONSENSUS_FAILURES
                        && !has_healthy_peers)
                        || consecutive_consensus_failures
                            >= MAX_CONSECUTIVE_CONSENSUS_FAILURES.saturating_mul(2)
                    {
                        return Err(P2pError::Consensus(ce));
                    }
                    continue;
                }
                Err(P2pError::Consensus(ce)) => {
                    consecutive_consensus_failures =
                        consecutive_consensus_failures.saturating_add(1);
                    let penalty = consensus_error_penalty(&ce);
                    if let Some(action) = penalty {
                        self.penalize_peer(used_peer, action).await;
                        self.mark_peer_slow(used_peer);
                    }
                    drop(prefetched.take());
                    peer_cursor = peer_cursor.wrapping_add(1);
                    if let Ok(Some((cur_h, _))) = self.store.tip() {
                        if cur_h >= next_h {
                            next_h = cur_h.saturating_add(1);
                        }
                    }
                    let has_healthy_peers = self
                        .mainnet_peers()
                        .into_iter()
                        .any(|p| p != used_peer && !self.scorer.is_banned(&p));
                    if penalty.is_none() {
                        warn!(
                            %used_peer,
                            height = next_h,
                            consecutive_consensus_failures,
                            error = %ce,
                            "local AI-PoW verifier setup/runtime fault during sync; peer not penalized"
                        );
                    } else {
                        warn!(
                            %used_peer,
                            height = next_h,
                            consecutive_consensus_failures,
                            has_healthy_peers,
                            ?penalty,
                            error = %ce,
                            "peer supplied consensus-invalid block batch during sync; penalized peer and rotating"
                        );
                    }
                    if (consecutive_consensus_failures >= MAX_CONSECUTIVE_CONSENSUS_FAILURES
                        && !has_healthy_peers)
                        || consecutive_consensus_failures
                            >= MAX_CONSECUTIVE_CONSENSUS_FAILURES.saturating_mul(2)
                    {
                        return Err(P2pError::Consensus(ce));
                    }
                    continue;
                }
                Err(P2pError::Codec(msg)) => {
                    consecutive_consensus_failures =
                        consecutive_consensus_failures.saturating_add(1);
                    self.penalize_peer(used_peer, ScoreAction::MalformedFrame)
                        .await;
                    self.mark_peer_slow(used_peer);
                    drop(prefetched.take());
                    peer_cursor = peer_cursor.wrapping_add(1);
                    if let Ok(Some((cur_h, _))) = self.store.tip() {
                        if cur_h >= next_h {
                            next_h = cur_h.saturating_add(1);
                        }
                    }
                    let has_healthy_peers = self
                        .mainnet_peers()
                        .into_iter()
                        .any(|p| p != used_peer && !self.scorer.is_banned(&p));
                    warn!(
                        %used_peer,
                        height = next_h,
                        consecutive_consensus_failures,
                        has_healthy_peers,
                        error = %msg,
                        "peer supplied malformed block batch during sync; penalized peer and rotating"
                    );
                    if (consecutive_consensus_failures >= MAX_CONSECUTIVE_CONSENSUS_FAILURES
                        && !has_healthy_peers)
                        || consecutive_consensus_failures
                            >= MAX_CONSECUTIVE_CONSENSUS_FAILURES.saturating_mul(2)
                    {
                        return Err(P2pError::Codec(msg));
                    }
                    continue;
                }
                Err(e) => {
                    drop(prefetched.take());
                    return Err(e);
                }
            };

            let local_tip_h = batch_metrics.new_tip.map(|(h, _)| h);
            if batch_metrics.committed == 0 && local_tip_h.is_none_or(|tip_h| tip_h < next_h) {
                // Zero-progress batch while `next_h > local_tip`: penalize & rotate WITHOUT
                // advancing/rewinding `next_h`, resetting failure counter, or awarding ValidBlock!
                consecutive_consensus_failures = consecutive_consensus_failures.saturating_add(1);
                self.penalize_peer(used_peer, ScoreAction::MalformedFrame)
                    .await;
                self.mark_peer_slow(used_peer);
                drop(prefetched.take());
                peer_cursor = peer_cursor.wrapping_add(1);
                let has_healthy_peers = self
                    .mainnet_peers()
                    .into_iter()
                    .any(|p| p != used_peer && !self.scorer.is_banned(&p));
                warn!(
                    %used_peer,
                    height = next_h,
                    consecutive_consensus_failures,
                    has_healthy_peers,
                    "peer made zero sync progress ahead of local tip; penalized peer and rotating"
                );
                if (consecutive_consensus_failures >= MAX_CONSECUTIVE_CONSENSUS_FAILURES
                    && !has_healthy_peers)
                    || consecutive_consensus_failures
                        >= MAX_CONSECUTIVE_CONSENSUS_FAILURES.saturating_mul(2)
                {
                    return Err(P2pError::Codec(format!(
                        "peer {used_peer} made zero sync progress at height {next_h}"
                    )));
                }
                continue;
            }

            let advanced_h = if batch_metrics.committed > 0 {
                consecutive_consensus_failures = 0;
                self.scorer.record(used_peer, ScoreAction::ValidBlock);
                self.shared.peer_book.write().record_success(used_peer);
                batch_metrics.max_committed_height.unwrap_or(batch_max_h)
            } else {
                // Every block in `[next_h..=batch_max_h]` was already canonically committed locally
                // (e.g. concurrent live gossip or explicit `start_height` rescan). Do NOT award
                // `ValidBlock` or reset `consecutive_consensus_failures`.
                batch_max_h
            };

            report.blocks_synced = report
                .blocks_synced
                .saturating_add(batch_metrics.committed as u64);
            report.skipped_existing = report
                .skipped_existing
                .saturating_add(batch_metrics.skipped_existing as u64);
            report.zk_blocks = report
                .zk_blocks
                .saturating_add(batch_metrics.zk_blocks as u64);
            report.ai_blocks = report
                .ai_blocks
                .saturating_add(batch_metrics.ai_blocks as u64);
            report.txs_verified = report
                .txs_verified
                .saturating_add(batch_metrics.tx_count as u64);
            report.sigs_verified = report
                .sigs_verified
                .saturating_add(batch_metrics.sig_count as u64);
            report.wire_bytes_downloaded = report.wire_bytes_downloaded.saturating_add(wire_bytes);
            report.download_secs += dl_secs;
            report.pow_verify_secs += batch_metrics.pow_and_tx_verify_ms / 1000.0;
            report.commit_secs += batch_metrics.commit_ms / 1000.0;
            report.end_height = report.end_height.max(advanced_h);

            let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
            let bps = report.blocks_synced as f64 / elapsed;
            if let Some((tip_h, _)) = self.store.tip()? {
                report.end_height = report.end_height.max(tip_h);
            }
            let st = self.store.stats()?;
            info!(
                height = advanced_h,
                tip = target_tip,
                synced = report.blocks_synced,
                zk = report.zk_blocks,
                ai = report.ai_blocks,
                txs = report.txs_verified,
                sigs = report.sigs_verified,
                bps = format!("{bps:.2}"),
                verify_ms = format!("{:.1}", batch_metrics.pow_and_tx_verify_ms),
                commit_ms = format!("{:.1}", batch_metrics.commit_ms),
                disk_mib = format!("{:.2}", st.total_disk_bytes as f64 / (1024.0 * 1024.0)),
                ratio = format!("{:.2}x", st.compression_ratio),
                "mainnet staged sync progress"
            );

            // Advance strictly forward; NEVER rewind `next_h` backward!
            next_h = next_h.max(advanced_h.saturating_add(1));
        }
        drop(prefetched.take());

        // Optional live tip-following loop when `max_blocks == None && follow_tip == true`.
        if opts.max_blocks.is_none() && opts.follow_tip && !*shutdown_rx.borrow() {
            info!(
                height = report.end_height,
                "caught up to mainnet tip; following live blocks and monitoring forks"
            );
            let mut poll_tick = tokio::time::interval(LIVE_TIP_POLL_INTERVAL);
            poll_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Consume immediate initial tick so the first fallback poll occurs after LIVE_TIP_POLL_INTERVAL.
            poll_tick.tick().await;

            loop {
                if *shutdown_rx.borrow() {
                    info!("live tip-follow loop stopping due to shutdown");
                    break;
                }
                tokio::select! {
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            info!("live tip-follow loop exiting cleanly on shutdown");
                            break;
                        }
                    }
                    _ = self.shared.tip_notify.notified() => {
                        if let Ok(Some((cur_h, _))) = self.store.tip() {
                            report.end_height = cur_h;
                            target_tip = target_tip.max(cur_h);
                        }
                    }
                    _ = poll_tick.tick() => {
                        let peers = self.mainnet_peers();
                        if peers.is_empty() {
                            continue;
                        }
                        let peer = peers[peer_cursor % peers.len()];
                        peer_cursor = peer_cursor.wrapping_add(1);
                        self.poll_peer_for_live_updates(peer, batch_size).await;
                        if let Ok(Some((cur_h, _))) = self.store.tip() {
                            report.end_height = cur_h;
                            target_tip = target_tip.max(cur_h);
                        }
                    }
                }
            }
        }

        if let Some((tip_h, _)) = self.store.tip()? {
            report.end_height = report.end_height.max(tip_h);
        }
        let st = self.store.stats()?;
        let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
        report.elapsed_secs = elapsed;
        report.blocks_per_sec = report.blocks_synced as f64 / elapsed;
        report.total_disk_bytes = st.total_disk_bytes;
        report.mdbx_file_bytes = st.mdbx_file_bytes;
        report.static_total_bytes =
            st.static_headers_bytes + st.static_txs_bytes + st.static_proofs_bytes;
        report.compression_ratio = st.compression_ratio;
        report.live_utxo_count = st.live_utxo_count;
        report.connected_peers = self.shared.connected_peers.read().len();
        report.mainnet_peers = self.shared.mainnet_peers.read().len();
        Ok(report)
    }

    async fn fetch_range_with_retry(
        &self,
        start_height: u64,
        len: u8,
        peer_cursor: &mut usize,
    ) -> Result<FetchRangeOutcome, P2pError> {
        let mut shutdown_rx = self.shared.shutdown_tx.subscribe();
        let mut last_err: Option<P2pError> = None;
        let mut last_failed_peer: Option<PeerId> = None;
        let mut empty_peers: HashSet<PeerId> = HashSet::new();
        for attempt in 0..16usize {
            if *shutdown_rx.borrow() {
                return Err(P2pError::Transport("sync aborted on shutdown".into()));
            }
            let peers = self.mainnet_peers();
            if peers.is_empty() {
                if attempt % 4 == 0 {
                    self.redial_peers().await;
                }
                tokio::select! {
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            return Err(P2pError::Transport("sync aborted on shutdown".into()));
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(750)) => {}
                }
                continue;
            }
            if attempt == 3 || attempt == 8 {
                self.redial_peers().await;
            }
            // Prefer index 0 (proven responsive peer) first; rotate away from failed/empty peers on retries.
            let idx = if attempt == 0 {
                0
            } else {
                let mut i = *peer_cursor % peers.len();
                *peer_cursor = peer_cursor.wrapping_add(1);
                if peers.len() > 1
                    && (last_failed_peer == Some(peers[i]) || empty_peers.contains(&peers[i]))
                {
                    if let Some(pos) = peers
                        .iter()
                        .position(|p| Some(*p) != last_failed_peer && !empty_peers.contains(p))
                    {
                        i = pos;
                    } else {
                        i = *peer_cursor % peers.len();
                        *peer_cursor = peer_cursor.wrapping_add(1);
                    }
                }
                i
            };
            let peer = peers[idx];

            let t0 = Instant::now();
            let timed = tokio::time::timeout(
                Duration::from_secs(12),
                self.mainnet_fetch_block_range(peer, start_height, len),
            )
            .await;
            match timed {
                Ok(Ok((mut blocks, bytes))) if !blocks.is_empty() => {
                    match validate_fetched_range(&mut blocks, start_height, u64::from(len)) {
                        Ok(_) => {
                            self.mark_peer_responsive(peer);
                            return Ok(FetchRangeOutcome::Blocks {
                                peer,
                                blocks,
                                wire_bytes: bytes,
                                dl_secs: t0.elapsed().as_secs_f64(),
                            });
                        }
                        Err(reason) => {
                            warn!(
                                %peer,
                                attempt,
                                start_height,
                                len,
                                %reason,
                                "peer returned out-of-range block range; penalizing and rotating"
                            );
                            self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                            self.mark_peer_slow(peer);
                            last_failed_peer = Some(peer);
                            last_err = Some(P2pError::Codec(format!(
                                "peer {peer} returned out-of-range blocks for [{start_height}..{}): {reason}",
                                start_height.saturating_add(u64::from(len))
                            )));
                        }
                    }
                }
                Ok(Ok(_)) => {
                    empty_peers.insert(peer);
                    self.mark_peer_slow(peer);
                    last_failed_peer = Some(peer);
                    last_err = Some(P2pError::Codec(format!(
                        "peer {peer} returned empty range at height {start_height}"
                    )));
                    let current_peers = self.mainnet_peers();
                    if !current_peers.is_empty()
                        && current_peers.iter().all(|p| empty_peers.contains(p))
                    {
                        return Ok(FetchRangeOutcome::AllPeersEmpty {
                            empty_peers: empty_peers.into_iter().collect(),
                        });
                    }
                }
                Ok(Err(e)) => {
                    self.mark_peer_slow(peer);
                    last_failed_peer = Some(peer);
                    warn!(%peer, attempt, start_height, error = %e, "range fetch failed; rotating peer");
                    last_err = Some(e);
                }
                Err(_) => {
                    self.mark_peer_slow(peer);
                    last_failed_peer = Some(peer);
                    warn!(%peer, attempt, start_height, "range fetch timed out after 12s; rotating peer");
                    last_err = Some(P2pError::Transport(format!(
                        "peer {peer} range fetch timeout at height {start_height}"
                    )));
                }
            }
            tokio::select! {
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        return Err(P2pError::Transport("sync aborted on shutdown".into()));
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(150)) => {}
            }
        }
        if !empty_peers.is_empty() {
            let current_peers = self.mainnet_peers();
            if current_peers.iter().all(|p| empty_peers.contains(p)) {
                return Ok(FetchRangeOutcome::AllPeersEmpty {
                    empty_peers: empty_peers.into_iter().collect(),
                });
            }
        }
        Err(last_err.unwrap_or_else(|| {
            P2pError::Transport(format!("failed to fetch range at height {start_height}"))
        }))
    }

    /// Perform an end-to-end `/nock/sync/3` range sync from a `nockr` peer starting at
    /// `start_height` up through `peer`'s tip, running full zero-trust PoW + tx validation!
    pub async fn sync_from_peer(
        &self,
        peer: PeerId,
        start_height_override: Option<u64>,
    ) -> Result<usize, P2pError> {
        let status = self.request(peer, SyncRequest::GetStatus).await?;
        let SyncResponse::Status {
            tip_height: Some(peer_tip),
            ..
        } = status
        else {
            return Ok(0);
        };
        self.pipeline.note_peer_tip(peer_tip);

        let mut next_h = match start_height_override {
            Some(h) => h,
            None => match self.store.tip()? {
                Some((h, _)) => h.saturating_add(1),
                None => 0,
            },
        };

        // Pipeline 1-deep `GetBlocksRange` prefetch behind unlocked Stage 2 + commit
        // mirroring `sync_from_mainnet`, wrapped in `AbortOnDrop`, and return benign
        // `TipMoved` with zero penalty.
        type RangePrefetch = (
            u64,
            u32,
            Option<(u64, Digest)>,
            AbortOnDrop<Result<SyncResponse, P2pError>>,
        );
        let mut total_committed = 0usize;
        let mut prefetched: Option<RangePrefetch> = None;
        while next_h <= peer_tip {
            let count = peer_tip
                .saturating_sub(next_h)
                .saturating_add(1)
                .min(MAX_BLOCKS_PER_RANGE_REQUEST as u64) as u32;
            let (resp, batch_fetch_tip) = match prefetched.take() {
                Some((pf_h, pf_c, pf_tip, handle)) if pf_h == next_h && pf_c == count => {
                    let resp = handle
                        .await
                        .map_err(|e| P2pError::Transport(format!("prefetch task failed: {e}")))??;
                    (resp, pf_tip)
                }
                Some((_, _, _, handle)) => {
                    handle.abort();
                    let sync_tip = self.store.tip()?;
                    let resp = self
                        .request(
                            peer,
                            SyncRequest::GetBlocksRange {
                                start_height: next_h,
                                count,
                            },
                        )
                        .await?;
                    (resp, sync_tip)
                }
                None => {
                    let sync_tip = self.store.tip()?;
                    let resp = self
                        .request(
                            peer,
                            SyncRequest::GetBlocksRange {
                                start_height: next_h,
                                count,
                            },
                        )
                        .await?;
                    (resp, sync_tip)
                }
            };
            match resp {
                SyncResponse::BlocksRange(mut blocks) => {
                    if blocks.is_empty() {
                        drop(prefetched.take());
                        break;
                    }
                    let batch_max_h =
                        match validate_fetched_range(&mut blocks, next_h, u64::from(count)) {
                            Ok(max_h) => max_h,
                            Err(reason) => {
                                drop(prefetched.take());
                                self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                                self.mark_peer_slow(peer);
                                return Err(P2pError::Codec(format!(
                                    "peer {peer} returned out-of-range BlocksRange for [{next_h}..{}): {reason}",
                                    next_h.saturating_add(u64::from(count))
                                )));
                            }
                        };

                    // Overlap next range fetch with Stage 2 PoW/tx verification & commit.
                    let pf_start = batch_max_h.saturating_add(1);
                    if pf_start <= peer_tip {
                        let pf_count = peer_tip
                            .saturating_sub(pf_start)
                            .saturating_add(1)
                            .min(MAX_BLOCKS_PER_RANGE_REQUEST as u64)
                            as u32;
                        let expected_pf_tip = blocks.last().map(|b| (b.height, b.digest));
                        let this = self.clone();
                        let handle = AbortOnDrop::new(tokio::spawn(async move {
                            this.request(
                                peer,
                                SyncRequest::GetBlocksRange {
                                    start_height: pf_start,
                                    count: pf_count,
                                },
                            )
                            .await
                        }));
                        prefetched = Some((pf_start, pf_count, expected_pf_tip, handle));
                    }

                    let pipeline_pre = Arc::clone(&self.pipeline);
                    let pre_res = tokio::task::spawn_blocking(move || {
                        pipeline_pre
                            .prevalidate_batch_unlocked_against_tip(blocks, Some(batch_fetch_tip))
                    })
                    .await
                    .map_err(|e| P2pError::Transport(format!("sync verify worker panicked: {e}")))?;
                    let ingest_res = match pre_res {
                        Ok(pre_batch) => {
                            let pipeline_commit = Arc::clone(&self.pipeline);
                            let commit_guard = self.shared.reorg_lock.lock().await;
                            let res = tokio::task::spawn_blocking(move || {
                                pipeline_commit.commit_prevalidated_batch(pre_batch)
                            })
                            .await
                            .map_err(|e| {
                                P2pError::Transport(format!("sync commit worker panicked: {e}"))
                            })?;
                            drop(commit_guard);
                            res
                        }
                        Err(e) => Err(e),
                    };
                    match ingest_res {
                        Ok(m) => {
                            let local_tip_h = m.new_tip.map(|(h, _)| h);
                            if m.committed == 0
                                && local_tip_h.is_none_or(|tip_h| tip_h < next_h)
                            {
                                drop(prefetched.take());
                                self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                                self.mark_peer_slow(peer);
                                return Err(P2pError::Codec(format!(
                                    "peer {peer} made zero sync progress at height {next_h}"
                                )));
                            }
                            total_committed += m.committed;
                            if m.committed > 0 {
                                self.scorer.record(peer, ScoreAction::ValidBlock);
                                self.shared.peer_book.write().record_success(peer);
                                let committed_max = m.max_committed_height.unwrap_or(batch_max_h);
                                next_h = next_h.max(committed_max.saturating_add(1));
                            } else {
                                next_h = next_h.max(batch_max_h.saturating_add(1));
                            }
                        }
                        Err(P2pError::TipMoved) => {
                            drop(prefetched.take());
                            return Err(P2pError::TipMoved);
                        }
                        Err(P2pError::Consensus(ce)) => {
                            drop(prefetched.take());
                            if let Some(action) = consensus_error_penalty(&ce) {
                                self.penalize_peer(peer, action).await;
                            }
                            return Err(P2pError::Consensus(ce));
                        }
                        Err(P2pError::Codec(msg)) => {
                            drop(prefetched.take());
                            self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                            self.mark_peer_slow(peer);
                            return Err(P2pError::Codec(msg));
                        }
                        Err(e) => {
                            drop(prefetched.take());
                            return Err(e);
                        }
                    }
                }
                SyncResponse::Error(msg) => {
                    drop(prefetched.take());
                    return Err(P2pError::Codec(msg));
                }
                _ => {
                    drop(prefetched.take());
                    self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                    return Err(P2pError::Codec(
                        "unexpected response to GetBlocksRange".into(),
                    ));
                }
            }
        }
        drop(prefetched.take());
        Ok(total_committed)
    }

    /// Announce a transaction via `Inv`/`GetData` to a `nockr` peer.
    pub async fn relay_tx_inv_to_peer(
        &self,
        peer: PeerId,
        tx_id: Digest,
        raw_tx_bytes: Vec<u8>,
    ) -> Result<bool, P2pError> {
        let resp = self
            .request(peer, SyncRequest::AnnounceTxInv(vec![tx_id]))
            .await?;
        let SyncResponse::WantTxData(wanted) = resp else {
            return Ok(false);
        };
        if !wanted.contains(&tx_id) {
            return Ok(false);
        }
        let ack = self
            .request(peer, SyncRequest::SendTxData(vec![raw_tx_bytes]))
            .await?;
        match ack {
            SyncResponse::Ack { accepted, .. } => Ok(accepted > 0),
            _ => Ok(false),
        }
    }

    /// Broadcast a transaction via `Inv`/`GetData` (to `nockr` peers) and legacy
    /// `/nockchain-2-req-res` `%heard-tx` gossip (to mainnet peers), respecting per-txid cooldown.
    pub async fn broadcast_tx(&self, tx_id: Digest, raw_tx_bytes: Vec<u8>) -> usize {
        self.broadcast_tx_excluding(tx_id, raw_tx_bytes, None).await
    }

    /// Decode `tx_id` from a pre-validated canonical jammed transaction and broadcast it to all
    /// connected peers (respecting per-txid cooldown).
    ///
    /// Callers accepting untrusted bytes MUST admit through `Mempool::admit_raw_tx` (verifying
    /// `compute_id()`) before calling this helper so unverified declared `tx_id`s cannot mark the
    /// resend cooldown cache.
    pub async fn broadcast_raw_tx(&self, raw_tx_jam: Vec<u8>) -> Result<usize, P2pError> {
        let tx_id = decode_tx_id_from_jam(&raw_tx_jam)?;
        Ok(self.broadcast_tx(tx_id, raw_tx_jam).await)
    }

    async fn broadcast_tx_excluding(
        &self,
        tx_id: Digest,
        raw_tx_bytes: Vec<u8>,
        exclude_peer: Option<PeerId>,
    ) -> usize {
        if self.mempool.cooldown().check_and_mark(tx_id).is_err() {
            return 0;
        }
        let heard_tx_msg = encode_heard_tx_message(&raw_tx_bytes)
            .ok()
            .map(|b| b.into_vec());
        let peers: Vec<PeerId> = self
            .connected_peers()
            .into_iter()
            .filter(|&p| Some(p) != exclude_peer && !self.scorer.is_banned(&p))
            .collect();
        if peers.is_empty() {
            return 0;
        }
        let raw_tx_arc = Arc::new(raw_tx_bytes);
        let heard_tx_arc = heard_tx_msg.map(Arc::new);
        let mut join_set = tokio::task::JoinSet::new();
        for peer in peers {
            let handle = self.clone();
            let raw_tx = Arc::clone(&raw_tx_arc);
            let heard_tx = heard_tx_arc.clone();
            join_set.spawn(async move {
                let is_sync = handle.shared.sync_peers.read().contains(&peer);
                let is_mainnet = handle.shared.mainnet_peers.read().contains(&peer);
                let relay_fut = async {
                    if is_sync {
                        matches!(
                            handle
                                .relay_tx_inv_to_peer(peer, tx_id, (*raw_tx).clone())
                                .await,
                            Ok(true)
                        )
                    } else if is_mainnet {
                        if let Some(ref msg) = heard_tx {
                            matches!(
                                handle.mainnet_send_gossip(peer, (**msg).clone()).await,
                                Ok(true)
                            )
                        } else {
                            false
                        }
                    } else {
                        // Never dial `/nock/sync/3` before `Identify` completes (would trigger
                        // `UnsupportedProtocols` against stock `nockchain` peers).
                        false
                    }
                };
                matches!(
                    tokio::time::timeout(TX_RELAY_PEER_TIMEOUT, relay_fut).await,
                    Ok(true)
                )
            });
        }
        let mut delivered = 0usize;
        while let Some(res) = join_set.join_next().await {
            if matches!(res, Ok(true)) {
                delivered += 1;
            }
        }
        delivered
    }

    /// Broadcast a newly mined or locally committed block to all connected peers over
    /// `/nockchain-2-req-res` (`AuthenticatedGossip` `[%heard-block page]`), with fallback to
    /// `/nock/sync/3` `PushBlock` if needed.
    pub async fn broadcast_block(
        &self,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        raw_txs_jam: Vec<Vec<u8>>,
    ) -> Result<(), P2pError> {
        let heard_msg =
            encode_heard_block_with_pow_message(&raw_header_jam, raw_pow_jam.as_deref())?
                .into_vec();
        let decoded = decode_heard_block_message(&heard_msg)?;
        // Enforce the `/nock/sync/3` `WireBlock` invariant defensively: when `raw_pow_jam` is
        // supplied out-of-band, `raw_header_jam` MUST NOT also embed inline `pow`.
        let wire_header_jam = if raw_pow_jam.is_some() {
            match Page::decode_wire_jam(&raw_header_jam) {
                Ok(page) if page.pow.is_some() => page
                    .encode_header_without_pow_jam()
                    .map_err(|e| P2pError::Codec(format!("strip inline pow from WireBlock: {e}")))?,
                _ => raw_header_jam,
            }
        } else {
            raw_header_jam
        };
        self.mark_block_gossiped(decoded.digest);
        self.send_block_gossip_to_peers(
            heard_msg,
            WireBlock {
                height: decoded.height,
                digest: decoded.digest,
                raw_header_jam: wire_header_jam,
                raw_pow_jam,
                raw_txs_jam,
            },
            None,
        )
        .await;
        Ok(())
    }

    fn mark_block_gossiped(&self, digest: Digest) -> bool {
        let now = Instant::now();
        let mut cache = self.shared.recent_gossip_blocks.write();
        if let Some(&seen_at) = cache.get(&digest) {
            if now.saturating_duration_since(seen_at) < BLOCK_GOSSIP_DEDUP_TTL {
                return false;
            }
        }
        if cache.len() >= MAX_RECENT_GOSSIP_BLOCKS {
            cache.retain(|_, &mut ts| now.saturating_duration_since(ts) < BLOCK_GOSSIP_DEDUP_TTL);
            if cache.len() >= MAX_RECENT_GOSSIP_BLOCKS {
                if let Some(oldest) = cache.iter().min_by_key(|(_, &ts)| ts).map(|(&k, _)| k) {
                    cache.remove(&oldest);
                }
            }
        }
        cache.insert(digest, now);
        true
    }

    async fn regossip_block_excluding(
        &self,
        digest: Digest,
        raw_header_jam: Vec<u8>,
        raw_pow_jam: Option<Vec<u8>>,
        raw_txs_jam: Vec<Vec<u8>>,
        exclude_peer: Option<PeerId>,
    ) {
        if !self.mark_block_gossiped(digest) {
            return;
        }
        let Ok(heard_buf) =
            encode_heard_block_with_pow_message(&raw_header_jam, raw_pow_jam.as_deref())
        else {
            return;
        };
        let heard_msg = heard_buf.into_vec();
        let height = Page::decode_jam(&raw_header_jam)
            .map(|p| p.height)
            .unwrap_or(0);
        self.send_block_gossip_to_peers(
            heard_msg,
            WireBlock {
                height,
                digest,
                raw_header_jam,
                raw_pow_jam,
                raw_txs_jam,
            },
            exclude_peer,
        )
        .await;
    }

    async fn send_block_gossip_to_peers(
        &self,
        heard_msg: Vec<u8>,
        wire_block: WireBlock,
        exclude_peer: Option<PeerId>,
    ) {
        let peers: Vec<PeerId> = self
            .mainnet_peers()
            .into_iter()
            .filter(|&p| Some(p) != exclude_peer && !self.scorer.is_banned(&p))
            .collect();
        if peers.is_empty() {
            return;
        }
        let mut join_set = tokio::task::JoinSet::new();
        for peer in peers {
            let handle = self.clone();
            let msg = heard_msg.clone();
            let wb = wire_block.clone();
            join_set.spawn(async move {
                let res = tokio::time::timeout(
                    Duration::from_secs(10),
                    handle.mainnet_send_gossip(peer, msg),
                )
                .await;
                if matches!(res, Ok(Ok(true))) {
                    return;
                }
                if handle.shared.sync_peers.read().contains(&peer) {
                    let _ = tokio::time::timeout(
                        Duration::from_secs(10),
                        handle.request(peer, SyncRequest::PushBlock(Box::new(wb))),
                    )
                    .await;
                }
            });
        }
        while join_set.join_next().await.is_some() {}
    }

    async fn handle_live_gossip_tx(&self, peer: PeerId, raw_tx_jam: Vec<u8>) {
        if self.scorer.is_banned(&peer) {
            return;
        }
        let store = Arc::clone(&self.store);
        let mempool = Arc::clone(&self.mempool);
        let admit = tokio::task::spawn_blocking(move || {
            mempool.admit_raw_tx_at_tip(raw_tx_jam, &store, 198_700)
        })
        .await;

        match admit {
            Ok(Ok(entry)) => {
                self.scorer.record(peer, ScoreAction::ValidTx);
                let _ = self
                    .broadcast_tx_excluding(entry.tx_id, entry.raw_jam_bytes, Some(peer))
                    .await;
            }
            Ok(Err(ref e)) if is_non_punitive_mempool_err(e) => {
                // Benign relay/policy/catch-up rejection: ignore
                // without penalizing honest peers.
            }
            Ok(Err(e)) => {
                debug!(%peer, error = %e, "rejected invalid gossip transaction");
                self.penalize_peer(peer, ScoreAction::InvalidTx).await;
            }
            Err(e) => {
                warn!(error = %e, "gossip tx admission worker failed");
            }
        }
    }

    async fn handle_live_gossip_block(
        &self,
        peer: PeerId,
        blk: DecodedHeardBlock,
        inline_txs: Option<Vec<Vec<u8>>>,
    ) {
        if self.scorer.is_banned(&peer) {
            return;
        }

        // Case 3 (fast duplicate check): already committed canonically with identical digest.
        if let Ok(Some(existing)) = self.store.get_header_by_height(blk.height) {
            if existing.digest == blk.digest {
                return;
            }
        }

        let local_tip = match self.store.tip() {
            Ok(t) => t,
            Err(e) => {
                warn!(error = %e, "failed reading local tip during live gossip");
                return;
            }
        };
        let local_tip_hdr: Option<StoredHeader> = local_tip.and_then(|(h, _)| {
            self.store.get_header_by_height(h).ok().flatten()
        });

        let is_direct_extension = match &local_tip_hdr {
            // On an empty store, never accept an untrusted gossip block as a non-genesis anchor;
            // `--sync-from-height > 0` anchors deterministically via `StagedSyncPipeline`.
            None => blk.height == 0,
            Some(tip) => blk.parent == tip.digest && blk.height == tip.height.saturating_add(1),
        };

        if is_direct_extension {
            // Case 1: Direct tip extension (or genesis on empty store).
            // Run O(1) header + exact parent-derived target/work/epoch/MTP checks BEFORE any tx
            // fetch or STARK verification. When missing txs require network fetching, also
            // verify cryptographic PoW against that exact canonical target before calling
            // `collect_txs_for_block`; when all txs are already local (`needs_tx_fetch == false`),
            // skip duplicate STARK verification because `prevalidate_block_stateless`
            // runs immediately with zero network I/O.
            let needs_tx_fetch = if blk.tx_ids.is_empty()
                || inline_txs
                    .as_ref()
                    .is_some_and(|t| t.len() == blk.tx_ids.len())
            {
                false
            } else {
                blk.tx_ids.iter().any(|tid| {
                    self.mempool.get(tid).is_none()
                        && self.store.get_tx_by_id(tid).ok().flatten().is_none()
                })
            };
            let pre_hdr = {
                let validator = Arc::clone(&self.validator);
                let blk_verify = blk.clone();
                let parent_hdr = local_tip_hdr.clone();
                let parent_asert = parent_hdr
                    .as_ref()
                    .and_then(|t| self.store.get_asert_state(&t.digest).ok().flatten());
                let allow_anchor_for_check =
                    self.shared.allow_bootstrap_anchor && parent_hdr.is_some();
                match tokio::task::spawn_blocking(move || {
                    verify_block_header_against_parent_keep(
                        &validator,
                        &blk_verify,
                        None,
                        parent_hdr.as_ref(),
                        parent_asert.as_ref(),
                        allow_anchor_for_check,
                        needs_tx_fetch,
                    )
                })
                .await
                {
                    Ok(Ok(hdr)) => hdr,
                    Ok(Err((action, reason))) => {
                        warn!(
                            %peer,
                            height = blk.height,
                            digest = %blk.digest,
                            %reason,
                            "rejecting direct tip-extension gossip block with invalid header/PoW before tx fetch"
                        );
                        if let Some(act) = action {
                            self.penalize_peer(peer, act).await;
                        }
                        return;
                    }
                    Err(e) => {
                        warn!(error = %e, "tip-extension header/PoW prevalidation worker failed");
                        return;
                    }
                }
            };

            let raw_txs_jam = match self
                .collect_txs_for_block(peer, &blk, inline_txs)
                .await
            {
                Ok(Some(txs)) => txs,
                Ok(None) => {
                    debug!(
                        %peer,
                        height = blk.height,
                        digest = %blk.digest,
                        "could not obtain all txs for announced tip block"
                    );
                    return;
                }
                Err(e) => {
                    debug!(%peer, height = blk.height, error = %e, "tx fetch failed for tip block");
                    return;
                }
            };

            let store = Arc::clone(&self.store);
            let validator = Arc::clone(&self.validator);
            let mempool = Arc::clone(&self.mempool);
            let shared = Arc::clone(&self.shared);
            let expected_parent = local_tip_hdr.as_ref().map(|h| h.digest);
            let blk_height = blk.height;
            let blk_digest = blk.digest;
            let txs_for_validate = raw_txs_jam.clone();

            let outcome = tokio::task::spawn_blocking(move || {
                // Fast duplicate precheck before expensive stateless crypto (without holding `reorg_lock`).
                if let Ok(Some(existing)) = store.get_header_by_height(blk_height) {
                    if existing.digest == blk_digest {
                        return TipExtendOutcome::AlreadyKnown;
                    }
                }
                // Run stateless PoW (only if not already verified above!) + tx verification
                // BEFORE acquiring `reorg_lock` (eliminates double STARK verify!).
                let prevalidated =
                    match validator.prevalidate_txs_with_header(pre_hdr, txs_for_validate) {
                        Ok(pre) => pre,
                        Err(ce) => {
                            return TipExtendOutcome::Invalid {
                                penalty: consensus_error_penalty(&ce),
                                reason: ce.to_string(),
                            }
                        }
                    };

                // Acquire `reorg_lock` ONLY for fast stateful finalization + MDBX/StaticFiles commit!
                let _guard = shared.reorg_lock.blocking_lock();
                if let Ok(Some(existing)) = store.get_header_by_height(blk_height) {
                    if existing.digest == blk_digest {
                        return TipExtendOutcome::AlreadyKnown;
                    }
                }
                let current_tip = store.tip().ok().flatten().map(|(_, d)| d);
                if current_tip != expected_parent {
                    return TipExtendOutcome::TipMoved;
                }
                match validator.finalize_prevalidated_block(
                    &store,
                    prevalidated,
                    shared.allow_bootstrap_anchor && current_tip.is_some(),
                ) {
                    Ok(mut validated) => {
                        // Once a tip exists, `store.commit_block` MUST enforce strict parent and
                        // monotonic height linkage.
                        if current_tip.is_some() {
                            validated.bundle.allow_bootstrap_anchor = false;
                        }
                        let tx_ids: Vec<Digest> = validated
                            .bundle
                            .raw_txs
                            .iter()
                            .map(|(id, _)| *id)
                            .collect();
                        let canon_txs_jam: Vec<Vec<u8>> = validated
                            .bundle
                            .raw_txs
                            .iter()
                            .map(|(_, bytes)| bytes.clone())
                            .collect();
                        let spent = validated.bundle.spent_names.clone();
                        let header_jam = validated.bundle.raw_header_jam.clone();
                        let pow_jam = validated.bundle.raw_pow_jam.clone();
                        let height = validated.bundle.header.height;
                        let digest = validated.bundle.header.digest;
                        match store.commit_block(validated.bundle) {
                            Ok(()) => {
                                let _ = mempool.on_block_committed_at_height(&tx_ids, &spent, height);
                                TipExtendOutcome::Committed {
                                    height,
                                    digest,
                                    header_jam,
                                    pow_jam,
                                    raw_txs_jam: canon_txs_jam,
                                }
                            }
                            Err(e) => TipExtendOutcome::StorageError(e.to_string()),
                        }
                    }
                    Err(ce) => TipExtendOutcome::Invalid {
                        penalty: consensus_error_penalty(&ce),
                        reason: ce.to_string(),
                    },
                }
            })
            .await;

            match outcome {
                Ok(TipExtendOutcome::Committed {
                    height,
                    digest,
                    header_jam,
                    pow_jam,
                    raw_txs_jam: canon_txs_jam,
                }) => {
                    self.scorer.record(peer, ScoreAction::ValidBlock);
                    self.mark_peer_responsive(peer);
                    self.shared.peer_book.write().record_success(peer);
                    self.pipeline.note_peer_tip(height);
                    self.shared.tip_notify.notify_waiters();
                    info!(height, digest = %digest, %peer, "committed live gossip block");
                    self.regossip_block_excluding(
                        digest,
                        header_jam,
                        pow_jam,
                        canon_txs_jam,
                        Some(peer),
                    )
                    .await;
                }
                Ok(TipExtendOutcome::Invalid { reason, penalty }) => {
                    warn!(%peer, height = blk.height, digest = %blk.digest, ?penalty, %reason, "rejected invalid live tip block");
                    if let Some(action) = penalty {
                        self.penalize_peer(peer, action).await;
                    }
                }
                Ok(TipExtendOutcome::StorageError(reason)) => {
                    warn!(height = blk.height, %reason, "storage error committing live block");
                }
                Ok(TipExtendOutcome::AlreadyKnown | TipExtendOutcome::TipMoved) => {}
                Err(e) => {
                    warn!(error = %e, "live tip validation worker failed");
                }
            }
            return;
        }

        // Case 2: Competing heavier fork (or multi-block catch-up ahead of our tip).
        let Some(tip_hdr) = local_tip_hdr else {
            return;
        };
        if blk.accumulated_work.0 <= tip_hdr.accumulated_work.0 {
            // Case 3: Lighter or equal-work block -> ignore cleanly.
            debug!(
                %peer,
                height = blk.height,
                digest = %blk.digest,
                "ignoring lighter or equal-work gossip block"
            );
            return;
        }

        let max_reorg_depth = self.max_reorg_depth();
        if blk.height > tip_hdr.height.saturating_add(MAX_AUTO_REORG_DEPTH) {
            debug!(
                %peer,
                height = blk.height,
                local_tip = tip_hdr.height,
                "announced block far ahead of tip; deferring to range catch-up"
            );
            return;
        }
        // Check pinned checkpoints BEFORE height-horizon / pre-harden short-circuiting so
        // peers advertising a conflicting digest at any pinned checkpoint are still penalized,
        // while stale low-height or unseen pre-harden blocks never trigger STARK verification.
        match evaluate_competing_gossip_bounds(
            blk.height,
            blk.digest,
            tip_hdr.height,
            max_reorg_depth,
            self.shared.enforce_checkpoints,
        ) {
            CompetingGossipDecision::Proceed => {}
            CompetingGossipDecision::BanCheckpointMismatch { expected } => {
                warn!(
                    %peer,
                    height = blk.height,
                    expected = %expected,
                    actual = %blk.digest,
                    "rejecting competing gossip block violating pinned checkpoint before PoW verification"
                );
                self.penalize_peer(peer, ScoreAction::InvalidPow).await;
                return;
            }
            CompetingGossipDecision::DropOutOfWindow(reason) => {
                debug!(
                    %peer,
                    height = blk.height,
                    local_tip = tip_hdr.height,
                    max_reorg_depth,
                    reason,
                    "ignoring competing gossip block outside reorg/checkpoint horizon before PoW verification"
                );
                return;
            }
        }

        // Prevalidate the announced competing block's header digest, checkpoint, coinbase structure,
        // parent-derived target/work/MTP (when its immediate parent is already canonical in store),
        // and cryptographic PoW BEFORE chasing any missing transactions or ancestors, regardless
        // of whether `blk.tx_ids` is empty! Prevents bogus-PoW or trivial-target competing blocks
        // from holding `orphan_permits` across network timeouts.
        {
            let validator = Arc::clone(&self.validator);
            let blk_verify = blk.clone();
            let known_parent_hdr = if blk.height > 0 {
                self.store
                    .get_header_by_height(blk.height - 1)
                    .ok()
                    .flatten()
                    .filter(|h| h.digest == blk.parent)
            } else {
                None
            };
            let known_parent_asert = known_parent_hdr
                .as_ref()
                .and_then(|h| self.store.get_asert_state(&h.digest).ok().flatten());
            let allow_anchor_for_check = if known_parent_hdr.is_some() {
                self.shared.allow_bootstrap_anchor
            } else {
                true
            };
            let check_parentless_zk = known_parent_hdr.is_none()
                && self.shared.verify_pow
                && self.shared.enforce_checkpoints;
            let ref_zk_ctx = if check_parentless_zk {
                self.local_reference_zk_context()
            } else {
                None
            };
            match tokio::task::spawn_blocking(move || {
                verify_block_header_against_parent_bounded(
                    &validator,
                    &blk_verify,
                    None,
                    known_parent_hdr.as_ref(),
                    known_parent_asert.as_ref(),
                    allow_anchor_for_check,
                    true,
                    check_parentless_zk,
                    ref_zk_ctx.as_ref(),
                )
            })
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err((action, reason))) => {
                    warn!(
                        %peer,
                        height = blk.height,
                        digest = %blk.digest,
                        %reason,
                        "rejecting competing gossip block with invalid header/PoW before ancestor chase"
                    );
                    if let Some(act) = action {
                        self.penalize_peer(peer, act).await;
                    }
                    return;
                }
                Err(e) => {
                    warn!(error = %e, "competing block header/PoW prevalidation worker failed");
                    return;
                }
            }
        }

        let fetched = match self
            .fetch_competing_branch(peer, &blk, inline_txs, tip_hdr.height, max_reorg_depth)
            .await
        {
            Ok(CompetingBranchFetch::Found(anc_h, anc_d, branch)) => (anc_h, anc_d, branch),
            Ok(CompetingBranchFetch::Skipped) => {
                return;
            }
            Ok(CompetingBranchFetch::Failed) => {
                debug!(
                    %peer,
                    height = blk.height,
                    digest = %blk.digest,
                    "peer failed to deliver linked ancestors for advertised competing block; penalizing"
                );
                self.penalize_peer(peer, ScoreAction::RequestTimeout).await;
                self.mark_peer_slow(peer);
                return;
            }
            Err(e) => {
                debug!(%peer, height = blk.height, error = %e, "failed fetching competing fork ancestors");
                return;
            }
        };

        let (common_ancestor, anc_digest, competing_blocks) = fetched;
        let store = Arc::clone(&self.store);
        let validator = Arc::clone(&self.validator);
        let mempool = Arc::clone(&self.mempool);
        let shared = Arc::clone(&self.shared);

        let reorg_res = tokio::task::spawn_blocking(move || {
            apply_competing_branch_blocking(
                &store,
                &validator,
                &mempool,
                &shared,
                common_ancestor,
                anc_digest,
                competing_blocks,
                max_reorg_depth,
            )
        })
        .await;

        match reorg_res {
            Ok(Ok(ReorgOutcome::Reorged {
                old_height,
                new_height,
                common_ancestor,
                old_tip_digest,
                new_tip_digest,
                tip_header_jam,
                tip_pow_jam,
                tip_txs_jam,
            })) => {
                warn!(
                    old_height,
                    new_height,
                    common_ancestor,
                    old_tip = %old_tip_digest,
                    new_tip = %new_tip_digest,
                    %peer,
                    "canonical chain reorged"
                );
                self.scorer.record(peer, ScoreAction::ValidBlock);
                self.mark_peer_responsive(peer);
                self.shared.peer_book.write().record_success(peer);
                self.pipeline.note_peer_tip(new_height);
                self.shared.tip_notify.notify_waiters();
                self.regossip_block_excluding(
                    new_tip_digest,
                    tip_header_jam,
                    tip_pow_jam,
                    tip_txs_jam,
                    Some(peer),
                )
                .await;
            }
            Ok(Ok(ReorgOutcome::Extended {
                new_height,
                new_tip_digest,
                tip_header_jam,
                tip_pow_jam,
                tip_txs_jam,
            })) => {
                info!(
                    height = new_height,
                    digest = %new_tip_digest,
                    %peer,
                    "caught up canonical tip via multi-block branch"
                );
                self.scorer.record(peer, ScoreAction::ValidBlock);
                self.mark_peer_responsive(peer);
                self.shared.peer_book.write().record_success(peer);
                self.pipeline.note_peer_tip(new_height);
                self.shared.tip_notify.notify_waiters();
                self.regossip_block_excluding(
                    new_tip_digest,
                    tip_header_jam,
                    tip_pow_jam,
                    tip_txs_jam,
                    Some(peer),
                )
                .await;
            }
            Ok(Ok(ReorgOutcome::InvalidBranch { reason, penalty })) => {
                warn!(
                    %peer,
                    height = blk.height,
                    digest = %blk.digest,
                    ?penalty,
                    %reason,
                    "rejected invalid competing fork; canonical chain preserved"
                );
                if let Some(action) = penalty {
                    self.penalize_peer(peer, action).await;
                }
            }
            Ok(Ok(ReorgOutcome::NotHeavier | ReorgOutcome::TooDeep | ReorgOutcome::AncestorMoved)) => {}
            Ok(Err(e)) => {
                warn!(%peer, error = %e, "reorg execution failed with storage error");
            }
            Err(e) => {
                warn!(error = %e, "reorg worker panicked");
            }
        }
    }

    async fn penalize_peer(&self, peer: PeerId, action: ScoreAction) {
        let banned = self.scorer.record(peer, action);
        if banned {
            purge_banned_peer_state(peer, &self.shared);
            let _ = self.cmd_tx.send(Command::DisconnectPeer { peer }).await;
        }
    }

    fn max_reorg_depth(&self) -> u64 {
        match self.store.config().mode {
            StorageMode::Pruned {
                keep_undo_blocks,
                keep_proofs_blocks,
            } => keep_undo_blocks
                .min(keep_proofs_blocks)
                .min(MAX_AUTO_REORG_DEPTH),
            StorageMode::Archive => MAX_AUTO_REORG_DEPTH,
        }
    }

    async fn collect_txs_for_block(
        &self,
        peer: PeerId,
        blk: &DecodedHeardBlock,
        inline_txs: Option<Vec<Vec<u8>>>,
    ) -> Result<Option<Vec<Vec<u8>>>, P2pError> {
        if blk.tx_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if let Some(txs) = inline_txs {
            if txs.len() == blk.tx_ids.len() {
                return Ok(Some(txs));
            }
        }

        let mut resolved: HashMap<Digest, Vec<u8>> = HashMap::with_capacity(blk.tx_ids.len());
        let mut missing: Vec<Digest> = Vec::new();
        for &tid in &blk.tx_ids {
            if let Some(entry) = self.mempool.get(&tid) {
                resolved.insert(tid, entry.raw_jam_bytes);
            } else if let Ok(Some((_, bytes))) = self.store.get_tx_by_id(&tid) {
                resolved.insert(tid, bytes);
            } else {
                missing.push(tid);
            }
        }

        if !missing.is_empty() {
            if let Ok(Ok(fetched)) = tokio::time::timeout(
                Duration::from_secs(10),
                self.mainnet_fetch_txs_by_id(peer, &missing),
            )
            .await
            {
                resolved.extend(fetched);
            }
        }

        // Fallback: fetch full bundled block-with-txs if any tx was still missing.
        if resolved.len() < blk.tx_ids.len() {
            if let Ok(Ok(Some(wb))) = tokio::time::timeout(
                Duration::from_secs(10),
                self.mainnet_fetch_block_with_txs_by_height(peer, blk.height),
            )
            .await
            {
                if wb.digest == blk.digest && wb.raw_txs_jam.len() == blk.tx_ids.len() {
                    return Ok(Some(wb.raw_txs_jam));
                }
            }
        }

        let mut ordered = Vec::with_capacity(blk.tx_ids.len());
        for &tid in &blk.tx_ids {
            if let Some(bytes) = resolved.remove(&tid) {
                ordered.push(bytes);
            } else {
                // Never accept a block with missing committed transactions.
                return Ok(None);
            }
        }
        Ok(Some(ordered))
    }

    /// Return `(local_tip_height, ref_zk_height, ref_zk_timestamp, ref_zk_target)` from the
    /// canonical store so parentless ZK target pre-screening only tightens below
    /// `GENESIS_TARGET_ATOM` when the claimed block is within the live reorg window, within 3 days
    /// of the reference ZK block, and inside the same ZK ASERT anchor regime.
    fn local_reference_zk_context(&self) -> Option<(u64, u64, u64, BigNum)> {
        let (tip_h, _) = self.store.tip().ok().flatten()?;
        let tip_hdr = self.store.get_header_by_height(tip_h).ok().flatten()?;
        if tip_hdr.puzzle_kind == PuzzleKind::Zk && tip_hdr.height > 0 {
            return Some((tip_h, tip_hdr.height, tip_hdr.timestamp, tip_hdr.target));
        }
        if let Ok(Some(asert)) = self.store.get_asert_state(&tip_hdr.digest) {
            if let Some(zk_h) = asert.last_zk_height {
                if let Ok(Some(zk_hdr)) = self.store.get_header_by_height(zk_h) {
                    if zk_hdr.puzzle_kind == PuzzleKind::Zk && zk_hdr.height > 0 {
                        return Some((tip_h, zk_hdr.height, zk_hdr.timestamp, zk_hdr.target));
                    }
                }
            }
        }
        None
    }

    async fn dispatch_polled_block(&self, peer: PeerId, blk: DecodedHeardBlock) {
        let is_direct_extension = match self.store.tip().ok().flatten() {
            None => blk.height == 0,
            Some((tip_h, tip_hash)) => {
                blk.parent == tip_hash && blk.height == tip_h.saturating_add(1)
            }
        };
        if is_direct_extension {
            let _ = tokio::time::timeout(
                COMPETING_BRANCH_TOTAL_DEADLINE,
                self.handle_live_gossip_block(peer, blk, None),
            )
            .await;
            return;
        }
        // Never block the live tip-follow poll loop inline on a competing-fork / orphan ancestor
        // chase: gate behind `orphan_permits` and run asynchronously.
        let Ok(orphan_permit) = Arc::clone(&self.shared.orphan_permits).try_acquire_owned() else {
            debug!(
                %peer,
                height = blk.height,
                "orphan/fork validation busy; skipping polled competing block"
            );
            return;
        };
        let handle = self.clone();
        tokio::spawn(async move {
            let _permit = orphan_permit;
            handle.handle_live_gossip_block(peer, blk, None).await;
        });
    }

    async fn fetch_competing_branch(
        &self,
        peer: PeerId,
        blk: &DecodedHeardBlock,
        inline_txs: Option<Vec<Vec<u8>>>,
        local_tip_h: u64,
        max_reorg_depth: u64,
    ) -> Result<CompetingBranchFetch, P2pError> {
        let deadline = Instant::now() + COMPETING_BRANCH_TOTAL_DEADLINE;
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Ok(CompetingBranchFetch::Failed);
        };
        let tip_txs = match tokio::time::timeout(
            rem,
            self.collect_txs_for_block(peer, blk, inline_txs),
        )
        .await
        {
            Ok(Ok(Some(txs))) => txs,
            Ok(Ok(None)) | Err(_) => return Ok(CompetingBranchFetch::Failed),
            Ok(Err(e)) => return Err(e),
        };
        let tip_wb = WireBlock {
            height: blk.height,
            digest: blk.digest,
            raw_header_jam: blk.page_jam.clone(),
            raw_pow_jam: None,
            raw_txs_jam: tip_txs,
        };

        // Fast path: 1-block competing fork whose parent is already canonical in NockrStore!
        if blk.height > 0 {
            let parent_h = blk.height - 1;
            if let Some(anc) = self.store.get_header_by_height(parent_h)? {
                if anc.digest == blk.parent {
                    if local_tip_h.saturating_sub(parent_h) > max_reorg_depth {
                        return Ok(CompetingBranchFetch::Skipped);
                    }
                    return Ok(CompetingBranchFetch::Found(
                        parent_h,
                        anc.digest,
                        vec![tip_wb],
                    ));
                }
            }
        } else {
            // Cannot reorg genesis itself.
            return Ok(CompetingBranchFetch::Skipped);
        }

        // Multi-block fork: locate canonical common ancestor using `Elders` first.
        let mut common_ancestor: Option<(u64, Digest)> = None;
        let mut probe_digest = blk.parent;
        let mut tried_blk_digest = false;
        let max_elder_rounds = ((max_reorg_depth / 23) + 2).min(16);

        for _ in 0..max_elder_rounds {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return Ok(CompetingBranchFetch::Failed);
            };
            let resp = tokio::time::timeout(
                rem.min(Duration::from_secs(8)),
                self.mainnet_fetch_elders(peer, probe_digest),
            )
            .await;
            let elders = match resp {
                Ok(Ok(Some(e))) if !e.block_ids.is_empty() => e,
                _ => {
                    if !tried_blk_digest && probe_digest != blk.digest {
                        tried_blk_digest = true;
                        probe_digest = blk.digest;
                        continue;
                    }
                    break;
                }
            };

            let count = elders.block_ids.len();
            for (idx, &eid) in elders.block_ids.iter().enumerate() {
                let eh = elders
                    .oldest_height
                    .saturating_add((count.saturating_sub(1).saturating_sub(idx)) as u64);
                if eh < blk.height {
                    if let Some(canon) = self.store.get_header_by_height(eh)? {
                        if canon.digest == eid {
                            common_ancestor = Some((eh, eid));
                            break;
                        }
                    }
                }
            }
            if common_ancestor.is_some() {
                break;
            }
            if elders.oldest_height == 0
                || local_tip_h.saturating_sub(elders.oldest_height) > max_reorg_depth
            {
                return Ok(CompetingBranchFetch::Skipped);
            }
            let Some(&oldest_id) = elders.block_ids.last() else {
                break;
            };
            if oldest_id == probe_digest {
                break;
            }
            probe_digest = oldest_id;
        }

        // If `Elders` found a common ancestor, fetch `[anc_h + 1 ..= blk.height - 1]` via range.
        if let Some((anc_h, anc_digest)) = common_ancestor {
            if local_tip_h.saturating_sub(anc_h) > max_reorg_depth {
                return Ok(CompetingBranchFetch::Skipped);
            }
            let needed_ancestors = blk.height.saturating_sub(anc_h).saturating_sub(1);
            if needed_ancestors <= MAX_AUTO_REORG_DEPTH {
                let mut branch: Vec<WireBlock> =
                    Vec::with_capacity((needed_ancestors as usize).saturating_add(1));
                let mut cursor = anc_h.saturating_add(1);
                let mut linkage_ok = true;
                let mut expected_prev = anc_digest;

                while cursor < blk.height {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        return Ok(CompetingBranchFetch::Failed);
                    };
                    let rem_blocks = blk.height.saturating_sub(cursor);
                    let chunk_len = rem_blocks.min(u64::from(MAINNET_MAX_RANGE_LEN)) as u8;
                    let Ok(Ok((fetched, _))) = tokio::time::timeout(
                        rem.min(Duration::from_secs(12)),
                        self.mainnet_fetch_block_range(peer, cursor, chunk_len),
                    )
                    .await
                    else {
                        linkage_ok = false;
                        break;
                    };
                    if fetched.is_empty() {
                        linkage_ok = false;
                        break;
                    }
                    for wb in fetched {
                        if wb.height != cursor {
                            linkage_ok = false;
                            break;
                        }
                        let Ok(pg) = Page::decode_wire_jam(&wb.raw_header_jam) else {
                            linkage_ok = false;
                            break;
                        };
                        if pg.parent != expected_prev {
                            linkage_ok = false;
                            break;
                        }
                        expected_prev = wb.digest;
                        branch.push(wb);
                        cursor = cursor.saturating_add(1);
                    }
                    if !linkage_ok {
                        break;
                    }
                }

                if linkage_ok && expected_prev == blk.parent {
                    branch.push(tip_wb);
                    return Ok(CompetingBranchFetch::Found(anc_h, anc_digest, branch));
                }
            }
        }

        // Fallback: walk backward height-by-height via `BlockWithTxsByHeight`, strictly bounded
        // by `deadline` (`COMPETING_BRANCH_TOTAL_DEADLINE`) and `MAX_AUTO_REORG_DEPTH`.
        let mut rev_ancestors: Vec<WireBlock> = Vec::new();
        let mut cur_h = blk.height - 1;
        let mut expected_digest = blk.parent;
        let max_walk = max_reorg_depth.min(MAX_AUTO_REORG_DEPTH);

        for _ in 0..=max_walk {
            if let Some(canon) = self.store.get_header_by_height(cur_h)? {
                if canon.digest == expected_digest {
                    if local_tip_h.saturating_sub(cur_h) > max_reorg_depth {
                        return Ok(CompetingBranchFetch::Skipped);
                    }
                    rev_ancestors.reverse();
                    rev_ancestors.push(tip_wb);
                    return Ok(CompetingBranchFetch::Found(
                        cur_h,
                        expected_digest,
                        rev_ancestors,
                    ));
                }
            }
            if rev_ancestors.len() as u64 >= MAX_AUTO_REORG_DEPTH {
                return Ok(CompetingBranchFetch::Skipped);
            }
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return Ok(CompetingBranchFetch::Failed);
            };
            let Ok(Ok(Some(wb))) = tokio::time::timeout(
                rem.min(Duration::from_secs(8)),
                self.mainnet_fetch_block_with_txs_by_height(peer, cur_h),
            )
            .await
            else {
                return Ok(CompetingBranchFetch::Failed);
            };
            if wb.height != cur_h || wb.digest != expected_digest {
                return Ok(CompetingBranchFetch::Failed);
            }
            let Ok(page) = Page::decode_wire_jam(&wb.raw_header_jam) else {
                return Ok(CompetingBranchFetch::Failed);
            };
            let next_parent = page.parent;
            rev_ancestors.push(wb);
            if cur_h == 0 {
                return Ok(CompetingBranchFetch::Failed);
            }
            cur_h -= 1;
            expected_digest = next_parent;
        }
        Ok(CompetingBranchFetch::Failed)
    }

    /// Periodic tip-poll fallback: probe a peer for missed tip blocks (including `> 256` blocks
    /// behind catch-up via batched ranges) OR heavier competing forks (including shorter-but-heavier
    /// dual-puzzle forks) using `Elders` / `BlockByHeight` / `BlockRangeWithTxs`.
    async fn poll_peer_for_live_updates(&self, peer: PeerId, batch_size: u8) {
        if self.scorer.is_banned(&peer) {
            return;
        }
        let local_tip = match self.store.tip() {
            Ok(Some((h, d))) => {
                let hdr = self.store.get_header_by_height(h).ok().flatten();
                Some((h, d, hdr))
            }
            Ok(None) => None,
            Err(_) => return,
        };

        let Some((local_h, local_hash, local_hdr)) = local_tip else {
            if let Ok(Ok(Some(blk))) = tokio::time::timeout(
                Duration::from_secs(8),
                self.mainnet_fetch_block_by_height(peer, 0),
            )
            .await
            {
                self.dispatch_polled_block(peer, blk).await;
            }
            return;
        };

        // 1. Fast probe: check `Elders(Digest::ZERO)` (supported by `nockr` peers) to see peer's tip.
        let mut known_peer_tip: Option<u64> = None;
        if let Ok(Ok(Some(elders))) = tokio::time::timeout(
            Duration::from_secs(6),
            self.mainnet_fetch_elders(peer, Digest::ZERO),
        )
        .await
        {
            if !elders.block_ids.is_empty() {
                let peer_tip_h = elders
                    .oldest_height
                    .saturating_add((elders.block_ids.len() - 1) as u64);
                let peer_tip_hash = elders.block_ids[0];

                if peer_tip_h == local_h && peer_tip_hash == local_hash {
                    return;
                } else if peer_tip_h > local_h.saturating_add(16) {
                    // Far behind (> 16 blocks, including > MAX_AUTO_REORG_DEPTH = 256):
                    // do NOT fetch just `peer_tip_h` and return early (which would drop it and
                    // stall forever!); fall straight through to Step 2 batched range catch-up!
                    known_peer_tip = Some(peer_tip_h);
                } else if peer_tip_h > local_h {
                    if let Ok(Ok(Some(blk))) = tokio::time::timeout(
                        Duration::from_secs(8),
                        self.mainnet_fetch_block_by_height(peer, peer_tip_h),
                    )
                    .await
                    {
                        self.dispatch_polled_block(peer, blk).await;
                        return;
                    }
                    known_peer_tip = Some(peer_tip_h);
                } else {
                    // `peer_tip_h <= local_h`: if the peer's tip differs from our canonical block
                    // at `peer_tip_h` (and `peer_tip_h > 0`), fetch `peer_tip_h` so a shorter-but-
                    // heavier dual-puzzle fork is detected via `accumulated_work` comparison!
                    if peer_tip_h > 0 && peer_tip_hash != local_hash {
                        let on_our_canonical = self
                            .store
                            .get_header_by_height(peer_tip_h)
                            .ok()
                            .flatten()
                            .is_some_and(|hdr| hdr.digest == peer_tip_hash);
                        if !on_our_canonical {
                            if let Ok(Ok(Some(blk))) = tokio::time::timeout(
                                Duration::from_secs(8),
                                self.mainnet_fetch_block_by_height(peer, peer_tip_h),
                            )
                            .await
                            {
                                self.dispatch_polled_block(peer, blk).await;
                            }
                        }
                    }
                    return;
                }
            }
        }

        // 2. Batched range catch-up starting at `local_h + 1` (handles arbitrary depth including
        //    > 256 blocks behind without hitting `MAX_AUTO_REORG_DEPTH`!), or fork fallback.
        let next_h = local_h.saturating_add(1);
        if let Ok(Ok(Some(blk))) = tokio::time::timeout(
            Duration::from_secs(8),
            self.mainnet_fetch_block_by_height(peer, next_h),
        )
        .await
        {
            if blk.parent == local_hash {
                let catchup_batch = batch_size.clamp(1, MAINNET_MAX_RANGE_LEN);
                let shutdown_rx = self.shared.shutdown_tx.subscribe();
                let mut cur_h = next_h;
                let mut any_committed = false;

                loop {
                    if *shutdown_rx.borrow() || self.scorer.is_banned(&peer) {
                        break;
                    }
                    let fetch_len = known_peer_tip
                        .map(|tip| {
                            tip.saturating_sub(cur_h)
                                .saturating_add(1)
                                .min(u64::from(catchup_batch)) as u8
                        })
                        .unwrap_or(catchup_batch)
                        .clamp(1, MAINNET_MAX_RANGE_LEN);
                    let batch_fetch_tip = self.store.tip().ok().flatten();
                    let Ok(Ok((mut blocks, _))) = tokio::time::timeout(
                        Duration::from_secs(12),
                        self.mainnet_fetch_block_range(peer, cur_h, fetch_len),
                    )
                    .await
                    else {
                        break;
                    };
                    if blocks.is_empty() {
                        break;
                    }
                    let batch_max_h =
                        match validate_fetched_range(&mut blocks, cur_h, u64::from(fetch_len)) {
                            Ok(max_h) => max_h,
                            Err(reason) => {
                                warn!(
                                    %peer,
                                    cur_h,
                                    %reason,
                                    "peer returned out-of-range blocks during live catch-up; penalizing"
                                );
                                self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                                self.mark_peer_slow(peer);
                                return;
                            }
                        };

                    let pipeline = Arc::clone(&self.pipeline);
                    let shared = Arc::clone(&self.shared);
                    let ingest_res = tokio::task::spawn_blocking(move || {
                        let pre_batch = match pipeline.prevalidate_batch_unlocked_against_tip(
                            blocks,
                            Some(batch_fetch_tip),
                        ) {
                            Ok(pb) => pb,
                            Err(e) => return (false, Err(e)),
                        };
                        let internally_linked = pre_batch.is_internally_linked();
                        let _guard = shared.reorg_lock.blocking_lock();
                        (internally_linked, pipeline.commit_prevalidated_batch(pre_batch))
                    })
                    .await;

                    match ingest_res {
                        Ok((_, Ok(m))) if m.committed > 0 => {
                            any_committed = true;
                            self.scorer.record(peer, ScoreAction::ValidBlock);
                            self.mark_peer_responsive(peer);
                            self.shared.peer_book.write().record_success(peer);
                            self.shared.tip_notify.notify_waiters();
                            let committed_max = m.max_committed_height.unwrap_or(batch_max_h);
                            cur_h = cur_h.max(committed_max.saturating_add(1));
                            if let Some(tip) = known_peer_tip {
                                if cur_h > tip {
                                    break;
                                }
                            } else if (m.committed as u8) < fetch_len {
                                break;
                            }
                        }
                        Ok((_, Ok(m))) => {
                            if m.new_tip.is_some_and(|(th, _)| th >= cur_h) {
                                cur_h = cur_h.max(batch_max_h.saturating_add(1));
                                if let Some(tip) = known_peer_tip {
                                    if cur_h > tip {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            } else {
                                self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                                self.mark_peer_slow(peer);
                                return;
                            }
                        }
                        Ok((_, Err(P2pError::TipMoved))) => {
                            // Break out of batched fast-path on concurrent tip move / reorg so
                            // `handle_live_gossip_block` or the next poll tick handles any fork
                            // cleanly without falsely banning the peer.
                            break;
                        }
                        Ok((true, Err(P2pError::Consensus(ref ce))))
                            if matches!(&**ce, ConsensusError::InvalidParent { .. }) =>
                        {
                            // Valid-PoW contiguous competing branch during live catch-up: break
                            // out without banning so single-block Elders reorg path resolves it.
                            break;
                        }
                        Ok((_, Err(P2pError::Consensus(ce)))) => {
                            if let Some(action) = consensus_error_penalty(&ce) {
                                self.penalize_peer(peer, action).await;
                            }
                            return;
                        }
                        Ok((_, Err(P2pError::Codec(_)))) => {
                            self.penalize_peer(peer, ScoreAction::MalformedFrame).await;
                            self.mark_peer_slow(peer);
                            return;
                        }
                        _ => break,
                    }
                }
                if any_committed {
                    return;
                }
            }
            // Otherwise (minority fork or single-block fallback): dispatch without blocking poll loop!
            self.dispatch_polled_block(peer, blk).await;
            return;
        }

        // 3. Same-height heavier-fork probe: check `local_h` in case peer has a heavier sibling block.
        if let Some(tip_hdr) = local_hdr {
            if let Ok(Ok(Some(blk))) = tokio::time::timeout(
                Duration::from_secs(8),
                self.mainnet_fetch_block_by_height(peer, local_h),
            )
            .await
            {
                if blk.digest != local_hash && blk.accumulated_work.0 > tip_hdr.accumulated_work.0 {
                    self.dispatch_polled_block(peer, blk).await;
                }
            }
        }
    }

    /// Gracefully shut down the P2P swarm, stop live tip-following loops, and wait for
    /// `peers.json` to be atomically flushed to disk.
    pub async fn shutdown(&self) {
        let _ = self.shared.shutdown_tx.send(true);
        let (done_tx, done_rx) = oneshot::channel();
        if self
            .cmd_tx
            .send(Command::Shutdown { done: done_tx })
            .await
            .is_ok()
        {
            let _ = tokio::time::timeout(Duration::from_secs(5), done_rx).await;
        }
    }
}

enum FetchRangeOutcome {
    Blocks {
        peer: PeerId,
        blocks: Vec<WireBlock>,
        wire_bytes: u64,
        dl_secs: f64,
    },
    AllPeersEmpty {
        empty_peers: Vec<PeerId>,
    },
}

enum CompetingBranchFetch {
    Found(u64, Digest, Vec<WireBlock>),
    Skipped,
    Failed,
}

enum TipExtendOutcome {
    Committed {
        height: u64,
        digest: Digest,
        header_jam: Vec<u8>,
        pow_jam: Option<Vec<u8>>,
        raw_txs_jam: Vec<Vec<u8>>,
    },
    AlreadyKnown,
    TipMoved,
    Invalid {
        reason: String,
        penalty: Option<ScoreAction>,
    },
    StorageError(String),
}

enum ReorgOutcome {
    Reorged {
        old_height: u64,
        new_height: u64,
        common_ancestor: u64,
        old_tip_digest: Digest,
        new_tip_digest: Digest,
        tip_header_jam: Vec<u8>,
        tip_pow_jam: Option<Vec<u8>>,
        tip_txs_jam: Vec<Vec<u8>>,
    },
    Extended {
        new_height: u64,
        new_tip_digest: Digest,
        tip_header_jam: Vec<u8>,
        tip_pow_jam: Option<Vec<u8>>,
        tip_txs_jam: Vec<Vec<u8>>,
    },
    InvalidBranch {
        reason: String,
        penalty: Option<ScoreAction>,
    },
    NotHeavier,
    TooDeep,
    AncestorMoved,
}

struct CommittedTipWire {
    height: u64,
    digest: Digest,
    header_jam: Vec<u8>,
    pow_jam: Option<Vec<u8>>,
    txs_jam: Vec<Vec<u8>>,
}

fn prune_cooldown_peers(cooldown: &mut HashMap<PeerId, Instant>, now: Instant) {
    cooldown.retain(|_, &mut until| until > now);
}

/// Map an inbound codec `std::io::ErrorKind` to a peer-reputation penalty.
///
/// Local backpressure (`WouldBlock` from our codec pre-read semaphore) and local shutdown
/// (`BrokenPipe`) MUST NEVER penalize honest remote peers. Remote Slowloris read deadlines
/// (`TimedOut`) and corrupt/truncated wire frames (`InvalidData` / `UnexpectedEof`) are
/// penalized immediately.
fn io_error_kind_penalty(kind: std::io::ErrorKind) -> Option<ScoreAction> {
    match kind {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::BrokenPipe => None,
        std::io::ErrorKind::TimedOut => Some(ScoreAction::RequestTimeout),
        std::io::ErrorKind::InvalidData | std::io::ErrorKind::UnexpectedEof => {
            Some(ScoreAction::MalformedFrame)
        }
        _ => None,
    }
}

/// Map an inbound `request_response` failure to a peer-reputation penalty.
fn inbound_failure_penalty(error: &InboundFailure) -> Option<ScoreAction> {
    match error {
        InboundFailure::Timeout => Some(ScoreAction::RequestTimeout),
        InboundFailure::Io(io_err) => io_error_kind_penalty(io_err.kind()),
        InboundFailure::ConnectionClosed
        | InboundFailure::UnsupportedProtocols
        | InboundFailure::ResponseOmission => None,
    }
}

/// Map an outbound `request_response` failure to a peer-reputation penalty.
///
/// Protocol mismatch (`UnsupportedProtocols`), normal disconnects (`ConnectionClosed`), and
/// transient dial errors (`DialFailure`) MUST NEVER penalize peers. Remote response timeouts
/// (`Timeout`) and corrupt/bomb responses (`Io(InvalidData | UnexpectedEof | TimedOut)`) are
/// still penalized so malicious peers cannot send CBOR bombs unpenalized.
fn outbound_failure_penalty(error: &OutboundFailure) -> Option<ScoreAction> {
    match error {
        OutboundFailure::Timeout => Some(ScoreAction::RequestTimeout),
        OutboundFailure::Io(io_err) => io_error_kind_penalty(io_err.kind()),
        OutboundFailure::ConnectionClosed
        | OutboundFailure::DialFailure
        | OutboundFailure::UnsupportedProtocols => None,
    }
}

/// Detect whether `validator` enforces mainnet checkpoints by probing with a minimal
/// height-0 header whose digest deliberately differs from `checkpoint_at(0)`.
fn validator_enforces_checkpoints(validator: &BlockValidator) -> bool {
    let probe_page = Page {
        version: 0,
        digest: Digest::ZERO,
        pow: None,
        parent: Digest::ZERO,
        tx_ids: Vec::new(),
        coinbase: CoinbaseSplit::V0(Vec::new()),
        timestamp: 1,
        epoch_counter: 0,
        target: BigNum::from_u64(1),
        accumulated_work: BigNum::from_u64(1),
        height: 0,
        msg: Vec::new(),
    };
    let Ok(jam_bytes) = probe_page.encode_header_without_pow_jam() else {
        return true;
    };
    matches!(
        validator.prevalidate_block_stateless(jam_bytes, None, Vec::new()),
        Err(ConsensusError::CheckpointMismatch { .. })
    )
}

/// Detect whether `validator` enforces cryptographic PoW by probing with a minimal
/// height-1 header with `pow = None`.
fn validator_verifies_pow(validator: &BlockValidator) -> bool {
    let mut probe_page = Page {
        version: 0,
        digest: Digest::ZERO,
        pow: None,
        parent: Digest::ZERO,
        tx_ids: Vec::new(),
        coinbase: CoinbaseSplit::V0(Vec::new()),
        timestamp: 1,
        epoch_counter: 1,
        target: BigNum::from_u64(1),
        accumulated_work: BigNum::from_u64(1),
        height: 1,
        msg: Vec::new(),
    };
    if let Ok(d) = probe_page.compute_digest() {
        probe_page.digest = d;
    }
    let Ok(jam_bytes) = probe_page.encode_header_without_pow_jam() else {
        return true;
    };
    matches!(
        validator.prevalidate_block_stateless(jam_bytes, None, Vec::new()),
        Err(ConsensusError::MissingPow { .. })
    )
}

/// Fast header verification for intermediate binary-search probes in `discover_mainnet_tip`:
/// checks exact height, strict wire decode, version gating, canonical `compute_digest() == digest`,
/// checkpoint match (when configured), and PoW presence (when `verify_pow` is enabled).
fn verify_probe_block_header(
    blk: &DecodedHeardBlock,
    expected_height: u64,
    enforce_checkpoints: bool,
    verify_pow: bool,
) -> Result<(), String> {
    if blk.height != expected_height {
        return Err(format!(
            "probe height mismatch: expected {expected_height}, got {}",
            blk.height
        ));
    }
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, &blk.page_jam, CueBudget::DEFAULT_WIRE, true)
        .map_err(|e| format!("cue probe page failed: {e}"))?;
    let page = Page::decode_wire_noun(&arena, root)
        .map_err(|e| format!("decode probe page failed: {e}"))?;
    if page.height != expected_height || page.digest != blk.digest {
        return Err(format!(
            "probe metadata mismatch at height {expected_height}: declared ({}, {}), decoded ({}, {})",
            blk.height, blk.digest, page.height, page.digest
        ));
    }
    let expected_ver = if expected_height >= V1_PHASE_HEIGHT { 1 } else { 0 };
    if page.version != expected_ver {
        return Err(format!(
            "probe version {} != expected {expected_ver} at height {expected_height}",
            page.version
        ));
    }
    let computed_digest = page
        .compute_digest()
        .map_err(|e| format!("recompute probe digest failed: {e}"))?;
    if computed_digest != page.digest {
        return Err(format!(
            "probe digest mismatch at height {expected_height}: declared {}, computed {computed_digest}",
            page.digest
        ));
    }
    if enforce_checkpoints {
        if let Some(expected_cp) = checkpoint_at(expected_height) {
            if page.digest != expected_cp {
                return Err(format!(
                    "probe checkpoint mismatch at height {expected_height}: expected {expected_cp}, got {}",
                    page.digest
                ));
            }
        }
    }
    if verify_pow && expected_height > 0 && page.pow.is_none() {
        return Err(format!("probe block missing PoW at height {expected_height}"));
    }
    Ok(())
}

/// Unified peer-reputation mapping for [`ConsensusError`] across sync, live gossip, reorg,
/// and `/nock/sync/3` `PushBlock` paths:
/// - Local verifier/GPU/cache setup faults (`AiPowSetupFault`) NEVER penalize or ban peers (`None`).
/// - Mild clock skew (`InvalidTimestamp`) or structural decode issues incur a bounded `MalformedFrame`
///   penalty rather than an immediate `-100` instant ban.
/// - Consensus-invalid PoW/coinbase/tx/state transitions incur `InvalidPow`.
pub fn consensus_error_penalty(err: &ConsensusError) -> Option<ScoreAction> {
    match err {
        ConsensusError::AiPowSetupFault(_) => None,
        ConsensusError::InvalidTimestamp { .. }
        | ConsensusError::Noun(_)
        | ConsensusError::Jam(_) => Some(ScoreAction::MalformedFrame),
        _ => Some(ScoreAction::InvalidPow),
    }
}

/// Full stateless header + cryptographic PoW verification without requiring transaction bodies,
/// optionally enforcing the parentless ZK target plausibility bound before STARK verification.
fn verify_block_header_and_pow_bounded(
    validator: &BlockValidator,
    blk: &DecodedHeardBlock,
    expected_height: Option<u64>,
    check_parentless_zk: bool,
    local_ref_zk_ctx: Option<&(u64, u64, u64, BigNum)>,
) -> Result<(), (Option<ScoreAction>, String)> {
    verify_block_header_against_parent_bounded(
        validator,
        blk,
        expected_height,
        None,
        None,
        true,
        true,
        check_parentless_zk,
        local_ref_zk_ctx,
    )
}

/// Decision returned by [`evaluate_competing_gossip_bounds`] before running PoW verification.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CompetingGossipDecision {
    Proceed,
    BanCheckpointMismatch { expected: Digest },
    DropOutOfWindow(&'static str),
}

/// Pure O(1) pre-STARK filter for competing gossip blocks:
/// 1. When checkpoints are enforced, any conflicting digest at a pinned checkpoint height
///    triggers an immediate checkpoint-mismatch penalty (preserving liar-peer bans).
/// 2. Rejects blocks strictly below `tip_height.saturating_sub(max_reorg_depth)` before running
///    PoW verification so parentless low-height gossip blocks cannot fall back to
///    `GENESIS_TARGET_ATOM` and waste STARK CPU.
/// 3. When checkpoints are enforced and our tip is at or past `HARDEN_PHASE_HEIGHT`, drops
///    unseen pre-harden (`< HARDEN_PHASE_HEIGHT`) gossip blocks cleanly before PoW verification.
fn evaluate_competing_gossip_bounds(
    blk_height: u64,
    blk_digest: Digest,
    tip_height: u64,
    max_reorg_depth: u64,
    enforce_checkpoints: bool,
) -> CompetingGossipDecision {
    if enforce_checkpoints {
        if let Some(expected) = checkpoint_at(blk_height) {
            if blk_digest != expected {
                return CompetingGossipDecision::BanCheckpointMismatch { expected };
            }
        }
    }
    if blk_height < tip_height.saturating_sub(max_reorg_depth) {
        return CompetingGossipDecision::DropOutOfWindow("below local reorg horizon");
    }
    if enforce_checkpoints && tip_height >= HARDEN_PHASE_HEIGHT && blk_height < HARDEN_PHASE_HEIGHT
    {
        return CompetingGossipDecision::DropOutOfWindow("unseen pre-harden block");
    }
    CompetingGossipDecision::Proceed
}

/// Classify benign mempool admission errors that MUST NOT penalize or ban honest peers
/// across both `%heard-tx` gossip and `/nock/sync/3` `SendTxData`.
fn is_non_punitive_mempool_err(err: &MempoolError) -> bool {
    matches!(
        err,
        MempoolError::AlreadyKnown(_)
            | MempoolError::VariantPayload(_)
            | MempoolError::MissingUtxo { .. }
            | MempoolError::PoolFull
            | MempoolError::InputConflict { .. }
            | MempoolError::PolicyRejected(_)
            | MempoolError::TipChanged
            | MempoolError::Tx(nockr_primitives::tx::TxError::Malformed(
                "v1 transactions are not accepted before v1 activation",
            ))
            | MempoolError::Tx(nockr_primitives::tx::TxError::LockFailed(
                "absolute min timelock"
                    | "absolute max timelock"
                    | "relative min timelock"
                    | "relative max timelock"
                    | "protocol fund note immature (< 100 blocks)"
                    | "v0 transaction timelock not satisfied at candidate height"
                    | "transaction invalidated by intervening tip change"
                    | "transaction timelock expired after intervening tip advance",
            ))
    )
}

/// Header + optional parent-derived target/work/epoch/MTP + optional cryptographic PoW verification
/// without requiring transaction bodies, plus optional parentless ZK target plausibility
/// pre-screening before running expensive ZK STARK verification.
#[allow(clippy::too_many_arguments)]
fn verify_block_header_against_parent_bounded(
    validator: &BlockValidator,
    blk: &DecodedHeardBlock,
    expected_height: Option<u64>,
    parent_hdr: Option<&StoredHeader>,
    parent_asert: Option<&PuzzleAsertRecord>,
    allow_bootstrap_anchor: bool,
    verify_pow_crypto: bool,
    check_parentless_zk: bool,
    local_ref_zk_ctx: Option<&(u64, u64, u64, BigNum)>,
) -> Result<(), (Option<ScoreAction>, String)> {
    if check_parentless_zk && parent_hdr.is_none() && blk.height > 0 {
        let page = Page::decode_wire_jam(&blk.page_jam).map_err(|e| {
            (
                Some(ScoreAction::MalformedFrame),
                format!("decode parentless header failed: {e}"),
            )
        })?;
        let is_zk = page
            .pow
            .as_ref()
            .is_none_or(|p| p.puzzle_kind() == PuzzleKind::Zk);
        if is_zk {
            // Only tighten below `GENESIS_TARGET_ATOM` when our local ZK reference is fresh
            // (within the reorg window, <= 3 days clock distance, and same ZK ASERT anchor regime)
            // so nodes resuming from old snapshots or after multi-day AI streaks never false-ban.
            let fresh_ref_target = local_ref_zk_ctx.and_then(|(tip_h, ref_h, ref_ts, ref_t)| {
                let within_window = page.height >= tip_h.saturating_sub(MAX_AUTO_REORG_DEPTH)
                    && page.height <= tip_h.saturating_add(MAX_AUTO_REORG_DEPTH);
                let within_3_days = page.timestamp.abs_diff(*ref_ts) <= 3 * 24 * 3_600;
                let same_anchor = active_asert_anchor(PuzzleKind::Zk, *ref_h)
                    .map(|a| a.activation_height)
                    == active_asert_anchor(PuzzleKind::Zk, page.height)
                        .map(|a| a.activation_height);
                (within_window && within_3_days && same_anchor).then_some(&ref_t.0)
            });
            if !is_plausible_parentless_zk_target(&page.target.0, fresh_ref_target) {
                return Err((
                    Some(ScoreAction::InvalidPow),
                    format!(
                        "parentless ZK-PoW block at height {} claims implausibly easy target {}",
                        page.height, page.target.0
                    ),
                ));
            }
        }
    }
    let _ = verify_block_header_against_parent_keep(
        validator,
        blk,
        expected_height,
        parent_hdr,
        parent_asert,
        allow_bootstrap_anchor,
        verify_pow_crypto,
    )?;
    Ok(())
}

/// Same as [`verify_block_header_against_parent_bounded`], returning the opaque
/// [`PrevalidatedHeader`] so Case 1 live gossip never re-cues the header or re-verifies the
/// PoW STARK.
fn verify_block_header_against_parent_keep(
    validator: &BlockValidator,
    blk: &DecodedHeardBlock,
    expected_height: Option<u64>,
    parent_hdr: Option<&StoredHeader>,
    parent_asert: Option<&PuzzleAsertRecord>,
    allow_bootstrap_anchor: bool,
    verify_pow_crypto: bool,
) -> Result<PrevalidatedHeader, (Option<ScoreAction>, String)> {
    if let Some(exp_h) = expected_height {
        if blk.height != exp_h {
            return Err((
                Some(ScoreAction::MalformedFrame),
                format!("block height mismatch: expected {exp_h}, got {}", blk.height),
            ));
        }
    }
    let pre_hdr = validator
        .prevalidate_header_against_parent_keep(
            blk.page_jam.clone(),
            None,
            parent_hdr,
            parent_asert,
            allow_bootstrap_anchor,
            verify_pow_crypto,
        )
        .map_err(|e| (consensus_error_penalty(&e), e.to_string()))?;
    let page = pre_hdr.page();
    if page.height != blk.height || page.digest != blk.digest {
        return Err((
            Some(ScoreAction::MalformedFrame),
            format!(
                "block metadata mismatch: declared ({}, {}), decoded ({}, {})",
                blk.height, blk.digest, page.height, page.digest
            ),
        ));
    }
    // `decode_and_check_header` already verified `page.compute_digest() == page.digest` whenever
    // `page.pow.is_some()` or `page.height == 0` (all production blocks). For synthetic
    // `verify_pow = false` no-PoW blocks, verify digest here to reject forged headers pre-chase.
    if page.pow.is_none() && page.height > 0 {
        let computed_digest = page.compute_digest().map_err(|e| {
            (
                Some(ScoreAction::MalformedFrame),
                format!("recompute block digest failed: {e}"),
            )
        })?;
        if computed_digest != page.digest {
            return Err((
                Some(ScoreAction::InvalidPow),
                format!(
                    "block digest mismatch at height {}: declared {}, computed {computed_digest}",
                    page.height, page.digest
                ),
            ));
        }
    }
    Ok(pre_hdr)
}

/// Choose `(target_tip, slow_peer_reference_tip)` from verified peer tips so a single outlier
/// peer cannot hijack `target_tip` or demote honest peers into cooldown.
///
/// - When `observed_tips.len() >= 3`: use `max` iff at least 2 peers are within 16 blocks of
///   `max`; otherwise use the upper median (`sorted[n / 2]`) so an isolated outlier cannot
///   demote the honest majority.
/// - When `observed_tips.len() == 2`: use `max` as `target_tip`, and if the two peers disagree
///   by `> 16` blocks return `slow_ref = None` so the lower peer is NOT prematurely banished into
///   45s cooldown before range fetching proves which peer actually serves canonical ranges.
/// - When `observed_tips.len() == 1`: use that single verified tip.
fn select_consensus_target_tip(observed_tips: &[(PeerId, u64)]) -> Option<(u64, Option<u64>)> {
    if observed_tips.is_empty() {
        return None;
    }
    let mut heights: Vec<u64> = observed_tips.iter().map(|&(_, h)| h).collect();
    heights.sort_unstable();
    let n = heights.len();
    let max_h = heights[n - 1];
    if n == 1 {
        return Some((max_h, Some(max_h)));
    }
    if n == 2 {
        let min_h = heights[0];
        if min_h.saturating_add(16) >= max_h {
            return Some((max_h, Some(max_h)));
        }
        return Some((max_h, None));
    }
    let near_max = heights
        .iter()
        .filter(|&&h| h.saturating_add(16) >= max_h)
        .count();
    let chosen = if near_max >= 2 { max_h } else { heights[n / 2] };
    Some((chosen, Some(chosen)))
}

/// Strictly validate a fetched block range against requested `[expected_start .. expected_start + expected_len)`:
/// - Non-empty and `blocks.len() <= expected_len`
/// - Sorted ascending by height with `min_h == expected_start` and strictly contiguous heights
///   (zero gaps, zero duplicates, zero out-of-range or already-committed replays below `expected_start`).
///
/// Returns the maximum height `max_h >= expected_start` on success.
fn validate_fetched_range(
    blocks: &mut [WireBlock],
    expected_start: u64,
    expected_len: u64,
) -> Result<u64, String> {
    if blocks.is_empty() {
        return Err("empty block range".into());
    }
    if expected_len == 0 || (blocks.len() as u64) > expected_len {
        return Err(format!(
            "returned {} blocks exceeds requested length {expected_len}",
            blocks.len()
        ));
    }
    blocks.sort_by_key(|b| b.height);
    let min_h = blocks[0].height;
    if min_h != expected_start {
        return Err(format!(
            "returned start height {min_h} != requested {expected_start}"
        ));
    }
    for (idx, blk) in blocks.iter().enumerate() {
        let Some(exp_h) = expected_start.checked_add(idx as u64) else {
            return Err("expected height overflow".into());
        };
        if blk.height != exp_h {
            return Err(format!(
                "non-contiguous or duplicate height {} at index {idx} (expected {exp_h})",
                blk.height
            ));
        }
    }
    let max_h = blocks[blocks.len() - 1].height;
    Ok(max_h)
}

#[allow(clippy::too_many_arguments)]
fn apply_competing_branch_blocking(
    store: &NockrStore,
    validator: &BlockValidator,
    mempool: &Mempool,
    shared: &SharedState,
    common_ancestor: u64,
    anc_digest: Digest,
    competing_blocks: Vec<WireBlock>,
    max_reorg_depth: u64,
) -> Result<ReorgOutcome, P2pError> {
    if competing_blocks.is_empty() {
        return Ok(ReorgOutcome::NotHeavier);
    }

    // Phase 0: Stateless parallel cryptographic validation & linkage verification BEFORE
    // acquiring `reorg_lock` or touching MDBX!
    let expected_meta: Vec<(u64, Digest)> = competing_blocks
        .iter()
        .enumerate()
        .map(|(idx, b)| (common_ancestor.saturating_add(1 + idx as u64), b.digest))
        .collect();
    for (wb, &(exp_h, _)) in competing_blocks.iter().zip(&expected_meta) {
        if wb.height != exp_h {
            return Ok(ReorgOutcome::InvalidBranch {
                reason: format!(
                    "non-contiguous competing branch height {} != expected {exp_h}",
                    wb.height
                ),
                penalty: Some(ScoreAction::MalformedFrame),
            });
        }
    }

    let raw_inputs: Vec<_> = competing_blocks
        .into_iter()
        .map(|b| (b.raw_header_jam, b.raw_pow_jam, b.raw_txs_jam))
        .collect();

    let prevalidated = match validator.prevalidate_blocks_parallel(raw_inputs) {
        Ok(p) => p,
        Err(ce) => {
            return Ok(ReorgOutcome::InvalidBranch {
                penalty: consensus_error_penalty(&ce),
                reason: ce.to_string(),
            })
        }
    };

    let mut prev_digest = anc_digest;
    for (pre, &(exp_h, claimed_d)) in prevalidated.iter().zip(&expected_meta) {
        if pre.page.height != exp_h || pre.page.digest != claimed_d {
            return Ok(ReorgOutcome::InvalidBranch {
                reason: format!("competing block metadata mismatch at height {exp_h}"),
                penalty: Some(ScoreAction::MalformedFrame),
            });
        }
        if pre.page.parent != prev_digest {
            return Ok(ReorgOutcome::InvalidBranch {
                reason: format!("broken competing branch parent linkage at height {exp_h}"),
                penalty: Some(ScoreAction::MalformedFrame),
            });
        }
        prev_digest = pre.page.digest;
    }

    let Some(last_pre) = prevalidated.last() else {
        return Ok(ReorgOutcome::NotHeavier);
    };
    let candidate_final_work = last_pre.page.accumulated_work.0.clone();

    // Phase 1: Serialize under `reorg_lock` and validate the ENTIRE competing branch strictly
    // READ-ONLY against `common_ancestor` via `validate_competing_branch_against_ancestor`.
    // ZERO bytes of MDBX or `StaticFiles` are mutated unless every single block passes AND
    // final verified accumulated work strictly exceeds the canonical tip!
    let _guard = shared.reorg_lock.blocking_lock();
    let Some((old_tip_h, old_tip_digest)) = store.tip()? else {
        return Ok(ReorgOutcome::AncestorMoved);
    };
    let Some(old_tip_hdr) = store.get_header_by_height(old_tip_h)? else {
        return Ok(ReorgOutcome::AncestorMoved);
    };
    let Some(canon_anc) = store.get_header_by_height(common_ancestor)? else {
        return Ok(ReorgOutcome::AncestorMoved);
    };
    if canon_anc.digest != anc_digest {
        return Ok(ReorgOutcome::AncestorMoved);
    }
    if candidate_final_work <= old_tip_hdr.accumulated_work.0 {
        return Ok(ReorgOutcome::NotHeavier);
    }
    if old_tip_h.saturating_sub(common_ancestor) > max_reorg_depth {
        return Ok(ReorgOutcome::TooDeep);
    }

    let validated_branch = match validator.validate_competing_branch_against_ancestor(
        store,
        common_ancestor,
        prevalidated,
    ) {
        Ok(v) => v,
        Err(ConsensusError::Storage(StorageError::InvalidReorg(msg)))
            if msg.contains("missing undo log") =>
        {
            return Ok(ReorgOutcome::TooDeep);
        }
        Err(ConsensusError::Storage(se)) => return Err(P2pError::Storage(se)),
        Err(ce) => {
            return Ok(ReorgOutcome::InvalidBranch {
                penalty: consensus_error_penalty(&ce),
                reason: ce.to_string(),
            })
        }
    };

    let Some(last_validated) = validated_branch.last() else {
        return Ok(ReorgOutcome::NotHeavier);
    };
    if last_validated.page.accumulated_work.0 <= old_tip_hdr.accumulated_work.0 {
        return Ok(ReorgOutcome::NotHeavier);
    }

    // Phase 2: Extract ready-to-commit `BlockBundle`s, committed tx metadata, and tip gossip payload.
    let mut bundles: Vec<BlockBundle> = Vec::with_capacity(validated_branch.len());
    let mut new_committed_tx_ids: Vec<Digest> = Vec::new();
    let mut new_spent_names: Vec<NoteName> = Vec::new();
    let mut last_tip_info: Option<CommittedTipWire> = None;

    for validated in validated_branch {
        let bundle = validated.bundle;
        for (id, _) in &bundle.raw_txs {
            new_committed_tx_ids.push(*id);
        }
        new_spent_names.extend_from_slice(&bundle.spent_names);
        last_tip_info = Some(CommittedTipWire {
            height: bundle.header.height,
            digest: bundle.header.digest,
            header_jam: bundle.raw_header_jam.clone(),
            pow_jam: bundle.raw_pow_jam.clone(),
            txs_jam: bundle.raw_txs.iter().map(|(_, b)| b.clone()).collect(),
        });
        bundles.push(bundle);
    }

    let Some(CommittedTipWire {
        height: new_height,
        digest: new_tip_digest,
        header_jam: tip_header_jam,
        pow_jam: tip_pow_jam,
        txs_jam: tip_txs_jam,
    }) = last_tip_info
    else {
        return Ok(ReorgOutcome::NotHeavier);
    };

    let is_true_reorg = common_ancestor < old_tip_h;
    if is_true_reorg {
        // Collect exact `reverted_created_names` (from MDBX undo logs) and reverted raw txs
        // BEFORE atomically replacing `(common_ancestor + 1)..=old_tip_h` via `store.apply_reorg`.
        let mut reverted_created_names: Vec<NoteName> = Vec::new();
        {
            let snap = store.read_snapshot()?;
            for h in common_ancestor.saturating_add(1)..=old_tip_h {
                if let Some(undo) = snap.get_undo_block(h)? {
                    reverted_created_names.extend(undo.created_names);
                }
            }
        }
        let mut reverted_raw_txs: Vec<Vec<u8>> = Vec::new();
        for h in common_ancestor.saturating_add(1)..=old_tip_h {
            if let Some((_, _, _, Some(txs))) =
                store.read_canonical_block_parts(h, false, false, true)?
            {
                reverted_raw_txs.extend(txs.into_iter().map(|(_, raw)| raw));
            }
        }

        // Phase 3 (atomic swap): Commit the entire competing branch in ONE crash-atomic call!
        store.apply_reorg(common_ancestor, bundles)?;

        // Reconcile Mempool against the post-reorg canonical UTXO set BEFORE re-admitting
        // non-conflicting transactions from reverted blocks.
        let _ = mempool.on_reorg(
            &reverted_created_names,
            &new_committed_tx_ids,
            &new_spent_names,
            new_height,
            store,
        );
        let candidate_h = new_height.saturating_add(1);
        for raw_tx in reverted_raw_txs {
            let _ = mempool.admit_raw_tx(raw_tx, candidate_h, Some(store));
        }

        Ok(ReorgOutcome::Reorged {
            old_height: old_tip_h,
            new_height,
            common_ancestor,
            old_tip_digest,
            new_tip_digest,
            tip_header_jam,
            tip_pow_jam,
            tip_txs_jam,
        })
    } else {
        // Pure forward extension (`common_ancestor == old_tip_h`): commit each validated block
        // sequentially and keep mempool synchronized per committed height.
        for bundle in bundles {
            let tx_ids: Vec<Digest> = bundle.raw_txs.iter().map(|(id, _)| *id).collect();
            let spent = bundle.spent_names.clone();
            let height = bundle.header.height;
            store.commit_block(bundle)?;
            let _ = mempool.on_block_committed_at_height(&tx_ids, &spent, height);
        }
        Ok(ReorgOutcome::Extended {
            new_height,
            new_tip_digest,
            tip_header_jam,
            tip_pow_jam,
            tip_txs_jam,
        })
    }
}

fn decode_tx_id_from_jam(raw_jam: &[u8]) -> Result<Digest, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, raw_jam, CueBudget::CONSENSUS_TX, true)
        .map_err(|e| P2pError::Codec(format!("cue raw tx failed: {e}")))?;
    nockr_primitives::tx::extract_tx_id_from_noun(&arena, root)
        .map_err(|e| P2pError::Codec(format!("extract tx_id failed: {e}")))
}

/// Spawn a live dual-protocol QUIC v1 + DNS `libp2p` P2P node on the Tokio runtime.
pub async fn spawn_p2p_node(
    config: P2pConfig,
    store: Arc<NockrStore>,
    validator: Arc<BlockValidator>,
    mempool: Arc<Mempool>,
) -> Result<P2pHandle, P2pError> {
    // Persistent Ed25519 identity & peer book when `data_dir` is configured.
    let (keypair, peer_book, peer_book_path) = match &config.data_dir {
        Some(dir) => {
            let kp = load_or_create_keypair(dir)?;
            let pb_path = dir.join(PEER_BOOK_FILENAME);
            let pb = match PeerBook::load(&pb_path) {
                Ok(book) => book,
                Err(e) => {
                    warn!(path = %pb_path.display(), error = %e, "failed to load peers.json; starting fresh");
                    PeerBook::new()
                }
            };
            (kp, pb, Some(pb_path))
        }
        None => (
            libp2p::identity::Keypair::generate_ed25519(),
            PeerBook::new(),
            None,
        ),
    };

    let persisted_candidates = peer_book.dial_candidates(32);
    let initial_peer_book_ordered = peer_book.peers_ordered();
    let enforce_checkpoints = validator_enforces_checkpoints(&validator);
    let verify_pow = validator_verifies_pow(&validator);
    let agent_ver = config.agent_version.clone();
    // Shared pre-read memory semaphore passed into BOTH request-response codecs so at most
    // `MAX_CONCURRENT_INBOUND_REQUESTS` (64) inbound wire reads can allocate buffers at once!
    let inbound_read_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_INBOUND_REQUESTS));
    let sync_read_permits = Arc::clone(&inbound_read_permits);
    let mainnet_read_permits = Arc::clone(&inbound_read_permits);

    let mut swarm: Swarm<NockrBehaviour> = SwarmBuilder::with_existing_identity(keypair)
        .with_tokio()
        .with_quic()
        .with_dns()
        .map_err(|e| P2pError::Transport(format!("dns init failed: {e}")))?
        .with_behaviour(|key| {
            let local_peer_id = PeerId::from(key.public());
            let identify = identify::Behaviour::new(
                identify::Config::new(LEGACY_IDENTIFY_PROTOCOL.to_string(), key.public())
                    .with_agent_version(agent_ver),
            );
            let ping = ping::Behaviour::new(ping::Config::new());
            let kad_cfg = kad::Config::new(LEGACY_KAD_PROTOCOL);
            let kad = kad::Behaviour::with_config(
                local_peer_id,
                MemoryStore::new(local_peer_id),
                kad_cfg,
            );
            let rr_cfg = request_response::Config::default()
                .with_request_timeout(Duration::from_secs(30))
                .with_max_concurrent_streams(MAX_CONCURRENT_RR_STREAMS);
            let sync = request_response::Behaviour::with_codec(
                InboundTrackedCodec::new(ZstdSyncCodec::new(sync_read_permits)),
                [(NOCKR_SYNC_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg.clone(),
            );
            let mainnet_rr = request_response::Behaviour::with_codec(
                InboundTrackedCodec::new(MainnetCborCodec::new(mainnet_read_permits)),
                [(MAINNET_REQ_RES_PROTOCOL, ProtocolSupport::Full)],
                rr_cfg,
            );
            Ok(NockrBehaviour {
                identify,
                ping,
                kad,
                sync,
                mainnet_rr,
            })
        })
        .map_err(|e| P2pError::Transport(format!("build behaviour: {e}")))?
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(120)))
        .build();

    let local_peer_id = *swarm.local_peer_id();
    for addr in &config.listen_addrs {
        swarm
            .listen_on(addr.clone())
            .map_err(|e| P2pError::Transport(format!("listen {addr}: {e}")))?;
    }

    let (shutdown_tx, _) = watch::channel(false);
    let shared = Arc::new(SharedState {
        local_peer_id,
        listen_addrs: RwLock::new(Vec::new()),
        connected_peers: RwLock::new(HashSet::new()),
        mainnet_peers: RwLock::new(HashSet::new()),
        sync_peers: RwLock::new(HashSet::new()),
        preferred_peers: RwLock::new(Vec::new()),
        cooldown_peers: RwLock::new(HashMap::new()),
        peer_book: RwLock::new(peer_book),
        recent_gossip_blocks: RwLock::new(HashMap::new()),
        equix_replay: Mutex::new(EquixReplayCache::new()),
        reorg_lock: Arc::new(tokio::sync::Mutex::new(())),
        orphan_permits: Arc::new(Semaphore::new(1)),
        shutdown_tx,
        tip_notify: Notify::new(),
        allow_bootstrap_anchor: config.allow_bootstrap_anchor,
        enforce_checkpoints,
        verify_pow,
    });
    let scorer = Arc::new(PeerScorer::new(config.scorer.clone()));
    let pipeline = Arc::new(StagedSyncPipeline::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        config.allow_bootstrap_anchor,
    ));

    let (cmd_tx, mut cmd_rx) = mpsc::channel::<Command>(256);
    let swarm_cmd_tx = cmd_tx.clone();
    let handle = P2pHandle {
        cmd_tx,
        shared: Arc::clone(&shared),
        scorer: Arc::clone(&scorer),
        pipeline: Arc::clone(&pipeline),
        validator: Arc::clone(&validator),
        mempool: Arc::clone(&mempool),
        store: Arc::clone(&store),
    };

    let (listen_ready_tx, listen_ready_rx) = oneshot::channel::<()>();
    let mut listen_ready_opt = Some(listen_ready_tx);

    let bootnodes = config.bootnodes.clone();
    let agent_version = config.agent_version.clone();

    let (sync_resp_tx, mut sync_resp_rx) =
        mpsc::channel::<(ResponseChannel<SyncResponse>, SyncResponse, Option<PeerId>)>(128);
    let (mainnet_resp_tx, mut mainnet_resp_rx) = mpsc::channel::<MainnetInboundReply>(128);
    let (block_gossip_tx, mut block_gossip_rx) = mpsc::channel::<InboundBlockGossip>(64);
    let (tx_gossip_tx, mut tx_gossip_rx) = mpsc::channel::<InboundTxGossip>(128);
    let gossip_queues = GossipQueues {
        block_tx: block_gossip_tx,
        tx_tx: tx_gossip_tx,
    };
    let inbound_req_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_INBOUND_REQUESTS));
    let inbound_cpu_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_INBOUND_CPU_TASKS));

    // Spawn dedicated live BLOCK gossip & automatic reorg worker coordinator.
    // Completely isolated from tx gossip so `MissingUtxo` tx floods can NEVER drop or delay
    // live `[%heard-block]` announcements; competing-fork/orphan blocks use a dedicated 1-permit
    // `orphan_permits` semaphore so fake orphan floods cannot starve tip-extension blocks.
    {
        let gossip_handle = handle.clone();
        let mut gossip_shutdown_rx = shared.shutdown_tx.subscribe();
        let block_gossip_permits = Arc::new(Semaphore::new(4));
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = gossip_shutdown_rx.changed() => {
                        if changed.is_err() || *gossip_shutdown_rx.borrow() {
                            break;
                        }
                    }
                    maybe_ev = block_gossip_rx.recv() => {
                        let Some(ev) = maybe_ev else {
                            break;
                        };
                        let is_orphan_or_fork = match gossip_handle.store.tip().ok().flatten() {
                            None => ev.block.height != 0,
                            Some((tip_h, tip_hash)) => {
                                !(ev.block.parent == tip_hash
                                    && ev.block.height == tip_h.saturating_add(1))
                            }
                        };
                        if is_orphan_or_fork {
                            let Ok(orphan_permit) =
                                Arc::clone(&gossip_handle.shared.orphan_permits)
                                    .try_acquire_owned()
                            else {
                                debug!("orphan/fork validation busy; dropping excess orphan block event");
                                continue;
                            };
                            let h = gossip_handle.clone();
                            tokio::spawn(async move {
                                let _permit = orphan_permit;
                                h.handle_live_gossip_block(ev.peer, ev.block, ev.inline_txs).await;
                            });
                        } else {
                            let Ok(permit) = Arc::clone(&block_gossip_permits).acquire_owned().await else {
                                break;
                            };
                            let h = gossip_handle.clone();
                            tokio::spawn(async move {
                                let _permit = permit;
                                h.handle_live_gossip_block(ev.peer, ev.block, ev.inline_txs).await;
                            });
                        }
                    }
                }
            }
        });
    }

    // Spawn dedicated live TX gossip coordinator with isolated permits and queue.
    {
        let gossip_handle = handle.clone();
        let mut gossip_shutdown_rx = shared.shutdown_tx.subscribe();
        let tx_gossip_permits = Arc::new(Semaphore::new(4));
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    changed = gossip_shutdown_rx.changed() => {
                        if changed.is_err() || *gossip_shutdown_rx.borrow() {
                            break;
                        }
                    }
                    maybe_ev = tx_gossip_rx.recv() => {
                        let Some(ev) = maybe_ev else {
                            break;
                        };
                        let Ok(permit) = Arc::clone(&tx_gossip_permits).acquire_owned().await else {
                            break;
                        };
                        let h = gossip_handle.clone();
                        tokio::spawn(async move {
                            let _permit = permit;
                            h.handle_live_gossip_tx(ev.peer, ev.raw_tx_jam).await;
                        });
                    }
                }
            }
        });
    }

    let swarm_shared = Arc::clone(&shared);
    tokio::spawn(async move {
        let mut pending_sync: HashMap<
            OutboundRequestId,
            oneshot::Sender<Result<SyncResponse, P2pError>>,
        > = HashMap::new();
        let mut pending_mainnet: HashMap<
            OutboundRequestId,
            oneshot::Sender<Result<NockchainResponse, P2pError>>,
        > = HashMap::new();
        let mut conn_tracker = ConnectionTracker::default();
        let mut kad_bootstrapped = false;

        let mut dialed_addrs: HashSet<String> = HashSet::new();
        for addr in &bootnodes {
            dialed_addrs.insert(addr.to_string());
            if let Err(e) = swarm.dial(addr.clone()) {
                warn!(%addr, error = %e, "initial bootnode dial failed");
            }
        }
        // Dial persisted peers from `peers.json` alongside bootnodes on startup!
        for (pid, addrs) in persisted_candidates {
            if pid == local_peer_id {
                continue;
            }
            for addr in &addrs {
                swarm.behaviour_mut().kad.add_address(&pid, addr.clone());
            }
            if let Some(first_addr) = addrs.into_iter().next() {
                if dialed_addrs.insert(first_addr.to_string()) {
                    if let Err(e) = swarm.dial(first_addr.clone()) {
                        debug!(%pid, %first_addr, error = %e, "initial persisted peer dial failed");
                    }
                }
            }
        }

        let mut peer_flush_tick = tokio::time::interval(PEER_BOOK_FLUSH_INTERVAL);
        peer_flush_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        peer_flush_tick.tick().await;
        let peer_flush_lock = Arc::new(Semaphore::new(1));
        let last_flushed_peers = Arc::new(parking_lot::Mutex::new(Some(initial_peer_book_ordered)));

        let mut peer_redial_tick = tokio::time::interval(PEER_REDIAL_INTERVAL);
        peer_redial_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        peer_redial_tick.tick().await;

        loop {
            tokio::select! {
                _ = peer_flush_tick.tick() => {
                    // Always prune expired cooldowns & stale gossip dedup entries every 60s.
                    let now = Instant::now();
                    prune_cooldown_peers(&mut swarm_shared.cooldown_peers.write(), now);
                    swarm_shared
                        .recent_gossip_blocks
                        .write()
                        .retain(|_, &mut ts| now.saturating_duration_since(ts) < BLOCK_GOSSIP_DEDUP_TTL);

                    // Clone `PeerBook` under a brief read lock and offload atomic disk `fsync`
                    // onto `spawn_blocking` so neither disk I/O nor a write lock ever stalls
                    // the Swarm event loop!
                    if let Some(ref pb_path) = peer_book_path {
                        if let Ok(flush_permit) = Arc::clone(&peer_flush_lock).try_acquire_owned() {
                            let maybe_snapshot = {
                                let book = swarm_shared.peer_book.read();
                                if book.is_dirty() {
                                    let ordered = book.peers_ordered();
                                    if last_flushed_peers.lock().as_ref() != Some(&ordered) {
                                        Some((book.clone(), ordered))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            };
                            if let Some((mut book_snapshot, ordered)) = maybe_snapshot {
                                let path_clone = pb_path.clone();
                                let flushed_ref = Arc::clone(&last_flushed_peers);
                                tokio::task::spawn_blocking(move || {
                                    let _flush_permit = flush_permit;
                                    match book_snapshot.save_atomic(&path_clone) {
                                        Ok(()) => {
                                            *flushed_ref.lock() = Some(ordered);
                                        }
                                        Err(e) => {
                                            warn!(path = %path_clone.display(), error = %e, "periodic peers.json flush failed");
                                        }
                                    }
                                });
                            }
                        }
                    }
                }
                _ = peer_redial_tick.tick() => {
                    let now = Instant::now();
                    let connected = swarm_shared.connected_peers.read().clone();
                    let healthy_mainnet = {
                        let mp = swarm_shared.mainnet_peers.read();
                        let cooldown = swarm_shared.cooldown_peers.read();
                        mp.iter()
                            .filter(|p| {
                                connected.contains(p)
                                    && !scorer.is_banned(p)
                                    && cooldown.get(p).is_none_or(|&until| until <= now)
                            })
                            .count()
                    };
                    if healthy_mainnet < MIN_HEALTHY_PEERS {
                        let mut dialed = 0usize;
                        for addr in &bootnodes {
                            if dialed >= 8 {
                                break;
                            }
                            if swarm.dial(addr.clone()).is_ok() {
                                dialed += 1;
                            }
                        }
                        let candidates = swarm_shared.peer_book.read().dial_candidates(24);
                        for (pid, addrs) in candidates {
                            if dialed >= 20 {
                                break;
                            }
                            if pid == local_peer_id
                                || connected.contains(&pid)
                                || scorer.is_banned(&pid)
                            {
                                continue;
                            }
                            for addr in &addrs {
                                swarm.behaviour_mut().kad.add_address(&pid, addr.clone());
                            }
                            if let Some(first_addr) = addrs.into_iter().next() {
                                if swarm.dial(first_addr).is_ok() {
                                    dialed += 1;
                                }
                            }
                        }
                        if !connected.is_empty() || dialed > 0 {
                            let _ = swarm.behaviour_mut().kad.bootstrap();
                        }
                        if dialed > 0 {
                            debug!(
                                connected = connected.len(),
                                healthy_mainnet,
                                dialed,
                                "periodic peer redial and Kademlia bootstrap refresh"
                            );
                        }
                    }
                }
                Some((channel, response, banned_peer)) = sync_resp_rx.recv() => {
                    let _ = swarm.behaviour_mut().sync.send_response(channel, response);
                    if let Some(peer) = banned_peer {
                        purge_banned_peer_state(peer, &swarm_shared);
                        let _ = swarm.disconnect_peer_id(peer);
                    }
                }
                Some(reply) = mainnet_resp_rx.recv() => {
                    let _ = swarm
                        .behaviour_mut()
                        .mainnet_rr
                        .send_response(reply.channel, reply.response);
                    if let Some(peer) = reply.ip_abuse_peer {
                        if reply.ip_abuse_ips.is_empty() {
                            record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                        } else {
                            for ip in reply.ip_abuse_ips {
                                if scorer.record_ip_abuse(ip) {
                                    warn!(
                                        %peer,
                                        %ip,
                                        "temporarily excluding IP after repeated transport/codec abuse"
                                    );
                                }
                            }
                        }
                    }
                    if let Some(peer) = reply.banned_peer {
                        purge_banned_peer_state(peer, &swarm_shared);
                        let _ = swarm.disconnect_peer_id(peer);
                    }
                }
                Some(cmd) = cmd_rx.recv() => {
                    match cmd {
                        Command::Dial { addr, reply } => {
                            let res = swarm
                                .dial(addr.clone())
                                .map_err(|e| P2pError::Transport(format!("dial {addr}: {e}")));
                            let _ = reply.send(res);
                        }
                        Command::SendSyncRequest { peer, request, reply } => {
                            let req_id = swarm
                                .behaviour_mut()
                                .sync
                                .send_request(&peer, InboundWireRequest::Ok(request));
                            pending_sync.insert(req_id, reply);
                        }
                        Command::SendMainnetRequest { peer, request, reply } => {
                            let req_id = swarm
                                .behaviour_mut()
                                .mainnet_rr
                                .send_request(&peer, InboundWireRequest::Ok(request));
                            pending_mainnet.insert(req_id, reply);
                        }
                        Command::DisconnectPeer { peer } => {
                            let _ = swarm.disconnect_peer_id(peer);
                        }
                        Command::RedialPeers => {
                            let connected = swarm_shared.connected_peers.read().clone();
                            let mut dialed = 0usize;
                            for addr in &bootnodes {
                                if swarm.dial(addr.clone()).is_ok() {
                                    dialed += 1;
                                }
                            }
                            let candidates = swarm_shared.peer_book.read().dial_candidates(24);
                            for (pid, addrs) in candidates {
                                if dialed >= 24 {
                                    break;
                                }
                                if pid == local_peer_id
                                    || connected.contains(&pid)
                                    || scorer.is_banned(&pid)
                                {
                                    continue;
                                }
                                for addr in &addrs {
                                    swarm.behaviour_mut().kad.add_address(&pid, addr.clone());
                                }
                                if let Some(first_addr) = addrs.into_iter().next() {
                                    if swarm.dial(first_addr).is_ok() {
                                        dialed += 1;
                                    }
                                }
                            }
                            let _ = swarm.behaviour_mut().kad.bootstrap();
                            info!(
                                connected = connected.len(),
                                dialed,
                                "triggered immediate peer redial and Kademlia refresh"
                            );
                        }
                        Command::Shutdown { done } => {
                            info!(peer = %local_peer_id, "shutting down P2P swarm");
                            if let Some(ref pb_path) = peer_book_path {
                                let flush_permit =
                                    Arc::clone(&peer_flush_lock).acquire_owned().await.ok();
                                let mut book_snapshot = swarm_shared.peer_book.read().clone();
                                let path_clone = pb_path.clone();
                                let _ = tokio::task::spawn_blocking(move || {
                                    let _flush_permit = flush_permit;
                                    if let Err(e) = book_snapshot.save_atomic(&path_clone) {
                                        warn!(path = %path_clone.display(), error = %e, "shutdown peers.json flush failed");
                                    }
                                })
                                .await;
                            }
                            let _ = done.send(());
                            break;
                        }
                    }
                }
                Some(event) = swarm.next() => {
                    match event {
                        SwarmEvent::NewListenAddr { address, .. } => {
                            info!(peer = %local_peer_id, addr = %address, "P2P listening");
                            swarm_shared.listen_addrs.write().push(address);
                            if let Some(tx) = listen_ready_opt.take() {
                                let _ = tx.send(());
                            }
                        }
                        SwarmEvent::ConnectionEstablished {
                            peer_id,
                            connection_id,
                            endpoint,
                            ..
                        } => {
                            let remote_ip = extract_ip(endpoint.get_remote_address());
                            let is_inbound = endpoint.is_listener();
                            match conn_tracker.try_admit(
                                connection_id,
                                peer_id,
                                remote_ip,
                                is_inbound,
                                &scorer,
                            ) {
                                Ok(()) => {}
                                Err(ConnRejectReason::PeerBanned) => {
                                    warn!(peer = %peer_id, ?connection_id, "disconnecting banned peer");
                                    if is_inbound {
                                        if let Some(ip) = remote_ip {
                                            if scorer.record_ip_abuse(ip) {
                                                warn!(%ip, "excluding IP after repeated banned-peer inbound reconnects");
                                            }
                                        }
                                    }
                                    purge_banned_peer_state(peer_id, &swarm_shared);
                                    let _ = swarm.disconnect_peer_id(peer_id);
                                    let _ = swarm.close_connection(connection_id);
                                    continue;
                                }
                                Err(ConnRejectReason::IpBanned { ip }) => {
                                    warn!(
                                        peer = %peer_id,
                                        ?connection_id,
                                        %ip,
                                        "rejecting connection from transport-abuse excluded IP"
                                    );
                                    let _ = swarm.close_connection(connection_id);
                                    continue;
                                }
                                Err(ConnRejectReason::PerPeerCap { current }) => {
                                    warn!(
                                        peer = %peer_id,
                                        ?connection_id,
                                        current,
                                        max = MAX_CONNECTIONS_PER_PEER,
                                        "per-peer connection cap exceeded; closing excess connection"
                                    );
                                    let _ = swarm.close_connection(connection_id);
                                    continue;
                                }
                                Err(ConnRejectReason::InboundCap { current }) => {
                                    warn!(
                                        peer = %peer_id,
                                        ?connection_id,
                                        current,
                                        max = MAX_ESTABLISHED_INBOUND,
                                        "total inbound connection cap exceeded; closing connection"
                                    );
                                    let _ = swarm.close_connection(connection_id);
                                    continue;
                                }
                                Err(ConnRejectReason::PerIpCap { ip }) => {
                                    warn!(
                                        peer = %peer_id,
                                        ?connection_id,
                                        %ip,
                                        "per-IP connection cap exceeded; closing connection"
                                    );
                                    let _ = swarm.close_connection(connection_id);
                                    continue;
                                }
                            }
                            swarm_shared.connected_peers.write().insert(peer_id);
                            let remote_addr = endpoint.get_remote_address().clone();
                            swarm.behaviour_mut().kad.add_address(&peer_id, remote_addr.clone());
                            if peer_id != local_peer_id {
                                let is_outbound = endpoint.is_dialer();
                                let record_addrs = if is_outbound
                                    || !swarm_shared.peer_book.read().contains(&peer_id)
                                {
                                    vec![remote_addr]
                                } else {
                                    Vec::new()
                                };
                                swarm_shared.peer_book.write().record_seen_with_priority(
                                    peer_id,
                                    &record_addrs,
                                    None,
                                    is_outbound,
                                );
                            }
                            if !kad_bootstrapped {
                                let _ = swarm.behaviour_mut().kad.bootstrap();
                                kad_bootstrapped = true;
                            }
                            debug!(peer = %peer_id, ?connection_id, "P2P connection established");
                        }
                        SwarmEvent::ConnectionClosed {
                            peer_id,
                            connection_id,
                            num_established,
                            ..
                        } => {
                            let remaining = conn_tracker.release(connection_id, peer_id, &scorer);
                            if num_established == 0 || remaining == 0 {
                                swarm_shared.connected_peers.write().remove(&peer_id);
                                swarm_shared.mainnet_peers.write().remove(&peer_id);
                                swarm_shared.sync_peers.write().remove(&peer_id);
                                swarm_shared.preferred_peers.write().retain(|&p| p != peer_id);
                                prune_cooldown_peers(
                                    &mut swarm_shared.cooldown_peers.write(),
                                    Instant::now(),
                                );
                            }
                        }
                        SwarmEvent::Behaviour(NockrBehaviourEvent::Identify(
                            identify::Event::Received { peer_id, info, .. },
                        )) => {
                            let supports_mainnet = info
                                .protocols
                                .iter()
                                .any(|p| p == &MAINNET_REQ_RES_PROTOCOL);
                            let supports_sync = info
                                .protocols
                                .iter()
                                .any(|p| p == &NOCKR_SYNC_PROTOCOL);
                            if supports_mainnet {
                                swarm_shared.mainnet_peers.write().insert(peer_id);
                                info!(
                                    peer = %peer_id,
                                    agent = %info.agent_version,
                                    "identified mainnet /nockchain-2-req-res peer"
                                );
                            }
                            if supports_sync {
                                swarm_shared.sync_peers.write().insert(peer_id);
                            }
                            // Derive local-address eligibility strictly from the peer's verified
                            // remote transport IP in `conn_tracker`, NEVER from attacker-controlled
                            // `info.observed_addr`.
                            let transport_ips = conn_tracker.peer_ips(&peer_id);
                            let allow_local_addrs =
                                transport_ips.iter().any(|ip| !is_routable_ip(*ip));
                            let filtered_addrs: Vec<Multiaddr> = info
                                .listen_addrs
                                .into_iter()
                                .filter(|addr| is_allowed_identify_addr(addr, allow_local_addrs))
                                .take(MAX_IDENTIFY_KAD_ADDRS_PER_PEER)
                                .collect();
                            if peer_id != local_peer_id && !scorer.is_banned(&peer_id) {
                                // Promote validated listen addresses ahead of an inbound ephemeral
                                // source port, while never letting untrusted Identify overwrite a
                                // verified outbound dial address at `addrs[0]`.
                                let promote_listen = !conn_tracker.peer_has_outbound(&peer_id);
                                swarm_shared.peer_book.write().record_seen_with_priority(
                                    peer_id,
                                    &filtered_addrs,
                                    Some(info.agent_version.clone()),
                                    promote_listen,
                                );
                            }
                            for addr in filtered_addrs {
                                swarm.behaviour_mut().kad.add_address(&peer_id, addr);
                            }
                        }
                        SwarmEvent::Behaviour(NockrBehaviourEvent::Sync(RrEvent::Message {
                            peer,
                            message,
                            ..
                        })) => match message {
                            RrMessage::Request { request, channel, .. } => {
                                let request = match request {
                                    InboundWireRequest::Ok(req) => req,
                                    InboundWireRequest::ReadError(kind) => {
                                        drop(channel);
                                        if let Some(action) = io_error_kind_penalty(kind) {
                                            debug!(%peer, ?action, ?kind, "inbound /nock/sync/3 codec read failure; penalizing peer");
                                            if action == ScoreAction::MalformedFrame {
                                                record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                                            }
                                            if scorer.record(peer, action) {
                                                purge_banned_peer_state(peer, &swarm_shared);
                                                let _ = swarm.disconnect_peer_id(peer);
                                            }
                                        } else {
                                            debug!(%peer, ?kind, "inbound /nock/sync/3 codec backpressure (non-penalized)");
                                        }
                                        continue;
                                    }
                                };
                                let Ok(req_permit) =
                                    Arc::clone(&inbound_req_permits).try_acquire_owned()
                                else {
                                    let _ = swarm.behaviour_mut().sync.send_response(
                                        channel,
                                        SyncResponse::Error("inbound concurrency busy".into()),
                                    );
                                    continue;
                                };
                                let is_heavy = matches!(
                                    request,
                                    SyncRequest::PushBlock(_)
                                        | SyncRequest::SendTxData(_)
                                        | SyncRequest::GetBlocksRange { .. }
                                        | SyncRequest::GetHeaders { .. }
                                        | SyncRequest::AnnounceTxInv(_)
                                );
                                if is_heavy {
                                    let Ok(cpu_permit) =
                                        Arc::clone(&inbound_cpu_permits).try_acquire_owned()
                                    else {
                                        let _ = swarm.behaviour_mut().sync.send_response(
                                            channel,
                                            SyncResponse::Error("node validation busy".into()),
                                        );
                                        continue;
                                    };
                                    let store = Arc::clone(&store);
                                    let validator = Arc::clone(&validator);
                                    let mempool = Arc::clone(&mempool);
                                    let pipeline = Arc::clone(&pipeline);
                                    let scorer = Arc::clone(&scorer);
                                    let shared_c = Arc::clone(&swarm_shared);
                                    let cmd_tx_c = swarm_cmd_tx.clone();
                                    let gossip_queues = gossip_queues.clone();
                                    let agent_version = agent_version.clone();
                                    let sync_resp_tx = sync_resp_tx.clone();
                                    tokio::task::spawn_blocking(move || {
                                        let _req_permit = req_permit;
                                        let _cpu_permit = cpu_permit;
                                        let (response, banned) = handle_inbound_sync_request(
                                            peer,
                                            request,
                                            &store,
                                            &validator,
                                            &mempool,
                                            &pipeline,
                                            &scorer,
                                            &shared_c,
                                            &cmd_tx_c,
                                            &gossip_queues,
                                            &agent_version,
                                        );
                                        let _ = sync_resp_tx.blocking_send((
                                            channel,
                                            response,
                                            banned.then_some(peer),
                                        ));
                                    });
                                } else {
                                    let _req_permit = req_permit;
                                    let (response, banned) = handle_inbound_sync_request(
                                        peer,
                                        request,
                                        &store,
                                        &validator,
                                        &mempool,
                                        &pipeline,
                                        &scorer,
                                        &swarm_shared,
                                        &swarm_cmd_tx,
                                        &gossip_queues,
                                        &agent_version,
                                    );
                                    let _ = swarm
                                        .behaviour_mut()
                                        .sync
                                        .send_response(channel, response);
                                    if banned {
                                        purge_banned_peer_state(peer, &swarm_shared);
                                        let _ = swarm.disconnect_peer_id(peer);
                                    }
                                }
                            }
                            RrMessage::Response {
                                request_id,
                                response,
                            } => {
                                if let Some(tx) = pending_sync.remove(&request_id) {
                                    let _ = tx.send(Ok(response));
                                }
                            }
                        },
                        SwarmEvent::Behaviour(NockrBehaviourEvent::Sync(
                            RrEvent::OutboundFailure {
                                peer,
                                request_id,
                                error,
                                ..
                            },
                        )) => {
                            if let Some(action) = outbound_failure_penalty(&error) {
                                if action == ScoreAction::MalformedFrame {
                                    record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                                }
                                if scorer.record(peer, action) {
                                    purge_banned_peer_state(peer, &swarm_shared);
                                    let _ = swarm.disconnect_peer_id(peer);
                                }
                            }
                            if let Some(tx) = pending_sync.remove(&request_id) {
                                let _ = tx.send(Err(P2pError::Transport(format!("{error:?}"))));
                            }
                        }
                        SwarmEvent::Behaviour(NockrBehaviourEvent::Sync(
                            RrEvent::InboundFailure { peer, error, .. },
                        )) => {
                            if let Some(action) = inbound_failure_penalty(&error) {
                                debug!(%peer, ?action, error = %error, "inbound /nock/sync/3 request failure; penalizing peer");
                                if action == ScoreAction::MalformedFrame {
                                    record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                                }
                                if scorer.record(peer, action) {
                                    purge_banned_peer_state(peer, &swarm_shared);
                                    let _ = swarm.disconnect_peer_id(peer);
                                }
                            } else {
                                debug!(%peer, error = %error, "inbound /nock/sync/3 failure (non-penalized)");
                            }
                        }
                        SwarmEvent::Behaviour(NockrBehaviourEvent::MainnetRr(
                            RrEvent::Message { peer, message, .. },
                        )) => match message {
                            RrMessage::Request {
                                request, channel, ..
                            } => {
                                let request = match request {
                                    InboundWireRequest::Ok(req) => req,
                                    InboundWireRequest::ReadError(kind) => {
                                        drop(channel);
                                        if let Some(action) = io_error_kind_penalty(kind) {
                                            debug!(%peer, ?action, ?kind, "inbound /nockchain-2-req-res codec read failure; penalizing peer");
                                            if action == ScoreAction::MalformedFrame {
                                                record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                                            }
                                            if scorer.record(peer, action) {
                                                purge_banned_peer_state(peer, &swarm_shared);
                                                let _ = swarm.disconnect_peer_id(peer);
                                            }
                                        } else {
                                            debug!(%peer, ?kind, "inbound /nockchain-2-req-res codec backpressure (non-penalized)");
                                        }
                                        continue;
                                    }
                                };
                                let Ok(req_permit) =
                                    Arc::clone(&inbound_req_permits).try_acquire_owned()
                                else {
                                    let resp = mainnet_backpressure_response(&request);
                                    let _ = swarm
                                        .behaviour_mut()
                                        .mainnet_rr
                                        .send_response(channel, resp);
                                    continue;
                                };
                                let Ok(cpu_permit) =
                                    Arc::clone(&inbound_cpu_permits).try_acquire_owned()
                                else {
                                    let resp = mainnet_backpressure_response(&request);
                                    let _ = swarm
                                        .behaviour_mut()
                                        .mainnet_rr
                                        .send_response(channel, resp);
                                    continue;
                                };
                                let snapshot_peer_ips = conn_tracker.peer_ips(&peer);
                                let store = Arc::clone(&store);
                                let mempool = Arc::clone(&mempool);
                                let scorer = Arc::clone(&scorer);
                                let shared_c = Arc::clone(&swarm_shared);
                                let cmd_tx_c = swarm_cmd_tx.clone();
                                let gossip_queues = gossip_queues.clone();
                                let resp_tx = mainnet_resp_tx.clone();
                                tokio::task::spawn_blocking(move || {
                                    let _req_permit = req_permit;
                                    let _cpu_permit = cpu_permit;
                                    let (response, banned, ip_abuse) =
                                        handle_inbound_mainnet_request(
                                            local_peer_id,
                                            peer,
                                            request,
                                            &store,
                                            &mempool,
                                            &scorer,
                                            &shared_c,
                                            &cmd_tx_c,
                                            &gossip_queues,
                                        );
                                    let _ = resp_tx.blocking_send(MainnetInboundReply {
                                        channel,
                                        response,
                                        banned_peer: banned.then_some(peer),
                                        ip_abuse_peer: ip_abuse.then_some(peer),
                                        ip_abuse_ips: if ip_abuse {
                                            snapshot_peer_ips
                                        } else {
                                            Vec::new()
                                        },
                                    });
                                });
                            }
                            RrMessage::Response {
                                request_id,
                                response,
                            } => {
                                if let Some(tx) = pending_mainnet.remove(&request_id) {
                                    let _ = tx.send(Ok(response));
                                }
                            }
                        },
                        SwarmEvent::Behaviour(NockrBehaviourEvent::MainnetRr(
                            RrEvent::OutboundFailure {
                                peer,
                                request_id,
                                error,
                                ..
                            },
                        )) => {
                            if let Some(action) = outbound_failure_penalty(&error) {
                                if action == ScoreAction::MalformedFrame {
                                    record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                                }
                                if scorer.record(peer, action) {
                                    purge_banned_peer_state(peer, &swarm_shared);
                                    let _ = swarm.disconnect_peer_id(peer);
                                }
                            }
                            if let Some(tx) = pending_mainnet.remove(&request_id) {
                                let _ = tx.send(Err(P2pError::Transport(format!("{error:?}"))));
                            }
                        }
                        SwarmEvent::Behaviour(NockrBehaviourEvent::MainnetRr(
                            RrEvent::InboundFailure { peer, error, .. },
                        )) => {
                            if let Some(action) = inbound_failure_penalty(&error) {
                                debug!(%peer, ?action, error = %error, "inbound /nockchain-2-req-res request failure; penalizing peer");
                                if action == ScoreAction::MalformedFrame {
                                    record_peer_ip_abuse(peer, &conn_tracker, &scorer);
                                }
                                if scorer.record(peer, action) {
                                    purge_banned_peer_state(peer, &swarm_shared);
                                    let _ = swarm.disconnect_peer_id(peer);
                                }
                            } else {
                                debug!(%peer, error = %error, "inbound /nockchain-2-req-res failure (non-penalized)");
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    });

    if !config.listen_addrs.is_empty() {
        let _ = tokio::time::timeout(Duration::from_secs(3), listen_ready_rx).await;
    }

    Ok(handle)
}

struct ActiveConnectionInfo {
    peer_id: PeerId,
    ip: Option<IpAddr>,
    is_inbound: bool,
}

#[derive(Debug, Eq, PartialEq)]
enum ConnRejectReason {
    PeerBanned,
    IpBanned { ip: IpAddr },
    PerPeerCap { current: usize },
    InboundCap { current: usize },
    PerIpCap { ip: IpAddr },
}

/// Bounded recently-disconnected `(PeerId, IpAddr)` cache so fire-and-close peers or
/// disconnect-before-failure races still map to their verified transport IP for abuse accounting.
const RECENT_PEER_IP_CACHE_CAP: usize = 512;

#[derive(Default)]
struct ConnectionTracker {
    active_connections: HashMap<ConnectionId, ActiveConnectionInfo>,
    peer_conn_counts: HashMap<PeerId, usize>,
    recent_peer_ips: VecDeque<(PeerId, IpAddr)>,
    total_inbound_conns: usize,
}

impl ConnectionTracker {
    fn try_admit(
        &mut self,
        connection_id: ConnectionId,
        peer_id: PeerId,
        ip: Option<IpAddr>,
        is_inbound: bool,
        scorer: &PeerScorer,
    ) -> Result<(), ConnRejectReason> {
        if scorer.is_banned(&peer_id) {
            return Err(ConnRejectReason::PeerBanned);
        }
        if let Some(remote_ip) = ip {
            if scorer.is_ip_banned(&remote_ip) {
                return Err(ConnRejectReason::IpBanned { ip: remote_ip });
            }
        }
        let current_peer_conns = self.peer_conn_counts.get(&peer_id).copied().unwrap_or(0);
        if current_peer_conns >= MAX_CONNECTIONS_PER_PEER {
            return Err(ConnRejectReason::PerPeerCap {
                current: current_peer_conns,
            });
        }
        if is_inbound && self.total_inbound_conns >= MAX_ESTABLISHED_INBOUND {
            return Err(ConnRejectReason::InboundCap {
                current: self.total_inbound_conns,
            });
        }
        if let Some(remote_ip) = ip {
            if !scorer.try_add_ip_connection(remote_ip) {
                return Err(ConnRejectReason::PerIpCap { ip: remote_ip });
            }
        }
        self.active_connections.insert(
            connection_id,
            ActiveConnectionInfo {
                peer_id,
                ip,
                is_inbound,
            },
        );
        *self.peer_conn_counts.entry(peer_id).or_insert(0) += 1;
        if is_inbound {
            self.total_inbound_conns = self.total_inbound_conns.saturating_add(1);
        }
        Ok(())
    }

    fn peer_ips(&self, peer_id: &PeerId) -> Vec<IpAddr> {
        let mut out = Vec::new();
        for info in self.active_connections.values() {
            if info.peer_id == *peer_id {
                if let Some(ip) = info.ip {
                    let canon = crate::scoring::canonical_ip(ip);
                    if !out.contains(&canon) {
                        out.push(canon);
                    }
                }
            }
        }
        if out.is_empty() {
            for &(pid, ip) in self.recent_peer_ips.iter().rev() {
                if pid == *peer_id && !out.contains(&ip) {
                    out.push(ip);
                }
            }
        }
        out
    }

    fn peer_has_outbound(&self, peer_id: &PeerId) -> bool {
        self.active_connections
            .values()
            .any(|info| info.peer_id == *peer_id && !info.is_inbound)
    }

    fn release(
        &mut self,
        connection_id: ConnectionId,
        peer_id: PeerId,
        scorer: &PeerScorer,
    ) -> usize {
        if let Some(info) = self.active_connections.remove(&connection_id) {
            if let Some(ip) = info.ip {
                let canon = crate::scoring::canonical_ip(ip);
                if self.recent_peer_ips.len() >= RECENT_PEER_IP_CACHE_CAP {
                    self.recent_peer_ips.pop_front();
                }
                self.recent_peer_ips.push_back((info.peer_id, canon));
                scorer.remove_ip_connection(ip);
            }
            if info.is_inbound {
                self.total_inbound_conns = self.total_inbound_conns.saturating_sub(1);
            }
            if let Some(cnt) = self.peer_conn_counts.get_mut(&info.peer_id) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.peer_conn_counts.remove(&info.peer_id);
                }
            }
        }
        self.peer_conn_counts.get(&peer_id).copied().unwrap_or(0)
    }
}

fn record_peer_ip_abuse(peer: PeerId, conn_tracker: &ConnectionTracker, scorer: &PeerScorer) {
    for ip in conn_tracker.peer_ips(&peer) {
        if scorer.record_ip_abuse(ip) {
            warn!(%peer, %ip, "temporarily excluding IP after repeated transport/codec abuse");
        }
    }
}

fn purge_banned_peer_state(peer: PeerId, shared: &SharedState) {
    shared.preferred_peers.write().retain(|&p| p != peer);
    shared.cooldown_peers.write().remove(&peer);
    shared.connected_peers.write().remove(&peer);
    shared.mainnet_peers.write().remove(&peer);
    shared.sync_peers.write().remove(&peer);
    shared.peer_book.write().remove(&peer);
}

fn record_and_disconnect_if_banned(
    peer: PeerId,
    action: ScoreAction,
    scorer: &PeerScorer,
    shared: &SharedState,
    cmd_tx: &mpsc::Sender<Command>,
) -> bool {
    let banned = scorer.record(peer, action);
    if banned {
        purge_banned_peer_state(peer, shared);
        let _ = cmd_tx.try_send(Command::DisconnectPeer { peer });
    }
    banned
}

fn mainnet_backpressure_response(request: &NockchainRequest) -> NockchainResponse {
    match request {
        NockchainRequest::AuthenticatedGossip { .. } => NockchainResponse::Ack { acked: false },
        NockchainRequest::BatchRequest { items, .. } => NockchainResponse::BatchResult {
            results: items
                .iter()
                .take(64)
                .map(|it| BatchResultItem {
                    item_id: it.item_id,
                    status: BatchResultStatus::Error,
                    error: Some(BatchErrorClass::Backpressure),
                    envelope: None,
                })
                .collect(),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_inbound_mainnet_request(
    local_peer_id: PeerId,
    peer: PeerId,
    request: NockchainRequest,
    store: &NockrStore,
    mempool: &Mempool,
    scorer: &PeerScorer,
    shared: &SharedState,
    cmd_tx: &mpsc::Sender<Command>,
    gossip_queues: &GossipQueues,
) -> (NockchainResponse, bool, bool) {
    let invalid_pow_resp = |req: NockchainRequest| match req {
        NockchainRequest::AuthenticatedGossip { .. } => NockchainResponse::Ack { acked: false },
        NockchainRequest::BatchRequest { items, .. } => NockchainResponse::BatchResult {
            results: items
                .into_iter()
                .take(64)
                .map(|it| BatchResultItem {
                    item_id: it.item_id,
                    status: BatchResultStatus::Error,
                    error: Some(BatchErrorClass::InvalidPow),
                    envelope: None,
                })
                .collect(),
        },
    };

    if scorer.is_banned(&peer) {
        purge_banned_peer_state(peer, shared);
        let _ = cmd_tx.try_send(Command::DisconnectPeer { peer });
        let resp = match request {
            NockchainRequest::AuthenticatedGossip { .. } => {
                NockchainResponse::Ack { acked: false }
            }
            NockchainRequest::BatchRequest { items, .. } => NockchainResponse::BatchResult {
                results: items
                    .into_iter()
                    .take(64)
                    .map(|it| BatchResultItem {
                        item_id: it.item_id,
                        status: BatchResultStatus::Error,
                        error: Some(BatchErrorClass::Backpressure),
                        envelope: None,
                    })
                    .collect(),
            },
        };
        return (resp, true, false);
    }

    // Check replay cache BEFORE running EquiX verification so replayed frames (including
    // alternate EquiX solutions for the same `(nonce, payload)`) cannot burn verification CPU.
    let replay_key = equix_request_replay_key(&peer, &request);
    if shared.equix_replay.lock().contains_now(&replay_key) {
        let banned = record_and_disconnect_if_banned(
            peer,
            ScoreAction::MalformedFrame,
            scorer,
            shared,
            cmd_tx,
        );
        return (invalid_pow_resp(request), banned, true);
    }

    if verify_inbound_pow(&request, &local_peer_id, &peer).is_err() {
        let banned = record_and_disconnect_if_banned(
            peer,
            ScoreAction::InvalidPow,
            scorer,
            shared,
            cmd_tx,
        );
        return (invalid_pow_resp(request), banned, true);
    }

    // Record only AFTER EquiX PoW verifies, catching any concurrent duplicate in flight.
    if !shared.equix_replay.lock().insert_now(peer, replay_key) {
        let banned = record_and_disconnect_if_banned(
            peer,
            ScoreAction::MalformedFrame,
            scorer,
            shared,
            cmd_tx,
        );
        return (invalid_pow_resp(request), banned, true);
    }

    match request {
        NockchainRequest::AuthenticatedGossip { message, .. } => {
            if !scorer.charge_bytes(peer, message.len() as u64) {
                return (NockchainResponse::Ack { acked: false }, false, false);
            }
            match decode_gossip_message(&message) {
                Ok(DecodedGossip::Block(blk)) => {
                    let _ = gossip_queues.block_tx.try_send(InboundBlockGossip {
                        peer,
                        block: blk,
                        inline_txs: None,
                    });
                    (NockchainResponse::Ack { acked: true }, false, false)
                }
                Ok(DecodedGossip::Tx(raw_tx_jam)) => {
                    let _ = gossip_queues.tx_tx.try_send(InboundTxGossip {
                        peer,
                        raw_tx_jam,
                    });
                    (NockchainResponse::Ack { acked: true }, false, false)
                }
                Ok(DecodedGossip::Other) => (NockchainResponse::Ack { acked: true }, false, false),
                Err(e) => {
                    debug!(%peer, error = %e, "malformed inbound gossip payload");
                    let banned = record_and_disconnect_if_banned(
                        peer,
                        ScoreAction::MalformedFrame,
                        scorer,
                        shared,
                        cmd_tx,
                    );
                    (NockchainResponse::Ack { acked: false }, banned, true)
                }
            }
        }
        NockchainRequest::BatchRequest { items, .. } => {
            let req_bytes: u64 = items
                .iter()
                .take(64)
                .map(|it| (it.message.len() as u64).saturating_add(32))
                .sum::<u64>()
                .max(64);
            if !scorer.charge_bytes(peer, req_bytes) {
                return (
                    NockchainResponse::BatchResult {
                        results: items
                            .into_iter()
                            .take(64)
                            .map(|it| BatchResultItem {
                                item_id: it.item_id,
                                status: BatchResultStatus::Error,
                                error: Some(BatchErrorClass::Backpressure),
                                envelope: None,
                            })
                            .collect(),
                    },
                    false,
                    false,
                );
            }

            let mut remaining_budget = MAINNET_RESPONSE_BUDGET_BYTES;
            let mut batch_blocks_served: usize = 0;
            let mut results = Vec::with_capacity(items.len().min(64));
            let mut throttled = false;
            let mut banned = false;
            let mut ip_abuse = false;

            for item in items.into_iter().take(64) {
                if throttled || banned {
                    results.push(BatchResultItem {
                        item_id: item.item_id,
                        status: BatchResultStatus::Error,
                        error: Some(BatchErrorClass::Backpressure),
                        envelope: None,
                    });
                    continue;
                }
                let decoded = match decode_mainnet_request_message(&item.message) {
                    Ok(req) => req,
                    Err(e) => {
                        debug!(%peer, item_id = item.item_id, error = %e, "malformed mainnet batch request item");
                        ip_abuse = true;
                        if record_and_disconnect_if_banned(
                            peer,
                            ScoreAction::MalformedFrame,
                            scorer,
                            shared,
                            cmd_tx,
                        ) {
                            banned = true;
                        }
                        results.push(BatchResultItem {
                            item_id: item.item_id,
                            status: BatchResultStatus::Error,
                            error: Some(BatchErrorClass::Decode),
                            envelope: None,
                        });
                        continue;
                    }
                };
                let budget_before = remaining_budget;
                // On checkpointed mainnet (`enforce_checkpoints == true`), genesis (`height == 0`)
                // canonically has `pow = ~` (`tx-engine-0.hoon:533`), so only heights `>= 1` must
                // carry PoW when serving; on non-checkpointed strict chains, height `0` also requires PoW.
                let min_pow_height = shared
                    .verify_pow
                    .then_some(if shared.enforce_checkpoints { 1 } else { 0 });
                let res_item = serve_mainnet_batch_item(
                    item.item_id,
                    decoded,
                    store,
                    mempool,
                    min_pow_height,
                    &mut remaining_budget,
                    &mut batch_blocks_served,
                );
                let resp_bytes = budget_before.saturating_sub(remaining_budget).max(64) as u64;
                if !scorer.charge_bytes(peer, resp_bytes) {
                    throttled = true;
                    results.push(BatchResultItem {
                        item_id: item.item_id,
                        status: BatchResultStatus::Error,
                        error: Some(BatchErrorClass::Backpressure),
                        envelope: None,
                    });
                } else {
                    results.push(res_item);
                }
            }
            (NockchainResponse::BatchResult { results }, banned, ip_abuse)
        }
    }
}

fn serve_mainnet_batch_item(
    item_id: u32,
    req: DecodedMainnetRequest,
    store: &NockrStore,
    mempool: &Mempool,
    min_pow_height: Option<u64>,
    remaining_budget: &mut usize,
    batch_blocks_served: &mut usize,
) -> BatchResultItem {
    let not_found = || BatchResultItem {
        item_id,
        status: BatchResultStatus::NotFound,
        error: None,
        envelope: None,
    };
    let err_item = |class: BatchErrorClass| BatchResultItem {
        item_id,
        status: BatchResultStatus::Error,
        error: Some(class),
        envelope: None,
    };
    let ok_item = |env: ResponseEnvelope| BatchResultItem {
        item_id,
        status: BatchResultStatus::Result,
        error: None,
        envelope: Some(env),
    };
    let max_batch_blocks = usize::from(MAINNET_MAX_RANGE_LEN);

    match req {
        DecodedMainnetRequest::BlockByHeight(height) => {
            if *batch_blocks_served >= max_batch_blocks {
                return not_found();
            }
            let Ok(Some((hdr, Some(hdr_jam), pow_jam, _))) =
                store.read_canonical_block_parts(height, true, true, false)
            else {
                return not_found();
            };
            // Never serve PoW-stripped (`pow = ~`) blocks at heights that require PoW:
            // `nockchain` treats missing PoW as `%liar-block-id` (`%proof-version-invalid`)
            // and bans the peer. Mainnet genesis (`height == 0`) canonically has `pow = ~`
            // (`min_pow_height == Some(1)`) and MUST still be served.
            if min_pow_height.is_some_and(|min_h| height >= min_h) && pow_jam.is_none() {
                return not_found();
            }
            let Ok(msg) = encode_heard_block_with_pow_message(&hdr_jam, pow_jam.as_deref()) else {
                return err_item(BatchErrorClass::Internal);
            };
            let cost = msg.len().saturating_add(256);
            if cost > *remaining_budget {
                return err_item(BatchErrorClass::TooLarge);
            }
            *remaining_budget = remaining_budget.saturating_sub(cost);
            *batch_blocks_served = batch_blocks_served.saturating_add(1);
            ok_item(ResponseEnvelope::heard_block(hdr.digest.to_base58(), msg))
        }
        DecodedMainnetRequest::BlockWithTxsByHeight(height) => {
            if *batch_blocks_served >= max_batch_blocks {
                return not_found();
            }
            match build_bundled_block(
                height,
                true,
                min_pow_height,
                store,
                mempool,
                remaining_budget,
            ) {
                Ok(Some(bundle)) => {
                    *batch_blocks_served = batch_blocks_served.saturating_add(1);
                    ok_item(ResponseEnvelope::heard_block_with_txs(
                        bundle.block_id,
                        bundle.block_message,
                        bundle.tx_envelopes,
                        bundle.unincluded_tx_ids,
                    ))
                }
                Ok(None) => not_found(),
                Err(class) => err_item(class),
            }
        }
        DecodedMainnetRequest::BlockRange { start_height, len } => serve_block_range_item(
            item_id,
            start_height,
            len,
            false,
            min_pow_height,
            store,
            mempool,
            remaining_budget,
            batch_blocks_served,
        ),
        DecodedMainnetRequest::BlockRangeWithTxs { start_height, len } => serve_block_range_item(
            item_id,
            start_height,
            len,
            true,
            min_pow_height,
            store,
            mempool,
            remaining_budget,
            batch_blocks_served,
        ),
        DecodedMainnetRequest::RawTxById(tx_id) => {
            let raw_tx_jam = if let Some(entry) = mempool.get(&tx_id) {
                Some(entry.raw_jam_bytes)
            } else {
                store
                    .get_tx_by_id(&tx_id)
                    .ok()
                    .flatten()
                    .map(|(_, bytes)| bytes)
            };
            let Some(raw_bytes) = raw_tx_jam else {
                return not_found();
            };
            let Ok(msg) = encode_heard_tx_message(&raw_bytes) else {
                return err_item(BatchErrorClass::Internal);
            };
            let cost = msg.len().saturating_add(128);
            if cost > *remaining_budget {
                return err_item(BatchErrorClass::TooLarge);
            }
            *remaining_budget = remaining_budget.saturating_sub(cost);
            ok_item(ResponseEnvelope::heard_tx(tx_id.to_base58(), msg))
        }
        DecodedMainnetRequest::EldersById { block_id, .. } => {
            // Read tip, optional hash->height lookup, and all up to 24 elder headers inside ONE
            // consistent MDBX read snapshot!
            let Ok(snap) = store.read_snapshot() else {
                return err_item(BatchErrorClass::Internal);
            };
            let Ok(Some((tip_h, _))) = snap.tip() else {
                return not_found();
            };
            let start_h = if block_id == Digest::ZERO {
                tip_h
            } else {
                let Ok(Some(h)) = snap.get_height_by_hash(&block_id) else {
                    return not_found();
                };
                h.min(tip_h)
            };

            let mut ids = Vec::with_capacity(HEARD_ELDERS_MAX_IDS);
            let mut cur_h = start_h;
            let mut oldest_h = start_h;
            loop {
                let Ok(Some(hdr)) = snap.get_header_by_height(cur_h) else {
                    break;
                };
                ids.push(hdr.digest);
                oldest_h = cur_h;
                if ids.len() >= HEARD_ELDERS_MAX_IDS || cur_h == 0 {
                    break;
                }
                cur_h -= 1;
            }
            drop(snap);
            // Enforce `nockchain` `inner.hoon:1355-1367` elders invariant: `oldest == 0` OR `len == 24`.
            // Serving fewer than 24 ancestors above a non-zero anchor triggers `%liar-peer` ban.
            if ids.is_empty() || (oldest_h > 0 && ids.len() < HEARD_ELDERS_MAX_IDS) {
                return not_found();
            }
            let Ok(msg) = encode_heard_elders_message(oldest_h, &ids) else {
                return err_item(BatchErrorClass::Internal);
            };
            let cost = msg.len().saturating_add(128);
            if cost > *remaining_budget {
                return err_item(BatchErrorClass::TooLarge);
            }
            *remaining_budget = remaining_budget.saturating_sub(cost);
            ok_item(ResponseEnvelope::heard_elders(msg))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_block_range_item(
    item_id: u32,
    start_height: u64,
    len: u8,
    include_txs: bool,
    min_pow_height: Option<u64>,
    store: &NockrStore,
    mempool: &Mempool,
    remaining_budget: &mut usize,
    batch_blocks_served: &mut usize,
) -> BatchResultItem {
    let remaining_blocks = usize::from(MAINNET_MAX_RANGE_LEN).saturating_sub(*batch_blocks_served);
    if remaining_blocks == 0 {
        return BatchResultItem {
            item_id,
            status: BatchResultStatus::NotFound,
            error: None,
            envelope: None,
        };
    }
    let clamped = usize::from(len.clamp(1, MAINNET_MAX_RANGE_LEN)).min(remaining_blocks);
    let mut bundles = Vec::with_capacity(clamped);
    for offset in 0..clamped {
        let h = start_height.saturating_add(offset as u64);
        match build_bundled_block(
            h,
            include_txs,
            min_pow_height,
            store,
            mempool,
            remaining_budget,
        ) {
            Ok(Some(bundle)) => {
                *batch_blocks_served = batch_blocks_served.saturating_add(1);
                bundles.push(bundle);
            }
            Ok(None) => break,
            Err(BatchErrorClass::TooLarge) if !bundles.is_empty() => break,
            Err(class) => {
                return BatchResultItem {
                    item_id,
                    status: BatchResultStatus::Error,
                    error: Some(class),
                    envelope: None,
                };
            }
        }
    }
    if bundles.is_empty() {
        return BatchResultItem {
            item_id,
            status: BatchResultStatus::NotFound,
            error: None,
            envelope: None,
        };
    }
    BatchResultItem {
        item_id,
        status: BatchResultStatus::Result,
        error: None,
        envelope: Some(ResponseEnvelope::heard_block_range_with_txs(bundles)),
    }
}

fn build_bundled_block(
    height: u64,
    include_txs: bool,
    min_pow_height: Option<u64>,
    store: &NockrStore,
    mempool: &Mempool,
    remaining_budget: &mut usize,
) -> Result<Option<BundledBlockWithTxs>, BatchErrorClass> {
    let Ok(Some((hdr, Some(hdr_jam), pow_jam, raw_txs_opt))) =
        store.read_canonical_block_parts(height, true, true, include_txs)
    else {
        return Ok(None);
    };
    if min_pow_height.is_some_and(|min_h| height >= min_h) && pow_jam.is_none() {
        return Ok(None);
    }
    let block_msg = encode_heard_block_with_pow_message(&hdr_jam, pow_jam.as_deref())
        .map_err(|_| BatchErrorClass::Internal)?;

    let block_cost = block_msg.len().saturating_add(256);
    if block_cost > *remaining_budget {
        return Err(BatchErrorClass::TooLarge);
    }
    *remaining_budget = remaining_budget.saturating_sub(block_cost);

    let mut tx_envelopes = Vec::new();
    let mut unincluded_tx_ids = Vec::new();
    if include_txs && !hdr.tx_ids.is_empty() {
        let raw_txs_pairs = raw_txs_opt.unwrap_or_default();
        let mut stored_txs: HashMap<Digest, Vec<u8>> = HashMap::with_capacity(raw_txs_pairs.len());
        for (tx_id, raw_bytes) in raw_txs_pairs {
            stored_txs.insert(tx_id, raw_bytes);
        }
        let mut seen = HashSet::with_capacity(hdr.tx_ids.len());
        for &tx_id in &hdr.tx_ids {
            if !seen.insert(tx_id) {
                continue;
            }
            let raw_opt = stored_txs
                .get(&tx_id)
                .cloned()
                .or_else(|| mempool.get(&tx_id).map(|e| e.raw_jam_bytes));
            let tx_id_b58 = tx_id.to_base58();
            match raw_opt {
                Some(raw_bytes) => {
                    if let Ok(tx_msg) = encode_heard_tx_message(&raw_bytes) {
                        let tx_cost = tx_msg.len().saturating_add(128);
                        if tx_cost <= *remaining_budget {
                            *remaining_budget = remaining_budget.saturating_sub(tx_cost);
                            tx_envelopes.push(BundledTxEnvelope {
                                tx_id: tx_id_b58,
                                message: tx_msg,
                            });
                        } else {
                            unincluded_tx_ids.push(tx_id_b58);
                        }
                    } else {
                        unincluded_tx_ids.push(tx_id_b58);
                    }
                }
                None => unincluded_tx_ids.push(tx_id_b58),
            }
        }
    }

    Ok(Some(BundledBlockWithTxs {
        block_id: hdr.digest.to_base58(),
        block_message: block_msg,
        tx_envelopes,
        unincluded_tx_ids,
    }))
}

#[allow(clippy::too_many_arguments)]
fn handle_inbound_sync_request(
    peer: PeerId,
    request: SyncRequest,
    store: &NockrStore,
    validator: &BlockValidator,
    mempool: &Mempool,
    pipeline: &StagedSyncPipeline,
    scorer: &PeerScorer,
    shared: &SharedState,
    cmd_tx: &mpsc::Sender<Command>,
    gossip_queues: &GossipQueues,
    agent_version: &str,
) -> (SyncResponse, bool) {
    if scorer.is_banned(&peer) {
        purge_banned_peer_state(peer, shared);
        let _ = cmd_tx.try_send(Command::DisconnectPeer { peer });
        return (SyncResponse::Error("peer banned".into()), true);
    }

    match request {
        SyncRequest::GetStatus => {
            let tip = store.tip().ok().flatten();
            let acc_work = tip
                .and_then(|(h, _)| store.get_header_by_height(h).ok().flatten())
                .map(|hdr| hdr.accumulated_work.0.to_bytes_le())
                .unwrap_or_default();
            (
                SyncResponse::Status {
                    tip_height: tip.map(|(h, _)| h),
                    tip_hash: tip.map(|(_, hash)| hash),
                    accumulated_work_le: acc_work,
                    agent_version: agent_version.to_string(),
                },
                false,
            )
        }
        SyncRequest::GetHeaders {
            start_height,
            max_headers,
        } => {
            let limit = (max_headers as usize).min(MAX_HEADERS_PER_REQUEST);
            match store.get_headers_range(start_height, limit) {
                Ok(headers) => {
                    let est_bytes: u64 = headers
                        .iter()
                        .map(|h| 256u64.saturating_add((h.tx_ids.len() as u64).saturating_mul(40)))
                        .sum::<u64>()
                        .max(64);
                    if !scorer.charge_bytes(peer, est_bytes) {
                        return (SyncResponse::Error("rate limited".into()), false);
                    }
                    (SyncResponse::Headers(headers), false)
                }
                Err(e) => (SyncResponse::Error(e.to_string()), false),
            }
        }
        SyncRequest::GetBlocksRange {
            start_height,
            count,
        } => {
            if !scorer.charge_bytes(peer, 128) {
                return (SyncResponse::Error("rate limited".into()), false);
            }
            let limit = (count as usize).min(MAX_BLOCKS_PER_RANGE_REQUEST);
            // Cap raw response payload strictly under `MAX_SYNC_RESPONSE_BYTES` (16 MiB) with
            // 1 MiB headroom so incompressible AI-PoW STARK blocks (0.89x..0.97x Zstd ratio)
            // never exceed the receiver's compressed frame limit.
            let max_resp_bytes = MAX_SYNC_RESPONSE_BYTES
                .min(MAX_DECOMPRESSED_FRAME_BYTES)
                .saturating_sub(1024 * 1024);
            let mut accum_bytes: usize = 0;
            let mut out = Vec::with_capacity(limit);
            for offset in 0..limit {
                let h = start_height.saturating_add(offset as u64);
                let Ok(Some((hdr, raw_header_jam, raw_pow_jam, raw_txs_jam))) =
                    store.read_canonical_block_blobs(h)
                else {
                    break;
                };
                // Never serve PoW-stripped pruned blocks on `/nock/sync/3` at heights that
                // require PoW (mainnet genesis `h == 0` canonically has `pow = ~` and is served).
                let min_pow_h = shared
                    .verify_pow
                    .then_some(if shared.enforce_checkpoints { 1 } else { 0 });
                if min_pow_h.is_some_and(|min_h| h >= min_h) && raw_pow_jam.is_none() {
                    break;
                }
                let block_bytes_usize = raw_header_jam
                    .len()
                    .saturating_add(raw_pow_jam.as_ref().map_or(0, Vec::len))
                    .saturating_add(raw_txs_jam.iter().map(Vec::len).sum::<usize>())
                    .max(128);
                if !out.is_empty() && accum_bytes.saturating_add(block_bytes_usize) > max_resp_bytes
                {
                    break;
                }
                let block_bytes = block_bytes_usize as u64;
                if !scorer.charge_bytes(peer, block_bytes) {
                    if out.is_empty() {
                        return (SyncResponse::Error("rate limited".into()), false);
                    }
                    break;
                }
                accum_bytes = accum_bytes.saturating_add(block_bytes_usize);
                out.push(WireBlock {
                    height: hdr.height,
                    digest: hdr.digest,
                    raw_header_jam,
                    raw_pow_jam,
                    raw_txs_jam,
                });
            }
            (SyncResponse::BlocksRange(out), false)
        }
        SyncRequest::AnnounceTxInv(tx_ids) => {
            let count = tx_ids.len().min(MAX_TX_INV_ITEMS);
            let est_bytes = (count as u64).saturating_mul(40).max(64);
            if !scorer.charge_bytes(peer, est_bytes) {
                return (SyncResponse::Error("rate limited".into()), false);
            }
            let snap = store.read_snapshot().ok();
            let capped = tx_ids.into_iter().take(MAX_TX_INV_ITEMS);
            let mut want = Vec::new();
            for id in capped {
                if !mempool.contains(&id)
                    && snap
                        .as_ref()
                        .and_then(|s| s.get_tx_location(&id).ok().flatten())
                        .is_none()
                {
                    want.push(id);
                }
            }
            (SyncResponse::WantTxData(want), false)
        }
        SyncRequest::SendTxData(raw_txs) => {
            let mut accepted = 0u32;
            let mut rejected = 0u32;
            let mut banned = false;
            for tx_bytes in raw_txs.into_iter().take(32) {
                if banned {
                    rejected += 1;
                    continue;
                }
                if !scorer.charge_bytes(peer, tx_bytes.len() as u64) {
                    rejected += 1;
                    continue;
                }
                match mempool.admit_raw_tx_at_tip(tx_bytes, store, 198_700) {
                    Ok(_) => {
                        scorer.record(peer, ScoreAction::ValidTx);
                        accepted += 1;
                    }
                    Err(ref e) if is_non_punitive_mempool_err(e) => {}
                    Err(_) => {
                        if record_and_disconnect_if_banned(
                            peer,
                            ScoreAction::InvalidTx,
                            scorer,
                            shared,
                            cmd_tx,
                        ) {
                            banned = true;
                        }
                        rejected += 1;
                    }
                }
            }
            (SyncResponse::Ack { accepted, rejected }, banned)
        }
        SyncRequest::PushBlock(block) => {
            let est_bytes = block.raw_header_jam.len()
                + block.raw_pow_jam.as_ref().map_or(0, Vec::len)
                + block.raw_txs_jam.iter().map(Vec::len).sum::<usize>();
            if !scorer.charge_bytes(peer, est_bytes as u64) {
                return (SyncResponse::Error("rate limited".into()), false);
            }
            // Decode header metadata directly from `raw_header_jam` WITHOUT re-embedding and
            // re-cueing the 200 KB..1 MB PoW proof on the common tip-extension path.
            let page_hdr = match Page::decode_wire_jam(&block.raw_header_jam) {
                Ok(p) => p,
                Err(e) => {
                    let banned = record_and_disconnect_if_banned(
                        peer,
                        ScoreAction::MalformedFrame,
                        scorer,
                        shared,
                        cmd_tx,
                    );
                    return (SyncResponse::Error(e.to_string()), banned);
                }
            };
            if block.raw_pow_jam.is_some() && page_hdr.pow.is_some() {
                let banned = record_and_disconnect_if_banned(
                    peer,
                    ScoreAction::MalformedFrame,
                    scorer,
                    shared,
                    cmd_tx,
                );
                return (
                    SyncResponse::Error(
                        "WireBlock raw_header_jam must not include inline pow when raw_pow_jam is supplied"
                            .into(),
                    ),
                    banned,
                );
            }
            if page_hdr.height != block.height || page_hdr.digest != block.digest {
                let banned = record_and_disconnect_if_banned(
                    peer,
                    ScoreAction::MalformedFrame,
                    scorer,
                    shared,
                    cmd_tx,
                );
                return (
                    SyncResponse::Error(format!(
                        "WireBlock metadata mismatch: claimed ({}, {}), decoded ({}, {})",
                        block.height, block.digest, page_hdr.height, page_hdr.digest
                    )),
                    banned,
                );
            }

            // Fast duplicate precheck using decoded/verified header metadata before routing or
            // expensive stateless crypto (without holding `reorg_lock`).
            if let Ok(Some(existing)) = store.get_header_by_height(page_hdr.height) {
                if existing.digest == page_hdr.digest {
                    return (
                        SyncResponse::Ack {
                            accepted: 0,
                            rejected: 0,
                        },
                        false,
                    );
                }
            }

            // Require full committed tx bodies on PushBlock before running stateless crypto.
            if block.raw_txs_jam.len() != page_hdr.tx_ids.len() {
                let banned = record_and_disconnect_if_banned(
                    peer,
                    ScoreAction::MalformedFrame,
                    scorer,
                    shared,
                    cmd_tx,
                );
                return (
                    SyncResponse::Error(format!(
                        "PushBlock body has {} txs, header commits to {}",
                        block.raw_txs_jam.len(),
                        page_hdr.tx_ids.len()
                    )),
                    banned,
                );
            }

            // Enforce strict tip extension or heavier-work fork routing BEFORE running stateless
            // crypto or touching storage (prevents zero-PoW historical tip rollback and
            // arbitrary non-genesis anchoring via PushBlock).
            let tip_hdr = store
                .tip()
                .ok()
                .flatten()
                .and_then(|(h, _)| store.get_header_by_height(h).ok().flatten());
            match tip_hdr {
                Some(tip) => {
                    let extends_tip = page_hdr.parent == tip.digest
                        && page_hdr.height == tip.height.saturating_add(1);
                    if !extends_tip {
                        if page_hdr.accumulated_work.0 > tip.accumulated_work.0 {
                            // Only assemble combined `DecodedHeardBlock` on the rare fork handoff.
                            let decoded = match encode_heard_block_with_pow_message(
                                &block.raw_header_jam,
                                block.raw_pow_jam.as_deref(),
                            )
                            .and_then(|full_msg| decode_heard_block_message(&full_msg))
                            {
                                Ok(d) => d,
                                Err(e) => {
                                    let banned = record_and_disconnect_if_banned(
                                        peer,
                                        ScoreAction::MalformedFrame,
                                        scorer,
                                        shared,
                                        cmd_tx,
                                    );
                                    return (SyncResponse::Error(e.to_string()), banned);
                                }
                            };
                            let _ = gossip_queues.block_tx.try_send(InboundBlockGossip {
                                peer,
                                block: decoded,
                                inline_txs: Some(block.raw_txs_jam),
                            });
                            return (
                                SyncResponse::Ack {
                                    accepted: 0,
                                    rejected: 0,
                                },
                                false,
                            );
                        }
                        return (
                            SyncResponse::Error(format!(
                                "PushBlock ({}, parent {}) does not extend tip ({}, {}) and lacks heavier work",
                                page_hdr.height, page_hdr.parent, tip.height, tip.digest
                            )),
                            false,
                        );
                    }
                }
                None => {
                    if page_hdr.height != 0 {
                        return (
                            SyncResponse::Error(format!(
                                "PushBlock cannot anchor empty store at non-genesis height {}",
                                page_hdr.height
                            )),
                            false,
                        );
                    }
                }
            }

            // Run expensive stateless PoW STARK / Plonky3 & Cheetah Schnorr verification
            // BEFORE acquiring `reorg_lock`!
            let WireBlock {
                height: claimed_h,
                digest: claimed_d,
                raw_header_jam,
                raw_pow_jam,
                raw_txs_jam,
            } = *block;
            let prevalidated = match validator.prevalidate_block_stateless(
                raw_header_jam,
                raw_pow_jam,
                raw_txs_jam,
            ) {
                Ok(pre) => pre,
                Err(e) => {
                    let banned = consensus_error_penalty(&e).is_some_and(|action| {
                        record_and_disconnect_if_banned(peer, action, scorer, shared, cmd_tx)
                    });
                    return (SyncResponse::Error(e.to_string()), banned);
                }
            };
            if prevalidated.page.height != claimed_h || prevalidated.page.digest != claimed_d {
                let banned = record_and_disconnect_if_banned(
                    peer,
                    ScoreAction::MalformedFrame,
                    scorer,
                    shared,
                    cmd_tx,
                );
                return (
                    SyncResponse::Error(format!(
                        "WireBlock metadata mismatch: claimed ({claimed_h}, {claimed_d}), decoded ({}, {})",
                        prevalidated.page.height, prevalidated.page.digest
                    )),
                    banned,
                );
            }

            // Acquire `reorg_lock` ONLY for fast stateful finalization + MDBX/StaticFiles commit!
            let _guard = shared.reorg_lock.blocking_lock();
            if let Ok(Some(existing)) = store.get_header_by_height(claimed_h) {
                if existing.digest == claimed_d {
                    return (
                        SyncResponse::Ack {
                            accepted: 0,
                            rejected: 0,
                        },
                        false,
                    );
                }
            }
            // Re-verify parent linkage under `reorg_lock` so concurrent tip moves can never
            // cause an out-of-order commit or rollback.
            let current_tip = store.tip().ok().flatten();
            let linkage_ok = match current_tip {
                Some((tip_h, tip_hash)) => {
                    claimed_h == tip_h.saturating_add(1) && prevalidated.page.parent == tip_hash
                }
                None => claimed_h == 0,
            };
            if !linkage_ok {
                return (
                    SyncResponse::Error(format!(
                        "stale PushBlock at height {claimed_h} no longer extends canonical tip"
                    )),
                    false,
                );
            }
            let mut validated = match validator.finalize_prevalidated_block(
                store,
                prevalidated,
                shared.allow_bootstrap_anchor && current_tip.is_some(),
            ) {
                Ok(v) => v,
                Err(e) => {
                    let banned = consensus_error_penalty(&e).is_some_and(|action| {
                        record_and_disconnect_if_banned(peer, action, scorer, shared, cmd_tx)
                    });
                    return (SyncResponse::Error(e.to_string()), banned);
                }
            };
            // Always require strict parent + monotonic height linkage in `store.commit_block`.
            validated.bundle.allow_bootstrap_anchor = false;
            let tx_ids: Vec<Digest> = validated
                .bundle
                .raw_txs
                .iter()
                .map(|(id, _)| *id)
                .collect();
            let spent = validated.bundle.spent_names.clone();
            let committed_h = validated.bundle.header.height;
            match store.commit_block(validated.bundle) {
                Ok(()) => {
                    let _ = mempool.on_block_committed_at_height(&tx_ids, &spent, committed_h);
                    drop(_guard);
                    scorer.record(peer, ScoreAction::ValidBlock);
                    shared.peer_book.write().record_success(peer);
                    pipeline.note_peer_tip(committed_h);
                    shared.tip_notify.notify_waiters();
                    (
                        SyncResponse::Ack {
                            accepted: 1,
                            rejected: 0,
                        },
                        false,
                    )
                }
                Err(e) => (SyncResponse::Error(e.to_string()), false),
            }
        }
    }
}

fn extract_ip(addr: &Multiaddr) -> Option<IpAddr> {
    for proto in addr.iter() {
        match proto {
            Protocol::Ip4(ip) => return Some(IpAddr::V4(ip)),
            Protocol::Ip6(ip) => return Some(IpAddr::V6(ip)),
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use super::*;

    fn dummy_wb(height: u64) -> WireBlock {
        WireBlock {
            height,
            digest: Digest::ZERO,
            raw_header_jam: Vec::new(),
            raw_pow_jam: None,
            raw_txs_jam: Vec::new(),
        }
    }

    #[test]
    fn validate_fetched_range_rejects_already_committed_replays_gaps_and_dupes() {
        // Out-of-order valid contiguous batch passes and gets sorted.
        let mut valid = vec![dummy_wb(12), dummy_wb(10), dummy_wb(11)];
        assert_eq!(validate_fetched_range(&mut valid, 10, 4), Ok(12));
        assert_eq!(
            valid.iter().map(|b| b.height).collect::<Vec<_>>(),
            vec![10, 11, 12]
        );

        // Replaying already-committed block (`height = next_h - 1` or `0`) MUST be rejected!
        let mut replay_prev = vec![dummy_wb(9)];
        assert!(validate_fetched_range(&mut replay_prev, 10, 4).is_err());

        let mut replay_genesis = vec![dummy_wb(0)];
        assert!(validate_fetched_range(&mut replay_genesis, 10, 4).is_err());

        // Overlapping prefix starting below `expected_start` MUST be rejected!
        let mut overlap = vec![dummy_wb(9), dummy_wb(10)];
        assert!(validate_fetched_range(&mut overlap, 10, 4).is_err());

        // Gap or duplicate MUST be rejected!
        let mut gap = vec![dummy_wb(10), dummy_wb(12)];
        assert!(validate_fetched_range(&mut gap, 10, 4).is_err());

        let mut dupe = vec![dummy_wb(10), dummy_wb(10)];
        assert!(validate_fetched_range(&mut dupe, 10, 4).is_err());

        // Oversized response (> expected_len) MUST be rejected!
        let mut too_many = vec![dummy_wb(10), dummy_wb(11), dummy_wb(12)];
        assert!(validate_fetched_range(&mut too_many, 10, 2).is_err());

        // Empty MUST be rejected!
        let mut empty: Vec<WireBlock> = Vec::new();
        assert!(validate_fetched_range(&mut empty, 10, 4).is_err());
    }

    #[test]
    fn connection_tracker_enforces_per_connection_ip_cap_even_for_same_peer_id() {
        let scorer = PeerScorer::new(PeerScorerConfig {
            max_connections_per_ip: 1,
            ..Default::default()
        });
        let mut tracker = ConnectionTracker::default();
        let peer = PeerId::random();
        let ip = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
        let c1 = ConnectionId::new_unchecked(1);
        let c2 = ConnectionId::new_unchecked(2);

        // Connection #1 from (peer, ip) succeeds.
        assert_eq!(tracker.try_admit(c1, peer, Some(ip), true, &scorer), Ok(()));
        assert_eq!(scorer.ip_connection_count(&ip), 1);

        // Connection #2 reusing the EXACT SAME PeerId + IP MUST hit PerIpCap!
        assert_eq!(
            tracker.try_admit(c2, peer, Some(ip), true, &scorer),
            Err(ConnRejectReason::PerIpCap { ip })
        );
        assert_eq!(scorer.ip_connection_count(&ip), 1);

        // Releasing rejected c2 MUST NOT decrement c1's slot or IP count!
        assert_eq!(tracker.release(c2, peer, &scorer), 1);
        assert_eq!(scorer.ip_connection_count(&ip), 1);

        // Releasing admitted c1 frees IP slot and peer count cleanly.
        assert_eq!(tracker.release(c1, peer, &scorer), 0);
        assert_eq!(scorer.ip_connection_count(&ip), 0);
    }

    #[test]
    fn connection_tracker_enforces_per_peer_and_inbound_caps() {
        let scorer = PeerScorer::new(PeerScorerConfig {
            max_connections_per_ip: 256,
            ..Default::default()
        });
        let mut tracker = ConnectionTracker::default();
        let peer = PeerId::random();
        let ip = IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1));

        assert_eq!(
            tracker.try_admit(ConnectionId::new_unchecked(1), peer, Some(ip), true, &scorer),
            Ok(())
        );
        assert_eq!(
            tracker.try_admit(ConnectionId::new_unchecked(2), peer, Some(ip), true, &scorer),
            Ok(())
        );
        // 3rd connection for same PeerId hits MAX_CONNECTIONS_PER_PEER (2)!
        assert_eq!(
            tracker.try_admit(ConnectionId::new_unchecked(3), peer, Some(ip), true, &scorer),
            Err(ConnRejectReason::PerPeerCap { current: 2 })
        );
        assert_eq!(scorer.ip_connection_count(&ip), 2);

        // Fill remaining inbound slots up to MAX_ESTABLISHED_INBOUND (128).
        for idx in 4..(4 + MAX_ESTABLISHED_INBOUND - 2) {
            let p = PeerId::random();
            assert_eq!(
                tracker.try_admit(
                    ConnectionId::new_unchecked(idx),
                    p,
                    Some(ip),
                    true,
                    &scorer
                ),
                Ok(())
            );
        }
        assert_eq!(tracker.total_inbound_conns, MAX_ESTABLISHED_INBOUND);

        // Next inbound connection hits MAX_ESTABLISHED_INBOUND!
        let extra = PeerId::random();
        assert_eq!(
            tracker.try_admit(
                ConnectionId::new_unchecked(999),
                extra,
                Some(ip),
                true,
                &scorer
            ),
            Err(ConnRejectReason::InboundCap {
                current: MAX_ESTABLISHED_INBOUND
            })
        );
        // Outbound connection is still allowed under inbound cap.
        assert_eq!(
            tracker.try_admit(
                ConnectionId::new_unchecked(1000),
                extra,
                Some(ip),
                false,
                &scorer
            ),
            Ok(())
        );
    }

    #[test]
    fn single_ip_cannot_exhaust_global_inbound_permit_pool() {
        let max_conns_per_ip = PeerScorerConfig::default().max_connections_per_ip;
        let protocols_per_conn = 2usize; // `/nock/sync/3` + `/nockchain-2-req-res`
        let max_streams_per_conn = MAX_CONCURRENT_RR_STREAMS * protocols_per_conn;
        let max_streams_per_ip = max_conns_per_ip * max_streams_per_conn;
        assert_eq!(max_conns_per_ip, 4);
        assert_eq!(MAX_CONCURRENT_RR_STREAMS, 2);
        assert_eq!(MAX_CONCURRENT_INBOUND_REQUESTS, 64);
        assert_eq!(max_streams_per_ip, 16);
        assert!(
            max_streams_per_ip * 4 <= MAX_CONCURRENT_INBOUND_REQUESTS,
            "1 IP must hold at most 25% of global inbound permits ({max_streams_per_ip}/{MAX_CONCURRENT_INBOUND_REQUESTS})"
        );
    }

    #[test]
    fn inbound_failure_penalty_distinguishes_backpressure_from_slowloris_and_malformed() {
        // Local backpressure (`WouldBlock` / `BrokenPipe`) MUST NOT penalize honest peers.
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::Io(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "permit timeout",
            ))),
            None
        );
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "semaphore closed",
            ))),
            None
        );
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::ConnectionClosed),
            None
        );

        // Remote Slowloris stalls (`Timeout` / `Io(TimedOut)`) trigger RequestTimeout penalty.
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::Timeout),
            Some(ScoreAction::RequestTimeout)
        );
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "slowloris body timeout",
            ))),
            Some(ScoreAction::RequestTimeout)
        );

        // Corrupt / truncated frames (`InvalidData` / `UnexpectedEof`) trigger MalformedFrame.
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad cbor",
            ))),
            Some(ScoreAction::MalformedFrame)
        );
        assert_eq!(
            inbound_failure_penalty(&InboundFailure::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated zstd frame",
            ))),
            Some(ScoreAction::MalformedFrame)
        );
    }

    #[test]
    fn select_consensus_target_tip_resists_single_outlier_and_respects_quorum() {
        let p1 = PeerId::random();
        let p2 = PeerId::random();
        let p3 = PeerId::random();
        let p4 = PeerId::random();

        // Single outlier among 3+ peers MUST NOT hijack target_tip or demote honest peers!
        assert_eq!(
            select_consensus_target_tip(&[(p1, 200_000), (p2, 200_001), (p3, 134_217_727)]),
            Some((200_001, Some(200_001)))
        );
        assert_eq!(
            select_consensus_target_tip(&[
                (p1, 200_000),
                (p2, 200_000),
                (p3, 200_000),
                (p4, 999_999),
            ]),
            Some((200_000, Some(200_000)))
        );

        // Quorum-backed max (2+ peers within 16 blocks of max) wins cleanly.
        assert_eq!(
            select_consensus_target_tip(&[(p1, 100), (p2, 200_000), (p3, 200_002)]),
            Some((200_002, Some(200_002)))
        );

        // 2 peers disagreeing by > 16 blocks: don't prematurely banish the lower peer to cooldown.
        assert_eq!(
            select_consensus_target_tip(&[(p1, 100), (p2, 200_000)]),
            Some((200_000, None))
        );
        // 2 peers within 16 blocks: both agree.
        assert_eq!(
            select_consensus_target_tip(&[(p1, 200_000), (p2, 200_005)]),
            Some((200_005, Some(200_005)))
        );
        // Single peer.
        assert_eq!(
            select_consensus_target_tip(&[(p1, 42)]),
            Some((42, Some(42)))
        );
        // Empty.
        assert_eq!(select_consensus_target_tip(&[]), None);
    }

    #[test]
    fn validator_flag_probes_match_validation_config() {
        use nockr_consensus::ValidationConfig;

        for (verify_pow, enforce_checkpoints) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let v = BlockValidator::new(ValidationConfig {
                verify_pow,
                enforce_checkpoints,
                ai_pow_cache_dir: None,
                ai_verify_concurrency: 1,
                ..Default::default()
            })
            .expect("validator");
            assert_eq!(validator_enforces_checkpoints(&v), enforce_checkpoints);
            assert_eq!(validator_verifies_pow(&v), verify_pow);
        }
    }

    #[test]
    fn equix_replay_key_excludes_pow_and_per_peer_cap_isolates_honest_peers() {
        let peer_a = PeerId::random();
        let peer_b = PeerId::random();
        let req1 = NockchainRequest::AuthenticatedGossip {
            pow: [0x11; 16],
            nonce: 42,
            message: serde_bytes::ByteBuf::from(b"hello-world".to_vec()),
        };
        let req2 = NockchainRequest::AuthenticatedGossip {
            pow: [0x22; 16], // alternate EquiX solution for the exact same (nonce, payload)
            nonce: 42,
            message: serde_bytes::ByteBuf::from(b"hello-world".to_vec()),
        };
        assert_eq!(
            equix_request_replay_key(&peer_a, &req1),
            equix_request_replay_key(&peer_a, &req2),
            "replay key must exclude EquiX pow bytes to stop multi-solution replays"
        );

        let mut cache = EquixReplayCache::new();
        let now = Instant::now();
        let honest_key = equix_request_replay_key(&peer_b, &req1);
        assert!(cache.insert_at(peer_b, honest_key, now));
        assert!(cache.contains_at(&honest_key, now));

        // Spam 2x per-peer cap from peer_a: peer_b's entry must remain cached!
        for n in 0..(EQUIX_REPLAY_PER_PEER_CAP * 2) {
            let spam = NockchainRequest::AuthenticatedGossip {
                pow: [0; 16],
                nonce: n as u64,
                message: serde_bytes::ByteBuf::from(b"spam".to_vec()),
            };
            let k = equix_request_replay_key(&peer_a, &spam);
            assert!(cache.insert_at(peer_a, k, now));
        }
        assert!(
            cache.contains_at(&honest_key, now),
            "per-peer cap must isolate honest peer replay entries from single-peer churn"
        );

        // Verify ABA safety: evicting and re-inserting the same key at a newer timestamp
        // must not let the stale tombstone pop the live entry from `per_peer`.
        let mut aba_cache = EquixReplayCache::new();
        let t0 = Instant::now();
        let k1 = [0xaa; 32];
        assert!(aba_cache.insert_at(peer_a, k1, t0));
        for n in 0..EQUIX_REPLAY_PER_PEER_CAP {
            let mut k = [0u8; 32];
            k[..8].copy_from_slice(&(n as u64 + 1).to_le_bytes());
            assert!(aba_cache.insert_at(peer_a, k, t0));
        }
        assert!(!aba_cache.contains_at(&k1, t0));
        let t1 = t0 + Duration::from_secs(10);
        assert!(aba_cache.insert_at(peer_a, k1, t1));
        let t_expire_t0 = t0 + EQUIX_REPLAY_TTL + Duration::from_secs(1);
        assert!(
            aba_cache.contains_at(&k1, t_expire_t0),
            "re-inserted key at t1 must remain live after t0 tombstone expires"
        );
        assert_eq!(
            aba_cache.per_peer.get(&peer_a).map(VecDeque::len),
            Some(1),
            "live re-inserted key must remain tracked in per_peer"
        );
    }

    #[test]
    fn identify_addr_filter_rejects_local_ips_ipv4_mapped_local_dns_and_compound_addrs() {
        let public_v4: Multiaddr = "/ip4/1.1.1.1/udp/33416/quic-v1".parse().expect("ma");
        let doc_v4: Multiaddr = "/ip4/203.0.113.5/udp/33416/quic-v1".parse().expect("ma");
        let loopback_v4: Multiaddr = "/ip4/127.0.0.1/udp/33416/quic-v1".parse().expect("ma");
        let private_v4: Multiaddr = "/ip4/10.0.0.1/udp/33416/quic-v1".parse().expect("ma");
        let cgnat_v4: Multiaddr = "/ip4/100.64.0.1/udp/33416/quic-v1".parse().expect("ma");
        let mapped_loopback: Multiaddr =
            "/ip6/::ffff:127.0.0.1/udp/33416/quic-v1".parse().expect("ma");
        let local_dns: Multiaddr = "/dns4/localhost/udp/33416/quic-v1".parse().expect("ma");
        let mdns: Multiaddr = "/dns4/node.local/udp/33416/quic-v1".parse().expect("ma");
        let public_dns: Multiaddr = "/dnsaddr/nockchain.org".parse().expect("ma");
        let compound_circuit: Multiaddr =
            "/ip4/1.1.1.1/udp/33416/quic-v1/p2p-circuit/ip4/127.0.0.1/udp/5555/quic-v1"
                .parse()
                .expect("ma");
        let compound_dns_ip: Multiaddr = "/dns4/localhost/ip4/1.1.1.1/udp/33416/quic-v1"
            .parse()
            .expect("ma");

        assert!(is_allowed_identify_addr(&public_v4, false));
        assert!(is_allowed_identify_addr(&public_dns, false));
        assert!(!is_allowed_identify_addr(&doc_v4, false));
        assert!(!is_allowed_identify_addr(&loopback_v4, false));
        assert!(!is_allowed_identify_addr(&private_v4, false));
        assert!(!is_allowed_identify_addr(&cgnat_v4, false));
        assert!(!is_allowed_identify_addr(&mapped_loopback, false));
        assert!(!is_allowed_identify_addr(&local_dns, false));
        assert!(!is_allowed_identify_addr(&mdns, false));
        assert!(!is_allowed_identify_addr(&compound_circuit, false));
        assert!(!is_allowed_identify_addr(&compound_dns_ip, false));

        // Loopback/LAN transport peers are allowed to advertise local listen addrs.
        assert!(is_allowed_identify_addr(&loopback_v4, true));
        assert!(is_allowed_identify_addr(&local_dns, true));
    }

    #[test]
    fn strict_mainnet_serving_allows_genesis_without_pow_and_refuses_pruned_post_genesis() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = NockrStore::open(
            nockr_storage::StorageConfig::new(dir.path()).with_mode(StorageMode::Archive),
        )
        .expect("open store");
        let mempool = Mempool::new(nockr_mempool::MempoolConfig::default());

        let mk_hdr = |h: u64, d: Digest, p: Digest| StoredHeader {
            height: h,
            version: 0,
            digest: d,
            parent: p,
            timestamp: 1_747_872_901 + h * 600,
            epoch_counter: h,
            target: BigNum::from_u64(1_000),
            accumulated_work: BigNum::from_u64(h + 1),
            puzzle_kind: nockr_primitives::block::PuzzleKind::Zk,
            tx_count: 0,
            tx_ids: vec![],
            coinbase_total: 0,
            fee_total: 0,
            msg: vec![],
        };
        let d0 = Digest([
            nockr_primitives::belt::Belt::from_reduced(1),
            nockr_primitives::belt::Belt::from_reduced(2),
            nockr_primitives::belt::Belt::from_reduced(3),
            nockr_primitives::belt::Belt::from_reduced(4),
            nockr_primitives::belt::Belt::from_reduced(5),
        ]);
        let d1 = Digest([
            nockr_primitives::belt::Belt::from_reduced(6),
            nockr_primitives::belt::Belt::from_reduced(7),
            nockr_primitives::belt::Belt::from_reduced(8),
            nockr_primitives::belt::Belt::from_reduced(9),
            nockr_primitives::belt::Belt::from_reduced(10),
        ]);
        let mk_page_jam = |h: u64, d: Digest, p: Digest| -> Vec<u8> {
            let page = Page {
                version: 0,
                digest: d,
                pow: None,
                parent: p,
                tx_ids: vec![],
                coinbase: CoinbaseSplit::V0(vec![]),
                timestamp: 1_747_872_901 + h * 600,
                epoch_counter: h,
                target: BigNum::from_u64(1_000),
                accumulated_work: BigNum::from_u64(h + 1),
                height: h,
                msg: vec![],
            };
            page.encode_header_without_pow_jam().expect("encode page")
        };
        // Genesis with `pow = None` (canonical mainnet genesis) and height 1 with `pow = None` (pruned).
        store
            .commit_block(BlockBundle {
                header: mk_hdr(0, d0, Digest::ZERO),
                raw_header_jam: mk_page_jam(0, d0, Digest::ZERO),
                raw_pow_jam: None,
                raw_txs: vec![],
                spent_names: vec![],
                created_utxos: vec![],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            })
            .expect("commit genesis");
        store
            .commit_block(BlockBundle {
                header: mk_hdr(1, d1, d0),
                raw_header_jam: mk_page_jam(1, d1, d0),
                raw_pow_jam: None,
                raw_txs: vec![],
                spent_names: vec![],
                created_utxos: vec![],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            })
            .expect("commit height 1");

        // Mainnet checkpointed mode (`min_pow_height = Some(1)`):
        // height 0 MUST be served, height 1 (pruned pow = None) MUST return NotFound.
        let mut budget = MAINNET_RESPONSE_BUDGET_BYTES;
        let mut served = 0usize;
        let r0 = serve_mainnet_batch_item(
            1,
            DecodedMainnetRequest::BlockByHeight(0),
            &store,
            &mempool,
            Some(1),
            &mut budget,
            &mut served,
        );
        assert_eq!(r0.status, BatchResultStatus::Result);
        let r1 = serve_mainnet_batch_item(
            2,
            DecodedMainnetRequest::BlockByHeight(1),
            &store,
            &mempool,
            Some(1),
            &mut budget,
            &mut served,
        );
        assert_eq!(r1.status, BatchResultStatus::NotFound);

        // Range starting at 0 returns [height 0] and stops cleanly before pruned height 1.
        let range = serve_mainnet_batch_item(
            3,
            DecodedMainnetRequest::BlockRange {
                start_height: 0,
                len: 4,
            },
            &store,
            &mempool,
            Some(1),
            &mut budget,
            &mut served,
        );
        assert_eq!(range.status, BatchResultStatus::Result);
        let blks = range
            .envelope
            .and_then(|e| e.range_blocks)
            .expect("range blocks");
        assert_eq!(blks.len(), 1);
        assert_eq!(blks[0].block_id, d0.to_base58());
    }

    #[test]
    fn connection_tracker_retains_recent_peer_ip_after_disconnect_for_abuse_accounting() {
        let mut tracker = ConnectionTracker::default();
        let scorer = PeerScorer::new(crate::scoring::PeerScorerConfig::default());
        let peer = PeerId::random();
        let ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 42));
        let cid = ConnectionId::new_unchecked(1);
        tracker
            .try_admit(cid, peer, Some(ip), true, &scorer)
            .expect("admit");
        assert_eq!(tracker.peer_ips(&peer), vec![ip]);

        // Even immediately after ConnectionClosed (fire-and-close peer), `peer_ips` still
        // resolves the recent transport IP so abuse strikes are recorded deterministically.
        tracker.release(cid, peer, &scorer);
        assert_eq!(tracker.peer_ips(&peer), vec![ip]);
    }

    #[test]
    fn outbound_failure_penalty_exempts_unsupported_protocols_and_penalizes_corrupt_io() {
        assert_eq!(
            outbound_failure_penalty(&OutboundFailure::UnsupportedProtocols),
            None
        );
        assert_eq!(
            outbound_failure_penalty(&OutboundFailure::ConnectionClosed),
            None
        );
        assert_eq!(
            outbound_failure_penalty(&OutboundFailure::DialFailure),
            None
        );
        assert_eq!(
            outbound_failure_penalty(&OutboundFailure::Timeout),
            Some(ScoreAction::RequestTimeout)
        );
        assert_eq!(
            outbound_failure_penalty(&OutboundFailure::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cbor bomb"
            ))),
            Some(ScoreAction::MalformedFrame)
        );
    }

    #[test]
    fn non_punitive_mempool_err_exempts_timelock_skew_but_penalizes_bad_sigs() {
        use nockr_primitives::tx::TxError;

        for benign in [
            "relative min timelock",
            "relative max timelock",
            "absolute min timelock",
            "absolute max timelock",
            "protocol fund note immature (< 100 blocks)",
            "v0 transaction timelock not satisfied at candidate height",
            "transaction invalidated by intervening tip change",
            "transaction timelock expired after intervening tip advance",
        ] {
            assert!(
                is_non_punitive_mempool_err(&MempoolError::Tx(TxError::LockFailed(benign))),
                "benign height-skew error `{benign}` must not ban honest peers"
            );
        }
        for punitive in [
            "Cheetah Schnorr signature verification failed",
            "note is burned (%brn)",
            "HAX preimage digest mismatch",
            "LMP Merkle inclusion proof failed",
        ] {
            assert!(
                !is_non_punitive_mempool_err(&MempoolError::Tx(TxError::LockFailed(punitive))),
                "invalid proof error `{punitive}` must remain punitive"
            );
        }
        assert!(
            is_non_punitive_mempool_err(&MempoolError::VariantPayload(Digest::ZERO)),
            "same-tx_id variant payload rejection must be non-punitive"
        );
    }

    #[test]
    fn competing_gossip_bounds_drops_stale_and_pre_harden_while_preserving_checkpoint_bans() {
        let wrong_digest = Digest([nockr_primitives::belt::Belt::from_reduced(999); 5]);
        let cp_65500 = checkpoint_at(65_500).expect("sparse checkpoint 65,500");
        let cp_140000 = checkpoint_at(140_000).expect("dense checkpoint 140,000");
        let cp_154499 = checkpoint_at(154_499).expect("dense checkpoint 154,499");

        // Non-checkpointed low-height block below reorg horizon drops before PoW verification.
        assert_eq!(
            evaluate_competing_gossip_bounds(50_000, wrong_digest, 199_000, 64, true),
            CompetingGossipDecision::DropOutOfWindow("below local reorg horizon")
        );

        // Wrong digest at a sparse or dense checkpoint STILL bans even below reorg horizon.
        assert_eq!(
            evaluate_competing_gossip_bounds(65_500, wrong_digest, 199_000, 64, true),
            CompetingGossipDecision::BanCheckpointMismatch { expected: cp_65500 }
        );
        assert_eq!(
            evaluate_competing_gossip_bounds(140_000, wrong_digest, 199_000, 64, true),
            CompetingGossipDecision::BanCheckpointMismatch { expected: cp_140000 }
        );

        // Valid digest at a historical checkpoint drops cleanly when below reorg horizon.
        assert_eq!(
            evaluate_competing_gossip_bounds(140_000, cp_140000, 199_000, 64, true),
            CompetingGossipDecision::DropOutOfWindow("below local reorg horizon")
        );

        // Tip just past HARDEN_PHASE_HEIGHT: unseen pre-harden block inside nominal reorg depth
        // drops cleanly when checkpoint matches, and bans when checkpoint mismatches.
        assert_eq!(
            evaluate_competing_gossip_bounds(154_499, cp_154499, 154_510, 64, true),
            CompetingGossipDecision::DropOutOfWindow("unseen pre-harden block")
        );
        assert_eq!(
            evaluate_competing_gossip_bounds(154_499, wrong_digest, 154_510, 64, true),
            CompetingGossipDecision::BanCheckpointMismatch { expected: cp_154499 }
        );

        // In-window post-harden competing block proceeds to PoW verification.
        assert_eq!(
            evaluate_competing_gossip_bounds(198_980, wrong_digest, 199_000, 64, true),
            CompetingGossipDecision::Proceed
        );

        // Historical sync tip below HARDEN_PHASE_HEIGHT still allows in-window checkpointed blocks.
        assert_eq!(
            evaluate_competing_gossip_bounds(140_000, cp_140000, 139_990, 64, true),
            CompetingGossipDecision::Proceed
        );
    }
}
