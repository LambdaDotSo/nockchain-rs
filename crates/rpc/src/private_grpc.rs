//! Drop-in private gRPC `nockchain.private.v1.NockAppService` (`Peek`, `Poke`, `WatchEffects`)
//! and shared [`MiningCoordinator`] driving live ZK-PoW & AI-PoW block template production.
//!
//! Wire-compatible with external `zk-pow-miner` (`%mine-zk` + `[%command %pow %dumb-zkpow ...]`)
//! and `ai-pow-miner` (`%mine-ai` + `[%command %pow %ai-pow ...]`) binaries as well as
//! `nockchain-mining-common::NodeClient` (`%set-mining-key-advanced`, `%enable-mining`).

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::Stream;
use nockr_consensus::mining::{
    assemble_solved_block, decode_miner_poke, encode_ai_mine_effect, encode_page_noun,
    encode_zk_mine_effect, validate_mining_shares, BlockTemplate, CandidateBlockBuilder,
    CandidateTxInput, MinerPoke, MiningConfig, AI_POW_TEMPLATE_PROOF_RESERVE_BITS,
};
use nockr_consensus::BlockValidator;
use nockr_mempool::Mempool;
use nockr_primitives::block::{Page, PuzzleKind};
use nockr_primitives::constants::{
    ASERT_PHASE_HEIGHT, MAX_BLOCK_SIZE_BITS, URBIT_EPOCH_UNIX_OFFSET_SECS,
};
use nockr_primitives::jam::{blake3_jam, cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::{NounArena, NounId};
use nockr_primitives::tip5::Digest;
use nockr_storage::{ExExNotification, NockrStore};
use tokio::sync::{broadcast, mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tonic::metadata::MetadataMap;
use tonic::{Request, Response, Status};
use tracing::{debug, info, warn};

use crate::convert::error_status;
use crate::grpc::MAX_PRIVATE_STREAM_SUBSCRIBERS;
use crate::proto::nockchain::common::v1 as pb_v1;
use crate::proto::nockchain::private::v1 as pb_priv;
use crate::proto::nockr::v3 as pb_v3;

/// Maximum number of recent block templates retained for slightly-stale PoW submissions.
const RECENT_TEMPLATE_RING_CAP: usize = 64;

/// Broadcast channel capacity for kernel mining effects and v3 block templates.
const MINING_BROADCAST_CAPACITY: usize = 128;

/// Maximum concurrent solved-block PoW verifications/submissions accepted by `MiningCoordinator`.
const MAX_CONCURRENT_MINING_SUBMISSIONS: usize = 2;

/// Maximum concurrent private gRPC `Poke` noun decode workers so malformed 4 MiB pokes cannot
/// saturate the Tokio blocking pool.
const MAX_CONCURRENT_PRIVATE_POKE_DECODES: usize = 4;

/// Recommended minimum private gRPC bearer token length in bytes.
const RECOMMENDED_MIN_PRIVATE_TOKEN_BYTES: usize = 32;

/// Hash an arbitrary byte slice into a fixed 32-byte BLAKE3 digest via length-prefixed
/// canonical noun framing `[len, atom_bytes_le(bytes)]` (100% injective including trailing zeros).
fn blake3_token_digest(bytes: &[u8]) -> Option<[u8; 32]> {
    let mut arena = NounArena::new();
    let len_n = arena.atom_u64(bytes.len() as u64);
    let data_n = arena.atom_bytes_le(bytes);
    let framed = arena.cell(len_n, data_n);
    blake3_jam(&arena, framed).ok()
}

/// Fixed 32-byte constant-time digest equality comparison (zero `unsafe`).
fn ct_eq_digest(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= std::hint::black_box(a[i] ^ b[i]);
    }
    std::hint::black_box(diff) == 0
}

/// Fixed-time BLAKE3 constant-time equality comparison for bearer tokens
/// (zero length-timing side channel, zero `unsafe`).
#[cfg(test)]
pub(crate) fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    let (Some(da), Some(db)) = (blake3_token_digest(a), blake3_token_digest(b)) else {
        return false;
    };
    ct_eq_digest(&da, &db)
}

/// Resolved authorization role for an inbound private gRPC call.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum AuthRole {
    /// No bearer tokens configured (open dev/test loopback mode).
    UnconfiguredOpen,
    /// Authenticated with operator/admin `private_auth_token` (full access).
    Admin,
    /// Authenticated with restricted `private_miner_token` (miner calls only; admin pokes denied).
    Miner,
    /// Authenticated with restricted `private_bridge_reader_token` (read-only `Peek` only;
    /// all pokes, `WatchEffects`, and private mining RPCs denied).
    BridgeReader,
}

/// Bearer-token authentication policy for the private gRPC listener (`:5555`).
///
/// Pre-hashes configured tokens into fixed 32-byte BLAKE3 digests at construction time so
/// plaintext secrets are not retained and per-request comparison runs in fixed 32-byte time.
#[derive(Clone, Default)]
pub struct PrivateGrpcAuth {
    auth_token_hash: Option<[u8; 32]>,
    miner_token_hash: Option<[u8; 32]>,
    bridge_reader_token_hash: Option<[u8; 32]>,
    /// Set if any configured token is invalid (< 32 bytes, collides with another role, or failed
    /// hashing) so `authorize()` fails closed and `validate_config()` rejects startup.
    fail_closed: bool,
    config_error: Option<String>,
}

impl std::fmt::Debug for PrivateGrpcAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrivateGrpcAuth")
            .field("has_auth_token", &self.auth_token_hash.is_some())
            .field("has_miner_token", &self.miner_token_hash.is_some())
            .field(
                "has_bridge_reader_token",
                &self.bridge_reader_token_hash.is_some(),
            )
            .field("fail_closed", &self.fail_closed)
            .finish()
    }
}

impl PrivateGrpcAuth {
    pub fn new(auth_token: Option<String>, miner_token: Option<String>) -> Self {
        Self::with_bridge_reader(auth_token, miner_token, None)
    }

    pub fn with_bridge_reader(
        auth_token: Option<String>,
        miner_token: Option<String>,
        bridge_reader_token: Option<String>,
    ) -> Self {
        let mut fail_closed = false;
        let mut config_error: Option<String> = None;

        let mut hash_token = |role: &str, tok: Option<String>| -> Option<[u8; 32]> {
            tok.and_then(|s| {
                if s.len() < RECOMMENDED_MIN_PRIVATE_TOKEN_BYTES {
                    fail_closed = true;
                    config_error.get_or_insert_with(|| {
                        format!(
                            "configured private {role} token is shorter than {RECOMMENDED_MIN_PRIVATE_TOKEN_BYTES} bytes"
                        )
                    });
                    warn!(
                        role,
                        token_bytes = s.len(),
                        required = RECOMMENDED_MIN_PRIVATE_TOKEN_BYTES,
                        "rejecting private gRPC token shorter than 32 bytes (fail-closed)"
                    );
                    return None;
                }
                if s.bytes().any(|b| !b.is_ascii_graphic()) {
                    fail_closed = true;
                    config_error.get_or_insert_with(|| {
                        format!(
                            "configured private {role} token must contain only printable ASCII non-whitespace characters"
                        )
                    });
                    warn!(
                        role,
                        "rejecting private gRPC token containing whitespace or non-graphic characters (fail-closed)"
                    );
                    return None;
                }
                let h = blake3_token_digest(s.as_bytes());
                if h.is_none() {
                    fail_closed = true;
                    config_error.get_or_insert_with(|| {
                        format!("failed to hash private {role} token")
                    });
                }
                h
            })
        };

        let auth_token_hash = hash_token("admin", auth_token);
        let miner_token_hash = hash_token("miner", miner_token);
        let bridge_reader_token_hash = hash_token("bridge-reader", bridge_reader_token);

        // Reject colliding tokens across distinct roles (prevents silent privilege escalation).
        let pairs = [
            ("admin", "miner", auth_token_hash, miner_token_hash),
            (
                "admin",
                "bridge-reader",
                auth_token_hash,
                bridge_reader_token_hash,
            ),
            (
                "miner",
                "bridge-reader",
                miner_token_hash,
                bridge_reader_token_hash,
            ),
        ];
        for (a_name, b_name, a_hash, b_hash) in pairs {
            if let (Some(a), Some(b)) = (a_hash, b_hash) {
                if ct_eq_digest(&a, &b) {
                    fail_closed = true;
                    config_error.get_or_insert_with(|| {
                        format!(
                            "private gRPC {a_name} and {b_name} tokens must be distinct"
                        )
                    });
                }
            }
        }

        Self {
            auth_token_hash,
            miner_token_hash,
            bridge_reader_token_hash,
            fail_closed,
            config_error,
        }
    }

    pub fn validate_config(&self) -> Result<(), String> {
        if let Some(err) = &self.config_error {
            return Err(err.clone());
        }
        if self.fail_closed {
            return Err("private gRPC auth misconfigured (fail-closed)".into());
        }
        Ok(())
    }

    pub fn is_enabled(&self) -> bool {
        self.fail_closed
            || self.auth_token_hash.is_some()
            || self.miner_token_hash.is_some()
            || self.bridge_reader_token_hash.is_some()
    }

    pub(crate) fn authorize(&self, metadata: &MetadataMap) -> Result<AuthRole, Box<Status>> {
        if self.fail_closed {
            return Err(Box::new(Status::unauthenticated(
                "private gRPC auth misconfigured (fail-closed)",
            )));
        }
        if !self.is_enabled() {
            return Ok(AuthRole::UnconfiguredOpen);
        }
        // Accept both `nockchain`'s native `x-nockchain-private-token: <raw>` header (sent by
        // `zk-pow-mine`, `ai-pow-miner`, and `nockchain-wallet --client private`) and standard
        // `authorization: Bearer <token>`.
        let presented = if let Some(raw_hdr) = metadata.get("x-nockchain-private-token") {
            let Ok(tok) = raw_hdr.to_str() else {
                return Err(Box::new(Status::unauthenticated(
                    "invalid x-nockchain-private-token header encoding",
                )));
            };
            tok
        } else {
            let Some(raw_val) = metadata.get("authorization") else {
                return Err(Box::new(Status::unauthenticated(
                    "missing private gRPC auth token",
                )));
            };
            let Ok(val_str) = raw_val.to_str() else {
                return Err(Box::new(Status::unauthenticated(
                    "invalid authorization header encoding",
                )));
            };
            let Some(tok) = val_str
                .strip_prefix("Bearer ")
                .or_else(|| val_str.strip_prefix("bearer "))
            else {
                return Err(Box::new(Status::unauthenticated(
                    "authorization header must use 'Bearer <token>' scheme",
                )));
            };
            tok
        };

        let Some(presented_digest) = blake3_token_digest(presented.as_bytes()) else {
            return Err(Box::new(Status::unauthenticated("invalid bearer token")));
        };

        // Always evaluate all three 32-byte BLAKE3 token tiers in fixed constant time so
        // response timing leaks neither token length nor which tier matched.
        let is_admin = match self.auth_token_hash {
            Some(ref expected) => ct_eq_digest(&presented_digest, expected),
            None => {
                let _ = ct_eq_digest(&presented_digest, &[0u8; 32]);
                false
            }
        };
        let is_miner = match self.miner_token_hash {
            Some(ref expected) => ct_eq_digest(&presented_digest, expected),
            None => {
                let _ = ct_eq_digest(&presented_digest, &[0u8; 32]);
                false
            }
        };
        let is_bridge_reader = match self.bridge_reader_token_hash {
            Some(ref expected) => ct_eq_digest(&presented_digest, expected),
            None => {
                let _ = ct_eq_digest(&presented_digest, &[0u8; 32]);
                false
            }
        };

        if is_admin {
            Ok(AuthRole::Admin)
        } else if is_miner {
            Ok(AuthRole::Miner)
        } else if is_bridge_reader {
            Ok(AuthRole::BridgeReader)
        } else {
            Err(Box::new(Status::unauthenticated("invalid bearer token")))
        }
    }
}

/// Callback invoked after a mined block passes full consensus validation and commits atomically:
/// `(full_header_jam_with_pow, optional_raw_pow_jam, raw_txs_jam)`.
pub type BlockBroadcastHook =
    Arc<dyn Fn(Vec<u8>, Option<Vec<u8>>, Vec<Vec<u8>>) + Send + Sync>;

struct TemplateCache {
    active_zk: Option<Arc<BlockTemplate>>,
    active_ai: Option<Arc<BlockTemplate>>,
    last_zk_candidate_ids: Vec<Digest>,
    last_ai_candidate_ids: Vec<Digest>,
    recent: VecDeque<Arc<BlockTemplate>>,
}

impl TemplateCache {
    fn new() -> Self {
        Self {
            active_zk: None,
            active_ai: None,
            last_zk_candidate_ids: Vec::new(),
            last_ai_candidate_ids: Vec::new(),
            recent: VecDeque::with_capacity(RECENT_TEMPLATE_RING_CAP),
        }
    }

    fn push_recent(&mut self, tpl: Arc<BlockTemplate>) {
        if self
            .recent
            .iter()
            .any(|t| t.puzzle_kind == tpl.puzzle_kind && t.block_commitment == tpl.block_commitment)
        {
            return;
        }
        if self.recent.len() >= RECENT_TEMPLATE_RING_CAP {
            self.recent.pop_front();
        }
        self.recent.push_back(tpl);
    }

    fn find(
        &self,
        block_commitment: Option<Digest>,
        ai_pow_commit_32: Option<[u8; 32]>,
        puzzle_kind: PuzzleKind,
    ) -> Option<Arc<BlockTemplate>> {
        if let Some(commit) = block_commitment {
            let active = match puzzle_kind {
                PuzzleKind::Zk => self.active_zk.as_ref(),
                PuzzleKind::Ai => self.active_ai.as_ref(),
            };
            if let Some(tpl) = active {
                if tpl.block_commitment == commit {
                    return Some(Arc::clone(tpl));
                }
            }
            return self
                .recent
                .iter()
                .rev()
                .find(|t| t.puzzle_kind == puzzle_kind && t.block_commitment == commit)
                .cloned();
        }

        if puzzle_kind == PuzzleKind::Ai {
            if let Some(c32) = ai_pow_commit_32 {
                if let Some(tpl) = &self.active_ai {
                    if tpl.ai_pow_commit_32 == c32 {
                        return Some(Arc::clone(tpl));
                    }
                }
                if let Some(found) = self
                    .recent
                    .iter()
                    .rev()
                    .find(|t| t.puzzle_kind == PuzzleKind::Ai && t.ai_pow_commit_32 == c32)
                {
                    return Some(Arc::clone(found));
                }
            }
        }

        match puzzle_kind {
            PuzzleKind::Zk => self.active_zk.clone(),
            PuzzleKind::Ai => self.active_ai.clone(),
        }
    }
}

/// Shared coordinator managing active ZK-PoW & AI-PoW block templates, ExEx tip updates,
/// solved block validation/commit/broadcast, and live effect/template fan-out.
pub struct MiningCoordinator {
    store: Arc<NockrStore>,
    validator: Arc<BlockValidator>,
    mempool: Arc<Mempool>,
    broadcast_hook: Option<BlockBroadcastHook>,
    config: RwLock<MiningConfig>,
    templates: RwLock<TemplateCache>,
    effect_tx: broadcast::Sender<(Vec<u8>, Vec<u8>)>,
    template_tx: broadcast::Sender<Arc<BlockTemplate>>,
    watcher_started: AtomicBool,
    mining_submit_semaphore: Arc<Semaphore>,
    /// Always-present serialization lock for Stage 2 block commits / heavier-sibling reorgs:
    /// defaults to an internal mutex and is replaced by `p2p.commit_lock()` when
    /// P2P attaches via `with_commit_lock` / `set_commit_lock_if_unset`.
    commit_lock: RwLock<Arc<tokio::sync::Mutex<()>>>,
    has_external_commit_lock: AtomicBool,
}

impl std::fmt::Debug for MiningCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cfg = self.config();
        f.debug_struct("MiningCoordinator")
            .field("enabled", &cfg.enabled)
            .field("shares_count", &cfg.mining_shares.len())
            .field("enable_zk", &cfg.enable_zk)
            .field("enable_ai", &cfg.enable_ai)
            .finish()
    }
}

impl MiningCoordinator {
    /// Construct a new [`MiningCoordinator`], build initial templates if mining is enabled,
    /// and attach a background ExEx watcher if a Tokio runtime is currently active.
    pub fn new(
        store: Arc<NockrStore>,
        validator: Arc<BlockValidator>,
        mempool: Arc<Mempool>,
        config: MiningConfig,
        broadcast_hook: Option<BlockBroadcastHook>,
    ) -> Arc<Self> {
        Self::new_with_commit_lock(store, validator, mempool, config, broadcast_hook, None)
    }

    /// Construct a [`MiningCoordinator`] with an optional shared commit/reorg lock ALREADY
    /// installed BEFORE initial template generation and background ExEx watcher startup.
    pub fn new_with_commit_lock(
        store: Arc<NockrStore>,
        validator: Arc<BlockValidator>,
        mempool: Arc<Mempool>,
        config: MiningConfig,
        broadcast_hook: Option<BlockBroadcastHook>,
        commit_lock: Option<Arc<tokio::sync::Mutex<()>>>,
    ) -> Arc<Self> {
        let (effect_tx, _) = broadcast::channel(MINING_BROADCAST_CAPACITY);
        let (template_tx, _) = broadcast::channel(MINING_BROADCAST_CAPACITY);
        let has_external = commit_lock.is_some();
        let lock = commit_lock.unwrap_or_else(|| Arc::new(tokio::sync::Mutex::new(())));

        let coord = Arc::new(Self {
            store,
            validator,
            mempool,
            broadcast_hook,
            config: RwLock::new(config),
            templates: RwLock::new(TemplateCache::new()),
            effect_tx,
            template_tx,
            watcher_started: AtomicBool::new(false),
            mining_submit_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_MINING_SUBMISSIONS)),
            commit_lock: RwLock::new(lock),
            has_external_commit_lock: AtomicBool::new(has_external),
        });

        coord.refresh_templates(true);
        coord.ensure_exex_watcher_started();
        coord
    }

    fn current_commit_lock(&self) -> Arc<tokio::sync::Mutex<()>> {
        self.commit_lock
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Attach a shared commit/reorg serialization lock (e.g. `p2p.commit_lock()`) so mined
    /// block commits serialize cleanly with P2P initial sync, live gossip, and fork reorgs.
    pub fn with_commit_lock(
        self: Arc<Self>,
        lock: Arc<tokio::sync::Mutex<()>>,
    ) -> Arc<Self> {
        *self.commit_lock.write().unwrap_or_else(|e| e.into_inner()) = lock;
        self.has_external_commit_lock
            .store(true, Ordering::Release);
        self
    }

    pub(crate) fn set_commit_lock_if_unset(&self, lock: Arc<tokio::sync::Mutex<()>>) {
        let mut guard = self.commit_lock.write().unwrap_or_else(|e| e.into_inner());
        if !self.has_external_commit_lock.load(Ordering::Acquire) {
            *guard = lock;
            self.has_external_commit_lock
                .store(true, Ordering::Release);
        }
    }

    /// Ensure the background ExEx subscriber task is running (idempotent; uses a `Weak`
    /// reference so the task exits automatically when the coordinator is dropped).
    pub fn ensure_exex_watcher_started(self: &Arc<Self>) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        if self
            .watcher_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let mut exex_rx = self.store.subscribe_exex();
        let weak: Weak<Self> = Arc::downgrade(self);
        tokio::spawn(async move {
            loop {
                match exex_rx.recv().await {
                    Ok(notif) => {
                        let Some(coord) = weak.upgrade() else {
                            break;
                        };
                        // Serialize ExEx reconciliation behind `commit_lock` and read the live
                        // tip height so watcher callbacks never race mid-reorg or
                        // evict valid mempool txs using a stale notification height.
                        let commit_lock = coord.current_commit_lock();
                        let _commit_guard = commit_lock.lock().await;
                        let _ = tokio::task::spawn_blocking(move || {
                            let live_tip = coord.store.tip().ok().flatten();
                            let notif_tip = match notif.as_ref() {
                                ExExNotification::ChainCommitted {
                                    tip_height,
                                    tip_hash,
                                    ..
                                } => Some((*tip_height, *tip_hash)),
                                ExExNotification::ChainReorged {
                                    new_tip_height,
                                    new_tip_hash,
                                    ..
                                } => Some((*new_tip_height, *new_tip_hash)),
                                ExExNotification::ChainReverted {
                                    new_tip_height,
                                    new_tip_hash,
                                    ..
                                } => new_tip_height.zip(*new_tip_hash),
                            };
                            // If a newer block or reorg superseded this queued ExEx notification
                            // before the watcher ran, NEVER apply the stale notification's `tx_ids`
                            // or `spent_names` (which would evict valid post-reorg mempool txs,
                            // snapshot); reconcile purely against the live MVCC snapshot instead!
                            if notif_tip != live_tip {
                                if let Some((live_h, _)) = live_tip {
                                    let _ = coord.mempool.on_reorg(
                                        &[],
                                        &[],
                                        &[],
                                        live_h,
                                        &coord.store,
                                    );
                                } else {
                                    let _ = coord.mempool.clear();
                                }
                                coord.refresh_templates(false);
                                return;
                            }

                            // Proactively evict committed txs, spent UTXO conflicts, and expired
                            // timelocks BEFORE refreshing candidate templates so newly emitted
                            // templates never include stale or just-mined transactions.
                            match notif.as_ref() {
                                ExExNotification::ChainCommitted {
                                    tip_height,
                                    headers,
                                    spent_names,
                                    ..
                                } => {
                                    let tx_ids: Vec<Digest> = headers
                                        .iter()
                                        .flat_map(|h| h.tx_ids.iter().copied())
                                        .collect();
                                    coord.mempool.on_block_committed_at_height(
                                        &tx_ids,
                                        spent_names,
                                        *tip_height,
                                    );
                                    coord
                                        .mempool
                                        .evict_expired_timelocks(tip_height.saturating_add(1));
                                }
                                ExExNotification::ChainReorged {
                                    new_tip_height,
                                    committed_headers,
                                    spent_names,
                                    ..
                                } => {
                                    let tx_ids: Vec<Digest> = committed_headers
                                        .iter()
                                        .flat_map(|h| h.tx_ids.iter().copied())
                                        .collect();
                                    let _ = coord.mempool.on_reorg(
                                        &[],
                                        &tx_ids,
                                        spent_names,
                                        *new_tip_height,
                                        &coord.store,
                                    );
                                }
                                ExExNotification::ChainReverted {
                                    new_tip_height,
                                    removed_names,
                                    ..
                                } => {
                                    if let Some(h) = *new_tip_height {
                                        let _ = coord.mempool.on_reorg(
                                            removed_names,
                                            &[],
                                            &[],
                                            h,
                                            &coord.store,
                                        );
                                    } else {
                                        let _ = coord.mempool.clear();
                                    }
                                }
                            }
                            coord.refresh_templates(false);
                        })
                        .await;
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        warn!(
                            skipped,
                            "mining ExEx watcher lagged; refreshing block templates from latest tip"
                        );
                        let Some(coord) = weak.upgrade() else {
                            break;
                        };
                        let commit_lock = coord.current_commit_lock();
                        let _commit_guard = commit_lock.lock().await;
                        let _ = tokio::task::spawn_blocking(move || {
                            match coord.store.tip() {
                                Ok(Some((tip_h, _))) => {
                                    let _ = coord
                                        .mempool
                                        .on_reorg(&[], &[], &[], tip_h, &coord.store);
                                }
                                Ok(None) => {
                                    let _ = coord.mempool.clear();
                                }
                                Err(err) => {
                                    warn!(
                                        error = %err,
                                        "failed to read tip after ExEx lag; clearing mempool defensively"
                                    );
                                    let _ = coord.mempool.clear();
                                }
                            }
                            coord.refresh_templates(false);
                        })
                        .await;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });
    }

    pub fn config(&self) -> MiningConfig {
        self.config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Enable or disable candidate block generation and effect emission.
    /// Enabling immediately rebuilds and emits fresh `%mine-zk` / `%mine-ai` effects.
    pub fn set_mining_enabled(&self, enabled: bool) {
        {
            let mut cfg = self.config.write().unwrap_or_else(|e| e.into_inner());
            cfg.enabled = enabled;
        }
        if enabled {
            self.refresh_templates(true);
        } else {
            let mut cache = self.templates.write().unwrap_or_else(|e| e.into_inner());
            cache.active_zk = None;
            cache.active_ai = None;
        }
    }

    /// Validate and update coinbase payout shares `(v1_lock_root_pkh, weight)`.
    /// Rebuilds and emits fresh templates immediately if mining is already enabled.
    pub fn set_mining_shares(&self, shares: Vec<(Digest, u64)>) -> Result<(), String> {
        let next_height = self
            .store
            .tip()
            .ok()
            .flatten()
            .map(|(h, _)| h + 1)
            .unwrap_or(ASERT_PHASE_HEIGHT);
        validate_mining_shares(&shares, next_height).map_err(|e| e.to_string())?;
        let is_enabled = {
            let mut cfg = self.config.write().unwrap_or_else(|e| e.into_inner());
            cfg.mining_shares = shares;
            cfg.enabled
        };
        if is_enabled {
            self.refresh_templates(true);
        }
        Ok(())
    }

    /// Retrieve the current active template for `puzzle_kind`, refreshing on-demand if needed.
    pub fn active_template(&self, puzzle_kind: PuzzleKind) -> Option<Arc<BlockTemplate>> {
        let existing = {
            let cache = self.templates.read().unwrap_or_else(|e| e.into_inner());
            match puzzle_kind {
                PuzzleKind::Zk => cache.active_zk.clone(),
                PuzzleKind::Ai => cache.active_ai.clone(),
            }
        };
        if existing.is_some() {
            return existing;
        }
        self.refresh_templates(false);
        let cache = self.templates.read().unwrap_or_else(|e| e.into_inner());
        match puzzle_kind {
            PuzzleKind::Zk => cache.active_zk.clone(),
            PuzzleKind::Ai => cache.active_ai.clone(),
        }
    }

    /// Snapshot currently active raw kernel effects `(head_atom, effect_jam)` when mining is enabled.
    pub fn active_effects(&self) -> Vec<(Vec<u8>, Vec<u8>)> {
        let cfg = self.config();
        if !cfg.enabled || cfg.mining_shares.is_empty() {
            return Vec::new();
        }
        let (zk_tpl, ai_tpl) = {
            let cache = self.templates.read().unwrap_or_else(|e| e.into_inner());
            (cache.active_zk.clone(), cache.active_ai.clone())
        };
        let mut out = Vec::with_capacity(2);
        if cfg.enable_zk {
            if let Some(tpl) = zk_tpl {
                if let Ok(jam_bytes) = encode_zk_mine_effect(&tpl) {
                    out.push((b"mine-zk".to_vec(), jam_bytes));
                }
            }
        }
        if cfg.enable_ai {
            if let Some(tpl) = ai_tpl {
                if let Ok(jam_bytes) = encode_ai_mine_effect(&tpl) {
                    out.push((b"mine-ai".to_vec(), jam_bytes));
                }
            }
        }
        out
    }

    pub fn subscribe_effects(&self) -> broadcast::Receiver<(Vec<u8>, Vec<u8>)> {
        self.effect_tx.subscribe()
    }

    pub fn subscribe_templates(&self) -> broadcast::Receiver<Arc<BlockTemplate>> {
        self.template_tx.subscribe()
    }

    /// Rebuild active ZK and AI templates from the current canonical tip + mempool.
    ///
    /// When `force == false`, skips re-emitting an unchanged template for the same parent tip,
    /// tx set, and coinbase shares (preventing duplicate emissions when both `submit_solved_pow`
    /// and the asynchronous ExEx notification run for the same block commit).
    pub fn refresh_templates(&self, force: bool) {
        let cfg = self.config();
        if !cfg.enabled || cfg.mining_shares.is_empty() {
            let mut cache = self.templates.write().unwrap_or_else(|e| e.into_inner());
            cache.active_zk = None;
            cache.active_ai = None;
            cache.last_zk_candidate_ids.clear();
            cache.last_ai_candidate_ids.clear();
            return;
        }

        let tip_hash = match self.store.tip() {
            Ok(Some((_, hash))) => hash,
            Ok(None) => return,
            Err(e) => {
                warn!(error = %e, "failed reading chain tip while refreshing mining templates");
                return;
            }
        };

        let now_secs = current_nockchain_secs();

        if cfg.enable_zk {
            let selection = self.mempool.select_candidate_txs(MAX_BLOCK_SIZE_BITS);
            let candidate_txs: Vec<CandidateTxInput> = selection
                .txs
                .into_iter()
                .map(|e| CandidateTxInput {
                    tx_id: e.tx_id,
                    fee: e.fee,
                    size_bits: e.size_bits,
                    raw_jam: e.raw_jam_bytes,
                })
                .collect();
            let candidate_ids: Vec<Digest> = candidate_txs.iter().map(|c| c.tx_id).collect();
            let should_build = if force {
                true
            } else {
                let cache = self.templates.read().unwrap_or_else(|e| e.into_inner());
                !template_matches_parent_and_candidates(
                    cache.active_zk.as_deref(),
                    &cache.last_zk_candidate_ids,
                    tip_hash,
                    &candidate_ids,
                )
            };
            if should_build {
                // Mempool entries already passed full Schnorr witness verification on admission;
                // use `build_template_preverified` to avoid stalling block template rebuilds.
                match CandidateBlockBuilder::build_template_preverified(
                    &self.store,
                    &cfg,
                    PuzzleKind::Zk,
                    now_secs,
                    &candidate_txs,
                ) {
                    Ok(tpl) => {
                        let effect_res = encode_zk_mine_effect(&tpl);
                        let arc_tpl = Arc::new(tpl);
                        let should_emit = {
                            let mut cache =
                                self.templates.write().unwrap_or_else(|e| e.into_inner());
                            let tip_still_current = self
                                .store
                                .tip()
                                .ok()
                                .flatten()
                                .is_some_and(|(_, h)| h == tip_hash);
                            if !tip_still_current
                                || (!force
                                    && template_matches_parent_and_candidates(
                                        cache.active_zk.as_deref(),
                                        &cache.last_zk_candidate_ids,
                                        tip_hash,
                                        &candidate_ids,
                                    ))
                            {
                                false
                            } else {
                                cache.active_zk = Some(Arc::clone(&arc_tpl));
                                cache.last_zk_candidate_ids = candidate_ids;
                                cache.push_recent(Arc::clone(&arc_tpl));
                                true
                            }
                        };
                        if should_emit {
                            if let Ok(eff_jam) = effect_res {
                                let _ = self.effect_tx.send((b"mine-zk".to_vec(), eff_jam));
                            }
                            let _ = self.template_tx.send(arc_tpl);
                        }
                    }
                    Err(e) => {
                        let mut cache = self.templates.write().unwrap_or_else(|e| e.into_inner());
                        cache.active_zk = None;
                        cache.last_zk_candidate_ids.clear();
                        debug!(error = %e, "could not build ZK block template");
                    }
                }
            }
        }

        if cfg.enable_ai {
            let ai_budget_bits =
                MAX_BLOCK_SIZE_BITS.saturating_sub(AI_POW_TEMPLATE_PROOF_RESERVE_BITS);
            let selection = self.mempool.select_candidate_txs(ai_budget_bits);
            let candidate_txs: Vec<CandidateTxInput> = selection
                .txs
                .into_iter()
                .map(|e| CandidateTxInput {
                    tx_id: e.tx_id,
                    fee: e.fee,
                    size_bits: e.size_bits,
                    raw_jam: e.raw_jam_bytes,
                })
                .collect();
            let candidate_ids: Vec<Digest> = candidate_txs.iter().map(|c| c.tx_id).collect();
            let should_build = if force {
                true
            } else {
                let cache = self.templates.read().unwrap_or_else(|e| e.into_inner());
                !template_matches_parent_and_candidates(
                    cache.active_ai.as_deref(),
                    &cache.last_ai_candidate_ids,
                    tip_hash,
                    &candidate_ids,
                )
            };
            if should_build {
                match CandidateBlockBuilder::build_template_preverified(
                    &self.store,
                    &cfg,
                    PuzzleKind::Ai,
                    now_secs,
                    &candidate_txs,
                ) {
                    Ok(tpl) => {
                        let effect_res = encode_ai_mine_effect(&tpl);
                        let arc_tpl = Arc::new(tpl);
                        let should_emit = {
                            let mut cache =
                                self.templates.write().unwrap_or_else(|e| e.into_inner());
                            let tip_still_current = self
                                .store
                                .tip()
                                .ok()
                                .flatten()
                                .is_some_and(|(_, h)| h == tip_hash);
                            if !tip_still_current
                                || (!force
                                    && template_matches_parent_and_candidates(
                                        cache.active_ai.as_deref(),
                                        &cache.last_ai_candidate_ids,
                                        tip_hash,
                                        &candidate_ids,
                                    ))
                            {
                                false
                            } else {
                                cache.active_ai = Some(Arc::clone(&arc_tpl));
                                cache.last_ai_candidate_ids = candidate_ids;
                                cache.push_recent(Arc::clone(&arc_tpl));
                                true
                            }
                        };
                        if should_emit {
                            if let Ok(eff_jam) = effect_res {
                                let _ = self.effect_tx.send((b"mine-ai".to_vec(), eff_jam));
                            }
                            let _ = self.template_tx.send(arc_tpl);
                        }
                    }
                    Err(e) => {
                        debug!(error = %e, "could not build AI block template");
                        let mut cache = self.templates.write().unwrap_or_else(|e| e.into_inner());
                        cache.active_ai = None;
                        cache.last_ai_candidate_ids.clear();
                    }
                }
            }
        }
    }

    /// Assemble, validate (through full [`BlockValidator`], NEVER bypassing consensus!),
    /// atomically commit to [`NockrStore`], evict mined txs from [`Mempool`], invoke the
    /// P2P broadcast hook, and immediately emit fresh `height + 1` templates!
    pub async fn submit_solved_pow(
        self: &Arc<Self>,
        block_commitment: Option<Digest>,
        ai_pow_commit_32: Option<[u8; 32]>,
        puzzle_kind: PuzzleKind,
        pow_jam: Vec<u8>,
    ) -> Result<(Digest, u64), String> {
        let Ok(submit_permit) = Arc::clone(&self.mining_submit_semaphore).try_acquire_owned()
        else {
            return Err("too many concurrent solved-block submissions; retry shortly".into());
        };

        let tpl = {
            let cache = self.templates.read().unwrap_or_else(|e| e.into_inner());
            cache.find(block_commitment, ai_pow_commit_32, puzzle_kind)
        }
        .ok_or_else(|| {
            format!("no matching active or recent {puzzle_kind:?} block template for submitted PoW")
        })?;

        // Stage 1: Block assembly + stateless cryptographic validation (full ZK/AI STARK PoW + txs)
        // offloaded onto `spawn_blocking` BEFORE acquiring `commit_lock` so P2P sync/gossip is
        // never stalled during PoW verification!
        let validator_pre = Arc::clone(&self.validator);
        let prevalidated =
            tokio::task::spawn_blocking(move || -> Result<_, String> {
                let (_assembled_page, full_header_jam, txs_jam) =
                    assemble_solved_block(&tpl, pow_jam)
                        .map_err(|e| format!("assemble block failed: {e}"))?;
                let prevalidated = validator_pre
                    .prevalidate_block_stateless(full_header_jam, None, txs_jam)
                    .map_err(|e| format!("consensus validation rejected solved block: {e}"))?;
                Ok(prevalidated)
            })
            .await
            .map_err(|e| format!("block prevalidation worker panicked/cancelled: {e}"))??;

        // Stage 2: Execute the critical commit -> mempool eviction -> P2P broadcast -> template
        // refresh inside an un-cancellable `tokio::spawn` task so that even if a 30s gRPC request
        // timeout cancels the outer RPC future while `commit_lock` was contended, a locally
        // committed mined block ALWAYS completes mempool eviction, broadcast, and template refresh!
        let coord = Arc::clone(self);
        let commit_task = tokio::spawn(async move {
            let _submit_permit = submit_permit;
            let commit_lock = coord.current_commit_lock();
            let commit_guard = commit_lock.lock().await;

            let store = Arc::clone(&coord.store);
            let validator = Arc::clone(&coord.validator);
            let mempool = Arc::clone(&coord.mempool);
            let (
                committed_hash,
                committed_height,
                committed_tx_ids,
                compact_header_jam,
                raw_pow_jam,
                canonical_txs_jam,
                evicted,
                reorged_from_height,
            ) = tokio::task::spawn_blocking(move || -> Result<_, String> {
                let current_tip = store
                    .tip()
                    .map_err(|e| format!("failed to read canonical tip: {e}"))?;
                let is_direct_tip_extension = match current_tip {
                    None => prevalidated.page.height == 0,
                    Some((tip_h, tip_hash)) => {
                        prevalidated.page.height == tip_h.saturating_add(1)
                            && prevalidated.page.parent == tip_hash
                    }
                };

                if is_direct_tip_extension {
                    let validated = validator
                        .finalize_prevalidated_block(&store, prevalidated, false)
                        .map_err(|e| format!("consensus validation rejected solved block: {e}"))?;
                    let hash = validated.page.digest;
                    let height = validated.page.height;
                    let tx_ids = validated.page.tx_ids.clone();
                    let spent = validated.bundle.spent_names.clone();
                    let header_jam = validated.bundle.raw_header_jam.clone();
                    let pow_jam = validated.bundle.raw_pow_jam.clone();
                    let canon_txs: Vec<Vec<u8>> = validated
                        .bundle
                        .raw_txs
                        .iter()
                        .map(|(_, b)| b.clone())
                        .collect();
                    store
                        .commit_block(validated.bundle)
                        .map_err(|e| format!("atomic block commit failed: {e}"))?;
                    let evicted = mempool.on_block_committed_at_height(&tx_ids, &spent, height);
                    return Ok((
                        hash,
                        height,
                        tx_ids,
                        header_jam,
                        pow_jam,
                        canon_txs,
                        evicted,
                        None,
                    ));
                }

                // Competing-sibling reorg path: post-Logos ZK blocks carry ~2.33x the
                // work of AI blocks, so if a lighter peer block won the race at `H` (or ahead of
                // our template's parent `parent_h`), atomically reorg onto our strictly heavier
                // locally-mined block instead of throwing away a winning PoW solution.
                if let (Some((tip_h, _)), Some(parent_h)) =
                    (current_tip, prevalidated.page.height.checked_sub(1))
                {
                    if parent_h < tip_h {
                        let parent_hdr = store
                            .get_header_by_height(parent_h)
                            .map_err(|e| format!("failed to read parent header: {e}"))?;
                        let tip_hdr = store
                            .get_header_by_height(tip_h)
                            .map_err(|e| format!("failed to read tip header: {e}"))?;
                        if let (Some(p_hdr), Some(t_hdr)) = (parent_hdr, tip_hdr) {
                            if p_hdr.digest == prevalidated.page.parent {
                                if prevalidated.page.accumulated_work.0 <= t_hdr.accumulated_work.0
                                {
                                    return Err(format!(
                                        "solved block at height {} does not exceed canonical tip work at height {}",
                                        prevalidated.page.height, tip_h
                                    ));
                                }
                                let mut validated_branch = validator
                                    .validate_competing_branch_against_ancestor(
                                        &store,
                                        parent_h,
                                        vec![prevalidated],
                                    )
                                    .map_err(|e| {
                                        format!("consensus validation rejected solved sibling block: {e}")
                                    })?;
                                let validated = validated_branch.pop().ok_or_else(|| {
                                    "validated competing branch unexpectedly empty".to_string()
                                })?;
                                if validated.page.accumulated_work.0 <= t_hdr.accumulated_work.0 {
                                    return Err(format!(
                                        "solved block at height {} does not exceed canonical tip work at height {}",
                                        validated.page.height, tip_h
                                    ));
                                }

                                let mut reverted_created_names = Vec::new();
                                {
                                    let snap = store.read_snapshot().map_err(|e| {
                                        format!("failed to open pre-reorg snapshot: {e}")
                                    })?;
                                    for h in parent_h.saturating_add(1)..=tip_h {
                                        if let Some(undo) = snap.get_undo_block(h).map_err(|e| {
                                            format!("failed to read undo block at height {h}: {e}")
                                        })? {
                                            reverted_created_names.extend(undo.created_names);
                                        }
                                    }
                                }
                                let hash = validated.page.digest;
                                let height = validated.page.height;
                                let tx_ids = validated.page.tx_ids.clone();
                                let committed_set: std::collections::HashSet<Digest> =
                                    tx_ids.iter().copied().collect();
                                let mut reverted_raw_txs = Vec::new();
                                for h in parent_h.saturating_add(1)..=tip_h {
                                    if let Some((_, _, _, Some(txs))) = store
                                        .read_canonical_block_parts(h, false, false, true)
                                        .map_err(|e| {
                                            format!("failed to read reverted txs at height {h}: {e}")
                                        })?
                                    {
                                        // Skip txs already included in our winning sibling.
                                        reverted_raw_txs.extend(txs.into_iter().filter_map(
                                            |(tid, raw)| {
                                                if committed_set.contains(&tid) {
                                                    None
                                                } else {
                                                    Some(raw)
                                                }
                                            },
                                        ));
                                    }
                                }
                                let spent = validated.bundle.spent_names.clone();
                                let header_jam = validated.bundle.raw_header_jam.clone();
                                let pow_jam = validated.bundle.raw_pow_jam.clone();
                                let canon_txs: Vec<Vec<u8>> = validated
                                    .bundle
                                    .raw_txs
                                    .iter()
                                    .map(|(_, b)| b.clone())
                                    .collect();
                                store
                                    .apply_reorg(parent_h, vec![validated.bundle])
                                    .map_err(|e| {
                                        format!("atomic heavier-sibling reorg failed: {e}")
                                    })?;

                                let evicted = mempool.on_reorg(
                                    &reverted_created_names,
                                    &tx_ids,
                                    &spent,
                                    height,
                                    &store,
                                );
                                for raw_tx in reverted_raw_txs {
                                    let _ =
                                        mempool.admit_raw_tx_at_tip(raw_tx, &store, height.saturating_add(1));
                                }
                                return Ok((
                                    hash,
                                    height,
                                    tx_ids,
                                    header_jam,
                                    pow_jam,
                                    canon_txs,
                                    evicted,
                                    Some(tip_h),
                                ));
                            }
                        }
                    }
                }

                // Fallback to standard `finalize_prevalidated_block` for canonical error reporting
                // (e.g., stale parent not on canonical chain or missing genesis).
                let validated = validator
                    .finalize_prevalidated_block(&store, prevalidated, false)
                    .map_err(|e| format!("consensus validation rejected solved block: {e}"))?;
                let hash = validated.page.digest;
                let height = validated.page.height;
                let tx_ids = validated.page.tx_ids.clone();
                let spent = validated.bundle.spent_names.clone();
                let header_jam = validated.bundle.raw_header_jam.clone();
                let pow_jam = validated.bundle.raw_pow_jam.clone();
                let canon_txs: Vec<Vec<u8>> = validated
                    .bundle
                    .raw_txs
                    .iter()
                    .map(|(_, b)| b.clone())
                    .collect();
                store
                    .commit_block(validated.bundle)
                    .map_err(|e| format!("atomic block commit failed: {e}"))?;
                let evicted = mempool.on_block_committed_at_height(&tx_ids, &spent, height);
                Ok((
                    hash,
                    height,
                    tx_ids,
                    header_jam,
                    pow_jam,
                    canon_txs,
                    evicted,
                    None,
                ))
            })
            .await
            .map_err(|e| format!("block validation worker panicked/cancelled: {e}"))??;

            // Mempool eviction/reconciliation already completed inside the blocking task BEFORE
            // releasing `commit_guard` and BEFORE refreshing templates so fresh templates never
            // contain just-mined or invalidated txs!
            drop(commit_guard);

            if let Some(old_tip_h) = reorged_from_height {
                warn!(
                    old_height = old_tip_h,
                    height = committed_height,
                    block_hash = %committed_hash.to_base58(),
                    puzzle = ?puzzle_kind,
                    tx_count = committed_tx_ids.len(),
                    evicted_mempool_txs = evicted,
                    "heavier locally-mined sibling block atomically reorged canonical chain"
                );
            } else {
                info!(
                    height = committed_height,
                    block_hash = %committed_hash.to_base58(),
                    puzzle = ?puzzle_kind,
                    tx_count = committed_tx_ids.len(),
                    evicted_mempool_txs = evicted,
                    "mined block validated and committed to canonical chain"
                );
            }

            if let Some(hook) = &coord.broadcast_hook {
                hook(compact_header_jam, raw_pow_jam, canonical_txs_jam);
            }

            // Immediately advance templates to `height + 1` on a blocking worker.
            let coord_refresh = Arc::clone(&coord);
            let _ = tokio::task::spawn_blocking(move || {
                coord_refresh.refresh_templates(false);
            })
            .await;

            Ok::<(Digest, u64), String>((committed_hash, committed_height))
        });

        commit_task
            .await
            .map_err(|e| format!("mined block commit task panicked/cancelled: {e}"))?
    }
}

fn template_matches_parent_and_candidates(
    tpl: Option<&BlockTemplate>,
    last_candidate_ids: &[Digest],
    tip_hash: Digest,
    candidate_ids: &[Digest],
) -> bool {
    let Some(t) = tpl else {
        return false;
    };
    t.page.parent == tip_hash && last_candidate_ids == candidate_ids
}

/// Convert wall-clock Unix time into Nockchain `@da` seconds.
pub fn current_nockchain_secs() -> u64 {
    let unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    unix.saturating_add(URBIT_EPOCH_UNIX_OFFSET_SECS)
}

/// Convert a [`BlockTemplate`] into the typed `nockr.v3.BlockTemplateResponse`.
pub(crate) fn template_to_v3_response(
    tpl: &BlockTemplate,
) -> Result<pb_v3::BlockTemplateResponse, String> {
    let effect_jam = match tpl.puzzle_kind {
        PuzzleKind::Zk => encode_zk_mine_effect(tpl),
        PuzzleKind::Ai => encode_ai_mine_effect(tpl),
    }
    .map_err(|e| e.to_string())?;
    let header_without_pow_jam = tpl
        .page
        .encode_header_without_pow_jam()
        .map_err(|e| e.to_string())?;
    let puzzle_kind = match tpl.puzzle_kind {
        PuzzleKind::Zk => pb_v3::MiningPuzzleKind::Zk as i32,
        PuzzleKind::Ai => pb_v3::MiningPuzzleKind::Ai as i32,
    };
    Ok(pb_v3::BlockTemplateResponse {
        puzzle_kind,
        height: tpl.page.height,
        parent_hash_b58: tpl.page.parent.to_base58(),
        block_commitment_b58: tpl.block_commitment.to_base58(),
        ai_pow_commit_hex: hex::encode(tpl.ai_pow_commit_32),
        target_hex: hex::encode(tpl.page.target.0.to_bytes_be()),
        timestamp: tpl.page.timestamp,
        total_fees: tpl.total_fees,
        tx_count: tpl.txs.len() as u32,
        effect_jam,
        header_without_pow_jam,
    })
}

// =========================================================================
// nockchain.private.v1.NockAppService (Drop-In Private gRPC Server on :5555)
// =========================================================================

pub struct NockAppServiceImpl {
    store: Arc<NockrStore>,
    mempool: Option<Arc<Mempool>>,
    mining: Option<Arc<MiningCoordinator>>,
    auth: PrivateGrpcAuth,
    stream_subscribers: Arc<Semaphore>,
    poke_decode_semaphore: Arc<Semaphore>,
}

impl NockAppServiceImpl {
    pub fn new(store: Arc<NockrStore>, mining: Option<Arc<MiningCoordinator>>) -> Self {
        Self {
            store,
            mempool: None,
            mining,
            auth: PrivateGrpcAuth::default(),
            stream_subscribers: Arc::new(Semaphore::new(MAX_PRIVATE_STREAM_SUBSCRIBERS)),
            poke_decode_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_PRIVATE_POKE_DECODES)),
        }
    }

    pub fn with_auth_and_limits(
        store: Arc<NockrStore>,
        mempool: Option<Arc<Mempool>>,
        mining: Option<Arc<MiningCoordinator>>,
        auth: PrivateGrpcAuth,
        stream_subscribers: Arc<Semaphore>,
    ) -> Self {
        Self {
            store,
            mempool,
            mining,
            auth,
            stream_subscribers,
            poke_decode_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_PRIVATE_POKE_DECODES)),
        }
    }
}

fn load_page_noun_at_height(
    store: &NockrStore,
    arena: &mut NounArena,
    height: u64,
) -> Result<Option<NounId>, String> {
    let Some((_hdr, Some(hdr_jam), pow_jam, _txs)) = store
        .read_canonical_block_parts(height, true, true, false)
        .map_err(|e| e.to_string())?
    else {
        return Ok(None);
    };
    let page = Page::decode_jam(&hdr_jam).map_err(|e| e.to_string())?;
    let page_noun =
        encode_page_noun(arena, &page, pow_jam.as_deref()).map_err(|e| e.to_string())?;
    Ok(Some(page_noun))
}

fn handle_peek_blocking(
    store: &NockrStore,
    mempool: Option<&Mempool>,
    mining: Option<&MiningCoordinator>,
    path_jam: &[u8],
) -> Result<Vec<u8>, (pb_v1::ErrorCode, String)> {
    let mut path_arena = NounArena::new();
    let path_root = cue_with_budget(&mut path_arena, path_jam, CueBudget::CONTROL_FRAME, true)
        .map_err(|e| {
            (
                pb_v1::ErrorCode::InvalidRequest,
                format!("invalid peek path jam: {e}"),
            )
        })?;
    let segments = path_arena.as_list(path_root, 16).map_err(|e| {
        (
            pb_v1::ErrorCode::InvalidRequest,
            format!("peek path must be a list: {e}"),
        )
    })?;
    if segments.is_empty() {
        return Err((pb_v1::ErrorCode::InvalidRequest, "empty peek path".into()));
    }
    let head_bytes = path_arena.as_atom_bytes_le(segments[0]).map_err(|e| {
        (
            pb_v1::ErrorCode::InvalidRequest,
            format!("peek head must be atom: {e}"),
        )
    })?;

    let mut out_arena = NounArena::new();
    let result_noun = match head_bytes.as_slice() {
        b"heaviest-block" if segments.len() == 1 => {
            let tip = store
                .tip()
                .map_err(|e| (pb_v1::ErrorCode::InternalError, e.to_string()))?;
            match tip {
                None => scry_none(&mut out_arena),
                Some((height, _)) => {
                    match load_page_noun_at_height(store, &mut out_arena, height)
                        .map_err(|e| (pb_v1::ErrorCode::InternalError, e))?
                    {
                        Some(page_n) => scry_some(&mut out_arena, page_n),
                        None => scry_none(&mut out_arena),
                    }
                }
            }
        }
        b"heavy" if segments.len() == 1 => {
            // `^- (unit (unit (unit block-id)))`: `[0 [0 0]]` if empty, `[0 [0 [0 digest]]]` if tip.
            let tip = store
                .tip()
                .map_err(|e| (pb_v1::ErrorCode::InternalError, e.to_string()))?;
            let inner = match tip {
                None => out_arena.atom_u64(0),
                Some((_, digest)) => {
                    let d_n = out_arena.encode_digest(&digest);
                    let zero = out_arena.atom_u64(0);
                    out_arena.cell(zero, d_n)
                }
            };
            scry_some(&mut out_arena, inner)
        }
        b"heaviest-chain" if segments.len() == 1 => {
            let tip = store
                .tip()
                .map_err(|e| (pb_v1::ErrorCode::InternalError, e.to_string()))?;
            match tip {
                None => scry_none(&mut out_arena),
                Some((height, digest)) => {
                    let h_n = out_arena.atom_u64(height);
                    let d_n = out_arena.encode_digest(&digest);
                    let pair = out_arena.cell(h_n, d_n);
                    scry_some(&mut out_arena, pair)
                }
            }
        }
        b"heavy-n" if segments.len() == 2 => {
            let height = path_arena.as_u64(segments[1]).map_err(|e| {
                (
                    pb_v1::ErrorCode::InvalidRequest,
                    format!("invalid height atom in %heavy-n: {e}"),
                )
            })?;
            match load_page_noun_at_height(store, &mut out_arena, height)
                .map_err(|e| (pb_v1::ErrorCode::InternalError, e))?
            {
                Some(page_n) => scry_some(&mut out_arena, page_n),
                None => scry_none(&mut out_arena),
            }
        }
        b"block" if segments.len() == 2 => {
            // Accept both Hoon `[%block bid_b58 ~]` AND `[%block height_u64 ~]`.
            let maybe_height = {
                let arg_bytes = path_arena.as_atom_bytes_le(segments[1]).map_err(|e| {
                    (
                        pb_v1::ErrorCode::InvalidRequest,
                        format!("invalid %block argument: {e}"),
                    )
                })?;
                if let Ok(s) = std::str::from_utf8(&arg_bytes) {
                    if let Ok(bid) = Digest::from_base58(s) {
                        store
                            .get_height_by_hash(&bid)
                            .map_err(|e| (pb_v1::ErrorCode::InternalError, e.to_string()))?
                    } else {
                        path_arena.as_u64(segments[1]).ok()
                    }
                } else {
                    path_arena.as_u64(segments[1]).ok()
                }
            };
            match maybe_height {
                None => scry_none(&mut out_arena),
                Some(height) => {
                    match load_page_noun_at_height(store, &mut out_arena, height)
                        .map_err(|e| (pb_v1::ErrorCode::InternalError, e))?
                    {
                        Some(page_n) => scry_some(&mut out_arena, page_n),
                        None => scry_none(&mut out_arena),
                    }
                }
            }
        }
        b"mining-pubkeys" if segments.len() == 1 => {
            let shares = mining
                .map(|m| m.config().mining_shares)
                .unwrap_or_default();
            let mut entries = Vec::with_capacity(shares.len());
            for (pkh, _weight) in shares {
                let m_n = out_arena.atom_u64(1);
                let pk_cord = out_arena.cord(&pkh.to_base58());
                let pks_list = out_arena.list(&[pk_cord]);
                entries.push(out_arena.cell(m_n, pks_list));
            }
            let list_n = out_arena.list(&entries);
            scry_some(&mut out_arena, list_n)
        }
        b"tx-accepted" if segments.len() == 2 => {
            let tid_bytes = path_arena.as_atom_bytes_le(segments[1]).map_err(|e| {
                (
                    pb_v1::ErrorCode::InvalidRequest,
                    format!("invalid %tx-accepted arg: {e}"),
                )
            })?;
            let tid_str = std::str::from_utf8(&tid_bytes).map_err(|_| {
                (
                    pb_v1::ErrorCode::InvalidRequest,
                    "tx-accepted id must be UTF-8".into(),
                )
            })?;
            let tid = Digest::from_base58(tid_str).map_err(|e| {
                (
                    pb_v1::ErrorCode::InvalidRequest,
                    format!("invalid base58 tx id: {e}"),
                )
            })?;
            let in_mempool = mempool.is_some_and(|m| m.contains(&tid))
                || mining.is_some_and(|m| m.mempool.contains(&tid));
            let found = in_mempool
                || store
                    .get_tx_location(&tid)
                    .map_err(|e| (pb_v1::ErrorCode::InternalError, e.to_string()))?
                    .is_some();
            let flag = out_arena.atom_u64(if found { 0 } else { 1 });
            scry_some(&mut out_arena, flag)
        }
        b"mainnet" if segments.len() == 1 => {
            let yes = out_arena.atom_u64(0);
            scry_some(&mut out_arena, yes)
        }
        _ => {
            return Err((
                pb_v1::ErrorCode::PeekFailed,
                format!(
                    "unsupported peek path: /{}",
                    String::from_utf8_lossy(&head_bytes)
                ),
            ));
        }
    };

    jam(&out_arena, result_noun)
        .map(|o| o.bytes)
        .map_err(|e| (pb_v1::ErrorCode::InternalError, format!("jam encode failed: {e}")))
}

/// Hoon scry `[~ ~ data]` = `[0 [0 data]]`.
fn scry_some(arena: &mut NounArena, data: NounId) -> NounId {
    let z1 = arena.atom_u64(0);
    let inner = arena.cell(z1, data);
    let z0 = arena.atom_u64(0);
    arena.cell(z0, inner)
}

/// Hoon scry `[~ ~]` = `[0 0]` (valid path, no value present).
fn scry_none(arena: &mut NounArena) -> NounId {
    let z0 = arena.atom_u64(0);
    let z1 = arena.atom_u64(0);
    arena.cell(z0, z1)
}

fn head_matches_filter(head: &[u8], filter: &[Vec<u8>]) -> bool {
    filter.is_empty() || filter.iter().any(|f| f.as_slice() == head)
}

#[tonic::async_trait]
impl pb_priv::nock_app_service_server::NockAppService for NockAppServiceImpl {
    async fn peek(
        &self,
        request: Request<pb_priv::PeekRequest>,
    ) -> Result<Response<pb_priv::PeekResponse>, Status> {
        let role = self.auth.authorize(request.metadata()).map_err(|s| *s)?;
        if role == AuthRole::Miner {
            return Err(Status::permission_denied(
                "miner token is not authorized for Peek",
            ));
        }
        let req = request.into_inner();
        debug!(pid = req.pid, path_len = req.path.len(), "private gRPC Peek");
        let store = Arc::clone(&self.store);
        let mempool = self.mempool.clone();
        let mining = self.mining.clone();
        let path = req.path;
        let res = tokio::task::spawn_blocking(move || {
            handle_peek_blocking(&store, mempool.as_deref(), mining.as_deref(), &path)
        })
        .await
        .map_err(|e| Status::internal(format!("peek worker failed: {e}")))?;

        match res {
            Ok(data) => Ok(Response::new(pb_priv::PeekResponse {
                result: Some(pb_priv::peek_response::Result::Data(data)),
            })),
            Err((code, msg)) => Ok(Response::new(pb_priv::PeekResponse {
                result: Some(pb_priv::peek_response::Result::Error(error_status(
                    code, msg,
                ))),
            })),
        }
    }

    async fn poke(
        &self,
        request: Request<pb_priv::PokeRequest>,
    ) -> Result<Response<pb_priv::PokeResponse>, Status> {
        let role = self.auth.authorize(request.metadata()).map_err(|s| *s)?;
        if role == AuthRole::BridgeReader {
            return Err(Status::permission_denied(
                "bridge reader token is not authorized for Poke",
            ));
        }
        let req = request.into_inner();
        debug!(pid = req.pid, payload_len = req.payload.len(), "private gRPC Poke");

        if req.wire.is_none() {
            return Ok(Response::new(pb_priv::PokeResponse {
                result: Some(pb_priv::poke_response::Result::Error(error_status(
                    pb_v1::ErrorCode::InvalidRequest,
                    "Wire is required",
                ))),
            }));
        }

        let Some(mining) = self.mining.clone() else {
            return Ok(Response::new(pb_priv::PokeResponse {
                result: Some(pb_priv::poke_response::Result::Error(error_status(
                    pb_v1::ErrorCode::PokeFailed,
                    "mining coordinator is not configured on this node",
                ))),
            }));
        };

        let Ok(decode_permit) = Arc::clone(&self.poke_decode_semaphore).try_acquire_owned() else {
            return Ok(Response::new(pb_priv::PokeResponse {
                result: Some(pb_priv::poke_response::Result::Error(error_status(
                    pb_v1::ErrorCode::PokeFailed,
                    "too many concurrent private poke decodes; retry shortly",
                ))),
            }));
        };
        let payload = req.payload;
        let poke = match tokio::task::spawn_blocking(move || {
            let _permit = decode_permit;
            decode_miner_poke(&payload).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| Status::internal(format!("poke decode worker failed: {e}")))?
        {
            Ok(p) => p,
            Err(e) => {
                return Ok(Response::new(pb_priv::PokeResponse {
                    result: Some(pb_priv::poke_response::Result::Error(error_status(
                        pb_v1::ErrorCode::PokeFailed,
                        format!("invalid miner poke payload: {e}"),
                    ))),
                }));
            }
        };

        match poke {
            MinerPoke::EnableMining(enabled) => {
                if role == AuthRole::Miner {
                    return Err(Status::permission_denied(
                        "miner token is not authorized for %enable-mining admin poke",
                    ));
                }
                tokio::task::spawn_blocking(move || mining.set_mining_enabled(enabled))
                    .await
                    .map_err(|e| Status::internal(format!("enable-mining worker failed: {e}")))?;
                Ok(Response::new(pb_priv::PokeResponse {
                    result: Some(pb_priv::poke_response::Result::Acknowledged(true)),
                }))
            }
            MinerPoke::SetMiningShares(shares) => {
                if role == AuthRole::Miner {
                    return Err(Status::permission_denied(
                        "miner token is not authorized for %set-mining-key* admin poke",
                    ));
                }
                let res =
                    tokio::task::spawn_blocking(move || mining.set_mining_shares(shares))
                        .await
                        .map_err(|e| {
                            Status::internal(format!("set-mining-shares worker failed: {e}"))
                        })?;
                match res {
                    Ok(()) => Ok(Response::new(pb_priv::PokeResponse {
                        result: Some(pb_priv::poke_response::Result::Acknowledged(true)),
                    })),
                    Err(msg) => Ok(Response::new(pb_priv::PokeResponse {
                        result: Some(pb_priv::poke_response::Result::Error(error_status(
                            pb_v1::ErrorCode::InvalidRequest,
                            msg,
                        ))),
                    })),
                }
            }
            MinerPoke::SubmitZkPow {
                block_commitment,
                pow_jam,
                ..
            } => {
                match mining
                    .submit_solved_pow(Some(block_commitment), None, PuzzleKind::Zk, pow_jam)
                    .await
                {
                    Ok(_) => Ok(Response::new(pb_priv::PokeResponse {
                        result: Some(pb_priv::poke_response::Result::Acknowledged(true)),
                    })),
                    Err(msg) => Ok(Response::new(pb_priv::PokeResponse {
                        result: Some(pb_priv::poke_response::Result::Error(error_status(
                            pb_v1::ErrorCode::PokeFailed,
                            msg,
                        ))),
                    })),
                }
            }
            MinerPoke::SubmitAiPow {
                block_commitment,
                ai_pow_commit_32,
                pow_jam,
                ..
            } => {
                match mining
                    .submit_solved_pow(block_commitment, ai_pow_commit_32, PuzzleKind::Ai, pow_jam)
                    .await
                {
                    Ok(_) => Ok(Response::new(pb_priv::PokeResponse {
                        result: Some(pb_priv::poke_response::Result::Acknowledged(true)),
                    })),
                    Err(msg) => Ok(Response::new(pb_priv::PokeResponse {
                        result: Some(pb_priv::poke_response::Result::Error(error_status(
                            pb_v1::ErrorCode::PokeFailed,
                            msg,
                        ))),
                    })),
                }
            }
        }
    }

    type WatchEffectsStream =
        Pin<Box<dyn Stream<Item = Result<pb_priv::EffectMessage, Status>> + Send + 'static>>;

    async fn watch_effects(
        &self,
        request: Request<pb_priv::WatchEffectsRequest>,
    ) -> Result<Response<Self::WatchEffectsStream>, Status> {
        let role = self.auth.authorize(request.metadata()).map_err(|s| *s)?;
        if role == AuthRole::BridgeReader {
            return Err(Status::permission_denied(
                "bridge reader token is not authorized for WatchEffects",
            ));
        }
        let req = request.into_inner();
        if role == AuthRole::Miner
            && (req.pid != 1
                || req.head_filter.is_empty()
                || !req
                    .head_filter
                    .iter()
                    .all(|h| h.as_slice() == b"mine-zk" || h.as_slice() == b"mine-ai"))
        {
            return Err(Status::permission_denied(
                "miner token WatchEffects requires pid=1 and mine-zk/mine-ai head_filter",
            ));
        }
        let Some(mining) = &self.mining else {
            return Err(Status::failed_precondition(
                "mining coordinator is not configured on this node",
            ));
        };
        let Ok(sub_permit) = Arc::clone(&self.stream_subscribers).try_acquire_owned() else {
            return Err(Status::resource_exhausted(format!(
                "maximum concurrent private stream subscribers ({MAX_PRIVATE_STREAM_SUBSCRIBERS}) reached"
            )));
        };

        debug!(
            pid = req.pid,
            filters = req.head_filter.len(),
            "private gRPC WatchEffects subscribed"
        );

        // Subscribe BEFORE snapshotting active effects to eliminate startup races.
        let mut rx = mining.subscribe_effects();
        let head_filter = req.head_filter;
        let mining_init = Arc::clone(mining);
        let filter_init = head_filter.clone();
        let initial_effects: Vec<(Vec<u8>, Vec<u8>)> = tokio::task::spawn_blocking(move || {
            mining_init
                .active_effects()
                .into_iter()
                .filter(|(head, _)| head_matches_filter(head, &filter_init))
                .collect()
        })
        .await
        .map_err(|e| Status::internal(format!("watch_effects worker failed: {e}")))?;

        let (tx, stream_rx) = mpsc::channel::<Result<pb_priv::EffectMessage, Status>>(64);
        tokio::spawn(async move {
            let _sub_permit = sub_permit;
            for (_head, effect_jam) in initial_effects {
                if tx
                    .send(Ok(pb_priv::EffectMessage { effect: effect_jam }))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            loop {
                tokio::select! {
                    _ = tx.closed() => break,
                    msg = rx.recv() => {
                        match msg {
                            Ok((head, effect_jam)) => {
                                if !head_matches_filter(&head, &head_filter) {
                                    continue;
                                }
                                if tx
                                    .send(Ok(pb_priv::EffectMessage { effect: effect_jam }))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                let _ = tx
                                    .send(Err(Status::data_loss(format!(
                                        "WatchEffects client lagged by {skipped} effects; reconnect required"
                                    ))))
                                    .await;
                                break;
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }
            }
        });

        Ok(Response::new(Box::pin(ReceiverStream::new(stream_rx))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_ct_eq_bytes_handles_lengths_and_trailing_zeros() {
        assert!(ct_eq_bytes(b"", b""));
        assert!(ct_eq_bytes(b"secret-token-123", b"secret-token-123"));
        assert!(!ct_eq_bytes(b"secret-token-123", b"secret-token-124"));
        assert!(!ct_eq_bytes(b"short", b"much-longer-token-value"));
        // Canonical length framing must distinguish trailing NUL bytes!
        assert!(!ct_eq_bytes(b"token", b"token\0"));
        assert!(!ct_eq_bytes(b"", b"\0"));
    }
}
