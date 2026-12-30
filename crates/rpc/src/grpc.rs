//! Lock-free MVCC gRPC v2 (`nockchain.public.v2.*`) + enhanced streaming v3 (`nockr.v3.*`)
//! service implementations.
//!
//! Every read RPC acquires a lock-free `libmdbx` MVCC snapshot, never contending with
//! block validation, P2P sync, or mempool writes.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::Stream;
use nockr_mempool::{Mempool, MempoolError};
use nockr_p2p::P2pHandle;
use nockr_primitives::block::{Page, PuzzleKind};
use nockr_primitives::cheetah::CheetahPoint;
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{Note, NoteName, RawTx, ValidatedTxV1};
use nockr_storage::{ExExNotification, NockrStore};
use tokio::sync::{broadcast, mpsc, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::convert::{
    bignum_to_pb, coinbase_split_to_pb, digest_from_pb, digest_to_pb, error_status,
    pb_raw_tx_v2_to_canonical_jam, stored_utxo_to_balance_entry,
};
use crate::private_grpc::{template_to_v3_response, AuthRole, MiningCoordinator, PrivateGrpcAuth};
use crate::proto::nockchain::common::v1 as pb_v1;
use crate::proto::nockchain::common::v2 as pb_v2;
use crate::proto::nockchain::public::v2 as pb_pub;
use crate::proto::nockr::v3 as pb_v3;

/// Maximum items returned per paginated RPC request.
const MAX_PAGE_ITEMS: usize = 500;
const DEFAULT_PAGE_ITEMS: usize = 100;

/// Byte budget limits for `WalletGetBalance` pages so large `note_data` payloads never breach
/// default 4 MiB gRPC client decoding ceilings.
const DEFAULT_BALANCE_PAGE_MAX_BYTES: usize = 2 * 1024 * 1024;
const HARD_CAP_BALANCE_PAGE_MAX_BYTES: usize = 3 * 1024 * 1024;

/// Strict caps for `BatchGetBalances` so a single call cannot force unbounded MDBX scans.
const MAX_BATCH_ADDRESSES: usize = 64;
const MAX_NOTES_PER_BATCH_ADDR: usize = 1_000;

/// Maximum concurrent CPU-bound tx admissions over gRPC so floods never starve async readers.
const MAX_CONCURRENT_TX_ADMISSIONS: usize = 16;

/// Maximum concurrent public gRPC blocking DB read operations across all public gRPC services.
/// Total worst-case concurrent readers: `public_grpc(64) + http(64) + p2p_cpu(16) = 144 < max_readers(256)`.
pub const MAX_CONCURRENT_PUBLIC_GRPC_READS: usize = 64;

const READ_CONCURRENCY_EXHAUSTED_MSG: &str = "server read concurrency limit reached";

/// Maximum concurrent PUBLIC streaming gRPC subscribers (`SubscribeBlocks` on `:5556`).
pub(crate) const MAX_STREAM_SUBSCRIBERS: usize = 128;

/// Maximum concurrent PRIVATE streaming gRPC subscribers (`WatchEffects`, `SubscribeBlockTemplates`,
/// and private `SubscribeBlocks` on `:5555`), completely isolated from public `:5556`.
pub(crate) const MAX_PRIVATE_STREAM_SUBSCRIBERS: usize = 64;

/// Shared backend state for all gRPC and HTTP handlers.
#[derive(Clone)]
pub struct RpcContext {
    pub store: Arc<NockrStore>,
    pub mempool: Arc<Mempool>,
    pub p2p: Option<P2pHandle>,
}

fn tx_admit_semaphore() -> &'static Arc<Semaphore> {
    static SEM: std::sync::OnceLock<Arc<Semaphore>> = std::sync::OnceLock::new();
    SEM.get_or_init(|| Arc::new(Semaphore::new(MAX_CONCURRENT_TX_ADMISSIONS)))
}

fn try_acquire_read_permit(sem: &Arc<Semaphore>) -> Result<OwnedSemaphorePermit, Box<Status>> {
    Arc::clone(sem)
        .try_acquire_owned()
        .map_err(|_| Box::new(Status::resource_exhausted(READ_CONCURRENCY_EXHAUSTED_MSG)))
}

fn try_acquire_optional_read_permit(
    sem: Option<&Arc<Semaphore>>,
) -> Result<Option<OwnedSemaphorePermit>, Box<Status>> {
    match sem {
        Some(s) => try_acquire_read_permit(s).map(Some),
        None => Ok(None),
    }
}

// =========================================================================
// 1. nockchain.public.v2.NockchainService
// =========================================================================

pub struct NockchainServiceImpl {
    ctx: RpcContext,
    read_concurrency: Arc<Semaphore>,
}

impl NockchainServiceImpl {
    pub fn new(ctx: RpcContext) -> Self {
        Self::with_read_concurrency(
            ctx,
            Arc::new(Semaphore::new(MAX_CONCURRENT_PUBLIC_GRPC_READS)),
        )
    }

    pub fn with_read_concurrency(ctx: RpcContext, read_concurrency: Arc<Semaphore>) -> Self {
        Self {
            ctx,
            read_concurrency,
        }
    }
}

#[tonic::async_trait]
impl pb_pub::nockchain_service_server::NockchainService for NockchainServiceImpl {
    async fn wallet_get_balance(
        &self,
        request: Request<pb_pub::WalletGetBalanceRequest>,
    ) -> Result<Response<pb_pub::WalletGetBalanceResponse>, Status> {
        let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
        let req = request.into_inner();
        let store = Arc::clone(&self.ctx.store);

        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_pub::WalletGetBalanceResponse, Box<Status>> {
                let _permit = permit;
                enum BalanceSelector {
                    FirstName(Digest),
                    V0Pubkey(CheetahPoint),
                }
                let selector = match req.selector {
                    Some(pb_pub::wallet_get_balance_request::Selector::FirstName(h)) => {
                        match Digest::from_base58(&h.hash) {
                            Ok(d) => BalanceSelector::FirstName(d),
                            Err(e) => {
                                return Ok(pb_pub::WalletGetBalanceResponse {
                                    result: Some(
                                        pb_pub::wallet_get_balance_response::Result::Error(
                                            error_status(
                                                pb_v1::ErrorCode::InvalidRequest,
                                                format!("invalid base58 first_name: {e}"),
                                            ),
                                        ),
                                    ),
                                });
                            }
                        }
                    }
                    Some(pb_pub::wallet_get_balance_request::Selector::Address(addr)) => {
                        // Upstream `inner.hoon:1010-1033` + `server.rs:1115`: `Selector::Address`
                        // queries live v0 notes owned by a base58 Cheetah Schnorr pubkey
                        // (`m == 1 || len(pubkeys) == 1`). It never hashes a pubkey to a PKH.
                        match CheetahPoint::from_base58(&addr.key) {
                            Ok(pt) => BalanceSelector::V0Pubkey(pt),
                            Err(e) => {
                                return Ok(pb_pub::WalletGetBalanceResponse {
                                    result: Some(
                                        pb_pub::wallet_get_balance_response::Result::Error(
                                            error_status(
                                                pb_v1::ErrorCode::InvalidRequest,
                                                format!("invalid base58 pubkey address: {e}"),
                                            ),
                                        ),
                                    ),
                                });
                            }
                        }
                    }
                    None => {
                        return Ok(pb_pub::WalletGetBalanceResponse {
                            result: Some(pb_pub::wallet_get_balance_response::Result::Error(
                                error_status(pb_v1::ErrorCode::InvalidRequest, "missing selector"),
                            )),
                        });
                    }
                };

                let page_req = req.page.unwrap_or_default();
                let limit = if page_req.client_page_items_limit == 0 {
                    DEFAULT_PAGE_ITEMS
                } else {
                    (page_req.client_page_items_limit as usize).min(MAX_PAGE_ITEMS)
                };
                let effective_max_bytes = if page_req.max_bytes == 0 {
                    DEFAULT_BALANCE_PAGE_MAX_BYTES
                } else {
                    (page_req.max_bytes as usize).min(HARD_CAP_BALANCE_PAGE_MAX_BYTES)
                };

                // Single consistent lock-free MVCC snapshot for tip + prefix UTXO scan!
                let snap = store
                    .read_snapshot()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                let tip = snap
                    .tip()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                let (mut utxos, is_pubkey_query) = match selector {
                    BalanceSelector::FirstName(first_name) => {
                        let cursor = if page_req.page_token.is_empty() {
                            None
                        } else {
                            match Digest::from_base58(&page_req.page_token) {
                                Ok(d) => Some(d),
                                Err(e) => {
                                    return Ok(pb_pub::WalletGetBalanceResponse {
                                        result: Some(
                                            pb_pub::wallet_get_balance_response::Result::Error(
                                                error_status(
                                                    pb_v1::ErrorCode::InvalidRequest,
                                                    format!("invalid page_token: {e}"),
                                                ),
                                            ),
                                        ),
                                    });
                                }
                            }
                        };
                        let rows = snap
                            .get_utxos_by_first_name(&first_name, limit + 1, cursor.as_ref())
                            .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                        (rows, false)
                    }
                    BalanceSelector::V0Pubkey(pubkey) => {
                        let cursor = if page_req.page_token.is_empty() {
                            None
                        } else {
                            let parsed =
                                page_req
                                    .page_token
                                    .split_once(':')
                                    .and_then(|(first_b58, last_b58)| {
                                        Some(NoteName {
                                            first: Digest::from_base58(first_b58).ok()?,
                                            last: Digest::from_base58(last_b58).ok()?,
                                        })
                                    });
                            match parsed {
                                Some(name) => Some(name),
                                None => {
                                    return Ok(pb_pub::WalletGetBalanceResponse {
                                        result: Some(
                                            pb_pub::wallet_get_balance_response::Result::Error(
                                                error_status(
                                                    pb_v1::ErrorCode::InvalidRequest,
                                                    "invalid page_token for address selector",
                                                ),
                                            ),
                                        ),
                                    });
                                }
                            }
                        };
                        let rows = snap
                            .get_v0_utxos_by_pubkey(&pubkey, limit + 1, cursor.as_ref())
                            .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                        (rows, true)
                    }
                };

                let more_after_limit = utxos.len() > limit;
                if more_after_limit {
                    utxos.truncate(limit);
                }

                // Enforce `page.max_bytes` using exact protobuf encoded length, always admitting at
                // least one note so a single large note cannot stall forward pagination.
                let mut notes = Vec::with_capacity(utxos.len());
                let mut acc_bytes: usize = 256;
                let mut truncated_by_bytes = false;
                let mut last_included_idx: Option<usize> = None;
                for (idx, u) in utxos.iter().enumerate() {
                    let entry = stored_utxo_to_balance_entry(u);
                    let entry_bytes = prost::Message::encoded_len(&entry).saturating_add(4);
                    if !notes.is_empty()
                        && acc_bytes.saturating_add(entry_bytes) > effective_max_bytes
                    {
                        truncated_by_bytes = true;
                        break;
                    }
                    acc_bytes = acc_bytes.saturating_add(entry_bytes);
                    notes.push(entry);
                    last_included_idx = Some(idx);
                }

                let has_more = more_after_limit || truncated_by_bytes;
                let next_page_token = if has_more {
                    last_included_idx
                        .and_then(|i| utxos.get(i))
                        .map(|u| {
                            if is_pubkey_query {
                                format!("{}:{}", u.name.first.to_base58(), u.name.last.to_base58())
                            } else {
                                u.name.last.to_base58()
                            }
                        })
                        .unwrap_or_default()
                } else {
                    String::new()
                };

                let (height, block_id) = match tip {
                    Some((h, d)) => (
                        Some(pb_v1::BlockHeight { value: h }),
                        Some(digest_to_pb(d)),
                    ),
                    None => (Some(pb_v1::BlockHeight { value: 0 }), None),
                };

                Ok(pb_pub::WalletGetBalanceResponse {
                    result: Some(pb_pub::wallet_get_balance_response::Result::Balance(
                        pb_v2::Balance {
                            notes,
                            height,
                            block_id,
                            page: Some(pb_v1::PageResponse { next_page_token }),
                        },
                    )),
                })
            },
        )
        .await
        .map_err(|e| Status::internal(format!("wallet balance worker error: {e}")))?
        .map_err(|s| *s)?;

        Ok(Response::new(resp))
    }

    async fn wallet_send_transaction(
        &self,
        request: Request<pb_pub::WalletSendTransactionRequest>,
    ) -> Result<Response<pb_pub::WalletSendTransactionResponse>, Status> {
        // Acquire bounded admission semaphore BEFORE decoding protobuf / jamming / validating!
        let Ok(permit) = Arc::clone(tx_admit_semaphore()).try_acquire_owned() else {
            return Ok(Response::new(pb_pub::WalletSendTransactionResponse {
                result: Some(pb_pub::wallet_send_transaction_response::Result::Error(
                    error_status(
                        pb_v1::ErrorCode::PokeFailed,
                        "mempool admission saturated; retry shortly",
                    ),
                )),
            }));
        };

        let req = request.into_inner();
        let Some(raw_tx_pb) = req.raw_tx else {
            return Ok(Response::new(pb_pub::WalletSendTransactionResponse {
                result: Some(pb_pub::wallet_send_transaction_response::Result::Error(
                    error_status(pb_v1::ErrorCode::InvalidRequest, "missing raw_tx"),
                )),
            }));
        };
        let req_tx_id = req.tx_id;
        let mempool = Arc::clone(&self.ctx.mempool);
        let store = Arc::clone(&self.ctx.store);

        let admit_outcome = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let (tx_id, jam_bytes) = match pb_raw_tx_v2_to_canonical_jam(&raw_tx_pb) {
                Ok(v) => v,
                Err(msg) => return Err((pb_v1::ErrorCode::InvalidRequest, msg)),
            };
            if let Some(req_id_pb) = &req_tx_id {
                match digest_from_pb(req_id_pb) {
                    Ok(declared) if declared == tx_id => {}
                    _ => {
                        return Err((
                            pb_v1::ErrorCode::InvalidRequest,
                            "request tx_id does not match raw_tx.id".to_string(),
                        ));
                    }
                }
            }
            match mempool.admit_raw_tx_at_tip(jam_bytes, &store, 198_700) {
                Ok(entry) => Ok(Some(entry)),
                // Match `nockchain` `SendTxCooldown`: idempotent resubmission returns Ack
                // without re-broadcasting duplicate gossip.
                Err(MempoolError::AlreadyKnown(_)) => Ok(None),
                Err(e) => Err((pb_v1::ErrorCode::PokeFailed, e.to_string())),
            }
        })
        .await
        .map_err(|e| Status::internal(format!("tx admission worker error: {e}")))?;

        match admit_outcome {
            Ok(maybe_entry) => {
                // Dispatch P2P tx broadcast asynchronously so slow peers NEVER block the gRPC reply!
                if let (Some(p2p), Some(entry)) = (self.ctx.p2p.clone(), maybe_entry) {
                    let tx_id = entry.tx_id;
                    let raw_jam = entry.raw_jam_bytes;
                    tokio::spawn(async move {
                        let _ = p2p.broadcast_tx(tx_id, raw_jam).await;
                    });
                }
                Ok(Response::new(pb_pub::WalletSendTransactionResponse {
                    result: Some(pb_pub::wallet_send_transaction_response::Result::Ack(
                        pb_v1::Acknowledged {},
                    )),
                }))
            }
            Err((code, msg)) => Ok(Response::new(pb_pub::WalletSendTransactionResponse {
                result: Some(pb_pub::wallet_send_transaction_response::Result::Error(
                    error_status(code, msg),
                )),
            })),
        }
    }

    async fn transaction_accepted(
        &self,
        request: Request<pb_pub::TransactionAcceptedRequest>,
    ) -> Result<Response<pb_pub::TransactionAcceptedResponse>, Status> {
        let Some(tx_id_pb) = request.into_inner().tx_id else {
            return Ok(Response::new(pb_pub::TransactionAcceptedResponse {
                result: Some(pb_pub::transaction_accepted_response::Result::Error(
                    error_status(pb_v1::ErrorCode::InvalidRequest, "missing tx_id"),
                )),
            }));
        };
        let tx_id = match Digest::from_base58(&tx_id_pb.hash) {
            Ok(d) => d,
            Err(e) => {
                return Ok(Response::new(pb_pub::TransactionAcceptedResponse {
                    result: Some(pb_pub::transaction_accepted_response::Result::Error(
                        error_status(
                            pb_v1::ErrorCode::InvalidRequest,
                            format!("invalid base58 tx_id: {e}"),
                        ),
                    )),
                }));
            }
        };
        let accepted = if self.ctx.mempool.contains(&tx_id) {
            true
        } else {
            let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
            let store = Arc::clone(&self.ctx.store);
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                store.get_tx_location(&tx_id)
            })
            .await
            .map_err(|e| Status::internal(format!("tx accepted worker error: {e}")))?
            .map_err(|e| Status::internal(e.to_string()))?
            .is_some()
        };

        Ok(Response::new(pb_pub::TransactionAcceptedResponse {
            result: Some(pb_pub::transaction_accepted_response::Result::Accepted(
                accepted,
            )),
        }))
    }
}

// =========================================================================
// 2. nockchain.public.v2.NockchainBlockService
// =========================================================================

/// Bounded decoded `TransactionDetails` cache capacity (reorg-safe via `(tx_id, block_hash)` key).
const TX_DETAILS_CACHE_CAP: usize = 512;

pub struct NockchainBlockServiceImpl {
    ctx: RpcContext,
    tx_details_cache: Arc<RwLock<HashMap<(Digest, Digest), pb_pub::TransactionDetails>>>,
    read_concurrency: Arc<Semaphore>,
}

impl NockchainBlockServiceImpl {
    pub fn new(ctx: RpcContext) -> Self {
        Self::with_read_concurrency(
            ctx,
            Arc::new(Semaphore::new(MAX_CONCURRENT_PUBLIC_GRPC_READS)),
        )
    }

    pub fn with_read_concurrency(ctx: RpcContext, read_concurrency: Arc<Semaphore>) -> Self {
        Self {
            ctx,
            tx_details_cache: Arc::new(RwLock::new(HashMap::new())),
            read_concurrency,
        }
    }
}

#[tonic::async_trait]
impl pb_pub::nockchain_block_service_server::NockchainBlockService for NockchainBlockServiceImpl {
    async fn get_blocks(
        &self,
        request: Request<pb_pub::GetBlocksRequest>,
    ) -> Result<Response<pb_pub::GetBlocksResponse>, Status> {
        let page_req = request.into_inner().page.unwrap_or_default();
        let limit = if page_req.client_page_items_limit == 0 {
            50
        } else {
            (page_req.client_page_items_limit as usize).min(MAX_PAGE_ITEMS)
        };
        let cursor_height: Option<u64> = if page_req.page_token.is_empty() {
            None
        } else {
            let trimmed = page_req
                .page_token
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            Some(
                u64::from_str_radix(trimmed, 16)
                    .map_err(|_| Status::invalid_argument("invalid hex height page_token"))?,
            )
        };

        let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
        let store = Arc::clone(&self.ctx.store);
        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_pub::GetBlocksResponse, Box<Status>> {
                let _permit = permit;
                let snap = store
                    .read_snapshot()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                let Some((current_height, _)) = snap
                    .tip()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?
                else {
                    return Ok(pb_pub::GetBlocksResponse {
                        result: Some(pb_pub::get_blocks_response::Result::Blocks(
                            pb_pub::BlocksData {
                                blocks: vec![],
                                current_height: 0,
                                page: Some(pb_v1::PageResponse {
                                    next_page_token: String::new(),
                                }),
                            },
                        )),
                    });
                };

                // Match `nockchain` `GetBlocks`: descending from tip (or hex cursor height).
                let start_hi = cursor_height
                    .map(|h| h.min(current_height))
                    .unwrap_or(current_height);
                let range_lo = start_hi.saturating_sub((limit as u64).saturating_sub(1));
                let mut headers = snap
                    .get_headers_range(range_lo, limit)
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                headers.retain(|h| h.height <= start_hi);
                headers.reverse();

                let next_page_token = match headers.last().and_then(|h| h.height.checked_sub(1)) {
                    Some(next_h)
                        if snap
                            .get_header_by_height(next_h)
                            .map_err(|e| Box::new(Status::internal(e.to_string())))?
                            .is_some() =>
                    {
                        format!("{next_h:x}")
                    }
                    _ => String::new(),
                };

                let mut blocks = Vec::with_capacity(headers.len());
                for hdr in headers {
                    // Fast path: read `tx_ids` straight from MDBX `StoredHeader` (zero disk I/O, zero Zstd!).
                    let tx_ids = if !hdr.tx_ids.is_empty() || hdr.tx_count == 0 {
                        hdr.tx_ids
                            .iter()
                            .map(|id| pb_v1::Base58Hash {
                                hash: id.to_base58(),
                            })
                            .collect()
                    } else {
                        store
                            .get_block_txs_jam(hdr.height)
                            .ok()
                            .flatten()
                            .unwrap_or_default()
                            .into_iter()
                            .map(|(id, _)| pb_v1::Base58Hash {
                                hash: id.to_base58(),
                            })
                            .collect()
                    };
                    blocks.push(pb_pub::BlockEntry {
                        block_id: Some(digest_to_pb(hdr.digest)),
                        height: hdr.height,
                        parent: Some(digest_to_pb(hdr.parent)),
                        timestamp: hdr.timestamp,
                        tx_ids,
                    });
                }

                Ok(pb_pub::GetBlocksResponse {
                    result: Some(pb_pub::get_blocks_response::Result::Blocks(
                        pb_pub::BlocksData {
                            blocks,
                            current_height,
                            page: Some(pb_v1::PageResponse { next_page_token }),
                        },
                    )),
                })
            },
        )
        .await
        .map_err(|e| Status::internal(format!("get_blocks worker error: {e}")))?
        .map_err(|s| *s)?;

        Ok(Response::new(resp))
    }

    async fn get_block_details(
        &self,
        request: Request<pb_pub::GetBlockDetailsRequest>,
    ) -> Result<Response<pb_pub::GetBlockDetailsResponse>, Status> {
        let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
        let selector = request.into_inner().selector;
        let store = Arc::clone(&self.ctx.store);
        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_pub::GetBlockDetailsResponse, Box<Status>> {
                let _permit = permit;
                let (hdr, raw_hdr_jam, raw_pow_jam) = match selector {
                    Some(pb_pub::get_block_details_request::Selector::Height(h)) => {
                        let Some((hdr, Some(raw_hdr_jam), raw_pow_jam, _raw_txs)) = store
                            .read_canonical_block_parts(h, true, true, false)
                            .map_err(|e| Box::new(Status::internal(e.to_string())))?
                        else {
                            return Err(Box::new(Status::not_found("block not found")));
                        };
                        (hdr, raw_hdr_jam, raw_pow_jam)
                    }
                    Some(pb_pub::get_block_details_request::Selector::BlockId(b58)) => {
                        let d = Digest::from_base58(&b58.hash)
                            .map_err(|e| Box::new(Status::invalid_argument(e.to_string())))?;
                        // Verify canonical membership atomically in the same MVCC snapshot so
                        // orphaned/reorged-out headers are NEVER mixed with canonical StaticFiles!
                        let height = {
                            let snap = store
                                .read_snapshot()
                                .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                            match snap
                                .get_header_by_hash(&d)
                                .map_err(|e| Box::new(Status::internal(e.to_string())))?
                            {
                                Some(hdr) => {
                                    let canonical_h = snap
                                        .get_height_by_hash(&d)
                                        .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                                    if canonical_h != Some(hdr.height) {
                                        return Err(Box::new(Status::not_found(
                                            "block is not on the canonical chain",
                                        )));
                                    }
                                    hdr.height
                                }
                                None => {
                                    return Err(Box::new(Status::not_found("block not found")));
                                }
                            }
                        };

                        // Read canonical header + static header/pow blobs atomically under a
                        // single `reorg_rw_gate.read()` guard and verify the digest still matches.
                        let Some((canon_hdr, Some(raw_hdr_jam), raw_pow_jam, _raw_txs)) = store
                            .read_canonical_block_parts(height, true, true, false)
                            .map_err(|e| Box::new(Status::internal(e.to_string())))?
                        else {
                            return Err(Box::new(Status::not_found(
                                "block is not on the canonical chain",
                            )));
                        };
                        if canon_hdr.digest != d {
                            return Err(Box::new(Status::not_found(
                                "block is not on the canonical chain",
                            )));
                        }
                        (canon_hdr, raw_hdr_jam, raw_pow_jam)
                    }
                    None => {
                        return Err(Box::new(Status::invalid_argument("missing block selector")));
                    }
                };

                let len = raw_hdr_jam.len() as u64;
                let mut arena = NounArena::new();
                let (tx_ids, coinbase_pb, raw_page_bytes) = if let Ok(root) =
                    cue_with_budget(&mut arena, &raw_hdr_jam, CueBudget::DEFAULT_WIRE, true)
                {
                    if let Ok(page) = Page::decode_noun(&arena, root) {
                        let ids = page
                            .tx_ids
                            .iter()
                            .map(|d| pb_v1::Base58Hash {
                                hash: d.to_base58(),
                            })
                            .collect();
                        let cb = Some(coinbase_split_to_pb(&page.coinbase));
                        (ids, cb, Some(len))
                    } else {
                        (vec![], None, Some(len))
                    }
                } else {
                    (vec![], None, Some(len))
                };

                let msg_raw: Vec<u8> = hdr
                    .msg
                    .iter()
                    .flat_map(|v| (*v as u32).to_le_bytes())
                    .collect();
                let msg_decoded = String::from_utf8(msg_raw.clone()).unwrap_or_default();

                let has_pow = raw_pow_jam.is_some();
                let details = pb_pub::BlockDetails {
                    block_id: Some(digest_to_pb(hdr.digest)),
                    height: hdr.height,
                    parent: Some(digest_to_pb(hdr.parent)),
                    pow: Some(pb_pub::ProofOfWork {
                        present: has_pow,
                        raw_proof: raw_pow_jam,
                    }),
                    timestamp: hdr.timestamp,
                    epoch_counter: hdr.epoch_counter,
                    target: Some(bignum_to_pb(&hdr.target)),
                    accumulated_work: Some(bignum_to_pb(&hdr.accumulated_work)),
                    tx_ids,
                    coinbase: coinbase_pb,
                    msg: Some(pb_pub::PageMsg {
                        raw: msg_raw,
                        decoded: msg_decoded,
                    }),
                    tx_count: hdr.tx_count,
                    has_pow,
                    version: hdr.version,
                    raw_page_bytes,
                };

                Ok(pb_pub::GetBlockDetailsResponse {
                    result: Some(pb_pub::get_block_details_response::Result::Details(details)),
                })
            },
        )
        .await
        .map_err(|e| Status::internal(format!("block details worker error: {e}")))?
        .map_err(|s| *s)?;

        Ok(Response::new(resp))
    }

    async fn get_transaction_block(
        &self,
        request: Request<pb_pub::GetTransactionBlockRequest>,
    ) -> Result<Response<pb_pub::GetTransactionBlockResponse>, Status> {
        let Some(tx_id_pb) = request.into_inner().tx_id else {
            return Err(Status::invalid_argument("missing tx_id"));
        };
        let tx_id = Digest::from_base58(&tx_id_pb.hash)
            .map_err(|e| Status::invalid_argument(e.to_string()))?;

        let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
        let store = Arc::clone(&self.ctx.store);
        let mempool = Arc::clone(&self.ctx.mempool);
        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_pub::GetTransactionBlockResponse, Box<Status>> {
                let _permit = permit;
                let snap = store
                    .read_snapshot()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                if let Some(loc) = snap
                    .get_tx_location(&tx_id)
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?
                {
                    if let Some(hdr) = snap
                        .get_header_by_height(loc.height)
                        .map_err(|e| Box::new(Status::internal(e.to_string())))?
                    {
                        return Ok(pb_pub::GetTransactionBlockResponse {
                            result: Some(pb_pub::get_transaction_block_response::Result::Block(
                                pb_pub::TransactionBlockData {
                                    block_id: Some(digest_to_pb(hdr.digest)),
                                    height: hdr.height,
                                    parent: Some(digest_to_pb(hdr.parent)),
                                    timestamp: hdr.timestamp,
                                },
                            )),
                        });
                    }
                }

                if mempool.contains(&tx_id) {
                    return Ok(pb_pub::GetTransactionBlockResponse {
                        result: Some(pb_pub::get_transaction_block_response::Result::Pending(
                            pb_pub::TransactionPending {},
                        )),
                    });
                }

                Err(Box::new(Status::not_found("transaction not found")))
            },
        )
        .await
        .map_err(|e| Status::internal(format!("tx block worker error: {e}")))?
        .map_err(|s| *s)?;

        Ok(Response::new(resp))
    }

    async fn get_transaction_details(
        &self,
        request: Request<pb_pub::GetTransactionDetailsRequest>,
    ) -> Result<Response<pb_pub::GetTransactionDetailsResponse>, Status> {
        let Some(tx_id_pb) = request.into_inner().tx_id else {
            return Err(Status::invalid_argument("missing tx_id"));
        };
        let tx_id = Digest::from_base58(&tx_id_pb.hash)
            .map_err(|e| Status::invalid_argument(e.to_string()))?;

        let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
        let store = Arc::clone(&self.ctx.store);
        let mempool = Arc::clone(&self.ctx.mempool);
        let cache = Arc::clone(&self.tx_details_cache);

        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_pub::GetTransactionDetailsResponse, Box<Status>> {
                let _permit = permit;
                if let Some(loc) = store
                    .get_tx_location(&tx_id)
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?
                {
                    let cache_key = (tx_id, loc.block_hash);
                    if let Ok(guard) = cache.read() {
                        if let Some(cached) = guard.get(&cache_key) {
                            return Ok(pb_pub::GetTransactionDetailsResponse {
                                result: Some(
                                    pb_pub::get_transaction_details_response::Result::Details(
                                        cached.clone(),
                                    ),
                                ),
                            });
                        }
                    }

                    let Some((loc2, tx_bytes)) = store
                        .get_tx_by_id(&tx_id)
                        .map_err(|e| Box::new(Status::internal(e.to_string())))?
                    else {
                        return Err(Box::new(Status::not_found("transaction payload pruned")));
                    };
                    let cache_key2 = (tx_id, loc2.block_hash);
                    if loc2.block_hash != loc.block_hash {
                        if let Ok(guard) = cache.read() {
                            if let Some(cached) = guard.get(&cache_key2) {
                                return Ok(pb_pub::GetTransactionDetailsResponse {
                                    result: Some(
                                        pb_pub::get_transaction_details_response::Result::Details(
                                            cached.clone(),
                                        ),
                                    ),
                                });
                            }
                        }
                    }
                    let hdr = store
                        .get_header_by_hash(&loc2.block_hash)
                        .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                    let size_bytes = tx_bytes.len() as u64;

                    let mut arena = NounArena::new();
                    let root =
                        cue_with_budget(&mut arena, &tx_bytes, CueBudget::CONSENSUS_TX, true)
                            .map_err(|e| {
                                Box::new(Status::internal(format!("stored tx cue failed: {e}")))
                            })?;
                    let raw_tx = if nockr_primitives::tx::is_validated_tx_v1_wrapper(&arena, root) {
                        let (v1, _) = ValidatedTxV1::decode_raw_only(&arena, root).map_err(|e| {
                            Box::new(Status::internal(format!(
                                "stored wrapped tx decode failed: {e}"
                            )))
                        })?;
                        RawTx::V1(v1)
                    } else {
                        RawTx::decode_noun(&arena, root).map_err(|e| {
                            Box::new(Status::internal(format!("stored tx decode failed: {e}")))
                        })?
                    };

                    let fee = raw_tx.total_fee().unwrap_or(0);
                    let version = raw_tx.version() as u64;
                    let mut inputs = Vec::new();
                    let mut outputs = Vec::new();
                    let mut total_output = 0u64;

                    match &raw_tx {
                        RawTx::V1(v1) => {
                            for (name, spend) in &v1.spends {
                                let spend_out: u64 = spend
                                    .seeds()
                                    .iter()
                                    .fold(0u64, |a, s| a.saturating_add(s.gift));
                                inputs.push(pb_pub::TransactionInput {
                                    note_name_b58: format!("{}:{}", name.first, name.last),
                                    amount: Some(pb_v1::Nicks {
                                        value: spend_out.saturating_add(spend.fee()),
                                    }),
                                    source_tx_id: String::new(),
                                    coinbase: false,
                                });
                            }
                            if let Ok(built) = v1.build_outputs(loc2.height) {
                                for out in built {
                                    total_output = total_output.saturating_add(out.assets);
                                    outputs.push(pb_pub::TransactionOutput {
                                        note_name_b58: format!(
                                            "{}:{}",
                                            out.name.first, out.name.last
                                        ),
                                        amount_required: Some(
                                            pb_pub::transaction_output::AmountRequired::Amount(
                                                pb_v1::Nicks { value: out.assets },
                                            ),
                                        ),
                                        lock_summary: out.name.first.to_base58(),
                                    });
                                }
                            }
                        }
                        RawTx::V0(v0) => {
                            for (name, note, _) in &v0.inputs {
                                inputs.push(pb_pub::TransactionInput {
                                    note_name_b58: format!("{}:{}", name.first, name.last),
                                    amount: Some(pb_v1::Nicks { value: note.assets }),
                                    source_tx_id: String::new(),
                                    coinbase: note.source.is_coinbase,
                                });
                            }
                            if let Ok(built) = v0.build_outputs(loc2.height) {
                                for out in built {
                                    total_output = total_output.saturating_add(out.assets);
                                    outputs.push(pb_pub::TransactionOutput {
                                        note_name_b58: format!(
                                            "{}:{}",
                                            out.name.first, out.name.last
                                        ),
                                        amount_required: Some(
                                            pb_pub::transaction_output::AmountRequired::Amount(
                                                pb_v1::Nicks { value: out.assets },
                                            ),
                                        ),
                                        lock_summary: out.name.first.to_base58(),
                                    });
                                }
                            }
                        }
                    }

                    let has_header = hdr.is_some();
                    let details = pb_pub::TransactionDetails {
                        tx_id: tx_id.to_base58(),
                        block_id: Some(digest_to_pb(loc2.block_hash)),
                        height: loc2.height,
                        timestamp: hdr.as_ref().map(|h| h.timestamp).unwrap_or(0),
                        version,
                        size_bytes,
                        total_input: Some(pb_v1::Nicks {
                            value: total_output.saturating_add(fee),
                        }),
                        total_output_required: Some(
                            pb_pub::transaction_details::TotalOutputRequired::TotalOutput(
                                pb_v1::Nicks {
                                    value: total_output,
                                },
                            ),
                        ),
                        fee_required: Some(pb_pub::transaction_details::FeeRequired::Fee(
                            pb_v1::Nicks { value: fee },
                        )),
                        inputs,
                        outputs,
                        parent: hdr.map(|h| digest_to_pb(h.parent)),
                    };
                    if has_header {
                        if let Ok(mut guard) = cache.write() {
                            if guard.len() >= TX_DETAILS_CACHE_CAP {
                                guard.clear();
                            }
                            guard.insert(cache_key2, details.clone());
                        }
                    }
                    return Ok(pb_pub::GetTransactionDetailsResponse {
                        result: Some(pb_pub::get_transaction_details_response::Result::Details(
                            details,
                        )),
                    });
                }

                if mempool.contains(&tx_id) {
                    return Ok(pb_pub::GetTransactionDetailsResponse {
                        result: Some(pb_pub::get_transaction_details_response::Result::Pending(
                            pb_pub::TransactionPending {},
                        )),
                    });
                }

                Err(Box::new(Status::not_found("transaction not found")))
            },
        )
        .await
        .map_err(|e| Status::internal(format!("tx details worker error: {e}")))?
        .map_err(|s| *s)?;

        Ok(Response::new(resp))
    }
}

// =========================================================================
// 3. nockchain.public.v2.NockchainMetricsService
// =========================================================================

pub struct NockchainMetricsServiceImpl {
    ctx: RpcContext,
    read_concurrency: Arc<Semaphore>,
}

impl NockchainMetricsServiceImpl {
    pub fn new(ctx: RpcContext) -> Self {
        Self::with_read_concurrency(
            ctx,
            Arc::new(Semaphore::new(MAX_CONCURRENT_PUBLIC_GRPC_READS)),
        )
    }

    pub fn with_read_concurrency(ctx: RpcContext, read_concurrency: Arc<Semaphore>) -> Self {
        Self {
            ctx,
            read_concurrency,
        }
    }
}

#[tonic::async_trait]
impl pb_pub::nockchain_metrics_service_server::NockchainMetricsService
    for NockchainMetricsServiceImpl
{
    async fn get_explorer_metrics(
        &self,
        _request: Request<pb_pub::GetExplorerMetricsRequest>,
    ) -> Result<Response<pb_pub::GetExplorerMetricsResponse>, Status> {
        let permit = try_acquire_read_permit(&self.read_concurrency).map_err(|s| *s)?;
        let store = Arc::clone(&self.ctx.store);
        let st = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            store.stats()
        })
        .await
        .map_err(|e| Status::internal(format!("explorer metrics worker error: {e}")))?
        .map_err(|e| Status::internal(e.to_string()))?;
        let tip_h = st.tip_height.unwrap_or(0);
        let metrics = pb_pub::ExplorerMetrics {
            cache_height: tip_h,
            heaviest_height: tip_h,
            cache_lowest_height: st.pruned_below_height,
            cache_span: st.canonical_header_count,
            cache_coverage_ratio: 1.0,
            seed_ready: true,
            backfill_resume_height: -1,
            ..Default::default()
        };
        Ok(Response::new(pb_pub::GetExplorerMetricsResponse {
            result: Some(pb_pub::get_explorer_metrics_response::Result::Metrics(
                metrics,
            )),
        }))
    }

    async fn get_peer_stats(
        &self,
        _request: Request<pb_pub::GetPeerStatsRequest>,
    ) -> Result<Response<pb_pub::GetPeerStatsResponse>, Status> {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let peers = self
            .ctx
            .p2p
            .as_ref()
            .map(|p| {
                p.connected_peers()
                    .into_iter()
                    .map(|pid| pb_pub::PeerStat {
                        peer_id: pid.to_string(),
                        protocol_generation: pb_pub::PeerReqResGeneration::Gen2 as i32,
                        ..Default::default()
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Response::new(pb_pub::GetPeerStatsResponse {
            result: Some(pb_pub::get_peer_stats_response::Result::Stats(
                pb_pub::PeerStatsData {
                    collected_at_unix_ms: now_ms,
                    peers,
                },
            )),
        }))
    }

    async fn get_req_res_metrics(
        &self,
        _request: Request<pb_pub::GetReqResMetricsRequest>,
    ) -> Result<Response<pb_pub::GetReqResMetricsResponse>, Status> {
        Ok(Response::new(pb_pub::GetReqResMetricsResponse {
            result: Some(pb_pub::get_req_res_metrics_response::Result::Metrics(
                pb_pub::ReqResMetricsData::default(),
            )),
        }))
    }
}

// =========================================================================
// 4. nockr.v3.NockrStreamService (Enhanced Native Streaming & Batching!)
// =========================================================================

const PUBLIC_MINING_DENIED_MSG: &str = "mining RPCs are only served on the private gRPC listener";

pub struct NockrStreamServiceImpl {
    ctx: RpcContext,
    mining: Option<Arc<MiningCoordinator>>,
    is_private: bool,
    private_auth: PrivateGrpcAuth,
    stream_subscribers: Arc<Semaphore>,
    read_concurrency: Option<Arc<Semaphore>>,
}

impl NockrStreamServiceImpl {
    /// Construct a PUBLIC `NockrStreamService` instance (`mining` is always disabled and
    /// mining RPCs unconditionally return `PERMISSION_DENIED`).
    pub fn new(ctx: RpcContext) -> Self {
        Self::new_public_with_limits(ctx, Arc::new(Semaphore::new(MAX_STREAM_SUBSCRIBERS)))
    }

    pub fn new_public_with_limits(ctx: RpcContext, stream_subscribers: Arc<Semaphore>) -> Self {
        Self::new_public_with_concurrency(
            ctx,
            stream_subscribers,
            Arc::new(Semaphore::new(MAX_CONCURRENT_PUBLIC_GRPC_READS)),
        )
    }

    pub fn new_public_with_concurrency(
        ctx: RpcContext,
        stream_subscribers: Arc<Semaphore>,
        read_concurrency: Arc<Semaphore>,
    ) -> Self {
        Self {
            ctx,
            mining: None,
            is_private: false,
            private_auth: PrivateGrpcAuth::default(),
            stream_subscribers,
            read_concurrency: Some(read_concurrency),
        }
    }

    /// Construct a PRIVATE `NockrStreamService` instance with optional [`MiningCoordinator`].
    pub fn with_mining(ctx: RpcContext, mining: Option<Arc<MiningCoordinator>>) -> Self {
        Self::with_private_mining_and_auth(
            ctx,
            mining,
            PrivateGrpcAuth::default(),
            Arc::new(Semaphore::new(MAX_PRIVATE_STREAM_SUBSCRIBERS)),
        )
    }

    pub fn with_private_mining_and_auth(
        ctx: RpcContext,
        mining: Option<Arc<MiningCoordinator>>,
        private_auth: PrivateGrpcAuth,
        stream_subscribers: Arc<Semaphore>,
    ) -> Self {
        Self {
            ctx,
            mining,
            is_private: true,
            private_auth,
            stream_subscribers,
            read_concurrency: None,
        }
    }

    fn check_private_auth<T>(&self, request: &Request<T>) -> Result<(), Box<Status>> {
        if self.is_private {
            let role = self.private_auth.authorize(request.metadata())?;
            if role == AuthRole::BridgeReader {
                return Err(Box::new(Status::permission_denied(
                    "bridge reader token is not authorized for private NockrStreamService RPCs",
                )));
            }
        }
        Ok(())
    }
}

fn parse_v3_puzzle_kind(raw: i32) -> Result<Option<PuzzleKind>, String> {
    match pb_v3::MiningPuzzleKind::try_from(raw) {
        Ok(pb_v3::MiningPuzzleKind::Unspecified) => Ok(None),
        Ok(pb_v3::MiningPuzzleKind::Zk) => Ok(Some(PuzzleKind::Zk)),
        Ok(pb_v3::MiningPuzzleKind::Ai) => Ok(Some(PuzzleKind::Ai)),
        Err(_) => Err(format!("invalid MiningPuzzleKind enum value: {raw}")),
    }
}

#[tonic::async_trait]
impl pb_v3::nockr_stream_service_server::NockrStreamService for NockrStreamServiceImpl {
    type SubscribeBlocksStream =
        Pin<Box<dyn Stream<Item = Result<pb_v3::ChainEvent, Status>> + Send + 'static>>;

    async fn subscribe_blocks(
        &self,
        request: Request<pb_v3::SubscribeBlocksRequest>,
    ) -> Result<Response<Self::SubscribeBlocksStream>, Status> {
        self.check_private_auth(&request).map_err(|s| *s)?;
        let max_subs = if self.is_private {
            MAX_PRIVATE_STREAM_SUBSCRIBERS
        } else {
            MAX_STREAM_SUBSCRIBERS
        };
        let Ok(sub_permit) = Arc::clone(&self.stream_subscribers).try_acquire_owned() else {
            return Err(Status::resource_exhausted(format!(
                "maximum concurrent stream subscribers ({max_subs}) reached"
            )));
        };

        let mut exex_rx = self.ctx.store.subscribe_exex();
        let (tx, rx) = mpsc::channel(128);

        tokio::spawn(async move {
            let _sub_permit = sub_permit;
            loop {
                tokio::select! {
                    _ = tx.closed() => break,
                    msg = exex_rx.recv() => {
                        match msg {
                            Ok(notif) => {
                                let evt = match notif.as_ref() {
                                    ExExNotification::ChainCommitted {
                                        tip_height,
                                        tip_hash,
                                        headers,
                                        created_utxos,
                                        spent_names,
                                    } => pb_v3::ChainEvent {
                                        kind: pb_v3::ChainEventKind::Committed as i32,
                                        tip_height: *tip_height,
                                        tip_hash_b58: tip_hash.to_base58(),
                                        affected_heights: headers.iter().map(|h| h.height).collect(),
                                        created_utxo_count: created_utxos.len() as u32,
                                        spent_utxo_count: spent_names.len() as u32,
                                    },
                                    ExExNotification::ChainReverted {
                                        new_tip_height,
                                        new_tip_hash,
                                        reverted_heights,
                                        restored_utxos,
                                        removed_names,
                                    } => pb_v3::ChainEvent {
                                        kind: pb_v3::ChainEventKind::Reverted as i32,
                                        tip_height: new_tip_height.unwrap_or(0),
                                        tip_hash_b58: new_tip_hash
                                            .map(|d| d.to_base58())
                                            .unwrap_or_default(),
                                        affected_heights: reverted_heights.clone(),
                                        created_utxo_count: restored_utxos.len() as u32,
                                        spent_utxo_count: removed_names.len() as u32,
                                    },
                                    ExExNotification::ChainReorged {
                                        new_tip_height,
                                        new_tip_hash,
                                        committed_headers,
                                        created_utxos,
                                        spent_names,
                                        ..
                                    } => pb_v3::ChainEvent {
                                        kind: pb_v3::ChainEventKind::Reorged as i32,
                                        tip_height: *new_tip_height,
                                        tip_hash_b58: new_tip_hash.to_base58(),
                                        affected_heights: committed_headers
                                            .iter()
                                            .map(|h| h.height)
                                            .collect(),
                                        created_utxo_count: created_utxos.len() as u32,
                                        spent_utxo_count: spent_names.len() as u32,
                                    },
                                };
                                if tx.send(Ok(evt)).await.is_err() {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                let _ = tx
                                    .send(Err(Status::resource_exhausted(format!(
                                        "subscriber lagged by {skipped} chain events; resync from last height"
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

        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn batch_get_balances(
        &self,
        request: Request<pb_v3::BatchGetBalancesRequest>,
    ) -> Result<Response<pb_v3::BatchGetBalancesResponse>, Status> {
        self.check_private_auth(&request).map_err(|s| *s)?;
        let permit =
            try_acquire_optional_read_permit(self.read_concurrency.as_ref()).map_err(|s| *s)?;
        let req = request.into_inner();
        let max_per = if req.max_notes_per_address == 0 {
            MAX_NOTES_PER_BATCH_ADDR
        } else {
            (req.max_notes_per_address as usize).min(MAX_NOTES_PER_BATCH_ADDR)
        };
        let first_names: Vec<String> = req
            .first_names_b58
            .into_iter()
            .take(MAX_BATCH_ADDRESSES)
            .collect();
        let store = Arc::clone(&self.ctx.store);

        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_v3::BatchGetBalancesResponse, Box<Status>> {
                let _permit = permit;
                let snap = store
                    .read_snapshot()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                let tip = snap
                    .tip()
                    .map_err(|e| Box::new(Status::internal(e.to_string())))?;

                let mut balances = Vec::with_capacity(first_names.len());
                let mut dedup_cache: HashMap<&str, pb_v3::AddressBalanceSummary> =
                    HashMap::with_capacity(first_names.len());
                for b58 in &first_names {
                    if let Some(cached) = dedup_cache.get(b58.as_str()) {
                        balances.push(cached.clone());
                        continue;
                    }
                    let first = Digest::from_base58(b58).map_err(|e| {
                        Box::new(Status::invalid_argument(format!(
                            "invalid first_name {b58}: {e}"
                        )))
                    })?;
                    let mut utxos = snap
                        .get_utxos_by_first_name(&first, max_per + 1, None)
                        .map_err(|e| Box::new(Status::internal(e.to_string())))?;
                    let truncated = utxos.len() > max_per;
                    if truncated {
                        utxos.truncate(max_per);
                    }
                    let total_nicks: u64 = utxos
                        .iter()
                        .map(|u| match &u.note {
                            Note::V0(n) => n.assets,
                            Note::V1(n) => n.assets,
                        })
                        .fold(0u64, u64::saturating_add);
                    let summary = pb_v3::AddressBalanceSummary {
                        first_name_b58: b58.clone(),
                        total_nicks,
                        utxo_count: utxos.len() as u32,
                        truncated,
                    };
                    dedup_cache.insert(b58.as_str(), summary.clone());
                    balances.push(summary);
                }

                Ok(pb_v3::BatchGetBalancesResponse {
                    snapshot_height: tip.map(|(h, _)| h).unwrap_or(0),
                    snapshot_block_id_b58: tip.map(|(_, d)| d.to_base58()).unwrap_or_default(),
                    balances,
                })
            },
        )
        .await
        .map_err(|e| Status::internal(format!("batch balance worker error: {e}")))?
        .map_err(|s| *s)?;

        Ok(Response::new(resp))
    }

    async fn submit_raw_tx_jam(
        &self,
        request: Request<pb_v3::SubmitRawTxJamRequest>,
    ) -> Result<Response<pb_v3::SubmitRawTxJamResponse>, Status> {
        self.check_private_auth(&request).map_err(|s| *s)?;
        // Acquire bounded admission semaphore BEFORE decoding / validating!
        let Ok(permit) = Arc::clone(tx_admit_semaphore()).try_acquire_owned() else {
            return Ok(Response::new(pb_v3::SubmitRawTxJamResponse {
                accepted: false,
                tx_id_b58: String::new(),
                fee_nicks: 0,
                size_bits: 0,
                error: "mempool admission saturated; retry shortly".into(),
            }));
        };
        let raw_bytes = request.into_inner().raw_tx_jam;
        let mempool = Arc::clone(&self.ctx.mempool);
        let store = Arc::clone(&self.ctx.store);
        let admit_res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            mempool.admit_raw_tx_at_tip(raw_bytes, &store, 198_700)
        })
        .await
        .map_err(|e| Status::internal(format!("tx admission worker error: {e}")))?;

        match admit_res {
            Ok(entry) => {
                // Dispatch P2P broadcast asynchronously so slow peers NEVER stall the gRPC reply!
                if let Some(p2p) = self.ctx.p2p.clone() {
                    let tx_id = entry.tx_id;
                    let raw_jam = entry.raw_jam_bytes;
                    tokio::spawn(async move {
                        let _ = p2p.broadcast_tx(tx_id, raw_jam).await;
                    });
                }
                Ok(Response::new(pb_v3::SubmitRawTxJamResponse {
                    accepted: true,
                    tx_id_b58: entry.tx_id.to_base58(),
                    fee_nicks: entry.fee,
                    size_bits: entry.size_bits,
                    error: String::new(),
                }))
            }
            Err(e) => Ok(Response::new(pb_v3::SubmitRawTxJamResponse {
                accepted: false,
                tx_id_b58: String::new(),
                fee_nicks: 0,
                size_bits: 0,
                error: e.to_string(),
            })),
        }
    }

    async fn get_node_status(
        &self,
        request: Request<pb_v3::GetNodeStatusRequest>,
    ) -> Result<Response<pb_v3::NodeStatusResponse>, Status> {
        self.check_private_auth(&request).map_err(|s| *s)?;
        let permit =
            try_acquire_optional_read_permit(self.read_concurrency.as_ref()).map_err(|s| *s)?;
        let store = Arc::clone(&self.ctx.store);
        let st = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            store.stats()
        })
        .await
        .map_err(|e| Status::internal(format!("status worker error: {e}")))?
        .map_err(|e| Status::internal(e.to_string()))?;
        let mp = self.ctx.mempool.stats();
        let peers = self
            .ctx
            .p2p
            .as_ref()
            .map(|p| p.connected_peers().len() as u32)
            .unwrap_or(0);
        Ok(Response::new(pb_v3::NodeStatusResponse {
            version: env!("CARGO_PKG_VERSION").to_string(),
            tip_height: st.tip_height.unwrap_or(0),
            tip_hash_b58: st.tip_hash.map(|d| d.to_base58()).unwrap_or_default(),
            live_utxo_count: st.live_utxo_count,
            mempool_tx_count: mp.tx_count as u64,
            mempool_total_bytes: mp.total_bytes as u64,
            connected_peers: peers,
            total_disk_bytes: st.total_disk_bytes,
            compression_ratio: st.compression_ratio,
        }))
    }

    async fn get_block_template(
        &self,
        request: Request<pb_v3::GetBlockTemplateRequest>,
    ) -> Result<Response<pb_v3::BlockTemplateResponse>, Status> {
        if !self.is_private {
            return Err(Status::permission_denied(PUBLIC_MINING_DENIED_MSG));
        }
        self.check_private_auth(&request).map_err(|s| *s)?;
        let Some(mining) = &self.mining else {
            return Err(Status::failed_precondition(
                "mining coordinator is not configured on this node",
            ));
        };
        let puzzle_kind = parse_v3_puzzle_kind(request.into_inner().puzzle_kind)
            .map_err(Status::invalid_argument)?
            .unwrap_or(PuzzleKind::Zk);
        let mining = Arc::clone(mining);
        let resp = tokio::task::spawn_blocking(
            move || -> Result<pb_v3::BlockTemplateResponse, Box<Status>> {
                let tpl = mining.active_template(puzzle_kind).ok_or_else(|| {
                    Box::new(Status::unavailable(format!(
                        "no active {puzzle_kind:?} block template available (ensure mining is enabled and payout shares are set)"
                    )))
                })?;
                template_to_v3_response(&tpl).map_err(|e| Box::new(Status::internal(e)))
            },
        )
        .await
        .map_err(|e| Status::internal(format!("template worker error: {e}")))?
        .map_err(|s| *s)?;
        Ok(Response::new(resp))
    }

    async fn submit_solved_block(
        &self,
        request: Request<pb_v3::SubmitSolvedBlockRequest>,
    ) -> Result<Response<pb_v3::SubmitSolvedBlockResponse>, Status> {
        if !self.is_private {
            return Err(Status::permission_denied(PUBLIC_MINING_DENIED_MSG));
        }
        self.check_private_auth(&request).map_err(|s| *s)?;
        let Some(mining) = &self.mining else {
            return Err(Status::failed_precondition(
                "mining coordinator is not configured on this node",
            ));
        };
        let req = request.into_inner();
        let puzzle_kind = match parse_v3_puzzle_kind(req.puzzle_kind)
            .map_err(Status::invalid_argument)?
        {
            Some(kind) => kind,
            None => {
                return Ok(Response::new(pb_v3::SubmitSolvedBlockResponse {
                    accepted: false,
                    block_hash_b58: String::new(),
                    height: 0,
                    error: "puzzle_kind must be ZK or AI".into(),
                }));
            }
        };
        let block_commitment = if req.block_commitment_b58.is_empty() {
            None
        } else {
            match Digest::from_base58(&req.block_commitment_b58) {
                Ok(d) => Some(d),
                Err(e) => {
                    return Ok(Response::new(pb_v3::SubmitSolvedBlockResponse {
                        accepted: false,
                        block_hash_b58: String::new(),
                        height: 0,
                        error: format!("invalid block_commitment_b58: {e}"),
                    }));
                }
            }
        };

        match mining
            .submit_solved_pow(block_commitment, None, puzzle_kind, req.pow_jam)
            .await
        {
            Ok((block_hash, height)) => Ok(Response::new(pb_v3::SubmitSolvedBlockResponse {
                accepted: true,
                block_hash_b58: block_hash.to_base58(),
                height,
                error: String::new(),
            })),
            Err(error) => Ok(Response::new(pb_v3::SubmitSolvedBlockResponse {
                accepted: false,
                block_hash_b58: String::new(),
                height: 0,
                error,
            })),
        }
    }

    type SubscribeBlockTemplatesStream =
        Pin<Box<dyn Stream<Item = Result<pb_v3::BlockTemplateResponse, Status>> + Send + 'static>>;

    async fn subscribe_block_templates(
        &self,
        request: Request<pb_v3::SubscribeBlockTemplatesRequest>,
    ) -> Result<Response<Self::SubscribeBlockTemplatesStream>, Status> {
        if !self.is_private {
            return Err(Status::permission_denied(PUBLIC_MINING_DENIED_MSG));
        }
        self.check_private_auth(&request).map_err(|s| *s)?;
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
        let filter = parse_v3_puzzle_kind(request.into_inner().puzzle_kind)
            .map_err(Status::invalid_argument)?;

        // Subscribe BEFORE snapshotting active templates so no tip update is missed,
        // and offload initial template fetch/encoding onto `spawn_blocking` so MDBX/builder
        // I/O never runs on the async executor!
        let mut tpl_rx = mining.subscribe_templates();
        let mining_init = Arc::clone(mining);
        let initial: Vec<Result<pb_v3::BlockTemplateResponse, String>> =
            tokio::task::spawn_blocking(move || {
                let mut out = Vec::with_capacity(2);
                if matches!(filter, None | Some(PuzzleKind::Zk)) {
                    if let Some(tpl) = mining_init.active_template(PuzzleKind::Zk) {
                        out.push(template_to_v3_response(&tpl));
                    }
                }
                if matches!(filter, None | Some(PuzzleKind::Ai)) {
                    if let Some(tpl) = mining_init.active_template(PuzzleKind::Ai) {
                        out.push(template_to_v3_response(&tpl));
                    }
                }
                out
            })
            .await
            .map_err(|e| Status::internal(format!("template subscription worker error: {e}")))?;

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let _sub_permit = sub_permit;
            for item in initial {
                match item {
                    Ok(resp) => {
                        if tx.send(Ok(resp)).await.is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(Status::internal(e))).await;
                        return;
                    }
                }
            }
            loop {
                tokio::select! {
                    _ = tx.closed() => break,
                    msg = tpl_rx.recv() => {
                        match msg {
                            Ok(tpl) => {
                                if let Some(wanted) = filter {
                                    if tpl.puzzle_kind != wanted {
                                        continue;
                                    }
                                }
                                match template_to_v3_response(&tpl) {
                                    Ok(resp) => {
                                        if tx.send(Ok(resp)).await.is_err() {
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        let _ = tx.send(Err(Status::internal(e))).await;
                                        break;
                                    }
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                let _ = tx
                                    .send(Err(Status::resource_exhausted(format!(
                                        "block template subscriber lagged by {skipped} updates; resubscribe"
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

        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}
