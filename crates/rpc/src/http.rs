//! `axum` HTTP JSON + Prometheus `/metrics` server for `nockr-rpc`.
//!
//! Endpoints:
//! - `GET /healthz`
//! - `GET /metrics` (Prometheus text exposition format)
//! - `GET /v1/tip`
//! - `GET /v1/block/{height}`
//! - `GET /v1/utxos/{first_name}`
//! - `GET /v1/tx/{tx_id}`

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::Note;
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::grpc::RpcContext;

/// Maximum concurrent HTTP blocking DB requests before failing fast with `503 Service Unavailable`.
pub const MAX_CONCURRENT_HTTP_REQUESTS: usize = 64;

/// Maximum wall-clock duration allowed for any HTTP blocking DB call before returning `504`.
const HTTP_DB_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum UTXOs returned per `/v1/utxos/{first_name}` HTTP page.
const MAX_HTTP_UTXOS_PER_PAGE: usize = 1_000;

#[derive(Clone)]
struct HttpState {
    ctx: RpcContext,
    http_concurrency: Arc<Semaphore>,
}

pub fn build_http_router(ctx: RpcContext) -> Router {
    build_http_router_with_concurrency(ctx, Arc::new(Semaphore::new(MAX_CONCURRENT_HTTP_REQUESTS)))
}

pub fn build_http_router_with_concurrency(
    ctx: RpcContext,
    http_concurrency: Arc<Semaphore>,
) -> Router {
    let state = HttpState {
        ctx,
        http_concurrency,
    };
    Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/tip", get(get_tip))
        .route("/v1/block/{height}", get(get_block))
        .route("/v1/utxos/{first_name}", get(get_utxos))
        .route("/v1/tx/{tx_id}", get(get_tx))
        .with_state(state)
}

async fn run_blocking_db<F, T>(state: &HttpState, f: F) -> Result<T, StatusCode>
where
    F: FnOnce() -> Result<T, StatusCode> + Send + 'static,
    T: Send + 'static,
{
    let Ok(permit) = Arc::clone(&state.http_concurrency).try_acquire_owned() else {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    };
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    });
    match tokio::time::timeout(HTTP_DB_TIMEOUT, handle).await {
        Ok(Ok(res)) => res,
        Ok(Err(_)) => Err(StatusCode::INTERNAL_SERVER_ERROR),
        Err(_) => Err(StatusCode::GATEWAY_TIMEOUT),
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    tip_height: Option<u64>,
    tip_hash: Option<String>,
    connected_peers: usize,
}

async fn healthz(State(state): State<HttpState>) -> Result<Json<HealthResponse>, StatusCode> {
    let store = Arc::clone(&state.ctx.store);
    let tip = run_blocking_db(&state, move || {
        store.tip().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
    })
    .await?;
    let peers = state
        .ctx
        .p2p
        .as_ref()
        .map(|p| p.connected_peers().len())
        .unwrap_or(0);
    Ok(Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        tip_height: tip.map(|(h, _)| h),
        tip_hash: tip.map(|(_, d)| d.to_base58()),
        connected_peers: peers,
    }))
}

async fn prometheus_metrics(State(state): State<HttpState>) -> Result<String, StatusCode> {
    let store = Arc::clone(&state.ctx.store);
    let st = run_blocking_db(&state, move || {
        store.stats().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
    })
    .await?;
    let mp = state.ctx.mempool.stats();
    let peers = state
        .ctx
        .p2p
        .as_ref()
        .map(|p| p.connected_peers().len())
        .unwrap_or(0);

    Ok(format!(
        "# HELP nockr_tip_height Current canonical chain tip height\n\
         # TYPE nockr_tip_height gauge\n\
         nockr_tip_height {}\n\
         # HELP nockr_live_utxos Number of live UTXOs in Tier-1 MDBX\n\
         # TYPE nockr_live_utxos gauge\n\
         nockr_live_utxos {}\n\
         # HELP nockr_total_disk_bytes Total storage bytes across MDBX and Zstd StaticFiles\n\
         # TYPE nockr_total_disk_bytes gauge\n\
         nockr_total_disk_bytes {}\n\
         # HELP nockr_storage_compression_ratio Zstd compression ratio on cold history\n\
         # TYPE nockr_storage_compression_ratio gauge\n\
         nockr_storage_compression_ratio {:.4}\n\
         # HELP nockr_mempool_txs Queued transactions in mempool\n\
         # TYPE nockr_mempool_txs gauge\n\
         nockr_mempool_txs {}\n\
         # HELP nockr_mempool_bytes Queued transaction bytes in mempool\n\
         # TYPE nockr_mempool_bytes gauge\n\
         nockr_mempool_bytes {}\n\
         # HELP nockr_p2p_peers Connected libp2p QUIC peers\n\
         # TYPE nockr_p2p_peers gauge\n\
         nockr_p2p_peers {}\n",
        st.tip_height.unwrap_or(0),
        st.live_utxo_count,
        st.total_disk_bytes,
        st.compression_ratio,
        mp.tx_count,
        mp.total_bytes,
        peers,
    ))
}

#[derive(Serialize)]
struct TipJson {
    height: u64,
    digest: String,
    parent: String,
    timestamp_unix: u64,
    puzzle: String,
    tx_count: u32,
    live_utxos: u64,
    total_disk_bytes: u64,
    compression_ratio: f64,
}

async fn get_tip(State(state): State<HttpState>) -> Result<Json<TipJson>, StatusCode> {
    let store = Arc::clone(&state.ctx.store);
    let json = run_blocking_db(&state, move || -> Result<TipJson, StatusCode> {
        let st = store
            .stats()
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let Some(h) = st.tip_height else {
            return Err(StatusCode::NOT_FOUND);
        };
        let hdr = store
            .get_header_by_height(h)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
            .ok_or(StatusCode::NOT_FOUND)?;
        Ok(TipJson {
            height: hdr.height,
            digest: hdr.digest.to_base58(),
            parent: hdr.parent.to_base58(),
            timestamp_unix: hdr.unix_timestamp(),
            puzzle: format!("{:?}", hdr.puzzle_kind),
            tx_count: hdr.tx_count,
            live_utxos: st.live_utxo_count,
            total_disk_bytes: st.total_disk_bytes,
            compression_ratio: st.compression_ratio,
        })
    })
    .await?;
    Ok(Json(json))
}

#[derive(Serialize)]
struct BlockJson {
    height: u64,
    version: u32,
    digest: String,
    parent: String,
    timestamp_unix: u64,
    puzzle: String,
    tx_count: u32,
    coinbase_nicks: u64,
    fee_nicks: u64,
    accumulated_work: String,
    target: String,
}

async fn get_block(
    State(state): State<HttpState>,
    Path(height): Path<u64>,
) -> Result<Json<BlockJson>, StatusCode> {
    let store = Arc::clone(&state.ctx.store);
    let json = run_blocking_db(&state, move || -> Result<BlockJson, StatusCode> {
        let hdr = store
            .get_header_by_height(height)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
            .ok_or(StatusCode::NOT_FOUND)?;
        Ok(BlockJson {
            height: hdr.height,
            version: hdr.version,
            digest: hdr.digest.to_base58(),
            parent: hdr.parent.to_base58(),
            timestamp_unix: hdr.unix_timestamp(),
            puzzle: format!("{:?}", hdr.puzzle_kind),
            tx_count: hdr.tx_count,
            coinbase_nicks: hdr.coinbase_total,
            fee_nicks: hdr.fee_total,
            accumulated_work: hdr.accumulated_work.0.to_string(),
            target: hdr.target.0.to_string(),
        })
    })
    .await?;
    Ok(Json(json))
}

#[derive(Serialize)]
struct UtxoItemJson {
    first: String,
    last: String,
    assets_nicks: u64,
    created_height: u64,
    is_coinbase: bool,
}

#[derive(Serialize)]
struct UtxoListJson {
    first_name: String,
    /// Sum of `assets_nicks` across the returned page (partial sum when `truncated == true`).
    total_nicks: u64,
    count: usize,
    /// `true` when more than `1_000` live UTXOs exist for `first_name` and results were truncated.
    truncated: bool,
    utxos: Vec<UtxoItemJson>,
}

async fn get_utxos(
    State(state): State<HttpState>,
    Path(first_name_b58): Path<String>,
) -> Result<Json<UtxoListJson>, StatusCode> {
    let first = Digest::from_base58(&first_name_b58).map_err(|_| StatusCode::BAD_REQUEST)?;
    let store = Arc::clone(&state.ctx.store);
    let json = run_blocking_db(&state, move || -> Result<UtxoListJson, StatusCode> {
        let mut list = store
            .get_utxos_by_first_name(&first, MAX_HTTP_UTXOS_PER_PAGE + 1, None)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let truncated = list.len() > MAX_HTTP_UTXOS_PER_PAGE;
        if truncated {
            list.truncate(MAX_HTTP_UTXOS_PER_PAGE);
        }
        let mut total_nicks = 0u64;
        let utxos: Vec<UtxoItemJson> = list
            .iter()
            .map(|u| {
                let assets = match &u.note {
                    Note::V0(n) => n.assets,
                    Note::V1(n) => n.assets,
                };
                total_nicks = total_nicks.saturating_add(assets);
                UtxoItemJson {
                    first: u.name.first.to_base58(),
                    last: u.name.last.to_base58(),
                    assets_nicks: assets,
                    created_height: u.created_height,
                    is_coinbase: u.is_coinbase,
                }
            })
            .collect();
        Ok(UtxoListJson {
            first_name: first_name_b58,
            total_nicks,
            count: utxos.len(),
            truncated,
            utxos,
        })
    })
    .await?;
    Ok(Json(json))
}

#[derive(Serialize)]
struct TxStatusJson {
    tx_id: String,
    status: &'static str,
    block_height: Option<u64>,
    block_hash: Option<String>,
}

async fn get_tx(
    State(state): State<HttpState>,
    Path(tx_id_b58): Path<String>,
) -> Result<Json<TxStatusJson>, StatusCode> {
    let tx_id = Digest::from_base58(&tx_id_b58).map_err(|_| StatusCode::BAD_REQUEST)?;
    let store = Arc::clone(&state.ctx.store);
    let loc = run_blocking_db(&state, move || {
        store
            .get_tx_location(&tx_id)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
    })
    .await?;
    if let Some(loc) = loc {
        return Ok(Json(TxStatusJson {
            tx_id: tx_id_b58,
            status: "confirmed",
            block_height: Some(loc.height),
            block_hash: Some(loc.block_hash.to_base58()),
        }));
    }
    if state.ctx.mempool.contains(&tx_id) {
        return Ok(Json(TxStatusJson {
            tx_id: tx_id_b58,
            status: "pending",
            block_height: None,
            block_hash: None,
        }));
    }
    Err(StatusCode::NOT_FOUND)
}
