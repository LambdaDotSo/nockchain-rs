//! Native Nockchain mainnet `/nockchain-2-req-res` CBOR + EquiX wire codec and
//! pure-`nockr-primitives` jammed-noun request/response builders & decoders.
//!
//! 100% wire-compatible with `nockchain-libp2p-io` on live mainnet without booting
//! `nockvm`, `NockApp`, or any Hoon runtime:
//! - Protocol: `/nockchain-2-req-res`
//! - Transport framing: raw `cbor4ii` CBOR (bounded to `10_000_000` bytes)
//! - Anti-DoS PoW: `equix::EquiXBuilder` bound to `(sender_peer_id, receiver_peer_id, payload)`
//! - Supported requests:
//!   - `[%request [%block [%by-height h]]]`
//!   - `[%request [%block-with-txs [%by-height h]]]`
//!   - `[%request [%block-with-txs [%by-range start len]]]`
//!   - `[%request [%raw-tx [%by-id tx_id]]]`
//!   - `[%request [%block [%elders block_id peer_id]]]`

use std::collections::BTreeSet;
use std::io;
use std::mem::size_of;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use libp2p::{request_response, PeerId, StreamProtocol};
use nockr_primitives::block::Page;
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::BigNum;
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::error::P2pError;
use crate::protocol::{
    INBOUND_READ_BODY_TIMEOUT, LEGACY_REQ_RES_PROTOCOL, MAX_CONCURRENT_INBOUND_REQUESTS,
};

/// Exact domain separators from `nockchain-libp2p-io::messages`.
const GEN2_BATCH_POW_DOMAIN_SEPARATOR: &[u8] = b"nockchain:req-res:gen2:pow:v1";
const GOSSIP_POW_DOMAIN_SEPARATOR: &[u8] = b"nockchain:req-res:gossip:pow:v1";

/// Exact 10 MB CBOR message cap matching `GEN2_BATCH_MAX_BYTES` in `nockchain-libp2p-io`.
pub const MAINNET_CBOR_MAX_BYTES: u64 = 10_000_000;

/// Exact maximum items per `BatchRequest` matching `GEN2_BATCH_MAX_ITEMS` in `nockchain-libp2p-io`.
pub const MAINNET_MAX_BATCH_ITEMS: usize = 64;

/// Maximum blocks requested in a single `BlockRangeWithTxs` call (mainnet peer cap is 128).
pub const MAINNET_MAX_RANGE_LEN: u8 = 128;

/// Maximum ancestor block IDs returned by `%heard-elders` (matches `+heard-elders` in `inner.hoon`).
pub const HEARD_ELDERS_MAX_IDS: usize = 24;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRequestItem {
    pub item_id: u32,
    pub message: ByteBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BatchResultStatus {
    Result,
    Ack,
    NotFound,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BatchErrorClass {
    Decode,
    Backpressure,
    TooLarge,
    InvalidPow,
    Internal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnvelopeKind {
    HeardBlock,
    HeardTx,
    HeardElders,
    HeardBlockWithTxs,
    HeardBlockRangeWithTxs,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundledTxEnvelope {
    pub tx_id: String,
    pub message: ByteBuf,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundledBlockWithTxs {
    pub block_id: String,
    pub block_message: ByteBuf,
    pub tx_envelopes: Vec<BundledTxEnvelope>,
    pub unincluded_tx_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseEnvelope {
    pub kind: EnvelopeKind,
    pub block_id: Option<String>,
    pub tx_id: Option<String>,
    pub message: ByteBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_envelopes: Option<Vec<BundledTxEnvelope>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unincluded_tx_ids: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_blocks: Option<Vec<BundledBlockWithTxs>>,
}

impl ResponseEnvelope {
    pub fn heard_block(block_id: String, message: ByteBuf) -> Self {
        Self {
            kind: EnvelopeKind::HeardBlock,
            block_id: Some(block_id),
            tx_id: None,
            message,
            tx_envelopes: None,
            unincluded_tx_ids: None,
            range_blocks: None,
        }
    }

    pub fn heard_tx(tx_id: String, message: ByteBuf) -> Self {
        Self {
            kind: EnvelopeKind::HeardTx,
            block_id: None,
            tx_id: Some(tx_id),
            message,
            tx_envelopes: None,
            unincluded_tx_ids: None,
            range_blocks: None,
        }
    }

    pub fn heard_elders(message: ByteBuf) -> Self {
        Self {
            kind: EnvelopeKind::HeardElders,
            block_id: None,
            tx_id: None,
            message,
            tx_envelopes: None,
            unincluded_tx_ids: None,
            range_blocks: None,
        }
    }

    pub fn heard_block_with_txs(
        block_id: String,
        block_message: ByteBuf,
        tx_envelopes: Vec<BundledTxEnvelope>,
        unincluded_tx_ids: Vec<String>,
    ) -> Self {
        Self {
            kind: EnvelopeKind::HeardBlockWithTxs,
            block_id: Some(block_id),
            tx_id: None,
            message: block_message,
            tx_envelopes: Some(tx_envelopes),
            unincluded_tx_ids: Some(unincluded_tx_ids),
            range_blocks: None,
        }
    }

    pub fn heard_block_range_with_txs(blocks: Vec<BundledBlockWithTxs>) -> Self {
        Self {
            kind: EnvelopeKind::HeardBlockRangeWithTxs,
            block_id: None,
            tx_id: None,
            message: ByteBuf::new(),
            tx_envelopes: None,
            unincluded_tx_ids: None,
            range_blocks: Some(blocks),
        }
    }
}

/// Wire request enum matching `nockchain_libp2p_io::messages::NockchainRequest` verbatim.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NockchainRequest {
    BatchRequest {
        pow: equix::SolutionByteArray,
        nonce: u64,
        items: Vec<BatchRequestItem>,
    },
    AuthenticatedGossip {
        pow: equix::SolutionByteArray,
        nonce: u64,
        message: ByteBuf,
    },
}

/// Wire response enum matching `nockchain_libp2p_io::messages::NockchainResponse` verbatim.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NockchainResponse {
    Ack { acked: bool },
    BatchResult { results: Vec<BatchResultItem> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchResultItem {
    pub item_id: u32,
    pub status: BatchResultStatus,
    pub error: Option<BatchErrorClass>,
    pub envelope: Option<ResponseEnvelope>,
}

/// Threshold above which a CBOR read upgrades from a small-read slot to a large-read slot
/// (matches `nockchain-libp2p-io::behaviour::codec::SMALL_READ_THRESHOLD_BYTES`).
pub const SMALL_READ_THRESHOLD_BYTES: usize = 64 * 1024;
/// Maximum concurrent large (> 64 KiB) inbound CBOR reads (caps worst-case inbound memory to
/// `10 * 10 MB = 100 MB` instead of `64 * 10 MB = 640 MB`).
pub const LARGE_INBOUND_READ_SLOTS: usize = 10;
/// Maximum concurrent small (<= 64 KiB) outbound CBOR response reads.
pub const SMALL_OUTBOUND_READ_SLOTS: usize = 512;
/// Maximum concurrent large (> 64 KiB) outbound CBOR response reads.
pub const LARGE_OUTBOUND_READ_SLOTS: usize = 12;
/// Maximum concurrent waiters upgrading from small to large inbound slots.
pub const LARGE_INBOUND_UPGRADE_WAITERS: usize = 16;
/// Maximum concurrent waiters upgrading from small to large outbound slots.
pub const LARGE_OUTBOUND_UPGRADE_WAITERS: usize = 32;
/// Minimum bytes a peer must deliver within an idle window to defeat trickle Slowloris.
const MIN_CHUNK_PROGRESS_BYTES: usize = 16 * 1024;
/// Per-window idle/trickle timeout for inbound CBOR requests (strictly `< INBOUND_READ_BODY_TIMEOUT`).
const INBOUND_CHUNK_IDLE_TIMEOUT: Duration = Duration::from_secs(2);
/// Per-window idle/trickle timeout for outbound CBOR responses.
const OUTBOUND_CHUNK_IDLE_TIMEOUT: Duration = Duration::from_secs(5);
/// Total body read timeout for outbound CBOR responses (also used as first-byte timeout while
/// a remote peer assembles a legitimate multi-block `BlockRangeWithTxs` response).
const OUTBOUND_RESPONSE_READ_TIMEOUT: Duration = Duration::from_secs(25);
/// Timeout waiting for an inbound large-read slot (strictly `< INBOUND_READ_BODY_TIMEOUT` so
/// local backpressure always yields non-punitive `WouldBlock`, never punitive `TimedOut`).
const INBOUND_BUDGET_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(2);
/// Timeout waiting for an outbound response read budget semaphore permit.
const OUTBOUND_BUDGET_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(5);

/// Raw CBOR codec for `/nockchain-2-req-res` matching `nockchain-libp2p-io::behaviour::codec`,
/// bounded by split small/large read semaphores and a trickle-progress gate so concurrent
/// inbound/outbound frames cannot allocate unbounded CBOR wire buffers simultaneously.
#[derive(Clone)]
pub struct MainnetCborCodec {
    request_size_max: u64,
    response_size_max: u64,
    inbound_read_permits: Arc<Semaphore>,
    large_inbound_permits: Arc<Semaphore>,
    large_inbound_waiters: Arc<Semaphore>,
    small_outbound_permits: Arc<Semaphore>,
    large_outbound_permits: Arc<Semaphore>,
    large_outbound_waiters: Arc<Semaphore>,
}

impl Default for MainnetCborCodec {
    fn default() -> Self {
        Self::new(Arc::new(Semaphore::new(MAX_CONCURRENT_INBOUND_REQUESTS)))
    }
}

impl MainnetCborCodec {
    pub fn new(inbound_read_permits: Arc<Semaphore>) -> Self {
        Self {
            request_size_max: MAINNET_CBOR_MAX_BYTES,
            response_size_max: MAINNET_CBOR_MAX_BYTES,
            inbound_read_permits,
            large_inbound_permits: Arc::new(Semaphore::new(LARGE_INBOUND_READ_SLOTS)),
            large_inbound_waiters: Arc::new(Semaphore::new(LARGE_INBOUND_UPGRADE_WAITERS)),
            small_outbound_permits: Arc::new(Semaphore::new(SMALL_OUTBOUND_READ_SLOTS)),
            large_outbound_permits: Arc::new(Semaphore::new(LARGE_OUTBOUND_READ_SLOTS)),
            large_outbound_waiters: Arc::new(Semaphore::new(LARGE_OUTBOUND_UPGRADE_WAITERS)),
        }
    }

    #[cfg(test)]
    fn with_large_inbound_permits(
        inbound_read_permits: Arc<Semaphore>,
        large_inbound_permits: Arc<Semaphore>,
    ) -> Self {
        Self {
            large_inbound_permits,
            ..Self::new(inbound_read_permits)
        }
    }
}

/// Read up to `max_bytes` from `io` while enforcing:
/// 1. Separate `first_byte_timeout` before starting `read_timeout` (so slow responder computation
///    on outbound `BlockRangeWithTxs` responses does not trip the per-chunk idle timeout).
/// 2. Small-to-large permit upgrade at `SMALL_READ_THRESHOLD_BYTES` (64 KiB), releasing the
///    small permit BEFORE waiting for a large slot; local large-slot queueing is bounded strictly
///    by `budget_acquire_timeout` and excluded from `read_timeout` so local backpressure always
///    returns non-punitive `WouldBlock`, never punitive `TimedOut`.
/// 3. Minimum byte progress (`MIN_CHUNK_PROGRESS_BYTES` per `idle_timeout`) to defeat
///    trickle Slowloris peers.
/// 4. Total body network-read budget (`read_timeout`) and strict `max_bytes` cap.
#[allow(clippy::too_many_arguments)]
async fn read_bounded_with_budget<T>(
    io: &mut T,
    max_bytes: u64,
    initial_permit: OwnedSemaphorePermit,
    large_slots: &Arc<Semaphore>,
    large_waiters: &Arc<Semaphore>,
    read_timeout: Duration,
    first_byte_timeout: Duration,
    idle_timeout: Duration,
    budget_acquire_timeout: Duration,
) -> io::Result<(Vec<u8>, OwnedSemaphorePermit)>
where
    T: AsyncRead + Unpin + Send,
{
    let mut limited = io.take(max_bytes.saturating_add(1));
    let mut buffer = Vec::new();
    let mut permit: Option<OwnedSemaphorePermit> = Some(initial_permit);
    let mut holding_large_slot = false;
    let mut chunk = [0u8; 16 * 1024];

    // Wait for the first byte under `first_byte_timeout` before starting `read_timeout` so
    // legitimate remote computation does not starve transferring a full response body.
    let first_n = tokio::time::timeout(first_byte_timeout, limited.read(&mut chunk))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                "mainnet CBOR read first-byte timeout exceeded",
            )
        })??;
    if first_n == 0 {
        let active_permit = permit.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::BrokenPipe,
                "mainnet CBOR read permit unexpectedly missing",
            )
        })?;
        return Ok((buffer, active_permit));
    }

    let mut body_budget_remaining = read_timeout;
    let mut progress_window_start = tokio::time::Instant::now();
    let mut progress_window_bytes: usize = 0;

    let mut pending_n = Some(first_n);
    loop {
        let n = match pending_n.take() {
            Some(n) => n,
            None => {
                if body_budget_remaining.is_zero() {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "timed out reading mainnet CBOR body",
                    ));
                }
                let elapsed = tokio::time::Instant::now()
                    .saturating_duration_since(progress_window_start);
                if elapsed >= idle_timeout {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "mainnet CBOR read trickle/idle timeout exceeded",
                    ));
                }
                let idle_remaining = idle_timeout.saturating_sub(elapsed);
                let step_timeout = idle_remaining.min(body_budget_remaining);
                let read_started = tokio::time::Instant::now();
                let res = tokio::time::timeout(step_timeout, limited.read(&mut chunk)).await;
                body_budget_remaining =
                    body_budget_remaining.saturating_sub(read_started.elapsed());
                match res {
                    Ok(read_res) => read_res?,
                    Err(_) => {
                        let msg = if body_budget_remaining.is_zero()
                            || body_budget_remaining <= idle_remaining
                        {
                            "timed out reading mainnet CBOR body"
                        } else {
                            "mainnet CBOR read chunk idle timeout exceeded"
                        };
                        return Err(io::Error::new(io::ErrorKind::TimedOut, msg));
                    }
                }
            }
        };
        if n == 0 {
            break;
        }
        let now = tokio::time::Instant::now();
        progress_window_bytes = progress_window_bytes.saturating_add(n);
        if progress_window_bytes >= MIN_CHUNK_PROGRESS_BYTES {
            progress_window_start = now;
            progress_window_bytes = 0;
        }
        let new_len = buffer.len().saturating_add(n);
        if (new_len as u64) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("mainnet CBOR frame exceeds cap {max_bytes}"),
            ));
        }
        if new_len > SMALL_READ_THRESHOLD_BYTES && !holding_large_slot {
            // Release small-read slot BEFORE waiting for large-read slot to avoid
            // hold-and-wait deadlock and avoid starving small frames. Because this wait is
            // outside `body_budget_remaining`, local contention ALWAYS yields non-punitive
            // `WouldBlock` instead of preempting into punitive `TimedOut`.
            drop(permit.take());
            let _upgrade_waiter =
                Arc::clone(large_waiters).try_acquire_owned().map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "global mainnet CBOR large-read upgrade queue full",
                    )
                })?;
            let large = tokio::time::timeout(
                budget_acquire_timeout,
                Arc::clone(large_slots).acquire_owned(),
            )
            .await
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "global mainnet CBOR large-read budget exhausted",
                )
            })?
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "mainnet CBOR large-read semaphore closed",
                )
            })?;
            permit = Some(large);
            holding_large_slot = true;
            // Reset peer progress window after local large-slot queueing delay.
            progress_window_start = tokio::time::Instant::now();
            progress_window_bytes = 0;
        }
        buffer.extend_from_slice(&chunk[..n]);
    }

    let active_permit = permit.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::BrokenPipe,
            "mainnet CBOR read permit unexpectedly missing",
        )
    })?;
    Ok((buffer, active_permit))
}

const CBOR_WRITE_OFFLOAD_THRESHOLD: usize = 16 * 1024;

fn estimated_cbor_request_bytes(req: &NockchainRequest) -> usize {
    match req {
        NockchainRequest::BatchRequest { items, .. } => items
            .iter()
            .map(|i| i.message.len().saturating_add(32))
            .fold(0usize, usize::saturating_add)
            .saturating_add(64),
        NockchainRequest::AuthenticatedGossip { message, .. } => message.len().saturating_add(64),
    }
}

fn estimated_cbor_response_bytes(res: &NockchainResponse) -> usize {
    match res {
        NockchainResponse::Ack { .. } => 32,
        NockchainResponse::BatchResult { results } => results
            .iter()
            .map(|r| {
                r.envelope.as_ref().map_or(32, |env| {
                    let tx_sum = env.tx_envelopes.as_ref().map_or(0usize, |v| {
                        v.iter()
                            .map(|t| t.message.len().saturating_add(64))
                            .fold(0usize, usize::saturating_add)
                    });
                    let uninc_sum = env
                        .unincluded_tx_ids
                        .as_ref()
                        .map_or(0usize, |v| v.len().saturating_mul(64));
                    let range_sum = env.range_blocks.as_ref().map_or(0usize, |blks| {
                        blks.iter()
                            .map(|b| {
                                let b_txs = b
                                    .tx_envelopes
                                    .iter()
                                    .map(|t| t.message.len().saturating_add(64))
                                    .fold(0usize, usize::saturating_add);
                                b.block_message
                                    .len()
                                    .saturating_add(b_txs)
                                    .saturating_add(b.unincluded_tx_ids.len().saturating_mul(64))
                            })
                            .fold(0usize, usize::saturating_add)
                    });
                    env.message
                        .len()
                        .saturating_add(tx_sum)
                        .saturating_add(uninc_sum)
                        .saturating_add(range_sum)
                        .saturating_add(128)
                })
            })
            .fold(0usize, usize::saturating_add)
            .saturating_add(64),
    }
}

/// Maximum estimated decoded container/element overhead permitted in a mainnet CBOR response
/// (matches `nockchain-libp2p-io`'s `GEN2_DECODE_CONTAINER_BUDGET_BYTES = 4 MiB`).
const MAX_CBOR_RESPONSE_CONTAINER_BUDGET_BYTES: usize = 4 * 1024 * 1024;
/// Maximum total CBOR items in a mainnet response (matches `GEN2_BUNDLE_WIRE_MAX_ITEMS = 262_144`,
/// accommodating full 64..128-block ranges with hundreds of transactions per block while the
/// 4 MiB container budget caps heap amplification).
const MAX_CBOR_RESPONSE_ITEMS: usize = 262_144;
/// Maximum estimated decoded container/element overhead permitted in an inbound mainnet CBOR request.
const MAX_CBOR_REQUEST_CONTAINER_BUDGET_BYTES: usize = 1024 * 1024;
/// Maximum total CBOR items in an inbound mainnet request (`<= 64` batch items or gossip frame).
const MAX_CBOR_REQUEST_ITEMS: usize = 4_096;
/// Maximum CBOR container/tag nesting depth (max valid `NockchainResponse` nesting is 9).
const MAX_CBOR_DEPTH: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CborFrame {
    Definite(usize),
    IndefArray,
    IndefMap { odd: bool },
    IndefString { major: u8 },
}

fn validate_cbor_budget(
    buf: &[u8],
    max_items: usize,
    max_container_budget: usize,
    max_depth: usize,
) -> io::Result<()> {
    if buf.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty mainnet CBOR frame",
        ));
    }

    let mut pos: usize = 0;
    let mut items: usize = 0;
    let mut alloc_budget: usize = 0;
    let mut stack: Vec<CborFrame> = Vec::with_capacity(max_depth);
    let mut pending_tags: usize = 0;
    let mut top_level_seen = false;

    let read_arg = |pos: &mut usize, ai: u8| -> io::Result<Option<u64>> {
        match ai {
            0..=23 => Ok(Some(u64::from(ai))),
            24 => {
                let b = *buf
                    .get(*pos)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated cbor"))?;
                *pos += 1;
                Ok(Some(u64::from(b)))
            }
            25 => {
                let s = buf
                    .get(*pos..*pos + 2)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated cbor"))?;
                *pos += 2;
                Ok(Some(u64::from(u16::from_be_bytes([s[0], s[1]]))))
            }
            26 => {
                let s = buf
                    .get(*pos..*pos + 4)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated cbor"))?;
                *pos += 4;
                Ok(Some(u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))))
            }
            27 => {
                let s = buf
                    .get(*pos..*pos + 8)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated cbor"))?;
                *pos += 8;
                Ok(Some(u64::from_be_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ])))
            }
            31 => Ok(None),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid cbor additional info",
            )),
        }
    };

    while pos < buf.len() {
        if buf[pos] == 0xff {
            if pending_tags > 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "cbor break code immediately after tag",
                ));
            }
            match stack.last() {
                Some(CborFrame::IndefArray | CborFrame::IndefString { .. })
                | Some(CborFrame::IndefMap { odd: false }) => {
                    pos += 1;
                    stack.pop();
                    while matches!(stack.last(), Some(CborFrame::Definite(0))) {
                        stack.pop();
                    }
                    continue;
                }
                Some(CborFrame::IndefMap { odd: true }) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "odd element count in indefinite cbor map",
                    ));
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected cbor break code",
                    ));
                }
            }
        }

        if stack.is_empty() && pending_tags == 0 {
            if top_level_seen {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "trailing bytes after top-level cbor value",
                ));
            }
            top_level_seen = true;
        }

        items = items.saturating_add(1);
        if items > max_items {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mainnet CBOR frame exceeds item count budget",
            ));
        }

        let ib = buf[pos];
        pos += 1;
        let major = ib >> 5;
        let ai = ib & 0x1f;
        let arg = read_arg(&mut pos, ai)?;

        if let Some(CborFrame::IndefString {
            major: expected_major,
        }) = stack.last().copied()
        {
            if pending_tags > 0 || major != expected_major {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid chunk inside indefinite cbor string",
                ));
            }
            let Some(n) = arg else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "nested indefinite cbor string chunk",
                ));
            };
            let len = usize::try_from(n).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "cbor string length overflow")
            })?;
            if pos.checked_add(len).is_none_or(|end| end > buf.len()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated cbor string chunk",
                ));
            }
            pos += len;
            alloc_budget = alloc_budget.saturating_add(24);
            if alloc_budget > max_container_budget {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "mainnet CBOR frame exceeds container allocation budget",
                ));
            }
            continue;
        }

        if major == 6 {
            if arg.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "indefinite length invalid on cbor tag",
                ));
            }
            pending_tags = pending_tags.saturating_add(1);
            if stack.len().saturating_add(pending_tags) > max_depth {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "mainnet CBOR frame exceeds nesting depth budget",
                ));
            }
            continue;
        }

        pending_tags = 0;

        match stack.last_mut() {
            Some(CborFrame::Definite(rem)) => {
                *rem = rem.saturating_sub(1);
            }
            Some(CborFrame::IndefArray) => {
                alloc_budget = alloc_budget.saturating_add(24);
            }
            Some(CborFrame::IndefMap { odd }) => {
                *odd = !*odd;
                alloc_budget = alloc_budget.saturating_add(24);
            }
            Some(CborFrame::IndefString { .. }) => unreachable!("handled above"),
            None => {}
        }

        match major {
            0 | 1 => {
                if arg.is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "indefinite length invalid for cbor integer",
                    ));
                }
            }
            2 | 3 => {
                // Byte string or UTF-8 string: charge fixed `String`/`Vec` header (24 B).
                alloc_budget = alloc_budget.saturating_add(24);
                match arg {
                    Some(n) => {
                        let len = usize::try_from(n).map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "cbor string length overflow",
                            )
                        })?;
                        if pos.checked_add(len).is_none_or(|end| end > buf.len()) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "truncated cbor string",
                            ));
                        }
                        pos += len;
                    }
                    None => {
                        if stack.len() >= max_depth {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "mainnet CBOR frame exceeds nesting depth budget",
                            ));
                        }
                        alloc_budget = alloc_budget.saturating_add(64);
                        stack.push(CborFrame::IndefString { major });
                    }
                }
            }
            4 | 5 => {
                if stack.len() >= max_depth {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "mainnet CBOR frame exceeds nesting depth budget",
                    ));
                }
                match arg {
                    Some(n) => {
                        let count = usize::try_from(n).map_err(|_| {
                            io::Error::new(io::ErrorKind::InvalidData, "cbor container overflow")
                        })?;
                        let elem_count = if major == 5 {
                            count.checked_mul(2).ok_or_else(|| {
                                io::Error::new(io::ErrorKind::InvalidData, "cbor map overflow")
                            })?
                        } else {
                            count
                        };
                        if elem_count > max_items {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "mainnet CBOR container exceeds item count budget",
                            ));
                        }
                        // Charge per-slot allocation overhead (24 B per `String`/`Vec` slot).
                        alloc_budget = alloc_budget.saturating_add(elem_count.saturating_mul(24));
                        if elem_count > 0 {
                            stack.push(CborFrame::Definite(elem_count));
                        }
                    }
                    None => {
                        alloc_budget = alloc_budget.saturating_add(64);
                        if major == 4 {
                            stack.push(CborFrame::IndefArray);
                        } else {
                            stack.push(CborFrame::IndefMap { odd: false });
                        }
                    }
                }
            }
            7 => {
                if arg.is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected cbor break code",
                    ));
                }
            }
            _ => unreachable!(),
        }

        if alloc_budget > max_container_budget {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mainnet CBOR frame exceeds container allocation budget",
            ));
        }

        while matches!(stack.last(), Some(CborFrame::Definite(0))) {
            stack.pop();
        }
    }

    if !top_level_seen || !stack.is_empty() || pending_tags > 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unterminated cbor value",
        ));
    }
    Ok(())
}

/// Zero-allocation CBOR structural pre-scan for inbound mainnet requests.
pub fn validate_cbor_request_budget(buf: &[u8]) -> io::Result<()> {
    validate_cbor_budget(
        buf,
        MAX_CBOR_REQUEST_ITEMS,
        MAX_CBOR_REQUEST_CONTAINER_BUDGET_BYTES,
        MAX_CBOR_DEPTH,
    )
}

/// Zero-allocation CBOR structural pre-scan that bounds nesting depth, total items, and
/// estimated heap container overhead BEFORE `cbor4ii::serde::from_slice` allocates `Vec`/`String`.
/// Defends against 10 MB arrays of empty strings causing 240+ MB heap amplification.
pub fn validate_cbor_response_budget(buf: &[u8]) -> io::Result<()> {
    validate_cbor_budget(
        buf,
        MAX_CBOR_RESPONSE_ITEMS,
        MAX_CBOR_RESPONSE_CONTAINER_BUDGET_BYTES,
        MAX_CBOR_DEPTH,
    )
}

#[async_trait]
impl request_response::Codec for MainnetCborCodec {
    type Protocol = StreamProtocol;
    type Request = NockchainRequest;
    type Response = NockchainResponse;

    async fn read_request<T>(&mut self, _: &Self::Protocol, io: &mut T) -> io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        let initial_permit = tokio::time::timeout(
            INBOUND_BUDGET_ACQUIRE_TIMEOUT,
            Arc::clone(&self.inbound_read_permits).acquire_owned(),
        )
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::WouldBlock,
                "timed out waiting for inbound mainnet read permit",
            )
        })?
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::BrokenPipe,
                "inbound mainnet read semaphore closed",
            )
        })?;
        let (buf, permit) = read_bounded_with_budget(
            io,
            self.request_size_max,
            initial_permit,
            &self.large_inbound_permits,
            &self.large_inbound_waiters,
            INBOUND_READ_BODY_TIMEOUT,
            INBOUND_CHUNK_IDLE_TIMEOUT,
            INBOUND_CHUNK_IDLE_TIMEOUT,
            INBOUND_BUDGET_ACQUIRE_TIMEOUT,
        )
        .await?;
        // Move `permit` into `spawn_blocking` so cancelling the future cannot release the
        // pre-read permit before CBOR decode buffers are freed.
        let req: Self::Request = if buf.len() > SMALL_READ_THRESHOLD_BYTES {
            tokio::task::spawn_blocking(move || -> io::Result<NockchainRequest> {
                let _permit = permit;
                validate_cbor_request_budget(&buf)?;
                cbor4ii::serde::from_slice::<NockchainRequest>(&buf)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
            })
            .await
            .map_err(|e| io::Error::other(format!("CBOR request decode worker failed: {e}")))??
        } else {
            let _permit = permit;
            validate_cbor_request_budget(&buf)?;
            cbor4ii::serde::from_slice(&buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?
        };
        if let NockchainRequest::BatchRequest { ref items, .. } = req {
            if items.len() > MAINNET_MAX_BATCH_ITEMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "mainnet BatchRequest item count {} exceeds max {MAINNET_MAX_BATCH_ITEMS}",
                        items.len()
                    ),
                ));
            }
        }
        Ok(req)
    }

    async fn read_response<T>(
        &mut self,
        _: &Self::Protocol,
        io: &mut T,
    ) -> io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        let initial_permit = tokio::time::timeout(
            OUTBOUND_BUDGET_ACQUIRE_TIMEOUT,
            Arc::clone(&self.small_outbound_permits).acquire_owned(),
        )
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::WouldBlock,
                "timed out waiting for outbound mainnet response read permit",
            )
        })?
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::BrokenPipe,
                "outbound mainnet response read semaphore closed",
            )
        })?;
        let (buf, permit) = read_bounded_with_budget(
            io,
            self.response_size_max,
            initial_permit,
            &self.large_outbound_permits,
            &self.large_outbound_waiters,
            OUTBOUND_RESPONSE_READ_TIMEOUT,
            OUTBOUND_RESPONSE_READ_TIMEOUT,
            OUTBOUND_CHUNK_IDLE_TIMEOUT,
            OUTBOUND_BUDGET_ACQUIRE_TIMEOUT,
        )
        .await?;
        if buf.len() > SMALL_READ_THRESHOLD_BYTES {
            tokio::task::spawn_blocking(move || -> io::Result<NockchainResponse> {
                let _permit = permit;
                validate_cbor_response_budget(&buf)?;
                cbor4ii::serde::from_slice::<NockchainResponse>(&buf)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
            })
            .await
            .map_err(|e| io::Error::other(format!("CBOR response decode worker failed: {e}")))?
        } else {
            let _permit = permit;
            validate_cbor_response_budget(&buf)?;
            cbor4ii::serde::from_slice(&buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        }
    }

    async fn write_request<T>(
        &mut self,
        _: &Self::Protocol,
        io: &mut T,
        req: Self::Request,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let bytes = if estimated_cbor_request_bytes(&req) > CBOR_WRITE_OFFLOAD_THRESHOLD {
            tokio::task::spawn_blocking(move || cbor4ii::serde::to_vec(Vec::new(), &req))
                .await
                .map_err(|e| io::Error::other(format!("CBOR request encode worker failed: {e}")))?
                .map_err(|e| io::Error::other(e.to_string()))?
        } else {
            cbor4ii::serde::to_vec(Vec::new(), &req)
                .map_err(|e| io::Error::other(e.to_string()))?
        };
        if (bytes.len() as u64) > self.request_size_max {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mainnet CBOR request exceeds cap",
            ));
        }
        io.write_all(&bytes).await?;
        Ok(())
    }

    async fn write_response<T>(
        &mut self,
        _: &Self::Protocol,
        io: &mut T,
        res: Self::Response,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let bytes = if estimated_cbor_response_bytes(&res) > CBOR_WRITE_OFFLOAD_THRESHOLD {
            tokio::task::spawn_blocking(move || cbor4ii::serde::to_vec(Vec::new(), &res))
                .await
                .map_err(|e| {
                    io::Error::other(format!("CBOR response encode worker failed: {e}"))
                })?
                .map_err(|e| io::Error::other(e.to_string()))?
        } else {
            cbor4ii::serde::to_vec(Vec::new(), &res)
                .map_err(|e| io::Error::other(e.to_string()))?
        };
        if (bytes.len() as u64) > self.response_size_max {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mainnet CBOR response exceeds cap",
            ));
        }
        io.write_all(&bytes).await?;
        Ok(())
    }
}

/// Protocol handle constant re-exported for clarity.
pub const MAINNET_REQ_RES_PROTOCOL: StreamProtocol = LEGACY_REQ_RES_PROTOCOL;

// =========================================================================
// EquiX PoW Construction & Verification (100% Parity with Mainnet)
// =========================================================================

fn canonical_batch_item_bytes(items: &[BatchRequestItem]) -> Result<Vec<u8>, P2pError> {
    if items.len() > MAINNET_MAX_BATCH_ITEMS {
        return Err(P2pError::Codec(format!(
            "batch item count {} exceeds max {MAINNET_MAX_BATCH_ITEMS}",
            items.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for item in items {
        if !seen.insert(item.item_id) {
            return Err(P2pError::Codec(format!(
                "duplicate batch item_id {}",
                item.item_id
            )));
        }
    }
    let count = u32::try_from(items.len())
        .map_err(|_| P2pError::Codec("batch item count exceeds u32".into()))?;
    let mut out = Vec::with_capacity(size_of::<u32>() + items.len() * 64);
    out.extend_from_slice(&count.to_le_bytes());
    for item in items {
        let len = u32::try_from(item.message.len())
            .map_err(|_| P2pError::Codec("batch item message exceeds u32".into()))?;
        out.extend_from_slice(&item.item_id.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&item.message);
    }
    Ok(out)
}

fn gen2_batch_pow_preimage(
    nonce: u64,
    sender: &PeerId,
    receiver: &PeerId,
    items: &[BatchRequestItem],
) -> Result<Vec<u8>, P2pError> {
    let sender_b = sender.to_bytes();
    let receiver_b = receiver.to_bytes();
    let items_b = canonical_batch_item_bytes(items)?;
    let mut buf = Vec::with_capacity(
        GEN2_BATCH_POW_DOMAIN_SEPARATOR.len()
            + size_of::<u64>()
            + sender_b.len()
            + receiver_b.len()
            + items_b.len(),
    );
    buf.extend_from_slice(GEN2_BATCH_POW_DOMAIN_SEPARATOR);
    buf.extend_from_slice(&nonce.to_le_bytes());
    buf.extend_from_slice(&sender_b);
    buf.extend_from_slice(&receiver_b);
    buf.extend_from_slice(&items_b);
    Ok(buf)
}

fn gossip_pow_preimage(nonce: u64, sender: &PeerId, receiver: &PeerId, message: &[u8]) -> Vec<u8> {
    let sender_b = sender.to_bytes();
    let receiver_b = receiver.to_bytes();
    let mut buf = Vec::with_capacity(
        GOSSIP_POW_DOMAIN_SEPARATOR.len()
            + size_of::<u64>()
            + sender_b.len()
            + receiver_b.len()
            + message.len(),
    );
    buf.extend_from_slice(GOSSIP_POW_DOMAIN_SEPARATOR);
    buf.extend_from_slice(&nonce.to_le_bytes());
    buf.extend_from_slice(&sender_b);
    buf.extend_from_slice(&receiver_b);
    buf.extend_from_slice(message);
    buf
}

fn make_equix_builder() -> equix::EquiXBuilder {
    equix::EquiXBuilder::new()
}

/// Build a valid EquiX-authenticated `NockchainRequest::BatchRequest` for `receiver`.
pub fn build_batch_request(
    local_peer_id: &PeerId,
    remote_peer_id: &PeerId,
    items: Vec<BatchRequestItem>,
) -> Result<NockchainRequest, P2pError> {
    let builder = make_equix_builder();
    let start_nonce: u64 = rand::thread_rng().gen();
    let mut nonce = start_nonce;
    let mut preimage = gen2_batch_pow_preimage(nonce, local_peer_id, remote_peer_id, &items)?;
    let nonce_off = GEN2_BATCH_POW_DOMAIN_SEPARATOR.len();
    loop {
        preimage[nonce_off..nonce_off + size_of::<u64>()].copy_from_slice(&nonce.to_le_bytes());
        if let Ok(sols) = builder.solve(&preimage) {
            if let Some(first) = sols.first() {
                return Ok(NockchainRequest::BatchRequest {
                    pow: first.to_bytes(),
                    nonce,
                    items,
                });
            }
        }
        nonce = nonce.wrapping_add(1);
        if nonce == start_nonce {
            return Err(P2pError::Codec("equix nonce space exhausted".into()));
        }
    }
}

/// Build an EquiX-authenticated `NockchainRequest::AuthenticatedGossip` for `receiver`.
pub fn build_gossip_request(
    local_peer_id: &PeerId,
    remote_peer_id: &PeerId,
    message: Vec<u8>,
) -> Result<NockchainRequest, P2pError> {
    let builder = make_equix_builder();
    let start_nonce: u64 = rand::thread_rng().gen();
    let mut nonce = start_nonce;
    let mut preimage = gossip_pow_preimage(nonce, local_peer_id, remote_peer_id, &message);
    let nonce_off = GOSSIP_POW_DOMAIN_SEPARATOR.len();
    loop {
        preimage[nonce_off..nonce_off + size_of::<u64>()].copy_from_slice(&nonce.to_le_bytes());
        if let Ok(sols) = builder.solve(&preimage) {
            if let Some(first) = sols.first() {
                return Ok(NockchainRequest::AuthenticatedGossip {
                    pow: first.to_bytes(),
                    nonce,
                    message: ByteBuf::from(message),
                });
            }
        }
        nonce = nonce.wrapping_add(1);
        if nonce == start_nonce {
            return Err(P2pError::Codec("equix nonce space exhausted".into()));
        }
    }
}

/// Verify the sender-bound EquiX PoW on an inbound `/nockchain-2-req-res` request.
pub fn verify_inbound_pow(
    req: &NockchainRequest,
    local_peer_id: &PeerId,
    remote_peer_id: &PeerId,
) -> Result<(), P2pError> {
    let builder = make_equix_builder();
    match req {
        NockchainRequest::BatchRequest { pow, nonce, items } => {
            let preimage = gen2_batch_pow_preimage(*nonce, remote_peer_id, local_peer_id, items)?;
            builder
                .verify_bytes(&preimage, pow)
                .map_err(|e| P2pError::Codec(format!("invalid batch EquiX PoW: {e}")))
        }
        NockchainRequest::AuthenticatedGossip {
            pow,
            nonce,
            message,
        } => {
            let preimage = gossip_pow_preimage(*nonce, remote_peer_id, local_peer_id, message);
            builder
                .verify_bytes(&preimage, pow)
                .map_err(|e| P2pError::Codec(format!("invalid gossip EquiX PoW: {e}")))
        }
    }
}

// =========================================================================
// Pure-`NounArena` Request Builders & Response Decoders (Zero `nockvm`!)
// =========================================================================

/// Encode `[%request [%block [%by-height height]]]`.
pub fn encode_block_by_height_req(height: u64) -> Result<ByteBuf, P2pError> {
    let mut arena = NounArena::new();
    let req_tag = arena.cord("request");
    let blk_tag = arena.cord("block");
    let by_h_tag = arena.cord("by-height");
    let h_atom = arena.atom_u64(height);
    let inner = arena.cell(by_h_tag, h_atom);
    let blk = arena.cell(blk_tag, inner);
    let root = arena.cell(req_tag, blk);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam block_by_height: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Encode `[%request [%block-with-txs [%by-height height]]]`.
pub fn encode_block_with_txs_by_height_req(height: u64) -> Result<ByteBuf, P2pError> {
    let mut arena = NounArena::new();
    let req_tag = arena.cord("request");
    let bwt_tag = arena.cord("block-with-txs");
    let by_h_tag = arena.cord("by-height");
    let h_atom = arena.atom_u64(height);
    let inner = arena.cell(by_h_tag, h_atom);
    let bwt = arena.cell(bwt_tag, inner);
    let root = arena.cell(req_tag, bwt);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam block_with_txs_by_height: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Encode `[%request [%block-with-txs [%by-range start_height len]]]`.
pub fn encode_block_range_with_txs_req(start_height: u64, len: u8) -> Result<ByteBuf, P2pError> {
    if len == 0 {
        return Err(P2pError::Codec("block range len must be >= 1".into()));
    }
    let mut arena = NounArena::new();
    let req_tag = arena.cord("request");
    let bwt_tag = arena.cord("block-with-txs");
    let by_r_tag = arena.cord("by-range");
    let start_atom = arena.atom_u64(start_height);
    let len_atom = arena.atom_u64(u64::from(len));
    let pair = arena.cell(start_atom, len_atom);
    let inner = arena.cell(by_r_tag, pair);
    let bwt = arena.cell(bwt_tag, inner);
    let root = arena.cell(req_tag, bwt);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam block_range_with_txs: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Encode `[%request [%block [%by-range start_height len]]]`.
pub fn encode_block_range_req(start_height: u64, len: u8) -> Result<ByteBuf, P2pError> {
    if len == 0 {
        return Err(P2pError::Codec("block range len must be >= 1".into()));
    }
    let mut arena = NounArena::new();
    let req_tag = arena.cord("request");
    let blk_tag = arena.cord("block");
    let by_r_tag = arena.cord("by-range");
    let start_atom = arena.atom_u64(start_height);
    let len_atom = arena.atom_u64(u64::from(len));
    let pair = arena.cell(start_atom, len_atom);
    let inner = arena.cell(by_r_tag, pair);
    let blk = arena.cell(blk_tag, inner);
    let root = arena.cell(req_tag, blk);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam block_range: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Encode `[%request [%raw-tx [%by-id tx_id]]]`.
pub fn encode_raw_tx_by_id_req(tx_id: Digest) -> Result<ByteBuf, P2pError> {
    let mut arena = NounArena::new();
    let req_tag = arena.cord("request");
    let rtx_tag = arena.cord("raw-tx");
    let by_id_tag = arena.cord("by-id");
    let id_noun = arena.encode_digest(&tx_id);
    let inner = arena.cell(by_id_tag, id_noun);
    let rtx = arena.cell(rtx_tag, inner);
    let root = arena.cell(req_tag, rtx);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam raw_tx_by_id: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Encode `[%request [%block [%elders [block_id peer_id]]]]`.
pub fn encode_elders_by_id_req(block_id: Digest, peer_id: &PeerId) -> Result<ByteBuf, P2pError> {
    let mut arena = NounArena::new();
    let req_tag = arena.cord("request");
    let blk_tag = arena.cord("block");
    let elders_tag = arena.cord("elders");
    let bid_noun = arena.encode_digest(&block_id);
    let pid_str = peer_id.to_string();
    let pid_noun = arena.cord(&pid_str);
    let pair = arena.cell(bid_noun, pid_noun);
    let inner = arena.cell(elders_tag, pair);
    let blk = arena.cell(blk_tag, inner);
    let root = arena.cell(req_tag, blk);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam elders_by_id: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Decoded inbound mainnet `/nockchain-2-req-res` batch request item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedMainnetRequest {
    BlockByHeight(u64),
    BlockWithTxsByHeight(u64),
    BlockRange { start_height: u64, len: u8 },
    BlockRangeWithTxs { start_height: u64, len: u8 },
    RawTxById(Digest),
    EldersById {
        block_id: Digest,
        peer_id: Option<PeerId>,
    },
}

/// Decode a jammed mainnet `[%request ...]` batch item payload into [`DecodedMainnetRequest`].
pub fn decode_mainnet_request_message(msg: &[u8]) -> Result<DecodedMainnetRequest, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, msg, CueBudget::CONTROL_FRAME, true)
        .map_err(|e| P2pError::Codec(format!("cue mainnet request failed: {e}")))?;
    let (req_tag, kind_node) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("request root not cell: {e}")))?;
    let req_bytes = arena
        .as_atom_bytes_le(req_tag)
        .map_err(|e| P2pError::Codec(format!("request tag not atom: {e}")))?;
    if req_bytes != b"request" {
        return Err(P2pError::Codec("missing %request tag".into()));
    }

    let (kind_tag, body_node) = arena
        .as_cell(kind_node)
        .map_err(|e| P2pError::Codec(format!("request kind not cell: {e}")))?;
    let kind_bytes = arena
        .as_atom_bytes_le(kind_tag)
        .map_err(|e| P2pError::Codec(format!("request kind tag not atom: {e}")))?;

    match kind_bytes.as_slice() {
        b"block" => {
            let (sub_tag, sub_val) = arena
                .as_cell(body_node)
                .map_err(|e| P2pError::Codec(format!("block request body not cell: {e}")))?;
            let sub_bytes = arena
                .as_atom_bytes_le(sub_tag)
                .map_err(|e| P2pError::Codec(format!("block request sub-tag not atom: {e}")))?;
            match sub_bytes.as_slice() {
                b"by-height" => {
                    let h = arena
                        .as_u64(sub_val)
                        .map_err(|e| P2pError::Codec(format!("block by-height invalid: {e}")))?;
                    Ok(DecodedMainnetRequest::BlockByHeight(h))
                }
                b"by-range" => {
                    let (start_n, len_n) = arena
                        .as_cell(sub_val)
                        .map_err(|e| P2pError::Codec(format!("block by-range not cell: {e}")))?;
                    let start_height = arena
                        .as_u64(start_n)
                        .map_err(|e| P2pError::Codec(format!("range start invalid: {e}")))?;
                    let len_u64 = arena
                        .as_u64(len_n)
                        .map_err(|e| P2pError::Codec(format!("range len invalid: {e}")))?;
                    let len = u8::try_from(len_u64).map_err(|_| {
                        P2pError::Codec(format!("block range len {len_u64} exceeds u8"))
                    })?;
                    if len == 0 {
                        return Err(P2pError::Codec("block range len must be >= 1".into()));
                    }
                    Ok(DecodedMainnetRequest::BlockRange { start_height, len })
                }
                b"elders" => {
                    let (bid_n, pid_n) = arena
                        .as_cell(sub_val)
                        .map_err(|e| P2pError::Codec(format!("elders body not cell: {e}")))?;
                    let block_id = arena
                        .as_digest(bid_n)
                        .map_err(|e| P2pError::Codec(format!("elders block_id invalid: {e}")))?;
                    let pid_bytes = arena
                        .as_atom_bytes_le(pid_n)
                        .map_err(|e| P2pError::Codec(format!("elders peer_id not atom: {e}")))?;
                    let peer_id = if pid_bytes.is_empty() {
                        None
                    } else {
                        let s = String::from_utf8(pid_bytes).map_err(|e| {
                            P2pError::Codec(format!("elders peer_id non-utf8: {e}"))
                        })?;
                        Some(PeerId::from_str(&s).map_err(|e| {
                            P2pError::Codec(format!("elders peer_id parse error: {e}"))
                        })?)
                    };
                    Ok(DecodedMainnetRequest::EldersById { block_id, peer_id })
                }
                _ => Err(P2pError::Codec(format!(
                    "unknown %block request tag: {:?}",
                    String::from_utf8_lossy(&sub_bytes)
                ))),
            }
        }
        b"block-with-txs" => {
            let (sub_tag, sub_val) = arena.as_cell(body_node).map_err(|e| {
                P2pError::Codec(format!("block-with-txs request body not cell: {e}"))
            })?;
            let sub_bytes = arena.as_atom_bytes_le(sub_tag).map_err(|e| {
                P2pError::Codec(format!("block-with-txs sub-tag not atom: {e}"))
            })?;
            match sub_bytes.as_slice() {
                b"by-height" => {
                    let h = arena.as_u64(sub_val).map_err(|e| {
                        P2pError::Codec(format!("block-with-txs by-height invalid: {e}"))
                    })?;
                    Ok(DecodedMainnetRequest::BlockWithTxsByHeight(h))
                }
                b"by-range" => {
                    let (start_n, len_n) = arena.as_cell(sub_val).map_err(|e| {
                        P2pError::Codec(format!("block-with-txs by-range not cell: {e}"))
                    })?;
                    let start_height = arena
                        .as_u64(start_n)
                        .map_err(|e| P2pError::Codec(format!("range start invalid: {e}")))?;
                    let len_u64 = arena
                        .as_u64(len_n)
                        .map_err(|e| P2pError::Codec(format!("range len invalid: {e}")))?;
                    let len = u8::try_from(len_u64).map_err(|_| {
                        P2pError::Codec(format!("block-with-txs range len {len_u64} exceeds u8"))
                    })?;
                    if len == 0 {
                        return Err(P2pError::Codec(
                            "block-with-txs range len must be >= 1".into(),
                        ));
                    }
                    Ok(DecodedMainnetRequest::BlockRangeWithTxs { start_height, len })
                }
                _ => Err(P2pError::Codec(format!(
                    "unknown %block-with-txs request tag: {:?}",
                    String::from_utf8_lossy(&sub_bytes)
                ))),
            }
        }
        b"raw-tx" => {
            let (sub_tag, sub_val) = arena
                .as_cell(body_node)
                .map_err(|e| P2pError::Codec(format!("raw-tx request body not cell: {e}")))?;
            let sub_bytes = arena
                .as_atom_bytes_le(sub_tag)
                .map_err(|e| P2pError::Codec(format!("raw-tx sub-tag not atom: {e}")))?;
            if sub_bytes != b"by-id" {
                return Err(P2pError::Codec(format!(
                    "expected %by-id in %raw-tx request, got {:?}",
                    String::from_utf8_lossy(&sub_bytes)
                )));
            }
            let tx_id = arena
                .as_digest(sub_val)
                .map_err(|e| P2pError::Codec(format!("raw-tx by-id digest invalid: {e}")))?;
            Ok(DecodedMainnetRequest::RawTxById(tx_id))
        }
        _ => Err(P2pError::Codec(format!(
            "unknown mainnet request kind: {:?}",
            String::from_utf8_lossy(&kind_bytes)
        ))),
    }
}

/// Decoded mainnet `[%heard-elders [oldest_height ids]]` payload (`ids` ordered newest-to-oldest).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedHeardElders {
    pub oldest_height: u64,
    pub block_ids: Vec<Digest>,
}

/// Encode `[%heard-elders [oldest_height ids]]` matching legacy `nockchain` (`ids` newest-to-oldest).
pub fn encode_heard_elders_message(
    oldest_height: u64,
    block_ids: &[Digest],
) -> Result<ByteBuf, P2pError> {
    if block_ids.len() > HEARD_ELDERS_MAX_IDS {
        return Err(P2pError::Codec(format!(
            "heard-elders id count {} exceeds max {}",
            block_ids.len(),
            HEARD_ELDERS_MAX_IDS
        )));
    }
    let mut arena = NounArena::new();
    let id_nodes: Vec<_> = block_ids.iter().map(|d| arena.encode_digest(d)).collect();
    let list_node = arena.list(&id_nodes);
    let oldest_node = arena.atom_u64(oldest_height);
    let payload = arena.cell(oldest_node, list_node);
    let tag = arena.cord("heard-elders");
    let root = arena.cell(tag, payload);
    let bytes = jam(&arena, root)
        .map_err(|e| P2pError::Codec(format!("jam heard-elders failed: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Decode `[%heard-elders [oldest_height ids]]` into [`DecodedHeardElders`].
pub fn decode_heard_elders_message(msg: &[u8]) -> Result<DecodedHeardElders, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, msg, CueBudget::CONTROL_FRAME, true)
        .map_err(|e| P2pError::Codec(format!("cue heard-elders failed: {e}")))?;
    let (head, tail) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("heard-elders root not cell: {e}")))?;
    let tag_bytes = arena
        .as_atom_bytes_le(head)
        .map_err(|e| P2pError::Codec(format!("heard-elders tag not atom: {e}")))?;
    if tag_bytes != b"heard-elders" {
        return Err(P2pError::Codec(format!(
            "expected %heard-elders tag, got {:?}",
            String::from_utf8_lossy(&tag_bytes)
        )));
    }
    let (oldest_node, list_node) = arena
        .as_cell(tail)
        .map_err(|e| P2pError::Codec(format!("heard-elders payload not cell: {e}")))?;
    let oldest_height = arena
        .as_u64(oldest_node)
        .map_err(|e| P2pError::Codec(format!("heard-elders oldest invalid: {e}")))?;
    let id_nodes = arena
        .as_list(list_node, HEARD_ELDERS_MAX_IDS)
        .map_err(|e| P2pError::Codec(format!("heard-elders ids list invalid: {e}")))?;
    let mut block_ids = Vec::with_capacity(id_nodes.len());
    for n in id_nodes {
        block_ids.push(
            arena
                .as_digest(n)
                .map_err(|e| P2pError::Codec(format!("heard-elders digest invalid: {e}")))?,
        );
    }
    Ok(DecodedHeardElders {
        oldest_height,
        block_ids,
    })
}

/// Decoded inbound mainnet `[%heard-block page]` payload.
#[derive(Clone, Debug)]
pub struct DecodedHeardBlock {
    pub height: u64,
    pub digest: Digest,
    pub parent: Digest,
    pub accumulated_work: BigNum,
    /// Jammed bare `page` noun (with inline `pow` still embedded; `BlockValidator` splits
    /// and verifies it cleanly!).
    pub page_jam: Vec<u8>,
    pub tx_ids: Vec<Digest>,
}

/// Decode a mainnet `[%heard-block page]` jammed payload into [`DecodedHeardBlock`].
pub fn decode_heard_block_message(msg: &[u8]) -> Result<DecodedHeardBlock, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, msg, CueBudget::DEFAULT_WIRE, true)
        .map_err(|e| P2pError::Codec(format!("cue heard-block failed: {e}")))?;
    let (head, tail) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("heard-block root not cell: {e}")))?;
    let tag_bytes = arena
        .as_atom_bytes_le(head)
        .map_err(|e| P2pError::Codec(format!("heard-block tag not atom: {e}")))?;
    if tag_bytes != b"heard-block" {
        return Err(P2pError::Codec(format!(
            "expected %heard-block tag, got {:?}",
            String::from_utf8_lossy(&tag_bytes)
        )));
    }
    let page = Page::decode_wire_noun(&arena, tail)
        .map_err(|e| P2pError::Codec(format!("Page::decode_wire_noun failed: {e}")))?;
    let page_jam = jam(&arena, tail)
        .map_err(|e| P2pError::Codec(format!("re-jam bare page failed: {e}")))?
        .bytes;
    Ok(DecodedHeardBlock {
        height: page.height,
        digest: page.digest,
        parent: page.parent,
        accumulated_work: page.accumulated_work,
        page_jam,
        tx_ids: page.tx_ids,
    })
}

/// Split result from a single-pass `[%heard-block page]` unwrap.
pub struct UnwrappedHeardBlockParts {
    pub height: u64,
    pub digest: Digest,
    pub tx_ids: Vec<Digest>,
    pub raw_header_jam: Vec<u8>,
    pub raw_pow_jam: Option<Vec<u8>>,
}

/// Single-pass unwrap of `[%heard-block page]` directly into `(raw_header_jam_without_pow,
/// raw_pow_jam)` WITHOUT decoding `PowArtifact` or re-jamming the combined page.
///
/// Enforces exact wire canonicality (`u.pow`, when present, MUST be a cell; rejects local-page
/// atom `u.pow`), eliminating 1 full 200 KB..1 MB PoW `cue`, 1-2 `jam`s, and 1 discarded
/// `PowArtifact::decode_noun` on every synced mainnet block.
pub fn unwrap_heard_block_to_wire_parts(msg: &[u8]) -> Result<UnwrappedHeardBlockParts, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, msg, CueBudget::DEFAULT_WIRE, true)
        .map_err(|e| P2pError::Codec(format!("cue heard-block failed: {e}")))?;
    let (head, page_id) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("heard-block root not cell: {e}")))?;
    let tag_bytes = arena
        .as_atom_bytes_le(head)
        .map_err(|e| P2pError::Codec(format!("heard-block tag not atom: {e}")))?;
    if tag_bytes != b"heard-block" {
        return Err(P2pError::Codec(format!(
            "expected %heard-block tag, got {:?}",
            String::from_utf8_lossy(&tag_bytes)
        )));
    }

    let (page_head, page_tail) = arena
        .as_cell(page_id)
        .map_err(|e| P2pError::Codec(format!("page root not cell: {e}")))?;
    let (is_v1, body) = if arena.is_atom(page_head) {
        let v = arena
            .as_u64(page_head)
            .map_err(|e| P2pError::Codec(format!("invalid page version: {e}")))?;
        if v != 1 {
            return Err(P2pError::Codec(format!("unsupported page version {v}")));
        }
        (true, page_tail)
    } else {
        (false, page_id)
    };

    let (digest_id, pow_and_tail) = arena
        .as_cell(body)
        .map_err(|e| P2pError::Codec(format!("page missing digest/tail: {e}")))?;
    let (pow_id, body_tail_id) = arena
        .as_cell(pow_and_tail)
        .map_err(|e| P2pError::Codec(format!("page missing pow/tail: {e}")))?;
    let digest = arena
        .as_digest(digest_id)
        .map_err(|e| P2pError::Codec(format!("invalid page digest: {e}")))?;
    let [_, txids_id, _, _, _, _, _, height_id, _] = arena
        .as_tuple::<9>(body_tail_id)
        .map_err(|e| P2pError::Codec(format!("invalid page body tuple: {e}")))?;
    let height = arena
        .as_u64(height_id)
        .map_err(|e| P2pError::Codec(format!("invalid page height: {e}")))?;
    let tx_nodes = nockr_primitives::zoon::decode_zset_tap(&arena, txids_id, 100_000)
        .map_err(|e| P2pError::Codec(format!("invalid page tx_ids z-set: {e}")))?;
    let mut tx_ids = Vec::with_capacity(tx_nodes.len());
    for tn in tx_nodes {
        tx_ids.push(
            arena
                .as_digest(tn)
                .map_err(|e| P2pError::Codec(format!("invalid page tx_id digest: {e}")))?,
        );
    }

    let raw_pow_jam = match arena
        .as_unit(pow_id)
        .map_err(|e| P2pError::Codec(format!("invalid page pow unit: {e}")))?
    {
        None => None,
        Some(p_id) => {
            if arena.is_atom(p_id) {
                return Err(P2pError::Codec(
                    "wire page pow must be a cell (local-page atom pow rejected)".into(),
                ));
            }
            Some(
                jam(&arena, p_id)
                    .map_err(|e| P2pError::Codec(format!("jam split pow failed: {e}")))?
                    .bytes,
            )
        }
    };

    // Build compact PoW-stripped header (`pow = 0`) directly in `arena` (~250 B) and jam once.
    let pow_none = arena.atom_u64(0);
    let stripped_pow_and_tail = arena.cell(pow_none, body_tail_id);
    let stripped_body = arena.cell(digest_id, stripped_pow_and_tail);
    let stripped_root = if is_v1 {
        let v1 = arena.atom_u64(1);
        arena.cell(v1, stripped_body)
    } else {
        stripped_body
    };
    let raw_header_jam = jam(&arena, stripped_root)
        .map_err(|e| P2pError::Codec(format!("jam stripped header failed: {e}")))?
        .bytes;

    Ok(UnwrappedHeardBlockParts {
        height,
        digest,
        tx_ids,
        raw_header_jam,
        raw_pow_jam,
    })
}

/// Decode a mainnet `[%heard-tx raw-tx]` jammed payload into bare jammed `raw-tx` bytes.
///
/// Uses [`CueBudget::CONSENSUS_TX`] so solicited block-sync transaction fetches can decode
/// deep `hax` preimages or large `SpendCondition` lists committed by earlier Hoon miners
/// (prior to `nockchain/nockchain#237`) without splitting the chain (unsolicited gossip keeps
/// `CueBudget::DEFAULT_WIRE`).
pub fn decode_heard_tx_message(msg: &[u8]) -> Result<Vec<u8>, P2pError> {
    let mut arena = NounArena::new();
    // Reserve small envelope headroom above `CONSENSUS_TX` for the outer `[%heard-tx raw-tx]` cell
    // so solicited block-sync fetches can decode any valid `16_000_000`-logical-node consensus tx.
    let mut budget = CueBudget::CONSENSUS_TX;
    budget.max_logical_nodes = budget.max_logical_nodes.saturating_add(16);
    budget.max_depth = budget.max_depth.saturating_add(4);
    let root = cue_with_budget(&mut arena, msg, budget, true)
        .map_err(|e| P2pError::Codec(format!("cue heard-tx failed: {e}")))?;
    let (head, tail) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("heard-tx root not cell: {e}")))?;
    let tag_bytes = arena
        .as_atom_bytes_le(head)
        .map_err(|e| P2pError::Codec(format!("heard-tx tag not atom: {e}")))?;
    if tag_bytes != b"heard-tx" {
        return Err(P2pError::Codec(format!(
            "expected %heard-tx tag, got {:?}",
            String::from_utf8_lossy(&tag_bytes)
        )));
    }
    let raw_jam = jam(&arena, tail)
        .map_err(|e| P2pError::Codec(format!("re-jam bare raw-tx failed: {e}")))?
        .bytes;
    Ok(raw_jam)
}

/// Decode an inbound `AuthenticatedGossip` message (`[%heard-block page]` or `[%heard-tx raw-tx]`).
pub enum DecodedGossip {
    Block(DecodedHeardBlock),
    Tx(Vec<u8>),
    Other,
}

pub fn decode_gossip_message(msg: &[u8]) -> Result<DecodedGossip, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, msg, CueBudget::DEFAULT_WIRE, true)
        .map_err(|e| P2pError::Codec(format!("cue gossip failed: {e}")))?;
    let (head, tail) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("gossip root not cell: {e}")))?;
    let tag_bytes = arena
        .as_atom_bytes_le(head)
        .map_err(|e| P2pError::Codec(format!("gossip tag not atom: {e}")))?;
    if tag_bytes == b"heard-block" {
        let page = Page::decode_wire_noun(&arena, tail)
            .map_err(|e| P2pError::Codec(format!("gossip Page::decode_wire_noun failed: {e}")))?;
        let page_jam = jam(&arena, tail)
            .map_err(|e| P2pError::Codec(format!("re-jam gossip page failed: {e}")))?
            .bytes;
        Ok(DecodedGossip::Block(DecodedHeardBlock {
            height: page.height,
            digest: page.digest,
            parent: page.parent,
            accumulated_work: page.accumulated_work,
            page_jam,
            tx_ids: page.tx_ids,
        }))
    } else if tag_bytes == b"heard-tx" {
        let raw_jam = jam(&arena, tail)
            .map_err(|e| P2pError::Codec(format!("re-jam gossip raw-tx failed: {e}")))?
            .bytes;
        Ok(DecodedGossip::Tx(raw_jam))
    } else {
        Ok(DecodedGossip::Other)
    }
}

/// Encode `[%heard-block page]` from bare `page_jam` (used when serving mainnet peers).
pub fn encode_heard_block_message(page_jam: &[u8]) -> Result<ByteBuf, P2pError> {
    encode_heard_block_with_pow_message(page_jam, None)
}

/// Encode `[%heard-block full_page]` by splicing an optional external `raw_pow_jam` (stored
/// separately in `proofs.seg`) back into the page's `pow` slot as a cued Hoon unit `[0 pow]`,
/// ensuring 100% wire compatibility with legacy `nockchain` peers.
pub fn encode_heard_block_with_pow_message(
    raw_header_jam: &[u8],
    raw_pow_jam: Option<&[u8]>,
) -> Result<ByteBuf, P2pError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, raw_header_jam, CueBudget::DEFAULT_WIRE, false)
        .map_err(|e| P2pError::Codec(format!("cue page_jam failed: {e}")))?;
    let (head, tail) = arena
        .as_cell(root)
        .map_err(|e| P2pError::Codec(format!("page root not cell: {e}")))?;
    let (is_v1, body) = if arena.is_atom(head) {
        let ver = arena
            .as_u64(head)
            .map_err(|e| P2pError::Codec(format!("page version invalid: {e}")))?;
        if ver != 1 {
            return Err(P2pError::Codec(format!("unsupported page version {ver}")));
        }
        (true, tail)
    } else {
        (false, root)
    };

    let (digest_id, pow_and_rest) = arena
        .as_cell(body)
        .map_err(|e| P2pError::Codec(format!("page body not cell: {e}")))?;
    let (pow_unit_id, rest_tail) = arena
        .as_cell(pow_and_rest)
        .map_err(|e| P2pError::Codec(format!("page pow/tail not cell: {e}")))?;

    let effective_pow_unit = match arena
        .as_unit(pow_unit_id)
        .map_err(|e| P2pError::Codec(format!("page pow unit invalid: {e}")))?
    {
        Some(inner) => {
            if arena.is_atom(inner) {
                // `local-page` format stores jammed pow as an atom; cue it for wire `page`.
                let jammed_pow = arena
                    .as_atom_bytes_le(inner)
                    .map_err(|e| P2pError::Codec(format!("local-page pow atom invalid: {e}")))?;
                let cued_pow =
                    cue_with_budget(&mut arena, &jammed_pow, CueBudget::DEFAULT_WIRE, false)
                        .map_err(|e| P2pError::Codec(format!("cue local-page pow failed: {e}")))?;
                let zero = arena.atom_u64(0);
                arena.cell(zero, cued_pow)
            } else {
                pow_unit_id
            }
        }
        None => {
            if let Some(pow_bytes) = raw_pow_jam {
                let cued_pow =
                    cue_with_budget(&mut arena, pow_bytes, CueBudget::DEFAULT_WIRE, false)
                        .map_err(|e| P2pError::Codec(format!("cue external pow_jam failed: {e}")))?;
                let zero = arena.atom_u64(0);
                arena.cell(zero, cued_pow)
            } else {
                pow_unit_id
            }
        }
    };

    let new_pow_and_rest = arena.cell(effective_pow_unit, rest_tail);
    let new_body = arena.cell(digest_id, new_pow_and_rest);
    let page_id = if is_v1 {
        let v1_atom = arena.atom_u64(1);
        arena.cell(v1_atom, new_body)
    } else {
        new_body
    };
    let tag = arena.cord("heard-block");
    let wrapped = arena.cell(tag, page_id);
    let bytes = jam(&arena, wrapped)
        .map_err(|e| P2pError::Codec(format!("jam heard-block failed: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

/// Encode `[%heard-tx raw-tx]` from bare `raw_tx_jam` (used when serving mainnet peers).
pub fn encode_heard_tx_message(raw_tx_jam: &[u8]) -> Result<ByteBuf, P2pError> {
    let mut arena = NounArena::new();
    let tx_id = cue_with_budget(&mut arena, raw_tx_jam, CueBudget::CONSENSUS_TX, false)
        .map_err(|e| P2pError::Codec(format!("cue raw_tx_jam failed: {e}")))?;
    let tag = arena.cord("heard-tx");
    let wrapped = arena.cell(tag, tx_id);
    let bytes = jam(&arena, wrapped)
        .map_err(|e| P2pError::Codec(format!("jam heard-tx failed: {e}")))?
        .bytes;
    Ok(ByteBuf::from(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mainnet_equix_batch_pow_and_cbor_roundtrip() {
        let k1 = libp2p::identity::Keypair::generate_ed25519();
        let k2 = libp2p::identity::Keypair::generate_ed25519();
        let p1 = PeerId::from(k1.public());
        let p2 = PeerId::from(k2.public());

        let msg = encode_block_range_with_txs_req(100, 16).expect("encode range");
        let req = build_batch_request(
            &p1,
            &p2,
            vec![BatchRequestItem {
                item_id: 1,
                message: msg,
            }],
        )
        .expect("solve equix pow");

        let encoded = cbor4ii::serde::to_vec(Vec::new(), &req).expect("cbor encode");
        let decoded: NockchainRequest =
            cbor4ii::serde::from_slice(&encoded).expect("cbor decode");
        assert_eq!(req, decoded);
        verify_inbound_pow(&decoded, &p2, &p1).expect("verify equix pow");
        // Wrong receiver MUST fail PoW verification!
        assert!(verify_inbound_pow(&decoded, &p1, &p2).is_err());
    }

    #[test]
    fn mainnet_request_and_elders_codecs_roundtrip() {
        let peer = PeerId::random();
        let d1 = Digest::from_u64s([1, 2, 3, 4, 5]).expect("d1");
        let d2 = Digest::from_u64s([6, 7, 8, 9, 10]).expect("d2");

        let m_bh = encode_block_by_height_req(42).expect("bh");
        assert_eq!(
            decode_mainnet_request_message(&m_bh).expect("dec bh"),
            DecodedMainnetRequest::BlockByHeight(42)
        );

        let m_bwt = encode_block_with_txs_by_height_req(99).expect("bwt");
        assert_eq!(
            decode_mainnet_request_message(&m_bwt).expect("dec bwt"),
            DecodedMainnetRequest::BlockWithTxsByHeight(99)
        );

        let m_br = encode_block_range_req(10, 5).expect("br");
        assert_eq!(
            decode_mainnet_request_message(&m_br).expect("dec br"),
            DecodedMainnetRequest::BlockRange {
                start_height: 10,
                len: 5
            }
        );

        let m_brwt = encode_block_range_with_txs_req(100, 32).expect("brwt");
        assert_eq!(
            decode_mainnet_request_message(&m_brwt).expect("dec brwt"),
            DecodedMainnetRequest::BlockRangeWithTxs {
                start_height: 100,
                len: 32
            }
        );

        let m_tx = encode_raw_tx_by_id_req(d1).expect("tx");
        assert_eq!(
            decode_mainnet_request_message(&m_tx).expect("dec tx"),
            DecodedMainnetRequest::RawTxById(d1)
        );

        let m_eld = encode_elders_by_id_req(d2, &peer).expect("eld");
        assert_eq!(
            decode_mainnet_request_message(&m_eld).expect("dec eld"),
            DecodedMainnetRequest::EldersById {
                block_id: d2,
                peer_id: Some(peer),
            }
        );

        let heard_eld = encode_heard_elders_message(50, &[d2, d1]).expect("heard eld");
        let dec_eld = decode_heard_elders_message(&heard_eld).expect("dec heard eld");
        assert_eq!(dec_eld.oldest_height, 50);
        assert_eq!(dec_eld.block_ids, vec![d2, d1]);
    }

    #[test]
    fn wire_decoders_reject_non_canonical_local_page_atom_pow() {
        use nockr_primitives::block::CoinbaseSplit;

        // Build a minimal v0 page whose `pow` is a `local-page` atom unit `[0 <atom>]`
        // instead of a canonical wire cell `[0 [proof-cell...]]`.
        let page = Page {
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
        let mut arena = NounArena::new();
        let digest_n = arena.encode_digest(&page.digest);
        let zero = arena.atom_u64(0);
        // Non-canonical `local-page` atom inside `[0 u.pow]`!
        let bogus_pow_atom = arena.atom_u64(0x1234_5678);
        let pow_unit = arena.cell(zero, bogus_pow_atom);
        let tail = page.encode_body_tail_noun(&mut arena).expect("encode tail");
        let pow_and_tail = arena.cell(pow_unit, tail);
        let body = arena.cell(digest_n, pow_and_tail);
        let tag = arena.cord("heard-block");
        let wrapped = arena.cell(tag, body);
        let raw = jam(&arena, wrapped).expect("jam").bytes;

        assert!(
            decode_heard_block_message(&raw).is_err(),
            "decode_heard_block_message MUST reject local-page atom pow on P2P wire"
        );
        assert!(
            decode_gossip_message(&raw).is_err(),
            "decode_gossip_message MUST reject local-page atom pow on P2P wire"
        );
        assert!(
            unwrap_heard_block_to_wire_parts(&raw).is_err(),
            "unwrap_heard_block_to_wire_parts MUST reject local-page atom pow on P2P wire"
        );

        // Positive case: canonical wire cell `pow` splits cleanly into stripped header
        // (`pow == None`) + raw PoW jam matching full decode!
        let mut arena_ok = NounArena::new();
        let d_n = arena_ok.encode_digest(&page.digest);
        let z_ok = arena_ok.atom_u64(0);
        let pow_a = arena_ok.atom_u64(11);
        let pow_b = arena_ok.atom_u64(22);
        let pow_cell = arena_ok.cell(pow_a, pow_b);
        let pow_unit_ok = arena_ok.cell(z_ok, pow_cell);
        let tail_ok = page
            .encode_body_tail_noun(&mut arena_ok)
            .expect("encode tail ok");
        let pow_and_tail_ok = arena_ok.cell(pow_unit_ok, tail_ok);
        let body_ok = arena_ok.cell(d_n, pow_and_tail_ok);
        let tag_ok = arena_ok.cord("heard-block");
        let wrapped_ok = arena_ok.cell(tag_ok, body_ok);
        let raw_ok = jam(&arena_ok, wrapped_ok).expect("jam ok").bytes;

        let parts = unwrap_heard_block_to_wire_parts(&raw_ok).expect("unwrap valid wire parts");
        assert_eq!(parts.height, page.height);
        assert_eq!(parts.digest, page.digest);
        let dec_hdr = Page::decode_jam(&parts.raw_header_jam).expect("decode stripped header");
        assert_eq!(dec_hdr.digest, page.digest);
        assert!(dec_hdr.pow.is_none(), "stripped header jam must clear pow");
        let raw_pow = parts.raw_pow_jam.expect("raw_pow_jam present");
        let mut check_a = NounArena::new();
        let pow_root =
            cue_with_budget(&mut check_a, &raw_pow, CueBudget::DEFAULT_WIRE, true).expect("cue pow");
        let (pa, pb) = check_a.as_cell(pow_root).expect("pow cell");
        assert_eq!(check_a.as_u64(pa).expect("pa"), 11);
        assert_eq!(check_a.as_u64(pb).expect("pb"), 22);
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_enforces_pre_read_permit() {
        use futures::io::Cursor;
        use libp2p::request_response::Codec;

        let sem = Arc::new(Semaphore::new(1));
        let mut codec = MainnetCborCodec::new(Arc::clone(&sem));
        let k1 = libp2p::identity::Keypair::generate_ed25519();
        let k2 = libp2p::identity::Keypair::generate_ed25519();
        let p1 = PeerId::from(k1.public());
        let p2 = PeerId::from(k2.public());
        let req = build_gossip_request(&p1, &p2, b"hello".to_vec()).expect("gossip req");

        let mut wire = Vec::new();
        codec
            .write_request(&MAINNET_REQ_RES_PROTOCOL, &mut wire, req.clone())
            .await
            .expect("write_request");

        let held = Arc::clone(&sem).acquire_owned().await.expect("acquire permit");
        let mut waiter_codec = MainnetCborCodec::new(Arc::clone(&sem));
        let task = tokio::spawn(async move {
            let mut cur = Cursor::new(wire);
            waiter_codec
                .read_request(&MAINNET_REQ_RES_PROTOCOL, &mut cur)
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !task.is_finished(),
            "MainnetCborCodec::read_request MUST wait for pre-read semaphore permit"
        );
        drop(held);
        let decoded = task.await.expect("join").expect("read_request");
        assert_eq!(decoded, req);
    }

    struct StalledAsyncRead;

    impl AsyncRead for StalledAsyncRead {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut [u8],
        ) -> std::task::Poll<io::Result<usize>> {
            std::task::Poll::Pending
        }
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_times_out_idle_slowloris_stream_and_releases_permit() {
        use libp2p::request_response::Codec;

        let sem = Arc::new(Semaphore::new(1));
        let mut codec = MainnetCborCodec::new(Arc::clone(&sem));
        let mut stalled = StalledAsyncRead;
        let t0 = tokio::time::Instant::now();

        let err = codec
            .read_request(&MAINNET_REQ_RES_PROTOCOL, &mut stalled)
            .await
            .expect_err("idle Slowloris CBOR stream MUST time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            t0.elapsed() <= INBOUND_READ_BODY_TIMEOUT + Duration::from_secs(2),
            "Slowloris CBOR stream took {:?} > {:?}",
            t0.elapsed(),
            INBOUND_READ_BODY_TIMEOUT
        );
        assert_eq!(
            sem.available_permits(),
            1,
            "timed-out Slowloris CBOR stream MUST release its pre-read permit immediately"
        );
    }

    #[test]
    fn s1_solicited_heard_tx_accepts_deep_preimage_while_unsolicited_gossip_rejects() {
        let mut arena = NounArena::new();
        let zero = arena.atom_u64(0);
        let mut deep = zero;
        for _ in 0..65_537 {
            deep = arena.cell(zero, deep);
        }
        let raw_tx_jam = jam(&arena, deep).expect("jam deep").bytes;

        // Solicited block-sync encode/decode (`CONSENSUS_TX`) accepts depth 65,537.
        let wire = encode_heard_tx_message(&raw_tx_jam).expect("encode deep heard-tx");
        let decoded = decode_heard_tx_message(&wire).expect("decode deep heard-tx");
        assert_eq!(decoded, raw_tx_jam);

        // Unsolicited P2P gossip (`DEFAULT_WIRE`) still fails closed at depth 65,536.
        let Err(err) = decode_gossip_message(&wire) else {
            panic!("unsolicited gossip must reject depth 65,537");
        };
        assert!(
            err.to_string().contains("depth"),
            "expected depth error on deep gossip, got: {err}"
        );
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_upgrades_large_reads_and_releases_small_slot() {
        use futures::io::Cursor;
        use libp2p::request_response::Codec;

        let small_sem = Arc::new(Semaphore::new(1));
        let large_sem = Arc::new(Semaphore::new(1));
        let mut codec =
            MainnetCborCodec::with_large_inbound_permits(Arc::clone(&small_sem), Arc::clone(&large_sem));

        let k1 = libp2p::identity::Keypair::generate_ed25519();
        let k2 = libp2p::identity::Keypair::generate_ed25519();
        let p1 = PeerId::from(k1.public());
        let p2 = PeerId::from(k2.public());
        let payload = vec![0xabu8; SMALL_READ_THRESHOLD_BYTES + 4096];
        let req = build_gossip_request(&p1, &p2, payload).expect("large gossip req");

        let mut wire = Vec::new();
        codec
            .write_request(&MAINNET_REQ_RES_PROTOCOL, &mut wire, req.clone())
            .await
            .expect("write_request");
        assert!(wire.len() > SMALL_READ_THRESHOLD_BYTES);

        // Hold the sole large slot; large inbound read must release the small slot while waiting.
        let held_large = Arc::clone(&large_sem).acquire_owned().await.expect("large");
        let mut reader = MainnetCborCodec::with_large_inbound_permits(
            Arc::clone(&small_sem),
            Arc::clone(&large_sem),
        );
        let task = tokio::spawn(async move {
            let mut cur = Cursor::new(wire);
            reader.read_request(&MAINNET_REQ_RES_PROTOCOL, &mut cur).await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !task.is_finished(),
            "large CBOR read must wait when large-read budget is exhausted"
        );
        assert_eq!(
            small_sem.available_permits(),
            1,
            "small-read slot MUST be released before waiting for large-read slot"
        );

        drop(held_large);
        let decoded = task.await.expect("join").expect("large read_request");
        assert_eq!(decoded, req);
        assert_eq!(small_sem.available_permits(), 1);
        assert_eq!(large_sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_rejects_trickle_stream_below_min_progress() {
        let small_sem = Arc::new(Semaphore::new(1));
        let large_sem = Arc::new(Semaphore::new(1));
        let waiters = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&small_sem).acquire_owned().await.expect("permit");

        struct TrickleRead {
            sleep: std::pin::Pin<Box<tokio::time::Sleep>>,
        }
        impl AsyncRead for TrickleRead {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &mut [u8],
            ) -> std::task::Poll<io::Result<usize>> {
                if self.sleep.as_mut().poll(cx).is_ready() {
                    self.sleep
                        .as_mut()
                        .reset(tokio::time::Instant::now() + Duration::from_millis(40));
                    let n = buf.len().min(64);
                    buf[..n].fill(0x42);
                    std::task::Poll::Ready(Ok(n))
                } else {
                    std::task::Poll::Pending
                }
            }
        }
        use std::future::Future;

        let mut trickle = TrickleRead {
            sleep: Box::pin(tokio::time::sleep(Duration::from_millis(10))),
        };
        let err = read_bounded_with_budget(
            &mut trickle,
            MAINNET_CBOR_MAX_BYTES,
            permit,
            &large_sem,
            &waiters,
            Duration::from_secs(5),
            Duration::from_millis(200),
            Duration::from_millis(200),
            Duration::from_secs(1),
        )
        .await
        .expect_err("trickle stream below MIN_CHUNK_PROGRESS_BYTES must time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert_eq!(small_sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_allows_slow_first_byte_within_first_byte_timeout() {
        use std::future::Future;

        let small_sem = Arc::new(Semaphore::new(1));
        let large_sem = Arc::new(Semaphore::new(1));
        let waiters = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&small_sem).acquire_owned().await.expect("permit");

        struct DelayedFirstByteRead {
            sleep: std::pin::Pin<Box<tokio::time::Sleep>>,
            payload: Vec<u8>,
            sent: bool,
        }
        impl AsyncRead for DelayedFirstByteRead {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &mut [u8],
            ) -> std::task::Poll<io::Result<usize>> {
                if self.sent {
                    return std::task::Poll::Ready(Ok(0));
                }
                if self.sleep.as_mut().poll(cx).is_ready() {
                    let n = buf.len().min(self.payload.len());
                    buf[..n].copy_from_slice(&self.payload[..n]);
                    self.sent = true;
                    std::task::Poll::Ready(Ok(n))
                } else {
                    std::task::Poll::Pending
                }
            }
        }

        let mut reader = DelayedFirstByteRead {
            sleep: Box::pin(tokio::time::sleep(Duration::from_millis(250))),
            payload: b"delayed-ok".to_vec(),
            sent: false,
        };
        // First byte arrives at 250ms (> 100ms idle_timeout, < 1s first_byte_timeout) -> succeeds.
        let (buf, _permit) = read_bounded_with_budget(
            &mut reader,
            MAINNET_CBOR_MAX_BYTES,
            permit,
            &large_sem,
            &waiters,
            Duration::from_secs(2),
            Duration::from_secs(1),
            Duration::from_millis(100),
            Duration::from_secs(1),
        )
        .await
        .expect("slow first byte within first_byte_timeout must succeed");
        assert_eq!(buf, b"delayed-ok");
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_large_slot_backpressure_returns_would_block_not_timed_out() {
        use futures::io::Cursor;
        use libp2p::request_response::Codec;

        let small_sem = Arc::new(Semaphore::new(1));
        let large_sem = Arc::new(Semaphore::new(1));
        let mut codec = MainnetCborCodec::with_large_inbound_permits(
            Arc::clone(&small_sem),
            Arc::clone(&large_sem),
        );

        let k1 = libp2p::identity::Keypair::generate_ed25519();
        let k2 = libp2p::identity::Keypair::generate_ed25519();
        let p1 = PeerId::from(k1.public());
        let p2 = PeerId::from(k2.public());
        let payload = vec![0xcd; SMALL_READ_THRESHOLD_BYTES + 4096];
        let req = build_gossip_request(&p1, &p2, payload).expect("large gossip req");

        let mut wire = Vec::new();
        codec
            .write_request(&MAINNET_REQ_RES_PROTOCOL, &mut wire, req)
            .await
            .expect("write_request");

        // Exhaust large_sem so inbound upgrade times out under INBOUND_BUDGET_ACQUIRE_TIMEOUT (2s)
        // strictly BEFORE INBOUND_READ_BODY_TIMEOUT (4s) -> non-punitive WouldBlock!
        let _held_large = Arc::clone(&large_sem).acquire_owned().await.expect("large");
        let mut cur = Cursor::new(wire);
        let err = codec
            .read_request(&MAINNET_REQ_RES_PROTOCOL, &mut cur)
            .await
            .expect_err("exhausted large slot must fail with WouldBlock");
        assert_eq!(
            err.kind(),
            io::ErrorKind::WouldBlock,
            "local large-slot backpressure must yield non-punitive WouldBlock, not TimedOut"
        );
        assert_eq!(small_sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn mainnet_cbor_codec_slow_peer_upgrade_never_preempts_would_block_into_timed_out() {
        use std::future::Future;

        let small_sem = Arc::new(Semaphore::new(1));
        let large_sem = Arc::new(Semaphore::new(1));
        let waiters = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&small_sem).acquire_owned().await.expect("permit");
        let _held_large = Arc::clone(&large_sem).acquire_owned().await.expect("held large");

        // Stream 5 x 16 KiB chunks spaced 70 ms apart so the 64 KiB upgrade threshold is crossed
        // at ~280 ms (strictly > read_timeout - budget_acquire_timeout = 400 ms - 250 ms = 150 ms).
        // Previously, the outer `timeout(read_timeout, read_fut)` preempted `acquire_owned` into
        // punitive `TimedOut` instead of non-punitive `WouldBlock`.
        struct SlowChunksRead {
            chunks_left: usize,
            sleep: std::pin::Pin<Box<tokio::time::Sleep>>,
        }
        impl AsyncRead for SlowChunksRead {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &mut [u8],
            ) -> std::task::Poll<io::Result<usize>> {
                if self.chunks_left == 0 {
                    return std::task::Poll::Ready(Ok(0));
                }
                if self.sleep.as_mut().poll(cx).is_ready() {
                    self.chunks_left -= 1;
                    self.sleep
                        .as_mut()
                        .reset(tokio::time::Instant::now() + Duration::from_millis(70));
                    let n = buf.len().min(16 * 1024);
                    buf[..n].fill(0x55);
                    std::task::Poll::Ready(Ok(n))
                } else {
                    std::task::Poll::Pending
                }
            }
        }

        let mut slow = SlowChunksRead {
            chunks_left: 5,
            sleep: Box::pin(tokio::time::sleep(Duration::from_millis(10))),
        };
        let err = read_bounded_with_budget(
            &mut slow,
            MAINNET_CBOR_MAX_BYTES,
            permit,
            &large_sem,
            &waiters,
            Duration::from_millis(400),
            Duration::from_millis(200),
            Duration::from_millis(200),
            Duration::from_millis(250),
        )
        .await
        .expect_err("exhausted large slot after slow prefix must fail with WouldBlock");
        assert_eq!(
            err.kind(),
            io::ErrorKind::WouldBlock,
            "local slot contention after slow prefix MUST return WouldBlock, never punitive TimedOut"
        );
        assert_eq!(small_sem.available_permits(), 1);
    }
}
