//! Dual-protocol wire definitions for `nockr-p2p`:
//!
//! 1. **Native `/nock/sync/3`**: High-performance Zstd-compressed request-response protocol
//!    with batch header sync, batch block-range sync, and `Inv`/`GetData` transaction relay
//!    (eliminates full-body tx broadcast amplification).
//! 2. **Legacy mainnet wire identifiers**: `/nockchain-2-req-res`, `/nockchain-1-kad`,
//!    `/nockchain-1-identify` for seamless interoperability with legacy `nockchain` peers.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use libp2p::request_response;
use libp2p::StreamProtocol;
use nockr_primitives::tip5::Digest;
use nockr_storage::StoredHeader;
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Native high-performance Zstd sync & Inv/GetData protocol.
pub const NOCKR_SYNC_PROTOCOL_STR: &str = "/nock/sync/3";
pub const NOCKR_SYNC_PROTOCOL: StreamProtocol = StreamProtocol::new(NOCKR_SYNC_PROTOCOL_STR);

/// Legacy mainnet protocol strings (`nockchain-libp2p-io`).
pub const LEGACY_REQ_RES_PROTOCOL: StreamProtocol = StreamProtocol::new("/nockchain-2-req-res");
pub const LEGACY_KAD_PROTOCOL: StreamProtocol = StreamProtocol::new("/nockchain-1-kad");
pub const LEGACY_IDENTIFY_PROTOCOL: &str = "/nockchain-1-identify";

/// Defensive framing limits (checked BEFORE allocation!).
pub const MAX_SYNC_REQUEST_BYTES: usize = 4 * 1024 * 1024; // 4 MiB
pub const MAX_SYNC_RESPONSE_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
pub const MAX_DECOMPRESSED_REQUEST_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
pub const MAX_DECOMPRESSED_FRAME_BYTES: usize = 32 * 1024 * 1024; // 32 MiB
pub const MAX_HEADERS_PER_REQUEST: usize = 512;
pub const MAX_BLOCKS_PER_RANGE_REQUEST: usize = 64;
pub const MAX_TX_INV_ITEMS: usize = 256;

/// Global concurrency cap for inbound wire request reads & decode allocations.
/// With `max_connections_per_ip = 4` and `max_concurrent_streams = 2` per protocol (4 streams/conn),
/// a single IP can hold at most `16 / 64 = 25%` of the global permit pool.
pub const MAX_CONCURRENT_INBOUND_REQUESTS: usize = 64;

/// Default global concurrency cap for inbound wire request reads & decode allocations.
pub const DEFAULT_MAX_CONCURRENT_INBOUND_READS: usize = MAX_CONCURRENT_INBOUND_REQUESTS;

/// Maximum time an inbound wire reader waits for a pre-read memory permit before failing closed.
const INBOUND_READ_PERMIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Strict wire read deadline for inbound request bodies so idle Slowloris streams cannot hold
/// codec read permits for the full 30s request-response timeout.
pub const INBOUND_READ_BODY_TIMEOUT: Duration = Duration::from_secs(4);

/// Complete wire block payload transferred over `/nock/sync/3`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WireBlock {
    pub height: u64,
    pub digest: Digest,
    pub raw_header_jam: Vec<u8>,
    pub raw_pow_jam: Option<Vec<u8>>,
    pub raw_txs_jam: Vec<Vec<u8>>,
}

/// Request messages for `/nock/sync/3`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SyncRequest {
    /// Query peer's canonical chain tip & capabilities.
    GetStatus,
    /// Fetch canonical headers starting at `start_height` (capped at `MAX_HEADERS_PER_REQUEST`).
    GetHeaders {
        start_height: u64,
        max_headers: u32,
    },
    /// Fetch full Zstd-compressed blocks `[start_height .. start_height + count)`.
    GetBlocksRange {
        start_height: u64,
        count: u32,
    },
    /// Announce newly seen transaction IDs (`Inv`); peer replies with only the IDs it lacks!
    AnnounceTxInv(Vec<Digest>),
    /// Push requested raw transaction jams (`GetData` fulfillment).
    SendTxData(Vec<Vec<u8>>),
    /// Announce a newly validated tip block directly to connected peers.
    PushBlock(Box<WireBlock>),
}

/// Response messages for `/nock/sync/3`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SyncResponse {
    Status {
        tip_height: Option<u64>,
        tip_hash: Option<Digest>,
        accumulated_work_le: Vec<u8>,
        agent_version: String,
    },
    Headers(Vec<StoredHeader>),
    BlocksRange(Vec<WireBlock>),
    /// Subset of announced tx IDs the responder does NOT already have.
    WantTxData(Vec<Digest>),
    /// Admission acknowledgement for pushed transactions or blocks.
    Ack {
        accepted: u32,
        rejected: u32,
    },
    Error(String),
}

/// Zstd-compressed length-prefixed `bincode` codec for `/nock/sync/3`.
///
/// Wire frame layout: `[comp_len: u32 LE][raw_len: u32 LE][zstd_payload...]`
/// Both `comp_len` and `raw_len` are strictly validated BEFORE allocating any buffer,
/// inbound reads acquire a shared pre-read memory permit BEFORE touching wire bytes,
/// and Zstd streaming decompression + `bincode` decoding run off-Tokio via `spawn_blocking`.
#[derive(Clone)]
pub struct ZstdSyncCodec {
    inbound_read_permits: Arc<Semaphore>,
}

impl Default for ZstdSyncCodec {
    fn default() -> Self {
        Self::new(Arc::new(Semaphore::new(
            DEFAULT_MAX_CONCURRENT_INBOUND_READS,
        )))
    }
}

impl ZstdSyncCodec {
    pub fn new(inbound_read_permits: Arc<Semaphore>) -> Self {
        Self {
            inbound_read_permits,
        }
    }
}

#[async_trait]
impl request_response::Codec for ZstdSyncCodec {
    type Protocol = StreamProtocol;
    type Request = SyncRequest;
    type Response = SyncResponse;

    async fn read_request<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
    ) -> std::io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        let permit = tokio::time::timeout(
            INBOUND_READ_PERMIT_TIMEOUT,
            Arc::clone(&self.inbound_read_permits).acquire_owned(),
        )
        .await
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "timed out waiting for inbound sync read permit",
            )
        })?
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "inbound sync read semaphore closed",
            )
        })?;
        read_zstd_frame::<T, Self::Request, MAX_SYNC_REQUEST_BYTES, MAX_DECOMPRESSED_REQUEST_BYTES>(
            io,
            Some(INBOUND_READ_BODY_TIMEOUT),
            Some(permit),
        )
        .await
    }

    async fn read_response<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
    ) -> std::io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        read_zstd_frame::<T, Self::Response, MAX_SYNC_RESPONSE_BYTES, MAX_DECOMPRESSED_FRAME_BYTES>(
            io,
            None,
            None,
        )
        .await
    }

    async fn write_request<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
        req: Self::Request,
    ) -> std::io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        write_zstd_frame(io, &req, MAX_SYNC_REQUEST_BYTES).await
    }

    async fn write_response<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
        res: Self::Response,
    ) -> std::io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        write_zstd_frame(io, &res, MAX_SYNC_RESPONSE_BYTES).await
    }
}

async fn write_zstd_frame<T, M>(
    io: &mut T,
    msg: &M,
    max_wire_bytes: usize,
) -> std::io::Result<()>
where
    T: AsyncWrite + Unpin + Send,
    M: Serialize,
{
    let raw = bincode::serde::encode_to_vec(msg, bincode::config::standard())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    if raw.len() > MAX_DECOMPRESSED_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "outbound frame exceeds MAX_DECOMPRESSED_FRAME_BYTES",
        ));
    }
    let raw_len_usize = raw.len();
    // Offload Zstd compression of large outbound sync frames (>16 KiB) off the Tokio async
    // reactor so peer responses never stall QUIC keepalives or gRPC latency.
    let comp = if raw_len_usize > 16 * 1024 {
        tokio::task::spawn_blocking(move || zstd::bulk::compress(&raw, 3))
            .await
            .map_err(|e| std::io::Error::other(format!("zstd compress worker failed: {e}")))?
            .map_err(|e| std::io::Error::other(e.to_string()))?
    } else {
        zstd::bulk::compress(&raw, 3).map_err(|e| std::io::Error::other(e.to_string()))?
    };
    if comp.len() > max_wire_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "compressed frame {} exceeds wire cap {max_wire_bytes}",
                comp.len()
            ),
        ));
    }
    let comp_len = u32::try_from(comp.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "comp_len overflow"))?;
    let raw_len = u32::try_from(raw_len_usize)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "raw_len overflow"))?;
    let mut hdr = [0u8; 8];
    hdr[0..4].copy_from_slice(&comp_len.to_le_bytes());
    hdr[4..8].copy_from_slice(&raw_len.to_le_bytes());
    io.write_all(&hdr).await?;
    io.write_all(&comp).await?;
    io.flush().await?;
    Ok(())
}

async fn read_zstd_frame<T, M, const MAX_WIRE: usize, const MAX_DEC: usize>(
    io: &mut T,
    read_timeout: Option<Duration>,
    permit: Option<OwnedSemaphorePermit>,
) -> std::io::Result<M>
where
    T: AsyncRead + Unpin + Send,
    M: for<'de> Deserialize<'de> + Send + 'static,
{
    let read_wire = async {
        let mut hdr = [0u8; 8];
        io.read_exact(&mut hdr).await?;
        let comp_len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let raw_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if comp_len == 0 || comp_len > MAX_WIRE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("compressed frame {comp_len} outside 1..={MAX_WIRE}"),
            ));
        }
        if raw_len > MAX_DEC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("declared raw_len {raw_len} exceeds {MAX_DEC}"),
            ));
        }
        // Grow buffer incrementally from a small cap so an 8-byte spoofed header claiming
        // multi-MB `comp_len` cannot force huge upfront allocations before bytes arrive!
        let mut comp = Vec::with_capacity(comp_len.min(64 * 1024));
        io.take(comp_len as u64).read_to_end(&mut comp).await?;
        if comp.len() != comp_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "short compressed frame: got {} bytes, expected {comp_len}",
                    comp.len()
                ),
            ));
        }
        Ok::<_, std::io::Error>((comp, comp_len, raw_len))
    };

    let (comp, comp_len, raw_len) = match read_timeout {
        Some(limit) => tokio::time::timeout(limit, read_wire)
            .await
            .map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "timed out reading inbound sync request body",
                )
            })??,
        None => read_wire.await?,
    };

    // Offload Zstd streaming decompression + `bincode` deserialization onto Tokio's blocking pool
    // so crafted Zstd frames / decompression bombs NEVER block async reactor worker threads!
    // Move `permit` INTO the blocking closure so cancelling the stream future never releases the
    // permit before decompression buffers are freed.
    tokio::task::spawn_blocking(move || -> std::io::Result<M> {
        use std::io::Read;
        let _permit = permit;

        // Bound Zstd streaming windowLog (default 27 = 128 MiB per decoder!) strictly to the
        // frame's decompressed cap (`23` = 8 MiB for requests, `25` = 32 MiB for responses).
        let max_wlog: u32 = if MAX_DEC <= (8 * 1024 * 1024) { 23 } else { 25 };
        let mut decoder = zstd::stream::read::Decoder::new(std::io::Cursor::new(&comp))
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        decoder
            .window_log_max(max_wlog)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        let mut raw = Vec::with_capacity(comp_len.min(raw_len).min(64 * 1024));
        decoder
            .take((raw_len as u64).saturating_add(1))
            .read_to_end(&mut raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        if raw.len() != raw_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("decompressed length {} != declared {raw_len}", raw.len()),
            ));
        }
        let cfg = bincode::config::standard().with_limit::<MAX_DEC>();
        let (msg, _) = bincode::serde::decode_from_slice(&raw, cfg)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        Ok(msg)
    })
    .await
    .map_err(|e| std::io::Error::other(format!("zstd decode worker failed: {e}")))?
}

#[cfg(test)]
mod tests {
    use futures::io::Cursor;
    use libp2p::request_response::Codec;

    use super::*;

    #[tokio::test]
    async fn zstd_sync_codec_roundtrip_off_tokio_and_enforces_pre_read_permit() {
        let sem = Arc::new(Semaphore::new(1));
        let mut codec = ZstdSyncCodec::new(Arc::clone(&sem));

        // Roundtrip valid SyncRequest.
        let mut wire = Vec::new();
        codec
            .write_request(
                &NOCKR_SYNC_PROTOCOL,
                &mut wire,
                SyncRequest::GetBlocksRange {
                    start_height: 42,
                    count: 8,
                },
            )
            .await
            .expect("write_request");
        let decoded = codec
            .read_request(&NOCKR_SYNC_PROTOCOL, &mut Cursor::new(wire.clone()))
            .await
            .expect("read_request");
        assert!(matches!(
            decoded,
            SyncRequest::GetBlocksRange {
                start_height: 42,
                count: 8
            }
        ));

        // Hold the sole permit so read_request MUST block BEFORE consuming wire bytes until released!
        let held = Arc::clone(&sem).acquire_owned().await.expect("acquire permit");
        let mut codec_waiter = ZstdSyncCodec::new(Arc::clone(&sem));
        let reader_task = tokio::spawn(async move {
            let mut cur = Cursor::new(wire);
            codec_waiter
                .read_request(&NOCKR_SYNC_PROTOCOL, &mut cur)
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !reader_task.is_finished(),
            "read_request must wait on pre-read permit while semaphore is exhausted"
        );
        drop(held);
        let decoded2 = reader_task
            .await
            .expect("join")
            .expect("read_request after permit release");
        assert!(matches!(
            decoded2,
            SyncRequest::GetBlocksRange {
                start_height: 42,
                count: 8
            }
        ));
    }

    struct StalledAsyncRead;

    impl AsyncRead for StalledAsyncRead {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut [u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            std::task::Poll::Pending
        }
    }

    #[tokio::test]
    async fn zstd_sync_codec_times_out_idle_slowloris_stream_and_releases_permit() {
        let sem = Arc::new(Semaphore::new(1));
        let mut codec = ZstdSyncCodec::new(Arc::clone(&sem));
        let mut stalled = StalledAsyncRead;
        let t0 = tokio::time::Instant::now();

        let err = codec
            .read_request(&NOCKR_SYNC_PROTOCOL, &mut stalled)
            .await
            .expect_err("idle Slowloris stream MUST time out");
        assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
        assert!(
            t0.elapsed() <= INBOUND_READ_BODY_TIMEOUT + Duration::from_secs(2),
            "Slowloris stream took {:?} > {:?}",
            t0.elapsed(),
            INBOUND_READ_BODY_TIMEOUT
        );
        assert_eq!(
            sem.available_permits(),
            1,
            "timed-out Slowloris stream MUST release its pre-read permit immediately"
        );
    }
}
