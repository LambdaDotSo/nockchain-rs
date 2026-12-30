//! Dual gRPC (`tonic`) + Private Miner gRPC (`nockchain.private.v1.NockAppService` + `nockr.v3`)
//! + HTTP/Prometheus (`axum`) server launcher.

use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};
use tonic::transport::Server;
use tracing::{info, warn};

use crate::grpc::{
    NockchainBlockServiceImpl, NockchainMetricsServiceImpl, NockchainServiceImpl,
    NockrStreamServiceImpl, RpcContext, MAX_PRIVATE_STREAM_SUBSCRIBERS, MAX_STREAM_SUBSCRIBERS,
};
use crate::http::{build_http_router_with_concurrency, MAX_CONCURRENT_HTTP_REQUESTS};
use crate::private_grpc::{MiningCoordinator, NockAppServiceImpl, PrivateGrpcAuth};
use crate::proto::nockchain::private::v1::nock_app_service_server::NockAppServiceServer;
use crate::proto::nockchain::public::v2::nockchain_block_service_server::NockchainBlockServiceServer;
use crate::proto::nockchain::public::v2::nockchain_metrics_service_server::NockchainMetricsServiceServer;
use crate::proto::nockchain::public::v2::nockchain_service_server::NockchainServiceServer;
use crate::proto::nockr::v3::nockr_stream_service_server::NockrStreamServiceServer;

/// Private gRPC inbound artifact cap (matches kernel 4 MiB cap) and outbound WatchEffects cap.
const PRIVATE_GRPC_MAX_DECODING_BYTES: usize = 4 * 1024 * 1024;
const PRIVATE_GRPC_MAX_ENCODING_BYTES: usize = 16 * 1024 * 1024;

/// Hardened HTTP/2 & concurrency limits applied to both public and private gRPC servers.
const GRPC_CONCURRENCY_LIMIT_PER_CONNECTION: usize = 64;
const GRPC_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const GRPC_HTTP2_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
const GRPC_HTTP2_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

pub use crate::grpc::MAX_CONCURRENT_PUBLIC_GRPC_READS;

/// Hardened connection cap for the public gRPC listener (`:5556`).
pub const MAX_PUBLIC_GRPC_CONNECTIONS: usize = 256;

/// Hardened connection cap for the private gRPC listener (`:5555`).
pub const MAX_PRIVATE_GRPC_CONNECTIONS: usize = 64;

/// Hardened HTTP connection cap, idle/header read timeout, and non-resettable max lifetime for `:8080`.
pub const MAX_HTTP_CONNECTIONS: usize = 128;
pub const HTTP_IDLE_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const MAX_HTTP_CONN_LIFETIME: Duration = Duration::from_secs(30);

/// `TcpStream` wrapper that enables `TCP_NODELAY` and holds a connection semaphore permit
/// until drop so concurrent TCP connections are strictly capped.
pub struct BoundedTcpStream {
    inner: TcpStream,
    _conn_permit: OwnedSemaphorePermit,
}

impl BoundedTcpStream {
    pub fn new(inner: TcpStream, conn_permit: OwnedSemaphorePermit) -> Self {
        let _ = inner.set_nodelay(true);
        Self {
            inner,
            _conn_permit: conn_permit,
        }
    }
}

impl AsyncRead for BoundedTcpStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for BoundedTcpStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

impl tonic::transport::server::Connected for BoundedTcpStream {
    type ConnectInfo = tonic::transport::server::TcpConnectInfo;

    fn connect_info(&self) -> Self::ConnectInfo {
        self.inner.connect_info()
    }
}

/// Incoming TCP stream for `tonic` that caps concurrent connections via a `Semaphore`
/// and enables `TCP_NODELAY` on every accepted socket.
pub fn bounded_grpc_incoming(
    listener: TcpListener,
    max_connections: usize,
) -> Pin<Box<dyn futures::Stream<Item = io::Result<BoundedTcpStream>> + Send>> {
    let conn_permits = Arc::new(Semaphore::new(max_connections));
    Box::pin(futures::stream::unfold(
        (listener, conn_permits),
        |(listener, permits)| async move {
            let permit = Arc::clone(&permits).acquire_owned().await.ok()?;
            match listener.accept().await {
                Ok((stream, _addr)) => Some((
                    Ok(BoundedTcpStream::new(stream, permit)),
                    (listener, permits),
                )),
                Err(e) => {
                    drop(permit);
                    Some((Err(e), (listener, permits)))
                }
            }
        },
    ))
}

/// `TcpStream` wrapper that holds an HTTP connection permit until drop, closes idle HTTP
/// connections, AND enforces a non-resettable maximum connection lifetime deadline
/// (defeating both idle keep-alive and 1-byte trickle Slowloris attacks).
pub struct BoundedHttpStream {
    inner: BoundedTcpStream,
    idle_timeout: Duration,
    idle_deadline: Pin<Box<tokio::time::Sleep>>,
    lifetime_deadline: Pin<Box<tokio::time::Sleep>>,
}

impl BoundedHttpStream {
    pub fn new(
        inner: TcpStream,
        conn_permit: OwnedSemaphorePermit,
        idle_timeout: Duration,
        max_lifetime: Duration,
    ) -> Self {
        Self {
            inner: BoundedTcpStream::new(inner, conn_permit),
            idle_timeout,
            idle_deadline: Box::pin(tokio::time::sleep(idle_timeout)),
            lifetime_deadline: Box::pin(tokio::time::sleep(max_lifetime)),
        }
    }

    fn reset_idle_timer(&mut self) {
        self.idle_deadline
            .as_mut()
            .reset(tokio::time::Instant::now() + self.idle_timeout);
    }

    fn poll_lifetime_expired(&mut self, cx: &mut Context<'_>) -> bool {
        self.lifetime_deadline.is_elapsed() || self.lifetime_deadline.as_mut().poll(cx).is_ready()
    }
}

impl AsyncRead for BoundedHttpStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.poll_lifetime_expired(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP connection maximum lifetime exceeded",
            )));
        }
        let before = buf.filled().len();
        match Pin::new(&mut self.inner).poll_read(cx, buf) {
            Poll::Ready(Ok(())) => {
                if buf.filled().len() > before {
                    self.reset_idle_timer();
                }
                Poll::Ready(Ok(()))
            }
            Poll::Ready(Err(e)) => Poll::Ready(Err(e)),
            Poll::Pending => {
                if self.idle_deadline.is_elapsed() || self.idle_deadline.as_mut().poll(cx).is_ready()
                {
                    Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "HTTP connection idle/header read timeout",
                    )))
                } else {
                    Poll::Pending
                }
            }
        }
    }
}

impl AsyncWrite for BoundedHttpStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if self.poll_lifetime_expired(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP connection maximum lifetime exceeded",
            )));
        }
        match Pin::new(&mut self.inner).poll_write(cx, buf) {
            Poll::Ready(Ok(n)) => {
                if n > 0 {
                    self.reset_idle_timer();
                }
                Poll::Ready(Ok(n))
            }
            other => other,
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.poll_lifetime_expired(cx) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "HTTP connection maximum lifetime exceeded",
            )));
        }
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// `axum::serve::Listener` capping concurrent TCP connections via a `Semaphore`, enabling
/// `TCP_NODELAY`, and applying per-connection idle + non-resettable lifetime timeouts.
pub struct BoundedHttpListener {
    inner: TcpListener,
    conn_permits: Arc<Semaphore>,
    idle_timeout: Duration,
    max_lifetime: Duration,
}

impl BoundedHttpListener {
    pub fn new(
        inner: TcpListener,
        max_connections: usize,
        idle_timeout: Duration,
        max_lifetime: Duration,
    ) -> Self {
        Self {
            inner,
            conn_permits: Arc::new(Semaphore::new(max_connections)),
            idle_timeout,
            max_lifetime,
        }
    }
}

impl axum::serve::Listener for BoundedHttpListener {
    type Io = BoundedHttpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let Ok(permit) = Arc::clone(&self.conn_permits).acquire_owned().await else {
                futures::future::pending::<()>().await;
                continue;
            };
            match self.inner.accept().await {
                Ok((stream, addr)) => {
                    return (
                        BoundedHttpStream::new(stream, permit, self.idle_timeout, self.max_lifetime),
                        addr,
                    );
                }
                Err(e) => {
                    drop(permit);
                    if !matches!(
                        e.kind(),
                        io::ErrorKind::ConnectionRefused
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::ConnectionReset
                    ) {
                        warn!(error = %e, "HTTP listener accept error; backing off briefly");
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.inner.local_addr()
    }
}

#[derive(Clone)]
pub struct RpcConfig {
    pub grpc_bind_addr: SocketAddr,
    pub http_bind_addr: SocketAddr,
    /// Optional bind address for the private `nockchain.private.v1.NockAppService` +
    /// private `nockr.v3` mining RPCs (typically `127.0.0.1:5555`).
    /// Defaults to `None` so callers/tests do not collide.
    pub private_grpc_bind_addr: Option<SocketAddr>,
    /// Maximum inbound gRPC message size (defensive cap; default 8 MiB).
    pub max_decoding_message_size: usize,
    /// Optional shared [`MiningCoordinator`] enabling private gRPC mining control
    /// and private `nockr.v3` mining RPCs (`GetBlockTemplate`, `SubmitSolvedBlock`,
    /// `SubscribeBlockTemplates`). Never exposed on the public gRPC listener.
    pub mining: Option<Arc<MiningCoordinator>>,
    /// Optional operator/admin bearer token (`NOCKCHAIN_PRIVATE_GRPC_AUTH_TOKEN`):
    /// required for admin pokes (`%enable-mining`, `%set-mining-key*`) and accepted
    /// for all private gRPC calls.
    pub private_auth_token: Option<String>,
    /// Optional restricted miner bearer token (`NOCKCHAIN_PRIVATE_GRPC_MINER_TOKEN`):
    /// allowed for `WatchEffects` (`pid=1`, `mine-zk`/`mine-ai`), `%pow` pokes,
    /// `GetBlockTemplate`, `SubmitSolvedBlock`, and `SubscribeBlockTemplates`, but rejected
    /// with `PERMISSION_DENIED` on `Peek` and admin pokes.
    pub private_miner_token: Option<String>,
    /// Optional read-only bridge reader bearer token (`NOCKCHAIN_PRIVATE_GRPC_BRIDGE_READER_TOKEN`):
    /// allowed for read-only `Peek` calls only; rejected with `PERMISSION_DENIED` on `Poke`,
    /// `WatchEffects`, and private v3 mining RPCs.
    pub private_bridge_reader_token: Option<String>,
    /// Explicit insecure escape hatch allowing `private_grpc_bind_addr` to bind a non-loopback
    /// plaintext interface (or unauthenticated non-loopback). Defaults to `false` (fail closed!).
    pub allow_unauthenticated_non_loopback_private_grpc: bool,
}

impl std::fmt::Debug for RpcConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RpcConfig")
            .field("grpc_bind_addr", &self.grpc_bind_addr)
            .field("http_bind_addr", &self.http_bind_addr)
            .field("private_grpc_bind_addr", &self.private_grpc_bind_addr)
            .field("max_decoding_message_size", &self.max_decoding_message_size)
            .field("has_mining", &self.mining.is_some())
            .field("has_private_auth_token", &self.private_auth_token.is_some())
            .field("has_private_miner_token", &self.private_miner_token.is_some())
            .field(
                "has_private_bridge_reader_token",
                &self.private_bridge_reader_token.is_some(),
            )
            .field(
                "allow_unauthenticated_non_loopback_private_grpc",
                &self.allow_unauthenticated_non_loopback_private_grpc,
            )
            .finish()
    }
}

impl Default for RpcConfig {
    fn default() -> Self {
        Self {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 5556)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 8080)),
            private_grpc_bind_addr: None,
            max_decoding_message_size: 8 * 1024 * 1024,
            mining: None,
            private_auth_token: None,
            private_miner_token: None,
            private_bridge_reader_token: None,
            allow_unauthenticated_non_loopback_private_grpc: false,
        }
    }
}

impl RpcConfig {
    pub fn with_private_grpc_bind_addr(mut self, addr: SocketAddr) -> Self {
        self.private_grpc_bind_addr = Some(addr);
        self
    }

    pub fn with_mining(mut self, mining: Arc<MiningCoordinator>) -> Self {
        self.mining = Some(mining);
        self
    }

    pub fn with_private_auth_token(mut self, token: impl Into<String>) -> Self {
        self.private_auth_token = Some(token.into());
        self
    }

    pub fn with_private_miner_token(mut self, token: impl Into<String>) -> Self {
        self.private_miner_token = Some(token.into());
        self
    }

    pub fn with_private_bridge_reader_token(mut self, token: impl Into<String>) -> Self {
        self.private_bridge_reader_token = Some(token.into());
        self
    }

    pub fn with_allow_unauthenticated_non_loopback_private_grpc(mut self, allow: bool) -> Self {
        self.allow_unauthenticated_non_loopback_private_grpc = allow;
        self
    }
}

/// Handle to running public gRPC, private gRPC, and HTTP listeners.
pub struct RpcServerHandle {
    pub grpc_addr: SocketAddr,
    pub http_addr: SocketAddr,
    pub private_grpc_addr: Option<SocketAddr>,
    grpc_shutdown: Option<oneshot::Sender<()>>,
    http_shutdown: Option<oneshot::Sender<()>>,
    private_grpc_shutdown: Option<oneshot::Sender<()>>,
}

impl RpcServerHandle {
    pub fn shutdown(mut self) {
        if let Some(tx) = self.grpc_shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = self.http_shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = self.private_grpc_shutdown.take() {
            let _ = tx.send(());
        }
    }
}

/// Bind and spawn the public `tonic` gRPC server (v2 + v3 non-mining), optional authenticated
/// private gRPC server (`NockAppService` + v3 mining), and `axum` HTTP/Prometheus server.
pub async fn spawn_rpc_servers(
    config: RpcConfig,
    ctx: RpcContext,
) -> Result<RpcServerHandle, std::io::Error> {
    let private_auth = PrivateGrpcAuth::with_bridge_reader(
        config.private_auth_token.clone(),
        config.private_miner_token.clone(),
        config.private_bridge_reader_token.clone(),
    );

    // Fail closed BEFORE binding any sockets if configured private gRPC tokens are weak
    // (< 32 bytes) or colliding, or if private gRPC binds a non-loopback plaintext interface
    // without the explicit insecure escape hatch.
    if let Some(private_bind) = config.private_grpc_bind_addr {
        if let Err(msg) = private_auth.validate_config() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, msg));
        }
        if !private_bind.ip().is_loopback() && !config.allow_unauthenticated_non_loopback_private_grpc
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing to bind plaintext private gRPC listener on non-loopback address \
                     {private_bind}; bind 127.0.0.1:5555 behind an encrypted tunnel, or explicitly \
                     set allow_unauthenticated_non_loopback_private_grpc"
                ),
            ));
        }
    }

    if let Some(mining) = &config.mining {
        if let Some(p2p) = &ctx.p2p {
            mining.set_commit_lock_if_unset(p2p.commit_lock());
        }
        mining.ensure_exex_watcher_started();
    }

    let grpc_listener = TcpListener::bind(config.grpc_bind_addr).await?;
    let grpc_addr = grpc_listener.local_addr()?;

    let http_listener = TcpListener::bind(config.http_bind_addr).await?;
    let http_addr = http_listener.local_addr()?;

    // Strictly isolate public `:5556` and private `:5555` stream subscriber semaphores so
    // exhausting public `SubscribeBlocks` can NEVER starve authenticated miners!
    let public_stream_subscribers = Arc::new(Semaphore::new(MAX_STREAM_SUBSCRIBERS));
    let private_stream_subscribers = Arc::new(Semaphore::new(MAX_PRIVATE_STREAM_SUBSCRIBERS));
    // Shared global public gRPC DB-read semaphore so worst-case readers stay well below MDBX max_readers.
    let public_grpc_read_concurrency = Arc::new(Semaphore::new(MAX_CONCURRENT_PUBLIC_GRPC_READS));

    let (private_grpc_addr, private_grpc_shutdown) =
        if let Some(private_bind) = config.private_grpc_bind_addr {
            if !private_bind.ip().is_loopback() && !private_auth.is_enabled() {
                warn!(
                    %private_bind,
                    "SECURITY WARNING: private gRPC listener is bound to a non-loopback \
                     interface WITHOUT bearer token auth (explicitly allowed via escape hatch); \
                     restrict access via firewall/tunnel or configure bearer tokens"
                );
            } else if !private_bind.ip().is_loopback() {
                warn!(
                    %private_bind,
                    "private gRPC listener is bound to a non-loopback interface; ensure TLS \
                     or firewall/tunnel isolation in addition to bearer token auth"
                );
            }
            let private_listener = TcpListener::bind(private_bind).await?;
            let bound_addr = private_listener.local_addr()?;
            let (priv_tx, priv_rx) = oneshot::channel::<()>();
            let priv_ctx = ctx.clone();
            let priv_store = Arc::clone(&ctx.store);
            let priv_mempool = Arc::clone(&ctx.mempool);
            let priv_mining = config.mining.clone();
            let priv_auth = private_auth.clone();
            let priv_subs = Arc::clone(&private_stream_subscribers);

            tokio::spawn(async move {
                let svc_private = NockAppServiceServer::new(
                    NockAppServiceImpl::with_auth_and_limits(
                        priv_store,
                        Some(priv_mempool),
                        priv_mining.clone(),
                        priv_auth.clone(),
                        Arc::clone(&priv_subs),
                    ),
                )
                .max_decoding_message_size(PRIVATE_GRPC_MAX_DECODING_BYTES)
                .max_encoding_message_size(PRIVATE_GRPC_MAX_ENCODING_BYTES);

                let svc_private_v3 = NockrStreamServiceServer::new(
                    NockrStreamServiceImpl::with_private_mining_and_auth(
                        priv_ctx,
                        priv_mining,
                        priv_auth,
                        priv_subs,
                    ),
                )
                .max_decoding_message_size(PRIVATE_GRPC_MAX_DECODING_BYTES)
                .max_encoding_message_size(PRIVATE_GRPC_MAX_ENCODING_BYTES);

                info!(
                    %bound_addr,
                    auth_enabled = private_auth.is_enabled(),
                    "nockchain-rs private gRPC NockAppService + v3 mining server listening"
                );
                let incoming =
                    bounded_grpc_incoming(private_listener, MAX_PRIVATE_GRPC_CONNECTIONS);
                let _ = Server::builder()
                    .tcp_nodelay(true)
                    .concurrency_limit_per_connection(GRPC_CONCURRENCY_LIMIT_PER_CONNECTION)
                    .timeout(GRPC_REQUEST_TIMEOUT)
                    .http2_keepalive_interval(Some(GRPC_HTTP2_KEEPALIVE_INTERVAL))
                    .http2_keepalive_timeout(Some(GRPC_HTTP2_KEEPALIVE_TIMEOUT))
                    .add_service(svc_private)
                    .add_service(svc_private_v3)
                    .serve_with_incoming_shutdown(incoming, async {
                        let _ = priv_rx.await;
                    })
                    .await;
            });

            (Some(bound_addr), Some(priv_tx))
        } else {
            (None, None)
        };

    let (grpc_tx, grpc_rx) = oneshot::channel::<()>();
    let (http_tx, http_rx) = oneshot::channel::<()>();

    let max_dec = config.max_decoding_message_size;
    let grpc_ctx = ctx.clone();
    let pub_subs = Arc::clone(&public_stream_subscribers);
    let pub_reads = Arc::clone(&public_grpc_read_concurrency);
    tokio::spawn(async move {
        let svc_wallet = NockchainServiceServer::new(
            NockchainServiceImpl::with_read_concurrency(grpc_ctx.clone(), Arc::clone(&pub_reads)),
        )
        .max_decoding_message_size(max_dec);
        let svc_blocks = NockchainBlockServiceServer::new(
            NockchainBlockServiceImpl::with_read_concurrency(
                grpc_ctx.clone(),
                Arc::clone(&pub_reads),
            ),
        )
        .max_decoding_message_size(max_dec);
        let svc_metrics = NockchainMetricsServiceServer::new(
            NockchainMetricsServiceImpl::with_read_concurrency(
                grpc_ctx.clone(),
                Arc::clone(&pub_reads),
            ),
        )
        .max_decoding_message_size(max_dec);
        // PUBLIC listener ALWAYS disables mining RPCs (`mining: None`, `is_private: false`)!
        let svc_v3 = NockrStreamServiceServer::new(
            NockrStreamServiceImpl::new_public_with_concurrency(grpc_ctx, pub_subs, pub_reads),
        )
        .max_decoding_message_size(max_dec);

        info!(
            %grpc_addr,
            max_connections = MAX_PUBLIC_GRPC_CONNECTIONS,
            max_concurrent_reads = MAX_CONCURRENT_PUBLIC_GRPC_READS,
            "nockchain-rs public gRPC v2 + v3 server listening"
        );
        // Cap concurrent public gRPC TCP connections and enable TCP_NODELAY on every accepted socket
        // to eliminate Linux's 40ms Nagle + Delayed-ACK stall on multi-frame HTTP/2 gRPC responses.
        let incoming = bounded_grpc_incoming(grpc_listener, MAX_PUBLIC_GRPC_CONNECTIONS);
        let _ = Server::builder()
            .tcp_nodelay(true)
            .concurrency_limit_per_connection(GRPC_CONCURRENCY_LIMIT_PER_CONNECTION)
            .timeout(GRPC_REQUEST_TIMEOUT)
            .http2_keepalive_interval(Some(GRPC_HTTP2_KEEPALIVE_INTERVAL))
            .http2_keepalive_timeout(Some(GRPC_HTTP2_KEEPALIVE_TIMEOUT))
            .add_service(svc_wallet)
            .add_service(svc_blocks)
            .add_service(svc_metrics)
            .add_service(svc_v3)
            .serve_with_incoming_shutdown(incoming, async {
                let _ = grpc_rx.await;
            })
            .await;
    });

    let http_concurrency = Arc::new(Semaphore::new(MAX_CONCURRENT_HTTP_REQUESTS));
    let router = build_http_router_with_concurrency(ctx, http_concurrency);
    let bounded_http_listener = BoundedHttpListener::new(
        http_listener,
        MAX_HTTP_CONNECTIONS,
        HTTP_IDLE_READ_TIMEOUT,
        MAX_HTTP_CONN_LIFETIME,
    );
    tokio::spawn(async move {
        info!(
            %http_addr,
            max_connections = MAX_HTTP_CONNECTIONS,
            max_concurrent_db_requests = MAX_CONCURRENT_HTTP_REQUESTS,
            "nockchain-rs HTTP JSON + Prometheus /metrics server listening"
        );
        let _ = axum::serve(bounded_http_listener, router)
            .with_graceful_shutdown(async {
                let _ = http_rx.await;
            })
            .await;
    });

    Ok(RpcServerHandle {
        grpc_addr,
        http_addr,
        private_grpc_addr,
        grpc_shutdown: Some(grpc_tx),
        http_shutdown: Some(http_tx),
        private_grpc_shutdown,
    })
}
