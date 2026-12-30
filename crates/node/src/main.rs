//! `nockchain-rs`: native Rust execution and consensus client for Nockchain.
//!
//! Subcommands:
//! - `nockchain-rs node`            Run a full node (MDBX + Zstd StaticFiles, QUIC v1 P2P, gRPC v2/v3, HTTP/Prometheus)
//! - `nockchain-rs status`          Query a live node HTTP endpoint for sync, peer, and storage telemetry
//! - `nockchain-rs inspect`         Inspect blocks, transactions, and lock-root balances from local MDBX storage
//! - `nockchain-rs gpu-bench`       Run Tier 2 GPU vs Tier 1 CPU AI-PoW Goldilocks Tip5 L0 parity benchmark
//! - `nockchain-rs db`              Inspect storage statistics or compact and prune segments on disk
//! - `nockchain-rs verify-fixtures` Cryptographically verify mainnet golden block fixtures end to end
//! - `nockchain-rs bench`           Run crypto, mempool, storage, and STARK verification benchmarks
//! - `nockchain-rs rpc-bench`       Benchmark live gRPC v2/v3 endpoints
//! - `nockchain-rs completions`     Generate shell completion scripts (bash, zsh, fish)

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod banner;
mod banner_art;
mod cli_cmds;
mod tui;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use base64::Engine;
use clap::builder::styling::{AnsiColor, Effects, Styles};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::Shell;
use nockr_consensus::{
    validate_coinbase, verify_page_zk_pow, AiPowAccelMode, AiPowVerifier, BlockValidator,
    MiningConfig, ValidationConfig,
};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_p2p::{spawn_p2p_node, MainnetSyncOptions, P2pConfig};
use nockr_primitives::block::{Page, PowArtifact, PuzzleKind};
use nockr_primitives::constants::{MAINNET_BOOTNODES, MAX_BLOCK_SIZE_BITS};
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_rpc::{
    spawn_rpc_servers, BlockBroadcastHook, MiningCoordinator, RpcConfig, RpcContext,
};
use nockr_storage::{DbSyncMode, NockrStore, StorageConfig, StorageMode};
use serde::Deserialize;
use tracing::info;
use tracing_subscriber::EnvFilter;

fn cli_styles() -> Styles {
    Styles::styled()
        .header(AnsiColor::White.on_default() | Effects::BOLD)
        .usage(AnsiColor::White.on_default() | Effects::BOLD)
        .literal(AnsiColor::BrightWhite.on_default())
        .placeholder(AnsiColor::BrightBlack.on_default())
}

#[derive(Copy, Clone, Debug, Default, ValueEnum, Eq, PartialEq)]
enum CliLogFormat {
    /// Standard structured key=value terminal logs (default).
    #[default]
    Compact,
    /// Multi-line verbose logs with span context.
    Pretty,
    /// Machine-readable newline-delimited JSON logs (suppresses boot banner).
    Json,
}

#[derive(Parser, Debug)]
#[command(
    name = "nockchain-rs",
    version,
    styles = cli_styles(),
    about = "High-performance, zero-trust Rust execution & consensus client for Nockchain",
    long_about = "A high-performance, zero-trust Rust execution & consensus client for Nockchain.\n\nInitial public release (v0.1.0): independent third-party security audit pending."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliStorageMode {
    Pruned,
    Archive,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliDbSyncMode {
    /// Full crash-safe fsync on every MDBX + StaticFiles commit (recommended for production).
    Durable,
    /// Skip per-commit fsync (faster initial backfill; relies on graceful shutdown/flush).
    SafeNoSync,
}

impl From<CliDbSyncMode> for DbSyncMode {
    fn from(m: CliDbSyncMode) -> Self {
        match m {
            CliDbSyncMode::Durable => DbSyncMode::Durable,
            CliDbSyncMode::SafeNoSync => DbSyncMode::SafeNoSync,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliAiAccelMode {
    /// Prefer Tier 2 portable GPU (when compiled with `--features nockchain-rs/gpu` and an adapter exists),
    /// transparently falling back to Tier 1 streaming CPU/SIMD.
    Auto,
    /// Tier 1 streaming zero-unsafe CPU/SIMD L0 commitment.
    Cpu,
    /// Tier 2 portable `wgpu` Metal/Vulkan/DX12 GPU L0 commitment (requires `--features nockchain-rs/gpu`).
    Gpu,
    /// Upstream `ai-pow-zk` reference verifier path verbatim.
    Reference,
}

impl From<CliAiAccelMode> for AiPowAccelMode {
    fn from(m: CliAiAccelMode) -> Self {
        match m {
            CliAiAccelMode::Auto => AiPowAccelMode::Auto,
            CliAiAccelMode::Cpu => AiPowAccelMode::CpuFast,
            CliAiAccelMode::Gpu => AiPowAccelMode::Gpu,
            CliAiAccelMode::Reference => AiPowAccelMode::Reference,
        }
    }
}

#[derive(clap::Args)]
struct NodeArgs {
    /// Directory for MDBX state, Zstd static segments, identity key, and peer book.
    #[arg(long, default_value = "./nockchain-data", help_heading = "Storage")]
    data_dir: PathBuf,
    /// Storage retention profile (`pruned` or `archive`).
    #[arg(long, value_enum, default_value = "pruned", help_heading = "Storage")]
    mode: CliStorageMode,
    /// Storage durability mode (`durable` = fsync per commit; `safe-no-sync` = fast backfill).
    #[arg(long, value_enum, default_value = "durable", help_heading = "Storage")]
    db_sync_mode: CliDbSyncMode,
    /// Number of recent blocks of reorg undo data retained in pruned mode.
    #[arg(long, default_value_t = 256, help_heading = "Storage")]
    keep_undo_blocks: u64,
    /// Number of recent blocks of raw PoW proofs retained in pruned mode.
    #[arg(long, default_value_t = 256, help_heading = "Storage")]
    keep_proofs_blocks: u64,
    /// Zstd compression level for static history segments (`1..=19`).
    #[arg(long, default_value_t = 3, help_heading = "Storage")]
    zstd_level: i32,

    /// QUIC v1 libp2p listen multiaddr.
    #[arg(long, default_value = "/ip4/0.0.0.0/udp/33416/quic-v1", help_heading = "Networking")]
    p2p_listen: String,
    /// Additional peer multiaddr(s) to dial at startup (repeatable).
    #[arg(long, help_heading = "Networking")]
    bootnodes: Vec<String>,
    /// Do not dial built-in mainnet bootnodes.
    #[arg(long, default_value_t = false, help_heading = "Networking")]
    no_default_bootnodes: bool,
    /// Start syncing from this height (`None` resumes after local tip, or `0` from genesis).
    #[arg(long, help_heading = "Networking")]
    sync_from_height: Option<u64>,
    /// Optional finite block count for benchmark runs (prints JSON report and exits).
    #[arg(long, help_heading = "Networking")]
    max_blocks: Option<u64>,
    /// Blocks fetched per `/nockchain-2-req-res` range batch (`1..=128`).
    #[arg(long, default_value_t = 32, help_heading = "Networking")]
    batch_size: u8,
    /// Disable automatic mainnet P2P sync loop (serve local DB and RPC only).
    #[arg(long, default_value_t = false, help_heading = "Networking")]
    no_sync: bool,

    /// Directory for caching derived AI-PoW Plonky3 verifier setup contexts.
    #[arg(long, help_heading = "Verification")]
    vk_cache_dir: Option<PathBuf>,
    /// Concurrent Plonky3 AI-PoW recursive STARK verifications (`1` = low RAM, `2..=6` = faster catch-up).
    #[arg(long, default_value_t = 1, help_heading = "Verification")]
    ai_verify_concurrency: usize,
    /// AI-PoW L0 commitment acceleration backend (`auto`, `cpu`, `gpu`, `reference`).
    #[arg(long, value_enum, default_value = "auto", help_heading = "Verification")]
    ai_accel: CliAiAccelMode,
    /// Disable live wall-clock `+7200s` future-timestamp enforcement (testing only).
    #[arg(long, default_value_t = false, hide = true)]
    allow_future_timestamps: bool,

    /// Public gRPC v2/v3 bind address.
    #[arg(long, default_value = "127.0.0.1:5556", help_heading = "RPC & Security")]
    grpc_addr: SocketAddr,
    /// Optional bind address for private `nockchain.private.v1.NockAppService` (miners and pearld).
    #[arg(long, help_heading = "RPC & Security")]
    private_grpc_addr: Option<SocketAddr>,
    /// Operator bearer token for private gRPC admin pokes (prefer `--private-auth-token-file`).
    #[arg(long, help_heading = "RPC & Security")]
    private_auth_token: Option<String>,
    /// File containing the operator bearer token for private gRPC.
    #[arg(long, help_heading = "RPC & Security")]
    private_auth_token_file: Option<PathBuf>,
    /// Restricted miner bearer token for private gRPC (prefer `--private-miner-token-file`).
    #[arg(long, help_heading = "RPC & Security")]
    private_miner_token: Option<String>,
    /// File containing the restricted miner bearer token for private gRPC.
    #[arg(long, help_heading = "RPC & Security")]
    private_miner_token_file: Option<PathBuf>,
    /// Read-only bridge reader bearer token for private gRPC (prefer `--private-bridge-reader-token-file`).
    #[arg(long, help_heading = "RPC & Security")]
    private_bridge_reader_token: Option<String>,
    /// File containing the read-only bridge reader bearer token for private gRPC.
    #[arg(long, help_heading = "RPC & Security")]
    private_bridge_reader_token_file: Option<PathBuf>,
    /// Allow binding `--private-grpc-addr` on a non-loopback IP without bearer tokens (testing only).
    #[arg(long, default_value_t = false, hide = true)]
    allow_unauthenticated_private_grpc: bool,
    /// HTTP JSON status and Prometheus `/metrics` bind address.
    #[arg(long, default_value = "127.0.0.1:8080", help_heading = "RPC & Security")]
    http_addr: SocketAddr,

    /// Enable block-template generation and `%mine-zk`/`%mine-ai` effect emission on startup.
    #[arg(long, default_value_t = false, help_heading = "Mining")]
    mining_enabled: bool,
    /// Miner coinbase payout lock-root PKH(s) in base58 (repeatable; equal shares if multiple).
    #[arg(long, help_heading = "Mining")]
    mining_pkh: Vec<String>,

    /// Log format (`compact`, `pretty`, `json`).
    #[arg(long, value_enum, default_value = "compact", help_heading = "Output")]
    log_format: CliLogFormat,
    /// Suppress the boot banner on startup.
    #[arg(long, default_value_t = false, help_heading = "Output")]
    no_banner: bool,
    /// Launch the interactive terminal monitor (`ratatui`) instead of scrolling logs.
    #[arg(long, default_value_t = false, help_heading = "Output")]
    tui: bool,
}

impl std::fmt::Debug for NodeArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeArgs")
            .field("data_dir", &self.data_dir)
            .field("mode", &self.mode)
            .field("db_sync_mode", &self.db_sync_mode)
            .field("keep_undo_blocks", &self.keep_undo_blocks)
            .field("keep_proofs_blocks", &self.keep_proofs_blocks)
            .field("zstd_level", &self.zstd_level)
            .field("p2p_listen", &self.p2p_listen)
            .field("bootnodes", &self.bootnodes)
            .field("no_default_bootnodes", &self.no_default_bootnodes)
            .field("grpc_addr", &self.grpc_addr)
            .field("private_grpc_addr", &self.private_grpc_addr)
            .field(
                "private_auth_token",
                &self.private_auth_token.as_ref().map(|_| "<redacted>"),
            )
            .field("private_auth_token_file", &self.private_auth_token_file)
            .field(
                "private_miner_token",
                &self.private_miner_token.as_ref().map(|_| "<redacted>"),
            )
            .field("private_miner_token_file", &self.private_miner_token_file)
            .field(
                "private_bridge_reader_token",
                &self
                    .private_bridge_reader_token
                    .as_ref()
                    .map(|_| "<redacted>"),
            )
            .field(
                "private_bridge_reader_token_file",
                &self.private_bridge_reader_token_file,
            )
            .field(
                "allow_unauthenticated_private_grpc",
                &self.allow_unauthenticated_private_grpc,
            )
            .field("http_addr", &self.http_addr)
            .field("sync_from_height", &self.sync_from_height)
            .field("max_blocks", &self.max_blocks)
            .field("batch_size", &self.batch_size)
            .field("vk_cache_dir", &self.vk_cache_dir)
            .field("ai_verify_concurrency", &self.ai_verify_concurrency)
            .field("ai_accel", &self.ai_accel)
            .field("mining_enabled", &self.mining_enabled)
            .field("mining_pkh", &self.mining_pkh)
            .field("no_sync", &self.no_sync)
            .field("allow_future_timestamps", &self.allow_future_timestamps)
            .field("log_format", &self.log_format)
            .field("no_banner", &self.no_banner)
            .field("tui", &self.tui)
            .finish()
    }
}

fn read_secret_token_file(path: &std::path::Path, flag_name: &str) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {flag_name} at {}", path.display()))?;
    let trimmed = raw.trim().to_string();
    anyhow::ensure!(
        !trimmed.is_empty(),
        "{flag_name} at {} is empty after trimming whitespace",
        path.display()
    );
    Ok(trimmed)
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a full Nockchain node (MDBX + Zstd StaticFiles, QUIC v1 P2P, gRPC v2/v3, HTTP/Prometheus).
    Node(Box<NodeArgs>),
    /// Query a running node over HTTP for live tip, peer, and storage status.
    Status {
        /// Running node HTTP base URL.
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        http: String,
        /// Emit raw machine-readable JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect canonical blocks, transactions, and lock-root balances from local MDBX storage.
    Inspect {
        #[command(subcommand)]
        target: InspectTarget,
    },
    /// Run the portable Tier 2 GPU vs Tier 1 CPU AI-PoW Goldilocks Tip5 L0 commitment parity test.
    GpuBench {
        /// Matrix row count (power of two in `1024..=524288`).
        #[arg(long, default_value_t = 65_536)]
        rows: usize,
        /// Emit raw machine-readable JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Database inspection and compaction utilities.
    Db {
        #[command(subcommand)]
        action: DbAction,
    },
    /// Cryptographically verify a mainnet golden fixtures JSON file end to end.
    VerifyFixtures {
        #[arg(long, default_value = "fixtures/mainnet/golden_blocks.json")]
        path: PathBuf,
        #[arg(long)]
        vk_cache_dir: Option<PathBuf>,
        /// Skip real Plonky3 AI-PoW STARK verification (smoke checks only; default verifies all proofs).
        #[arg(long, default_value_t = false)]
        skip_ai_pow: bool,
        /// AI-PoW L0 commitment acceleration backend (`auto`, `cpu`, `gpu`, `reference`).
        #[arg(long, value_enum, default_value = "auto")]
        ai_accel: CliAiAccelMode,
        /// Optional `NockrStore` output directory to commit every verified block into.
        #[arg(long)]
        write_db: Option<PathBuf>,
        /// Optional minimum block height filter when verifying or writing fixtures.
        #[arg(long)]
        min_height: Option<u64>,
    },
    /// Run built-in performance benchmarks (multisig Schnorr, mempool, storage, STARK).
    Bench {
        #[arg(long, default_value = "fixtures/mainnet/golden_blocks.json")]
        fixtures: PathBuf,
    },
    /// Benchmark live gRPC v2/v3 endpoints (compatible with both nockchain-rs and legacy nockchain).
    RpcBench {
        /// Target gRPC URL (e.g. `http://127.0.0.1:5556`).
        #[arg(long)]
        endpoint: String,
        /// Optional `first_name` base58 hash for `WalletGetBalance`.
        #[arg(long)]
        first_name: Option<String>,
        /// Optional block height for `GetBlocks` and `GetBlockDetails`.
        #[arg(long)]
        height: Option<u64>,
        /// Optional transaction ID (base58) for `GetTransactionDetails` and `TransactionAccepted`.
        #[arg(long)]
        tx_id: Option<String>,
        /// Number of timed requests per RPC method (after 2 warmup requests).
        #[arg(long, default_value_t = 30)]
        iterations: usize,
        /// Concurrent clients for the parallel `WalletGetBalance` throughput test.
        #[arg(long, default_value_t = 8)]
        concurrency: usize,
        /// Page size for `WalletGetBalance` and `GetBlocks`.
        #[arg(long, default_value_t = 50)]
        page_limit: u32,
        /// Also benchmark `nockr.v3.NockrStreamService::BatchGetBalances`.
        #[arg(long, default_value_t = false)]
        include_v3: bool,
    },
    /// Generate shell completion scripts for bash, zsh, or fish.
    Completions {
        /// Target shell (`bash`, `zsh`, `fish`).
        shell: Shell,
    },
}

#[derive(Subcommand, Debug)]
enum InspectTarget {
    /// Inspect a canonical block header by numeric height or base58 digest.
    Block {
        /// Block height (e.g. `198708`) or base58 block hash.
        query: String,
        #[arg(long, default_value = "./nockchain-data")]
        data_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect a committed transaction by base58 transaction ID.
    Tx {
        /// Base58 transaction ID.
        tx_id: String,
        #[arg(long, default_value = "./nockchain-data")]
        data_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Query live UTXOs and total balance for a base58 lock root (`first_name`).
    Balance {
        /// Base58 lock root (`first_name`).
        lock_root: String,
        #[arg(long, default_value = "./nockchain-data")]
        data_dir: PathBuf,
        #[arg(long, default_value_t = 100)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum DbAction {
    /// Print storage statistics, live UTXO count, and Zstd compression telemetry.
    Stats {
        #[arg(long, default_value = "./nockchain-data")]
        data_dir: PathBuf,
    },
    /// Prune expired proofs and undo logs (in pruned mode) and compact segments on disk.
    Compact {
        #[arg(long, default_value = "./nockchain-data")]
        data_dir: PathBuf,
        #[arg(long, default_value_t = 256)]
        keep_undo_blocks: u64,
        #[arg(long, default_value_t = 256)]
        keep_proofs_blocks: u64,
    },
}

#[derive(Deserialize)]
struct FixtureTx {
    id: String,
    fee: u64,
    jam_b64: String,
}

#[derive(Deserialize)]
struct FixtureBlock {
    height: u64,
    jam_b64: String,
    pow_jam_b64: Option<String>,
    txs: Vec<FixtureTx>,
}

fn init_tracing(format: CliLogFormat, tui_logs: Option<tui::TuiLogBuffer>) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,libmdbx=off,wgpu_core=warn,wgpu_hal=warn,naga=warn"));

    if let Some(ring) = tui_logs {
        let _ = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_target(true)
            .compact()
            .with_writer(tui::TuiMakeWriter::new(ring))
            .with_env_filter(filter)
            .try_init();
        return;
    }

    match format {
        CliLogFormat::Compact => {
            let _ = tracing_subscriber::fmt()
                .compact()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .try_init();
        }
        CliLogFormat::Pretty => {
            let _ = tracing_subscriber::fmt()
                .pretty()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .try_init();
        }
        CliLogFormat::Json => {
            let _ = tracing_subscriber::fmt()
                .json()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .try_init();
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let (log_fmt, tui_buf) = match &cli.command {
        Commands::Node(args) => {
            let use_tui = args.tui && args.max_blocks.is_none();
            let buf = if use_tui {
                Some(tui::TuiLogBuffer::new())
            } else {
                None
            };
            (args.log_format, buf)
        }
        _ => (CliLogFormat::Compact, None),
    };
    init_tracing(log_fmt, tui_buf.clone());

    match cli.command {
        Commands::Status { http, json } => cli_cmds::run_status(&http, json).await,
        Commands::Inspect { target } => match target {
            InspectTarget::Block {
                query,
                data_dir,
                json,
            } => cli_cmds::run_inspect_block(&data_dir, &query, json),
            InspectTarget::Tx {
                tx_id,
                data_dir,
                json,
            } => cli_cmds::run_inspect_tx(&data_dir, &tx_id, json),
            InspectTarget::Balance {
                lock_root,
                data_dir,
                limit,
                json,
            } => cli_cmds::run_inspect_balance(&data_dir, &lock_root, limit, json),
        },
        Commands::GpuBench { rows, json } => cli_cmds::run_gpu_bench(rows, json),
        Commands::Completions { shell } => {
            let mut cmd = Cli::command();
            clap_complete::generate(shell, &mut cmd, "nockchain-rs", &mut std::io::stdout());
            Ok(())
        }
        Commands::Node(args) => {
            let NodeArgs {
                data_dir,
                mode,
                db_sync_mode,
                keep_undo_blocks,
                keep_proofs_blocks,
                zstd_level,
                p2p_listen,
                bootnodes,
                no_default_bootnodes,
                grpc_addr,
                private_grpc_addr,
                private_auth_token,
                private_auth_token_file,
                private_miner_token,
                private_miner_token_file,
                private_bridge_reader_token,
                private_bridge_reader_token_file,
                allow_unauthenticated_private_grpc,
                http_addr,
                sync_from_height,
                max_blocks,
                batch_size,
                vk_cache_dir,
                ai_verify_concurrency,
                ai_accel,
                mining_enabled,
                mining_pkh,
                no_sync,
                allow_future_timestamps,
                log_format,
                no_banner,
                tui: tui_requested,
            } = *args;
            let json_logs = log_format == CliLogFormat::Json;
            let tui_active = tui_requested && max_blocks.is_none();
            let storage_mode = match mode {
                CliStorageMode::Pruned => StorageMode::Pruned {
                    keep_undo_blocks,
                    keep_proofs_blocks,
                },
                CliStorageMode::Archive => StorageMode::Archive,
            };
            let is_pruned = matches!(storage_mode, StorageMode::Pruned { .. });
            let sync_mode: DbSyncMode = db_sync_mode.into();
            let store = Arc::new(
                NockrStore::open(
                    StorageConfig::new(&data_dir)
                        .with_mode(storage_mode)
                        .with_sync_mode(sync_mode)
                        .with_zstd_level(zstd_level),
                )
                .context("failed to open NockrStore")?,
            );
            let cache_dir = vk_cache_dir.unwrap_or_else(|| data_dir.join("ai_pow_vk_cache"));
            let accel_mode: AiPowAccelMode = ai_accel.into();
            let validator = Arc::new(
                BlockValidator::new(ValidationConfig {
                    verify_pow: true,
                    enforce_checkpoints: true,
                    enforce_future_timestamp: !allow_future_timestamps,
                    now_nockchain_secs: None,
                    ai_pow_cache_dir: Some(cache_dir),
                    ai_verify_concurrency: ai_verify_concurrency.max(1),
                    ai_accel: accel_mode,
                })
                .context("failed to initialize BlockValidator")?,
            );
            let mempool = Arc::new(Mempool::new(MempoolConfig::default()));

            let listen_ma = p2p_listen
                .parse()
                .with_context(|| format!("invalid p2p multiaddr: {p2p_listen}"))?;
            let mut dial_list = Vec::new();
            if !no_default_bootnodes {
                for b in MAINNET_BOOTNODES {
                    if let Ok(ma) = b.parse() {
                        dial_list.push(ma);
                    }
                }
            }
            for b in bootnodes {
                dial_list.push(b.parse().with_context(|| format!("invalid bootnode: {b}"))?);
            }

            let has_genesis = store.get_header_by_height(0).ok().flatten().is_some();
            let has_existing_tip = store.tip().ok().flatten().is_some();
            let is_partial_anchor_db = !has_genesis && has_existing_tip;
            let allow_anchor = sync_from_height.is_some_and(|h| h > 0) && !has_genesis;
            if allow_anchor || is_partial_anchor_db {
                anyhow::ensure!(
                    !mining_enabled,
                    "--mining-enabled requires full genesis sync (--sync-from-height 0); partial mid-chain anchor databases cannot validate pre-anchor UTXOs"
                );
            }
            if allow_anchor {
                tracing::warn!(
                    sync_from_height = ?sync_from_height,
                    "starting in partial mid-chain anchor mode (--sync-from-height > 0); pre-anchor UTXO existence checks are skipped (use --sync-from-height 0 for full trustless validation)"
                );
            }
            let p2p = spawn_p2p_node(
                P2pConfig {
                    listen_addrs: vec![listen_ma],
                    bootnodes: dial_list,
                    allow_bootstrap_anchor: allow_anchor,
                    data_dir: Some(data_dir.clone()),
                    ..Default::default()
                },
                Arc::clone(&store),
                Arc::clone(&validator),
                Arc::clone(&mempool),
            )
            .await
            .context("failed to spawn P2P swarm")?;

            let mut mining_shares = Vec::with_capacity(mining_pkh.len());
            for pkh_str in &mining_pkh {
                let d = Digest::from_base58(pkh_str)
                    .with_context(|| format!("invalid --mining-pkh base58 digest: {pkh_str}"))?;
                mining_shares.push((d, 1u64));
            }
            let mining_coordinator =
                if private_grpc_addr.is_some() || mining_enabled || !mining_shares.is_empty() {
                    let p2p_for_hook = p2p.clone();
                    let hook: BlockBroadcastHook =
                        Arc::new(move |header_jam, pow_jam, txs_jam| {
                            let p2p_clone = p2p_for_hook.clone();
                            tokio::spawn(async move {
                                if let Err(e) =
                                    p2p_clone.broadcast_block(header_jam, pow_jam, txs_jam).await
                                {
                                    tracing::warn!(
                                        error = %e,
                                        "failed to broadcast newly mined block over P2P"
                                    );
                                }
                            });
                        });
                    Some(MiningCoordinator::new_with_commit_lock(
                        Arc::clone(&store),
                        Arc::clone(&validator),
                        Arc::clone(&mempool),
                        MiningConfig {
                            enabled: mining_enabled,
                            mining_shares,
                            enable_zk: true,
                            enable_ai: true,
                        },
                        Some(hook),
                        Some(p2p.commit_lock()),
                    ))
                } else {
                    None
                };

            let mut rpc_cfg = RpcConfig {
                grpc_bind_addr: grpc_addr,
                http_bind_addr: http_addr,
                ..Default::default()
            }
            .with_allow_unauthenticated_non_loopback_private_grpc(
                allow_unauthenticated_private_grpc,
            );
            if let Some(priv_addr) = private_grpc_addr {
                rpc_cfg = rpc_cfg.with_private_grpc_bind_addr(priv_addr);
            }
            if private_auth_token.is_some() {
                tracing::warn!(
                    "--private-auth-token was supplied directly via CLI flag and may be visible \
                     in process listings (`ps`/cmdline); prefer --private-auth-token-file or \
                     NOCKCHAIN_PRIVATE_GRPC_AUTH_TOKEN"
                );
            }
            if private_miner_token.is_some() {
                tracing::warn!(
                    "--private-miner-token was supplied directly via CLI flag and may be visible \
                     in process listings (`ps`/cmdline); prefer --private-miner-token-file or \
                     NOCKCHAIN_PRIVATE_GRPC_MINER_TOKEN"
                );
            }
            if private_bridge_reader_token.is_some() {
                tracing::warn!(
                    "--private-bridge-reader-token was supplied directly via CLI flag and may be \
                     visible in process listings (`ps`/cmdline); prefer \
                     --private-bridge-reader-token-file or NOCKCHAIN_PRIVATE_GRPC_BRIDGE_READER_TOKEN"
                );
            }
            let private_auth_token = match private_auth_token_file {
                Some(path) => Some(read_secret_token_file(&path, "--private-auth-token-file")?),
                None => private_auth_token
                    .or_else(|| std::env::var("NOCKCHAIN_PRIVATE_GRPC_AUTH_TOKEN").ok()),
            };
            let private_miner_token = match private_miner_token_file {
                Some(path) => Some(read_secret_token_file(&path, "--private-miner-token-file")?),
                None => private_miner_token
                    .or_else(|| std::env::var("NOCKCHAIN_PRIVATE_GRPC_MINER_TOKEN").ok()),
            };
            let private_bridge_reader_token = match private_bridge_reader_token_file {
                Some(path) => Some(read_secret_token_file(
                    &path,
                    "--private-bridge-reader-token-file",
                )?),
                None => private_bridge_reader_token.or_else(|| {
                    std::env::var("NOCKCHAIN_PRIVATE_GRPC_BRIDGE_READER_TOKEN").ok()
                }),
            };
            if let Some(tok) = private_auth_token {
                rpc_cfg = rpc_cfg.with_private_auth_token(tok);
            }
            if let Some(tok) = private_miner_token {
                rpc_cfg = rpc_cfg.with_private_miner_token(tok);
            }
            if let Some(tok) = private_bridge_reader_token {
                rpc_cfg = rpc_cfg.with_private_bridge_reader_token(tok);
            }
            let maint_mining = mining_coordinator.clone();
            if let Some(coord) = mining_coordinator {
                rpc_cfg = rpc_cfg.with_mining(coord);
            }

            let rpc = spawn_rpc_servers(
                rpc_cfg,
                RpcContext {
                    store: Arc::clone(&store),
                    mempool: Arc::clone(&mempool),
                    p2p: Some(p2p.clone()),
                },
            )
            .await
            .context("failed to start RPC servers")?;

            let stats = store.stats()?;
            let storage_mode_str = if is_pruned { "pruned" } else { "archive" }.to_string();
            let durability_str = match sync_mode {
                DbSyncMode::Durable => "durable",
                DbSyncMode::SafeNoSync => "safe-no-sync",
            }
            .to_string();
            let ai_backend_name = {
                let base = validator.ai_verifier().active_backend_name();
                #[cfg(feature = "gpu")]
                {
                    if let Some(adapter) = nockr_consensus::gpu_l0_commit::gpu_adapter_name() {
                        format!("{base} ({adapter})")
                    } else {
                        base.to_string()
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    base.to_string()
                }
            };
            if !tui_active {
                banner::print_boot_banner(no_banner, json_logs);
                banner::print_startup_summary(
                    &banner::StartupSummary {
                        network: "mainnet".to_string(),
                        peer_id: p2p.local_peer_id().to_string(),
                        tip_height: stats.tip_height,
                        storage_mode: storage_mode_str.clone(),
                        durability: durability_str.clone(),
                        data_dir: data_dir.display().to_string(),
                        ai_backend: ai_backend_name.clone(),
                        ai_concurrency: ai_verify_concurrency.max(1),
                        p2p_listen: p2p_listen.clone(),
                        grpc_addr: rpc.grpc_addr.to_string(),
                        private_grpc_addr: rpc.private_grpc_addr.map(|a| a.to_string()),
                        http_addr: rpc.http_addr.to_string(),
                        mining_enabled,
                    },
                    json_logs,
                );
            }
            info!(
                peer_id = %p2p.local_peer_id(),
                tip_height = ?stats.tip_height,
                grpc = %rpc.grpc_addr,
                private_grpc = ?rpc.private_grpc_addr,
                http = %rpc.http_addr,
                ai_backend = %ai_backend_name,
                db_sync_mode = ?sync_mode,
                enforce_future_timestamp = !allow_future_timestamps,
                mining_enabled,
                "nockchain-rs node online"
            );

            // Background maintenance tasks (mempool TTL purge + scheduled pruned compaction).
            let (maint_stop_tx, mut maint_stop_rx) = tokio::sync::watch::channel(false);
            let maint_mempool = Arc::clone(&mempool);
            let maint_store = Arc::clone(&store);
            let maint_commit_lock = p2p.commit_lock();
            let maint_handle = tokio::spawn(async move {
                let mut purge_tick =
                    tokio::time::interval(std::time::Duration::from_secs(60));
                purge_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut compact_tick =
                    tokio::time::interval(std::time::Duration::from_secs(600));
                compact_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut template_tick =
                    tokio::time::interval(std::time::Duration::from_secs(10));
                template_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                // Consume initial immediate ticks.
                purge_tick.tick().await;
                compact_tick.tick().await;
                template_tick.tick().await;
                loop {
                    if *maint_stop_rx.borrow() {
                        break;
                    }
                    tokio::select! {
                        _ = maint_stop_rx.changed() => break,
                        _ = template_tick.tick(), if maint_mining.is_some() => {
                            if let Some(coord) = maint_mining.as_ref().map(Arc::clone) {
                                let _ = tokio::task::spawn_blocking(move || {
                                    coord.refresh_templates(false);
                                }).await;
                            }
                        }
                        _ = purge_tick.tick() => {
                            let purged = maint_mempool.purge_expired();
                            if purged > 0 {
                                info!(purged, "purged expired mempool transactions");
                            }
                        }
                        _ = compact_tick.tick(), if is_pruned => {
                            let _guard = tokio::select! {
                                _ = maint_stop_rx.changed() => break,
                                guard = maint_commit_lock.lock() => guard,
                            };
                            if *maint_stop_rx.borrow() {
                                break;
                            }
                            let s = Arc::clone(&maint_store);
                            match tokio::task::spawn_blocking(move || s.compact_and_prune()).await {
                                Ok(Ok(rep)) if rep.bytes_reclaimed > 0 => {
                                    info!(
                                        bytes_reclaimed = rep.bytes_reclaimed,
                                        pruned_undo_logs = rep.pruned_undo_logs,
                                        pruned_proofs = rep.pruned_proofs,
                                        "scheduled pruned storage compaction completed"
                                    );
                                }
                                Ok(Err(e)) => {
                                    tracing::warn!(error = %e, "scheduled storage compaction failed");
                                }
                                Err(e) => {
                                    tracing::warn!(error = %e, "scheduled compaction worker panicked");
                                }
                                _ => {}
                            }
                        }
                    }
                }
            });

            let mut sync_handle: Option<tokio::task::JoinHandle<()>> = None;
            if !no_sync {
                let sync_opts = MainnetSyncOptions {
                    start_height: sync_from_height,
                    max_blocks,
                    batch_size,
                    follow_tip: max_blocks.is_none(),
                    ..Default::default()
                };
                if max_blocks.is_some() {
                    // Finite live sync benchmark mode: run until `max_blocks` synced or shutdown signal!
                    let p2p_finite = p2p.clone();
                    let mut finite_handle =
                        tokio::spawn(async move { p2p_finite.sync_from_mainnet(sync_opts).await });
                    let (report_opt, pending_finite) = tokio::select! {
                        res = &mut finite_handle => {
                            let report = res
                                .context("mainnet sync task panicked")?
                                .context("mainnet sync failed")?;
                            (Some(report), None)
                        }
                        _ = wait_for_shutdown_signal() => {
                            info!("shutdown signal received during finite sync");
                            (None, Some(finite_handle))
                        }
                    };
                    rpc.shutdown();
                    let _ = maint_stop_tx.send(true);
                    p2p.shutdown().await;
                    if let Some(handle) = pending_finite {
                        if tokio::time::timeout(std::time::Duration::from_secs(15), handle)
                            .await
                            .is_err()
                        {
                            tracing::warn!(
                                "finite sync task did not exit within 15s; continuing shutdown"
                            );
                        }
                    }
                    let _ = maint_handle.await;
                    let commit_lock = p2p.commit_lock();
                    let _commit_guard = commit_lock.lock().await;
                    let flush_store = Arc::clone(&store);
                    tokio::task::spawn_blocking(move || flush_store.flush())
                        .await
                        .context("storage flush worker panicked")?
                        .context("failed to flush NockrStore on shutdown")?;
                    if let Some(report) = report_opt {
                        println!("{}", serde_json::to_string_pretty(&report)?);
                    }
                    return Ok(());
                } else {
                    let p2p_sync = p2p.clone();
                    let store_sync = Arc::clone(&store);
                    let mut sync_stop_rx = maint_stop_tx.subscribe();
                    sync_handle = Some(tokio::spawn(async move {
                        let mut attempt = 0u64;
                        loop {
                            if *sync_stop_rx.borrow() {
                                break;
                            }
                            // Preserve `--sync-from-height <H>` across retries until at least one
                            // block has been committed at/past the configured start height!
                            let has_committed_tip = store_sync
                                .tip()
                                .ok()
                                .flatten()
                                .is_some_and(|(tip_h, _)| {
                                    sync_opts
                                        .start_height
                                        .is_none_or(|start_h| tip_h >= start_h)
                                });
                            let run_opts = if attempt > 0 && has_committed_tip {
                                MainnetSyncOptions {
                                    start_height: None,
                                    ..sync_opts.clone()
                                }
                            } else {
                                sync_opts.clone()
                            };
                            attempt = attempt.saturating_add(1);
                            // Do NOT cancel `sync_from_mainnet` via `select!` on shutdown;
                            // `p2p.shutdown().await` notifies it cooperatively so any in-flight
                            // blocking batch finishes cleanly while holding `reorg_lock`.
                            let res = p2p_sync.sync_from_mainnet(run_opts).await;
                            if *sync_stop_rx.borrow() {
                                break;
                            }
                            match res {
                                Ok(_) => {
                                    tracing::info!(
                                        "mainnet sync exited cleanly; resuming tip follow in 5s"
                                    );
                                }
                                Err(e) => {
                                    tracing::error!(
                                        error = %e,
                                        attempt,
                                        "mainnet sync error; retrying in 5s"
                                    );
                                }
                            }
                            tokio::select! {
                                _ = sync_stop_rx.changed() => break,
                                _ = tokio::time::sleep(std::time::Duration::from_secs(5)) => {}
                            }
                        }
                    }));
                }
            }

            if let Some(logs) = tui_buf {
                let tui_stop_rx = maint_stop_tx.subscribe();
                let tui_ctx = tui::TuiContext {
                    store: Arc::clone(&store),
                    mempool: Arc::clone(&mempool),
                    p2p: p2p.clone(),
                    ai_backend: ai_backend_name,
                    storage_mode: storage_mode_str,
                    durability: durability_str,
                    grpc_addr: rpc.grpc_addr.to_string(),
                    http_addr: rpc.http_addr.to_string(),
                    logs,
                };
                let mut tui_handle = tokio::task::spawn_blocking(move || {
                    tui::run_tui_blocking(tui_ctx, tui_stop_rx)
                });
                tokio::select! {
                    _ = wait_for_shutdown_signal() => {
                        let _ = maint_stop_tx.send(true);
                        let _ = tui_handle.await;
                    }
                    res = &mut tui_handle => {
                        if let Ok(Err(e)) = res {
                            tracing::warn!(error = %e, "terminal dashboard exited with error");
                        }
                    }
                }
            } else {
                wait_for_shutdown_signal().await;
            }
            info!("shutdown signal received: draining services and flushing storage");
            // 1. Stop accepting new RPC requests.
            rpc.shutdown();
            // 2. Signal maintenance & sync supervisors and stop P2P so `sync_from_mainnet`
            //    exits cooperatively after finishing any in-flight batch commit.
            let _ = maint_stop_tx.send(true);
            p2p.shutdown().await;
            // 3. Await background sync supervisor (with 15s timeout fallback).
            if let Some(handle) = sync_handle {
                if tokio::time::timeout(std::time::Duration::from_secs(15), handle)
                    .await
                    .is_err()
                {
                    tracing::warn!(
                        "background sync supervisor did not exit within 15s; continuing shutdown"
                    );
                }
            }
            // 4. Await maintenance task exit.
            let _ = maint_handle.await;
            // 5. Acquire commit_lock, flush storage cleanly, and exit.
            let commit_lock = p2p.commit_lock();
            let _commit_guard = commit_lock.lock().await;
            let flush_store = Arc::clone(&store);
            tokio::task::spawn_blocking(move || flush_store.flush())
                .await
                .context("storage flush worker panicked")?
                .context("failed to flush NockrStore on shutdown")?;
            Ok(())
        }

        Commands::VerifyFixtures {
            path,
            vk_cache_dir,
            skip_ai_pow,
            ai_accel,
            write_db,
            min_height,
        } => {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            let blocks: Vec<FixtureBlock> = serde_json::from_str(&raw)?;
            let b64 = base64::engine::general_purpose::STANDARD;
            let accel_mode: AiPowAccelMode = ai_accel.into();
            let ai_verifier =
                AiPowVerifier::with_options(vk_cache_dir.clone(), 1, accel_mode)?;
            println!(
                "AI-PoW backend: {} (mode={accel_mode:?})",
                ai_verifier.active_backend_name()
            );
            let out_store = match write_db {
                Some(dir) => Some(NockrStore::open(
                    StorageConfig::new(&dir).with_mode(StorageMode::Archive),
                )?),
                None => None,
            };
            let db_validator = if out_store.is_some() {
                Some(BlockValidator::new(ValidationConfig {
                    verify_pow: !skip_ai_pow,
                    enforce_checkpoints: true,
                    enforce_future_timestamp: false,
                    now_nockchain_secs: None,
                    ai_pow_cache_dir: vk_cache_dir,
                    ai_verify_concurrency: 1,
                    ai_accel: accel_mode,
                })?)
            } else {
                None
            };

            let t_all = Instant::now();
            let mut zk_ok = 0usize;
            let mut ai_ok = 0usize;
            let mut txs_ok = 0usize;
            let mut sigs_ok = 0usize;
            let mut committed = 0usize;

            for fb in &blocks {
                if let Some(min_h) = min_height {
                    if fb.height < min_h {
                        continue;
                    }
                }
                let hdr_bytes = b64.decode(&fb.jam_b64)?;
                if let (Some(store), Some(val)) = (&out_store, &db_validator) {
                    let pow_opt = fb
                        .pow_jam_b64
                        .as_deref()
                        .map(|s| b64.decode(s))
                        .transpose()?;
                    let txs_vec: Vec<Vec<u8>> = fb
                        .txs
                        .iter()
                        .map(|t| b64.decode(&t.jam_b64))
                        .collect::<Result<Vec<_>, _>>()?;
                    let v = val.validate_block(store, hdr_bytes, pow_opt, txs_vec, true)?;
                    match v.puzzle_kind {
                        PuzzleKind::Zk => zk_ok += 1,
                        PuzzleKind::Ai => ai_ok += 1,
                    }
                    txs_ok += v.bundle.raw_txs.len();
                    sigs_ok += v.total_sigs_verified;
                    store.commit_block(v.bundle)?;
                    committed += 1;
                    println!(
                        "  [COMMITTED OK]      height={:<7} kind={:?} txs={} sigs={}",
                        fb.height, v.puzzle_kind, fb.txs.len(), v.total_sigs_verified
                    );
                    continue;
                }
                let mut arena = NounArena::new();
                let root =
                    cue_with_budget(&mut arena, &hdr_bytes, CueBudget::DEFAULT_WIRE, true)?;
                let mut page = Page::decode_noun(&arena, root)?;
                let total_fees: u64 = fb.txs.iter().map(|t| t.fee).sum();
                validate_coinbase(&page, total_fees)?;

                if let Some(pow_b64) = &fb.pow_jam_b64 {
                    let pow_bytes = b64.decode(pow_b64)?;
                    let mut pa = NounArena::new();
                    let pr =
                        cue_with_budget(&mut pa, &pow_bytes, CueBudget::DEFAULT_WIRE, true)?;
                    let pow = PowArtifact::decode_noun(&pa, pr)?;
                    let kind = pow.puzzle_kind();
                    page.pow = Some(pow);
                    let recomputed = page.compute_digest()?;
                    anyhow::ensure!(
                        recomputed == page.digest,
                        "height {} digest mismatch",
                        fb.height
                    );
                    match kind {
                        PuzzleKind::Zk => {
                            let t0 = Instant::now();
                            let _ = verify_page_zk_pow(&page, &pow_bytes)?;
                            println!(
                                "  [ZK-PoW STARK OK]   height={:<7} verified in {:.1} ms",
                                fb.height,
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                            zk_ok += 1;
                        }
                        PuzzleKind::Ai if !skip_ai_pow => {
                            let t0 = Instant::now();
                            let v = ai_verifier.verify_page_ai_pow(&page, &pow_bytes)?;
                            println!(
                                "  [AI-PoW PLONKY3 OK] height={:<7} shape=({:?}, H={}, sxb={}) verified in {:.1} ms",
                                fb.height,
                                v.shape_key.rules,
                                v.shape_key.trace_height,
                                v.shape_key.sx_bound,
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                            ai_ok += 1;
                        }
                        PuzzleKind::Ai => {
                            println!("  [AI-PoW SKIPPED]    height={:<7}", fb.height);
                        }
                    }
                }

                let allow_v0 = fb.height < nockr_primitives::constants::V1_PHASE_HEIGHT;
                let allow_v1 = fb.height >= nockr_primitives::constants::V1_PHASE_HEIGHT;
                for ftx in &fb.txs {
                    let tb = b64.decode(&ftx.jam_b64)?;
                    let mut ta = NounArena::new();
                    let tr = cue_with_budget(&mut ta, &tb, CueBudget::CONSENSUS_TX, true)?;
                    let raw_tx = if allow_v1 && nockr_primitives::tx::is_validated_tx_v1_wrapper(&ta, tr) {
                        let (v1, _) = nockr_primitives::tx::ValidatedTxV1::decode_raw_only(&ta, tr)?;
                        nockr_primitives::tx::RawTx::V1(v1)
                    } else {
                        nockr_primitives::tx::RawTx::decode_noun_with_gates(
                            &ta,
                            tr,
                            allow_v0,
                            allow_v1,
                        )?
                    };
                    let computed = raw_tx.compute_id()?;
                    anyhow::ensure!(raw_tx.id() == computed, "tx declared id != computed id");
                    anyhow::ensure!(computed.to_base58() == ftx.id, "tx id mismatch");
                    match raw_tx {
                        nockr_primitives::tx::RawTx::V1(v1) => {
                            let min_fee = v1.calculate_min_fee(fb.height)?;
                            let total_fee = v1.total_fee()?;
                            anyhow::ensure!(
                                total_fee >= min_fee,
                                "fixture v1 tx {} fee {} below min_fee {} at height {}",
                                ftx.id,
                                total_fee,
                                min_fee,
                                fb.height
                            );
                            sigs_ok += v1.verify_all_witnesses_parallel(fb.height, None)?;
                        }
                        nockr_primitives::tx::RawTx::V0(v0) => {
                            sigs_ok += v0.verify_signatures_parallel()?;
                        }
                    }
                    txs_ok += 1;
                }
            }

            if let Some(store) = &out_store {
                store.flush()?;
            }
            println!(
                "\n[VERIFY-FIXTURES COMPLETE] blocks={} committed={} zk_starks={} ai_plonky3={} txs={} schnorr_sigs={} elapsed={:.2}s",
                blocks.len(),
                committed,
                zk_ok,
                ai_ok,
                txs_ok,
                sigs_ok,
                t_all.elapsed().as_secs_f64()
            );
            Ok(())
        }

        Commands::Db { action } => match action {
            DbAction::Stats { data_dir } => {
                let store = NockrStore::open(StorageConfig::new(&data_dir))?;
                let st = store.stats()?;
                println!("{}", serde_json::to_string_pretty(&st)?);
                Ok(())
            }
            DbAction::Compact {
                data_dir,
                keep_undo_blocks,
                keep_proofs_blocks,
            } => {
                let store = NockrStore::open(StorageConfig::new(&data_dir).with_mode(
                    StorageMode::Pruned {
                        keep_undo_blocks,
                        keep_proofs_blocks,
                    },
                ))?;
                let report = store.compact_and_prune()?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
        },

        Commands::Bench { fixtures } => {
            let raw = std::fs::read_to_string(&fixtures)
                .with_context(|| format!("failed to read {}", fixtures.display()))?;
            let blocks: Vec<FixtureBlock> = serde_json::from_str(&raw)?;
            let b64 = base64::engine::general_purpose::STANDARD;

            // 1. Cheetah Schnorr 500-input 3-of-4 multisig tx benchmark (1,500 sigs).
            let multisig_tx = &blocks
                .iter()
                .find(|b| b.height == 198_708)
                .context("height 198708 missing in fixtures")?
                .txs[1];
            let ms_bytes = b64.decode(&multisig_tx.jam_b64)?;
            let mut arena = NounArena::new();
            let root = cue_with_budget(&mut arena, &ms_bytes, CueBudget::DEFAULT_WIRE, true)?;
            let (vtx, _) = nockr_primitives::tx::ValidatedTxV1::decode_noun(&arena, root)?;
            let t0 = Instant::now();
            let sigs = vtx.raw_tx.verify_all_witnesses_parallel(198_708, None)?;
            let ms_schnorr = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[BENCH 1] 500-input 3-of-4 multisig ({sigs} Cheetah Schnorr sigs): {:.2} ms ({:.0} sigs/sec)",
                ms_schnorr,
                (sigs as f64) / (ms_schnorr / 1000.0)
            );

            // 2. Mempool flood benchmark (all 17 mainnet txs incl. 10 x 500-input multisig txs).
            let pool = Mempool::new(MempoolConfig {
                require_live_utxos: false,
                ..Default::default()
            });
            for fb in &blocks {
                for ftx in &fb.txs {
                    let tb = b64.decode(&ftx.jam_b64)?;
                    let _ = pool.admit_raw_tx(tb, fb.height, None);
                }
            }
            let budget = MAX_BLOCK_SIZE_BITS - 1_500_000;
            let t1 = Instant::now();
            let cand = pool.select_candidate_txs(budget);
            let us_cand = t1.elapsed().as_micros();
            println!(
                "[BENCH 2] Mempool flood candidate build ({} queued -> {} selected, {} skipped): {} us",
                pool.stats().tx_count,
                cand.txs.len(),
                cand.skipped_oversize,
                us_cand
            );

            // 3. Real ZK-PoW v5 STARK verification benchmark on height 198702.
            let zk_blk = blocks
                .iter()
                .find(|b| b.height == 198_702)
                .context("height 198702 missing")?;
            let hdr_b = b64.decode(&zk_blk.jam_b64)?;
            let pow_b = b64.decode(zk_blk.pow_jam_b64.as_deref().context("missing pow")?)?;
            let mut za = NounArena::new();
            let zr = cue_with_budget(&mut za, &hdr_b, CueBudget::DEFAULT_WIRE, true)?;
            let zpage = Page::decode_noun(&za, zr)?;
            // Warmup constraint preprocessing once, then time pure verify.
            let _ = verify_page_zk_pow(&zpage, &pow_b)?;
            let t2 = Instant::now();
            let _ = verify_page_zk_pow(&zpage, &pow_b)?;
            let ms_zk = t2.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[BENCH 3] Real ZK-PoW v5 STARK proof verify (mainnet height 198702): {:.2} ms",
                ms_zk
            );

            // 4. Real AI-PoW H=524,288 Plonky3 recursive STARK benchmark (Reference vs Tier 1 CPU vs Tier 2 GPU).
            if let Some(ai_blk) = blocks.iter().find(|b| b.height == 198_736) {
                let hdr_b = b64.decode(&ai_blk.jam_b64)?;
                let pow_b = b64.decode(ai_blk.pow_jam_b64.as_deref().context("missing pow")?)?;
                let mut aa = NounArena::new();
                let ar = cue_with_budget(&mut aa, &hdr_b, CueBudget::DEFAULT_WIRE, true)?;
                let apage = Page::decode_noun(&aa, ar)?;
                let tmp_vk = std::env::temp_dir().join(format!(
                    "nockr_bench_vk_{}",
                    std::process::id()
                ));
                let ref_v = AiPowVerifier::with_options(
                    Some(tmp_vk.clone()),
                    1,
                    AiPowAccelMode::Reference,
                )?;
                // Warm VK once.
                let _ = ref_v.verify_page_ai_pow(&apage, &pow_b)?;
                let t_ref = Instant::now();
                let _ = ref_v.verify_page_ai_pow(&apage, &pow_b)?;
                let ms_ref = t_ref.elapsed().as_secs_f64() * 1000.0;

                let cpu_v = AiPowVerifier::with_options(
                    Some(tmp_vk.clone()),
                    1,
                    AiPowAccelMode::CpuFast,
                )?;
                let _ = cpu_v.verify_page_ai_pow(&apage, &pow_b)?;
                let t_cpu = Instant::now();
                let _ = cpu_v.verify_page_ai_pow(&apage, &pow_b)?;
                let ms_cpu = t_cpu.elapsed().as_secs_f64() * 1000.0;

                println!(
                    "[BENCH 4A] Real AI-PoW H=524,288 Plonky3 verify (height 198736): Reference={:.1} ms | Tier1-CPU={:.1} ms ({:.2}x)",
                    ms_ref,
                    ms_cpu,
                    ms_ref / ms_cpu
                );

                let auto_v = AiPowVerifier::with_options(
                    Some(tmp_vk.clone()),
                    1,
                    AiPowAccelMode::Auto,
                )?;
                if auto_v.active_backend_name().contains("gpu") {
                    let _ = auto_v.verify_page_ai_pow(&apage, &pow_b)?;
                    let t_gpu = Instant::now();
                    let _ = auto_v.verify_page_ai_pow(&apage, &pow_b)?;
                    let ms_gpu = t_gpu.elapsed().as_secs_f64() * 1000.0;
                    println!(
                        "[BENCH 4B] Real AI-PoW H=524,288 Plonky3 verify (height 198736, {}): {:.1} ms ({:.2}x vs ref, {:.2}x vs Tier1-CPU)",
                        auto_v.active_backend_name(),
                        ms_gpu,
                        ms_ref / ms_gpu,
                        ms_cpu / ms_gpu
                    );
                }
                let _ = std::fs::remove_dir_all(&tmp_vk);
            }

            Ok(())
        }

        Commands::RpcBench {
            endpoint,
            first_name,
            height,
            tx_id,
            iterations,
            concurrency,
            page_limit,
            include_v3,
        } => {
            run_rpc_bench(
                endpoint,
                first_name,
                height,
                tx_id,
                iterations.max(1),
                concurrency.max(1),
                page_limit.max(1),
                include_v3,
            )
            .await
        }
    }
}

#[derive(serde::Serialize)]
struct LatencyStats {
    method: String,
    samples: usize,
    errors: usize,
    total_ms: f64,
    qps: f64,
    min_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    detail: String,
}

fn summarize_latencies(
    method: &str,
    mut samples_ms: Vec<f64>,
    errors: usize,
    wall_ms: f64,
    detail: String,
) -> LatencyStats {
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let n = samples_ms.len();
    let pct = |p: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        samples_ms[idx.min(n - 1)]
    };
    let qps = if wall_ms > 0.0 {
        (n as f64) / (wall_ms / 1000.0)
    } else {
        0.0
    };
    LatencyStats {
        method: method.to_string(),
        samples: n,
        errors,
        total_ms: (wall_ms * 100.0).round() / 100.0,
        qps: (qps * 100.0).round() / 100.0,
        min_ms: (pct(0.0) * 1000.0).round() / 1000.0,
        p50_ms: (pct(0.50) * 1000.0).round() / 1000.0,
        p95_ms: (pct(0.95) * 1000.0).round() / 1000.0,
        p99_ms: (pct(0.99) * 1000.0).round() / 1000.0,
        max_ms: (pct(1.0) * 1000.0).round() / 1000.0,
        detail,
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_rpc_bench(
    endpoint: String,
    first_name: Option<String>,
    height: Option<u64>,
    tx_id: Option<String>,
    iterations: usize,
    concurrency: usize,
    page_limit: u32,
    include_v3: bool,
) -> Result<()> {
    use nockr_primitives::constants::FUND_NOTE_FIRSTNAME;
    use nockr_rpc::proto::nockchain::common::v1 as pb_v1;
    use nockr_rpc::proto::nockchain::public::v2 as pb_pub;
    use nockr_rpc::proto::nockr::v3 as pb_v3;

    let fn_b58 = first_name.unwrap_or_else(|| FUND_NOTE_FIRSTNAME.to_base58());
    let channel = tonic::transport::Endpoint::from_shared(endpoint.clone())
        .with_context(|| format!("invalid endpoint URL: {endpoint}"))?
        .tcp_nodelay(true)
        .connect()
        .await
        .with_context(|| format!("failed to connect to {endpoint}"))?;

    let mut wallet_cli = pb_pub::nockchain_service_client::NockchainServiceClient::new(channel.clone())
        .max_decoding_message_size(64 * 1024 * 1024);
    let mut blk_cli = pb_pub::nockchain_block_service_client::NockchainBlockServiceClient::new(
        channel.clone(),
    )
    .max_decoding_message_size(64 * 1024 * 1024);

    let mut results: Vec<LatencyStats> = Vec::new();

    // 1. Sequential WalletGetBalance (2 warmup + `iterations` timed).
    {
        let mut last_detail = String::new();
        for _ in 0..2 {
            let _ = wallet_cli
                .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
                    selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                        pb_v1::Base58Hash {
                            hash: fn_b58.clone(),
                        },
                    )),
                    page: Some(pb_v1::PageRequest {
                        client_page_items_limit: page_limit,
                        page_token: String::new(),
                        max_bytes: 0,
                    }),
                })
                .await;
        }
        let mut lats = Vec::with_capacity(iterations);
        let mut errs = 0usize;
        let wall0 = Instant::now();
        for _ in 0..iterations {
            let t0 = Instant::now();
            match wallet_cli
                .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
                    selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                        pb_v1::Base58Hash {
                            hash: fn_b58.clone(),
                        },
                    )),
                    page: Some(pb_v1::PageRequest {
                        client_page_items_limit: page_limit,
                        page_token: String::new(),
                        max_bytes: 0,
                    }),
                })
                .await
            {
                Ok(resp) => {
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    let inner = resp.into_inner();
                    if let Some(pb_pub::wallet_get_balance_response::Result::Balance(b)) =
                        inner.result
                    {
                        let h = b.height.map(|x| x.value).unwrap_or(0);
                        last_detail = format!(
                            "height={h} notes={} has_next={}",
                            b.notes.len(),
                            b.page.as_ref().is_some_and(|p| !p.next_page_token.is_empty())
                        );
                    } else {
                        last_detail = "non-balance response".into();
                    }
                }
                Err(e) => {
                    errs += 1;
                    last_detail = format!("err: {}", e.code());
                }
            }
        }
        results.push(summarize_latencies(
            "WalletGetBalance(seq)",
            lats,
            errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            last_detail,
        ));
    }

    // 2. Concurrent WalletGetBalance (`concurrency` parallel workers x `iterations` total).
    {
        let per_worker = iterations.div_ceil(concurrency).max(1);
        let wall0 = Instant::now();
        let mut handles = Vec::with_capacity(concurrency);
        for _ in 0..concurrency {
            let mut cli =
                pb_pub::nockchain_service_client::NockchainServiceClient::new(channel.clone())
                    .max_decoding_message_size(64 * 1024 * 1024);
            let fn_c = fn_b58.clone();
            handles.push(tokio::spawn(async move {
                let mut lats = Vec::with_capacity(per_worker);
                let mut errs = 0usize;
                for _ in 0..per_worker {
                    let t0 = Instant::now();
                    match cli
                        .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
                            selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                                pb_v1::Base58Hash { hash: fn_c.clone() },
                            )),
                            page: Some(pb_v1::PageRequest {
                                client_page_items_limit: page_limit,
                                page_token: String::new(),
                                max_bytes: 0,
                            }),
                        })
                        .await
                    {
                        Ok(_) => lats.push(t0.elapsed().as_secs_f64() * 1000.0),
                        Err(_) => errs += 1,
                    }
                }
                (lats, errs)
            }));
        }
        let mut all_lats = Vec::with_capacity(concurrency * per_worker);
        let mut all_errs = 0usize;
        for h in handles {
            if let Ok((ls, es)) = h.await {
                all_lats.extend(ls);
                all_errs += es;
            }
        }
        results.push(summarize_latencies(
            &format!("WalletGetBalance(x{concurrency})"),
            all_lats,
            all_errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            format!("workers={concurrency} page_limit={page_limit}"),
        ));
    }

    // 3. GetBlocks (if supported by endpoint).
    {
        let page_tok = height.map(|h| format!("{h:x}")).unwrap_or_default();
        let mut lats = Vec::with_capacity(iterations);
        let mut errs = 0usize;
        let mut last_detail = String::new();
        let wall0 = Instant::now();
        for i in 0..iterations {
            let t0 = Instant::now();
            match blk_cli
                .get_blocks(pb_pub::GetBlocksRequest {
                    page: Some(pb_v1::PageRequest {
                        client_page_items_limit: page_limit.min(20),
                        page_token: page_tok.clone(),
                        max_bytes: 0,
                    }),
                })
                .await
            {
                Ok(resp) => {
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    if let Some(pb_pub::get_blocks_response::Result::Blocks(d)) =
                        resp.into_inner().result
                    {
                        last_detail = format!(
                            "current_height={} returned={}",
                            d.current_height,
                            d.blocks.len()
                        );
                    }
                }
                Err(e) => {
                    errs += 1;
                    last_detail = format!("err: {}", e.code());
                    if i == 0 && e.code() == tonic::Code::Unimplemented {
                        break;
                    }
                }
            }
        }
        results.push(summarize_latencies(
            "GetBlocks(seq)",
            lats,
            errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            last_detail,
        ));
    }

    // 4. GetBlockDetails (if `height` provided).
    if let Some(h) = height {
        let mut lats = Vec::with_capacity(iterations);
        let mut errs = 0usize;
        let mut last_detail = String::new();
        let wall0 = Instant::now();
        for i in 0..iterations {
            let t0 = Instant::now();
            match blk_cli
                .get_block_details(pb_pub::GetBlockDetailsRequest {
                    selector: Some(pb_pub::get_block_details_request::Selector::Height(h)),
                })
                .await
            {
                Ok(resp) => {
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    if let Some(pb_pub::get_block_details_response::Result::Details(d)) =
                        resp.into_inner().result
                    {
                        last_detail = format!("height={} txs={} has_pow={}", d.height, d.tx_count, d.has_pow);
                    }
                }
                Err(e) => {
                    errs += 1;
                    last_detail = format!("err: {}", e.code());
                    if i == 0 && e.code() == tonic::Code::Unimplemented {
                        break;
                    }
                }
            }
        }
        results.push(summarize_latencies(
            "GetBlockDetails(seq)",
            lats,
            errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            last_detail,
        ));
    }

    // 5. TransactionAccepted & GetTransactionDetails (if `tx_id` provided).
    if let Some(tid) = tx_id {
        let mut lats = Vec::with_capacity(iterations);
        let mut errs = 0usize;
        let mut last_detail = String::new();
        let wall0 = Instant::now();
        for _ in 0..iterations {
            let t0 = Instant::now();
            match wallet_cli
                .transaction_accepted(pb_pub::TransactionAcceptedRequest {
                    tx_id: Some(pb_v1::Base58Hash { hash: tid.clone() }),
                })
                .await
            {
                Ok(resp) => {
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    if let Some(pb_pub::transaction_accepted_response::Result::Accepted(acc)) =
                        resp.into_inner().result
                    {
                        last_detail = format!("accepted={acc}");
                    }
                }
                Err(e) => {
                    errs += 1;
                    last_detail = format!("err: {}", e.code());
                }
            }
        }
        results.push(summarize_latencies(
            "TransactionAccepted(seq)",
            lats,
            errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            last_detail,
        ));

        let mut lats = Vec::with_capacity(iterations);
        let mut errs = 0usize;
        let mut last_detail = String::new();
        let wall0 = Instant::now();
        for i in 0..iterations {
            let t0 = Instant::now();
            match blk_cli
                .get_transaction_details(pb_pub::GetTransactionDetailsRequest {
                    tx_id: Some(pb_v1::Base58Hash { hash: tid.clone() }),
                })
                .await
            {
                Ok(resp) => {
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    if let Some(pb_pub::get_transaction_details_response::Result::Details(d)) =
                        resp.into_inner().result
                    {
                        last_detail = format!(
                            "height={} inputs={} outputs={}",
                            d.height,
                            d.inputs.len(),
                            d.outputs.len()
                        );
                    }
                }
                Err(e) => {
                    errs += 1;
                    last_detail = format!("err: {}", e.code());
                    if i == 0 && e.code() == tonic::Code::Unimplemented {
                        break;
                    }
                }
            }
        }
        results.push(summarize_latencies(
            "GetTransactionDetails(seq)",
            lats,
            errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            last_detail,
        ));
    }

    // 6. Optional nockr.v3 BatchGetBalances (50 addresses in 1 atomic MVCC snapshot!).
    if include_v3 {
        let mut v3_cli =
            pb_v3::nockr_stream_service_client::NockrStreamServiceClient::new(channel.clone())
                .max_decoding_message_size(64 * 1024 * 1024);
        let batch_50: Vec<String> = std::iter::repeat_n(fn_b58.clone(), 50).collect();
        let mut lats = Vec::with_capacity(iterations);
        let mut errs = 0usize;
        let mut last_detail = String::new();
        let wall0 = Instant::now();
        for _ in 0..iterations {
            let t0 = Instant::now();
            match v3_cli
                .batch_get_balances(pb_v3::BatchGetBalancesRequest {
                    first_names_b58: batch_50.clone(),
                    max_notes_per_address: page_limit,
                })
                .await
            {
                Ok(resp) => {
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                    let b = resp.into_inner();
                    let notes_each = b.balances.first().map(|x| x.utxo_count).unwrap_or(0);
                    last_detail = format!(
                        "snapshot_height={} addrs={} utxos_per_addr={notes_each}",
                        b.snapshot_height,
                        b.balances.len()
                    );
                }
                Err(e) => {
                    errs += 1;
                    last_detail = format!("err: {}", e.code());
                }
            }
        }
        results.push(summarize_latencies(
            "v3::BatchGetBalances(50-addr)",
            lats,
            errs,
            wall0.elapsed().as_secs_f64() * 1000.0,
            last_detail,
        ));
    }

    let report = serde_json::json!({
        "endpoint": endpoint,
        "first_name": fn_b58,
        "results": results,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Wait for `SIGINT` (Ctrl-C) or Unix `SIGTERM` for graceful daemon/systemd shutdown.
async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_args_debug_redacts_private_tokens() {
        let cli = Cli::try_parse_from([
            "nockchain-rs",
            "node",
            "--private-auth-token",
            "super-secret-admin-xyz",
            "--private-miner-token",
            "super-secret-miner-abc",
            "--private-bridge-reader-token",
            "super-secret-bridge-789",
        ])
        .expect("parse node args");
        let rendered = format!("{cli:?}");
        assert!(
            !rendered.contains("super-secret-admin-xyz"),
            "Debug must redact private_auth_token: {rendered}"
        );
        assert!(
            !rendered.contains("super-secret-miner-abc"),
            "Debug must redact private_miner_token: {rendered}"
        );
        assert!(
            !rendered.contains("super-secret-bridge-789"),
            "Debug must redact private_bridge_reader_token: {rendered}"
        );
        assert!(rendered.contains("<redacted>"));
    }

    #[test]
    fn read_secret_token_file_trims_and_rejects_empty() {
        let path = std::env::temp_dir().join(format!(
            "nockr_token_file_test_{}.txt",
            std::process::id()
        ));
        std::fs::write(&path, "  secret-from-file-123 \n\r\n").expect("write token file");
        let tok = read_secret_token_file(&path, "--private-auth-token-file")
            .expect("read non-empty token file");
        assert_eq!(tok, "secret-from-file-123");

        std::fs::write(&path, "   \n\t\n").expect("write empty token file");
        assert!(read_secret_token_file(&path, "--private-auth-token-file").is_err());
        let _ = std::fs::remove_file(&path);
    }
}
