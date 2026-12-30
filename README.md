<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.png">
  <img alt="nockchain-rs" src="assets/banner-dark.png" width="760">
</picture>

<br>

<sub><b>Q U I D Q U I D &nbsp; C O R R U M P I &nbsp; P O T E S T , &nbsp; C O R R U M P E T U R .</b></sub>

<h1>nockchain-rs</h1>

<p>
  <sub>by</sub>&nbsp;&nbsp;<a href="https://github.com/LambdaDotSo"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/lambda-dark.png"><source media="(prefers-color-scheme: light)" srcset="assets/lambda-light.png"><img alt="Lambda Collective" src="assets/lambda-dark.png" height="24" align="absmiddle"></picture></a>
</p>

<p><b>A high-performance, zero-trust Rust execution and consensus client for Nockchain.</b></p>

<p>
  <code>v0.1.0</code> &middot; <a href="LICENSE">Apache-2.0</a> &middot; Rust <code>nightly-2026-04-03</code> &middot; <a href="SECURITY.md">Security Policy</a> &middot; <a href="CHANGELOG.md">Changelog</a>
</p>

</div>

> [!WARNING]
> **Initial Public Release (`v0.1.0`)**
>
> `nockchain-rs v0.1.0` has completed multi-pass internal adversarial review, live mainnet fork-boundary verification, and continuous mainnet sync testing, but has not yet undergone an independent third-party security audit. Review [SECURITY.md](SECURITY.md) before operating with production funds or live mining infrastructure.

---

## Overview

`nockchain-rs` is a standalone, modular Rust implementation of the Nockchain consensus, execution, storage, networking, and RPC stack. It replaces the legacy Persistent Memory Allocator (PMA) snapshot architecture with a two-tier storage engine (`libmdbx` + Zstd `StaticFiles`) and cryptographically verifies every consensus rule, transaction signature, and proof-of-work STARK directly from genesis.

Key engineering properties:

- **Full mainnet verification from genesis:** Validates every mainnet era (`v0`, `v1`, Bythos, ASERT and `014-aletheia`, Zoe, `v3`, Logos AI-PoW, ZK v5, Hardened AI-PoW, and ConsensusBatch), including Cheetah Schnorr witnesses, ZK-PoW FRI/DEEP-ALI STARK proofs (`v0..v5`), and Plonky3 recursive AI-PoW STARK proofs (`%legacy`, `%hardened`, `%consrule`).
- **Two-tier storage engine:** Hot UTXO and index state in zero-copy mmap `libmdbx 0.9` B+Trees paired with append-only Zstd-compressed `StaticFiles` (`headers`, `txs`, `proofs`), fixed-width 24-byte `.idx` offset tables, CRC32 integrity verification, atomic deep-reorg rollback with WAL recovery, and `pruned` or `archive` retention modes.
- **Accelerated AI-PoW L0 verification (zero consensus change):** Tier 1 zero-unsafe streaming CPU/SIMD (`fast_l0_commit`) and optional Tier 2 portable `wgpu` Metal/Vulkan/DX12 GPU (`gpu_l0_commit`) L0 preprocessed commitment builders with exact bit-for-bit parity against `ai-pow-zk`.
- **Memory safety invariants:** `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`, and `-D warnings` enforced across all 7 workspace crates.
- **Drop-in RPC and mining interfaces:** Lock-free MVCC `nockchain.public.v2.*` gRPC, authenticated private `nockchain.private.v1.NockAppService` (`Peek`, `Poke`, `WatchEffects` for `%mine-zk` and `%mine-ai`), `nockr.v3.NockrStreamService` batch/streaming endpoints, and HTTP JSON + Prometheus `/metrics`.

---

## Architecture

```mermaid
flowchart LR
    P2P["nockr-p2p (QUIC v1 / libp2p)"] --> CONS["nockr-consensus (ZK-PoW & AI-PoW STARKs)"]
    P2P --> MP["nockr-mempool (Fee-Rate & RBF)"]
    CONS --> STORE["nockr-storage (libmdbx + Zstd StaticFiles)"]
    MP --> CONS
    STORE --> RPC["nockr-rpc (gRPC v2/v3, Private Mining, HTTP)"]
    MP --> RPC
    P2P --> RPC
    PRIM["nockr-primitives (Goldilocks, Tip5, Cheetah, Jam/Cue)"] -.-> CONS
    PRIM -.-> MP
    PRIM -.-> STORE
    PRIM -.-> P2P
    PRIM -.-> RPC
```

### Workspace Layout

| Crate | Path | Responsibility |
| --- | --- | --- |
| `nockr-primitives` | `crates/primitives` | Goldilocks `Belt`/`Felt` math, Tip5 hashing, Cheetah Jacobian windowed Schnorr verification, iterative DAG-preserving `NounArena`, strict-budgeted iterative `jam`/`cue`, canonical `z-set`/`z-map` treaps, `v0`/`v1` block and transaction codecs |
| `nockr-storage` | `crates/storage` | Tier-1 `libmdbx 0.9` MVCC state tables (`live_utxos`, `v0_pubkey_utxo_index`, `canonical_headers`, `header_by_hash`, `block_hash_to_height`, `reorg_undo_logs`, `asert_state`, `tx_index`, `meta`), Tier-2 Zstd `StaticFiles` with CRC32 verification, `pruned`/`archive` compaction, atomic reorg rollback, and `ExEx` event stream |
| `nockr-consensus` | `crates/consensus` | Mainnet consensus rules across all forks, ZK-PoW STARK verification (`v0..v5`), native `ai_pow_artifact` codec, Plonky3 AI-PoW recursive STARK verification with Tier 1 CPU/SIMD and optional Tier 2 `wgpu` GPU L0 acceleration, and ZK/AI `CandidateBlockBuilder` |
| `nockr-mempool` | `crates/mempool` | Pre-validated, pre-sized fee-rate (`fee / size_bits` via exact 128-bit rational comparison) mempool with O(1) conflict index, UTXO conservation checks, RBF eviction, per-txid resend cooldown, and candidate assembly |
| `nockr-p2p` | `crates/p2p` | `libp2p 0.55` QUIC v1 swarm with persistent Ed25519 identity (`0600`) and atomic peer book, EquiX-verified `/nockchain-2-req-res` sync and seeding, `/nock/sync/3` Zstd transport, tip-following, heavier-fork reorgs, and `PeerScorer` DoS protection |
| `nockr-rpc` | `crates/rpc` | Public `nockchain.public.v2.*` gRPC, authenticated private `nockchain.private.v1.NockAppService` mining/admin gRPC (`Admin`, `Miner`, `BridgeReader`), `nockr.v3.NockrStreamService` batch/stream gRPC, and `axum` HTTP JSON + Prometheus `/metrics` |
| `nockchain-rs` | `crates/node` | CLI binary (`node`, `status`, `inspect`, `gpu-bench`, `db`, `verify-fixtures`, `bench`, `rpc-bench`, `completions`) with optional interactive `--tui` monitor |

---

## Build From Source

### 1. Prerequisites

- **Rust toolchain:** Installed via [rustup](https://rustup.rs/). The pinned toolchain in `rust-toolchain.toml` (`nightly-2026-04-03`) is selected automatically inside the repository directory.
- **System dependencies:** `clang` / `libclang` (for `libmdbx` bindings), `cmake`, and `protoc` (for gRPC codegen).

```bash
# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y build-essential clang libclang-dev cmake protobuf-compiler

# macOS (Homebrew + Xcode Command Line Tools)
xcode-select --install
brew install cmake protobuf
```

- **Standalone build:** `crates/consensus/Cargo.toml` pins the upstream Nockchain verifier crates (`ai-pow`, `ai-pow-zk`, `nockchain-math`, `nockvm`, `noun-serde`, `zkvm-jetpack`) directly by commit hash (`nockchain/nockchain@ed87a7b6`). No sibling checkout is required. Cargo on nightly may print a harmless `{{project_name}}` warning for an unused template manifest inside the upstream git checkout; the build completes cleanly.

### 2. Clone, Build & Verify

```bash
git clone https://github.com/LambdaDotSo/nockchain-rs.git
cd nockchain-rs

# Build release binary (Tier 1 fast CPU/SIMD enabled by default)
cargo build --release --bin nockchain-rs

# Optional: build with Tier 2 portable GPU acceleration (Metal / Vulkan / DX12 via wgpu)
cargo build --release --bin nockchain-rs --features nockchain-rs/gpu

# Verify workspace lints (zero warnings, zero unsafe, zero unwrap)
cargo clippy --no-deps --workspace -- -D warnings
cargo clippy --no-deps --workspace --features nockchain-rs/gpu -- -D warnings

# Run the full workspace release test suite (CPU/SIMD; works on headless Linux servers)
cargo test --release --workspace

# Optional: run full workspace release test suite including GPU parity tests
cargo test --release --workspace --features nockchain-rs/gpu
```

The compiled binary is written to `./target/release/nockchain-rs`.

---

## Usage

### Run a Full Node

```bash
# Start a pruned mainnet full node (default: durable fsync, Tier 1 CPU or Tier 2 GPU via --ai-accel auto)
./target/release/nockchain-rs node \
  --data-dir ./nockchain-data \
  --mode pruned \
  --db-sync-mode durable \
  --ai-accel auto \
  --ai-verify-concurrency 1 \
  --p2p-listen /ip4/0.0.0.0/udp/33416/quic-v1 \
  --grpc-addr 127.0.0.1:5556 \
  --http-addr 127.0.0.1:8080
```

Additional startup options:

```bash
# Start an archive node retaining full historical proofs and undo segments
./target/release/nockchain-rs node --data-dir ./nockchain-archive --mode archive

# Start with the interactive terminal monitor (ratatui)
./target/release/nockchain-rs node --data-dir ./nockchain-data --tui

# Start with machine-readable JSON logs (automatically disables the boot banner)
./target/release/nockchain-rs node --data-dir ./nockchain-data --log-format json
```

### Key Node Options

| Flag | Default | Description |
| --- | --- | --- |
| `--data-dir <PATH>` | `./nockchain-data` | Directory for MDBX state, Zstd static segments, peer book, and Ed25519 identity (`0600`) |
| `--mode <pruned\|archive>` | `pruned` | `pruned` compacts old raw PoW proofs/undo logs; `archive` retains full history |
| `--db-sync-mode <durable\|safe-no-sync>` | `durable` | `durable` fsyncs every commit; `safe-no-sync` speeds up initial backfill |
| `--ai-accel <auto\|cpu\|gpu\|reference>` | `auto` | AI-PoW L0 backend (`auto` uses GPU when built with `gpu` feature and an adapter exists, else fast CPU) |
| `--ai-verify-concurrency <N>` | `1` | Parallel Plonky3 AI-PoW verifications (`1` for low RAM; `2..=4` for faster catch-up on multi-core hosts) |
| `--p2p-listen <MULTIADDR>` | `/ip4/0.0.0.0/udp/33416/quic-v1` | libp2p QUIC v1 listen address |
| `--grpc-addr <ADDR>` | `127.0.0.1:5556` | Public gRPC (`nockchain.public.v2.*` and `nockr.v3.NockrStreamService`) |
| `--http-addr <ADDR>` | `127.0.0.1:8080` | HTTP JSON endpoints (`/v1/tip`, `/healthz`, `/v1/utxos`) and Prometheus `/metrics` |

Run `./target/release/nockchain-rs node --help` for the complete flag reference.

### Authenticated Private gRPC & Mining

Private gRPC (`nockchain.private.v1.NockAppService`) is disabled by default and binds strictly fail-closed. When enabled, use distinct 32+ byte bearer tokens stored in `0600` files (one per role: operator `Admin`, restricted `Miner`, and read-only `BridgeReader`):

```bash
./target/release/nockchain-rs node \
  --data-dir ./nockchain-data \
  --private-grpc-addr 127.0.0.1:5555 \
  --private-auth-token-file ./tokens/admin.token \
  --private-miner-token-file ./tokens/miner.token \
  --private-bridge-reader-token-file ./tokens/bridge-reader.token \
  --mining-enabled \
  --mining-pkh <BASE58_LOCK_ROOT_PKH>
```

### Operator & Diagnostic Commands

```bash
# Query a running node over HTTP
./target/release/nockchain-rs status --http http://127.0.0.1:8080

# Inspect local MDBX state directly (block by height or hash, tx by txid, balance by lock root)
./target/release/nockchain-rs inspect block 198708 --data-dir ./nockchain-data
./target/release/nockchain-rs inspect tx <BASE58_TX_ID> --data-dir ./nockchain-data
./target/release/nockchain-rs inspect balance <BASE58_LOCK_ROOT> --data-dir ./nockchain-data

# Check storage breakdown or compact pruned segments on disk
./target/release/nockchain-rs db stats --data-dir ./nockchain-data
./target/release/nockchain-rs db compact --data-dir ./nockchain-data

# Cryptographically verify all 20 bundled real mainnet golden fixture blocks end to end
./target/release/nockchain-rs verify-fixtures \
  --path fixtures/mainnet/golden_blocks.json \
  --vk-cache-dir ./vk-cache \
  --ai-accel auto

# Run built-in local benchmarks (Schnorr, mempool, ZK-PoW, AI-PoW)
./target/release/nockchain-rs bench --fixtures fixtures/mainnet/golden_blocks.json

# Verify Tier 2 GPU vs Tier 1 CPU Goldilocks Tip5 L0 parity (requires --features nockchain-rs/gpu)
./target/release/nockchain-rs gpu-bench --rows 65536

# Benchmark any live gRPC v2/v3 endpoint (works against nockchain-rs or legacy nockchain)
./target/release/nockchain-rs rpc-bench \
  --endpoint http://127.0.0.1:5556 \
  --height 198708 \
  --iterations 30 \
  --concurrency 4

# Generate shell completions (bash, zsh, fish)
./target/release/nockchain-rs completions zsh > _nockchain-rs
```

---

## Performance

Measured against legacy `nockchain 0.1.17` on the same 16-core `x86_64` Linux host (`123 GiB` RAM, `--mode pruned --db-sync-mode durable`).

| Metric | Legacy `nockchain` | `nockchain-rs` |
| --- | --- | --- |
| Synced disk footprint | `395 GiB` | `712 MiB` |
| Peak physical RAM (`VmHWM`) | `53.4 GiB` | `4.3 GiB` |
| Serve-only steady RAM (RSS) | `1.5..2.7 GiB` | `~28 MiB` |
| Virtual memory (`VmPeak`) | `2.04 TiB` (requires `vm.overcommit_memory=1`) | `264 GiB` (no kernel tuning) |
| Full sync from genesis | Multi-day | `5h 24m` (CPU) |
| AI-PoW `H=524,288` verify | `~4.4 s` | `~635 ms` (CPU) / `220..515 ms` (GPU) |
| `GetBlockDetails` gRPC (`p50` / QPS) | `23.8 ms` / `41 QPS` | `0.16..0.23 ms` / `6,258 QPS` |
| `GetTransactionDetails` (500-input multisig) | `4.04 ms` / `211 QPS` | `0.09 ms` / `10,307 QPS` |
| `WalletGetBalance` (MVCC reads) | `0.19 ms` / `9.7k QPS` | `0.105 ms` / `35.5k..63.7k QPS` |

Local verification and gRPC benchmarks can be reproduced with `nockchain-rs bench`, `nockchain-rs verify-fixtures`, and `nockchain-rs rpc-bench`.

---

## Security, Contributing & Roadmap

- **Security disclosures:** See [SECURITY.md](SECURITY.md) for private vulnerability reporting and in-scope crates.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and mandatory pre-PR checks.
- **Release history:** See [CHANGELOG.md](CHANGELOG.md).

Planned milestones ahead of `v1.0.0`:

- Independent third-party cryptographic and systems security audit across consensus, storage, P2P, and RPC crates.
- Continuous `cargo-fuzz` coverage across wire `jam`/`cue`, `z-map`/`z-set`, P2P frames, and RPC protobuf conversion.
- Multi-miner pool soak testing (`zk-pow-miner`, `ai-pow-miner`, `pearld`) and clean extraction of remaining verifier dependencies.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

Copyright 2026 Lambda Collective.
