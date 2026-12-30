# Changelog

All notable changes to `nockchain-rs` are documented in this file.

## [0.1.0] - 2026-12-30

Initial public release of `nockchain-rs`, a modular, `#![forbid(unsafe_code)]` Rust execution and consensus client for Nockchain.

### Architecture & Core Features

- **7-crate Rust workspace:** `nockr-primitives`, `nockr-storage`, `nockr-consensus`, `nockr-mempool`, `nockr-p2p`, `nockr-rpc`, and `nockchain-rs`.
- **Full mainnet consensus verification from genesis:** Covers every mainnet era (`v0`, `v1`, Bythos, ASERT and `014-aletheia`, Zoe, `v3`, Logos AI-PoW, ZK v5, Hardened AI-PoW, and ConsensusBatch) with Cheetah Schnorr witness verification, ZK-PoW FRI/DEEP-ALI STARK verification (`v0..v5`), and Plonky3 recursive AI-PoW STARK verification (`%legacy`, `%hardened`, `%consrule`).
- **Accelerated AI-PoW L0 verification:** Tier 1 streaming CPU/SIMD (`fast_l0_commit`) and optional Tier 2 portable `wgpu` Metal/Vulkan/DX12 GPU (`gpu_l0_commit`) with bit-for-bit parity against `ai-pow-zk`.
- **Two-tier storage engine:** `libmdbx 0.9` MVCC B+Trees paired with append-only Zstd `StaticFiles`, CRC32 checks, atomic deep-reorg rollback with WAL recovery, `pruned` and `archive` retention modes, and `ExEx` event streams.
- **Networking, mempool, RPC, and mining:** `libp2p 0.55` QUIC v1 P2P swarm with EquiX-verified `/nockchain-2-req-res` and `/nock/sync/3` Zstd transport, fee-rate/RBF mempool, `nockchain.public.v2.*` gRPC, authenticated `nockchain.private.v1.NockAppService` mining/admin gRPC, `nockr.v3.NockrStreamService` batch/stream gRPC, HTTP JSON + Prometheus `/metrics`, and optional interactive `--tui`.

### Hardening & Parity Milestones Included in `v0.1.0`

- **Native AI-PoW artifact codec (`nockr-consensus::ai_pow_artifact`):** Replaced external `ai-pow-miner` and `ai-pow-jets` dependencies with a native, iterative `NounArena` Dense (`AIP1`) and MoE (`AIM1`) codec, consensus admission validator, and canonical 28-bucket verifier-setup enumerator (including canonical Nock `++cue` two-step backreference bit-offset preflighting), removing 76 transitive crates from `Cargo.lock` (including the duplicate `libp2p 0.57` stack).
- **Upstream verifier parity (`nockchain/nockchain@ed87a7b6`):** Updated pinned verifier crates to include iterative `Proof::from_noun`, bounded trace heights (`<= 2^26`), strict `< PRIME` checks, and structured legacy FRI opening error handling.
- **Consensus & mempool hardening:** Aligned wire/consensus physical-node cue budgets (`4_000_000`), enforced `< PRIME` basedness on hardened ZK v5 trailing proof objects, rejected `!ai.resource_ok` immediately in header decode, sealed `Belt` inner constructors, and added mempool policy filtering for superfluous/mismatched `witness.hax` and non-canonical v1 malleability variants.
- **P2P & private gRPC hardening:** Split small/large CBOR read budgets with trickle-progress gates and non-punitive backpressure handling; added least-privilege `BridgeReader` role, mandatory 32-byte distinct tokens, fail-closed empty/control token rejection, and fail-closed non-loopback plaintext rejection on private gRPC.
