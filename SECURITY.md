# Security Policy

## Reporting a Vulnerability

Do not open public GitHub issues, pull requests, or discussions for suspected security vulnerabilities, consensus divergences, DoS vectors, or fund-safety bugs.

Report vulnerabilities privately through one of the following channels:

1. **GitHub Private Vulnerability Reporting:** Use the Security Advisories tab on this repository to submit a private report.
2. **Direct Security Contact:** Email `security@lambda.so` with a clear description, affected crate(s) and commit hash, reproduction steps or proof-of-concept, and impact assessment.

We aim to acknowledge reports within 48 hours and provide an initial triage assessment within 5 business days. Please allow a reasonable coordinated disclosure window before publishing details so fixes can be validated and shipped to node operators.

## Scope

In-scope components across this workspace:

- `nockr-primitives`: Goldilocks field arithmetic, Tip5 hashing, Cheetah Schnorr verification, iterative `jam`/`cue` DAG budgets, `z-set`/`z-map` treap canonicalization, `v0`/`v1` block and transaction validation.
- `nockr-consensus`: Mainnet fork rules, ASERT difficulty calculation, ZK-PoW STARK verification, Plonky3 AI-PoW recursive STARK verification (including CPU and GPU L0 commitment parity), and candidate block assembly.
- `nockr-storage`: `libmdbx` MVCC state integrity, Zstd `StaticFiles` CRC32 verification, WAL recovery, and atomic deep-reorg rollback.
- `nockr-mempool`: Fee-rate ordering, RBF conflict handling, malleability filtering, and memory/CPU DoS bounds.
- `nockr-p2p`: `libp2p` QUIC transport, EquiX authentication, CBOR read budgets, trickle-progress limits, and peer scoring.
- `nockr-rpc` and `nockchain-rs`: Public gRPC v2/v3 DoS bounds, private gRPC authentication (`Admin`, `Miner`, `BridgeReader`), token validation, and HTTP/Prometheus limits.

## Audit Status

`v0.1.0` enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`, and `-D warnings` workspace-wide and has undergone multi-pass internal adversarial review and live mainnet testing. An independent third-party cryptographic and systems security audit is planned prior to `v1.0.0`.
