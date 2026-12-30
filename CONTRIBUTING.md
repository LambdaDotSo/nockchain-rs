# Contributing to `nockchain-rs`

Thank you for your interest in contributing to `nockchain-rs`.

## Development Environment

- **Toolchain:** Pinned in `rust-toolchain.toml` (`nightly-2026-04-03`). `rustup` selects it automatically inside the repository directory.
- **System dependencies:** `clang` (plus `libclang-dev` on Debian/Ubuntu for `libmdbx` bindings), `cmake`, and `protoc` (`protobuf-compiler`).

## Code Quality & Safety Standards

All 7 workspace crates enforce the following invariants:

- `#![forbid(unsafe_code)]`
- `#![deny(clippy::unwrap_used)]`
- `#![deny(warnings)]`
- Zero consensus drift against Nockchain mainnet rules. Any change touching `nockr-primitives`, `nockr-consensus`, or `nockr-storage` must include deterministic regression tests covering edge cases and adversarial inputs.

## Mandatory Pre-PR Verification

Run the following checks locally before opening a pull request:

```bash
# Strict lints (CPU and GPU feature sets)
cargo clippy --no-deps --workspace -- -D warnings
cargo clippy --no-deps --workspace --features nockchain-rs/gpu -- -D warnings

# Full workspace release test suite (includes all 20 mainnet golden fixture blocks)
cargo test --release --workspace

# If your machine has a Metal, Vulkan, or DX12 GPU adapter, also verify GPU parity:
cargo test --release --workspace --features nockchain-rs/gpu
```

## Pull Request Guidelines

- Keep pull requests focused on a single logical change.
- Include reproduction tests for bug fixes and consensus/security hardening changes.
- Do not modify `LICENSE` or introduce unvetted `unsafe` dependencies.
- For security-sensitive findings, follow [SECURITY.md](SECURITY.md) instead of opening a public pull request.
