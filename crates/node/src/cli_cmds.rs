//! Operator CLI subcommands: `status`, `inspect`, `gpu-bench`, and `completions`.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use nockr_primitives::constants::NICKS_PER_NOCK;
use nockr_primitives::tip5::Digest;
use nockr_storage::{NockrStore, StorageConfig};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Minimal HTTP/1.1 GET helper for loopback/local node status endpoints (zero extra crate deps).
async fn http_get_json(base_url: &str, path: &str) -> Result<Value> {
    let trimmed = base_url
        .trim_start_matches("http://")
        .trim_end_matches('/');
    let host_port = trimmed.split('/').next().unwrap_or(trimmed);
    let mut stream = tokio::time::timeout(Duration::from_secs(5), TcpStream::connect(host_port))
        .await
        .with_context(|| format!("timed out connecting to {host_port}"))?
        .with_context(|| format!("failed to connect to {host_port}"))?;

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await?;

    let mut raw = Vec::with_capacity(4096);
    tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut raw))
        .await
        .context("timed out reading HTTP response")??;

    let text = String::from_utf8(raw).context("non-UTF-8 HTTP response")?;
    let Some((headers, body)) = text.split_once("\r\n\r\n") else {
        bail!("malformed HTTP response from {host_port}{path}");
    };
    let status_line = headers.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        bail!("HTTP error from {host_port}{path}: {status_line}");
    }
    serde_json::from_str(body.trim())
        .with_context(|| format!("failed to parse JSON from {host_port}{path}"))
}

/// Query a live `nockchain-rs` node's HTTP API and print its current telemetry.
pub async fn run_status(http_url: &str, as_json: bool) -> Result<()> {
    let health = http_get_json(http_url, "/healthz").await?;
    let tip = http_get_json(http_url, "/v1/tip").await.ok();

    if as_json {
        let combined = serde_json::json!({
            "endpoint": http_url,
            "health": health,
            "tip": tip,
        });
        println!("{}", serde_json::to_string_pretty(&combined)?);
        return Ok(());
    }

    println!("endpoint     {http_url}");
    if let Some(st) = health.get("status").and_then(Value::as_str) {
        let ver = health
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        println!("status       {st} (v{ver})");
    }
    if let Some(cp) = health.get("connected_peers").and_then(Value::as_u64) {
        println!("peers        {cp} connected");
    }
    if let Some(tip) = tip {
        if let Some(h) = tip.get("height").and_then(Value::as_u64) {
            println!("tip_height   {h}");
        }
        if let Some(d) = tip.get("digest").and_then(Value::as_str) {
            println!("tip_hash     {d}");
        }
        if let Some(p) = tip.get("puzzle").and_then(Value::as_str) {
            println!("tip_puzzle   {p}");
        }
        if let Some(u) = tip.get("live_utxos").and_then(Value::as_u64) {
            println!("live_utxos   {u}");
        }
        if let Some(bytes) = tip.get("total_disk_bytes").and_then(Value::as_u64) {
            let mib = bytes as f64 / (1024.0 * 1024.0);
            let ratio = tip
                .get("compression_ratio")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            println!("disk         {mib:.1} MiB (zstd {ratio:.2}x)");
        }
    } else if let Some(h) = health.get("tip_height").and_then(Value::as_u64) {
        println!("tip_height   {h}");
    } else {
        println!("tip_height   none (genesis)");
    }
    Ok(())
}

/// Inspect a canonical block header by numeric height or base58 digest straight from `NockrStore`.
pub fn run_inspect_block(data_dir: &Path, query: &str, as_json: bool) -> Result<()> {
    let store = NockrStore::open(StorageConfig::new(data_dir))
        .with_context(|| format!("failed to open store at {}", data_dir.display()))?;

    let header = if let Ok(height) = query.parse::<u64>() {
        store.get_header_by_height(height)?
    } else {
        let digest = Digest::from_base58(query)
            .with_context(|| format!("invalid block height or base58 hash: {query}"))?;
        store.get_header_by_hash(&digest)?
    };

    let Some(hdr) = header else {
        bail!("block not found: {query}");
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&hdr)?);
        return Ok(());
    }

    println!("height       {}", hdr.height);
    println!("version      {}", hdr.version);
    println!("digest       {}", hdr.digest.to_base58());
    println!("parent       {}", hdr.parent.to_base58());
    println!("puzzle       {:?}", hdr.puzzle_kind);
    println!("unix_time    {}", hdr.unix_timestamp());
    println!("tx_count     {}", hdr.tx_count);
    println!(
        "coinbase     {} nicks ({:.6} NOCK)",
        hdr.coinbase_total,
        hdr.coinbase_total as f64 / NICKS_PER_NOCK as f64
    );
    println!("fees         {} nicks", hdr.fee_total);
    if !hdr.tx_ids.is_empty() {
        println!("tx_ids:");
        for (idx, tid) in hdr.tx_ids.iter().enumerate() {
            println!("  [{idx}] {}", tid.to_base58());
        }
    }
    Ok(())
}

/// Inspect a committed transaction by base58 txid from `NockrStore` (archive or within undo window).
pub fn run_inspect_tx(data_dir: &Path, txid_b58: &str, as_json: bool) -> Result<()> {
    let store = NockrStore::open(StorageConfig::new(data_dir))
        .with_context(|| format!("failed to open store at {}", data_dir.display()))?;
    let tx_id = Digest::from_base58(txid_b58)
        .with_context(|| format!("invalid base58 txid: {txid_b58}"))?;

    let Some((loc, jam)) = store.get_tx_by_id(&tx_id)? else {
        bail!("transaction not found in local store: {txid_b58}");
    };

    if as_json {
        let out = serde_json::json!({
            "tx_id": tx_id.to_base58(),
            "height": loc.height,
            "tx_index": loc.tx_index,
            "block_hash": loc.block_hash.to_base58(),
            "jam_bytes": jam.len(),
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("tx_id        {}", tx_id.to_base58());
    println!("height       {}", loc.height);
    println!("tx_index     {}", loc.tx_index);
    println!("block_hash   {}", loc.block_hash.to_base58());
    println!("jam_bytes    {}", jam.len());
    Ok(())
}

/// Query all live UTXOs and aggregate balance for a base58 lock-root (`first_name`) from `NockrStore`.
pub fn run_inspect_balance(
    data_dir: &Path,
    first_name_b58: &str,
    limit: usize,
    as_json: bool,
) -> Result<()> {
    let store = NockrStore::open(StorageConfig::new(data_dir))
        .with_context(|| format!("failed to open store at {}", data_dir.display()))?;
    let first_name = Digest::from_base58(first_name_b58)
        .with_context(|| format!("invalid base58 lock root: {first_name_b58}"))?;

    let tip_height = store.tip()?.map(|(h, _)| h);
    let utxos = store.get_utxos_by_first_name(&first_name, limit.clamp(1, 10_000), None)?;
    let total_nicks: u64 = utxos
        .iter()
        .fold(0u64, |acc, u| acc.saturating_add(u.note.assets()));

    if as_json {
        let notes: Vec<_> = utxos
            .iter()
            .map(|u| {
                serde_json::json!({
                    "first": u.name.first.to_base58(),
                    "last": u.name.last.to_base58(),
                    "assets_nicks": u.note.assets(),
                    "origin_page": u.note.origin_page(),
                    "created_height": u.created_height,
                    "is_coinbase": u.is_coinbase,
                })
            })
            .collect();
        let out = serde_json::json!({
            "first_name": first_name.to_base58(),
            "tip_height": tip_height,
            "utxo_count": utxos.len(),
            "total_nicks": total_nicks,
            "total_nock": total_nicks as f64 / NICKS_PER_NOCK as f64,
            "notes": notes,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("lock_root    {}", first_name.to_base58());
    println!(
        "tip_height   {}",
        tip_height
            .map(|h| h.to_string())
            .unwrap_or_else(|| "none".to_string())
    );
    println!("utxo_count   {}", utxos.len());
    println!(
        "balance      {} nicks ({:.6} NOCK)",
        total_nicks,
        total_nicks as f64 / NICKS_PER_NOCK as f64
    );
    for (idx, u) in utxos.iter().take(20).enumerate() {
        println!(
            "  [{idx}] {}  assets={} nicks  height={}",
            u.name.last.to_base58(),
            u.note.assets(),
            u.created_height
        );
    }
    if utxos.len() > 20 {
        println!("  ... ({} more notes omitted; pass --json to print all)", utxos.len() - 20);
    }
    Ok(())
}

/// Run the portable Tier 2 GPU vs Tier 1 CPU AI-PoW Goldilocks Tip5 L0 commitment parity test.
pub fn run_gpu_bench(rows: usize, as_json: bool) -> Result<()> {
    #[cfg(feature = "gpu")]
    {
        let report = nockr_consensus::gpu_l0_commit::gpu_l0_self_test(rows)
            .map_err(|e| anyhow::anyhow!("GPU L0 self-test failed: {e}"))?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!("adapter      {}", report.adapter_name);
            println!("matrix       {} x 22 Goldilocks", report.rows);
            println!("gpu_ms       {:.2} ms", report.gpu_ms);
            println!("cpu_ms       {:.2} ms", report.cpu_ms);
            println!("speedup      {:.2}x", report.speedup);
            println!(
                "parity       {}",
                if report.digest_match {
                    "exact match (5/5 limbs)"
                } else {
                    "MISMATCH"
                }
            );
        }
        anyhow::ensure!(
            report.digest_match,
            "GPU and CPU L0 commitments diverged!"
        );
        Ok(())
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (rows, as_json);
        bail!(
            "this binary was built without GPU support; rebuild with `cargo build --release --bin nockchain-rs --features nockchain-rs/gpu`"
        )
    }
}
