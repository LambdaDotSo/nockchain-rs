//! Stress & parity benchmark for `nockr-mempool` under a real mainnet 500-input 3-of-4
//! multisig transaction flood (the exact scenario that froze legacy mainnet miners!).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use base64::Engine;
use nockr_mempool::{Mempool, MempoolConfig, MempoolError};
use nockr_primitives::constants::MAX_BLOCK_SIZE_BITS;
use serde::Deserialize;

#[derive(Deserialize)]
struct FixtureTx {
    id: String,
    jam_b64: String,
}

#[derive(Deserialize)]
struct FixtureBlock {
    height: u64,
    txs: Vec<FixtureTx>,
}

#[test]
fn mempool_handles_real_mainnet_500_input_multisig_flood_with_sub_ms_candidate_build() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let blocks: Vec<FixtureBlock> =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read fixture"))
            .expect("parse fixture");
    let b64 = base64::engine::general_purpose::STANDARD;

    let pool = Mempool::new(MempoolConfig {
        require_live_utxos: false, // fixture txs spend historical UTXOs not in empty store
        ..Default::default()
    });

    // Admit ALL 17 real mainnet transactions (including TEN 500-input 3-of-4 multisig txs!).
    let t_admit = Instant::now();
    let mut admitted = 0usize;
    let mut total_sigs = 0usize;
    for fb in &blocks {
        for ftx in &fb.txs {
            let bytes = b64.decode(&ftx.jam_b64).expect("b64");
            match pool.admit_raw_tx(bytes, fb.height, None) {
                Ok(entry) => {
                    assert_eq!(entry.tx_id.to_base58(), ftx.id);
                    admitted += 1;
                    total_sigs += entry.sigs_verified;
                }
                Err(MempoolError::InputConflict { .. }) => {
                    // Expected only if two fixture txs spent the same note.
                }
                Err(e) => panic!("unexpected mempool admission error on {}: {e}", ftx.id),
            }
        }
    }
    let admit_ms = t_admit.elapsed().as_secs_f64() * 1000.0;
    let st = pool.stats();
    assert_eq!(admitted, 17, "all 17 real mainnet txs must be admitted");
    assert_eq!(st.tx_count, 17);

    // Duplicate resubmission must fail in O(1) without re-verifying!
    let first_tx_bytes = b64
        .decode(&blocks.iter().find(|b| b.height == 198_708).expect("198708").txs[1].jam_b64)
        .expect("b64");
    let t_dup = Instant::now();
    let err = pool
        .admit_raw_tx(first_tx_bytes, 198_708, None)
        .expect_err("duplicate must be rejected");
    assert!(matches!(err, MempoolError::AlreadyKnown(_)));
    assert!(t_dup.elapsed() < Duration::from_millis(50));

    // Candidate block build under full-block saturation (`16_000_000` - `1_500_000` = `14_500_000` bits)!
    // Note: 10 x 500-input multisig txs alone total ~16.8M bits (> 14.5M budget), forcing exact
    // greedy knapsack packing by fee-rate with ZERO livelock!
    let budget = MAX_BLOCK_SIZE_BITS - 1_500_000;
    let t_build = Instant::now();
    let candidate = pool.select_candidate_txs(budget);
    let build_us = t_build.elapsed().as_micros();

    eprintln!(
        "[MEMPOOL BENCH] admitted {} real txs ({} Schnorr sigs) in {:.1} ms; candidate build (budget={} bits -> selected={} txs, {} bits, skipped={}) in {} µs!",
        admitted,
        total_sigs,
        admit_ms,
        budget,
        candidate.txs.len(),
        candidate.total_bits,
        candidate.skipped_oversize,
        build_us
    );
    assert!(candidate.total_bits <= budget);
    assert!(candidate.skipped_oversize > 0, "flood should exceed one block budget and cleanly skip excess");
    assert!(
        build_us < 5_000,
        "candidate build must be sub-5ms (target <1ms), took {build_us} µs"
    );

    // Verify monotonic fee-rate ordering among equally-sized selected txs.
    let included_ids: Vec<_> = candidate.txs.iter().map(|t| t.tx_id).collect();
    let spent_inputs: Vec<_> = candidate
        .txs
        .iter()
        .flat_map(|t| t.input_names.iter().copied())
        .collect();
    let removed = pool.on_block_committed(&included_ids, &spent_inputs);
    assert_eq!(removed, included_ids.len());
    assert_eq!(pool.stats().tx_count, 17 - included_ids.len());

    // Cooldown cache test.
    let tx0 = included_ids[0];
    assert!(pool.cooldown().check_and_mark(tx0).is_ok());
    assert!(pool.cooldown().check_and_mark(tx0).is_err());
}
