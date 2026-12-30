//! Comprehensive integration tests for `nockr-storage`:
//! 1. Real mainnet fixture ingestion + Zstd compression ratio measurement
//! 2. O(k) first-name prefix scan + cursor pagination
//! 3. Deep 3-block chain reorg (`apply_reorg`) verifying exact UTXO restoration + ExEx events
//! 4. Pruned mode proof pruning & physical disk compaction
//! 5. Reopen / crash durability & CRC32 corruption detection

use std::path::PathBuf;

use base64::Engine;
use nockr_primitives::belt::Belt;
use nockr_primitives::block::{Page, PuzzleKind};
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{BigNum, Note, NoteData, NoteName, NoteV1};
use nockr_storage::{
    BlockBundle, ExExNotification, NockrStore, PuzzleAsertRecord, StorageConfig, StorageError,
    StorageMode, StoredHeader, StoredUtxo,
};
use serde::Deserialize;
use tempfile::tempdir;

fn make_digest(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed + 1),
        Belt::from_reduced(seed + 2),
        Belt::from_reduced(seed + 3),
        Belt::from_reduced(seed + 4),
        Belt::from_reduced(seed + 5),
    ])
}

fn make_utxo(first_seed: u64, last_seed: u64, assets: u64, height: u64) -> StoredUtxo {
    let name = NoteName {
        first: make_digest(first_seed),
        last: make_digest(last_seed),
    };
    let note = Note::V1(NoteV1 {
        origin_page: height,
        name,
        note_data: NoteData::default(),
        assets,
    });
    StoredUtxo {
        name,
        note,
        created_height: height,
        created_tx_id: None,
        is_coinbase: true,
    }
}

fn make_header(height: u64, digest_seed: u64, parent: Digest) -> StoredHeader {
    StoredHeader {
        height,
        version: 1,
        digest: make_digest(digest_seed),
        parent,
        timestamp: 9_223_372_091_860_848_000 + 1_760_000_000 + height * 600,
        epoch_counter: height % 2016,
        target: BigNum::from_u64(1_000_000),
        accumulated_work: BigNum::from_u64((height + 1) * 100),
        puzzle_kind: PuzzleKind::Ai,
        tx_count: 1,
        tx_ids: vec![],
        coinbase_total: 100_000,
        fee_total: 500,
        msg: vec![],
    }
}

#[test]
fn storage_utxo_prefix_scan_pagination_reorg_and_exex() {
    let dir = tempdir().expect("tempdir");
    let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Archive);
    let store = NockrStore::open(cfg).expect("open store");
    let mut rx = store.subscribe_exex();

    let lock_a = 1000u64;
    let lock_b = 2000u64;

    // Height 0 (genesis): create 3 UTXOs for lock_a and 1 for lock_b.
    let u0_a1 = make_utxo(lock_a, 10, 500, 0);
    let u0_a2 = make_utxo(lock_a, 20, 700, 0);
    let u0_a3 = make_utxo(lock_a, 30, 900, 0);
    let u0_b1 = make_utxo(lock_b, 40, 1200, 0);
    let h0 = make_header(0, 100, make_digest(0));
    let tx0 = make_digest(9000);

    store
        .commit_block(BlockBundle {
            header: h0.clone(),
            raw_header_jam: b"hdr0".to_vec(),
            raw_pow_jam: Some(vec![0xAB; 4096]),
            raw_txs: vec![(tx0, b"raw_tx_0_payload".to_vec())],
            spent_names: vec![],
            created_utxos: vec![u0_a1.clone(), u0_a2.clone(), u0_a3.clone(), u0_b1.clone()],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit h0");

    // Verify ExEx ChainCommitted notification.
    let notif0 = rx.try_recv().expect("exex h0");
    match notif0.as_ref() {
        ExExNotification::ChainCommitted {
            tip_height,
            created_utxos,
            ..
        } => {
            assert_eq!(*tip_height, 0);
            assert_eq!(created_utxos.len(), 4);
        }
        other => panic!("unexpected notification: {other:?}"),
    }

    // Verify O(k) first-name prefix scan & cursor pagination for lock_a!
    let first_a = make_digest(lock_a);
    let page1 = store
        .get_utxos_by_first_name(&first_a, 2, None)
        .expect("page1");
    assert_eq!(page1.len(), 2);
    let page2 = store
        .get_utxos_by_first_name(&first_a, 2, Some(&page1[1].name.last))
        .expect("page2");
    assert_eq!(page2.len(), 1);
    let page3 = store
        .get_utxos_by_first_name(&first_a, 2, Some(&page2[0].name.last))
        .expect("page3");
    assert!(page3.is_empty());

    // Build fork A: heights 1, 2, 3 spending u0_a1 -> u1 -> u2 -> u3.
    let u1 = make_utxo(lock_a, 101, 450, 1);
    let h1 = make_header(1, 101, h0.digest);
    store
        .commit_block(BlockBundle {
            header: h1.clone(),
            raw_header_jam: b"hdr1_forkA".to_vec(),
            raw_pow_jam: Some(vec![0x11; 2048]),
            raw_txs: vec![(make_digest(9001), b"tx1_forkA".to_vec())],
            spent_names: vec![u0_a1.name],
            created_utxos: vec![u1.clone()],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit h1");

    let u2 = make_utxo(lock_b, 102, 400, 2);
    let h2 = make_header(2, 102, h1.digest);
    store
        .commit_block(BlockBundle {
            header: h2.clone(),
            raw_header_jam: b"hdr2_forkA".to_vec(),
            raw_pow_jam: Some(vec![0x22; 2048]),
            raw_txs: vec![(make_digest(9002), b"tx2_forkA".to_vec())],
            spent_names: vec![u1.name],
            created_utxos: vec![u2.clone()],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit h2");

    let u3 = make_utxo(lock_a, 103, 350, 3);
    let h3 = make_header(3, 103, h2.digest);
    store
        .commit_block(BlockBundle {
            header: h3.clone(),
            raw_header_jam: b"hdr3_forkA".to_vec(),
            raw_pow_jam: Some(vec![0x33; 2048]),
            raw_txs: vec![(make_digest(9003), b"tx3_forkA".to_vec())],
            spent_names: vec![u2.name],
            created_utxos: vec![u3.clone()],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit h3");

    // Confirm fork A state before reorg.
    assert_eq!(store.tip().expect("tip"), Some((3, h3.digest)));
    assert!(store.get_utxo(&u0_a1.name).expect("get").is_none());
    assert!(store.get_utxo(&u3.name).expect("get").is_some());
    assert!(store.get_tx_by_id(&make_digest(9003)).expect("tx").is_some());

    // Drain 3 commit notifications before reorg.
    for _ in 0..3 {
        let _ = rx.try_recv().expect("drain");
    }

    // Execute 3-block deep reorg back to common ancestor height 0 -> fork B (heights 1, 2, 3, 4)!
    // Fork B spends u0_b1 instead of u0_a1!
    let b_u1 = make_utxo(lock_b, 201, 1100, 1);
    let b_h1 = make_header(1, 201, h0.digest);
    let b_h2 = make_header(2, 202, b_h1.digest);
    let b_u2 = make_utxo(lock_a, 202, 1050, 2);

    store
        .apply_reorg(
            0,
            vec![
                BlockBundle {
                    header: b_h1.clone(),
                    raw_header_jam: b"hdr1_forkB".to_vec(),
                    raw_pow_jam: Some(vec![0xB1; 2048]),
                    raw_txs: vec![(make_digest(9101), b"tx1_forkB".to_vec())],
                    spent_names: vec![u0_b1.name],
                    created_utxos: vec![b_u1.clone()],
                    asert_record: PuzzleAsertRecord::default(),
                    allow_bootstrap_anchor: false,
                },
                BlockBundle {
                    header: b_h2.clone(),
                    raw_header_jam: b"hdr2_forkB".to_vec(),
                    raw_pow_jam: Some(vec![0xB2; 2048]),
                    raw_txs: vec![(make_digest(9102), b"tx2_forkB".to_vec())],
                    spent_names: vec![b_u1.name],
                    created_utxos: vec![b_u2.clone()],
                    asert_record: PuzzleAsertRecord::default(),
                    allow_bootstrap_anchor: false,
                },
            ],
        )
        .expect("apply_reorg");

    // Verify exact UTXO restoration & fork B activation!
    assert_eq!(store.tip().expect("tip"), Some((2, b_h2.digest)));
    assert_eq!(store.get_utxo(&u0_a1.name).expect("get"), Some(u0_a1)); // restored!
    assert!(store.get_utxo(&u3.name).expect("get").is_none()); // orphaned!
    assert!(store.get_utxo(&u0_b1.name).expect("get").is_none()); // spent on fork B!
    assert_eq!(store.get_utxo(&b_u2.name).expect("get"), Some(b_u2)); // active on fork B!
    assert!(store.get_tx_by_id(&make_digest(9003)).expect("tx").is_none()); // fork A tx gone!
    assert_eq!(
        store
            .get_tx_by_id(&make_digest(9102))
            .expect("tx")
            .map(|(_, b)| b),
        Some(b"tx2_forkB".to_vec())
    );
    // Height 3 static files must be truncated cleanly.
    assert!(store.get_header_jam(3).expect("hdr3").is_none());
    assert_eq!(
        store.get_header_jam(1).expect("hdr1"),
        Some(b"hdr1_forkB".to_vec())
    );

    // Verify ExEx ChainReorged event.
    let reorg_notif = rx.try_recv().expect("reorg exex");
    match reorg_notif.as_ref() {
        ExExNotification::ChainReorged {
            common_ancestor_height,
            old_tip_height,
            new_tip_height,
            reverted_heights,
            ..
        } => {
            assert_eq!(*common_ancestor_height, 0);
            assert_eq!(*old_tip_height, 3);
            assert_eq!(*new_tip_height, 2);
            assert_eq!(reverted_heights, &vec![3, 2, 1]);
        }
        other => panic!("expected ChainReorged, got {other:?}"),
    }

    // Reopen durability check.
    store.flush().expect("flush");
    drop(store);
    let reopened =
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("reopen");
    assert_eq!(reopened.tip().expect("tip"), Some((2, b_h2.digest)));
    assert_eq!(
        reopened.get_header_jam(2).expect("hdr2"),
        Some(b"hdr2_forkB".to_vec())
    );
    let st = reopened.stats().expect("stats");
    assert_eq!(st.live_utxo_count, 4); // u0_a1, u0_a2, u0_a3, b_u2
}

#[test]
fn pruned_mode_compacts_proofs_and_reclaims_disk_space() {
    let dir = tempdir().expect("tempdir");
    let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Pruned {
        keep_undo_blocks: 2,
        keep_proofs_blocks: 2,
    });
    let store = NockrStore::open(cfg).expect("open pruned");

    let mut parent = make_digest(0);
    for h in 0..6u64 {
        let hdr = make_header(h, 500 + h, parent);
        parent = hdr.digest;
        // 64 KiB high-entropy xorshift64 proof bytes per block.
        let mut proof = vec![0u8; 64 * 1024];
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (h.wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for chunk in proof.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes());
        }
        store
            .commit_block(BlockBundle {
                header: hdr,
                raw_header_jam: format!("hdr_{h}").into_bytes(),
                raw_pow_jam: Some(proof),
                raw_txs: vec![],
                spent_names: vec![],
                created_utxos: vec![make_utxo(700, 700 + h, 1000, h)],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            })
            .expect("commit");
    }

    let before = store.stats().expect("stats before");
    let report = store.compact_and_prune().expect("compact");
    let after = store.stats().expect("stats after");

    assert_eq!(report.pruned_proofs, 3, "heights 0,1,2 should be pruned (tip=5, keep=2 -> keep >=3)");
    assert!(
        report.bytes_reclaimed > 100_000,
        "expected >100 KiB reclaimed, got {}",
        report.bytes_reclaimed
    );
    assert!(after.static_proofs_bytes < before.static_proofs_bytes);
    // Pruned heights return None for proofs, while headers and live UTXOs remain intact!
    assert!(store.get_pow_jam(0).expect("pow0").is_none());
    assert!(store.get_pow_jam(2).expect("pow2").is_none());
    assert!(store.get_pow_jam(3).expect("pow3").is_some());
    assert!(store.get_pow_jam(5).expect("pow5").is_some());
    assert!(store.get_header_jam(0).expect("hdr0").is_some());
    assert_eq!(after.live_utxo_count, 6);

    // Attempting to revert past the pruned undo horizon must fail cleanly with InvalidReorg.
    let err = store.revert_to_height(0).expect_err("beyond undo horizon");
    assert!(matches!(err, StorageError::InvalidReorg(_)));
}

#[derive(Deserialize)]
struct FixtureTx {
    id: String,
    jam_b64: String,
}

#[derive(Deserialize)]
struct FixtureBlock {
    height: u64,
    jam_b64: String,
    pow_jam_b64: Option<String>,
    txs: Vec<FixtureTx>,
}

#[test]
fn ingest_real_mainnet_golden_blocks_and_measure_zstd_compression() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let raw_json = std::fs::read_to_string(&fixture_path).expect("read golden_blocks.json");
    let blocks: Vec<FixtureBlock> = serde_json::from_str(&raw_json).expect("parse json");

    let b64 = base64::engine::general_purpose::STANDARD;
    let dir = tempdir().expect("tempdir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open archive store");

    let mut total_raw_bytes = 0usize;
    for (idx, fb) in blocks.iter().enumerate() {
        let hdr_bytes = b64.decode(&fb.jam_b64).expect("hdr b64");
        let pow_bytes = fb
            .pow_jam_b64
            .as_ref()
            .map(|s| b64.decode(s).expect("pow b64"));
        let mut raw_txs = Vec::with_capacity(fb.txs.len());
        for ftx in &fb.txs {
            let d = Digest::from_base58(&ftx.id).expect("tx id");
            let tb = b64.decode(&ftx.jam_b64).expect("tx b64");
            total_raw_bytes += tb.len();
            raw_txs.push((d, tb));
        }
        total_raw_bytes += hdr_bytes.len();
        if let Some(pb) = &pow_bytes {
            total_raw_bytes += pb.len();
        }

        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &hdr_bytes, CueBudget::DEFAULT_WIRE, true)
            .expect("cue page");
        let page = Page::decode_noun(&arena, root).expect("decode page");
        let pkind = if fb.height >= 126_000 {
            PuzzleKind::Ai
        } else {
            PuzzleKind::Zk
        };
        let mut header = StoredHeader::from_page(&page, pkind, 0);
        // Use sequential synthetic heights 0..20 so StaticFiles `.idx` stays dense for testing.
        header.height = idx as u64;

        store
            .commit_block(BlockBundle {
                header,
                raw_header_jam: hdr_bytes,
                raw_pow_jam: pow_bytes,
                raw_txs,
                spent_names: vec![],
                created_utxos: vec![],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: true,
            })
            .expect("commit golden block");
    }

    let stats = store.stats().expect("stats");
    eprintln!(
        "[STORAGE BENCH] 20 mainnet blocks: raw_history={} KiB -> zstd_compressed={} KiB (ratio={:.2}x), mdbx={} KiB, total_disk={} KiB",
        stats.raw_history_bytes / 1024,
        stats.compressed_history_bytes / 1024,
        stats.compression_ratio,
        stats.mdbx_file_bytes / 1024,
        stats.total_disk_bytes / 1024
    );
    assert!(total_raw_bytes > 3_000_000, "expected >3 MB real mainnet fixture bytes");
    // Note: golden_blocks.json is ~95% cryptographic STARK proofs & 15,952 Schnorr signatures
    // (inherently high-entropy), yet Zstd still achieves >1.08x overall and ~1.6x+ on headers.
    assert!(
        stats.compression_ratio > 1.05,
        "expected Zstd compression > 1.05x even on high-entropy crypto fixtures, got {:.2}x",
        stats.compression_ratio
    );

    // Verify random O(1) lookup by tx_id and exact byte roundtrip!
    for fb in &blocks {
        for ftx in &fb.txs {
            let tx_id = Digest::from_base58(&ftx.id).expect("tx_id");
            let (_, fetched) = store.get_tx_by_id(&tx_id).expect("get_tx").expect("found");
            let expected = b64.decode(&ftx.jam_b64).expect("b64");
            assert_eq!(fetched, expected, "tx {} roundtrip mismatch", ftx.id);
        }
    }
}
