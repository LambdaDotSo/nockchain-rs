//! Crash-recovery, durability, manifest-atomicity, and single-txn reorg tests for `nockr-storage`.

use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use nockr_primitives::belt::Belt;
use nockr_primitives::block::PuzzleKind;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{BigNum, Note, NoteData, NoteName, NoteV1};
use nockr_storage::store::stage_reorg_wal_for_test;
use nockr_storage::{
    BlockBundle, DbSyncMode, ExExNotification, MdbxStore, NockrStore, PuzzleAsertRecord,
    StaticFileStore, StaticSegment, StorageConfig, StorageError, StorageMode, StoredHeader,
    StoredUtxo,
};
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

fn make_bundle(
    header: StoredHeader,
    label: &str,
    tx_seed: u64,
    pow_byte: u8,
    spent_names: Vec<NoteName>,
    created_utxos: Vec<StoredUtxo>,
) -> BlockBundle {
    let tx_id = make_digest(tx_seed);
    BlockBundle {
        header,
        raw_header_jam: format!("hdr_{label}").into_bytes(),
        raw_pow_jam: Some(vec![pow_byte; 4096]),
        raw_txs: vec![(tx_id, format!("tx_{label}").into_bytes())],
        spent_names,
        created_utxos,
        asert_record: PuzzleAsertRecord::default(),
        allow_bootstrap_anchor: false,
    }
}

#[test]
fn commit_crash_orphan_static_tail_reconciles_on_reopen() {
    let dir = tempdir().expect("tempdir");

    // 1. Simulate crash during genesis commit (orphan height 0 in StaticFiles, empty MDBX).
    {
        let sf = StaticFileStore::open(dir.path(), 3).expect("open static files");
        sf.headers.put(0, b"orphan_genesis_hdr").expect("put hdr 0");
        sf.txs.put(0, b"orphan_genesis_txs").expect("put txs 0");
        sf.proofs.put(0, b"orphan_genesis_pow").expect("put pow 0");
        sf.sync_all().expect("sync static files");
    }
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("reopen empty db with orphan genesis static blobs");
    assert_eq!(store.tip().expect("tip"), None);
    assert_eq!(store.get_header_jam(0).expect("hdr0"), None);
    assert_eq!(store.get_pow_jam(0).expect("pow0"), None);

    // 2. Commit canonical heights 0..=2.
    let u0 = make_utxo(10, 100, 1_000, 0);
    let h0 = make_header(0, 100, make_digest(0));
    store
        .commit_block(make_bundle(
            h0.clone(),
            "h0",
            9000,
            0x10,
            vec![],
            vec![u0.clone()],
        ))
        .expect("commit h0");

    let u1 = make_utxo(10, 101, 900, 1);
    let h1 = make_header(1, 101, h0.digest);
    store
        .commit_block(make_bundle(
            h1.clone(),
            "h1",
            9001,
            0x11,
            vec![u0.name],
            vec![u1.clone()],
        ))
        .expect("commit h1");

    let u2 = make_utxo(10, 102, 800, 2);
    let h2 = make_header(2, 102, h1.digest);
    store
        .commit_block(make_bundle(
            h2.clone(),
            "h2",
            9002,
            0x12,
            vec![u1.name],
            vec![u2.clone()],
        ))
        .expect("commit h2");

    // Verify failed commit (MissingUtxo) rolls back static append and leaves tip=2 intact.
    let h3_bad = make_header(3, 199, h2.digest);
    let ghost = make_utxo(99, 999, 1, 0).name;
    let err = store
        .commit_block(make_bundle(h3_bad, "h3_bad", 9099, 0xEE, vec![ghost], vec![]))
        .expect_err("missing UTXO must fail");
    assert!(matches!(err, StorageError::MissingUtxo { .. }));
    assert_eq!(store.tip().expect("tip"), Some((2, h2.digest)));
    assert_eq!(store.get_header_jam(3).expect("hdr3 rolled back"), None);
    assert_eq!(store.get_pow_jam(3).expect("pow3 rolled back"), None);

    // Verify stale height commit fails before touching StaticFiles (must not damage height 1..2!).
    let h1_stale = make_header(1, 188, h0.digest);
    let err = store
        .commit_block(make_bundle(h1_stale, "h1_stale", 9088, 0xDD, vec![], vec![]))
        .expect_err("stale height must fail");
    assert!(matches!(
        err,
        StorageError::HeightMismatch {
            expected: 3,
            actual: 1
        }
    ));
    assert_eq!(store.get_header_jam(1).expect("hdr1 intact"), Some(b"hdr_h1".to_vec()));
    assert_eq!(store.get_header_jam(2).expect("hdr2 intact"), Some(b"hdr_h2".to_vec()));

    drop(store);

    // 3. Simulate crash between `static_files.put(H+1)` and `mdbx.commit_block`:
    //    append orphan heights 3 and 4 directly to StaticFiles without committing MDBX.
    {
        let sf = StaticFileStore::open(dir.path(), 3).expect("open static files");
        sf.headers.put(3, b"orphan_h3_hdr").expect("orphan hdr 3");
        sf.txs.put(3, b"orphan_h3_txs").expect("orphan txs 3");
        sf.proofs.put(3, b"orphan_h3_pow").expect("orphan pow 3");
        sf.headers.put(4, b"orphan_h4_hdr").expect("orphan hdr 4");
        sf.txs.put(4, b"orphan_h4_txs").expect("orphan txs 4");
        sf.proofs.put(4, b"orphan_h4_pow").expect("orphan pow 4");
        sf.sync_all().expect("sync orphans");
    }

    // Reopen NockrStore -> startup reconciliation must truncate orphan heights 3..4 cleanly!
    let reopened =
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("reopen with orphan static tail");
    assert_eq!(reopened.tip().expect("tip"), Some((2, h2.digest)));
    assert_eq!(reopened.get_header_jam(0).expect("hdr0"), Some(b"hdr_h0".to_vec()));
    assert_eq!(reopened.get_header_jam(1).expect("hdr1"), Some(b"hdr_h1".to_vec()));
    assert_eq!(reopened.get_header_jam(2).expect("hdr2"), Some(b"hdr_h2".to_vec()));
    assert_eq!(reopened.get_header_jam(3).expect("orphan hdr3 truncated"), None);
    assert_eq!(reopened.get_pow_jam(3).expect("orphan pow3 truncated"), None);
    assert_eq!(reopened.get_header_jam(4).expect("orphan hdr4 truncated"), None);

    // Subsequent commit at H+1 (height 3) must succeed cleanly!
    let u3 = make_utxo(10, 103, 700, 3);
    let h3 = make_header(3, 103, h2.digest);
    reopened
        .commit_block(make_bundle(
            h3.clone(),
            "h3_real",
            9003,
            0x13,
            vec![u2.name],
            vec![u3.clone()],
        ))
        .expect("commit real h3 after reconciliation");
    assert_eq!(reopened.tip().expect("tip"), Some((3, h3.digest)));
    assert_eq!(
        reopened.get_header_jam(3).expect("hdr3"),
        Some(b"hdr_h3_real".to_vec())
    );
    assert_eq!(
        reopened.get_pow_jam(3).expect("pow3"),
        Some(vec![0x13; 4096])
    );
    drop(reopened);

    // 4. Verify corruption detection: if MDBX tip height 3 is missing from StaticFiles,
    //    `NockrStore::open` must fail clearly with `StorageError::CorruptSegment`!
    {
        let sf = StaticFileStore::open(dir.path(), 3).expect("open static files");
        sf.headers.truncate_from(3).expect("drop tip header");
    }
    let open_err = match NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive)) {
        Ok(_) => panic!("expected CorruptSegment when tip header is missing"),
        Err(err) => err,
    };
    assert!(
        matches!(open_err, StorageError::CorruptSegment { segment: "headers", .. }),
        "unexpected error: {open_err:?}"
    );
}

#[test]
fn compact_manifest_survives_interrupted_temp_files() {
    let dir = tempdir().expect("tempdir");
    let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Pruned {
        keep_undo_blocks: 2,
        keep_proofs_blocks: 2,
    });
    let store = NockrStore::open(cfg.clone()).expect("open pruned store");

    let mut parent = make_digest(0);
    let mut expected_proofs: Vec<Vec<u8>> = Vec::new();
    for h in 0..6u64 {
        let hdr = make_header(h, 500 + h, parent);
        parent = hdr.digest;
        let mut proof = vec![0u8; 32 * 1024];
        let mut state = 0x517C_C1B7_2722_0A95u64 ^ (h.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for chunk in proof.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes());
        }
        expected_proofs.push(proof.clone());
        store
            .commit_block(BlockBundle {
                header: hdr,
                raw_header_jam: format!("hdr_{h}").into_bytes(),
                raw_pow_jam: Some(proof),
                raw_txs: vec![(make_digest(8000 + h), format!("tx_{h}").into_bytes())],
                spent_names: vec![],
                created_utxos: vec![make_utxo(700, 700 + h, 1000, h)],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            })
            .expect("commit block");
    }

    // Compact proofs: tip=5, keep=2 -> prunes 0,1,2 and retains 3,4,5 in generation 1.
    let report = store.compact_and_prune().expect("compact_and_prune");
    assert_eq!(report.pruned_proofs, 3);
    assert!(report.bytes_reclaimed > 50_000);
    drop(store);

    let sf_dir = dir.path().join("static_files");
    assert!(sf_dir.join("proofs.manifest").exists());
    assert!(sf_dir.join("proofs.1.seg").exists());
    assert!(sf_dir.join("proofs.1.idx").exists());
    assert!(!sf_dir.join("proofs.seg").exists());
    assert!(!sf_dir.join("proofs.idx").exists());

    // Inject interrupted compaction / stale generation debris alongside the valid manifest!
    fs::write(sf_dir.join("proofs.manifest.tmp"), b"corrupt_half_manifest").expect("write tmp manifest");
    fs::write(sf_dir.join("proofs.2.seg"), b"interrupted_gen2_seg").expect("write gen2 seg");
    fs::write(sf_dir.join("proofs.2.idx"), b"interrupted_gen2_idx").expect("write gen2 idx");
    fs::write(sf_dir.join("proofs.seg"), b"stale_gen0_seg").expect("write stale gen0 seg");
    fs::write(sf_dir.join("proofs.idx"), b"stale_gen0_idx").expect("write stale gen0 idx");
    fs::write(sf_dir.join("proofs.seg.compact"), b"legacy_tmp_seg").expect("write legacy tmp seg");
    fs::write(sf_dir.join("proofs.idx.compact"), b"legacy_tmp_idx").expect("write legacy tmp idx");
    fs::write(sf_dir.join("headers.1.seg"), b"interrupted_headers_gen1").expect("write orphan headers gen1");
    fs::write(sf_dir.join("headers.1.idx"), b"interrupted_headers_idx1").expect("write orphan headers idx1");
    fs::write(sf_dir.join("headers.manifest.tmp"), b"interrupted_headers_tmp").expect("write orphan headers tmp");

    // Reopen NockrStore -> must load active gen 1 for proofs (gen 0 for headers/txs),
    // clean up all leftover debris, and read all retained proofs & headers bit-for-bit!
    let reopened = NockrStore::open(cfg.clone()).expect("reopen after interrupted compaction debris");

    // Verify all debris was cleaned up and active files preserved.
    assert!(!sf_dir.join("proofs.manifest.tmp").exists());
    assert!(!sf_dir.join("proofs.2.seg").exists());
    assert!(!sf_dir.join("proofs.2.idx").exists());
    assert!(!sf_dir.join("proofs.seg").exists());
    assert!(!sf_dir.join("proofs.idx").exists());
    assert!(!sf_dir.join("proofs.seg.compact").exists());
    assert!(!sf_dir.join("proofs.idx.compact").exists());
    assert!(!sf_dir.join("headers.1.seg").exists());
    assert!(!sf_dir.join("headers.1.idx").exists());
    assert!(!sf_dir.join("headers.manifest.tmp").exists());
    assert!(sf_dir.join("proofs.manifest").exists());
    assert!(sf_dir.join("proofs.1.seg").exists());
    assert!(sf_dir.join("proofs.1.idx").exists());

    for h in 0..6u64 {
        assert_eq!(
            reopened.get_header_jam(h).expect("hdr"),
            Some(format!("hdr_{h}").into_bytes()),
            "header {h} mismatch"
        );
        let txs = reopened.get_block_txs_jam(h).expect("txs").expect("txs present");
        assert_eq!(txs, vec![(make_digest(8000 + h), format!("tx_{h}").into_bytes())]);
        if h < 3 {
            assert_eq!(reopened.get_pow_jam(h).expect("pruned pow"), None);
        } else {
            assert_eq!(
                reopened.get_pow_jam(h).expect("retained pow"),
                Some(expected_proofs[h as usize].clone()),
                "proof {h} mismatch"
            );
        }
    }

    // Commit height 6 and run a second compaction (generation 1 -> generation 2).
    let h6 = make_header(6, 506, parent);
    let proof6 = vec![0x66; 32 * 1024];
    reopened
        .commit_block(BlockBundle {
            header: h6,
            raw_header_jam: b"hdr_6".to_vec(),
            raw_pow_jam: Some(proof6.clone()),
            raw_txs: vec![(make_digest(8006), b"tx_6".to_vec())],
            spent_names: vec![],
            created_utxos: vec![make_utxo(700, 706, 1000, 6)],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit h6");
    let report2 = reopened.compact_and_prune().expect("second compaction");
    assert_eq!(report2.pruned_proofs, 1); // height 3 pruned (tip=6, keep=2 -> keep >= 4)
    drop(reopened);

    assert!(sf_dir.join("proofs.2.seg").exists());
    assert!(sf_dir.join("proofs.2.idx").exists());
    assert!(!sf_dir.join("proofs.1.seg").exists());
    assert!(!sf_dir.join("proofs.1.idx").exists());

    let reopened2 = NockrStore::open(cfg.clone()).expect("reopen gen 2");
    assert_eq!(reopened2.get_pow_jam(3).expect("pow3"), None);
    assert_eq!(reopened2.get_pow_jam(4).expect("pow4"), Some(expected_proofs[4].clone()));
    assert_eq!(reopened2.get_pow_jam(5).expect("pow5"), Some(expected_proofs[5].clone()));
    assert_eq!(reopened2.get_pow_jam(6).expect("pow6"), Some(proof6));
    drop(reopened2);

    // Corrupting the active manifest CRC must be rejected cleanly on reopen.
    let manifest_file = sf_dir.join("proofs.manifest");
    let mut raw_manifest = fs::read(&manifest_file).expect("read manifest");
    raw_manifest[10] ^= 0xFF;
    fs::write(&manifest_file, &raw_manifest).expect("write corrupt manifest");
    let err = match NockrStore::open(cfg) {
        Ok(_) => panic!("expected CorruptSegment on corrupted manifest"),
        Err(err) => err,
    };
    assert!(
        matches!(err, StorageError::CorruptSegment { segment: "proofs", .. }),
        "unexpected error: {err:?}"
    );
}

#[test]
fn apply_reorg_single_txn_atomic_rollback_and_wal_recovery() {
    // Helper to build a fresh 4-block chain (heights 0..=3) where:
    // - h0 creates u0_a, u0_b
    // - h1 spends u0_a -> creates u1_a, u1_b
    // - h2 (fork A) spends u1_a -> creates u2_a
    // - h3 (fork A) spends u2_a -> creates u3_a
    let build_base_chain = |dir: &std::path::Path| {
        let cfg = StorageConfig::new(dir).with_mode(StorageMode::Archive);
        let store = NockrStore::open(cfg).expect("open store");

        let u0_a = make_utxo(100, 1, 1000, 0);
        let u0_b = make_utxo(200, 2, 2000, 0);
        let h0 = make_header(0, 100, make_digest(0));
        store
            .commit_block(make_bundle(
                h0.clone(),
                "a0",
                9000,
                0xA0,
                vec![],
                vec![u0_a.clone(), u0_b.clone()],
            ))
            .expect("commit h0");

        let u1_a = make_utxo(100, 11, 500, 1);
        let u1_b = make_utxo(200, 12, 450, 1);
        let h1 = make_header(1, 101, h0.digest);
        store
            .commit_block(make_bundle(
                h1.clone(),
                "a1",
                9001,
                0xA1,
                vec![u0_a.name],
                vec![u1_a.clone(), u1_b.clone()],
            ))
            .expect("commit h1");

        let u2_a = make_utxo(100, 21, 480, 2);
        let h2 = make_header(2, 102, h1.digest);
        store
            .commit_block(make_bundle(
                h2.clone(),
                "a2",
                9002,
                0xA2,
                vec![u1_a.name],
                vec![u2_a.clone()],
            ))
            .expect("commit h2");

        let u3_a = make_utxo(100, 31, 460, 3);
        let h3 = make_header(3, 103, h2.digest);
        store
            .commit_block(make_bundle(
                h3.clone(),
                "a3",
                9003,
                0xA3,
                vec![u2_a.name],
                vec![u3_a.clone()],
            ))
            .expect("commit h3");

        (store, h0, h1, h2, h3, u0_b, u1_a, u1_b, u2_a, u3_a)
    };

    // ---- Part 1: Failing mid-reorg (invalid bundle at index 1) must roll back 100% atomically ----
    {
        let dir = tempdir().expect("tempdir");
        let (store, _h0, h1, _h2, h3, _u0_b, u1_a, u1_b, _u2_a, u3_a) = build_base_chain(dir.path());
        let mut rx = store.subscribe_exex();

        let b_u2 = make_utxo(300, 202, 400, 2);
        let b_h2 = make_header(2, 202, h1.digest);
        let valid_b2 = make_bundle(
            b_h2.clone(),
            "b2_valid",
            9202,
            0xB2,
            vec![u1_b.name],
            vec![b_u2.clone()],
        );

        // Bundle at index 1 spends a non-existent UTXO -> MUST fail mid-reorg!
        let ghost_utxo = make_utxo(999, 999, 1, 0).name;
        let b_h3_bad = make_header(3, 203, b_h2.digest);
        let invalid_b3 = make_bundle(
            b_h3_bad,
            "b3_invalid",
            9203,
            0xB3,
            vec![ghost_utxo],
            vec![make_utxo(300, 203, 350, 3)],
        );

        let err = store
            .apply_reorg(1, vec![valid_b2, invalid_b3])
            .expect_err("mid-reorg missing UTXO must fail");
        assert!(matches!(err, StorageError::MissingUtxo { .. }));

        // Verify ZERO state changed in MDBX, StaticFiles, or ExEx!
        assert_eq!(store.tip().expect("tip"), Some((3, h3.digest)));
        assert_eq!(store.get_utxo(&u3_a.name).expect("u3_a"), Some(u3_a.clone()));
        assert_eq!(store.get_utxo(&u1_b.name).expect("u1_b"), Some(u1_b.clone()));
        assert!(store.get_utxo(&u1_a.name).expect("u1_a spent").is_none());
        assert!(store.get_utxo(&b_u2.name).expect("b_u2 never committed").is_none());
        assert!(store.get_tx_by_id(&make_digest(9003)).expect("tx a3").is_some());
        assert!(store.get_tx_by_id(&make_digest(9202)).expect("tx b2 absent").is_none());
        assert_eq!(store.get_header_jam(2).expect("hdr2"), Some(b"hdr_a2".to_vec()));
        assert_eq!(store.get_header_jam(3).expect("hdr3"), Some(b"hdr_a3".to_vec()));
        assert!(!dir.path().join("reorg.wal").exists());
        assert!(rx.try_recv().is_err(), "no ExEx event may fire on aborted reorg");

        // Reopen to confirm disk state is also 100% untouched at old tip 3.
        drop(store);
        let reopened =
            NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
                .expect("reopen after failed reorg");
        assert_eq!(reopened.tip().expect("tip"), Some((3, h3.digest)));
        assert_eq!(reopened.get_utxo(&u3_a.name).expect("u3_a"), Some(u3_a));
        assert_eq!(reopened.get_header_jam(3).expect("hdr3"), Some(b"hdr_a3".to_vec()));
    }

    // ---- Part 2: Valid single-txn atomic reorg (0..=3 -> revert to 1 + competing 2..=4) ----
    {
        let dir = tempdir().expect("tempdir");
        let (store, _h0, h1, _h2, h3, _u0_b, u1_a, u1_b, _u2_a, u3_a) = build_base_chain(dir.path());
        let mut rx = store.subscribe_exex();

        let b_u2 = make_utxo(300, 202, 420, 2);
        let b_h2 = make_header(2, 202, h1.digest);
        let b_u3 = make_utxo(300, 203, 410, 3);
        let b_h3 = make_header(3, 203, b_h2.digest);
        let b_u4 = make_utxo(300, 204, 400, 4);
        let b_h4 = make_header(4, 204, b_h3.digest);

        let new_branch = vec![
            make_bundle(b_h2.clone(), "b2", 9202, 0xB2, vec![u1_b.name], vec![b_u2.clone()]),
            make_bundle(b_h3.clone(), "b3", 9203, 0xB3, vec![b_u2.name], vec![b_u3.clone()]),
            make_bundle(b_h4.clone(), "b4", 9204, 0xB4, vec![b_u3.name], vec![b_u4.clone()]),
        ];
        store.apply_reorg(1, new_branch).expect("valid atomic reorg");

        assert_eq!(store.tip().expect("tip"), Some((4, b_h4.digest)));
        assert_eq!(store.get_utxo(&u1_a.name).expect("u1_a restored"), Some(u1_a));
        assert!(store.get_utxo(&u1_b.name).expect("u1_b spent on fork B").is_none());
        assert!(store.get_utxo(&u3_a.name).expect("u3_a undone").is_none());
        assert_eq!(store.get_utxo(&b_u4.name).expect("b_u4 live"), Some(b_u4));
        assert!(store.get_tx_by_id(&make_digest(9002)).expect("tx a2 removed").is_none());
        assert!(store.get_tx_by_id(&make_digest(9003)).expect("tx a3 removed").is_none());
        assert_eq!(
            store.get_tx_by_id(&make_digest(9204)).expect("tx b4").map(|(_, b)| b),
            Some(b"tx_b4".to_vec())
        );
        assert_eq!(store.get_header_jam(0).expect("hdr0"), Some(b"hdr_a0".to_vec()));
        assert_eq!(store.get_header_jam(1).expect("hdr1"), Some(b"hdr_a1".to_vec()));
        assert_eq!(store.get_header_jam(2).expect("hdr2"), Some(b"hdr_b2".to_vec()));
        assert_eq!(store.get_header_jam(3).expect("hdr3"), Some(b"hdr_b3".to_vec()));
        assert_eq!(store.get_header_jam(4).expect("hdr4"), Some(b"hdr_b4".to_vec()));
        assert!(!dir.path().join("reorg.wal").exists());

        let notif = rx.try_recv().expect("ChainReorged ExEx event");
        match notif.as_ref() {
            ExExNotification::ChainReorged {
                common_ancestor_height,
                old_tip_height,
                old_tip_hash,
                new_tip_height,
                new_tip_hash,
                reverted_heights,
                committed_headers,
                ..
            } => {
                assert_eq!(*common_ancestor_height, 1);
                assert_eq!(*old_tip_height, 3);
                assert_eq!(*old_tip_hash, h3.digest);
                assert_eq!(*new_tip_height, 4);
                assert_eq!(*new_tip_hash, b_h4.digest);
                assert_eq!(reverted_heights, &vec![3, 2]);
                assert_eq!(committed_headers.len(), 3);
            }
            other => panic!("expected ChainReorged, got {other:?}"),
        }
    }

    // ---- Part 3: Simulated crash with `reorg.wal` AFTER MDBX committed new tip 4 ----
    {
        let dir = tempdir().expect("tempdir");
        let (store, _h0, h1, _h2, h3, _u0_b, _u1_a, u1_b, _u2_a, _u3_a) = build_base_chain(dir.path());
        drop(store);

        let b_u2 = make_utxo(300, 302, 420, 2);
        let b_h2 = make_header(2, 302, h1.digest);
        let b_u3 = make_utxo(300, 303, 410, 3);
        let b_h3 = make_header(3, 303, b_h2.digest);
        let b_u4 = make_utxo(300, 304, 400, 4);
        let b_h4 = make_header(4, 304, b_h3.digest);

        let new_branch = vec![
            make_bundle(b_h2.clone(), "wal_b2", 9302, 0xC2, vec![u1_b.name], vec![b_u2.clone()]),
            make_bundle(b_h3.clone(), "wal_b3", 9303, 0xC3, vec![b_u2.name], vec![b_u3.clone()]),
            make_bundle(b_h4.clone(), "wal_b4", 9304, 0xC4, vec![b_u3.name], vec![b_u4.clone()]),
        ];

        // Step A: Stage `reorg.wal` (exact production format).
        stage_reorg_wal_for_test(dir.path(), 1, (3, h3.digest), &new_branch).expect("stage reorg.wal");
        assert!(dir.path().join("reorg.wal").exists());

        // Step B: Commit MDBX atomically WITHOUT updating StaticFiles (simulates SIGKILL right
        //         between `mdbx.apply_reorg_atomic` and `static_files` write!).
        let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Archive);
        {
            let mdbx = MdbxStore::open(&cfg).expect("open mdbx");
            let (reverted, committed) = mdbx
                .apply_reorg_atomic(1, &new_branch, &cfg.mode)
                .expect("mdbx apply_reorg_atomic");
            assert_eq!(reverted.len(), 2);
            assert_eq!(committed, vec![b_h2.digest, b_h3.digest, b_h4.digest]);
        }

        // Step C: Reopen NockrStore -> WAL must replay into StaticFiles and delete `reorg.wal`!
        let recovered = NockrStore::open(cfg).expect("recover from committed reorg.wal");
        assert!(!dir.path().join("reorg.wal").exists());
        assert_eq!(recovered.tip().expect("tip"), Some((4, b_h4.digest)));
        assert_eq!(recovered.get_utxo(&b_u4.name).expect("b_u4"), Some(b_u4));

        // Verify EVERY block 0..=4 reads back CRC-valid and matches the new canonical branch!
        let expected_hdrs = [
            b"hdr_a0".as_slice(),
            b"hdr_a1".as_slice(),
            b"hdr_wal_b2".as_slice(),
            b"hdr_wal_b3".as_slice(),
            b"hdr_wal_b4".as_slice(),
        ];
        let expected_pows = [0xA0u8, 0xA1, 0xC2, 0xC3, 0xC4];
        for h in 0..=4u64 {
            assert_eq!(
                recovered.get_header_jam(h).expect("hdr").as_deref(),
                Some(expected_hdrs[h as usize]),
                "header mismatch at height {h}"
            );
            assert_eq!(
                recovered.get_pow_jam(h).expect("pow"),
                Some(vec![expected_pows[h as usize]; 4096]),
                "pow mismatch at height {h}"
            );
            assert!(
                recovered.get_block_txs_jam(h).expect("txs").is_some(),
                "txs missing at height {h}"
            );
        }
        assert_eq!(
            recovered.get_tx_by_id(&make_digest(9304)).expect("tx b4").map(|(_, b)| b),
            Some(b"tx_wal_b4".to_vec())
        );
    }

    // ---- Part 4: Simulated crash with `reorg.wal` BEFORE MDBX committed (must discard WAL) ----
    {
        let dir = tempdir().expect("tempdir");
        let (store, _h0, h1, _h2, h3, _u0_b, _u1_a, u1_b, _u2_a, u3_a) = build_base_chain(dir.path());
        drop(store);

        let b_u2 = make_utxo(300, 402, 420, 2);
        let b_h2 = make_header(2, 402, h1.digest);
        let new_branch = vec![make_bundle(
            b_h2,
            "uncommitted_b2",
            9402,
            0xD2,
            vec![u1_b.name],
            vec![b_u2],
        )];
        stage_reorg_wal_for_test(dir.path(), 1, (3, h3.digest), &new_branch).expect("stage wal");
        fs::write(dir.path().join("reorg.wal.tmp"), b"stale_tmp").expect("write stale tmp");

        let recovered =
            NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
                .expect("recover with uncommitted reorg.wal");
        assert!(!dir.path().join("reorg.wal").exists());
        assert!(!dir.path().join("reorg.wal.tmp").exists());
        assert_eq!(recovered.tip().expect("tip"), Some((3, h3.digest)));
        assert_eq!(recovered.get_utxo(&u3_a.name).expect("u3_a"), Some(u3_a));
        assert_eq!(recovered.get_header_jam(2).expect("hdr2"), Some(b"hdr_a2".to_vec()));
        assert_eq!(recovered.get_header_jam(3).expect("hdr3"), Some(b"hdr_a3".to_vec()));
    }

    // ---- Part 5: Same-height reorg WAL crash recovery (old tip (3, A3) -> new tip (3, B3)) ----
    {
        let dir = tempdir().expect("tempdir");
        let (store, _h0, _h1, h2, h3, _u0_b, _u1_a, u1_b, _u2_a, _u3_a) =
            build_base_chain(dir.path());
        drop(store);

        let b_u3 = make_utxo(400, 503, 440, 3);
        let b_h3 = make_header(3, 503, h2.digest);
        let new_branch = vec![make_bundle(
            b_h3.clone(),
            "same_height_b3",
            9503,
            0xE3,
            vec![u1_b.name],
            vec![b_u3.clone()],
        )];

        stage_reorg_wal_for_test(dir.path(), 2, (3, h3.digest), &new_branch)
            .expect("stage same-height wal");
        let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Archive);
        {
            let mdbx = MdbxStore::open(&cfg).expect("open mdbx");
            mdbx.apply_reorg_atomic(2, &new_branch, &cfg.mode)
                .expect("mdbx same-height reorg");
        }

        let recovered = NockrStore::open(cfg).expect("recover same-height reorg wal");
        assert!(!dir.path().join("reorg.wal").exists());
        assert_eq!(recovered.tip().expect("tip"), Some((3, b_h3.digest)));
        assert_eq!(
            recovered.get_header_jam(3).expect("hdr3"),
            Some(b"hdr_same_height_b3".to_vec())
        );
        assert_eq!(
            recovered.get_pow_jam(3).expect("pow3"),
            Some(vec![0xE3; 4096])
        );
        assert_eq!(recovered.get_utxo(&b_u3.name).expect("b_u3"), Some(b_u3));
    }
}

#[test]
fn durable_default_and_out_of_order_truncate_safe() {
    let dir = tempdir().expect("tempdir");

    // 1. Default sync mode MUST be `DbSyncMode::Durable`, with `.with_sync_mode(SafeNoSync)` opt-in.
    assert_eq!(DbSyncMode::default(), DbSyncMode::Durable);
    let default_cfg = StorageConfig::new(dir.path());
    assert_eq!(default_cfg.sync_mode, DbSyncMode::Durable);
    let fast_cfg = StorageConfig::new(dir.path()).with_sync_mode(DbSyncMode::SafeNoSync);
    assert_eq!(fast_cfg.sync_mode, DbSyncMode::SafeNoSync);

    // 2. Out-of-order writes across the truncation boundary: heights written as 3, 0, 2, 1.
    //    `truncate_from(2)` must NEVER truncate away height 0 or 1 even though their offsets > height 3!
    let ooo_dir = dir.path().join("ooo_seg");
    {
        let seg = StaticSegment::open(&ooo_dir, "headers", 3).expect("open segment");
        assert_eq!(seg.active_generation(), 0);
        seg.put(3, b"payload_height_3_written_first").expect("put 3");
        seg.put(0, b"payload_height_0_written_second").expect("put 0");
        seg.put(2, b"payload_height_2_written_third").expect("put 2");
        seg.put(1, b"payload_height_1_written_fourth").expect("put 1");

        seg.truncate_from(2).expect("out-of-order truncate_from(2)");
        // Because retained records (0, 1) came after dropped record (3), atomic generation swap ran!
        assert_eq!(seg.active_generation(), 1);
        assert_eq!(seg.get(0).expect("get 0"), Some(b"payload_height_0_written_second".to_vec()));
        assert_eq!(seg.get(1).expect("get 1"), Some(b"payload_height_1_written_fourth".to_vec()));
        assert_eq!(seg.get(2).expect("get 2"), None);
        assert_eq!(seg.get(3).expect("get 3"), None);
    }
    // Reopen from disk and verify CRC-valid roundtrip!
    {
        let seg = StaticSegment::open(&ooo_dir, "headers", 3).expect("reopen ooo segment");
        assert_eq!(seg.active_generation(), 1);
        assert_eq!(seg.get(0).expect("get 0"), Some(b"payload_height_0_written_second".to_vec()));
        assert_eq!(seg.get(1).expect("get 1"), Some(b"payload_height_1_written_fourth".to_vec()));
        assert_eq!(seg.get(2).expect("get 2"), None);
        assert_eq!(seg.get(3).expect("get 3"), None);
    }

    // 3. Overwrite lower height AFTER higher height: put(0), put(1), put(2), put(0, v2) -> truncate_from(2).
    let overwrite_dir = dir.path().join("overwrite_seg");
    {
        let seg = StaticSegment::open(&overwrite_dir, "txs", 3).expect("open segment");
        seg.put(0, b"v1_h0").expect("put 0");
        seg.put(1, b"v1_h1").expect("put 1");
        seg.put(2, b"v1_h2").expect("put 2");
        seg.put(0, b"v2_h0_appended_past_h2").expect("overwrite 0");

        seg.truncate_from(2).expect("truncate_from(2) after overwrite");
        assert_eq!(seg.active_generation(), 1);
        assert_eq!(seg.get(0).expect("get 0"), Some(b"v2_h0_appended_past_h2".to_vec()));
        assert_eq!(seg.get(1).expect("get 1"), Some(b"v1_h1".to_vec()));
        assert_eq!(seg.get(2).expect("get 2"), None);
    }
    {
        let seg = StaticSegment::open(&overwrite_dir, "txs", 3).expect("reopen overwrite segment");
        assert_eq!(seg.get(0).expect("get 0"), Some(b"v2_h0_appended_past_h2".to_vec()));
        assert_eq!(seg.get(1).expect("get 1"), Some(b"v1_h1".to_vec()));
        assert_eq!(seg.get(2).expect("get 2"), None);
    }

    // 4. In-order fast-truncate AFTER compaction (shrinking an active manifested generation cleanly).
    let manifested_dir = dir.path().join("manifested_fast_truncate");
    {
        let seg = StaticSegment::open(&manifested_dir, "proofs", 3).expect("open segment");
        for h in 0..6u64 {
            seg.put(h, format!("proof_{h}").as_bytes()).expect("put");
        }
        let (pruned, _) = seg.prune_and_compact(2).expect("compact");
        assert_eq!(pruned, 2);
        assert_eq!(seg.active_generation(), 1);

        // In-order fast truncate keeps gen 1 and atomically updates manifest bounds before set_len!
        seg.truncate_from(4).expect("in-order fast truncate_from(4)");
        assert_eq!(seg.active_generation(), 1);
    }
    {
        let seg = StaticSegment::open(&manifested_dir, "proofs", 3)
            .expect("reopen after manifested fast-truncate");
        assert_eq!(seg.active_generation(), 1);
        assert_eq!(seg.get(0).expect("get 0"), None);
        assert_eq!(seg.get(1).expect("get 1"), None);
        assert_eq!(seg.get(2).expect("get 2"), Some(b"proof_2".to_vec()));
        assert_eq!(seg.get(3).expect("get 3"), Some(b"proof_3".to_vec()));
        assert_eq!(seg.get(4).expect("get 4"), None);
        assert_eq!(seg.get(5).expect("get 5"), None);
    }
}

#[test]
fn store_poisons_and_refuses_writes_if_wal_static_apply_fails_then_recovers_on_reopen() {
    let dir = tempdir().expect("tempdir");
    let cfg = StorageConfig::new(dir.path()).with_mode(StorageMode::Pruned {
        keep_undo_blocks: 4,
        keep_proofs_blocks: 2,
    });
    let store = NockrStore::open(cfg.clone()).expect("open pruned store");

    // Build canonical chain 0..=5 where height 3 creates two UTXOs (`u3_a`, `u3_b`).
    let u0 = make_utxo(10, 100, 1_000, 0);
    let h0 = make_header(0, 100, make_digest(0));
    store
        .commit_block(make_bundle(h0.clone(), "p_a0", 7000, 0x10, vec![], vec![u0.clone()]))
        .expect("commit h0");

    let u1 = make_utxo(10, 101, 950, 1);
    let h1 = make_header(1, 101, h0.digest);
    store
        .commit_block(make_bundle(
            h1.clone(),
            "p_a1",
            7001,
            0x11,
            vec![u0.name],
            vec![u1.clone()],
        ))
        .expect("commit h1");

    let u2 = make_utxo(10, 102, 900, 2);
    let h2 = make_header(2, 102, h1.digest);
    store
        .commit_block(make_bundle(
            h2.clone(),
            "p_a2",
            7002,
            0x12,
            vec![u1.name],
            vec![u2.clone()],
        ))
        .expect("commit h2");

    let u3_a = make_utxo(10, 103, 450, 3);
    let u3_b = make_utxo(20, 103, 400, 3);
    let h3 = make_header(3, 103, h2.digest);
    store
        .commit_block(make_bundle(
            h3.clone(),
            "p_a3",
            7003,
            0x13,
            vec![u2.name],
            vec![u3_a.clone(), u3_b.clone()],
        ))
        .expect("commit h3");

    let u4_a = make_utxo(10, 104, 420, 4);
    let h4_a = make_header(4, 104, h3.digest);
    store
        .commit_block(make_bundle(
            h4_a.clone(),
            "p_a4",
            7004,
            0x14,
            vec![u3_a.name],
            vec![u4_a.clone()],
        ))
        .expect("commit h4_a");

    let u5_a = make_utxo(10, 105, 400, 5);
    let h5_a = make_header(5, 105, h4_a.digest);
    store
        .commit_block(make_bundle(
            h5_a,
            "p_a5",
            7005,
            0x15,
            vec![u4_a.name],
            vec![u5_a.clone()],
        ))
        .expect("commit h5_a");

    // Compact proofs so `proofs.manifest` exists at gen 1 (idx_len = 6 * 24), while retaining
    // undo logs for heights 1..=5 (`undo_cutoff = 5 - 4 = 1`).
    let report = store.compact_and_prune().expect("compact_and_prune");
    assert_eq!(report.pruned_proofs, 3);
    let sf_dir = dir.path().join("static_files");
    assert!(sf_dir.join("proofs.manifest").exists());

    // Prepare competing fork B at heights 4..=6 descending from common ancestor height 3.
    let b_u4 = make_utxo(30, 204, 380, 4);
    let b_h4 = make_header(4, 204, h3.digest);
    let b_u5 = make_utxo(30, 205, 360, 5);
    let b_h5 = make_header(5, 205, b_h4.digest);
    let b_u6 = make_utxo(30, 206, 340, 6);
    let b_h6 = make_header(6, 206, b_h5.digest);

    let fork_b = vec![
        make_bundle(b_h4.clone(), "p_b4", 7204, 0xB4, vec![u3_b.name], vec![b_u4.clone()]),
        make_bundle(b_h5.clone(), "p_b5", 7205, 0xB5, vec![b_u4.name], vec![b_u5.clone()]),
        make_bundle(b_h6.clone(), "p_b6", 7206, 0xB6, vec![b_u5.name], vec![b_u6.clone()]),
    ];

    // Block `proofs.manifest.tmp` with a directory so Step 1 (`reorg.wal`) and Step 2
    // (`mdbx.apply_reorg_atomic`) succeed, while Step 3 (`proofs.truncate_from(4)` updating
    // `proofs.manifest` via `proofs.manifest.tmp`) deterministically fails with EISDIR!
    let blocker = sf_dir.join("proofs.manifest.tmp");
    fs::create_dir(&blocker).expect("create directory blocker at proofs.manifest.tmp");

    let reorg_err = store
        .apply_reorg(3, fork_b.clone())
        .expect_err("Step 3 static apply must fail on EISDIR");
    assert!(
        matches!(reorg_err, StorageError::Io(_)),
        "expected I/O error from blocked manifest.tmp, got {reorg_err:?}"
    );

    // Store MUST be poisoned, `reorg.wal` MUST remain intact, and MDBX tip is at new fork (6, b_h6).
    assert!(store.is_poisoned());
    assert!(
        dir.path().join("reorg.wal").exists(),
        "reorg.wal must remain on disk when Step 3 static apply fails"
    );
    assert_eq!(store.tip().expect("tip"), Some((6, b_h6.digest)));

    // EVERY mutating method MUST refuse writes cleanly with `CorruptSegment` ("store poisoned...").
    let assert_poisoned = |res: Result<(), StorageError>, op: &str| match res {
        Err(StorageError::CorruptSegment { segment: "store", reason }) => {
            assert!(
                reason.contains("poisoned"),
                "{op} returned unexpected reason: {reason}"
            );
        }
        other => panic!("{op} expected poisoned CorruptSegment, got {other:?}"),
    };

    let b_u7 = make_utxo(30, 207, 320, 7);
    let b_h7 = make_header(7, 207, b_h6.digest);
    let b7_bundle = make_bundle(
        b_h7.clone(),
        "p_b7",
        7207,
        0xB7,
        vec![b_u6.name],
        vec![b_u7.clone()],
    );

    assert_poisoned(store.commit_block(b7_bundle.clone()), "commit_block");
    assert_poisoned(
        store.revert_to_height(3).map(|_| ()),
        "revert_to_height",
    );
    assert_poisoned(store.apply_reorg(3, fork_b), "apply_reorg");
    assert_poisoned(
        store.compact_and_prune().map(|_| ()),
        "compact_and_prune",
    );
    assert_poisoned(store.put_known_header(&b_h7), "put_known_header");

    // MDBX tip NEVER advanced past `reorg.wal` and `reorg.wal` is still intact!
    assert_eq!(store.tip().expect("tip unchanged"), Some((6, b_h6.digest)));
    assert!(dir.path().join("reorg.wal").exists());

    // Remove fault condition, close poisoned handle, and reopen -> WAL replays cleanly!
    drop(store);
    fs::remove_dir(&blocker).expect("remove directory blocker");

    let reopened = NockrStore::open(cfg).expect("reopen must replay reorg.wal cleanly");
    assert!(!reopened.is_poisoned());
    assert!(!dir.path().join("reorg.wal").exists());
    assert_eq!(reopened.tip().expect("recovered tip"), Some((6, b_h6.digest)));
    assert_eq!(reopened.get_utxo(&b_u6.name).expect("b_u6"), Some(b_u6));
    assert_eq!(reopened.get_utxo(&u3_a.name).expect("u3_a restored"), Some(u3_a));
    assert_eq!(reopened.get_utxo(&u5_a.name).expect("u5_a undone"), None);

    let expected_hdr_jams = [
        b"hdr_p_a0".as_slice(),
        b"hdr_p_a1".as_slice(),
        b"hdr_p_a2".as_slice(),
        b"hdr_p_a3".as_slice(),
        b"hdr_p_b4".as_slice(),
        b"hdr_p_b5".as_slice(),
        b"hdr_p_b6".as_slice(),
    ];
    let expected_tx_jams = [
        b"tx_p_a0".as_slice(),
        b"tx_p_a1".as_slice(),
        b"tx_p_a2".as_slice(),
        b"tx_p_a3".as_slice(),
        b"tx_p_b4".as_slice(),
        b"tx_p_b5".as_slice(),
        b"tx_p_b6".as_slice(),
    ];
    let expected_pows: [Option<u8>; 7] = [None, None, None, Some(0x13), Some(0xB4), Some(0xB5), Some(0xB6)];
    for h in 0..=6u64 {
        let (hdr, hdr_jam, pow_jam, txs) = reopened
            .read_canonical_block_blobs(h)
            .expect("read_canonical_block_blobs")
            .expect("canonical block present");
        assert_eq!(hdr.height, h);
        assert_eq!(hdr_jam.as_slice(), expected_hdr_jams[h as usize], "hdr_jam mismatch at {h}");
        assert_eq!(
            pow_jam,
            expected_pows[h as usize].map(|b| vec![b; 4096]),
            "pow_jam mismatch at {h}"
        );
        assert_eq!(txs, vec![expected_tx_jams[h as usize].to_vec()], "tx mismatch at {h}");
    }

    // Subsequent normal commits work cleanly after recovery.
    reopened
        .commit_block(b7_bundle)
        .expect("commit h7 after WAL recovery");
    assert_eq!(reopened.tip().expect("tip at 7"), Some((7, b_h7.digest)));
    assert_eq!(reopened.get_utxo(&b_u7.name).expect("b_u7"), Some(b_u7));
}

#[test]
fn concurrent_reads_never_see_torn_mdbx_and_static_files_during_reorg() {
    let dir = tempdir().expect("tempdir");
    let cfg = StorageConfig::new(dir.path())
        .with_mode(StorageMode::Archive)
        .with_sync_mode(DbSyncMode::SafeNoSync);
    let store = Arc::new(NockrStore::open(cfg).expect("open archive store"));

    // Build shared base chain 0..=2 where height 2 creates both `u2_a` and `u2_b`.
    let u0 = make_utxo(10, 1000, 10_000, 0);
    let h0 = make_header(0, 1000, make_digest(0));
    let b0 = make_bundle(h0.clone(), "base_0", 6000, 0x01, vec![], vec![u0.clone()]);
    store.commit_block(b0.clone()).expect("commit h0");

    let u1 = make_utxo(10, 1001, 9_500, 1);
    let h1 = make_header(1, 1001, h0.digest);
    let b1 = make_bundle(h1.clone(), "base_1", 6001, 0x02, vec![u0.name], vec![u1.clone()]);
    store.commit_block(b1.clone()).expect("commit h1");

    let u2_a = make_utxo(10, 1002, 4_500, 2);
    let u2_b = make_utxo(20, 1002, 4_500, 2);
    let h2 = make_header(2, 1002, h1.digest);
    let b2 = make_bundle(
        h2.clone(),
        "base_2",
        6002,
        0x03,
        vec![u1.name],
        vec![u2_a.clone(), u2_b.clone()],
    );
    store.commit_block(b2.clone()).expect("commit h2");

    // Branch A (heights 3..=5).
    let a_u3 = make_utxo(10, 1003, 4_400, 3);
    let a_h3 = make_header(3, 1003, h2.digest);
    let a_u4 = make_utxo(10, 1004, 4_300, 4);
    let a_h4 = make_header(4, 1004, a_h3.digest);
    let a_u5 = make_utxo(10, 1005, 4_200, 5);
    let a_h5 = make_header(5, 1005, a_h4.digest);
    let branch_a = vec![
        make_bundle(a_h3.clone(), "forkA_3", 6103, 0xA3, vec![u2_a.name], vec![a_u3.clone()]),
        make_bundle(a_h4.clone(), "forkA_4", 6104, 0xA4, vec![a_u3.name], vec![a_u4.clone()]),
        make_bundle(a_h5.clone(), "forkA_5", 6105, 0xA5, vec![a_u4.name], vec![a_u5]),
    ];

    // Branch B (heights 3..=6, different tip height).
    let b_u3 = make_utxo(20, 2003, 4_400, 3);
    let b_h3 = make_header(3, 2003, h2.digest);
    let b_u4 = make_utxo(20, 2004, 4_300, 4);
    let b_h4 = make_header(4, 2004, b_h3.digest);
    let b_u5 = make_utxo(20, 2005, 4_200, 5);
    let b_h5 = make_header(5, 2005, b_h4.digest);
    let b_u6 = make_utxo(20, 2006, 4_100, 6);
    let b_h6 = make_header(6, 2006, b_h5.digest);
    let branch_b = vec![
        make_bundle(b_h3.clone(), "forkB_3", 6203, 0xB3, vec![u2_b.name], vec![b_u3.clone()]),
        make_bundle(b_h4.clone(), "forkB_4", 6204, 0xB4, vec![b_u3.name], vec![b_u4.clone()]),
        make_bundle(b_h5.clone(), "forkB_5", 6205, 0xB5, vec![b_u4.name], vec![b_u5.clone()]),
        make_bundle(b_h6.clone(), "forkB_6", 6206, 0xB6, vec![b_u5.name], vec![b_u6]),
    ];

    for bundle in &branch_a {
        store.commit_block(bundle.clone()).expect("commit initial branch A");
    }

    // Lookup tables of exact expected payloads per branch & height.
    let base_expected = Arc::new(vec![
        (h0.digest, b"hdr_base_0".to_vec(), vec![0x01u8; 4096], b"tx_base_0".to_vec()),
        (h1.digest, b"hdr_base_1".to_vec(), vec![0x02u8; 4096], b"tx_base_1".to_vec()),
        (h2.digest, b"hdr_base_2".to_vec(), vec![0x03u8; 4096], b"tx_base_2".to_vec()),
    ]);
    let branch_a_expected = Arc::new(vec![
        (a_h3.digest, b"hdr_forkA_3".to_vec(), vec![0xA3u8; 4096], b"tx_forkA_3".to_vec()),
        (a_h4.digest, b"hdr_forkA_4".to_vec(), vec![0xA4u8; 4096], b"tx_forkA_4".to_vec()),
        (a_h5.digest, b"hdr_forkA_5".to_vec(), vec![0xA5u8; 4096], b"tx_forkA_5".to_vec()),
    ]);
    let branch_b_expected = Arc::new(vec![
        (b_h3.digest, b"hdr_forkB_3".to_vec(), vec![0xB3u8; 4096], b"tx_forkB_3".to_vec()),
        (b_h4.digest, b"hdr_forkB_4".to_vec(), vec![0xB4u8; 4096], b"tx_forkB_4".to_vec()),
        (b_h5.digest, b"hdr_forkB_5".to_vec(), vec![0xB5u8; 4096], b"tx_forkB_5".to_vec()),
        (b_h6.digest, b"hdr_forkB_6".to_vec(), vec![0xB6u8; 4096], b"tx_forkB_6".to_vec()),
    ]);

    // ---- Phase 1: Repeated alternating `apply_reorg` with 6 concurrent readers ----
    let done = Arc::new(AtomicBool::new(false));
    let total_reads = Arc::new(AtomicU64::new(0));
    let mut readers = Vec::new();

    for _ in 0..4 {
        let store = Arc::clone(&store);
        let done = Arc::clone(&done);
        let total_reads = Arc::clone(&total_reads);
        let base_expected = Arc::clone(&base_expected);
        let branch_a_expected = Arc::clone(&branch_a_expected);
        let branch_b_expected = Arc::clone(&branch_b_expected);
        readers.push(thread::spawn(move || {
            let mut local_ops = 0u64;
            while !done.load(Ordering::Relaxed) {
                for h in 0..=6u64 {
                    let res = store
                        .read_canonical_block_blobs(h)
                        .expect("read_canonical_block_blobs must never error on torn state");
                    match h {
                        0..=2 => {
                            let (hdr, hdr_jam, pow_jam, txs) =
                                res.expect("base height must always be present");
                            let (exp_d, exp_h, exp_p, exp_t) = &base_expected[h as usize];
                            assert_eq!(hdr.digest, *exp_d);
                            assert_eq!(hdr_jam, *exp_h);
                            assert_eq!(pow_jam.as_ref(), Some(exp_p));
                            assert_eq!(txs, vec![exp_t.clone()]);
                        }
                        3..=5 => {
                            let (hdr, hdr_jam, pow_jam, txs) =
                                res.expect("height 3..=5 must never disappear mid-reorg");
                            let idx = (h - 3) as usize;
                            let (a_d, a_h, a_p, a_t) = &branch_a_expected[idx];
                            let (b_d, b_h, b_p, b_t) = &branch_b_expected[idx];
                            if hdr.digest == *a_d {
                                assert_eq!(hdr_jam, *a_h, "torn header jam at h={h} for branch A");
                                assert_eq!(pow_jam.as_ref(), Some(a_p), "torn pow at h={h} for branch A");
                                assert_eq!(txs, vec![a_t.clone()], "torn txs at h={h} for branch A");
                            } else if hdr.digest == *b_d {
                                assert_eq!(hdr_jam, *b_h, "torn header jam at h={h} for branch B");
                                assert_eq!(pow_jam.as_ref(), Some(b_p), "torn pow at h={h} for branch B");
                                assert_eq!(txs, vec![b_t.clone()], "torn txs at h={h} for branch B");
                            } else {
                                panic!("unexpected header digest at h={h}: {}", hdr.digest);
                            }
                        }
                        6 => {
                            if let Some((hdr, hdr_jam, pow_jam, txs)) = res {
                                let (b_d, b_h, b_p, b_t) = &branch_b_expected[3];
                                assert_eq!(hdr.digest, *b_d, "unexpected digest at h=6");
                                assert_eq!(hdr_jam, *b_h, "torn header jam at h=6");
                                assert_eq!(pow_jam.as_ref(), Some(b_p), "torn pow at h=6");
                                assert_eq!(txs, vec![b_t.clone()], "torn txs at h=6");
                            }
                        }
                        _ => unreachable!(),
                    }
                    local_ops += 1;
                }
            }
            total_reads.fetch_add(local_ops, Ordering::Relaxed);
        }));
    }

    let tx_a5 = make_digest(6105);
    let tx_b6 = make_digest(6206);
    for _ in 0..2 {
        let store = Arc::clone(&store);
        let done = Arc::clone(&done);
        let total_reads = Arc::clone(&total_reads);
        let branch_a_expected = Arc::clone(&branch_a_expected);
        let branch_b_expected = Arc::clone(&branch_b_expected);
        readers.push(thread::spawn(move || {
            let mut local_ops = 0u64;
            while !done.load(Ordering::Relaxed) {
                for h in 3..=5u64 {
                    let hdr_jam = store
                        .get_header_jam(h)
                        .expect("get_header_jam must not error")
                        .expect("get_header_jam must never see truncated None mid-reorg");
                    let idx = (h - 3) as usize;
                    assert!(
                        hdr_jam == branch_a_expected[idx].1 || hdr_jam == branch_b_expected[idx].1,
                        "unexpected header jam at height {h}"
                    );
                    local_ops += 1;
                }
                if let Some((loc, raw_tx)) = store.get_tx_by_id(&tx_a5).expect("get_tx_by_id a5") {
                    assert_eq!(loc.height, 5);
                    assert_eq!(raw_tx, b"tx_forkA_5");
                }
                if let Some((loc, raw_tx)) = store.get_tx_by_id(&tx_b6).expect("get_tx_by_id b6") {
                    assert_eq!(loc.height, 6);
                    assert_eq!(raw_tx, b"tx_forkB_6");
                }
                let st = store.stats().expect("stats");
                match st.tip_height {
                    Some(5) => assert_eq!(st.canonical_header_count, 6),
                    Some(6) => assert_eq!(st.canonical_header_count, 7),
                    other => panic!("unexpected tip_height in stats during reorg: {other:?}"),
                }
                local_ops += 3;
            }
            total_reads.fetch_add(local_ops, Ordering::Relaxed);
        }));
    }

    // Execute 30 alternating reorgs between Branch A (tip 5) and Branch B (tip 6).
    for round in 0..30usize {
        if round % 2 == 0 {
            store
                .apply_reorg(2, branch_b.clone())
                .expect("apply_reorg to branch B");
        } else {
            store
                .apply_reorg(2, branch_a.clone())
                .expect("apply_reorg to branch A");
        }
    }

    done.store(true, Ordering::Relaxed);
    for handle in readers {
        handle.join().expect("reader thread panicked");
    }
    assert!(
        total_reads.load(Ordering::Relaxed) > 1_000,
        "expected heavy concurrent read coverage during reorgs"
    );

    // ---- Phase 2: Verify `revert_to_height` + re-commit also never exposes torn state ----
    let done2 = Arc::new(AtomicBool::new(false));
    let phase2_reads = Arc::new(AtomicU64::new(0));
    let mut readers2 = Vec::new();
    for _ in 0..4 {
        let store = Arc::clone(&store);
        let done2 = Arc::clone(&done2);
        let phase2_reads = Arc::clone(&phase2_reads);
        let branch_a_expected = Arc::clone(&branch_a_expected);
        let branch_b_expected = Arc::clone(&branch_b_expected);
        readers2.push(thread::spawn(move || {
            let mut local_ops = 0u64;
            while !done2.load(Ordering::Relaxed) {
                for h in 3..=6u64 {
                    if let Some((hdr, hdr_jam, pow_jam, txs)) = store
                        .read_canonical_block_blobs(h)
                        .expect("read_canonical_block_blobs during revert")
                    {
                        let idx = (h - 3) as usize;
                        if idx < branch_a_expected.len() && hdr.digest == branch_a_expected[idx].0 {
                            assert_eq!(hdr_jam, branch_a_expected[idx].1);
                            assert_eq!(pow_jam.as_ref(), Some(&branch_a_expected[idx].2));
                            assert_eq!(txs, vec![branch_a_expected[idx].3.clone()]);
                        } else if hdr.digest == branch_b_expected[idx].0 {
                            assert_eq!(hdr_jam, branch_b_expected[idx].1);
                            assert_eq!(pow_jam.as_ref(), Some(&branch_b_expected[idx].2));
                            assert_eq!(txs, vec![branch_b_expected[idx].3.clone()]);
                        } else {
                            panic!("torn digest at height {h}: {}", hdr.digest);
                        }
                    }
                    local_ops += 1;
                }
            }
            phase2_reads.fetch_add(local_ops, Ordering::Relaxed);
        }));
    }

    for _ in 0..10 {
        store.revert_to_height(2).expect("revert to 2");
        for bundle in &branch_b {
            store.commit_block(bundle.clone()).expect("commit branch B");
        }
        store
            .apply_reorg(2, branch_a.clone())
            .expect("reorg back to branch A");
    }

    done2.store(true, Ordering::Relaxed);
    for handle in readers2 {
        handle.join().expect("phase 2 reader thread panicked");
    }
    assert!(
        phase2_reads.load(Ordering::Relaxed) > 500,
        "expected concurrent reads during revert_to_height cycles"
    );
}

/// Regression & throughput verification for `PERF-1`, `PERF-5`, `PERF-6`, and `PERF-7`:
/// - `commit_blocks_batch` commits 64 blocks atomically with a single fsync + MDBX txn and
///   rolls back ZERO-orphan state when a mid-batch block fails linkage validation.
/// - Direct `TBL_LIVE_UTXOS` prefix scan (`get_utxos_by_first_name`) matches exact lock-root
///   membership across adjacent lexicographical keys, and `utxo_exists` matches `get_utxo`.
/// - `read_canonical_block_parts` selectively decodes requested static segments only.
/// - `apply_reorg` exercises the monotonic-offset O(reorg_depth) `truncate_from` fast path
///   and survives reopen intact.
#[test]
fn commit_blocks_batch_rollback_prefix_scan_and_truncate_fastpath() {
    use nockr_storage::DbSyncMode;
    use std::time::Instant;

    let make_chain = |count: u64, start_h: u64, mut parent: Digest, tag_base: u64| -> Vec<BlockBundle> {
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let h = start_h + i;
            let hdr = make_header(h, tag_base + h, parent);
            parent = hdr.digest;
            let first_seed = 100 + (h % 3); // 3 distinct lock roots
            let u = make_utxo(first_seed, tag_base * 100 + h, 1_000 + h, h);
            out.push(make_bundle(
                hdr,
                &format!("b{tag_base}_{h}"),
                tag_base * 1000 + h,
                (h & 0xff) as u8,
                vec![],
                vec![u],
            ));
        }
        out
    };

    // 1. Durable 64-block single-vs-batch timing & state equivalence check.
    let dir_single = tempfile::tempdir().expect("tempdir single");
    let dir_batch = tempfile::tempdir().expect("tempdir batch");
    let bundles_64 = make_chain(64, 0, make_digest(0), 500);

    let store_single = NockrStore::open(
        StorageConfig::new(dir_single.path())
            .with_mode(StorageMode::Archive)
            .with_sync_mode(DbSyncMode::Durable),
    )
    .expect("open single");
    let t_single = Instant::now();
    for b in bundles_64.iter().cloned() {
        store_single.commit_block(b).expect("single commit");
    }
    let single_elapsed = t_single.elapsed();

    let store_batch = NockrStore::open(
        StorageConfig::new(dir_batch.path())
            .with_mode(StorageMode::Archive)
            .with_sync_mode(DbSyncMode::Durable),
    )
    .expect("open batch");
    let t_batch = Instant::now();
    store_batch
        .commit_blocks_batch(bundles_64.clone())
        .expect("batch commit");
    let batch_elapsed = t_batch.elapsed();
    eprintln!(
        "[PERF-1 bench] 64 durable blocks: commit_block={:.2}ms vs commit_blocks_batch={:.2}ms ({:.1}x speedup)",
        single_elapsed.as_secs_f64() * 1000.0,
        batch_elapsed.as_secs_f64() * 1000.0,
        single_elapsed.as_secs_f64() / batch_elapsed.as_secs_f64().max(1e-6),
    );

    assert_eq!(store_single.tip().expect("s tip"), store_batch.tip().expect("b tip"));
    assert_eq!(store_batch.tip().expect("b tip").map(|(h, _)| h), Some(63));

    // 2. Verify `PERF-6` direct `TBL_LIVE_UTXOS` prefix scan & `utxo_exists` parity across all 3 lock roots.
    {
        let snap_s = store_single.read_snapshot().expect("snap s");
        let snap_b = store_batch.read_snapshot().expect("snap b");
        for root_seed in [100u64, 101, 102, 999] {
            let first = make_digest(root_seed);
            let us = snap_s.get_utxos_by_first_name(&first, 1000, None).expect("scan s");
            let ub = snap_b.get_utxos_by_first_name(&first, 1000, None).expect("scan b");
            assert_eq!(us, ub, "prefix scan mismatch for root_seed={root_seed}");
            if root_seed < 103 {
                assert!(us.len() >= 21, "expected >= 21 UTXOs for root_seed={root_seed}");
                for u in &ub {
                    assert_eq!(u.name.first, first);
                    assert!(snap_b.utxo_exists(&u.name).expect("exists"));
                }
                // Verify cursor pagination (`after_last = Some(&ub[5].name.last)`).
                let page2 = snap_b
                    .get_utxos_by_first_name(&first, 1000, Some(&ub[5].name.last))
                    .expect("paginated scan");
                assert_eq!(page2, ub[6..], "cursor pagination mismatch");
            } else {
                assert!(ub.is_empty());
            }
        }
    }

    // 3. Verify `PERF-7` selective `read_canonical_block_parts` matches `read_canonical_block_blobs`.
    let (h40, hj40, pj40, txs40) = store_batch
        .read_canonical_block_blobs(40)
        .expect("blobs 40")
        .expect("some 40");
    let (ph40, phj40, ppj40, ptxs40) = store_batch
        .read_canonical_block_parts(40, true, false, false)
        .expect("parts hdr only")
        .expect("some parts");
    assert_eq!(ph40.digest, h40.digest);
    assert_eq!(phj40.as_deref(), Some(hj40.as_slice()));
    assert!(ppj40.is_none());
    assert!(ptxs40.is_none());

    let (_, _, _, ptxs_only) = store_batch
        .read_canonical_block_parts(40, false, false, true)
        .expect("parts txs only")
        .expect("some parts txs");
    let raw_txs_only: Vec<Vec<u8>> = ptxs_only
        .expect("txs requested")
        .into_iter()
        .map(|(_, raw)| raw)
        .collect();
    assert_eq!(raw_txs_only, txs40);
    assert!(pj40.is_some());

    // 4. Mid-batch failure MUST leave ZERO orphan entries in MDBX or StaticFiles!
    let tip_63 = store_batch.tip().expect("tip").expect("tip63").1;
    let mut bad_batch = make_chain(4, 64, tip_63, 700);
    bad_batch[2].header.parent = make_digest(999_999); // breaks linkage at height 66!
    assert!(
        store_batch.commit_blocks_batch(bad_batch).is_err(),
        "mid-batch broken parent MUST fail"
    );
    assert_eq!(store_batch.tip().expect("tip after fail"), Some((63, tip_63)));
    assert_eq!(store_batch.get_header_jam(64).expect("orphan hdr 64"), None);
    assert_eq!(store_batch.get_header_jam(65).expect("orphan hdr 65"), None);

    // Subsequent valid batch on 64..=67 succeeds cleanly!
    let good_batch = make_chain(4, 64, tip_63, 800);
    store_batch
        .commit_blocks_batch(good_batch)
        .expect("valid follow-up batch");
    assert_eq!(store_batch.tip().expect("tip67").map(|(h, _)| h), Some(67));

    // 5. Exercise `PERF-5` monotonic `truncate_from` fast path via 20-block reorg (67 -> 47 -> 70) + reopen!
    let anc_47 = store_batch
        .get_header_by_height(47)
        .expect("hdr 47")
        .expect("some 47")
        .digest;
    let fork_branch = make_chain(23, 48, anc_47, 900);
    let expected_tip_70 = fork_branch.last().expect("last").header.digest;
    store_batch
        .apply_reorg(47, fork_branch)
        .expect("20-block reorg");
    drop(store_batch);

    let reopened = NockrStore::open(
        StorageConfig::new(dir_batch.path())
            .with_mode(StorageMode::Archive)
            .with_sync_mode(DbSyncMode::Durable),
    )
    .expect("reopen after batch+reorg");
    assert_eq!(reopened.tip().expect("reopened tip"), Some((70, expected_tip_70)));
    assert_eq!(
        reopened.get_header_jam(47).expect("h47"),
        Some(b"hdr_b500_47".to_vec())
    );
    assert_eq!(
        reopened.get_header_jam(48).expect("h48"),
        Some(b"hdr_b900_48".to_vec())
    );
    assert_eq!(
        reopened.get_header_jam(70).expect("h70"),
        Some(b"hdr_b900_70".to_vec())
    );
}

#[test]
fn exex_netting_pruned_truncate_and_v0_pubkey_index() {
    use nockr_primitives::cheetah::{ch_add_affine, ch_double_affine, A_GEN};
    use nockr_primitives::tx::{LockV0, Note, NoteV0, Source, TimeLockIntent};

    let dir = tempdir().expect("tempdir");
    let cfg = StorageConfig::new(dir.path())
        .with_mode(StorageMode::Archive)
        .with_sync_mode(DbSyncMode::Durable);
    let store = NockrStore::open(cfg.clone()).expect("open store");

    let pk_a = A_GEN;
    let pk_b = ch_double_affine(&A_GEN).expect("2*G");
    let pk_c = ch_add_affine(&pk_b, &A_GEN).expect("3*G");

    let make_v0_utxo = |first_seed: u64,
                        last_seed: u64,
                        assets: u64,
                        origin_page: u64,
                        m: u64,
                        pubkeys: Vec<nockr_primitives::cheetah::CheetahPoint>|
     -> StoredUtxo {
        let name = NoteName {
            first: make_digest(first_seed),
            last: make_digest(last_seed),
        };
        StoredUtxo {
            name,
            note: Note::V0(NoteV0 {
                origin_page,
                timelock: TimeLockIntent(None),
                name,
                sig: LockV0 { m, pubkeys },
                source: Source {
                    hash: make_digest(last_seed + 1000),
                    is_coinbase: true,
                },
                assets,
            }),
            created_height: origin_page,
            created_tx_id: None,
            is_coinbase: true,
        }
    };

    // Genesis creates a pre-existing UTXO `u0` plus 3 v0 notes:
    // - `v0_single` (1-of-1 `pk_a`) -> MUST be indexed for `pk_a`
    // - `v0_1of2` (1-of-2 `[pk_a, pk_b]`) -> MUST be indexed for both `pk_a` & `pk_b` (`m == 1`)
    // - `v0_2of3` (2-of-3 `[pk_a, pk_b, pk_c]`) -> MUST NOT be indexed (`m > 1 && n > 1`, `inner.hoon:1026-1031`)
    let u0 = make_utxo(10, 1, 500, 0);
    let v0_single = make_v0_utxo(100, 1, 1_000, 0, 1, vec![pk_a]);
    let v0_1of2 = make_v0_utxo(100, 2, 2_000, 0, 1, vec![pk_a, pk_b]);
    let v0_2of3 = make_v0_utxo(100, 3, 3_000, 0, 2, vec![pk_a, pk_b, pk_c]);
    let h0 = make_header(0, 1000, Digest::ZERO);
    store
        .commit_block(make_bundle(
            h0.clone(),
            "g0",
            9000,
            0x01,
            vec![],
            vec![
                u0.clone(),
                v0_single.clone(),
                v0_1of2.clone(),
                v0_2of3.clone(),
            ],
        ))
        .expect("commit genesis");

    // Verify `RPC-H1` v0 pubkey index & deterministic `(first, last)` pagination!
    {
        let snap = store.read_snapshot().expect("snap");
        let page1 = snap
            .get_v0_utxos_by_pubkey(&pk_a, 1, None)
            .expect("pk_a page 1");
        assert_eq!(page1.len(), 1);
        let page2 = snap
            .get_v0_utxos_by_pubkey(&pk_a, 10, Some(&page1[0].name))
            .expect("pk_a page 2");
        assert_eq!(page2.len(), 1);
        let mut names_a = vec![page1[0].name, page2[0].name];
        names_a.sort_by_key(|n| (n.first.to_key_bytes(), n.last.to_key_bytes()));
        let mut expected_a = vec![v0_single.name, v0_1of2.name];
        expected_a.sort_by_key(|n| (n.first.to_key_bytes(), n.last.to_key_bytes()));
        assert_eq!(names_a, expected_a, "2-of-3 v0 note must be excluded");

        let rows_b = snap.get_v0_utxos_by_pubkey(&pk_b, 10, None).expect("pk_b");
        assert_eq!(rows_b.len(), 1);
        assert_eq!(rows_b[0].name, v0_1of2.name);

        let rows_c = snap.get_v0_utxos_by_pubkey(&pk_c, 10, None).expect("pk_c");
        assert!(rows_c.is_empty(), "pk_c only appears in 2-of-3 multisig");
    }

    // Verify `STORE-M2`: commit a 3-block batch where:
    //   block 1 spends `u0` and `v0_single`, creates `u_mid1`
    //   block 2 spends `u_mid1`, creates `u_mid2`
    //   block 3 spends `u_mid2`, creates `u_final`
    // ExEx `ChainCommitted` MUST net `u_mid1` and `u_mid2` out of BOTH `created_utxos` and `spent_names`!
    let mut rx = store.subscribe_exex();
    let u_mid1 = make_utxo(20, 1, 400, 1);
    let u_mid2 = make_utxo(20, 2, 300, 2);
    let u_final = make_utxo(20, 3, 200, 3);
    let h1 = make_header(1, 1001, h0.digest);
    let h2 = make_header(2, 1002, h1.digest);
    let h3 = make_header(3, 1003, h2.digest);
    store
        .commit_blocks_batch(vec![
            make_bundle(
                h1.clone(),
                "b1",
                9001,
                0x11,
                vec![u0.name, v0_single.name],
                vec![u_mid1.clone()],
            ),
            make_bundle(
                h2.clone(),
                "b2",
                9002,
                0x12,
                vec![u_mid1.name],
                vec![u_mid2.clone()],
            ),
            make_bundle(
                h3.clone(),
                "b3",
                9003,
                0x13,
                vec![u_mid2.name],
                vec![u_final.clone()],
            ),
        ])
        .expect("commit 3-block batch");

    match rx.try_recv().expect("ExEx ChainCommitted").as_ref() {
        ExExNotification::ChainCommitted {
            created_utxos,
            spent_names,
            ..
        } => {
            assert_eq!(created_utxos.len(), 1);
            assert_eq!(created_utxos[0].name, u_final.name);
            assert_eq!(spent_names.len(), 2);
            assert!(spent_names.contains(&u0.name));
            assert!(spent_names.contains(&v0_single.name));
            assert!(!spent_names.contains(&u_mid1.name));
            assert!(!spent_names.contains(&u_mid2.name));
        }
        other => panic!("expected ChainCommitted, got {other:?}"),
    }

    // `v0_single` spent -> `pk_a` now has only `v0_1of2`.
    {
        let snap = store.read_snapshot().expect("snap after spend");
        let rows_a = snap.get_v0_utxos_by_pubkey(&pk_a, 10, None).expect("pk_a");
        assert_eq!(rows_a.len(), 1);
        assert_eq!(rows_a[0].name, v0_1of2.name);
    }

    // Reorg back to height 0 with a heavier fork that does NOT spend `v0_single` -> `v0_single`
    // MUST be atomically restored into `TBL_V0_PUBKEY_UTXO_INDEX`!
    let f1 = make_header(1, 2001, h0.digest);
    let f2 = make_header(2, 2002, f1.digest);
    let f3 = make_header(3, 2003, f2.digest);
    let f4 = make_header(4, 2004, f3.digest);
    store
        .apply_reorg(
            0,
            vec![
                make_bundle(f1, "f1", 9101, 0x21, vec![], vec![make_utxo(30, 1, 10, 1)]),
                make_bundle(f2, "f2", 9102, 0x22, vec![], vec![make_utxo(30, 2, 10, 2)]),
                make_bundle(f3, "f3", 9103, 0x23, vec![], vec![make_utxo(30, 3, 10, 3)]),
                make_bundle(f4, "f4", 9104, 0x24, vec![], vec![make_utxo(30, 4, 10, 4)]),
            ],
        )
        .expect("reorg restoring v0_single");
    {
        let snap = store.read_snapshot().expect("snap after reorg");
        let rows_a = snap.get_v0_utxos_by_pubkey(&pk_a, 10, None).expect("pk_a");
        assert_eq!(rows_a.len(), 2, "reorg must restore v0_single in pubkey index");
    }

    // Verify `STORE-L2` pruned mode `truncate_from` when `kept_present == 0`.
    let dir_pruned = tempdir().expect("tempdir pruned");
    let cfg_pruned = StorageConfig::new(dir_pruned.path())
        .with_mode(StorageMode::Pruned {
            keep_undo_blocks: 3,
            keep_proofs_blocks: 3,
        })
        .with_sync_mode(DbSyncMode::Durable);
    let pruned = NockrStore::open(cfg_pruned.clone()).expect("open pruned");
    let mut parent = Digest::ZERO;
    for h in 0..8u64 {
        let hdr = make_header(h, 3000 + h, parent);
        parent = hdr.digest;
        pruned
            .commit_block(make_bundle(
                hdr,
                &format!("p{h}"),
                9500 + h,
                (h as u8).wrapping_add(1),
                vec![],
                vec![make_utxo(40, h + 1, 100, h)],
            ))
            .expect("commit pruned");
    }
    // Revert back to height 5 (still within undo retention) and verify clean reopen!
    pruned.revert_to_height(5).expect("revert pruned to 5");
    assert_eq!(pruned.tip().expect("tip").map(|(h, _)| h), Some(5));
    drop(pruned);
    let reopened_pruned = NockrStore::open(cfg_pruned).expect("reopen pruned");
    assert_eq!(reopened_pruned.tip().expect("tip").map(|(h, _)| h), Some(5));
}

#[test]
fn reorg_revert_netting_and_high_entropy_batch_bench() {
    use std::time::Instant;

    let dir = tempdir().expect("tempdir");
    let store = NockrStore::open(
        StorageConfig::new(dir.path())
            .with_mode(StorageMode::Archive)
            .with_sync_mode(DbSyncMode::Durable),
    )
    .expect("open");

    let u0 = make_utxo(50, 1, 1000, 0);
    let h0 = make_header(0, 5000, Digest::ZERO);
    store
        .commit_block(make_bundle(h0.clone(), "g0", 8000, 1, vec![], vec![u0.clone()]))
        .expect("g0");

    let h1 = make_header(1, 5001, h0.digest);
    store
        .commit_block(make_bundle(h1, "a1", 8001, 2, vec![], vec![make_utxo(50, 2, 100, 1)]))
        .expect("a1");

    // 1. apply_reorg netting: fork block 1 creates `u_temp`, fork block 2 spends `u_temp`
    //    and creates `u_end`. `ChainReorged` MUST NOT list `u_temp` in `created_utxos` or `spent_names`!
    let mut rx = store.subscribe_exex();
    let u_temp = make_utxo(60, 1, 500, 1);
    let u_end = make_utxo(60, 2, 400, 2);
    let f1 = make_header(1, 6001, h0.digest);
    let f2 = make_header(2, 6002, f1.digest);
    store
        .apply_reorg(
            0,
            vec![
                make_bundle(f1, "f1", 8101, 11, vec![u0.name], vec![u_temp.clone()]),
                make_bundle(f2, "f2", 8102, 12, vec![u_temp.name], vec![u_end.clone()]),
            ],
        )
        .expect("reorg with intra-branch spend");

    match rx.try_recv().expect("ChainReorged").as_ref() {
        ExExNotification::ChainReorged {
            created_utxos,
            spent_names,
            ..
        } => {
            assert_eq!(created_utxos.len(), 1);
            assert_eq!(created_utxos[0].name, u_end.name);
            assert_eq!(spent_names, &vec![u0.name]);
            assert!(!spent_names.contains(&u_temp.name));
        }
        other => panic!("expected ChainReorged, got {other:?}"),
    }

    // 2. revert_to_height netting: reverting f2 then f1 MUST NOT list `u_temp` in
    //    `restored_utxos` or `removed_names`!
    store.revert_to_height(0).expect("revert f2..f1");
    match rx.try_recv().expect("ChainReverted").as_ref() {
        ExExNotification::ChainReverted {
            restored_utxos,
            removed_names,
            ..
        } => {
            assert_eq!(restored_utxos.len(), 1);
            assert_eq!(restored_utxos[0].name, u0.name);
            assert_eq!(removed_names, &vec![u_end.name]);
            assert!(!removed_names.contains(&u_temp.name));
        }
        other => panic!("expected ChainReverted, got {other:?}"),
    }

    // 3. `PERF-3.4` real high-entropy 64-block durable batch benchmark (64 x 200 KiB = 12.8 MiB).
    let make_entropy_chain = |count: u64| -> Vec<BlockBundle> {
        let mut out = Vec::with_capacity(count as usize);
        let mut parent = Digest::ZERO;
        let mut state = 0x1234_5678_9abc_def0u64;
        for h in 0..count {
            let hdr = make_header(h, 70_000 + h, parent);
            parent = hdr.digest;
            let mut pow = vec![0u8; 200 * 1024];
            for chunk in pow.chunks_exact_mut(8) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            out.push(BlockBundle {
                header: hdr,
                raw_header_jam: format!("hdr_ent_{h}").into_bytes(),
                raw_pow_jam: Some(pow),
                raw_txs: vec![(make_digest(80_000 + h), vec![0xAB; 512])],
                spent_names: vec![],
                created_utxos: vec![make_utxo(70, h + 1, 100, h)],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            });
        }
        out
    };
    let batch_bundles = make_entropy_chain(64);
    let dir_b = tempdir().expect("dir_b");
    let store_b = NockrStore::open(
        StorageConfig::new(dir_b.path())
            .with_mode(StorageMode::Archive)
            .with_sync_mode(DbSyncMode::Durable),
    )
    .expect("open store_b");
    let t0 = Instant::now();
    store_b
        .commit_blocks_batch(batch_bundles)
        .expect("commit 64x200KiB high-entropy batch");
    let batch_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[PERF-3.4 bench] 64 x 200 KiB high-entropy durable batch (12.8 MiB raw): {batch_ms:.2} ms"
    );
    assert_eq!(store_b.tip().expect("tip").map(|(h, _)| h), Some(63));
}
