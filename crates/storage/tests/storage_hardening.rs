#![forbid(unsafe_code)]

//! Storage adversarial regression tests:
//! - Reverted orphan headers and ASERT records are purged from `TBL_HEADER_BY_HASH` and
//!   `TBL_ASERT_STATE` during reorg so reverted parents cannot remain addressable.

use nockr_primitives::belt::Belt;
use nockr_primitives::block::PuzzleKind;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::BigNum;
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StorageConfig, StorageError, StorageMode,
    StoredHeader,
};
use tempfile::tempdir;

fn mk_digest(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed),
        Belt::from_reduced(seed + 1),
        Belt::from_reduced(seed + 2),
        Belt::from_reduced(seed + 3),
        Belt::from_reduced(seed + 4),
    ])
}

fn mk_header(height: u64, digest: Digest, parent: Digest) -> StoredHeader {
    StoredHeader {
        height,
        version: 1,
        digest,
        parent,
        timestamp: 1_700_000_000 + height * 150,
        epoch_counter: height,
        target: BigNum::from_u64(1_000),
        accumulated_work: BigNum::from_u64((height + 1) * 100),
        puzzle_kind: PuzzleKind::Zk,
        tx_count: 0,
        tx_ids: vec![],
        coinbase_total: 0,
        fee_total: 0,
        msg: vec![],
    }
}

#[test]
fn reorg_purges_reverted_headers_and_asert_from_by_hash_tables() {
    let dir = tempdir().expect("tempdir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open store");

    let g = mk_header(0, mk_digest(100), Digest::ZERO);
    let a1 = mk_header(1, mk_digest(101), g.digest);
    let a2 = mk_header(2, mk_digest(102), a1.digest);
    let b1 = mk_header(1, mk_digest(201), g.digest);
    let b2 = mk_header(2, mk_digest(202), b1.digest);

    for hdr in [&g, &a1, &a2] {
        store
            .commit_block(BlockBundle {
                header: hdr.clone(),
                raw_header_jam: vec![0x02],
                raw_pow_jam: None,
                raw_txs: vec![],
                spent_names: vec![],
                created_utxos: vec![],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            })
            .expect("commit canonical");
    }

    assert!(store.get_header_by_hash(&a1.digest).expect("a1").is_some());
    assert!(store.get_header_by_hash(&a2.digest).expect("a2").is_some());

    store
        .apply_reorg(
            0,
            vec![
                BlockBundle {
                    header: b1.clone(),
                    raw_header_jam: vec![0x02],
                    raw_pow_jam: None,
                    raw_txs: vec![],
                    spent_names: vec![],
                    created_utxos: vec![],
                    asert_record: PuzzleAsertRecord::default(),
                    allow_bootstrap_anchor: false,
                },
                BlockBundle {
                    header: b2.clone(),
                    raw_header_jam: vec![0x02],
                    raw_pow_jam: None,
                    raw_txs: vec![],
                    spent_names: vec![],
                    created_utxos: vec![],
                    asert_record: PuzzleAsertRecord::default(),
                    allow_bootstrap_anchor: false,
                },
            ],
        )
        .expect("apply_reorg");

    let snap = store.read_snapshot().expect("snap");
    assert!(
        snap.get_header_by_hash(&a1.digest).expect("a1").is_none(),
        "reverted header a1 must be purged from TBL_HEADER_BY_HASH"
    );
    assert!(
        snap.get_header_by_hash(&a2.digest).expect("a2").is_none(),
        "reverted header a2 must be purged from TBL_HEADER_BY_HASH"
    );
    assert!(
        snap.get_asert_state(&a1.digest)
            .expect("asert a1")
            .is_none(),
        "reverted ASERT state a1 must be purged from TBL_ASERT_STATE"
    );
    assert!(
        snap.get_asert_state(&a2.digest)
            .expect("asert a2")
            .is_none(),
        "reverted ASERT state a2 must be purged from TBL_ASERT_STATE"
    );
    assert!(snap.get_header_by_hash(&b2.digest).expect("b2").is_some());
}

#[test]
fn concurrent_store_open_fails_with_database_locked_and_recovers_after_drop() {
    let dir = tempdir().expect("tempdir");
    let store1 = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open primary store");

    let err = match NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
    {
        Ok(_) => panic!("second concurrent open on same data_dir must fail with DatabaseLocked"),
        Err(e) => e,
    };
    assert!(
        matches!(err, StorageError::DatabaseLocked { .. }),
        "expected StorageError::DatabaseLocked, got {err:?}"
    );

    drop(store1);
    let store2 = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("reopening data_dir after primary drop must succeed");
    assert_eq!(store2.tip().expect("tip"), None);
}

#[test]
fn revert_below_bootstrap_anchor_fails_closed_without_wiping_store() {
    let dir = tempdir().expect("tempdir");
    let store = NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
        .expect("open store");

    let anchor_100 = mk_header(100, mk_digest(500), mk_digest(499));
    let child_101 = mk_header(101, mk_digest(501), anchor_100.digest);
    store
        .commit_block(BlockBundle {
            header: anchor_100.clone(),
            raw_header_jam: vec![0x02],
            raw_pow_jam: None,
            raw_txs: vec![],
            spent_names: vec![],
            created_utxos: vec![],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: true,
        })
        .expect("commit bootstrap anchor 100");
    store
        .commit_block(BlockBundle {
            header: child_101.clone(),
            raw_header_jam: vec![0x02],
            raw_pow_jam: None,
            raw_txs: vec![],
            spent_names: vec![],
            created_utxos: vec![],
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit child 101");

    // Attempt to reorg to target height 99 (below bootstrap anchor 100); must fail closed
    // with InvalidReorg and preserve both MDBX and StaticFiles intact!
    let alt_100 = mk_header(100, mk_digest(600), mk_digest(499));
    let err = store
        .apply_reorg(
            99,
            vec![BlockBundle {
                header: alt_100,
                raw_header_jam: vec![0x02],
                raw_pow_jam: None,
                raw_txs: vec![],
                spent_names: vec![],
                created_utxos: vec![],
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            }],
        )
        .expect_err("reorg below bootstrap anchor must fail closed");
    assert!(
        matches!(err, StorageError::InvalidReorg(_)),
        "expected StorageError::InvalidReorg, got {err:?}"
    );
    assert_eq!(
        store.tip().expect("tip intact"),
        Some((101, child_101.digest)),
        "canonical tip must remain completely intact after rejected anchor underflow"
    );
    assert_eq!(
        store
            .get_header_by_height(100)
            .expect("anchor intact")
            .map(|h| h.digest),
        Some(anchor_100.digest)
    );
}
