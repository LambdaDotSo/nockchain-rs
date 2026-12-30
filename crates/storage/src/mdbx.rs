//! Tier-1 Hot Mutable State backed by `libmdbx 0.9` (zero-copy mmap MVCC B+Tree).
//!
//! Readers acquire lock-free MVCC read transactions (`begin_ro_txn`) that never block
//! block ingestion or contend with each other. A single writer updates all state tables
//! atomically inside one `begin_rw_txn` per block or reorg batch.

use std::borrow::Cow;
use std::fs;
use std::path::PathBuf;

use libmdbx::{
    Database, DatabaseOptions, Mode, NoWriteMap, ReadWriteOptions, SyncMode, Table, TableFlags,
    Transaction, WriteFlags, RO, RW,
};
use nockr_primitives::cheetah::CheetahPoint;
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{Note, NoteName};
use serde::de::DeserializeOwned;
use serde::Serialize;

pub(crate) fn encode_val<T: Serialize>(value: &T) -> Result<Vec<u8>, StorageError> {
    bincode::serde::encode_to_vec(value, bincode::config::standard())
        .map_err(|e| StorageError::Codec(e.to_string()))
}

pub(crate) fn decode_val<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, StorageError> {
    let (val, _) = bincode::serde::decode_from_slice(bytes, bincode::config::standard())
        .map_err(|e| StorageError::Codec(e.to_string()))?;
    Ok(val)
}

use crate::error::StorageError;
use crate::types::{
    BlockBundle, DbSyncMode, PuzzleAsertRecord, StorageConfig, StorageMode, StoredHeader,
    StoredUtxo, TxLocation, UndoBlock,
};

// Table names inside the single libmdbx environment.
pub const TBL_META: &str = "meta";
pub const TBL_CANONICAL_HEADERS: &str = "canonical_headers";
pub const TBL_BLOCK_HASH_TO_HEIGHT: &str = "block_hash_to_height";
pub const TBL_HEADER_BY_HASH: &str = "header_by_hash";
pub const TBL_LIVE_UTXOS: &str = "live_utxos";
pub const TBL_LOCK_ROOT_UTXO_INDEX: &str = "lock_root_utxo_index";
pub const TBL_V0_PUBKEY_UTXO_INDEX: &str = "v0_pubkey_utxo_index";
pub const TBL_REORG_UNDO_LOGS: &str = "reorg_undo_logs";
pub const TBL_ASERT_STATE: &str = "asert_state";
pub const TBL_TX_INDEX: &str = "tx_index";

const ALL_TABLES: &[&str] = &[
    TBL_META,
    TBL_CANONICAL_HEADERS,
    TBL_BLOCK_HASH_TO_HEIGHT,
    TBL_HEADER_BY_HASH,
    TBL_LIVE_UTXOS,
    TBL_LOCK_ROOT_UTXO_INDEX,
    TBL_V0_PUBKEY_UTXO_INDEX,
    TBL_REORG_UNDO_LOGS,
    TBL_ASERT_STATE,
    TBL_TX_INDEX,
];

// Meta keys.
const META_TIP_HEIGHT: &[u8] = b"tip_height";
const META_TIP_HASH: &[u8] = b"tip_hash";
const META_PRUNED_BELOW: &[u8] = b"pruned_below";
const META_V0_PUBKEY_INDEX_READY: &[u8] = b"v0_pubkey_index_ready";

/// Fixed 97-byte big-endian serialization of a Cheetah pubkey (`x[0..6] || y[0..6] || inf`)
/// used as the prefix of `TBL_V0_PUBKEY_UTXO_INDEX`.
#[inline]
pub fn encode_cheetah_pubkey_key(pt: &CheetahPoint) -> [u8; 97] {
    let mut out = [0u8; 97];
    for (i, b) in pt.x.0.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&b.as_u64().to_be_bytes());
    }
    for (i, b) in pt.y.0.iter().enumerate() {
        out[48 + i * 8..48 + (i + 1) * 8].copy_from_slice(&b.as_u64().to_be_bytes());
    }
    out[96] = u8::from(pt.inf);
    out
}

#[inline]
fn encode_v0_pubkey_utxo_key(pt: &CheetahPoint, name: &NoteName) -> [u8; 177] {
    let mut out = [0u8; 177];
    out[0..97].copy_from_slice(&encode_cheetah_pubkey_key(pt));
    out[97..177].copy_from_slice(&encode_note_name_key(name));
    out
}

/// Exact upstream `inner.hoon:1026-1031` (`balance-by-pubkey`) index predicate:
/// only `Note::V0` notes whose lock has `m == 1` OR `pubkeys.len() == 1` are indexed by pubkey.
#[inline]
fn v0_indexable_pubkeys(note: &Note) -> &[CheetahPoint] {
    match note {
        Note::V0(n) if n.sig.m == 1 || n.sig.pubkeys.len() == 1 => &n.sig.pubkeys,
        _ => &[],
    }
}

/// Encode a `NoteName` (`first || last`) into a fixed 80-byte big-endian lexicographic key
/// so MDBX prefix scans on `first` (`40B`) enumerate all UTXOs for a lock root in O(k)!
#[inline]
pub fn encode_note_name_key(name: &NoteName) -> [u8; 80] {
    let mut key = [0u8; 80];
    key[0..40].copy_from_slice(&name.first.to_key_bytes());
    key[40..80].copy_from_slice(&name.last.to_key_bytes());
    key
}

/// Decode an 80-byte key back into a `NoteName`.
#[inline]
pub fn decode_note_name_key(bytes: &[u8]) -> Result<NoteName, StorageError> {
    if bytes.len() != 80 {
        return Err(StorageError::CorruptSegment {
            segment: "live_utxos",
            reason: format!("expected 80-byte NoteName key, got {}", bytes.len()),
        });
    }
    let mut first_b = [0u8; 40];
    let mut last_b = [0u8; 40];
    first_b.copy_from_slice(&bytes[0..40]);
    last_b.copy_from_slice(&bytes[40..80]);
    let first = Digest::from_key_bytes(&first_b).map_err(|e| StorageError::CorruptSegment {
        segment: "live_utxos",
        reason: format!("corrupt first digest: {e}"),
    })?;
    let last = Digest::from_key_bytes(&last_b).map_err(|e| StorageError::CorruptSegment {
        segment: "live_utxos",
        reason: format!("corrupt last digest: {e}"),
    })?;
    Ok(NoteName { first, last })
}

/// Tier-1 libmdbx database wrapper.
pub struct MdbxStore {
    db: Database<NoWriteMap>,
    db_dir: PathBuf,
}

impl MdbxStore {
    pub fn open(config: &StorageConfig) -> Result<Self, StorageError> {
        let db_dir = config.data_dir.join("mdbx");
        fs::create_dir_all(&db_dir)?;

        let sync_mode = match config.sync_mode {
            DbSyncMode::Durable => SyncMode::Durable,
            DbSyncMode::SafeNoSync => SyncMode::SafeNoSync,
        };

        let opts = DatabaseOptions {
            max_readers: Some(256),
            max_tables: Some(16),
            mode: Mode::ReadWrite(ReadWriteOptions {
                sync_mode,
                min_size: Some(4 * 1024 * 1024),
                max_size: Some(config.max_db_size_bytes),
                growth_step: Some(16 * 1024 * 1024),
                shrink_threshold: Some(64 * 1024 * 1024),
            }),
            no_rdahead: true,
            liforeclaim: true,
            ..Default::default()
        };

        let db = Database::<NoWriteMap>::open_with_options(&db_dir, opts)?;

        // Ensure all named tables exist on first open, and run one-time migration to clear the
        // deprecated `TBL_LOCK_ROOT_UTXO_INDEX` and populate `TBL_V0_PUBKEY_UTXO_INDEX`
        // from any existing live v0 UTXOs.
        {
            let txn = db.begin_rw_txn()?;
            for &name in ALL_TABLES {
                let _ = txn.create_table(Some(name), TableFlags::empty())?;
            }
            let t_meta = txn.open_table(Some(TBL_META))?;
            let ready: Option<Cow<'_, [u8]>> = txn.get(&t_meta, META_V0_PUBKEY_INDEX_READY)?;
            if ready.is_none() {
                let t_legacy_lr = txn.open_table(Some(TBL_LOCK_ROOT_UTXO_INDEX))?;
                txn.clear_table(&t_legacy_lr)?;
                let t_v0_pk = txn.open_table(Some(TBL_V0_PUBKEY_UTXO_INDEX))?;
                txn.clear_table(&t_v0_pk)?;
                let t_utxos = txn.open_table(Some(TBL_LIVE_UTXOS))?;
                let mut cursor = txn.cursor(&t_utxos)?;
                let mut cur = cursor.first::<Cow<'_, [u8]>, Cow<'_, [u8]>>()?;
                while let Some((_, v)) = cur {
                    let utxo: StoredUtxo = decode_val(&v)?;
                    for pk in v0_indexable_pubkeys(&utxo.note) {
                        let k = encode_v0_pubkey_utxo_key(pk, &utxo.name);
                        txn.put(&t_v0_pk, k, [], WriteFlags::empty())?;
                    }
                    cur = cursor.next::<Cow<'_, [u8]>, Cow<'_, [u8]>>()?;
                }
                txn.put(
                    &t_meta,
                    META_V0_PUBKEY_INDEX_READY,
                    1u64.to_be_bytes(),
                    WriteFlags::empty(),
                )?;
            }
            txn.commit()?;
        }

        Ok(Self { db, db_dir })
    }

    /// Open a consistent, lock-free MVCC read snapshot.
    pub fn read_snapshot(&self) -> Result<MdbxReadSnapshot<'_>, StorageError> {
        let txn = self.db.begin_ro_txn()?;
        Ok(MdbxReadSnapshot { txn })
    }

    /// Store a non-canonical or candidate header by hash (used by header-first sync / fork choice).
    pub fn put_known_header(&self, header: &StoredHeader) -> Result<(), StorageError> {
        let txn = self.db.begin_rw_txn()?;
        let tbl = txn.open_table(Some(TBL_HEADER_BY_HASH))?;
        let key = header.digest.to_key_bytes();
        let val = encode_val(header)?;
        txn.put(&tbl, key, val, WriteFlags::empty())?;
        txn.commit()?;
        Ok(())
    }

    /// Atomically commit one canonical block's state diff into Tier-1 MDBX.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_block_atomic(
        &self,
        header: &StoredHeader,
        tx_ids: &[Digest],
        spent_names: &[NoteName],
        created_utxos: &[StoredUtxo],
        asert_record: &PuzzleAsertRecord,
        mode: &StorageMode,
        allow_bootstrap_anchor: bool,
    ) -> Result<UndoBlock, StorageError> {
        let txn = self.db.begin_rw_txn()?;
        let undo = {
            let tables = RwTables::open(&txn)?;
            let u = commit_block_in_txn(
                &txn,
                &tables,
                header,
                tx_ids,
                spent_names,
                created_utxos,
                asert_record,
                allow_bootstrap_anchor,
            )?;
            prune_expired_undo_in_txn(&txn, &tables, header.height, mode)?;
            u
        };
        txn.commit()?;
        Ok(undo)
    }

    /// Atomically commit an entire contiguous batch of canonical blocks inside ONE single
    /// libmdbx RW transaction with ONE undo-prune pass and ONE durable commit.
    pub fn commit_blocks_atomic(
        &self,
        bundles: &[BlockBundle],
        mode: &StorageMode,
    ) -> Result<(), StorageError> {
        if bundles.is_empty() {
            return Ok(());
        }
        let txn = self.db.begin_rw_txn()?;
        {
            let tables = RwTables::open(&txn)?;
            let mut last_height = 0u64;
            for bundle in bundles {
                let tx_ids: Vec<Digest> = bundle.raw_txs.iter().map(|(id, _)| *id).collect();
                let _undo = commit_block_in_txn(
                    &txn,
                    &tables,
                    &bundle.header,
                    &tx_ids,
                    &bundle.spent_names,
                    &bundle.created_utxos,
                    &bundle.asert_record,
                    bundle.allow_bootstrap_anchor,
                )?;
                last_height = bundle.header.height;
            }
            prune_expired_undo_in_txn(&txn, &tables, last_height, mode)?;
        }
        txn.commit()?;
        Ok(())
    }

    /// Atomically revert canonical blocks down to `target_height` (inclusive; blocks with
    /// `height > target_height` are undone in reverse order).
    pub fn revert_to_height(&self, target_height: u64) -> Result<Vec<UndoBlock>, StorageError> {
        let txn = self.db.begin_rw_txn()?;
        let reverted = {
            let tables = RwTables::open(&txn)?;
            revert_to_height_in_txn(&txn, &tables, target_height)?
        };
        txn.commit()?;
        Ok(reverted)
    }

    /// Atomically execute a full chain reorganization (reverting all canonical blocks strictly
    /// above `common_ancestor` and committing every block in `new_bundles`) inside ONE single
    /// libmdbx write transaction.
    ///
    /// If any precondition or block validation fails (missing undo log, height/parent mismatch,
    /// missing or duplicate UTXO, codec failure), the transaction aborts cleanly and ZERO state
    /// in MDBX is mutated.
    ///
    /// Returns `(reverted_undo_blocks, committed_block_hashes)`.
    pub fn apply_reorg_atomic(
        &self,
        common_ancestor: u64,
        new_bundles: &[BlockBundle],
        mode: &StorageMode,
    ) -> Result<(Vec<UndoBlock>, Vec<Digest>), StorageError> {
        if new_bundles.is_empty() {
            return Err(StorageError::InvalidReorg(
                "new_bundles for reorg must be non-empty".into(),
            ));
        }

        let txn = self.db.begin_rw_txn()?;
        let (reverted, committed_hashes) = {
            let tables = RwTables::open(&txn)?;

            // Step 1: Roll back old canonical fork down to `common_ancestor` (in-txn).
            let reverted = revert_to_height_in_txn(&txn, &tables, common_ancestor)?;

            // Step 2: Commit every block on the competing branch sequentially (in the SAME txn).
            let mut committed_hashes = Vec::with_capacity(new_bundles.len());
            let mut last_height = common_ancestor;
            for bundle in new_bundles {
                let tx_ids: Vec<Digest> = bundle.raw_txs.iter().map(|(id, _)| *id).collect();
                let _undo = commit_block_in_txn(
                    &txn,
                    &tables,
                    &bundle.header,
                    &tx_ids,
                    &bundle.spent_names,
                    &bundle.created_utxos,
                    &bundle.asert_record,
                    bundle.allow_bootstrap_anchor,
                )?;
                last_height = bundle.header.height;
                committed_hashes.push(bundle.header.digest);
            }
            prune_expired_undo_in_txn(&txn, &tables, last_height, mode)?;

            (reverted, committed_hashes)
        };

        txn.commit()?;
        Ok((reverted, committed_hashes))
    }

    /// Explicitly prune undo logs (and tx_index in Pruned mode) older than `keep_from_height`.
    pub fn prune_undo_below(
        &self,
        keep_from_height: u64,
        prune_tx_index: bool,
    ) -> Result<u64, StorageError> {
        let txn = self.db.begin_rw_txn()?;
        let t_meta = txn.open_table(Some(TBL_META))?;
        let t_undo = txn.open_table(Some(TBL_REORG_UNDO_LOGS))?;
        let t_txidx = txn.open_table(Some(TBL_TX_INDEX))?;

        let mut cursor = txn.cursor(&t_undo)?;
        let mut to_delete: Vec<(u64, Vec<Digest>)> = Vec::new();
        if let Some((k, v)) = cursor.first::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
            let mut cur_k = k;
            let mut cur_v = v;
            loop {
                if cur_k.len() == 8 {
                    let h = u64::from_be_bytes([
                        cur_k[0], cur_k[1], cur_k[2], cur_k[3], cur_k[4], cur_k[5], cur_k[6],
                        cur_k[7],
                    ]);
                    if h < keep_from_height {
                        let undo: UndoBlock = decode_val(&cur_v)?;
                        to_delete.push((h, undo.tx_ids));
                    } else {
                        break;
                    }
                }
                match cursor.next::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
                    Some((nk, nv)) => {
                        cur_k = nk;
                        cur_v = nv;
                    }
                    None => break,
                }
            }
        }
        drop(cursor);

        let pruned = to_delete.len() as u64;
        for (h, tx_ids) in to_delete {
            let _ = txn.del(&t_undo, h.to_be_bytes(), None);
            if prune_tx_index {
                for tx_id in tx_ids {
                    let _ = txn.del(&t_txidx, tx_id.to_key_bytes(), None);
                }
            }
        }
        let existing_pruned = read_u64_meta(&txn, &t_meta, META_PRUNED_BELOW)?.unwrap_or(0);
        if keep_from_height > existing_pruned {
            txn.put(
                &t_meta,
                META_PRUNED_BELOW,
                keep_from_height.to_be_bytes(),
                WriteFlags::empty(),
            )?;
        }
        txn.commit()?;
        Ok(pruned)
    }

    pub fn db_file_bytes(&self) -> u64 {
        let data_file = self.db_dir.join("mdbx.dat");
        fs::metadata(&data_file).map(|m| m.len()).unwrap_or(0)
    }

    pub fn sync_flush(&self) -> Result<(), StorageError> {
        let _ = self.db.sync(true)?;
        Ok(())
    }
}

/// Consistent, lock-free MVCC read-only snapshot over Tier-1 MDBX.
pub struct MdbxReadSnapshot<'db> {
    txn: Transaction<'db, RO, NoWriteMap>,
}

impl<'db> MdbxReadSnapshot<'db> {
    pub fn tip(&self) -> Result<Option<(u64, Digest)>, StorageError> {
        let t_meta = self.txn.open_table(Some(TBL_META))?;
        let h = read_u64_meta(&self.txn, &t_meta, META_TIP_HEIGHT)?;
        let hash = read_digest_meta(&self.txn, &t_meta, META_TIP_HASH)?;
        Ok(h.zip(hash))
    }

    pub fn pruned_below(&self) -> Result<u64, StorageError> {
        let t_meta = self.txn.open_table(Some(TBL_META))?;
        Ok(read_u64_meta(&self.txn, &t_meta, META_PRUNED_BELOW)?.unwrap_or(0))
    }

    pub fn get_header_by_height(&self, height: u64) -> Result<Option<StoredHeader>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_CANONICAL_HEADERS))?;
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, height.to_be_bytes())?;
        match raw {
            Some(bytes) => Ok(Some(decode_val(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn get_header_by_hash(&self, hash: &Digest) -> Result<Option<StoredHeader>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_HEADER_BY_HASH))?;
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, hash.to_key_bytes())?;
        match raw {
            Some(bytes) => Ok(Some(decode_val(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn get_height_by_hash(&self, hash: &Digest) -> Result<Option<u64>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_BLOCK_HASH_TO_HEIGHT))?;
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, hash.to_key_bytes())?;
        match raw {
            Some(bytes) if bytes.len() == 8 => Ok(Some(u64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]))),
            Some(_) => Err(StorageError::CorruptSegment {
                segment: TBL_BLOCK_HASH_TO_HEIGHT,
                reason: "expected 8-byte height value".into(),
            }),
            None => Ok(None),
        }
    }

    pub fn get_utxo(&self, name: &NoteName) -> Result<Option<StoredUtxo>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_LIVE_UTXOS))?;
        let key = encode_note_name_key(name);
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, key)?;
        match raw {
            Some(bytes) => Ok(Some(decode_val(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Zero-deserialization O(log N) live UTXO existence check.
    pub fn utxo_exists(&self, name: &NoteName) -> Result<bool, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_LIVE_UTXOS))?;
        let key = encode_note_name_key(name);
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, key)?;
        Ok(raw.is_some())
    }

    /// O(k) direct prefix range scan over `live_utxos` (keyed `[first (40B) || last (40B)]`),
    /// returning live UTXOs whose `name.first == first_name` with deterministic cursor pagination
    /// (`after_last`) in one sequential leaf-page walk with zero secondary B+Tree lookups.
    pub fn get_utxos_by_first_name(
        &self,
        first_name: &Digest,
        limit: usize,
        after_last: Option<&Digest>,
    ) -> Result<Vec<StoredUtxo>, StorageError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let t_utxos = self.txn.open_table(Some(TBL_LIVE_UTXOS))?;

        let first_bytes = first_name.to_key_bytes();
        let mut seek_key = [0u8; 80];
        seek_key[0..40].copy_from_slice(&first_bytes);
        let mut skip_exact = false;
        if let Some(last) = after_last {
            seek_key[40..80].copy_from_slice(&last.to_key_bytes());
            skip_exact = true;
        }

        let mut cursor = self.txn.cursor(&t_utxos)?;
        let mut out = Vec::new();
        let Some((mut k, mut v)) = cursor.set_range::<Cow<'_, [u8]>, Cow<'_, [u8]>>(&seek_key)?
        else {
            return Ok(out);
        };

        loop {
            if k.len() != 80 || k[0..40] != first_bytes {
                break;
            }
            if !(skip_exact && k.as_ref() == seek_key.as_slice()) {
                let utxo: StoredUtxo = decode_val(&v)?;
                out.push(utxo);
                if out.len() >= limit {
                    break;
                }
            }
            match cursor.next::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
                Some((nk, nv)) => {
                    k = nk;
                    v = nv;
                }
                None => break,
            }
        }
        Ok(out)
    }

    /// O(k) prefix scan over `TBL_V0_PUBKEY_UTXO_INDEX` matching upstream `inner.hoon:1010-1033`
    /// (`balance-by-pubkey`: live `Note::V0` notes containing `pubkey` where `m == 1 || n == 1`),
    /// with deterministic `(first, last)` cursor pagination.
    pub fn get_v0_utxos_by_pubkey(
        &self,
        pubkey: &CheetahPoint,
        limit: usize,
        after_name: Option<&NoteName>,
    ) -> Result<Vec<StoredUtxo>, StorageError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let t_idx = self.txn.open_table(Some(TBL_V0_PUBKEY_UTXO_INDEX))?;
        let t_utxos = self.txn.open_table(Some(TBL_LIVE_UTXOS))?;
        let pk_prefix = encode_cheetah_pubkey_key(pubkey);
        let mut seek_key = [0u8; 177];
        seek_key[0..97].copy_from_slice(&pk_prefix);
        let mut skip_exact = false;
        if let Some(after) = after_name {
            seek_key[97..177].copy_from_slice(&encode_note_name_key(after));
            skip_exact = true;
        }

        let mut cursor = self.txn.cursor(&t_idx)?;
        let mut out = Vec::new();
        let Some((mut k, _)) = cursor.set_range::<Cow<'_, [u8]>, Cow<'_, [u8]>>(&seek_key)? else {
            return Ok(out);
        };

        loop {
            if k.len() != 177 || k[0..97] != pk_prefix {
                break;
            }
            if !(skip_exact && k.as_ref() == seek_key.as_slice()) {
                let raw: Option<Cow<'_, [u8]>> = self.txn.get(&t_utxos, &k[97..177])?;
                if let Some(bytes) = raw {
                    let utxo: StoredUtxo = decode_val(&bytes)?;
                    out.push(utxo);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
            match cursor.next::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
                Some((nk, _)) => k = nk,
                None => break,
            }
        }
        Ok(out)
    }

    /// Fetch a range of canonical headers (`[start_height .. start_height + limit)`).
    pub fn get_headers_range(
        &self,
        start_height: u64,
        limit: usize,
    ) -> Result<Vec<StoredHeader>, StorageError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let tbl = self.txn.open_table(Some(TBL_CANONICAL_HEADERS))?;
        let mut cursor = self.txn.cursor(&tbl)?;
        let start_key = start_height.to_be_bytes();
        let Some((mut k, mut v)) = cursor.set_range::<Cow<'_, [u8]>, Cow<'_, [u8]>>(&start_key)?
        else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(limit.min(1024));
        loop {
            if k.len() == 8 {
                let header: StoredHeader = decode_val(&v)?;
                out.push(header);
                if out.len() >= limit {
                    break;
                }
            }
            match cursor.next::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
                Some((nk, nv)) => {
                    k = nk;
                    v = nv;
                }
                None => break,
            }
        }
        Ok(out)
    }

    pub fn get_asert_state(&self, hash: &Digest) -> Result<Option<PuzzleAsertRecord>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_ASERT_STATE))?;
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, hash.to_key_bytes())?;
        match raw {
            Some(bytes) => Ok(Some(decode_val(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn get_tx_location(&self, tx_id: &Digest) -> Result<Option<TxLocation>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_TX_INDEX))?;
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, tx_id.to_key_bytes())?;
        match raw {
            Some(bytes) => Ok(Some(decode_val(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn get_undo_block(&self, height: u64) -> Result<Option<UndoBlock>, StorageError> {
        let tbl = self.txn.open_table(Some(TBL_REORG_UNDO_LOGS))?;
        let raw: Option<Cow<'_, [u8]>> = self.txn.get(&tbl, height.to_be_bytes())?;
        match raw {
            Some(bytes) => Ok(Some(decode_val(&bytes)?)),
            None => Ok(None),
        }
    }

    pub fn table_entry_count(&self, table_name: &str) -> Result<u64, StorageError> {
        let tbl = self.txn.open_table(Some(table_name))?;
        let stat = self.txn.table_stat(&tbl)?;
        Ok(stat.entries() as u64)
    }
}

struct RwTables<'txn> {
    meta: Table<'txn>,
    canon: Table<'txn>,
    h2h: Table<'txn>,
    hbyhash: Table<'txn>,
    utxos: Table<'txn>,
    v0_pk_idx: Table<'txn>,
    undo: Table<'txn>,
    asert: Table<'txn>,
    txidx: Table<'txn>,
}

impl<'txn> RwTables<'txn> {
    fn open(txn: &'txn Transaction<'_, RW, NoWriteMap>) -> Result<Self, StorageError> {
        Ok(Self {
            meta: txn.open_table(Some(TBL_META))?,
            canon: txn.open_table(Some(TBL_CANONICAL_HEADERS))?,
            h2h: txn.open_table(Some(TBL_BLOCK_HASH_TO_HEIGHT))?,
            hbyhash: txn.open_table(Some(TBL_HEADER_BY_HASH))?,
            utxos: txn.open_table(Some(TBL_LIVE_UTXOS))?,
            v0_pk_idx: txn.open_table(Some(TBL_V0_PUBKEY_UTXO_INDEX))?,
            undo: txn.open_table(Some(TBL_REORG_UNDO_LOGS))?,
            asert: txn.open_table(Some(TBL_ASERT_STATE))?,
            txidx: txn.open_table(Some(TBL_TX_INDEX))?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_block_in_txn(
    txn: &Transaction<'_, RW, NoWriteMap>,
    tables: &RwTables<'_>,
    header: &StoredHeader,
    tx_ids: &[Digest],
    spent_names: &[NoteName],
    created_utxos: &[StoredUtxo],
    asert_record: &PuzzleAsertRecord,
    allow_bootstrap_anchor: bool,
) -> Result<UndoBlock, StorageError> {
    // 1. Verify parent linkage & monotonic height against current tip.
    let prev_tip_height = read_u64_meta(txn, &tables.meta, META_TIP_HEIGHT)?;
    let prev_tip_hash = read_digest_meta(txn, &tables.meta, META_TIP_HASH)?;

    if let (Some(prev_h), Some(prev_hash)) = (prev_tip_height, prev_tip_hash) {
        if header.height <= prev_h {
            return Err(StorageError::HeightMismatch {
                expected: prev_h.saturating_add(1),
                actual: header.height,
            });
        }
        if !allow_bootstrap_anchor {
            let expected_h = prev_h.checked_add(1).ok_or(StorageError::HeightMismatch {
                expected: u64::MAX,
                actual: header.height,
            })?;
            if header.height != expected_h {
                return Err(StorageError::HeightMismatch {
                    expected: expected_h,
                    actual: header.height,
                });
            }
            if header.parent != prev_hash {
                return Err(StorageError::ParentMismatch {
                    height: header.height,
                    expected: prev_hash,
                    actual: header.parent,
                });
            }
        }
    } else if header.height != 0 && !allow_bootstrap_anchor {
        return Err(StorageError::HeightMismatch {
            expected: 0,
            actual: header.height,
        });
    }

    // 2. Spend inputs (capture full `StoredUtxo` into `UndoBlock` before deletion!).
    let mut spent_utxos = Vec::with_capacity(spent_names.len());
    for name in spent_names {
        let key = encode_note_name_key(name);
        let raw: Option<Cow<'_, [u8]>> = txn.get(&tables.utxos, key)?;
        let Some(bytes) = raw else {
            return Err(StorageError::MissingUtxo {
                first: name.first,
                last: name.last,
            });
        };
        let utxo: StoredUtxo = decode_val(&bytes)?;
        txn.del(&tables.utxos, key, None)?;
        for pk in v0_indexable_pubkeys(&utxo.note) {
            let idx_key = encode_v0_pubkey_utxo_key(pk, &utxo.name);
            let _ = txn.del(&tables.v0_pk_idx, idx_key, None);
        }
        spent_utxos.push(utxo);
    }

    // 3. Create new UTXOs (coinbase + tx outputs); `TBL_LIVE_UTXOS` is natively prefix-ordered
    //    by `[first (40B) || last (40B)]`, eliminating secondary index write amplification.
    let mut created_names = Vec::with_capacity(created_utxos.len());
    for utxo in created_utxos {
        let key = encode_note_name_key(&utxo.name);
        let val = encode_val(utxo)?;
        match txn.put(&tables.utxos, key, val, WriteFlags::NO_OVERWRITE) {
            Ok(()) => {}
            Err(libmdbx::Error::KeyExist) => {
                return Err(StorageError::DuplicateUtxo {
                    first: utxo.name.first,
                    last: utxo.name.last,
                });
            }
            Err(e) => return Err(StorageError::Mdbx(e)),
        }
        for pk in v0_indexable_pubkeys(&utxo.note) {
            let idx_key = encode_v0_pubkey_utxo_key(pk, &utxo.name);
            txn.put(&tables.v0_pk_idx, idx_key, [], WriteFlags::empty())?;
        }
        created_names.push(utxo.name);
    }

    // 4. Write canonical header, hash->height, header_by_hash, and branch-local ASERT state.
    let h_key = header.height.to_be_bytes();
    let hash_key = header.digest.to_key_bytes();
    let header_bytes = encode_val(header)?;
    txn.put(&tables.canon, h_key, &header_bytes, WriteFlags::empty())?;
    txn.put(&tables.hbyhash, hash_key, &header_bytes, WriteFlags::empty())?;
    txn.put(&tables.h2h, hash_key, h_key, WriteFlags::empty())?;
    let asert_bytes = encode_val(asert_record)?;
    txn.put(&tables.asert, hash_key, asert_bytes, WriteFlags::empty())?;

    // 5. Index transactions (`Archive` mode always; `Pruned` mode keeps within undo window).
    for (i, tx_id) in tx_ids.iter().enumerate() {
        let loc = TxLocation {
            height: header.height,
            tx_index: i as u32,
            block_hash: header.digest,
        };
        let loc_bytes = encode_val(&loc)?;
        txn.put(
            &tables.txidx,
            tx_id.to_key_bytes(),
            loc_bytes,
            WriteFlags::empty(),
        )?;
    }

    // 6. Write UndoBlock for instant O(1) rollback on reorg.
    let undo = UndoBlock {
        height: header.height,
        block_hash: header.digest,
        parent_hash: header.parent,
        created_names,
        spent_utxos,
        tx_ids: tx_ids.to_vec(),
        prev_tip_height,
        prev_tip_hash,
    };
    let undo_bytes = encode_val(&undo)?;
    txn.put(&tables.undo, h_key, undo_bytes, WriteFlags::empty())?;

    // 7. Update tip metadata.
    txn.put(&tables.meta, META_TIP_HEIGHT, h_key, WriteFlags::empty())?;
    txn.put(&tables.meta, META_TIP_HASH, hash_key, WriteFlags::empty())?;

    Ok(undo)
}

/// Prune expired undo logs (and `tx_index` entries in `Pruned` mode) beyond the retention window,
/// executed once per commit or once per committed batch.
fn prune_expired_undo_in_txn(
    txn: &Transaction<'_, RW, NoWriteMap>,
    tables: &RwTables<'_>,
    tip_height: u64,
    mode: &StorageMode,
) -> Result<(), StorageError> {
    if let StorageMode::Pruned {
        keep_undo_blocks, ..
    } = mode
    {
        if let Some(prune_cutoff) = tip_height.checked_sub(*keep_undo_blocks) {
            let mut cursor = txn.cursor(&tables.undo)?;
            let mut to_delete: Vec<(u64, Vec<Digest>)> = Vec::new();
            if let Some((k, v)) = cursor.first::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
                let mut cur_k = k;
                let mut cur_v = v;
                loop {
                    if cur_k.len() == 8 {
                        let h = u64::from_be_bytes([
                            cur_k[0], cur_k[1], cur_k[2], cur_k[3], cur_k[4], cur_k[5], cur_k[6],
                            cur_k[7],
                        ]);
                        if h < prune_cutoff {
                            let old_undo: UndoBlock = decode_val(&cur_v)?;
                            to_delete.push((h, old_undo.tx_ids));
                        } else {
                            break;
                        }
                    }
                    match cursor.next::<Cow<'_, [u8]>, Cow<'_, [u8]>>()? {
                        Some((nk, nv)) => {
                            cur_k = nk;
                            cur_v = nv;
                        }
                        None => break,
                    }
                }
            }
            drop(cursor);
            for (h, old_tx_ids) in to_delete {
                txn.del(&tables.undo, h.to_be_bytes(), None)?;
                for tx_id in old_tx_ids {
                    let _ = txn.del(&tables.txidx, tx_id.to_key_bytes(), None);
                }
            }
            let existing_pruned = read_u64_meta(txn, &tables.meta, META_PRUNED_BELOW)?.unwrap_or(0);
            if prune_cutoff > existing_pruned {
                txn.put(
                    &tables.meta,
                    META_PRUNED_BELOW,
                    prune_cutoff.to_be_bytes(),
                    WriteFlags::empty(),
                )?;
            }
        }
    }
    Ok(())
}

fn revert_to_height_in_txn(
    txn: &Transaction<'_, RW, NoWriteMap>,
    tables: &RwTables<'_>,
    target_height: u64,
) -> Result<Vec<UndoBlock>, StorageError> {
    let Some(mut cur_height) = read_u64_meta(txn, &tables.meta, META_TIP_HEIGHT)? else {
        return Err(StorageError::InvalidReorg("cannot revert empty chain".into()));
    };
    if target_height > cur_height {
        return Err(StorageError::InvalidReorg(format!(
            "target height {target_height} > current tip {cur_height}"
        )));
    }
    if target_height == cur_height {
        return Ok(Vec::new());
    }

    let mut reverted = Vec::new();
    let mut final_tip_height = Some(cur_height);
    let mut final_tip_hash = read_digest_meta(txn, &tables.meta, META_TIP_HASH)?;

    while cur_height > target_height {
        let h_key = cur_height.to_be_bytes();
        let raw_undo: Option<Cow<'_, [u8]>> = txn.get(&tables.undo, h_key)?;
        let Some(undo_bytes) = raw_undo else {
            return Err(StorageError::InvalidReorg(format!(
                "missing undo log at height {cur_height} (exceeds pruned undo horizon)"
            )));
        };
        let undo: UndoBlock = decode_val(&undo_bytes)?;
        if undo.height != cur_height {
            return Err(StorageError::InvalidReorg(format!(
                "corrupt undo height at {cur_height}: record claims height {}",
                undo.height
            )));
        }
        if final_tip_hash != Some(undo.block_hash) {
            return Err(StorageError::InvalidReorg(format!(
                "undo hash mismatch at height {cur_height}: expected {final_tip_hash:?}, got {}",
                undo.block_hash
            )));
        }

        // Remove UTXOs created by this block (and any `TBL_V0_PUBKEY_UTXO_INDEX` entries).
        for name in &undo.created_names {
            let key = encode_note_name_key(name);
            if let Some(raw) = txn.get::<Cow<'_, [u8]>>(&tables.utxos, key)? {
                let created_utxo: StoredUtxo = decode_val(&raw)?;
                for pk in v0_indexable_pubkeys(&created_utxo.note) {
                    let idx_key = encode_v0_pubkey_utxo_key(pk, &created_utxo.name);
                    let _ = txn.del(&tables.v0_pk_idx, idx_key, None);
                }
            }
            let _ = txn.del(&tables.utxos, key, None);
        }

        // Restore UTXOs spent by this block (and re-index any restored v0 notes).
        for utxo in &undo.spent_utxos {
            let key = encode_note_name_key(&utxo.name);
            let val = encode_val(utxo)?;
            txn.put(&tables.utxos, key, val, WriteFlags::empty())?;
            for pk in v0_indexable_pubkeys(&utxo.note) {
                let idx_key = encode_v0_pubkey_utxo_key(pk, &utxo.name);
                txn.put(&tables.v0_pk_idx, idx_key, [], WriteFlags::empty())?;
            }
        }

        // Clean canonical header, hash->height, header-by-hash, ASERT state, tx_index, and undo log.
        let hash_key = undo.block_hash.to_key_bytes();
        let _ = txn.del(&tables.canon, h_key, None);
        let _ = txn.del(&tables.h2h, hash_key, None);
        let _ = txn.del(&tables.hbyhash, hash_key, None);
        let _ = txn.del(&tables.asert, hash_key, None);
        for tx_id in &undo.tx_ids {
            let _ = txn.del(&tables.txidx, tx_id.to_key_bytes(), None);
        }
        let _ = txn.del(&tables.undo, h_key, None);

        final_tip_height = undo.prev_tip_height;
        final_tip_hash = undo.prev_tip_hash;
        reverted.push(undo);

        match final_tip_height {
            Some(prev_h) => {
                if prev_h >= cur_height {
                    return Err(StorageError::InvalidReorg(format!(
                        "non-decreasing undo height chain: prev {prev_h} >= cur {cur_height}"
                    )));
                }
                cur_height = prev_h;
            }
            None => break,
        }
    }

    // Never silently wipe a bootstrap-anchored store or overshoot a sparse anchor jump.
    if final_tip_height != Some(target_height) {
        return Err(StorageError::InvalidReorg(format!(
            "cannot revert to height {target_height}: undo chain ended at {final_tip_height:?}"
        )));
    }

    match (final_tip_height, final_tip_hash) {
        (Some(h), Some(hash)) => {
            txn.put(
                &tables.meta,
                META_TIP_HEIGHT,
                h.to_be_bytes(),
                WriteFlags::empty(),
            )?;
            txn.put(
                &tables.meta,
                META_TIP_HASH,
                hash.to_key_bytes(),
                WriteFlags::empty(),
            )?;
        }
        _ => {
            let _ = txn.del(&tables.meta, META_TIP_HEIGHT, None);
            let _ = txn.del(&tables.meta, META_TIP_HASH, None);
        }
    }

    Ok(reverted)
}

fn read_u64_meta<K: libmdbx::TransactionKind>(
    txn: &Transaction<'_, K, NoWriteMap>,
    table: &libmdbx::Table<'_>,
    key: &[u8],
) -> Result<Option<u64>, StorageError> {
    let raw: Option<Cow<'_, [u8]>> = txn.get(table, key)?;
    match raw {
        Some(bytes) if bytes.len() == 8 => Ok(Some(u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))),
        Some(_) => Err(StorageError::CorruptSegment {
            segment: TBL_META,
            reason: "corrupt u64 meta entry".into(),
        }),
        None => Ok(None),
    }
}

fn read_digest_meta<K: libmdbx::TransactionKind>(
    txn: &Transaction<'_, K, NoWriteMap>,
    table: &libmdbx::Table<'_>,
    key: &[u8],
) -> Result<Option<Digest>, StorageError> {
    let raw: Option<Cow<'_, [u8]>> = txn.get(table, key)?;
    match raw {
        Some(bytes) if bytes.len() == 40 => {
            let mut arr = [0u8; 40];
            arr.copy_from_slice(&bytes);
            let d = Digest::from_key_bytes(&arr).map_err(|e| StorageError::CorruptSegment {
                segment: TBL_META,
                reason: format!("corrupt digest meta entry: {e}"),
            })?;
            Ok(Some(d))
        }
        Some(_) => Err(StorageError::CorruptSegment {
            segment: TBL_META,
            reason: "corrupt 40B digest meta entry".into(),
        }),
        None => Ok(None),
    }
}
