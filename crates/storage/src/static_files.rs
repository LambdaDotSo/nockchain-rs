//! Tier-2 Cold Immutable History: append-only Zstd-compressed `StaticFiles` with
//! fixed-width `.idx` random-access offset tables, CRC32 integrity verification, and
//! crash-atomic generation manifests.
//!
//! Layout inside `<data_dir>/static_files/`:
//! - Legacy / generation 0: `<name>.seg` + `<name>.idx`
//! - Compacted / rewritten generation `g >= 1`: `<name>.<g>.seg` + `<name>.<g>.idx`
//! - Atomic generation pointer: `<name>.manifest` (36-byte fixed little-endian record with CRC32)
//!
//! Segments:
//! - `headers`: Zstd-compressed canonical page jams
//! - `txs`:     Zstd-compressed bincode `Vec<(Digest, Vec<u8>)>` tx payloads
//! - `proofs`:  Zstd-compressed PoW proof jams (prunable in Pruned mode)
//!
//! Every `.idx` entry is a fixed 24-byte little-endian record indexed directly by `height`:
//! `[offset: u64][comp_len: u32][raw_len: u32][crc32: u32][flags: u32]`
//!
//! Every `.seg` record starts with a 24-byte header:
//! `[magic: 4B "NKSG"][height: u64][raw_len: u32][comp_len: u32][crc32_raw: u32][zstd bytes...]`
//!
//! Random lookup by height requires exactly ONE `.idx` seek (24 bytes) + ONE `.seg` read.
//! Compaction and out-of-order truncation write a fresh `(gen + 1)` `.seg`/`.idx` pair,
//! `sync_all()` both files, atomically swap `<name>.manifest` via temp-file + `sync_all()` +
//! `fs::rename` + directory `fsync`, and only then unlink the superseded generation files.

use std::cell::RefCell;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use parking_lot::RwLock;

use crate::error::StorageError;

const SEG_MAGIC: [u8; 4] = *b"NKSG";
const RECORD_HEADER_LEN: usize = 24;
const INDEX_ENTRY_LEN: usize = 24;
const FLAG_PRESENT: u32 = 1;
const FLAG_PRUNED: u32 = 2;

const MANIFEST_MAGIC: [u8; 4] = *b"NKMF";
const MANIFEST_VERSION: u32 = 1;
const MANIFEST_LEN: usize = 36;

/// Maximum uncompressed payload accepted from disk on read (64 MiB defensive cap).
const MAX_DECOMPRESS_BYTES: usize = 64 * 1024 * 1024;
/// Maximum compressed payload accepted from disk (strictly above `ZSTD_compressBound(64 MiB)`).
const MAX_COMP_BYTES: usize = MAX_DECOMPRESS_BYTES + (MAX_DECOMPRESS_BYTES / 64) + 1024;

thread_local! {
    static ZSTD_COMPRESSOR: RefCell<Option<(i32, zstd::bulk::Compressor<'static>)>> =
        const { RefCell::new(None) };
    static ZSTD_DECOMPRESSOR: RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { RefCell::new(None) };
}

fn zstd_compress_pooled(payload: &[u8], level: i32) -> std::io::Result<Vec<u8>> {
    ZSTD_COMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_init = match slot.as_ref() {
            Some((cached_level, _)) => *cached_level != level,
            None => true,
        };
        if needs_init {
            *slot = Some((level, zstd::bulk::Compressor::new(level)?));
        }
        match slot.as_mut() {
            Some((_, comp)) => comp.compress(payload),
            None => zstd::bulk::compress(payload, level),
        }
    })
}

fn zstd_decompress_pooled(compressed: &[u8], capacity: usize) -> std::io::Result<Vec<u8>> {
    ZSTD_DECOMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(zstd::bulk::Decompressor::new()?);
        }
        match slot.as_mut() {
            Some(decomp) => decomp.decompress(compressed, capacity),
            None => zstd::bulk::decompress(compressed, capacity),
        }
    })
}

#[cfg(test)]
thread_local! {
    /// Countdown for fault injection in `sync_dir`: `0` = off, `1` = fail next call, `k > 1` = decrement.
    static FAIL_SYNC_DIR_COUNTDOWN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn check_injected_sync_dir_fault() -> Result<(), StorageError> {
    let should_fail = FAIL_SYNC_DIR_COUNTDOWN.with(|c| {
        let v = c.get();
        if v == 0 {
            false
        } else {
            c.set(v - 1);
            v == 1
        }
    });
    if should_fail {
        return Err(StorageError::Io(std::io::Error::other(
            "injected sync_dir failure after manifest rename",
        )));
    }
    Ok(())
}

/// Durably fsync a directory entry table (ensuring `rename` / `unlink` / file creation persist).
#[cfg(unix)]
pub(crate) fn sync_dir(dir: &Path) -> Result<(), StorageError> {
    #[cfg(test)]
    check_injected_sync_dir_fault()?;
    let f = File::open(dir)?;
    f.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn sync_dir(_dir: &Path) -> Result<(), StorageError> {
    #[cfg(test)]
    check_injected_sync_dir_fault()?;
    Ok(())
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct SegmentManifest {
    generation: u64,
    seg_len: u64,
    idx_len: u64,
}

impl SegmentManifest {
    fn to_bytes(self) -> [u8; MANIFEST_LEN] {
        let mut buf = [0u8; MANIFEST_LEN];
        buf[0..4].copy_from_slice(&MANIFEST_MAGIC);
        buf[4..8].copy_from_slice(&MANIFEST_VERSION.to_le_bytes());
        buf[8..16].copy_from_slice(&self.generation.to_le_bytes());
        buf[16..24].copy_from_slice(&self.seg_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.idx_len.to_le_bytes());
        let crc = crc32fast::hash(&buf[0..32]);
        buf[32..36].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    fn from_bytes(segment: &'static str, bytes: &[u8]) -> Result<Self, StorageError> {
        if bytes.len() != MANIFEST_LEN {
            return Err(StorageError::CorruptSegment {
                segment,
                reason: format!(
                    "manifest length {} != expected {MANIFEST_LEN}",
                    bytes.len()
                ),
            });
        }
        if bytes[0..4] != MANIFEST_MAGIC {
            return Err(StorageError::CorruptSegment {
                segment,
                reason: "invalid manifest magic".into(),
            });
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != MANIFEST_VERSION {
            return Err(StorageError::CorruptSegment {
                segment,
                reason: format!("unsupported manifest version {version}"),
            });
        }
        let expected_crc = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let actual_crc = crc32fast::hash(&bytes[0..32]);
        if actual_crc != expected_crc {
            return Err(StorageError::CorruptSegment {
                segment,
                reason: format!(
                    "manifest CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
                ),
            });
        }
        let generation = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let seg_len = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let idx_len = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        if !idx_len.is_multiple_of(INDEX_ENTRY_LEN as u64) {
            return Err(StorageError::CorruptSegment {
                segment,
                reason: format!("manifest idx_len {idx_len} not aligned to {INDEX_ENTRY_LEN}"),
            });
        }
        Ok(Self {
            generation,
            seg_len,
            idx_len,
        })
    }
}

fn seg_file_name(name: &str, generation: u64) -> String {
    if generation == 0 {
        format!("{name}.seg")
    } else {
        format!("{name}.{generation}.seg")
    }
}

fn idx_file_name(name: &str, generation: u64) -> String {
    if generation == 0 {
        format!("{name}.idx")
    } else {
        format!("{name}.{generation}.idx")
    }
}

fn seg_path_for_gen(dir: &Path, name: &str, generation: u64) -> PathBuf {
    dir.join(seg_file_name(name, generation))
}

fn idx_path_for_gen(dir: &Path, name: &str, generation: u64) -> PathBuf {
    dir.join(idx_file_name(name, generation))
}

fn manifest_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.manifest"))
}

fn manifest_tmp_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.manifest.tmp"))
}

/// Atomically swap `<name>.manifest` via temp-file + `sync_all` + `fs::rename` + `sync_dir`.
/// Returns `Ok(true)` if the rename succeeded (and `sync_dir` succeeded), or `Err((renamed, err))`
/// so callers know whether the new manifest is already visible on disk.
fn write_manifest_atomic(
    dir: &Path,
    name: &'static str,
    manifest: SegmentManifest,
) -> Result<(), (bool, StorageError)> {
    let m_path = manifest_path(dir, name);
    let tmp_path = manifest_tmp_path(dir, name);

    let write_res: Result<(), StorageError> = (|| {
        let mut tmp = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        tmp.write_all(&manifest.to_bytes())?;
        tmp.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err((false, err));
    }

    if let Err(err) = fs::rename(&tmp_path, &m_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err((false, StorageError::Io(err)));
    }

    if let Err(err) = sync_dir(dir) {
        return Err((true, err));
    }

    Ok(())
}

/// Remove any leftover `.tmp`, legacy `.compact`, or non-active generation files for `name`.
fn cleanup_obsolete_segment_files(
    dir: &Path,
    name: &'static str,
    active_gen: u64,
) -> Result<(), StorageError> {
    let active_seg = seg_file_name(name, active_gen);
    let active_idx = idx_file_name(name, active_gen);
    let prefix = format!("{name}.");
    let mut removed_any = false;

    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let os_name = entry.file_name();
        let Some(file_name) = os_name.to_str() else {
            continue;
        };
        let Some(rest) = file_name.strip_prefix(&prefix) else {
            continue;
        };
        if file_name == active_seg || file_name == active_idx || rest == "manifest" {
            continue;
        }
        let is_obsolete = rest == "manifest.tmp"
            || rest.ends_with(".tmp")
            || rest.ends_with(".compact")
            || rest == "seg"
            || rest == "idx"
            || rest.split_once('.').is_some_and(|(gen_part, ext)| {
                (ext == "seg" || ext == "idx")
                    && !gen_part.is_empty()
                    && gen_part.bytes().all(|b| b.is_ascii_digit())
            });
        if is_obsolete {
            match fs::remove_file(entry.path()) {
                Ok(()) => {
                    removed_any = true;
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::warn!(
                        segment = name,
                        file = file_name,
                        error = %err,
                        "failed to clean up obsolete static segment file"
                    );
                }
            }
        }
    }

    if removed_any {
        sync_dir(dir)?;
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
struct IndexEntry {
    offset: u64,
    comp_len: u32,
    raw_len: u32,
    crc32: u32,
    flags: u32,
}

impl IndexEntry {
    fn to_bytes(self) -> [u8; INDEX_ENTRY_LEN] {
        let mut buf = [0u8; INDEX_ENTRY_LEN];
        buf[0..8].copy_from_slice(&self.offset.to_le_bytes());
        buf[8..12].copy_from_slice(&self.comp_len.to_le_bytes());
        buf[12..16].copy_from_slice(&self.raw_len.to_le_bytes());
        buf[16..20].copy_from_slice(&self.crc32.to_le_bytes());
        buf[20..24].copy_from_slice(&self.flags.to_le_bytes());
        buf
    }

    fn from_bytes(buf: &[u8; INDEX_ENTRY_LEN]) -> Self {
        let offset = u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        let comp_len = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let raw_len = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let crc32 = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let flags = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        Self {
            offset,
            comp_len,
            raw_len,
            crc32,
            flags,
        }
    }

    fn is_present(self) -> bool {
        (self.flags & FLAG_PRESENT) != 0 && (self.flags & FLAG_PRUNED) == 0
    }
}

/// Statistics for one static-file segment.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SegmentStats {
    pub seg_bytes: u64,
    pub idx_bytes: u64,
    pub raw_bytes: u64,
    pub comp_bytes: u64,
    pub entries_present: u64,
}

struct SegmentInner {
    seg: File,
    idx: File,
    generation: u64,
    manifest: Option<SegmentManifest>,
    seg_len: u64,
    /// Number of index slots currently present (slots `0..entry_count`).
    entry_count: u64,
    raw_bytes_total: u64,
    comp_bytes_total: u64,
    entries_present: u64,
    /// True iff every present entry `h1 < h2` satisfies `end(h1) <= offset(h2)`.
    /// Enables O(reorg_depth) in-place truncation without scanning `0..entry_count`.
    offsets_monotonic: bool,
}

enum RewriteMode {
    /// Keep `[cutoff..entry_count)` and mark `< cutoff` as pruned/empty (preserves `entry_count`).
    PruneBelow { cutoff: u64 },
    /// Keep `[0..keep_height)` and drop `>= keep_height` (`new_entry_count = keep_height`).
    TruncateFrom { keep_height: u64 },
}

/// A single Zstd-compressed append-only static segment (`<name>.seg` + `<name>.idx` or
/// manifest-versioned `<name>.<gen>.seg` + `<name>.<gen>.idx`).
pub struct StaticSegment {
    name: &'static str,
    dir: PathBuf,
    zstd_level: i32,
    inner: RwLock<SegmentInner>,
}

impl StaticSegment {
    pub fn open(
        dir: &Path,
        name: &'static str,
        zstd_level: i32,
    ) -> Result<Self, StorageError> {
        fs::create_dir_all(dir)?;

        let m_path = manifest_path(dir, name);
        let manifest = if m_path.try_exists()? {
            let bytes = fs::read(&m_path)?;
            Some(SegmentManifest::from_bytes(name, &bytes)?)
        } else {
            None
        };

        let active_gen = manifest.map_or(0, |m| m.generation);
        let seg_path = seg_path_for_gen(dir, name, active_gen);
        let idx_path = idx_path_for_gen(dir, name, active_gen);

        let (seg, mut idx) = if manifest.is_some() {
            if !seg_path.try_exists()? || !idx_path.try_exists()? {
                return Err(StorageError::CorruptSegment {
                    segment: name,
                    reason: format!(
                        "manifest points to generation {active_gen} but segment/index files are missing"
                    ),
                });
            }
            let seg = OpenOptions::new().read(true).write(true).open(&seg_path)?;
            let idx = OpenOptions::new().read(true).write(true).open(&idx_path)?;
            (seg, idx)
        } else {
            let created_new = !seg_path.try_exists()? || !idx_path.try_exists()?;
            let seg = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&seg_path)?;
            let idx = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&idx_path)?;
            if created_new {
                sync_dir(dir)?;
            }
            (seg, idx)
        };

        let seg_len = seg.metadata()?.len();
        let idx_len = idx.metadata()?.len();

        if let Some(m) = manifest {
            if seg_len < m.seg_len {
                return Err(StorageError::CorruptSegment {
                    segment: name,
                    reason: format!(
                        "generation {active_gen} seg length {seg_len} < manifest seg_len {}",
                        m.seg_len
                    ),
                });
            }
            if idx_len < m.idx_len {
                return Err(StorageError::CorruptSegment {
                    segment: name,
                    reason: format!(
                        "generation {active_gen} idx length {idx_len} < manifest idx_len {}",
                        m.idx_len
                    ),
                });
            }
        }

        // Trim any partial trailing index entry caused by an unclean shutdown.
        let aligned_idx_len = idx_len - (idx_len % INDEX_ENTRY_LEN as u64);
        if aligned_idx_len != idx_len {
            idx.set_len(aligned_idx_len)?;
        }

        // Scan `.idx` via a 64 KiB buffered reader to compute accounting stats, verify offset
        // monotonicity, and reconcile against `seg_len`.
        let mut raw_bytes_total = 0u64;
        let mut comp_bytes_total = 0u64;
        let mut entries_present = 0u64;
        let mut max_valid_seg_end = 0u64;
        let mut valid_slots = 0u64;
        let mut offsets_monotonic = true;

        let total_slots = aligned_idx_len / INDEX_ENTRY_LEN as u64;
        idx.seek(SeekFrom::Start(0))?;
        {
            let mut reader = BufReader::with_capacity(64 * 1024, &idx);
            let mut buf = [0u8; INDEX_ENTRY_LEN];
            for slot in 0..total_slots {
                reader.read_exact(&mut buf)?;
                let entry = IndexEntry::from_bytes(&buf);
                if entry.is_present() {
                    let end = entry
                        .offset
                        .saturating_add(RECORD_HEADER_LEN as u64)
                        .saturating_add(entry.comp_len as u64);
                    if end > seg_len {
                        // Truncated segment tail: drop this and any subsequent index slots.
                        break;
                    }
                    if entry.offset < max_valid_seg_end {
                        offsets_monotonic = false;
                    }
                    if end > max_valid_seg_end {
                        max_valid_seg_end = end;
                    }
                    raw_bytes_total = raw_bytes_total.saturating_add(entry.raw_len as u64);
                    comp_bytes_total = comp_bytes_total.saturating_add(entry.comp_len as u64);
                    entries_present = entries_present.saturating_add(1);
                }
                valid_slots = slot + 1;
            }
        }

        let valid_idx_len = valid_slots * INDEX_ENTRY_LEN as u64;
        if let Some(m) = manifest {
            if valid_idx_len < m.idx_len {
                return Err(StorageError::CorruptSegment {
                    segment: name,
                    reason: format!(
                        "generation {active_gen} valid idx length {valid_idx_len} < manifest idx_len {}",
                        m.idx_len
                    ),
                });
            }
        }

        if valid_slots < total_slots {
            idx.set_len(valid_idx_len)?;
        }
        let min_seg_len = manifest.map_or(0, |m| m.seg_len);
        let target_seg_len = max_valid_seg_end.max(min_seg_len);
        let final_seg_len = if target_seg_len < seg_len {
            seg.set_len(target_seg_len)?;
            target_seg_len
        } else {
            seg_len
        };

        // Clean up any leftover `.tmp`, legacy `.compact`, or non-active generation files
        // from an interrupted compaction or out-of-order truncation.
        cleanup_obsolete_segment_files(dir, name, active_gen)?;

        Ok(Self {
            name,
            dir: dir.to_path_buf(),
            zstd_level,
            inner: RwLock::new(SegmentInner {
                seg,
                idx,
                generation: active_gen,
                manifest,
                seg_len: final_seg_len,
                entry_count: valid_slots,
                raw_bytes_total,
                comp_bytes_total,
                entries_present,
                offsets_monotonic,
            }),
        })
    }

    /// Active generation number (`0` for legacy/uncompacted `<name>.{seg,idx}`, `>= 1` after
    /// manifest-swapped compaction or out-of-order truncation).
    pub fn active_generation(&self) -> u64 {
        self.inner.read().generation
    }

    /// Compute CRC32 and Zstd compression lock-free (safe to run across Rayon worker threads
    /// BEFORE taking `write_lock` / segment lock).
    pub fn prepare_record(
        &self,
        height: u64,
        payload: &[u8],
    ) -> Result<PrecompressedRecord, StorageError> {
        let _ = height
            .checked_add(1)
            .ok_or_else(|| StorageError::CorruptSegment {
                segment: self.name,
                reason: "height overflow".into(),
            })?;
        let _ = height
            .checked_mul(INDEX_ENTRY_LEN as u64)
            .ok_or_else(|| StorageError::CorruptSegment {
                segment: self.name,
                reason: "index offset overflow".into(),
            })?;
        let raw_len = u32::try_from(payload.len()).map_err(|_| StorageError::CorruptSegment {
            segment: self.name,
            reason: format!("payload length {} exceeds u32::MAX", payload.len()),
        })?;
        let crc32 = crc32fast::hash(payload);
        let compressed = zstd_compress_pooled(payload, self.zstd_level).map_err(|e| {
            StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("zstd compress failed: {e}"),
            }
        })?;
        let comp_len =
            u32::try_from(compressed.len()).map_err(|_| StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("compressed length {} exceeds u32::MAX", compressed.len()),
            })?;
        Ok(PrecompressedRecord {
            height,
            raw_len,
            comp_len,
            crc32,
            compressed,
        })
    }

    /// Write/append payload at `height`. Sparse gaps (e.g., fixture bootstrap heights) are
    /// zero-filled in `.idx` (absent entries cost 24 bytes in `.idx` and 0 bytes in `.seg`).
    pub fn put(&self, height: u64, payload: &[u8]) -> Result<(), StorageError> {
        let rec = self.prepare_record(height, payload)?;
        self.put_precompressed_batch(&[rec])
    }

    /// Append a batch of pre-compressed records (ordered by ascending `height`) under ONE single
    /// write lock acquisition, coalescing `.seg` and contiguous `.idx` writes into single syscalls
    /// while rolling back BOTH `.seg` and `.idx` on any partial I/O failure.
    pub fn put_precompressed_batch(
        &self,
        records: &[PrecompressedRecord],
    ) -> Result<(), StorageError> {
        if records.is_empty() {
            return Ok(());
        }
        let mut total_seg_bytes: usize = 0;
        let mut prev_h: Option<u64> = None;
        for rec in records {
            if let Some(ph) = prev_h {
                if rec.height <= ph {
                    return Err(StorageError::CorruptSegment {
                        segment: self.name,
                        reason: format!(
                            "batch heights not strictly ascending ({ph} -> {})",
                            rec.height
                        ),
                    });
                }
            }
            prev_h = Some(rec.height);
            let _ = rec
                .height
                .checked_add(1)
                .ok_or_else(|| StorageError::CorruptSegment {
                    segment: self.name,
                    reason: "height overflow".into(),
                })?;
            let _ = rec
                .height
                .checked_mul(INDEX_ENTRY_LEN as u64)
                .ok_or_else(|| StorageError::CorruptSegment {
                    segment: self.name,
                    reason: "index offset overflow".into(),
                })?;
            if rec.compressed.len() != rec.comp_len as usize {
                return Err(StorageError::CorruptSegment {
                    segment: self.name,
                    reason: "precompressed length mismatch".into(),
                });
            }
            total_seg_bytes = total_seg_bytes
                .checked_add(RECORD_HEADER_LEN)
                .and_then(|v| v.checked_add(rec.compressed.len()))
                .ok_or_else(|| StorageError::CorruptSegment {
                    segment: self.name,
                    reason: "batch segment buffer size overflow".into(),
                })?;
        }

        let mut g = self.inner.write();
        let start_seg_len = g.seg_len;
        let start_entry_count = g.entry_count;
        let new_seg_len = start_seg_len
            .checked_add(total_seg_bytes as u64)
            .ok_or_else(|| StorageError::CorruptSegment {
                segment: self.name,
                reason: "segment offset overflow".into(),
            })?;

        let mut seg_buf = Vec::with_capacity(total_seg_bytes);
        let mut entries = Vec::with_capacity(records.len());
        let mut cur_offset = start_seg_len;
        let mut contiguous_append = records[0].height >= start_entry_count;
        for (i, rec) in records.iter().enumerate() {
            if i > 0 && rec.height != records[i - 1].height.saturating_add(1) {
                contiguous_append = false;
            }
            let mut hdr = [0u8; RECORD_HEADER_LEN];
            hdr[0..4].copy_from_slice(&SEG_MAGIC);
            hdr[4..12].copy_from_slice(&rec.height.to_le_bytes());
            hdr[12..16].copy_from_slice(&rec.raw_len.to_le_bytes());
            hdr[16..20].copy_from_slice(&rec.comp_len.to_le_bytes());
            hdr[20..24].copy_from_slice(&rec.crc32.to_le_bytes());
            seg_buf.extend_from_slice(&hdr);
            seg_buf.extend_from_slice(&rec.compressed);
            entries.push(IndexEntry {
                offset: cur_offset,
                comp_len: rec.comp_len,
                raw_len: rec.raw_len,
                crc32: rec.crc32,
                flags: FLAG_PRESENT,
            });
            cur_offset += RECORD_HEADER_LEN as u64 + rec.comp_len as u64;
        }

        let mut replaced_slots: Vec<(u64, IndexEntry)> = Vec::new();
        if records[0].height < start_entry_count {
            for rec in records {
                if rec.height < start_entry_count {
                    let old = read_idx_slot(&mut g.idx, rec.height)?;
                    replaced_slots.push((rec.height, old));
                }
            }
        }

        // 1. Write entire `.seg` payload; truncate back to `start_seg_len` on any error.
        if let Err(err) = (|| -> std::io::Result<()> {
            g.seg.seek(SeekFrom::Start(start_seg_len))?;
            g.seg.write_all(&seg_buf)
        })() {
            let _ = g.seg.set_len(start_seg_len);
            return Err(StorageError::Io(err));
        }

        // 2. Write `.idx` slots; roll back BOTH `.seg` and `.idx` on any error.
        let idx_res: std::io::Result<()> = if contiguous_append {
            let mut idx_buf = Vec::with_capacity(entries.len() * INDEX_ENTRY_LEN);
            for e in &entries {
                idx_buf.extend_from_slice(&e.to_bytes());
            }
            let first_idx_off = records[0].height * INDEX_ENTRY_LEN as u64;
            g.idx.seek(SeekFrom::Start(first_idx_off))?;
            g.idx.write_all(&idx_buf)
        } else {
            let mut res = Ok(());
            for (rec, e) in records.iter().zip(entries.iter()) {
                let off = rec.height * INDEX_ENTRY_LEN as u64;
                if let Err(err) = g
                    .idx
                    .seek(SeekFrom::Start(off))
                    .and_then(|_| g.idx.write_all(&e.to_bytes()))
                {
                    res = Err(err);
                    break;
                }
            }
            res
        };

        if let Err(err) = idx_res {
            let _ = g.seg.set_len(start_seg_len);
            for (h, old) in &replaced_slots {
                let off = *h * INDEX_ENTRY_LEN as u64;
                let _ = g
                    .idx
                    .seek(SeekFrom::Start(off))
                    .and_then(|_| g.idx.write_all(&old.to_bytes()));
            }
            let _ = g.idx.set_len(start_entry_count * INDEX_ENTRY_LEN as u64);
            return Err(StorageError::Io(err));
        }

        // 3. Commit in-memory segment stats only after both `.seg` and `.idx` writes succeeded.
        for (_, old) in &replaced_slots {
            if old.is_present() {
                g.raw_bytes_total = g.raw_bytes_total.saturating_sub(old.raw_len as u64);
                g.comp_bytes_total = g.comp_bytes_total.saturating_sub(old.comp_len as u64);
                g.entries_present = g.entries_present.saturating_sub(1);
            }
        }
        if records[0].height < start_entry_count {
            g.offsets_monotonic = false;
        }
        g.seg_len = new_seg_len;
        if let Some(last) = records.last() {
            let next_ec = last.height + 1;
            if next_ec > g.entry_count {
                g.entry_count = next_ec;
            }
        }
        for rec in records {
            g.raw_bytes_total = g.raw_bytes_total.saturating_add(rec.raw_len as u64);
            g.comp_bytes_total = g.comp_bytes_total.saturating_add(rec.comp_len as u64);
            g.entries_present = g.entries_present.saturating_add(1);
        }
        Ok(())
    }

    fn checked_record_bounds(
        &self,
        height: u64,
        entry: IndexEntry,
        seg_len: u64,
    ) -> Result<u64, StorageError> {
        let payload_offset = entry
            .offset
            .checked_add(RECORD_HEADER_LEN as u64)
            .ok_or_else(|| StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("record offset overflow at height {height}"),
            })?;
        let record_end = payload_offset
            .checked_add(entry.comp_len as u64)
            .ok_or_else(|| StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("record end overflow at height {height}"),
            })?;
        if record_end > seg_len {
            return Err(StorageError::CorruptSegment {
                segment: self.name,
                reason: format!(
                    "record end {record_end} past segment EOF {seg_len} at height {height}"
                ),
            });
        }
        Ok(payload_offset)
    }

    fn validate_record_header(
        &self,
        height: u64,
        entry: IndexEntry,
        hdr: &[u8; RECORD_HEADER_LEN],
    ) -> Result<(), StorageError> {
        if hdr[0..4] != SEG_MAGIC {
            return Err(StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("bad magic at height {height}"),
            });
        }
        let rec_height = u64::from_le_bytes([
            hdr[4], hdr[5], hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11],
        ]);
        let rec_raw_len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let rec_comp_len = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let rec_crc32 = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
        if rec_height != height
            || rec_raw_len != entry.raw_len
            || rec_comp_len != entry.comp_len
            || rec_crc32 != entry.crc32
        {
            return Err(StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("segment header does not match index at height {height}"),
            });
        }
        Ok(())
    }

    /// O(1) random-access read by height with Zstd decompression and CRC32 verification.
    ///
    /// On Unix, performs positional `pread` (`FileExt::read_exact_at`) under a shared
    /// `self.inner.read()` guard so concurrent readers run in parallel with zero lock
    /// serialization, then decompresses and verifies CRC32 outside the lock.
    pub fn get(&self, height: u64) -> Result<Option<Vec<u8>>, StorageError> {
        #[cfg(unix)]
        let (entry, record_buf) = {
            let g = self.inner.read();
            if height >= g.entry_count {
                return Ok(None);
            }
            let entry = read_idx_slot_at(&g.idx, self.name, height)?;
            if !entry.is_present() {
                return Ok(None);
            }
            let _payload_offset = self.checked_record_bounds(height, entry, g.seg_len)?;

            let expected_raw = entry.raw_len as usize;
            if expected_raw > MAX_DECOMPRESS_BYTES {
                return Err(StorageError::CorruptSegment {
                    segment: self.name,
                    reason: format!("raw length {expected_raw} exceeds {MAX_DECOMPRESS_BYTES}"),
                });
            }
            // Bound `comp_len` strictly above `ZSTD_compressBound(MAX_DECOMPRESS_BYTES)` before
            // allocating the single-`pread` buffer so corrupt `.idx` entries cannot OOM.
            let comp_len = entry.comp_len as usize;
            if comp_len > MAX_COMP_BYTES {
                return Err(StorageError::CorruptSegment {
                    segment: self.name,
                    reason: format!("compressed length {comp_len} exceeds {MAX_COMP_BYTES}"),
                });
            }

            // Single positional `pread` fetching the 24-byte header + compressed payload.
            let total_len = RECORD_HEADER_LEN.saturating_add(comp_len);
            let mut record_buf = vec![0u8; total_len];
            g.seg.read_exact_at(&mut record_buf, entry.offset)?;
            let mut hdr = [0u8; RECORD_HEADER_LEN];
            hdr.copy_from_slice(&record_buf[..RECORD_HEADER_LEN]);
            self.validate_record_header(height, entry, &hdr)?;
            (entry, record_buf)
        };
        #[cfg(unix)]
        let compressed = &record_buf[RECORD_HEADER_LEN..];

        #[cfg(not(unix))]
        let (entry, compressed) = {
            // Platforms without positional `pread`: hold write lock briefly only for seek+read,
            // then decompress and verify CRC32 completely outside the lock.
            let mut g = self.inner.write();
            if height >= g.entry_count {
                return Ok(None);
            }
            let entry = read_idx_slot(&mut g.idx, height)?;
            if !entry.is_present() {
                return Ok(None);
            }
            let _payload_offset = self.checked_record_bounds(height, entry, g.seg_len)?;

            let mut hdr = [0u8; RECORD_HEADER_LEN];
            g.seg.seek(SeekFrom::Start(entry.offset))?;
            g.seg.read_exact(&mut hdr)?;
            self.validate_record_header(height, entry, &hdr)?;

            let expected_raw = entry.raw_len as usize;
            if expected_raw > MAX_DECOMPRESS_BYTES {
                return Err(StorageError::CorruptSegment {
                    segment: self.name,
                    reason: format!("raw length {expected_raw} exceeds {MAX_DECOMPRESS_BYTES}"),
                });
            }

            if entry.comp_len as usize > MAX_COMP_BYTES {
                return Err(StorageError::CorruptSegment {
                    segment: self.name,
                    reason: format!(
                        "compressed length {} exceeds {MAX_COMP_BYTES}",
                        entry.comp_len
                    ),
                });
            }
            let mut compressed = vec![0u8; entry.comp_len as usize];
            g.seg.read_exact(&mut compressed)?;
            (entry, compressed)
        };

        let expected_raw = entry.raw_len as usize;
        #[cfg(unix)]
        let comp_slice: &[u8] = compressed;
        #[cfg(not(unix))]
        let comp_slice: &[u8] = &compressed;
        let raw = zstd_decompress_pooled(comp_slice, expected_raw.max(1)).map_err(|e| {
            StorageError::CorruptSegment {
                segment: self.name,
                reason: format!("zstd decompress failed at height {height}: {e}"),
            }
        })?;
        if raw.len() != expected_raw {
            return Err(StorageError::CorruptSegment {
                segment: self.name,
                reason: format!(
                    "decompressed len {} != header raw_len {} at height {height}",
                    raw.len(),
                    expected_raw
                ),
            });
        }
        let actual_crc = crc32fast::hash(&raw);
        if actual_crc != entry.crc32 {
            return Err(StorageError::ChecksumMismatch {
                segment: self.name,
                height,
                expected: entry.crc32,
                actual: actual_crc,
            });
        }
        Ok(Some(raw))
    }

    /// Truncate all records at height `>= from_height` (called on chain revert / reorg / startup
    /// reconciliation).
    ///
    /// Never assumes segment offsets increase monotonically with height:
    /// - Scans all index entries in `0..entry_count`.
    /// - If every retained record (`< from_height`) precedes every dropped record (`>= from_height`),
    ///   fast-truncates in-place (updating the manifest first if present and shrinking) and calls
    ///   `sync_all()` on both `.idx` and `.seg`.
    /// - Otherwise, cleanly rewrites retained records `< from_height` into a fresh generation via
    ///   the crash-atomic generation-manifest swap!
    pub fn truncate_from(&self, from_height: u64) -> Result<(), StorageError> {
        let mut g = self.inner.write();
        if from_height >= g.entry_count {
            return Ok(());
        }

        let mut max_kept_end = 0u64;
        let mut kept_raw = 0u64;
        let mut kept_comp = 0u64;
        let mut kept_present = 0u64;
        let mut min_dropped_offset = u64::MAX;

        if g.offsets_monotonic {
            // O(reorg_depth) fast path when segment offsets increase monotonically with height:
            // scan only the dropped tail `from_height..entry_count` and find the
            // highest retained present slot `< from_height`.
            let mut dropped_raw = 0u64;
            let mut dropped_comp = 0u64;
            let mut dropped_present = 0u64;
            let tail_offset = from_height.saturating_mul(INDEX_ENTRY_LEN as u64);
            g.idx.seek(SeekFrom::Start(tail_offset))?;
            {
                let mut reader = BufReader::with_capacity(64 * 1024, &g.idx);
                let mut buf = [0u8; INDEX_ENTRY_LEN];
                for _ in from_height..g.entry_count {
                    reader.read_exact(&mut buf)?;
                    let entry = IndexEntry::from_bytes(&buf);
                    if entry.is_present() {
                        if entry.offset < min_dropped_offset {
                            min_dropped_offset = entry.offset;
                        }
                        dropped_raw = dropped_raw.saturating_add(entry.raw_len as u64);
                        dropped_comp = dropped_comp.saturating_add(entry.comp_len as u64);
                        dropped_present = dropped_present.saturating_add(1);
                    }
                }
            }
            kept_raw = g.raw_bytes_total.saturating_sub(dropped_raw);
            kept_comp = g.comp_bytes_total.saturating_sub(dropped_comp);
            kept_present = g.entries_present.saturating_sub(dropped_present);

            // Skip backward scan completely when zero retained slots remain.
            if kept_present > 0 {
                let mut h = from_height;
                while h > 0 {
                    h -= 1;
                    let entry = read_idx_slot(&mut g.idx, h)?;
                    if entry.is_present() {
                        let end = entry
                            .offset
                            .checked_add(RECORD_HEADER_LEN as u64)
                            .and_then(|v| v.checked_add(entry.comp_len as u64))
                            .ok_or_else(|| StorageError::CorruptSegment {
                                segment: self.name,
                                reason: format!("record offset overflow at height {h}"),
                            })?;
                        if end > g.seg_len {
                            return Err(StorageError::CorruptSegment {
                                segment: self.name,
                                reason: format!(
                                    "retained record end {end} exceeds seg_len {} at height {h}",
                                    g.seg_len
                                ),
                            });
                        }
                        max_kept_end = end;
                        break;
                    }
                }
            }
        } else {
            // Non-monotonic fallback: buffered 64 KiB full scan over `0..entry_count`.
            g.idx.seek(SeekFrom::Start(0))?;
            let mut reader = BufReader::with_capacity(64 * 1024, &g.idx);
            let mut buf = [0u8; INDEX_ENTRY_LEN];
            for h in 0..g.entry_count {
                reader.read_exact(&mut buf)?;
                let entry = IndexEntry::from_bytes(&buf);
                if !entry.is_present() {
                    continue;
                }
                if h < from_height {
                    let end = entry
                        .offset
                        .checked_add(RECORD_HEADER_LEN as u64)
                        .and_then(|v| v.checked_add(entry.comp_len as u64))
                        .ok_or_else(|| StorageError::CorruptSegment {
                            segment: self.name,
                            reason: format!("record offset overflow at height {h}"),
                        })?;
                    if end > g.seg_len {
                        return Err(StorageError::CorruptSegment {
                            segment: self.name,
                            reason: format!(
                                "retained record end {end} exceeds seg_len {} at height {h}",
                                g.seg_len
                            ),
                        });
                    }
                    if end > max_kept_end {
                        max_kept_end = end;
                    }
                    kept_raw = kept_raw.saturating_add(entry.raw_len as u64);
                    kept_comp = kept_comp.saturating_add(entry.comp_len as u64);
                    kept_present = kept_present.saturating_add(1);
                } else if entry.offset < min_dropped_offset {
                    min_dropped_offset = entry.offset;
                }
            }
        }

        if max_kept_end <= min_dropped_offset {
            // Fast path: all retained records strictly precede all dropped records!
            let new_idx_len = from_height
                .checked_mul(INDEX_ENTRY_LEN as u64)
                .ok_or_else(|| StorageError::CorruptSegment {
                    segment: self.name,
                    reason: "index length overflow".into(),
                })?;
            let new_seg_len = max_kept_end;

            // If a manifest exists and the in-place truncation shrinks below its recorded bounds,
            // atomically advance the manifest bounds FIRST so a crash between manifest update and
            // `set_len` always maintains `actual_len >= manifest_len` on reopen.
            if let Some(m) = g.manifest {
                if new_seg_len < m.seg_len || new_idx_len < m.idx_len {
                    // If out-of-order `put` extended `.seg` past the old manifest without fsyncing
                    // yet, sync `.seg` BEFORE recording a larger `seg_len` in the manifest.
                    if new_seg_len > m.seg_len {
                        g.seg.sync_all()?;
                    }
                    let updated = SegmentManifest {
                        generation: g.generation,
                        seg_len: new_seg_len,
                        idx_len: new_idx_len,
                    };
                    match write_manifest_atomic(&self.dir, self.name, updated) {
                        Ok(()) => {
                            g.manifest = Some(updated);
                        }
                        Err((renamed, err)) => {
                            if renamed {
                                g.manifest = Some(updated);
                            }
                            return Err(err);
                        }
                    }
                }
            }

            // Truncate and sync `.idx` first, then `.seg`.
            g.idx.set_len(new_idx_len)?;
            g.idx.sync_all()?;
            g.seg.set_len(new_seg_len)?;
            g.seg.sync_all()?;

            g.entry_count = from_height;
            g.seg_len = new_seg_len;
            g.raw_bytes_total = kept_raw;
            g.comp_bytes_total = kept_comp;
            g.entries_present = kept_present;
            Ok(())
        } else {
            // Out-of-order layout: retained records lie after dropped records in `.seg`.
            // Rewrite retained records cleanly into `gen + 1` via atomic manifest swap.
            let _ = self.rewrite_to_new_generation(
                &mut g,
                RewriteMode::TruncateFrom {
                    keep_height: from_height,
                },
            )?;
            Ok(())
        }
    }

    /// Prune all entries with `height < keep_from_height` and crash-atomically compact `.seg`
    /// via versioned generation files + atomic `<name>.manifest` swap to reclaim physical disk
    /// space. Returns `(pruned_count, bytes_reclaimed)`.
    pub fn prune_and_compact(&self, keep_from_height: u64) -> Result<(u64, u64), StorageError> {
        let mut g = self.inner.write();
        let cutoff = keep_from_height.min(g.entry_count);
        if cutoff == 0 {
            return Ok((0, 0));
        }

        let old_seg_len = g.seg_len;
        let mut pruned_count = 0u64;
        for h in 0..cutoff {
            let entry = read_idx_slot(&mut g.idx, h)?;
            if entry.is_present() {
                pruned_count += 1;
            }
        }
        if pruned_count == 0 {
            return Ok((0, 0));
        }

        let new_seg_len =
            self.rewrite_to_new_generation(&mut g, RewriteMode::PruneBelow { cutoff })?;
        let reclaimed = old_seg_len.saturating_sub(new_seg_len);
        Ok((pruned_count, reclaimed))
    }

    /// Atomically rewrite selected records into generation `g.generation + 1`, sync both files,
    /// swap `<name>.manifest` + `sync_dir`, switch active handles, and unlink the old generation.
    /// Returns the new `seg_len`.
    fn rewrite_to_new_generation(
        &self,
        g: &mut SegmentInner,
        mode: RewriteMode,
    ) -> Result<u64, StorageError> {
        let old_gen = g.generation;
        let new_gen = old_gen.checked_add(1).ok_or_else(|| StorageError::CorruptSegment {
            segment: self.name,
            reason: "generation counter overflow".into(),
        })?;

        let new_seg_path = seg_path_for_gen(&self.dir, self.name, new_gen);
        let new_idx_path = idx_path_for_gen(&self.dir, self.name, new_gen);

        let new_entry_count = match mode {
            RewriteMode::PruneBelow { .. } => g.entry_count,
            RewriteMode::TruncateFrom { keep_height } => keep_height,
        };
        let new_idx_len = new_entry_count
            .checked_mul(INDEX_ENTRY_LEN as u64)
            .ok_or_else(|| StorageError::CorruptSegment {
                segment: self.name,
                reason: "index length overflow".into(),
            })?;

        // Step 1: Write `<name>.<new_gen>.seg` and `<name>.<new_gen>.idx` and `sync_all()` BOTH.
        let build_res: Result<(File, File, u64, u64, u64, u64), StorageError> = (|| {
            let mut new_seg = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(true)
                .open(&new_seg_path)?;
            let mut new_idx = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(true)
                .open(&new_idx_path)?;

            let mut new_offset = 0u64;
            let mut new_raw = 0u64;
            let mut new_comp = 0u64;
            let mut new_present = 0u64;

            for h in 0..new_entry_count {
                let entry = read_idx_slot(&mut g.idx, h)?;
                let is_pruned_slot = matches!(mode, RewriteMode::PruneBelow { cutoff } if h < cutoff);

                if is_pruned_slot {
                    let marked = if entry.flags != 0 {
                        IndexEntry {
                            offset: 0,
                            comp_len: 0,
                            raw_len: 0,
                            crc32: 0,
                            flags: FLAG_PRUNED,
                        }
                    } else {
                        IndexEntry::default()
                    };
                    new_idx.write_all(&marked.to_bytes())?;
                } else if entry.is_present() {
                    let rec_end = entry
                        .offset
                        .checked_add(RECORD_HEADER_LEN as u64)
                        .and_then(|v| v.checked_add(entry.comp_len as u64))
                        .ok_or_else(|| StorageError::CorruptSegment {
                            segment: self.name,
                            reason: format!("record offset overflow at height {h}"),
                        })?;
                    if rec_end > g.seg_len {
                        return Err(StorageError::CorruptSegment {
                            segment: self.name,
                            reason: format!(
                                "record end {rec_end} exceeds seg_len {} at height {h}",
                                g.seg_len
                            ),
                        });
                    }
                    let rec_size = RECORD_HEADER_LEN + entry.comp_len as usize;
                    let mut rec_buf = vec![0u8; rec_size];
                    g.seg.seek(SeekFrom::Start(entry.offset))?;
                    g.seg.read_exact(&mut rec_buf)?;
                    new_seg.write_all(&rec_buf)?;

                    let updated = IndexEntry {
                        offset: new_offset,
                        ..entry
                    };
                    new_idx.write_all(&updated.to_bytes())?;
                    new_offset = new_offset
                        .checked_add(rec_size as u64)
                        .ok_or_else(|| StorageError::CorruptSegment {
                            segment: self.name,
                            reason: "compacted segment offset overflow".into(),
                        })?;
                    new_raw = new_raw.saturating_add(entry.raw_len as u64);
                    new_comp = new_comp.saturating_add(entry.comp_len as u64);
                    new_present = new_present.saturating_add(1);
                } else {
                    new_idx.write_all(&entry.to_bytes())?;
                }
            }

            new_seg.sync_all()?;
            new_idx.sync_all()?;
            // Persist directory entries for the new generation files before updating the manifest.
            sync_dir(&self.dir)?;
            Ok((new_seg, new_idx, new_offset, new_raw, new_comp, new_present))
        })();

        let (new_seg, new_idx, new_offset, new_raw, new_comp, new_present) = match build_res {
            Ok(v) => v,
            Err(err) => {
                let _ = fs::remove_file(&new_seg_path);
                let _ = fs::remove_file(&new_idx_path);
                return Err(err);
            }
        };

        // Step 2: Atomically write `<name>.manifest.tmp`, `sync_all()`, `fs::rename`, `sync_dir`.
        let new_manifest = SegmentManifest {
            generation: new_gen,
            seg_len: new_offset,
            idx_len: new_idx_len,
        };
        let sync_dir_err = match write_manifest_atomic(&self.dir, self.name, new_manifest) {
            Ok(()) => None,
            Err((false, err)) => {
                drop(new_seg);
                drop(new_idx);
                let _ = fs::remove_file(&new_seg_path);
                let _ = fs::remove_file(&new_idx_path);
                return Err(err);
            }
            Err((true, err)) => Some(err),
        };

        // Step 3: `fs::rename` succeeded so `<name>.manifest` on disk already points to `new_gen`.
        // ALWAYS switch in-memory handles and generation metadata immediately (even when only
        // `sync_dir` failed) so future writes can NEVER target `old_gen` while the on-disk
        // manifest points to `new_gen`.
        let old_seg = std::mem::replace(&mut g.seg, new_seg);
        let old_idx = std::mem::replace(&mut g.idx, new_idx);
        drop(old_seg);
        drop(old_idx);

        g.generation = new_gen;
        g.manifest = Some(new_manifest);
        g.seg_len = new_offset;
        g.entry_count = new_entry_count;
        g.raw_bytes_total = new_raw;
        g.comp_bytes_total = new_comp;
        g.entries_present = new_present;
        g.offsets_monotonic = true;

        if let Some(err) = sync_dir_err {
            // Keep `old_gen` files intact until the directory rename is durably synced;
            // `cleanup_obsolete_segment_files` removes stale generations on next open.
            return Err(err);
        }

        // Step 4: Only after both manifest rename AND `sync_dir` succeed, unlink `old_gen`.

        let old_seg_path = seg_path_for_gen(&self.dir, self.name, old_gen);
        let old_idx_path = idx_path_for_gen(&self.dir, self.name, old_gen);
        for old_path in [old_seg_path, old_idx_path] {
            match fs::remove_file(&old_path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::warn!(
                        segment = self.name,
                        path = %old_path.display(),
                        error = %err,
                        "failed to unlink superseded static segment generation file"
                    );
                }
            }
        }
        let _ = sync_dir(&self.dir);

        Ok(new_offset)
    }

    /// Durably fsync both `.seg` and `.idx` data and metadata to disk.
    pub fn sync_all(&self) -> Result<(), StorageError> {
        let g = self.inner.read();
        g.seg.sync_all()?;
        g.idx.sync_all()?;
        Ok(())
    }

    pub fn flush(&self) -> Result<(), StorageError> {
        self.sync_all()
    }

    pub fn stats(&self) -> SegmentStats {
        let g = self.inner.read();
        SegmentStats {
            seg_bytes: g.seg_len,
            idx_bytes: g.entry_count * INDEX_ENTRY_LEN as u64,
            raw_bytes: g.raw_bytes_total,
            comp_bytes: g.comp_bytes_total,
            entries_present: g.entries_present,
        }
    }
}

#[cfg(unix)]
fn read_idx_slot_at(
    idx: &File,
    segment: &'static str,
    height: u64,
) -> Result<IndexEntry, StorageError> {
    let mut buf = [0u8; INDEX_ENTRY_LEN];
    let offset = height
        .checked_mul(INDEX_ENTRY_LEN as u64)
        .ok_or_else(|| StorageError::CorruptSegment {
            segment,
            reason: format!("index offset overflow at height {height}"),
        })?;
    idx.read_exact_at(&mut buf, offset)?;
    Ok(IndexEntry::from_bytes(&buf))
}

fn read_idx_slot(idx: &mut File, height: u64) -> Result<IndexEntry, StorageError> {
    let mut buf = [0u8; INDEX_ENTRY_LEN];
    idx.seek(SeekFrom::Start(height * INDEX_ENTRY_LEN as u64))?;
    idx.read_exact(&mut buf)?;
    Ok(IndexEntry::from_bytes(&buf))
}

/// Pre-compressed, CRC32-checksummed static record ready for lock-minimal batched segment writes.
pub struct PrecompressedRecord {
    pub height: u64,
    pub raw_len: u32,
    pub comp_len: u32,
    pub crc32: u32,
    pub compressed: Vec<u8>,
}

/// Manages all three cold immutable history segments (`headers`, `txs`, `proofs`).
pub struct StaticFileStore {
    pub headers: StaticSegment,
    pub txs: StaticSegment,
    pub proofs: StaticSegment,
}

impl StaticFileStore {
    pub fn open(dir: &Path, zstd_level: i32) -> Result<Self, StorageError> {
        let sf_dir = dir.join("static_files");
        Ok(Self {
            headers: StaticSegment::open(&sf_dir, "headers", zstd_level)?,
            txs: StaticSegment::open(&sf_dir, "txs", zstd_level)?,
            proofs: StaticSegment::open(&sf_dir, "proofs", zstd_level)?,
        })
    }

    pub fn truncate_from(&self, from_height: u64) -> Result<(), StorageError> {
        self.headers.truncate_from(from_height)?;
        self.txs.truncate_from(from_height)?;
        self.proofs.truncate_from(from_height)?;
        Ok(())
    }

    pub fn sync_all(&self) -> Result<(), StorageError> {
        self.headers.sync_all()?;
        self.txs.sync_all()?;
        self.proofs.sync_all()?;
        Ok(())
    }

    pub fn flush(&self) -> Result<(), StorageError> {
        self.sync_all()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::*;

    #[test]
    fn rewrite_switches_handles_to_new_gen_when_sync_dir_fails_after_rename(
    ) -> Result<(), StorageError> {
        let dir = tempfile::tempdir()?;
        let seg = StaticSegment::open(dir.path(), "proofs", 3)?;
        assert_eq!(seg.active_generation(), 0);
        for h in 0..5u64 {
            seg.put(h, format!("proof_payload_{h}").as_bytes())?;
        }

        // Inject a `sync_dir` failure on the 2nd call (right after `fs::rename` succeeds in
        // `write_manifest_atomic`, after the pre-manifest dir sync for the new generation files).
        FAIL_SYNC_DIR_COUNTDOWN.with(|c| c.set(2));
        let err = seg.prune_and_compact(2);
        assert!(
            matches!(err, Err(StorageError::Io(_))),
            "expected injected sync_dir I/O error, got {err:?}"
        );

        // Even though `sync_dir` failed, the on-disk manifest already points to gen 1, so
        // in-memory handles MUST have switched to gen 1!
        assert_eq!(seg.active_generation(), 1);
        assert!(seg_path_for_gen(dir.path(), "proofs", 1).exists());
        // Old gen 0 files are preserved until a durable dir sync or startup cleanup.
        assert!(seg_path_for_gen(dir.path(), "proofs", 0).exists());

        // Subsequent writes MUST land in gen 1 (never silently lost into gen 0!).
        seg.put(5, b"post_sync_dir_err_payload_5")?;
        seg.sync_all()?;
        assert_eq!(seg.get(0)?, None);
        assert_eq!(seg.get(1)?, None);
        assert_eq!(seg.get(2)?, Some(b"proof_payload_2".to_vec()));
        assert_eq!(seg.get(3)?, Some(b"proof_payload_3".to_vec()));
        assert_eq!(seg.get(4)?, Some(b"proof_payload_4".to_vec()));
        assert_eq!(seg.get(5)?, Some(b"post_sync_dir_err_payload_5".to_vec()));
        drop(seg);

        // Reopen reads gen 1 from manifest, cleans up stale gen 0, and preserves height 5!
        let reopened = StaticSegment::open(dir.path(), "proofs", 3)?;
        assert_eq!(reopened.active_generation(), 1);
        assert!(!seg_path_for_gen(dir.path(), "proofs", 0).exists());
        assert!(!idx_path_for_gen(dir.path(), "proofs", 0).exists());
        assert_eq!(reopened.get(0)?, None);
        assert_eq!(reopened.get(1)?, None);
        assert_eq!(reopened.get(2)?, Some(b"proof_payload_2".to_vec()));
        assert_eq!(reopened.get(3)?, Some(b"proof_payload_3".to_vec()));
        assert_eq!(reopened.get(4)?, Some(b"proof_payload_4".to_vec()));
        assert_eq!(reopened.get(5)?, Some(b"post_sync_dir_err_payload_5".to_vec()));
        Ok(())
    }

    #[test]
    fn concurrent_pread_reads_return_exact_payloads() -> Result<(), StorageError> {
        let dir = tempfile::tempdir()?;
        let seg = Arc::new(StaticSegment::open(dir.path(), "headers", 3)?);
        let count = 64u64;
        for h in 0..count {
            let payload = format!("header_record_{h}_padding_{}", h * 17);
            seg.put(h, payload.as_bytes())?;
        }
        seg.sync_all()?;

        let mut handles = Vec::new();
        for tid in 0..8u64 {
            let seg = Arc::clone(&seg);
            handles.push(thread::spawn(move || -> Result<(), StorageError> {
                for iter in 0..256u64 {
                    let h = (tid * 13 + iter * 7) % count;
                    let expected = format!("header_record_{h}_padding_{}", h * 17).into_bytes();
                    let got = seg.get(h)?;
                    assert_eq!(got, Some(expected));
                }
                assert_eq!(seg.get(count + tid)?, None);
                Ok(())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(res) => res?,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        Ok(())
    }
}
