//! Iterative, strict-budgeted canonical Nock `jam` and `cue` codec.
//!
//! Guarantees:
//! - 100% bit-for-bit canonical parity with Hoon `++jam` / `++cue` and Nockchain's
//!   `compute-size-jam = (met 0 (jam n))` and `commit_from_noun = BLAKE3(jam(n))`.
//! - 100% iterative (zero recursion), `#![forbid(unsafe_code)]`, zero panics.
//! - Defends against every known jam/cue DoS vector:
//!   - Truncated `rub` atom allocations (checked before allocation)
//!   - Cyclic forward backreferences (cells registered only AFTER children decode)
//!   - Exponential DAG bombs (tracked via `logical_nodes` on every cell)
//!   - Deep-spine stack exhaustion (depth cap + explicit heap worklist)
//!   - Mug/hash-collision quadratic buckets (128-bit structural hash keys)

use std::collections::HashMap;

use smallvec::SmallVec;
use thiserror::Error;

use crate::noun::{met0_u64, AtomView, NounArena, NounError, NounId};

/// Strict resource limits for untrusted `cue` decoding.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CueBudget {
    /// Maximum input byte length accepted by `cue`.
    pub max_input_bytes: usize,
    /// Maximum physical arena nodes created during `cue`.
    pub max_physical_nodes: usize,
    /// Maximum logical tree expansion allowed (defeats DAG bombs).
    pub max_logical_nodes: u64,
    /// Maximum cumulative big-atom bytes allocated during `cue`.
    pub max_atom_bytes: usize,
    /// Maximum tree nesting depth.
    pub max_depth: u32,
}

impl CueBudget {
    /// Default wire budget suitable for blocks, headers, and PoW proofs (up to 8 MiB).
    ///
    /// Matches upstream P2P `NETWORK_CUE_MAX_NODES = 4_000_000`, `NETWORK_CUE_MAX_DEPTH = 65_536`,
    /// and `NETWORK_CUE_MAX_LOGICAL_NODES = 16_000_000`.
    pub const DEFAULT_WIRE: Self = Self {
        max_input_bytes: 8 * 1024 * 1024,
        max_physical_nodes: 4_000_000,
        max_logical_nodes: 16_000_000,
        max_atom_bytes: 8 * 1024 * 1024,
        max_depth: 65_536,
    };

    /// Hoon-compatible transaction admission budget for mempool and mining templates.
    ///
    /// Reserves strict headroom below upstream `nockchain` P2P wire caps
    /// (`NETWORK_CUE_MAX_DEPTH = 65_536`, `NETWORK_CUE_MAX_LOGICAL_NODES = 16_000_000`) so any
    /// bare `raw-tx` admitted or mined by `nockchain-rs` remains safely within upstream wire
    /// limits after wrapping in `[%heard-tx raw-tx]` / `[%fact 0 %heard-tx raw-tx]`.
    pub const MEMPOOL_TX: Self = Self {
        max_input_bytes: 8 * 1024 * 1024,
        max_physical_nodes: 2_000_000,
        max_logical_nodes: 15_900_000,
        max_atom_bytes: 8 * 1024 * 1024,
        max_depth: 65_000,
    };

    /// Consensus transaction budget for transactions committed in a PoW-verified block (or
    /// served from local canonical storage).
    ///
    /// Keeps the exact 8 MiB byte caps, 4M physical-node cap (matching upstream
    /// `NETWORK_CUE_MAX_NODES`), and 16M logical-node DAG cap while raising `max_depth` to
    /// `500_000` (the exact theoretical maximum depth of any `<= 1_000_000`-position Hoon P2P
    /// payload, while keeping `2 * max_depth + 1 < 2^20` so internal vectors never double from
    /// `2^20` to `2^21`). Because `cue_with_budget`, `NounArena`, `ZTree`, and `tx.rs` are 100%
    /// iterative and bound `created + open_cells`, this lets `nockchain-rs` validate deep `hax`
    /// preimages or large `SpendCondition` lists mined by earlier Hoon nodes (prior to
    /// `nockchain/nockchain#237`) without re-introducing stack overflow or DAG DoS.
    pub const CONSENSUS_TX: Self = Self {
        max_input_bytes: 8 * 1024 * 1024,
        max_physical_nodes: 4_000_000,
        max_logical_nodes: 16_000_000,
        max_atom_bytes: 8 * 1024 * 1024,
        max_depth: 500_000,
    };

    /// Tight budget for small network control frames (headers, invs, RPC inputs).
    pub const CONTROL_FRAME: Self = Self {
        max_input_bytes: 512 * 1024,
        max_physical_nodes: 100_000,
        max_logical_nodes: 500_000,
        max_atom_bytes: 512 * 1024,
        max_depth: 4_096,
    };
}

impl Default for CueBudget {
    fn default() -> Self {
        Self::DEFAULT_WIRE
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum JamError {
    #[error("input length {actual} exceeds budget {limit} bytes")]
    InputTooLarge { actual: usize, limit: usize },
    #[error("unexpected end of jammed bitstream")]
    UnexpectedEof,
    #[error("invalid rub length prefix")]
    InvalidRubLength,
    #[error("unresolved backreference at bit offset {0}")]
    InvalidBackref(u64),
    #[error("backreference offset exceeds u64")]
    BackrefOverflow,
    #[error("unconsumed trailing nonzero bits in strict cue")]
    TrailingNonZeroBits,
    #[error("noun error: {0}")]
    Noun(#[from] NounError),
}

/// Output of canonical `jam` encoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JamOutput {
    /// Canonical trailing-zero-trimmed little-endian bytes (matches `NounSlab::jam()`).
    pub bytes: Vec<u8>,
    /// Exact bit length `(met 0 (jam noun))` (matches Hoon `compute-size-jam`).
    pub bit_len: usize,
    /// Exact count of encoded jam positions (atoms + cells + backreferences), matching
    /// legacy `nockchain` `NockJammer::cue_with_node_budget` / `NETWORK_CUE_MAX_NODES`.
    pub encoded_positions: usize,
}

/// Output of budgeted `cue` decoding including exact encoded jam position count.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CueMetrics {
    pub root: NounId,
    /// Exact count of encoded jam positions visited (atoms + cells + backreferences).
    pub encoded_positions: usize,
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit_len: usize,
    cursor: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let bit_len = bytes.len().saturating_mul(8);
        Self {
            bytes,
            bit_len,
            cursor: 0,
        }
    }

    #[inline(always)]
    fn bit_at(&self, pos: usize) -> bool {
        if pos >= self.bit_len {
            false
        } else {
            ((self.bytes[pos >> 3] >> (pos & 7)) & 1) != 0
        }
    }

    #[inline(always)]
    fn next_bit(&mut self) -> bool {
        let b = self.bit_at(self.cursor);
        self.cursor += 1;
        b
    }

    #[inline(always)]
    fn remaining_bits(&self) -> usize {
        self.bit_len.saturating_sub(self.cursor)
    }

    /// Decode `++rub` length prefix, returning payload bit count `size`.
    fn rub_size(&mut self) -> Result<usize, JamError> {
        let mut zeros = 0usize;
        loop {
            if self.cursor >= self.bit_len {
                return Err(JamError::UnexpectedEof);
            }
            if self.next_bit() {
                break;
            }
            zeros += 1;
            if zeros > usize::BITS as usize {
                return Err(JamError::InvalidRubLength);
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let extra = zeros - 1;
        if extra > self.remaining_bits() {
            return Err(JamError::UnexpectedEof);
        }
        let low = self.read_u64_bits(extra)?;
        let size = (low as usize)
            .checked_add(1usize.checked_shl(extra as u32).ok_or(JamError::InvalidRubLength)?)
            .ok_or(JamError::InvalidRubLength)?;
        Ok(size)
    }

    #[inline]
    fn read_u64_bits(&mut self, n: usize) -> Result<u64, JamError> {
        if n > 64 {
            return Err(JamError::InvalidRubLength);
        }
        if n > self.remaining_bits() {
            return Err(JamError::UnexpectedEof);
        }
        let mut out = 0u64;
        let mut written = 0usize;
        while written < n {
            let byte_idx = self.cursor >> 3;
            let bit_off = self.cursor & 7;
            let avail = (8 - bit_off).min(n - written);
            let mask = ((1u16 << avail) - 1) as u8;
            let chunk = (self.bytes[byte_idx] >> bit_off) & mask;
            out |= (chunk as u64) << written;
            self.cursor += avail;
            written += avail;
        }
        Ok(out)
    }

    fn read_bytes_bits(&mut self, n_bits: usize, out: &mut Vec<u8>) -> Result<(), JamError> {
        if n_bits > self.remaining_bits() {
            return Err(JamError::UnexpectedEof);
        }
        out.clear();
        if n_bits == 0 {
            return Ok(());
        }
        let byte_count = n_bits.div_ceil(8);
        out.resize(byte_count, 0u8);
        let full_bytes = n_bits >> 3;
        let rem_bits = n_bits & 7;
        let src_off = self.cursor & 7;

        if src_off == 0 {
            let src_byte = self.cursor >> 3;
            if full_bytes > 0 {
                out[..full_bytes].copy_from_slice(&self.bytes[src_byte..src_byte + full_bytes]);
            }
            if rem_bits > 0 {
                let mask = ((1u16 << rem_bits) - 1) as u8;
                out[full_bytes] = self.bytes[src_byte + full_bytes] & mask;
            }
            self.cursor += n_bits;
            return Ok(());
        }

        // Misaligned fast path: funnel-shift 8 bytes per iteration using safe `u64::from_le_bytes`,
        // then finish any trailing bytes/bits cleanly.
        let mut dst_byte = 0usize;
        let mut src_byte = self.cursor >> 3;
        let inv_shift = 8 - src_off;
        let inv_shift_64 = 64 - src_off;
        while dst_byte + 8 <= full_bytes && src_byte + 9 <= self.bytes.len() {
            let mut lo_arr = [0u8; 8];
            lo_arr.copy_from_slice(&self.bytes[src_byte..src_byte + 8]);
            let lo = u64::from_le_bytes(lo_arr) >> src_off;
            let hi = (self.bytes[src_byte + 8] as u64) << inv_shift_64;
            out[dst_byte..dst_byte + 8].copy_from_slice(&(lo | hi).to_le_bytes());
            dst_byte += 8;
            src_byte += 8;
        }
        while dst_byte < full_bytes {
            let lo = self.bytes[src_byte] >> src_off;
            let hi = self.bytes[src_byte + 1] << inv_shift;
            out[dst_byte] = lo | hi;
            dst_byte += 1;
            src_byte += 1;
        }
        self.cursor += full_bytes << 3;
        if rem_bits > 0 {
            let mut bit_idx = full_bytes << 3;
            while bit_idx < n_bits {
                let sb = self.cursor >> 3;
                let so = self.cursor & 7;
                let db = bit_idx >> 3;
                let doff = bit_idx & 7;
                let take = (8 - so).min(8 - doff).min(n_bits - bit_idx);
                let mask = ((1u16 << take) - 1) as u8;
                let bits = (self.bytes[sb] >> so) & mask;
                out[db] |= bits << doff;
                self.cursor += take;
                bit_idx += take;
            }
        }
        Ok(())
    }

    fn has_trailing_nonzero_bits(&self) -> bool {
        if self.cursor >= self.bit_len {
            return false;
        }
        let mut pos = self.cursor;
        if pos & 7 != 0 {
            let byte_idx = pos >> 3;
            let shift = pos & 7;
            if (self.bytes[byte_idx] >> shift) != 0 {
                return true;
            }
            pos = (byte_idx + 1) * 8;
        }
        let byte_start = pos >> 3;
        self.bytes[byte_start..].iter().any(|&b| b != 0)
    }
}

/// Deserialize a jammed noun into `arena`, enforcing strict anti-DoS budgets.
///
/// Mirrors Hoon `++cue` semantics (trailing zero padding allowed; trailing nonzero bits
/// allowed unless `strict = true`).
pub fn cue_with_budget(
    arena: &mut NounArena,
    bytes: &[u8],
    budget: CueBudget,
    strict: bool,
) -> Result<NounId, JamError> {
    cue_with_budget_metrics(arena, bytes, budget, strict).map(|m| m.root)
}

/// Deserialize a jammed noun into `arena` under `budget` and return both the decoded root
/// [`NounId`] and the exact number of encoded jam positions visited (`atoms + cells +
/// backreferences`, matching legacy `nockchain`'s `NETWORK_CUE_MAX_NODES` accounting).
pub fn cue_with_budget_metrics(
    arena: &mut NounArena,
    bytes: &[u8],
    budget: CueBudget,
    strict: bool,
) -> Result<CueMetrics, JamError> {
    if bytes.len() > budget.max_input_bytes {
        return Err(JamError::InputTooLarge {
            actual: bytes.len(),
            limit: budget.max_input_bytes,
        });
    }

    enum Task {
        Decode,
        FinishCell { start_bit: u64 },
    }

    let mut reader = BitReader::new(bytes);
    let mut backrefs: HashMap<u64, NounId> = HashMap::new();
    let mut tasks: Vec<Task> = vec![Task::Decode];
    let mut values: Vec<NounId> = Vec::new();
    let mut scratch = Vec::new();
    // Exact count of unfinished `Task::FinishCell` frames on `tasks`.
    // In DFS order this equals the current ancestor depth and bounds queued work
    // before any `FinishCell` executes (preventing ~128x-256x heap amplification on `0x55` streams).
    let mut open_cells: usize = 0;
    let mut encoded_positions: usize = 0;

    let initial_nodes = arena.len();
    let initial_atom_bytes = arena.atom_bytes_len();

    while let Some(task) = tasks.pop() {
        match task {
            Task::Decode => {
                encoded_positions = encoded_positions.saturating_add(1);
                let start_bit = reader.cursor as u64;
                if reader.next_bit() {
                    if reader.next_bit() {
                        // 11: backreference
                        let size = reader.rub_size()?;
                        if size > 64 {
                            return Err(JamError::BackrefOverflow);
                        }
                        let offset = if size == 0 {
                            0u64
                        } else {
                            reader.read_u64_bits(size)?
                        };
                        let target = *backrefs
                            .get(&offset)
                            .ok_or(JamError::InvalidBackref(offset))?;
                        values.push(target);
                    } else {
                        // 10: cell: decode head then tail; register backref ONLY after both finish.
                        let created = arena.len() - initial_nodes;
                        if open_cells >= budget.max_depth as usize {
                            return Err(NounError::DepthExceeded {
                                actual: (open_cells.min(u32::MAX as usize - 1) + 1) as u32,
                                limit: budget.max_depth,
                            }
                            .into());
                        }
                        if created.saturating_add(open_cells) >= budget.max_physical_nodes {
                            return Err(NounError::PhysicalBudgetExceeded {
                                limit: budget.max_physical_nodes,
                            }
                            .into());
                        }
                        open_cells += 1;
                        tasks.push(Task::FinishCell { start_bit });
                        tasks.push(Task::Decode); // tail
                        tasks.push(Task::Decode); // head
                    }
                } else {
                    // 0: atom
                    let created = arena.len() - initial_nodes;
                    if created >= budget.max_physical_nodes {
                        return Err(NounError::PhysicalBudgetExceeded {
                            limit: budget.max_physical_nodes,
                        }
                        .into());
                    }
                    let size = reader.rub_size()?;
                    let id = if size == 0 {
                        arena.atom_u64(0)
                    } else if size <= 64 {
                        let v = reader.read_u64_bits(size)?;
                        arena.atom_u64(v)
                    } else {
                        let byte_len = size.div_ceil(8);
                        let used_bytes = (arena.atom_bytes_len() - initial_atom_bytes)
                            .saturating_add(byte_len);
                        if used_bytes > budget.max_atom_bytes {
                            return Err(NounError::AtomBytesExceeded {
                                limit: budget.max_atom_bytes,
                            }
                            .into());
                        }
                        reader.read_bytes_bits(size, &mut scratch)?;
                        arena.atom_bytes_le(&scratch)
                    };
                    backrefs.insert(start_bit, id);
                    values.push(id);
                }
            }
            Task::FinishCell { start_bit } => {
                open_cells = open_cells.saturating_sub(1);
                let tail = values.pop().ok_or(JamError::UnexpectedEof)?;
                let head = values.pop().ok_or(JamError::UnexpectedEof)?;
                let created = arena.len() - initial_nodes;
                if created >= budget.max_physical_nodes {
                    return Err(NounError::PhysicalBudgetExceeded {
                        limit: budget.max_physical_nodes,
                    }
                    .into());
                }
                let cell_id = arena.cell(head, tail);
                let logical = arena.logical_nodes(cell_id);
                if logical > budget.max_logical_nodes {
                    return Err(NounError::LogicalBudgetExceeded {
                        actual: logical,
                        limit: budget.max_logical_nodes,
                    }
                    .into());
                }
                let depth = arena.depth(cell_id);
                if depth > budget.max_depth {
                    return Err(NounError::DepthExceeded {
                        actual: depth,
                        limit: budget.max_depth,
                    }
                    .into());
                }
                backrefs.insert(start_bit, cell_id);
                values.push(cell_id);
            }
        }
    }

    if strict && reader.has_trailing_nonzero_bits() {
        return Err(JamError::TrailingNonZeroBits);
    }

    let root = values.pop().ok_or(JamError::UnexpectedEof)?;
    Ok(CueMetrics {
        root,
        encoded_positions,
    })
}

/// Convenience helper: decode a jammed noun into a fresh `NounArena`.
pub fn cue(bytes: &[u8]) -> Result<(NounArena, NounId), JamError> {
    let mut arena = NounArena::new();
    let root = cue_with_budget(&mut arena, bytes, CueBudget::DEFAULT_WIRE, false)?;
    Ok((arena, root))
}

struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    fn with_capacity_bytes(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            bit_len: 0,
        }
    }

    #[inline(always)]
    fn push_bit(&mut self, bit: bool) {
        let byte_idx = self.bit_len >> 3;
        let bit_off = self.bit_len & 7;
        if byte_idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if bit {
            self.bytes[byte_idx] |= 1u8 << bit_off;
        }
        self.bit_len += 1;
    }

    #[inline(always)]
    fn push_zeros(&mut self, count: usize) {
        let new_bit_len = self.bit_len + count;
        let needed_bytes = new_bit_len.div_ceil(8);
        if needed_bytes > self.bytes.len() {
            self.bytes.resize(needed_bytes, 0);
        }
        self.bit_len = new_bit_len;
    }

    #[inline]
    fn push_u64_bits(&mut self, mut val: u64, mut count: usize) {
        while count > 0 {
            let byte_idx = self.bit_len >> 3;
            let bit_off = self.bit_len & 7;
            if byte_idx == self.bytes.len() {
                self.bytes.push(0);
            }
            let take = (8 - bit_off).min(count);
            let mask = ((1u16 << take) - 1) as u8;
            self.bytes[byte_idx] |= ((val as u8) & mask) << bit_off;
            val >>= take;
            self.bit_len += take;
            count -= take;
        }
    }

    fn push_le_bytes_bits(&mut self, data: &[u8], total_bits: usize) {
        if total_bits == 0 {
            return;
        }
        let needed_bytes = (self.bit_len + total_bits).div_ceil(8);
        if self.bytes.len() < needed_bytes {
            self.bytes.resize(needed_bytes, 0);
        }
        let full_bytes = total_bits >> 3;
        let rem_bits = total_bits & 7;
        let dst_off = self.bit_len & 7;

        if dst_off == 0 {
            let dst_byte = self.bit_len >> 3;
            if full_bytes > 0 {
                self.bytes[dst_byte..dst_byte + full_bytes]
                    .copy_from_slice(&data[..full_bytes]);
            }
            if rem_bits > 0 {
                let mask = ((1u16 << rem_bits) - 1) as u8;
                self.bytes[dst_byte + full_bytes] |= data[full_bytes] & mask;
            }
            self.bit_len += total_bits;
            return;
        }

        // Misaligned bulk write: shift 8 bytes per iteration using safe `u64` ops.
        let mut src_byte = 0usize;
        let mut dst_byte = self.bit_len >> 3;
        let inv_shift = 8 - dst_off;
        let inv_shift_64 = 64 - dst_off;
        while src_byte + 8 <= full_bytes {
            let mut w_arr = [0u8; 8];
            w_arr.copy_from_slice(&data[src_byte..src_byte + 8]);
            let w = u64::from_le_bytes(w_arr);
            let lo = (w << dst_off).to_le_bytes();
            let carry = (w >> inv_shift_64) as u8;
            self.bytes[dst_byte] |= lo[0];
            self.bytes[dst_byte + 1..dst_byte + 8].copy_from_slice(&lo[1..8]);
            self.bytes[dst_byte + 8] |= carry;
            src_byte += 8;
            dst_byte += 8;
        }
        while src_byte < full_bytes {
            let b = data[src_byte];
            self.bytes[dst_byte] |= b << dst_off;
            self.bytes[dst_byte + 1] |= b >> inv_shift;
            src_byte += 1;
            dst_byte += 1;
        }
        self.bit_len += full_bytes << 3;
        if rem_bits > 0 {
            let mut written = full_bytes << 3;
            while written < total_bits {
                let sb = written >> 3;
                let so = written & 7;
                let db = self.bit_len >> 3;
                let doff = self.bit_len & 7;
                let take = (8 - so).min(8 - doff).min(total_bits - written);
                let mask = ((1u16 << take) - 1) as u8;
                let bits = (data[sb] >> so) & mask;
                self.bytes[db] |= bits << doff;
                written += take;
                self.bit_len += take;
            }
        }
    }

    /// Encode Hoon `++mat` for a `u64`.
    #[inline]
    fn mat_u64(&mut self, val: u64) {
        if val == 0 {
            self.push_bit(true);
            return;
        }
        let b = met0_u64(val);
        let c = met0_u64(b as u64);
        self.push_zeros(c);
        self.push_bit(true);
        self.push_u64_bits((b as u64) & ((1u64 << (c - 1)) - 1), c - 1);
        self.push_u64_bits(val, b);
    }

    /// Encode Hoon `++mat` for an arbitrary normalized LE byte slice.
    fn mat_bytes(&mut self, data: &[u8], bit_len: usize) {
        if bit_len == 0 {
            self.push_bit(true);
            return;
        }
        let c = met0_u64(bit_len as u64);
        self.push_zeros(c);
        self.push_bit(true);
        self.push_u64_bits((bit_len as u64) & ((1u64 << (c - 1)) - 1), c - 1);
        self.push_le_bytes_bits(data, bit_len);
    }

    /// Trim trailing zero bytes and compute exact `(met 0 atom)` bit length.
    fn finish(mut self, encoded_positions: usize) -> JamOutput {
        while self.bytes.last() == Some(&0) {
            self.bytes.pop();
        }
        let bit_len = match self.bytes.last() {
            None => 0,
            Some(&last) => (self.bytes.len() - 1) * 8 + (8 - last.leading_zeros() as usize),
        };
        JamOutput {
            bytes: self.bytes,
            bit_len,
            encoded_positions,
        }
    }
}

/// Canonical iterative `++jam` serialization keyed by 128-bit structural hash.
///
/// Produces bit-for-bit identical output to Hoon `++jam` and Nockchain's `NounSlab::jam()`.
pub fn jam(arena: &NounArena, root: NounId) -> Result<JamOutput, JamError> {
    let est_bytes = arena
        .atom_bytes_len()
        .saturating_add(arena.len().saturating_mul(2))
        .clamp(64, 262_144);
    let est_nodes = arena.len().clamp(16, 16_384);
    let mut writer = BitWriter::with_capacity_bytes(est_bytes);
    let mut backref_map: HashMap<u128, SmallVec<[(NounId, u64); 1]>> =
        HashMap::with_capacity(est_nodes);
    let mut work: Vec<NounId> = Vec::with_capacity(32);
    work.push(root);
    let mut encoded_positions: usize = 0;

    while let Some(id) = work.pop() {
        encoded_positions = encoded_positions.saturating_add(1);
        let h128 = arena.hash128(id);
        if let Some(bucket) = backref_map.get(&h128) {
            if let Some(&(_, backref)) = bucket
                .iter()
                .find(|&&(existing, _)| arena.nouns_equal(id, existing))
            {
                if arena.is_atom(id) {
                    let atom_bits = arena.atom_bit_len(id)?;
                    let backref_bits = met0_u64(backref);
                    if atom_bits <= backref_bits {
                        writer.push_bit(false);
                        match arena.atom_repr(id)? {
                            AtomView::Small(v) => writer.mat_u64(v),
                            AtomView::Big(bytes) => writer.mat_bytes(bytes, atom_bits),
                        }
                    } else {
                        writer.push_bit(true);
                        writer.push_bit(true);
                        writer.mat_u64(backref);
                    }
                } else {
                    writer.push_bit(true);
                    writer.push_bit(true);
                    writer.mat_u64(backref);
                }
                continue;
            }
        }

        let pos = writer.bit_len as u64;
        backref_map.entry(h128).or_default().push((id, pos));

        if arena.is_atom(id) {
            writer.push_bit(false);
            let atom_bits = arena.atom_bit_len(id)?;
            match arena.atom_repr(id)? {
                AtomView::Small(v) => writer.mat_u64(v),
                AtomView::Big(bytes) => writer.mat_bytes(bytes, atom_bits),
            }
        } else {
            let (head, tail) = arena.as_cell(id)?;
            writer.push_bit(true);
            writer.push_bit(false);
            work.push(tail);
            work.push(head);
        }
    }

    Ok(writer.finish(encoded_positions))
}

/// Compute exact `BLAKE3(jam(noun))` matching Nockchain `ai-pow-jets::commit_from_noun`.
pub fn blake3_jam(arena: &NounArena, root: NounId) -> Result<[u8; 32], JamError> {
    let out = jam(arena, root)?;
    Ok(*blake3::hash(&out.bytes).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jam_cue_roundtrip_atoms_cells_and_backrefs() {
        let mut arena = NounArena::new();
        let a0 = arena.atom_u64(0);
        assert_eq!(jam(&arena, a0).expect("jam 0").bytes, vec![0x02]);

        let big_atom = arena.atom_bytes_le(&[0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04, 0x55, 0x66]);
        let pair = arena.cell(big_atom, big_atom);
        let root = arena.cell(pair, pair);
        let jammed = jam(&arena, root).expect("jam");

        let mut arena2 = NounArena::new();
        let decoded = cue_with_budget(&mut arena2, &jammed.bytes, CueBudget::DEFAULT_WIRE, true)
            .expect("cue");
        let rejammed = jam(&arena2, decoded).expect("rejam");
        assert_eq!(jammed, rejammed);
    }

    #[test]
    fn cue_rejects_dag_bomb_and_cyclic_self_ref() {
        // Construct a 30-level DAG bomb jam directly: [[...]] where every cell backrefs prior cell.
        let mut arena = NounArena::new();
        let mut n = arena.atom_u64(0);
        for _ in 0..30 {
            n = arena.cell(n, n);
        }
        let bomb = jam(&arena, n).expect("jam bomb");
        assert!(bomb.bytes.len() < 128, "bomb is tiny: {} bytes", bomb.bytes.len());

        let mut decode_arena = NounArena::new();
        let err = cue_with_budget(
            &mut decode_arena,
            &bomb.bytes,
            CueBudget {
                max_logical_nodes: 100_000,
                ..CueBudget::DEFAULT_WIRE
            },
            false,
        )
        .expect_err("must reject DAG bomb");
        assert!(matches!(
            err,
            JamError::Noun(NounError::LogicalBudgetExceeded { .. })
        ));

        // Cyclic self-reference: cell at bit 0 (bits 1,0) whose head is backref to bit 0 (1,1,mat(0)=1).
        // Bits LSB-first: 1, 0, 1, 1, 1 -> 0b11101 = 0x1d.
        let cyclic = [0x1du8];
        let mut cyc_arena = NounArena::new();
        assert!(matches!(
            cue_with_budget(&mut cyc_arena, &cyclic, CueBudget::DEFAULT_WIRE, false),
            Err(JamError::InvalidBackref(0))
        ));
    }

    #[test]
    fn jam_and_cue_encoded_positions_match_hoon_accounting_and_consensus_tx_handles_deep_spine() {
        // 1. Exact bijection between `jam().encoded_positions` and
        //    `cue_with_budget_metrics().encoded_positions` across atoms, cells, and backrefs.
        let mut arena = NounArena::new();
        let big = arena.atom_bytes_le(&[0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44, 0x55]);
        let pair = arena.cell(big, big); // 1 cell + 1 big atom + 1 backref = 3 positions
        let root = arena.cell(pair, pair); // 1 cell + 3 (head) + 1 backref (tail) = 5 positions
        let jammed = jam(&arena, root).expect("jam shared");
        assert_eq!(jammed.encoded_positions, 5);

        let mut decode_arena = NounArena::new();
        let metrics =
            cue_with_budget_metrics(&mut decode_arena, &jammed.bytes, CueBudget::DEFAULT_WIRE, true)
                .expect("cue shared");
        assert_eq!(metrics.encoded_positions, jammed.encoded_positions);

        // 2. S1 deep right-nested spine of 65,537 cells:
        //    - DEFAULT_WIRE rejects at 65,536 (matching nockchain master NETWORK_CUE_MAX_DEPTH).
        //    - CONSENSUS_TX decodes iteratively and preserves exact encoded_positions (131,075).
        let mut deep_arena = NounArena::new();
        let zero = deep_arena.atom_u64(0);
        let mut cur = zero;
        for _ in 0..65_537 {
            cur = deep_arena.cell(zero, cur);
        }
        let deep_jam = jam(&deep_arena, cur).expect("jam 65537 spine");
        assert_eq!(deep_jam.encoded_positions, 65_537 * 2 + 1);

        let mut wire_arena = NounArena::new();
        let wire_err = cue_with_budget(
            &mut wire_arena,
            &deep_jam.bytes,
            CueBudget::DEFAULT_WIRE,
            true,
        )
        .expect_err("DEFAULT_WIRE must reject depth 65,537");
        assert!(matches!(
            wire_err,
            JamError::Noun(NounError::DepthExceeded { limit: 65_536, .. })
        ));

        let mut cons_arena = NounArena::new();
        let cons_metrics = cue_with_budget_metrics(
            &mut cons_arena,
            &deep_jam.bytes,
            CueBudget::CONSENSUS_TX,
            true,
        )
        .expect("CONSENSUS_TX must decode depth 65,537 iteratively");
        assert_eq!(cons_metrics.encoded_positions, deep_jam.encoded_positions);
        assert_eq!(cons_arena.depth(cons_metrics.root), 65_537);
        let rejam = jam(&cons_arena, cons_metrics.root).expect("rejam 65537 spine");
        assert_eq!(rejam, deep_jam);
    }

    #[test]
    fn wire_and_consensus_physical_node_caps_match_upstream_4m() {
        assert_eq!(CueBudget::DEFAULT_WIRE.max_physical_nodes, 4_000_000);
        assert_eq!(CueBudget::CONSENSUS_TX.max_physical_nodes, 4_000_000);
        // Mempool budget remains strictly <= wire budget.
        assert!(CueBudget::MEMPOOL_TX.max_physical_nodes <= CueBudget::DEFAULT_WIRE.max_physical_nodes);
    }
}
