//! Safe, DAG-preserving arena representation of Nock nouns (`NounArena` + `NounId`).
//!
//! Security & performance properties:
//! - `#![forbid(unsafe_code)]`: zero raw pointers, zero `NockStack`, zero PMA.
//! - Every `Node` caches its 128-bit structural hash, exact logical tree node count
//!   (saturating), and tree depth at construction time, so DAG bombs (`2^k` logical
//!   nodes from `k` shared cells) and deep chains are detected in O(1) before any walk.
//! - All traversals (`nouns_equal`, `dor`, `hash_noun_varlen`, `hashable_noun_digest`)
//!   are strictly iterative with explicit node budgets and zero call-stack recursion.

use std::cmp::Ordering;
use std::ops::Range;

use num_bigint::BigUint;
use thiserror::Error;

use crate::belt::{based_check, Belt, FieldError};
use crate::tip5::{hash_leaf_belt, hash_pair, hash_varlen, Digest};

/// Default logical-node budget for hashing/walking untrusted nouns (`2^20` = 1,048,576).
pub const DEFAULT_MAX_LOGICAL_NODES: u64 = 1 << 20;

/// Compact 32-bit index into a [`NounArena`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[repr(transparent)]
pub struct NounId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NounError {
    #[error("expected atom, got cell")]
    ExpectedAtom,
    #[error("expected cell, got atom")]
    ExpectedCell,
    #[error("atom exceeds u64 range")]
    AtomTooLarge,
    #[error("invalid field element: {0}")]
    Field(#[from] FieldError),
    #[error("logical noun expansion {actual} exceeds budget {limit}")]
    LogicalBudgetExceeded { actual: u64, limit: u64 },
    #[error("noun arena physical node limit {limit} exceeded")]
    PhysicalBudgetExceeded { limit: usize },
    #[error("noun depth {actual} exceeds limit {limit}")]
    DepthExceeded { actual: u32, limit: u32 },
    #[error("cumulative atom byte limit {limit} exceeded")]
    AtomBytesExceeded { limit: usize },
    #[error("invalid noun id {0}")]
    InvalidId(u32),
    #[error("malformed noun structure: {0}")]
    Malformed(&'static str),
}

#[derive(Clone, Debug)]
enum NodeKind {
    SmallAtom(u64),
    BigAtom(Range<usize>),
    Cell { head: NounId, tail: NounId },
}

#[derive(Clone, Debug)]
struct Node {
    kind: NodeKind,
    hash128: u128,
    logical_nodes: u64,
    depth: u32,
}

/// Arena storing an immutable DAG of Nock nouns with precomputed structural metadata.
#[derive(Clone, Debug, Default)]
pub struct NounArena {
    nodes: Vec<Node>,
    atom_bytes: Vec<u8>,
}

impl NounArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(nodes: usize, atom_bytes: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(nodes),
            atom_bytes: Vec::with_capacity(atom_bytes),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn atom_bytes_len(&self) -> usize {
        self.atom_bytes.len()
    }

    /// Allocate a `u64` atom.
    #[inline]
    pub fn atom_u64(&mut self, value: u64) -> NounId {
        let id = NounId(self.nodes.len() as u32);
        self.nodes.push(Node {
            kind: NodeKind::SmallAtom(value),
            hash128: hash_u64_atom_128(value),
            logical_nodes: 1,
            depth: 0,
        });
        id
    }

    /// Allocate an atom from canonical little-endian bytes (trailing zeros are trimmed).
    pub fn atom_bytes_le(&mut self, raw: &[u8]) -> NounId {
        let trimmed_len = raw.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let trimmed = &raw[..trimmed_len];
        if trimmed.len() <= 8 {
            let mut buf = [0u8; 8];
            buf[..trimmed.len()].copy_from_slice(trimmed);
            return self.atom_u64(u64::from_le_bytes(buf));
        }
        let start = self.atom_bytes.len();
        self.atom_bytes.extend_from_slice(trimmed);
        let end = self.atom_bytes.len();
        let hash128 = hash_big_atom_128(trimmed);
        let id = NounId(self.nodes.len() as u32);
        self.nodes.push(Node {
            kind: NodeKind::BigAtom(start..end),
            hash128,
            logical_nodes: 1,
            depth: 0,
        });
        id
    }

    /// Allocate an atom from an arbitrary-precision `BigUint`.
    pub fn atom_biguint(&mut self, value: &BigUint) -> NounId {
        let bytes = value.to_bytes_le();
        self.atom_bytes_le(&bytes)
    }

    /// Allocate a Hoon cord (ASCII tag like `%full` or `%pkh`) as an atom.
    #[inline]
    pub fn cord(&mut self, s: &str) -> NounId {
        self.atom_bytes_le(s.as_bytes())
    }

    /// Allocate a cell `[head tail]`.
    #[inline]
    pub fn cell(&mut self, head: NounId, tail: NounId) -> NounId {
        let h = &self.nodes[head.0 as usize];
        let t = &self.nodes[tail.0 as usize];
        let hash128 = hash_cell_128(h.hash128, t.hash128);
        let logical_nodes = h
            .logical_nodes
            .saturating_add(t.logical_nodes)
            .saturating_add(1);
        let depth = h.depth.max(t.depth).saturating_add(1);
        let id = NounId(self.nodes.len() as u32);
        self.nodes.push(Node {
            kind: NodeKind::Cell { head, tail },
            hash128,
            logical_nodes,
            depth,
        });
        id
    }

    /// Build a right-associated tuple `[a b c]` = `[a [b c]]`. Empty slice yields atom `0`.
    pub fn tuple(&mut self, items: &[NounId]) -> NounId {
        let mut iter = items.iter().rev();
        let Some(&last) = iter.next() else {
            return self.atom_u64(0);
        };
        let mut acc = last;
        for &item in iter {
            acc = self.cell(item, acc);
        }
        acc
    }

    /// Build a proper null-terminated Hoon list `[a [b ... 0]]`.
    pub fn list(&mut self, items: &[NounId]) -> NounId {
        let mut acc = self.atom_u64(0);
        for &item in items.iter().rev() {
            acc = self.cell(item, acc);
        }
        acc
    }

    #[inline]
    fn node(&self, id: NounId) -> Result<&Node, NounError> {
        self.nodes
            .get(id.0 as usize)
            .ok_or(NounError::InvalidId(id.0))
    }

    #[inline]
    pub fn is_atom(&self, id: NounId) -> bool {
        matches!(
            self.nodes.get(id.0 as usize).map(|n| &n.kind),
            Some(NodeKind::SmallAtom(_) | NodeKind::BigAtom(_))
        )
    }

    #[inline]
    pub fn is_cell(&self, id: NounId) -> bool {
        matches!(
            self.nodes.get(id.0 as usize).map(|n| &n.kind),
            Some(NodeKind::Cell { .. })
        )
    }

    #[inline]
    pub fn hash128(&self, id: NounId) -> u128 {
        self.nodes[id.0 as usize].hash128
    }

    #[inline]
    pub fn logical_nodes(&self, id: NounId) -> u64 {
        self.nodes[id.0 as usize].logical_nodes
    }

    #[inline]
    pub fn depth(&self, id: NounId) -> u32 {
        self.nodes[id.0 as usize].depth
    }

    #[inline]
    pub fn as_cell(&self, id: NounId) -> Result<(NounId, NounId), NounError> {
        match self.node(id)?.kind {
            NodeKind::Cell { head, tail } => Ok((head, tail)),
            _ => Err(NounError::ExpectedCell),
        }
    }

    #[inline]
    pub fn as_u64(&self, id: NounId) -> Result<u64, NounError> {
        match self.node(id)?.kind {
            NodeKind::SmallAtom(v) => Ok(v),
            NodeKind::BigAtom(_) => Err(NounError::AtomTooLarge),
            NodeKind::Cell { .. } => Err(NounError::ExpectedAtom),
        }
    }

    #[inline]
    pub fn as_belt(&self, id: NounId) -> Result<Belt, NounError> {
        let v = self.as_u64(id)?;
        Ok(Belt::new(v)?)
    }

    /// Decode a Hoon loobean (`0` = `true` / `%.y`, `1` = `false` / `%.n`).
    #[inline]
    pub fn as_loobean(&self, id: NounId) -> Result<bool, NounError> {
        match self.as_u64(id)? {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(NounError::Malformed("expected loobean (0 or 1)")),
        }
    }

    /// Extract canonical little-endian bytes of an atom (no trailing zero bytes; `0` => empty slice).
    pub fn as_atom_bytes_le(&self, id: NounId) -> Result<Vec<u8>, NounError> {
        match &self.node(id)?.kind {
            NodeKind::SmallAtom(0) => Ok(Vec::new()),
            NodeKind::SmallAtom(v) => {
                let bytes = v.to_le_bytes();
                let len = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
                Ok(bytes[..len].to_vec())
            }
            NodeKind::BigAtom(range) => Ok(self.atom_bytes[range.clone()].to_vec()),
            NodeKind::Cell { .. } => Err(NounError::ExpectedAtom),
        }
    }

    /// Borrow canonical LE bytes of a `BigAtom`, or return `SmallAtom(u64)`.
    #[inline]
    pub(crate) fn atom_repr(&self, id: NounId) -> Result<AtomView<'_>, NounError> {
        match &self.node(id)?.kind {
            NodeKind::SmallAtom(v) => Ok(AtomView::Small(*v)),
            NodeKind::BigAtom(range) => Ok(AtomView::Big(&self.atom_bytes[range.clone()])),
            NodeKind::Cell { .. } => Err(NounError::ExpectedAtom),
        }
    }

    pub fn as_biguint(&self, id: NounId) -> Result<BigUint, NounError> {
        match self.atom_repr(id)? {
            AtomView::Small(v) => Ok(BigUint::from(v)),
            AtomView::Big(bytes) => Ok(BigUint::from_bytes_le(bytes)),
        }
    }

    /// Number of bits required to represent an atom (`met 0 a`); `0` for atom `0`.
    pub fn atom_bit_len(&self, id: NounId) -> Result<usize, NounError> {
        match self.atom_repr(id)? {
            AtomView::Small(v) => Ok(met0_u64(v)),
            AtomView::Big(bytes) => {
                let Some(&last) = bytes.last() else {
                    return Ok(0);
                };
                Ok((bytes.len() - 1) * 8 + (8 - last.leading_zeros() as usize))
            }
        }
    }

    /// Unpack a right-associated `N`-tuple `[a_0 a_1 ... a_{N-1}]`.
    pub fn as_tuple<const N: usize>(&self, mut id: NounId) -> Result<[NounId; N], NounError> {
        const { assert!(N >= 2) };
        let mut out = [NounId(0); N];
        for slot in out.iter_mut().take(N - 1) {
            let (h, t) = self.as_cell(id)?;
            *slot = h;
            id = t;
        }
        out[N - 1] = id;
        Ok(out)
    }

    /// Unpack a proper null-terminated Hoon list `[a_0 [a_1 ... 0]]` iteratively.
    pub fn as_list(&self, mut id: NounId, max_items: usize) -> Result<Vec<NounId>, NounError> {
        let mut items = Vec::new();
        loop {
            if self.is_atom(id) {
                if self.as_u64(id)? != 0 {
                    return Err(NounError::Malformed("non-zero list terminator"));
                }
                return Ok(items);
            }
            if items.len() >= max_items {
                return Err(NounError::Malformed("list exceeds max_items"));
            }
            let (h, t) = self.as_cell(id)?;
            items.push(h);
            id = t;
        }
    }

    /// Decode a Hoon `unit` (`~` = `0` => `None`, `[~ val]` = `[0 val]` => `Some(val)`).
    pub fn as_unit(&self, id: NounId) -> Result<Option<NounId>, NounError> {
        if self.is_atom(id) {
            if self.as_u64(id)? == 0 {
                return Ok(None);
            }
            return Err(NounError::Malformed("invalid non-zero unit atom"));
        }
        let (h, t) = self.as_cell(id)?;
        if self.as_u64(h)? != 0 {
            return Err(NounError::Malformed("unit head must be 0"));
        }
        Ok(Some(t))
    }

    /// Decode a 5-belt Tip5 `Digest` tuple `[b0 b1 b2 b3 b4]`.
    pub fn as_digest(&self, id: NounId) -> Result<Digest, NounError> {
        let parts = self.as_tuple::<5>(id)?;
        Ok(Digest([
            self.as_belt(parts[0])?,
            self.as_belt(parts[1])?,
            self.as_belt(parts[2])?,
            self.as_belt(parts[3])?,
            self.as_belt(parts[4])?,
        ]))
    }

    /// Encode a `Digest` as `[b0 b1 b2 b3 b4]`.
    pub fn encode_digest(&mut self, d: &Digest) -> NounId {
        let ids = [
            self.atom_u64(d.0[0].as_u64()),
            self.atom_u64(d.0[1].as_u64()),
            self.atom_u64(d.0[2].as_u64()),
            self.atom_u64(d.0[3].as_u64()),
            self.atom_u64(d.0[4].as_u64()),
        ];
        self.tuple(&ids)
    }

    /// Iterative structural equality check with O(1) `NounId`, `hash128`, and zero-alloc atom/small-cell fast paths.
    pub fn nouns_equal(&self, a: NounId, b: NounId) -> bool {
        if a == b {
            return true;
        }
        let na = &self.nodes[a.0 as usize];
        let nb = &self.nodes[b.0 as usize];
        if na.hash128 != nb.hash128 {
            return false;
        }
        let mut stack: smallvec::SmallVec<[(NounId, NounId); 16]> = match (&na.kind, &nb.kind) {
            (NodeKind::SmallAtom(vx), NodeKind::SmallAtom(vy)) => return vx == vy,
            (NodeKind::BigAtom(rx), NodeKind::BigAtom(ry)) => {
                return self.atom_bytes[rx.clone()] == self.atom_bytes[ry.clone()];
            }
            (
                NodeKind::Cell {
                    head: hx,
                    tail: tx,
                },
                NodeKind::Cell {
                    head: hy,
                    tail: ty,
                },
            ) => {
                let mut s = smallvec::SmallVec::new();
                s.push((*tx, *ty));
                s.push((*hx, *hy));
                s
            }
            _ => return false,
        };
        while let Some((x, y)) = stack.pop() {
            if x == y {
                continue;
            }
            let nx = &self.nodes[x.0 as usize];
            let ny = &self.nodes[y.0 as usize];
            if nx.hash128 != ny.hash128 {
                return false;
            }
            match (&nx.kind, &ny.kind) {
                (NodeKind::SmallAtom(vx), NodeKind::SmallAtom(vy)) => {
                    if vx != vy {
                        return false;
                    }
                }
                (NodeKind::BigAtom(rx), NodeKind::BigAtom(ry)) => {
                    if self.atom_bytes[rx.clone()] != self.atom_bytes[ry.clone()] {
                        return false;
                    }
                }
                (
                    NodeKind::Cell {
                        head: hx,
                        tail: tx,
                    },
                    NodeKind::Cell {
                        head: hy,
                        tail: ty,
                    },
                ) => {
                    stack.push((*tx, *ty));
                    stack.push((*hx, *hy));
                }
                _ => return false,
            }
        }
        true
    }

    /// Iterative Hoon `++dor` structural total order (`true` iff `a <= b` in Hoon `dor`).
    ///
    /// - Atoms < Cells
    /// - Two atoms: numeric `<=`
    /// - Two cells: compare heads first; if heads equal, compare tails.
    pub fn dor(&self, mut a: NounId, mut b: NounId) -> bool {
        loop {
            if a == b || self.nouns_equal(a, b) {
                return true;
            }
            match (&self.nodes[a.0 as usize].kind, &self.nodes[b.0 as usize].kind) {
                (NodeKind::SmallAtom(x), NodeKind::SmallAtom(y)) => return x <= y,
                (NodeKind::SmallAtom(_), NodeKind::BigAtom(_)) => return true,
                (NodeKind::BigAtom(_), NodeKind::SmallAtom(_)) => return false,
                (NodeKind::BigAtom(rx), NodeKind::BigAtom(ry)) => {
                    let bx = &self.atom_bytes[rx.clone()];
                    let by = &self.atom_bytes[ry.clone()];
                    return cmp_le_bytes(bx, by) != Ordering::Greater;
                }
                (NodeKind::SmallAtom(_) | NodeKind::BigAtom(_), NodeKind::Cell { .. }) => {
                    return true;
                }
                (NodeKind::Cell { .. }, NodeKind::SmallAtom(_) | NodeKind::BigAtom(_)) => {
                    return false;
                }
                (
                    NodeKind::Cell {
                        head: ha,
                        tail: ta,
                    },
                    NodeKind::Cell {
                        head: hb,
                        tail: tb,
                    },
                ) => {
                    if self.nouns_equal(*ha, *hb) {
                        a = *ta;
                        b = *tb;
                    } else {
                        a = *ha;
                        b = *hb;
                    }
                }
            }
        }
    }

    /// Iterative, budget-bounded Tip5 `hash-noun-varlen` (`leaf_count || leaves || dyck`).
    ///
    /// Rejects any non-based atom (`>= PRIME` or `> u64`) and any noun whose logical
    /// expansion exceeds `max_logical_nodes`.
    pub fn hash_noun_varlen(&self, root: NounId, max_logical_nodes: u64) -> Result<Digest, NounError> {
        let empty = std::collections::HashMap::new();
        self.hash_noun_varlen_memo(root, max_logical_nodes, &empty)
    }

    /// Collect `(leaves, dyck)` for `root`, reusing precomputed `(leaves, dyck)` slices from
    /// `memo` whenever a memoized `NounId` is encountered while still enforcing `max_logical_nodes`.
    pub fn collect_varlen_parts_memo(
        &self,
        root: NounId,
        max_logical_nodes: u64,
        memo: &std::collections::HashMap<NounId, (Vec<Belt>, Vec<Belt>)>,
    ) -> Result<(Vec<Belt>, Vec<Belt>), NounError> {
        let logical = self.node(root)?.logical_nodes;
        if logical > max_logical_nodes {
            return Err(NounError::LogicalBudgetExceeded {
                actual: logical,
                limit: max_logical_nodes,
            });
        }

        enum Task {
            Walk(NounId),
            CloseHead,
        }

        let mut leaves: Vec<Belt> = Vec::new();
        let mut dyck: Vec<Belt> = Vec::new();
        let mut work = vec![Task::Walk(root)];
        let mut visited = 0u64;

        while let Some(task) = work.pop() {
            visited = visited.saturating_add(1);
            // Matches upstream `dfs_dyck` (`DYCK_WALK_MAX_NODES = 1 << 20`), which counts
            // `Walk(atom)`, `Walk(cell)`, and `CloseHead` (`3*L - 2` steps total).
            if visited > max_logical_nodes {
                return Err(NounError::LogicalBudgetExceeded {
                    actual: visited,
                    limit: max_logical_nodes,
                });
            }
            match task {
                Task::Walk(id) => {
                    if let Some((cached_leaves, cached_dyck)) = memo.get(&id) {
                        let sub_steps =
                            (cached_leaves.len().saturating_add(cached_dyck.len())) as u64;
                        visited = visited.saturating_add(sub_steps.saturating_sub(1));
                        if visited > max_logical_nodes {
                            return Err(NounError::LogicalBudgetExceeded {
                                actual: visited,
                                limit: max_logical_nodes,
                            });
                        }
                        leaves.extend_from_slice(cached_leaves);
                        dyck.extend_from_slice(cached_dyck);
                        continue;
                    }
                    match self.node(id)?.kind {
                        NodeKind::SmallAtom(v) => {
                            if !based_check(v) {
                                return Err(FieldError::NotBased(v).into());
                            }
                            leaves.push(Belt::from_reduced(v));
                        }
                        NodeKind::BigAtom(_) => return Err(NounError::AtomTooLarge),
                        NodeKind::Cell { head, tail } => {
                            dyck.push(Belt::ZERO);
                            work.push(Task::Walk(tail));
                            work.push(Task::CloseHead);
                            work.push(Task::Walk(head));
                        }
                    }
                }
                Task::CloseHead => dyck.push(Belt::ONE),
            }
        }

        Ok((leaves, dyck))
    }

    /// Same as [`Self::hash_noun_varlen`], substituting precomputed `(leaves, dyck)` slices from
    /// `memo` for shared sub-nouns so thousands of seeds sharing one large `NoteData` never repeat
    /// tree traversals.
    pub fn hash_noun_varlen_memo(
        &self,
        root: NounId,
        max_logical_nodes: u64,
        memo: &std::collections::HashMap<NounId, (Vec<Belt>, Vec<Belt>)>,
    ) -> Result<Digest, NounError> {
        let (leaves, dyck) = self.collect_varlen_parts_memo(root, max_logical_nodes, memo)?;
        let mut input = Vec::with_capacity(1 + leaves.len() + dyck.len());
        input.push(Belt::new(leaves.len() as u64)?);
        input.extend_from_slice(&leaves);
        input.extend_from_slice(&dyck);
        Ok(hash_varlen(&input))
    }

    /// Iterative `hashable-noun` digest:
    /// - Atom `a`: `hash_leaf_belt(a)` (`hash-varlen([1, a])`)
    /// - Cell `[h t]`: `hash_pair(hash(h), hash(t))`
    ///
    /// Memoizes by `NounId` so shared DAG nodes compute in O(physical nodes), while
    /// still enforcing `max_logical_nodes`.
    pub fn hashable_noun_digest(
        &self,
        root: NounId,
        max_logical_nodes: u64,
    ) -> Result<Digest, NounError> {
        let mut memo: std::collections::HashMap<NounId, Digest> = std::collections::HashMap::new();
        self.hashable_noun_digest_memo(root, max_logical_nodes, &mut memo)
    }

    /// Same as [`Self::hashable_noun_digest`], sharing a caller-owned `memo` across multiple
    /// roots in the same arena so wrapped backrefs `[i, X]` never re-hash shared sub-nouns `X`.
    pub fn hashable_noun_digest_memo(
        &self,
        root: NounId,
        max_logical_nodes: u64,
        memo: &mut std::collections::HashMap<NounId, Digest>,
    ) -> Result<Digest, NounError> {
        let logical = self.node(root)?.logical_nodes;
        if logical > max_logical_nodes {
            return Err(NounError::LogicalBudgetExceeded {
                actual: logical,
                limit: max_logical_nodes,
            });
        }
        if let Some(&cached) = memo.get(&root) {
            return Ok(cached);
        }

        let mut work: Vec<(NounId, bool)> = vec![(root, false)];
        while let Some((id, ready)) = work.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            match self.node(id)?.kind {
                NodeKind::SmallAtom(v) => {
                    let b = Belt::new(v)?;
                    memo.insert(id, hash_leaf_belt(b));
                }
                NodeKind::BigAtom(_) => return Err(NounError::AtomTooLarge),
                NodeKind::Cell { head, tail } => {
                    if ready {
                        let hd = memo[&head];
                        let td = memo[&tail];
                        memo.insert(id, hash_pair(hd, td));
                    } else {
                        work.push((id, true));
                        if !memo.contains_key(&tail) {
                            work.push((tail, false));
                        }
                        if !memo.contains_key(&head) {
                            work.push((head, false));
                        }
                    }
                }
            }
        }
        Ok(memo[&root])
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum AtomView<'a> {
    Small(u64),
    Big(&'a [u8]),
}

/// Number of bits needed to represent `x` (`0` for `0`).
#[inline(always)]
pub const fn met0_u64(x: u64) -> usize {
    if x == 0 {
        0
    } else {
        (64 - x.leading_zeros()) as usize
    }
}

#[inline]
fn cmp_le_bytes(a: &[u8], b: &[u8]) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Equal => {
            for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                match x.cmp(&y) {
                    Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn mix_pair_128(tag: u64, a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> u128 {
    let lo = splitmix64(
        tag ^ splitmix64(a_lo)
            ^ splitmix64(a_hi.rotate_left(17))
            ^ splitmix64(b_lo.wrapping_mul(0xd6e8_feb8_6659_fd93))
            ^ splitmix64(b_hi.rotate_left(31)),
    );
    let hi = splitmix64(
        (tag ^ 0xa076_1d64_78bd_642f)
            ^ splitmix64(a_hi)
            ^ splitmix64(a_lo.rotate_left(23))
            ^ splitmix64(b_hi.wrapping_mul(0xe703_7ed1_a0b4_28db))
            ^ splitmix64(b_lo.rotate_left(41)),
    );
    ((hi as u128) << 64) | (lo as u128)
}

const ATOM_TAG_LO: u64 = 0x6174_6f6d_5f31_3238;
const ATOM_TAG_HI: u64 = 0x3832_315f_6d6f_7461;
const CELL_TAG: u64 = 0x6365_6c6c_5f31_3238;

#[inline]
fn hash_u64_atom_128(val: u64) -> u128 {
    mix_pair_128(ATOM_TAG_LO, val, ATOM_TAG_HI, val.rotate_left(29), 8)
}

fn hash_big_atom_128(trimmed: &[u8]) -> u128 {
    let mut lo = ATOM_TAG_LO ^ (trimmed.len() as u64);
    let mut hi = ATOM_TAG_HI ^ ((trimmed.len() as u64).rotate_left(32));
    for chunk in trimmed.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = u64::from_le_bytes(buf);
        lo = splitmix64(lo ^ word);
        hi = splitmix64(hi ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    ((hi as u128) << 64) | (lo as u128)
}

#[inline]
fn hash_cell_128(head_hash: u128, tail_hash: u128) -> u128 {
    mix_pair_128(
        CELL_TAG,
        head_hash as u64,
        (head_hash >> 64) as u64,
        tail_hash as u64,
        (tail_hash >> 64) as u64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tip5::hash_varlen;

    #[test]
    fn hash_noun_varlen_matches_nockchain_shape_vector() {
        let mut arena = NounArena::new();
        let n0 = arena.atom_u64(0);
        let n5 = arena.atom_u64(5);
        let n2 = arena.atom_u64(2);
        let tail = arena.cell(n5, n0);
        let root = arena.cell(n2, tail);

        let actual = arena
            .hash_noun_varlen(root, DEFAULT_MAX_LOGICAL_NODES)
            .expect("hash");
        let expected = hash_varlen(&[
            Belt::from_reduced(3),
            Belt::from_reduced(2),
            Belt::from_reduced(5),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
            Belt::from_reduced(1),
            Belt::from_reduced(0),
            Belt::from_reduced(1),
        ]);
        assert_eq!(actual, expected);
    }

    #[test]
    fn dag_bomb_is_rejected_in_constant_time() {
        let mut arena = NounArena::new();
        let mut n = arena.atom_u64(0);
        for _ in 0..40 {
            n = arena.cell(n, n);
        }
        assert!(arena.logical_nodes(n) > DEFAULT_MAX_LOGICAL_NODES);
        assert!(matches!(
            arena.hash_noun_varlen(n, DEFAULT_MAX_LOGICAL_NODES),
            Err(NounError::LogicalBudgetExceeded { .. })
        ));
    }

    #[test]
    fn deep_chain_hashes_iteratively_without_stack_overflow() {
        let depth = 100_000usize;
        let mut arena = NounArena::new();
        let mut n = arena.atom_u64(0);
        for i in 0..depth {
            let v = arena.atom_u64(1 + (i as u64 % 63));
            n = arena.cell(v, n);
        }
        let d = arena
            .hash_noun_varlen(n, 500_000)
            .expect("deep chain hashes");
        assert_ne!(d, Digest::ZERO);
    }

    #[test]
    fn hash_noun_varlen_matches_upstream_dfs_dyck_exact_boundary() {
        // Upstream `dfs_dyck` (`DYCK_WALK_MAX_NODES = 1 << 20 = 1_048_576`) counts
        // `Walk(atom) + Walk(cell) + CloseHead = 3*L - 2` steps:
        // - L = 349_526 => 3*349_526 - 2 = 1_048_576 (exact budget, MUST pass)
        // - L = 349_527 => 3*349_527 - 2 = 1_048_579 (over budget, MUST fail)
        let mut arena = NounArena::new();
        let z = arena.atom_u64(0);
        let mut ok_chain = z;
        for _ in 0..349_525 {
            ok_chain = arena.cell(z, ok_chain);
        }
        assert!(
            arena
                .hash_noun_varlen(ok_chain, DEFAULT_MAX_LOGICAL_NODES)
                .is_ok(),
            "L = 349_526 (3L-2 = 1_048_576) MUST pass exact dfs_dyck boundary"
        );

        let over_chain = arena.cell(z, ok_chain);
        assert!(
            matches!(
                arena.hash_noun_varlen(over_chain, DEFAULT_MAX_LOGICAL_NODES),
                Err(NounError::LogicalBudgetExceeded { .. })
            ),
            "L = 349_527 (3L-2 = 1_048_579) MUST fail exact dfs_dyck boundary"
        );
    }
}
