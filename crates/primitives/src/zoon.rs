//! Canonical Hoon `z-set` and `z-map` treap containers (`zoon`) with Tip5 ordering.
//!
//! Matches Nockchain's `z-set` / `z-map` bit-for-bit:
//! - BST ordering: `gor-tip(a, b)` = `tip(a) < tip(b)` (tie-break `dor(a, b)`)
//! - Heap ordering: `mor-tip(a, b)` = `double_tip(a) < double_tip(b)` (tie-break `dor(a, b)`)
//! - Every treap operation validates canonical BST & heap order and supports exact
//!   Merkle/hashable tree hashing (`hash-set` / `hash-map`) matching Hoon!

use thiserror::Error;

use crate::noun::{NounArena, NounError, NounId, DEFAULT_MAX_LOGICAL_NODES};
use crate::tip5::{double_digest, hash_digest_varlen, hash_leaf_belt, hash_pair, Digest};
use crate::belt::Belt;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ZoonError {
    #[error("noun error: {0}")]
    Noun(#[from] NounError),
    #[error("non-canonical z-tree ordering (violates gor-tip/mor-tip invariant)")]
    NonCanonicalOrder,
    #[error("duplicate key in z-tree")]
    DuplicateKey,
    #[error("z-tree exceeds maximum item count {0}")]
    TooManyItems(usize),
}

/// Precomputed Tip5 ordering keys for a canonical `z-set` / `z-map` key noun.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct OrderedKey {
    pub noun: NounId,
    pub tip: Digest,
    pub double_tip: Digest,
}

impl OrderedKey {
    pub fn from_noun(arena: &NounArena, noun: NounId) -> Result<Self, ZoonError> {
        let tip = arena.hash_noun_varlen(noun, DEFAULT_MAX_LOGICAL_NODES)?;
        let double_tip = double_digest(tip);
        Ok(Self {
            noun,
            tip,
            double_tip,
        })
    }

    /// Construct directly from a precomputed Tip5 `hash-noun-varlen(noun)` digest.
    #[inline]
    pub fn from_prehashed(noun: NounId, tip: Digest) -> Self {
        let double_tip = double_digest(tip);
        Self {
            noun,
            tip,
            double_tip,
        }
    }

    /// Zero-allocation [`OrderedKey`] for a 5-belt `Digest` key noun.
    #[inline]
    pub fn from_digest(noun: NounId, d: &Digest) -> Self {
        Self::from_prehashed(noun, hash_digest_varlen(d))
    }

    /// Zero-allocation [`OrderedKey`] for a single `Belt` atom key noun.
    #[inline]
    pub fn from_belt(noun: NounId, b: Belt) -> Self {
        Self::from_prehashed(noun, hash_leaf_belt(b))
    }

    /// Same as [`Self::from_noun`], using precomputed `(leaves, dyck)` slices from `varlen_memo`
    /// for shared sub-nouns (`NoteData` / `NoteDataValue`) to avoid repeated subtree walks.
    pub fn from_noun_memo(
        arena: &NounArena,
        noun: NounId,
        varlen_memo: &std::collections::HashMap<NounId, (Vec<Belt>, Vec<Belt>)>,
    ) -> Result<Self, ZoonError> {
        let tip = arena.hash_noun_varlen_memo(noun, DEFAULT_MAX_LOGICAL_NODES, varlen_memo)?;
        let double_tip = double_digest(tip);
        Ok(Self {
            noun,
            tip,
            double_tip,
        })
    }

    #[inline]
    pub fn gor(&self, other: &Self, arena: &NounArena) -> bool {
        if self.tip == other.tip {
            arena.dor(self.noun, other.noun)
        } else {
            self.tip.lth_tip(&other.tip)
        }
    }

    #[inline]
    pub fn mor(&self, other: &Self, arena: &NounArena) -> bool {
        if self.double_tip == other.double_tip {
            arena.dor(self.noun, other.noun)
        } else {
            self.double_tip.lth_tip(&other.double_tip)
        }
    }
}

struct ZTreeNode<P> {
    key: OrderedKey,
    payload: P,
    left: ZTree<P>,
    right: ZTree<P>,
}

/// Generic canonical treap node matching Hoon `(z-tree P)` = `~ | [n=P l=(z-tree P) r=(z-tree P)]`.
///
/// All traversal, insertion, hashing, noun encoding, cloning, equality, `Debug`, and `Drop`
/// implementations are strictly iterative using explicit heap worklists so adversarial
/// linear-spine treaps can never overflow thread call stacks.
pub struct ZTree<P>(Option<Box<ZTreeNode<P>>>);

impl<P> Default for ZTree<P> {
    fn default() -> Self {
        Self(None)
    }
}

impl<P: std::fmt::Debug> std::fmt::Debug for ZTree<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut list = f.debug_list();
        for payload in self.iter() {
            list.entry(payload);
        }
        list.finish()
    }
}

impl<P: Clone> Clone for ZTree<P> {
    fn clone(&self) -> Self {
        enum Step<'a, P> {
            Visit(&'a ZTree<P>),
            Build(OrderedKey, P),
        }
        let mut stack = vec![Step::Visit(self)];
        let mut built: Vec<ZTree<P>> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(tree) => match tree.0.as_deref() {
                    None => built.push(Self::Empty),
                    Some(node) => {
                        stack.push(Step::Build(node.key, node.payload.clone()));
                        stack.push(Step::Visit(&node.right));
                        stack.push(Step::Visit(&node.left));
                    }
                },
                Step::Build(key, payload) => {
                    let right = built.pop().unwrap_or(Self::Empty);
                    let left = built.pop().unwrap_or(Self::Empty);
                    built.push(Self::node(key, payload, left, right));
                }
            }
        }
        built.pop().unwrap_or(Self::Empty)
    }
}

impl<P: PartialEq> PartialEq for ZTree<P> {
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        while let Some((a, b)) = stack.pop() {
            match (a.0.as_deref(), b.0.as_deref()) {
                (None, None) => {}
                (Some(na), Some(nb)) => {
                    if na.key != nb.key || na.payload != nb.payload {
                        return false;
                    }
                    stack.push((&na.right, &nb.right));
                    stack.push((&na.left, &nb.left));
                }
                _ => return false,
            }
        }
        true
    }
}

impl<P: Eq> Eq for ZTree<P> {}

impl<P> Drop for ZTree<P> {
    fn drop(&mut self) {
        let mut stack: Vec<Box<ZTreeNode<P>>> = Vec::new();
        if let Some(root) = self.0.take() {
            stack.push(root);
        }
        while let Some(mut node) = stack.pop() {
            if let Some(l) = node.left.0.take() {
                stack.push(l);
            }
            if let Some(r) = node.right.0.take() {
                stack.push(r);
            }
        }
    }
}

impl<P> ZTree<P> {
    /// Empty canonical treap (`~`).
    #[allow(non_upper_case_globals)]
    pub const Empty: Self = Self(None);

    #[inline]
    fn node(key: OrderedKey, payload: P, left: Self, right: Self) -> Self {
        Self(Some(Box::new(ZTreeNode {
            key,
            payload,
            left,
            right,
        })))
    }

    #[inline]
    fn into_inner(mut self) -> Option<Box<ZTreeNode<P>>> {
        self.0.take()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// Borrow `(payload, left, right)` of the root node, or `None` if empty.
    #[inline]
    pub fn as_node(&self) -> Option<(&P, &Self, &Self)> {
        self.0.as_deref().map(|n| (&n.payload, &n.left, &n.right))
    }

    /// Iterative pre-order count of nodes.
    pub fn len(&self) -> usize {
        let mut count = 0usize;
        let mut stack = vec![self];
        while let Some(tree) = stack.pop() {
            if let Some(node) = tree.0.as_deref() {
                count += 1;
                stack.push(&node.right);
                stack.push(&node.left);
            }
        }
        count
    }

    /// Iterative pre-order iterator over payloads.
    pub fn iter(&self) -> ZTreeIter<'_, P> {
        ZTreeIter { stack: vec![self] }
    }

    /// Iterative reverse in-order traversal matching Hoon `~(tap z-in ...)` / `~(tap z-by ...)`:
    /// visits `right`, then `node`, then `left` (strictly descending `gor-tip` order).
    pub fn tap(&self) -> Vec<&P> {
        enum Step<'a, P> {
            Visit(&'a ZTree<P>),
            Emit(&'a P),
        }
        let mut out = Vec::new();
        let mut stack = vec![Step::Visit(self)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(tree) => {
                    if let Some(node) = tree.0.as_deref() {
                        stack.push(Step::Visit(&node.left));
                        stack.push(Step::Emit(&node.payload));
                        stack.push(Step::Visit(&node.right));
                    }
                }
                Step::Emit(p) => out.push(p),
            }
        }
        out
    }

    /// Consuming reverse in-order traversal matching Hoon `~(tap z-in ...)` / `~(tap z-by ...)`:
    /// yields payloads in `right`, `node`, `left` (strictly descending `gor-tip`) order.
    pub fn into_tap(self) -> Vec<P> {
        enum Step<P> {
            Visit(ZTree<P>),
            Emit(P),
        }
        let mut out = Vec::new();
        let mut stack = vec![Step::Visit(self)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(tree) => {
                    if let Some(node) = tree.into_inner() {
                        let ZTreeNode {
                            payload,
                            left,
                            right,
                            ..
                        } = *node;
                        stack.push(Step::Visit(left));
                        stack.push(Step::Emit(payload));
                        stack.push(Step::Visit(right));
                    }
                }
                Step::Emit(p) => out.push(p),
            }
        }
        out
    }

    /// Iterative canonical treap insertion (preserving exact Hoon `++put:in` / `++put:by` shape).
    pub fn insert(self, arena: &NounArena, key: OrderedKey, payload: P) -> (Self, bool) {
        #[derive(Copy, Clone, Eq, PartialEq)]
        enum Dir {
            Left,
            Right,
        }
        struct Frame<P> {
            key: OrderedKey,
            payload: P,
            dir: Dir,
            sibling: ZTree<P>,
        }

        let mut frames: Vec<Frame<P>> = Vec::new();
        let mut cur = self;
        let (mut cur_node, added): (Box<ZTreeNode<P>>, bool) = loop {
            match cur.into_inner() {
                None => {
                    break (
                        Box::new(ZTreeNode {
                            key,
                            payload,
                            left: Self::Empty,
                            right: Self::Empty,
                        }),
                        true,
                    );
                }
                Some(node) => {
                    let ZTreeNode {
                        key: cur_key,
                        payload: cur_payload,
                        left,
                        right,
                    } = *node;
                    if arena.nouns_equal(key.noun, cur_key.noun) {
                        break (
                            Box::new(ZTreeNode {
                                key: cur_key,
                                payload,
                                left,
                                right,
                            }),
                            false,
                        );
                    }
                    if key.gor(&cur_key, arena) {
                        frames.push(Frame {
                            key: cur_key,
                            payload: cur_payload,
                            dir: Dir::Left,
                            sibling: right,
                        });
                        cur = left;
                    } else {
                        frames.push(Frame {
                            key: cur_key,
                            payload: cur_payload,
                            dir: Dir::Right,
                            sibling: left,
                        });
                        cur = right;
                    }
                }
            }
        };

        while let Some(frame) = frames.pop() {
            let ZTreeNode {
                key: ik,
                payload: ip,
                left: il,
                right: ir,
            } = *cur_node;
            cur_node = match frame.dir {
                Dir::Left => {
                    if frame.key.mor(&ik, arena) {
                        Box::new(ZTreeNode {
                            key: frame.key,
                            payload: frame.payload,
                            left: Self::node(ik, ip, il, ir),
                            right: frame.sibling,
                        })
                    } else {
                        Box::new(ZTreeNode {
                            key: ik,
                            payload: ip,
                            left: il,
                            right: Self::node(frame.key, frame.payload, ir, frame.sibling),
                        })
                    }
                }
                Dir::Right => {
                    if frame.key.mor(&ik, arena) {
                        Box::new(ZTreeNode {
                            key: frame.key,
                            payload: frame.payload,
                            left: frame.sibling,
                            right: Self::node(ik, ip, il, ir),
                        })
                    } else {
                        Box::new(ZTreeNode {
                            key: ik,
                            payload: ip,
                            left: Self::node(frame.key, frame.payload, frame.sibling, il),
                            right: ir,
                        })
                    }
                }
            };
        }

        (Self(Some(cur_node)), added)
    }

    /// Iterative hash of the treap using Hoon's `hashable` tree fold:
    /// - Empty `~` -> `hash_leaf_belt(0)`
    /// - Node `[n l r]` -> `hash_pair(hash_payload(n), hash_pair(hash(l), hash(r)))`
    pub fn hash_tree<F>(&self, hash_payload: &F) -> Digest
    where
        F: Fn(&P) -> Digest,
    {
        enum Step<'a, P> {
            Visit(&'a ZTree<P>),
            Combine(Digest),
        }
        let empty_digest = hash_leaf_belt(Belt::ZERO);
        let mut stack = vec![Step::Visit(self)];
        let mut values: Vec<Digest> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(tree) => match tree.0.as_deref() {
                    None => values.push(empty_digest),
                    Some(node) => {
                        let n_hash = hash_payload(&node.payload);
                        stack.push(Step::Combine(n_hash));
                        stack.push(Step::Visit(&node.right));
                        stack.push(Step::Visit(&node.left));
                    }
                },
                Step::Combine(n_hash) => {
                    let r_hash = values.pop().unwrap_or(empty_digest);
                    let l_hash = values.pop().unwrap_or(empty_digest);
                    values.push(hash_pair(n_hash, hash_pair(l_hash, r_hash)));
                }
            }
        }
        values.pop().unwrap_or(empty_digest)
    }

    /// Iterative encoding of this treap back into a Hoon noun `[n l r]` / `~`.
    pub fn encode_noun<F>(&self, arena: &mut NounArena, encode_payload: &F) -> NounId
    where
        F: Fn(&mut NounArena, &P) -> NounId,
    {
        enum Step<'a, P> {
            Visit(&'a ZTree<P>),
            Combine(NounId),
        }
        let mut stack = vec![Step::Visit(self)];
        let mut values: Vec<NounId> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(tree) => match tree.0.as_deref() {
                    None => values.push(arena.atom_u64(0)),
                    Some(node) => {
                        let n = encode_payload(arena, &node.payload);
                        stack.push(Step::Combine(n));
                        stack.push(Step::Visit(&node.right));
                        stack.push(Step::Visit(&node.left));
                    }
                },
                Step::Combine(n) => {
                    let r = values.pop().unwrap_or_else(|| arena.atom_u64(0));
                    let l = values.pop().unwrap_or_else(|| arena.atom_u64(0));
                    let lr = arena.cell(l, r);
                    values.push(arena.cell(n, lr));
                }
            }
        }
        values.pop().unwrap_or_else(|| arena.atom_u64(0))
    }

    /// Iterative fallible encoding of this treap into a Hoon noun `[n l r]` / `~`.
    pub fn try_encode_noun<E, F>(
        &self,
        arena: &mut NounArena,
        encode_payload: &mut F,
    ) -> Result<NounId, E>
    where
        F: FnMut(&mut NounArena, &P) -> Result<NounId, E>,
    {
        enum Step<'a, P> {
            Visit(&'a ZTree<P>),
            Combine(NounId),
        }
        let mut stack = vec![Step::Visit(self)];
        let mut values: Vec<NounId> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Visit(tree) => match tree.0.as_deref() {
                    None => values.push(arena.atom_u64(0)),
                    Some(node) => {
                        let n = encode_payload(arena, &node.payload)?;
                        stack.push(Step::Combine(n));
                        stack.push(Step::Visit(&node.right));
                        stack.push(Step::Visit(&node.left));
                    }
                },
                Step::Combine(n) => {
                    let r = values.pop().unwrap_or_else(|| arena.atom_u64(0));
                    let l = values.pop().unwrap_or_else(|| arena.atom_u64(0));
                    let lr = arena.cell(l, r);
                    values.push(arena.cell(n, lr));
                }
            }
        }
        Ok(values.pop().unwrap_or_else(|| arena.atom_u64(0)))
    }
}

pub struct ZTreeIter<'a, P> {
    stack: Vec<&'a ZTree<P>>,
}

impl<'a, P> Iterator for ZTreeIter<'a, P> {
    type Item = &'a P;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(tree) = self.stack.pop() {
            if let Some(node) = tree.0.as_deref() {
                self.stack.push(&node.right);
                self.stack.push(&node.left);
                return Some(&node.payload);
            }
        }
        None
    }
}

/// Validate that a `z-set` or `z-map` noun strictly obeys canonical `gor-tip` (BST) and
/// `mor-tip` (heap) invariants (`~(apt z-in ...)` / `~(apt z-by ...)` in `zoon.hoon`)
/// AND return all node payloads in exact Hoon `~(tap ...)` order (reverse in-order:
/// `right`, `node`, `left`, i.e. strictly descending `gor-tip` order).
///
/// `extract_key` extracts the key `NounId` from each node payload (for `z-set`, identity;
/// for `z-map`, head `p` of `[p q]`).
pub fn decode_ztree_tap_canonical<F>(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
    extract_key: F,
) -> Result<Vec<NounId>, ZoonError>
where
    F: Fn(&NounArena, NounId) -> Result<NounId, NounError>,
{
    let mut unlimited = u64::MAX;
    decode_ztree_tap_canonical_budgeted(arena, root, max_items, &mut unlimited, extract_key)
}

/// Same as [`decode_ztree_tap_canonical`], decrementing `remaining_key_logical_nodes` in O(1)
/// from each key noun's precomputed `logical_nodes` BEFORE running `OrderedKey::from_noun`
/// (`hash_noun_varlen`). Prevents shared-DAG / large-key CPU bombs inside untrusted `z-set` /
/// `z-map` trees (such as `seeds` sets wrapping shared `NoteData` maps or diamond DAGs).
pub fn decode_ztree_tap_canonical_budgeted<F>(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
    remaining_key_logical_nodes: &mut u64,
    extract_key: F,
) -> Result<Vec<NounId>, ZoonError>
where
    F: Fn(&NounArena, NounId) -> Result<NounId, NounError>,
{
    enum TapStep {
        Visit {
            node: NounId,
            lower_gor: Option<u32>,
            upper_gor: Option<u32>,
            parent_mor: Option<u32>,
        },
        Emit(NounId),
    }

    let mut count = 0usize;
    let mut keys: Vec<OrderedKey> = Vec::new();
    let mut out = Vec::new();
    let mut stack = vec![TapStep::Visit {
        node: root,
        lower_gor: None,
        upper_gor: None,
        parent_mor: None,
    }];

    while let Some(step) = stack.pop() {
        match step {
            TapStep::Emit(payload) => out.push(payload),
            TapStep::Visit {
                node,
                lower_gor,
                upper_gor,
                parent_mor,
            } => {
                if arena.is_atom(node) {
                    if arena.as_u64(node)? != 0 {
                        return Err(ZoonError::Noun(NounError::Malformed(
                            "z-tree empty leaf must be 0",
                        )));
                    }
                    continue;
                }
                count += 1;
                if count > max_items {
                    return Err(ZoonError::TooManyItems(max_items));
                }
                let [payload, left, right] = arena.as_tuple::<3>(node)?;
                let key_noun = extract_key(arena, payload)?;
                let key_logical = arena.logical_nodes(key_noun);
                if key_logical > *remaining_key_logical_nodes {
                    return Err(ZoonError::Noun(NounError::LogicalBudgetExceeded {
                        actual: key_logical,
                        limit: *remaining_key_logical_nodes,
                    }));
                }
                *remaining_key_logical_nodes -= key_logical;
                let key = OrderedKey::from_noun(arena, key_noun)?;

                if let Some(lo_idx) = lower_gor {
                    let lo = &keys[lo_idx as usize];
                    if arena.nouns_equal(key.noun, lo.noun) {
                        return Err(ZoonError::DuplicateKey);
                    }
                    if !lo.gor(&key, arena) {
                        return Err(ZoonError::NonCanonicalOrder);
                    }
                }
                if let Some(hi_idx) = upper_gor {
                    let hi = &keys[hi_idx as usize];
                    if arena.nouns_equal(key.noun, hi.noun) {
                        return Err(ZoonError::DuplicateKey);
                    }
                    if !key.gor(hi, arena) {
                        return Err(ZoonError::NonCanonicalOrder);
                    }
                }
                if let Some(pm_idx) = parent_mor {
                    let pm = &keys[pm_idx as usize];
                    if arena.nouns_equal(key.noun, pm.noun) {
                        return Err(ZoonError::DuplicateKey);
                    }
                    if !pm.mor(&key, arena) {
                        return Err(ZoonError::NonCanonicalOrder);
                    }
                }

                let key_idx = keys.len() as u32;
                keys.push(key);

                // Reverse in-order (`right`, `node`, `left`) matches Hoon `++tap`:
                // `$(a r.a, b [n.a $(a l.a)])`. Push LIFO in reverse execution order.
                stack.push(TapStep::Visit {
                    node: left,
                    lower_gor,
                    upper_gor: Some(key_idx),
                    parent_mor: Some(key_idx),
                });
                stack.push(TapStep::Emit(payload));
                stack.push(TapStep::Visit {
                    node: right,
                    lower_gor: Some(key_idx),
                    upper_gor,
                    parent_mor: Some(key_idx),
                });
            }
        }
    }
    Ok(out)
}

/// Decode and strictly validate a canonical Hoon `z-set` noun, returning items in exact
/// `~(tap z-in ...)` order (rejects non-canonical `gor-tip`/`mor-tip` trees and duplicates).
pub fn decode_zset_tap(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
) -> Result<Vec<NounId>, ZoonError> {
    decode_ztree_tap_canonical(arena, root, max_items, |_, n| Ok(n))
}

/// Budgeted variant of [`decode_zset_tap`] sharing `remaining_key_logical_nodes`.
pub fn decode_zset_tap_budgeted(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
    remaining_key_logical_nodes: &mut u64,
) -> Result<Vec<NounId>, ZoonError> {
    decode_ztree_tap_canonical_budgeted(arena, root, max_items, remaining_key_logical_nodes, |_, n| {
        Ok(n)
    })
}

/// Decode and strictly validate a canonical Hoon `z-map` noun, returning `(key, val)` pairs
/// in exact `~(tap z-by ...)` order (validating `gor-tip`/`mor-tip` on keys and rejecting
/// any duplicate keys or malformed pairs).
pub fn decode_zmap_tap(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
) -> Result<Vec<(NounId, NounId)>, ZoonError> {
    let mut unlimited = u64::MAX;
    decode_zmap_tap_budgeted(arena, root, max_items, &mut unlimited)
}

/// Budgeted variant of [`decode_zmap_tap`] sharing `remaining_key_logical_nodes`.
pub fn decode_zmap_tap_budgeted(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
    remaining_key_logical_nodes: &mut u64,
) -> Result<Vec<(NounId, NounId)>, ZoonError> {
    let nodes = decode_ztree_tap_canonical_budgeted(
        arena,
        root,
        max_items,
        remaining_key_logical_nodes,
        |a, payload| a.as_cell(payload).map(|(k, _)| k),
    )?;
    let mut out = Vec::with_capacity(nodes.len());
    for node in nodes {
        out.push(arena.as_cell(node)?);
    }
    Ok(out)
}

/// Validate that a `z-set` or `z-map` noun strictly obeys canonical `gor-tip` (BST) and
/// `mor-tip` (heap) invariants (`~(apt z-in ...)` / `~(apt z-by ...)` in `zoon.hoon`).
///
/// `extract_key` extracts the key `NounId` from each node payload (for `z-set`, identity;
/// for `z-map`, head `p` of `[p q]`).
pub fn validate_ztree_canonical<F>(
    arena: &NounArena,
    root: NounId,
    max_items: usize,
    extract_key: F,
) -> Result<(), ZoonError>
where
    F: Fn(&NounArena, NounId) -> Result<NounId, NounError>,
{
    let _ = decode_ztree_tap_canonical(arena, root, max_items, extract_key)?;
    Ok(())
}
