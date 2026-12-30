//! Nockchain v0 and v1 transactions, notes, locks, witnesses, seeds, spends, and O(N) output derivation.
//!
//! All noun decoders/encoders and Tip5 hashers match `tx-engine-0.hoon` and `tx-engine-1.hoon`
//! bit-for-bit, with `#![forbid(unsafe_code)]`, strict canonicality checks, and Rayon-parallel
//! Cheetah Schnorr verification.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Deref;
use std::sync::Arc;

use num_bigint::BigUint;
use num_traits::Zero;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::belt::{Belt, FieldError};
use crate::cheetah::{
    batch_verify_belt_schnorr_parallel, BeltSchnorrSig, CheetahError, CheetahPoint, F6lt,
    SchnorrVerifyItem, BELT_SCHNORR_LIMB_LIMIT,
};
use crate::constants::{
    BASE_FEE_NICKS, BYTHOS_PHASE_HEIGHT, COINBASE_TIMELOCK_MIN, CONSENSUS_BATCH_PHASE_HEIGHT,
    FUND_NOTE_FIRSTNAME, INPUT_FEE_DIVISOR, LOCK_MERKLE_PROOF_STUB_SENTINEL, MAX_LEAF_COUNT,
    MIN_TX_FEE_NICKS, NOTE_DATA_MAX_WORDS, PROTOCOL_FUND_ADDRESS,
};
use crate::jam::{cue_with_budget, jam, CueBudget, JamError};
use crate::noun::{NounArena, NounError, NounId, DEFAULT_MAX_LOGICAL_NODES};
use crate::tip5::{hash_leaf_belt, hash_pair, hash_varlen, Digest};
use crate::zoon::{
    decode_zmap_tap_budgeted, decode_zset_tap_budgeted, OrderedKey, ZTree, ZoonError,
};

/// Maximum cumulative decoded auxiliary payload bytes (`witness.hax` preimages + `NoteData` jammed
/// values) for mempool admission. Consensus block validation leaves auxiliary bytes unbounded
/// (with `Arc<[u8]>` `NounId` memoization) so valid Hoon blocks never split regardless of jam
/// backref sharing.
pub const MAX_TX_DECODED_AUX_BYTES: usize = 2_000_000;

/// Maximum cumulative decoded structural items (spends, `LockPrimitive` hashes, `pkh`, `hax`,
/// `seeds`, `NoteData` entries, `LockMerkleProof` paths) for mempool admission. Consensus block
/// validation leaves structural items unbounded (using `NounId` memoization caches for O(unique)
/// CPU) so valid large Hoon consolidations never split.
pub const MAX_TX_DECODED_STRUCTURAL_ITEMS: usize = 65_536;

/// Maximum cumulative logical nodes across all `z-set`/`z-map` treap keys hashed during mempool
/// decoding (guards against jam-backref amplification in `OrderedKey::from_noun`).
pub const MAX_TX_DECODED_KEY_LOGICAL_NODES: u64 = 1_048_576;

/// Little-endian ASCII Hoon `@tas` cord helper (`tas(b"full")`).
pub const fn tas(bytes: &[u8]) -> u64 {
    let mut acc = 0u64;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        acc = (acc << 8) | (bytes[i] as u64);
    }
    acc
}

pub const TAS_BN: u64 = tas(b"bn");
pub const TAS_PKH: u64 = tas(b"pkh");
pub const TAS_TIM: u64 = tas(b"tim");
pub const TAS_HAX: u64 = tas(b"hax");
pub const TAS_BRN: u64 = tas(b"brn");
pub const TAS_FULL: u64 = tas(b"full");

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TxError {
    #[error("noun error: {0}")]
    Noun(#[from] NounError),
    #[error("jam error: {0}")]
    Jam(#[from] JamError),
    #[error("zoon error: {0}")]
    Zoon(#[from] ZoonError),
    #[error("field error: {0}")]
    Field(#[from] FieldError),
    #[error("cheetah crypto error: {0}")]
    Cheetah(#[from] CheetahError),
    #[error("invalid transaction structure: {0}")]
    Malformed(&'static str),
    #[error("transaction id mismatch: declared {declared}, computed {computed}")]
    TxIdMismatch { declared: Digest, computed: Digest },
    #[error("note-data word count {actual} exceeds max {limit}")]
    NoteDataTooLarge { actual: u64, limit: u64 },
    #[error("fee {actual} below required minimum {required}")]
    FeeTooLow { actual: u64, required: u64 },
    #[error("value conservation violation")]
    ValueConservation,
    #[error("lock/witness verification failed: {0}")]
    LockFailed(&'static str),
    #[error("invalid Cheetah Schnorr signature")]
    InvalidSignature,
}

/// Hoon `bignum` = `[%bn p=(list u32)]` with canonical `0 => [%bn ~[0]]`.
#[derive(Clone, Debug, Default, Eq, PartialEq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BigNum(pub BigUint);

impl BigNum {
    pub fn zero() -> Self {
        Self(BigUint::zero())
    }

    pub fn from_u64(v: u64) -> Self {
        Self(BigUint::from(v))
    }

    /// Convert to canonical Hoon `rip-correct 5` limb list (`0` => `[0]`).
    pub fn to_u32_limbs(&self) -> Vec<u32> {
        let limbs = self.0.to_u32_digits();
        if limbs.is_empty() {
            vec![0u32]
        } else {
            limbs
        }
    }

    pub fn from_u32_limbs(limbs: &[u32]) -> Self {
        Self(BigUint::new(limbs.to_vec()))
    }

    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let (tag, list_id) = arena.as_cell(id)?;
        if arena.as_u64(tag)? != TAS_BN {
            return Err(TxError::Malformed("bignum missing %bn tag"));
        }
        let items = arena.as_list(list_id, 64)?;
        if items.is_empty() {
            return Err(TxError::Malformed("bignum limb list must not be empty"));
        }
        let mut limbs = Vec::with_capacity(items.len());
        for item in items {
            let v = arena.as_u64(item)?;
            let limb = u32::try_from(v).map_err(|_| TxError::Malformed("bignum limb > u32::MAX"))?;
            limbs.push(limb);
        }
        // Canonical Hoon `rip-correct 5` (`one.hoon:174-179`): `0 => ~[0]`, and any
        // multi-limb bignum MUST NOT have trailing zero limbs (otherwise decode -> encode
        // would silently alter the committed noun!).
        if limbs.len() > 1 && limbs.last() == Some(&0) {
            return Err(TxError::Malformed("bignum has non-canonical trailing zero limb"));
        }
        Ok(Self::from_u32_limbs(&limbs))
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> NounId {
        let tag = arena.atom_u64(TAS_BN);
        let limb_ids: Vec<NounId> = self
            .to_u32_limbs()
            .into_iter()
            .map(|l| arena.atom_u64(l as u64))
            .collect();
        let list = arena.list(&limb_ids);
        arena.cell(tag, list)
    }

    /// Encode as fixed-width 32-byte little-endian integer, saturating to `[0xff; 32]` if `>= 2^256`.
    pub fn to_le_32_saturating(&self) -> [u8; 32] {
        let bytes = self.0.to_bytes_le();
        if bytes.len() > 32 {
            return [0xffu8; 32];
        }
        let mut out = [0u8; 32];
        out[..bytes.len()].copy_from_slice(&bytes);
        out
    }
}

/// Canonical Nockchain note identifier `[first last ~]`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct NoteName {
    pub first: Digest,
    pub last: Digest,
}

impl NoteName {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let [first_id, last_id, tail_id] = arena.as_tuple::<3>(id)?;
        if arena.as_u64(tail_id)? != 0 {
            return Err(TxError::Malformed("nname trailing terminator must be 0"));
        }
        Ok(Self {
            first: arena.as_digest(first_id)?,
            last: arena.as_digest(last_id)?,
        })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> NounId {
        let f = arena.encode_digest(&self.first);
        let l = arena.encode_digest(&self.last);
        let z = arena.atom_u64(0);
        arena.tuple(&[f, l, z])
    }

    /// Zero-allocation stack-only `hash-noun-varlen` for `NoteName = [first [last 0]]`.
    #[inline]
    pub fn varlen_digest(&self) -> Digest {
        let f = self.first.0;
        let l = self.last.0;
        let input = [
            Belt::from_reduced(11),
            f[0],
            f[1],
            f[2],
            f[3],
            f[4],
            l[0],
            l[1],
            l[2],
            l[3],
            l[4],
            Belt::ZERO,
            // Dyck word for `[first [last 0]]`:
            // outer cell open (0), 5-tuple first (0,1 x4), outer head close (1),
            // inner cell open (0), 5-tuple last (0,1 x4), inner head close (1).
            Belt::ZERO,
            Belt::ZERO,
            Belt::ONE,
            Belt::ZERO,
            Belt::ONE,
            Belt::ZERO,
            Belt::ONE,
            Belt::ZERO,
            Belt::ONE,
            Belt::ONE,
            Belt::ZERO,
            Belt::ZERO,
            Belt::ONE,
            Belt::ZERO,
            Belt::ONE,
            Belt::ZERO,
            Belt::ONE,
            Belt::ZERO,
            Belt::ONE,
            Belt::ONE,
        ];
        hash_varlen(&input)
    }

    /// `hashable:nname = [hash+first, hash+last, leaf+~]`.
    pub fn hash_digest(&self) -> Digest {
        hash_pair(self.first, hash_pair(self.last, hash_leaf_belt(Belt::ZERO)))
    }

    /// Fixed-width 80-byte key for MDBX `(first || last)`.
    pub fn to_key_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        out[..40].copy_from_slice(&self.first.to_key_bytes());
        out[40..].copy_from_slice(&self.last.to_key_bytes());
        out
    }

    /// Canonical v0 `nname` (`tx-engine-0.hoon:372-403`):
    /// `first = hash([leaf+0, leaf+has_tl, hash(lock_v0), leaf+0])`
    /// `last  = hash([leaf+0, hash(source), hash(timelock), leaf+0])`
    pub fn v0(
        owners: &LockV0,
        source: &Source,
        timelock: &TimeLockIntent,
    ) -> Result<Self, TxError> {
        let canonical_tl = timelock.into_canonical_timelock();
        let has_tl_loobean = if canonical_tl.0.is_some() {
            Belt::ZERO // %.y
        } else {
            Belt::ONE // %.n
        };
        let first = hash_pair(
            hash_leaf_belt(Belt::ZERO),
            hash_pair(
                hash_leaf_belt(has_tl_loobean),
                hash_pair(owners.hash_digest()?, hash_leaf_belt(Belt::ZERO)),
            ),
        );
        let last = hash_pair(
            hash_leaf_belt(Belt::ZERO),
            hash_pair(
                source.hash_digest(),
                hash_pair(canonical_tl.hash_digest()?, hash_leaf_belt(Belt::ZERO)),
            ),
        );
        Ok(Self { first, last })
    }

    pub fn from_key_bytes(bytes: &[u8; 80]) -> Result<Self, FieldError> {
        let mut f = [0u8; 40];
        let mut l = [0u8; 40];
        f.copy_from_slice(&bytes[..40]);
        l.copy_from_slice(&bytes[40..]);
        Ok(Self {
            first: Digest::from_key_bytes(&f)?,
            last: Digest::from_key_bytes(&l)?,
        })
    }

    /// v1 `first-name(lock_root) = hash-hashable([leaf+& hash+lock-root])` (`& = 0`).
    pub fn v1_first_from_lock_root(lock_root: Digest) -> Digest {
        hash_pair(hash_leaf_belt(Belt::ZERO), lock_root)
    }

    /// v1 `last-name(source) = hash-hashable([leaf+& (hashable:source source) leaf+~])`.
    pub fn v1_last_from_source(source: &Source) -> Digest {
        hash_pair(
            hash_leaf_belt(Belt::ZERO),
            hash_pair(source.hash_digest(), hash_leaf_belt(Belt::ZERO)),
        )
    }

    /// Construct canonical v1 `NoteName` from `lock_root` and `source`.
    pub fn v1(lock_root: Digest, source: &Source) -> Self {
        Self {
            first: Self::v1_first_from_lock_root(lock_root),
            last: Self::v1_last_from_source(source),
        }
    }
}

/// Note provenance `[hash is-coinbase]`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Source {
    pub hash: Digest,
    pub is_coinbase: bool,
}

impl Source {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let (h, cb) = arena.as_cell(id)?;
        Ok(Self {
            hash: arena.as_digest(h)?,
            is_coinbase: arena.as_loobean(cb)?,
        })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> NounId {
        let h = arena.encode_digest(&self.hash);
        let cb = arena.atom_u64(if self.is_coinbase { 0 } else { 1 });
        arena.cell(h, cb)
    }

    pub fn hash_digest(&self) -> Digest {
        let cb_belt = if self.is_coinbase { Belt::ZERO } else { Belt::ONE };
        hash_pair(self.hash, hash_leaf_belt(cb_belt))
    }

    pub fn hash_unit_digest(opt: Option<&Self>) -> Digest {
        match opt {
            None => hash_leaf_belt(Belt::ZERO),
            Some(src) => hash_pair(hash_leaf_belt(Belt::ZERO), src.hash_digest()),
        }
    }
}

/// Inclusive height bounds `[min=(unit @) max=(unit @)]`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct TimeLockRange {
    pub min: Option<u64>,
    pub max: Option<u64>,
}

impl TimeLockRange {
    /// Canonical v0 `new:timelock-range` (`tx-engine-0.hoon:1353-1361`):
    /// maps `[~ 0]` to `~`, preserving Hoon's exact dual-zero behavior where
    /// `new([~ 0], [~ 0])` substitutes the original sample `min` on line 1360 -> `[~ 0, ~]`.
    ///
    /// MUST ONLY be used by v0 `fix_absolute` / `merge`; NEVER on noun decode or
    /// `convert-from-intent` (where `[~ 0]` is preserved verbatim!).
    pub fn new_v0_normalized(min: Option<u64>, max: Option<u64>) -> Self {
        let mut range = Self { min, max };
        if range.min == Some(0) {
            range = Self { min: None, max };
        }
        if range.max == Some(0) {
            range = Self { min, max: None };
        }
        range
    }

    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let (min_id, max_id) = arena.as_cell(id)?;
        let min = match arena.as_unit(min_id)? {
            None => None,
            Some(v) => Some(arena.as_belt(v)?.as_u64()),
        };
        let max = match arena.as_unit(max_id)? {
            None => None,
            Some(v) => Some(arena.as_belt(v)?.as_u64()),
        };
        Ok(Self { min, max })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> NounId {
        let min_id = encode_unit_u64(arena, self.min);
        let max_id = encode_unit_u64(arena, self.max);
        arena.cell(min_id, max_id)
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let hash_opt = |opt: Option<u64>| -> Result<Digest, TxError> {
            match opt {
                None => Ok(hash_leaf_belt(Belt::ZERO)),
                Some(v) => {
                    let b = Belt::new(v)?;
                    Ok(hash_pair(hash_leaf_belt(Belt::ZERO), hash_leaf_belt(b)))
                }
            }
        };
        Ok(hash_pair(hash_opt(self.min)?, hash_opt(self.max)?))
    }
}

fn encode_unit_u64(arena: &mut NounArena, opt: Option<u64>) -> NounId {
    match opt {
        None => arena.atom_u64(0),
        Some(v) => {
            let z = arena.atom_u64(0);
            let n = arena.atom_u64(v);
            arena.cell(z, n)
        }
    }
}

/// `(unit [absolute=TimeLockRange relative=TimeLockRange])` used in v0 notes & seeds.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct TimeLockIntent(pub Option<(TimeLockRange, TimeLockRange)>);

impl TimeLockIntent {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        match arena.as_unit(id)? {
            None => Ok(Self(None)),
            Some(pair) => {
                let (abs_id, rel_id) = arena.as_cell(pair)?;
                Ok(Self(Some((
                    TimeLockRange::decode_noun(arena, abs_id)?,
                    TimeLockRange::decode_noun(arena, rel_id)?,
                ))))
            }
        }
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> NounId {
        match self.0 {
            None => arena.atom_u64(0),
            Some((abs, rel)) => {
                let z = arena.atom_u64(0);
                let a = abs.encode_noun(arena);
                let r = rel.encode_noun(arena);
                let pair = arena.cell(a, r);
                arena.cell(z, pair)
            }
        }
    }

    /// Exact Hoon `convert-from-intent:timelock` (`tx-engine-0.hoon:1310-1314`):
    /// collapses ONLY `[~ [~ ~] [~ ~]]` -> `~`, preserving any `[~ 0]` bounds verbatim.
    pub fn into_canonical_timelock(self) -> Self {
        match self.0 {
            None => Self(None),
            Some((abs, rel)) => {
                if abs.min.is_none()
                    && abs.max.is_none()
                    && rel.min.is_none()
                    && rel.max.is_none()
                {
                    Self(None)
                } else {
                    Self(Some((abs, rel)))
                }
            }
        }
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        match self.0 {
            None => Ok(hash_leaf_belt(Belt::ZERO)),
            Some((abs, rel)) => Ok(hash_pair(
                hash_leaf_belt(Belt::ZERO),
                hash_pair(abs.hash_digest()?, rel.hash_digest()?),
            )),
        }
    }
}

/// Decode a Cheetah affine pubkey `[x=[b0..b5] y=[b0..b5] inf=?]`.
pub fn decode_cheetah_point(arena: &NounArena, id: NounId) -> Result<CheetahPoint, TxError> {
    let [x_id, y_id, inf_id] = arena.as_tuple::<3>(id)?;
    let x_parts = arena.as_tuple::<6>(x_id)?;
    let y_parts = arena.as_tuple::<6>(y_id)?;
    let x = F6lt([
        arena.as_belt(x_parts[0])?,
        arena.as_belt(x_parts[1])?,
        arena.as_belt(x_parts[2])?,
        arena.as_belt(x_parts[3])?,
        arena.as_belt(x_parts[4])?,
        arena.as_belt(x_parts[5])?,
    ]);
    let y = F6lt([
        arena.as_belt(y_parts[0])?,
        arena.as_belt(y_parts[1])?,
        arena.as_belt(y_parts[2])?,
        arena.as_belt(y_parts[3])?,
        arena.as_belt(y_parts[4])?,
        arena.as_belt(y_parts[5])?,
    ]);
    let inf = arena.as_loobean(inf_id)?;
    Ok(CheetahPoint { x, y, inf })
}

pub fn encode_cheetah_point(arena: &mut NounArena, pt: &CheetahPoint) -> NounId {
    let xs = pt.x.0.map(|b| arena.atom_u64(b.as_u64()));
    let ys = pt.y.0.map(|b| arena.atom_u64(b.as_u64()));
    let x_n = arena.tuple(&xs);
    let y_n = arena.tuple(&ys);
    let inf_n = arena.atom_u64(if pt.inf { 0 } else { 1 });
    arena.tuple(&[x_n, y_n, inf_n])
}

/// Canonical Tip5 hash of a Cheetah pubkey (`hash-noun-varlen(pubkey_noun)`), computed directly
/// on the stack without allocating a temporary `NounArena`.
pub fn hash_cheetah_pubkey(pt: &CheetahPoint) -> Result<Digest, TxError> {
    let x = pt.x.0;
    let y = pt.y.0;
    let inf = if pt.inf { Belt::ZERO } else { Belt::ONE };
    // Right-associated `[x_6tuple [y_6tuple inf]]`: 13 leaves, 24 dyck belts (`1 + 13 + 24 = 38`).
    let input = [
        Belt::from_reduced(13),
        x[0],
        x[1],
        x[2],
        x[3],
        x[4],
        x[5],
        y[0],
        y[1],
        y[2],
        y[3],
        y[4],
        y[5],
        inf,
        // outer cell open (0), 6-tuple x (0,1 x5), outer head close (1)
        Belt::ZERO,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ONE,
        // inner cell open (0), 6-tuple y (0,1 x5), inner head close (1)
        Belt::ZERO,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ONE,
    ];
    Ok(hash_varlen(&input))
}

/// Decode a `belt-schnorr` signature `[chal=t8 sig=t8]`, enforcing `based:belt-schnorr:cheetah`
/// (`limb < 2^32` for every limb of `chal` and `sig`; `hoon/common/ztd/three.hoon:1775-1791`).
pub fn decode_schnorr_sig(arena: &NounArena, id: NounId) -> Result<BeltSchnorrSig, TxError> {
    let (chal_id, sig_id) = arena.as_cell(id)?;
    let c_parts = arena.as_tuple::<8>(chal_id)?;
    let s_parts = arena.as_tuple::<8>(sig_id)?;
    let mut chal = [Belt::ZERO; 8];
    let mut sig = [Belt::ZERO; 8];
    for i in 0..8 {
        let cb = arena.as_belt(c_parts[i])?;
        if cb.as_u64() >= BELT_SCHNORR_LIMB_LIMIT {
            return Err(CheetahError::NonCanonicalLimb(cb.as_u64()).into());
        }
        let sb = arena.as_belt(s_parts[i])?;
        if sb.as_u64() >= BELT_SCHNORR_LIMB_LIMIT {
            return Err(CheetahError::NonCanonicalLimb(sb.as_u64()).into());
        }
        chal[i] = cb;
        sig[i] = sb;
    }
    Ok(BeltSchnorrSig { chal, sig })
}

pub fn encode_schnorr_sig(arena: &mut NounArena, s: &BeltSchnorrSig) -> NounId {
    let cs = s.chal.map(|b| arena.atom_u64(b.as_u64()));
    let ss = s.sig.map(|b| arena.atom_u64(b.as_u64()));
    let c_n = arena.tuple(&cs);
    let s_n = arena.tuple(&ss);
    arena.cell(c_n, s_n)
}

/// Canonical Tip5 hash of a `BeltSchnorrSig` (`hash-noun-varlen([chal sig])`), computed directly
/// on the stack without allocating a temporary `NounArena`.
pub fn hash_schnorr_sig(s: &BeltSchnorrSig) -> Result<Digest, TxError> {
    let c = s.chal;
    let sg = s.sig;
    // `[chal_8tuple sig_8tuple]`: 16 leaves, 30 dyck belts (`1 + 16 + 30 = 47`).
    let input = [
        Belt::from_reduced(16),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        sg[0],
        sg[1],
        sg[2],
        sg[3],
        sg[4],
        sg[5],
        sg[6],
        sg[7],
        // outer cell open (0), 8-tuple chal (0,1 x7), outer head close (1), 8-tuple sig (0,1 x7)
        Belt::ZERO,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
    ];
    Ok(hash_varlen(&input))
}

/// Count atom leaves in a noun iteratively with DAG memoization by `NounId` (Hoon `num-of-leaves`).
///
/// Runs in O(physical nodes) time and memory with zero recursion, using `saturating_add` so
/// shared DAGs compute the exact logical leaf count without exponential blowup.
pub fn count_noun_leaves(arena: &NounArena, root: NounId) -> Result<u64, NounError> {
    if arena.is_atom(root) {
        return Ok(1);
    }
    let mut memo: HashMap<NounId, u64> = HashMap::new();
    count_noun_leaves_memo(arena, root, &mut memo)
}

/// Same as [`count_noun_leaves`], reusing a caller-provided transaction-wide `NounId` memo table
/// so thousands of spends wrapping one shared sub-noun traverse that sub-noun at most once.
pub fn count_noun_leaves_memo(
    arena: &NounArena,
    root: NounId,
    memo: &mut HashMap<NounId, u64>,
) -> Result<u64, NounError> {
    if let Some(&cached) = memo.get(&root) {
        return Ok(cached);
    }
    if arena.is_atom(root) {
        memo.insert(root, 1);
        return Ok(1);
    }
    let mut work: Vec<(NounId, bool)> = vec![(root, false)];
    while let Some((id, ready)) = work.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if arena.is_atom(id) {
            memo.insert(id, 1);
            continue;
        }
        let (head, tail) = arena.as_cell(id)?;
        if ready {
            let hl = memo
                .get(&head)
                .copied()
                .ok_or(NounError::InvalidId(head.0))?;
            let tl = memo
                .get(&tail)
                .copied()
                .ok_or(NounError::InvalidId(tail.0))?;
            memo.insert(id, hl.saturating_add(tl));
        } else {
            work.push((id, true));
            if !memo.contains_key(&tail) {
                work.push((tail, false));
            }
            if head != tail && !memo.contains_key(&head) {
                work.push((head, false));
            }
        }
    }
    memo.get(&root).copied().ok_or(NounError::InvalidId(root.0))
}

/// Reference-counted immutable byte buffer with serde representation bit-for-bit identical to
/// `Vec<u8>` (preserving exact MDBX/bincode on-disk compatibility while making jam-backref cache
/// hits O(1) zero-allocation `Arc::clone`s).
#[derive(Clone, Debug, Default, Eq)]
pub struct SharedBytes(pub Arc<[u8]>);

impl PartialEq for SharedBytes {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.as_ref() == other.0.as_ref()
    }
}

impl std::hash::Hash for SharedBytes {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.as_ref().hash(state);
    }
}

impl SharedBytes {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl Deref for SharedBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<Vec<u8>> for SharedBytes {
    fn from(v: Vec<u8>) -> Self {
        Self(Arc::from(v))
    }
}

impl From<&[u8]> for SharedBytes {
    fn from(s: &[u8]) -> Self {
        Self(Arc::from(s))
    }
}

impl From<Arc<[u8]>> for SharedBytes {
    fn from(a: Arc<[u8]>) -> Self {
        Self(a)
    }
}

impl Serialize for SharedBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Delegate to `&[u8]::serialize` (`collect_seq`), matching `Vec<u8>` bit-for-bit in bincode/JSON.
        self.0.as_ref().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SharedBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = Vec::<u8>::deserialize(deserializer)?;
        Ok(Self::from(v))
    }
}

/// Canonical `(z-map @tas *)` note-data container preserving raw jammed values for exact re-hashing.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct NoteData {
    /// Keyed by raw `@tas` cord atom -> `(jammed_value_bytes, cached_leaf_count, cached_hashable_digest)`.
    pub entries: BTreeMap<u64, NoteDataValue>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NoteDataValue {
    /// Canonical jammed bytes of the arbitrary based noun value (`Arc`-shared across jam backrefs).
    pub jammed: SharedBytes,
    /// Number of atom leaves in this value noun (for `words()` fee calculation).
    pub leaf_count: u64,
    /// Precomputed `hashable-noun` digest of this value noun.
    pub hashable_digest: Digest,
}

impl std::hash::Hash for NoteDataValue {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // `Eq` compares `jammed`, `leaf_count`, and `hashable_digest`, so hashing the 320-bit Tip5
        // `hashable_digest`, `leaf_count`, and byte length strictly preserves `a == b => hash(a) == hash(b)`
        // in O(1) without scanning `jammed` payloads.
        self.hashable_digest.hash(state);
        self.leaf_count.hash(state);
        self.jammed.len().hash(state);
    }
}

/// Per-arena memoization cache eliminating repeated `NoteData` re-cueing, `NoteData::hash_digest`,
/// `hash_noun_varlen` subtree walks, and cross-spend duplicate `seeds` hashing/sorting.
#[derive(Default)]
struct NoteDataEncodeCache<'a> {
    /// Shared `NoteDataValue.jammed` (`Arc<[u8]>` pointer + len) -> cued `NounId` in `arena`.
    val_by_ptr: HashMap<(usize, usize), NounId>,
    /// Identical `NoteData` map -> encoded `NounId` in `arena`.
    nd_by_ref: HashMap<&'a NoteData, NounId>,
    /// Cached `NoteData::hash_digest()` for identical `NoteData`s.
    nd_digest: HashMap<&'a NoteData, Digest>,
    /// Cached `hash_seeds_v1(seeds, include_output_source)` across spends sharing identical `seeds`.
    seeds_hash_cache: HashMap<(&'a [SeedV1], bool), Digest>,
    /// Cached canonical descending `gor-tip` seed index permutation across identical `seeds`.
    seeds_order_cache: HashMap<&'a [SeedV1], Vec<usize>>,
    /// Bounded `(leaves, dyck)` memo for shared sub-nouns (`<= 16 MiB` of belts).
    varlen_memo: HashMap<NounId, (Vec<Belt>, Vec<Belt>)>,
    varlen_memo_belts: usize,
}

const MAX_VARLEN_MEMO_BELTS: usize = 2_097_152;

impl<'a> NoteDataEncodeCache<'a> {
    fn maybe_memo_varlen(&mut self, arena: &NounArena, id: NounId) -> Result<(), TxError> {
        if self.varlen_memo.contains_key(&id) {
            return Ok(());
        }
        let logical = arena.logical_nodes(id);
        if logical < 32 {
            return Ok(());
        }
        let est_belts = usize::try_from(logical.saturating_mul(2)).unwrap_or(usize::MAX);
        if self.varlen_memo_belts.saturating_add(est_belts) > MAX_VARLEN_MEMO_BELTS {
            return Ok(());
        }
        let (ls, ds) =
            arena.collect_varlen_parts_memo(id, DEFAULT_MAX_LOGICAL_NODES, &self.varlen_memo)?;
        let actual_belts = ls.len().saturating_add(ds.len());
        if self.varlen_memo_belts.saturating_add(actual_belts) <= MAX_VARLEN_MEMO_BELTS {
            self.varlen_memo_belts = self.varlen_memo_belts.saturating_add(actual_belts);
            self.varlen_memo.insert(id, (ls, ds));
        }
        Ok(())
    }

    fn hash_note_data(&mut self, nd: &'a NoteData) -> Result<Digest, TxError> {
        if let Some(&d) = self.nd_digest.get(nd) {
            return Ok(d);
        }
        let d = nd.hash_digest()?;
        self.nd_digest.insert(nd, d);
        Ok(d)
    }
}

impl NoteData {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Exact Hoon `words(note_data) = 1 + sum_{(k, v)} (1 + num_of_leaves(v))`.
    /// NOTE: Empty `note_data` has `words() == 1`!
    pub fn word_count(&self) -> u64 {
        let mut total = 1u64;
        for val in self.entries.values() {
            total = total.saturating_add(1).saturating_add(val.leaf_count);
        }
        total
    }

    /// Merge another `NoteData` into `self` (`~(uni z-by self other)` semantics: incoming overwrites).
    pub fn union_with(&mut self, other: &NoteData) {
        for (&k, v) in &other.entries {
            self.entries.insert(k, v.clone());
        }
    }

    pub fn decode_noun(arena: &NounArena, root: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, root, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        root: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        if let Some(cost) = ctx.notedata_map_cache.get(&root).map(|(_, c)| *c) {
            ctx.charge_structural_items(cost)?;
            return Ok(ctx.notedata_map_cache[&root].0.clone());
        }
        let pairs = decode_zmap_tap_budgeted(
            arena,
            root,
            ctx.max_notedata_entries,
            &mut ctx.remaining_key_logical_nodes,
        )?;
        let cost = pairs.len();
        ctx.charge_structural_items(cost)?;
        let mut entries = BTreeMap::new();
        for (k_id, v_id) in pairs {
            // Enforce `based:note-data` (`tx-engine-1.hoon:625`): key `@tas` must be `< PRIME`.
            let key = arena.as_belt(k_id)?.as_u64();
            let (jammed, leaf_count, hashable_digest) =
                if let Some((j, lc, hd)) = ctx.notedata_cache.get(&v_id) {
                    // Cache hit: O(1) `Arc::clone` with zero heap allocation, zero Tip5 work,
                    // and zero charge to `aux_bytes` so valid multi-input consolidations sharing
                    // large `%lock` note-data via jam backrefs never cause a consensus split.
                    (j.clone(), *lc, *hd)
                } else {
                    let leaf_count =
                        count_noun_leaves_memo(arena, v_id, &mut ctx.leaf_count_memo)?;
                    let hashable_digest = arena.hashable_noun_digest_memo(
                        v_id,
                        DEFAULT_MAX_LOGICAL_NODES,
                        &mut ctx.hash_memo,
                    )?;
                    let jammed = SharedBytes::from(jam(arena, v_id)?.bytes);
                    ctx.charge_aux_bytes(jammed.len())?;
                    ctx.notedata_cache
                        .insert(v_id, (jammed.clone(), leaf_count, hashable_digest));
                    (jammed, leaf_count, hashable_digest)
                };
            entries.insert(
                key,
                NoteDataValue {
                    jammed,
                    leaf_count,
                    hashable_digest,
                },
            );
        }
        let nd = Self { entries };
        ctx.notedata_map_cache.insert(root, (nd.clone(), cost));
        Ok(nd)
    }

    pub fn to_ztree(&self, arena: &mut NounArena) -> Result<ZTree<(u64, NoteDataValue)>, TxError> {
        let mut tree = ZTree::Empty;
        for (&k, v) in &self.entries {
            let k_belt = Belt::new(k)?;
            let k_noun = arena.atom_u64(k_belt.as_u64());
            let ok = OrderedKey::from_belt(k_noun, k_belt);
            (tree, _) = tree.insert(arena, ok, (k_belt.as_u64(), v.clone()));
        }
        Ok(tree)
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let mut cache = NoteDataEncodeCache::default();
        self.encode_noun_cached(arena, &mut cache)
    }

    fn encode_noun_cached<'a>(
        &'a self,
        arena: &mut NounArena,
        cache: &mut NoteDataEncodeCache<'a>,
    ) -> Result<NounId, TxError> {
        if let Some(&cached) = cache.nd_by_ref.get(self) {
            cache.maybe_memo_varlen(arena, cached)?;
            return Ok(cached);
        }
        let tree = self.to_ztree(arena)?;
        let nd_id = tree.try_encode_noun(arena, &mut |a, (k, v)| -> Result<NounId, TxError> {
            let k_n = a.atom_u64(*k);
            let ptr_key = (v.jammed.0.as_ptr() as usize, v.jammed.0.len());
            let v_n = if let Some(&existing) = cache.val_by_ptr.get(&ptr_key) {
                cache.maybe_memo_varlen(a, existing)?;
                existing
            } else {
                let cued = cue_with_budget(a, &v.jammed, CueBudget::CONSENSUS_TX, false)?;
                cache.val_by_ptr.insert(ptr_key, cued);
                cued
            };
            Ok(a.cell(k_n, v_n))
        })?;
        cache.nd_by_ref.insert(self, nd_id);
        Ok(nd_id)
    }

    /// Exact Tip5 `hash:note-data` matching `tx-engine-1.hoon:617-646`.
    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut tree = ZTree::Empty;
        for (&k, v) in &self.entries {
            let k_belt = Belt::new(k)?;
            let k_noun = tmp.atom_u64(k_belt.as_u64());
            let ok = OrderedKey::from_belt(k_noun, k_belt);
            let entry_h = hash_pair(hash_leaf_belt(k_belt), v.hashable_digest);
            (tree, _) = tree.insert(&tmp, ok, entry_h);
        }
        Ok(tree.hash_tree(&|h| *h))
    }
}

/// Convert a raw `@tas` cord atom to UTF-8 string if valid ASCII.
pub fn cord_to_string(cord: u64) -> String {
    let bytes = cord.to_le_bytes();
    let len = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

/// v0 multisig lock `[m=(@udD) pubkeys=(z-set schnorr-pubkey)]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LockV0 {
    pub m: u64,
    pub pubkeys: Vec<CheetahPoint>,
}

impl LockV0 {
    /// Enforce `based:sig` (`tx-engine-0.hoon:1473-1485`):
    /// `m <= 255`, `pubkeys.len() <= 255`, and `!pt.inf` for every pubkey.
    pub fn validate_based(&self) -> Result<(), TxError> {
        if self.m > 255 {
            return Err(TxError::Malformed("v0 lock m exceeds 255"));
        }
        if self.pubkeys.len() > 255 {
            return Err(TxError::Malformed("v0 lock pubkey count exceeds 255"));
        }
        for pt in &self.pubkeys {
            if pt.inf {
                return Err(TxError::Malformed(
                    "v0 lock pubkey must not be point at infinity",
                ));
            }
        }
        Ok(())
    }

    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        if let Some(cost) = ctx.lock_v0_cache.get(&id).map(|l| l.pubkeys.len().max(1)) {
            ctx.charge_structural_items(cost)?;
            return Ok(ctx.lock_v0_cache[&id].clone());
        }
        let (m_id, pks_id) = arena.as_cell(id)?;
        let m = arena.as_u64(m_id)?;
        if m > 255 {
            return Err(TxError::Malformed("v0 lock m exceeds 255"));
        }
        let pk_nodes = decode_zset_tap_budgeted(
            arena,
            pks_id,
            255,
            &mut ctx.remaining_key_logical_nodes,
        )?;
        ctx.charge_structural_items(pk_nodes.len().max(1))?;
        let mut pubkeys = Vec::with_capacity(pk_nodes.len());
        for node in pk_nodes {
            let pt = decode_cheetah_point(arena, node)?;
            if pt.inf {
                return Err(TxError::Malformed(
                    "v0 lock pubkey must not be point at infinity",
                ));
            }
            pubkeys.push(pt);
        }
        let lock = Self { m, pubkeys };
        ctx.lock_v0_cache.insert(id, lock.clone());
        Ok(lock)
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let mut tree = ZTree::Empty;
        for pk in &self.pubkeys {
            let n = encode_cheetah_point(arena, pk);
            let ok = OrderedKey::from_prehashed(n, hash_cheetah_pubkey(pk)?);
            (tree, _) = tree.insert(arena, ok, *pk);
        }
        let m_n = arena.atom_u64(self.m);
        let pks_n = tree.encode_noun(arena, &|a, pk| encode_cheetah_point(a, pk));
        Ok(arena.cell(m_n, pks_n))
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut tree = ZTree::Empty;
        for pk in &self.pubkeys {
            let n = encode_cheetah_point(&mut tmp, pk);
            let pk_hash = hash_cheetah_pubkey(pk)?;
            let ok = OrderedKey::from_prehashed(n, pk_hash);
            (tree, _) = tree.insert(&tmp, ok, pk_hash);
        }
        let pks_digest = tree.hash_tree(&|h| *h);
        Ok(hash_pair(hash_leaf_belt(Belt::new(self.m)?), pks_digest))
    }
}

/// v1 `lock-primitive` (`%pkh` | `%tim` | `%hax` | `%brn`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum LockPrimitive {
    Pkh {
        m: u64,
        hashes: Vec<Digest>,
    },
    Tim {
        rel: TimeLockRange,
        abs: TimeLockRange,
    },
    Hax {
        hashes: Vec<Digest>,
    },
    Burn,
}

impl LockPrimitive {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let (tag_id, body_id) = arena.as_cell(id)?;
        match arena.as_u64(tag_id)? {
            TAS_PKH => {
                let (m_id, set_id) = arena.as_cell(body_id)?;
                let m = arena.as_belt(m_id)?.as_u64();
                let hashes = ctx.decode_digest_zset(arena, set_id, ctx.max_pkh_hashes)?;
                Ok(Self::Pkh { m, hashes })
            }
            TAS_TIM => {
                let (rel_id, abs_id) = arena.as_cell(body_id)?;
                Ok(Self::Tim {
                    rel: TimeLockRange::decode_noun(arena, rel_id)?,
                    abs: TimeLockRange::decode_noun(arena, abs_id)?,
                })
            }
            TAS_HAX => {
                let hashes = ctx.decode_digest_zset(arena, body_id, ctx.max_hax_hashes)?;
                Ok(Self::Hax { hashes })
            }
            TAS_BRN => {
                if arena.as_u64(body_id)? != 0 {
                    return Err(TxError::Malformed("%brn body must be 0"));
                }
                Ok(Self::Burn)
            }
            _ => Err(TxError::Malformed("unknown lock primitive tag")),
        }
    }

    fn structural_item_count(&self) -> usize {
        match self {
            Self::Pkh { hashes, .. } | Self::Hax { hashes } => hashes.len().max(1),
            Self::Tim { .. } | Self::Burn => 1,
        }
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        match self {
            Self::Pkh { m, hashes } => {
                let mut tree = ZTree::Empty;
                for h in hashes {
                    let n = arena.encode_digest(h);
                    let ok = OrderedKey::from_digest(n, h);
                    (tree, _) = tree.insert(arena, ok, *h);
                }
                let tag = arena.atom_u64(TAS_PKH);
                let m_n = arena.atom_u64(*m);
                let set_n = tree.encode_noun(arena, &|a, h| a.encode_digest(h));
                let body = arena.cell(m_n, set_n);
                Ok(arena.cell(tag, body))
            }
            Self::Tim { rel, abs } => {
                let tag = arena.atom_u64(TAS_TIM);
                let r = rel.encode_noun(arena);
                let a = abs.encode_noun(arena);
                let body = arena.cell(r, a);
                Ok(arena.cell(tag, body))
            }
            Self::Hax { hashes } => {
                let mut tree = ZTree::Empty;
                for h in hashes {
                    let n = arena.encode_digest(h);
                    let ok = OrderedKey::from_digest(n, h);
                    (tree, _) = tree.insert(arena, ok, *h);
                }
                let tag = arena.atom_u64(TAS_HAX);
                let set_n = tree.encode_noun(arena, &|a, h| a.encode_digest(h));
                Ok(arena.cell(tag, set_n))
            }
            Self::Burn => {
                let tag = arena.atom_u64(TAS_BRN);
                let z = arena.atom_u64(0);
                Ok(arena.cell(tag, z))
            }
        }
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        match self {
            Self::Pkh { m, hashes } => {
                let set_h = hash_digest_zset(hashes)?;
                Ok(hash_pair(
                    hash_leaf_belt(Belt::from_reduced(TAS_PKH)),
                    hash_pair(hash_leaf_belt(Belt::new(*m)?), set_h),
                ))
            }
            Self::Tim { rel, abs } => Ok(hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_TIM)),
                hash_pair(rel.hash_digest()?, abs.hash_digest()?),
            )),
            Self::Hax { hashes } => {
                let set_h = hash_digest_zset(hashes)?;
                Ok(hash_pair(
                    hash_leaf_belt(Belt::from_reduced(TAS_HAX)),
                    set_h,
                ))
            }
            Self::Burn => Ok(hash_pair(
                hash_leaf_belt(Belt::from_reduced(TAS_BRN)),
                hash_leaf_belt(Belt::ZERO),
            )),
        }
    }
}

/// Canonical Tip5 hash of a `(z-set hash)` treap.
pub fn hash_digest_zset(hashes: &[Digest]) -> Result<Digest, TxError> {
    let mut tmp = NounArena::new();
    let mut tree = ZTree::Empty;
    for h in hashes {
        let n = tmp.encode_digest(h);
        let ok = OrderedKey::from_digest(n, h);
        (tree, _) = tree.insert(&tmp, ok, *h);
    }
    Ok(tree.hash_tree(&|h| *h))
}

/// List of `LockPrimitive`s that must ALL be satisfied simultaneously.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpendCondition(pub Vec<LockPrimitive>);

impl SpendCondition {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let items = arena.as_list(id, ctx.max_spend_cond_prims)?;
        let mut prims = Vec::with_capacity(items.len());
        for item in items {
            let p = LockPrimitive::decode_noun_budgeted(arena, item, ctx)?;
            ctx.charge_structural_items(p.structural_item_count())?;
            prims.push(p);
        }
        Ok(Self(prims))
    }

    fn structural_item_count(&self) -> usize {
        self.0
            .iter()
            .map(LockPrimitive::structural_item_count)
            .fold(0usize, |acc, n| acc.saturating_add(n))
            .max(1)
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let mut ids = Vec::with_capacity(self.0.len());
        for p in &self.0 {
            ids.push(p.encode_noun(arena)?);
        }
        Ok(arena.list(&ids))
    }

    /// Right-nested `[h(p0), [h(p1), ..., leaf+~]]`.
    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let mut acc = hash_leaf_belt(Belt::ZERO);
        for p in self.0.iter().rev() {
            acc = hash_pair(p.hash_digest()?, acc);
        }
        Ok(acc)
    }
}

/// Binary Merkle proof `[root path=(list hash)]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub root: Digest,
    pub path: Vec<Digest>,
}

impl MerkleProof {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        Self::decode_noun_max_path(arena, id, 4_096)
    }

    fn decode_noun_max_path(
        arena: &NounArena,
        id: NounId,
        max_path_len: usize,
    ) -> Result<Self, TxError> {
        let (root_id, path_id) = arena.as_cell(id)?;
        let root = arena.as_digest(root_id)?;
        let path_ids = arena.as_list(path_id, max_path_len)?;
        let mut path = Vec::with_capacity(path_ids.len());
        for pid in path_ids {
            path.push(arena.as_digest(pid)?);
        }
        Ok(Self { root, path })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> NounId {
        let r = arena.encode_digest(&self.root);
        let p_ids: Vec<NounId> = self.path.iter().map(|d| arena.encode_digest(d)).collect();
        let p = arena.list(&p_ids);
        arena.cell(r, p)
    }

    pub fn hash_digest(&self) -> Digest {
        let mut path_h = hash_leaf_belt(Belt::ZERO);
        for d in self.path.iter().rev() {
            path_h = hash_pair(*d, path_h);
        }
        hash_pair(self.root, path_h)
    }

    /// Verify Merkle inclusion of `leaf` at Nock tree `axis` up to `self.root`.
    ///
    /// Starting at `axis`, walk up while `axis > 1`:
    /// - if `axis` is even (`axis & 1 == 0`): current is LEFT child -> `hash_pair(cur, sib)`
    /// - if `axis` is odd (`axis & 1 == 1`): current is RIGHT child -> `hash_pair(sib, cur)`
    pub fn verify_inclusion(&self, leaf: Digest, mut axis: u64) -> bool {
        if axis == 0 {
            return false;
        }
        let mut cur = leaf;
        let mut idx = 0usize;
        while axis > 1 {
            let Some(&sib) = self.path.get(idx) else {
                return false;
            };
            if axis & 1 == 0 {
                cur = hash_pair(cur, sib);
            } else {
                cur = hash_pair(sib, cur);
            }
            axis >>= 1;
            idx += 1;
        }
        idx == self.path.len() && cur == self.root
    }
}

/// Versioned `lock-merkle-proof` (`Stub` pre-Bythos or `Full` `%full` post-Bythos).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum LockMerkleProof {
    Stub {
        spend_condition: SpendCondition,
        axis: u64,
        proof: MerkleProof,
    },
    Full {
        spend_condition: SpendCondition,
        axis: u64,
        proof: MerkleProof,
    },
}

impl LockMerkleProof {
    pub fn spend_condition(&self) -> &SpendCondition {
        match self {
            Self::Stub { spend_condition, .. } | Self::Full { spend_condition, .. } => {
                spend_condition
            }
        }
    }

    pub fn axis(&self) -> u64 {
        match self {
            Self::Stub { axis, .. } | Self::Full { axis, .. } => *axis,
        }
    }

    pub fn proof(&self) -> &MerkleProof {
        match self {
            Self::Stub { proof, .. } | Self::Full { proof, .. } => proof,
        }
    }

    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full { .. })
    }

    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        if let Some(cost) = ctx.lmp_cache.get(&id).map(|(_, c)| *c) {
            ctx.charge_structural_items(cost)?;
            return Ok(ctx.lmp_cache[&id].0.clone());
        }
        let (head, tail) = arena.as_cell(id)?;
        let lmp = if arena.is_atom(head) {
            if arena.as_u64(head)? != TAS_FULL {
                return Err(TxError::Malformed("lmp atom head must be %full"));
            }
            let [sc_id, axis_id, mp_id] = arena.as_tuple::<3>(tail)?;
            Self::Full {
                spend_condition: SpendCondition::decode_noun_budgeted(arena, sc_id, ctx)?,
                axis: arena.as_belt(axis_id)?.as_u64(),
                proof: MerkleProof::decode_noun_max_path(arena, mp_id, ctx.max_merkle_path_len)?,
            }
        } else {
            let [sc_id, axis_id, mp_id] = arena.as_tuple::<3>(id)?;
            Self::Stub {
                spend_condition: SpendCondition::decode_noun_budgeted(arena, sc_id, ctx)?,
                // Always enforce `based:lock-merkle-proof` (`axis < PRIME`, `tx-engine-1.hoon:2009`).
                axis: arena.as_belt(axis_id)?.as_u64(),
                proof: MerkleProof::decode_noun_max_path(arena, mp_id, ctx.max_merkle_path_len)?,
            }
        };
        let cost = lmp.spend_condition().structural_item_count();
        ctx.lmp_cache.insert(id, (lmp.clone(), cost));
        Ok(lmp)
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        match self {
            Self::Stub {
                spend_condition,
                axis,
                proof,
            } => {
                let sc = spend_condition.encode_noun(arena)?;
                let ax = arena.atom_u64(*axis);
                let mp = proof.encode_noun(arena);
                Ok(arena.tuple(&[sc, ax, mp]))
            }
            Self::Full {
                spend_condition,
                axis,
                proof,
            } => {
                let tag = arena.atom_u64(TAS_FULL);
                let sc = spend_condition.encode_noun(arena)?;
                let ax = arena.atom_u64(*axis);
                let mp = proof.encode_noun(arena);
                Ok(arena.tuple(&[tag, sc, ax, mp]))
            }
        }
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        match self {
            Self::Stub {
                spend_condition,
                axis,
                proof,
            } => {
                // Enforce `based:lock-merkle-proof` (`axis < PRIME`, `tx-engine-1.hoon:2009`).
                let _ = Belt::new(*axis)?;
                let sc_h = spend_condition.hash_digest()?;
                let mp_h = proof.hash_digest();
                Ok(hash_pair(
                    sc_h,
                    hash_pair(*LOCK_MERKLE_PROOF_STUB_SENTINEL, mp_h),
                ))
            }
            Self::Full {
                spend_condition,
                axis,
                proof,
            } => {
                let sc_h = spend_condition.hash_digest()?;
                let ax_h = hash_leaf_belt(Belt::new(*axis)?);
                let mp_h = proof.hash_digest();
                Ok(hash_pair(
                    hash_leaf_belt(Belt::from_reduced(TAS_FULL)),
                    hash_pair(sc_h, hash_pair(ax_h, mp_h)),
                ))
            }
        }
    }

    /// Check `authorization-leaf(axis, path)` for Full `%full` lock proofs (`tx-engine-1.hoon:1949-1970`)
    /// and reject empty `SpendCondition` (`tx-engine-1.hoon:1890, 1975, 2059`).
    pub fn check_authorization_leaf(&self) -> bool {
        if self.spend_condition().0.is_empty() {
            return false;
        }
        let axis = self.axis();
        let path = &self.proof().path;
        match self {
            Self::Stub { .. } => axis == 1 && path.is_empty(),
            Self::Full { .. } => match axis {
                1 => path.is_empty(),
                6..=7 => path.last() == Some(&hash_leaf_belt(Belt::from_reduced(2))),
                12..=15 => path.last() == Some(&hash_leaf_belt(Belt::from_reduced(4))),
                24..=31 => path.last() == Some(&hash_leaf_belt(Belt::from_reduced(8))),
                48..=63 => path.last() == Some(&hash_leaf_belt(Belt::from_reduced(16))),
                _ => false,
            },
        }
    }

    /// Full `check:lock-merkle-proof` verification against `parent_firstname`
    /// (`tx-engine-1.hoon:1887-1900, 1972-1984, 2051-2069`).
    pub fn verify(&self, parent_firstname: Digest) -> Result<bool, TxError> {
        let _ = Belt::new(self.axis())?;
        if self.spend_condition().0.is_empty() {
            return Ok(false);
        }
        if !self.check_authorization_leaf() {
            return Ok(false);
        }
        if NoteName::v1_first_from_lock_root(self.proof().root) != parent_firstname {
            return Ok(false);
        }
        let sc_hash = self.spend_condition().hash_digest()?;
        Ok(self.proof().verify_inclusion(sc_hash, self.axis()))
    }
}

/// Entry in `witness.pkh`: `(pkh_digest, (pubkey, schnorr_sig))`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PkhSigEntry {
    pub pkh: Digest,
    pub pubkey: CheetahPoint,
    pub sig: BeltSchnorrSig,
}

/// Entry in `witness.hax`: `(digest, jammed_preimage_bytes, cached_hashable_digest)`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HaxPreimage {
    pub hash: Digest,
    pub jammed: SharedBytes,
    pub hashable_digest: Digest,
}

/// v1 spend witness `[lmp pkh hax tim]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Witness {
    pub lmp: LockMerkleProof,
    pub pkh: Vec<PkhSigEntry>,
    pub hax: Vec<HaxPreimage>,
    pub tim: u64,
    /// Exact `num-of-leaves(witness_noun)` for fee calculation.
    pub leaf_count: u64,
}

impl Witness {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let leaf_count = count_noun_leaves_memo(arena, id, &mut ctx.leaf_count_memo)?;
        if leaf_count > MAX_LEAF_COUNT {
            return Err(TxError::Malformed("witness leaf count exceeds maximum"));
        }
        let [lmp_id, pkh_id, hax_id, tim_id] = arena.as_tuple::<4>(id)?;
        let lmp = LockMerkleProof::decode_noun_budgeted(arena, lmp_id, ctx)?;
        let pkh = ctx.decode_pkh_map(arena, pkh_id)?;
        let hax = ctx.decode_hax_map(arena, hax_id)?;

        let tim = arena.as_u64(tim_id)?;
        if tim != 0 {
            return Err(TxError::Malformed("witness tim field must be 0 (~)"));
        }
        Ok(Self {
            lmp,
            pkh,
            hax,
            tim,
            leaf_count,
        })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let lmp_n = self.lmp.encode_noun(arena)?;

        let mut pkh_tree = ZTree::Empty;
        for entry in &self.pkh {
            let k_n = arena.encode_digest(&entry.pkh);
            let ok = OrderedKey::from_digest(k_n, &entry.pkh);
            (pkh_tree, _) = pkh_tree.insert(arena, ok, *entry);
        }
        let pkh_n = pkh_tree.encode_noun(arena, &|a, e| {
            let k = a.encode_digest(&e.pkh);
            let pk = encode_cheetah_point(a, &e.pubkey);
            let sg = encode_schnorr_sig(a, &e.sig);
            let pair = a.cell(pk, sg);
            a.cell(k, pair)
        });

        let mut hax_tree = ZTree::Empty;
        for entry in &self.hax {
            let k_n = arena.encode_digest(&entry.hash);
            let ok = OrderedKey::from_digest(k_n, &entry.hash);
            (hax_tree, _) = hax_tree.insert(arena, ok, entry.clone());
        }
        let hax_n = hax_tree.try_encode_noun(arena, &mut |a, e| -> Result<NounId, TxError> {
            let k = a.encode_digest(&e.hash);
            let v = cue_with_budget(a, &e.jammed, CueBudget::CONSENSUS_TX, false)?;
            Ok(a.cell(k, v))
        })?;

        let tim_n = arena.atom_u64(self.tim);
        Ok(arena.tuple(&[lmp_n, pkh_n, hax_n, tim_n]))
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let lmp_h = self.lmp.hash_digest()?;

        let mut tmp = NounArena::new();
        let mut pkh_tree = ZTree::Empty;
        for entry in &self.pkh {
            let k_n = tmp.encode_digest(&entry.pkh);
            let ok = OrderedKey::from_digest(k_n, &entry.pkh);
            let pk_h = hash_cheetah_pubkey(&entry.pubkey)?;
            let sig_h = hash_schnorr_sig(&entry.sig)?;
            let payload_h = hash_pair(entry.pkh, hash_pair(pk_h, sig_h));
            (pkh_tree, _) = pkh_tree.insert(&tmp, ok, payload_h);
        }
        let pkh_h = pkh_tree.hash_tree(&|h| *h);

        let mut hax_tree = ZTree::Empty;
        for entry in &self.hax {
            let k_n = tmp.encode_digest(&entry.hash);
            let ok = OrderedKey::from_digest(k_n, &entry.hash);
            let payload_h = hash_pair(entry.hash, entry.hashable_digest);
            (hax_tree, _) = hax_tree.insert(&tmp, ok, payload_h);
        }
        let hax_h = hax_tree.hash_tree(&|h| *h);

        let tim_h = hash_leaf_belt(Belt::new(self.tim)?);
        Ok(hash_pair(
            lmp_h,
            hash_pair(pkh_h, hash_pair(hax_h, tim_h)),
        ))
    }

    /// Compute exact `num-of-leaves(witness_noun)` for a programmatically constructed `Witness`.
    pub fn compute_leaf_count(&self) -> Result<u64, TxError> {
        let mut arena = NounArena::new();
        let id = self.encode_noun(&mut arena)?;
        Ok(count_noun_leaves(&arena, id)?)
    }
}

/// Serialization-independent per-transaction noun decode budget and memoization cache.
///
/// Guards against jam-backref OOM/CPU amplification across `witness.hax` preimages, `NoteData`
/// maps/values, `pkh`/legacy signature maps, `LockMerkleProof`s, `seeds`, and leaf-count
/// traversals. Consensus validation leaves auxiliary/structural counters unbounded (relying on
/// `NounId` memoization and `Arc<[u8]>` sharing so valid Hoon blocks never split).
#[derive(Debug)]
struct TxDecodeContext {
    max_aux_bytes: usize,
    max_structural_items: usize,
    max_pkh_hashes: usize,
    max_hax_hashes: usize,
    max_spend_cond_prims: usize,
    max_merkle_path_len: usize,
    max_pkh_sigs: usize,
    max_hax_entries: usize,
    max_legacy_sigs: usize,
    max_seeds_per_spend: usize,
    max_spends_per_tx: usize,
    max_notedata_entries: usize,
    max_hax_logical_nodes: u64,
    remaining_hax_logical_nodes: u64,
    enforce_key_logical_budget: bool,
    remaining_key_logical_nodes: u64,
    total_aux_bytes: usize,
    total_structural_items: usize,
    hash_memo: HashMap<NounId, Digest>,
    leaf_count_memo: HashMap<NounId, u64>,
    hax_cache: HashMap<NounId, (SharedBytes, Digest)>,
    hax_map_cache: HashMap<NounId, Vec<HaxPreimage>>,
    notedata_cache: HashMap<NounId, (SharedBytes, u64, Digest)>,
    notedata_map_cache: HashMap<NounId, (NoteData, usize)>,
    zset_digests_cache: HashMap<NounId, Vec<Digest>>,
    lmp_cache: HashMap<NounId, (LockMerkleProof, usize)>,
    pkh_cache: HashMap<NounId, Vec<PkhSigEntry>>,
    legacy_sig_cache: HashMap<NounId, Vec<LegacySigEntry>>,
    seeds_cache: HashMap<NounId, (Vec<SeedV1>, usize, u64)>,
    lock_v0_cache: HashMap<NounId, LockV0>,
    v0_seeds_cache: HashMap<NounId, (Vec<SeedV0>, usize, u64)>,
}

impl TxDecodeContext {
    fn for_consensus() -> Self {
        Self {
            max_aux_bytes: usize::MAX,
            max_structural_items: usize::MAX,
            // Consensus per-field caps sit safely above anything physically representable inside
            // a 2 MB / 16M-logical-node block so legacy Hoon `%0`/`%1` transactions never split,
            // while still bounding pathological allocation capacities.
            max_pkh_hashes: 200_000,
            max_hax_hashes: 200_000,
            max_spend_cond_prims: 500_000,
            max_merkle_path_len: 500_000,
            max_pkh_sigs: 200_000,
            max_hax_entries: 200_000,
            max_legacy_sigs: 200_000,
            max_seeds_per_spend: 500_000,
            max_spends_per_tx: 500_000,
            max_notedata_entries: 500_000,
            // Matches upstream `based-noun` (`MAX_NOUN_LOGICAL_NODES = 1 << 20`) per preimage,
            // while keeping the per-tx key-logical sum mempool-only so multi-key Hoon txs pass.
            max_hax_logical_nodes: DEFAULT_MAX_LOGICAL_NODES,
            remaining_hax_logical_nodes: u64::MAX,
            enforce_key_logical_budget: false,
            remaining_key_logical_nodes: u64::MAX,
            total_aux_bytes: 0,
            total_structural_items: 0,
            hash_memo: HashMap::new(),
            leaf_count_memo: HashMap::new(),
            hax_cache: HashMap::new(),
            hax_map_cache: HashMap::new(),
            notedata_cache: HashMap::new(),
            notedata_map_cache: HashMap::new(),
            zset_digests_cache: HashMap::new(),
            lmp_cache: HashMap::new(),
            pkh_cache: HashMap::new(),
            legacy_sig_cache: HashMap::new(),
            seeds_cache: HashMap::new(),
            lock_v0_cache: HashMap::new(),
            v0_seeds_cache: HashMap::new(),
        }
    }

    fn for_mempool() -> Self {
        Self {
            max_aux_bytes: MAX_TX_DECODED_AUX_BYTES,
            max_structural_items: MAX_TX_DECODED_STRUCTURAL_ITEMS,
            max_pkh_hashes: 256,
            max_hax_hashes: 256,
            max_spend_cond_prims: 64,
            max_merkle_path_len: 64,
            max_pkh_sigs: 256,
            max_hax_entries: 256,
            max_legacy_sigs: 256,
            max_seeds_per_spend: 4_096,
            max_spends_per_tx: 10_000,
            max_notedata_entries: 4_096,
            // Keep mempool/miner HAX preimages strictly below upstream `hash_hashable` (`1 << 20`)
            // including outer `z-map` wrapper cells and cross-spend shared DAG backrefs.
            max_hax_logical_nodes: 250_000,
            remaining_hax_logical_nodes: 500_000,
            enforce_key_logical_budget: true,
            remaining_key_logical_nodes: MAX_TX_DECODED_KEY_LOGICAL_NODES,
            total_aux_bytes: 0,
            total_structural_items: 0,
            hash_memo: HashMap::new(),
            leaf_count_memo: HashMap::new(),
            hax_cache: HashMap::new(),
            hax_map_cache: HashMap::new(),
            notedata_cache: HashMap::new(),
            notedata_map_cache: HashMap::new(),
            zset_digests_cache: HashMap::new(),
            lmp_cache: HashMap::new(),
            pkh_cache: HashMap::new(),
            legacy_sig_cache: HashMap::new(),
            seeds_cache: HashMap::new(),
            lock_v0_cache: HashMap::new(),
            v0_seeds_cache: HashMap::new(),
        }
    }

    fn charge_aux_bytes(&mut self, len: usize) -> Result<(), TxError> {
        self.total_aux_bytes = self.total_aux_bytes.saturating_add(len);
        if self.total_aux_bytes > self.max_aux_bytes {
            return Err(TxError::Malformed(
                "transaction exceeds maximum decoded auxiliary byte budget",
            ));
        }
        Ok(())
    }

    fn charge_structural_items(&mut self, count: usize) -> Result<(), TxError> {
        self.total_structural_items = self.total_structural_items.saturating_add(count);
        if self.total_structural_items > self.max_structural_items {
            return Err(TxError::Malformed(
                "transaction exceeds maximum decoded structural item budget",
            ));
        }
        Ok(())
    }

    fn charge_key_logical_nodes(&mut self, cost: u64) -> Result<(), TxError> {
        if !self.enforce_key_logical_budget {
            return Ok(());
        }
        match self.remaining_key_logical_nodes.checked_sub(cost) {
            Some(rem) => {
                self.remaining_key_logical_nodes = rem;
                Ok(())
            }
            None => {
                self.remaining_key_logical_nodes = 0;
                Err(TxError::Malformed(
                    "transaction exceeds maximum decoded key logical node budget",
                ))
            }
        }
    }

    fn decode_digest_zset(
        &mut self,
        arena: &NounArena,
        set_id: NounId,
        max_entries: usize,
    ) -> Result<Vec<Digest>, TxError> {
        if let Some(cached) = self.zset_digests_cache.get(&set_id) {
            return Ok(cached.clone());
        }
        let nodes = decode_zset_tap_budgeted(
            arena,
            set_id,
            max_entries,
            &mut self.remaining_key_logical_nodes,
        )?;
        let mut hashes = Vec::with_capacity(nodes.len());
        for n in nodes {
            hashes.push(arena.as_digest(n)?);
        }
        self.zset_digests_cache.insert(set_id, hashes.clone());
        Ok(hashes)
    }

    fn decode_pkh_map(
        &mut self,
        arena: &NounArena,
        pkh_id: NounId,
    ) -> Result<Vec<PkhSigEntry>, TxError> {
        if let Some(len) = self.pkh_cache.get(&pkh_id).map(Vec::len) {
            self.charge_structural_items(len)?;
            return Ok(self.pkh_cache[&pkh_id].clone());
        }
        let pkh_pairs = decode_zmap_tap_budgeted(
            arena,
            pkh_id,
            self.max_pkh_sigs,
            &mut self.remaining_key_logical_nodes,
        )?;
        self.charge_structural_items(pkh_pairs.len())?;
        let mut pkh = Vec::with_capacity(pkh_pairs.len());
        for (h_id, pair_id) in pkh_pairs {
            let (pk_id, sig_id) = arena.as_cell(pair_id)?;
            pkh.push(PkhSigEntry {
                pkh: arena.as_digest(h_id)?,
                pubkey: decode_cheetah_point(arena, pk_id)?,
                sig: decode_schnorr_sig(arena, sig_id)?,
            });
        }
        self.pkh_cache.insert(pkh_id, pkh.clone());
        Ok(pkh)
    }

    fn decode_hax_map(
        &mut self,
        arena: &NounArena,
        hax_id: NounId,
    ) -> Result<Vec<HaxPreimage>, TxError> {
        if let Some(len) = self.hax_map_cache.get(&hax_id).map(Vec::len) {
            self.charge_structural_items(len)?;
            return Ok(self.hax_map_cache[&hax_id].clone());
        }
        let hax_pairs = decode_zmap_tap_budgeted(
            arena,
            hax_id,
            self.max_hax_entries,
            &mut self.remaining_key_logical_nodes,
        )?;
        self.charge_structural_items(hax_pairs.len())?;
        let mut hax = Vec::with_capacity(hax_pairs.len());
        for (h_id, pre_id) in hax_pairs {
            let hash = arena.as_digest(h_id)?;
            let (jammed, hashable_digest) = self.decode_hax_preimage(arena, pre_id)?;
            hax.push(HaxPreimage {
                hash,
                jammed,
                hashable_digest,
            });
        }
        self.hax_map_cache.insert(hax_id, hax.clone());
        Ok(hax)
    }

    fn decode_legacy_sig_map(
        &mut self,
        arena: &NounArena,
        sig_id: NounId,
    ) -> Result<Vec<LegacySigEntry>, TxError> {
        if let Some(len) = self.legacy_sig_cache.get(&sig_id).map(Vec::len) {
            self.charge_structural_items(len)?;
            return Ok(self.legacy_sig_cache[&sig_id].clone());
        }
        let pairs = decode_zmap_tap_budgeted(
            arena,
            sig_id,
            self.max_legacy_sigs,
            &mut self.remaining_key_logical_nodes,
        )?;
        self.charge_structural_items(pairs.len())?;
        let mut entries = Vec::with_capacity(pairs.len());
        for (pk_id, s_id) in pairs {
            entries.push(LegacySigEntry {
                pubkey: decode_cheetah_point(arena, pk_id)?,
                sig: decode_schnorr_sig(arena, s_id)?,
            });
        }
        self.legacy_sig_cache.insert(sig_id, entries.clone());
        Ok(entries)
    }

    fn decode_seeds_zset(
        &mut self,
        arena: &NounArena,
        seeds_id: NounId,
    ) -> Result<Vec<SeedV1>, TxError> {
        if let Some((total_cost, key_logical_cost)) =
            self.seeds_cache.get(&seeds_id).map(|(_, c, k)| (*c, *k))
        {
            self.charge_key_logical_nodes(key_logical_cost)?;
            self.charge_structural_items(total_cost)?;
            return Ok(self.seeds_cache[&seeds_id].0.clone());
        }
        let before_items = self.total_structural_items;
        let before_key_logical = self.remaining_key_logical_nodes;
        let seed_nodes = decode_zset_tap_budgeted(
            arena,
            seeds_id,
            self.max_seeds_per_spend,
            &mut self.remaining_key_logical_nodes,
        )?;
        self.charge_structural_items(seed_nodes.len())?;
        let mut seeds = Vec::with_capacity(seed_nodes.len());
        for sn in seed_nodes {
            seeds.push(SeedV1::decode_noun_budgeted(arena, sn, self)?);
        }
        let total_cost = self.total_structural_items.saturating_sub(before_items);
        let key_logical_cost = before_key_logical.saturating_sub(self.remaining_key_logical_nodes);
        self.seeds_cache
            .insert(seeds_id, (seeds.clone(), total_cost, key_logical_cost));
        Ok(seeds)
    }

    fn decode_v0_seeds_zset(
        &mut self,
        arena: &NounArena,
        seeds_id: NounId,
    ) -> Result<Vec<SeedV0>, TxError> {
        if let Some((total_cost, key_logical_cost)) =
            self.v0_seeds_cache.get(&seeds_id).map(|(_, c, k)| (*c, *k))
        {
            self.charge_key_logical_nodes(key_logical_cost)?;
            self.charge_structural_items(total_cost)?;
            return Ok(self.v0_seeds_cache[&seeds_id].0.clone());
        }
        let before_items = self.total_structural_items;
        let before_key_logical = self.remaining_key_logical_nodes;
        let seed_nodes = decode_zset_tap_budgeted(
            arena,
            seeds_id,
            self.max_seeds_per_spend,
            &mut self.remaining_key_logical_nodes,
        )?;
        self.charge_structural_items(seed_nodes.len())?;
        let mut seeds = Vec::with_capacity(seed_nodes.len());
        for sn in seed_nodes {
            seeds.push(SeedV0::decode_noun_budgeted(arena, sn, self)?);
        }
        let total_cost = self.total_structural_items.saturating_sub(before_items);
        let key_logical_cost = before_key_logical.saturating_sub(self.remaining_key_logical_nodes);
        self.v0_seeds_cache
            .insert(seeds_id, (seeds.clone(), total_cost, key_logical_cost));
        Ok(seeds)
    }

    fn decode_hax_preimage(
        &mut self,
        arena: &NounArena,
        pre_id: NounId,
    ) -> Result<(SharedBytes, Digest), TxError> {
        let pre_logical = arena.logical_nodes(pre_id);
        if self.enforce_key_logical_budget {
            // In mempool/mining mode, charge every HAX preimage reference (including shared DAG
            // cache hits) against `remaining_hax_logical_nodes` so multi-spend shared DAGs cannot
            // push total tx logical nodes past upstream `hash_hashable` or wire envelope caps.
            match self.remaining_hax_logical_nodes.checked_sub(pre_logical) {
                Some(rem) => self.remaining_hax_logical_nodes = rem,
                None => {
                    self.remaining_hax_logical_nodes = 0;
                    return Err(TxError::Malformed(
                        "transaction exceeds maximum mempool HAX logical node budget",
                    ));
                }
            }
        }
        if let Some((jammed, digest)) = self.hax_cache.get(&pre_id) {
            // Cache hit: O(1) `Arc::clone` with zero allocation and zero aux-byte charge so
            // multi-input HTLC batch sweeps sharing one preimage never trigger a consensus split.
            return Ok((jammed.clone(), *digest));
        }
        let hashable_digest = arena.hashable_noun_digest_memo(
            pre_id,
            self.max_hax_logical_nodes,
            &mut self.hash_memo,
        )?;
        let jammed = SharedBytes::from(jam(arena, pre_id)?.bytes);
        self.charge_aux_bytes(jammed.len())?;
        self.hax_cache
            .insert(pre_id, (jammed.clone(), hashable_digest));
        Ok((jammed, hashable_digest))
    }
}

/// v1 `seed` = `[output-source lock-root note-data gift parent-hash]`.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct SeedV1 {
    pub output_source: Option<Source>,
    pub lock_root: Digest,
    pub note_data: NoteData,
    pub gift: u64,
    pub parent_hash: Digest,
}

impl SeedV1 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [os_id, lr_id, nd_id, gift_id, ph_id] = arena.as_tuple::<5>(id)?;
        let output_source = match arena.as_unit(os_id)? {
            None => None,
            Some(s) => Some(Source::decode_noun(arena, s)?),
        };
        Ok(Self {
            output_source,
            lock_root: arena.as_digest(lr_id)?,
            note_data: NoteData::decode_noun_budgeted(arena, nd_id, ctx)?,
            gift: arena.as_belt(gift_id)?.as_u64(),
            parent_hash: arena.as_digest(ph_id)?,
        })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let mut cache = NoteDataEncodeCache::default();
        self.encode_noun_cached(arena, &mut cache)
    }

    fn encode_noun_cached<'a>(
        &'a self,
        arena: &mut NounArena,
        cache: &mut NoteDataEncodeCache<'a>,
    ) -> Result<NounId, TxError> {
        let os = match &self.output_source {
            None => arena.atom_u64(0),
            Some(s) => {
                let z = arena.atom_u64(0);
                let sn = s.encode_noun(arena);
                arena.cell(z, sn)
            }
        };
        let lr = arena.encode_digest(&self.lock_root);
        let nd = self.note_data.encode_noun_cached(arena, cache)?;
        let gift = arena.atom_u64(self.gift);
        let ph = arena.encode_digest(&self.parent_hash);
        Ok(arena.tuple(&[os, lr, nd, gift, ph]))
    }

    /// `hashable:seed:v1` (OMITS `output-source`!).
    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let nd_h = self.note_data.hash_digest()?;
        let gift_h = hash_leaf_belt(Belt::new(self.gift)?);
        Ok(hash_pair(
            self.lock_root,
            hash_pair(nd_h, hash_pair(gift_h, self.parent_hash)),
        ))
    }

    fn hash_digest_cached<'a>(&'a self, cache: &mut NoteDataEncodeCache<'a>) -> Result<Digest, TxError> {
        let nd_h = cache.hash_note_data(&self.note_data)?;
        let gift_h = hash_leaf_belt(Belt::new(self.gift)?);
        Ok(hash_pair(
            self.lock_root,
            hash_pair(nd_h, hash_pair(gift_h, self.parent_hash)),
        ))
    }

    /// `sig-hashable:seed:v1` (INCLUDES `output-source`!).
    pub fn sig_hash_digest(&self) -> Result<Digest, TxError> {
        let os_h = Source::hash_unit_digest(self.output_source.as_ref());
        Ok(hash_pair(os_h, self.hash_digest()?))
    }

    fn sig_hash_digest_cached<'a>(
        &'a self,
        cache: &mut NoteDataEncodeCache<'a>,
    ) -> Result<Digest, TxError> {
        let os_h = Source::hash_unit_digest(self.output_source.as_ref());
        Ok(hash_pair(os_h, self.hash_digest_cached(cache)?))
    }

    /// Normalized copy with `output_source = None` (used when deriving output `source.hash`).
    pub fn without_output_source(&self) -> Self {
        Self {
            output_source: None,
            lock_root: self.lock_root,
            note_data: self.note_data.clone(),
            gift: self.gift,
            parent_hash: self.parent_hash,
        }
    }
}

/// Hash a `(z-set seed:v1)` for `tx-id` (`include_output_source = false`) or `sig-hash` (`true`).
pub fn hash_seeds_v1(seeds: &[SeedV1], include_output_source: bool) -> Result<Digest, TxError> {
    let mut tmp = NounArena::new();
    let mut cache = NoteDataEncodeCache::default();
    hash_seeds_v1_cached(seeds, include_output_source, &mut tmp, &mut cache)
}

fn hash_seeds_v1_cached<'a>(
    seeds: &'a [SeedV1],
    include_output_source: bool,
    arena: &mut NounArena,
    cache: &mut NoteDataEncodeCache<'a>,
) -> Result<Digest, TxError> {
    if let Some(&cached) = cache.seeds_hash_cache.get(&(seeds, include_output_source)) {
        return Ok(cached);
    }
    let mut tree = ZTree::Empty;
    for seed in seeds {
        let n = seed.encode_noun_cached(arena, cache)?;
        let ok = OrderedKey::from_noun_memo(arena, n, &cache.varlen_memo)?;
        let h = if include_output_source {
            seed.sig_hash_digest_cached(cache)?
        } else {
            seed.hash_digest_cached(cache)?
        };
        (tree, _) = tree.insert(arena, ok, h);
    }
    let digest = tree.hash_tree(&|h| *h);
    cache
        .seeds_hash_cache
        .insert((seeds, include_output_source), digest);
    Ok(digest)
}

/// v0 signature map entry `(pubkey, sig)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LegacySigEntry {
    pub pubkey: CheetahPoint,
    pub sig: BeltSchnorrSig,
}

fn encode_legacy_sig_map(arena: &mut NounArena, entries: &[LegacySigEntry]) -> Result<NounId, TxError> {
    let mut tree = ZTree::Empty;
    for e in entries {
        let k_n = encode_cheetah_point(arena, &e.pubkey);
        let ok = OrderedKey::from_prehashed(k_n, hash_cheetah_pubkey(&e.pubkey)?);
        (tree, _) = tree.insert(arena, ok, *e);
    }
    Ok(tree.encode_noun(arena, &|a, e| {
        let pk = encode_cheetah_point(a, &e.pubkey);
        let sg = encode_schnorr_sig(a, &e.sig);
        a.cell(pk, sg)
    }))
}

fn hash_legacy_sig_map(entries: &[LegacySigEntry]) -> Result<Digest, TxError> {
    let mut tmp = NounArena::new();
    let mut tree = ZTree::Empty;
    for e in entries {
        let k_n = encode_cheetah_point(&mut tmp, &e.pubkey);
        let pk_h = hash_cheetah_pubkey(&e.pubkey)?;
        let ok = OrderedKey::from_prehashed(k_n, pk_h);
        let sig_h = hash_schnorr_sig(&e.sig)?;
        (tree, _) = tree.insert(&tmp, ok, hash_pair(pk_h, sig_h));
    }
    Ok(tree.hash_tree(&|h| *h))
}

/// v1 `spend` = `[%0 spend-0]` (v0 note) | `[%1 spend-1]` (v1 note).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SpendV1 {
    Legacy {
        signature: Vec<LegacySigEntry>,
        signature_leaf_count: u64,
        seeds: Vec<SeedV1>,
        fee: u64,
    },
    Witness {
        witness: Witness,
        seeds: Vec<SeedV1>,
        fee: u64,
    },
}

impl SpendV1 {
    pub fn fee(&self) -> u64 {
        match self {
            Self::Legacy { fee, .. } | Self::Witness { fee, .. } => *fee,
        }
    }

    pub fn seeds(&self) -> &[SeedV1] {
        match self {
            Self::Legacy { seeds, .. } | Self::Witness { seeds, .. } => seeds,
        }
    }

    pub fn witness_leaf_count(&self) -> u64 {
        match self {
            Self::Legacy {
                signature_leaf_count,
                ..
            } => *signature_leaf_count,
            Self::Witness { witness, .. } => witness.leaf_count,
        }
    }

    /// Return the revealed `SpendCondition` if this is a `%1` witness spend.
    pub fn spend_condition(&self) -> Option<&SpendCondition> {
        match self {
            Self::Legacy { .. } => None,
            Self::Witness { witness, .. } => Some(witness.lmp.spend_condition()),
        }
    }

    pub fn witness_lmp(&self) -> Option<&LockMerkleProof> {
        match self {
            Self::Legacy { .. } => None,
            Self::Witness { witness, .. } => Some(&witness.lmp),
        }
    }

    /// Enforce `validate-basic:spend-0` / `spend-1`:
    /// non-empty seeds, based fee/gifts/note-data keys, canonical `< 2^32` Schnorr limbs,
    /// `witness.tim == 0`, and based `lmp.axis < PRIME`.
    pub fn validate_basic(&self) -> Result<(), TxError> {
        if self.seeds().is_empty() {
            return Err(TxError::Malformed("v1 spend must have at least one seed"));
        }
        let _ = Belt::new(self.fee())?;
        for seed in self.seeds() {
            let _ = Belt::new(seed.gift)?;
            for &k in seed.note_data.entries.keys() {
                let _ = Belt::new(k)?;
            }
        }
        match self {
            Self::Legacy { signature, .. } => {
                for entry in signature {
                    if !entry.sig.is_based() {
                        return Err(TxError::Malformed("schnorr signature limb >= 2^32"));
                    }
                }
            }
            Self::Witness { witness, .. } => {
                if witness.tim != 0 {
                    return Err(TxError::Malformed("witness tim field must be 0 (~)"));
                }
                let _ = Belt::new(witness.lmp.axis())?;
                for entry in &witness.pkh {
                    if !entry.sig.is_based() {
                        return Err(TxError::Malformed("schnorr signature limb >= 2^32"));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let (tag_id, body_id) = arena.as_cell(id)?;
        let tag = arena.as_u64(tag_id)?;
        if tag > 1 {
            return Err(TxError::Malformed("unknown v1 spend tag"));
        }
        let [auth_id, seeds_id, fee_id] = arena.as_tuple::<3>(body_id)?;
        let seeds = ctx.decode_seeds_zset(arena, seeds_id)?;
        let fee = arena.as_belt(fee_id)?.as_u64();
        match tag {
            0 => {
                let signature_leaf_count =
                    count_noun_leaves_memo(arena, auth_id, &mut ctx.leaf_count_memo)?;
                if signature_leaf_count > MAX_LEAF_COUNT {
                    return Err(TxError::Malformed(
                        "legacy signature leaf count exceeds maximum",
                    ));
                }
                let signature = ctx.decode_legacy_sig_map(arena, auth_id)?;
                Ok(Self::Legacy {
                    signature,
                    signature_leaf_count,
                    seeds,
                    fee,
                })
            }
            1 => {
                let witness = Witness::decode_noun_budgeted(arena, auth_id, ctx)?;
                Ok(Self::Witness {
                    witness,
                    seeds,
                    fee,
                })
            }
            _ => Err(TxError::Malformed("unknown v1 spend tag")),
        }
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let mut cache = NoteDataEncodeCache::default();
        self.encode_noun_cached(arena, &mut cache)
    }

    fn encode_noun_cached<'a>(
        &'a self,
        arena: &mut NounArena,
        cache: &mut NoteDataEncodeCache<'a>,
    ) -> Result<NounId, TxError> {
        let mut seeds_tree = ZTree::Empty;
        for s in self.seeds() {
            let n = s.encode_noun_cached(arena, cache)?;
            let ok = OrderedKey::from_noun_memo(arena, n, &cache.varlen_memo)?;
            (seeds_tree, _) = seeds_tree.insert(arena, ok, n);
        }
        let seeds_n = seeds_tree.encode_noun(arena, &|_, &n| n);
        let fee_n = arena.atom_u64(self.fee());
        match self {
            Self::Legacy { signature, .. } => {
                let tag = arena.atom_u64(0);
                let sig_n = encode_legacy_sig_map(arena, signature)?;
                let body = arena.tuple(&[sig_n, seeds_n, fee_n]);
                Ok(arena.cell(tag, body))
            }
            Self::Witness { witness, .. } => {
                let tag = arena.atom_u64(1);
                let wit_n = witness.encode_noun(arena)?;
                let body = arena.tuple(&[wit_n, seeds_n, fee_n]);
                Ok(arena.cell(tag, body))
            }
        }
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut cache = NoteDataEncodeCache::default();
        self.hash_digest_cached(&mut tmp, &mut cache)
    }

    fn hash_digest_cached<'a>(
        &'a self,
        arena: &mut NounArena,
        cache: &mut NoteDataEncodeCache<'a>,
    ) -> Result<Digest, TxError> {
        let seeds_h = hash_seeds_v1_cached(self.seeds(), false, arena, cache)?;
        let fee_h = hash_leaf_belt(Belt::new(self.fee())?);
        match self {
            Self::Legacy { signature, .. } => {
                let sig_h = hash_legacy_sig_map(signature)?;
                Ok(hash_pair(
                    hash_leaf_belt(Belt::ZERO),
                    hash_pair(sig_h, hash_pair(seeds_h, fee_h)),
                ))
            }
            Self::Witness { witness, .. } => {
                let wit_h = witness.hash_digest()?;
                Ok(hash_pair(
                    hash_leaf_belt(Belt::ONE),
                    hash_pair(wit_h, hash_pair(seeds_h, fee_h)),
                ))
            }
        }
    }

    /// `sig-hash:v1(spend) = hash-hashable([(sig-hashable:seeds seeds), leaf+fee])`.
    pub fn sig_hash(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut cache = NoteDataEncodeCache::default();
        self.sig_hash_cached(&mut tmp, &mut cache)
    }

    fn sig_hash_cached<'a>(
        &'a self,
        arena: &mut NounArena,
        cache: &mut NoteDataEncodeCache<'a>,
    ) -> Result<Digest, TxError> {
        let seeds_sh = hash_seeds_v1_cached(self.seeds(), true, arena, cache)?;
        let fee_h = hash_leaf_belt(Belt::new(self.fee())?);
        Ok(hash_pair(seeds_sh, fee_h))
    }
}

/// v1 `raw-tx` = `[%1 id=hash spends=(z-map nname spend)]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RawTxV1 {
    pub id: Digest,
    pub spends: Vec<(NoteName, SpendV1)>,
}

impl RawTxV1 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_with_ctx(arena, id, &mut ctx)
    }

    /// Decode a v1 `raw-tx` with strict mempool admission DoS budgets.
    pub fn decode_noun_for_mempool(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_mempool();
        Self::decode_noun_with_ctx(arena, id, &mut ctx)
    }

    fn decode_noun_with_ctx(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [ver_id, txid_id, spends_id] = arena.as_tuple::<3>(id)?;
        if arena.as_u64(ver_id)? != 1 {
            return Err(TxError::Malformed("v1 raw-tx version must be 1"));
        }
        let tx_id = arena.as_digest(txid_id)?;
        let pairs = decode_zmap_tap_budgeted(
            arena,
            spends_id,
            ctx.max_spends_per_tx,
            &mut ctx.remaining_key_logical_nodes,
        )?;
        ctx.charge_structural_items(pairs.len())?;
        let mut spends = Vec::with_capacity(pairs.len());
        for (name_id, spend_id) in pairs {
            spends.push((
                NoteName::decode_noun(arena, name_id)?,
                SpendV1::decode_noun_budgeted(arena, spend_id, ctx)?,
            ));
        }
        Ok(Self { id: tx_id, spends })
    }

    /// Enforce basic v1 raw-tx structural invariants (`tx-engine-1.hoon:1025, 1138, 1298`):
    /// non-empty spends, unique input note names, and `validate_basic()` on every spend.
    pub fn validate_basic(&self) -> Result<(), TxError> {
        if self.spends.is_empty() {
            return Err(TxError::Malformed("v1 raw-tx must have at least one spend"));
        }
        let mut seen = HashSet::with_capacity(self.spends.len());
        for (name, spend) in &self.spends {
            if !seen.insert(*name) {
                return Err(TxError::Malformed("duplicate input note name in v1 raw-tx"));
            }
            spend.validate_basic()?;
        }
        Ok(())
    }

    /// Indices into `self.spends` in exact canonical Hoon `~(tap z-by spends)` order
    /// (strictly descending `gor-tip` of `NoteName`).
    pub fn canonical_spend_order(&self) -> Result<Vec<usize>, TxError> {
        if self.spends.len() <= 1 {
            return Ok((0..self.spends.len()).collect());
        }
        let mut arena = NounArena::new();
        let mut spend_order: Vec<(usize, OrderedKey)> = Vec::with_capacity(self.spends.len());
        for (idx, (name, _)) in self.spends.iter().enumerate() {
            let k_n = name.encode_noun(&mut arena);
            let ok = OrderedKey::from_prehashed(k_n, name.varlen_digest());
            spend_order.push((idx, ok));
        }
        spend_order.sort_by(|(_, a), (_, b)| {
            if arena.nouns_equal(a.noun, b.noun) {
                Ordering::Equal
            } else if b.gor(a, &arena) {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        });
        Ok(spend_order.into_iter().map(|(idx, _)| idx).collect())
    }

    /// Return references to all seeds across all spends in exact canonical Hoon order:
    /// `~(tap z-by spends)` (descending `gor-tip` of `nname`), and within each spend
    /// `~(tap z-in seeds)` (descending `gor-tip` of full `seed` noun).
    ///
    /// Matches `tx-engine-1.hoon:2398-2410` and `tx-engine.hoon:1125-1132` bit-for-bit even
    /// when `RawTxV1` was constructed programmatically rather than decoded from a noun.
    fn canonical_tap_seeds(&self) -> Result<Vec<&SeedV1>, TxError> {
        let spend_indices = self.canonical_spend_order()?;
        let total_seeds: usize = self.spends.iter().map(|(_, sp)| sp.seeds().len()).sum();
        let mut out = Vec::with_capacity(total_seeds);
        let mut seed_arena = NounArena::new();
        let mut cache = NoteDataEncodeCache::default();

        for sp_idx in spend_indices {
            let seeds = self.spends[sp_idx].1.seeds();
            if seeds.len() <= 1 {
                out.extend(seeds.iter());
                continue;
            }
            if let Some(cached_order) = cache.seeds_order_cache.get(seeds) {
                for &s_idx in cached_order {
                    out.push(&seeds[s_idx]);
                }
                continue;
            }
            let mut seed_order: Vec<(usize, OrderedKey)> = Vec::with_capacity(seeds.len());
            for (s_idx, seed) in seeds.iter().enumerate() {
                let s_n = seed.encode_noun_cached(&mut seed_arena, &mut cache)?;
                let ok = OrderedKey::from_noun_memo(&seed_arena, s_n, &cache.varlen_memo)?;
                seed_order.push((s_idx, ok));
            }
            seed_order.sort_by(|(_, a), (_, b)| {
                if seed_arena.nouns_equal(a.noun, b.noun) {
                    Ordering::Equal
                } else if b.gor(a, &seed_arena) {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            });
            let indices: Vec<usize> = seed_order.into_iter().map(|(s_idx, _)| s_idx).collect();
            for &s_idx in &indices {
                out.push(&seeds[s_idx]);
            }
            cache.seeds_order_cache.insert(seeds, indices);
        }
        Ok(out)
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let mut cache = NoteDataEncodeCache::default();
        let mut tree = ZTree::Empty;
        for (name, spend) in &self.spends {
            let k_n = name.encode_noun(arena);
            let ok = OrderedKey::from_prehashed(k_n, name.varlen_digest());
            let s_n = spend.encode_noun_cached(arena, &mut cache)?;
            let pair = arena.cell(k_n, s_n);
            (tree, _) = tree.insert(arena, ok, pair);
        }
        let spends_n = tree.encode_noun(arena, &|_, &pair| pair);
        let ver = arena.atom_u64(1);
        let tid = arena.encode_digest(&self.id);
        Ok(arena.tuple(&[ver, tid, spends_n]))
    }

    /// Recompute canonical `tx-id` = `hash-hashable([leaf+%1, (hashable:spends spends)])`.
    pub fn compute_id(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut cache = NoteDataEncodeCache::default();
        let mut tree = ZTree::Empty;
        for (name, spend) in &self.spends {
            let k_n = name.encode_noun(&mut tmp);
            let ok = OrderedKey::from_prehashed(k_n, name.varlen_digest());
            let pair_h = hash_pair(
                name.hash_digest(),
                spend.hash_digest_cached(&mut tmp, &mut cache)?,
            );
            (tree, _) = tree.insert(&tmp, ok, pair_h);
        }
        let spends_h = tree.hash_tree(&|h| *h);
        Ok(hash_pair(hash_leaf_belt(Belt::ONE), spends_h))
    }

    pub fn total_fee(&self) -> Result<u64, TxError> {
        let mut sum = 0u64;
        for (_, sp) in &self.spends {
            sum = sum
                .checked_add(sp.fee())
                .ok_or(TxError::ValueConservation)?;
        }
        Ok(sum)
    }

    /// Exact minimum fee calculation at `height` (`tx-engine.hoon:1150-1218`).
    pub fn calculate_min_fee(&self, height: u64) -> Result<u64, TxError> {
        let bythos = height >= BYTHOS_PHASE_HEIGHT;
        let effective_base_fee = if bythos {
            BASE_FEE_NICKS
        } else {
            BASE_FEE_NICKS * 2
        };
        let witness_divisor = if bythos { INPUT_FEE_DIVISOR } else { 1 };

        let mut witness_words = 0u64;
        for (_, sp) in &self.spends {
            let w = sp.witness_leaf_count();
            if w > MAX_LEAF_COUNT {
                return Err(TxError::Malformed("witness leaf count exceeds maximum"));
            }
            witness_words = witness_words.saturating_add(w);
        }

        let seed_words: u64 = if bythos {
            let mut merged: HashMap<Digest, NoteData> = HashMap::new();
            // Iterate in exact Hoon `~(tap z-by spends)` -> `~(tap z-in seeds)` order
            // (`tx-engine.hoon:1122-1144`) so colliding `NoteData` keys overwrite identically!
            for seed in self.canonical_tap_seeds()? {
                merged
                    .entry(seed.lock_root)
                    .or_default()
                    .union_with(&seed.note_data);
            }
            let mut sum = 0u64;
            for nd in merged.values() {
                let w = nd.word_count();
                if w > NOTE_DATA_MAX_WORDS {
                    return Err(TxError::NoteDataTooLarge {
                        actual: w,
                        limit: NOTE_DATA_MAX_WORDS,
                    });
                }
                sum = sum.saturating_add(w);
            }
            sum
        } else {
            let mut sum = 0u64;
            for (_, sp) in &self.spends {
                for seed in sp.seeds() {
                    let w = seed.note_data.word_count();
                    if w > MAX_LEAF_COUNT {
                        return Err(TxError::Malformed("seed note-data leaf count exceeds maximum"));
                    }
                    sum = sum.saturating_add(w);
                }
            }
            sum
        };

        let seed_fee = (seed_words as u128) * (effective_base_fee as u128);
        let witness_fee =
            ((witness_words as u128) * (effective_base_fee as u128)) / (witness_divisor as u128);
        let total = seed_fee
            .checked_add(witness_fee)
            .ok_or(TxError::ValueConservation)?;
        let total_u64 = u64::try_from(total).map_err(|_| TxError::ValueConservation)?;
        Ok(total_u64.max(MIN_TX_FEE_NICKS))
    }

    /// Linear-time O(N) v1 output note derivation (`tx-engine-1.hoon:2395-2456`) with
    /// exact Hoon `validate:output` `assets-check` (`tx-engine-1.hoon:1437-1443`).
    ///
    /// Groups all seeds across all spends by `lock_root` in one O(N) hash-map pass,
    /// sums gifts, deduplicates full `SeedV1` (including `output_source`) per `lock_root`
    /// to verify `dedup_gift == total_gift`, merges `note_data`, checks `NOTE_DATA_MAX_WORDS`,
    /// and derives the canonical `NoteV1` (`name = [first(lock_root), last(src), ~]`).
    pub fn build_outputs(&self, origin_page: u64) -> Result<Vec<NoteV1>, TxError> {
        struct Acc<'a> {
            total_gift: u64,
            dedup_gift: u64,
            note_data: NoteData,
            unique_full_seeds: HashSet<&'a SeedV1>,
            normalized_seeds: Vec<SeedV1>,
        }
        let mut groups: HashMap<Digest, Acc<'_>> = HashMap::new();
        // Iterate in exact Hoon `~(tap z-by spends)` -> `~(tap z-in seeds)` order
        // (`tx-engine-1.hoon:2398-2436`) so `~(uni z-by existing incoming)` overwrites match bit-for-bit!
        for seed in self.canonical_tap_seeds()? {
            let entry = groups.entry(seed.lock_root).or_insert_with(|| Acc {
                total_gift: 0,
                dedup_gift: 0,
                note_data: NoteData::empty(),
                unique_full_seeds: HashSet::new(),
                normalized_seeds: Vec::new(),
            });
            entry.total_gift = entry
                .total_gift
                .checked_add(seed.gift)
                .ok_or(TxError::ValueConservation)?;
            if entry.unique_full_seeds.insert(seed) {
                entry.dedup_gift = entry
                    .dedup_gift
                    .checked_add(seed.gift)
                    .ok_or(TxError::ValueConservation)?;
                entry.normalized_seeds.push(seed.without_output_source());
            }
            entry.note_data.union_with(&seed.note_data);
        }

        let mut outputs = Vec::with_capacity(groups.len());
        let mut out_arena = NounArena::new();
        let mut out_cache = NoteDataEncodeCache::default();
        for (&lock_root, acc) in &groups {
            // Exact Hoon `validate:output` `assets-check` (`tx-engine-1.hoon:1437-1443`):
            // `~(put z-in seeds.child)` deduplicates full `SeedV1` (including `output_source`),
            // while `assets.note.child` sums every seed's gift across spends. Reject any
            // duplicate identical `SeedV1` with `gift > 0` across spends (`dedup_gift != total_gift`)!
            if acc.dedup_gift != acc.total_gift {
                return Err(TxError::ValueConservation);
            }
            let words = acc.note_data.word_count();
            if words > NOTE_DATA_MAX_WORDS {
                return Err(TxError::NoteDataTooLarge {
                    actual: words,
                    limit: NOTE_DATA_MAX_WORDS,
                });
            }
            let seeds_hash = hash_seeds_v1_cached(
                &acc.normalized_seeds,
                false,
                &mut out_arena,
                &mut out_cache,
            )?;
            let source = Source {
                hash: seeds_hash,
                is_coinbase: false,
            };
            let name = NoteName::v1(lock_root, &source);
            outputs.push(NoteV1 {
                origin_page,
                name,
                note_data: acc.note_data.clone(),
                assets: acc.total_gift,
            });
        }
        outputs.sort_by_key(|n| n.name);
        Ok(outputs)
    }

    /// Validate that every present `SeedV1.output_source` matches the derived output note last-name.
    pub fn validate_seed_output_sources(&self, outputs: &[NoteV1]) -> Result<(), TxError> {
        let mut last_by_first: HashMap<Digest, Digest> = HashMap::with_capacity(outputs.len());
        for out in outputs {
            last_by_first.insert(out.name.first, out.name.last);
        }
        for (_, spend) in &self.spends {
            for seed in spend.seeds() {
                if let Some(ref os) = seed.output_source {
                    let first = NoteName::v1_first_from_lock_root(seed.lock_root);
                    let expected_last = NoteName::v1_last_from_source(os);
                    if last_by_first.get(&first) != Some(&expected_last) {
                        return Err(TxError::Malformed(
                            "v1 seed output_source does not match derived output note last-name",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Return `true` if this v1 transaction carries un-hashed, unsigned malleable payload fields:
    /// - a present `output_source` on a signature-free spend (`signature.is_empty()` on `%0` or
    ///   `witness.pkh.is_empty()` on `%1`), or
    /// - a `Stub` `LockMerkleProof` with `axis != 1` on a protocol-fund note (`FUND_NOTE_FIRSTNAME`).
    pub fn has_malleable_noncanonical(&self) -> bool {
        let fund_first = *FUND_NOTE_FIRSTNAME;
        self.spends.iter().any(|(name, sp)| match sp {
            SpendV1::Legacy {
                signature, seeds, ..
            } => signature.is_empty() && seeds.iter().any(|s| s.output_source.is_some()),
            SpendV1::Witness { witness, seeds, .. } => {
                let unsigned_pinned =
                    witness.pkh.is_empty() && seeds.iter().any(|s| s.output_source.is_some());
                let noncanon_fund_stub = match &witness.lmp {
                    LockMerkleProof::Stub { axis, .. } => name.first == fund_first && *axis != 1,
                    LockMerkleProof::Full { .. } => false,
                };
                unsigned_pinned || noncanon_fund_stub
            }
        })
    }

    /// Verify without signature verification that `self` differs from an already-validated
    /// `stored` transaction ONLY in unsigned spend seeds (keeping every signed spend, witness,
    /// and fee identical).
    pub fn is_valid_unsigned_shrink(&self, stored: &Self) -> bool {
        if self.spends.len() != stored.spends.len() {
            return false;
        }
        let stored_map: HashMap<NoteName, &SpendV1> =
            stored.spends.iter().map(|(n, s)| (*n, s)).collect();
        if stored_map.len() != self.spends.len() {
            return false;
        }
        for (name, sp) in &self.spends {
            let Some(&ssp) = stored_map.get(name) else {
                return false;
            };
            match (sp, ssp) {
                (
                    SpendV1::Legacy {
                        signature: sig_a,
                        fee: fee_a,
                        ..
                    },
                    SpendV1::Legacy {
                        signature: sig_b,
                        fee: fee_b,
                        ..
                    },
                ) => {
                    if !sig_a.is_empty() || !sig_b.is_empty() {
                        if sp != ssp {
                            return false;
                        }
                    } else if fee_a != fee_b || sp.validate_basic().is_err() {
                        return false;
                    }
                }
                (
                    SpendV1::Witness {
                        witness: wit_a,
                        fee: fee_a,
                        ..
                    },
                    SpendV1::Witness {
                        witness: wit_b,
                        fee: fee_b,
                        ..
                    },
                ) => {
                    if !wit_a.pkh.is_empty() || !wit_b.pkh.is_empty() {
                        if sp != ssp {
                            return false;
                        }
                    } else if wit_a != wit_b || fee_a != fee_b || sp.validate_basic().is_err() {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// Deterministically canonicalize un-hashed, unsigned v1 payload fields in O(N) via exact
    /// iterative bottom-up 8-state treap DP (plus shrinking `axis > 1` to `axis = 1` on
    /// protocol-fund stub LMPs), preserving `tx_id`, non-increasing jammed bit-size, and
    /// consensus output validity.
    ///
    /// Confluent across all valid same-`tx_id` variants of an unsigned spend. Returns
    /// `(canonical_tx, canonical_jam_bytes, canonical_size_bits)`.
    pub fn canonicalize_with_jam(
        &self,
        orig_bytes: Vec<u8>,
        orig_size_bits: u64,
    ) -> Result<(Self, Vec<u8>, u64), TxError> {
        if !self.has_malleable_noncanonical() {
            return Ok((self.clone(), orig_bytes, orig_size_bits));
        }

        let src_map = build_output_sources_v1(&self.spends)?;

        // For multi-spend txs, collect stripped seeds appearing more than once across spends in
        // O(N) so historical cross-spend deduplication pairs preserve their `output_source`
        // without shielding unrelated spends.
        let mut protected: HashSet<SeedV1> = HashSet::new();
        if self.spends.len() > 1 {
            let mut seen: HashSet<SeedV1> = HashSet::new();
            for (_, sp) in &self.spends {
                for s in sp.seeds() {
                    let s0 = s.without_output_source();
                    if !seen.insert(s0.clone()) {
                        protected.insert(s0);
                    }
                }
            }
        }

        let fund_first = *FUND_NOTE_FIRSTNAME;
        let mut changed = false;
        let mut canon_spends = Vec::with_capacity(self.spends.len());
        for (name, sp) in &self.spends {
            let new_sp = match sp {
                SpendV1::Legacy {
                    signature,
                    signature_leaf_count,
                    seeds,
                    fee,
                } => {
                    if !signature.is_empty() {
                        sp.clone()
                    } else {
                        let new_seeds = canonicalize_seeds_v1(seeds, &protected, &src_map)?;
                        if new_seeds == *seeds {
                            sp.clone()
                        } else {
                            changed = true;
                            SpendV1::Legacy {
                                signature: signature.clone(),
                                signature_leaf_count: *signature_leaf_count,
                                seeds: new_seeds,
                                fee: *fee,
                            }
                        }
                    }
                }
                SpendV1::Witness {
                    witness,
                    seeds,
                    fee,
                } => {
                    let mut new_seeds = seeds.clone();
                    let mut sp_changed = false;
                    if witness.pkh.is_empty() {
                        let cand_seeds = canonicalize_seeds_v1(seeds, &protected, &src_map)?;
                        if cand_seeds != *seeds {
                            new_seeds = cand_seeds;
                            sp_changed = true;
                        }
                    }
                    let mut new_witness = witness.clone();
                    if let LockMerkleProof::Stub { ref mut axis, .. } = new_witness.lmp {
                        if name.first == fund_first && *axis > 1 {
                            *axis = 1;
                            sp_changed = true;
                        }
                    }
                    if sp_changed {
                        changed = true;
                        SpendV1::Witness {
                            witness: new_witness,
                            seeds: new_seeds,
                            fee: *fee,
                        }
                    } else {
                        sp.clone()
                    }
                }
            };
            canon_spends.push((*name, new_sp));
        }

        if !changed {
            return Ok((self.clone(), orig_bytes, orig_size_bits));
        }

        let cand = Self {
            id: self.id,
            spends: canon_spends,
        };
        if cand.compute_id()? != self.id {
            return Ok((self.clone(), orig_bytes, orig_size_bits));
        }

        let mut arena = NounArena::new();
        let cand_root = cand.encode_noun(&mut arena)?;
        let cand_jam = jam(&arena, cand_root)?;
        let cand_bits = cand_jam.bit_len as u64;
        if cand_bits > orig_size_bits {
            return Ok((self.clone(), orig_bytes, orig_size_bits));
        }

        let Ok(outputs) = cand.build_outputs(0) else {
            return Ok((self.clone(), orig_bytes, orig_size_bits));
        };
        if cand.validate_seed_output_sources(&outputs).is_err() {
            return Ok((self.clone(), orig_bytes, orig_size_bits));
        }

        Ok((cand, cand_jam.bytes, cand_bits))
    }

    /// Convenience wrapper over [`Self::canonicalize_with_jam`] for programmatic callers.
    pub fn canonicalize(&self) -> Result<(Self, bool), TxError> {
        if !self.has_malleable_noncanonical() {
            return Ok((self.clone(), false));
        }
        let mut arena = NounArena::new();
        let root = self.encode_noun(&mut arena)?;
        let orig_jam = jam(&arena, root)?;
        let orig_bits = orig_jam.bit_len as u64;
        let (cand, _, _) = self.canonicalize_with_jam(orig_jam.bytes, orig_bits)?;
        let changed = cand != *self;
        Ok((cand, changed))
    }

    /// Verify ALL spend witnesses, LockMerkleProofs, `014-aletheia` protocol-fund recovery,
    /// timelocks, hashlocks, AND every Cheetah Schnorr signature in parallel via Rayon.
    pub fn verify_all_witnesses_parallel(
        &self,
        block_height: u64,
        input_origin_pages: Option<&HashMap<NoteName, u64>>,
    ) -> Result<usize, TxError> {
        self.validate_basic()?;
        let mut sig_batch: Vec<SchnorrVerifyItem> = Vec::new();

        let spend_order = self.canonical_spend_order()?;
        let mut sig_arena = NounArena::new();
        let mut sig_cache = NoteDataEncodeCache::default();

        for sp_idx in spend_order {
            let (name, spend) = &self.spends[sp_idx];
            let sig_hash = spend.sig_hash_cached(&mut sig_arena, &mut sig_cache)?;
            match spend {
                SpendV1::Legacy { signature, .. } => {
                    for entry in signature {
                        sig_batch.push(SchnorrVerifyItem {
                            pubkey: entry.pubkey,
                            message: sig_hash,
                            sig: entry.sig,
                        });
                    }
                }
                SpendV1::Witness { witness, .. } => {
                    let lmp = &witness.lmp;
                    // Always enforce `based:lock-merkle-proof` (`axis < PRIME`, `tx-engine-1.hoon:2009`),
                    // even during `014-aletheia` protocol-fund recovery.
                    let _ = Belt::new(lmp.axis())?;

                    let sc = lmp.spend_condition();
                    // Reject empty `SpendCondition` (`tx-engine-1.hoon:1890, 1975, 2059, 2340`).
                    if sc.0.is_empty() {
                        return Err(TxError::LockFailed("empty spend condition"));
                    }
                    let sc_hash = sc.hash_digest()?;

                    let is_fund_recovery = name.first == *FUND_NOTE_FIRSTNAME;
                    if is_fund_recovery {
                        // 014-aletheia protocol-fund recovery (`tx-engine-1.hoon:2272-2354`):
                        // bypasses standard LMP root check and requires hash:lock(sc) == protocol-fund-address.
                        if sc_hash != *PROTOCOL_FUND_ADDRESS {
                            return Err(TxError::LockFailed(
                                "protocol fund recovery spend-condition hash mismatch",
                            ));
                        }
                        if block_height >= CONSENSUS_BATCH_PHASE_HEIGHT {
                            if let Some(origins) = input_origin_pages {
                                if let Some(&since) = origins.get(name) {
                                    let min_height =
                                        u128::from(since) + u128::from(COINBASE_TIMELOCK_MIN);
                                    if u128::from(block_height) < min_height {
                                        return Err(TxError::LockFailed(
                                            "protocol fund note immature (< 100 blocks)",
                                        ));
                                    }
                                }
                            }
                        }
                    } else {
                        if lmp.is_full() && block_height < BYTHOS_PHASE_HEIGHT {
                            return Err(TxError::LockFailed("full LMP not active before Bythos"));
                        }
                        if !lmp.check_authorization_leaf() {
                            return Err(TxError::LockFailed("invalid LMP authorization leaf"));
                        }
                        if !lmp.proof().verify_inclusion(sc_hash, lmp.axis()) {
                            return Err(TxError::LockFailed("LMP Merkle inclusion proof failed"));
                        }
                        let expected_first = NoteName::v1_first_from_lock_root(lmp.proof().root);
                        if expected_first != name.first {
                            return Err(TxError::LockFailed("LMP root does not match note first-name"));
                        }
                    }

                    // Unconditionally verify the Schnorr signature for EVERY entry in `witness.pkh`
                    // (matches `spends:validate` / `spend-1:verify-signatures` / `signatures:pkh-signature`
                    // `tx-engine-1.hoon:1299-1315, 2240-2250`), even if `sc` has no `%pkh` primitive!
                    // Per `tx-engine-1.hoon:2111-2115`, the `entry.pkh == hash(entry.pubkey)` key-hash
                    // binding is enforced strictly inside the `%pkh` check arm below.
                    let mut witness_pkhs: HashSet<Digest> = HashSet::with_capacity(witness.pkh.len());
                    for entry in &witness.pkh {
                        if !witness_pkhs.insert(entry.pkh) {
                            return Err(TxError::LockFailed("duplicate PKH entry in witness"));
                        }
                        sig_batch.push(SchnorrVerifyItem {
                            pubkey: entry.pubkey,
                            message: sig_hash,
                            sig: entry.sig,
                        });
                    }

                    // Preserve exact Hoon `%1` mainnet consensus parity (`validate-with-context:spends`
                    // / `check:hax` in `tx-engine-1.hoon:2150-2158`): reject duplicate `z-map` keys,
                    // and check `pre.hashable_digest == *h` strictly inside the `LockPrimitive::Hax`
                    // arm below (unreferenced based entries in `witness.hax` are accepted on `%1`).
                    let mut hax_map: HashMap<Digest, &HaxPreimage> =
                        HashMap::with_capacity(witness.hax.len());
                    for entry in &witness.hax {
                        if hax_map.insert(entry.hash, entry).is_some() {
                            return Err(TxError::LockFailed("duplicate HAX entry in witness"));
                        }
                    }

                    for prim in &sc.0 {
                        match prim {
                            LockPrimitive::Burn => {
                                return Err(TxError::LockFailed("note is burned (%brn)"));
                            }
                            LockPrimitive::Pkh { m, hashes } => {
                                if (witness_pkhs.len() as u64) != *m {
                                    return Err(TxError::LockFailed(
                                        "witness PKH count does not equal threshold m",
                                    ));
                                }
                                let allowed: HashSet<Digest> = hashes.iter().copied().collect();
                                for entry in &witness.pkh {
                                    if !allowed.contains(&entry.pkh) {
                                        return Err(TxError::LockFailed(
                                            "witness contains PKH not permitted by lock",
                                        ));
                                    }
                                    let computed_pkh = hash_cheetah_pubkey(&entry.pubkey)?;
                                    if computed_pkh != entry.pkh {
                                        return Err(TxError::LockFailed(
                                            "witness pubkey does not hash to PKH",
                                        ));
                                    }
                                }
                            }
                            LockPrimitive::Hax { hashes } => {
                                for h in hashes {
                                    let Some(pre) = hax_map.get(h) else {
                                        return Err(TxError::LockFailed("missing HAX preimage"));
                                    };
                                    if pre.hashable_digest != *h {
                                        return Err(TxError::LockFailed("HAX preimage digest mismatch"));
                                    }
                                }
                            }
                            LockPrimitive::Tim { rel, abs } => {
                                check_timelock_bounds(
                                    block_height,
                                    name,
                                    rel,
                                    abs,
                                    input_origin_pages,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        let total_sigs = sig_batch.len();
        if !batch_verify_belt_schnorr_parallel(&sig_batch)? {
            return Err(TxError::LockFailed("Cheetah Schnorr signature verification failed"));
        }
        Ok(total_sigs)
    }
}

fn check_timelock_bounds(
    block_height: u64,
    name: &NoteName,
    rel: &TimeLockRange,
    abs: &TimeLockRange,
    input_origin_pages: Option<&HashMap<NoteName, u64>>,
) -> Result<(), TxError> {
    if let Some(min_abs) = abs.min {
        if block_height < min_abs {
            return Err(TxError::LockFailed("absolute min timelock"));
        }
    }
    if let Some(max_abs) = abs.max {
        if block_height > max_abs {
            return Err(TxError::LockFailed("absolute max timelock"));
        }
    }
    if let Some(origins) = input_origin_pages {
        if let Some(&since) = origins.get(name) {
            if let Some(min_rel) = rel.min {
                let min_height = u128::from(since) + u128::from(min_rel);
                if u128::from(block_height) < min_height {
                    return Err(TxError::LockFailed("relative min timelock"));
                }
            }
            if let Some(max_rel) = rel.max {
                let max_height = u128::from(since) + u128::from(max_rel);
                if u128::from(block_height) > max_height {
                    return Err(TxError::LockFailed("relative max timelock"));
                }
            }
        }
    }
    Ok(())
}

/// v0 `nnote` (`[[%0 origin-page timelock] name sig source assets]`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NoteV0 {
    pub origin_page: u64,
    pub timelock: TimeLockIntent,
    pub name: NoteName,
    pub sig: LockV0,
    pub source: Source,
    pub assets: u64,
}

impl NoteV0 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [head_id, name_id, sig_id, src_id, assets_id] = arena.as_tuple::<5>(id)?;
        let [ver_id, origin_id, tl_id] = arena.as_tuple::<3>(head_id)?;
        if arena.as_u64(ver_id)? != 0 {
            return Err(TxError::Malformed("v0 note version must be 0"));
        }
        Ok(Self {
            origin_page: arena.as_belt(origin_id)?.as_u64(),
            timelock: TimeLockIntent::decode_noun(arena, tl_id)?,
            name: NoteName::decode_noun(arena, name_id)?,
            sig: LockV0::decode_noun_budgeted(arena, sig_id, ctx)?,
            source: Source::decode_noun(arena, src_id)?,
            assets: arena.as_belt(assets_id)?.as_u64(),
        })
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let head_h = hash_pair(
            hash_leaf_belt(Belt::ZERO),
            hash_pair(
                hash_leaf_belt(Belt::new(self.origin_page)?),
                self.timelock.hash_digest()?,
            ),
        );
        Ok(hash_pair(
            head_h,
            hash_pair(
                self.name.hash_digest(),
                hash_pair(
                    self.sig.hash_digest()?,
                    hash_pair(
                        self.source.hash_digest(),
                        hash_leaf_belt(Belt::new(self.assets)?),
                    ),
                ),
            ),
        ))
    }
}

/// v1 `nnote-1` (`[%1 origin-page name note-data assets]`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NoteV1 {
    pub origin_page: u64,
    pub name: NoteName,
    pub note_data: NoteData,
    pub assets: u64,
}

impl NoteV1 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [ver_id, origin_id, name_id, nd_id, assets_id] = arena.as_tuple::<5>(id)?;
        if arena.as_u64(ver_id)? != 1 {
            return Err(TxError::Malformed("v1 note version must be 1"));
        }
        Ok(Self {
            origin_page: arena.as_belt(origin_id)?.as_u64(),
            name: NoteName::decode_noun(arena, name_id)?,
            note_data: NoteData::decode_noun_budgeted(arena, nd_id, ctx)?,
            assets: arena.as_belt(assets_id)?.as_u64(),
        })
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        Ok(hash_pair(
            hash_leaf_belt(Belt::ONE),
            hash_pair(
                hash_leaf_belt(Belt::new(self.origin_page)?),
                hash_pair(
                    self.name.hash_digest(),
                    hash_pair(
                        self.note_data.hash_digest()?,
                        hash_leaf_belt(Belt::new(self.assets)?),
                    ),
                ),
            ),
        ))
    }
}

/// Unified UTXO note (v0 or v1) stored in Tier-1 MDBX `LiveUtxos`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Note {
    V0(NoteV0),
    V1(NoteV1),
}

impl Note {
    pub fn name(&self) -> NoteName {
        match self {
            Self::V0(n) => n.name,
            Self::V1(n) => n.name,
        }
    }

    pub fn assets(&self) -> u64 {
        match self {
            Self::V0(n) => n.assets,
            Self::V1(n) => n.assets,
        }
    }

    pub fn origin_page(&self) -> u64 {
        match self {
            Self::V0(n) => n.origin_page,
            Self::V1(n) => n.origin_page,
        }
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        match self {
            Self::V0(n) => n.hash_digest(),
            Self::V1(n) => n.hash_digest(),
        }
    }
}

/// v0 `seed` = `[output-source recipient timelock-intent gift parent-hash]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SeedV0 {
    pub output_source: Option<Source>,
    pub recipient: LockV0,
    pub timelock_intent: TimeLockIntent,
    pub gift: u64,
    pub parent_hash: Digest,
}

impl SeedV0 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [os_id, rec_id, tl_id, gift_id, ph_id] = arena.as_tuple::<5>(id)?;
        let output_source = match arena.as_unit(os_id)? {
            None => None,
            Some(s) => Some(Source::decode_noun(arena, s)?),
        };
        Ok(Self {
            output_source,
            recipient: LockV0::decode_noun_budgeted(arena, rec_id, ctx)?,
            timelock_intent: TimeLockIntent::decode_noun(arena, tl_id)?,
            gift: arena.as_belt(gift_id)?.as_u64(),
            parent_hash: arena.as_digest(ph_id)?,
        })
    }

    pub fn encode_noun(&self, arena: &mut NounArena) -> Result<NounId, TxError> {
        let os = match &self.output_source {
            None => arena.atom_u64(0),
            Some(s) => {
                let z = arena.atom_u64(0);
                let sn = s.encode_noun(arena);
                arena.cell(z, sn)
            }
        };
        let rec = self.recipient.encode_noun(arena)?;
        let tl = self.timelock_intent.encode_noun(arena);
        let gift = arena.atom_u64(self.gift);
        let ph = arena.encode_digest(&self.parent_hash);
        Ok(arena.tuple(&[os, rec, tl, gift, ph]))
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        Ok(hash_pair(
            self.recipient.hash_digest()?,
            hash_pair(
                self.timelock_intent.hash_digest()?,
                hash_pair(hash_leaf_belt(Belt::new(self.gift)?), self.parent_hash),
            ),
        ))
    }

    pub fn sig_hash_digest(&self) -> Result<Digest, TxError> {
        let os_h = Source::hash_unit_digest(self.output_source.as_ref());
        Ok(hash_pair(os_h, self.hash_digest()?))
    }
}

/// v0 `spend` = `[signature=(unit (z-map pk sig)) seeds=(z-set seed:v0) fee]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpendV0 {
    pub signature: Option<Vec<LegacySigEntry>>,
    pub seeds: Vec<SeedV0>,
    pub fee: u64,
}

impl SpendV0 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_budgeted(arena, id, &mut ctx)
    }

    fn decode_noun_budgeted(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [sig_id, seeds_id, fee_id] = arena.as_tuple::<3>(id)?;
        let signature = match arena.as_unit(sig_id)? {
            None => None,
            Some(m) => Some(ctx.decode_legacy_sig_map(arena, m)?),
        };
        let seeds = ctx.decode_v0_seeds_zset(arena, seeds_id)?;
        Ok(Self {
            signature,
            seeds,
            fee: arena.as_belt(fee_id)?.as_u64(),
        })
    }

    /// Exact `sig-hash:spend` for v0 spends (`tx-engine-0.hoon:2243-2248`).
    pub fn sig_hash(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut tree = ZTree::Empty;
        for seed in &self.seeds {
            let n = seed.encode_noun(&mut tmp)?;
            let ok = OrderedKey::from_noun(&tmp, n)?;
            (tree, _) = tree.insert(&tmp, ok, seed.sig_hash_digest()?);
        }
        let seeds_sig_h = tree.hash_tree(&|h| *h);
        Ok(hash_pair(seeds_sig_h, hash_leaf_belt(Belt::new(self.fee)?)))
    }

    pub fn hash_digest(&self) -> Result<Digest, TxError> {
        let sig_h = match &self.signature {
            None => hash_leaf_belt(Belt::ZERO),
            Some(m) => hash_pair(hash_leaf_belt(Belt::ZERO), hash_legacy_sig_map(m)?),
        };
        let mut tmp = NounArena::new();
        let mut tree = ZTree::Empty;
        for seed in &self.seeds {
            let n = seed.encode_noun(&mut tmp)?;
            let ok = OrderedKey::from_noun(&tmp, n)?;
            (tree, _) = tree.insert(&tmp, ok, seed.hash_digest()?);
        }
        let seeds_h = tree.hash_tree(&|h| *h);
        Ok(hash_pair(
            sig_h,
            hash_pair(seeds_h, hash_leaf_belt(Belt::new(self.fee)?)),
        ))
    }
}

/// v0 `raw-tx` = `[id inputs timelock-range total-fees]`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RawTxV0 {
    pub id: Digest,
    pub inputs: Vec<(NoteName, NoteV0, SpendV0)>,
    pub timelock_range: TimeLockRange,
    pub total_fees: u64,
}

impl RawTxV0 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_with_ctx(arena, id, &mut ctx)
    }

    fn decode_noun_with_ctx(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<Self, TxError> {
        let [txid_id, inputs_id, tl_id, fees_id] = arena.as_tuple::<4>(id)?;
        let tx_id = arena.as_digest(txid_id)?;
        let pairs = decode_zmap_tap_budgeted(
            arena,
            inputs_id,
            ctx.max_spends_per_tx,
            &mut ctx.remaining_key_logical_nodes,
        )?;
        ctx.charge_structural_items(pairs.len())?;
        let mut inputs = Vec::with_capacity(pairs.len());
        for (name_id, inp_id) in pairs {
            let (note_id, spend_id) = arena.as_cell(inp_id)?;
            inputs.push((
                NoteName::decode_noun(arena, name_id)?,
                NoteV0::decode_noun_budgeted(arena, note_id, ctx)?,
                SpendV0::decode_noun_budgeted(arena, spend_id, ctx)?,
            ));
        }
        Ok(Self {
            id: tx_id,
            inputs,
            timelock_range: TimeLockRange::decode_noun(arena, tl_id)?,
            total_fees: arena.as_belt(fees_id)?.as_u64(),
        })
    }

    pub fn compute_id(&self) -> Result<Digest, TxError> {
        let mut tmp = NounArena::new();
        let mut tree = ZTree::Empty;
        for (name, note, spend) in &self.inputs {
            let k_n = name.encode_noun(&mut tmp);
            let ok = OrderedKey::from_prehashed(k_n, name.varlen_digest());
            let inp_h = hash_pair(note.hash_digest()?, spend.hash_digest()?);
            let entry_h = hash_pair(name.hash_digest(), inp_h);
            (tree, _) = tree.insert(&tmp, ok, entry_h);
        }
        let inputs_h = tree.hash_tree(&|h| *h);
        let tl_h = self.timelock_range.hash_digest()?;
        let fees_h = hash_leaf_belt(Belt::new(self.total_fees)?);
        Ok(hash_pair(inputs_h, hash_pair(tl_h, fees_h)))
    }

    /// Derive canonical v0 output `NoteV0`s (`tx-engine-0.hoon:995-1079`).
    ///
    /// Enforces:
    /// - Non-empty `inputs` (`tx-engine-0.hoon:935, 999`)
    /// - No duplicate identical `SeedV0` across inputs targeting the same output (`tx-engine-0.hoon:1033-1035`)
    /// - Exact `~(tap z-in seeds.child)` traversal and `convert-from-intent` / `reconcile`
    ///   semantics (`tx-engine-0.hoon:1054-1078, 1310-1314`).
    pub fn build_outputs(&self, origin_page: u64) -> Result<Vec<NoteV0>, TxError> {
        if self.inputs.is_empty() {
            return Err(TxError::Malformed("v0 raw-tx must have at least one input"));
        }

        struct Acc {
            lock: LockV0,
            arena: NounArena,
            seeds_tree: ZTree<(SeedV0, Digest)>,
        }

        let mut groups: HashMap<Digest, Acc> = HashMap::new();
        for (_, _, spend) in &self.inputs {
            for seed in &spend.seeds {
                seed.recipient.validate_based()?;
                let lock_h = seed.recipient.hash_digest()?;
                let entry = groups.entry(lock_h).or_insert_with(|| Acc {
                    lock: seed.recipient.clone(),
                    arena: NounArena::new(),
                    seeds_tree: ZTree::Empty,
                });
                let seed_n = seed.encode_noun(&mut entry.arena)?;
                let ok = OrderedKey::from_noun(&entry.arena, seed_n)?;
                let seed_h = seed.hash_digest()?;
                let prev = std::mem::take(&mut entry.seeds_tree);
                let (next_tree, added) = prev.insert(&entry.arena, ok, (seed.clone(), seed_h));
                entry.seeds_tree = next_tree;
                // `tx-engine-0.hoon:1033-1035`: reject duplicate identical seed in output.
                if !added {
                    return Err(TxError::Malformed("duplicate v0 seed across inputs"));
                }
            }
        }

        let mut outputs = Vec::with_capacity(groups.len());
        for (_, acc) in groups {
            let source = Source {
                hash: acc.seeds_tree.hash_tree(&|(_, h)| *h),
                is_coinbase: false,
            };

            let mut assets = 0u64;
            let mut timelock = TimeLockIntent(None);
            // Exact `birth-children` (`tx-engine-0.hoon:1054-1078`):
            // iterates `~(tap z-in seeds.child)` and evaluates:
            //   `=? timelock.note.chi !=(~ timelock-intent.seed)`
            //   `  (reconcile timelock.note.child timelock-intent.seed)`
            // Note: in `tx-engine-0.hoon:1058`, `timelock.note.child` refers to the un-mutated
            // outer `child` (`~`), so `reconcile(~, intent)` evaluates to
            // `(convert-from-intent intent)` whenever `timelock-intent != ~`.
            let initial_child_timelock = TimeLockIntent(None);
            for (seed, _) in acc.seeds_tree.tap() {
                if seed.timelock_intent.0.is_some() {
                    timelock = reconcile_v0_timelock(initial_child_timelock, seed.timelock_intent)?;
                }
                assets = assets
                    .checked_add(seed.gift)
                    .ok_or(TxError::ValueConservation)?;
            }

            let name = NoteName::v0(&acc.lock, &source, &timelock)?;
            outputs.push(NoteV0 {
                origin_page,
                timelock,
                name,
                sig: acc.lock,
                source,
                assets,
            });
        }
        outputs.sort_by_key(|n| n.name);
        Ok(outputs)
    }

    /// Verify all v0 spend Cheetah Schnorr signatures & `m`-of-`n` pubkey thresholds in parallel!
    pub fn verify_signatures_parallel(&self) -> Result<usize, TxError> {
        if self.inputs.is_empty() {
            return Err(TxError::Malformed("v0 raw-tx must have at least one input"));
        }
        let mut batch: Vec<SchnorrVerifyItem> = Vec::new();
        for (_, note, spend) in &self.inputs {
            note.sig.validate_based()?;
            let Some(sigs) = &spend.signature else {
                return Err(TxError::LockFailed("v0 spend missing signature map"));
            };
            let allowed: HashSet<CheetahPoint> = note.sig.pubkeys.iter().copied().collect();
            let mut unique_signers: HashSet<CheetahPoint> = HashSet::with_capacity(sigs.len());
            let sig_hash = spend.sig_hash()?;
            for entry in sigs {
                if !allowed.contains(&entry.pubkey) {
                    return Err(TxError::LockFailed("v0 signer pubkey not in note lock"));
                }
                if !unique_signers.insert(entry.pubkey) {
                    return Err(TxError::LockFailed("duplicate signer in v0 spend"));
                }
                batch.push(SchnorrVerifyItem {
                    pubkey: entry.pubkey,
                    message: sig_hash,
                    sig: entry.sig,
                });
            }
            if (unique_signers.len() as u64) < note.sig.m {
                return Err(TxError::LockFailed("v0 spend below m-of-n threshold"));
            }
        }
        let count = batch.len();
        if !batch_verify_belt_schnorr_parallel(&batch)? {
            return Err(TxError::InvalidSignature);
        }
        Ok(count)
    }
}

/// Exact Hoon `reconcile` (`tx-engine-0.hoon:1072-1078`) using `convert-from-intent` (`1310-1314`).
fn reconcile_v0_timelock(
    a: TimeLockIntent,
    b: TimeLockIntent,
) -> Result<TimeLockIntent, TxError> {
    if b.0.is_none() {
        return Ok(a);
    }
    let b_timelock = b.into_canonical_timelock();
    if a.0.is_none() {
        return Ok(b_timelock);
    }
    if a == b_timelock {
        Ok(a)
    } else {
        Err(TxError::Malformed("conflicting v0 seed timelock intents"))
    }
}

/// Validated v1 transaction stored in blocks/SQLite: `[%1 raw-tx total-size outputs]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidatedTxV1 {
    pub raw_tx: RawTxV1,
    pub total_size: u64,
    pub outputs: Vec<NoteV1>,
}

impl ValidatedTxV1 {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<(Self, NounId), TxError> {
        let mut ctx = TxDecodeContext::for_consensus();
        Self::decode_noun_with_ctx(arena, id, &mut ctx)
    }

    /// Decode ONLY the wrapped `RawTxV1` from a `ValidatedTxV1 = [%1 raw_tx size outputs]` noun
    /// without decoding the discarded `outputs` set (eliminates `ValidatedTxV1.outputs` backref
    /// OOM/CPU amplification in mempool, validator, mining, and RPC read paths).
    pub fn decode_raw_only(arena: &NounArena, id: NounId) -> Result<(RawTxV1, NounId), TxError> {
        let [ver_id, raw_id, size_id, _outputs_id] = arena.as_tuple::<4>(id)?;
        if arena.as_u64(ver_id)? != 1 {
            return Err(TxError::Malformed("validated v1 tx version must be 1"));
        }
        let _total_size = arena.as_u64(size_id)?;
        let raw_tx = RawTxV1::decode_noun(arena, raw_id)?;
        Ok((raw_tx, raw_id))
    }

    /// Same as [`Self::decode_raw_only`], enforcing strict mempool decode DoS budgets.
    pub fn decode_raw_only_for_mempool(
        arena: &NounArena,
        id: NounId,
    ) -> Result<(RawTxV1, NounId), TxError> {
        let [ver_id, raw_id, size_id, _outputs_id] = arena.as_tuple::<4>(id)?;
        if arena.as_u64(ver_id)? != 1 {
            return Err(TxError::Malformed("validated v1 tx version must be 1"));
        }
        let _total_size = arena.as_u64(size_id)?;
        let raw_tx = RawTxV1::decode_noun_for_mempool(arena, raw_id)?;
        Ok((raw_tx, raw_id))
    }

    fn decode_noun_with_ctx(
        arena: &NounArena,
        id: NounId,
        ctx: &mut TxDecodeContext,
    ) -> Result<(Self, NounId), TxError> {
        let [ver_id, raw_id, size_id, outputs_id] = arena.as_tuple::<4>(id)?;
        if arena.as_u64(ver_id)? != 1 {
            return Err(TxError::Malformed("validated v1 tx version must be 1"));
        }
        let raw_tx = RawTxV1::decode_noun_with_ctx(arena, raw_id, ctx)?;
        let total_size = arena.as_u64(size_id)?;
        let out_nodes = decode_zset_tap_budgeted(
            arena,
            outputs_id,
            ctx.max_spends_per_tx,
            &mut ctx.remaining_key_logical_nodes,
        )?;
        let mut outputs = Vec::with_capacity(out_nodes.len());
        for on in out_nodes {
            let (note_id, _seeds_id) = arena.as_cell(on)?;
            outputs.push(NoteV1::decode_noun_budgeted(arena, note_id, ctx)?);
        }
        outputs.sort_by_key(|n| n.name);
        Ok((
            Self {
                raw_tx,
                total_size,
                outputs,
            },
            raw_id,
        ))
    }
}

/// O(1) unambiguous structural classifier distinguishing a `ValidatedTxV1 = [%1 raw_tx size outputs]`
/// wrapper from a bare `RawTxV1 = [%1 tx_id spends]` (or `RawTxV0`).
///
/// Prevents `if let Ok(...) else` fallback paths from masking genuine inner decode errors as
/// `NounError::ExpectedAtom`.
pub fn is_validated_tx_v1_wrapper(arena: &NounArena, id: NounId) -> bool {
    let Ok((head, tail)) = arena.as_cell(id) else {
        return false;
    };
    if !arena.is_atom(head) || arena.as_u64(head).ok() != Some(1) {
        return false;
    }
    let Ok((field1, rest)) = arena.as_cell(tail) else {
        return false;
    };
    // A bare `RawTxV1` has a 5-belt `Digest` at `field1`; `ValidatedTxV1` has `[%1 tx_id spends]`.
    if arena.as_digest(field1).is_ok() {
        return false;
    }
    let Ok((inner_ver, _)) = arena.as_cell(field1) else {
        return false;
    };
    arena.as_u64(inner_ver).ok() == Some(1) && arena.as_cell(rest).is_ok()
}

/// O(1) header-only extraction of `tx_id` from a cued `ValidatedTxV1`, `RawTxV1`, or `RawTxV0`
/// noun without decoding witnesses, `hax` preimages, or `NoteData`.
pub fn extract_tx_id_from_noun(arena: &NounArena, id: NounId) -> Result<Digest, TxError> {
    let (head, tail) = arena.as_cell(id)?;
    if arena.is_atom(head) {
        if arena.as_u64(head)? != 1 {
            return Err(TxError::Malformed("v1 tx version must be 1"));
        }
        let (field1, rest) = arena.as_cell(tail)?;
        // Check `RawTxV1 = [%1 tx_id spends]` FIRST: a 5-belt `Digest` has atom `b1` at
        // `.tail.head`, whereas `ValidatedTxV1`'s `field1 = [%1 tx_id spends]` has a 5-belt cell
        // at `.tail.head`. Thus `arena.as_digest(field1)` unambiguously matches ANY `RawTxV1`
        // (including `tx_id.limbs[0] == 1`) and can NEVER match a `ValidatedTxV1`.
        if let Ok(d) = arena.as_digest(field1) {
            return Ok(d);
        }
        let [inner_ver, txid_id, _spends_id] = arena.as_tuple::<3>(field1)?;
        if arena.as_u64(inner_ver)? != 1 {
            return Err(TxError::Malformed("validated v1 inner raw-tx version must be 1"));
        }
        let _ = arena.as_cell(rest)?;
        Ok(arena.as_digest(txid_id)?)
    } else {
        // `RawTxV0 = [tx_id inputs timelock_range total_fees]`
        let [txid_id, _, _, _] = arena.as_tuple::<4>(id)?;
        Ok(arena.as_digest(txid_id)?)
    }
}

/// Version-dispatched `raw-tx` (v0 or v1).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RawTx {
    V0(RawTxV0),
    V1(RawTxV1),
}

impl RawTx {
    pub fn decode_noun(arena: &NounArena, id: NounId) -> Result<Self, TxError> {
        Self::decode_noun_with_gates(arena, id, true, true)
    }

    /// Decode `RawTx::V0` or `RawTx::V1` with consensus wire budgets while enforcing height-dependent
    /// version gates (`allow_v0`, `allow_v1`) in O(1) BEFORE decoding any payload body.
    pub fn decode_noun_with_gates(
        arena: &NounArena,
        id: NounId,
        allow_v0: bool,
        allow_v1: bool,
    ) -> Result<Self, TxError> {
        Self::decode_noun_with_gates_and_mode(arena, id, allow_v0, allow_v1, false)
    }

    /// Same as [`Self::decode_noun_with_gates`], enforcing strict mempool decode DoS budgets.
    pub fn decode_noun_for_mempool(
        arena: &NounArena,
        id: NounId,
        allow_v0: bool,
        allow_v1: bool,
    ) -> Result<Self, TxError> {
        Self::decode_noun_with_gates_and_mode(arena, id, allow_v0, allow_v1, true)
    }

    fn decode_noun_with_gates_and_mode(
        arena: &NounArena,
        id: NounId,
        allow_v0: bool,
        allow_v1: bool,
        for_mempool: bool,
    ) -> Result<Self, TxError> {
        let (head, _) = arena.as_cell(id)?;
        let mut ctx = if for_mempool {
            TxDecodeContext::for_mempool()
        } else {
            TxDecodeContext::for_consensus()
        };
        if arena.is_atom(head) {
            if arena.as_u64(head)? != 1 {
                return Err(TxError::Malformed("v1 tx version must be 1"));
            }
            if !allow_v1 {
                return Err(TxError::Malformed(
                    "v1 transactions are not accepted before v1 activation",
                ));
            }
            Ok(Self::V1(RawTxV1::decode_noun_with_ctx(arena, id, &mut ctx)?))
        } else {
            if !allow_v0 {
                return Err(TxError::Malformed(
                    "v0 transactions are not accepted after v1 activation",
                ));
            }
            Ok(Self::V0(RawTxV0::decode_noun_with_ctx(arena, id, &mut ctx)?))
        }
    }

    pub fn decode_jam(bytes: &[u8]) -> Result<(Self, usize), TxError> {
        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, bytes, CueBudget::CONSENSUS_TX, false)?;
        let tx = Self::decode_noun(&arena, root)?;
        let bit_len = jam(&arena, root)?.bit_len;
        Ok((tx, bit_len))
    }

    pub fn id(&self) -> Digest {
        match self {
            Self::V0(t) => t.id,
            Self::V1(t) => t.id,
        }
    }

    pub fn version(&self) -> u32 {
        match self {
            Self::V0(_) => 0,
            Self::V1(_) => 1,
        }
    }

    pub fn compute_id(&self) -> Result<Digest, TxError> {
        match self {
            Self::V0(t) => t.compute_id(),
            Self::V1(t) => t.compute_id(),
        }
    }

    pub fn total_fee(&self) -> Result<u64, TxError> {
        match self {
            Self::V0(t) => Ok(t.total_fees),
            Self::V1(t) => t.total_fee(),
        }
    }

    pub fn input_names(&self) -> Vec<NoteName> {
        match self {
            Self::V0(t) => t.inputs.iter().map(|(n, _, _)| *n).collect(),
            Self::V1(t) => t.spends.iter().map(|(n, _)| *n).collect(),
        }
    }

    pub fn has_malleable_noncanonical(&self) -> bool {
        match self {
            Self::V0(_) => false,
            Self::V1(t) => t.has_malleable_noncanonical(),
        }
    }
}

/// Compute per-`lock_root` canonical output sources and backref-aware jam bit-weights in O(N)
/// from stripped seeds and immutable hashes already present in signed spends or `note_data`.
fn build_output_sources_v1(
    spends: &[(NoteName, SpendV1)],
) -> Result<HashMap<Digest, (Source, u64)>, TxError> {
    let mut grouped: HashMap<Digest, Vec<SeedV1>> = HashMap::new();
    let mut reused: HashSet<Digest> = HashSet::new();

    for (_, sp) in spends {
        let signed = match sp {
            SpendV1::Legacy { signature, .. } => !signature.is_empty(),
            SpendV1::Witness { witness, .. } => !witness.pkh.is_empty(),
        };
        for s in sp.seeds() {
            let s0 = s.without_output_source();
            grouped.entry(s0.lock_root).or_default().push(s0);
            if signed {
                if let Some(os) = s.output_source {
                    reused.insert(os.hash);
                }
            }
            for val in s.note_data.entries.values() {
                // Only 5-leaf (`Digest`) or 6-leaf (`Source = [Digest loobean]`) values can match.
                if val.leaf_count != 5 && val.leaf_count != 6 {
                    continue;
                }
                let mut nd_arena = NounArena::new();
                let Ok(v_id) =
                    cue_with_budget(&mut nd_arena, &val.jammed, CueBudget::CONSENSUS_TX, false)
                else {
                    continue;
                };
                if val.leaf_count == 6 {
                    if let Ok((h_id, t_id)) = nd_arena.as_cell(v_id) {
                        if nd_arena.as_loobean(t_id).is_ok() {
                            if let Ok(d) = nd_arena.as_digest(h_id) {
                                reused.insert(d);
                            }
                        }
                    }
                } else if let Ok(d) = nd_arena.as_digest(v_id) {
                    reused.insert(d);
                }
            }
        }
    }

    let mut out = HashMap::with_capacity(grouped.len());
    let mut hash_arena = NounArena::new();
    let mut hash_cache = NoteDataEncodeCache::default();
    for (lock_root, stripped_seeds) in &grouped {
        let seeds_hash =
            hash_seeds_v1_cached(stripped_seeds, false, &mut hash_arena, &mut hash_cache)?;
        let src = Source {
            hash: seeds_hash,
            is_coinbase: false,
        };
        let weight = if reused.contains(&src.hash) {
            20u64
        } else {
            let mut w_arena = NounArena::new();
            let z = w_arena.atom_u64(0);
            let sn = src.encode_noun(&mut w_arena);
            let unit_src = w_arena.cell(z, sn);
            jam(&w_arena, unit_src)?.bit_len as u64
        };
        out.insert(*lock_root, (src, weight));
    }
    Ok(out)
}

/// Deterministically canonicalize un-hashed `output_source` fields on an unsigned spend's
/// `seeds` treap in O(N) via strictly iterative bottom-up Tree DP over the 8 treap boundary
/// states `(root, leftmost, rightmost) in {0,1}^3`, weighted by backref-aware jam bit-size.
fn canonicalize_seeds_v1(
    seeds: &[SeedV1],
    protected: &HashSet<SeedV1>,
    src_map: &HashMap<Digest, (Source, u64)>,
) -> Result<Vec<SeedV1>, TxError> {
    let has_strippable = seeds
        .iter()
        .any(|s| s.output_source.is_some() && !protected.contains(&s.without_output_source()));
    if !has_strippable {
        return Ok(seeds.to_vec());
    }

    // Build canonical treap for `seeds` and compute exact target treap hash.
    let mut arena = NounArena::new();
    let mut cache = NoteDataEncodeCache::default();
    let mut orig_tree: ZTree<SeedV1> = ZTree::Empty;
    for s in seeds {
        let n = s.encode_noun_cached(&mut arena, &mut cache)?;
        let ok = OrderedKey::from_noun_memo(&arena, n, &cache.varlen_memo)?;
        (orig_tree, _) = orig_tree.insert(&arena, ok, s.clone());
    }
    let target = hash_seeds_v1(seeds, false)?;

    // Fast path: if stripping every non-protected seed preserves exact treap hash, that achieves
    // zero cost globally and requires no DP.
    let all_stripped: Vec<SeedV1> = seeds
        .iter()
        .map(|s| {
            let s0 = s.without_output_source();
            if s.output_source.is_none() || protected.contains(&s0) {
                s.clone()
            } else {
                s0
            }
        })
        .collect();
    if hash_seeds_v1(&all_stripped, false)? == target {
        let mut s_arena = NounArena::new();
        let mut s_cache = NoteDataEncodeCache::default();
        let mut s_tree: ZTree<SeedV1> = ZTree::Empty;
        for s in &all_stripped {
            let n = s.encode_noun_cached(&mut s_arena, &mut s_cache)?;
            let ok = OrderedKey::from_noun_memo(&s_arena, n, &s_cache.varlen_memo)?;
            (s_tree, _) = s_tree.insert(&s_arena, ok, s.clone());
        }
        return Ok(s_tree.into_tap());
    }

    struct DpCand {
        bit: bool,
        w: u64,
        seed: SeedV1,
        key: OrderedKey,
    }
    #[derive(Copy, Clone)]
    struct DpTreeNode {
        cand_idx: usize,
        left: Option<usize>,
        right: Option<usize>,
    }
    #[derive(Copy, Clone)]
    struct DpSt {
        cost: u64,
        tree_idx: usize,
        rt: usize,
        lm: usize,
        rm: usize,
    }

    #[inline]
    fn gor_c(a: &DpCand, b: &DpCand, arena: &NounArena) -> bool {
        !arena.nouns_equal(a.key.noun, b.key.noun) && a.key.gor(&b.key, arena)
    }

    #[inline]
    fn mor_c(a: &DpCand, b: &DpCand, arena: &NounArena) -> bool {
        !arena.nouns_equal(a.key.noun, b.key.noun) && a.key.mor(&b.key, arena)
    }

    fn pick_min(sts: &[DpSt]) -> Option<DpSt> {
        let mut best: Option<DpSt> = None;
        for &s in sts {
            if best.is_none_or(|b| s.cost < b.cost) {
                best = Some(s);
            }
        }
        best
    }

    fn pick_left(
        lsts: &[DpSt],
        c: usize,
        lm_b: bool,
        cands: &[DpCand],
        arena: &NounArena,
    ) -> Option<DpSt> {
        let mut best: Option<DpSt> = None;
        let cc = &cands[c];
        for &sl in lsts {
            if cands[sl.lm].bit == lm_b
                && mor_c(cc, &cands[sl.rt], arena)
                && gor_c(&cands[sl.rm], cc, arena)
                && best.is_none_or(|b| sl.cost < b.cost)
            {
                best = Some(sl);
            }
        }
        best
    }

    fn pick_right(
        rsts: &[DpSt],
        c: usize,
        rm_b: bool,
        cands: &[DpCand],
        arena: &NounArena,
    ) -> Option<DpSt> {
        let mut best: Option<DpSt> = None;
        let cc = &cands[c];
        for &sr in rsts {
            if cands[sr.rm].bit == rm_b
                && mor_c(cc, &cands[sr.rt], arena)
                && gor_c(cc, &cands[sr.lm], arena)
                && best.is_none_or(|b| sr.cost < b.cost)
            {
                best = Some(sr);
            }
        }
        best
    }

    enum DpStep<'a> {
        Visit(&'a ZTree<SeedV1>),
        Combine(&'a SeedV1, bool, bool),
    }

    let mut dp_arena = NounArena::new();
    let mut cands_pool: Vec<DpCand> = Vec::with_capacity(seeds.len() * 2);
    let mut tree_pool: Vec<DpTreeNode> = Vec::with_capacity(seeds.len() * 8);
    let mut stack: Vec<DpStep<'_>> = vec![DpStep::Visit(&orig_tree)];
    let mut results: Vec<Vec<DpSt>> = Vec::new();

    while let Some(step) = stack.pop() {
        match step {
            DpStep::Visit(tr) => {
                if let Some((cur, left, right)) = tr.as_node() {
                    let has_l = !left.is_empty();
                    let has_r = !right.is_empty();
                    stack.push(DpStep::Combine(cur, has_l, has_r));
                    if has_r {
                        stack.push(DpStep::Visit(right));
                    }
                    if has_l {
                        stack.push(DpStep::Visit(left));
                    }
                }
            }
            DpStep::Combine(cur, has_l, has_r) => {
                let rsts = if has_r {
                    results.pop().unwrap_or_default()
                } else {
                    Vec::new()
                };
                let lsts = if has_l {
                    results.pop().unwrap_or_default()
                } else {
                    Vec::new()
                };

                let s0 = cur.without_output_source();
                let mut node_cands: Vec<usize> = Vec::with_capacity(2);
                if protected.contains(&s0) {
                    let n = cur.encode_noun(&mut dp_arena)?;
                    let key = OrderedKey::from_noun(&dp_arena, n)?;
                    let idx = cands_pool.len();
                    cands_pool.push(DpCand {
                        bit: cur.output_source.is_some(),
                        w: 0,
                        seed: cur.clone(),
                        key,
                    });
                    node_cands.push(idx);
                } else {
                    let n0 = s0.encode_noun(&mut dp_arena)?;
                    let key0 = OrderedKey::from_noun(&dp_arena, n0)?;
                    let idx0 = cands_pool.len();
                    cands_pool.push(DpCand {
                        bit: false,
                        w: 0,
                        seed: s0.clone(),
                        key: key0,
                    });
                    node_cands.push(idx0);

                    if let Some(&(src, weight)) = src_map.get(&cur.lock_root) {
                        let s1 = SeedV1 {
                            output_source: Some(src),
                            ..s0
                        };
                        let n1 = s1.encode_noun(&mut dp_arena)?;
                        let key1 = OrderedKey::from_noun(&dp_arena, n1)?;
                        let idx1 = cands_pool.len();
                        cands_pool.push(DpCand {
                            bit: true,
                            w: weight,
                            seed: s1,
                            key: key1,
                        });
                        node_cands.push(idx1);
                    }
                }

                let mut out: Vec<DpSt> = Vec::with_capacity(8);
                for c in node_cands {
                    let c_cost = cands_pool[c].w;
                    if !has_l {
                        if !has_r {
                            let tree_idx = tree_pool.len();
                            tree_pool.push(DpTreeNode {
                                cand_idx: c,
                                left: None,
                                right: None,
                            });
                            out.push(DpSt {
                                cost: c_cost,
                                tree_idx,
                                rt: c,
                                lm: c,
                                rm: c,
                            });
                            continue;
                        }
                        for rm_b in [false, true] {
                            if let Some(br) = pick_right(&rsts, c, rm_b, &cands_pool, &dp_arena) {
                                let tree_idx = tree_pool.len();
                                tree_pool.push(DpTreeNode {
                                    cand_idx: c,
                                    left: None,
                                    right: Some(br.tree_idx),
                                });
                                out.push(DpSt {
                                    cost: c_cost.saturating_add(br.cost),
                                    tree_idx,
                                    rt: c,
                                    lm: c,
                                    rm: br.rm,
                                });
                            }
                        }
                        continue;
                    }
                    if !has_r {
                        for lm_b in [false, true] {
                            if let Some(bl) = pick_left(&lsts, c, lm_b, &cands_pool, &dp_arena) {
                                let tree_idx = tree_pool.len();
                                tree_pool.push(DpTreeNode {
                                    cand_idx: c,
                                    left: Some(bl.tree_idx),
                                    right: None,
                                });
                                out.push(DpSt {
                                    cost: c_cost.saturating_add(bl.cost),
                                    tree_idx,
                                    rt: c,
                                    lm: bl.lm,
                                    rm: c,
                                });
                            }
                        }
                        continue;
                    }
                    let bl0 = pick_left(&lsts, c, false, &cands_pool, &dp_arena);
                    let bl1 = pick_left(&lsts, c, true, &cands_pool, &dp_arena);
                    let br0 = pick_right(&rsts, c, false, &cands_pool, &dp_arena);
                    let br1 = pick_right(&rsts, c, true, &cands_pool, &dp_arena);
                    for (bl_opt, br_opt) in [(bl0, br0), (bl0, br1), (bl1, br0), (bl1, br1)] {
                        if let (Some(bl), Some(br)) = (bl_opt, br_opt) {
                            let tree_idx = tree_pool.len();
                            tree_pool.push(DpTreeNode {
                                cand_idx: c,
                                left: Some(bl.tree_idx),
                                right: Some(br.tree_idx),
                            });
                            out.push(DpSt {
                                cost: c_cost.saturating_add(bl.cost).saturating_add(br.cost),
                                tree_idx,
                                rt: c,
                                lm: bl.lm,
                                rm: br.rm,
                            });
                        }
                    }
                }
                results.push(out);
            }
        }
    }

    let root_sts = results.pop().unwrap_or_default();
    let Some(best) = pick_min(&root_sts) else {
        return Ok(seeds.to_vec());
    };

    enum ExtractStep {
        Visit(usize),
        Emit(usize),
    }
    let mut extract = vec![ExtractStep::Visit(best.tree_idx)];
    let mut out_seeds = Vec::with_capacity(seeds.len());
    while let Some(step) = extract.pop() {
        match step {
            ExtractStep::Visit(idx) => {
                let node = tree_pool[idx];
                if let Some(l) = node.left {
                    extract.push(ExtractStep::Visit(l));
                }
                extract.push(ExtractStep::Emit(node.cand_idx));
                if let Some(r) = node.right {
                    extract.push(ExtractStep::Visit(r));
                }
            }
            ExtractStep::Emit(cidx) => {
                out_seeds.push(cands_pool[cidx].seed.clone());
            }
        }
    }

    if out_seeds.len() == seeds.len() && hash_seeds_v1(&out_seeds, false)? == target {
        Ok(out_seeds)
    } else {
        Ok(seeds.to_vec())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn count_noun_leaves_dag_19_levels_in_under_5ms() {
        let mut arena = NounArena::new();
        let mut node = arena.atom_u64(42);
        for _ in 0..19 {
            node = arena.cell(node, node);
        }
        assert_eq!(arena.len(), 20, "19-level shared binary DAG has 20 physical nodes");

        let start = Instant::now();
        let leaves = count_noun_leaves(&arena, node).expect("count_noun_leaves on 19-level DAG");
        let elapsed = start.elapsed();

        assert_eq!(leaves, 1u64 << 19);
        assert_eq!(leaves, 524_288);
        assert!(
            elapsed < Duration::from_millis(5),
            "DAG-memoized count_noun_leaves must finish in < 5ms, took {elapsed:?}"
        );
    }

    #[test]
    fn count_noun_leaves_trees_asymmetric_dags_saturation_and_invalid_id() {
        let mut arena = NounArena::new();
        let a = arena.atom_u64(1);
        let b = arena.atom_u64(2);
        let c = arena.atom_u64(3);
        assert_eq!(count_noun_leaves(&arena, a).expect("single atom"), 1);

        // Asymmetric shared DAG: left = [a, b] (2), mid = [left, c] (3), root = [mid, left] (5).
        let left = arena.cell(a, b);
        let mid = arena.cell(left, c);
        let root = arena.cell(mid, left);
        assert_eq!(count_noun_leaves(&arena, root).expect("asymmetric DAG"), 5);

        // Deep 64-level shared binary DAG saturates cleanly to u64::MAX in O(physical nodes).
        let mut deep = arena.atom_u64(7);
        for _ in 0..64 {
            deep = arena.cell(deep, deep);
        }
        let start = Instant::now();
        assert_eq!(
            count_noun_leaves(&arena, deep).expect("64-level saturating DAG"),
            u64::MAX
        );
        assert!(start.elapsed() < Duration::from_millis(5));

        // Out-of-bounds NounId must return InvalidId error.
        let bad = NounId(u32::MAX);
        assert_eq!(count_noun_leaves(&arena, bad), Err(NounError::InvalidId(u32::MAX)));
    }

    #[test]
    fn consensus_decode_enforces_max_leaf_count_limit() {
        let sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let sc_hash = sc.hash_digest().expect("sc hash");
        let lmp = LockMerkleProof::Full {
            spend_condition: sc,
            axis: 1,
            proof: MerkleProof {
                root: sc_hash,
                path: Vec::new(),
            },
        };

        // Build a shared binary DAG with exactly `target_leaves` atom leaves in O(log N) nodes.
        let build_exact_leaves = |arena: &mut NounArena, target_leaves: usize| -> NounId {
            let mut pows = Vec::with_capacity(21);
            let mut cur = arena.atom_u64(1);
            pows.push(cur);
            for _ in 0..20 {
                cur = arena.cell(cur, cur);
                pows.push(cur);
            }
            let mut acc: Option<NounId> = None;
            for (bit, &sub) in pows.iter().enumerate() {
                if (target_leaves >> bit) & 1 == 1 {
                    acc = Some(match acc {
                        None => sub,
                        Some(prev) => arena.cell(prev, sub),
                    });
                }
            }
            acc.expect("target_leaves >= 1")
        };

        // Construct a witness with 3 hax entries (each <= 350k leaves, well within per-value
        // logical-node hashing budgets) whose combined witness leaf count hits exact
        // `MAX_LEAF_COUNT` (`1 << 20`) vs `MAX_LEAF_COUNT + 1`.
        let make_witness_with_total_leaves = |total_leaves: usize| -> (NounArena, NounId) {
            let mut arena = NounArena::new();
            let lmp_n = lmp.encode_noun(&mut arena).expect("lmp");
            let pkh_n = arena.atom_u64(0);
            let tim_n = arena.atom_u64(0);
            let k1 = Digest([Belt::from_reduced(1); 5]);
            let k2 = Digest([Belt::from_reduced(2); 5]);
            let k3 = Digest([Belt::from_reduced(3); 5]);

            // First measure exact overhead with 1-leaf placeholders for all 3 hax values.
            let mut probe_tree = ZTree::Empty;
            for k in [k1, k2, k3] {
                let kn = arena.encode_digest(&k);
                let ok = OrderedKey::from_digest(kn, &k);
                let v = arena.atom_u64(0);
                let kv = arena.cell(kn, v);
                (probe_tree, _) = probe_tree.insert(&arena, ok, kv);
            }
            let probe_hax = probe_tree.encode_noun(&mut arena, &|_, &kv| kv);
            let probe_wit = arena.tuple(&[lmp_n, pkh_n, probe_hax, tim_n]);
            let base_leaves = count_noun_leaves(&arena, probe_wit).expect("base leaves") as usize;
            // Replacing the 3 single-leaf placeholders with `(v1, v2, v3)` changes total leaves by
            // `(v1 - 1) + (v2 - 1) + (v3 - 1)`.
            let extra = total_leaves - base_leaves;
            let v1 = 1 + extra / 3;
            let v2 = 1 + extra / 3;
            let v3 = 1 + extra - (v1 - 1) - (v2 - 1);

            let mut hax_tree = ZTree::Empty;
            for (k, v_leaves) in [(k1, v1), (k2, v2), (k3, v3)] {
                let kn = arena.encode_digest(&k);
                let ok = OrderedKey::from_digest(kn, &k);
                let vn = build_exact_leaves(&mut arena, v_leaves);
                let kv = arena.cell(kn, vn);
                (hax_tree, _) = hax_tree.insert(&arena, ok, kv);
            }
            let hax_n = hax_tree.encode_noun(&mut arena, &|_, &kv| kv);
            let wit_n = arena.tuple(&[lmp_n, pkh_n, hax_n, tim_n]);
            assert_eq!(
                count_noun_leaves(&arena, wit_n).expect("exact count") as usize,
                total_leaves
            );
            (arena, wit_n)
        };

        // Exact boundary `1 << 20` MUST decode cleanly in consensus mode.
        let (ok_arena, ok_id) = make_witness_with_total_leaves(MAX_LEAF_COUNT as usize);
        let decoded = Witness::decode_noun(&ok_arena, ok_id)
            .expect("witness with exactly MAX_LEAF_COUNT leaves must decode");
        assert_eq!(decoded.leaf_count, MAX_LEAF_COUNT);

        // `1 << 20 + 1` MUST be rejected in consensus mode.
        let (bad_arena, bad_id) = make_witness_with_total_leaves((MAX_LEAF_COUNT + 1) as usize);
        assert!(
            Witness::decode_noun(&bad_arena, bad_id).is_err(),
            "witness exceeding MAX_LEAF_COUNT must be rejected in consensus decode"
        );
    }

    fn make_tim_witness(lmp: LockMerkleProof) -> Witness {
        let mut w = Witness {
            lmp,
            pkh: Vec::new(),
            hax: Vec::new(),
            tim: 0,
            leaf_count: 0,
        };
        w.leaf_count = w.compute_leaf_count().expect("leaf count");
        w
    }

    fn make_unsigned_tx(name: NoteName, lmp: LockMerkleProof, seeds: Vec<SeedV1>, fee: u64) -> RawTxV1 {
        let mut tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![(
                name,
                SpendV1::Witness {
                    witness: make_tim_witness(lmp),
                    seeds,
                    fee,
                },
            )],
        };
        tx.id = tx.compute_id().expect("compute_id");
        tx
    }

    fn seed_tip_and_double_tip(seed: &SeedV1) -> (u64, u64) {
        let mut arena = NounArena::new();
        let n = seed.encode_noun(&mut arena).expect("encode seed");
        let ok = OrderedKey::from_noun(&arena, n).expect("ordered key");
        (ok.tip.0[4].as_u64(), ok.double_tip.0[4].as_u64())
    }

    fn jam_v1_bits(tx: &RawTxV1) -> (Vec<u8>, u64) {
        let mut arena = NounArena::new();
        let root = tx.encode_noun(&mut arena).expect("encode v1");
        let j = jam(&arena, root).expect("jam v1");
        (j.bytes, j.bit_len as u64)
    }

    #[test]
    fn canonicalize_v1_confluent_3seed_gadget_and_weighted_dp() {
        let tim_sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let tim_root = tim_sc.hash_digest().expect("tim root");
        let lmp = LockMerkleProof::Full {
            spend_condition: tim_sc,
            axis: 1,
            proof: MerkleProof {
                root: tim_root,
                path: Vec::new(),
            },
        };
        let note_name = NoteName {
            first: NoteName::v1_first_from_lock_root(tim_root),
            last: Digest([Belt::from_reduced(77); 5]),
        };
        let parent_h = Digest([Belt::from_reduced(88); 5]);
        let r1 = Digest([Belt::from_reduced(101); 5]);
        let r2 = Digest([Belt::from_reduced(202); 5]);
        let r3 = Digest([Belt::from_reduced(303); 5]);

        let t_lo = 0x5555_5555_0000_0000u64;
        let t_hi = 0xaaaa_aaaa_0000_0000u64;
        let m_q1 = 0x4000_0000_0000_0000u64;
        let m_q2 = 0x8000_0000_0000_0000u64;
        let m_q3 = 0xc000_0000_0000_0000u64;

        let mk_pair = |lock_root: Digest, gift: u64, nd: NoteData| -> (SeedV1, SeedV1, Source) {
            let s0 = SeedV1 {
                output_source: None,
                lock_root,
                note_data: nd,
                gift,
                parent_hash: parent_h,
            };
            let src = Source {
                hash: hash_seeds_v1(std::slice::from_ref(&s0), false).expect("src hash"),
                is_coinbase: false,
            };
            let s1 = SeedV1 {
                output_source: Some(src),
                ..s0.clone()
            };
            (s0, s1, src)
        };

        // 1. 3-seed non-confluent greedy counterexample: V_111, V_011, and V_100 share exact
        //    treap shape & tx_id while V_000 changes topology; all three must converge to V_100.
        let (s1_0, s1_1) = (1u64..10_000)
            .find_map(|k| {
                let (a0, a1, _) = mk_pair(r1, k, NoteData::empty());
                let (ta0, ma0) = seed_tip_and_double_tip(&a0);
                let (ta1, ma1) = seed_tip_and_double_tip(&a1);
                ((t_lo..t_hi).contains(&ta0)
                    && (t_lo..t_hi).contains(&ta1)
                    && ma1 < m_q1
                    && (m_q2..m_q3).contains(&ma0))
                .then_some((a0, a1))
            })
            .expect("find s1");
        let (s2_0, s2_1, src2) = (1u64..10_000)
            .find_map(|k| {
                let (b0, b1, sr) = mk_pair(r2, k, NoteData::empty());
                let (tb0, mb0) = seed_tip_and_double_tip(&b0);
                let (tb1, mb1) = seed_tip_and_double_tip(&b1);
                (tb0 < t_lo && tb1 < t_lo && (m_q1..m_q2).contains(&mb0) && mb1 >= m_q3)
                    .then_some((b0, b1, sr))
            })
            .expect("find s2");
        let (s3_0, s3_1, src3) = (1u64..10_000)
            .find_map(|k| {
                let (c0, c1, sr) = mk_pair(r3, k, NoteData::empty());
                let (tc0, mc0) = seed_tip_and_double_tip(&c0);
                let (tc1, mc1) = seed_tip_and_double_tip(&c1);
                (tc0 >= t_hi && tc1 >= t_hi && (m_q1..m_q2).contains(&mc0) && mc1 >= m_q3)
                    .then_some((c0, c1, sr))
            })
            .expect("find s3");

        let tx_111 = make_unsigned_tx(
            note_name,
            lmp.clone(),
            vec![s1_1.clone(), s2_1.clone(), s3_1.clone()],
            256,
        );
        let tx_011 = make_unsigned_tx(
            note_name,
            lmp.clone(),
            vec![s1_0.clone(), s2_1.clone(), s3_1.clone()],
            256,
        );
        let tx_100 = make_unsigned_tx(
            note_name,
            lmp.clone(),
            vec![s1_1.clone(), s2_0.clone(), s3_0.clone()],
            256,
        );
        let tx_000 = make_unsigned_tx(
            note_name,
            lmp.clone(),
            vec![s1_0.clone(), s2_0.clone(), s3_0.clone()],
            256,
        );
        assert_eq!(tx_100.id, tx_111.id);
        assert_eq!(tx_100.id, tx_011.id);
        assert_ne!(tx_100.id, tx_000.id);

        let (j111, b111) = jam_v1_bits(&tx_111);
        let (j011, b011) = jam_v1_bits(&tx_011);
        let (j100, b100) = jam_v1_bits(&tx_100);
        assert!(b100 < b011 && b011 < b111);

        let (c111, bytes111, bits111) = tx_111.canonicalize_with_jam(j111, b111).expect("c111");
        let (c011, bytes011, bits011) = tx_011.canonicalize_with_jam(j011, b011).expect("c011");
        let (c100, bytes100, bits100) = tx_100.canonicalize_with_jam(j100.clone(), b100).expect("c100");
        assert_eq!(bytes111, j100);
        assert_eq!(bytes011, j100);
        assert_eq!(bytes100, j100);
        assert_eq!(bits111, b100);
        assert_eq!(bits011, b100);
        assert_eq!(bits100, b100);
        assert_eq!(c111.compute_id().expect("id"), tx_100.id);
        assert_eq!(c011.compute_id().expect("id"), tx_100.id);
        assert_eq!(c100.compute_id().expect("id"), tx_100.id);

        // 2. Backref-weighted 3-seed inversion: embed `src2` and `src3` inside `s1.note_data` so
        //    `V_011` (2 backref'd pins) is strictly smaller than `V_100` (1 fresh pin). All
        //    three variants (`V_111`, `V_100`, `V_011`) must converge to `V_011`!
        let make_src_nd_val = |src: Source| -> NoteDataValue {
            let mut a = NounArena::new();
            let n = src.encode_noun(&mut a);
            let j = jam(&a, n).expect("jam src").bytes;
            let lc = count_noun_leaves(&a, n).expect("lc");
            let hd = a
                .hashable_noun_digest(n, DEFAULT_MAX_LOGICAL_NODES)
                .expect("hd");
            NoteDataValue {
                jammed: SharedBytes::from(j),
                leaf_count: lc,
                hashable_digest: hd,
            }
        };
        let make_atom_nd_val = |v: u64| -> NoteDataValue {
            let mut a = NounArena::new();
            let n = a.atom_u64(v);
            let j = jam(&a, n).expect("jam atom").bytes;
            let hd = hash_leaf_belt(Belt::from_reduced(v));
            NoteDataValue {
                jammed: SharedBytes::from(j),
                leaf_count: 1,
                hashable_digest: hd,
            }
        };
        let nd_val_src2 = make_src_nd_val(src2);
        let nd_val_src3 = make_src_nd_val(src3);
        let (br_s1_0, br_s1_1) = (1u64..10_000)
            .find_map(|k| {
                let mut entries = BTreeMap::new();
                entries.insert(tas(b"a"), nd_val_src2.clone());
                entries.insert(tas(b"b"), nd_val_src3.clone());
                entries.insert(tas(b"n"), make_atom_nd_val(k));
                let (a0, a1, _) = mk_pair(r1, 500, NoteData { entries });
                let (ta0, ma0) = seed_tip_and_double_tip(&a0);
                let (ta1, ma1) = seed_tip_and_double_tip(&a1);
                ((t_lo..t_hi).contains(&ta0)
                    && (t_lo..t_hi).contains(&ta1)
                    && ma1 < m_q1
                    && (m_q2..m_q3).contains(&ma0))
                .then_some((a0, a1))
            })
            .expect("find backref s1");

        let br_111 = make_unsigned_tx(
            note_name,
            lmp.clone(),
            vec![br_s1_1.clone(), s2_1.clone(), s3_1.clone()],
            1024,
        );
        let br_100 = make_unsigned_tx(
            note_name,
            lmp.clone(),
            vec![br_s1_1.clone(), s2_0.clone(), s3_0.clone()],
            1024,
        );
        let br_011 = make_unsigned_tx(
            note_name,
            lmp,
            vec![br_s1_0, s2_1, s3_1],
            1024,
        );
        assert_eq!(br_011.id, br_111.id);
        assert_eq!(br_011.id, br_100.id);

        let (jb111, bb111) = jam_v1_bits(&br_111);
        let (jb100, bb100) = jam_v1_bits(&br_100);
        let (jb011, bb011) = jam_v1_bits(&br_011);
        assert!(bb011 < bb100 && bb100 < bb111);

        let (_, bytes_br111, bits_br111) = br_111.canonicalize_with_jam(jb111, bb111).expect("br111");
        let (_, bytes_br100, bits_br100) = br_100.canonicalize_with_jam(jb100, bb100).expect("br100");
        let (_, bytes_br011, bits_br011) = br_011.canonicalize_with_jam(jb011.clone(), bb011).expect("br011");
        assert_eq!(bytes_br111, jb011);
        assert_eq!(bytes_br100, jb011);
        assert_eq!(bytes_br011, jb011);
        assert_eq!(bits_br111, bb011);
        assert_eq!(bits_br100, bb011);
        assert_eq!(bits_br011, bb011);
    }

    #[test]
    fn canonicalize_v1_fund_stub_axis_and_cross_spend_dedup() {
        let tim_sc = SpendCondition(vec![LockPrimitive::Tim {
            rel: TimeLockRange::default(),
            abs: TimeLockRange::default(),
        }]);
        let fund_name = NoteName {
            first: *FUND_NOTE_FIRSTNAME,
            last: Digest([Belt::from_reduced(99); 5]),
        };
        let s0 = SeedV1 {
            output_source: None,
            lock_root: Digest([Belt::from_reduced(5); 5]),
            note_data: NoteData::empty(),
            gift: 1000,
            parent_hash: Digest([Belt::from_reduced(6); 5]),
        };
        let make_fund_stub = |axis: u64| {
            let lmp = LockMerkleProof::Stub {
                spend_condition: tim_sc.clone(),
                axis,
                proof: MerkleProof {
                    root: Digest::ZERO,
                    path: Vec::new(),
                },
            };
            make_unsigned_tx(fund_name, lmp, vec![s0.clone()], 256)
        };

        let raw_0 = make_fund_stub(0);
        let raw_1 = make_fund_stub(1);
        let raw_big = make_fund_stub(0xffff_ffff_0000_0000);
        assert_eq!(raw_0.id, raw_1.id);
        assert_eq!(raw_1.id, raw_big.id);
        assert!(raw_0.has_malleable_noncanonical());
        assert!(!raw_1.has_malleable_noncanonical());
        assert!(raw_big.has_malleable_noncanonical());

        // `axis > 1` shrinks to `axis = 1`; `axis = 0` is NEVER inflated.
        let (j1, b1) = jam_v1_bits(&raw_1);
        let (jbig, bbig) = jam_v1_bits(&raw_big);
        let (j0, b0) = jam_v1_bits(&raw_0);
        assert!(b0 < b1 && b1 < bbig);

        let (c_big, bytes_big, bits_big) = raw_big.canonicalize_with_jam(jbig, bbig).expect("c_big");
        assert_eq!(bytes_big, j1);
        assert_eq!(bits_big, b1);
        assert!(!c_big.has_malleable_noncanonical());

        let (c_0, bytes_0, bits_0) = raw_0.canonicalize_with_jam(j0.clone(), b0).expect("c_0");
        assert_eq!(bytes_0, j0);
        assert_eq!(bits_0, b0);
        assert_eq!(c_0, raw_0);

        // Cross-spend deduplication pair: two spends emitting identical `s0` differing ONLY in
        // `output_source` must preserve `output_source` so `build_outputs` stays valid.
        let src = Source {
            hash: hash_seeds_v1(std::slice::from_ref(&s0), false).expect("src"),
            is_coinbase: false,
        };
        let s1 = SeedV1 {
            output_source: Some(src),
            ..s0.clone()
        };
        let lmp = LockMerkleProof::Full {
            spend_condition: tim_sc,
            axis: 1,
            proof: MerkleProof {
                root: Digest([Belt::from_reduced(7); 5]),
                path: Vec::new(),
            },
        };
        let mut cross_tx = RawTxV1 {
            id: Digest::ZERO,
            spends: vec![
                (
                    NoteName {
                        first: Digest([Belt::from_reduced(11); 5]),
                        last: Digest([Belt::from_reduced(12); 5]),
                    },
                    SpendV1::Witness {
                        witness: make_tim_witness(lmp.clone()),
                        seeds: vec![s0],
                        fee: 256,
                    },
                ),
                (
                    NoteName {
                        first: Digest([Belt::from_reduced(21); 5]),
                        last: Digest([Belt::from_reduced(22); 5]),
                    },
                    SpendV1::Witness {
                        witness: make_tim_witness(lmp),
                        seeds: vec![s1],
                        fee: 256,
                    },
                ),
            ],
        };
        cross_tx.id = cross_tx.compute_id().expect("cross id");
        assert!(cross_tx.has_malleable_noncanonical());
        assert!(cross_tx.build_outputs(100_000).is_ok());
        let (canon_cross, changed) = cross_tx.canonicalize().expect("canon cross");
        assert!(!changed, "cross-spend dedup pair must remain protected");
        assert_eq!(canon_cross, cross_tx);
    }
}
