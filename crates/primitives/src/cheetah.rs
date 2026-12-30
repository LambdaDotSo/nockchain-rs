//! Cheetah elliptic curve over `F_{p^6} = F_p[x] / (x^6 - 7)` and Schnorr signatures.
//!
//! Features:
//! - Exact consensus-compatible affine arithmetic + `rap 5` `belt-schnorr` decoding.
//! - High-speed Jacobian projective scalar multiplication & Shamir's trick for
//!   on-curve points (reducing ~760 `F_{p^6}` inversions per verification to 1!),
//!   falling back to exact affine semantics for any edge/off-curve point so consensus
//!   behavior is 100% bit-for-bit identical to Hoon.
//! - Panic-free error handling (rejects non-based coordinates and singular divisions cleanly).
//! - Rayon-parallel batch verification across CPU cores.

use std::collections::HashMap;

use num_bigint::BigUint;
use num_traits::{Num, Zero};
use once_cell::sync::Lazy;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::belt::{bneg, bsub, poly_mod_inv, reduce, Belt, FieldError, PRIME};
use crate::tip5::{hash_varlen, Digest};

/// Irreducible modulus `x^6 - 7` over `F_p`.
const F6_MODULUS: [Belt; 7] = [
    Belt::from_reduced(PRIME - 7),
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ONE,
];

pub const F6_ZERO: F6lt = F6lt([Belt::ZERO; 6]);
pub const F6_ONE: F6lt = F6lt([
    Belt::ONE,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
]);

/// Prime subgroup order `g-order` (255 bits).
pub static G_ORDER: Lazy<BigUint> = Lazy::new(|| {
    BigUint::from_str_radix(
        "7af2599b3b3f22d0563fbf0f990a37b5327aa72330157722d443623eaed4accf",
        16,
    )
    .unwrap_or_else(|_| unreachable!("hardcoded G_ORDER hex is valid"))
});

/// Curve constant `b = 395 + u` (`[395, 1, 0, 0, 0, 0]`) in `y^2 = x^3 + x + b` (`three.hoon:1472`).
pub const CURVE_B: F6lt = F6lt([
    Belt::from_reduced(395),
    Belt::ONE,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
    Belt::ZERO,
]);

/// Prime subgroup order `g-order` (255 bits) in little-endian 64-bit limbs.
const G_ORDER_U256: [u64; 4] = [
    0xd443_623e_aed4_accf,
    0x327a_a723_3015_7722,
    0x563f_bf0f_990a_37b5,
    0x7af2_599b_3b3f_22d0,
];

/// Precomputed wNAF-7 odd multiples `[1*G, 3*G, 5*G, ..., 63*G]` in affine form for fast verification.
static GEN_WNAF7_TABLE: Lazy<[CheetahPoint; 32]> = Lazy::new(|| {
    let mut table = [A_ID; 32];
    table[0] = A_GEN;
    let g2 = ch_double_affine(&A_GEN).unwrap_or(A_ID);
    for i in 1..32 {
        table[i] = ch_add_affine(&table[i - 1], &g2).unwrap_or(A_ID);
    }
    table
});

/// Precomputed 4-bit windowed multiples `[0*G, 1*G, ..., 15*G]` in affine form for fast `ch_scal_big`.
static GEN_WINDOW_TABLE: Lazy<[CheetahPoint; 16]> = Lazy::new(|| {
    let mut table = [A_ID; 16];
    table[1] = A_GEN;
    for i in 2..16 {
        table[i] = ch_add_affine(&table[i - 1], &A_GEN).unwrap_or(A_ID);
    }
    table
});

pub const A_ID: CheetahPoint = CheetahPoint {
    x: F6_ZERO,
    y: F6_ONE,
    inf: true,
};

pub const A_GEN: CheetahPoint = CheetahPoint {
    x: F6lt([
        Belt::from_reduced(2_754_611_494_552_410_273),
        Belt::from_reduced(8_599_518_745_794_843_693),
        Belt::from_reduced(10_526_511_002_404_673_680),
        Belt::from_reduced(4_830_863_958_577_994_148),
        Belt::from_reduced(375_185_138_577_093_320),
        Belt::from_reduced(12_938_930_721_685_970_739),
    ]),
    y: F6lt([
        Belt::from_reduced(15_384_029_202_802_550_068),
        Belt::from_reduced(2_774_812_795_997_841_935),
        Belt::from_reduced(14_375_303_400_746_062_753),
        Belt::from_reduced(10_708_493_419_890_101_954),
        Belt::from_reduced(13_187_678_623_570_541_764),
        Belt::from_reduced(9_990_732_138_772_505_951),
    ]),
    inf: false,
};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CheetahError {
    #[error("field arithmetic error: {0}")]
    Field(#[from] FieldError),
    #[error("base58 decode error: {0}")]
    Base58(#[from] bs58::decode::Error),
    #[error("invalid base58 pubkey length: expected 97, got {0}")]
    InvalidLength(usize),
    #[error("invalid base58 pubkey prefix byte: {0:#x}")]
    BadPrefix(u8),
    #[error("point is not in the Cheetah prime-order subgroup")]
    NotOnCurve,
    #[error("belt-schnorr t8 limb {0} is not a canonical 32-bit digit (< 2^32)")]
    NonCanonicalLimb(u64),
}

/// Sextic extension field element in `F_{p^6}`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct F6lt(pub [Belt; 6]);

impl F6lt {
    pub fn from_u64s(raw: [u64; 6]) -> Result<Self, FieldError> {
        Ok(Self([
            Belt::new(raw[0])?,
            Belt::new(raw[1])?,
            Belt::new(raw[2])?,
            Belt::new(raw[3])?,
            Belt::new(raw[4])?,
            Belt::new(raw[5])?,
        ]))
    }

    #[inline(always)]
    pub const fn is_zero(&self) -> bool {
        self.0[0].is_zero()
            && self.0[1].is_zero()
            && self.0[2].is_zero()
            && self.0[3].is_zero()
            && self.0[4].is_zero()
            && self.0[5].is_zero()
    }
}

#[inline(always)]
fn belt_mul2(a: Belt) -> Belt {
    a + a
}

#[inline(always)]
fn belt_mul3(a: Belt) -> Belt {
    let t2 = a + a;
    t2 + a
}

#[inline(always)]
fn belt_mul4(a: Belt) -> Belt {
    let t2 = a + a;
    t2 + t2
}

#[inline(always)]
fn belt_mul8(a: Belt) -> Belt {
    let t2 = a + a;
    let t4 = t2 + t2;
    t4 + t4
}

#[inline(always)]
fn acc_u128(lo: &mut u128, hi: &mut u64, v: u128) {
    let (s, c) = lo.overflowing_add(v);
    *lo = s;
    *hi += u64::from(c);
}

#[inline(always)]
fn mul_small_u192(lo: u128, hi: u64, k: u64) -> (u128, u64) {
    let p0 = ((lo as u64) as u128) * (k as u128);
    let p1 = (lo >> 64) * (k as u128) + (p0 >> 64);
    let out_lo = ((p0 as u64) as u128) | (((p1 as u64) as u128) << 64);
    let out_hi = hi * k + (p1 >> 64) as u64;
    (out_lo, out_hi)
}

/// Exact reduction of `lo + hi * 2^128` modulo `P = 2^64 - 2^32 + 1` for `hi < 2^32 - 1`.
/// Uses `2^128 = 2^96 * 2^32 == -2^32 (mod P)`.
#[inline(always)]
fn reduce_u192(lo: u128, hi: u64) -> Belt {
    debug_assert!(hi < (u32::MAX - 1) as u64);
    Belt::from_reduced(bsub(reduce(lo), hi << 32))
}

/// Lazy-reduced multiplication in `F_{p^6} = F_p[x] / (x^6 - 7)`: only 6 Goldilocks reductions
/// total (zero intermediate `badd`/`bsub`).
#[inline]
pub fn f6_mul(f: &F6lt, g: &F6lt) -> F6lt {
    let a = [
        f.0[0].as_u64() as u128,
        f.0[1].as_u64() as u128,
        f.0[2].as_u64() as u128,
        f.0[3].as_u64() as u128,
        f.0[4].as_u64() as u128,
        f.0[5].as_u64() as u128,
    ];
    let b = [
        g.0[0].as_u64() as u128,
        g.0[1].as_u64() as u128,
        g.0[2].as_u64() as u128,
        g.0[3].as_u64() as u128,
        g.0[4].as_u64() as u128,
        g.0[5].as_u64() as u128,
    ];

    // c0 = a0*b0 + 7*(a1*b5 + a2*b4 + a3*b3 + a4*b2 + a5*b1)
    let (mut s_lo, mut s_hi) = (a[1] * b[5], 0u64);
    acc_u128(&mut s_lo, &mut s_hi, a[2] * b[4]);
    acc_u128(&mut s_lo, &mut s_hi, a[3] * b[3]);
    acc_u128(&mut s_lo, &mut s_hi, a[4] * b[2]);
    acc_u128(&mut s_lo, &mut s_hi, a[5] * b[1]);
    let (mut c0_lo, mut c0_hi) = mul_small_u192(s_lo, s_hi, 7);
    acc_u128(&mut c0_lo, &mut c0_hi, a[0] * b[0]);

    // c1 = a0*b1 + a1*b0 + 7*(a2*b5 + a3*b4 + a4*b3 + a5*b2)
    let (mut s_lo, mut s_hi) = (a[2] * b[5], 0u64);
    acc_u128(&mut s_lo, &mut s_hi, a[3] * b[4]);
    acc_u128(&mut s_lo, &mut s_hi, a[4] * b[3]);
    acc_u128(&mut s_lo, &mut s_hi, a[5] * b[2]);
    let (mut c1_lo, mut c1_hi) = mul_small_u192(s_lo, s_hi, 7);
    acc_u128(&mut c1_lo, &mut c1_hi, a[0] * b[1]);
    acc_u128(&mut c1_lo, &mut c1_hi, a[1] * b[0]);

    // c2 = a0*b2 + a1*b1 + a2*b0 + 7*(a3*b5 + a4*b4 + a5*b3)
    let (mut s_lo, mut s_hi) = (a[3] * b[5], 0u64);
    acc_u128(&mut s_lo, &mut s_hi, a[4] * b[4]);
    acc_u128(&mut s_lo, &mut s_hi, a[5] * b[3]);
    let (mut c2_lo, mut c2_hi) = mul_small_u192(s_lo, s_hi, 7);
    acc_u128(&mut c2_lo, &mut c2_hi, a[0] * b[2]);
    acc_u128(&mut c2_lo, &mut c2_hi, a[1] * b[1]);
    acc_u128(&mut c2_lo, &mut c2_hi, a[2] * b[0]);

    // c3 = a0*b3 + a1*b2 + a2*b1 + a3*b0 + 7*(a4*b5 + a5*b4)
    let (mut s_lo, mut s_hi) = (a[4] * b[5], 0u64);
    acc_u128(&mut s_lo, &mut s_hi, a[5] * b[4]);
    let (mut c3_lo, mut c3_hi) = mul_small_u192(s_lo, s_hi, 7);
    acc_u128(&mut c3_lo, &mut c3_hi, a[0] * b[3]);
    acc_u128(&mut c3_lo, &mut c3_hi, a[1] * b[2]);
    acc_u128(&mut c3_lo, &mut c3_hi, a[2] * b[1]);
    acc_u128(&mut c3_lo, &mut c3_hi, a[3] * b[0]);

    // c4 = a0*b4 + a1*b3 + a2*b2 + a3*b1 + a4*b0 + 7*(a5*b5)
    let (mut c4_lo, mut c4_hi) = mul_small_u192(a[5] * b[5], 0, 7);
    acc_u128(&mut c4_lo, &mut c4_hi, a[0] * b[4]);
    acc_u128(&mut c4_lo, &mut c4_hi, a[1] * b[3]);
    acc_u128(&mut c4_lo, &mut c4_hi, a[2] * b[2]);
    acc_u128(&mut c4_lo, &mut c4_hi, a[3] * b[1]);
    acc_u128(&mut c4_lo, &mut c4_hi, a[4] * b[0]);

    // c5 = a0*b5 + a1*b4 + a2*b3 + a3*b2 + a4*b1 + a5*b0
    let (mut c5_lo, mut c5_hi) = (a[0] * b[5], 0u64);
    acc_u128(&mut c5_lo, &mut c5_hi, a[1] * b[4]);
    acc_u128(&mut c5_lo, &mut c5_hi, a[2] * b[3]);
    acc_u128(&mut c5_lo, &mut c5_hi, a[3] * b[2]);
    acc_u128(&mut c5_lo, &mut c5_hi, a[4] * b[1]);
    acc_u128(&mut c5_lo, &mut c5_hi, a[5] * b[0]);

    F6lt([
        reduce_u192(c0_lo, c0_hi),
        reduce_u192(c1_lo, c1_hi),
        reduce_u192(c2_lo, c2_hi),
        reduce_u192(c3_lo, c3_hi),
        reduce_u192(c4_lo, c4_hi),
        reduce_u192(c5_lo, c5_hi),
    ])
}

/// Lazy-reduced dedicated squaring in `F_{p^6} = F_p[x] / (x^6 - 7)`: only 21 `u64 x u64` muls
/// and 6 Goldilocks reductions total.
#[inline]
pub fn f6_square(f: &F6lt) -> F6lt {
    let a = [
        f.0[0].as_u64() as u128,
        f.0[1].as_u64() as u128,
        f.0[2].as_u64() as u128,
        f.0[3].as_u64() as u128,
        f.0[4].as_u64() as u128,
        f.0[5].as_u64() as u128,
    ];

    // c0 = a0^2 + 14*(a1*a5 + a2*a4) + 7*a3^2
    let (mut s_lo, mut s_hi) = (a[1] * a[5], 0u64);
    acc_u128(&mut s_lo, &mut s_hi, a[2] * a[4]);
    let (mut c0_lo, mut c0_hi) = mul_small_u192(s_lo, s_hi, 14);
    let (t_lo, t_hi) = mul_small_u192(a[3] * a[3], 0, 7);
    acc_u128(&mut c0_lo, &mut c0_hi, t_lo);
    c0_hi += t_hi;
    acc_u128(&mut c0_lo, &mut c0_hi, a[0] * a[0]);

    // c1 = 2*a0*a1 + 14*(a2*a5 + a3*a4)
    let (mut s_lo, mut s_hi) = (a[2] * a[5], 0u64);
    acc_u128(&mut s_lo, &mut s_hi, a[3] * a[4]);
    let (mut c1_lo, mut c1_hi) = mul_small_u192(s_lo, s_hi, 14);
    let p01 = a[0] * a[1];
    acc_u128(&mut c1_lo, &mut c1_hi, p01);
    acc_u128(&mut c1_lo, &mut c1_hi, p01);

    // c2 = 2*a0*a2 + a1^2 + 14*a3*a5 + 7*a4^2
    let (mut c2_lo, mut c2_hi) = mul_small_u192(a[3] * a[5], 0, 14);
    let (t_lo, t_hi) = mul_small_u192(a[4] * a[4], 0, 7);
    acc_u128(&mut c2_lo, &mut c2_hi, t_lo);
    c2_hi += t_hi;
    let p02 = a[0] * a[2];
    acc_u128(&mut c2_lo, &mut c2_hi, p02);
    acc_u128(&mut c2_lo, &mut c2_hi, p02);
    acc_u128(&mut c2_lo, &mut c2_hi, a[1] * a[1]);

    // c3 = 2*(a0*a3 + a1*a2) + 14*a4*a5
    let (mut c3_lo, mut c3_hi) = mul_small_u192(a[4] * a[5], 0, 14);
    let (mut d_lo, mut d_hi) = (a[0] * a[3], 0u64);
    acc_u128(&mut d_lo, &mut d_hi, a[1] * a[2]);
    let (d2_lo, d2_hi) = mul_small_u192(d_lo, d_hi, 2);
    acc_u128(&mut c3_lo, &mut c3_hi, d2_lo);
    c3_hi += d2_hi;

    // c4 = 2*(a0*a4 + a1*a3) + a2^2 + 7*a5^2
    let (mut c4_lo, mut c4_hi) = mul_small_u192(a[5] * a[5], 0, 7);
    let (mut d_lo, mut d_hi) = (a[0] * a[4], 0u64);
    acc_u128(&mut d_lo, &mut d_hi, a[1] * a[3]);
    let (d2_lo, d2_hi) = mul_small_u192(d_lo, d_hi, 2);
    acc_u128(&mut c4_lo, &mut c4_hi, d2_lo);
    c4_hi += d2_hi;
    acc_u128(&mut c4_lo, &mut c4_hi, a[2] * a[2]);

    // c5 = 2*(a0*a5 + a1*a4 + a2*a3)
    let (mut d_lo, mut d_hi) = (a[0] * a[5], 0u64);
    acc_u128(&mut d_lo, &mut d_hi, a[1] * a[4]);
    acc_u128(&mut d_lo, &mut d_hi, a[2] * a[3]);
    let (c5_lo, c5_hi) = mul_small_u192(d_lo, d_hi, 2);

    F6lt([
        reduce_u192(c0_lo, c0_hi),
        reduce_u192(c1_lo, c1_hi),
        reduce_u192(c2_lo, c2_hi),
        reduce_u192(c3_lo, c3_hi),
        reduce_u192(c4_lo, c4_hi),
        reduce_u192(c5_lo, c5_hi),
    ])
}

#[inline(always)]
fn f6_mul2(a: &F6lt) -> F6lt {
    F6lt([
        belt_mul2(a.0[0]),
        belt_mul2(a.0[1]),
        belt_mul2(a.0[2]),
        belt_mul2(a.0[3]),
        belt_mul2(a.0[4]),
        belt_mul2(a.0[5]),
    ])
}

#[inline(always)]
fn f6_mul3(a: &F6lt) -> F6lt {
    F6lt([
        belt_mul3(a.0[0]),
        belt_mul3(a.0[1]),
        belt_mul3(a.0[2]),
        belt_mul3(a.0[3]),
        belt_mul3(a.0[4]),
        belt_mul3(a.0[5]),
    ])
}

#[inline(always)]
fn f6_mul4(a: &F6lt) -> F6lt {
    F6lt([
        belt_mul4(a.0[0]),
        belt_mul4(a.0[1]),
        belt_mul4(a.0[2]),
        belt_mul4(a.0[3]),
        belt_mul4(a.0[4]),
        belt_mul4(a.0[5]),
    ])
}

#[inline(always)]
fn f6_mul8(a: &F6lt) -> F6lt {
    F6lt([
        belt_mul8(a.0[0]),
        belt_mul8(a.0[1]),
        belt_mul8(a.0[2]),
        belt_mul8(a.0[3]),
        belt_mul8(a.0[4]),
        belt_mul8(a.0[5]),
    ])
}

#[inline(always)]
pub fn f6_add(a: &F6lt, b: &F6lt) -> F6lt {
    F6lt([
        a.0[0] + b.0[0],
        a.0[1] + b.0[1],
        a.0[2] + b.0[2],
        a.0[3] + b.0[3],
        a.0[4] + b.0[4],
        a.0[5] + b.0[5],
    ])
}

#[inline(always)]
pub fn f6_sub(a: &F6lt, b: &F6lt) -> F6lt {
    F6lt([
        a.0[0] - b.0[0],
        a.0[1] - b.0[1],
        a.0[2] - b.0[2],
        a.0[3] - b.0[3],
        a.0[4] - b.0[4],
        a.0[5] - b.0[5],
    ])
}

#[inline(always)]
pub fn f6_neg(a: &F6lt) -> F6lt {
    F6lt([
        Belt::from_reduced(bneg(a.0[0].as_u64())),
        Belt::from_reduced(bneg(a.0[1].as_u64())),
        Belt::from_reduced(bneg(a.0[2].as_u64())),
        Belt::from_reduced(bneg(a.0[3].as_u64())),
        Belt::from_reduced(bneg(a.0[4].as_u64())),
        Belt::from_reduced(bneg(a.0[5].as_u64())),
    ])
}

#[inline(always)]
pub fn f6_scal(s: Belt, a: &F6lt) -> F6lt {
    F6lt([
        a.0[0] * s,
        a.0[1] * s,
        a.0[2] * s,
        a.0[3] * s,
        a.0[4] * s,
        a.0[5] * s,
    ])
}

#[inline]
pub fn f6_inv(f: &F6lt) -> Result<F6lt, FieldError> {
    if f.is_zero() {
        return Err(FieldError::DivisionByZero);
    }
    Ok(F6lt(poly_mod_inv(&f.0, &F6_MODULUS)?))
}

#[inline]
pub fn f6_div(a: &F6lt, b: &F6lt) -> Result<F6lt, FieldError> {
    Ok(f6_mul(a, &f6_inv(b)?))
}

/// Affine point on the Cheetah curve.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct CheetahPoint {
    pub x: F6lt,
    pub y: F6lt,
    pub inf: bool,
}

impl CheetahPoint {
    const BYTES: usize = 97;
    const FORMAT_PREFIX: u8 = 0x01;

    /// Check whether `(x, y)` satisfies `y^2 = x^3 + x + b` (or is canonical identity).
    #[inline]
    pub fn satisfies_curve_equation(&self) -> bool {
        if self.inf {
            return *self == A_ID;
        }
        let lhs = f6_square(&self.y);
        let x2 = f6_square(&self.x);
        let rhs = f6_add(&f6_add(&f6_mul(&x2, &self.x), &self.x), &CURVE_B);
        lhs == rhs
    }

    /// Check prime-order subgroup membership (`G_ORDER * P == A_ID`).
    pub fn in_curve(&self) -> bool {
        if *self == A_ID {
            return true;
        }
        if !self.satisfies_curve_equation() {
            return false;
        }
        ch_scal_big(&G_ORDER, self)
            .map(|p| p == A_ID)
            .unwrap_or(false)
    }

    /// Hash pubkey to its v1 PKH (`hash-noun-varlen` of `[x y inf]` = `[x[0..6] y[0..6] inf]`):
    /// Wait: exact PKH hash is Tip5 `hash-pubkey` (defined in `tx.rs` via `hash_noun_varlen` of pubkey noun).
    pub fn into_base58(&self) -> Result<String, CheetahError> {
        if self.inf {
            return Err(CheetahError::NotOnCurve);
        }
        let mut bytes = Vec::with_capacity(Self::BYTES);
        bytes.push(Self::FORMAT_PREFIX);
        for belt in self.y.0.iter().rev().chain(self.x.0.iter().rev()) {
            bytes.extend_from_slice(&belt.as_u64().to_be_bytes());
        }
        Ok(bs58::encode(bytes).into_string())
    }

    pub fn from_base58(b58: &str) -> Result<Self, CheetahError> {
        // Bound input length before `bs58::decode` (O(N^2) in input length):
        // max canonical 97-byte CheetahPoint is ceil(776 / log2(58)) = 133 Base58 chars.
        const MAX_CHEETAH_BASE58_LEN: usize = 133;
        if b58.is_empty() || b58.len() > MAX_CHEETAH_BASE58_LEN {
            return Err(CheetahError::InvalidLength(b58.len()));
        }
        let v = bs58::decode(b58).into_vec()?;
        if v.len() != Self::BYTES {
            return Err(CheetahError::InvalidLength(v.len()));
        }
        if v[0] != Self::FORMAT_PREFIX {
            return Err(CheetahError::BadPrefix(v[0]));
        }
        let mut belts = [Belt::ZERO; 12];
        for (i, chunk) in v[1..].chunks_exact(8).enumerate() {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(chunk);
            belts[11 - i] = Belt::new(u64::from_be_bytes(arr))?;
        }
        let pt = Self {
            x: F6lt([belts[0], belts[1], belts[2], belts[3], belts[4], belts[5]]),
            y: F6lt([
                belts[6], belts[7], belts[8], belts[9], belts[10], belts[11],
            ]),
            inf: false,
        };
        if pt.in_curve() {
            Ok(pt)
        } else {
            Err(CheetahError::NotOnCurve)
        }
    }
}

#[inline(always)]
pub fn ch_neg(p: &CheetahPoint) -> CheetahPoint {
    CheetahPoint {
        x: p.x,
        y: f6_neg(&p.y),
        inf: p.inf,
    }
}

/// Reference affine doubling matching Hoon `ch-double:affine:curve`.
#[inline]
pub fn ch_double_affine(p: &CheetahPoint) -> Result<CheetahPoint, CheetahError> {
    if p.inf || p.y.is_zero() {
        return Ok(A_ID);
    }
    let num = f6_add(&f6_scal(Belt::from_reduced(3), &f6_square(&p.x)), &F6_ONE);
    let den = f6_scal(Belt::from_reduced(2), &p.y);
    let slope = f6_div(&num, &den)?;
    let x_out = f6_sub(&f6_square(&slope), &f6_scal(Belt::from_reduced(2), &p.x));
    let y_out = f6_sub(&f6_mul(&slope, &f6_sub(&p.x, &x_out)), &p.y);
    Ok(CheetahPoint {
        x: x_out,
        y: y_out,
        inf: false,
    })
}

/// Reference affine addition matching Hoon `ch-add:affine:curve`.
#[inline]
pub fn ch_add_affine(p: &CheetahPoint, q: &CheetahPoint) -> Result<CheetahPoint, CheetahError> {
    if p.inf {
        return Ok(*q);
    }
    if q.inf {
        return Ok(*p);
    }
    if *p == ch_neg(q) {
        return Ok(A_ID);
    }
    if p == q {
        return ch_double_affine(p);
    }
    let slope = f6_div(&f6_sub(&p.y, &q.y), &f6_sub(&p.x, &q.x))?;
    let x_out = f6_sub(&f6_square(&slope), &f6_add(&p.x, &q.x));
    let y_out = f6_sub(&f6_mul(&slope, &f6_sub(&p.x, &x_out)), &p.y);
    Ok(CheetahPoint {
        x: x_out,
        y: y_out,
        inf: false,
    })
}

/// Jacobian projective point `(X, Y, Z)` representing `(X / Z^2, Y / Z^3)` on `y^2 = x^3 + x + b`.
#[derive(Copy, Clone, Debug)]
struct JacobianPoint {
    x: F6lt,
    y: F6lt,
    z: F6lt,
}

impl JacobianPoint {
    const IDENTITY: Self = Self {
        x: F6_ONE,
        y: F6_ONE,
        z: F6_ZERO,
    };

    #[inline(always)]
    fn from_affine(p: &CheetahPoint) -> Self {
        if p.inf {
            Self::IDENTITY
        } else {
            Self {
                x: p.x,
                y: p.y,
                z: F6_ONE,
            }
        }
    }

    #[inline(always)]
    fn is_identity(&self) -> bool {
        self.z.is_zero()
    }

    /// EFD `dbl-2007-bl` Jacobian doubling for `a = 1`: `1M + 8S` (replacing `3M + 6S`).
    #[inline]
    fn double(&self) -> Self {
        if self.is_identity() || self.y.is_zero() {
            return Self::IDENTITY;
        }
        let xx = f6_square(&self.x);
        let yy = f6_square(&self.y);
        let yyyy = f6_square(&yy);
        let zz = f6_square(&self.z);
        let s = f6_mul2(&f6_sub(
            &f6_sub(&f6_square(&f6_add(&self.x, &yy)), &xx),
            &yyyy,
        ));
        let m = f6_add(&f6_mul3(&xx), &f6_square(&zz));
        let x3 = f6_sub(&f6_square(&m), &f6_mul2(&s));
        let y3 = f6_sub(&f6_mul(&m, &f6_sub(&s, &x3)), &f6_mul8(&yyyy));
        let z3 = f6_sub(&f6_sub(&f6_square(&f6_add(&self.y, &self.z)), &yy), &zz);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// General Jacobian + Jacobian addition (`add_jacobian`), used to build small odd
    /// verification tables with only 1 batched `f6_inv`.
    #[inline]
    fn add_jacobian(&self, other: &Self, z2z2: &F6lt, z2z2z2: &F6lt) -> Self {
        if other.is_identity() {
            return *self;
        }
        if self.is_identity() {
            return *other;
        }
        let z1z1 = f6_square(&self.z);
        let u1 = f6_mul(&self.x, z2z2);
        let u2 = f6_mul(&other.x, &z1z1);
        let s1 = f6_mul(&self.y, z2z2z2);
        let s2 = f6_mul(&other.y, &f6_mul(&self.z, &z1z1));
        let h = f6_sub(&u2, &u1);
        let r = f6_sub(&s2, &s1);
        if h.is_zero() {
            if r.is_zero() {
                return self.double();
            } else {
                return Self::IDENTITY;
            }
        }
        let hh = f6_square(&h);
        let hhh = f6_mul(&h, &hh);
        let v = f6_mul(&u1, &hh);
        let x3 = f6_sub(&f6_sub(&f6_square(&r), &hhh), &f6_mul2(&v));
        let y3 = f6_sub(&f6_mul(&r, &f6_sub(&v, &x3)), &f6_mul(&s1, &hhh));
        let z3 = f6_mul(&f6_mul(&self.z, &other.z), &h);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// EFD `madd-2007-bl` mixed Jacobian + Affine addition (`q.inf == false`): `7M + 4S`.
    #[inline]
    fn add_affine(&self, q: &CheetahPoint) -> Self {
        if q.inf {
            return *self;
        }
        if self.is_identity() {
            return Self::from_affine(q);
        }
        let z1z1 = f6_square(&self.z);
        let u2 = f6_mul(&q.x, &z1z1);
        let s2 = f6_mul(&q.y, &f6_mul(&self.z, &z1z1));
        let h = f6_sub(&u2, &self.x);
        let r = f6_mul2(&f6_sub(&s2, &self.y));
        if h.is_zero() {
            if r.is_zero() {
                return self.double();
            } else {
                return Self::IDENTITY;
            }
        }
        let hh = f6_square(&h);
        let i = f6_mul4(&hh);
        let j = f6_mul(&h, &i);
        let v = f6_mul(&self.x, &i);
        let x3 = f6_sub(&f6_sub(&f6_square(&r), &j), &f6_mul2(&v));
        let y3 = f6_sub(
            &f6_mul(&r, &f6_sub(&v, &x3)),
            &f6_mul(&f6_mul2(&self.y), &j),
        );
        let z3 = f6_sub(&f6_sub(&f6_square(&f6_add(&self.z, &h)), &z1z1), &hh);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    fn to_affine(self) -> Result<CheetahPoint, CheetahError> {
        if self.is_identity() {
            return Ok(A_ID);
        }
        let z_inv = f6_inv(&self.z)?;
        let z_inv2 = f6_square(&z_inv);
        let z_inv3 = f6_mul(&z_inv2, &z_inv);
        Ok(CheetahPoint {
            x: f6_mul(&self.x, &z_inv2),
            y: f6_mul(&self.y, &z_inv3),
            inf: false,
        })
    }
}

/// Fast scalar multiplication `n * p`: uses Jacobian 4-bit windowed multiplication for
/// on-curve points, and exact affine fallback for off-curve points to preserve
/// 100% consensus equivalence with Hoon.
pub fn ch_scal_big(n: &BigUint, p: &CheetahPoint) -> Result<CheetahPoint, CheetahError> {
    if n.is_zero() || p.inf {
        return Ok(A_ID);
    }
    if !p.satisfies_curve_equation() {
        return ch_scal_big_affine(n, p);
    }
    let bytes = n.to_bytes_be();
    if *p == A_GEN {
        let table = &*GEN_WINDOW_TABLE;
        let mut acc = JacobianPoint::IDENTITY;
        for &byte in &bytes {
            let hi = (byte >> 4) as usize;
            let lo = (byte & 0x0f) as usize;
            acc = acc.double().double().double().double();
            if hi != 0 {
                acc = acc.add_affine(&table[hi]);
            }
            acc = acc.double().double().double().double();
            if lo != 0 {
                acc = acc.add_affine(&table[lo]);
            }
        }
        return acc.to_affine();
    }

    // Build small 4-bit window table for arbitrary on-curve point `p`.
    let mut table = [A_ID; 16];
    table[1] = *p;
    // Build via single-inversion batch or cheap affine adds (only 14 adds total).
    for i in 2..16 {
        table[i] = ch_add_affine(&table[i - 1], p)?;
    }
    let mut acc = JacobianPoint::IDENTITY;
    for &byte in &bytes {
        let hi = (byte >> 4) as usize;
        let lo = (byte & 0x0f) as usize;
        acc = acc.double().double().double().double();
        if hi != 0 {
            acc = acc.add_affine(&table[hi]);
        }
        acc = acc.double().double().double().double();
        if lo != 0 {
            acc = acc.add_affine(&table[lo]);
        }
    }
    acc.to_affine()
}

fn ch_scal_big_affine(n: &BigUint, p: &CheetahPoint) -> Result<CheetahPoint, CheetahError> {
    let mut acc = A_ID;
    let mut cur = *p;
    let bits = n.bits();
    for i in 0..bits {
        if n.bit(i) {
            acc = ch_add_affine(&acc, &cur)?;
        }
        cur = ch_double_affine(&cur)?;
    }
    Ok(acc)
}

#[inline]
fn u256_is_zero(a: &[u64; 4]) -> bool {
    (a[0] | a[1] | a[2] | a[3]) == 0
}

#[inline]
fn u256_ge(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[inline]
fn u256_sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1 || b2);
    }
    out
}

#[inline]
fn u256_sub_u64(a: &mut [u64; 4], rhs: u64) {
    let (d, mut borrow) = a[0].overflowing_sub(rhs);
    a[0] = d;
    for limb in &mut a[1..] {
        if !borrow {
            break;
        }
        let (dn, bn) = limb.overflowing_sub(1);
        *limb = dn;
        borrow = bn;
    }
}

#[inline]
fn u256_add_u64(a: &mut [u64; 4], rhs: u64) {
    let (s, mut carry) = a[0].overflowing_add(rhs);
    a[0] = s;
    for limb in &mut a[1..] {
        if !carry {
            break;
        }
        let (sn, cn) = limb.overflowing_add(1);
        *limb = sn;
        carry = cn;
    }
}

#[inline]
fn u256_shr1(a: &mut [u64; 4]) {
    a[0] = (a[0] >> 1) | (a[1] << 63);
    a[1] = (a[1] >> 1) | (a[2] << 63);
    a[2] = (a[2] >> 1) | (a[3] << 63);
    a[3] >>= 1;
}

#[inline]
fn u256_shl32_add_u32(a: &mut [u64; 4], low: u64) {
    a[3] = (a[3] << 32) | (a[2] >> 32);
    a[2] = (a[2] << 32) | (a[1] >> 32);
    a[1] = (a[1] << 32) | (a[0] >> 32);
    a[0] = (a[0] << 32) | low;
}

#[inline]
fn biguint_to_u256(n: &BigUint) -> Option<[u64; 4]> {
    let digits = n.to_u64_digits();
    if digits.len() > 4 {
        return None;
    }
    let mut out = [0u64; 4];
    for (dst, &src) in out.iter_mut().zip(digits.iter()) {
        *dst = src;
    }
    Some(out)
}

#[inline]
fn u256_to_biguint(a: &[u64; 4]) -> BigUint {
    let mut bytes = [0u8; 32];
    for (chunk, &limb) in bytes.chunks_exact_mut(8).zip(a.iter()) {
        chunk.copy_from_slice(&limb.to_le_bytes());
    }
    BigUint::from_bytes_le(&bytes)
}

/// Compute width-`w` signed non-adjacent form (`wNAF`, `w` in `2..=7`) of a `< 2^255` scalar.
#[inline]
fn wnaf_u256(mut k: [u64; 4], w: u32) -> ([i8; 257], usize) {
    let mut out = [0i8; 257];
    let mut len = 0usize;
    let half = 1i32 << (w - 1);
    let mod_w = 1i32 << w;
    let mask = (mod_w - 1) as u64;
    while !u256_is_zero(&k) {
        if (k[0] & 1) == 1 {
            let rem = (k[0] & mask) as i32;
            let digit = if rem >= half { rem - mod_w } else { rem };
            out[len] = digit as i8;
            if digit > 0 {
                u256_sub_u64(&mut k, digit as u64);
            } else {
                u256_add_u64(&mut k, (-digit) as u64);
            }
        }
        u256_shr1(&mut k);
        len += 1;
    }
    (out, len)
}

/// Build affine odd-multiple table `[1*P, 3*P, ..., (2*N - 1)*P]` using ONE batched `f6_inv`
/// (Montgomery's trick) for `N >= 1`.
fn build_wnaf_odd_table_batched<const N: usize>(
    p: &CheetahPoint,
) -> Result<[CheetahPoint; N], CheetahError> {
    let mut out = [A_ID; N];
    if N == 0 || p.inf {
        return Ok(out);
    }
    out[0] = *p;
    if N == 1 {
        return Ok(out);
    }
    let j1 = JacobianPoint::from_affine(p);
    let j2 = j1.double();
    if j2.is_identity() {
        let p2 = ch_double_affine(p)?;
        for i in 1..N {
            out[i] = ch_add_affine(&out[i - 1], &p2)?;
        }
        return Ok(out);
    }
    let mut jac = [JacobianPoint::IDENTITY; N];
    jac[0] = j1;
    jac[1] = j2.add_affine(p);
    if N > 2 {
        let z2z2 = f6_square(&j2.z);
        let z2z2z2 = f6_mul(&j2.z, &z2z2);
        for i in 2..N {
            jac[i] = jac[i - 1].add_jacobian(&j2, &z2z2, &z2z2z2);
        }
    }
    // If any odd multiple hit identity (only possible for tiny-order non-subgroup points),
    // convert each independently.
    if jac[1..N].iter().any(|j| j.is_identity()) {
        for i in 1..N {
            out[i] = jac[i].to_affine()?;
        }
        return Ok(out);
    }

    // Montgomery batch inversion across `jac[1..N]` (1 `f6_inv` total).
    let mut prefix = [F6_ONE; N];
    prefix[1] = jac[1].z;
    for i in 2..N {
        prefix[i] = f6_mul(&prefix[i - 1], &jac[i].z);
    }
    let mut inv_acc = f6_inv(&prefix[N - 1])?;
    for i in (1..N).rev() {
        let z_inv = if i == 1 {
            inv_acc
        } else {
            let zi = f6_mul(&inv_acc, &prefix[i - 1]);
            inv_acc = f6_mul(&inv_acc, &jac[i].z);
            zi
        };
        let z_inv2 = f6_square(&z_inv);
        let z_inv3 = f6_mul(&z_inv2, &z_inv);
        out[i] = CheetahPoint {
            x: f6_mul(&jac[i].x, &z_inv2),
            y: f6_mul(&jac[i].y, &z_inv3),
            inf: false,
        };
    }
    Ok(out)
}

#[inline]
fn ch_lincomb_with_neg_pk_table(
    sig: [u64; 4],
    chal: [u64; 4],
    p_table: &[CheetahPoint],
    p_w: u32,
) -> Result<CheetahPoint, CheetahError> {
    let gen_table = &*GEN_WNAF7_TABLE;
    let (wnaf_s, len_s) = wnaf_u256(sig, 7);
    let (wnaf_c, len_c) = wnaf_u256(chal, p_w);
    let max_len = len_s.max(len_c);

    let mut acc = JacobianPoint::IDENTITY;
    for i in (0..max_len).rev() {
        acc = acc.double();
        let ds = wnaf_s[i];
        if ds > 0 {
            acc = acc.add_affine(&gen_table[(ds as usize) >> 1]);
        } else if ds < 0 {
            acc = acc.add_affine(&ch_neg(&gen_table[((-ds) as usize) >> 1]));
        }
        let dc = wnaf_c[i];
        if dc > 0 {
            acc = acc.add_affine(&p_table[(dc as usize) >> 1]);
        } else if dc < 0 {
            acc = acc.add_affine(&ch_neg(&p_table[((-dc) as usize) >> 1]));
        }
    }
    acc.to_affine()
}

/// Fast joint scalar multiplication `s * G + c * (-P)` using joint wNAF (`w=6` precomputed `G`
/// table + runtime `w=4` odd `-P` table with 1 batched inversion), falling back to
/// exact affine semantics for off-curve points.
fn ch_lincomb_gen_neg_pk_u256(
    sig: [u64; 4],
    chal: [u64; 4],
    pubkey: &CheetahPoint,
) -> Result<CheetahPoint, CheetahError> {
    if !pubkey.satisfies_curve_equation() {
        let sig_big = u256_to_biguint(&sig);
        let chal_big = u256_to_biguint(&chal);
        let left = ch_scal_big_affine(&sig_big, &A_GEN)?;
        let right = ch_neg(&ch_scal_big_affine(&chal_big, pubkey)?);
        return ch_add_affine(&left, &right);
    }

    let neg_pk = ch_neg(pubkey);
    let p_table = build_wnaf_odd_table_batched::<4>(&neg_pk)?;
    ch_lincomb_with_neg_pk_table(sig, chal, &p_table, 4)
}

/// Upper exclusive bound (`2^32`) on every limb of `t8` in `based:belt-schnorr:cheetah`
/// (`hoon/common/ztd/three.hoon:1775-1791`).
pub const BELT_SCHNORR_LIMB_LIMIT: u64 = 1u64 << 32;

/// Check whether every limb of a `t8` scalar is a canonical 32-bit digit (`< 2^32`).
#[inline]
pub fn belt_schnorr_t8_based(limbs: &[Belt; 8]) -> bool {
    limbs.iter().all(|limb| limb.as_u64() < BELT_SCHNORR_LIMB_LIMIT)
}

/// Zero-allocation stack reconstruction of Hoon `t8-to-atom` (`(rap 5 (leaf-sequence:shape t))`),
/// enforcing `based:belt-schnorr:cheetah` (`limb < 2^32`; zero limbs do NOT advance the shift).
#[inline]
fn belt_schnorr_t8_to_u256(limbs: &[Belt; 8]) -> Result<[u64; 4], CheetahError> {
    let mut acc = [0u64; 4];
    for limb in limbs.iter().rev() {
        let v = limb.as_u64();
        if v >= BELT_SCHNORR_LIMB_LIMIT {
            return Err(CheetahError::NonCanonicalLimb(v));
        }
        if v != 0 {
            u256_shl32_add_u32(&mut acc, v);
        }
    }
    Ok(acc)
}

/// Exact Hoon `t8-to-atom` (`(rap 5 (leaf-sequence:shape t))`) reconstruction for `belt-schnorr`,
/// enforcing `based:belt-schnorr:cheetah` (`limb < 2^32` for every limb; `three.hoon:1775-1791`).
///
/// NOTE: `(met 5 0) == 0`, so zero limbs do NOT advance the shift!
pub fn belt_schnorr_t8_to_biguint(limbs: &[Belt; 8]) -> Result<BigUint, CheetahError> {
    Ok(u256_to_biguint(&belt_schnorr_t8_to_u256(limbs)?))
}

/// Zero-allocation stack reduction of a 5-belt Tip5 digest to a Cheetah scalar `< G_ORDER`.
///
/// Evaluates `d0 + P*(d1 + P*(d2 + P*d3))` exactly in `[u64; 4]` (since `P^4 - 1 < 2^256`) and
/// reduces modulo `G_ORDER` (255 bits -> at most 2 subtractions, zero heap allocations).
#[inline]
fn trunc_g_order_u256(digest: &Digest) -> [u64; 4] {
    let p = PRIME as u128;
    let mut acc = [digest.0[3].as_u64(), 0u64, 0u64, 0u64];
    for &d in [digest.0[2].as_u64(), digest.0[1].as_u64(), digest.0[0].as_u64()].iter() {
        let mut carry = d as u128;
        for limb in &mut acc {
            let prod = (*limb as u128) * p + carry;
            *limb = prod as u64;
            carry = prod >> 64;
        }
    }
    while u256_ge(&acc, &G_ORDER_U256) {
        acc = u256_sub(acc, G_ORDER_U256);
    }
    acc
}

/// Reduce a 5-belt Tip5 digest to a Cheetah scalar `< G_ORDER` (uses first 4 limbs).
pub fn trunc_g_order(digest: &Digest) -> BigUint {
    u256_to_biguint(&trunc_g_order_u256(digest))
}

/// Schnorr signature in v1 `belt-schnorr` `[chal=t8 sig=t8]` form.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct BeltSchnorrSig {
    pub chal: [Belt; 8],
    pub sig: [Belt; 8],
}

impl BeltSchnorrSig {
    /// Exact `based:schnorr-signature` check: every limb of `chal` and `sig` is `< 2^32`.
    #[inline]
    pub fn is_based(&self) -> bool {
        belt_schnorr_t8_based(&self.chal) && belt_schnorr_t8_based(&self.sig)
    }
}

#[inline]
fn verify_affine_u256(
    pubkey: &CheetahPoint,
    message: &Digest,
    chal: [u64; 4],
    sig: [u64; 4],
) -> Result<bool, CheetahError> {
    if u256_is_zero(&chal)
        || u256_is_zero(&sig)
        || u256_ge(&chal, &G_ORDER_U256)
        || u256_ge(&sig, &G_ORDER_U256)
    {
        return Ok(false);
    }
    let sum = ch_lincomb_gen_neg_pk_u256(sig, chal, pubkey)?;
    let mut hashable = [Belt::ZERO; 29];
    hashable[0..6].copy_from_slice(&sum.x.0);
    hashable[6..12].copy_from_slice(&sum.y.0);
    hashable[12..18].copy_from_slice(&pubkey.x.0);
    hashable[18..24].copy_from_slice(&pubkey.y.0);
    hashable[24..29].copy_from_slice(&message.0);

    let hash = hash_varlen(&hashable);
    Ok(trunc_g_order_u256(&hash) == chal)
}

/// Verify a single Cheetah affine Schnorr signature `(pubkey, message, chal, sig)`.
///
/// 100% consensus-equivalent to Hoon `+verify:affine:schnorr:cheetah`.
pub fn verify_affine(
    pubkey: &CheetahPoint,
    message: &Digest,
    chal: &BigUint,
    sig: &BigUint,
) -> Result<bool, CheetahError> {
    let (Some(chal_u), Some(sig_u)) = (biguint_to_u256(chal), biguint_to_u256(sig)) else {
        return Ok(false);
    };
    verify_affine_u256(pubkey, message, chal_u, sig_u)
}

/// Verify a single v1 `belt-schnorr` signature (enforcing `based:belt-schnorr` `< 2^32` limbs).
pub fn verify_belt_schnorr(
    pubkey: &CheetahPoint,
    message: &Digest,
    sig: &BeltSchnorrSig,
) -> Result<bool, CheetahError> {
    let chal = belt_schnorr_t8_to_u256(&sig.chal)?;
    let resp = belt_schnorr_t8_to_u256(&sig.sig)?;
    verify_affine_u256(pubkey, message, chal, resp)
}

/// A verification item for parallel batch Schnorr verification.
#[derive(Copy, Clone, Debug)]
pub struct SchnorrVerifyItem {
    pub pubkey: CheetahPoint,
    pub message: Digest,
    pub sig: BeltSchnorrSig,
}

/// Parallelized batch verification of `belt-schnorr` signatures using Rayon.
///
/// Reuses precomputed wNAF-6 odd tables for repeated on-curve pubkeys within the batch (e.g.
/// 500-input 3-of-4 multisig sweeps sharing 3 pubkeys across 1,500 signatures).
/// Returns `Ok(true)` iff EVERY signature verifies; returns `Ok(false)` on any invalid
/// signature and `Err` on singular arithmetic error (matching `(levy batch verify)`).
pub fn batch_verify_belt_schnorr_parallel(
    items: &[SchnorrVerifyItem],
) -> Result<bool, CheetahError> {
    use std::sync::atomic::{AtomicBool, Ordering};

    if items.is_empty() {
        return Ok(true);
    }
    if items.len() <= 2 {
        for item in items {
            if !verify_belt_schnorr(&item.pubkey, &item.message, &item.sig)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    // Fast-fail item 0 synchronously before building shared wNAF tables or entering Rayon so
    // invalid multi-thousand-signature spam fails in 1 EC verification instead of O(N).
    if !verify_belt_schnorr(&items[0].pubkey, &items[0].message, &items[0].sig)? {
        return Ok(false);
    }
    let rest = &items[1..];

    // Count pubkey reuse; any on-curve pubkey appearing >= 3 times gets a shared wNAF-6 odd table
    // built ONCE via a single batched `f6_inv`, amortizing table setup across all its signatures!
    let mut counts: HashMap<CheetahPoint, usize> = HashMap::new();
    for item in rest {
        *counts.entry(item.pubkey).or_insert(0) += 1;
    }
    let hot_pks: Vec<CheetahPoint> = counts
        .into_iter()
        .filter_map(|(pk, c)| (c >= 3 && pk.satisfies_curve_equation()).then_some(pk))
        .collect();
    let shared_tables: HashMap<CheetahPoint, [CheetahPoint; 32]> = if hot_pks.is_empty() {
        HashMap::new()
    } else {
        let built: Result<Vec<(CheetahPoint, [CheetahPoint; 32])>, CheetahError> = hot_pks
            .into_par_iter()
            .map(|pk| {
                let neg_pk = ch_neg(&pk);
                let tbl = build_wnaf_odd_table_batched::<32>(&neg_pk)?;
                Ok((pk, tbl))
            })
            .collect();
        built?.into_iter().collect()
    };

    // Short-circuit remaining Rayon workers on the first invalid signature or error so
    // adversarial oversized batches cannot pin global Rayon cores after an early failure.
    // Skipped workers return `None` so they never synthesize `Ok(false)` and mask an `Err`.
    let aborted = AtomicBool::new(false);
    let results: Vec<Option<Result<bool, CheetahError>>> = rest
        .par_iter()
        .map(|item| {
            if aborted.load(Ordering::Relaxed) {
                return None;
            }
            let res = if let Some(p_table) = shared_tables.get(&item.pubkey) {
                (|| -> Result<bool, CheetahError> {
                    let chal = belt_schnorr_t8_to_u256(&item.sig.chal)?;
                    let resp = belt_schnorr_t8_to_u256(&item.sig.sig)?;
                    if u256_is_zero(&chal)
                        || u256_is_zero(&resp)
                        || u256_ge(&chal, &G_ORDER_U256)
                        || u256_ge(&resp, &G_ORDER_U256)
                    {
                        return Ok(false);
                    }
                    let sum = ch_lincomb_with_neg_pk_table(resp, chal, p_table, 7)?;
                    let mut hashable = [Belt::ZERO; 29];
                    hashable[0..6].copy_from_slice(&sum.x.0);
                    hashable[6..12].copy_from_slice(&sum.y.0);
                    hashable[12..18].copy_from_slice(&item.pubkey.x.0);
                    hashable[18..24].copy_from_slice(&item.pubkey.y.0);
                    hashable[24..29].copy_from_slice(&item.message.0);
                    let hash = hash_varlen(&hashable);
                    Ok(trunc_g_order_u256(&hash) == chal)
                })()
            } else {
                verify_belt_schnorr(&item.pubkey, &item.message, &item.sig)
            };
            if !matches!(res, Ok(true)) {
                aborted.store(true, Ordering::Relaxed);
            }
            Some(res)
        })
        .collect();

    // Preserve deterministic Hoon `(levy batch verify)` short-circuit order for errors vs false!
    for res in results.into_iter().flatten() {
        if !res? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Deterministic Cheetah Schnorr signing (matches `+sign:affine:schnorr:cheetah`), useful for tests.
pub fn sign_affine(
    sk_32bit_limbs: &[u32; 8],
    message: &Digest,
) -> Result<(CheetahPoint, BeltSchnorrSig), CheetahError> {
    let mut sk = BigUint::zero();
    for (i, &limb) in sk_32bit_limbs.iter().enumerate() {
        sk += BigUint::from(limb) << (32 * i);
    }
    if sk.is_zero() || sk >= *G_ORDER {
        return Err(CheetahError::NotOnCurve);
    }
    let pubkey = ch_scal_big(&sk, &A_GEN)?;
    let mut nonce_pre = Vec::with_capacity(25);
    nonce_pre.extend_from_slice(&pubkey.x.0);
    nonce_pre.extend_from_slice(&pubkey.y.0);
    nonce_pre.extend_from_slice(&message.0);
    nonce_pre.extend(sk_32bit_limbs.iter().map(|&l| Belt::from_reduced(l as u64)));
    let nonce = trunc_g_order(&hash_varlen(&nonce_pre));
    let scalar = ch_scal_big(&nonce, &A_GEN)?;

    let mut chal_pre = [Belt::ZERO; 29];
    chal_pre[0..6].copy_from_slice(&scalar.x.0);
    chal_pre[6..12].copy_from_slice(&scalar.y.0);
    chal_pre[12..18].copy_from_slice(&pubkey.x.0);
    chal_pre[18..24].copy_from_slice(&pubkey.y.0);
    chal_pre[24..29].copy_from_slice(&message.0);
    let chal = trunc_g_order(&hash_varlen(&chal_pre));
    let sig = (nonce + &chal * &sk) % &*G_ORDER;

    Ok((
        pubkey,
        BeltSchnorrSig {
            chal: biguint_to_t8(&chal),
            sig: biguint_to_t8(&sig),
        },
    ))
}

fn biguint_to_t8(v: &BigUint) -> [Belt; 8] {
    let bytes = v.to_bytes_le();
    let mut limbs = [Belt::ZERO; 8];
    for (i, chunk) in bytes.chunks(4).take(8).enumerate() {
        let mut buf = [0u8; 4];
        buf[..chunk.len()].copy_from_slice(chunk);
        limbs[i] = Belt::from_reduced(u32::from_le_bytes(buf) as u64);
    }
    limbs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_and_jacobian_match_affine() {
        assert!(A_GEN.satisfies_curve_equation());
        assert!(A_GEN.in_curve());

        let k = BigUint::from(0x1234_5678_9abc_def1u64);
        let fast = ch_scal_big(&k, &A_GEN).expect("fast");
        let slow = ch_scal_big_affine(&k, &A_GEN).expect("slow");
        assert_eq!(fast, slow);
    }

    #[test]
    fn base58_vectors_match_nockchain() {
        for b58 in [
            "32KVTmv3ofSyACq9nC1Hgnk4Jt8rs2hj1cvDZWC1EQuiYFMDg8MaLtF3ntafJbEUH5XPV1pK3K4xkxfjRPAWprBb7LYCVv4HF7817Bwh9M9xAdmgrPt77j4xejihNFd9h5Eo",
            "2Xu6FtvopCS69Ko2YnC99B9SVVZ7PLoVn7WvEdDpJKRxW1pmj51uBQdYfADEbRUFYwG55Wi2Qwa3f6Y6WTev5jLcvfJFDEr2Wwt8rViQeLsz1XwEPah5pxtwHTm2nmecjJNW",
        ] {
            let pt = CheetahPoint::from_base58(b58).expect("decode");
            assert_eq!(pt.into_base58().expect("encode"), b58);
        }
    }

    #[test]
    fn sign_and_verify_roundtrip() {
        let sk = [11, 22, 33, 44, 55, 66, 77, 88];
        let msg = hash_varlen(&[Belt::from_reduced(1), Belt::from_reduced(2), Belt::from_reduced(3)]);
        let (pk, sig) = sign_affine(&sk, &msg).expect("sign");
        assert!(verify_belt_schnorr(&pk, &msg, &sig).expect("verify"));

        let bad_msg = hash_varlen(&[Belt::from_reduced(1), Belt::from_reduced(2), Belt::from_reduced(4)]);
        assert!(!verify_belt_schnorr(&pk, &bad_msg, &sig).expect("verify"));

        // Oversized Base58 pubkey must fail in O(1) before O(N^2) bs58 decoding.
        let huge = "2".repeat(256 * 1024);
        let t0 = std::time::Instant::now();
        assert!(matches!(
            CheetahPoint::from_base58(&huge),
            Err(CheetahError::InvalidLength(_))
        ));
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(50),
            "oversized pubkey base58 took {:?}",
            t0.elapsed()
        );
    }
}
