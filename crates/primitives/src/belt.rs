//! Goldilocks base field `F_p` with `p = 2^64 - 2^32 + 1 = 0xffffffff00000001`.
//!
//! All arithmetic matches Nockchain's `belt` / `bpoly` consensus math bit-for-bit,
//! with zero `unsafe` code, zero heap allocations in polynomial GCD, and strict
//! `based` validation on untrusted inputs.

use core::fmt;
use core::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const PRIME: u64 = 0xffff_ffff_0000_0001;
pub const PRIME_128: u128 = 0xffff_ffff_0000_0001;
/// Montgomery `R^2 mod p`.
pub const R2: u128 = 18_446_744_065_119_617_025;
/// `R mod p = 2^32 - 1`.
pub const R_MOD_P: u64 = 0xffff_ffff;
/// Primitive `2^32`-th root of unity in `F_p`.
pub const H: u64 = 20_033_703_337;
pub const ORDER: u64 = 1u64 << 32;

const ROOTS: [u64; 33] = [
    0x0000_0000_0000_0001,
    0xffff_ffff_0000_0000,
    0x0001_0000_0000_0000,
    0xffff_fffe_ff00_0001,
    0xefff_ffff_0000_0001,
    0x0000_3fff_ffff_c000,
    0x0000_0080_0000_0000,
    0xf800_07ff_0800_0001,
    0xbf79_143c_e60c_a966,
    0x1905_d02a_5c41_1f4e,
    0x9d8f_2ad7_8bfe_d972,
    0x0653_b480_1da1_c8cf,
    0xf2c3_5199_959d_fcb6,
    0x1544_ef23_35d1_7997,
    0xe0ee_0993_10bb_a1e2,
    0xf6b2_cffe_2306_baac,
    0x54df_9630_bf79_450e,
    0xabd0_a6e8_aa3d_8a0e,
    0x8128_1a7b_05f9_beac,
    0xfbd4_1c6b_8caa_3302,
    0x30ba_2ecd_5e93_e76d,
    0xf502_aef5_3232_2654,
    0x4b2a_18ad_e672_46b5,
    0xea9d_5a13_36fb_c98b,
    0x86cd_cc31_c307_e171,
    0x4bba_f597_6ecf_efd8,
    0xed41_d05b_78d6_e286,
    0x10d7_8dd8_915a_171d,
    0x5904_9500_004a_4485,
    0xdfa8_c93b_a46d_2666,
    0x7e9b_d009_b86a_0845,
    0x400a_7f75_5588_e659,
    0x1856_29dc_da58_878c,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum FieldError {
    #[error("field element {0} is not based (>= PRIME)")]
    NotBased(u64),
    #[error("division by zero in Goldilocks field")]
    DivisionByZero,
    #[error("invalid ordered root of unity order {0}")]
    InvalidRootOrder(u64),
}

/// Returns `true` iff `x < PRIME`.
#[inline(always)]
pub const fn based_check(x: u64) -> bool {
    x < PRIME
}

/// Canonical Goldilocks base-field element (`0 <= value < PRIME`).
///
/// The inner `u64` is private so callers cannot construct unreduced (`>= PRIME`) field elements.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, PartialOrd, Ord, Hash, Serialize)]
#[repr(transparent)]
pub struct Belt(u64);

impl<'de> Deserialize<'de> for Belt {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = u64::deserialize(deserializer)?;
        Belt::new(raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for Belt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Belt {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    /// Construct a validated base-field element, rejecting values `>= PRIME`.
    #[inline(always)]
    pub const fn new(value: u64) -> Result<Self, FieldError> {
        if based_check(value) {
            Ok(Self(value))
        } else {
            Err(FieldError::NotBased(value))
        }
    }

    /// Construct from a known-reduced value (`< PRIME`).
    ///
    /// Panics if `value >= PRIME` in both debug and release builds so `Belt` always upholds
    /// its canonical base-field invariant.
    #[inline(always)]
    pub const fn from_reduced(value: u64) -> Self {
        assert!(based_check(value), "Belt::from_reduced requires value < PRIME");
        Self(value)
    }

    #[inline(always)]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn is_one(self) -> bool {
        self.0 == 1
    }

    /// Multiplicative inverse in `F_p`, returning `Err(FieldError::DivisionByZero)` for `0`.
    #[inline(always)]
    pub fn inv(self) -> Result<Self, FieldError> {
        if self.0 == 0 {
            return Err(FieldError::DivisionByZero);
        }
        Ok(Self(binv(self.0)))
    }

    #[inline(always)]
    pub fn pow(self, exp: u64) -> Self {
        Self(bpow(self.0, exp))
    }

    #[inline(always)]
    pub fn checked_div(self, rhs: Self) -> Result<Self, FieldError> {
        let inv = rhs.inv()?;
        Ok(self * inv)
    }

    /// Primitive `order`-th root of unity when `order` is a power of two `<= 2^32`.
    #[inline(always)]
    pub fn ordered_root(order: u64) -> Result<Self, FieldError> {
        if order == 0 || !order.is_power_of_two() {
            return Err(FieldError::InvalidRootOrder(order));
        }
        let log = order.ilog2() as usize;
        if log >= ROOTS.len() {
            return Err(FieldError::InvalidRootOrder(order));
        }
        Ok(Self(ROOTS[log]))
    }
}

impl TryFrom<u64> for Belt {
    type Error = FieldError;

    #[inline(always)]
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Belt> for u64 {
    #[inline(always)]
    fn from(value: Belt) -> Self {
        value.0
    }
}

impl Add for Belt {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self(badd(self.0, rhs.0))
    }
}

impl Sub for Belt {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(bsub(self.0, rhs.0))
    }
}

impl Neg for Belt {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        Self(bneg(self.0))
    }
}

impl Mul for Belt {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        Self(bmul(self.0, rhs.0))
    }
}

#[inline(always)]
pub fn badd(a: u64, b: u64) -> u64 {
    debug_assert!(based_check(a) && based_check(b));
    let b_neg = PRIME.wrapping_sub(b);
    let (r, c) = a.overflowing_sub(b_neg);
    let adj = 0u32.wrapping_sub(c as u32);
    r.wrapping_sub(adj as u64)
}

#[inline(always)]
pub fn bsub(a: u64, b: u64) -> u64 {
    debug_assert!(based_check(a) && based_check(b));
    let (r, c) = a.overflowing_sub(b);
    let adj = 0u32.wrapping_sub(c as u32);
    r.wrapping_sub(adj as u64)
}

#[inline(always)]
pub fn bneg(a: u64) -> u64 {
    debug_assert!(based_check(a));
    if a == 0 { 0 } else { PRIME - a }
}

#[inline(always)]
pub fn reduce_159(low: u64, mid: u32, high: u64) -> u64 {
    let (mut low2, carry) = low.overflowing_sub(high);
    if carry {
        low2 = low2.wrapping_add(PRIME);
    }

    let mut product = (mid as u64) << 32;
    product -= product >> 32;

    let (mut result, carry) = product.overflowing_add(low2);
    if carry {
        result = result.wrapping_sub(PRIME);
    }
    if result >= PRIME {
        result -= PRIME;
    }
    result
}

#[inline(always)]
pub fn reduce(n: u128) -> u64 {
    reduce_159(n as u64, (n >> 64) as u32, (n >> 96) as u64)
}

#[inline(always)]
pub fn bmul(a: u64, b: u64) -> u64 {
    debug_assert!(based_check(a) && based_check(b));
    reduce((a as u128) * (b as u128))
}

#[inline(always)]
pub fn mont_reduction(a: u128) -> u64 {
    let x1: u128 = (a >> 32) & 0xffff_ffff;
    let x2: u128 = a >> 64;
    let x0: u128 = a & 0xffff_ffff;
    let c: u128 = (x0 + x1) << 32;
    let f: u128 = c >> 64;
    let d: u128 = c - (x1 + f * PRIME_128);
    if x2 >= d {
        (x2 - d) as u64
    } else {
        (x2 + PRIME_128 - d) as u64
    }
}

#[inline(always)]
pub fn montify(a: u64) -> u64 {
    debug_assert!(based_check(a));
    mont_reduction((a as u128) * R2)
}

#[inline(always)]
pub fn montiply(a: u64, b: u64) -> u64 {
    debug_assert!(based_check(a) && based_check(b));
    mont_reduction((a as u128) * (b as u128))
}

#[inline(always)]
fn montwopow(a: u64, b: u32) -> u64 {
    let mut res = a;
    for _ in 0..b {
        res = montiply(res, res);
    }
    res
}

#[inline(always)]
pub fn binv(a: u64) -> u64 {
    debug_assert!(based_check(a) && a != 0);
    let y = montify(a);
    let y2 = montiply(y, montiply(y, y));
    let y3 = montiply(y, montiply(y2, y2));
    let y5 = montiply(y2, montwopow(y3, 2));
    let y10 = montiply(y5, montwopow(y5, 5));
    let y20 = montiply(y10, montwopow(y10, 10));
    let y30 = montiply(y10, montwopow(y20, 10));
    let y31 = montiply(y, montiply(y30, y30));
    let dup = montiply(montwopow(y31, 32), y31);
    mont_reduction(montiply(y, montiply(dup, dup)) as u128)
}

#[inline(always)]
pub fn bpow(mut base: u64, mut exp: u64) -> u64 {
    debug_assert!(based_check(base));
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = reduce((acc as u128) * (base as u128));
        }
        base = reduce((base as u128) * (base as u128));
        exp >>= 1;
    }
    acc
}

/// Stack-allocated polynomial Extended Euclidean Algorithm over `F_p[x]` for
/// small-degree field extensions (`deg <= 7`, e.g., `Felt` deg 3 and `F6lt` deg 6).
///
/// Computes `inv(a) mod modulus` with zero heap allocations and zero panics.
pub(crate) fn poly_mod_inv<const N: usize>(
    a: &[Belt; N],
    modulus: &[Belt],
) -> Result<[Belt; N], FieldError> {
    // Fixed upper bound M >= N + 2 so intermediate polynomials fit on stack.
    const MAX_LEN: usize = 16;
    debug_assert!(modulus.len() <= MAX_LEN && N < MAX_LEN);

    let mut r0 = [Belt::ZERO; MAX_LEN];
    let mut r1 = [Belt::ZERO; MAX_LEN];
    let mut r0_deg = poly_degree_slice(modulus);
    r0[..modulus.len()].copy_from_slice(modulus);

    let mut r1_deg = poly_degree_slice(a);
    r1[..N].copy_from_slice(a);
    if r1_deg.is_none() {
        return Err(FieldError::DivisionByZero);
    }

    let mut t0 = [Belt::ZERO; MAX_LEN];
    let mut t1 = [Belt::ZERO; MAX_LEN];
    t1[0] = Belt::ONE;

    while let Some(d1) = r1_deg {
        let Some(d0) = r0_deg else {
            return Err(FieldError::DivisionByZero);
        };
        let mut q = [Belt::ZERO; MAX_LEN];
        let mut rem = r0;
        let inv_lead = r1[d1].inv()?;

        if d0 >= d1 {
            let mut i = d0;
            loop {
                if !rem[i].is_zero() {
                    let coeff = rem[i] * inv_lead;
                    let q_idx = i - d1;
                    q[q_idx] = coeff;
                    for j in 0..=d1 {
                        rem[q_idx + j] = rem[q_idx + j] - coeff * r1[j];
                    }
                }
                if i == d1 {
                    break;
                }
                i -= 1;
            }
        }

        // t_next = t0 - q * t1
        let mut t_next = t0;
        let q_deg = poly_degree_slice(&q);
        let t1_deg = poly_degree_slice(&t1);
        if let (Some(qd), Some(td)) = (q_deg, t1_deg) {
            for i in 0..=qd {
                if q[i].is_zero() {
                    continue;
                }
                for j in 0..=td {
                    if i + j < MAX_LEN {
                        t_next[i + j] = t_next[i + j] - q[i] * t1[j];
                    }
                }
            }
        }

        r0 = r1;
        r0_deg = Some(d1);
        r1 = rem;
        r1_deg = poly_degree_slice(&r1);

        t0 = t1;
        t1 = t_next;
    }

    // gcd must be a nonzero constant (degree 0)
    if r0_deg != Some(0) || r0[0].is_zero() {
        return Err(FieldError::DivisionByZero);
    }
    let scale = r0[0].inv()?;
    let mut out = [Belt::ZERO; N];
    for i in 0..N {
        out[i] = t0[i] * scale;
    }
    Ok(out)
}

#[inline(always)]
fn poly_degree_slice(p: &[Belt]) -> Option<usize> {
    p.iter().rposition(|b| !b.is_zero())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn belt_arithmetic_identities() {
        let a = Belt::new(PRIME - 1).expect("based");
        let b = Belt::new(123_456_789_012_345).expect("based");
        assert_eq!(a + Belt::ONE, Belt::ZERO);
        assert_eq!(b - b, Belt::ZERO);
        assert_eq!(b * b.inv().expect("inv"), Belt::ONE);
        assert_eq!(b.pow(PRIME - 1), Belt::ONE);
        assert_eq!(Belt::ZERO.inv(), Err(FieldError::DivisionByZero));
        assert_eq!(Belt::new(PRIME), Err(FieldError::NotBased(PRIME)));
    }

    #[test]
    fn belt_roots_of_unity() {
        for log in 0..=32u32 {
            let order = 1u64 << log;
            let root = Belt::ordered_root(order).expect("valid root");
            assert_eq!(root.pow(order), Belt::ONE);
            if log > 0 {
                assert_ne!(root.pow(order / 2), Belt::ONE);
            }
        }
    }

    #[test]
    #[should_panic(expected = "Belt::from_reduced requires value < PRIME")]
    fn belt_from_reduced_rejects_prime_in_release_and_debug() {
        let _ = Belt::from_reduced(PRIME);
    }
}
