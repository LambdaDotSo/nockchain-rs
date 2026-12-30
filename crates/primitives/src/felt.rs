//! Cubic extension field `F_{p^3} = F_p[x] / (x^3 - x + 1)`.
//!
//! Used by Nockchain's ZK-PoW STARK verifier (`stark/verifier.hoon`).

use core::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

use crate::belt::{poly_mod_inv, Belt, FieldError, PRIME};

/// Irreducible polynomial `x^3 - x + 1` over `F_p`.
pub const FELT_MODULUS: [Belt; 4] = [
    Belt::from_reduced(1),
    Belt::from_reduced(PRIME - 1),
    Belt::ZERO,
    Belt::ONE,
];

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Felt(pub [Belt; 3]);

impl Felt {
    pub const ZERO: Self = Self([Belt::ZERO; 3]);
    pub const ONE: Self = Self([Belt::ONE, Belt::ZERO, Belt::ZERO]);

    #[inline(always)]
    pub const fn lift(a: Belt) -> Self {
        Self([a, Belt::ZERO, Belt::ZERO])
    }

    #[inline(always)]
    pub fn from_u64s(v: [u64; 3]) -> Result<Self, FieldError> {
        Ok(Self([Belt::new(v[0])?, Belt::new(v[1])?, Belt::new(v[2])?]))
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0[0].is_zero() && self.0[1].is_zero() && self.0[2].is_zero()
    }

    #[inline(always)]
    pub fn scale(self, s: Belt) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }

    #[inline(always)]
    pub fn inv(self) -> Result<Self, FieldError> {
        if self.is_zero() {
            return Err(FieldError::DivisionByZero);
        }
        Ok(Self(poly_mod_inv(&self.0, &FELT_MODULUS)?))
    }

    #[inline(always)]
    pub fn checked_div(self, rhs: Self) -> Result<Self, FieldError> {
        Ok(self * rhs.inv()?)
    }

    #[inline(always)]
    pub fn pow(mut self, mut exp: u64) -> Self {
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc * self;
            }
            self = self * self;
            exp >>= 1;
        }
        acc
    }
}

impl Add for Felt {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
        ])
    }
}

impl Sub for Felt {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
        ])
    }
}

impl Neg for Felt {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }
}

impl Mul for Felt {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        let [a0, a1, a2] = self.0;
        let [b0, b1, b2] = rhs.0;

        let a0b0 = a0 * b0;
        let a1b1 = a1 * b1;
        let a2b2 = a2 * b2;
        let a0b1_a1b0 = ((a0 + a1) * (b0 + b1) - a0b0) - a1b1;
        let a1b2_a2b1 = ((a1 + a2) * (b1 + b2) - a1b1) - a2b2;
        let a0b2_a2b0 = ((a0 + a2) * (b0 + b2) - a0b0) - a2b2;

        Self([
            a0b0 - a1b2_a2b1,
            (a0b1_a1b0 + a1b2_a2b1) - a2b2,
            a0b2_a2b0 + a1b1 + a2b2,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn felt_mul_and_inv() {
        let a = Felt::from_u64s([7, 42, 999_999]).expect("valid");
        let b = Felt::from_u64s([PRIME - 5, 13, 888]).expect("valid");
        let inv = a.inv().expect("inv");
        assert_eq!(a * inv, Felt::ONE);
        assert_eq!((a * b).checked_div(a).expect("div"), b);
        assert_eq!(Felt::ZERO.inv(), Err(FieldError::DivisionByZero));
    }
}
