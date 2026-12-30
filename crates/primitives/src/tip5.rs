//! Tip5 cryptographic permutation and sponge over Goldilocks `F_p`.
//!
//! Implements both:
//! - Canonical 7-round Tip5 (`permute`) used everywhere in Nockchain consensus,
//!   Merkle roots, transaction IDs, block IDs, and `z-set`/`z-map` treap ordering.
//! - Paper-spec 5-round Tip5 (`permute_5round`) used inside AI-PoW recursive
//!   STARK verification.

use core::fmt;

use num_bigint::BigUint;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::belt::{badd, mont_reduction, montify, montiply, reduce, Belt, FieldError, PRIME, R_MOD_P};

pub const DIGEST_LEN: usize = 5;
pub const STATE_SIZE: usize = 16;
pub const NUM_SPLIT_AND_LOOKUP: usize = 4;
pub const CAPACITY: usize = 6;
pub const RATE: usize = 10;
pub const NUM_ROUNDS: usize = 7;
pub const NUM_ROUNDS_5ROUND: usize = 5;
pub const MONT_ONE: u64 = R_MOD_P;

const LOOKUP_TABLE: [u8; 256] = [
    0, 7, 26, 63, 124, 215, 85, 254, 214, 228, 45, 185, 140, 173, 33, 240, 29, 177, 176, 32, 8,
    110, 87, 202, 204, 99, 150, 106, 230, 14, 235, 128, 213, 239, 212, 138, 23, 130, 208, 6, 44,
    71, 93, 116, 146, 189, 251, 81, 199, 97, 38, 28, 73, 179, 95, 84, 152, 48, 35, 119, 49, 88,
    242, 3, 148, 169, 72, 120, 62, 161, 166, 83, 175, 191, 137, 19, 100, 129, 112, 55, 221, 102,
    218, 61, 151, 237, 68, 164, 17, 147, 46, 234, 203, 216, 22, 141, 65, 57, 123, 12, 244, 54, 219,
    231, 96, 77, 180, 154, 5, 253, 133, 165, 98, 195, 205, 134, 245, 30, 9, 188, 59, 142, 186, 197,
    181, 144, 92, 31, 224, 163, 111, 74, 58, 69, 113, 196, 67, 246, 225, 10, 121, 50, 60, 157, 90,
    122, 2, 250, 101, 75, 178, 159, 24, 36, 201, 11, 243, 132, 198, 190, 114, 233, 39, 52, 21, 209,
    108, 238, 91, 187, 18, 104, 194, 37, 153, 34, 200, 143, 126, 155, 236, 118, 64, 80, 172, 89,
    94, 193, 135, 183, 86, 107, 252, 13, 167, 206, 136, 220, 207, 103, 171, 160, 76, 182, 227, 217,
    158, 56, 174, 4, 66, 109, 139, 162, 184, 211, 249, 47, 125, 232, 117, 43, 16, 42, 127, 20, 241,
    25, 149, 105, 156, 51, 53, 168, 145, 247, 223, 79, 78, 226, 15, 222, 82, 115, 70, 210, 27, 41,
    1, 170, 40, 131, 192, 229, 248, 255,
];

const ROUND_CONSTANTS_MONT_7: [u64; NUM_ROUNDS * STATE_SIZE] = [
    6813007285744613222, 9538108458283805344, 8266796718228611711, 10279833152781686635,
    16136178252164695712, 11678500968092896548, 18177224533631314584, 8519208882353197867,
    15278933395031186751, 5605030382266121712, 3266079902019342405, 16977155338689078860,
    575533378161618286, 14008024146379968822, 16952256074650551489, 10699818153468018415,
    16274322239097854776, 16277174423203830480, 15551543598572731978, 17734447432847017984,
    10634644696612177250, 14223629804877666866, 9951585614956111842, 13410522825507264153,
    15504271780310363158, 15788426030062030790, 7247426745733321025, 15545848059337170693,
    7257327654080199927, 2632620606461733813, 5468949404670321892, 3408181798280532022,
    6407521478186447124, 10532483258532500040, 9962573180077511189, 14997058441937336819,
    8347291381276979462, 1834710304424753372, 8919127106750279878, 17952692726686580444,
    10425759383842794244, 3571063091305112274, 11196674225031209104, 17831978239644188755,
    7386054759687923415, 49233562557975441, 15763370708992892484, 7042466268943341941,
    14925546578125121441, 5737865664192390903, 6112071640890712275, 7093386846491465789,
    12933769084390453308, 840431699266909703, 2593502341286518015, 805532971224672190,
    662776811092263083, 1082592850076858062, 2260713232066289719, 18161814497919979745,
    11436170062534698819, 9156670326168191466, 13690674722453603930, 16450526946025880915,
    3443037901035637703, 13512956751884108002, 12765464435334038877, 16857582347068713433,
    4403818324750733470, 16327824648413653612, 9624633671524957693, 11798148227002487001,
    4806282851616964758, 13789375745913111929, 8048230392833675591, 15394445679479006170,
    5381819560221452561, 4546720664034456941, 17286163612312122987, 16936562784938244714,
    11067749825657848638, 5556080822347806028, 3866118074743041663, 2201009632364155631,
    10808969316669713964, 9312983943061336112, 17369380183573126906, 12953586427039891533,
    16564382082196301935, 6117018641086235131, 2379948990303454544, 9900641007991965131,
    14289331750432136160, 12105488135916678431, 14113550218116986428, 13441194625000926086,
    8346758232352358445, 13109503806329090541, 16233458644157342064, 3717000905522992223,
    4028024080310608291, 16928904978228437531, 486523272751840851, 17746229827600458028,
    4231774801891550196, 11401341037617516726, 12004481761165906799, 1880237553532135241,
    7506757868197934780, 1656439004520781315, 7739084580576441604, 17945328382079677663,
];

const MDS_MATRIX_FIRST_COLUMN_I64: [i64; STATE_SIZE] = [
    61402, 1108, 28750, 33823, 7454, 43244, 53865, 12034, 56951, 27521, 41351, 40901, 12021, 59689,
    26798, 17845,
];

const LO_MASK: u64 = 0x0000_0000_ffff_ffff;

/// Canonical 7-round Tip5 permutation over a Montgomery-form 16-element state.
#[inline]
pub fn permute(sponge: &mut [u64; STATE_SIZE]) {
    permute_rounds::<NUM_ROUNDS>(sponge);
}

/// Paper-spec 5-round Tip5 permutation used by AI-PoW recursive circuits.
#[inline]
pub fn permute_5round(sponge: &mut [u64; STATE_SIZE]) {
    permute_rounds::<NUM_ROUNDS_5ROUND>(sponge);
}

#[inline(always)]
fn permute_rounds<const ROUNDS: usize>(sponge: &mut [u64; STATE_SIZE]) {
    for round in 0..ROUNDS {
        let a = sbox_layer(sponge);
        let b = mds_cyclomul(&a);
        let base = round * STATE_SIZE;
        for j in 0..STATE_SIZE {
            sponge[j] = badd(ROUND_CONSTANTS_MONT_7[base + j], b[j]);
        }
    }
}

#[inline(always)]
fn sbox_layer(state: &[u64; STATE_SIZE]) -> [u64; STATE_SIZE] {
    let mut res = [0u64; STATE_SIZE];
    for i in 0..NUM_SPLIT_AND_LOOKUP {
        let mut bytes = state[i].to_le_bytes();
        for b in &mut bytes {
            *b = LOOKUP_TABLE[*b as usize];
        }
        res[i] = u64::from_le_bytes(bytes);
    }
    for j in NUM_SPLIT_AND_LOOKUP..STATE_SIZE {
        let x = state[j];
        let x2 = montiply(x, x);
        let x4 = montiply(x2, x2);
        let x3 = montiply(x, x2);
        res[j] = montiply(x3, x4);
    }
    res
}

#[derive(Copy, Clone, Default)]
struct Complex([i64; 2]);

#[inline(always)]
fn cadd(a: Complex, b: Complex) -> Complex {
    Complex([a.0[0] + b.0[0], a.0[1] + b.0[1]])
}

#[inline(always)]
fn csub3(a: Complex, b: Complex, c: Complex) -> Complex {
    Complex([a.0[0] - b.0[0] - c.0[0], a.0[1] - b.0[1] - c.0[1]])
}

#[inline(always)]
fn cmul(f: Complex, g: Complex) -> Complex {
    let a = f.0[0] * g.0[0];
    let b = f.0[1] * g.0[1];
    let c = (f.0[0] + f.0[1]) * (g.0[0] + g.0[1]);
    Complex([a - b, c - a - b])
}

#[inline(always)]
fn cpoly_add<const N: usize>(f: &[Complex; N], g: &[Complex; N]) -> [Complex; N] {
    let mut res = [Complex([0, 0]); N];
    for i in 0..N {
        res[i] = cadd(f[i], g[i]);
    }
    res
}

#[inline(always)]
fn cpoly_sub3<const N: usize>(f: &[Complex; N], g: &[Complex; N], h: &[Complex; N]) -> [Complex; N] {
    let mut res = [Complex([0, 0]); N];
    for i in 0..N {
        res[i] = csub3(f[i], g[i], h[i]);
    }
    res
}

#[inline(always)]
fn complex_karatsuba_1(f: &[Complex; 2], g: &[Complex; 2]) -> [Complex; 3] {
    let a = cmul(f[0], g[0]);
    let c = cmul(f[1], g[1]);
    let b = csub3(cmul(cadd(f[0], f[1]), cadd(g[0], g[1])), a, c);
    [a, b, c]
}

#[inline(always)]
fn complex_karatsuba_3(f: &[Complex; 4], g: &[Complex; 4]) -> [Complex; 7] {
    let a0 = [f[2], f[3]];
    let a1 = [f[0], f[1]];
    let b0 = [g[2], g[3]];
    let b1 = [g[0], g[1]];
    let m0 = complex_karatsuba_1(&a0, &b0);
    let m2 = complex_karatsuba_1(&a1, &b1);
    let mid = complex_karatsuba_1(&cpoly_add(&a0, &a1), &cpoly_add(&b0, &b1));
    let m1 = cpoly_sub3(&mid, &m0, &m2);
    [
        m2[0],
        m2[1],
        cadd(m2[2], m1[0]),
        m1[1],
        cadd(m1[2], m0[0]),
        m0[1],
        m0[2],
    ]
}

#[inline(always)]
fn zpoly_add<const N: usize>(f: &[i64; N], g: &[i64; N]) -> [i64; N] {
    let mut res = [0i64; N];
    for i in 0..N {
        res[i] = f[i] + g[i];
    }
    res
}

#[inline(always)]
fn zpoly_sub<const N: usize>(f: &[i64; N], g: &[i64; N]) -> [i64; N] {
    let mut res = [0i64; N];
    for i in 0..N {
        res[i] = f[i] - g[i];
    }
    res
}

#[inline(always)]
fn zpoly_sub3<const N: usize>(f: &[i64; N], g: &[i64; N], h: &[i64; N]) -> [i64; N] {
    let mut res = [0i64; N];
    for i in 0..N {
        res[i] = f[i] - g[i] - h[i];
    }
    res
}

#[inline(always)]
fn integer_karatsuba_1(f: &[i64; 2], g: &[i64; 2]) -> [i64; 3] {
    let a = f[0] * g[0];
    let c = f[1] * g[1];
    let b = ((f[0] + f[1]) * (g[0] + g[1])) - a - c;
    [a, b, c]
}

#[inline(always)]
fn integer_karatsuba_3(f: &[i64; 4], g: &[i64; 4]) -> [i64; 7] {
    let a0 = [f[2], f[3]];
    let a1 = [f[0], f[1]];
    let b0 = [g[2], g[3]];
    let b1 = [g[0], g[1]];
    let m0 = integer_karatsuba_1(&a0, &b0);
    let m2 = integer_karatsuba_1(&a1, &b1);
    let m1 = zpoly_sub3(
        &integer_karatsuba_1(&zpoly_add(&a0, &a1), &zpoly_add(&b0, &b1)),
        &m0,
        &m2,
    );
    [
        m2[0],
        m2[1],
        m2[2] + m1[0],
        m1[1],
        m1[2] + m0[0],
        m0[1],
        m0[2],
    ]
}

#[inline(always)]
fn poly_mul_mod_x4_plus_1(f: &[i64; 4], g: &[i64; 4]) -> [i64; 4] {
    let p = integer_karatsuba_3(f, g);
    [p[0] - p[4], p[1] - p[5], p[2] - p[6], p[3]]
}

#[inline(always)]
fn poly_mul_mod_x4_minus_1(f: &[i64; 4], g: &[i64; 4]) -> [i64; 4] {
    let p = integer_karatsuba_3(f, g);
    [p[0] + p[4], p[1] + p[5], p[2] + p[6], p[3]]
}

#[inline(always)]
fn poly_mul_mod_x8_minus_1(f: &[i64; 8], g: &[i64; 8]) -> [i64; 8] {
    let f0 = [f[0], f[1], f[2], f[3]];
    let f1 = [f[4], f[5], f[6], f[7]];
    let g0 = [g[0], g[1], g[2], g[3]];
    let g1 = [g[4], g[5], g[6], g[7]];
    let p0 = poly_mul_mod_x4_plus_1(&zpoly_sub(&f0, &f1), &zpoly_sub(&g0, &g1));
    let p1 = poly_mul_mod_x4_minus_1(&zpoly_add(&f0, &f1), &zpoly_add(&g0, &g1));
    [
        (p0[0] + p1[0]) >> 1,
        (p0[1] + p1[1]) >> 1,
        (p0[2] + p1[2]) >> 1,
        (p0[3] + p1[3]) >> 1,
        (-p0[0] + p1[0]) >> 1,
        (-p0[1] + p1[1]) >> 1,
        (-p0[2] + p1[2]) >> 1,
        (-p0[3] + p1[3]) >> 1,
    ]
}

#[inline(always)]
fn poly_mul_mod_x8_plus_1(f: &[i64; 8], g: &[i64; 8]) -> [i64; 8] {
    let cf = [
        Complex([f[0], -f[4]]),
        Complex([f[1], -f[5]]),
        Complex([f[2], -f[6]]),
        Complex([f[3], -f[7]]),
    ];
    let cg = [
        Complex([g[0], -g[4]]),
        Complex([g[1], -g[5]]),
        Complex([g[2], -g[6]]),
        Complex([g[3], -g[7]]),
    ];
    let p = complex_karatsuba_3(&cf, &cg);
    [
        p[0].0[0] + p[4].0[1],
        p[1].0[0] + p[5].0[1],
        p[2].0[0] + p[6].0[1],
        p[3].0[0],
        p[4].0[0] - p[0].0[1],
        p[5].0[0] - p[1].0[1],
        p[6].0[0] - p[2].0[1],
        -p[3].0[1],
    ]
}

#[inline(always)]
fn poly_mul_mod_x16_minus_1(f: &[i64; 16], g: &[i64; 16]) -> [i64; 16] {
    let f0 = [f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]];
    let f1 = [f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]];
    let g0 = [g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]];
    let g1 = [g[8], g[9], g[10], g[11], g[12], g[13], g[14], g[15]];
    let p0 = poly_mul_mod_x8_minus_1(&zpoly_add(&f0, &f1), &zpoly_add(&g0, &g1));
    let p1 = poly_mul_mod_x8_plus_1(&zpoly_sub(&f0, &f1), &zpoly_sub(&g0, &g1));
    [
        (p0[0] + p1[0]) >> 1,
        (p0[1] + p1[1]) >> 1,
        (p0[2] + p1[2]) >> 1,
        (p0[3] + p1[3]) >> 1,
        (p0[4] + p1[4]) >> 1,
        (p0[5] + p1[5]) >> 1,
        (p0[6] + p1[6]) >> 1,
        (p0[7] + p1[7]) >> 1,
        (p0[0] - p1[0]) >> 1,
        (p0[1] - p1[1]) >> 1,
        (p0[2] - p1[2]) >> 1,
        (p0[3] - p1[3]) >> 1,
        (p0[4] - p1[4]) >> 1,
        (p0[5] - p1[5]) >> 1,
        (p0[6] - p1[6]) >> 1,
        (p0[7] - p1[7]) >> 1,
    ]
}

#[inline(always)]
fn mds_cyclomul(state: &[u64; STATE_SIZE]) -> [u64; STATE_SIZE] {
    let mut hi = [0i64; STATE_SIZE];
    let mut lo = [0i64; STATE_SIZE];
    for i in 0..STATE_SIZE {
        hi[i] = (state[i] >> 32) as i64;
        lo[i] = (state[i] & LO_MASK) as i64;
    }
    let hi_res = poly_mul_mod_x16_minus_1(&MDS_MATRIX_FIRST_COLUMN_I64, &hi);
    let lo_res = poly_mul_mod_x16_minus_1(&MDS_MATRIX_FIRST_COLUMN_I64, &lo);
    let mut out = [0u64; STATE_SIZE];
    for i in 0..STATE_SIZE {
        out[i] = reduce(((hi_res[i] as u128) << 32) + (lo_res[i] as u128));
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DigestError {
    #[error("base58 decode error: {0}")]
    Base58(#[from] bs58::decode::Error),
    #[error("value exceeds 5-belt Tip5 domain")]
    ValueTooLarge,
    #[error("base58 string is not the canonical Tip5 digest encoding")]
    NonCanonical,
    #[error("invalid field element: {0}")]
    Field(#[from] FieldError),
}

/// 5-belt Tip5 cryptographic digest (canonical Nockchain hash).
#[derive(Copy, Clone, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Digest(pub [Belt; DIGEST_LEN]);

impl Ord for Digest {
    /// Lexicographic ordering matching Nockchain `lth-tip` (most-significant limb `4` down to `0`).
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        for i in (0..DIGEST_LEN).rev() {
            match self.0[i].as_u64().cmp(&other.0[i].as_u64()) {
                core::cmp::Ordering::Equal => continue,
                ord => return ord,
            }
        }
        core::cmp::Ordering::Equal
    }
}

impl PartialOrd for Digest {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({})", self.to_base58())
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_base58())
    }
}

impl Digest {
    pub const ZERO: Self = Self([Belt::ZERO; DIGEST_LEN]);

    #[inline]
    pub fn from_u64s(limbs: [u64; DIGEST_LEN]) -> Result<Self, FieldError> {
        Ok(Self([
            Belt::new(limbs[0])?,
            Belt::new(limbs[1])?,
            Belt::new(limbs[2])?,
            Belt::new(limbs[3])?,
            Belt::new(limbs[4])?,
        ]))
    }

    #[inline]
    pub const fn to_u64s(self) -> [u64; DIGEST_LEN] {
        [
            self.0[0].as_u64(),
            self.0[1].as_u64(),
            self.0[2].as_u64(),
            self.0[3].as_u64(),
            self.0[4].as_u64(),
        ]
    }

    /// Fixed-width 40-byte big-endian limb serialization (ideal for MDBX keys).
    #[inline]
    pub fn to_key_bytes(self) -> [u8; 40] {
        let mut out = [0u8; 40];
        for (i, limb) in self.0.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&limb.as_u64().to_be_bytes());
        }
        out
    }

    #[inline]
    pub fn from_key_bytes(bytes: &[u8; 40]) -> Result<Self, FieldError> {
        let mut limbs = [Belt::ZERO; DIGEST_LEN];
        for (i, slot) in limbs.iter_mut().enumerate() {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            *slot = Belt::new(u64::from_be_bytes(arr))?;
        }
        Ok(Self(limbs))
    }

    /// Convert to canonical base-`p` big integer: `d0 + d1*p + d2*p^2 + d3*p^3 + d4*p^4`.
    pub fn to_atom(self) -> BigUint {
        let prime = BigUint::from(PRIME);
        let mut acc = BigUint::from(0u8);
        let mut pow = BigUint::from(1u8);
        for limb in self.0 {
            acc += BigUint::from(limb.as_u64()) * &pow;
            pow *= &prime;
        }
        acc
    }

    pub fn to_be_bytes(self) -> Vec<u8> {
        self.to_atom().to_bytes_be()
    }

    pub fn to_base58(self) -> String {
        bs58::encode(self.to_be_bytes()).into_string()
    }

    pub fn from_base58(s: &str) -> Result<Self, DigestError> {
        // Bound input length before `bs58::decode` (which is O(N^2) in input length):
        // max canonical 40-byte Digest is ceil(320 / log2(58)) = 55 Base58 chars.
        const MAX_DIGEST_BASE58_LEN: usize = 55;
        if s.is_empty() || s.len() > MAX_DIGEST_BASE58_LEN {
            return Err(DigestError::ValueTooLarge);
        }
        let bytes = bs58::decode(s).into_vec()?;
        let mut value = BigUint::from_bytes_be(&bytes);
        let prime = BigUint::from(PRIME);
        let mut limbs = [Belt::ZERO; DIGEST_LEN];
        for slot in &mut limbs {
            let rem = &value % &prime;
            let rem_u64: u64 = rem.try_into().map_err(|_| DigestError::ValueTooLarge)?;
            *slot = Belt::new(rem_u64)?;
            value /= &prime;
        }
        if value != BigUint::from(0u8) {
            return Err(DigestError::ValueTooLarge);
        }
        let digest = Self(limbs);
        if digest.to_base58() != s {
            return Err(DigestError::NonCanonical);
        }
        Ok(digest)
    }

    /// `lth-tip` comparison (`a < b` comparing limb 4 down to 0).
    #[inline]
    pub fn lth_tip(&self, other: &Self) -> bool {
        self < other
    }
}

/// Stateful Tip5 sponge for variable-length hashing and Fiat-Shamir transcripts.
#[derive(Clone, Debug)]
pub struct Tip5Sponge {
    state: [u64; STATE_SIZE],
}

impl Tip5Sponge {
    /// Variable-length sponge (capacity initialized to `[0; 6]`).
    #[inline]
    pub const fn new_variable() -> Self {
        Self {
            state: [0u64; STATE_SIZE],
        }
    }

    /// Fixed-length sponge (capacity initialized to `[MONT_ONE; 6]`).
    #[inline]
    pub const fn new_fixed() -> Self {
        Self {
            state: [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, MONT_ONE, MONT_ONE, MONT_ONE, MONT_ONE, MONT_ONE,
                MONT_ONE,
            ],
        }
    }

    /// Absorb a slice of `Belt` elements with standard `1, 0, ...` padding.
    pub fn absorb(&mut self, input: &[Belt]) {
        let mut chunks = input.chunks_exact(RATE);
        for chunk in &mut chunks {
            for (i, b) in chunk.iter().enumerate() {
                self.state[i] = montify(b.as_u64());
            }
            permute(&mut self.state);
        }
        let rem = chunks.remainder();
        for (i, b) in rem.iter().enumerate() {
            self.state[i] = montify(b.as_u64());
        }
        self.state[rem.len()] = MONT_ONE;
        for i in (rem.len() + 1)..RATE {
            self.state[i] = 0;
        }
        permute(&mut self.state);
    }

    /// Squeeze 10 `Belt` elements and permute.
    pub fn squeeze(&mut self) -> [Belt; RATE] {
        let mut out = [Belt::ZERO; RATE];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = Belt::from_reduced(mont_reduction(self.state[i] as u128));
        }
        permute(&mut self.state);
        out
    }

    /// Read current 5-belt digest without permuting.
    #[inline]
    pub fn digest(&self) -> Digest {
        let mut limbs = [Belt::ZERO; DIGEST_LEN];
        for (i, slot) in limbs.iter_mut().enumerate() {
            *slot = Belt::from_reduced(mont_reduction(self.state[i] as u128));
        }
        Digest(limbs)
    }
}

/// Variable-length Tip5 hash (`hash-varlen:tip5`) over a slice of `Belt`s.
#[inline]
pub fn hash_varlen(input: &[Belt]) -> Digest {
    let mut sponge = Tip5Sponge::new_variable();
    sponge.absorb(input);
    sponge.digest()
}

/// Zero-allocation streaming variable-length Tip5 hash (`hash-varlen:tip5`) over any `Belt`
/// iterator, bit-for-bit identical to [`hash_varlen`].
pub fn hash_varlen_iter(iter: impl IntoIterator<Item = Belt>) -> Digest {
    let mut sponge = Tip5Sponge::new_variable();
    let mut pos = 0usize;
    for b in iter {
        sponge.state[pos] = montify(b.as_u64());
        pos += 1;
        if pos == RATE {
            permute(&mut sponge.state);
            pos = 0;
        }
    }
    sponge.state[pos] = MONT_ONE;
    for i in (pos + 1)..RATE {
        sponge.state[i] = 0;
    }
    permute(&mut sponge.state);
    sponge.digest()
}

/// Zero-allocation stack-only `hash-noun-varlen` for a canonical 5-belt right-associated
/// `Digest` tuple `[b0 b1 b2 b3 b4]` (`[5, b0..b4, 0,1,0,1,0,1,0,1]`).
#[inline]
pub fn hash_digest_varlen(d: &Digest) -> Digest {
    let input = [
        Belt::from_reduced(5),
        d.0[0],
        d.0[1],
        d.0[2],
        d.0[3],
        d.0[4],
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
        Belt::ZERO,
        Belt::ONE,
    ];
    hash_varlen(&input)
}

/// Fixed-length Tip5 hash (`hash-10:tip5` / `hash-ten-cell`) over 10 `Belt`s.
#[inline]
pub fn hash_ten_cell(input: [Belt; RATE]) -> Digest {
    let mut sponge = Tip5Sponge::new_fixed();
    for (i, b) in input.iter().enumerate() {
        sponge.state[i] = montify(b.as_u64());
    }
    permute(&mut sponge.state);
    sponge.digest()
}

/// Hash a pair of Tip5 digests (`[left right]` in `hashable` trees).
#[inline]
pub fn hash_pair(left: Digest, right: Digest) -> Digest {
    let mut ten = [Belt::ZERO; RATE];
    ten[0..5].copy_from_slice(&left.0);
    ten[5..10].copy_from_slice(&right.0);
    hash_ten_cell(ten)
}

/// Hash a single atom leaf in `hashable-noun` semantics (`hash-varlen([1, atom])`).
#[inline]
pub fn hash_leaf_belt(belt: Belt) -> Digest {
    hash_varlen(&[Belt::ONE, belt])
}

/// Hash a single `u64` leaf (validating it is `< PRIME`).
#[inline]
pub fn hash_leaf_u64(v: u64) -> Result<Digest, FieldError> {
    Ok(hash_leaf_belt(Belt::new(v)?))
}

/// Double-Tip5 hash used by `mor-tip` treap heap priority: `hash_pair(tip(x), tip(x))`.
#[inline]
pub fn double_digest(d: Digest) -> Digest {
    hash_pair(d, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tip5_public_vectors_match_nockchain() {
        assert_eq!(
            hash_varlen(&[]).to_u64s(),
            [
                11048995573592393898,
                6655187932135147625,
                8573492257662932655,
                4379820112787053727,
                3881663824627898703,
            ]
        );
        assert_eq!(
            hash_varlen(&[Belt::from_reduced(2)]).to_u64s(),
            [
                8342164316692288712,
                12061287490523852513,
                4038969618836824144,
                5830796451787599265,
                468390350313364562,
            ]
        );
        assert_eq!(
            hash_varlen(&[Belt::from_reduced(5), Belt::from_reduced(26)]).to_u64s(),
            [
                4045697570544439560,
                13674194094340317530,
                13743008867885290460,
                6020910684025273897,
                3362765570390427021,
            ]
        );
        let ten = [
            Belt::from_reduced(1),
            Belt::from_reduced(2448),
            Belt::from_reduced(1),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
            Belt::from_reduced(0),
        ];
        assert_eq!(
            hash_varlen(&ten).to_u64s(),
            [
                12811986333282368874,
                13601598673786067780,
                3807788325936413287,
                5511165615113400862,
                11490077061305916457,
            ]
        );
    }

    #[test]
    fn digest_base58_roundtrip_and_canonical() {
        let d = hash_varlen(&[Belt::from_reduced(42)]);
        let b58 = d.to_base58();
        assert_eq!(Digest::from_base58(&b58).expect("valid"), d);
        let padded = format!("1{b58}");
        assert!(Digest::from_base58(&padded).is_err());

        // Maximum canonical Digest (`[PRIME - 1; 5]`) must fit within the 55-char Base58 bound.
        let max_digest = Digest([Belt::from_reduced(PRIME - 1); DIGEST_LEN]);
        let max_b58 = max_digest.to_base58();
        assert!(
            max_b58.len() <= 55,
            "max canonical digest len {} > 55",
            max_b58.len()
        );
        assert_eq!(
            Digest::from_base58(&max_b58).expect("max digest roundtrip"),
            max_digest
        );

        // Oversized Base58 input must fail in O(1) without hitting O(N^2) bs58 decoding.
        let huge = "2".repeat(256 * 1024);
        let t0 = std::time::Instant::now();
        assert!(matches!(
            Digest::from_base58(&huge),
            Err(DigestError::ValueTooLarge)
        ));
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(50),
            "oversized base58 took {:?}",
            t0.elapsed()
        );
    }
}
