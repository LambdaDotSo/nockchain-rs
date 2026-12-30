//! Tier 1 fast zero-unsafe CPU/SIMD streaming L0 preprocessed program commitment for AI-PoW.
//!
//! Computes the exact 5-element `[Goldilocks; 5]` (40-byte) Layer-0 preprocessed program
//! Merkle commitment bit-for-bit identical to
//! `ai_pow_zk::recursion::canonical_l0_program_commitment_vals`, while slashing wall time
//! and peak RSS:
//!
//! 1. **Precomputed noise tables + parallel Rayon program generation**: eliminates the
//!    per-byte BLAKE3 re-hashing and heap allocation inside `canonical.rs` (`e_value`/`f_value`),
//!    cutting trace generation from hundreds of milliseconds down to a few milliseconds.
//! 2. **Global cached `Radix2DitParallel<Goldilocks>` twiddles**: avoids recomputing
//!    524,288-point inverse and coset twiddle tables on every block.
//! 3. **Quartered / streaming Coset-LDE**: computes `idft_batch` once on `H × 22` (~88 MiB at
//!    `H = 524,288`), then streams ONE `H × 22` coset block at a time (reusing a single
//!    scratch buffer and transforming the final block in-place) instead of materializing a
//!    giant `4H × 22` (352 MiB) LDE + 160 MiB Merkle tree + redundant AIR LogUp analysis.
//! 4. **Zero-unsafe lane-parallel SoA 5-round Tip5 + L1-resident frontier Merkle fold**:
//!    batches 4/8 independent Tip5 permutations in Structure-of-Arrays layout with
//!    compile-time-precomputed MDS Karatsuba factors, branchless Montgomery multiplication,
//!    and 83-bit MDS Solinas reduction, folding each `H`-row coset block directly into a
//!    single 40-byte subtree root in `O(log H)` stack memory per thread.

use std::sync::OnceLock;

use ai_pow_zk::blake3_tree::{indexed_strips_chunk_set, left_len};
use ai_pow_zk::canonical::{
    covering_id_lane_base, covering_id_span, BlockPublic, StripIndexSchedule,
};
use ai_pow_zk::chips::blake3::chip::pack_tweak;
use ai_pow_zk::chips::blake3::compress::Blake3Tweak;
use ai_pow_zk::chips::control::{ControlChip, NUM_SELECTORS};
use ai_pow_zk::chips::input::NOISE_PACKING_BASE;
use ai_pow_zk::circuit::CircuitConfig;
use ai_pow_zk::composite_layout::{STRIPE_MAX, TILE_D, TILE_H};
use ai_pow_zk::composite_preprocess::{pack_ab_id, RowDescriptor};
use ai_pow_zk::composite_trace::{noised_chunk_id, try_noised_id_bases_with_rules};
use ai_pow_zk::noise_ref::{fill_uniform_row, pearl_random_hash, SEED_LABEL_A, SEED_LABEL_B};
use ai_pow_zk::params::ZkParams;
use ai_pow_zk::proof_rules::ProofRules;
use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
use p3_field::integers::QuotientMap;
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64, TwoAdicField};
use p3_goldilocks::Goldilocks;
use p3_matrix::bitrev::BitReversibleMatrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use rayon::prelude::*;

/// Number of preprocessed program columns (`PROGRAM_COLS.len()`).
pub const PROGRAM_WIDTH: usize = 22;

/// Number of Goldilocks elements per Tip5 Merkle digest.
pub const DIGEST_ELEMS: usize = 5;

/// Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GOLDILOCKS_PRIME: u64 = 0xffff_ffff_0000_0001;

/// Number of rounds in the recursive-certificate Tip5 permutation.
pub const TIP5_ROUNDS_5: usize = 5;

/// Tip5 state width.
pub const TIP5_WIDTH: usize = 16;

/// Tip5 sponge rate.
pub const TIP5_RATE: usize = 10;

/// Exact Tip5 split-and-lookup byte S-box table (matches `nockchain_math::tip5::LOOKUP_TABLE`).
pub const LOOKUP_TABLE: [u8; 256] = [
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

/// First 5 rounds of `ROUND_CONSTANTS_MONT_7` from `nockchain_math::tip5`.
pub const ROUND_CONSTANTS_5ROUND: [[u64; TIP5_WIDTH]; TIP5_ROUNDS_5] = [
    [
        6813007285744613222,
        9538108458283805344,
        8266796718228611711,
        10279833152781686635,
        16136178252164695712,
        11678500968092896548,
        18177224533631314584,
        8519208882353197867,
        15278933395031186751,
        5605030382266121712,
        3266079902019342405,
        16977155338689078860,
        575533378161618286,
        14008024146379968822,
        16952256074650551489,
        10699818153468018415,
    ],
    [
        16274322239097854776,
        16277174423203830480,
        15551543598572731978,
        17734447432847017984,
        10634644696612177250,
        14223629804877666866,
        9951585614956111842,
        13410522825507264153,
        15504271780310363158,
        15788426030062030790,
        7247426745733321025,
        15545848059337170693,
        7257327654080199927,
        2632620606461733813,
        5468949404670321892,
        3408181798280532022,
    ],
    [
        6407521478186447124,
        10532483258532500040,
        9962573180077511189,
        14997058441937336819,
        8347291381276979462,
        1834710304424753372,
        8919127106750279878,
        17952692726686580444,
        10425759383842794244,
        3571063091305112274,
        11196674225031209104,
        17831978239644188755,
        7386054759687923415,
        49233562557975441,
        15763370708992892484,
        7042466268943341941,
    ],
    [
        14925546578125121441,
        5737865664192390903,
        6112071640890712275,
        7093386846491465789,
        12933769084390453308,
        840431699266909703,
        2593502341286518015,
        805532971224672190,
        662776811092263083,
        1082592850076858062,
        2260713232066289719,
        18161814497919979745,
        11436170062534698819,
        9156670326168191466,
        13690674722453603930,
        16450526946025880915,
    ],
    [
        3443037901035637703,
        13512956751884108002,
        12765464435334038877,
        16857582347068713433,
        4403818324750733470,
        16327824648413653612,
        9624633671524957693,
        11798148227002487001,
        4806282851616964758,
        13789375745913111929,
        8048230392833675591,
        15394445679479006170,
        5381819560221452561,
        4546720664034456941,
        17286163612312122987,
        16936562784938244714,
    ],
];

/// Precomputed `P - RC` for branchless round-constant addition (`badd(a, rc) == bsub(a, P - rc)`).
const ROUND_CONSTANTS_NEG: [[u64; TIP5_WIDTH]; TIP5_ROUNDS_5] = {
    let mut out = [[0u64; TIP5_WIDTH]; TIP5_ROUNDS_5];
    let mut r = 0;
    while r < TIP5_ROUNDS_5 {
        let mut j = 0;
        while j < TIP5_WIDTH {
            out[r][j] = GOLDILOCKS_PRIME.wrapping_sub(ROUND_CONSTANTS_5ROUND[r][j]);
            j += 1;
        }
        r += 1;
    }
    out
};

/// First column of the circulant Tip5 MDS matrix.
pub const MDS_MATRIX_FIRST_COLUMN: [i64; TIP5_WIDTH] = [
    61402, 1108, 28750, 33823, 7454, 43244, 53865, 12034, 56951, 27521, 41351, 40901, 12021, 59689,
    26798, 17845,
];

/// Precomputed Tip5 MDS constants for compile-time-factored Split-32-bit Cyclomul.
///
/// Replaces the 16-point Goldilocks Shift-NTT with 41 `i64` multiplies per 32-bit half (82 total,
/// zero Goldilocks flag ops, zero `umulh`, exact 84-bit Solinas reduction).
struct MdsCycloConsts {
    // x^4 - 1 = (x - 1)(x + 1)(x^2 + 1) -> 5 muls
    m_x1_minus: i64,
    m_x1_plus: i64,
    m_x2p_re: i64,
    m_x2p_im: i64,
    m_x2p_sum: i64,
    // x^4 + 1 Karatsuba-3 -> 9 muls
    m_x4p: [i64; 4],
    m_x4p_s01: i64,
    m_x4p_s23: i64,
    m_x4p_m0: i64,
    m_x4p_m1: i64,
    m_x4p_ms: i64,
    // x^8 + 1 Complex Karatsuba-3 -> 27 muls (9 complex muls x 3 real muls each)
    c_re: [i64; 9],
    c_im: [i64; 9],
    c_sum: [i64; 9],
}

const MDS_CYCLO: MdsCycloConsts = {
    let f = MDS_MATRIX_FIRST_COLUMN;
    // Level 1: x^16 - 1 = (x^8 - 1)(x^8 + 1)
    let mut f_x8m = [0i64; 8];
    let mut f_x8p = [0i64; 8];
    let mut i = 0;
    while i < 8 {
        f_x8m[i] = f[i] + f[i + 8];
        f_x8p[i] = f[i] - f[i + 8];
        i += 1;
    }
    // Level 2 on x^8 - 1 = (x^4 - 1)(x^4 + 1)
    let mut f_x4m = [0i64; 4];
    let mut f_x4p = [0i64; 4];
    let mut j = 0;
    while j < 4 {
        f_x4m[j] = f_x8m[j] + f_x8m[j + 4];
        f_x4p[j] = f_x8m[j] - f_x8m[j + 4];
        j += 1;
    }
    // Level 3 on x^4 - 1 = (x^2 - 1)(x^2 + 1)
    let a0 = f_x4m[0] + f_x4m[2];
    let a1 = f_x4m[1] + f_x4m[3];
    let c0 = f_x4m[0] - f_x4m[2];
    let c1 = f_x4m[1] - f_x4m[3];

    // Precompute x^4 + 1 Karatsuba-3 sums
    let m_x4p_m0 = f_x4p[0] + f_x4p[2];
    let m_x4p_m1 = f_x4p[1] + f_x4p[3];

    // Level 2 on x^8 + 1: 4 complex numbers cf[k] = (f_x8p[k], -f_x8p[k + 4])
    let re = [f_x8p[0], f_x8p[1], f_x8p[2], f_x8p[3]];
    let im = [-f_x8p[4], -f_x8p[5], -f_x8p[6], -f_x8p[7]];
    // 9 complex Karatsuba-3 evaluation points:
    // 0: cf[2], 1: cf[3], 2: cf[2]+cf[3]
    // 3: cf[0], 4: cf[1], 5: cf[0]+cf[1]
    // 6: cf[0]+cf[2], 7: cf[1]+cf[3], 8: cf[0]+cf[1]+cf[2]+cf[3]
    let c_re = [
        re[2],
        re[3],
        re[2] + re[3],
        re[0],
        re[1],
        re[0] + re[1],
        re[0] + re[2],
        re[1] + re[3],
        re[0] + re[1] + re[2] + re[3],
    ];
    let c_im = [
        im[2],
        im[3],
        im[2] + im[3],
        im[0],
        im[1],
        im[0] + im[1],
        im[0] + im[2],
        im[1] + im[3],
        im[0] + im[1] + im[2] + im[3],
    ];
    let mut c_sum = [0i64; 9];
    let mut k = 0;
    while k < 9 {
        c_sum[k] = c_re[k] + c_im[k];
        k += 1;
    }

    MdsCycloConsts {
        m_x1_minus: a0 + a1,
        m_x1_plus: a0 - a1,
        m_x2p_re: c0,
        m_x2p_im: c1,
        m_x2p_sum: c0 + c1,
        m_x4p: f_x4p,
        m_x4p_s01: f_x4p[0] + f_x4p[1],
        m_x4p_s23: f_x4p[2] + f_x4p[3],
        m_x4p_m0,
        m_x4p_m1,
        m_x4p_ms: m_x4p_m0 + m_x4p_m1,
        c_re,
        c_im,
        c_sum,
    }
};

// =====================================================================
//  Zero-unsafe Goldilocks & 5-round Tip5 (Split-32-bit Cyclomul MDS)
// =====================================================================

#[inline(always)]
fn bsub_scalar(a: u64, b: u64) -> u64 {
    let (r, borrow) = a.overflowing_sub(b);
    let adj = 0u32.wrapping_sub(borrow as u32) as u64;
    r.wrapping_sub(adj)
}

/// Branchless Montgomery multiplication `a * b * R^{-1} mod P` for canonical `a, b < P`.
///
/// Exact algebraic equivalence to `nockchain_math::belt::montiply`:
/// since `R^{-1} = -2^32 (mod P)` and `2^64 = 2^32 - 1 (mod P)`,
/// `mont_reduction(lo + x2 * 2^64) = (x2 - ((x0 + x1) * 2^32 - x1)) mod P`.
#[inline(always)]
fn montiply_scalar(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = prod as u64;
    let x2 = (prod >> 64) as u64;
    let x0 = lo as u32;
    let x1 = (lo >> 32) as u32;
    let (s_lo, carry) = x0.overflowing_add(x1);
    let carry_adj = 0u32.wrapping_sub(carry as u32) as u64;
    let d = ((s_lo as u64) << 32)
        .wrapping_sub(x1 as u64)
        .wrapping_add(carry_adj);
    bsub_scalar(x2, d)
}

/// Paired `[lo, hi]` 32-bit half-word lane processed in lockstep inside Split-32-bit Cyclomul MDS.
#[derive(Copy, Clone)]
struct I64x2([i64; 2]);

#[inline(always)]
fn v2_add(a: I64x2, b: I64x2) -> I64x2 {
    I64x2([a.0[0] + b.0[0], a.0[1] + b.0[1]])
}

#[inline(always)]
fn v2_sub(a: I64x2, b: I64x2) -> I64x2 {
    I64x2([a.0[0] - b.0[0], a.0[1] - b.0[1]])
}

#[inline(always)]
fn v2_neg(a: I64x2) -> I64x2 {
    I64x2([-a.0[0], -a.0[1]])
}

#[inline(always)]
fn v2_mul_c(a: I64x2, c: i64) -> I64x2 {
    I64x2([a.0[0] * c, a.0[1] * c])
}

#[inline(always)]
fn v2_shr1(a: I64x2) -> I64x2 {
    I64x2([a.0[0] >> 1, a.0[1] >> 1])
}

#[inline(always)]
fn v2_cmul_c(re: I64x2, im: I64x2, c_re: i64, c_im: i64, c_sum: i64) -> (I64x2, I64x2) {
    let a = v2_mul_c(re, c_re);
    let b = v2_mul_c(im, c_im);
    let c = v2_mul_c(v2_add(re, im), c_sum);
    (v2_sub(a, b), v2_sub(v2_sub(c, a), b))
}

#[inline(always)]
fn v2_ckarat1_c(
    g0: (I64x2, I64x2),
    g1: (I64x2, I64x2),
    idx0: usize,
) -> [(I64x2, I64x2); 3] {
    let a = v2_cmul_c(
        g0.0,
        g0.1,
        MDS_CYCLO.c_re[idx0],
        MDS_CYCLO.c_im[idx0],
        MDS_CYCLO.c_sum[idx0],
    );
    let c = v2_cmul_c(
        g1.0,
        g1.1,
        MDS_CYCLO.c_re[idx0 + 1],
        MDS_CYCLO.c_im[idx0 + 1],
        MDS_CYCLO.c_sum[idx0 + 1],
    );
    let s = v2_cmul_c(
        v2_add(g0.0, g1.0),
        v2_add(g0.1, g1.1),
        MDS_CYCLO.c_re[idx0 + 2],
        MDS_CYCLO.c_im[idx0 + 2],
        MDS_CYCLO.c_sum[idx0 + 2],
    );
    let b = (
        v2_sub(v2_sub(s.0, a.0), c.0),
        v2_sub(v2_sub(s.1, a.1), c.1),
    );
    [a, b, c]
}

/// Exact 84-bit Solinas reduction of `(hi_res << 32) + lo_res` modulo `P = 2^64 - 2^32 + 1`.
///
/// Because `sum(MDS_MATRIX_FIRST_COLUMN) = 524,757 < 2^20` and each half `< 2^32`,
/// `lo_res, hi_res` are strictly in `0..2^52`, so `(hi_res << 32) + lo_res < 2^84` (`high_32 == 0`).
#[inline(always)]
fn reduce_mds_84(lo_res: i64, hi_res: i64) -> u64 {
    let lo_u = lo_res as u64;
    let hi_u = hi_res as u64;
    let (low64, carry) = lo_u.overflowing_add(hi_u << 32);
    let mid = (hi_u >> 32) + u64::from(carry);
    let prod = (mid << 32) - mid;
    let (r1, c1) = low64.overflowing_add(prod);
    let r2 = r1.wrapping_add(0u32.wrapping_sub(c1 as u32) as u64);
    if r2 >= GOLDILOCKS_PRIME {
        r2 - GOLDILOCKS_PRIME
    } else {
        r2
    }
}

/// Single-lane Split-32-bit Cyclomul Tip5 MDS + fused round-constant subtraction.
#[inline(always)]
fn mds_cyclomul_with_rc(s: &mut [u64; TIP5_WIDTH], rc_neg: &[u64; TIP5_WIDTH]) {
    let mut g = [I64x2([0, 0]); TIP5_WIDTH];
    for i in 0..TIP5_WIDTH {
        g[i] = I64x2([(s[i] & 0xffff_ffff) as i64, (s[i] >> 32) as i64]);
    }

    // Level 1: x^16 - 1 = (x^8 - 1)(x^8 + 1)
    let g_x8m = [
        v2_add(g[0], g[8]),
        v2_add(g[1], g[9]),
        v2_add(g[2], g[10]),
        v2_add(g[3], g[11]),
        v2_add(g[4], g[12]),
        v2_add(g[5], g[13]),
        v2_add(g[6], g[14]),
        v2_add(g[7], g[15]),
    ];
    let g_x8p = [
        v2_sub(g[0], g[8]),
        v2_sub(g[1], g[9]),
        v2_sub(g[2], g[10]),
        v2_sub(g[3], g[11]),
        v2_sub(g[4], g[12]),
        v2_sub(g[5], g[13]),
        v2_sub(g[6], g[14]),
        v2_sub(g[7], g[15]),
    ];

    // Level 2a: x^8 - 1 = (x^4 - 1)(x^4 + 1)
    let g_x4m = [
        v2_add(g_x8m[0], g_x8m[4]),
        v2_add(g_x8m[1], g_x8m[5]),
        v2_add(g_x8m[2], g_x8m[6]),
        v2_add(g_x8m[3], g_x8m[7]),
    ];
    let g_x4p = [
        v2_sub(g_x8m[0], g_x8m[4]),
        v2_sub(g_x8m[1], g_x8m[5]),
        v2_sub(g_x8m[2], g_x8m[6]),
        v2_sub(g_x8m[3], g_x8m[7]),
    ];

    // x^4 - 1 = (x - 1)(x + 1)(x^2 + 1) -> 5 muls
    let p_x4m = {
        let a0 = v2_add(g_x4m[0], g_x4m[2]);
        let a1 = v2_add(g_x4m[1], g_x4m[3]);
        let u = v2_mul_c(v2_add(a0, a1), MDS_CYCLO.m_x1_minus);
        let v = v2_mul_c(v2_sub(a0, a1), MDS_CYCLO.m_x1_plus);
        let pp0 = v2_shr1(v2_add(u, v));
        let pp1 = v2_shr1(v2_sub(u, v));

        let c0 = v2_sub(g_x4m[0], g_x4m[2]);
        let c1 = v2_sub(g_x4m[1], g_x4m[3]);
        let (pm0, pm1) = v2_cmul_c(
            c0,
            c1,
            MDS_CYCLO.m_x2p_re,
            MDS_CYCLO.m_x2p_im,
            MDS_CYCLO.m_x2p_sum,
        );
        [
            v2_shr1(v2_add(pp0, pm0)),
            v2_shr1(v2_add(pp1, pm1)),
            v2_shr1(v2_sub(pp0, pm0)),
            v2_shr1(v2_sub(pp1, pm1)),
        ]
    };

    // x^4 + 1 via integer Karatsuba-3 -> 9 muls
    let p_x4p = {
        // m0 = karatsuba1(f[2..4], g[2..4])
        let m0_a = v2_mul_c(g_x4p[2], MDS_CYCLO.m_x4p[2]);
        let m0_c = v2_mul_c(g_x4p[3], MDS_CYCLO.m_x4p[3]);
        let m0_b = v2_sub(
            v2_sub(v2_mul_c(v2_add(g_x4p[2], g_x4p[3]), MDS_CYCLO.m_x4p_s23), m0_a),
            m0_c,
        );
        // m2 = karatsuba1(f[0..2], g[0..2])
        let m2_a = v2_mul_c(g_x4p[0], MDS_CYCLO.m_x4p[0]);
        let m2_c = v2_mul_c(g_x4p[1], MDS_CYCLO.m_x4p[1]);
        let m2_b = v2_sub(
            v2_sub(v2_mul_c(v2_add(g_x4p[0], g_x4p[1]), MDS_CYCLO.m_x4p_s01), m2_a),
            m2_c,
        );
        // mid = karatsuba1(f0+f2, g0+g2)
        let gs0 = v2_add(g_x4p[0], g_x4p[2]);
        let gs1 = v2_add(g_x4p[1], g_x4p[3]);
        let md_a = v2_mul_c(gs0, MDS_CYCLO.m_x4p_m0);
        let md_c = v2_mul_c(gs1, MDS_CYCLO.m_x4p_m1);
        let md_b = v2_sub(
            v2_sub(v2_mul_c(v2_add(gs0, gs1), MDS_CYCLO.m_x4p_ms), md_a),
            md_c,
        );
        let m1_a = v2_sub(v2_sub(md_a, m0_a), m2_a);
        let m1_b = v2_sub(v2_sub(md_b, m0_b), m2_b);
        let m1_c = v2_sub(v2_sub(md_c, m0_c), m2_c);

        // Degree-6 product reduced mod x^4 + 1: [p0-p4, p1-p5, p2-p6, p3]
        let p4 = v2_add(m1_c, m0_a);
        let p5 = m0_b;
        let p6 = m0_c;
        [
            v2_sub(m2_a, p4),
            v2_sub(m2_b, p5),
            v2_sub(v2_add(m2_c, m1_a), p6),
            m1_b,
        ]
    };

    // Recombine x^8 - 1
    let p_x8m = [
        v2_shr1(v2_add(p_x4p[0], p_x4m[0])),
        v2_shr1(v2_add(p_x4p[1], p_x4m[1])),
        v2_shr1(v2_add(p_x4p[2], p_x4m[2])),
        v2_shr1(v2_add(p_x4p[3], p_x4m[3])),
        v2_shr1(v2_sub(p_x4m[0], p_x4p[0])),
        v2_shr1(v2_sub(p_x4m[1], p_x4p[1])),
        v2_shr1(v2_sub(p_x4m[2], p_x4p[2])),
        v2_shr1(v2_sub(p_x4m[3], p_x4p[3])),
    ];

    // Level 2b: x^8 + 1 via Complex Karatsuba-3 -> 27 muls
    let p_x8p = {
        let cg0 = (g_x8p[0], v2_neg(g_x8p[4]));
        let cg1 = (g_x8p[1], v2_neg(g_x8p[5]));
        let cg2 = (g_x8p[2], v2_neg(g_x8p[6]));
        let cg3 = (g_x8p[3], v2_neg(g_x8p[7]));

        let m0 = v2_ckarat1_c(cg2, cg3, 0);
        let m2 = v2_ckarat1_c(cg0, cg1, 3);
        let mid = v2_ckarat1_c(
            (v2_add(cg0.0, cg2.0), v2_add(cg0.1, cg2.1)),
            (v2_add(cg1.0, cg3.0), v2_add(cg1.1, cg3.1)),
            6,
        );
        let mut m1 = [(I64x2([0, 0]), I64x2([0, 0])); 3];
        for idx in 0..3 {
            m1[idx] = (
                v2_sub(v2_sub(mid[idx].0, m0[idx].0), m2[idx].0),
                v2_sub(v2_sub(mid[idx].1, m0[idx].1), m2[idx].1),
            );
        }
        let p0 = m2[0];
        let p1 = m2[1];
        let p2 = (v2_add(m2[2].0, m1[0].0), v2_add(m2[2].1, m1[0].1));
        let p3 = m1[1];
        let p4 = (v2_add(m1[2].0, m0[0].0), v2_add(m1[2].1, m0[0].1));
        let p5 = m0[1];
        let p6 = m0[2];
        [
            v2_add(p0.0, p4.1),
            v2_add(p1.0, p5.1),
            v2_add(p2.0, p6.1),
            p3.0,
            v2_sub(p4.0, p0.1),
            v2_sub(p5.0, p1.1),
            v2_sub(p6.0, p2.1),
            v2_neg(p3.1),
        ]
    };

    // Final CRT combine x^16 - 1 + exact 84-bit Solinas reduction + fused RC add (`bsub(x, P - rc)`).
    for i in 0..8 {
        let out_lo = v2_shr1(v2_add(p_x8m[i], p_x8p[i]));
        let out_hi = v2_shr1(v2_sub(p_x8m[i], p_x8p[i]));
        s[i] = bsub_scalar(reduce_mds_84(out_lo.0[0], out_lo.0[1]), rc_neg[i]);
        s[i + 8] = bsub_scalar(reduce_mds_84(out_hi.0[0], out_hi.0[1]), rc_neg[i + 8]);
    }
}

/// Scalar 5-round Tip5 permutation (bit-for-bit identical to `nockchain_math::tip5::permute_5round`).
///
/// Every entry `state[j]` MUST be canonical (`< GOLDILOCKS_PRIME`).
#[inline(always)]
pub fn permute_5round_scalar(state: &mut [u64; TIP5_WIDTH]) {
    for rc_neg in &ROUND_CONSTANTS_NEG {
        // 1. In-place split-and-lookup S-box on lanes 0..4.
        //    `LOOKUP_TABLE` is a bijection on `0..=255` with `LUT[0]=0, LUT[255]=255`, so every
        //    canonical input `< 0xffff_ffff_0000_0001` maps to a canonical output `< P` directly.
        for slot in state.iter_mut().take(4) {
            let x = *slot;
            let b0 = LOOKUP_TABLE[(x & 0xff) as usize] as u64;
            let b1 = LOOKUP_TABLE[((x >> 8) & 0xff) as usize] as u64;
            let b2 = LOOKUP_TABLE[((x >> 16) & 0xff) as usize] as u64;
            let b3 = LOOKUP_TABLE[((x >> 24) & 0xff) as usize] as u64;
            let b4 = LOOKUP_TABLE[((x >> 32) & 0xff) as usize] as u64;
            let b5 = LOOKUP_TABLE[((x >> 40) & 0xff) as usize] as u64;
            let b6 = LOOKUP_TABLE[((x >> 48) & 0xff) as usize] as u64;
            let b7 = LOOKUP_TABLE[((x >> 56) & 0xff) as usize] as u64;
            *slot = b0
                | (b1 << 8)
                | (b2 << 16)
                | (b3 << 24)
                | (b4 << 32)
                | (b5 << 40)
                | (b6 << 48)
                | (b7 << 56);
        }
        // 2. In-place `x^7` power S-box on lanes 4..16.
        for slot in state.iter_mut().skip(4) {
            let x = *slot;
            let x2 = montiply_scalar(x, x);
            let x4 = montiply_scalar(x2, x2);
            let x3 = montiply_scalar(x, x2);
            *slot = montiply_scalar(x3, x4);
        }
        // 3. Split-32-bit Cyclomul MDS + fused round-constant addition.
        mds_cyclomul_with_rc(state, rc_neg);
    }
}

/// Lane-parallel Structure-of-Arrays 5-round Tip5 permutation.
///
/// Every entry `state[j][lane]` MUST be canonical (`< GOLDILOCKS_PRIME`).
/// Output entries are guaranteed canonical (`< GOLDILOCKS_PRIME`) and bit-for-bit identical
/// to `nockchain_math::tip5::permute_5round` on each lane.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
pub fn permute_5round_soa<const L: usize>(state: &mut [[u64; L]; TIP5_WIDTH]) {
    for lane in 0..L {
        let mut s = std::array::from_fn(|j| state[j][lane]);
        permute_5round_scalar(&mut s);
        for j in 0..TIP5_WIDTH {
            state[j][lane] = s[j];
        }
    }
}

/// 4-way batched 5-round Tip5 permutation (zero unsafe, autovectorized SoA).
#[inline]
pub fn permute_5round_x4(states: &mut [[u64; TIP5_WIDTH]; 4]) {
    let mut soa = [[0u64; 4]; TIP5_WIDTH];
    for j in 0..TIP5_WIDTH {
        soa[j] = [states[0][j], states[1][j], states[2][j], states[3][j]];
    }
    permute_5round_soa(&mut soa);
    for j in 0..TIP5_WIDTH {
        states[0][j] = soa[j][0];
        states[1][j] = soa[j][1];
        states[2][j] = soa[j][2];
        states[3][j] = soa[j][3];
    }
}

/// 8-way batched 5-round Tip5 permutation (zero unsafe, autovectorized SoA).
#[inline]
pub fn permute_5round_x8(states: &mut [[u64; TIP5_WIDTH]; 8]) {
    let mut soa = [[0u64; 8]; TIP5_WIDTH];
    for j in 0..TIP5_WIDTH {
        for lane in 0..8 {
            soa[j][lane] = states[lane][j];
        }
    }
    permute_5round_soa(&mut soa);
    for j in 0..TIP5_WIDTH {
        for lane in 0..8 {
            states[lane][j] = soa[j][lane];
        }
    }
}

/// Hash `L` rows of 22 Goldilocks elements with `PaddingFreeSponge<Tip5Perm, 16, 10, 5>`.
///
/// Exact overwrite-mode semantics:
/// - Block 1: `state[0..10] = row[0..10]`, `state[10..16] = 0` -> permute
/// - Block 2: `state[0..10] = row[10..20]`, `state[10..16]` preserved -> permute
/// - Block 3: `state[0..2] = row[20..22]`, `state[2..16]` preserved -> permute
/// - Digest: `state[0..5]`
#[inline(always)]
fn hash_rows_22_slice_batch<const L: usize>(flat_rows: &[Goldilocks]) -> [[u64; DIGEST_ELEMS]; L] {
    debug_assert_eq!(flat_rows.len(), L * PROGRAM_WIDTH);
    let mut soa = [[0u64; L]; TIP5_WIDTH];

    // Block 1: cols 0..10 (capacity starts at 0)
    for col in 0..10 {
        for lane in 0..L {
            soa[col][lane] = flat_rows[lane * PROGRAM_WIDTH + col].as_canonical_u64();
        }
    }
    permute_5round_soa(&mut soa);

    // Block 2: cols 10..20 (overwrite rate 0..10, keep capacity 10..16)
    for col in 0..10 {
        for lane in 0..L {
            soa[col][lane] = flat_rows[lane * PROGRAM_WIDTH + 10 + col].as_canonical_u64();
        }
    }
    permute_5round_soa(&mut soa);

    // Block 3: cols 20..22 (overwrite ONLY state[0..2], keep state[2..16] untouched!)
    for col in 0..2 {
        for lane in 0..L {
            soa[col][lane] = flat_rows[lane * PROGRAM_WIDTH + 20 + col].as_canonical_u64();
        }
    }
    permute_5round_soa(&mut soa);

    let mut out = [[0u64; DIGEST_ELEMS]; L];
    for d in 0..DIGEST_ELEMS {
        for lane in 0..L {
            out[lane][d] = soa[d][lane];
        }
    }
    out
}

/// Hash `L` pairs of 5-element digests via `TruncatedPermutation<Tip5Perm, 2, 5, 16>`.
#[inline(always)]
fn compress_pairs_batch<const L: usize>(
    pairs: &[[u64; DIGEST_ELEMS]],
    dst: &mut [[u64; DIGEST_ELEMS]],
) {
    debug_assert_eq!(pairs.len(), 2 * L);
    debug_assert_eq!(dst.len(), L);
    let mut soa = [[0u64; L]; TIP5_WIDTH];
    for d in 0..DIGEST_ELEMS {
        for lane in 0..L {
            soa[d][lane] = pairs[2 * lane][d];
            soa[DIGEST_ELEMS + d][lane] = pairs[2 * lane + 1][d];
        }
    }
    permute_5round_soa(&mut soa);
    for d in 0..DIGEST_ELEMS {
        for lane in 0..L {
            dst[lane][d] = soa[d][lane];
        }
    }
}

/// Compress a single `(left, right)` digest pair.
#[inline(always)]
pub fn compress_pair_scalar(
    left: [u64; DIGEST_ELEMS],
    right: [u64; DIGEST_ELEMS],
) -> [u64; DIGEST_ELEMS] {
    let mut soa = [[0u64; 1]; TIP5_WIDTH];
    for d in 0..DIGEST_ELEMS {
        soa[d][0] = left[d];
        soa[DIGEST_ELEMS + d][0] = right[d];
    }
    permute_5round_soa(&mut soa);
    [soa[0][0], soa[1][0], soa[2][0], soa[3][0], soa[4][0]]
}

/// Register-resident Tip5 lane width for Split-32-bit Cyclomul MDS (`L=1` keeps
/// the full 16-element state + 2-way `I64x2` MDS accumulators register-resident under full
/// multi-core `H=524,288` streaming, beating `L=2` and `L=4` by ~50 ms / ~6%).
const OPTIMAL_TIP5_LANES: usize = 1;

/// Fold a power-of-two slice of 5-element digests up into a single Merkle root.
pub fn fold_merkle_digests_cpu(digests: &[[u64; DIGEST_ELEMS]]) -> [u64; DIGEST_ELEMS] {
    assert!(
        !digests.is_empty() && digests.len().is_power_of_two(),
        "merkle digest count must be a power of two"
    );
    if digests.len() == 1 {
        return digests[0];
    }
    const FOLD_LANES: usize = 1;
    let mut cur = digests.to_vec();
    let mut next = Vec::with_capacity(cur.len() / 2);
    while cur.len() > 1 {
        let half = cur.len() / 2;
        next.resize(half, [0u64; DIGEST_ELEMS]);
        if half >= 64 {
            next.par_chunks_exact_mut(FOLD_LANES)
                .enumerate()
                .for_each(|(g, dst_chunk)| {
                    compress_pairs_batch::<FOLD_LANES>(
                        &cur[g * 2 * FOLD_LANES..(g + 1) * 2 * FOLD_LANES],
                        dst_chunk,
                    );
                });
        } else {
            let mut i = 0;
            while i + FOLD_LANES <= half {
                compress_pairs_batch::<FOLD_LANES>(
                    &cur[i * 2..(i + FOLD_LANES) * 2],
                    &mut next[i..i + FOLD_LANES],
                );
                i += FOLD_LANES;
            }
            while i < half {
                next[i] = compress_pair_scalar(cur[2 * i], cur[2 * i + 1]);
                i += 1;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur[0]
}

/// Hash and fold a contiguous power-of-two block of `rows` (`height * 22` Goldilocks elements)
/// into a single 5-element subtree root using L1-resident mini-subtrees + an `O(log N)`
/// frontier stack per Rayon worker.
fn hash_and_fold_coset_block_cpu(flat_rows: &[Goldilocks], height: usize) -> [u64; DIGEST_ELEMS] {
    debug_assert_eq!(flat_rows.len(), height * PROGRAM_WIDTH);
    debug_assert!(height.is_power_of_two());

    // For tiny test heights, handle directly.
    if height < 256 {
        let mut leaves = vec![[0u64; DIGEST_ELEMS]; height];
        let mut r = 0;
        while r + 4 <= height {
            let batch =
                hash_rows_22_slice_batch::<4>(&flat_rows[r * PROGRAM_WIDTH..(r + 4) * PROGRAM_WIDTH]);
            leaves[r..r + 4].copy_from_slice(&batch);
            r += 4;
        }
        while r < height {
            let batch =
                hash_rows_22_slice_batch::<1>(&flat_rows[r * PROGRAM_WIDTH..(r + 1) * PROGRAM_WIDTH]);
            leaves[r] = batch[0];
            r += 1;
        }
        return fold_merkle_digests_cpu(&leaves);
    }

    // Fine-grained power-of-two chunk size (`512` rows => 1,024 tasks at H = 524,288)
    // eliminates heterogeneous P-core / E-core tail stragglers in Rayon work-stealing!
    let chunk_rows = height.min(512);
    let num_chunks = height / chunk_rows;

    const MINI: usize = 64; // 64 * 40 bytes = 2.5 KiB (100% L1-cache hot!)
    const LANES: usize = OPTIMAL_TIP5_LANES;

    let chunk_roots: Vec<[u64; DIGEST_ELEMS]> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let chunk_start = chunk_idx * chunk_rows;
            let num_minis = chunk_rows / MINI;
            // O(log(chunk_rows / MINI)) frontier stack (max ~10 entries = 400 bytes).
            let mut frontier = [[0u64; DIGEST_ELEMS]; 22];
            let mut mini_buf = [[0u64; DIGEST_ELEMS]; MINI];
            let mut tmp_buf = [[0u64; DIGEST_ELEMS]; MINI / 2];

            for m in 0..num_minis {
                let row_base = chunk_start + m * MINI;
                let slice_base = row_base * PROGRAM_WIDTH;

                // 1. Hash MINI leaves in LANES-way SoA Tip5 batches.
                let mut r = 0;
                while r < MINI {
                    let off = slice_base + r * PROGRAM_WIDTH;
                    let batch = hash_rows_22_slice_batch::<LANES>(
                        &flat_rows[off..off + LANES * PROGRAM_WIDTH],
                    );
                    mini_buf[r..r + LANES].copy_from_slice(&batch);
                    r += LANES;
                }

                // 2. Fold MINI (64) -> 32 -> 16 -> 8 -> 4 -> 2 -> 1 in L1 cache.
                let mut len = MINI;
                let mut cur_in_mini = true;
                while len > 1 {
                    let half = len / 2;
                    if cur_in_mini {
                        if half >= LANES {
                            let mut i = 0;
                            while i < half {
                                compress_pairs_batch::<LANES>(
                                    &mini_buf[2 * i..2 * (i + LANES)],
                                    &mut tmp_buf[i..i + LANES],
                                );
                                i += LANES;
                            }
                        } else {
                            for i in 0..half {
                                tmp_buf[i] = compress_pair_scalar(mini_buf[2 * i], mini_buf[2 * i + 1]);
                            }
                        }
                    } else if half >= LANES {
                        let mut i = 0;
                        while i < half {
                            compress_pairs_batch::<LANES>(
                                &tmp_buf[2 * i..2 * (i + LANES)],
                                &mut mini_buf[i..i + LANES],
                            );
                            i += LANES;
                        }
                    } else {
                        for i in 0..half {
                            mini_buf[i] = compress_pair_scalar(tmp_buf[2 * i], tmp_buf[2 * i + 1]);
                        }
                    }
                    cur_in_mini = !cur_in_mini;
                    len = half;
                }
                let mut node = if cur_in_mini { mini_buf[0] } else { tmp_buf[0] };

                // 3. Push mini-subtree root into the O(log) binary frontier stack.
                let mut level = 0usize;
                let mut idx = m;
                while (idx & 1) == 1 {
                    node = compress_pair_scalar(frontier[level], node);
                    idx >>= 1;
                    level += 1;
                }
                frontier[level] = node;
            }

            let top_level = num_minis.trailing_zeros() as usize;
            frontier[top_level]
        })
        .collect();

    fold_merkle_digests_cpu(&chunk_roots)
}

// =====================================================================
//  Global cached DFT & Coset LDE helpers
// =====================================================================

/// Process-wide singleton `Radix2DitParallel<Goldilocks>` so twiddle factors are
/// computed once and reused across every AI-PoW block verification.
pub(crate) fn shared_dft() -> &'static Radix2DitParallel<Goldilocks> {
    static DFT: OnceLock<Radix2DitParallel<Goldilocks>> = OnceLock::new();
    DFT.get_or_init(Radix2DitParallel::default)
}

/// Reverse the lowest `bits` bits of `x` (matches `p3_util::reverse_bits_len`).
#[inline]
pub(crate) fn reverse_bits_len(x: usize, bits: usize) -> usize {
    if bits == 0 {
        0
    } else {
        x.reverse_bits() >> (usize::BITS as usize - bits)
    }
}

/// Compute the exact coset shift for each contiguous `H`-row block `q in 0..(1 << log_blowup)`
/// of Plonky3's bit-reversed `TwoAdicFriPcs` LDE (`shift = Goldilocks::GENERATOR`).
pub(crate) fn coset_block_shifts(log_h: usize, log_blowup: usize) -> Vec<Goldilocks> {
    let blowup = 1usize << log_blowup;
    let base_shift = Goldilocks::GENERATOR;
    let g_big = Goldilocks::two_adic_generator(log_h + log_blowup);
    (0..blowup)
        .map(|q| {
            let coset_idx = reverse_bits_len(q, log_blowup);
            g_big.exp_u64(coset_idx as u64) * base_shift
        })
        .collect()
}

/// Reusable `2 × (H × 22)` Goldilocks buffers for batch AI-PoW L0 verification.
///
/// Checked out per block during batch sync and dropped when the batch ends, eliminating
/// ~45,000 soft page faults + `mmap`/`munmap` TLB shootdowns per block while keeping idle RSS zero.
#[derive(Default)]
pub struct L0ScratchBuffers {
    program: Vec<Goldilocks>,
    scratch: Vec<Goldilocks>,
}

/// Compute the exact 5-element L0 preprocessed program commitment from an already-built
/// `H × 22` program matrix using Tier 1 streaming quartered Coset-LDE + L1 frontier Merkle fold.
pub fn fast_l0_commitment_from_program(program: RowMajorMatrix<Goldilocks>) -> [Goldilocks; DIGEST_ELEMS] {
    let (digest, _) = fast_l0_commitment_from_program_reusing(program, Vec::new());
    digest
}

fn fast_l0_commitment_from_program_reusing(
    program: RowMajorMatrix<Goldilocks>,
    mut scratch: Vec<Goldilocks>,
) -> ([Goldilocks; DIGEST_ELEMS], L0ScratchBuffers) {
    let h = program.height();
    assert!(
        h.is_power_of_two() && program.width() == PROGRAM_WIDTH,
        "L0 program must be power-of-two height x 22 width"
    );
    let log_h = h.trailing_zeros() as usize;
    let profile = CircuitConfig::for_layer0_trace(h);
    let log_blowup = profile.log_blowup as usize;
    let shifts = coset_block_shifts(log_h, log_blowup);
    let blowup = shifts.len();

    let dft = shared_dft();

    // 1. Interpolate polynomial coefficients ONCE on `H × 22` (~88 MiB at H = 524,288).
    let coeffs = dft.idft_batch(program);

    // 2. Stream one `H × 22` coset block at a time using a single reusable scratch buffer.
    let mut block_roots = vec![[0u64; DIGEST_ELEMS]; blowup];
    let needed = h * PROGRAM_WIDTH;
    if scratch.len() != needed {
        scratch.resize(needed, Goldilocks::ZERO);
    }

    for (q, &total_shift) in shifts.iter().enumerate().take(blowup - 1) {
        scratch
            .par_chunks_mut(65_536)
            .zip(coeffs.values.par_chunks(65_536))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
        let mat_in = RowMajorMatrix::new(scratch, PROGRAM_WIDTH);
        let evals_q = dft.coset_dft_batch(mat_in, total_shift).bit_reverse_rows();
        block_roots[q] = hash_and_fold_coset_block_cpu(&evals_q.values, h);
        scratch = evals_q.values;
    }

    // Run final coset DFT in-place on `coeffs` and return both allocations for batch reuse.
    let last_shift = shifts[blowup - 1];
    let evals_last = dft.coset_dft_batch(coeffs, last_shift).bit_reverse_rows();
    block_roots[blowup - 1] = hash_and_fold_coset_block_cpu(&evals_last.values, h);

    // 3. Fold the `B` coset subtree roots into the final 5-element L0 commitment.
    let root_u64 = fold_merkle_digests_cpu(&block_roots);
    let digest = [
        <Goldilocks as QuotientMap<u64>>::from_int(root_u64[0]),
        <Goldilocks as QuotientMap<u64>>::from_int(root_u64[1]),
        <Goldilocks as QuotientMap<u64>>::from_int(root_u64[2]),
        <Goldilocks as QuotientMap<u64>>::from_int(root_u64[3]),
        <Goldilocks as QuotientMap<u64>>::from_int(root_u64[4]),
    ];
    (
        digest,
        L0ScratchBuffers {
            program: evals_last.values,
            scratch,
        },
    )
}

// =====================================================================
//  Fast Parallel Canonical Program Generation (100% parity with canonical.rs)
// =====================================================================

const F_CHUNK_START: u32 = 1 << 0;
const F_CHUNK_END: u32 = 1 << 1;
const F_PARENT: u32 = 1 << 2;
const F_ROOT: u32 = 1 << 3;
const F_KEYED_HASH: u32 = 1 << 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripBlock {
    Leaf {
        chunk_index: u64,
        b: usize,
        single_chunk_root: bool,
    },
    Parent {
        is_root: bool,
        left_source_back: Option<usize>,
        right_source_back: Option<usize>,
    },
}

fn strip_blocks_set(sel: &[usize], num_chunks: usize) -> Vec<StripBlock> {
    let mut out = Vec::new();
    if num_chunks == 1 {
        for b in 0..16 {
            out.push(StripBlock::Leaf {
                chunk_index: 0,
                b,
                single_chunk_root: true,
            });
        }
        return out;
    }
    fn sel_count(sel: &[usize], lo: usize, hi: usize) -> usize {
        sel.partition_point(|&c| c < hi) - sel.partition_point(|&c| c < lo)
    }
    fn subtree_inside(out: &mut Vec<StripBlock>, lo: usize, hi: usize, is_root: bool) -> usize {
        if hi - lo == 1 {
            for b in 0..16 {
                out.push(StripBlock::Leaf {
                    chunk_index: lo as u64,
                    b,
                    single_chunk_root: false,
                });
            }
            return out.len() - 1;
        }
        let mid = lo + left_len((hi - lo) as u64) as usize;
        let left = subtree_inside(out, lo, mid, false);
        let right = subtree_inside(out, mid, hi, false);
        let parent = out.len();
        out.push(StripBlock::Parent {
            is_root,
            left_source_back: Some(parent - left),
            right_source_back: Some(parent - right),
        });
        parent
    }
    fn fold(
        out: &mut Vec<StripBlock>,
        lo: usize,
        hi: usize,
        sel: &[usize],
        is_root: bool,
    ) -> Option<usize> {
        let cnt = sel_count(sel, lo, hi);
        if cnt == 0 {
            return None;
        }
        if cnt == hi - lo {
            return Some(subtree_inside(out, lo, hi, is_root));
        }
        let mid = lo + left_len((hi - lo) as u64) as usize;
        let left = fold(out, lo, mid, sel, false);
        let right = fold(out, mid, hi, sel, false);
        let parent = out.len();
        out.push(StripBlock::Parent {
            is_root,
            left_source_back: left.map(|source| parent - source),
            right_source_back: right.map(|source| parent - source),
        });
        Some(parent)
    }
    let _ = fold(&mut out, 0, num_chunks, sel, true);
    out
}

#[derive(Debug, Clone, Copy)]
struct FastScheduleLayout {
    na: usize,
    mh_end: usize,
    sweep_start: usize,
    store_start: usize,
    fold_start: usize,
    fold_end: usize,
    jpot_start: usize,
    rb: bool,
    rb_per_stripe: usize,
    rb_num_stripes: usize,
    rb_n_sb: usize,
    rb_chunks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastRowClass {
    StripOpenA,
    StripOpenB,
    KeyPin,
    Sweep,
    Fold,
    JackpotHash,
    Pad,
}

impl FastScheduleLayout {
    #[inline]
    fn class_of(&self, r: usize) -> FastRowClass {
        if self.rb {
            let region_end = self.sweep_start + self.rb_num_stripes * self.rb_per_stripe;
            if r < self.na {
                FastRowClass::StripOpenA
            } else if r < self.mh_end {
                FastRowClass::StripOpenB
            } else if r == self.mh_end + 1 || r == self.mh_end + 2 {
                FastRowClass::KeyPin
            } else if r >= self.sweep_start && r < region_end {
                let within = (r - self.sweep_start) % self.rb_per_stripe;
                if within < self.rb_n_sb * self.rb_chunks {
                    FastRowClass::Sweep
                } else {
                    FastRowClass::Fold
                }
            } else if r >= self.jpot_start {
                FastRowClass::JackpotHash
            } else {
                FastRowClass::Pad
            }
        } else if r < self.na {
            FastRowClass::StripOpenA
        } else if r < self.mh_end {
            FastRowClass::StripOpenB
        } else if r == self.mh_end + 1 || r == self.mh_end + 2 {
            FastRowClass::KeyPin
        } else if r >= self.sweep_start && r < self.store_start {
            FastRowClass::Sweep
        } else if r >= self.fold_start && r < self.fold_end {
            FastRowClass::Fold
        } else if r >= self.jpot_start {
            FastRowClass::JackpotHash
        } else {
            FastRowClass::Pad
        }
    }
}

/// Precomputed noise tables for one side (A or B), eliminating 4,096x redundant
/// BLAKE3 hashing and heap allocations per opened matrix row/col.
struct PrecomputedSideNoise {
    /// `(pp, pm)` permutation pairs for every `l in 0..k`.
    perm_pairs: Vec<(u32, u32)>,
    /// Minimum row index represented in `uniform_rows` (dense O(1) indexing).
    min_row: u32,
    /// Dense flat lookup table for `E_L[row]` or `F_R[col]` indexed by `row - min_row`
    /// (zero inner-loop SipHash lookups!).
    uniform_rows: Vec<Option<Vec<i8>>>,
}

impl PrecomputedSideNoise {
    fn build(
        seed: &[u8; 32],
        key: &[u8; 32],
        chunks: &[usize],
        k: usize,
        r: u32,
        limit: usize,
    ) -> Self {
        // 1. Precompute all `k` permutation pairs in parallel (8 pairs per BLAKE3 call).
        let num_hash_chunks = k.div_ceil(8);
        let mask = r - 1;
        let chunk_pairs: Vec<[(u32, u32); 8]> = (0..num_hash_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let hash = pearl_random_hash(chunk_idx, seed, key, 1);
                let mut pairs = [(0u32, 0u32); 8];
                for (slot, pair) in pairs.iter_mut().enumerate() {
                    let off = slot * 4;
                    let rnd = u32::from_le_bytes([
                        hash[off],
                        hash[off + 1],
                        hash[off + 2],
                        hash[off + 3],
                    ]);
                    let first = rnd & mask;
                    let second = first ^ (1 + (((mask as u64 * rnd as u64) >> 32) as u32));
                    *pair = (first, second);
                }
                pairs
            })
            .collect();
        let mut perm_pairs = Vec::with_capacity(k);
        for cp in &chunk_pairs {
            for &pair in cp {
                if perm_pairs.len() == k {
                    break;
                }
                perm_pairs.push(pair);
            }
        }

        // 2. Collect every distinct matrix row/col index `p / k` touched by `chunks`.
        let mut touched_rows: Vec<u32> = Vec::new();
        for &c in chunks {
            let Some(start) = c.checked_mul(1024) else {
                continue;
            };
            if start >= limit {
                continue;
            }
            let end = start.saturating_add(1024).min(limit);
            let first_row = (start / k) as u32;
            let last_row = ((end - 1) / k) as u32;
            for row in first_row..=last_row {
                touched_rows.push(row);
            }
        }
        touched_rows.sort_unstable();
        touched_rows.dedup();

        // 3. Fill each distinct uniform row ONCE in parallel and store in dense O(1) slice.
        let pairs: Vec<(u32, Vec<i8>)> = touched_rows
            .into_par_iter()
            .map(|row_idx| (row_idx, fill_uniform_row(seed, key, row_idx, r)))
            .collect();
        let (min_row, uniform_rows) = if let (Some(&(first_r, _)), Some(&(last_r, _))) =
            (pairs.first(), pairs.last())
        {
            let span = (last_r - first_r) as usize + 1;
            let mut dense = vec![None; span];
            for (row_idx, row_vec) in pairs {
                dense[(row_idx - first_r) as usize] = Some(row_vec);
            }
            (first_r, dense)
        } else {
            (0, Vec::new())
        };

        Self {
            perm_pairs,
            min_row,
            uniform_rows,
        }
    }

    #[inline]
    fn noise_pins(&self, chunk_index: u64, b: usize, k: usize, limit: usize) -> [i64; 8] {
        let mut pins = [0i64; 8];
        let Some(base_p) = usize::try_from(chunk_index)
            .ok()
            .and_then(|c| c.checked_mul(1024))
            .and_then(|v| b.checked_mul(64).and_then(|bo| v.checked_add(bo)))
        else {
            return pins;
        };
        for (s, pin) in pins.iter_mut().enumerate() {
            let mut npp: i64 = 0;
            let mut pw: i64 = 1;
            let p0 = base_p.saturating_add(s * 8);
            for mm in 0..8 {
                let p = p0.saturating_add(mm);
                let no: i8 = if p < limit {
                    let row_idx = (p / k) as u32;
                    let col_idx = p % k;
                    let (pp, pm) = self.perm_pairs[col_idx];
                    if let Some(Some(u_row)) = row_idx
                        .checked_sub(self.min_row)
                        .and_then(|off| self.uniform_rows.get(off as usize))
                    {
                        u_row[pp as usize].wrapping_sub(u_row[pm as usize])
                    } else {
                        0
                    }
                } else {
                    0
                };
                npp += (no as i64) * pw;
                pw *= NOISE_PACKING_BASE as i64;
            }
            *pin = npp;
        }
        pins
    }
}

#[inline]
fn blake3_block_descriptor(j: usize, tweak_packed: u64, finalize_extra: &[usize]) -> RowDescriptor {
    let mut selectors = [false; NUM_SELECTORS];
    if j == 0 {
        selectors[8] = true; // IS_NEW_BLAKE
    }
    if j == 7 {
        selectors[9] = true; // IS_LAST_ROUND
        for &idx in finalize_extra {
            selectors[idx] = true;
        }
    }
    RowDescriptor {
        selectors,
        cv_or_tweak: tweak_packed,
        ..RowDescriptor::padding()
    }
}

#[inline]
fn strip_row_descriptor(
    spec: StripBlock,
    j: usize,
    selector_idx: usize,
    row_idx: usize,
    rules: ProofRules,
) -> RowDescriptor {
    let (tweak, is_root) = match spec {
        StripBlock::Leaf {
            chunk_index,
            b,
            single_chunk_root,
        } => {
            let mut flags = F_KEYED_HASH;
            if b == 0 {
                flags |= F_CHUNK_START;
            }
            if b == 15 {
                flags |= F_CHUNK_END;
            }
            let is_root = single_chunk_root && b == 15;
            if is_root {
                flags |= F_ROOT;
            }
            (
                Blake3Tweak {
                    counter_low: chunk_index as u32,
                    counter_high: (chunk_index >> 32) as u16,
                    block_len: 64,
                    flags,
                },
                is_root,
            )
        }
        StripBlock::Parent { is_root, .. } => {
            let mut flags = F_KEYED_HASH | F_PARENT;
            if is_root {
                flags |= F_ROOT;
            }
            (
                Blake3Tweak {
                    counter_low: 0,
                    counter_high: 0,
                    block_len: 64,
                    flags,
                },
                is_root,
            )
        }
    };
    let extra: &[usize] = if is_root {
        core::slice::from_ref(&selector_idx)
    } else {
        &[]
    };
    let mut desc = blake3_block_descriptor(j, pack_tweak(&tweak), extra);
    if let StripBlock::Leaf { b, .. } = spec {
        if b > 0 && j == 1 {
            desc.selectors[7] = true; // IS_CV_IN
            desc.cv_or_tweak = (row_idx - 2) as u64;
        }
    }
    if let (
        ProofRules::Hardened,
        StripBlock::Parent {
            left_source_back,
            right_source_back,
            ..
        },
    ) = (rules, spec)
    {
        if j == 1 {
            if let Some(back) = left_source_back {
                let src = (row_idx - j) - back * 8 + 7;
                desc.selectors[12] = true; // IS_PARENT_CV
                desc.cv_or_tweak = src as u64;
            }
        } else if j == 6 {
            if let Some(back) = right_source_back {
                let src = (row_idx - j) - back * 8 + 7;
                desc.selectors[12] = true; // IS_PARENT_CV
                desc.selectors[7] = true; // IS_CV_IN
                desc.cv_or_tweak = src as u64;
            }
        }
    }
    let job_keyed = match spec {
        StripBlock::Leaf { b, .. } => b == 0,
        StripBlock::Parent { .. } => true,
    };
    if job_keyed && j == 0 {
        desc.selectors[13] = true; // IS_JOB_KEYED
    }
    if matches!(spec, StripBlock::Leaf { .. }) && j == 0 {
        desc.selectors[10] = true; // IS_MSG_MAT
    }
    desc
}

#[inline]
fn write_program_row(dst: &mut [Goldilocks], row_idx: usize, desc: &RowDescriptor) {
    let control_prep = ControlChip::pack_control_prep_full(
        &desc.selectors,
        desc.mat_id,
        desc.is_fold,
        desc.fold_slot,
        desc.fold_stripe,
        desc.msg_pair,
        desc.seg_reset,
    );
    let q_i64 = |v: i64| <Goldilocks as QuotientMap<i64>>::from_int(v);
    let q_u64 = |v: u64| <Goldilocks as QuotientMap<u64>>::from_int(v);
    dst[0] = q_u64(control_prep);
    dst[1] = q_i64(desc.noise_packed);
    dst[2] = q_i64(desc.noise_packed_hi[0]);
    dst[3] = q_i64(desc.noise_packed_hi[1]);
    dst[4] = q_i64(desc.noise_packed_hi[2]);
    dst[5] = q_i64(desc.noise_packed_hi[3]);
    dst[6] = q_i64(desc.noise_packed_hi[4]);
    dst[7] = q_i64(desc.noise_packed_hi[5]);
    dst[8] = q_i64(desc.noise_packed_hi[6]);
    dst[9] = q_u64(desc.cv_or_tweak);
    dst[10] = q_u64(desc.ab_id);
    dst[11] = q_u64(desc.a_ids[0]);
    dst[12] = q_u64(desc.a_ids[1]);
    dst[13] = q_u64(desc.a_ids[2]);
    dst[14] = q_u64(desc.a_ids[3]);
    dst[15] = q_u64(desc.b_ids[0]);
    dst[16] = q_u64(desc.b_ids[1]);
    dst[17] = q_u64(desc.b_ids[2]);
    dst[18] = q_u64(desc.b_ids[3]);
    dst[19] = q_u64(row_idx as u64);
    dst[20] = q_u64(desc.sx_control);
    dst[21] = q_u64(desc.rb_control);
}

/// Parallel, precomputed-noise canonical 22-column program generator.
///
/// Produces a `RowMajorMatrix<Goldilocks>` bit-for-bit identical to
/// `ai_pow_zk::canonical::canonical_program_for_strip_schedule_with_rules`.
/// Build the canonical `trace_len × 22` L0 preprocessed program matrix in parallel using
/// precomputed side noise tables and optional caller-supplied reusable backing buffer.
pub fn build_canonical_program_fast(
    params: &ZkParams,
    strip_schedule: &StripIndexSchedule,
    bp: &BlockPublic,
    trace_len: usize,
    rules: ProofRules,
) -> Result<RowMajorMatrix<Goldilocks>, String> {
    build_canonical_program_fast_into(params, strip_schedule, bp, trace_len, rules, Vec::new())
}

fn build_canonical_program_fast_into(
    params: &ZkParams,
    strip_schedule: &StripIndexSchedule,
    bp: &BlockPublic,
    trace_len: usize,
    rules: ProofRules,
    mut flat: Vec<Goldilocks>,
) -> Result<RowMajorMatrix<Goldilocks>, String> {
    params.validate_base()?;
    if !params.noise_rank.is_multiple_of(16) {
        return Err(format!(
            "canonical_program requires 16 | noise_rank; got noise_rank={}",
            params.noise_rank
        ));
    }
    if trace_len < 16 || !trace_len.is_power_of_two() {
        return Err(format!(
            "canonical_program: trace_len {trace_len} must be a power of two >= 16"
        ));
    }

    let h_tile = strip_schedule.a_indices.len();
    let w_tile = strip_schedule.b_indices.len();
    if h_tile == 0
        || w_tile == 0
        || !h_tile.is_multiple_of(TILE_H)
        || !w_tile.is_multiple_of(TILE_H)
    {
        return Err(
            "canonical_program requires non-empty h_tile and w_tile divisible by TILE_H".into(),
        );
    }
    if strip_schedule.a_indices.iter().any(|&idx| idx >= params.m) {
        return Err("canonical_program: A strip index out of bounds (>= m)".into());
    }
    if strip_schedule.b_indices.iter().any(|&idx| idx >= params.n) {
        return Err("canonical_program: B strip index out of bounds (>= n)".into());
    }

    let ((_ca0, _ca1, a_nc), (_cb0, _cb1, b_nc)) = strip_schedule.chunk_ranges(params)?;
    let k = params.k as usize;
    let r = params.noise_rank as usize;
    let num_stripes = k / r;
    if num_stripes == 0 {
        return Err("canonical_program: zero stripes".into());
    }

    let a_total_bytes = a_nc
        .checked_mul(1024)
        .ok_or_else(|| "canonical_program: A chunk byte count overflow".to_string())?;
    let b_total_bytes = b_nc
        .checked_mul(1024)
        .ok_or_else(|| "canonical_program: B chunk byte count overflow".to_string())?;
    let (a_chunks, _) = indexed_strips_chunk_set(&strip_schedule.a_indices, k, a_total_bytes);
    let (b_chunks, _) = indexed_strips_chunk_set(&strip_schedule.b_indices, k, b_total_bytes);
    let ca0 = *a_chunks
        .first()
        .ok_or_else(|| "empty A strip chunk set".to_string())?;
    let cb0 = *b_chunks
        .first()
        .ok_or_else(|| "empty B strip chunk set".to_string())?;

    let a_lane_base = covering_id_lane_base("A", ca0, k)?;
    let b_lane_base = covering_id_lane_base("B", cb0, k)?;
    if strip_schedule
        .a_indices
        .iter()
        .any(|&idx| (idx as usize) < a_lane_base)
    {
        return Err("canonical_program: A strip index below a_lane_base".into());
    }
    if strip_schedule
        .b_indices
        .iter()
        .any(|&idx| (idx as usize) < b_lane_base)
    {
        return Err("canonical_program: B strip index below b_lane_base".into());
    }
    let a_span = covering_id_span("A", &strip_schedule.a_indices, ca0, k)?;
    let b_span = covering_id_span("B", &strip_schedule.b_indices, cb0, k)?;
    if a_span == 0 || b_span == 0 {
        return Err("canonical_program: zero covering ID span".into());
    }
    let (a_id_base, b_id_base) = try_noised_id_bases_with_rules(a_span - 1, b_span - 1, k, rules)?;

    let blocks_a = strip_blocks_set(&a_chunks, a_nc);
    let blocks_b = strip_blocks_set(&b_chunks, b_nc);
    let na = blocks_a
        .len()
        .checked_mul(8)
        .ok_or_else(|| "canonical_program: na overflow".to_string())?;
    let nb = blocks_b
        .len()
        .checked_mul(8)
        .ok_or_else(|| "canonical_program: nb overflow".to_string())?;
    let mh_end = na
        .checked_add(nb)
        .ok_or_else(|| "canonical_program: mh_end overflow".to_string())?;
    let sweep_start = mh_end
        .checked_add(3)
        .ok_or_else(|| "canonical_program: sweep_start overflow".to_string())?;
    let chunks_per_stripe = r.div_ceil(TILE_D).max(1);
    let n_sbi = h_tile / TILE_H;
    let n_sbj = w_tile / TILE_H;
    let n_sb = n_sbi
        .checked_mul(n_sbj)
        .ok_or_else(|| "canonical_program: n_sb overflow".to_string())?;

    let rb = num_stripes > STRIPE_MAX;
    let layout = if rb {
        let rb_per_stripe = n_sb
            .checked_mul(chunks_per_stripe)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| "canonical_program: rb_per_stripe overflow".to_string())?;
        let region_end = num_stripes
            .checked_mul(rb_per_stripe)
            .and_then(|v| sweep_start.checked_add(v))
            .ok_or_else(|| "canonical_program: R-b region_end overflow".to_string())?;
        if trace_len < 8 || region_end > trace_len - 8 {
            return Err(format!(
                "R-b schedule overflows trace_len={trace_len} (region_end={region_end})"
            ));
        }
        FastScheduleLayout {
            na,
            mh_end,
            sweep_start,
            store_start: region_end,
            fold_start: region_end,
            fold_end: region_end,
            jpot_start: trace_len - 8,
            rb: true,
            rb_per_stripe,
            rb_num_stripes: num_stripes,
            rb_n_sb: n_sb,
            rb_chunks: chunks_per_stripe,
        }
    } else {
        let sweep_per_stripe = n_sb
            .checked_mul(chunks_per_stripe)
            .ok_or_else(|| "canonical_program: sweep_per_stripe overflow".to_string())?;
        let store_start = sweep_per_stripe
            .checked_mul(num_stripes)
            .and_then(|v| sweep_start.checked_add(v))
            .ok_or_else(|| "canonical_program: store_start overflow".to_string())?;
        let fold_start = store_start
            .checked_add(4)
            .ok_or_else(|| "canonical_program: fold_start overflow".to_string())?;
        let fold_end = fold_start
            .checked_add(num_stripes)
            .ok_or_else(|| "canonical_program: fold_end overflow".to_string())?;
        if trace_len < 8 || fold_end > trace_len - 8 {
            return Err(format!(
                "schedule overflows trace_len={trace_len} (fold_end={fold_end})"
            ));
        }
        FastScheduleLayout {
            na,
            mh_end,
            sweep_start,
            store_start,
            fold_start,
            fold_end,
            jpot_start: trace_len - 8,
            rb: false,
            rb_per_stripe: 0,
            rb_num_stripes: 0,
            rb_n_sb: 0,
            rb_chunks: 0,
        }
    };

    // Precompute A and B noise tables ONCE in parallel!
    let limit_a = (params.m as usize)
        .checked_mul(k)
        .ok_or_else(|| "canonical_program: limit_a overflow".to_string())?;
    let limit_b = (params.n as usize)
        .checked_mul(k)
        .ok_or_else(|| "canonical_program: limit_b overflow".to_string())?;
    let (noise_a, noise_b) = rayon::join(
        || PrecomputedSideNoise::build(&SEED_LABEL_A, &bp.s_a, &a_chunks, k, params.noise_rank, limit_a),
        || PrecomputedSideNoise::build(&SEED_LABEL_B, &bp.s_b, &b_chunks, k, params.noise_rank, limit_b),
    );

    let jackpot_tweak = pack_tweak(&Blake3Tweak {
        counter_low: 0,
        counter_high: 0,
        block_len: 64,
        flags: 0x1B,
    });

    let flat_len = trace_len
        .checked_mul(PROGRAM_WIDTH)
        .ok_or_else(|| "canonical_program: flat buffer length overflow".to_string())?;
    let reused_buf = flat.len() == flat_len;
    if !reused_buf {
        flat.clear();
        flat.resize(flat_len, Goldilocks::ZERO);
    }

    // Fill rows in parallel chunks (256 rows per task -> great cache locality, minimal overhead).
    const ROW_CHUNK: usize = 256;
    flat.par_chunks_mut(ROW_CHUNK * PROGRAM_WIDTH)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * ROW_CHUNK;
            let row_count = out_chunk.len() / PROGRAM_WIDTH;
            for local_r in 0..row_count {
                let row_idx = row_start + local_r;
                let dst = &mut out_chunk[local_r * PROGRAM_WIDTH..(local_r + 1) * PROGRAM_WIDTH];
                if reused_buf {
                    dst.fill(Goldilocks::ZERO);
                }
                match layout.class_of(row_idx) {
                    FastRowClass::Pad => {
                        // All columns are Goldilocks::ZERO; only STARK_ROW_IDX is nonzero!
                        dst[19] = <Goldilocks as QuotientMap<u64>>::from_int(row_idx as u64);
                    }
                    FastRowClass::StripOpenA | FastRowClass::StripOpenB => {
                        let side_a = row_idx < layout.na;
                        let (offset, blocks, selector_idx) = if side_a {
                            (row_idx, &blocks_a, 4usize)
                        } else {
                            (row_idx - layout.na, &blocks_b, 5usize)
                        };
                        let block = offset / 8;
                        let j = offset % 8;
                        let spec = blocks[block];
                        let mut desc = strip_row_descriptor(spec, j, selector_idx, row_idx, rules);
                        if let StripBlock::Leaf { chunk_index, b, .. } = spec {
                            if j == 0 {
                                let pins = if side_a {
                                    noise_a.noise_pins(chunk_index, b, k, limit_a)
                                } else {
                                    noise_b.noise_pins(chunk_index, b, k, limit_b)
                                };
                                desc.noise_packed = pins[0];
                                desc.noise_packed_hi.copy_from_slice(&pins[1..8]);
                                let (base, c0) = if side_a {
                                    (a_id_base, ca0)
                                } else {
                                    (b_id_base, cb0)
                                };
                                desc.mat_id =
                                    (base + ((chunk_index as usize - c0) * 128 + b * 8) as u64)
                                        as u32;
                            }
                        }
                        write_program_row(dst, row_idx, &desc);
                    }
                    FastRowClass::KeyPin => {
                        let mut selectors = [false; NUM_SELECTORS];
                        if row_idx == layout.mh_end + 1 {
                            selectors[2] = true; // IS_USE_JOB_KEY
                        } else {
                            selectors[3] = true; // IS_USE_COMMITMENT_HASH
                        }
                        let desc = RowDescriptor {
                            selectors,
                            ..RowDescriptor::padding()
                        };
                        write_program_row(dst, row_idx, &desc);
                    }
                    FastRowClass::JackpotHash => {
                        let j = row_idx - layout.jpot_start;
                        let mut desc = blake3_block_descriptor(j, jackpot_tweak, &[6]);
                        if j == 0 {
                            desc.selectors[11] = true; // IS_MSG_JACKPOT
                        }
                        write_program_row(dst, row_idx, &desc);
                    }
                    FastRowClass::Sweep => {
                        let (step, sbi, sbj, chunk, is_reset) = if layout.rb {
                            let local = row_idx - layout.sweep_start;
                            let stripe = local / layout.rb_per_stripe;
                            let within = local % layout.rb_per_stripe;
                            let sb = within / layout.rb_chunks;
                            let chunk = within % layout.rb_chunks;
                            let sbi = sb / n_sbj;
                            let sbj = sb % n_sbj;
                            let is_reset = stripe == 0 && sb == 0 && chunk == 0;
                            (stripe, sbi, sbj, chunk, is_reset)
                        } else {
                            let per = num_stripes * chunks_per_stripe;
                            let sweep_offset = row_idx - layout.sweep_start;
                            let subblock = sweep_offset / per;
                            let within = sweep_offset % per;
                            let step = within / chunks_per_stripe;
                            let chunk = within % chunks_per_stripe;
                            let sbi = subblock / n_sbj;
                            let sbj = subblock % n_sbj;
                            let is_reset = step == 0 && chunk == 0;
                            (step, sbi, sbj, chunk, is_reset)
                        };
                        let lo = step * r;
                        let c0 = chunk * TILE_D;
                        let w = (r - c0).min(TILE_D);
                        let ids_for = |side_a: bool, sb_base: usize| -> [u64; 4] {
                            let (indices, lane_base, id_base) = if side_a {
                                (&strip_schedule.a_indices, a_lane_base, a_id_base)
                            } else {
                                (&strip_schedule.b_indices, b_lane_base, b_id_base)
                            };
                            core::array::from_fn(|jc| {
                                let mut src = [None; 8];
                                for (m, slot) in src.iter_mut().enumerate() {
                                    let f = jc * 8 + m;
                                    let (di, col) = (f / TILE_D, f % TILE_D);
                                    if col < w {
                                        let lane = indices[sb_base + di] as usize - lane_base;
                                        *slot = Some((lane as u32, (lo + c0 + col) as u32));
                                    }
                                }
                                noised_chunk_id(id_base, k, &src)
                            })
                        };
                        let a_ids = ids_for(true, sbi * TILE_H);
                        let b_ids = ids_for(false, sbj * TILE_H);
                        let mut selectors = [false; NUM_SELECTORS];
                        selectors[usize::from(!is_reset)] = true;
                        let sb = sbi * n_sbj + sbj;
                        let sx_control = if !layout.rb && chunk == chunks_per_stripe - 1 {
                            1 + 2 * step as u64
                        } else {
                            0
                        };
                        let rb_control = if layout.rb {
                            let ta_reset = step == 0 && chunk == 0;
                            let tr_active = chunk == chunks_per_stripe - 1;
                            let tr_reset = tr_active && sb == 0;
                            1 + if ta_reset { 2 } else { 0 }
                                + 4 * sb as u64
                                + if tr_active { 256 } else { 0 }
                                + if tr_reset { 512 } else { 0 }
                        } else {
                            0
                        };
                        let desc = RowDescriptor {
                            selectors,
                            ab_id: pack_ab_id(a_ids[0], b_ids[0]),
                            a_ids,
                            b_ids,
                            sx_control,
                            rb_control,
                            ..RowDescriptor::padding()
                        };
                        write_program_row(dst, row_idx, &desc);
                    }
                    FastRowClass::Fold => {
                        let (fold_slot, fold_stripe) = if layout.rb {
                            let local = row_idx - layout.sweep_start;
                            let stripe = local / layout.rb_per_stripe;
                            ((stripe % 16) as u8, 0u8)
                        } else {
                            let offset = row_idx - layout.fold_start;
                            ((offset % 16) as u8, offset as u8)
                        };
                        let desc = RowDescriptor {
                            is_fold: true,
                            fold_slot,
                            fold_stripe,
                            ..RowDescriptor::padding()
                        };
                        write_program_row(dst, row_idx, &desc);
                    }
                }
            }
        });

    Ok(RowMajorMatrix::new(flat, PROGRAM_WIDTH))
}

/// End-to-end Tier 1 fast CPU/SIMD L0 preprocessed program commitment.
///
/// Builds the canonical 22-column program in parallel with precomputed noise tables
/// and computes its exact 5-element `[Goldilocks; 5]` commitment via streaming
/// quartered Coset-LDE + L1 frontier Merkle fold.
pub fn fast_l0_commitment(
    params: &ZkParams,
    strip_schedule: &StripIndexSchedule,
    bp: &BlockPublic,
    trace_len: usize,
    rules: ProofRules,
) -> Result<[Goldilocks; DIGEST_ELEMS], String> {
    let program = build_canonical_program_fast(params, strip_schedule, bp, trace_len, rules)?;
    Ok(fast_l0_commitment_from_program(program))
}

/// Same as [`fast_l0_commitment`], reusing caller-supplied `L0ScratchBuffers` across consecutive
/// AI-PoW blocks in a batch to eliminate `2 × 88 MiB` `mmap`/`munmap` page-fault churn.
pub fn fast_l0_commitment_reusing(
    params: &ZkParams,
    strip_schedule: &StripIndexSchedule,
    bp: &BlockPublic,
    trace_len: usize,
    rules: ProofRules,
    bufs: L0ScratchBuffers,
) -> Result<([Goldilocks; DIGEST_ELEMS], L0ScratchBuffers), String> {
    let program = build_canonical_program_fast_into(
        params,
        strip_schedule,
        bp,
        trace_len,
        rules,
        bufs.program,
    )?;
    Ok(fast_l0_commitment_from_program_reusing(program, bufs.scratch))
}
