//! Tier 2 portable `wgpu` (Metal / Vulkan / DX12) GPU L0 preprocessed program commitment
//! for AI-PoW.
//!
//! Zero `unsafe` code (`#![forbid(unsafe_code)]`). Uses a lazily-initialized singleton
//! `GpuL0Context` with exact 64-bit Goldilocks arithmetic (emulated via `vec2<u32>` pairs)
//! and exact 5-round Tip5 permutation in WGSL compute shaders:
//!
//! - **In-place `ptr<function, array<vec2<u32>, 16>>` Tip5 + 16-point Shift-NTT MDS**:
//!   zero state-array copies, specialized 3-product `gl_mont_square` for `x^2`/`x^4`,
//!   and pre-Montgomery-encoded bit-reversed MDS factors (`16` multiplies, `0` bit-reversals).
//! - **Zero-barrier, 100%-occupancy 4-to-1 leaf + compress pipelines**:
//!   - Pass 1 (`tip5_leaf_fold4`): each thread hashes 4 rows and folds `4 -> 2 -> 1` in
//!     registers with zero shared memory and zero barriers (4x less VRAM write traffic).
//!   - Pass 2+ (`tip5_compress_fold4`): iterative 4-to-1 compression down to `<= 4096`
//!     digests (`<= 160 KiB` readback).
//! - **Zero-copy parallel staging (`queue.write_buffer_with`) + double-buffered CPU/GPU
//!   pipeline**: packs canonical `Goldilocks` values in parallel straight into `wgpu`'s
//!   staging memory (zero intermediate host buffer, zero single-threaded memcpy) while
//!   overlapping CPU `Radix2DitParallel` coset-DFT of quarter `q + 1` with GPU Tip5
//!   Merkle reduction of quarter `q`.

use std::num::NonZeroU64;
use std::sync::{mpsc, OnceLock};

use ai_pow_zk::canonical::{BlockPublic, StripIndexSchedule};
use ai_pow_zk::circuit::CircuitConfig;
use ai_pow_zk::params::ZkParams;
use ai_pow_zk::proof_rules::ProofRules;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::integers::QuotientMap;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::Goldilocks;
use p3_matrix::bitrev::BitReversibleMatrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::Matrix;
use parking_lot::Mutex;
use rayon::prelude::*;

use crate::fast_l0_commit::{
    build_canonical_program_fast, coset_block_shifts, fast_l0_commitment_from_program,
    fold_merkle_digests_cpu, shared_dft, DIGEST_ELEMS, PROGRAM_WIDTH,
};

const WG_SIZE: usize = 64;
const CPU_FOLD_THRESHOLD: usize = 4096;

/// WGSL compute shader with in-place 5-round Tip5, specialized `gl_mont_square`,
/// unrolled 16-point Shift-NTT MDS, and zero-barrier 4-to-1 leaf & compress passes.
const TIP5_L0_MERKLE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> input_data: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> output_digests: array<vec2<u32>>;

const LOOKUP_PACKED: array<u32, 64> = array<u32, 64>(
    0x3f1a0700u, 0xfe55d77cu, 0xb92de4d6u, 0xf021ad8cu,
    0x20b0b11du, 0xca576e08u, 0x6a9663ccu, 0x80eb0ee6u,
    0x8ad4efd5u, 0x06d08217u, 0x745d472cu, 0x51fbbd92u,
    0x1c2661c7u, 0x545fb349u, 0x77233098u, 0x03f25831u,
    0x7848a994u, 0x53a6a13eu, 0x1389bfafu, 0x37708164u,
    0x3dda66ddu, 0xa444ed97u, 0xea2e9311u, 0x8d16d8cbu,
    0x0c7b3941u, 0xe7db36f4u, 0x9ab44d60u, 0xa585fd05u,
    0x86cdc362u, 0xbc091ef5u, 0xc5ba8e3bu, 0x1f5c90b5u,
    0x4a6fa3e0u, 0xc471453au, 0x0ae1f643u, 0x9d3c3279u,
    0xfa027a5au, 0x9fb24b65u, 0x0bc92418u, 0xbec684f3u,
    0x3427e972u, 0xee6cd115u, 0x6812bb5bu, 0x229925c2u,
    0x9b7e8fc8u, 0x504076ecu, 0xc15e59acu, 0x6b56b787u,
    0xcea70dfcu, 0x67cfdc88u, 0xb64ca0abu, 0x389ed9e3u,
    0x6d4204aeu, 0xd3b8a28bu, 0xe87d2ff9u, 0x2a102b75u,
    0x19f1147fu, 0x339c6995u, 0xf791a835u, 0xe24e4fdfu,
    0x7352de0fu, 0x291bd246u, 0x8328aa01u, 0xfff8e5c0u,
);

const RC_NEG: array<vec2<u32>, 80> = array<vec2<u32>, 80>(
    vec2<u32>(0x710b489bu, 0xa17355f7u), vec2<u32>(0x6ad85561u, 0x7ba1d4e3u),
    vec2<u32>(0x239e5d82u, 0x8d46702eu), vec2<u32>(0x6229e896u, 0x7156b235u),
    vec2<u32>(0x6f56f961u, 0x2010c75eu), vec2<u32>(0xafc472ddu, 0x5deda13du),
    vec2<u32>(0xfe63d569u, 0x03bd8696u), vec2<u32>(0x7ffc2cd6u, 0x89c5b0a7u),
    vec2<u32>(0x4a5022c2u, 0x2bf65306u), vec2<u32>(0x65c18211u, 0xb236ee8fu),
    vec2<u32>(0x30182fbcu, 0xd2ac8da1u), vec2<u32>(0x14cf99b5u, 0x1465072au),
    vec2<u32>(0x1e4bd293u, 0xf8034b70u), vec2<u32>(0xaded6ecbu, 0x3d998040u),
    vec2<u32>(0xc0fefb40u, 0x14bd7ce9u), vec2<u32>(0x59434112u, 0x6b829c13u),
    vec2<u32>(0x0a5524c9u, 0x1e25fe25u), vec2<u32>(0x2ddca531u, 0x1e1bdc19u),
    vec2<u32>(0x221281b7u, 0x282dd17du), vec2<u32>(0x5d50b801u, 0x09e29604u),
    vec2<u32>(0x41f07a9fu, 0x6c6a26fdu), vec2<u32>(0x6f9ba5cfu, 0x3a9b840cu),
    vec2<u32>(0xe4a7581fu, 0x75e4dd9au), vec2<u32>(0xcd5f2968u, 0x45e44089u),
    vec2<u32>(0x017cd3ebu, 0x28d5c2f5u), vec2<u32>(0x239f303bu, 0x24e43e2cu),
    vec2<u32>(0xf4e66ec0u, 0x9b6bf7c4u), vec2<u32>(0x330320fcu, 0x28420d8du),
    vec2<u32>(0x17ee430au, 0x9b48caf2u), vec2<u32>(0xb379944cu, 0xdb770d80u),
    vec2<u32>(0x000a9b1du, 0xb41a637du), vec2<u32>(0x37896fcbu, 0xd0b3b4b5u),
    vec2<u32>(0x0202ceedu, 0xa713e929u), vec2<u32>(0xa46bedb9u, 0x6dd51a46u),
    vec2<u32>(0x08a56decu, 0x75bdd479u), vec2<u32>(0x0c8d460eu, 0x2fdfbecdu),
    vec2<u32>(0xee4e4efbu, 0x8c2876b5u), vec2<u32>(0xe7038725u, 0xe689ccb1u),
    vec2<u32>(0xe7978f3bu, 0x8438e525u), vec2<u32>(0x201b8125u, 0x06db3914u),
    vec2<u32>(0x145ad4fdu, 0x6f504313u), vec2<u32>(0xec401d2fu, 0xce710908u),
    vec2<u32>(0x673e1f71u, 0x649d6c1cu), vec2<u32>(0xd7833faeu, 0x08881643u),
    vec2<u32>(0x3d37d92au, 0x997f7653u), vec2<u32>(0xf0b47470u, 0xff511654u),
    vec2<u32>(0xabae61bdu, 0x253d41dau), vec2<u32>(0xb0f6268cu, 0x9e44223cu),
    vec2<u32>(0x544e1860u, 0x30ddce76u), vec2<u32>(0x34e6d90au, 0xb05f0193u),
    vec2<u32>(0xcaf85f2eu, 0xab2d8f38u), vec2<u32>(0xd872a7c4u, 0x9d8f3a3du),
    vec2<u32>(0x35fa4fc5u, 0x4c82058au), vec2<u32>(0x8337c9fau, 0xf4562fd1u),
    vec2<u32>(0x8f792302u, 0xdc02075bu), vec2<u32>(0xd349d843u, 0xf4d22c06u),
    vec2<u32>(0x797abf56u, 0xf6cd57ffu), vec2<u32>(0xe6ca8933u, 0xf0f9db88u),
    vec2<u32>(0x0fa9dfcau, 0xe0a0554au), vec2<u32>(0x86f0af20u, 0x03f445efu),
    vec2<u32>(0x67a998beu, 0x614a8feau), vec2<u32>(0x3b627e17u, 0x80ecf8d9u),
    vec2<u32>(0x50bbb9a7u, 0x4200f3dfu), vec2<u32>(0xb622c2aeu, 0x1bb3fce5u),
    vec2<u32>(0x6090743au, 0xd037df44u), vec2<u32>(0xcabb3f1fu, 0x4478556cu),
    vec2<u32>(0xfb083aa4u, 0x4ed7f5b9u), vec2<u32>(0xaf12d628u, 0x160dd62au),
    vec2<u32>(0xe9e06f63u, 0xc2e27e8fu), vec2<u32>(0xa46fd595u, 0x1d67e9fcu),
    vec2<u32>(0x537dc204u, 0x7a6e6eaau), vec2<u32>(0x621caf28u, 0x5c448eb1u),
    vec2<u32>(0x1351bf6bu, 0xbd4ca735u), vec2<u32>(0x7e763a88u, 0x40a24bd0u),
    vec2<u32>(0x5ca56ebau, 0x904ef118u), vec2<u32>(0xc09b5c27u, 0x2a5bf136u),
    vec2<u32>(0xc3c056f0u, 0xb54fef9eu), vec2<u32>(0x474c4a94u, 0xc0e6cda4u),
    vec2<u32>(0xd6da4996u, 0x101b35c6u), vec2<u32>(0x7fa7c597u, 0x14f53de0u),
);

const MDS_NTT_MONT: array<vec2<u32>, 16> = array<vec2<u32>, 16>(
    vec2<u32>(0xffff7fe3u, 0x5000801cu),
    vec2<u32>(0xfffff334u, 0xb0000ccbu),
    vec2<u32>(0xf96b1329u, 0x7ffffcd6u),
    vec2<u32>(0x0694f329u, 0x7ffffcd7u),
    vec2<u32>(0x269407efu, 0xbbf52553u),
    vec2<u32>(0xde9407cau, 0x040b0af3u),
    vec2<u32>(0x0a9bc7d2u, 0xd2e23c23u),
    vec2<u32>(0xf03bc7e8u, 0xed1df422u),
    vec2<u32>(0x5214b793u, 0x32b538a6u),
    vec2<u32>(0xd7462647u, 0x061d9225u),
    vec2<u32>(0x1a4d489au, 0x2830da2du),
    vec2<u32>(0xc0cd9534u, 0x5efc5f5eu),
    vec2<u32>(0x16175011u, 0x8b91babcu),
    vec2<u32>(0xb04dcdb6u, 0x0bd46e8fu),
    vec2<u32>(0x40a9822eu, 0xfb633aa1u),
    vec2<u32>(0xf47b9bb4u, 0x2d36a069u),
);

fn gl_canon(a: vec2<u32>) -> vec2<u32> {
    let over = a.y == 0xffffffffu && a.x >= 1u;
    return select(a, vec2<u32>(a.x - 1u, 0u), over);
}

fn gl_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x - b.x;
    let bw0 = select(0u, 1u, a.x < b.x);
    let hi_t = a.y - b.y;
    let bw1a = select(0u, 1u, a.y < b.y);
    let hi = hi_t - bw0;
    let bw1b = select(0u, 1u, hi_t < bw0);
    let borrow = bw1a | bw1b;
    let adj = select(0u, 0xffffffffu, borrow != 0u);
    let lo2 = lo - adj;
    let bw2 = select(0u, 1u, lo < adj);
    let hi2 = hi - bw2;
    return vec2<u32>(lo2, hi2);
}

fn gl_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let nb_lo = 1u - b.x;
    let bw = select(0u, 1u, 1u < b.x);
    let nb_hi = 0xffffffffu - b.y - bw;
    return gl_sub(a, vec2<u32>(nb_lo, nb_hi));
}

fn mul_u32_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = p01 + (p00 >> 16u);
    let mid2 = mid + p10;
    let mc = select(0u, 0x10000u, mid2 < mid);
    let lo = (p00 & 0xffffu) | (mid2 << 16u);
    let hi = p11 + (mid2 >> 16u) + mc;
    return vec2<u32>(lo, hi);
}

fn sqr_u32_wide(a: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let p00 = a0 * a0;
    let p01 = a0 * a1;
    let p11 = a1 * a1;
    let mid = p01 + (p00 >> 16u);
    let mid2 = mid + p01;
    let mc = select(0u, 0x10000u, mid2 < mid);
    let lo = (p00 & 0xffffu) | (mid2 << 16u);
    let hi = p11 + (mid2 >> 16u) + mc;
    return vec2<u32>(lo, hi);
}

fn gl_mont_reduce(w0: u32, w1: u32, w2: u32, w3: u32) -> vec2<u32> {
    let s_lo = w0 + w1;
    let carry = s_lo < w0;
    let bw = select(0u, 1u, w1 != 0u);
    let d_noc = vec2<u32>(0u - w1, s_lo - bw);
    let d_car = vec2<u32>(~w1, s_lo);
    let d = select(d_noc, d_car, carry);
    return gl_sub(vec2<u32>(w2, w3), d);
}

fn gl_montiply(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p00 = mul_u32_wide(a.x, b.x);
    let p01 = mul_u32_wide(a.x, b.y);
    let p10 = mul_u32_wide(a.y, b.x);
    let p11 = mul_u32_wide(a.y, b.y);

    let w0 = p00.x;
    let s1a = p00.y + p01.x;
    let c1a = select(0u, 1u, s1a < p00.y);
    let w1 = s1a + p10.x;
    let c1b = select(0u, 1u, w1 < s1a);
    let c1 = c1a + c1b;

    let s2a = p11.x + p01.y;
    let c2a = select(0u, 1u, s2a < p11.x);
    let s2b = s2a + p10.y;
    let c2b = select(0u, 1u, s2b < s2a);
    let w2 = s2b + c1;
    let c2c = select(0u, 1u, w2 < s2b);
    let c2 = c2a + c2b + c2c;

    let w3 = p11.y + c2;
    return gl_mont_reduce(w0, w1, w2, w3);
}

fn gl_mont_square(a: vec2<u32>) -> vec2<u32> {
    let p00 = sqr_u32_wide(a.x);
    let p01 = mul_u32_wide(a.x, a.y);
    let p11 = sqr_u32_wide(a.y);

    let w0 = p00.x;
    let t01_lo = p01.x << 1u;
    let t01_c0 = p01.x >> 31u;
    let t01_hi = (p01.y << 1u) | t01_c0;
    let t01_c1 = p01.y >> 31u;

    let w1 = p00.y + t01_lo;
    let c1 = select(0u, 1u, w1 < p00.y);

    let s2a = p11.x + t01_hi;
    let c2a = select(0u, 1u, s2a < p11.x);
    let w2 = s2a + c1;
    let c2b = select(0u, 1u, w2 < s2a);
    let w3 = p11.y + t01_c1 + c2a + c2b;
    return gl_mont_reduce(w0, w1, w2, w3);
}

fn gl_reduce128(w0: u32, w1: u32, w2: u32, w3: u32) -> vec2<u32> {
    let l0 = w0 - w3;
    let bw0 = select(0u, 1u, w0 < w3);
    let l1 = w1 - bw0;
    let bw1 = select(0u, 1u, w1 < bw0);
    let adj1 = select(0u, 0xffffffffu, bw1 != 0u);
    let low2_0 = l0 - adj1;
    let bw2 = select(0u, 1u, l0 < adj1);
    let low2_1 = l1 - bw2;

    let p0 = select(0u - w2, 0u, w2 == 0u);
    let p1 = select(w2 - 1u, 0u, w2 == 0u);

    let r0 = low2_0 + p0;
    let c0 = select(0u, 1u, r0 < low2_0);
    let r1a = low2_1 + p1;
    let c1a = select(0u, 1u, r1a < low2_1);
    let r1 = r1a + c0;
    let c1b = select(0u, 1u, r1 < r1a);
    let carry = (c1a | c1b) != 0u;
    let f0 = r0 + 0xffffffffu;
    let cf = select(0u, 1u, f0 < r0);
    let f1 = r1 + cf;
    return select(gl_canon(vec2<u32>(r0, r1)), vec2<u32>(f0, f1), carry);
}

fn gl_mul_pow2_lt32(x: vec2<u32>, s: u32) -> vec2<u32> {
    let w0 = x.x << s;
    let w1 = (x.y << s) | (x.x >> (32u - s));
    let w2 = x.y >> (32u - s);
    return gl_reduce128(w0, w1, w2, 0u);
}

fn gl_mul_pow2_32_64(x: vec2<u32>, k: u32) -> vec2<u32> {
    let w1 = x.x << k;
    let w2 = (x.y << k) | (x.x >> (32u - k));
    let w3 = x.y >> (32u - k);
    return gl_reduce128(0u, w1, w2, w3);
}

fn gl_mul_2_64(x: vec2<u32>) -> vec2<u32> {
    return gl_reduce128(0u, 0u, x.x, x.y);
}

fn lut_byte(b: u32) -> u32 {
    return (LOOKUP_PACKED[b >> 2u] >> ((b & 3u) * 8u)) & 0xffu;
}

fn sbox_split_lookup(v: vec2<u32>) -> vec2<u32> {
    let lo = lut_byte(v.x & 0xffu)
        | (lut_byte((v.x >> 8u) & 0xffu) << 8u)
        | (lut_byte((v.x >> 16u) & 0xffu) << 16u)
        | (lut_byte((v.x >> 24u) & 0xffu) << 24u);
    let hi = lut_byte(v.y & 0xffu)
        | (lut_byte((v.y >> 8u) & 0xffu) << 8u)
        | (lut_byte((v.y >> 16u) & 0xffu) << 16u)
        | (lut_byte((v.y >> 24u) & 0xffu) << 24u);
    return gl_canon(vec2<u32>(lo, hi));
}

fn sbox_pow7(x: vec2<u32>) -> vec2<u32> {
    let x2 = gl_mont_square(x);
    let x4 = gl_mont_square(x2);
    let x3 = gl_montiply(x, x2);
    return gl_montiply(x3, x4);
}

fn mds_ntt16_inplace(a: ptr<function, array<vec2<u32>, 16>>) {
    {
        let u0 = (*a)[0]; let v0 = (*a)[8]; (*a)[0] = gl_add(u0, v0); (*a)[8] = gl_sub(u0, v0);
        let u1 = (*a)[1]; let v1 = (*a)[9]; (*a)[1] = gl_add(u1, v1); (*a)[9] = gl_mul_pow2_lt32(gl_sub(u1, v1), 12u);
        let u2 = (*a)[2]; let v2 = (*a)[10]; (*a)[2] = gl_add(u2, v2); (*a)[10] = gl_mul_pow2_lt32(gl_sub(u2, v2), 24u);
        let u3 = (*a)[3]; let v3 = (*a)[11]; (*a)[3] = gl_add(u3, v3); (*a)[11] = gl_mul_pow2_32_64(gl_sub(u3, v3), 4u);
        let u4 = (*a)[4]; let v4 = (*a)[12]; (*a)[4] = gl_add(u4, v4); (*a)[12] = gl_mul_pow2_32_64(gl_sub(u4, v4), 16u);
        let u5 = (*a)[5]; let v5 = (*a)[13]; (*a)[5] = gl_add(u5, v5); (*a)[13] = gl_mul_pow2_32_64(gl_sub(u5, v5), 28u);
        let u6 = (*a)[6]; let v6 = (*a)[14]; (*a)[6] = gl_add(u6, v6); (*a)[14] = gl_mul_2_64(gl_mul_pow2_lt32(gl_sub(u6, v6), 8u));
        let u7 = (*a)[7]; let v7 = (*a)[15]; (*a)[7] = gl_add(u7, v7); (*a)[15] = gl_mul_2_64(gl_mul_pow2_lt32(gl_sub(u7, v7), 20u));
    }
    for (var b = 0u; b < 16u; b += 8u) {
        let u0 = (*a)[b]; let v0 = (*a)[b + 4u]; (*a)[b] = gl_add(u0, v0); (*a)[b + 4u] = gl_sub(u0, v0);
        let u1 = (*a)[b + 1u]; let v1 = (*a)[b + 5u]; (*a)[b + 1u] = gl_add(u1, v1); (*a)[b + 5u] = gl_mul_pow2_lt32(gl_sub(u1, v1), 24u);
        let u2 = (*a)[b + 2u]; let v2 = (*a)[b + 6u]; (*a)[b + 2u] = gl_add(u2, v2); (*a)[b + 6u] = gl_mul_pow2_32_64(gl_sub(u2, v2), 16u);
        let u3 = (*a)[b + 3u]; let v3 = (*a)[b + 7u]; (*a)[b + 3u] = gl_add(u3, v3); (*a)[b + 7u] = gl_mul_2_64(gl_mul_pow2_lt32(gl_sub(u3, v3), 8u));
    }
    for (var b = 0u; b < 16u; b += 4u) {
        let u0 = (*a)[b]; let v0 = (*a)[b + 2u]; (*a)[b] = gl_add(u0, v0); (*a)[b + 2u] = gl_sub(u0, v0);
        let u1 = (*a)[b + 1u]; let v1 = (*a)[b + 3u]; (*a)[b + 1u] = gl_add(u1, v1); (*a)[b + 3u] = gl_mul_pow2_32_64(gl_sub(u1, v1), 16u);
    }
    for (var b = 0u; b < 16u; b += 2u) {
        let u = (*a)[b]; let v = (*a)[b + 1u]; (*a)[b] = gl_add(u, v); (*a)[b + 1u] = gl_sub(u, v);
    }

    for (var i = 0u; i < 16u; i++) {
        (*a)[i] = gl_montiply((*a)[i], MDS_NTT_MONT[i]);
    }

    for (var b = 0u; b < 16u; b += 2u) {
        let u = (*a)[b]; let v = (*a)[b + 1u]; (*a)[b] = gl_add(u, v); (*a)[b + 1u] = gl_sub(u, v);
    }
    for (var b = 0u; b < 16u; b += 4u) {
        let u0 = (*a)[b]; let v0 = (*a)[b + 2u]; (*a)[b] = gl_add(u0, v0); (*a)[b + 2u] = gl_sub(u0, v0);
        let u1 = (*a)[b + 1u]; let v1 = gl_mul_pow2_32_64((*a)[b + 3u], 16u); (*a)[b + 1u] = gl_sub(u1, v1); (*a)[b + 3u] = gl_add(u1, v1);
    }
    for (var b = 0u; b < 16u; b += 8u) {
        let u0 = (*a)[b]; let v0 = (*a)[b + 4u]; (*a)[b] = gl_add(u0, v0); (*a)[b + 4u] = gl_sub(u0, v0);
        let u1 = (*a)[b + 1u]; let v1 = gl_mul_2_64(gl_mul_pow2_lt32((*a)[b + 5u], 8u)); (*a)[b + 1u] = gl_sub(u1, v1); (*a)[b + 5u] = gl_add(u1, v1);
        let u2 = (*a)[b + 2u]; let v2 = gl_mul_pow2_32_64((*a)[b + 6u], 16u); (*a)[b + 2u] = gl_sub(u2, v2); (*a)[b + 6u] = gl_add(u2, v2);
        let u3 = (*a)[b + 3u]; let v3 = gl_mul_pow2_lt32((*a)[b + 7u], 24u); (*a)[b + 3u] = gl_sub(u3, v3); (*a)[b + 7u] = gl_add(u3, v3);
    }
    {
        let u0 = (*a)[0]; let v0 = (*a)[8]; (*a)[0] = gl_add(u0, v0); (*a)[8] = gl_sub(u0, v0);
        let u1 = (*a)[1]; let v1 = gl_mul_2_64(gl_mul_pow2_lt32((*a)[9], 20u)); (*a)[1] = gl_sub(u1, v1); (*a)[9] = gl_add(u1, v1);
        let u2 = (*a)[2]; let v2 = gl_mul_2_64(gl_mul_pow2_lt32((*a)[10], 8u)); (*a)[2] = gl_sub(u2, v2); (*a)[10] = gl_add(u2, v2);
        let u3 = (*a)[3]; let v3 = gl_mul_pow2_32_64((*a)[11], 28u); (*a)[3] = gl_sub(u3, v3); (*a)[11] = gl_add(u3, v3);
        let u4 = (*a)[4]; let v4 = gl_mul_pow2_32_64((*a)[12], 16u); (*a)[4] = gl_sub(u4, v4); (*a)[12] = gl_add(u4, v4);
        let u5 = (*a)[5]; let v5 = gl_mul_pow2_32_64((*a)[13], 4u); (*a)[5] = gl_sub(u5, v5); (*a)[13] = gl_add(u5, v5);
        let u6 = (*a)[6]; let v6 = gl_mul_pow2_lt32((*a)[14], 24u); (*a)[6] = gl_sub(u6, v6); (*a)[14] = gl_add(u6, v6);
        let u7 = (*a)[7]; let v7 = gl_mul_pow2_lt32((*a)[15], 12u); (*a)[7] = gl_sub(u7, v7); (*a)[15] = gl_add(u7, v7);
    }
}

fn tip5_permute_5round_inplace(st: ptr<function, array<vec2<u32>, 16>>) {
    for (var r = 0u; r < 5u; r++) {
        (*st)[0] = sbox_split_lookup((*st)[0]);
        (*st)[1] = sbox_split_lookup((*st)[1]);
        (*st)[2] = sbox_split_lookup((*st)[2]);
        (*st)[3] = sbox_split_lookup((*st)[3]);
        for (var j = 4u; j < 16u; j++) {
            (*st)[j] = sbox_pow7((*st)[j]);
        }
        mds_ntt16_inplace(st);
        let base = r * 16u;
        for (var j = 0u; j < 16u; j++) {
            (*st)[j] = gl_sub((*st)[j], RC_NEG[base + j]);
        }
    }
}

fn hash_row_22(row_idx: u32, st: ptr<function, array<vec2<u32>, 16>>) -> array<vec2<u32>, 5> {
    let row_base = row_idx * 22u;
    for (var i = 0u; i < 10u; i++) {
        (*st)[i] = input_data[row_base + i];
    }
    for (var i = 10u; i < 16u; i++) {
        (*st)[i] = vec2<u32>(0u, 0u);
    }
    tip5_permute_5round_inplace(st);

    for (var i = 0u; i < 10u; i++) {
        (*st)[i] = input_data[row_base + 10u + i];
    }
    tip5_permute_5round_inplace(st);

    (*st)[0] = input_data[row_base + 20u];
    (*st)[1] = input_data[row_base + 21u];
    tip5_permute_5round_inplace(st);

    return array<vec2<u32>, 5>((*st)[0], (*st)[1], (*st)[2], (*st)[3], (*st)[4]);
}

fn compress_pair(
    left: array<vec2<u32>, 5>,
    right: array<vec2<u32>, 5>,
    st: ptr<function, array<vec2<u32>, 16>>,
) -> array<vec2<u32>, 5> {
    for (var d = 0u; d < 5u; d++) {
        (*st)[d] = left[d];
        (*st)[5u + d] = right[d];
    }
    for (var d = 10u; d < 16u; d++) {
        (*st)[d] = vec2<u32>(0u, 0u);
    }
    tip5_permute_5round_inplace(st);
    return array<vec2<u32>, 5>((*st)[0], (*st)[1], (*st)[2], (*st)[3], (*st)[4]);
}

@compute @workgroup_size(64, 1, 1)
fn tip5_leaf_fold4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let r0 = idx * 4u;
    var st: array<vec2<u32>, 16>;
    let d0 = hash_row_22(r0, &st);
    let d1 = hash_row_22(r0 + 1u, &st);
    let p0 = compress_pair(d0, d1, &st);
    let d2 = hash_row_22(r0 + 2u, &st);
    let d3 = hash_row_22(r0 + 3u, &st);
    let p1 = compress_pair(d2, d3, &st);
    let top = compress_pair(p0, p1, &st);
    let ob = idx * 5u;
    for (var d = 0u; d < 5u; d++) {
        output_digests[ob + d] = top[d];
    }
}

@compute @workgroup_size(64, 1, 1)
fn tip5_compress_fold4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let b0 = (idx * 4u) * 5u;
    let b1 = b0 + 5u;
    let b2 = b0 + 10u;
    let b3 = b0 + 15u;
    var st: array<vec2<u32>, 16>;
    let d0 = array<vec2<u32>, 5>(input_data[b0], input_data[b0 + 1u], input_data[b0 + 2u], input_data[b0 + 3u], input_data[b0 + 4u]);
    let d1 = array<vec2<u32>, 5>(input_data[b1], input_data[b1 + 1u], input_data[b1 + 2u], input_data[b1 + 3u], input_data[b1 + 4u]);
    let p0 = compress_pair(d0, d1, &st);
    let d2 = array<vec2<u32>, 5>(input_data[b2], input_data[b2 + 1u], input_data[b2 + 2u], input_data[b2 + 3u], input_data[b2 + 4u]);
    let d3 = array<vec2<u32>, 5>(input_data[b3], input_data[b3 + 1u], input_data[b3 + 2u], input_data[b3 + 3u], input_data[b3 + 4u]);
    let p1 = compress_pair(d2, d3, &st);
    let top = compress_pair(p0, p1, &st);
    let ob = idx * 5u;
    for (var d = 0u; d < 5u; d++) {
        output_digests[ob + d] = top[d];
    }
}
"#;

/// Zero-`unsafe` RAII guard ensuring `wgpu::Buffer::unmap` is ALWAYS called on early
/// error or panic unwind after `map_async` succeeds, preventing a permanently mapped `GpuSlot`.
struct MappedBufferGuard<'a>(&'a wgpu::Buffer);

impl Drop for MappedBufferGuard<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

struct GpuSlot {
    capacity_rows: usize,
    input_buf: wgpu::Buffer,
    ping_buf: wgpu::Buffer,
    pong_buf: wgpu::Buffer,
    stage_buf: wgpu::Buffer,
    bg_leaf: wgpu::BindGroup,
    bg_ping_to_pong: wgpu::BindGroup,
    bg_pong_to_ping: wgpu::BindGroup,
}

impl GpuSlot {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, num_rows: usize) -> Self {
        let input_bytes = (num_rows * PROGRAM_WIDTH * 8) as u64;
        let level1_digests = (num_rows / 4).max(1);
        let ping_bytes = (level1_digests * DIGEST_ELEMS * 8) as u64;
        let pong_bytes = ((level1_digests / 4).max(1) * DIGEST_ELEMS * 8) as u64;
        let stage_digests = level1_digests.min(CPU_FOLD_THRESHOLD);
        let stage_bytes = (stage_digests * DIGEST_ELEMS * 8) as u64;

        let input_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nockr-l0-input"),
            size: input_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ping_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nockr-l0-ping"),
            size: ping_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pong_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nockr-l0-pong"),
            size: pong_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nockr-l0-stage"),
            size: stage_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_bg = |label: &str, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_leaf = make_bg("nockr-l0-bg-leaf", &input_buf, &ping_buf);
        let bg_ping_to_pong = make_bg("nockr-l0-bg-p2q", &ping_buf, &pong_buf);
        let bg_pong_to_ping = make_bg("nockr-l0-bg-q2p", &pong_buf, &ping_buf);

        Self {
            capacity_rows: num_rows,
            input_buf,
            ping_buf,
            pong_buf,
            stage_buf,
            bg_leaf,
            bg_ping_to_pong,
            bg_pong_to_ping,
        }
    }
}

struct GpuWorkspace {
    slots: [Option<GpuSlot>; 2],
}

/// Thread-safe lazily-initialized GPU compute context for AI-PoW L0 Merkle commitments.
pub struct GpuL0Context {
    adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    leaf_pipeline: wgpu::ComputePipeline,
    compress_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    max_storage_binding_bytes: u64,
    max_buffer_size: u64,
    workspace: Mutex<GpuWorkspace>,
}

impl GpuL0Context {
    /// Lazily initialize (once per process) and return the shared `GpuL0Context`.
    pub fn global() -> Result<&'static Self, String> {
        static CTX: OnceLock<Result<GpuL0Context, String>> = OnceLock::new();
        CTX.get_or_init(Self::init).as_ref().map_err(Clone::clone)
    }

    /// Name of the active GPU adapter (e.g., `"Apple M4 Max (Metal)"`).
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    fn init() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no suitable wgpu GPU adapter found".to_string())?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..wgpu::Limits::downlevel_defaults()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("nockr-ai-pow-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("wgpu request_device failed: {e}"))?;

        let granted_limits = device.limits();
        let max_storage_binding_bytes = u64::from(granted_limits.max_storage_buffer_binding_size);
        let max_buffer_size = granted_limits.max_buffer_size;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nockr-tip5-l0-merkle"),
            source: wgpu::ShaderSource::Wgsl(TIP5_L0_MERKLE_WGSL.into()),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nockr-l0-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nockr-l0-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let leaf_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nockr-tip5-leaf-fold4"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("tip5_leaf_fold4"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let compress_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nockr-tip5-compress-fold4"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("tip5_compress_fold4"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            adapter_name,
            device,
            queue,
            leaf_pipeline,
            compress_pipeline,
            bind_group_layout,
            max_storage_binding_bytes,
            max_buffer_size,
            workspace: Mutex::new(GpuWorkspace {
                slots: [None, None],
            }),
        })
    }

    fn ensure_slot<'a>(&self, slot_opt: &'a mut Option<GpuSlot>, num_rows: usize) -> &'a GpuSlot {
        let need_alloc = match slot_opt {
            Some(s) => s.capacity_rows < num_rows,
            None => true,
        };
        if need_alloc {
            *slot_opt = Some(GpuSlot::new(&self.device, &self.bind_group_layout, num_rows));
        }
        match slot_opt.as_ref() {
            Some(s) => s,
            None => unreachable!(),
        }
    }

    /// Zero-copy parallel pack straight into `wgpu` staging memory via `write_buffer_with`,
    /// followed by zero-barrier 4-to-1 leaf + compress passes.
    fn submit_coset_block(
        &self,
        slot: &GpuSlot,
        evals: &[Goldilocks],
        num_rows: usize,
    ) -> Result<usize, String> {
        let input_bytes = (num_rows * PROGRAM_WIDTH * 8) as u64;
        let nz_bytes =
            NonZeroU64::new(input_bytes).ok_or_else(|| "empty GPU input buffer".to_string())?;
        {
            let mut staging = self
                .queue
                .write_buffer_with(&slot.input_buf, 0, nz_bytes)
                .ok_or_else(|| "wgpu write_buffer_with failed to map staging slice".to_string())?;
            let dst_bytes: &mut [u8] = &mut staging;
            dst_bytes
                .par_chunks_exact_mut(8)
                .zip(evals.par_iter())
                .for_each(|(dst, &g)| {
                    dst.copy_from_slice(&g.as_canonical_u64().to_le_bytes());
                });
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nockr-l0-enc"),
            });

        let mut cur_digests = num_rows / 4;
        let mut in_ping = true;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nockr-l0-leaf-fold4"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.leaf_pipeline);
            pass.set_bind_group(0, &slot.bg_leaf, &[]);
            pass.dispatch_workgroups((cur_digests / WG_SIZE) as u32, 1, 1);
        }

        while cur_digests > CPU_FOLD_THRESHOLD && (cur_digests / 4) >= WG_SIZE {
            let next_digests = cur_digests / 4;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("nockr-l0-compress-fold4"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.compress_pipeline);
                if in_ping {
                    pass.set_bind_group(0, &slot.bg_ping_to_pong, &[]);
                } else {
                    pass.set_bind_group(0, &slot.bg_pong_to_ping, &[]);
                }
                pass.dispatch_workgroups((next_digests / WG_SIZE) as u32, 1, 1);
            }
            cur_digests = next_digests;
            in_ping = !in_ping;
        }

        let out_bytes = (cur_digests * DIGEST_ELEMS * 8) as u64;
        let src_buf = if in_ping {
            &slot.ping_buf
        } else {
            &slot.pong_buf
        };
        encoder.copy_buffer_to_buffer(src_buf, 0, &slot.stage_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));
        Ok(cur_digests)
    }

    fn readback_and_fold(
        &self,
        slot: &GpuSlot,
        num_digests: usize,
    ) -> Result<[u64; DIGEST_ELEMS], String> {
        let out_bytes = (num_digests * DIGEST_ELEMS * 8) as u64;
        let slice = slot.stage_buf.slice(0..out_bytes);

        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);

        let map_res = rx
            .recv()
            .map_err(|e| format!("wgpu map_async channel dropped: {e}"))?;
        if let Err(e) = map_res {
            return Err(format!("wgpu buffer map failed: {e:?}"));
        }

        // RAII guard ensures `stage_buf.unmap()` runs even if `get_mapped_range()` or
        // slice decoding panics or returns early (declared BEFORE `view` so `view` drops first).
        let unmap_guard = MappedBufferGuard(&slot.stage_buf);
        let digests: Vec<[u64; DIGEST_ELEMS]> = {
            let view = slice.get_mapped_range();
            let pairs: &[[u32; 2]] = bytemuck::cast_slice(&view);
            let needed = num_digests
                .checked_mul(DIGEST_ELEMS)
                .ok_or_else(|| "GPU readback digest count overflow".to_string())?;
            if pairs.len() < needed {
                return Err(format!(
                    "GPU mapped readback truncated: {} < {needed} u64 words",
                    pairs.len()
                ));
            }
            let mut out = Vec::with_capacity(num_digests);
            for i in 0..num_digests {
                let base = i * DIGEST_ELEMS;
                let mut d = [0u64; DIGEST_ELEMS];
                for j in 0..DIGEST_ELEMS {
                    let [lo, hi] = pairs[base + j];
                    d[j] = u64::from(lo) | (u64::from(hi) << 32);
                }
                out.push(d);
            }
            out
        };
        drop(unmap_guard);

        Ok(fold_merkle_digests_cpu(&digests))
    }

    /// Compute the exact 5-element L0 commitment from an already-built `H × 22` program
    /// matrix using double-buffered CPU Coset-DFT overlapped with GPU Tip5 Merkle hashing.
    pub fn commit_program(
        &self,
        program: RowMajorMatrix<Goldilocks>,
    ) -> Result<[Goldilocks; DIGEST_ELEMS], String> {
        let h = program.height();
        if !h.is_power_of_two() || program.width() != PROGRAM_WIDTH {
            return Err(format!(
                "invalid L0 program dimensions {}x{}",
                h,
                program.width()
            ));
        }

        if h < WG_SIZE * 4 {
            return Ok(fast_l0_commitment_from_program(program));
        }

        let input_bytes = (h as u64)
            .checked_mul(PROGRAM_WIDTH as u64)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| "L0 coset block byte size overflow".to_string())?;
        if input_bytes > self.max_storage_binding_bytes {
            return Err(format!(
                "L0 coset block ({input_bytes} bytes) exceeds GPU max_storage_buffer_binding_size ({})",
                self.max_storage_binding_bytes
            ));
        }
        if input_bytes > self.max_buffer_size {
            return Err(format!(
                "L0 coset block ({input_bytes} bytes) exceeds GPU max_buffer_size ({})",
                self.max_buffer_size
            ));
        }

        let log_h = h.trailing_zeros() as usize;
        let profile = CircuitConfig::for_layer0_trace(h);
        let log_blowup = profile.log_blowup as usize;
        let shifts = coset_block_shifts(log_h, log_blowup);
        let blowup = shifts.len();

        let dft = shared_dft();
        let coeffs = dft.idft_batch(program);

        let mut ws = self.workspace.lock();
        let total_elems = h * PROGRAM_WIDTH;

        self.ensure_slot(&mut ws.slots[0], h);
        self.ensure_slot(&mut ws.slots[1], h);

        let mut block_roots = vec![[0u64; DIGEST_ELEMS]; blowup];
        let mut scratch = vec![Goldilocks::ZERO; total_elems];
        let mut pending: Option<(usize, usize, usize)> = None;

        for (q, &total_shift) in shifts.iter().enumerate().take(blowup - 1) {
            scratch
                .par_chunks_mut(65_536)
                .zip(coeffs.values.par_chunks(65_536))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            let mat_in = RowMajorMatrix::new(scratch, PROGRAM_WIDTH);
            let evals_q = dft.coset_dft_batch(mat_in, total_shift).bit_reverse_rows();

            let slot_idx = q & 1;
            let rem_digests = if let Some(slot) = ws.slots[slot_idx].as_ref() {
                self.submit_coset_block(slot, &evals_q.values, h)?
            } else {
                0
            };
            scratch = evals_q.values;

            if let Some((prev_q, prev_slot_idx, prev_rem)) = pending.take() {
                if let Some(prev_slot) = ws.slots[prev_slot_idx].as_ref() {
                    block_roots[prev_q] = self.readback_and_fold(prev_slot, prev_rem)?;
                }
            }
            pending = Some((q, slot_idx, rem_digests));
        }

        drop(scratch);

        let last_q = blowup - 1;
        let last_shift = shifts[last_q];
        let evals_last = dft.coset_dft_batch(coeffs, last_shift).bit_reverse_rows();

        let last_slot_idx = last_q & 1;
        let last_rem = if let Some(slot) = ws.slots[last_slot_idx].as_ref() {
            self.submit_coset_block(slot, &evals_last.values, h)?
        } else {
            0
        };
        drop(evals_last);

        if let Some((prev_q, prev_slot_idx, prev_rem)) = pending.take() {
            if let Some(prev_slot) = ws.slots[prev_slot_idx].as_ref() {
                block_roots[prev_q] = self.readback_and_fold(prev_slot, prev_rem)?;
            }
        }
        if let Some(last_slot) = ws.slots[last_slot_idx].as_ref() {
            block_roots[last_q] = self.readback_and_fold(last_slot, last_rem)?;
        }

        let root_u64 = fold_merkle_digests_cpu(&block_roots);
        Ok([
            <Goldilocks as QuotientMap<u64>>::from_int(root_u64[0]),
            <Goldilocks as QuotientMap<u64>>::from_int(root_u64[1]),
            <Goldilocks as QuotientMap<u64>>::from_int(root_u64[2]),
            <Goldilocks as QuotientMap<u64>>::from_int(root_u64[3]),
            <Goldilocks as QuotientMap<u64>>::from_int(root_u64[4]),
        ])
    }
}

/// Returns `true` if a portable `wgpu` GPU adapter initialized cleanly.
pub fn gpu_available() -> bool {
    GpuL0Context::global().is_ok()
}

/// Returns the active GPU adapter name (e.g. `"Apple M4 Max (Metal)"`) if available.
pub fn gpu_adapter_name() -> Option<&'static str> {
    GpuL0Context::global().ok().map(GpuL0Context::adapter_name)
}

/// Compute the exact 5-element L0 commitment from an already-built `H × 22` program
/// matrix using Tier 2 portable `wgpu` GPU acceleration.
pub fn gpu_l0_commitment_from_program(
    program: RowMajorMatrix<Goldilocks>,
) -> Result<[Goldilocks; DIGEST_ELEMS], String> {
    GpuL0Context::global()?.commit_program(program)
}

/// End-to-end Tier 2 GPU L0 preprocessed program commitment.
pub fn gpu_l0_commitment(
    params: &ZkParams,
    strip_schedule: &StripIndexSchedule,
    bp: &BlockPublic,
    trace_len: usize,
    rules: ProofRules,
) -> Result<[Goldilocks; DIGEST_ELEMS], String> {
    let ctx = GpuL0Context::global()?;
    let program = build_canonical_program_fast(params, strip_schedule, bp, trace_len, rules)?;
    ctx.commit_program(program)
}

/// Diagnostic benchmark report comparing Tier 2 GPU vs Tier 1 CPU AI-PoW L0 commitment.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GpuSelfTestReport {
    pub adapter_name: String,
    pub rows: usize,
    pub gpu_ms: f64,
    pub cpu_ms: f64,
    pub speedup: f64,
    pub digest_match: bool,
    pub digest_u64: [u64; DIGEST_ELEMS],
}

/// Pure diagnostic self-test verifying Tier 2 GPU vs Tier 1 CPU bit-for-bit parity on a
/// deterministic `rows × 22` Goldilocks matrix (`rows` must be a power of 2 in `1024..=524_288`).
pub fn gpu_l0_self_test(rows: usize) -> Result<GpuSelfTestReport, String> {
    if !rows.is_power_of_two() || !(1024..=524_288).contains(&rows) {
        return Err(format!("invalid self-test rows {rows}: expected power of 2 in 1024..=524288"));
    }
    let ctx = GpuL0Context::global()?;
    let total = rows * PROGRAM_WIDTH;
    let mut vals = Vec::with_capacity(total);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..total {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        vals.push(<Goldilocks as QuotientMap<u64>>::from_int(state));
    }
    let mat_gpu = RowMajorMatrix::new(vals.clone(), PROGRAM_WIDTH);
    let mat_cpu = RowMajorMatrix::new(vals, PROGRAM_WIDTH);

    let t0 = std::time::Instant::now();
    let gpu_digest = ctx.commit_program(mat_gpu)?;
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = std::time::Instant::now();
    let cpu_digest = fast_l0_commitment_from_program(mat_cpu);
    let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let digest_u64 = [
        gpu_digest[0].as_canonical_u64(),
        gpu_digest[1].as_canonical_u64(),
        gpu_digest[2].as_canonical_u64(),
        gpu_digest[3].as_canonical_u64(),
        gpu_digest[4].as_canonical_u64(),
    ];
    let digest_match = gpu_digest == cpu_digest;
    let speedup = if gpu_ms > 0.0 { cpu_ms / gpu_ms } else { 0.0 };

    Ok(GpuSelfTestReport {
        adapter_name: ctx.adapter_name().to_string(),
        rows,
        gpu_ms,
        cpu_ms,
        speedup,
        digest_match,
        digest_u64,
    })
}
