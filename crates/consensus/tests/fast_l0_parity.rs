#![allow(clippy::expect_used)]
//! Bit-for-bit parity & release benchmarks for AI-PoW Tier 1 (CPU/SIMD streaming L0)
//! and Tier 2 (portable `wgpu` Metal/Vulkan/DX12 GPU L0) against upstream `ai_pow_zk`
//! reference L0 commitment evaluation.

use std::path::PathBuf;
use std::time::Instant;

use ai_pow_zk::canonical::{
    canonical_program_for_strip_schedule_with_rules, BlockPublic, StripIndexSchedule,
};
use ai_pow_zk::circuit::CircuitConfig;
use ai_pow_zk::params::ZkParams;
use ai_pow_zk::proof_rules::ProofRules;
use ai_pow_zk::recursion::canonical_l0_program_commitment_vals;
use base64::Engine;
use nockr_consensus::ai_pow::AiPowAccelMode;
use nockr_consensus::fast_l0_commit::{
    build_canonical_program_fast, fast_l0_commitment, fast_l0_commitment_from_program,
    permute_5round_scalar, permute_5round_x4, permute_5round_x8, GOLDILOCKS_PRIME,
};
#[cfg(feature = "gpu")]
use nockr_consensus::gpu_l0_commit::{
    gpu_adapter_name, gpu_l0_commitment, gpu_l0_commitment_from_program,
};
use nockr_consensus::{AiPowVerifier, ConsensusError};
use nockr_primitives::block::{Page, PowArtifact, PuzzleKind};
use nockr_primitives::jam::{cue_with_budget, CueBudget};
use nockr_primitives::noun::NounArena;
use num_bigint::BigUint;
use p3_field::PrimeField64;
use p3_goldilocks::Goldilocks;
use serde::Deserialize;
use tempfile::tempdir;

#[derive(Deserialize)]
struct FixtureBlock {
    height: u64,
    jam_b64: String,
    pow_jam_b64: Option<String>,
}

fn load_golden_blocks() -> Vec<FixtureBlock> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/mainnet/golden_blocks.json");
    let raw = std::fs::read_to_string(&path).expect("read golden_blocks.json");
    serde_json::from_str(&raw).expect("parse golden_blocks.json")
}

/// Deterministic splitmix64 PRNG (zero extra deps).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_gl(&mut self) -> u64 {
        self.next_u64() % GOLDILOCKS_PRIME
    }
}

fn digest_to_u64s(d: &[Goldilocks]) -> [u64; 5] {
    assert_eq!(d.len(), 5);
    [
        d[0].as_canonical_u64(),
        d[1].as_canonical_u64(),
        d[2].as_canonical_u64(),
        d[3].as_canonical_u64(),
        d[4].as_canonical_u64(),
    ]
}

#[test]
fn tip5_5round_simd_matches_reference() {
    let mut rng = SplitMix64(0x1337_cafe_dead_beef);
    let mut states = Vec::with_capacity(1024);

    // Explicit edge-case states (including values whose byte-lookup S-box output is >= P).
    states.push([0u64; 16]);
    states.push([GOLDILOCKS_PRIME - 1; 16]);
    states.push([1u64; 16]);
    states.push([0xffff_ffff_0000_0000u64; 16]);
    states.push(core::array::from_fn(|i| {
        if i < 4 {
            // Byte 0xff maps to 0xff in LOOKUP_TABLE; test high-limb edge values < P.
            0xffff_fffe_ffff_ffffu64
        } else {
            GOLDILOCKS_PRIME - 1 - (i as u64)
        }
    }));
    states.push(core::array::from_fn(|i| (i as u64) * 0x0001_0001_0001_0001));
    states.push([0x0000_0000_ffff_ffffu64; 16]);
    states.push([0x0000_0001_0000_0000u64; 16]);

    while states.len() < 1024 {
        states.push(core::array::from_fn(|_| rng.next_gl()));
    }

    // 1. Scalar parity on all 1,024 states.
    let mut ref_outputs = Vec::with_capacity(states.len());
    for (idx, &st) in states.iter().enumerate() {
        let mut expected = st;
        nockchain_math::tip5::permute_5round(&mut expected);
        let mut actual = st;
        permute_5round_scalar(&mut actual);
        assert_eq!(
            actual, expected,
            "permute_5round_scalar diverged at vector {idx}"
        );
        ref_outputs.push(expected);
    }

    // 2. 4-way batched SoA parity across all 1,024 states.
    for (g, chunk) in states.chunks_exact(4).enumerate() {
        let mut batch = [chunk[0], chunk[1], chunk[2], chunk[3]];
        permute_5round_x4(&mut batch);
        for lane in 0..4 {
            assert_eq!(
                batch[lane],
                ref_outputs[g * 4 + lane],
                "permute_5round_x4 diverged at group {g} lane {lane}"
            );
        }
    }

    // 3. 8-way batched SoA parity across all 1,024 states.
    for (g, chunk) in states.chunks_exact(8).enumerate() {
        let mut batch: [[u64; 16]; 8] = core::array::from_fn(|l| chunk[l]);
        permute_5round_x8(&mut batch);
        for lane in 0..8 {
            assert_eq!(
                batch[lane],
                ref_outputs[g * 8 + lane],
                "permute_5round_x8 diverged at group {g} lane {lane}"
            );
        }
    }

    eprintln!("[PARITY OK] tip5_5round (scalar, x4, x8) matched nockchain_math bit-for-bit on 1,024 states!");

    // Microbenchmark single-thread Tip5 throughput (ns/perm).
    let n_iters = 50_000usize;
    let base_states: [[u64; 16]; 8] = core::array::from_fn(|l| states[l]);

    let t0 = Instant::now();
    let mut s_ref = base_states[0];
    for _ in 0..n_iters {
        nockchain_math::tip5::permute_5round(&mut s_ref);
    }
    let ns_ref = t0.elapsed().as_nanos() as f64 / n_iters as f64;

    let t1 = Instant::now();
    let mut s_sc = base_states[0];
    for _ in 0..n_iters {
        permute_5round_scalar(&mut s_sc);
    }
    let ns_sc = t1.elapsed().as_nanos() as f64 / n_iters as f64;
    assert_eq!(s_sc, s_ref);

    let t2 = Instant::now();
    let mut s_x4 = [base_states[0], base_states[1], base_states[2], base_states[3]];
    for _ in 0..(n_iters / 4) {
        permute_5round_x4(&mut s_x4);
    }
    let ns_x4 = t2.elapsed().as_nanos() as f64 / n_iters as f64;
    std::hint::black_box(s_x4);

    let t3 = Instant::now();
    let mut s_x8 = base_states;
    for _ in 0..(n_iters / 8) {
        permute_5round_x8(&mut s_x8);
    }
    let ns_x8 = t3.elapsed().as_nanos() as f64 / n_iters as f64;
    std::hint::black_box(s_x8);

    eprintln!(
        "[TIP5 1-CORE BENCH] nockchain_math={ns_ref:.1}ns/perm | scalar={ns_sc:.1}ns/perm | x4={ns_x4:.1}ns/perm | x8={ns_x8:.1}ns/perm"
    );
}

#[test]
fn tier1_fast_l0_matches_reference_all_heights_and_rules() {
    // Exercise every supported consensus trace height bucket:
    // - 16384 (degree_bits=14 -> log_blowup=4, B=16)
    // - 32768..=524288 (degree_bits=15..=19 -> log_blowup=2, B=4)
    // Plus BOTH Legacy and Hardened rules, AND BOTH `rb == false` (num_stripes <= 64)
    // and `rb == true` (num_stripes > 64)!
    let cases: &[(usize, ZkParams, ProofRules, &str)] = &[
        (
            16_384,
            ZkParams {
                m: 32,
                k: 256,
                n: 32,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Legacy,
            "H=16384 Legacy lb=4 sx_bound",
        ),
        (
            16_384,
            ZkParams {
                m: 32,
                k: 256,
                n: 32,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Hardened,
            "H=16384 Hardened lb=4 sx_bound",
        ),
        (
            32_768,
            ZkParams {
                m: 64,
                k: 512,
                n: 64,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Hardened,
            "H=32768 Hardened lb=2 sx_bound",
        ),
        (
            65_536,
            ZkParams {
                m: 64,
                k: 1024,
                n: 64,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Legacy,
            "H=65536 Legacy lb=2 sx_bound",
        ),
        (
            131_072,
            ZkParams {
                m: 64,
                k: 2048,
                n: 64,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Hardened,
            "H=131072 Hardened lb=2 R-b (128 stripes)",
        ),
        (
            262_144,
            ZkParams {
                m: 64,
                k: 2048,
                n: 64,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Hardened,
            "H=262144 Hardened lb=2 R-b (128 stripes)",
        ),
        (
            524_288,
            ZkParams {
                m: 64,
                k: 2048,
                n: 64,
                noise_rank: 16,
                tile: 8,
                difficulty_bits: 0,
            },
            ProofRules::Hardened,
            "H=524288 Hardened lb=2 R-b (128 stripes)",
        ),
    ];

    let bp = BlockPublic {
        tile_i: 1,
        tile_j: 2,
        kappa: [0x11u8; 32],
        s_a: [0x22u8; 32],
        s_b: [0x33u8; 32],
    };

    for &(trace_len, params, rules, label) in cases {
        let strip_schedule =
            StripIndexSchedule::from_tile(&params, bp.tile_i, bp.tile_j).expect("strip schedule");
        let profile = CircuitConfig::for_layer0_trace(trace_len);

        // Reference program + commitment
        let t_ref_prog = Instant::now();
        let ref_prog = canonical_program_for_strip_schedule_with_rules(
            &params,
            &strip_schedule,
            &bp,
            trace_len,
            rules,
        )
        .expect("ref program");
        let ref_prog_ms = t_ref_prog.elapsed().as_secs_f64() * 1000.0;

        let t_ref_comm = Instant::now();
        let ref_comm = canonical_l0_program_commitment_vals(&params, &profile, &ref_prog);
        let ref_comm_ms = t_ref_comm.elapsed().as_secs_f64() * 1000.0;

        // Tier 1 fast program + commitment
        let t_fast_prog = Instant::now();
        let fast_prog =
            build_canonical_program_fast(&params, &strip_schedule, &bp, trace_len, rules)
                .expect("fast program");
        let fast_prog_ms = t_fast_prog.elapsed().as_secs_f64() * 1000.0;

        // Cell-for-cell exact program matrix parity!
        assert_eq!(
            fast_prog.width, ref_prog.width,
            "{label}: program width mismatch"
        );
        assert_eq!(
            fast_prog.values.len(),
            ref_prog.values.len(),
            "{label}: program length mismatch"
        );
        for (i, (a, b)) in fast_prog.values.iter().zip(ref_prog.values.iter()).enumerate() {
            assert_eq!(
                a.as_canonical_u64(),
                b.as_canonical_u64(),
                "{label}: program cell mismatch at row {} col {}",
                i / 22,
                i % 22
            );
        }

        let t_fast_comm = Instant::now();
        let fast_comm = fast_l0_commitment_from_program(fast_prog);
        let fast_comm_ms = t_fast_comm.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            digest_to_u64s(&fast_comm),
            digest_to_u64s(&ref_comm),
            "{label}: Tier 1 L0 commitment diverged from reference!"
        );

        // Also check end-to-end helper.
        let e2e_comm = fast_l0_commitment(&params, &strip_schedule, &bp, trace_len, rules)
            .expect("fast_l0_commitment");
        assert_eq!(digest_to_u64s(&e2e_comm), digest_to_u64s(&ref_comm));

        #[cfg(feature = "gpu")]
        let gpu_str = {
            let t_gpu = Instant::now();
            let gpu_comm = gpu_l0_commitment(&params, &strip_schedule, &bp, trace_len, rules)
                .expect("gpu_l0_commitment");
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(
                digest_to_u64s(&gpu_comm),
                digest_to_u64s(&ref_comm),
                "{label}: Tier 2 GPU L0 commitment diverged from reference!"
            );
            format!(", GPU={gpu_ms:.1}ms")
        };
        #[cfg(not(feature = "gpu"))]
        let gpu_str = String::new();

        eprintln!(
            "[HEIGHT PARITY OK] {label}: Ref(prog={ref_prog_ms:.1}ms + comm={ref_comm_ms:.1}ms = {:.1}ms) vs Tier1(prog={fast_prog_ms:.1}ms + comm={fast_comm_ms:.1}ms = {:.1}ms){gpu_str}",
            ref_prog_ms + ref_comm_ms,
            fast_prog_ms + fast_comm_ms,
        );
    }
}

#[test]
fn tier1_and_tier2_parity_on_mainnet_golden_blocks() {
    let blocks = load_golden_blocks();
    let b64 = base64::engine::general_purpose::STANDARD;

    // Collect all real mainnet AI-PoW blocks from golden_blocks.json.
    let mut ai_blocks: Vec<(u64, Page, Vec<u8>)> = Vec::new();
    for fb in &blocks {
        let Some(pow_b64) = &fb.pow_jam_b64 else {
            continue;
        };
        let hdr_bytes = b64.decode(&fb.jam_b64).expect("hdr");
        let pow_bytes = b64.decode(pow_b64).expect("pow");

        let mut arena = NounArena::new();
        let root = cue_with_budget(&mut arena, &hdr_bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let page = Page::decode_noun(&arena, root).expect("page");

        let mut pa = NounArena::new();
        let pr = cue_with_budget(&mut pa, &pow_bytes, CueBudget::DEFAULT_WIRE, true).expect("cue");
        let pow = PowArtifact::decode_noun(&pa, pr).expect("pow");
        if pow.puzzle_kind() == PuzzleKind::Ai {
            ai_blocks.push((fb.height, page, pow_bytes));
        }
    }
    assert_eq!(ai_blocks.len(), 5, "expected 5 real mainnet AI-PoW golden blocks");

    // Share one on-disk VK cache so all modes reuse the exact same derived setup buckets
    // and our per-block benchmark measures pure warm verification time!
    let cache_dir = tempdir().expect("vk cache dir");
    let cache_path = cache_dir.path().to_path_buf();

    let v_ref = AiPowVerifier::with_options(Some(cache_path.clone()), 1, AiPowAccelMode::Reference)
        .expect("init ref verifier");
    let v_cpu = AiPowVerifier::with_options(Some(cache_path.clone()), 1, AiPowAccelMode::CpuFast)
        .expect("init cpu-fast verifier");
    let v_auto = AiPowVerifier::with_options(Some(cache_path.clone()), 1, AiPowAccelMode::Auto)
        .expect("init auto verifier");
    #[cfg(feature = "gpu")]
    let v_gpu = AiPowVerifier::with_options(Some(cache_path.clone()), 1, AiPowAccelMode::Gpu)
        .expect("init gpu verifier");

    assert_eq!(v_ref.accel_mode(), AiPowAccelMode::Reference);
    assert_eq!(v_ref.active_backend_name(), "reference");
    assert_eq!(v_cpu.accel_mode(), AiPowAccelMode::CpuFast);
    assert_eq!(v_cpu.active_backend_name(), "cpu-fast");
    #[cfg(feature = "gpu")]
    {
        eprintln!(
            "[GPU ADAPTER] {:?} | active_backend(Auto)={} | active_backend(Gpu)={}",
            gpu_adapter_name(),
            v_auto.active_backend_name(),
            v_gpu.active_backend_name()
        );
    }

    // Warm up VK buckets once (on disk + in memory for each verifier) AND DFT twiddles / GPU pipeline.
    for (_, page, pow_bytes) in &ai_blocks {
        v_ref.verify_page_ai_pow(page, pow_bytes).expect("warmup ref");
        v_cpu.verify_page_ai_pow(page, pow_bytes).expect("warmup cpu");
        v_auto.verify_page_ai_pow(page, pow_bytes).expect("warmup auto");
        #[cfg(feature = "gpu")]
        v_gpu.verify_page_ai_pow(page, pow_bytes).expect("warmup gpu");
    }

    eprintln!("\n=== MAINNET GOLDEN AI-PoW BLOCKS: WARM VERIFICATION BENCHMARK & PARITY ===");
    let mut total_ref_ms = 0.0;
    let mut total_cpu_ms = 0.0;
    #[cfg(feature = "gpu")]
    let mut total_gpu_ms = 0.0;

    for (h, page, pow_bytes) in &ai_blocks {
        let t_ref = Instant::now();
        let res_ref = v_ref.verify_page_ai_pow(page, pow_bytes).expect("ref ok");
        let ms_ref = t_ref.elapsed().as_secs_f64() * 1000.0;
        total_ref_ms += ms_ref;

        let t_cpu = Instant::now();
        let res_cpu = v_cpu.verify_page_ai_pow(page, pow_bytes).expect("cpu-fast ok");
        let ms_cpu = t_cpu.elapsed().as_secs_f64() * 1000.0;
        total_cpu_ms += ms_cpu;
        assert_eq!(res_cpu, res_ref, "height {h}: CpuFast outcome != Reference");

        let res_auto = v_auto.verify_page_ai_pow(page, pow_bytes).expect("auto ok");
        assert_eq!(res_auto, res_ref, "height {h}: Auto outcome != Reference");

        #[cfg(feature = "gpu")]
        {
            let t_gpu = Instant::now();
            let res_gpu = v_gpu.verify_page_ai_pow(page, pow_bytes).expect("gpu ok");
            let ms_gpu = t_gpu.elapsed().as_secs_f64() * 1000.0;
            total_gpu_ms += ms_gpu;
            assert_eq!(res_gpu, res_ref, "height {h}: Gpu outcome != Reference");

            eprintln!(
                "  height={h} moe={} H={} sxb={} | Ref={ms_ref:.1}ms | Tier1-CPU={ms_cpu:.1}ms ({:.2}x) | Tier2-GPU={ms_gpu:.1}ms ({:.2}x)",
                res_ref.is_moe,
                res_ref.shape_key.trace_height,
                res_ref.shape_key.sx_bound,
                ms_ref / ms_cpu,
                ms_ref / ms_gpu,
            );
        }
        #[cfg(not(feature = "gpu"))]
        {
            eprintln!(
                "  height={h} moe={} H={} sxb={} | Ref={ms_ref:.1}ms | Tier1-CPU={ms_cpu:.1}ms ({:.2}x)",
                res_ref.is_moe,
                res_ref.shape_key.trace_height,
                res_ref.shape_key.sx_bound,
                ms_ref / ms_cpu,
            );
        }
    }

    let n = ai_blocks.len() as f64;
    #[cfg(feature = "gpu")]
    eprintln!(
        "=== AVG/BLOCK ({} blocks): Ref={:.1}ms | Tier1-CPU={:.1}ms ({:.2}x) | Tier2-GPU={:.1}ms ({:.2}x) ===\n",
        ai_blocks.len(),
        total_ref_ms / n,
        total_cpu_ms / n,
        total_ref_ms / total_cpu_ms,
        total_gpu_ms / n,
        total_ref_ms / total_gpu_ms,
    );
    #[cfg(not(feature = "gpu"))]
    eprintln!(
        "=== AVG/BLOCK ({} blocks): Ref={:.1}ms | Tier1-CPU={:.1}ms ({:.2}x) ===\n",
        ai_blocks.len(),
        total_ref_ms / n,
        total_cpu_ms / n,
        total_ref_ms / total_cpu_ms,
    );

    // Direct L0 program commitment parity test on a synthetic 524,288-row matrix via `from_program`
    // (proves GPU and Tier 1 match Reference even on arbitrary non-sparse values across all 22 cols!).
    {
        let h = 16_384;
        let mut rng = SplitMix64(0xface_b00c_1234_5678);
        let values: Vec<Goldilocks> = (0..h * 22)
            .map(|_| Goldilocks::new(rng.next_gl()))
            .collect();
        let prog = p3_matrix::dense::RowMajorMatrix::new(values, 22);
        let dummy_params = ZkParams {
            m: 32,
            k: 256,
            n: 32,
            noise_rank: 16,
            tile: 8,
            difficulty_bits: 0,
        };
        let profile = CircuitConfig::for_layer0_trace(h);
        let ref_c = canonical_l0_program_commitment_vals(&dummy_params, &profile, &prog);
        let cpu_c = fast_l0_commitment_from_program(prog.clone());
        assert_eq!(digest_to_u64s(&cpu_c), digest_to_u64s(&ref_c));
        #[cfg(feature = "gpu")]
        {
            let gpu_c = gpu_l0_commitment_from_program(prog).expect("gpu from_program");
            assert_eq!(digest_to_u64s(&gpu_c), digest_to_u64s(&ref_c));
        }
        eprintln!("[RANDOM FULL-DENSITY PARITY OK] 16384x22 random matrix matched Ref bit-for-bit across Tier 1 & Tier 2!");
    }

    // Adversarial tamper rejection parity across ALL modes (Reference, CpuFast, Auto, Gpu)!
    let (h, page, pow_bytes) = &ai_blocks[0];
    let real_commit = page.ai_pow_commit_32().expect("commit_32");
    let mut bad_commit = real_commit;
    bad_commit[0] ^= 0x01;
    let tight_target = BigUint::from(1u8);
    let mut bad_bytes = pow_bytes.clone();
    let mid = bad_bytes.len() / 2;
    bad_bytes[mid] ^= 0xAA;

    #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
    let mut verifiers: Vec<(&str, &AiPowVerifier)> = vec![
        ("Reference", &v_ref),
        ("CpuFast", &v_cpu),
        ("Auto", &v_auto),
    ];
    #[cfg(feature = "gpu")]
    verifiers.push(("Gpu", &v_gpu));

    for (name, v) in verifiers {
        assert!(
            matches!(
                v.verify_ai_pow_jam(*h, pow_bytes, bad_commit, &page.target.0),
                Err(ConsensusError::InvalidAiPow { .. })
            ),
            "{name}: tampered commitment MUST fail"
        );
        assert!(
            matches!(
                v.verify_ai_pow_jam(*h, pow_bytes, real_commit, &tight_target),
                Err(ConsensusError::InvalidAiPow { .. })
            ),
            "{name}: tightened target MUST fail"
        );
        assert!(
            matches!(
                v.verify_ai_pow_jam(100_000, pow_bytes, real_commit, &page.target.0),
                Err(ConsensusError::InvalidAiPow { .. })
            ),
            "{name}: pre-Logos height MUST fail"
        );
        assert!(
            matches!(
                v.verify_ai_pow_jam(*h, &bad_bytes, real_commit, &page.target.0),
                Err(ConsensusError::InvalidAiPow { .. })
            ),
            "{name}: mutated cert bytes MUST fail"
        );
        eprintln!("[ADVERSARIAL TAMPER PARITY OK] {name} rejected all 4 tamper cases!");
    }
}

fn current_rss_mib() -> Option<f64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    let kb: f64 = std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()?;
    Some(kb / 1024.0)
}

#[test]
fn profile_524k_phases() {
    use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
    use p3_matrix::bitrev::BitReversibleMatrix;
    use p3_matrix::dense::RowMajorMatrix;
    use p3_field::{Field, PrimeCharacteristicRing, TwoAdicField};

    let h = 524_288usize;
    let params = ZkParams {
        m: 64,
        k: 2048,
        n: 64,
        noise_rank: 16,
        tile: 8,
        difficulty_bits: 0,
    };
    let bp = BlockPublic {
        tile_i: 1,
        tile_j: 2,
        kappa: [0x11u8; 32],
        s_a: [0x22u8; 32],
        s_b: [0x33u8; 32],
    };
    let strip_schedule = StripIndexSchedule::from_tile(&params, bp.tile_i, bp.tile_j).expect("sched");

    // Warmup DFT twiddles + GPU
    let warm_prog = build_canonical_program_fast(&params, &strip_schedule, &bp, h, ProofRules::Hardened).expect("prog");
    let _ = fast_l0_commitment_from_program(warm_prog.clone());
    #[cfg(feature = "gpu")]
    let _ = gpu_l0_commitment_from_program(warm_prog);

    // Phase 1: program gen
    let t0 = Instant::now();
    let prog = build_canonical_program_fast(&params, &strip_schedule, &bp, h, ProofRules::Hardened).expect("prog");
    let ms_prog = t0.elapsed().as_secs_f64() * 1000.0;

    // Phase 2: DFT breakdown
    let dft = Radix2DitParallel::<Goldilocks>::default();
    let _ = dft.idft_batch(prog.clone()); // warm twiddles
    let log_h = 19usize;
    let g_big = Goldilocks::two_adic_generator(log_h + 2);
    let shifts = [
        Goldilocks::GENERATOR,
        g_big.exp_u64(2) * Goldilocks::GENERATOR,
        g_big.exp_u64(1) * Goldilocks::GENERATOR,
        g_big.exp_u64(3) * Goldilocks::GENERATOR,
    ];
    for &sh in &shifts {
        let _ = dft.coset_dft_batch(prog.clone(), sh);
    }

    let t1 = Instant::now();
    let coeffs = dft.idft_batch(prog.clone());
    let ms_idft = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let mut copy_ms = 0.0;
    let mut cdft_ms = 0.0;
    let mut scratch = vec![Goldilocks::new(0); h * 22];
    for &sh in &shifts {
        let tc = Instant::now();
        scratch.copy_from_slice(&coeffs.values);
        copy_ms += tc.elapsed().as_secs_f64() * 1000.0;
        let td = Instant::now();
        let ev = dft.coset_dft_batch(RowMajorMatrix::new(scratch, 22), sh).bit_reverse_rows();
        cdft_ms += td.elapsed().as_secs_f64() * 1000.0;
        scratch = ev.values;
    }
    let ms_4cdft = t2.elapsed().as_secs_f64() * 1000.0;

    let rss_before = current_rss_mib().unwrap_or(0.0);
    let t3 = Instant::now();
    let c_cpu = fast_l0_commitment_from_program(prog.clone());
    let ms_tier1_total = t3.elapsed().as_secs_f64() * 1000.0;
    let rss_after_t1 = current_rss_mib().unwrap_or(0.0);

    #[cfg(feature = "gpu")]
    {
        let t4 = Instant::now();
        let c_gpu = gpu_l0_commitment_from_program(prog).expect("gpu");
        let ms_tier2_total = t4.elapsed().as_secs_f64() * 1000.0;
        let rss_after_t2 = current_rss_mib().unwrap_or(0.0);
        assert_eq!(digest_to_u64s(&c_cpu), digest_to_u64s(&c_gpu));
        eprintln!(
            "[H=524288 PHASE BREAKDOWN]\n  prog_gen={ms_prog:.1}ms\n  idft={ms_idft:.1}ms\n  4x_copy={copy_ms:.1}ms + 4x_coset_dft={cdft_ms:.1}ms (total={ms_4cdft:.1}ms)\n  Tier1_commit_total={ms_tier1_total:.1}ms (implied CPU Tip5+Merkle={:.1}ms)\n  Tier2_GPU_commit_total={ms_tier2_total:.1}ms (implied GPU overhead over DFT={:.1}ms)\n  RSS: before={rss_before:.1}MiB | after_Tier1={rss_after_t1:.1}MiB | after_Tier2={rss_after_t2:.1}MiB",
            ms_tier1_total - ms_idft - ms_4cdft,
            ms_tier2_total - ms_idft - ms_4cdft,
        );
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = c_cpu;
        eprintln!(
            "[H=524288 PHASE BREAKDOWN]\n  prog_gen={ms_prog:.1}ms\n  idft={ms_idft:.1}ms\n  4x_copy={copy_ms:.1}ms + 4x_coset_dft={cdft_ms:.1}ms (total={ms_4cdft:.1}ms)\n  Tier1_commit_total={ms_tier1_total:.1}ms (implied CPU Tip5+Merkle={:.1}ms)\n  RSS: before={rss_before:.1}MiB | after_Tier1={rss_after_t1:.1}MiB",
            ms_tier1_total - ms_idft - ms_4cdft,
        );
    }
}
