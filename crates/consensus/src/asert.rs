//! Exact Nockchain difficulty adjustment (`aserti3-2d` + pre-ASERT epoch retargeting),
//! dual-puzzle anchor schedules (`%zk` and `%ai`), median-time-past (MTP), and
//! cross-puzzle accumulated work (`block-work-at`).
//!
//! Matches `hoon/apps/dumbnet/lib/asert.hoon`, `hoon/apps/dumbnet/lib/consensus.hoon`,
//! and `hoon/common/tx-engine.hoon` bit-for-bit.

use nockr_primitives::block::PuzzleKind;
use nockr_primitives::constants::{
    ai_work_exchange_rate, is_dual_puzzle_asert_reset_height, ASERT_65499_ANCHOR_MIN_TS,
    ASERT_PHASE_HEIGHT, BLOCKS_PER_EPOCH, CANONICAL_POW_POLY_HEIGHT,
    CONSENSUS_BATCH_PHASE_HEIGHT, GENESIS_TARGET_ATOM, HARDEN_PHASE_HEIGHT,
    LOGOS_DUAL_PUZZLE_HEIGHT, MAX_AI_TARGET_ATOM, MAX_TARGET_ATOM, PROOF_V3_START_HEIGHT,
    TARGET_EPOCH_DURATION_SECS, TWO_192, TWO_256, TWO_291, ZK_POW_V5_PHASE_HEIGHT,
};
use num_bigint::BigUint;
use num_traits::{One, Zero};

pub const ASERT_RBITS: u32 = 16;
pub const ASERT_RADIX: u64 = 1u64 << ASERT_RBITS; // 65536
/// Exact mainnet ASERT half-life (`tx-engine-1.hoon:408, 435, 475`): 12 hours = 43,200 s.
pub const ASERT_HALF_LIFE_SECS: u64 = 12 * 3_600; // 43,200 s (12 hours)

/// Anchor row in the per-puzzle ASERT schedule (`consensus.hoon:387-419`).
#[derive(Clone, Debug)]
pub struct AsertAnchorSpec {
    pub activation_height: u64,
    pub anchor_target: BigUint,
    /// If `Some`, fixed anchor timestamp in Nockchain `@da` seconds; if `None`,
    /// resolved dynamically as the anchor block (`activation_height - 1`)'s MTP.
    pub fixed_min_timestamp: Option<u64>,
    pub ideal_block_time: u64,
    pub half_life: u64,
    pub max_target: BigUint,
}

/// Active ASERT anchor row for `(puzzle, child_height)` (`consensus.hoon:402-446`).
pub fn active_asert_anchor(puzzle: PuzzleKind, child_height: u64) -> Option<AsertAnchorSpec> {
    match puzzle {
        PuzzleKind::Zk => {
            if child_height >= CONSENSUS_BATCH_PHASE_HEIGHT {
                // 100 billion Tip5 hashes/s, 500s ideal
                let denom = BigUint::from(100_000_000_000u128 * 500u128);
                Some(AsertAnchorSpec {
                    activation_height: CONSENSUS_BATCH_PHASE_HEIGHT,
                    anchor_target: &*MAX_TARGET_ATOM / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 500,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else if child_height >= HARDEN_PHASE_HEIGHT {
                // 2,000 * 28,000,000 hashes/s, 500s ideal
                let denom = BigUint::from(2_000u128 * 28_000_000u128 * 500u128);
                Some(AsertAnchorSpec {
                    activation_height: HARDEN_PHASE_HEIGHT,
                    anchor_target: &*MAX_TARGET_ATOM / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 500,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else if child_height >= ZK_POW_V5_PHASE_HEIGHT {
                // 2,000 * 388,800,000 hashes/s, 500s ideal
                let denom = BigUint::from(2_000u128 * 388_800_000u128 * 500u128);
                Some(AsertAnchorSpec {
                    activation_height: ZK_POW_V5_PHASE_HEIGHT,
                    anchor_target: &*MAX_TARGET_ATOM / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 500,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else if child_height >= LOGOS_DUAL_PUZZLE_HEIGHT {
                // Logos post-AI ZK lane (`tx-engine-1.hoon:427-439`):
                // anchor target = floor(375 * 2^291 / 214), ideal = 214s, dynamic anchor MTP.
                let anchor_target = (&*TWO_291 * BigUint::from(375u64)) / BigUint::from(214u64);
                Some(AsertAnchorSpec {
                    activation_height: LOGOS_DUAL_PUZZLE_HEIGHT,
                    anchor_target,
                    fixed_min_timestamp: None,
                    ideal_block_time: 214,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else if child_height >= PROOF_V3_START_HEIGHT {
                // `consensus.hoon:408`: 3,000,000 proofs/s, ideal = 150s
                let denom = BigUint::from(3_000_000u128 * 150u128);
                Some(AsertAnchorSpec {
                    activation_height: PROOF_V3_START_HEIGHT,
                    anchor_target: &*MAX_TARGET_ATOM / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 150,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else if child_height >= CANONICAL_POW_POLY_HEIGHT {
                // `consensus.hoon:409`: 3,000,000 proofs/s, ideal = 150s
                let denom = BigUint::from(3_000_000u128 * 150u128);
                Some(AsertAnchorSpec {
                    activation_height: CANONICAL_POW_POLY_HEIGHT,
                    anchor_target: &*MAX_TARGET_ATOM / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 150,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else if child_height >= ASERT_PHASE_HEIGHT {
                // `tx-engine-1.hoon:402-413`: 2^291, ideal = 150s, hardcoded anchor min-ts at 65,499!
                Some(AsertAnchorSpec {
                    activation_height: ASERT_PHASE_HEIGHT,
                    anchor_target: TWO_291.clone(),
                    fixed_min_timestamp: Some(ASERT_65499_ANCHOR_MIN_TS),
                    ideal_block_time: 150,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_TARGET_ATOM.clone(),
                })
            } else {
                None
            }
        }
        PuzzleKind::Ai => {
            if child_height >= CONSENSUS_BATCH_PHASE_HEIGHT {
                // 20 ExaMAC/s, 214s ideal
                let denom = BigUint::from(20_000_000_000_000_000_000u128 * 214u128);
                Some(AsertAnchorSpec {
                    activation_height: CONSENSUS_BATCH_PHASE_HEIGHT,
                    anchor_target: &*TWO_256 / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 214,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_AI_TARGET_ATOM.clone(),
                })
            } else if child_height >= HARDEN_PHASE_HEIGHT {
                // 10 ExaMAC/s, 214s ideal
                let denom = BigUint::from(10_000_000_000_000_000_000u128 * 214u128);
                Some(AsertAnchorSpec {
                    activation_height: HARDEN_PHASE_HEIGHT,
                    anchor_target: &*TWO_256 / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 214,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_AI_TARGET_ATOM.clone(),
                })
            } else if child_height >= ZK_POW_V5_PHASE_HEIGHT {
                let denom = BigUint::from(10_000_000_000_000_000_000u128 * 214u128);
                Some(AsertAnchorSpec {
                    activation_height: ZK_POW_V5_PHASE_HEIGHT,
                    anchor_target: &*TWO_256 / denom,
                    fixed_min_timestamp: None,
                    ideal_block_time: 214,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_AI_TARGET_ATOM.clone(),
                })
            } else if child_height >= LOGOS_DUAL_PUZZLE_HEIGHT {
                // `tx-engine-1.hoon:451-479`: 2^192, ideal = 500s, dynamic anchor MTP.
                Some(AsertAnchorSpec {
                    activation_height: LOGOS_DUAL_PUZZLE_HEIGHT,
                    anchor_target: TWO_192.clone(),
                    fixed_min_timestamp: None,
                    ideal_block_time: 500,
                    half_life: ASERT_HALF_LIFE_SECS,
                    max_target: MAX_AI_TARGET_ATOM.clone(),
                })
            } else {
                None
            }
        }
    }
}

/// Exact `++poly-factor:asert` (`asert.hoon:31-42`):
/// `frac` in `[0, 65536)` -> returns `2^(frac/65536) * 65536` as integer in `[65536, 131072)`.
#[inline]
pub fn asert_poly_factor(frac: u64) -> u64 {
    debug_assert!(frac < ASERT_RADIX);
    let f = frac as u128;
    let f2 = f * f;
    let f3 = f2 * f;
    let num = 195_766_423_245_049u128 * f + 971_821_376u128 * f2 + 5_127u128 * f3;
    let rounded = (num + (1u128 << 47)) >> 48;
    ASERT_RADIX + (rounded as u64)
}

/// Exact `++compute-exponent:asert` (`asert.hoon:53-70`):
/// Returns `(non_negative, magnitude)`.
pub fn asert_compute_exponent(
    time_diff_non_neg: bool,
    time_diff_mag: u64,
    blocks_since_anchor: u64,
    ideal_block_time: u64,
    half_life: u64,
) -> (bool, u128) {
    let ideal_total = (ideal_block_time as u128) * (blocks_since_anchor.saturating_sub(1) as u128);
    let td = time_diff_mag as u128;
    let hl = half_life as u128;
    let radix = ASERT_RADIX as u128;
    if time_diff_non_neg {
        if td >= ideal_total {
            let delta = td - ideal_total;
            (true, (delta * radix) / hl)
        } else {
            let delta = ideal_total - td;
            (false, (delta * radix) / hl)
        }
    } else {
        let delta = td + ideal_total;
        (false, (delta * radix) / hl)
    }
}

/// Exact `++decompose-exponent:asert` (`asert.hoon:79-89`):
/// Floor-towards-`-inf` split into `(shifts_non_neg, shifts_mag, frac)` with `frac in [0, 65536)`.
pub fn asert_decompose_exponent(exp_non_neg: bool, exp_mag: u128) -> (bool, u128, u64) {
    let radix = ASERT_RADIX as u128;
    let rem_mag = (exp_mag % radix) as u64;
    let quo_mag = exp_mag >> ASERT_RBITS;
    if exp_non_neg {
        (true, quo_mag, rem_mag)
    } else if rem_mag == 0 {
        (false, quo_mag, 0)
    } else {
        (false, quo_mag + 1, ASERT_RADIX - rem_mag)
    }
}

/// Exact `++compute-target:asert` (`asert.hoon:101-151`).
///
/// Preconditions: `current_height > anchor_height`, `anchor_target > 0`.
#[allow(clippy::too_many_arguments)]
pub fn compute_asert_target(
    anchor_target: &BigUint,
    anchor_min_timestamp: u64,
    anchor_height: u64,
    current_min_timestamp: u64,
    current_height: u64,
    ideal_block_time: u64,
    half_life: u64,
    max_target: &BigUint,
) -> BigUint {
    debug_assert!(current_height > anchor_height);
    debug_assert!(!anchor_target.is_zero());

    let time_diff_non_neg = current_min_timestamp >= anchor_min_timestamp;
    let time_diff_mag = if time_diff_non_neg {
        current_min_timestamp - anchor_min_timestamp
    } else {
        anchor_min_timestamp - current_min_timestamp
    };
    let blocks_since_anchor = current_height - anchor_height;

    let (exp_non_neg, exp_mag) = asert_compute_exponent(
        time_diff_non_neg,
        time_diff_mag,
        blocks_since_anchor,
        ideal_block_time,
        half_life,
    );
    let (shifts_non_neg, shifts_mag, frac) = asert_decompose_exponent(exp_non_neg, exp_mag);
    let factor = asert_poly_factor(frac);
    let unshifted = anchor_target * BigUint::from(factor);
    let max_bits = max_target.bits();

    let result = if shifts_non_neg {
        let cap = max_bits + (ASERT_RBITS as u64) + 2;
        let eff = shifts_mag.min(cap as u128) as usize;
        (unshifted << eff) >> (ASERT_RBITS as usize)
    } else {
        let unshifted_bits = unshifted.bits();
        if shifts_mag >= unshifted_bits as u128 {
            BigUint::zero()
        } else {
            (unshifted >> (shifts_mag as usize)) >> (ASERT_RBITS as usize)
        }
    };

    if result.is_zero() {
        BigUint::one()
    } else if &result > max_target {
        max_target.clone()
    } else {
        result
    }
}

/// Exact pre-ASERT epoch retargeting (`height < 65_500`, `consensus.hoon:365-384`).
pub fn compute_legacy_epoch_target(
    prev_target: &BigUint,
    epoch_duration_secs: u64,
) -> BigUint {
    let quarter = TARGET_EPOCH_DURATION_SECS / 4; // 302_400
    let quadruple = TARGET_EPOCH_DURATION_SECS * 4; // 4_838_400
    let capped = epoch_duration_secs.clamp(quarter, quadruple);
    let next = (prev_target * BigUint::from(capped)) / BigUint::from(TARGET_EPOCH_DURATION_SECS);
    if next.is_zero() {
        BigUint::one()
    } else if next > *MAX_TARGET_ATOM {
        MAX_TARGET_ATOM.clone()
    } else {
        next
    }
}

/// Expected `epoch_counter` at `height` given `parent_epoch_counter`.
/// Pre-ASERT (`height < 65_500`): wraps modulo `2016`.
/// Post-ASERT (`height >= 65_500`): increments or resets at ASERT boundaries (`consensus.hoon`).
pub fn expected_legacy_epoch_counter(height: u64, parent_epoch_counter: u64) -> u64 {
    if height == 0 || parent_epoch_counter + 1 >= BLOCKS_PER_EPOCH {
        0
    } else {
        parent_epoch_counter + 1
    }
}

/// Exact `++block-work-at:page` (`tx-engine.hoon:397-443`).
///
/// Computes the exact expected work contributed by a block at `height` mined by `puzzle`
/// at `target`, priced in the height-selected ZK work unit. Floored at `1`.
pub fn block_work_at(height: u64, puzzle: PuzzleKind, target: &BigUint) -> BigUint {
    let denom_t = target + BigUint::one();
    if height < LOGOS_DUAL_PUZZLE_HEIGHT || puzzle == PuzzleKind::Zk {
        let raw = &*MAX_TARGET_ATOM / denom_t;
        if raw.is_zero() {
            BigUint::one()
        } else {
            raw
        }
    } else {
        let rate = BigUint::from(ai_work_exchange_rate(height));
        let raw = &*TWO_256 / (rate * denom_t);
        if raw.is_zero() {
            BigUint::one()
        } else {
            raw
        }
    }
}

/// Compute median-of-11 (MTP) timestamp from the up-to-11 most recent block timestamps,
/// matching `++median` in `hoon/common/ztd/one.hoon:724-749` bit-for-bit:
/// odd length -> `sorted[n / 2]`; even length -> `floor((sorted[n/2 - 1] + sorted[n/2]) / 2)`
/// (computed in `u128` to avoid overflow on Urbit `@da` seconds `~9.22e18`).
pub fn median_time_past(recent_timestamps: &[u64]) -> u64 {
    if recent_timestamps.is_empty() {
        return 0;
    }
    let mut sorted = recent_timestamps.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        let lo = sorted[n / 2 - 1] as u128;
        let hi = sorted[n / 2] as u128;
        ((lo + hi) / 2) as u64
    }
}

/// Update the rolling window of up to 11 timestamps after appending `new_timestamp`.
pub fn push_recent_timestamp(prev: &[u64], new_timestamp: u64) -> Vec<u64> {
    let mut out = Vec::with_capacity(11);
    let keep = prev.len().min(10);
    out.extend_from_slice(&prev[prev.len() - keep..]);
    out.push(new_timestamp);
    out
}

/// Helper: check whether `child_height` resets dual-puzzle virtual counts.
#[inline]
pub fn resets_dual_puzzle_state(child_height: u64) -> bool {
    is_dual_puzzle_asert_reset_height(child_height)
}

/// Pre-screening plausibility bound for parentless ZK-PoW headers during mainnet tip discovery
/// or competing-fork gossip (only applied when `verify_pow && enforce_checkpoints`).
///
/// Rejects `0` or `> MAX_TARGET_ATOM` unconditionally, and prevents trivial `MAX_TARGET_ATOM`
/// one-shot ZK forgeries from forcing STARK verification or ancestor chases:
/// - With a local canonical reference ZK target, allows up to `2^10` (1024x) difficulty easing
///   (~10 ASERT half-lives = 5 full days without a block), clamped at `MAX_TARGET_ATOM`.
/// - Without a local reference ZK target (empty store tip discovery), caps at
///   `GENESIS_TARGET_ATOM` (`MAX_TARGET_ATOM >> 14`, the easiest mainnet ZK target).
pub fn is_plausible_parentless_zk_target(
    claimed_target: &BigUint,
    local_ref_zk_target: Option<&BigUint>,
) -> bool {
    if claimed_target.is_zero() || claimed_target > &*MAX_TARGET_ATOM {
        return false;
    }
    let ceiling = match local_ref_zk_target {
        Some(ref_t) if !ref_t.is_zero() => {
            let drifted = ref_t << 10usize;
            if drifted > *MAX_TARGET_ATOM {
                MAX_TARGET_ATOM.clone()
            } else {
                drifted
            }
        }
        _ => GENESIS_TARGET_ATOM.clone(),
    };
    claimed_target <= &ceiling
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poly_factor_bounds_and_endpoints() {
        assert_eq!(asert_poly_factor(0), ASERT_RADIX);
        assert_eq!(asert_poly_factor(ASERT_RADIX - 1), 2 * ASERT_RADIX - 1);
        // 2^0.5 * 65536 ≈ 92681.9
        let mid = asert_poly_factor(ASERT_RADIX / 2);
        assert!((92_600..=92_760).contains(&mid), "mid={mid}");
    }

    #[test]
    fn decompose_negative_rounds_toward_neg_inf() {
        // -5 with radix 65536 -> shifts = -1, frac = 65531
        let (sign, mag, frac) = asert_decompose_exponent(false, 5);
        assert!(!sign);
        assert_eq!(mag, 1);
        assert_eq!(frac, ASERT_RADIX - 5);

        // -65536 -> shifts = -1, frac = 0
        let (sign, mag, frac) = asert_decompose_exponent(false, ASERT_RADIX as u128);
        assert!(!sign);
        assert_eq!(mag, 1);
        assert_eq!(frac, 0);
    }

    #[test]
    fn asert_on_schedule_preserves_anchor_target() {
        let anchor = BigUint::from(1u8) << 200;
        let t0 = 1_760_000_000u64;
        // Block 11 after anchor, parent at anchor + 10*600s -> exponent == 0 -> exact anchor!
        let next = compute_asert_target(
            &anchor,
            t0,
            100,
            t0 + 10 * 600,
            111,
            600,
            ASERT_HALF_LIFE_SECS,
            &MAX_TARGET_ATOM,
        );
        assert_eq!(next, anchor);
    }

    #[test]
    fn asert_one_half_life_slow_doubles_target() {
        let anchor = BigUint::from(1u8) << 200;
        let t0 = 1_760_000_000u64;
        // 1 block after anchor, elapsed = half_life -> exponent = +1 -> target doubles!
        let next = compute_asert_target(
            &anchor,
            t0,
            100,
            t0 + ASERT_HALF_LIFE_SECS,
            101,
            600,
            ASERT_HALF_LIFE_SECS,
            &MAX_TARGET_ATOM,
        );
        assert_eq!(next, &anchor << 1);
    }

    #[test]
    fn asert_one_half_life_fast_halves_target() {
        let anchor = BigUint::from(1u8) << 200;
        let t0 = 1_760_000_000u64;
        // 1 block after anchor, elapsed = -half_life -> exponent = -1 -> target halves!
        let next = compute_asert_target(
            &anchor,
            t0 + ASERT_HALF_LIFE_SECS,
            100,
            t0,
            101,
            600,
            ASERT_HALF_LIFE_SECS,
            &MAX_TARGET_ATOM,
        );
        assert_eq!(next, &anchor >> 1);
    }
}
