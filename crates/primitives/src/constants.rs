//! Mainnet & testnet Nockchain consensus constants, fork schedule, emission curve,
//! ASERT anchors, sparse checkpoints, and `014-aletheia` protocol-fund parameters.

use num_bigint::BigUint;
use once_cell::sync::Lazy;

use crate::belt::PRIME;
use crate::tip5::Digest;

/// 1 NOCK = `2^16` = 65,536 nicks.
pub const NICKS_PER_NOCK: u64 = 1 << 16;

/// Maximum block size in bits (`compute-size-jam <= 16_000_000`, i.e., 2 MB).
pub const MAX_BLOCK_SIZE_BITS: u64 = 16_000_000;
/// Fixed block-id size budget in `compute-size-without-txs` (bits).
pub const MAX_BLOCK_ID_SIZE_BITS: u64 = 403;
/// Fixed ZK proof size budget in `compute-size-without-txs` (bits).
pub const MAX_ZK_PROOF_SIZE_BITS: u64 = 2_000_000;
/// Maximum single-transaction jammed bit length admitted to mempool and mining templates.
///
/// Matches legacy `nockchain` `heard-tx` (`inner.hoon:1538-1543`), which drops any transaction
/// whose size plus `compute-size-without-txs(*page:t)` (~2,000,488 bits) exceeds
/// `MAX_BLOCK_SIZE_BITS`. `13,936,000` bits leaves `63,512` bits of headroom below that ceiling.
pub const MAX_HOON_COMPAT_SINGLE_TX_BITS: u64 =
    MAX_BLOCK_SIZE_BITS - MAX_ZK_PROOF_SIZE_BITS - 64_000;
/// Maximum encoded jam positions (atoms + cells + backreferences) admitted to mempool and
/// mining templates.
///
/// Legacy `nockchain` P2P (`NETWORK_CUE_MAX_NODES = 1_000_000` in `messages.rs`) debits one
/// position for every encoded atom, cell, and backreference in a `[%heard-tx raw-tx]` payload
/// (+2 positions for the envelope). Capping canonical mined transactions at `999_000` prevents a
/// `nockchain-rs` miner from mining a transaction that Hoon peers drop at wire cue.
pub const MAX_HOON_COMPAT_TX_ENCODED_POSITIONS: usize = 999_000;

/// AI-PoW structural artifact caps (`tx-engine-1.hoon:62-85`).
pub const AI_POW_MAX_ARTIFACT_JAM_BYTES: usize = 4_194_304;
pub const AI_POW_MAX_ATOM_BYTES: usize = 1_048_576;
pub const AI_POW_MAX_COMPACT_CERT_BYTES: usize = 150_000;

/// Pre-ASERT epoch constants.
pub const BLOCKS_PER_EPOCH: u64 = 2_016;
pub const TARGET_EPOCH_DURATION_SECS: u64 = 1_209_600; // 14 days
pub const QUARTER_EPOCH_DURATION_SECS: u64 = 302_400;
pub const QUADRUPLE_EPOCH_DURATION_SECS: u64 = 4_838_400;

/// Timestamp validation rules.
pub const MAX_FUTURE_TIMESTAMP_SECS: u64 = 7_200; // 2 hours
pub const MIN_PAST_BLOCKS: usize = 11;
/// Offset between Unix epoch (`1970-01-01T00:00:00Z`) and Urbit `@da` seconds (`time-in-secs`).
/// Exact Urbit `~1970.1.1 >> 64 = 0x8000_000c_ce9e_0d80`.
pub const URBIT_EPOCH_UNIX_OFFSET_SECS: u64 = 9_223_372_091_860_848_000;

/// PoW / Coinbase / Fee constants.
pub const POW_LEN: u64 = 64;
pub const COINBASE_TIMELOCK_MIN: u64 = 100;
pub const FIRST_MONTH_COINBASE_MIN: u64 = 4_383;
pub const MAX_COINBASE_SPLIT: usize = 2;
pub const NOTE_DATA_MAX_WORDS: u64 = 2_048;
/// Maximum logical atom leaf count permitted by `num-of-leaves` (`1 << 20 = 1,048,576`).
pub const MAX_LEAF_COUNT: u64 = 1 << 20;
pub const MIN_TX_FEE_NICKS: u64 = 256;
pub const BASE_FEE_NICKS: u64 = 1 << 14; // 16,384
pub const INPUT_FEE_DIVISOR: u64 = 4;

/// Mainnet fork & upgrade activation heights.
pub const PROOF_V1_START_HEIGHT: u64 = 6_750;
pub const PROOF_V2_START_HEIGHT: u64 = 12_000;
pub const V1_PHASE_HEIGHT: u64 = 39_000;
pub const BYTHOS_PHASE_HEIGHT: u64 = 54_000;
pub const ASERT_PHASE_HEIGHT: u64 = 65_500;
pub const CANONICAL_POW_POLY_HEIGHT: u64 = 112_500;
pub const PROOF_V3_START_HEIGHT: u64 = 119_400;
pub const LOGOS_DUAL_PUZZLE_HEIGHT: u64 = 126_000;
pub const ZK_POW_V5_PHASE_HEIGHT: u64 = 147_500;
pub const HARDEN_PHASE_HEIGHT: u64 = 154_500;
pub const CONSENSUS_BATCH_PHASE_HEIGHT: u64 = 170_000;

/// Hardcoded ASERT `65_499` anchor `min-timestamp` (Urbit seconds).
pub const ASERT_65499_ANCHOR_MIN_TS: u64 = 9_223_372_093_639_027_842;

/// Mainnet genesis message hash (`hash-noun-varlen(msg.pag)`).
pub const MAINNET_GENESIS_MSG_HASH_B58: &str =
    "2c8Ltbg44dPkEGcNPupcVAtDgD87753M9pG2fg8yC2mTEqg5qAFvvbT";

/// Stub LockMerkleProof sentinel hash (`tx-engine-1.hoon:1863-1880`).
pub const LOCK_MERKLE_PROOF_STUB_SENTINEL_B58: &str =
    "6mhCSwJQDvbkbiPAUNjetJtVoo1VLtEhmEYoU4hmdGd6ep1F6ayaV4A";

/// `014-aletheia` protocol-fund lock root and coinbase note first-name.
pub const PROTOCOL_FUND_ADDRESS_B58: &str =
    "9EhcJiGhAPcWLYrR9DL4ZPjU2Z9XT6FT2ZFkEEwmSQv7ES2TMC7p6Up";
pub const FUND_NOTE_FIRSTNAME_B58: &str =
    "8TvVfU7sbFoY8qV53ffUdBag7Kcqw8LXjsnYgY71nQ1biWE6giRYzkn";

/// Pinned 4 signer PKHs of the `014-aletheia` 3-of-4 protocol-fund multisig.
pub const FUND_MULTISIG_PKHS_B58: [&str; 4] = [
    "7pGXggKU1AWk3d3wqX2kpKUatTqT68Cv8SQfGzGRQvJvYnQBvagSSjT",
    "8Mc1U7kdujhPoEwog1BfNsFDtRp8St8UQCHk84iaLdhP4cX9a2CT1MU",
    "DAvp9ffoyNTBqAudZN29qc6s8GZfvvvAGvAfEFrqQsCVgSSSkg1SaSm",
    "9LK7wEcQsmRpEot4qFaV9bwjSE9ZD6tB1kWbgNsFkDa2LEpvBV9WGY3",
];

/// Sparse mainnet checkpoints `(height, block_id_b58)` (`consensus.hoon:91-102`).
pub const MAINNET_SPARSE_CHECKPOINTS: &[(u64, &str)] = &[
    (0, "7pR2bvzoMvfFcxXaHv4ERm8AgEnExcZLuEsjNgLkJziBkqBLidLg39Y"),
    (144, "3rbqdep8HLqwwkW4YvZazVPYZpbqsFbqHCfEKGt13GVUUzA9ToDCsxT"),
    (720, "C4vJRnFNHCLHKHVRJGiYeoiYXS7CyTGrVk2ibEv95HQiZoxRvtr5SRQ"),
    (2_448, "9EChUtcNJumW5DDYgS6UP5UHfHtD6vFH7HoSqjmTuWP2Px6JdpxaR23"),
    (4_032, "DhaVTgMz6CMy3ZG3vsci1z9U2Gg7WZL6y3g7bZzfJLUbus1rd8j4BQU"),
    (16_128, "ANjtb2YNFo3cAtLVkjkXXP2DJ2S5ZvByywpxgAa1UhxXM5f8YmiJLWX"),
    (65_499, "vYekzUpi6o95oA6qHfvcq9kVRzFMZLuUw33YxXQRqNCvBHwU7wys73"),
    (65_500, "4dr8f3hWcQfgSMUrKRcNb1Z4nwzECbbUuqDYUp8G4WF6G5ocFXzPp2"),
];

/// First height pinned in the dense legacy AI-PoW checkpoint table (`consensus.hoon:147-163`).
pub const LEGACY_AI_CHECKPOINT_START: u64 = 126_000;
/// Exclusive upper height bound of the dense legacy AI-PoW checkpoint table (`126_000..154_500`).
pub const LEGACY_AI_CHECKPOINT_END_EXCL: u64 = 154_500;
/// Number of densely pinned legacy AI-PoW heights (`28_500`).
pub const LEGACY_AI_CHECKPOINT_COUNT: usize =
    (LEGACY_AI_CHECKPOINT_END_EXCL - LEGACY_AI_CHECKPOINT_START) as usize;

/// Canonical 28,500 dense legacy AI-PoW checkpoint digests (`126_000..=154_499`),
/// stored as contiguous 40-byte big-endian Tip5 limb arrays (`Digest::to_key_bytes()`),
/// generated verbatim from `nockchain/hoon/dat/legacy-ai-checkpoint-chunks/`.
static LEGACY_AI_CHECKPOINTS_BIN: &[u8] = include_bytes!("../data/legacy_ai_checkpoints.bin");

/// Return the canonical dense legacy AI-PoW checkpoint digest for `height ∈ [126_000, 154_500)`.
pub fn legacy_ai_checkpoint_at(height: u64) -> Option<Digest> {
    if !(LEGACY_AI_CHECKPOINT_START..LEGACY_AI_CHECKPOINT_END_EXCL).contains(&height) {
        return None;
    }
    let idx = (height - LEGACY_AI_CHECKPOINT_START) as usize;
    let off = idx.checked_mul(40)?;
    let slice = LEGACY_AI_CHECKPOINTS_BIN.get(off..off + 40)?;
    let mut arr = [0u8; 40];
    arr.copy_from_slice(slice);
    Digest::from_key_bytes(&arr).ok()
}

/// Return the canonical mainnet checkpoint digest for `height`, covering BOTH the 8 sparse
/// checkpoints (`0..=65_500`) AND all 28,500 dense legacy AI-PoW checkpoints (`126_000..154_500`).
pub fn checkpoint_at(height: u64) -> Option<Digest> {
    if let Some(d) = legacy_ai_checkpoint_at(height) {
        return Some(d);
    }
    for &(cp_h, cp_b58) in MAINNET_SPARSE_CHECKPOINTS {
        if cp_h == height {
            return Digest::from_base58(cp_b58).ok();
        }
    }
    None
}

/// `max-tip5-atom = p^5 - 1`.
pub static MAX_TARGET_ATOM: Lazy<BigUint> = Lazy::new(|| {
    let p = BigUint::from(PRIME);
    let p2 = &p * &p;
    let p4 = &p2 * &p2;
    (&p4 * &p) - BigUint::from(1u8)
});

/// `genesis-target-atom = floor(max-tip5-atom / 2^14)`.
pub static GENESIS_TARGET_ATOM: Lazy<BigUint> = Lazy::new(|| &*MAX_TARGET_ATOM >> 14);

/// `max-ai-target-atom = 2^232 - 1`.
pub static MAX_AI_TARGET_ATOM: Lazy<BigUint> =
    Lazy::new(|| (BigUint::from(1u8) << 232) - BigUint::from(1u8));

/// `2^256` used in AI-PoW work and anchor target formulas.
pub static TWO_256: Lazy<BigUint> = Lazy::new(|| BigUint::from(1u8) << 256);

/// `2^291` used in ASERT `65_500` and `126_000` anchors.
pub static TWO_291: Lazy<BigUint> = Lazy::new(|| BigUint::from(1u8) << 291);

/// `2^192` used in Logos `126_000` AI anchor.
pub static TWO_192: Lazy<BigUint> = Lazy::new(|| BigUint::from(1u8) << 192);

/// Parsed stub LockMerkleProof sentinel digest.
pub static LOCK_MERKLE_PROOF_STUB_SENTINEL: Lazy<Digest> = Lazy::new(|| {
    Digest::from_base58(LOCK_MERKLE_PROOF_STUB_SENTINEL_B58)
        .unwrap_or_else(|_| unreachable!("hardcoded stub sentinel is valid base58"))
});

/// Parsed `014-aletheia` protocol-fund address digest.
pub static PROTOCOL_FUND_ADDRESS: Lazy<Digest> = Lazy::new(|| {
    Digest::from_base58(PROTOCOL_FUND_ADDRESS_B58)
        .unwrap_or_else(|_| unreachable!("hardcoded protocol fund address is valid base58"))
});

/// Parsed `014-aletheia` protocol-fund note first-name digest.
pub static FUND_NOTE_FIRSTNAME: Lazy<Digest> = Lazy::new(|| {
    Digest::from_base58(FUND_NOTE_FIRSTNAME_B58)
        .unwrap_or_else(|_| unreachable!("hardcoded fund firstname is valid base58"))
});

/// Exact mainnet block reward (coinbase emission) in nicks (`hoon/common/schedule.hoon:31-73`).
pub fn block_emission_nicks(height: u64) -> u64 {
    const DECAY_NOCK: [u64; 9] = [1_536, 1_024, 768, 512, 384, 256, 192, 128, 96];
    match height {
        0 => 0,
        1..=13_150 => 65_536 * NICKS_PER_NOCK,
        13_151..=39_448 => 32_768 * NICKS_PER_NOCK,
        39_449..=65_500 => 16_384 * NICKS_PER_NOCK,
        65_501..=170_500 => 2_048 * NICKS_PER_NOCK,
        170_501..=2_060_500 => {
            let era = ((height - 170_501) / 210_000) as usize;
            DECAY_NOCK[era] * NICKS_PER_NOCK
        }
        2_060_501..=16_144_876 => 64 * NICKS_PER_NOCK,
        _ => 0,
    }
}

/// Required ZK-PoW proof version (`0 | 1 | 2 | 3 | 5`) at `height`.
pub const fn required_zk_proof_version(height: u64) -> u64 {
    if height >= ZK_POW_V5_PHASE_HEIGHT {
        5
    } else if height >= PROOF_V3_START_HEIGHT {
        3
    } else if height >= PROOF_V2_START_HEIGHT {
        2
    } else if height >= PROOF_V1_START_HEIGHT {
        1
    } else {
        0
    }
}

/// AI-PoW verification rule set selected by height (`tx-engine.hoon:451-489`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AiPowRules {
    Legacy,
    Hardened,
    ConsensusBatch,
}

pub const fn ai_pow_rules_at(height: u64) -> AiPowRules {
    if height >= CONSENSUS_BATCH_PHASE_HEIGHT {
        AiPowRules::ConsensusBatch
    } else if height >= HARDEN_PHASE_HEIGHT {
        AiPowRules::Hardened
    } else {
        AiPowRules::Legacy
    }
}

/// AI-PoW work exchange rate (`tx-engine.hoon:427-448`).
pub const fn ai_work_exchange_rate(height: u64) -> u128 {
    if height >= HARDEN_PHASE_HEIGHT {
        14_285_714
    } else if height >= ZK_POW_V5_PHASE_HEIGHT {
        1_028_807
    } else {
        25_750_000_000
    }
}

/// Returns `true` iff `height` resets dual-puzzle branch-local ASERT state.
pub const fn is_dual_puzzle_asert_reset_height(height: u64) -> bool {
    matches!(
        height,
        LOGOS_DUAL_PUZZLE_HEIGHT
            | ZK_POW_V5_PHASE_HEIGHT
            | HARDEN_PHASE_HEIGHT
            | CONSENSUS_BATCH_PHASE_HEIGHT
    )
}

/// Mainnet bootnode multiaddresses (`crates/apps/nockchain/src/backbone.rs`).
pub const MAINNET_BOOTNODES: &[&str] = &[
    "/ip4/216.158.74.98/udp/33000/quic-v1",
    "/ip4/23.252.122.178/udp/33000/quic-v1",
    "/ip4/173.231.48.98/udp/33000/quic-v1",
    "/dnsaddr/nockchain-backbone.nockbox.org",
    "/dnsaddr/public.nockblocks.com",
    "/ip4/216.158.95.10/udp/33000/quic-v1",
    "/ip4/34.150.94.224/udp/3006/quic-v1",
];

#[cfg(test)]
mod tests {
    use num_traits::Num;

    use super::*;

    #[test]
    fn constants_match_mainnet_exact_hex_and_supply() {
        let expected_max = BigUint::from_str_radix(
            "fffffffb0000000effffffe20000002cffffffcd0000002cffffffe20000000efffffffb00000000",
            16,
        )
        .expect("hex");
        assert_eq!(*MAX_TARGET_ATOM, expected_max);

        let expected_genesis = BigUint::from_str_radix(
            "3ffffffec0000003bffffff88000000b3ffffff34000000b3ffffff880000003bffffffec0000",
            16,
        )
        .expect("hex");
        assert_eq!(*GENESIS_TARGET_ATOM, expected_genesis);

        // Total mainnet supply is exactly 2^32 NOCK = 2^48 nicks.
        let mut total_nicks: u128 = 0;
        total_nicks += 13_150u128 * 65_536 * (NICKS_PER_NOCK as u128);
        total_nicks += (39_448 - 13_150) as u128 * 32_768 * (NICKS_PER_NOCK as u128);
        total_nicks += (65_500 - 39_448) as u128 * 16_384 * (NICKS_PER_NOCK as u128);
        total_nicks += (170_500 - 65_500) as u128 * 2_048 * (NICKS_PER_NOCK as u128);
        let decay_sum: u128 = [1536, 1024, 768, 512, 384, 256, 192, 128, 96].iter().sum();
        total_nicks += 210_000u128 * decay_sum * (NICKS_PER_NOCK as u128);
        total_nicks += (16_144_876 - 2_060_500) as u128 * 64 * (NICKS_PER_NOCK as u128);
        assert_eq!(total_nicks, 1u128 << 48);
    }
}
