//! Bidirectional converters between `nockr` native types and `nockchain` gRPC v1/v2 protobuf types.

use std::collections::BTreeMap;

use nockr_primitives::belt::Belt;
use nockr_primitives::block::CoinbaseSplit;
use nockr_primitives::cheetah::{BeltSchnorrSig, CheetahPoint, F6lt};
use nockr_primitives::jam::{cue_with_budget, jam, CueBudget};
use nockr_primitives::noun::{NounArena, NounId};
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    BigNum, HaxPreimage, LegacySigEntry, LockMerkleProof, LockPrimitive, MerkleProof, Note,
    NoteData, NoteDataValue, NoteName, NoteV0, NoteV1, PkhSigEntry, RawTxV1, SeedV1, Source,
    SpendCondition, SpendV1, TimeLockIntent, TimeLockRange, Witness,
};
use nockr_storage::StoredUtxo;

use crate::proto::nockchain::common::v1 as pb_v1;
use crate::proto::nockchain::common::v2 as pb_v2;
use crate::proto::nockchain::public::v2 as pb_pub;

pub fn digest_to_pb(d: Digest) -> pb_v1::Hash {
    pb_v1::Hash {
        belt_1: Some(pb_v1::Belt { value: d.0[0].as_u64() }),
        belt_2: Some(pb_v1::Belt { value: d.0[1].as_u64() }),
        belt_3: Some(pb_v1::Belt { value: d.0[2].as_u64() }),
        belt_4: Some(pb_v1::Belt { value: d.0[3].as_u64() }),
        belt_5: Some(pb_v1::Belt { value: d.0[4].as_u64() }),
    }
}

pub fn digest_from_pb(h: &pb_v1::Hash) -> Result<Digest, String> {
    let b = |opt: &Option<pb_v1::Belt>| -> Result<Belt, String> {
        let v = opt.as_ref().ok_or("missing belt in Hash")?.value;
        Belt::new(v).map_err(|e| format!("non-based belt: {e}"))
    };
    Ok(Digest([
        b(&h.belt_1)?,
        b(&h.belt_2)?,
        b(&h.belt_3)?,
        b(&h.belt_4)?,
        b(&h.belt_5)?,
    ]))
}

pub fn name_to_pb(n: NoteName) -> pb_v1::Name {
    pb_v1::Name {
        first: Some(digest_to_pb(n.first)),
        last: Some(digest_to_pb(n.last)),
    }
}

pub fn name_from_pb(n: &pb_v1::Name) -> Result<NoteName, String> {
    let first = digest_from_pb(n.first.as_ref().ok_or("missing Name.first")?)?;
    let last = digest_from_pb(n.last.as_ref().ok_or("missing Name.last")?)?;
    Ok(NoteName { first, last })
}

pub fn bignum_to_pb(bn: &BigNum) -> pb_pub::BigNum {
    // Match upstream `block_explorer.rs:160-174` (`BigNumValue::to_hex`): zero uses empty
    // `raw_bytes` and `"0x0"`, non-zero prefixes `"0x"`.
    if bn.0.bits() == 0 {
        return pb_pub::BigNum {
            display: "0".to_string(),
            hex: "0x0".to_string(),
            raw_bytes: Vec::new(),
        };
    }
    let raw_bytes = bn.0.to_bytes_le();
    pb_pub::BigNum {
        display: bn.0.to_string(),
        hex: format!("0x{}", hex::encode(&raw_bytes)),
        raw_bytes,
    }
}

pub fn stored_utxo_to_balance_entry(utxo: &StoredUtxo) -> pb_v2::BalanceEntry {
    let note_v2 = match &utxo.note {
        Note::V1(n) => pb_v2::Note {
            note_version: Some(pb_v2::note::NoteVersion::V1(note_v1_to_pb(n))),
        },
        // Encode live v0 notes as canonical `NoteVersion::Legacy` matching upstream
        // `nockapp-grpc-proto/src/v2/convert.rs:92-120` so wallets receive exact `sig`,
        // `timelock`, and `source` and build valid `Spend0` spends.
        Note::V0(n) => pb_v2::Note {
            note_version: Some(pb_v2::note::NoteVersion::Legacy(note_v0_to_pb(n))),
        },
    };
    pb_v2::BalanceEntry {
        name: Some(name_to_pb(utxo.name)),
        note: Some(note_v2),
    }
}

pub fn note_v0_to_pb(n: &NoteV0) -> pb_v1::Note {
    let timelock = timelock_intent_to_pb(&n.timelock);
    let pubkeys = n
        .sig
        .pubkeys
        .iter()
        .map(|pt| pb_v1::SchnorrPubkey {
            value: Some(cheetah_point_to_pb(pt)),
        })
        .collect();
    pb_v1::Note {
        origin_page: Some(pb_v1::BlockHeight {
            value: n.origin_page,
        }),
        timelock,
        name: Some(name_to_pb(n.name)),
        lock: Some(pb_v1::Lock {
            keys_required: n.sig.m as u32,
            schnorr_pubkeys: pubkeys,
        }),
        source: Some(pb_v1::Source {
            hash: Some(digest_to_pb(n.source.hash)),
            coinbase: n.source.is_coinbase,
        }),
        assets: Some(pb_v1::Nicks { value: n.assets }),
        version: Some(pb_v1::NoteVersion { value: 0 }),
    }
}

fn timelock_intent_to_pb(tl: &TimeLockIntent) -> Option<pb_v1::TimeLockIntent> {
    let (abs_r, rel_r) = tl.0?;
    let abs = if abs_r.min.is_none() && abs_r.max.is_none() {
        None
    } else {
        Some(pb_v1::TimeLockRangeAbsolute {
            min: abs_r.min.map(|v| pb_v1::BlockHeight { value: v }),
            max: abs_r.max.map(|v| pb_v1::BlockHeight { value: v }),
        })
    };
    let rel = if rel_r.min.is_none() && rel_r.max.is_none() {
        None
    } else {
        Some(pb_v1::TimeLockRangeRelative {
            min: rel_r.min.map(|v| pb_v1::BlockHeightDelta { value: v }),
            max: rel_r.max.map(|v| pb_v1::BlockHeightDelta { value: v }),
        })
    };
    let value = match (abs, rel) {
        (None, None) => Some(pb_v1::time_lock_intent::Value::Neither(
            pb_v1::TimeLockRangeNeither {},
        )),
        (Some(a), None) => Some(pb_v1::time_lock_intent::Value::Absolute(a)),
        (None, Some(r)) => Some(pb_v1::time_lock_intent::Value::Relative(r)),
        (Some(a), Some(r)) => Some(pb_v1::time_lock_intent::Value::AbsoluteAndRelative(
            pb_v1::TimeLockRangeAbsoluteAndRelative {
                absolute: Some(a),
                relative: Some(r),
            },
        )),
    };
    Some(pb_v1::TimeLockIntent { value })
}

fn cheetah_point_to_pb(pt: &CheetahPoint) -> pb_v1::CheetahPoint {
    pb_v1::CheetahPoint {
        x: Some(six_belt_to_pb(&pt.x.0)),
        y: Some(six_belt_to_pb(&pt.y.0)),
        inf: pt.inf,
    }
}

fn six_belt_to_pb(arr: &[Belt; 6]) -> pb_v1::SixBelt {
    pb_v1::SixBelt {
        belt_1: Some(pb_v1::Belt { value: arr[0].as_u64() }),
        belt_2: Some(pb_v1::Belt { value: arr[1].as_u64() }),
        belt_3: Some(pb_v1::Belt { value: arr[2].as_u64() }),
        belt_4: Some(pb_v1::Belt { value: arr[3].as_u64() }),
        belt_5: Some(pb_v1::Belt { value: arr[4].as_u64() }),
        belt_6: Some(pb_v1::Belt { value: arr[5].as_u64() }),
    }
}

pub fn note_v1_to_pb(n: &NoteV1) -> pb_v2::NoteV1 {
    let entries = n
        .note_data
        .entries
        .iter()
        .map(|(&k_atom, v)| {
            let k_bytes = k_atom.to_le_bytes();
            let trimmed_len = k_bytes
                .iter()
                .rposition(|&b| b != 0)
                .map_or(0, |idx| idx + 1);
            let key = String::from_utf8_lossy(&k_bytes[..trimmed_len]).into_owned();
            pb_v2::NoteDataEntry {
                key,
                blob: v.jammed.to_vec(),
            }
        })
        .collect();
    pb_v2::NoteV1 {
        version: Some(pb_v1::NoteVersion { value: 1 }),
        origin_page: Some(pb_v1::BlockHeight {
            value: n.origin_page,
        }),
        name: Some(name_to_pb(n.name)),
        note_data: Some(pb_v2::NoteData { entries }),
        assets: Some(pb_v1::Nicks { value: n.assets }),
    }
}

pub fn coinbase_split_to_pb(cb: &CoinbaseSplit) -> pb_pub::CoinbaseSplit {
    match cb {
        CoinbaseSplit::V0(entries) => pb_pub::CoinbaseSplit {
            version: Some(pb_pub::coinbase_split::Version::V0(
                pb_pub::CoinbaseSplitV0 {
                    entries: entries
                        .iter()
                        .map(|(lock, amt)| pb_pub::CoinbaseSplitV0Entry {
                            pubkey: Some(pb_v1::Base58Pubkey {
                                key: lock
                                    .pubkeys
                                    .first()
                                    .map(|pk| pk.into_base58().unwrap_or_default())
                                    .unwrap_or_default(),
                            }),
                            amount: Some(pb_v1::Nicks { value: *amt }),
                        })
                        .collect(),
                    entry_count: entries.len() as u32,
                    note: "v0 coinbase split".to_string(),
                },
            )),
        },
        CoinbaseSplit::V1(entries) => pb_pub::CoinbaseSplit {
            version: Some(pb_pub::coinbase_split::Version::V1(
                pb_pub::CoinbaseSplitV1 {
                    entries: entries
                        .iter()
                        .map(|(h, amt)| pb_pub::CoinbaseSplitV1Entry {
                            lock_hash: Some(pb_v1::Base58Hash {
                                hash: h.to_base58(),
                            }),
                            amount: Some(pb_v1::Nicks { value: *amt }),
                        })
                        .collect(),
                },
            )),
        },
    }
}

pub fn error_status(code: pb_v1::ErrorCode, msg: impl Into<String>) -> pb_v1::ErrorStatus {
    pb_v1::ErrorStatus {
        code: code as i32,
        message: msg.into(),
        details: None,
    }
}

/// Strict cumulative structural and cue budgets enforced across an entire protobuf
/// `RawTransaction` during `pb_raw_tx_v2_to_canonical_jam` conversion.
pub const MAX_PB_SPENDS: usize = 4_096;
pub const MAX_PB_SEEDS_PER_SPEND: usize = 4_096;
pub const MAX_PB_TOTAL_SEEDS: usize = 8_192;
pub const MAX_PB_NOTE_DATA_ENTRIES_PER_SEED: usize = 128;
pub const MAX_PB_TOTAL_NOTE_DATA_ENTRIES: usize = 16_384;
pub const MAX_PB_HAX_ENTRIES_PER_WITNESS: usize = 64;
pub const MAX_PB_TOTAL_HAX_ENTRIES: usize = 256;
pub const MAX_PB_PKH_SIGS_PER_WITNESS: usize = 64;
/// Supports 500-input 3-of-4 protocol-fund multisig consolidations (1,500 sigs) and large miner
/// sweeps while still bounding total decoded signatures well below consensus limits.
pub const MAX_PB_TOTAL_PKH_SIGS: usize = 16_384;
pub const MAX_PB_CUMULATIVE_CUE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_PB_CUMULATIVE_LOGICAL_NODES: u64 = 1_048_576;

const MAX_PB_LOCK_PRIMITIVES_PER_WITNESS: usize = 64;
const MAX_PB_LOCK_HASHES_PER_PRIMITIVE: usize = 256;
const MAX_PB_MERKLE_PATH_LEN: usize = 64;

#[derive(Default)]
struct PbTxBudget {
    total_seeds: usize,
    total_note_data_entries: usize,
    total_hax_entries: usize,
    total_pkh_sigs: usize,
    cumulative_cue_bytes: usize,
    cumulative_logical_nodes: u64,
}

impl PbTxBudget {
    fn reserve_seeds(&mut self, count: usize) -> Result<(), String> {
        let next = self.total_seeds.saturating_add(count);
        if next > MAX_PB_TOTAL_SEEDS {
            return Err(format!(
                "RawTransaction total seed count ({next}) exceeds limit {MAX_PB_TOTAL_SEEDS}"
            ));
        }
        self.total_seeds = next;
        Ok(())
    }

    fn reserve_note_data_entries(&mut self, count: usize) -> Result<(), String> {
        let next = self.total_note_data_entries.saturating_add(count);
        if next > MAX_PB_TOTAL_NOTE_DATA_ENTRIES {
            return Err(format!(
                "RawTransaction total note_data entry count ({next}) exceeds limit {MAX_PB_TOTAL_NOTE_DATA_ENTRIES}"
            ));
        }
        self.total_note_data_entries = next;
        Ok(())
    }

    fn reserve_hax_entries(&mut self, count: usize) -> Result<(), String> {
        let next = self.total_hax_entries.saturating_add(count);
        if next > MAX_PB_TOTAL_HAX_ENTRIES {
            return Err(format!(
                "RawTransaction total hax entry count ({next}) exceeds limit {MAX_PB_TOTAL_HAX_ENTRIES}"
            ));
        }
        self.total_hax_entries = next;
        Ok(())
    }

    fn reserve_pkh_sigs(&mut self, count: usize) -> Result<(), String> {
        let next = self.total_pkh_sigs.saturating_add(count);
        if next > MAX_PB_TOTAL_PKH_SIGS {
            return Err(format!(
                "RawTransaction total pkh signature count ({next}) exceeds limit {MAX_PB_TOTAL_PKH_SIGS}"
            ));
        }
        self.total_pkh_sigs = next;
        Ok(())
    }

    fn cue_blob(
        &mut self,
        arena: &mut NounArena,
        blob: &[u8],
        label: &str,
    ) -> Result<(NounId, u64), String> {
        let next_bytes = self.cumulative_cue_bytes.saturating_add(blob.len());
        if next_bytes > MAX_PB_CUMULATIVE_CUE_BYTES {
            return Err(format!(
                "RawTransaction cumulative cue bytes ({next_bytes}) exceeds limit {MAX_PB_CUMULATIVE_CUE_BYTES}"
            ));
        }
        let remaining_bytes = MAX_PB_CUMULATIVE_CUE_BYTES.saturating_sub(self.cumulative_cue_bytes);
        let remaining_logical =
            MAX_PB_CUMULATIVE_LOGICAL_NODES.saturating_sub(self.cumulative_logical_nodes);
        if remaining_logical == 0 {
            return Err(format!(
                "RawTransaction cumulative logical nodes exceeds limit {MAX_PB_CUMULATIVE_LOGICAL_NODES}"
            ));
        }
        let cue_budget = CueBudget {
            max_input_bytes: CueBudget::MEMPOOL_TX.max_input_bytes.min(remaining_bytes),
            max_physical_nodes: CueBudget::MEMPOOL_TX
                .max_physical_nodes
                .min(remaining_logical as usize),
            max_logical_nodes: CueBudget::MEMPOOL_TX
                .max_logical_nodes
                .min(remaining_logical),
            max_atom_bytes: CueBudget::MEMPOOL_TX.max_atom_bytes.min(remaining_bytes),
            max_depth: CueBudget::MEMPOOL_TX.max_depth,
        };
        let val_id = cue_with_budget(arena, blob, cue_budget, true)
            .map_err(|err| format!("invalid {label} jam blob: {err}"))?;
        let logical = arena.logical_nodes(val_id);
        let next_logical = self.cumulative_logical_nodes.saturating_add(logical);
        if next_logical > MAX_PB_CUMULATIVE_LOGICAL_NODES {
            return Err(format!(
                "RawTransaction cumulative logical nodes ({next_logical}) exceeds limit {MAX_PB_CUMULATIVE_LOGICAL_NODES}"
            ));
        }
        self.cumulative_cue_bytes = next_bytes;
        self.cumulative_logical_nodes = next_logical;
        Ok((val_id, logical))
    }
}

/// Convert a protobuf `nockchain.common.v2.RawTransaction` into canonical jammed raw-tx bytes
/// suitable for `Mempool::admit_raw_tx`!
pub fn pb_raw_tx_v2_to_canonical_jam(pb: &pb_v2::RawTransaction) -> Result<(Digest, Vec<u8>), String> {
    let ver = pb.version.as_ref().map(|v| v.value).unwrap_or(1);
    if ver != 1 {
        return Err(format!("unsupported RawTransaction version {ver}"));
    }
    let id = digest_from_pb(pb.id.as_ref().ok_or("missing RawTransaction.id")?)?;
    if pb.spends.len() > MAX_PB_SPENDS {
        return Err(format!(
            "RawTransaction spend count ({}) exceeds limit {MAX_PB_SPENDS}",
            pb.spends.len()
        ));
    }

    let mut budget = PbTxBudget::default();
    let mut spends = Vec::with_capacity(pb.spends.len());

    for entry in &pb.spends {
        let name = name_from_pb(entry.name.as_ref().ok_or("missing SpendEntry.name")?)?;
        let spend_pb = entry.spend.as_ref().ok_or("missing SpendEntry.spend")?;
        let spend = spend_from_pb(spend_pb, &mut budget)?;
        spends.push((name, spend));
    }

    let raw = RawTxV1 { id, spends };
    let mut arena = NounArena::new();
    let root = raw
        .encode_noun(&mut arena)
        .map_err(|e| format!("encode RawTxV1 noun failed: {e}"))?;
    let jammed = jam(&arena, root).map_err(|e| format!("jam RawTxV1 failed: {e}"))?;
    Ok((id, jammed.bytes))
}

fn spend_from_pb(spend_pb: &pb_v2::Spend, budget: &mut PbTxBudget) -> Result<SpendV1, String> {
    let kind = spend_pb
        .spend_kind
        .as_ref()
        .ok_or("missing Spend.spend_kind")?;
    match kind {
        pb_v2::spend::SpendKind::Witness(w) => {
            if w.seeds.len() > MAX_PB_SEEDS_PER_SPEND {
                return Err(format!(
                    "WitnessSpend seed count ({}) exceeds per-spend limit {MAX_PB_SEEDS_PER_SPEND}",
                    w.seeds.len()
                ));
            }
            budget.reserve_seeds(w.seeds.len())?;

            let wit_pb = w.witness.as_ref().ok_or("missing WitnessSpend.witness")?;
            let witness = witness_from_pb(wit_pb, budget)?;
            let mut seeds = Vec::with_capacity(w.seeds.len());
            for s in &w.seeds {
                seeds.push(seed_from_pb(s, budget)?);
            }
            let fee = w.fee.as_ref().ok_or("missing WitnessSpend.fee")?.value;
            Ok(SpendV1::Witness {
                witness,
                seeds,
                fee,
            })
        }
        pb_v2::spend::SpendKind::Legacy(leg) => {
            // Support v1 `Spend0` (`SpendKind::Legacy`) spending live v0 UTXOs over public gRPC v2,
            // matching upstream `nockapp-grpc-proto/src/v2/convert.rs:517-559`.
            if leg.seeds.len() > MAX_PB_SEEDS_PER_SPEND {
                return Err(format!(
                    "LegacySpend seed count ({}) exceeds per-spend limit {MAX_PB_SEEDS_PER_SPEND}",
                    leg.seeds.len()
                ));
            }
            budget.reserve_seeds(leg.seeds.len())?;
            let sig_pb = leg.signature.as_ref().ok_or("missing LegacySpend.signature")?;
            if sig_pb.entries.len() > MAX_PB_PKH_SIGS_PER_WITNESS {
                return Err(format!(
                    "LegacySpend signature count ({}) exceeds per-spend limit {MAX_PB_PKH_SIGS_PER_WITNESS}",
                    sig_pb.entries.len()
                ));
            }
            budget.reserve_pkh_sigs(sig_pb.entries.len())?;
            let mut signature = Vec::with_capacity(sig_pb.entries.len());
            for e in &sig_pb.entries {
                let pk_pb = e
                    .schnorr_pubkey
                    .as_ref()
                    .and_then(|p| p.value.as_ref())
                    .ok_or("missing LegacySpend SignatureEntry.schnorr_pubkey")?;
                let pubkey = cheetah_point_from_pb(pk_pb)?;
                let s_pb = e
                    .signature
                    .as_ref()
                    .ok_or("missing LegacySpend SignatureEntry.signature")?;
                let chal = eight_belt_from_pb(s_pb.chal.as_ref().ok_or("missing sig.chal")?)?;
                let sig = eight_belt_from_pb(s_pb.sig.as_ref().ok_or("missing sig.sig")?)?;
                signature.push(LegacySigEntry {
                    pubkey,
                    sig: BeltSchnorrSig { chal, sig },
                });
            }
            let mut seeds = Vec::with_capacity(leg.seeds.len());
            for s in &leg.seeds {
                seeds.push(seed_from_pb(s, budget)?);
            }
            let fee = leg.fee.as_ref().ok_or("missing LegacySpend.fee")?.value;
            Ok(SpendV1::Legacy {
                signature,
                signature_leaf_count: 0,
                seeds,
                fee,
            })
        }
    }
}

fn seed_from_pb(s: &pb_v2::Seed, budget: &mut PbTxBudget) -> Result<SeedV1, String> {
    let output_source = match &s.output_source {
        Some(src) => Some(Source {
            hash: digest_from_pb(src.hash.as_ref().ok_or("missing Source.hash")?)?,
            is_coinbase: src.coinbase,
        }),
        None => None,
    };
    let lock_root = digest_from_pb(s.lock_root.as_ref().ok_or("missing Seed.lock_root")?)?;
    let parent_hash = digest_from_pb(s.parent_hash.as_ref().ok_or("missing Seed.parent_hash")?)?;
    let gift = s.gift.as_ref().ok_or("missing Seed.gift")?.value;

    let mut entries = BTreeMap::new();
    if let Some(nd) = &s.note_data {
        if nd.entries.len() > MAX_PB_NOTE_DATA_ENTRIES_PER_SEED {
            return Err(format!(
                "Seed note_data entry count ({}) exceeds per-seed limit {MAX_PB_NOTE_DATA_ENTRIES_PER_SEED}",
                nd.entries.len()
            ));
        }
        budget.reserve_note_data_entries(nd.entries.len())?;

        for e in &nd.entries {
            if e.key.len() > 8 {
                return Err(format!("note_data key {:?} exceeds 8-byte @tas atom", e.key));
            }
            let mut k_buf = [0u8; 8];
            k_buf[..e.key.len()].copy_from_slice(e.key.as_bytes());
            let k_atom = u64::from_le_bytes(k_buf);
            if entries.contains_key(&k_atom) {
                return Err(format!("duplicate note_data key {:?}", e.key));
            }
            let mut tmp = NounArena::new();
            let (val_id, logical) =
                budget.cue_blob(&mut tmp, &e.blob, &format!("note_data key {}", e.key))?;
            let hashable_digest = tmp
                .hashable_noun_digest(val_id, logical)
                .map_err(|err| format!("hashable note_data error: {err}"))?;
            let leaf_count = nockr_primitives::tx::count_noun_leaves(&tmp, val_id)
                .map_err(|err| format!("leaf_count note_data error: {err}"))?;
            entries.insert(
                k_atom,
                NoteDataValue {
                    jammed: e.blob.clone().into(),
                    leaf_count,
                    hashable_digest,
                },
            );
        }
    }
    Ok(SeedV1 {
        output_source,
        lock_root,
        note_data: NoteData { entries },
        gift,
        parent_hash,
    })
}

fn witness_from_pb(w: &pb_v2::Witness, budget: &mut PbTxBudget) -> Result<Witness, String> {
    let lmp_pb = w
        .lock_merkle_proof
        .as_ref()
        .ok_or("missing Witness.lock_merkle_proof")?;
    let sc_pb = lmp_pb
        .spend_condition
        .as_ref()
        .ok_or("missing LockMerkleProof.spend_condition")?;
    if sc_pb.primitives.len() > MAX_PB_LOCK_PRIMITIVES_PER_WITNESS {
        return Err(format!(
            "SpendCondition primitive count ({}) exceeds limit {MAX_PB_LOCK_PRIMITIVES_PER_WITNESS}",
            sc_pb.primitives.len()
        ));
    }
    let mut prims = Vec::with_capacity(sc_pb.primitives.len());
    for p in &sc_pb.primitives {
        let kind = p.primitive.as_ref().ok_or("missing LockPrimitive.primitive")?;
        let lp = match kind {
            pb_v2::lock_primitive::Primitive::Pkh(pkh) => {
                if pkh.hashes.len() > MAX_PB_LOCK_HASHES_PER_PRIMITIVE {
                    return Err(format!(
                        "Pkh primitive hash count ({}) exceeds limit {MAX_PB_LOCK_HASHES_PER_PRIMITIVE}",
                        pkh.hashes.len()
                    ));
                }
                let mut hashes = Vec::with_capacity(pkh.hashes.len());
                for h in &pkh.hashes {
                    hashes.push(digest_from_pb(h)?);
                }
                LockPrimitive::Pkh { m: pkh.m, hashes }
            }
            pb_v2::lock_primitive::Primitive::Tim(tim) => LockPrimitive::Tim {
                rel: TimeLockRange {
                    min: tim.rel.as_ref().and_then(|r| r.min.as_ref().map(|v| v.value)),
                    max: tim.rel.as_ref().and_then(|r| r.max.as_ref().map(|v| v.value)),
                },
                abs: TimeLockRange {
                    min: tim.abs.as_ref().and_then(|r| r.min.as_ref().map(|v| v.value)),
                    max: tim.abs.as_ref().and_then(|r| r.max.as_ref().map(|v| v.value)),
                },
            },
            pb_v2::lock_primitive::Primitive::Hax(hax) => {
                if hax.hashes.len() > MAX_PB_LOCK_HASHES_PER_PRIMITIVE {
                    return Err(format!(
                        "Hax primitive hash count ({}) exceeds limit {MAX_PB_LOCK_HASHES_PER_PRIMITIVE}",
                        hax.hashes.len()
                    ));
                }
                let mut hashes = Vec::with_capacity(hax.hashes.len());
                for h in &hax.hashes {
                    hashes.push(digest_from_pb(h)?);
                }
                LockPrimitive::Hax { hashes }
            }
            pb_v2::lock_primitive::Primitive::Burn(_) => LockPrimitive::Burn,
        };
        prims.push(lp);
    }
    let mp_pb = lmp_pb
        .proof
        .as_ref()
        .ok_or("missing LockMerkleProof.proof")?;
    if mp_pb.path.len() > MAX_PB_MERKLE_PATH_LEN {
        return Err(format!(
            "MerkleProof path length ({}) exceeds limit {MAX_PB_MERKLE_PATH_LEN}",
            mp_pb.path.len()
        ));
    }
    let root = digest_from_pb(mp_pb.root.as_ref().ok_or("missing MerkleProof.root")?)?;
    let mut path = Vec::with_capacity(mp_pb.path.len());
    for h in &mp_pb.path {
        path.push(digest_from_pb(h)?);
    }
    let mp = MerkleProof { root, path };
    let sc = SpendCondition(prims);
    const TAS_FULL_U64: u64 = 0x6c6c_7566; // Hoon `%full`
    let lmp = match lmp_pb.lmp_version {
        Some(ver) if ver == TAS_FULL_U64 => LockMerkleProof::Full {
            spend_condition: sc,
            axis: lmp_pb.axis,
            proof: mp,
        },
        Some(other) => {
            return Err(format!(
                "unsupported LockMerkleProof.lmp_version {other:#x} (expected %full = {TAS_FULL_U64:#x})"
            ));
        }
        None => LockMerkleProof::Stub {
            spend_condition: sc,
            axis: lmp_pb.axis,
            proof: mp,
        },
    };

    let mut pkh_entries = Vec::new();
    if let Some(pkh_sig) = &w.pkh_signature {
        if pkh_sig.entries.len() > MAX_PB_PKH_SIGS_PER_WITNESS {
            return Err(format!(
                "Witness pkh_signature count ({}) exceeds per-witness limit {MAX_PB_PKH_SIGS_PER_WITNESS}",
                pkh_sig.entries.len()
            ));
        }
        budget.reserve_pkh_sigs(pkh_sig.entries.len())?;
        pkh_entries.reserve(pkh_sig.entries.len());
        for e in &pkh_sig.entries {
            let pkh = digest_from_pb(e.hash.as_ref().ok_or("missing PkhSignatureEntry.hash")?)?;
            let pk_pb = e
                .pubkey
                .as_ref()
                .and_then(|p| p.value.as_ref())
                .ok_or("missing pubkey")?;
            let pubkey = cheetah_point_from_pb(pk_pb)?;
            let sig_pb = e.signature.as_ref().ok_or("missing signature")?;
            let chal = eight_belt_from_pb(sig_pb.chal.as_ref().ok_or("missing sig.chal")?)?;
            let sig = eight_belt_from_pb(sig_pb.sig.as_ref().ok_or("missing sig.sig")?)?;
            pkh_entries.push(PkhSigEntry {
                pkh,
                pubkey,
                sig: BeltSchnorrSig { chal, sig },
            });
        }
    }

    if w.hax.len() > MAX_PB_HAX_ENTRIES_PER_WITNESS {
        return Err(format!(
            "Witness hax entry count ({}) exceeds per-witness limit {MAX_PB_HAX_ENTRIES_PER_WITNESS}",
            w.hax.len()
        ));
    }
    budget.reserve_hax_entries(w.hax.len())?;
    let mut hax_entries = Vec::with_capacity(w.hax.len());
    for h in &w.hax {
        let hash = digest_from_pb(h.hash.as_ref().ok_or("missing HaxPreimage.hash")?)?;
        let mut tmp = NounArena::new();
        let (val_id, logical) = budget.cue_blob(&mut tmp, &h.value, "hax preimage")?;
        let hashable_digest = tmp
            .hashable_noun_digest(val_id, logical)
            .map_err(|err| format!("hax hashable error: {err}"))?;
        hax_entries.push(HaxPreimage {
            hash,
            jammed: h.value.clone().into(),
            hashable_digest,
        });
    }

    Ok(Witness {
        lmp,
        pkh: pkh_entries,
        hax: hax_entries,
        tim: 0,
        leaf_count: 0,
    })
}

fn cheetah_point_from_pb(pt: &pb_v1::CheetahPoint) -> Result<CheetahPoint, String> {
    let x = six_belt_from_pb(pt.x.as_ref().ok_or("missing CheetahPoint.x")?)?;
    let y = six_belt_from_pb(pt.y.as_ref().ok_or("missing CheetahPoint.y")?)?;
    Ok(CheetahPoint {
        x: F6lt(x),
        y: F6lt(y),
        inf: pt.inf,
    })
}

fn six_belt_from_pb(s: &pb_v1::SixBelt) -> Result<[Belt; 6], String> {
    let b = |opt: &Option<pb_v1::Belt>| -> Result<Belt, String> {
        let v = opt.as_ref().ok_or("missing belt in SixBelt")?.value;
        Belt::new(v).map_err(|e| format!("non-based belt: {e}"))
    };
    Ok([
        b(&s.belt_1)?,
        b(&s.belt_2)?,
        b(&s.belt_3)?,
        b(&s.belt_4)?,
        b(&s.belt_5)?,
        b(&s.belt_6)?,
    ])
}

fn eight_belt_from_pb(e: &pb_v1::EightBelt) -> Result<[Belt; 8], String> {
    let b = |opt: &Option<pb_v1::Belt>| -> Result<Belt, String> {
        let v = opt.as_ref().ok_or("missing belt in EightBelt")?.value;
        Belt::new(v).map_err(|e| format!("non-based belt: {e}"))
    };
    Ok([
        b(&e.belt_1)?,
        b(&e.belt_2)?,
        b(&e.belt_3)?,
        b(&e.belt_4)?,
        b(&e.belt_5)?,
        b(&e.belt_6)?,
        b(&e.belt_7)?,
        b(&e.belt_8)?,
    ])
}
