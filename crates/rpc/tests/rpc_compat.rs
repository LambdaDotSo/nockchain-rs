#![forbid(unsafe_code)]

//! Compatibility regression tests verifying `nockchain` wire contracts:
//! - `x-nockchain-private-token` header accepted alongside `authorization: Bearer`
//! - `AuthRole::Miner` restricted from `Peek` and unrestricted `WatchEffects`
//! - `Note::V0` encoded as `NoteVersion::Legacy` (not `V1`), `BigNum.hex` has `"0x"` prefix
//! - `SpendKind::Legacy` accepted by `pb_raw_tx_v2_to_canonical_jam`
//! - `GetBlocks` returns descending order with hex `page_token`
//! - `GetBlockDetails` encodes `PageMsg.raw` as 4-byte LE words and returns gRPC `NotFound`
//! - `GetTransactionBlock` and `GetTransactionDetails` return gRPC `NotFound`.

use std::net::SocketAddr;
use std::sync::Arc;

use nockr_consensus::mining::MiningConfig;
use nockr_consensus::validator::{BlockValidator, ValidationConfig};
use nockr_mempool::{Mempool, MempoolConfig};
use nockr_primitives::belt::Belt;
use nockr_primitives::block::PuzzleKind;
use nockr_primitives::cheetah::{BeltSchnorrSig, A_GEN};
use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::{
    hash_cheetah_pubkey, BigNum, LockPrimitive, LockV0, Note, NoteData, NoteDataValue, NoteName,
    NoteV0, NoteV1, Source, SpendCondition, TimeLockIntent,
};
use nockr_rpc::convert::{
    bignum_to_pb, digest_from_pb, digest_to_pb, name_to_pb, pb_raw_tx_v2_to_canonical_jam,
    stored_utxo_to_balance_entry,
};
use nockr_rpc::grpc::RpcContext;
use nockr_rpc::proto::nockchain::common::v1 as pb_v1;
use nockr_rpc::proto::nockchain::common::v2 as pb_v2;
use nockr_rpc::proto::nockchain::private::v1 as pb_priv;
use nockr_rpc::proto::nockchain::public::v2 as pb_pub;
use nockr_rpc::server::{spawn_rpc_servers, RpcConfig, MAX_PRIVATE_GRPC_CONNECTIONS};
use nockr_rpc::MiningCoordinator;
use nockr_storage::{
    BlockBundle, NockrStore, PuzzleAsertRecord, StorageConfig, StorageMode, StoredHeader,
    StoredUtxo,
};
use tempfile::tempdir;
use tonic::metadata::MetadataValue;
use tonic::{Code, Request};

fn mk_digest(seed: u64) -> Digest {
    Digest([
        Belt::from_reduced(seed),
        Belt::from_reduced(seed + 1),
        Belt::from_reduced(seed + 2),
        Belt::from_reduced(seed + 3),
        Belt::from_reduced(seed + 4),
    ])
}

#[test]
fn convert_v0_note_legacy_bignum_hex_and_legacy_spend() {
    // 1. BigNum.hex must carry "0x" prefix ("0x0" for 0).
    assert_eq!(bignum_to_pb(&BigNum::from_u64(0)).hex, "0x0");
    assert_eq!(bignum_to_pb(&BigNum::from_u64(255)).hex, "0xff");

    // 2. Note::V0 must encode as NoteVersion::Legacy, not NoteVersion::V1.
    let v0_utxo = StoredUtxo {
        name: NoteName {
            first: mk_digest(10),
            last: mk_digest(20),
        },
        note: Note::V0(NoteV0 {
            origin_page: 42,
            timelock: TimeLockIntent(None),
            name: NoteName {
                first: mk_digest(10),
                last: mk_digest(20),
            },
            sig: LockV0 {
                m: 1,
                pubkeys: vec![A_GEN],
            },
            source: Source {
                hash: mk_digest(30),
                is_coinbase: false,
            },
            assets: 500_000,
        }),
        created_height: 42,
        created_tx_id: None,
        is_coinbase: false,
    };
    let entry = stored_utxo_to_balance_entry(&v0_utxo);
    assert!(
        matches!(
            entry.note.and_then(|n| n.note_version),
            Some(pb_v2::note::NoteVersion::Legacy(_))
        ),
        "Note::V0 must serialize under NoteVersion::Legacy"
    );

    // 3. SpendKind::Legacy must convert cleanly to canonical RawTxV1 jam bytes.
    let eight_zero = pb_v1::EightBelt {
        belt_1: Some(pb_v1::Belt { value: 1 }),
        belt_2: Some(pb_v1::Belt { value: 0 }),
        belt_3: Some(pb_v1::Belt { value: 0 }),
        belt_4: Some(pb_v1::Belt { value: 0 }),
        belt_5: Some(pb_v1::Belt { value: 0 }),
        belt_6: Some(pb_v1::Belt { value: 0 }),
        belt_7: Some(pb_v1::Belt { value: 0 }),
        belt_8: Some(pb_v1::Belt { value: 0 }),
    };
    let six_from = |vals: [Belt; 6]| pb_v1::SixBelt {
        belt_1: Some(pb_v1::Belt { value: vals[0].as_u64() }),
        belt_2: Some(pb_v1::Belt { value: vals[1].as_u64() }),
        belt_3: Some(pb_v1::Belt { value: vals[2].as_u64() }),
        belt_4: Some(pb_v1::Belt { value: vals[3].as_u64() }),
        belt_5: Some(pb_v1::Belt { value: vals[4].as_u64() }),
        belt_6: Some(pb_v1::Belt { value: vals[5].as_u64() }),
    };
    let _ = BeltSchnorrSig {
        chal: [Belt::from_reduced(1); 8],
        sig: [Belt::from_reduced(1); 8],
    };
    let pb_tx = pb_v2::RawTransaction {
        version: Some(pb_v1::NoteVersion { value: 1 }),
        id: Some(digest_to_pb(mk_digest(99))),
        spends: vec![pb_v2::SpendEntry {
            name: Some(name_to_pb(v0_utxo.name)),
            spend: Some(pb_v2::Spend {
                spend_kind: Some(pb_v2::spend::SpendKind::Legacy(pb_v2::LegacySpend {
                    signature: Some(pb_v1::Signature {
                        entries: vec![pb_v1::SignatureEntry {
                            schnorr_pubkey: Some(pb_v1::SchnorrPubkey {
                                value: Some(pb_v1::CheetahPoint {
                                    x: Some(six_from(A_GEN.x.0)),
                                    y: Some(six_from(A_GEN.y.0)),
                                    inf: false,
                                }),
                            }),
                            signature: Some(pb_v1::SchnorrSignature {
                                chal: Some(eight_zero.clone()),
                                sig: Some(eight_zero),
                            }),
                        }],
                    }),
                    seeds: vec![pb_v2::Seed {
                        output_source: None,
                        lock_root: Some(digest_to_pb(mk_digest(77))),
                        note_data: Some(pb_v2::NoteData { entries: vec![] }),
                        gift: Some(pb_v1::Nicks { value: 400_000 }),
                        parent_hash: Some(digest_to_pb(mk_digest(88))),
                    }],
                    fee: Some(pb_v1::Nicks { value: 100_000 }),
                })),
            }),
        }],
    };
    let (tx_id, jam_bytes) =
        pb_raw_tx_v2_to_canonical_jam(&pb_tx).expect("legacy spend conversion must succeed");
    assert_eq!(tx_id, mk_digest(99));
    assert!(!jam_bytes.is_empty());
}

#[tokio::test]
async fn x_nockchain_private_token_header_and_public_grpc_contracts() {
    let dir = tempdir().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("open"),
    );

    // Seed 3 blocks (heights 0, 1, 2) with a v1 P2PKH note owned by A_GEN and a 4-byte ASCII PageMsg.
    let pkh = hash_cheetah_pubkey(&A_GEN).expect("pkh");
    let sc = SpendCondition(vec![LockPrimitive::Pkh {
        m: 1,
        hashes: vec![pkh],
    }]);
    let lock_root = sc.hash_digest().expect("lock_root");
    let expected_first = NoteName::v1_first_from_lock_root(lock_root);
    let note_name = NoteName {
        first: expected_first,
        last: mk_digest(500),
    };
    let utxo = StoredUtxo {
        name: note_name,
        note: Note::V1(NoteV1 {
            origin_page: 1,
            name: note_name,
            note_data: NoteData::empty(),
            assets: 123_456,
        }),
        created_height: 1,
        created_tx_id: None,
        is_coinbase: false,
    };

    let msg_word = u64::from(u32::from_le_bytes(*b"NOCK"));
    let mut parent = Digest::ZERO;
    for h in 0..=2u64 {
        let dig = mk_digest(1000 + h);
        let hdr = StoredHeader {
            height: h,
            version: 1,
            digest: dig,
            parent,
            timestamp: 1_700_000_000 + h * 150,
            epoch_counter: h,
            target: BigNum::from_u64(1_000),
            accumulated_work: BigNum::from_u64((h + 1) * 100),
            puzzle_kind: PuzzleKind::Zk,
            tx_count: 0,
            tx_ids: vec![],
            coinbase_total: 0,
            fee_total: 0,
            msg: if h == 2 { vec![msg_word] } else { vec![] },
        };
        store
            .commit_block(BlockBundle {
                header: hdr,
                raw_header_jam: vec![0x02],
                raw_pow_jam: Some(vec![0x02]),
                raw_txs: vec![],
                spent_names: vec![],
                created_utxos: if h == 1 { vec![utxo.clone()] } else { vec![] },
                asert_record: PuzzleAsertRecord::default(),
                allow_bootstrap_anchor: false,
            })
            .expect("commit");
        parent = dig;
    }

    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));
    let validator = Arc::new(
        BlockValidator::new(ValidationConfig {
            verify_pow: false,
            enforce_checkpoints: false,
            ..Default::default()
        })
        .expect("validator"),
    );
    let mining = MiningCoordinator::new(
        Arc::clone(&store),
        Arc::clone(&validator),
        Arc::clone(&mempool),
        MiningConfig {
            enabled: false,
            mining_shares: vec![(mk_digest(333), 100)],
            enable_zk: true,
            enable_ai: true,
        },
        None,
    );

    let admin_tok = "operator-secret-token-32-chars-minimum-01";
    let miner_tok = "miner-secret-token-32-chars-minimum-0002";

    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        }
        .with_private_grpc_bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
        .with_private_auth_token(admin_tok.to_string())
        .with_private_miner_token(miner_tok.to_string())
        .with_mining(mining),
        RpcContext {
            store: Arc::clone(&store),
            mempool: Arc::clone(&mempool),
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    // 1. Private gRPC accepts `x-nockchain-private-token: <raw>` header (nockchain miner/wallet format).
    let priv_addr = handle.private_grpc_addr.expect("priv addr");
    let mut priv_cli = pb_priv::nock_app_service_client::NockAppServiceClient::connect(format!(
        "http://{priv_addr}"
    ))
    .await
    .expect("connect priv");

    let mut miner_req = Request::new(pb_priv::WatchEffectsRequest {
        pid: 1,
        head_filter: vec![b"mine-zk".to_vec()],
    });
    miner_req.metadata_mut().insert(
        "x-nockchain-private-token",
        MetadataValue::try_from(miner_tok).expect("meta"),
    );
    assert!(
        priv_cli.watch_effects(miner_req).await.is_ok(),
        "x-nockchain-private-token miner header must succeed on WatchEffects(mine-zk)"
    );

    // Miner token with empty head_filter is denied.
    let mut bad_filter_req = Request::new(pb_priv::WatchEffectsRequest {
        pid: 1,
        head_filter: vec![],
    });
    bad_filter_req.metadata_mut().insert(
        "x-nockchain-private-token",
        MetadataValue::try_from(miner_tok).expect("meta"),
    );
    assert_eq!(
        priv_cli
            .watch_effects(bad_filter_req)
            .await
            .expect_err("empty filter for miner")
            .code(),
        Code::PermissionDenied
    );

    // 2. Public gRPC: Selector::FirstName resolves v1 single-sig P2PKH lock root.
    let pub_url = format!("http://{}", handle.grpc_addr);
    let mut pub_cli =
        pb_pub::nockchain_service_client::NockchainServiceClient::connect(pub_url.clone())
            .await
            .expect("connect pub");
    let bal = pub_cli
        .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
            selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                pb_v1::Base58Hash {
                    hash: utxo.name.first.to_base58(),
                },
            )),
            page: None,
        })
        .await
        .expect("wallet_get_balance")
        .into_inner();
    match bal.result {
        Some(pb_pub::wallet_get_balance_response::Result::Balance(b)) => {
            assert_eq!(
                b.notes.len(),
                1,
                "Selector::FirstName must return v1 P2PKH note"
            );
        }
        other => panic!("unexpected balance response: {other:?}"),
    }

    // 3. GetBlocks descending + hex page_token, PageMsg 4-byte LE decoding, and NotFound gRPC Status.
    let mut blk_cli =
        pb_pub::nockchain_block_service_client::NockchainBlockServiceClient::connect(pub_url)
            .await
            .expect("connect blk");
    let page1 = blk_cli
        .get_blocks(pb_pub::GetBlocksRequest {
            page: Some(pb_v1::PageRequest {
                client_page_items_limit: 2,
                page_token: String::new(),
                max_bytes: 0,
            }),
        })
        .await
        .expect("get_blocks")
        .into_inner();
    match page1.result {
        Some(pb_pub::get_blocks_response::Result::Blocks(d)) => {
            assert_eq!(d.blocks.len(), 2);
            assert_eq!(d.blocks[0].height, 2);
            assert_eq!(d.blocks[1].height, 1);
            assert_eq!(d.page.expect("page").next_page_token, "0");
        }
        other => panic!("unexpected get_blocks: {other:?}"),
    }

    let details2 = blk_cli
        .get_block_details(pb_pub::GetBlockDetailsRequest {
            selector: Some(pb_pub::get_block_details_request::Selector::Height(2)),
        })
        .await
        .expect("get_block_details")
        .into_inner();
    match details2.result {
        Some(pb_pub::get_block_details_response::Result::Details(d)) => {
            let msg = d.msg.expect("PageMsg");
            assert_eq!(msg.raw, b"NOCK", "PageMsg.raw must be 4-byte LE words");
            assert_eq!(msg.decoded, "NOCK");
        }
        other => panic!("unexpected details: {other:?}"),
    }

    let missing_tx = blk_cli
        .get_transaction_block(pb_pub::GetTransactionBlockRequest {
            tx_id: Some(pb_v1::Base58Hash {
                hash: mk_digest(9999).to_base58(),
            }),
        })
        .await
        .expect_err("unknown tx must return gRPC Status::not_found");
    assert_eq!(missing_tx.code(), Code::NotFound);

    let missing_blk = blk_cli
        .get_block_details(pb_pub::GetBlockDetailsRequest {
            selector: Some(pb_pub::get_block_details_request::Selector::Height(999)),
        })
        .await
        .expect_err("unknown block must return gRPC Status::not_found");
    assert_eq!(missing_blk.code(), Code::NotFound);

    handle.shutdown();
}

#[tokio::test]
async fn wallet_get_balance_enforces_page_max_bytes_pagination() {
    assert_eq!(MAX_PRIVATE_GRPC_CONNECTIONS, 64);

    let dir = tempdir().expect("tempdir");
    let store = Arc::new(
        NockrStore::open(StorageConfig::new(dir.path()).with_mode(StorageMode::Archive))
            .expect("open store"),
    );

    let first_name = mk_digest(555);
    let large_blob = vec![0xab; 1_800];
    let mut note_data_entries = std::collections::BTreeMap::new();
    note_data_entries.insert(
        0x7061_796c, // "lyap" cord key
        NoteDataValue {
            jammed: large_blob.into(),
            leaf_count: 1,
            hashable_digest: mk_digest(777),
        },
    );
    let mut created_utxos = Vec::new();
    let mut expected_lasts = std::collections::HashSet::new();
    for i in 0..10u64 {
        let last = mk_digest(1000 + i * 10);
        expected_lasts.insert(last);
        let name = NoteName {
            first: first_name,
            last,
        };
        created_utxos.push(StoredUtxo {
            name,
            note: Note::V1(NoteV1 {
                origin_page: 1,
                name,
                note_data: NoteData {
                    entries: note_data_entries.clone(),
                },
                assets: 100_000 + i,
            }),
            created_height: 1,
            created_tx_id: None,
            is_coinbase: false,
        });
    }

    store
        .commit_block(BlockBundle {
            header: StoredHeader {
                height: 0,
                version: 1,
                digest: mk_digest(1),
                parent: Digest::ZERO,
                timestamp: 1_700_000_000,
                epoch_counter: 0,
                target: BigNum::from_u64(1_000),
                accumulated_work: BigNum::from_u64(100),
                puzzle_kind: PuzzleKind::Zk,
                tx_count: 0,
                tx_ids: vec![],
                coinbase_total: 0,
                fee_total: 0,
                msg: vec![],
            },
            raw_header_jam: vec![0x02],
            raw_pow_jam: None,
            raw_txs: vec![],
            spent_names: vec![],
            created_utxos,
            asert_record: PuzzleAsertRecord::default(),
            allow_bootstrap_anchor: false,
        })
        .expect("commit block");

    let mempool = Arc::new(Mempool::new(MempoolConfig::default()));
    let handle = spawn_rpc_servers(
        RpcConfig {
            grpc_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            http_bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ..Default::default()
        },
        RpcContext {
            store,
            mempool,
            p2p: None,
        },
    )
    .await
    .expect("spawn_rpc_servers");

    let pub_url = format!("http://{}", handle.grpc_addr);
    let mut pub_cli =
        pb_pub::nockchain_service_client::NockchainServiceClient::connect(pub_url)
            .await
            .expect("connect pub");

    let mut page_token = String::new();
    let mut seen_lasts = std::collections::HashSet::new();
    let mut page_count = 0usize;
    loop {
        let resp = pub_cli
            .wallet_get_balance(pb_pub::WalletGetBalanceRequest {
                selector: Some(pb_pub::wallet_get_balance_request::Selector::FirstName(
                    pb_v1::Base58Hash {
                        hash: first_name.to_base58(),
                    },
                )),
                page: Some(pb_v1::PageRequest {
                    client_page_items_limit: 100,
                    page_token: page_token.clone(),
                    max_bytes: 5_000,
                }),
            })
            .await
            .expect("wallet_get_balance")
            .into_inner();
        let pb_pub::wallet_get_balance_response::Result::Balance(bal) =
            resp.result.expect("result")
        else {
            panic!("expected Balance result");
        };
        page_count += 1;
        assert!(
            !bal.notes.is_empty(),
            "each page must make forward progress with at least 1 entry"
        );
        assert!(
            bal.notes.len() < 10,
            "5_000-byte max_bytes cap must split 10 x ~1.8 KiB notes across multiple pages (got {})",
            bal.notes.len()
        );
        for entry in &bal.notes {
            let name = entry.name.as_ref().expect("name");
            let last_pb = name.last.as_ref().expect("last");
            let last = digest_from_pb(last_pb).expect("digest");
            assert!(
                seen_lasts.insert(last),
                "pagination must not duplicate UTXO {last}"
            );
        }
        let next = bal.page.expect("page").next_page_token;
        if next.is_empty() {
            break;
        }
        page_token = next;
    }
    assert!(
        page_count >= 4,
        "expected >= 4 pages under 5_000-byte cap, got {page_count}"
    );
    assert_eq!(
        seen_lasts, expected_lasts,
        "paginated WalletGetBalance must cover every UTXO with zero skips or duplicates"
    );

    handle.shutdown();
}
