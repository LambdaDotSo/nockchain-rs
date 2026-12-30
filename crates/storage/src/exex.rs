//! Reth-inspired Execution Extensions (ExEx) notification stream.
//!
//! Downstream consumers (gRPC subscriptions, block explorers, bridges, custom indexers)
//! subscribe to reorg-aware, atomic state-diff notifications emitted immediately after
//! every durable commit, revert, or reorganization.

use std::sync::Arc;

use nockr_primitives::tip5::Digest;
use nockr_primitives::tx::NoteName;
use tokio::sync::broadcast;

use crate::types::{StoredHeader, StoredUtxo};

/// Atomic state-transition notification broadcast to all subscribed ExEx consumers.
#[derive(Clone, Debug)]
pub enum ExExNotification {
    /// One or more canonical blocks were appended to the chain tip.
    ChainCommitted {
        tip_height: u64,
        tip_hash: Digest,
        headers: Vec<StoredHeader>,
        created_utxos: Vec<StoredUtxo>,
        spent_names: Vec<NoteName>,
    },
    /// Canonical blocks were reverted (e.g., manual rollback or fork preparation).
    ChainReverted {
        new_tip_height: Option<u64>,
        new_tip_hash: Option<Digest>,
        reverted_heights: Vec<u64>,
        restored_utxos: Vec<StoredUtxo>,
        removed_names: Vec<NoteName>,
    },
    /// Atomic chain reorganization from `old_tip` to `new_tip` via `common_ancestor_height`.
    ChainReorged {
        common_ancestor_height: u64,
        old_tip_height: u64,
        old_tip_hash: Digest,
        new_tip_height: u64,
        new_tip_hash: Digest,
        reverted_heights: Vec<u64>,
        committed_headers: Vec<StoredHeader>,
        created_utxos: Vec<StoredUtxo>,
        spent_names: Vec<NoteName>,
    },
}

/// Fan-out hub for ExEx notifications.
#[derive(Clone)]
pub struct ExExHub {
    tx: broadcast::Sender<Arc<ExExNotification>>,
}

impl ExExHub {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(16));
        Self { tx }
    }

    /// Subscribe to future notifications.
    pub fn subscribe(&self) -> broadcast::Receiver<Arc<ExExNotification>> {
        self.tx.subscribe()
    }

    /// Broadcast a notification; succeeds even when zero subscribers are listening.
    pub fn publish(&self, notif: ExExNotification) {
        let _ = self.tx.send(Arc::new(notif));
    }

    pub fn receiver_count(&self) -> usize {
        self.tx.receiver_count()
    }
}
