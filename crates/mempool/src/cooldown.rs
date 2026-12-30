//! O(1)-bounded per-txid resend / gossip cooldown cache.
//!
//! Eliminates zombie tx re-broadcast storms across P2P and gRPC `SendTransaction`
//! without unbounded memory growth (hard-capped ring buffer + map).

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use nockr_primitives::tip5::Digest;
use parking_lot::Mutex;

/// Bounded per-txid cooldown tracker.
pub struct TxCooldownCache {
    cooldown: Duration,
    max_entries: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    seen: HashMap<Digest, Instant>,
    order: VecDeque<(Digest, Instant)>,
}

impl TxCooldownCache {
    pub fn new(cooldown: Duration, max_entries: usize) -> Self {
        let cap = max_entries.max(64);
        Self {
            cooldown,
            max_entries: cap,
            inner: Mutex::new(Inner {
                seen: HashMap::with_capacity(cap.min(4096)),
                order: VecDeque::with_capacity(cap.min(4096)),
            }),
        }
    }

    /// Atomically checks whether `tx_id` is allowed to be broadcast/accepted right now.
    ///
    /// Returns `Ok(())` and records the current timestamp if NOT on cooldown, or
    /// `Err(remaining)` if still within the cooldown window.
    pub fn check_and_mark(&self, tx_id: Digest) -> Result<(), Duration> {
        let now = Instant::now();
        let mut g = self.inner.lock();

        // Opportunistically evict expired front entries in O(1) amortized.
        while let Some(&(front_id, front_ts)) = g.order.front() {
            if now.saturating_duration_since(front_ts) >= self.cooldown {
                g.order.pop_front();
                if g.seen.get(&front_id) == Some(&front_ts) {
                    g.seen.remove(&front_id);
                }
            } else {
                break;
            }
        }

        if let Some(&prev) = g.seen.get(&tx_id) {
            let elapsed = now.saturating_duration_since(prev);
            if elapsed < self.cooldown {
                return Err(self.cooldown - elapsed);
            }
        }

        // Enforce strict capacity ceiling (O(1) FIFO eviction).
        while g.seen.len() >= self.max_entries {
            if let Some((old_id, old_ts)) = g.order.pop_front() {
                if g.seen.get(&old_id) == Some(&old_ts) {
                    g.seen.remove(&old_id);
                }
            } else {
                g.seen.clear();
                break;
            }
        }

        g.seen.insert(tx_id, now);
        g.order.push_back((tx_id, now));
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.inner.lock().seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
