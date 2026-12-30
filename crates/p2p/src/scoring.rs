//! Anti-DoS per-peer and per-IP reputation scoring and token-bucket rate limiting.
//!
//! Defends against:
//! - Sybil / eclipse connection floods (per-IP active connection ceiling)
//! - Bandwidth exhaustion (per-peer + per-IP sliding token bucket)
//! - Crafted proof / invalid tx spam (immediate severe score penalty & timed ban)
//! - Memory exhaustion in ban tables (strictly bounded LRU/FIFO capacity)

use std::collections::HashMap;
use std::net::IpAddr;
use std::time::{Duration, Instant};

pub use libp2p::PeerId;
use parking_lot::Mutex;

/// Score threshold at or below which a peer is banned.
pub const BAN_SCORE_THRESHOLD: i64 = -100;

/// Standard reputation deltas.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ScoreAction {
    ValidBlock,
    ValidTx,
    RequestTimeout,
    MalformedFrame,
    InvalidTx,
    InvalidPow,
    OversizedPayload,
}

impl ScoreAction {
    pub const fn delta(self) -> i64 {
        match self {
            Self::ValidBlock => 10,
            Self::ValidTx => 2,
            Self::RequestTimeout => -10,
            Self::MalformedFrame => -40,
            Self::InvalidTx => -30,
            Self::InvalidPow => -100, // instant ban
            Self::OversizedPayload => -50,
        }
    }
}

/// Configuration for [`PeerScorer`].
#[derive(Clone, Debug)]
pub struct PeerScorerConfig {
    pub ban_duration: Duration,
    pub max_tracked_peers: usize,
    pub max_connections_per_ip: usize,
    /// Sustained inbound bytes/sec allowed per peer before throttling.
    pub peer_bytes_per_sec: u64,
    /// Burst bytes allowed per peer.
    pub peer_burst_bytes: u64,
}

impl Default for PeerScorerConfig {
    fn default() -> Self {
        Self {
            ban_duration: Duration::from_secs(3600),
            max_tracked_peers: 8_192,
            max_connections_per_ip: 4,
            peer_bytes_per_sec: 8 * 1024 * 1024, // 8 MiB/s
            peer_burst_bytes: 32 * 1024 * 1024,  // 32 MiB burst
        }
    }
}

struct PeerRecord {
    score: i64,
    banned_until: Option<Instant>,
    tokens: f64,
    last_refill: Instant,
    last_seen: Instant,
}

/// Canonicalize an IP address so IPv4-mapped IPv6 (`::ffff:a.b.c.d`) shares the same
/// accounting, rate-limit, and exclusion bucket as native IPv4 `a.b.c.d`.
pub fn canonical_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
    }
}

struct ScorerInner {
    peers: HashMap<PeerId, PeerRecord>,
    ip_conns: HashMap<IpAddr, usize>,
    /// Bounded per-IP transport/protocol abuse strikes `(count, window_start)`.
    ip_abuse_strikes: HashMap<IpAddr, (u32, Instant)>,
    /// Bounded per-IP temporary exclusion table (transport/codec/EquiX DoS only;
    /// liar-block consensus bans stay PeerId-scoped per Nockchain networking policy).
    banned_ips: HashMap<IpAddr, Instant>,
}

const MAX_BANNED_IPS: usize = 4_096;
const IP_ABUSE_STRIKE_THRESHOLD: u32 = 8;
const IP_ABUSE_WINDOW: Duration = Duration::from_secs(300);
const IP_ABUSE_BAN_DURATION: Duration = Duration::from_secs(900);

/// Thread-safe reputation and rate-limiting engine for `nockr-p2p`.
pub struct PeerScorer {
    config: PeerScorerConfig,
    inner: Mutex<ScorerInner>,
}

impl PeerScorer {
    pub fn new(config: PeerScorerConfig) -> Self {
        Self {
            config,
            inner: Mutex::new(ScorerInner {
                peers: HashMap::new(),
                ip_conns: HashMap::new(),
                ip_abuse_strikes: HashMap::new(),
                banned_ips: HashMap::new(),
            }),
        }
    }

    /// Number of peer entries currently tracked in the reputation/ban table.
    pub fn tracked_peers_len(&self) -> usize {
        self.inner.lock().peers.len()
    }

    /// Record a reputation adjustment; returns `true` iff the peer is now banned.
    pub fn record(&self, peer: PeerId, action: ScoreAction) -> bool {
        let now = Instant::now();
        let mut g = self.inner.lock();
        if self.config.max_tracked_peers == 0 {
            return action.delta() <= BAN_SCORE_THRESHOLD;
        }
        if !g.peers.contains_key(&peer) {
            self.evict_if_full(&mut g, now);
        }

        let rec = g.peers.entry(peer).or_insert_with(|| PeerRecord {
            score: 0,
            banned_until: None,
            tokens: self.config.peer_burst_bytes as f64,
            last_refill: now,
            last_seen: now,
        });
        rec.last_seen = now;
        if rec.banned_until.is_some_and(|u| now >= u) {
            rec.score = 0;
            rec.banned_until = None;
        }
        rec.score = (rec.score + action.delta()).clamp(-200, 200);
        if rec.score <= BAN_SCORE_THRESHOLD {
            rec.banned_until = Some(now + self.config.ban_duration);
            return true;
        }
        false
    }

    /// Check if `peer` is currently banned.
    pub fn is_banned(&self, peer: &PeerId) -> bool {
        let now = Instant::now();
        let g = self.inner.lock();
        g.peers
            .get(peer)
            .and_then(|r| r.banned_until)
            .is_some_and(|until| now < until)
    }

    /// Current score for `peer` (defaults to `0` for unknown peers or peers with expired bans).
    pub fn score(&self, peer: &PeerId) -> i64 {
        let now = Instant::now();
        self.inner.lock().peers.get(peer).map_or(0, |r| {
            if r.banned_until.is_some_and(|u| now >= u) {
                0
            } else {
                r.score
            }
        })
    }

    /// Charge `bytes` against `peer`'s token bucket; returns `false` if throttled.
    pub fn charge_bytes(&self, peer: PeerId, bytes: u64) -> bool {
        let now = Instant::now();
        let mut g = self.inner.lock();
        if self.config.max_tracked_peers == 0 {
            return bytes <= self.config.peer_burst_bytes;
        }
        if !g.peers.contains_key(&peer) {
            self.evict_if_full(&mut g, now);
        }

        let rec = g.peers.entry(peer).or_insert_with(|| PeerRecord {
            score: 0,
            banned_until: None,
            tokens: self.config.peer_burst_bytes as f64,
            last_refill: now,
            last_seen: now,
        });
        rec.last_seen = now;
        if let Some(until) = rec.banned_until {
            if now < until {
                return false;
            }
            rec.score = 0;
            rec.banned_until = None;
        }
        let elapsed = now.saturating_duration_since(rec.last_refill).as_secs_f64();
        rec.last_refill = now;
        rec.tokens = (rec.tokens + elapsed * self.config.peer_bytes_per_sec as f64)
            .min(self.config.peer_burst_bytes as f64);

        let cost = bytes as f64;
        if rec.tokens >= cost {
            rec.tokens -= cost;
            true
        } else {
            false
        }
    }

    /// Register a connection from `ip`; returns `false` if `ip` is excluded or per-IP cap is exceeded.
    pub fn try_add_ip_connection(&self, ip: IpAddr) -> bool {
        let ip = canonical_ip(ip);
        let now = Instant::now();
        let mut g = self.inner.lock();
        if let Some(&until) = g.banned_ips.get(&ip) {
            if now < until {
                return false;
            }
            g.banned_ips.remove(&ip);
        }
        let count = g.ip_conns.entry(ip).or_insert(0);
        if *count >= self.config.max_connections_per_ip {
            return false;
        }
        *count += 1;
        true
    }

    /// Record a transport/codec/EquiX-PoW DoS abuse strike against `ip` (e.g., malformed frame
    /// or invalid-PoW flood across rotating `PeerId`s). Returns `true` iff `ip` is now excluded.
    pub fn record_ip_abuse(&self, ip: IpAddr) -> bool {
        let ip = canonical_ip(ip);
        let now = Instant::now();
        let mut g = self.inner.lock();
        if g.banned_ips.get(&ip).is_some_and(|&until| now < until) {
            return true;
        }
        if g.ip_abuse_strikes.len() >= MAX_BANNED_IPS && !g.ip_abuse_strikes.contains_key(&ip) {
            g.ip_abuse_strikes
                .retain(|_, (_, start)| now.saturating_duration_since(*start) < IP_ABUSE_WINDOW);
            if g.ip_abuse_strikes.len() >= MAX_BANNED_IPS {
                if let Some(oldest) = g
                    .ip_abuse_strikes
                    .iter()
                    .min_by_key(|(_, (_, start))| *start)
                    .map(|(k, _)| *k)
                {
                    g.ip_abuse_strikes.remove(&oldest);
                }
            }
        }
        let entry = g.ip_abuse_strikes.entry(ip).or_insert((0, now));
        if now.saturating_duration_since(entry.1) >= IP_ABUSE_WINDOW {
            *entry = (1, now);
        } else {
            entry.0 = entry.0.saturating_add(1);
        }
        if entry.0 >= IP_ABUSE_STRIKE_THRESHOLD {
            g.ip_abuse_strikes.remove(&ip);
            if g.banned_ips.len() >= MAX_BANNED_IPS && !g.banned_ips.contains_key(&ip) {
                g.banned_ips.retain(|_, until| now < *until);
                if g.banned_ips.len() >= MAX_BANNED_IPS {
                    if let Some(oldest) = g
                        .banned_ips
                        .iter()
                        .min_by_key(|(_, until)| **until)
                        .map(|(k, _)| *k)
                    {
                        g.banned_ips.remove(&oldest);
                    }
                }
            }
            g.banned_ips.insert(ip, now + IP_ABUSE_BAN_DURATION);
            return true;
        }
        false
    }

    /// Check if `ip` is currently under a temporary transport-abuse exclusion.
    pub fn is_ip_banned(&self, ip: &IpAddr) -> bool {
        let ip = canonical_ip(*ip);
        let now = Instant::now();
        self.inner
            .lock()
            .banned_ips
            .get(&ip)
            .is_some_and(|&until| now < until)
    }

    /// Release a connection slot for `ip`.
    pub fn remove_ip_connection(&self, ip: IpAddr) {
        let ip = canonical_ip(ip);
        let mut g = self.inner.lock();
        if let Some(c) = g.ip_conns.get_mut(&ip) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                g.ip_conns.remove(&ip);
            }
        }
    }

    /// Active tracked connection count for `ip`.
    pub fn ip_connection_count(&self, ip: &IpAddr) -> usize {
        let ip = canonical_ip(*ip);
        self.inner.lock().ip_conns.get(&ip).copied().unwrap_or(0)
    }

    fn evict_if_full(&self, g: &mut ScorerInner, now: Instant) {
        if self.config.max_tracked_peers == 0 {
            g.peers.clear();
            return;
        }
        while g.peers.len() >= self.config.max_tracked_peers {
            // Prefer evicting expired bans / oldest idle unbanned entries first.
            let oldest_unbanned = g
                .peers
                .iter()
                .filter(|(_, r)| r.banned_until.is_none_or(|u| now >= u))
                .min_by_key(|(_, r)| r.last_seen)
                .map(|(k, _)| *k);

            // If every tracked slot is actively banned (e.g. ephemeral-PeerId ban flood),
            // evict the oldest banned entry (earliest `banned_until`, tie-broken by `last_seen`)
            // so `g.peers` stays strictly bounded `<= max_tracked_peers`!
            let victim = oldest_unbanned.or_else(|| {
                g.peers
                    .iter()
                    .min_by_key(|(_, r)| (r.banned_until, r.last_seen))
                    .map(|(k, _)| *k)
            });

            match victim {
                Some(k) => {
                    g.peers.remove(&k);
                }
                None => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};

    use super::*;

    #[test]
    fn scorer_bans_on_invalid_pow_and_enforces_ip_cap() {
        let scorer = PeerScorer::new(PeerScorerConfig {
            max_connections_per_ip: 2,
            ..Default::default()
        });
        let peer = PeerId::random();
        assert!(!scorer.is_banned(&peer));
        assert!(scorer.record(peer, ScoreAction::InvalidPow));
        assert!(scorer.is_banned(&peer));
        assert!(!scorer.charge_bytes(peer, 100));

        let ip = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
        assert!(scorer.try_add_ip_connection(ip));
        assert!(scorer.try_add_ip_connection(ip));
        assert!(!scorer.try_add_ip_connection(ip));
        scorer.remove_ip_connection(ip);
        assert!(scorer.try_add_ip_connection(ip));
    }

    #[test]
    fn scorer_strictly_bounds_table_under_banned_ephemeral_peer_flood() {
        let max_peers = 256;
        let scorer = PeerScorer::new(PeerScorerConfig {
            max_tracked_peers: max_peers,
            ban_duration: Duration::from_secs(3600),
            ..Default::default()
        });

        let mut last_peer = PeerId::random();
        for _ in 0..12_000 {
            let p = PeerId::random();
            assert!(scorer.record(p, ScoreAction::InvalidPow));
            assert!(
                scorer.tracked_peers_len() <= max_peers,
                "tracked peers {} exceeded cap {max_peers}",
                scorer.tracked_peers_len()
            );
            last_peer = p;
        }
        assert_eq!(scorer.tracked_peers_len(), max_peers);
        assert!(scorer.is_banned(&last_peer));

        // Also verify default capacity (8,192) stays strictly bounded under >10,000 banned peers.
        let default_scorer = PeerScorer::new(PeerScorerConfig::default());
        for _ in 0..10_500 {
            let p = PeerId::random();
            let _ = default_scorer.record(p, ScoreAction::InvalidPow);
        }
        assert!(
            default_scorer.tracked_peers_len() <= PeerScorerConfig::default().max_tracked_peers
        );
    }

    #[test]
    fn scorer_default_ip_cap_is_four() {
        assert_eq!(PeerScorerConfig::default().max_connections_per_ip, 4);
    }

    #[test]
    fn scorer_expired_ban_resets_score_and_does_not_reban_on_valid_block() {
        let scorer = PeerScorer::new(PeerScorerConfig {
            ban_duration: Duration::from_millis(25),
            ..Default::default()
        });
        let peer = PeerId::random();

        // Push score well below -100 (-140) so +10 without reset would stay <= -100!
        assert!(scorer.record(peer, ScoreAction::InvalidPow));
        assert!(scorer.record(peer, ScoreAction::MalformedFrame));
        assert!(scorer.is_banned(&peer));
        assert_eq!(scorer.score(&peer), -140);

        // Wait for ban to expire.
        std::thread::sleep(Duration::from_millis(40));
        assert!(!scorer.is_banned(&peer));
        assert_eq!(scorer.score(&peer), 0);

        // Recording ValidBlock after ban expiry MUST reset score to 0 first -> +10, NOT re-ban!
        assert!(!scorer.record(peer, ScoreAction::ValidBlock));
        assert!(!scorer.is_banned(&peer));
        assert_eq!(scorer.score(&peer), ScoreAction::ValidBlock.delta());
    }
}
