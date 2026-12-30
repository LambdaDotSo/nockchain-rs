//! Persistent Ed25519 P2P identity keypair (`p2p_identity.key`) and atomic peer book
//! (`peers.json`) for fast restarts and stable `PeerId` across sessions.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use libp2p::identity::{KeyType, Keypair};
use libp2p::multiaddr::Protocol;
use libp2p::{Multiaddr, PeerId};
use serde::{Deserialize, Serialize};

use crate::error::P2pError;

/// File name for the persisted Ed25519 protobuf-encoded keypair inside `data_dir`.
pub const IDENTITY_KEY_FILENAME: &str = "p2p_identity.key";

/// File name for the persisted JSON peer book inside `data_dir`.
pub const PEER_BOOK_FILENAME: &str = "peers.json";

/// Maximum number of peers persisted in [`PeerBook`].
pub const MAX_PERSISTED_PEERS: usize = 256;

/// Maximum number of multiaddrs retained per persisted peer.
const MAX_ADDRS_PER_PEER: usize = 16;

/// Load an existing Ed25519 P2P keypair from `<data_dir>/p2p_identity.key`, or atomically
/// generate and persist a fresh Ed25519 keypair with `0o600` permissions on Unix.
pub fn load_or_create_keypair(data_dir: &Path) -> Result<Keypair, P2pError> {
    let key_path = data_dir.join(IDENTITY_KEY_FILENAME);
    if key_path.exists() {
        let bytes = fs::read(&key_path)?;
        if bytes.is_empty() {
            return Err(P2pError::Codec(format!(
                "persisted P2P identity file {} is empty",
                key_path.display()
            )));
        }
        let keypair = Keypair::from_protobuf_encoding(&bytes).map_err(|e| {
            P2pError::Codec(format!(
                "invalid protobuf P2P identity in {}: {e}",
                key_path.display()
            ))
        })?;
        if keypair.key_type() != KeyType::Ed25519 {
            return Err(P2pError::Codec(format!(
                "persisted P2P identity in {} must be Ed25519, got {:?}",
                key_path.display(),
                keypair.key_type()
            )));
        }
        return Ok(keypair);
    }

    fs::create_dir_all(data_dir)?;
    let keypair = Keypair::generate_ed25519();
    let encoded = keypair
        .to_protobuf_encoding()
        .map_err(|e| P2pError::Codec(format!("encode Ed25519 keypair failed: {e}")))?;

    let tmp_path = data_dir.join(format!("{IDENTITY_KEY_FILENAME}.tmp"));
    write_secret_file_atomic(&tmp_path, &key_path, &encoded)?;
    Ok(keypair)
}

fn write_secret_file_atomic(tmp_path: &Path, dst_path: &Path, data: &[u8]) -> Result<(), P2pError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(tmp_path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(data)?;
        file.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(tmp_path)?;
        file.write_all(data)?;
        file.sync_all()?;
    }
    fs::rename(tmp_path, dst_path)?;
    sync_parent_dir(dst_path)?;
    Ok(())
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> Result<(), P2pError> {
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let f = fs::File::open(dir)?;
        f.sync_all()?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> Result<(), P2pError> {
    Ok(())
}

/// Persisted peer entry stored in `peers.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedPeer {
    pub peer_id: String,
    pub addrs: Vec<String>,
    pub last_seen_unix: u64,
    pub success_count: u64,
    pub agent_version: Option<String>,
}

/// Bounded, atomically persisted peer book (`peers.json`), capped at [`MAX_PERSISTED_PEERS`].
#[derive(Clone, Debug, Default)]
pub struct PeerBook {
    peers: HashMap<String, PersistedPeer>,
    dirty: bool,
}

impl PeerBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.peers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn contains(&self, peer_id: &PeerId) -> bool {
        self.peers.contains_key(&peer_id.to_string())
    }

    /// Snapshot of all persisted peers ordered with proven peers (`success_count > 0`)
    /// strictly ahead of unproven peers, then by `(last_seen_unix, success_count)` descending.
    pub fn peers_ordered(&self) -> Vec<PersistedPeer> {
        let mut out: Vec<PersistedPeer> = self.peers.values().cloned().collect();
        out.sort_by(|a, b| {
            (b.success_count > 0)
                .cmp(&(a.success_count > 0))
                .then_with(|| b.last_seen_unix.cmp(&a.last_seen_unix))
                .then_with(|| b.success_count.cmp(&a.success_count))
                .then_with(|| a.peer_id.cmp(&b.peer_id))
        });
        out
    }

    /// Load a peer book from `path`. Returns an empty [`PeerBook`] if the file does not exist.
    pub fn load(path: &Path) -> Result<Self, P2pError> {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::new()),
            Err(e) => return Err(P2pError::Io(e)),
        };
        if bytes.is_empty() {
            return Ok(Self::new());
        }
        let entries: Vec<PersistedPeer> = serde_json::from_slice(&bytes).map_err(|e| {
            P2pError::Codec(format!(
                "invalid peer book JSON in {}: {e}",
                path.display()
            ))
        })?;

        let mut book = Self::new();
        for mut entry in entries {
            if PeerId::from_str(&entry.peer_id).is_err() {
                continue;
            }
            entry.addrs = sanitize_addr_strings(&entry.addrs);
            book.peers.insert(entry.peer_id.clone(), entry);
        }
        book.enforce_cap();
        book.dirty = false;
        Ok(book)
    }

    /// Atomically persist the peer book to `path` via temp file + fsync + rename.
    pub fn save_atomic(&mut self, path: &Path) -> Result<(), P2pError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let ordered = self.peers_ordered();
        let bytes = serde_json::to_vec_pretty(&ordered)
            .map_err(|e| P2pError::Codec(format!("serialize peer book failed: {e}")))?;

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(PEER_BOOK_FILENAME);
        let tmp_path = path.with_file_name(format!("{file_name}.tmp"));

        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        fs::rename(&tmp_path, path)?;
        sync_parent_dir(path)?;
        self.dirty = false;
        Ok(())
    }

    /// Record a peer observation (raw connection or Identify) WITHOUT bumping `success_count`.
    /// Existing stored dial addresses are preserved first so untrusted Identify announcements
    /// cannot hijack `addrs[0]`. Use [`Self::record_seen_with_priority`] with `promote_new = true`
    /// for verified outbound dial addresses or to promote validated listen addresses ahead of an
    /// inbound ephemeral source port.
    pub fn record_seen(
        &mut self,
        peer_id: PeerId,
        addrs: &[Multiaddr],
        agent_version: Option<String>,
    ) {
        self.record_seen_with_priority(peer_id, addrs, agent_version, false);
    }

    /// Record a peer observation with explicit address ordering control:
    /// - `promote_new = true`: place `addrs` ahead of previously stored addresses (for verified
    ///   outbound dials, or validated Identify listen addresses replacing an ephemeral inbound port).
    /// - `promote_new = false`: append `addrs` after previously stored addresses so untrusted
    ///   announcements cannot hijack a known working dial address at `addrs[0]`.
    pub fn record_seen_with_priority(
        &mut self,
        peer_id: PeerId,
        addrs: &[Multiaddr],
        agent_version: Option<String>,
        promote_new: bool,
    ) {
        let now = unix_now_secs();
        let pid_str = peer_id.to_string();
        let incoming_addrs: Vec<String> = addrs
            .iter()
            .filter(|a| is_dialable_addr(a))
            .map(|a| strip_p2p_protocol(a).to_string())
            .collect();

        let entry = self.peers.entry(pid_str.clone()).or_insert_with(|| PersistedPeer {
            peer_id: pid_str,
            addrs: Vec::new(),
            last_seen_unix: now,
            success_count: 0,
            agent_version: None,
        });

        entry.last_seen_unix = now;
        if let Some(ver) = agent_version {
            if !ver.is_empty() {
                entry.agent_version = Some(ver);
            }
        }

        if !incoming_addrs.is_empty() {
            let mut merged = Vec::with_capacity(
                (incoming_addrs.len() + entry.addrs.len()).min(MAX_ADDRS_PER_PEER),
            );
            let mut seen = HashSet::with_capacity(MAX_ADDRS_PER_PEER);
            if promote_new {
                for addr in incoming_addrs.into_iter().chain(entry.addrs.iter().cloned()) {
                    if seen.insert(addr.clone()) {
                        merged.push(addr);
                        if merged.len() >= MAX_ADDRS_PER_PEER {
                            break;
                        }
                    }
                }
            } else {
                for addr in entry.addrs.iter().cloned().chain(incoming_addrs) {
                    if seen.insert(addr.clone()) {
                        merged.push(addr);
                        if merged.len() >= MAX_ADDRS_PER_PEER {
                            break;
                        }
                    }
                }
            }
            entry.addrs = merged;
        }

        self.enforce_cap();
        self.dirty = true;
    }

    /// Increment `success_count` and refresh `last_seen_unix` for an already-tracked peer
    /// (e.g. after serving valid blocks).
    pub fn record_success(&mut self, peer_id: PeerId) {
        let pid_str = peer_id.to_string();
        if let Some(entry) = self.peers.get_mut(&pid_str) {
            entry.last_seen_unix = unix_now_secs();
            entry.success_count = entry.success_count.saturating_add(1);
            self.dirty = true;
        }
    }

    /// Remove a peer (e.g. after banning for consensus/protocol misbehavior).
    pub fn remove(&mut self, peer_id: &PeerId) -> bool {
        let removed = self.peers.remove(&peer_id.to_string()).is_some();
        if removed {
            self.dirty = true;
        }
        removed
    }

    /// Select up to `limit` persisted peers to dial on startup, ordered by recency & success.
    pub fn dial_candidates(&self, limit: usize) -> Vec<(PeerId, Vec<Multiaddr>)> {
        let mut out = Vec::new();
        for entry in self.peers_ordered() {
            if out.len() >= limit {
                break;
            }
            let Ok(peer_id) = PeerId::from_str(&entry.peer_id) else {
                continue;
            };
            let addrs: Vec<Multiaddr> = entry
                .addrs
                .iter()
                .filter_map(|s| Multiaddr::from_str(s).ok())
                .filter(is_dialable_addr)
                .collect();
            if !addrs.is_empty() {
                out.push((peer_id, addrs));
            }
        }
        out
    }

    fn enforce_cap(&mut self) {
        if self.peers.len() <= MAX_PERSISTED_PEERS {
            return;
        }
        let ordered = self.peers_ordered();
        let keep: HashSet<String> = ordered
            .into_iter()
            .take(MAX_PERSISTED_PEERS)
            .map(|p| p.peer_id)
            .collect();
        self.peers.retain(|k, _| keep.contains(k));
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn strip_p2p_protocol(addr: &Multiaddr) -> Multiaddr {
    addr.iter()
        .filter(|p| !matches!(p, Protocol::P2p(_)))
        .collect()
}

fn is_dialable_addr(addr: &Multiaddr) -> bool {
    let mut has_transport = false;
    for proto in addr.iter() {
        match proto {
            Protocol::Ip4(ip) if ip.is_unspecified() => return false,
            Protocol::Ip6(ip) if ip.is_unspecified() => return false,
            Protocol::Udp(0) | Protocol::Tcp(0) => return false,
            Protocol::QuicV1 | Protocol::Quic | Protocol::Tcp(_) | Protocol::Dnsaddr(_) => {
                has_transport = true;
            }
            _ => {}
        }
    }
    has_transport
}

fn sanitize_addr_strings(raw: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(raw.len().min(MAX_ADDRS_PER_PEER));
    let mut seen = HashSet::with_capacity(raw.len().min(MAX_ADDRS_PER_PEER));
    for s in raw {
        if let Ok(ma) = Multiaddr::from_str(s) {
            if is_dialable_addr(&ma) {
                let norm = strip_p2p_protocol(&ma).to_string();
                if seen.insert(norm.clone()) {
                    out.push(norm);
                    if out.len() >= MAX_ADDRS_PER_PEER {
                        break;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keypair_persists_with_strict_unix_perms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kp1 = load_or_create_keypair(dir.path()).expect("create keypair");
        let pid1 = PeerId::from(kp1.public());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta = fs::metadata(dir.path().join(IDENTITY_KEY_FILENAME)).expect("meta");
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        }

        let kp2 = load_or_create_keypair(dir.path()).expect("reload keypair");
        let pid2 = PeerId::from(kp2.public());
        assert_eq!(pid1, pid2);
    }

    #[test]
    fn peer_book_atomic_roundtrip_cap_and_ordering() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(PEER_BOOK_FILENAME);

        let mut book = PeerBook::load(&path).expect("load missing");
        assert!(book.is_empty());

        let p1 = PeerId::random();
        let p2 = PeerId::random();
        let a1: Multiaddr = "/ip4/127.0.0.1/udp/10001/quic-v1".parse().expect("ma1");
        let a2: Multiaddr = "/ip4/127.0.0.1/udp/10002/quic-v1".parse().expect("ma2");

        book.record_seen(p1, &[a1.clone()], Some("nockr/0.1.0".into()));
        book.record_seen(p2, &[a2.clone()], Some("nockchain/1.0".into()));
        book.record_success(p2);
        book.save_atomic(&path).expect("save_atomic");

        let reloaded = PeerBook::load(&path).expect("reload");
        assert_eq!(reloaded.len(), 2);
        let cands = reloaded.dial_candidates(10);
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].0, p2);
        assert_eq!(cands[0].1, vec![a2]);
        assert_eq!(cands[1].0, p1);
        assert_eq!(cands[1].1, vec![a1]);

        // Verify cap at MAX_PERSISTED_PEERS (256).
        let mut big = PeerBook::new();
        for i in 0..(MAX_PERSISTED_PEERS + 32) {
            let ma: Multiaddr = format!("/ip4/127.0.0.1/udp/{}/quic-v1", 20_000 + i)
                .parse()
                .expect("ma");
            big.record_seen(PeerId::random(), &[ma], None);
        }
        assert_eq!(big.len(), MAX_PERSISTED_PEERS);
    }

    #[test]
    fn peer_book_sybil_record_seen_flood_cannot_evict_proven_honest_peers() {
        let mut book = PeerBook::new();
        let honest = PeerId::random();
        let honest_addr: Multiaddr = "/ip4/127.0.0.1/udp/19001/quic-v1".parse().expect("ma");
        book.record_seen(honest, &[honest_addr], Some("nockr/0.1.0".into()));
        assert_eq!(
            book.peers_ordered()[0].success_count,
            0,
            "record_seen MUST NOT bump success_count"
        );
        book.record_success(honest);
        assert_eq!(book.peers_ordered()[0].success_count, 1);

        // Flood more than MAX_PERSISTED_PEERS raw Sybil observations.
        for i in 0..(MAX_PERSISTED_PEERS + 64) {
            let ma: Multiaddr = format!("/ip4/127.0.0.1/udp/{}/quic-v1", 30_000 + i)
                .parse()
                .expect("ma");
            book.record_seen(PeerId::random(), &[ma], None);
        }
        assert_eq!(book.len(), MAX_PERSISTED_PEERS);
        assert!(
            book.contains(&honest),
            "proven honest peer MUST survive Sybil record_seen flood!"
        );
        assert_eq!(
            book.peers_ordered()[0].peer_id,
            honest.to_string(),
            "proven honest peer MUST remain highest-ranked dial candidate"
        );
    }
}
