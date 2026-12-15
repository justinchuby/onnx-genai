//! Content-addressed two-tier (RAM hot + SSD cold) block-chained prefix &
//! hybrid recurrent-sidecar store.
//!
//! ## Design
//! - **SHA-256 block chain**: prompts are partitioned into fixed-size blocks
//!   (`default = 256` tokens). Block `i` hashes
//!   `("nxrt-tiered-prefix-v1" || namespace || hash[i-1] || tokens[i*B..(i+1)*B])`
//!   so prefixes from distinct models, quantizations, KV dtypes, or
//!   conditioning identities never collide.
//! - **RAM hot tier**: bounded LRU map providing sub-millisecond prefix hits.
//! - **SSD cold tier**: two-level fanout files
//!   `<dir>/<hex[0..2]>/<hash>.nxkv` paired with exact-boundary recurrent state
//!   sidecars `<dir>/_recurrent_sidecars/<sig>/<hash>.nxrec` for hybrid
//!   GDN/Conv/PLE architectures. Every SSD file carries a versioned header and
//!   SHA-256 integrity digest and is published via `temp -> sync_all -> rename`.
//! - **Async background writer + read-through**: `put` returns immediately
//!   after updating the RAM tier and enqueues the SSD flush on a dedicated
//!   background worker thread. `get` checks `RAM -> pending writes -> SSD`
//!   (promoting SSD hits back into RAM).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};

/// Default block width in tokens for SHA-256 prefix block chaining.
pub const DEFAULT_PREFIX_BLOCK_TOKENS: usize = 256;

const BLOCK_MAGIC: &[u8; 8] = b"NXKVBLK2";
const SIDECAR_MAGIC: &[u8; 8] = b"NXRECS01";
/// Primary `.nxkv` header: magic(8) + token_len(8) + payload_len(8) +
/// payload_sha256(32) + paired_sidecar_sha256(32) = 88 bytes.
/// Embedding `paired_sidecar_sha256` cryptographically binds each `.nxkv` file
/// to the exact generation of its paired `.nxrec` sidecar.
const KV_HEADER_LEN: usize = 8 + 8 + 8 + 32 + 32;
/// Sidecar `.nxrec` header: magic(8) + token_len(8) + payload_len(8) + sha256(32) = 56 bytes.
const SIDECAR_HEADER_LEN: usize = 8 + 8 + 8 + 32;
const MAX_SINGLE_FRAME_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB hard read cap
const ORPHAN_SIDECAR_GRACE_SECS: u64 = 60;
const DEFAULT_MAX_PENDING_WRITE_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB
const WRITER_QUEUE_CAPACITY: usize = 64;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// 256-bit chained content hash identifying one exact prefix block boundary.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixBlockHash(pub [u8; 32]);

impl PrefixBlockHash {
    pub fn to_hex(self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    pub fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
        }
        Some(Self(out))
    }

    fn shard_prefix(self) -> String {
        format!("{:02x}", self.0[0])
    }
}

impl std::fmt::Debug for PrefixBlockHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PrefixBlockHash({}..)", &self.to_hex()[..12])
    }
}

/// Compute the chained SHA-256 hashes for every full `block_tokens`-wide block
/// strictly shorter than `tokens.len()` (leaving at least one suffix token so
/// the caller can evaluate final logits), returning `(token_boundary, hash)`.
pub fn compute_prefix_block_chain(
    namespace: &[u8],
    tokens: &[u32],
    block_tokens: usize,
) -> Vec<(usize, PrefixBlockHash)> {
    if block_tokens == 0 || tokens.len() <= block_tokens {
        return Vec::new();
    }
    let full_blocks = (tokens.len() - 1) / block_tokens;
    let mut chain = Vec::with_capacity(full_blocks);
    let mut parent = [0u8; 32];
    let ns_len = (namespace.len() as u64).to_le_bytes();
    let block_w = (block_tokens as u64).to_le_bytes();
    for block_idx in 0..full_blocks {
        let start = block_idx * block_tokens;
        let end = start + block_tokens;
        let mut hasher = Sha256::new();
        hasher.update(b"nxrt-tiered-prefix-v1");
        hasher.update(ns_len);
        hasher.update(namespace);
        hasher.update(block_w);
        hasher.update(parent);
        for &tok in &tokens[start..end] {
            hasher.update(tok.to_le_bytes());
        }
        let digest: [u8; 32] = hasher.finalize().into();
        parent = digest;
        chain.push((end, PrefixBlockHash(digest)));
    }
    chain
}

/// One cached prefix boundary payload: active-trimmed KV bytes plus an
/// optional exact-boundary recurrent sidecar (GDN/Conv/PLE/node states).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredPrefixBlock {
    pub token_len: usize,
    pub kv_bytes: Vec<u8>,
    pub recurrent_sidecar: Option<Vec<u8>>,
    /// Short hex-safe signature identifying the recurrent state schema (used to
    /// namespace `_recurrent_sidecars/<sig>/<hash>.nxrec`).
    pub sidecar_sig: String,
}

impl TieredPrefixBlock {
    pub fn total_bytes(&self) -> u64 {
        (self.kv_bytes.len() as u64).saturating_add(
            self.recurrent_sidecar
                .as_ref()
                .map_or(0, |s| s.len() as u64),
        )
    }
}

/// Configuration for [`TieredPrefixStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredPrefixConfig {
    /// Directory for the cold SSD tier. `None` runs RAM-only caching.
    pub cache_dir: Option<PathBuf>,
    /// Maximum resident RAM bytes in the hot tier (`0` disables RAM retention).
    pub ram_max_bytes: u64,
    /// Maximum on-disk bytes in the cold SSD tier (`0` disables SSD persistence).
    pub ssd_max_bytes: u64,
    /// Token alignment width per chained block (default: `256`).
    pub block_tokens: usize,
    /// Maximum aggregate bytes queued for background SSD writes before new
    /// writes are dropped gracefully instead of stalling decode.
    pub max_pending_write_bytes: u64,
}

impl Default for TieredPrefixConfig {
    fn default() -> Self {
        Self {
            cache_dir: None,
            ram_max_bytes: 2 * 1024 * 1024 * 1024,
            ssd_max_bytes: 16 * 1024 * 1024 * 1024,
            block_tokens: DEFAULT_PREFIX_BLOCK_TOKENS,
            max_pending_write_bytes: DEFAULT_MAX_PENDING_WRITE_BYTES,
        }
    }
}

/// Which tier satisfied a [`TieredPrefixStore::get`] lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieredPrefixHitTier {
    Ram,
    PendingWrite,
    Ssd,
}

/// Live telemetry snapshot for [`TieredPrefixStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TieredPrefixStats {
    pub lookups: u64,
    pub ram_hits: u64,
    pub pending_hits: u64,
    pub ssd_hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub ssd_writes_completed: u64,
    pub ssd_writes_dropped: u64,
    pub ram_evictions: u64,
    pub ssd_evictions: u64,
    pub corrupt_rejections: u64,
    pub ram_bytes: u64,
    pub ssd_bytes: u64,
    pub ram_blocks: usize,
    pub ssd_blocks: usize,
    pub restored_tokens: u64,
}

struct RamEntry {
    block: Arc<TieredPrefixBlock>,
    bytes: u64,
    last_access: u64,
}

#[derive(Clone, Debug)]
struct SsdEntry {
    kv_path: PathBuf,
    sidecar_path: Option<PathBuf>,
    bytes: u64,
    last_access: u64,
}

struct StoreState {
    clock: u64,
    ram: HashMap<PrefixBlockHash, RamEntry>,
    ram_bytes: u64,
    pending: HashMap<PrefixBlockHash, Arc<TieredPrefixBlock>>,
    pending_bytes: u64,
    ssd: HashMap<PrefixBlockHash, SsdEntry>,
    ssd_bytes: u64,
    stats: TieredPrefixStats,
}

impl StoreState {
    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn insert_ram(&mut self, hash: PrefixBlockHash, block: Arc<TieredPrefixBlock>, limit: u64) {
        let bytes = block.total_bytes();
        if limit == 0 || bytes > limit {
            return;
        }
        if let Some(prev) = self.ram.remove(&hash) {
            self.ram_bytes = self.ram_bytes.saturating_sub(prev.bytes);
        }
        while self.ram_bytes.saturating_add(bytes) > limit {
            let Some((&victim, _)) = self.ram.iter().min_by_key(|(_, e)| e.last_access) else {
                break;
            };
            if let Some(evicted) = self.ram.remove(&victim) {
                self.ram_bytes = self.ram_bytes.saturating_sub(evicted.bytes);
                self.stats.ram_evictions += 1;
            }
        }
        let stamp = self.tick();
        self.ram.insert(
            hash,
            RamEntry {
                block,
                bytes,
                last_access: stamp,
            },
        );
        self.ram_bytes = self.ram_bytes.saturating_add(bytes);
    }

    fn evict_ssd_to_budget(&mut self, limit: u64) -> Vec<PathBuf> {
        let mut to_remove = Vec::new();
        while self.ssd_bytes > limit {
            let Some((&victim, _)) = self.ssd.iter().min_by_key(|(_, e)| e.last_access) else {
                break;
            };
            if let Some(evicted) = self.ssd.remove(&victim) {
                self.ssd_bytes = self.ssd_bytes.saturating_sub(evicted.bytes);
                self.stats.ssd_evictions += 1;
                to_remove.push(evicted.kv_path);
                if let Some(sc) = evicted.sidecar_path {
                    to_remove.push(sc);
                }
            }
        }
        to_remove
    }
}

enum WriterMessage {
    Write {
        hash: PrefixBlockHash,
        block: Arc<TieredPrefixBlock>,
    },
    Prefetch {
        kv_path: PathBuf,
        sidecar_path: Option<PathBuf>,
    },
    Flush(mpsc::Sender<()>),
}

/// Thread-safe two-tier RAM + SSD content-addressed prefix block store.
pub struct TieredPrefixStore {
    config: TieredPrefixConfig,
    state: Arc<Mutex<StoreState>>,
    writer_tx: Option<SyncSender<WriterMessage>>,
    writer_handle: Option<JoinHandle<()>>,
}

impl TieredPrefixStore {
    /// Open or initialize a two-tier prefix store. When `cache_dir` is set and
    /// `ssd_max_bytes > 0`, scans existing `.nxkv` / `_recurrent_sidecars` files
    /// so warm prefixes survive process restarts.
    pub fn open(config: TieredPrefixConfig) -> std::io::Result<Self> {
        let block_tokens = config.block_tokens.max(1);
        let config = TieredPrefixConfig {
            block_tokens,
            ..config
        };
        let mut initial = StoreState {
            clock: 0,
            ram: HashMap::new(),
            ram_bytes: 0,
            pending: HashMap::new(),
            pending_bytes: 0,
            ssd: HashMap::new(),
            ssd_bytes: 0,
            stats: TieredPrefixStats::default(),
        };

        let ssd_enabled = config.cache_dir.is_some() && config.ssd_max_bytes > 0;
        if let Some(dir) = config.cache_dir.as_ref().filter(|_| ssd_enabled) {
            fs::create_dir_all(dir)?;
            scan_existing_ssd_dir(dir, &mut initial);
            let removed = initial.evict_ssd_to_budget(config.ssd_max_bytes);
            for path in removed {
                let _ = fs::remove_file(path);
            }
        }

        let state = Arc::new(Mutex::new(initial));
        let (writer_tx, writer_handle) =
            if let Some(dir) = config.cache_dir.clone().filter(|_| ssd_enabled) {
                let (tx, rx) = mpsc::sync_channel::<WriterMessage>(WRITER_QUEUE_CAPACITY);
                let state_bg = Arc::clone(&state);
                let ssd_limit = config.ssd_max_bytes;
                let handle = std::thread::Builder::new()
                    .name("nxrt-kv-ssd-writer".to_owned())
                    .spawn(move || writer_loop(dir, ssd_limit, state_bg, rx))?;
                (Some(tx), Some(handle))
            } else {
                (None, None)
            };

        Ok(Self {
            config,
            state,
            writer_tx,
            writer_handle,
        })
    }

    pub fn block_tokens(&self) -> usize {
        self.config.block_tokens
    }

    pub fn stats(&self) -> TieredPrefixStats {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        TieredPrefixStats {
            ram_bytes: guard.ram_bytes,
            ssd_bytes: guard.ssd_bytes,
            ram_blocks: guard.ram.len(),
            ssd_blocks: guard.ssd.len(),
            ..guard.stats
        }
    }

    /// Record restored prefix tokens in telemetry after the caller installs a
    /// hit into live decoder state.
    pub fn record_restored_tokens(&self, tokens: usize) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.stats.restored_tokens = guard.stats.restored_tokens.saturating_add(tokens as u64);
    }

    /// Insert a prefix block into the RAM hot tier immediately and enqueue an
    /// asynchronous atomic flush to the SSD cold tier when configured.
    pub fn put(&self, hash: PrefixBlockHash, block: TieredPrefixBlock) {
        let block = Arc::new(block);
        let bytes = block.total_bytes();
        let should_enqueue = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.stats.puts += 1;
            guard.insert_ram(hash, Arc::clone(&block), self.config.ram_max_bytes);
            if self.writer_tx.is_some()
                && bytes <= self.config.ssd_max_bytes
                && !guard.ssd.contains_key(&hash)
                && !guard.pending.contains_key(&hash)
            {
                if guard.pending_bytes.saturating_add(bytes) <= self.config.max_pending_write_bytes
                {
                    guard.pending.insert(hash, Arc::clone(&block));
                    guard.pending_bytes = guard.pending_bytes.saturating_add(bytes);
                    true
                } else {
                    guard.stats.ssd_writes_dropped += 1;
                    false
                }
            } else {
                false
            }
        };

        if should_enqueue && let Some(tx) = &self.writer_tx {
            match tx.try_send(WriterMessage::Write { hash, block }) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(removed) = guard.pending.remove(&hash) {
                        guard.pending_bytes =
                            guard.pending_bytes.saturating_sub(removed.total_bytes());
                    }
                    guard.stats.ssd_writes_dropped += 1;
                }
            }
        }
    }

    /// Look up `hash` across `RAM -> pending writes -> SSD`.
    ///
    /// When `require_sidecar_sig` is `Some(sig)`, an SSD hit is accepted only
    /// if its paired recurrent sidecar under `_recurrent_sidecars/<sig>/` also
    /// exists and passes SHA-256 verification.
    pub fn get(
        &self,
        hash: PrefixBlockHash,
        require_sidecar_sig: Option<&str>,
    ) -> Option<(Arc<TieredPrefixBlock>, TieredPrefixHitTier)> {
        let ssd_candidate = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.stats.lookups += 1;
            if let Some(entry) = guard.ram.get(&hash) {
                let sig_ok = require_sidecar_sig.is_none_or(|sig| {
                    entry.block.recurrent_sidecar.is_some() && entry.block.sidecar_sig == sig
                });
                if sig_ok {
                    let block = Arc::clone(&entry.block);
                    let stamp = guard.tick();
                    if let Some(e) = guard.ram.get_mut(&hash) {
                        e.last_access = stamp;
                    }
                    guard.stats.ram_hits += 1;
                    return Some((block, TieredPrefixHitTier::Ram));
                }
            }
            if let Some(block) = guard.pending.get(&hash) {
                let sig_ok = require_sidecar_sig.is_none_or(|sig| {
                    block.recurrent_sidecar.is_some() && block.sidecar_sig == sig
                });
                if sig_ok {
                    let block = Arc::clone(block);
                    guard.stats.pending_hits += 1;
                    guard.insert_ram(hash, Arc::clone(&block), self.config.ram_max_bytes);
                    return Some((block, TieredPrefixHitTier::PendingWrite));
                }
            }
            let stamp = guard.tick();
            if let Some(entry) = guard.ssd.get_mut(&hash) {
                entry.last_access = stamp;
                Some(entry.clone())
            } else {
                guard.stats.misses += 1;
                None
            }
        };

        let entry = ssd_candidate?;
        let sidecar_path = match require_sidecar_sig {
            Some(sig) => {
                let expected = self
                    .config
                    .cache_dir
                    .as_ref()
                    .map(|dir| sidecar_file_path(dir, sig, hash));
                match expected {
                    Some(p) if p.is_file() => Some(p),
                    _ => {
                        // Evict the SSD index entry only when its own paired
                        // sidecar is gone (incomplete/corrupt entry), NOT when
                        // a caller queries with a different sidecar signature.
                        let own_sidecar_missing =
                            entry.sidecar_path.as_ref().is_some_and(|p| !p.is_file());
                        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        guard.stats.misses += 1;
                        if own_sidecar_missing && let Some(removed) = guard.ssd.remove(&hash) {
                            guard.ssd_bytes = guard.ssd_bytes.saturating_sub(removed.bytes);
                            let _ = fs::remove_file(&removed.kv_path);
                        }
                        return None;
                    }
                }
            }
            None => entry.sidecar_path.clone(),
        };

        let max_read = self.config.ssd_max_bytes.min(MAX_SINGLE_FRAME_BYTES);
        match read_ssd_block(
            &entry.kv_path,
            sidecar_path.as_deref(),
            require_sidecar_sig,
            max_read,
        ) {
            Ok(block) => {
                let block = Arc::new(block);
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.stats.ssd_hits += 1;
                guard.insert_ram(hash, Arc::clone(&block), self.config.ram_max_bytes);
                Some((block, TieredPrefixHitTier::Ssd))
            }
            Err(err) => {
                tracing::warn!(
                    hash = %hash.to_hex(),
                    error = %err,
                    "rejecting corrupt or incomplete SSD prefix block"
                );
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.stats.corrupt_rejections += 1;
                guard.stats.misses += 1;
                if let Some(removed) = guard.ssd.remove(&hash) {
                    guard.ssd_bytes = guard.ssd_bytes.saturating_sub(removed.bytes);
                    let _ = fs::remove_file(&removed.kv_path);
                    if let Some(sc) = removed.sidecar_path {
                        let _ = fs::remove_file(sc);
                    }
                }
                None
            }
        }
    }

    /// Find the deepest cached prefix block in `chain` (ordered shallow → deep)
    /// that exists in RAM, pending writes, or SSD.
    pub fn find_longest_prefix(
        &self,
        chain: &[(usize, PrefixBlockHash)],
        min_tokens: usize,
        require_sidecar_sig: Option<&str>,
    ) -> Option<(usize, Arc<TieredPrefixBlock>, TieredPrefixHitTier)> {
        for &(token_len, hash) in chain.iter().rev() {
            if token_len <= min_tokens {
                break;
            }
            if let Some((block, tier)) = self.get(hash, require_sidecar_sig)
                && block.token_len == token_len
            {
                return Some((token_len, block, tier));
            }
        }
        None
    }

    /// Asynchronously warm the OS page cache for a cold SSD block without
    /// blocking the caller.
    pub fn prefetch(&self, hash: PrefixBlockHash) {
        let Some(tx) = &self.writer_tx else {
            return;
        };
        let candidate = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.ram.contains_key(&hash) || guard.pending.contains_key(&hash) {
                return;
            }
            guard
                .ssd
                .get(&hash)
                .map(|e| (e.kv_path.clone(), e.sidecar_path.clone()))
        };
        if let Some((kv_path, sidecar_path)) = candidate {
            let _ = tx.try_send(WriterMessage::Prefetch {
                kv_path,
                sidecar_path,
            });
        }
    }

    /// Block until all previously enqueued background SSD writes have finished.
    pub fn flush(&self) {
        let Some(tx) = &self.writer_tx else {
            return;
        };
        let (ack_tx, ack_rx) = mpsc::channel();
        if tx.send(WriterMessage::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

impl Drop for TieredPrefixStore {
    fn drop(&mut self) {
        drop(self.writer_tx.take());
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }
    }
}

fn kv_file_path(dir: &Path, hash: PrefixBlockHash) -> PathBuf {
    dir.join(hash.shard_prefix())
        .join(format!("{}.nxkv", hash.to_hex()))
}

fn sanitize_sig(sig: &str) -> String {
    let cleaned: String = sig
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "default".to_owned()
    } else {
        cleaned
    }
}

fn sidecar_file_path(dir: &Path, sig: &str, hash: PrefixBlockHash) -> PathBuf {
    dir.join("_recurrent_sidecars")
        .join(sanitize_sig(sig))
        .join(format!("{}.nxrec", hash.to_hex()))
}

fn write_framed_atomic(
    path: &Path,
    magic: &[u8; 8],
    token_len: usize,
    payload: &[u8],
    paired_sidecar_digest: Option<&[u8; 32]>,
) -> std::io::Result<(u64, [u8; 32])> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.tmp.{}.{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("block"),
        std::process::id(),
        seq
    );
    let tmp_path = path.with_file_name(tmp_name);
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let header_len = if paired_sidecar_digest.is_some() {
        KV_HEADER_LEN
    } else {
        SIDECAR_HEADER_LEN
    };
    let result = (|| -> std::io::Result<(u64, [u8; 32])> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(magic)?;
        file.write_all(&(token_len as u64).to_le_bytes())?;
        file.write_all(&(payload.len() as u64).to_le_bytes())?;
        file.write_all(&digest)?;
        if let Some(sc_digest) = paired_sidecar_digest {
            file.write_all(sc_digest)?;
        }
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(((header_len + payload.len()) as u64, digest))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

struct DecodedFrame {
    token_len: usize,
    payload: Vec<u8>,
    digest: [u8; 32],
    paired_digest: Option<[u8; 32]>,
}

fn read_framed_bounded(
    path: &Path,
    expected_magic: &[u8; 8],
    has_paired_digest: bool,
    max_payload_bytes: u64,
) -> std::io::Result<DecodedFrame> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let header_len = if has_paired_digest {
        KV_HEADER_LEN
    } else {
        SIDECAR_HEADER_LEN
    };
    if file_len < header_len as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "prefix block file shorter than frame header",
        ));
    }
    let mut header = [0u8; KV_HEADER_LEN];
    file.read_exact(&mut header[..header_len])?;
    if &header[0..8] != expected_magic {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid prefix block magic header",
        ));
    }
    let token_len = usize::try_from(u64::from_le_bytes(header[8..16].try_into().unwrap()))
        .map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "token_len overflows usize")
        })?;
    let payload_len_u64 = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let expected_file_len = (header_len as u64)
        .checked_add(payload_len_u64)
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "frame length overflow")
        })?;
    if payload_len_u64 > max_payload_bytes || expected_file_len != file_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "corrupt prefix block length: header claims {payload_len_u64} bytes (file has {file_len}, limit {max_payload_bytes})"
            ),
        ));
    }
    let payload_len = usize::try_from(payload_len_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "payload_len overflows usize",
        )
    })?;
    let expected_digest: [u8; 32] = header[24..56].try_into().unwrap();
    let paired_digest = has_paired_digest.then(|| header[56..88].try_into().unwrap());
    let mut payload = Vec::new();
    payload.try_reserve_exact(payload_len).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            format!("prefix block reserve failed: {e}"),
        )
    })?;
    payload.resize(payload_len, 0u8);
    file.read_exact(&mut payload)?;
    let actual_digest: [u8; 32] = Sha256::digest(&payload).into();
    if actual_digest != expected_digest {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "prefix block SHA-256 checksum mismatch",
        ));
    }
    Ok(DecodedFrame {
        token_len,
        payload,
        digest: actual_digest,
        paired_digest,
    })
}

fn read_ssd_block(
    kv_path: &Path,
    sidecar_path: Option<&Path>,
    sidecar_sig: Option<&str>,
    max_payload_bytes: u64,
) -> std::io::Result<TieredPrefixBlock> {
    let kv_frame = read_framed_bounded(kv_path, BLOCK_MAGIC, true, max_payload_bytes)?;
    let token_len = kv_frame.token_len;
    let kv_bytes = kv_frame.payload;
    let expected_sc_digest = kv_frame.paired_digest.unwrap_or([0u8; 32]);
    let has_expected_sc = expected_sc_digest != [0u8; 32];
    let recurrent_sidecar = match (sidecar_path, has_expected_sc) {
        (Some(sc_path), true) => {
            let sc_frame = read_framed_bounded(sc_path, SIDECAR_MAGIC, false, max_payload_bytes)?;
            if sc_frame.token_len != token_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "recurrent sidecar token_len {} != KV token_len {token_len}",
                        sc_frame.token_len
                    ),
                ));
            }
            if sc_frame.digest != expected_sc_digest {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "recurrent sidecar digest does not match primary KV generation commitment",
                ));
            }
            Some(sc_frame.payload)
        }
        (None, false) => None,
        (Some(_), false) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unexpected recurrent sidecar for KV-only block",
            ));
        }
        (None, true) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "primary KV block commits to a recurrent sidecar that is missing",
            ));
        }
    };
    Ok(TieredPrefixBlock {
        token_len,
        kv_bytes,
        recurrent_sidecar,
        sidecar_sig: sidecar_sig.unwrap_or_default().to_owned(),
    })
}

fn writer_loop(
    dir: PathBuf,
    ssd_limit: u64,
    state: Arc<Mutex<StoreState>>,
    rx: mpsc::Receiver<WriterMessage>,
) {
    while let Ok(msg) = rx.recv() {
        match msg {
            WriterMessage::Write { hash, block } => {
                let kv_path = kv_file_path(&dir, hash);
                let sidecar_res = if let Some(sc) = &block.recurrent_sidecar {
                    let sc_path = sidecar_file_path(&dir, &block.sidecar_sig, hash);
                    write_framed_atomic(&sc_path, SIDECAR_MAGIC, block.token_len, sc, None)
                        .map(|(n, digest)| (Some(sc_path), n, digest))
                } else {
                    Ok((None, 0u64, [0u8; 32]))
                };
                // Publish sidecar first, then commit its exact SHA-256 inside
                // the primary `.nxkv` header so both halves belong to one
                // cryptographically verified generation.
                let write_res = sidecar_res.and_then(|(sc_path, sc_bytes, sc_digest)| {
                    write_framed_atomic(
                        &kv_path,
                        BLOCK_MAGIC,
                        block.token_len,
                        &block.kv_bytes,
                        Some(&sc_digest),
                    )
                    .map(|(kv_bytes, _)| (sc_path, kv_bytes.saturating_add(sc_bytes)))
                });
                let evicted_paths = {
                    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(pending) = guard.pending.remove(&hash) {
                        guard.pending_bytes =
                            guard.pending_bytes.saturating_sub(pending.total_bytes());
                    }
                    match write_res {
                        Ok((sidecar_path, disk_bytes)) => {
                            if let Some(prev) = guard.ssd.remove(&hash) {
                                guard.ssd_bytes = guard.ssd_bytes.saturating_sub(prev.bytes);
                            }
                            let stamp = guard.tick();
                            guard.ssd.insert(
                                hash,
                                SsdEntry {
                                    kv_path,
                                    sidecar_path,
                                    bytes: disk_bytes,
                                    last_access: stamp,
                                },
                            );
                            guard.ssd_bytes = guard.ssd_bytes.saturating_add(disk_bytes);
                            guard.stats.ssd_writes_completed += 1;
                            guard.evict_ssd_to_budget(ssd_limit)
                        }
                        Err(err) => {
                            tracing::warn!(
                                hash = %hash.to_hex(),
                                error = %err,
                                "background SSD prefix block write failed"
                            );
                            guard.stats.ssd_writes_dropped += 1;
                            Vec::new()
                        }
                    }
                };
                for path in evicted_paths {
                    let _ = fs::remove_file(path);
                }
            }
            WriterMessage::Prefetch {
                kv_path,
                sidecar_path,
            } => {
                // Sequential read into a small scratch buffer warms OS page cache.
                let mut buf = [0u8; 64 * 1024];
                for path in std::iter::once(kv_path).chain(sidecar_path) {
                    if let Ok(mut file) = File::open(&path) {
                        while let Ok(n) = file.read(&mut buf) {
                            if n == 0 {
                                break;
                            }
                        }
                    }
                }
            }
            WriterMessage::Flush(ack) => {
                let _ = ack.send(());
            }
        }
    }
}

fn mtime_epoch_ms(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as u64)
}

fn scan_existing_ssd_dir(dir: &Path, state: &mut StoreState) {
    let now_ms = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let grace_ms = ORPHAN_SIDECAR_GRACE_SECS * 1000;

    // 1. Index sidecars first so primary KV files attach their paired sidecars.
    // Never unlink `.tmp.*` files here because another concurrent process may
    // actively be staging a write in the same cache directory.
    let mut sidecars: HashMap<PrefixBlockHash, (PathBuf, u64, u64)> = HashMap::new();
    let sc_root = dir.join("_recurrent_sidecars");
    if let Ok(sig_dirs) = fs::read_dir(&sc_root) {
        for sig_entry in sig_dirs.flatten() {
            let sig_path = sig_entry.path();
            if !sig_path.is_dir() {
                continue;
            }
            if let Ok(files) = fs::read_dir(&sig_path) {
                for file_entry in files.flatten() {
                    let path = file_entry.path();
                    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if name.contains(".tmp.") {
                        continue;
                    }
                    if let Some(stem) = name.strip_suffix(".nxrec")
                        && let Some(hash) = PrefixBlockHash::from_hex(stem)
                        && let Ok(meta) = file_entry.metadata()
                    {
                        sidecars.insert(hash, (path, meta.len(), mtime_epoch_ms(&meta)));
                    }
                }
            }
        }
    }

    // 2. Index two-level sharded `.nxkv` files.
    let mut discovered: Vec<(u64, PrefixBlockHash, SsdEntry)> = Vec::new();
    if let Ok(shards) = fs::read_dir(dir) {
        for shard_entry in shards.flatten() {
            let shard_path = shard_entry.path();
            if !shard_path.is_dir()
                || shard_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_none_or(|n| n.len() != 2 || !n.chars().all(|c| c.is_ascii_hexdigit()))
            {
                continue;
            }
            if let Ok(files) = fs::read_dir(&shard_path) {
                for file_entry in files.flatten() {
                    let path = file_entry.path();
                    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if name.contains(".tmp.") {
                        continue;
                    }
                    if let Some(stem) = name.strip_suffix(".nxkv")
                        && let Some(hash) = PrefixBlockHash::from_hex(stem)
                        && let Ok(meta) = file_entry.metadata()
                    {
                        let (sc_path, sc_bytes) = sidecars
                            .remove(&hash)
                            .map_or((None, 0), |(p, b, _)| (Some(p), b));
                        let total = meta.len().saturating_add(sc_bytes);
                        discovered.push((
                            mtime_epoch_ms(&meta),
                            hash,
                            SsdEntry {
                                kv_path: path,
                                sidecar_path: sc_path,
                                bytes: total,
                                last_access: 0,
                            },
                        ));
                    }
                }
            }
        }
    }

    // Order oldest-first so monotonic `clock` reflects mtime LRU order.
    discovered.sort_by_key(|(mtime, _, _)| *mtime);
    for (_, hash, mut entry) in discovered {
        entry.last_access = state.tick();
        state.ssd_bytes = state.ssd_bytes.saturating_add(entry.bytes);
        state.ssd.insert(hash, entry);
    }

    // Reclaim only stale orphan sidecars older than the grace window so a
    // concurrent writer publishing sidecar-before-KV is never disturbed.
    for (_, (orphan, _, mtime)) in sidecars {
        if now_ms.saturating_sub(mtime) > grace_ms {
            let _ = fs::remove_file(orphan);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "onnx-genai-tiered-prefix-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn block_chain_hashes_depend_on_namespace_parent_and_tokens() {
        let tokens_a: Vec<u32> = (0..600).collect();
        let mut tokens_b = tokens_a.clone();
        tokens_b[10] = 9999;

        let chain_a = compute_prefix_block_chain(b"model-a", &tokens_a, 256);
        let chain_b = compute_prefix_block_chain(b"model-a", &tokens_b, 256);
        let chain_ns = compute_prefix_block_chain(b"model-b", &tokens_a, 256);

        assert_eq!(chain_a.len(), 2);
        assert_eq!(chain_a[0].0, 256);
        assert_eq!(chain_a[1].0, 512);
        // Diverging in block 0 changes both block 0 and chained block 1.
        assert_ne!(chain_a[0].1, chain_b[0].1);
        assert_ne!(chain_a[1].1, chain_b[1].1);
        // Namespace isolation prevents cross-model collision.
        assert_ne!(chain_a[0].1, chain_ns[0].1);
    }

    #[test]
    fn ram_eviction_falls_back_to_ssd_and_survives_restart_with_sidecar() {
        let dir = temp_dir("restart");
        let tokens: Vec<u32> = (0..520).collect();
        let chain = compute_prefix_block_chain(b"qwen4-f16", &tokens, 256);
        let (tok0, h0) = chain[0];
        let (tok1, h1) = chain[1];

        {
            // Tiny RAM limit so block 1 evicts block 0 from RAM while SSD keeps both.
            let store = TieredPrefixStore::open(TieredPrefixConfig {
                cache_dir: Some(dir.clone()),
                ram_max_bytes: 64,
                ssd_max_bytes: 1024 * 1024,
                block_tokens: 256,
                max_pending_write_bytes: 1024 * 1024,
            })
            .unwrap();

            store.put(
                h0,
                TieredPrefixBlock {
                    token_len: tok0,
                    kv_bytes: vec![1u8; 40],
                    recurrent_sidecar: Some(vec![7u8; 16]),
                    sidecar_sig: "gdn_v1".to_owned(),
                },
            );
            store.put(
                h1,
                TieredPrefixBlock {
                    token_len: tok1,
                    kv_bytes: vec![2u8; 40],
                    recurrent_sidecar: Some(vec![9u8; 16]),
                    sidecar_sig: "gdn_v1".to_owned(),
                },
            );
            store.flush();

            let (got1, tier1) = store.get(h1, Some("gdn_v1")).unwrap();
            assert_eq!(tier1, TieredPrefixHitTier::Ram);
            assert_eq!(got1.kv_bytes, vec![2u8; 40]);

            // Block 0 was evicted from RAM and must come back from SSD with its sidecar.
            let (got0, tier0) = store.get(h0, Some("gdn_v1")).unwrap();
            assert_eq!(tier0, TieredPrefixHitTier::Ssd);
            assert_eq!(got0.kv_bytes, vec![1u8; 40]);
            assert_eq!(got0.recurrent_sidecar.as_deref(), Some(&[7u8; 16][..]));
            // Mismatched sidecar signature must miss.
            assert!(store.get(h0, Some("other_sig")).is_none());
        }

        // Reopen on the same directory (simulating server restart): cold index
        // recovers both blocks and `find_longest_prefix` returns the deepest (512).
        {
            let reopened = TieredPrefixStore::open(TieredPrefixConfig {
                cache_dir: Some(dir.clone()),
                ram_max_bytes: 1024 * 1024,
                ssd_max_bytes: 1024 * 1024,
                block_tokens: 256,
                max_pending_write_bytes: 1024 * 1024,
            })
            .unwrap();
            assert_eq!(reopened.stats().ssd_blocks, 2);
            let (matched, block, tier) = reopened
                .find_longest_prefix(&chain, 0, Some("gdn_v1"))
                .unwrap();
            assert_eq!(matched, 512);
            assert_eq!(tier, TieredPrefixHitTier::Ssd);
            assert_eq!(block.recurrent_sidecar.as_deref(), Some(&[9u8; 16][..]));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_ssd_block_is_rejected_and_evicted() {
        let dir = temp_dir("corrupt");
        let chain = compute_prefix_block_chain(b"ns", &(0..300).collect::<Vec<_>>(), 256);
        let (tok0, h0) = chain[0];
        let store = TieredPrefixStore::open(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0, // force SSD reads
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        store.put(
            h0,
            TieredPrefixBlock {
                token_len: tok0,
                kv_bytes: vec![42u8; 64],
                recurrent_sidecar: None,
                sidecar_sig: String::new(),
            },
        );
        store.flush();
        // Flip one byte in the on-disk payload to trigger SHA-256 rejection.
        let path = kv_file_path(&dir, h0);
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&path, &bytes).unwrap();

        assert!(store.get(h0, None).is_none());
        let stats = store.stats();
        assert_eq!(stats.corrupt_rejections, 1);
        assert!(!path.exists());
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssd_budget_evicts_lru_block_and_paired_sidecar() {
        let dir = temp_dir("evict");
        let chain = compute_prefix_block_chain(b"ns", &(0..600).collect::<Vec<_>>(), 256);
        let (_, h0) = chain[0];
        let (_, h1) = chain[1];
        // Each block on disk is (88 + 100) + (56 + 40) = 284 bytes; cap at 350 so only 1 fits.
        let store = TieredPrefixStore::open(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 350,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        store.put(
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![1u8; 100],
                recurrent_sidecar: Some(vec![3u8; 40]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();
        store.put(
            h1,
            TieredPrefixBlock {
                token_len: 512,
                kv_bytes: vec![2u8; 100],
                recurrent_sidecar: Some(vec![4u8; 40]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();

        let stats = store.stats();
        assert_eq!(stats.ssd_evictions, 1);
        assert_eq!(stats.ssd_blocks, 1);
        assert!(store.get(h0, Some("s1")).is_none());
        assert!(store.get(h1, Some("s1")).is_some());
        assert!(!sidecar_file_path(&dir, "s1", h0).exists());
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_header_length_and_mismatched_sidecar_generation_are_rejected() {
        let dir = temp_dir("gen_and_len");
        let chain = compute_prefix_block_chain(b"ns", &(0..300).collect::<Vec<_>>(), 256);
        let (_, h0) = chain[0];
        let store = TieredPrefixStore::open(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        store.put(
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![1u8; 32],
                recurrent_sidecar: Some(vec![2u8; 32]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();

        // Replace sidecar with a valid-checksummed file from a DIFFERENT generation.
        let sc_path = sidecar_file_path(&dir, "s1", h0);
        write_framed_atomic(&sc_path, SIDECAR_MAGIC, 256, &[99u8; 32], None).unwrap();
        assert!(store.get(h0, Some("s1")).is_none());
        assert_eq!(store.stats().corrupt_rejections, 1);

        // Now write a valid block, then forge a 10 TiB payload_len in its header:
        // must fail cleanly before allocation instead of OOMing.
        store.put(
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![3u8; 32],
                recurrent_sidecar: None,
                sidecar_sig: String::new(),
            },
        );
        store.flush();
        let kv_path = kv_file_path(&dir, h0);
        let mut raw = fs::read(&kv_path).unwrap();
        raw[16..24].copy_from_slice(&(10u64 << 40).to_le_bytes());
        fs::write(&kv_path, &raw).unwrap();
        assert!(store.get(h0, None).is_none());
        assert_eq!(store.stats().corrupt_rejections, 2);

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }
}
