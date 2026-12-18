//! General cross-session weight sharing and multi-graph EP context sharing.
//!
//! Any set of [`InferenceSession`]s — prefill + decode (`AR-N` + `AR-1`),
//! multi-context-length buckets (`AR-32` / `AR-64` / `AR-128`), speculative
//! draft + verify pairs, LoRA/overlay siblings sharing a frozen base model, or
//! concurrent serving sessions — can join the same [`SharedWeightGroup`].
//!
//! Weights are addressed by content ([`WeightId`]: SHA-256 of canonical dtype,
//! shape, and raw bytes), never by graph-local `ValueId` or model-specific
//! names. Execution providers (CPU, CUDA, Metal, QNN, OpenVINO, etc.) attach
//! per-EP compiled weight artifacts or multi-graph shared binary contexts
//! (`QnnContext`-style) scoped by [`EpArtifactNamespace`].
//!
//! Every session joining a group holds a RAII [`SharedWeightSessionGuard`].
//! Dropping a session detaches it cleanly and automatically releases any
//! compiled artifacts or shared contexts whose last referencing session has
//! ended, with zero duplicate copies and zero process-global leaks.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ir::{DataType, DeviceId};
use sha2::{Digest, Sha256};

use crate::error::{EpError, Result};

const WEIGHT_DIGEST_TAG: &[u8] = b"nxrt-weight-v1";

static NEXT_GROUP_SERIAL: AtomicU64 = AtomicU64::new(1);
static NEXT_SESSION_SERIAL: AtomicU64 = AtomicU64::new(1);

/// Content-addressed 256-bit identity of an immutable model weight tensor.
///
/// Computed as `SHA-256("nxrt-weight-v1" || dtype_onnx || rank || dims || len || bytes)`
/// so two weights with identical dtype, shape, and payload always produce the
/// exact same `WeightId` across sessions, files, and processes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WeightId([u8; 32]);

impl WeightId {
    /// Wrap a precomputed canonical SHA-256 digest (e.g., from
    /// `WeightStore::content_digest`).
    pub const fn from_digest(digest: [u8; 32]) -> Self {
        Self(digest)
    }

    /// Compute the canonical content-addressed [`WeightId`] from a tensor's
    /// metadata and raw payload bytes.
    pub fn from_bytes(dtype: DataType, dims: &[usize], bytes: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(WEIGHT_DIGEST_TAG);
        h.update((dtype.to_onnx() as u32).to_le_bytes());
        h.update((dims.len() as u64).to_le_bytes());
        for &d in dims {
            h.update((d as u64).to_le_bytes());
        }
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
        Self(h.finalize().into())
    }

    /// Raw 32-byte SHA-256 digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase 64-character hexadecimal encoding.
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Parse a 64-character hexadecimal [`WeightId`].
    pub fn from_hex(hex: &str) -> Result<Self> {
        if hex.len() != 64 {
            return Err(EpError::KernelFailed(format!(
                "invalid WeightId hex length {}: expected 64 hex characters; supply a canonical SHA-256 WeightId",
                hex.len()
            )));
        }
        let mut bytes = [0u8; 32];
        for (idx, chunk) in hex.as_bytes().chunks_exact(2).enumerate() {
            let pair = std::str::from_utf8(chunk).map_err(|_| {
                EpError::KernelFailed(
                    "invalid WeightId hex string: non-UTF8 byte encountered".into(),
                )
            })?;
            bytes[idx] = u8::from_str_radix(pair, 16).map_err(|_| {
                EpError::KernelFailed(format!(
                    "invalid WeightId hex byte {pair:?} at offset {idx}; expected hexadecimal digits"
                ))
            })?;
        }
        Ok(Self(bytes))
    }
}

impl fmt::Display for WeightId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for WeightId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hex = self.to_hex();
        write!(f, "WeightId({}..)", &hex[..12])
    }
}

/// Isolation key scoping EP-owned compiled weight artifacts and shared binary
/// contexts inside a [`SharedWeightGroup`].
///
/// Including provider name, physical [`DeviceId`], and effective compile/option
/// fingerprint prevents artifacts compiled for one device, precision, or EP
/// configuration from ever aliasing another.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EpArtifactNamespace {
    pub provider_name: String,
    pub device_id: DeviceId,
    pub options_fingerprint: String,
}

impl EpArtifactNamespace {
    pub fn new(
        provider_name: impl Into<String>,
        device_id: DeviceId,
        options_fingerprint: impl Into<String>,
    ) -> Self {
        Self {
            provider_name: provider_name.into(),
            device_id,
            options_fingerprint: options_fingerprint.into(),
        }
    }
}

impl fmt::Display for EpArtifactNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.options_fingerprint.is_empty() {
            write!(
                f,
                "{}@{}:{}",
                self.provider_name,
                self.device_id.device_type.trace_name(),
                self.device_id.index
            )
        } else {
            write!(
                f,
                "{}@{}:{}[{}]",
                self.provider_name,
                self.device_id.device_type.trace_name(),
                self.device_id.index,
                self.options_fingerprint
            )
        }
    }
}

/// EP-owned compiled/packed/uploaded representation of one immutable weight
/// shared across all sessions in a [`SharedWeightGroup`].
///
/// Examples: repacked CPU quantized weight tiles, sealed CUDA device buffers,
/// Metal shared buffers, or NPU context-resident weight handles.
pub trait SharedEpWeightArtifact: Send + Sync + Any {
    /// Device or host memory footprint in bytes owned by this compiled artifact.
    fn byte_size(&self) -> usize;

    /// Downcast hook so the owning EP recovers its concrete artifact type.
    fn as_any(&self) -> &dyn Any;
}

/// EP-owned multi-graph shared compiled binary context (e.g., a `QnnContext`
/// hosting multiple static-shape graphs sharing one set of device weights).
pub trait SharedEpContextArtifact: Send + Sync + Any {
    /// Stable identifier of this compiled context within its namespace.
    fn context_id(&self) -> &str;

    /// Total memory footprint in bytes retained by this shared context.
    fn byte_size(&self) -> usize;

    /// Number of graph profiles currently attached to this shared context.
    fn profile_count(&self) -> usize;

    /// Downcast hook so the owning EP recovers its concrete context type.
    fn as_any(&self) -> &dyn Any;
}

/// Inspectable metadata snapshot for one content-addressed weight in a group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedWeightRecord {
    pub weight_id: WeightId,
    pub dtype: DataType,
    pub dims: Vec<usize>,
    pub byte_len: usize,
    pub ref_count: usize,
    pub active_sessions: Vec<String>,
}

/// Outcome of registering a weight with [`SharedWeightGroup::register_weight`].
#[derive(Clone)]
pub struct SharedWeightRegistration {
    pub weight_id: WeightId,
    /// `true` when an identical weight was already registered in the group and
    /// reused without creating a duplicate copy.
    pub was_deduplicated: bool,
    /// Number of active sessions currently referencing this weight.
    pub ref_count: usize,
    /// Canonical host backing retained by the group, if supplied by the first
    /// registrant.
    pub canonical_backing: Option<Arc<dyn Any + Send + Sync>>,
}

/// Telemetry snapshot for a [`SharedWeightGroup`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedWeightGroupStats {
    /// Distinct content-addressed weights currently held by active sessions.
    pub unique_weights: usize,
    /// Cumulative weight registrations across all sessions.
    pub total_registrations: u64,
    /// Cumulative registrations satisfied by deduplicating against an existing
    /// weight entry.
    pub deduplicated_hits: u64,
    /// Cumulative payload bytes avoided by deduplication.
    pub deduplicated_bytes_saved: u64,
    /// Currently attached active sessions.
    pub active_sessions: usize,
    /// Live EP-compiled weight artifacts currently shared in this group.
    pub ep_weight_artifacts: usize,
    /// Live multi-graph shared EP binary contexts in this group.
    pub ep_shared_contexts: usize,
}

struct WeightEntry {
    dtype: DataType,
    dims: Vec<usize>,
    byte_len: usize,
    host_backing: Option<Arc<dyn Any + Send + Sync>>,
    sessions: BTreeSet<u64>,
}

struct EpWeightArtifactEntry {
    artifact: Arc<dyn SharedEpWeightArtifact>,
    sessions: BTreeSet<u64>,
}

type EpContextKey = (EpArtifactNamespace, String);

#[derive(Default)]
struct EpContextArtifactEntry {
    creation: Arc<Mutex<()>>,
    pending: usize,
    artifact: Option<Arc<dyn SharedEpContextArtifact>>,
    sessions: BTreeMap<u64, BTreeSet<String>>,
    owned_weights: BTreeSet<WeightId>,
}

impl EpContextArtifactEntry {
    fn is_referenced(&self) -> bool {
        self.pending != 0 || !self.sessions.is_empty()
    }
}

type MappingDigestKey = (usize, usize, usize, i32, Vec<usize>);

#[derive(Default)]
struct SharedWeightGroupState {
    sessions: BTreeMap<u64, String>,
    weights: HashMap<WeightId, WeightEntry>,
    ep_weights: HashMap<(EpArtifactNamespace, WeightId), EpWeightArtifactEntry>,
    ep_contexts: HashMap<EpContextKey, EpContextArtifactEntry>,
    /// Verified content digests cached per immutable process-unique
    /// `(mapping_id, offset, length, dtype_onnx, dims)` so sibling sessions
    /// sharing an admitted mmap never re-hash multi-GB weights.
    mapping_digests: HashMap<MappingDigestKey, WeightId>,
    total_registrations: u64,
    deduplicated_hits: u64,
    deduplicated_bytes_saved: u64,
}

struct SharedWeightGroupInner {
    group_id: String,
    state: Mutex<SharedWeightGroupState>,
}

// Pending callers pin the slot before waiting so the creator can leave without
// retiring the context before they can attach. Release the pin on error and unwind too.
struct PendingEpContext<'a> {
    group: &'a SharedWeightGroupInner,
    key: &'a EpContextKey,
    creation: Arc<Mutex<()>>,
}

impl Drop for PendingEpContext<'_> {
    fn drop(&mut self) {
        let retired = {
            let mut state = self.group.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = state
                .ep_contexts
                .get_mut(self.key)
                .expect("pending EP context must retain its registry entry");
            entry.pending -= 1;
            if entry.is_referenced() {
                return;
            }
            state.ep_contexts.remove(self.key)
        };
        drop(retired);
    }
}

/// RAII session membership handle in a [`SharedWeightGroup`].
///
/// While alive, every weight, EP artifact, and shared EP context registered
/// through this guard stays referenced by this session. Dropping the guard
/// atomically detaches the session and releases any entry whose last session
/// has ended.
pub struct SharedWeightSessionGuard {
    group: SharedWeightGroup,
    session_id: u64,
    label: String,
}

impl SharedWeightSessionGuard {
    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn group(&self) -> &SharedWeightGroup {
        &self.group
    }
}

impl fmt::Debug for SharedWeightSessionGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedWeightSessionGuard")
            .field("group_id", &self.group.group_id())
            .field("session_id", &self.session_id)
            .field("label", &self.label)
            .finish()
    }
}

impl Drop for SharedWeightSessionGuard {
    fn drop(&mut self) {
        self.group.detach_session(self.session_id);
    }
}

/// General cross-session weight-sharing and multi-graph EP-context group.
///
/// Cheaply [`Clone`]able (`Arc`-backed). Share the same `SharedWeightGroup`
/// across any collection of sessions (`SessionBuilder::weight_sharing_group`)
/// to deduplicate immutable weights by content [`WeightId`], share EP-compiled
/// weight artifacts, and share multi-graph binary contexts across profiles.
#[derive(Clone)]
pub struct SharedWeightGroup {
    inner: Arc<SharedWeightGroupInner>,
}

impl fmt::Debug for SharedWeightGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("SharedWeightGroup")
            .field("group_id", &self.inner.group_id)
            .field("stats", &stats)
            .finish()
    }
}

impl SharedWeightGroup {
    /// Create a named weight-sharing group (the `group_id` also keys on-disk
    /// `EpContextDiskCache` group manifests when caching is enabled).
    pub fn new(group_id: impl Into<String>) -> Self {
        Self {
            inner: Arc::new(SharedWeightGroupInner {
                group_id: group_id.into(),
                state: Mutex::new(SharedWeightGroupState::default()),
            }),
        }
    }

    /// Create an anonymous process-unique weight-sharing group.
    pub fn anonymous() -> Self {
        let serial = NEXT_GROUP_SERIAL.fetch_add(1, Ordering::Relaxed);
        Self::new(format!("shared-weight-group-{serial}"))
    }

    /// Stable identifier of this group.
    pub fn group_id(&self) -> &str {
        &self.inner.group_id
    }

    /// Whether two handles point to the exact same underlying sharing group.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Attach a session to this group, returning a RAII guard that keeps its
    /// weight/artifact references alive until dropped.
    pub fn attach_session(&self, label: impl Into<String>) -> SharedWeightSessionGuard {
        let session_id = NEXT_SESSION_SERIAL.fetch_add(1, Ordering::Relaxed);
        let label = label.into();
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sessions.insert(session_id, label.clone());
        drop(state);
        SharedWeightSessionGuard {
            group: self.clone(),
            session_id,
            label,
        }
    }

    fn detach_session(&self, session_id: u64) {
        // Move dropped artifacts out of the mutex before running their Drop
        // impls so teardown never re-enters or stalls the group lock.
        let mut dropped_host: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        let mut dropped_ep_weights: Vec<Arc<dyn SharedEpWeightArtifact>> = Vec::new();
        let mut dropped_ep_contexts: Vec<Arc<dyn SharedEpContextArtifact>> = Vec::new();

        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            state.sessions.remove(&session_id);

            state.weights.retain(|_, entry| {
                entry.sessions.remove(&session_id);
                if entry.sessions.is_empty() {
                    if let Some(backing) = entry.host_backing.take() {
                        dropped_host.push(backing);
                    }
                    false
                } else {
                    true
                }
            });

            state.ep_weights.retain(|_, entry| {
                entry.sessions.remove(&session_id);
                if entry.sessions.is_empty() {
                    dropped_ep_weights.push(Arc::clone(&entry.artifact));
                    false
                } else {
                    true
                }
            });

            state.ep_contexts.retain(|_, entry| {
                entry.sessions.remove(&session_id);
                if entry.is_referenced() {
                    true
                } else {
                    dropped_ep_contexts.extend(entry.artifact.take());
                    false
                }
            });
        }

        drop(dropped_ep_contexts);
        drop(dropped_ep_weights);
        drop(dropped_host);
    }

    /// Register an immutable weight for `session`.
    ///
    /// If another session in this group has already registered the exact same
    /// content [`WeightId`], this attaches `session` to the existing entry and
    /// returns the canonical host backing without duplicating payload storage.
    pub fn register_weight(
        &self,
        session: &SharedWeightSessionGuard,
        weight_id: WeightId,
        dtype: DataType,
        dims: Vec<usize>,
        byte_len: usize,
        host_backing: Option<Arc<dyn Any + Send + Sync>>,
    ) -> SharedWeightRegistration {
        debug_assert!(
            self.ptr_eq(&session.group),
            "SharedWeightSessionGuard must belong to this SharedWeightGroup"
        );
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.total_registrations = state.total_registrations.saturating_add(1);

        if let Some(existing) = state.weights.get_mut(&weight_id) {
            let newly_attached = existing.sessions.insert(session.session_id);
            let was_deduplicated = existing.sessions.len() > 1 || !newly_attached;
            if existing.host_backing.is_none() && host_backing.is_some() {
                existing.host_backing = host_backing;
            }
            let ref_count = existing.sessions.len();
            let canonical_backing = existing.host_backing.clone();
            if was_deduplicated {
                state.deduplicated_hits = state.deduplicated_hits.saturating_add(1);
                state.deduplicated_bytes_saved = state
                    .deduplicated_bytes_saved
                    .saturating_add(byte_len as u64);
            }
            return SharedWeightRegistration {
                weight_id,
                was_deduplicated,
                ref_count,
                canonical_backing,
            };
        }

        let mut sessions = BTreeSet::new();
        sessions.insert(session.session_id);
        let canonical_backing = host_backing.clone();
        state.weights.insert(
            weight_id,
            WeightEntry {
                dtype,
                dims,
                byte_len,
                host_backing,
                sessions,
            },
        );
        SharedWeightRegistration {
            weight_id,
            was_deduplicated: false,
            ref_count: 1,
            canonical_backing,
        }
    }

    /// Retrieve the canonical host backing for `weight_id`, if registered.
    pub fn get_host_backing(&self, weight_id: WeightId) -> Option<Arc<dyn Any + Send + Sync>> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .weights
            .get(&weight_id)
            .and_then(|e| e.host_backing.clone())
    }

    /// Whether `weight_id` is currently referenced by at least one active
    /// session in this group.
    pub fn contains_weight(&self, weight_id: WeightId) -> bool {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.weights.contains_key(&weight_id)
    }

    /// Inspect metadata for one registered weight.
    pub fn weight_record(&self, weight_id: WeightId) -> Option<SharedWeightRecord> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = state.weights.get(&weight_id)?;
        let active_sessions = entry
            .sessions
            .iter()
            .filter_map(|sid| state.sessions.get(sid).cloned())
            .collect();
        Some(SharedWeightRecord {
            weight_id,
            dtype: entry.dtype,
            dims: entry.dims.clone(),
            byte_len: entry.byte_len,
            ref_count: entry.sessions.len(),
            active_sessions,
        })
    }

    /// All distinct content [`WeightId`]s currently active in this group (sorted).
    pub fn shared_weight_ids(&self) -> Vec<WeightId> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids: Vec<WeightId> = state.weights.keys().copied().collect();
        ids.sort();
        ids
    }

    /// Look up or compile an EP-specific compiled weight artifact for
    /// `(namespace, weight_id)` and bind its lifetime to `session`.
    ///
    /// Returns `(artifact, was_cache_hit)`. `compile` runs outside the group
    /// lock so concurrent compilations on distinct weights never serialize on
    /// the mutex; if two threads race on the exact same key, the first winner
    /// is retained and both callers receive the identical canonical `Arc`.
    pub fn get_or_compile_ep_weight<F, E>(
        &self,
        session: &SharedWeightSessionGuard,
        namespace: &EpArtifactNamespace,
        weight_id: WeightId,
        compile: F,
    ) -> std::result::Result<(Arc<dyn SharedEpWeightArtifact>, bool), E>
    where
        F: FnOnce() -> std::result::Result<Arc<dyn SharedEpWeightArtifact>, E>,
    {
        debug_assert!(
            self.ptr_eq(&session.group),
            "SharedWeightSessionGuard must belong to this SharedWeightGroup"
        );
        let key = (namespace.clone(), weight_id);
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = state.ep_weights.get_mut(&key) {
                existing.sessions.insert(session.session_id);
                return Ok((Arc::clone(&existing.artifact), true));
            }
        }

        let built = compile()?;
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = state.ep_weights.get_mut(&key) {
            existing.sessions.insert(session.session_id);
            return Ok((Arc::clone(&existing.artifact), true));
        }
        let mut sessions = BTreeSet::new();
        sessions.insert(session.session_id);
        state.ep_weights.insert(
            key,
            EpWeightArtifactEntry {
                artifact: Arc::clone(&built),
                sessions,
            },
        );
        Ok((built, false))
    }

    /// Look up an existing EP-compiled weight artifact without compiling one.
    pub fn get_ep_weight(
        &self,
        namespace: &EpArtifactNamespace,
        weight_id: WeightId,
    ) -> Option<Arc<dyn SharedEpWeightArtifact>> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .ep_weights
            .get(&(namespace.clone(), weight_id))
            .map(|e| Arc::clone(&e.artifact))
    }

    /// Whether an EP-compiled weight artifact for `(namespace, weight_id)` is
    /// already resident in this group.
    pub fn has_ep_weight(&self, namespace: &EpArtifactNamespace, weight_id: WeightId) -> bool {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .ep_weights
            .contains_key(&(namespace.clone(), weight_id))
    }

    /// Look up a verified content [`WeightId`] previously cached for an
    /// immutable process-unique external mapping span
    /// `(mapping_id, offset, length, dtype_onnx, dims)`.
    pub fn cached_mapping_digest(
        &self,
        mapping_id: usize,
        offset: usize,
        length: usize,
        dtype_onnx: i32,
        dims: &[usize],
    ) -> Option<WeightId> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .mapping_digests
            .get(&(mapping_id, offset, length, dtype_onnx, dims.to_vec()))
            .copied()
    }

    /// Record a verified content [`WeightId`] computed from an admitted
    /// immutable external mapping span so sibling sessions skip re-hashing.
    pub fn record_mapping_digest(
        &self,
        mapping_id: usize,
        offset: usize,
        length: usize,
        dtype_onnx: i32,
        dims: Vec<usize>,
        weight_id: WeightId,
    ) {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .mapping_digests
            .insert((mapping_id, offset, length, dtype_onnx, dims), weight_id);
    }

    /// Total bytes among `candidate_weights` that are *already* resident in
    /// `namespace` — either as an explicit EP-compiled weight artifact for
    /// `(namespace, wid)` or explicitly listed in `owned_weights` of a live
    /// shared EP binary context in `namespace`. Never credits unrelated
    /// host-only weights merely because some other context exists in `namespace`.
    pub fn resident_weight_bytes_for_namespace(
        &self,
        namespace: &EpArtifactNamespace,
        candidate_weights: &[WeightId],
    ) -> u64 {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = BTreeSet::new();
        let mut bytes = 0u64;
        for &wid in candidate_weights {
            if !seen.insert(wid) {
                continue;
            }
            if let Some(ep_entry) = state.ep_weights.get(&(namespace.clone(), wid)) {
                bytes = bytes.saturating_add(ep_entry.artifact.byte_size() as u64);
            } else if let Some(w_entry) = state.weights.get(&wid) {
                let owned_by_ns_context = state
                    .ep_contexts
                    .iter()
                    .any(|((ns, _), ctx)| ns == namespace && ctx.owned_weights.contains(&wid));
                if owned_by_ns_context {
                    bytes = bytes.saturating_add(w_entry.byte_len as u64);
                }
            }
        }
        bytes
    }

    /// Register or attach `session` (with optional `profile_name` and the exact
    /// set of `owned_weights` resident inside that context) to a multi-graph
    /// shared EP binary context (such as a shared `QnnContext` hosting AR-64 +
    /// AR-1 + AR-128 graphs over one weight buffer).
    ///
    /// Returns `(artifact, was_cache_hit)`. Only one `create` runs at a time
    /// per `(namespace, context_key)`, outside the group lock. Other callers
    /// reuse the published artifact or can try their own callback if creation
    /// fails. Callbacks must not recursively depend on their own context key.
    pub fn get_or_create_ep_context<F, E>(
        &self,
        session: &SharedWeightSessionGuard,
        namespace: &EpArtifactNamespace,
        context_key: impl Into<String>,
        profile_name: impl Into<String>,
        owned_weights: impl IntoIterator<Item = WeightId>,
        create: F,
    ) -> std::result::Result<(Arc<dyn SharedEpContextArtifact>, bool), E>
    where
        F: FnOnce() -> std::result::Result<Arc<dyn SharedEpContextArtifact>, E>,
    {
        debug_assert!(
            self.ptr_eq(&session.group),
            "SharedWeightSessionGuard must belong to this SharedWeightGroup"
        );
        let key = (namespace.clone(), context_key.into());
        let profile_name = profile_name.into();
        let owned: BTreeSet<WeightId> = owned_weights.into_iter().collect();
        let pending = {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = state.ep_contexts.entry(key.clone()).or_default();
            entry.pending += 1;
            PendingEpContext {
                group: &self.inner,
                key: &key,
                creation: Arc::clone(&entry.creation),
            }
        };

        let _creation = pending.creation.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let (artifact, was_cache_hit) = match state.ep_contexts[&key].artifact.clone() {
            Some(existing) => (existing, true),
            None => {
                drop(state);
                let built = create()?;
                state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                (built, false)
            }
        };
        let entry = state
            .ep_contexts
            .get_mut(&key)
            .expect("pending EP context must retain its registry entry");
        entry.artifact.get_or_insert_with(|| Arc::clone(&artifact));
        let profiles = entry.sessions.entry(session.session_id).or_default();
        if !profile_name.is_empty() {
            profiles.insert(profile_name);
        }
        entry.owned_weights.extend(owned);
        Ok((artifact, was_cache_hit))
    }

    /// Look up an existing shared EP binary context by `(namespace, context_key)`.
    pub fn get_ep_context(
        &self,
        namespace: &EpArtifactNamespace,
        context_key: &str,
    ) -> Option<Arc<dyn SharedEpContextArtifact>> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .ep_contexts
            .get(&(namespace.clone(), context_key.to_owned()))
            .and_then(|e| e.artifact.clone())
    }

    /// Return the registered profile names currently sharing `(namespace, context_key)`.
    pub fn ep_context_profiles(
        &self,
        namespace: &EpArtifactNamespace,
        context_key: &str,
    ) -> Vec<String> {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .ep_contexts
            .get(&(namespace.clone(), context_key.to_owned()))
            .map(|e| {
                e.sessions
                    .values()
                    .flatten()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Number of currently active sessions attached to this group.
    pub fn active_session_count(&self) -> usize {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sessions.len()
    }

    /// Snapshot of deduplication and live-resource statistics.
    pub fn stats(&self) -> SharedWeightGroupStats {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        SharedWeightGroupStats {
            unique_weights: state.weights.len(),
            total_registrations: state.total_registrations,
            deduplicated_hits: state.deduplicated_hits,
            deduplicated_bytes_saved: state.deduplicated_bytes_saved,
            active_sessions: state.sessions.len(),
            ep_weight_artifacts: state.ep_weights.len(),
            ep_shared_contexts: state
                .ep_contexts
                .values()
                .filter(|entry| entry.artifact.is_some())
                .count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    struct DummyEpWeight {
        bytes: usize,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DummyEpWeight {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl SharedEpWeightArtifact for DummyEpWeight {
        fn byte_size(&self) -> usize {
            self.bytes
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    struct DummyEpContext {
        id: String,
        bytes: usize,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DummyEpContext {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl SharedEpContextArtifact for DummyEpContext {
        fn context_id(&self) -> &str {
            &self.id
        }
        fn byte_size(&self) -> usize {
            self.bytes
        }
        fn profile_count(&self) -> usize {
            2
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn ep_context_creation_is_single_flight_per_key() {
        let group = SharedWeightGroup::new("concurrent");
        let ns = EpArtifactNamespace::new("accel_ep", DeviceId::cuda(0), "fp16");
        let creator = group.attach_session("creator");
        let waiter = group.attach_session("waiter");
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let timeout = Duration::from_secs(10);
        let drops = Arc::new(AtomicUsize::new(0));
        let new_context = |id: &str| -> Result<Arc<dyn SharedEpContextArtifact>> {
            Ok(Arc::new(DummyEpContext {
                id: id.into(),
                bytes: 0,
                drops: Arc::clone(&drops),
            }))
        };

        std::thread::scope(|scope| {
            let (group, ns, creator, waiter) = (&group, &ns, &creator, &waiter);
            let first = scope.spawn(move || {
                group.get_or_create_ep_context(creator, ns, "main", "prefill", [], || {
                    started_tx.send(()).unwrap();
                    release_rx.recv_timeout(timeout).expect("release creator");
                    new_context("main")
                })
            });
            started_rx.recv_timeout(timeout).expect("creator started");
            let second = scope.spawn(move || {
                group.get_or_create_ep_context::<_, EpError>(
                    waiter,
                    ns,
                    "main",
                    "decode",
                    [],
                    || panic!("same-key waiter must not create another context"),
                )
            });

            let key = (ns.clone(), "main".to_owned());
            let deadline = Instant::now() + timeout;
            loop {
                let state = group.inner.state.lock().unwrap();
                if state.ep_contexts[&key].pending == 2 {
                    break;
                }
                drop(state);
                assert!(Instant::now() < deadline, "waiter did not pin the context");
                std::thread::yield_now();
            }
            assert!(group.get_ep_context(ns, "main").is_none());
            assert_eq!(group.stats().ep_shared_contexts, 0);

            let unrelated = group.attach_session("unrelated");
            let other_ns = EpArtifactNamespace::new("accel_ep", DeviceId::cuda(1), "fp16");
            for (namespace, id) in [(ns, "other"), (&other_ns, "main")] {
                let (_, hit) = group
                    .get_or_create_ep_context(&unrelated, namespace, id, "", [], || new_context(id))
                    .unwrap();
                assert!(!hit);
            }
            drop(unrelated);
            release_tx.send(()).unwrap();
            let (first, first_hit) = first.join().unwrap().unwrap();
            let (second, second_hit) = second.join().unwrap().unwrap();
            assert!(!first_hit);
            assert!(second_hit);
            assert!(Arc::ptr_eq(&first, &second));
        });

        assert_eq!(
            group.ep_context_profiles(&ns, "main"),
            ["decode", "prefill"]
        );
        drop(creator);
        assert_eq!(group.ep_context_profiles(&ns, "main"), ["decode"]);
        assert!(group.get_ep_context(&ns, "main").is_some());
        drop(waiter);
        assert!(group.get_ep_context(&ns, "main").is_none());
        assert_eq!(drops.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn ep_context_failed_creation_releases_its_slot_and_can_retry() {
        let group = SharedWeightGroup::new("retry");
        let ns = EpArtifactNamespace::new("accel_ep", DeviceId::cuda(0), "fp16");
        let failed = group.attach_session("first attempt");
        let retry = group.attach_session("retry");

        let result = group.get_or_create_ep_context(&failed, &ns, "main", "failed", [], || {
            Err("context creation failed")
        });
        assert!(matches!(result, Err("context creation failed")));
        assert!(group.inner.state.lock().unwrap().ep_contexts.is_empty());

        let (_, hit) = group
            .get_or_create_ep_context::<_, EpError>(&retry, &ns, "main", "ready", [], || {
                Ok(Arc::new(DummyEpContext {
                    id: "main".into(),
                    bytes: 0,
                    drops: Arc::new(AtomicUsize::new(0)),
                }))
            })
            .unwrap();
        assert!(!hit);
        assert_eq!(group.ep_context_profiles(&ns, "main"), ["ready"]);
        drop(retry);
        assert_eq!(group.stats().ep_shared_contexts, 0);
    }

    #[test]
    fn weight_id_distinguishes_dtype_shape_and_payload_and_roundtrips_hex() {
        let a = WeightId::from_bytes(DataType::Float16, &[4, 4], &[1u8; 32]);
        let b = WeightId::from_bytes(DataType::Float16, &[4, 4], &[1u8; 32]);
        let diff_shape = WeightId::from_bytes(DataType::Float16, &[2, 8], &[1u8; 32]);
        let diff_dtype = WeightId::from_bytes(DataType::BFloat16, &[4, 4], &[1u8; 32]);
        let diff_payload = WeightId::from_bytes(DataType::Float16, &[4, 4], &[2u8; 32]);

        assert_eq!(a, b);
        assert_ne!(a, diff_shape);
        assert_ne!(a, diff_dtype);
        assert_ne!(a, diff_payload);

        let parsed = WeightId::from_hex(&a.to_hex()).unwrap();
        assert_eq!(parsed, a);
        assert!(WeightId::from_hex("short").is_err());
    }

    #[test]
    fn multi_session_deduplicates_weights_and_releases_on_last_drop() {
        let group = SharedWeightGroup::new("decoder-family");
        let wid = WeightId::from_bytes(DataType::Float16, &[1024, 1024], &[7u8; 64]);
        let ns = EpArtifactNamespace::new("accel_ep", DeviceId::cuda(0), "fp16");

        let weight_drops = Arc::new(AtomicUsize::new(0));
        let ctx_drops = Arc::new(AtomicUsize::new(0));
        let compile_calls = Arc::new(AtomicUsize::new(0));

        let s_prefill = group.attach_session("prefill-ar64");
        let s_decode = group.attach_session("decode-ar1");
        let s_lora = group.attach_session("lora-sibling");

        let backing: Arc<dyn Any + Send + Sync> = Arc::new(vec![7u8; 64]);
        let r1 = group.register_weight(
            &s_prefill,
            wid,
            DataType::Float16,
            vec![1024, 1024],
            2_097_152,
            Some(Arc::clone(&backing)),
        );
        assert!(!r1.was_deduplicated);
        assert_eq!(r1.ref_count, 1);

        let r2 = group.register_weight(
            &s_decode,
            wid,
            DataType::Float16,
            vec![1024, 1024],
            2_097_152,
            None,
        );
        assert!(r2.was_deduplicated);
        assert_eq!(r2.ref_count, 2);
        assert!(Arc::ptr_eq(
            r1.canonical_backing.as_ref().unwrap(),
            r2.canonical_backing.as_ref().unwrap()
        ));

        let r3 = group.register_weight(
            &s_lora,
            wid,
            DataType::Float16,
            vec![1024, 1024],
            2_097_152,
            None,
        );
        assert!(r3.was_deduplicated);
        assert_eq!(r3.ref_count, 3);

        // Compile EP weight once across all three sessions.
        let (art1, hit1) = group
            .get_or_compile_ep_weight::<_, EpError>(&s_prefill, &ns, wid, || {
                compile_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(DummyEpWeight {
                    bytes: 2_097_152,
                    drops: Arc::clone(&weight_drops),
                }))
            })
            .unwrap();
        assert!(!hit1);

        let (art2, hit2) = group
            .get_or_compile_ep_weight::<_, EpError>(&s_decode, &ns, wid, || {
                compile_calls.fetch_add(1, Ordering::SeqCst);
                unreachable!("must reuse compiled artifact")
            })
            .unwrap();
        assert!(hit2);
        assert!(Arc::ptr_eq(&art1, &art2));

        let (art3, hit3) = group
            .get_or_compile_ep_weight::<_, EpError>(&s_lora, &ns, wid, || {
                unreachable!("must reuse compiled artifact")
            })
            .unwrap();
        assert!(hit3);
        assert!(Arc::ptr_eq(&art1, &art3));
        assert_eq!(compile_calls.load(Ordering::SeqCst), 1);

        // Shared multi-graph EP binary context across AR-64 + AR-1 + LoRA.
        let (c1, chit1) = group
            .get_or_create_ep_context::<_, EpError>(
                &s_prefill,
                &ns,
                "ctx-main",
                "ar64",
                [wid],
                || {
                    Ok(Arc::new(DummyEpContext {
                        id: "ctx-main".into(),
                        bytes: 4_194_304,
                        drops: Arc::clone(&ctx_drops),
                    }))
                },
            )
            .unwrap();
        assert!(!chit1);
        let (c2, chit2) = group
            .get_or_create_ep_context::<_, EpError>(
                &s_decode,
                &ns,
                "ctx-main",
                "ar1",
                [wid],
                || unreachable!("must reuse shared EP context"),
            )
            .unwrap();
        assert!(chit2);
        assert!(Arc::ptr_eq(&c1, &c2));
        assert_eq!(
            group.ep_context_profiles(&ns, "ctx-main"),
            vec!["ar1".to_string(), "ar64".to_string()]
        );

        // An unrelated host-registered weight NOT owned by `ctx-main` must NOT
        // be credited as resident on `ns`!
        let adapter_wid = WeightId::from_bytes(DataType::Float16, &[16, 16], &[9u8; 32]);
        group.register_weight(
            &s_lora,
            adapter_wid,
            DataType::Float16,
            vec![16, 16],
            512,
            None,
        );
        assert_eq!(
            group.resident_weight_bytes_for_namespace(&ns, &[wid, adapter_wid]),
            2_097_152
        );

        let stats = group.stats();
        assert_eq!(stats.unique_weights, 2);
        assert_eq!(stats.total_registrations, 4);
        assert_eq!(stats.deduplicated_hits, 2);
        assert_eq!(stats.deduplicated_bytes_saved, 2 * 2_097_152);
        assert_eq!(stats.active_sessions, 3);
        assert_eq!(stats.ep_weight_artifacts, 1);
        assert_eq!(stats.ep_shared_contexts, 1);

        // Drop local strong refs so group refcounts control teardown.
        drop((art1, art2, art3, c1, c2, r1, r2, r3, backing));

        // Dropping prefill & lora keeps artifacts alive for decode!
        drop(s_prefill);
        drop(s_lora);
        assert_eq!(group.active_session_count(), 1);
        assert_eq!(weight_drops.load(Ordering::SeqCst), 0);
        assert_eq!(ctx_drops.load(Ordering::SeqCst), 0);
        assert!(group.contains_weight(wid));
        assert!(group.has_ep_weight(&ns, wid));

        // Dropping the last session releases everything cleanly.
        drop(s_decode);
        assert_eq!(group.active_session_count(), 0);
        assert!(!group.contains_weight(wid));
        assert!(!group.has_ep_weight(&ns, wid));
        assert_eq!(weight_drops.load(Ordering::SeqCst), 1);
        assert_eq!(ctx_drops.load(Ordering::SeqCst), 1);
    }
}
