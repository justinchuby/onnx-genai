//! Optional host-side `EPContext` disk cache keyed by a deterministic
//! `(graph topology + resolved static shapes + initializer digest + plugin identity/options)`
//! SHA-256 fingerprint.
//!
//! Serialization, deserialization, and hardware/SDK compatibility verification
//! (`GetCompiledModelCompatibilityInfo` / `ValidateCompiledModelCompatibilityInfo`)
//! remain owned by the execution provider itself; this module only manages
//! cache-path naming and lookup.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use onnx_runtime_ep_api::abi::{
    NativePluginProfile, NativePluginSpec, PluginLibrary, PluginModelCompatibility,
};
use onnx_runtime_ep_api::{SharedWeightGroup, WeightId};
use onnx_runtime_ir::{Attribute, Dim, Graph, WeightRef};
use onnx_runtime_loader::WeightStore;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::error::{Result, SessionError};

const CACHE_SCHEMA_TAG: &[u8] = b"nxrt-epcontext-cache-v4";
const GROUP_MANIFEST_SCHEMA_VERSION: u32 = 1;

static MANIFEST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Stable 64-hex-character SHA-256 fingerprint identifying one compiled
/// `(model, static shape profile, plugin EP)` artifact.
///
/// Validated at every construction and deserialization boundary so a malformed
/// manifest can never smuggle path separators or traversal segments into the
/// cache root.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct EpContextCacheKey {
    hex: String,
}

impl EpContextCacheKey {
    pub fn as_str(&self) -> &str {
        &self.hex
    }

    /// Parse and validate a 64-character hexadecimal SHA-256 cache key.
    pub fn from_hex(hex: impl AsRef<str>) -> Result<Self> {
        let raw = hex.as_ref();
        if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SessionError::Internal(format!(
                "invalid EPContextCacheKey {raw:?}: expected exactly 64 hexadecimal characters; reject malformed or untrusted cache manifest keys"
            )));
        }
        Ok(Self {
            hex: raw.to_ascii_lowercase(),
        })
    }
}

impl Serialize for EpContextCacheKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Repr<'a> {
            hex: &'a str,
        }
        Repr { hex: &self.hex }.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EpContextCacheKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Repr {
            hex: String,
        }
        let repr = Repr::deserialize(deserializer)?;
        Self::from_hex(&repr.hex).map_err(serde::de::Error::custom)
    }
}

/// One profile entry inside an [`EpContextGroupManifest`] (e.g., `ar64`, `ar1`,
/// `ar128`, or a LoRA/speculative sibling profile).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpContextProfileEntry {
    /// Human-readable profile name (e.g., `"prefill-ar64"`, `"decode-ar1"`).
    pub profile_name: String,
    /// Deterministic SHA-256 cache key of this profile.
    pub cache_key: EpContextCacheKey,
    /// Compiled `*_ctx.onnx` model file path.
    pub ctx_onnx_path: PathBuf,
    /// Paired `.compat` sidecar path.
    pub compat_path: PathBuf,
    /// Plugin EP provider name that produced this compiled artifact.
    pub plugin_provider: String,
    /// Sorted content [`WeightId`] hex digests referenced by this profile.
    #[serde(default)]
    pub weight_ids: Vec<String>,
    /// Unix timestamp (seconds) when this profile was registered.
    pub added_at_unix_secs: u64,
}

/// Group-level on-disk manifest tracking multiple shape/sibling profiles that
/// share weights (and optionally a multi-graph shared binary context) under one
/// [`EpContextDiskCache`].
///
/// Supports incremental addition: registering a new profile (e.g. `ar128`)
/// preserves every existing profile (`ar64`, `ar1`) without invalidating them.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpContextGroupManifest {
    pub schema_version: u32,
    pub group_id: String,
    /// Sorted union of content [`WeightId`] hex digests across all profiles in
    /// this group.
    #[serde(default)]
    pub shared_weight_ids: Vec<String>,
    /// Optional shared multi-graph compiled binary context path (e.g., a
    /// `QnnContext`-style weight-sharing binary).
    #[serde(default)]
    pub shared_context_blob_path: Option<PathBuf>,
    /// Profiles keyed by `profile_name` for deterministic incremental updates.
    #[serde(default)]
    pub profiles: BTreeMap<String, EpContextProfileEntry>,
}

impl EpContextGroupManifest {
    pub fn new(group_id: impl Into<String>) -> Self {
        Self {
            schema_version: GROUP_MANIFEST_SCHEMA_VERSION,
            group_id: group_id.into(),
            shared_weight_ids: Vec::new(),
            shared_context_blob_path: None,
            profiles: BTreeMap::new(),
        }
    }

    /// Incrementally add or update one profile without disturbing other
    /// profiles in the manifest.
    pub fn upsert_profile(&mut self, profile: EpContextProfileEntry) {
        self.profiles.insert(profile.profile_name.clone(), profile);
        let mut union = BTreeSet::new();
        for entry in self.profiles.values() {
            for wid in &entry.weight_ids {
                union.insert(wid.clone());
            }
        }
        self.shared_weight_ids = union.into_iter().collect();
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn sanitize_group_filename(group_id: &str) -> String {
    let mut h = Sha256::new();
    h.update(group_id.as_bytes());
    let digest = h.finalize();
    let prefix: String = group_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect();
    let short_hash = encode_hex(&digest[..8]);
    if prefix.is_empty() {
        format!("group_{short_hash}.manifest.json")
    } else {
        format!("group_{prefix}_{short_hash}.manifest.json")
    }
}

/// Write `json` to a unique temporary sibling file and atomically replace `path`.
/// Caller must hold the manifest lock when performing read-merge-write updates.
fn atomic_write_json(path: &Path, json: &str) -> Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        std::fs::create_dir_all(parent).map_err(|e| {
            SessionError::Internal(format!(
                "failed to create EPContext cache directory '{}': {e}",
                parent.display()
            ))
        })?;
    }
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("manifest");
    let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp = match parent {
        Some(p) => p.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };
    std::fs::write(&tmp, json).map_err(|e| {
        SessionError::Internal(format!(
            "failed to write temporary EPContext cache file '{}': {e}",
            tmp.display()
        ))
    })?;
    if let Err(err) = replace_file_atomically(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(SessionError::Internal(format!(
            "failed to commit EPContext cache file '{}': {err}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn replace_file_atomically(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dst)
}

#[cfg(windows)]
fn replace_file_atomically(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    // On Windows, MoveFileExW with MOVEFILE_REPLACE_EXISTING replaces `dst`
    // atomically without unlinking `dst` on failure.
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    unsafe extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }
    let src_w: Vec<u16> = tmp.as_os_str().encode_wide().chain(Some(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(Some(0)).collect();
    let ok = unsafe {
        MoveFileExW(
            src_w.as_ptr(),
            dst_w.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(unix, windows)))]
fn replace_file_atomically(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dst)
}

/// On-disk file paths for one cache entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpContextCacheEntry {
    /// Compiled `*_ctx.onnx` model file passed to `ep.context_file_path`.
    pub ctx_onnx_path: PathBuf,
    /// Optional sidecar storing the opaque string returned by
    /// `OrtEp::GetCompiledModelCompatibilityInfo`.
    pub compat_path: PathBuf,
}

/// Outcome of probing [`EpContextDiskCache`] before compiling a session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EpContextCacheLookup {
    /// A cached `*_ctx.onnx` exists and passed EP compatibility validation.
    Hit(PathBuf),
    /// No compatible cached entry exists; compile and write to `entry`.
    Miss(EpContextCacheEntry),
}

/// Return the `.compat` sidecar path paired with a compiled `*_ctx.onnx` file.
pub fn compat_sidecar_path(ctx_onnx_path: &Path) -> PathBuf {
    let mut os = ctx_onnx_path.as_os_str().to_os_string();
    os.push(".compat");
    PathBuf::from(os)
}

/// EP-agnostic on-disk cache directory for precompiled `EPContext` models.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpContextDiskCache {
    root: PathBuf,
}

impl EpContextDiskCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn entry(&self, key: &EpContextCacheKey) -> EpContextCacheEntry {
        // Isolate every cache key in its own subdirectory so plugin-written
        // sidecars (e.g. `<fused_node_name>.ctx` or `*_qnn.bin`) cannot collide
        // across distinct specializations such as AR-N prefill vs AR-1 decode.
        let entry_dir = self.root.join(key.as_str());
        let ctx_onnx_path = entry_dir.join("model_ctx.onnx");
        let compat_path = compat_sidecar_path(&ctx_onnx_path);
        EpContextCacheEntry {
            ctx_onnx_path,
            compat_path,
        }
    }

    /// Probe the cache for `key`. When a `.compat` sidecar is present and
    /// `plugin` implements `ValidateCompiledModelCompatibilityInfo`, delegates
    /// hardware/driver/SDK compatibility checks directly to the EP.
    pub fn lookup(
        &self,
        key: &EpContextCacheKey,
        plugin: Option<&PluginLibrary>,
        registration: Option<&CStr>,
        device_type: onnx_runtime_ir::DeviceType,
        profile: &NativePluginProfile,
    ) -> EpContextCacheLookup {
        let entry = self.entry(key);
        if !entry.ctx_onnx_path.is_file() {
            return EpContextCacheLookup::Miss(entry);
        }
        if entry.compat_path.is_file()
            && let Some(plugin) = plugin
            && let Ok(compat_info) = std::fs::read_to_string(&entry.compat_path)
        {
            let compat_info = compat_info.trim();
            if !compat_info.is_empty() {
                match plugin.validate_compiled_model_compatibility(
                    registration,
                    device_type,
                    profile,
                    compat_info,
                ) {
                    Ok(
                        PluginModelCompatibility::Optimal
                        | PluginModelCompatibility::PreferRecompilation
                        | PluginModelCompatibility::Unavailable,
                    ) => {}
                    Ok(PluginModelCompatibility::Unsupported) | Err(_) => {
                        return EpContextCacheLookup::Miss(entry);
                    }
                }
            }
        }
        EpContextCacheLookup::Hit(entry.ctx_onnx_path)
    }

    /// Path to the on-disk JSON manifest for a [`SharedWeightGroup`].
    pub fn group_manifest_path(&self, group_id: &str) -> PathBuf {
        self.root.join(sanitize_group_filename(group_id))
    }

    /// Load an existing group manifest from disk, or `Ok(None)` if none exists yet.
    pub fn load_group_manifest(&self, group_id: &str) -> Result<Option<EpContextGroupManifest>> {
        let path = self.group_manifest_path(group_id);
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path).map_err(|e| {
            SessionError::Internal(format!(
                "failed to read EPContext group manifest '{}': {e}",
                path.display()
            ))
        })?;
        let manifest: EpContextGroupManifest = serde_json::from_str(&text).map_err(|e| {
            SessionError::Internal(format!(
                "invalid EPContext group manifest JSON at '{}': {e}; remove the corrupt manifest to rebuild",
                path.display()
            ))
        })?;
        Ok(Some(manifest))
    }

    /// Incrementally register a compiled profile in `group_id`'s manifest
    /// without invalidating previously cached sibling profiles.
    ///
    /// Serializes the full read-merge-write transaction across both threads
    /// (in-process mutex) and processes (advisory lock on `<manifest>.lock`) so
    /// concurrent session builds never overwrite each other's profiles.
    pub fn register_group_profile(
        &self,
        group_id: &str,
        profile: EpContextProfileEntry,
        shared_context_blob_path: Option<PathBuf>,
    ) -> Result<EpContextGroupManifest> {
        let manifest_path = self.group_manifest_path(group_id);
        if let Some(parent) = manifest_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                SessionError::Internal(format!(
                    "failed to create EPContext cache directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        let _in_proc_guard = MANIFEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut lock_os = manifest_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| {
                SessionError::Internal(format!(
                    "failed to open EPContext group manifest lock '{}': {e}",
                    lock_path.display()
                ))
            })?;
        lock_file.lock().map_err(|e| {
            SessionError::Internal(format!(
                "failed to acquire exclusive lock on EPContext group manifest '{}': {e}",
                lock_path.display()
            ))
        })?;

        let mut manifest = self
            .load_group_manifest(group_id)?
            .unwrap_or_else(|| EpContextGroupManifest::new(group_id));
        if let Some(blob) = shared_context_blob_path {
            manifest.shared_context_blob_path = Some(blob);
        }
        manifest.upsert_profile(profile);
        let json = serde_json::to_string_pretty(&manifest).map_err(|e| {
            SessionError::Internal(format!(
                "failed to serialize EPContext group manifest for '{group_id}': {e}"
            ))
        })?;
        let commit_res = atomic_write_json(&manifest_path, &json);
        let _ = lock_file.unlock();
        commit_res?;
        Ok(manifest)
    }

    /// Look up one named profile from `group_id`'s manifest and verify its
    /// cached `*_ctx.onnx` + optional `.compat` sidecar via the EP.
    pub fn lookup_group_profile(
        &self,
        group_id: &str,
        profile_name: &str,
        plugin: Option<&PluginLibrary>,
        registration: Option<&CStr>,
        device_type: onnx_runtime_ir::DeviceType,
        profile: &NativePluginProfile,
    ) -> Result<Option<EpContextCacheLookup>> {
        let Some(manifest) = self.load_group_manifest(group_id)? else {
            return Ok(None);
        };
        let Some(entry) = manifest.profiles.get(profile_name) else {
            return Ok(None);
        };
        Ok(Some(self.lookup(
            &entry.cache_key,
            plugin,
            registration,
            device_type,
            profile,
        )))
    }

    /// Compute the deterministic model fingerprint using exact verified SHA-256
    /// content digests cached on `WeightStore` and `shared_group` (keyed by
    /// immutable process-unique external mapping IDs and live `Arc<TensorData>`
    /// owners). Never reopens pathnames or substitutes partial-window heuristics,
    /// eliminating TOCTOU and silent collision risks while skipping redundant
    /// multi-GB re-hashing across sibling sessions and warm profile builds.
    pub fn compute_fingerprint_with_group(
        &self,
        graph: &Graph,
        weights: &WeightStore,
        plugin: &NativePluginSpec,
        shared_group: Option<&SharedWeightGroup>,
    ) -> Result<EpContextCacheKey> {
        compute_model_fingerprint_inner(graph, weights, plugin, shared_group)
    }
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn hash_dim(h: &mut Sha256, dim: &Dim) {
    match dim {
        Dim::Static(n) => {
            h.update([1u8]);
            h.update((*n as u64).to_le_bytes());
        }
        Dim::Symbolic(sym) => {
            h.update([2u8]);
            h.update(sym.0.to_le_bytes());
        }
    }
}

fn resolve_weight_digest(
    name: &str,
    weight: &WeightRef,
    weights: &WeightStore,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<[u8; 32]> {
    if matches!(weight, WeightRef::Unresolved { .. }) {
        return Err(SessionError::Internal(format!(
            "cannot fingerprint unresolved initializer '{name}'; bind external weights before computing EPContext cache key"
        )));
    }
    if let (Some(group), WeightRef::External { dims, .. }) = (shared_group, weight)
        && let Some((mapping_id, offset, length, dtype_onnx)) = weights.external_mapping_key(weight)
    {
        if let Some(wid) = group.cached_mapping_digest(mapping_id, offset, length, dtype_onnx, dims)
        {
            let digest = *wid.as_bytes();
            weights.record_verified_external_digest(weight, digest);
            return Ok(digest);
        }
        let digest = weights.content_digest(weight).ok_or_else(|| {
            SessionError::Internal(format!(
                "cannot fingerprint unbound external initializer '{name}'; bind external weights before computing EPContext cache key"
            ))
        })?;
        group.record_mapping_digest(
            mapping_id,
            offset,
            length,
            dtype_onnx,
            dims.clone(),
            WeightId::from_digest(digest),
        );
        return Ok(digest);
    }

    weights.content_digest(weight).ok_or_else(|| {
        SessionError::Internal(format!(
            "cannot fingerprint unbound external initializer '{name}'; bind external weights before computing EPContext cache key"
        ))
    })
}

/// Collect canonical sorted [`WeightId`]s for every bound initializer in `graph`.
pub fn collect_graph_weight_ids(graph: &Graph, weights: &WeightStore) -> Result<Vec<WeightId>> {
    let mut ids = BTreeSet::new();
    for (&vid, wref) in graph.initializers() {
        let name = graph.value(vid).name.as_deref().unwrap_or("<unnamed>");
        let digest = resolve_weight_digest(name, wref, weights, None)?;
        ids.insert(WeightId::from_digest(digest));
    }
    Ok(ids.into_iter().collect())
}
fn hash_attr(
    h: &mut Sha256,
    attr: &Attribute,
    weights: &WeightStore,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<()> {
    match attr {
        Attribute::Int(v) => {
            h.update([1u8]);
            h.update(v.to_le_bytes());
        }
        Attribute::Ints(vs) => {
            h.update([2u8]);
            h.update((vs.len() as u64).to_le_bytes());
            for v in vs {
                h.update(v.to_le_bytes());
            }
        }
        Attribute::Float(v) => {
            h.update([3u8]);
            h.update(v.to_bits().to_le_bytes());
        }
        Attribute::Floats(vs) => {
            h.update([4u8]);
            h.update((vs.len() as u64).to_le_bytes());
            for v in vs {
                h.update(v.to_bits().to_le_bytes());
            }
        }
        Attribute::String(s) => {
            h.update([5u8]);
            hash_bytes(h, s);
        }
        Attribute::Strings(ss) => {
            h.update([6u8]);
            h.update((ss.len() as u64).to_le_bytes());
            for s in ss {
                hash_bytes(h, s);
            }
        }
        Attribute::Tensor(t) => {
            h.update([7u8]);
            hash_tensor_data(h, t);
        }
        Attribute::Graph(sub) => {
            h.update([8u8]);
            hash_graph_body(h, sub, weights, shared_group)?;
        }
        Attribute::Graphs(subs) => {
            h.update([9u8]);
            h.update((subs.len() as u64).to_le_bytes());
            for sub in subs {
                hash_graph_body(h, sub, weights, shared_group)?;
            }
        }
        _ => {
            h.update([99u8]);
            hash_str(h, &format!("{attr:?}"));
        }
    }
    Ok(())
}

fn hash_tensor_data(h: &mut Sha256, t: &onnx_runtime_ir::TensorData) {
    h.update((t.dtype.to_onnx() as u32).to_le_bytes());
    h.update((t.dims.len() as u64).to_le_bytes());
    for &d in &t.dims {
        h.update((d as u64).to_le_bytes());
    }
    hash_bytes(h, t.data.as_slice());
    h.update((t.strings.len() as u64).to_le_bytes());
    for s in t.strings.iter() {
        hash_bytes(h, s);
    }
}

fn hash_file_identity(h: &mut Sha256, path: &Path) {
    hash_str(h, &path.to_string_lossy());
    if let Ok(meta) = std::fs::metadata(path) {
        h.update(meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
        {
            h.update(dur.as_nanos().to_le_bytes());
        }
    }
}

fn hash_value_ref(h: &mut Sha256, graph: &Graph, vid: onnx_runtime_ir::ValueId) {
    h.update(vid.0.to_le_bytes());
    let val = graph.value(vid);
    hash_str(h, val.name.as_deref().unwrap_or(""));
    h.update((val.dtype().to_onnx() as u32).to_le_bytes());
    h.update((val.shape().len() as u64).to_le_bytes());
    for dim in val.shape() {
        hash_dim(h, dim);
    }
}

fn hash_graph_body(
    h: &mut Sha256,
    graph: &Graph,
    weights: &WeightStore,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<()> {
    // 1. IR version, model metadata properties, & opset imports (sorted).
    h.update(graph.ir_version.unwrap_or(0).to_le_bytes());
    h.update((graph.model_metadata_props.len() as u64).to_le_bytes());
    for prop in graph.model_metadata_props.iter() {
        hash_str(h, &prop.key);
        hash_str(h, &prop.value);
    }
    let mut opsets: Vec<(&String, &u64)> = graph.opset_imports().iter().collect();
    opsets.sort_by_key(|(domain, _)| domain.as_str());
    h.update((opsets.len() as u64).to_le_bytes());
    for (domain, version) in opsets {
        hash_str(h, domain);
        h.update(version.to_le_bytes());
    }

    // 2. Graph inputs & outputs (including canonical ValueId & resolved static shapes).
    for port_list in [graph.inputs(), graph.outputs()] {
        h.update((port_list.len() as u64).to_le_bytes());
        for &vid in port_list {
            hash_value_ref(h, graph, vid);
        }
    }

    // 3. Nodes in topological order (including canonical ValueId edges,
    //    effective opset, local version, overload, and subgraphs).
    let order = graph.topological_order()?;
    h.update((order.len() as u64).to_le_bytes());
    for nid in order {
        let node = graph.node(nid);
        h.update(nid.0.to_le_bytes());
        hash_str(h, node.domain());
        hash_str(h, &node.op_type);
        hash_str(h, &node.overload);
        hash_str(h, &node.name);
        h.update(node.version.unwrap_or(-1).to_le_bytes());
        h.update(graph.effective_opset(node).unwrap_or(0).to_le_bytes());
        h.update((node.inputs().len() as u64).to_le_bytes());
        for slot in node.inputs() {
            match slot {
                Some(vid) => {
                    h.update([1u8]);
                    hash_value_ref(h, graph, *vid);
                }
                None => h.update([0u8]),
            }
        }
        h.update((node.outputs().len() as u64).to_le_bytes());
        for slot in node.outputs() {
            match slot {
                Some(vid) => {
                    h.update([1u8]);
                    hash_value_ref(h, graph, *vid);
                }
                None => h.update([0u8]),
            }
        }
        let mut attrs: Vec<(&String, &Attribute)> = node.attributes.iter().collect();
        attrs.sort_by_key(|(k, _)| k.as_str());
        h.update((attrs.len() as u64).to_le_bytes());
        for (k, v) in attrs {
            hash_str(h, k);
            hash_attr(h, v, weights, shared_group)?;
        }
        let mut subs: Vec<(&onnx_runtime_ir::GraphAttribute, &Graph)> = graph
            .subgraphs()
            .iter()
            .filter_map(|((owner, loc), sub)| (*owner == nid).then_some((loc, sub)))
            .collect();
        subs.sort_by_key(|(a, _)| *a);
        h.update((subs.len() as u64).to_le_bytes());
        for (loc, sub) in subs {
            hash_str(h, &loc.name);
            h.update(loc.index.map_or(u64::MAX, |i| i as u64).to_le_bytes());
            hash_graph_body(h, sub, weights, shared_group)?;
        }
    }

    // 4. Retained model-local function bodies (sorted by canonical key).
    let mut funcs: Vec<_> = graph.model_functions.iter().collect();
    funcs.sort_by_key(|(k, _)| (&k.domain, &k.name, &k.overload));
    h.update((funcs.len() as u64).to_le_bytes());
    for (key, func) in funcs {
        hash_str(h, &key.domain);
        hash_str(h, &key.name);
        hash_str(h, &key.overload);
        hash_str(h, &format!("{func:?}"));
    }

    // 5. Initializers (sorted by value name / ValueId), hashing their verified
    //    content SHA-256 digest (cached on `WeightStore` / optional disk index
    //    so warm sibling builds avoid re-reading multi-GB weights).
    let mut inits: Vec<(String, u32, &WeightRef)> = graph
        .initializers()
        .iter()
        .map(|(&vid, w)| {
            let name = graph.value(vid).name.clone().unwrap_or_default();
            (name, vid.0, w)
        })
        .collect();
    inits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    h.update((inits.len() as u64).to_le_bytes());
    for (name, vid_raw, weight) in inits {
        h.update(vid_raw.to_le_bytes());
        hash_str(h, &name);
        match weight {
            WeightRef::Inline(t)
                if !t.strings.is_empty() || t.dtype == onnx_runtime_ir::DataType::String =>
            {
                h.update([3u8]);
                hash_tensor_data(h, t);
            }
            WeightRef::Inline(_) => {
                h.update([1u8]);
                let digest = resolve_weight_digest(&name, weight, weights, shared_group)?;
                h.update(digest);
            }
            WeightRef::External { .. } => {
                h.update([2u8]);
                let digest = resolve_weight_digest(&name, weight, weights, shared_group)?;
                h.update(digest);
            }
            WeightRef::Unresolved { .. } => {
                return Err(SessionError::Internal(format!(
                    "cannot fingerprint unresolved initializer '{name}'; bind external weights before computing EPContext cache key"
                )));
            }
        }
    }
    Ok(())
}

/// Compute a deterministic SHA-256 cache key for `(graph, weights, plugin_spec)`.
///
/// The fingerprint covers the specialized graph topology, canonical SSA edges,
/// resolved static shapes, subgraphs, retained functions, verified content
/// digests of all bound initializers (cached in-memory on `WeightStore`),
/// plugin binary metadata, and effective session + pre-factory options
/// (ignoring `ep.context_*` cache-control keys).
pub fn compute_model_fingerprint(
    graph: &Graph,
    weights: &WeightStore,
    plugin: &NativePluginSpec,
) -> Result<EpContextCacheKey> {
    compute_model_fingerprint_inner(graph, weights, plugin, None)
}

fn compute_model_fingerprint_inner(
    graph: &Graph,
    weights: &WeightStore,
    plugin: &NativePluginSpec,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<EpContextCacheKey> {
    let mut h = Sha256::new();
    h.update(CACHE_SCHEMA_TAG);

    hash_graph_body(&mut h, graph, weights, shared_group)?;

    // Target plugin identity & effective options (excluding ep.context_*).
    hash_str(&mut h, plugin.provider_name());
    hash_str(
        &mut h,
        plugin
            .registration()
            .and_then(|r| r.to_str().ok())
            .unwrap_or(""),
    );
    hash_str(&mut h, plugin.device_label());
    hash_str(&mut h, &format!("{:?}", plugin.profile()));
    hash_file_identity(&mut h, plugin.library());
    for (k, v) in plugin.options().iter() {
        if k.starts_with("ep.context_") {
            continue;
        }
        hash_str(&mut h, k);
        hash_str(&mut h, v);
    }
    h.update(b"pre_factory");
    for (k, v) in plugin.options().pre_factory_iter() {
        hash_str(&mut h, k);
        hash_str(&mut h, v);
    }

    let digest = h.finalize();
    Ok(EpContextCacheKey {
        hex: encode_hex(&digest),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::abi::{HostPluginPlacement, PluginSessionOptions};
    use onnx_runtime_ir::{DataType, Node, NodeId, TensorData, static_shape};
    use std::sync::Arc;

    fn make_graph(seq_len: usize, weight_val: f32) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, seq_len, 4]));
        g.add_input(x);
        let w = g.create_named_value("w", DataType::Float32, static_shape([4, 4]));
        let w_bytes: Vec<u8> = (0..16).flat_map(|_| weight_val.to_le_bytes()).collect();
        g.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![4, 4],
                w_bytes,
            ))),
        );
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, seq_len, 4]));
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        g.add_output(y);
        g
    }

    fn make_spec(opts: &[(&str, &str)]) -> NativePluginSpec {
        NativePluginSpec::host(
            PathBuf::from("fake_ep.so"),
            Some("TestEp".into()),
            "TestEp",
            "npu",
            PluginSessionOptions::new(opts.iter().map(|(k, v)| ((*k).into(), (*v).into())))
                .unwrap(),
            HostPluginPlacement::Exclusive,
        )
        .unwrap()
    }

    #[test]
    fn fingerprint_distinguishes_shapes_weights_and_options_but_ignores_cache_control_keys() {
        let store = WeightStore::new();
        let g_ar1 = make_graph(1, 1.0);
        let g_ar64 = make_graph(64, 1.0);
        let g_ar1_w2 = make_graph(1, 2.0);

        let spec_a = make_spec(&[("mode", "burst")]);
        let spec_a_with_ctx = make_spec(&[
            ("mode", "burst"),
            ("ep.context_enable", "1"),
            ("ep.context_file_path", "/tmp/a_ctx.onnx"),
        ]);
        let spec_b = make_spec(&[("mode", "balanced")]);

        let k_ar1 = compute_model_fingerprint(&g_ar1, &store, &spec_a).unwrap();
        let k_ar1_ctx = compute_model_fingerprint(&g_ar1, &store, &spec_a_with_ctx).unwrap();
        let k_ar64 = compute_model_fingerprint(&g_ar64, &store, &spec_a).unwrap();
        let k_w2 = compute_model_fingerprint(&g_ar1_w2, &store, &spec_a).unwrap();
        let k_opt = compute_model_fingerprint(&g_ar1, &store, &spec_b).unwrap();

        assert_eq!(
            k_ar1, k_ar1_ctx,
            "ep.context_* keys must not perturb cache key"
        );
        assert_ne!(
            k_ar1, k_ar64,
            "AR-1 decode and AR-64 prefill must use separate cache entries"
        );
        assert_ne!(
            k_ar1, k_w2,
            "changed weight payload must invalidate cache key"
        );
        assert_ne!(k_ar1, k_opt, "changed EP option must invalidate cache key");
    }

    #[test]
    fn disk_cache_reports_miss_then_hit_after_ctx_file_exists() {
        let dir =
            std::env::temp_dir().join(format!("nxrt-epctx-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cache = EpContextDiskCache::new(&dir);
        let spec = make_spec(&[]);
        let key =
            compute_model_fingerprint(&make_graph(1, 1.0), &WeightStore::new(), &spec).unwrap();

        let EpContextCacheLookup::Miss(entry) =
            cache.lookup(&key, None, None, spec.device_type(), spec.profile())
        else {
            panic!("expected initial cache miss");
        };
        std::fs::create_dir_all(entry.ctx_onnx_path.parent().unwrap()).unwrap();
        std::fs::write(&entry.ctx_onnx_path, b"placeholder").unwrap();
        let EpContextCacheLookup::Hit(hit_path) =
            cache.lookup(&key, None, None, spec.device_type(), spec.profile())
        else {
            panic!("expected cache hit after writing ctx file");
        };
        assert_eq!(hit_path, entry.ctx_onnx_path);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_distinguishes_unnamed_ssa_edge_swaps_and_pre_factory_options() {
        let build_sub_graph = |swap: bool| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let x = g.create_named_value("x", DataType::Float32, static_shape([1, 4]));
            g.add_input(x);
            let a = g.create_value(DataType::Float32, static_shape([1, 4]));
            let b = g.create_value(DataType::Float32, static_shape([1, 4]));
            g.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![a]));
            g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![b]));
            let y = g.create_named_value("y", DataType::Float32, static_shape([1, 4]));
            let sub_in = if swap {
                vec![Some(b), Some(a)]
            } else {
                vec![Some(a), Some(b)]
            };
            g.insert_node(Node::new(NodeId(0), "Sub", sub_in, vec![y]));
            g.add_output(y);
            g
        };

        let store = WeightStore::new();
        let spec_0 = make_spec(&[("nxrt.pre_factory.device_id", "0")]);
        let spec_1 = make_spec(&[("nxrt.pre_factory.device_id", "1")]);

        let k_norm = compute_model_fingerprint(&build_sub_graph(false), &store, &spec_0).unwrap();
        let k_swap = compute_model_fingerprint(&build_sub_graph(true), &store, &spec_0).unwrap();
        let k_pref = compute_model_fingerprint(&build_sub_graph(false), &store, &spec_1).unwrap();

        assert_ne!(
            k_norm, k_swap,
            "swapping unnamed SSA inputs must change cache fingerprint"
        );
        assert_ne!(
            k_norm, k_pref,
            "changing nxrt.pre_factory.* options must change cache fingerprint"
        );
    }

    #[test]
    fn group_manifest_supports_incremental_profile_addition_and_lookup() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-epctx-group-manifest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cache = EpContextDiskCache::new(&dir);
        let store = WeightStore::new();
        let spec = make_spec(&[]);

        let g_ar64 = make_graph(64, 1.0);
        let g_ar1 = make_graph(1, 1.0);
        let g_ar128 = make_graph(128, 1.0);

        let k64 = compute_model_fingerprint(&g_ar64, &store, &spec).unwrap();
        let k1 = compute_model_fingerprint(&g_ar1, &store, &spec).unwrap();
        let k128 = compute_model_fingerprint(&g_ar128, &store, &spec).unwrap();
        let wids: Vec<String> = collect_graph_weight_ids(&g_ar64, &store)
            .unwrap()
            .into_iter()
            .map(|id| id.to_hex())
            .collect();
        assert_eq!(wids.len(), 1);

        // Register AR-64 and AR-1 first.
        for (name, key) in [("ar64", &k64), ("ar1", &k1)] {
            let entry = cache.entry(key);
            std::fs::create_dir_all(entry.ctx_onnx_path.parent().unwrap()).unwrap();
            std::fs::write(&entry.ctx_onnx_path, b"ctx-blob").unwrap();
            cache
                .register_group_profile(
                    "llm-decoder",
                    EpContextProfileEntry {
                        profile_name: name.into(),
                        cache_key: key.clone(),
                        ctx_onnx_path: entry.ctx_onnx_path,
                        compat_path: entry.compat_path,
                        plugin_provider: "TestEp".into(),
                        weight_ids: wids.clone(),
                        added_at_unix_secs: 100,
                    },
                    Some(dir.join("shared_ctx.bin")),
                )
                .unwrap();
        }

        // Incrementally add AR-128 without invalidating AR-64 or AR-1.
        let e128 = cache.entry(&k128);
        std::fs::create_dir_all(e128.ctx_onnx_path.parent().unwrap()).unwrap();
        std::fs::write(&e128.ctx_onnx_path, b"ctx-blob-128").unwrap();
        let manifest = cache
            .register_group_profile(
                "llm-decoder",
                EpContextProfileEntry {
                    profile_name: "ar128".into(),
                    cache_key: k128.clone(),
                    ctx_onnx_path: e128.ctx_onnx_path.clone(),
                    compat_path: e128.compat_path,
                    plugin_provider: "TestEp".into(),
                    weight_ids: wids.clone(),
                    added_at_unix_secs: 200,
                },
                None,
            )
            .unwrap();

        assert_eq!(manifest.profiles.len(), 3);
        assert!(manifest.profiles.contains_key("ar64"));
        assert!(manifest.profiles.contains_key("ar1"));
        assert!(manifest.profiles.contains_key("ar128"));
        assert_eq!(manifest.shared_weight_ids, wids);
        assert_eq!(
            manifest.shared_context_blob_path,
            Some(dir.join("shared_ctx.bin"))
        );

        let reloaded = cache.load_group_manifest("llm-decoder").unwrap().unwrap();
        assert_eq!(reloaded, manifest);

        let hit = cache
            .lookup_group_profile(
                "llm-decoder",
                "ar128",
                None,
                None,
                spec.device_type(),
                spec.profile(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(hit, EpContextCacheLookup::Hit(e128.ctx_onnx_path));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_key_rejects_malformed_or_traversal_hex_on_parse_and_deserialization() {
        assert!(EpContextCacheKey::from_hex("../escape").is_err());
        assert!(EpContextCacheKey::from_hex("z".repeat(64)).is_err());
        assert!(EpContextCacheKey::from_hex("a/b").is_err());
        let bad_json = r#"{"hex":"../../etc/passwd"}"#;
        assert!(serde_json::from_str::<EpContextCacheKey>(bad_json).is_err());
        let ok = EpContextCacheKey::from_hex("A".repeat(64)).unwrap();
        assert_eq!(ok.as_str(), "a".repeat(64));
    }

    #[test]
    fn verified_mapping_digest_cache_handles_sibling_reuse_and_live_replacement_safely() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-epctx-fast-digest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ext_path = dir.join("weights.bin");
        let payload_len = 64 * 1024usize;
        let mut payload = vec![0x2Au8; payload_len];
        std::fs::write(&ext_path, &payload).unwrap();

        let build_ext_graph = |path: &Path| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let x = g.create_named_value("x", DataType::Float32, static_shape([1, 128]));
            g.add_input(x);
            let w = g.create_named_value("w", DataType::Float32, static_shape([128, 128]));
            let wref = WeightRef::External {
                path: path.to_path_buf(),
                offset: 0,
                length: payload_len,
                dtype: DataType::Float32,
                dims: vec![128, 128],
            };
            g.set_initializer(w, wref.clone());
            let y = g.create_named_value("y", DataType::Float32, static_shape([1, 128]));
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(x), Some(w)],
                vec![y],
            ));
            g.add_output(y);
            let mut store = WeightStore::new();
            store.map_external(path).unwrap();
            store.weights.insert(w, wref);
            (g, store)
        };

        let cache = EpContextDiskCache::new(&dir);
        let spec = make_spec(&[]);
        let group = SharedWeightGroup::new("digest-sharing-group");

        // 1. Cold run computes exact SHA-256 and caches it on both WeightStore
        //    and SharedWeightGroup keyed by immutable mapping_id.
        let (g1, store1) = build_ext_graph(&ext_path);
        let k_strict = compute_model_fingerprint(&g1, &store1, &spec).unwrap();
        let k_group1 = cache
            .compute_fingerprint_with_group(&g1, &store1, &spec, Some(&group))
            .unwrap();
        assert_eq!(k_strict, k_group1);
        assert_eq!(store1.cached_digest_count(), 1);

        // 2. Sibling store sharing the exact same admitted Arc<MappedFile> reuses
        //    the verified digest without re-hashing!
        let mut store_sib = WeightStore::new();
        store_sib.seed_shared_external_mappings_from(&store1);
        let k_sib = cache
            .compute_fingerprint_with_group(&g1, &store_sib, &spec, Some(&group))
            .unwrap();
        assert_eq!(k_sib, k_strict);
        assert_eq!(store_sib.cached_digest_count(), 1);

        // 3. Even if the pathname on disk is replaced while `store1` is live,
        //    and a single interior byte outside any head/mid/tail window changes,
        //    a fresh mapping MUST produce a distinct fingerprint (zero TOCTOU /
        //    zero anchor collision!).
        payload[10_001] ^= 0x01;
        std::fs::write(&ext_path, &payload).unwrap();
        let (g2, store2) = build_ext_graph(&ext_path);
        let k_after_interior_edit = cache
            .compute_fingerprint_with_group(&g2, &store2, &spec, Some(&group))
            .unwrap();
        assert_ne!(
            k_after_interior_edit, k_strict,
            "interior single-byte edit on new mapping must never collide"
        );
        // Live original mapping still hashes its own exact admitted bytes.
        let k_live_orig = cache
            .compute_fingerprint_with_group(&g1, &store1, &spec, Some(&group))
            .unwrap();
        assert_eq!(k_live_orig, k_strict);
        drop((g1, store1, store_sib, g2, store2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn distinct_string_initializers_produce_distinct_weight_ids() {
        let make_str_graph = |s: &[u8]| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let v = g.create_named_value("tok", DataType::String, static_shape([1]));
            let mut td = TensorData::from_raw(DataType::String, vec![1], Vec::new());
            td.strings = Arc::new(vec![s.to_vec()]);
            g.set_initializer(v, WeightRef::Inline(Arc::new(td)));
            g.add_output(v);
            g
        };
        let store = WeightStore::new();
        let ids_a = collect_graph_weight_ids(&make_str_graph(b"alpha"), &store).unwrap();
        let ids_b = collect_graph_weight_ids(&make_str_graph(b"bravo"), &store).unwrap();
        assert_ne!(
            ids_a, ids_b,
            "same-shaped string initializers with distinct payloads must have distinct WeightIds"
        );
    }

    #[test]
    fn concurrent_group_manifest_updates_preserve_all_profiles() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-epctx-concurrent-manifest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let workers: Vec<_> = (0..8)
            .map(|i| {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    let cache = EpContextDiskCache::new(&dir);
                    let key = EpContextCacheKey::from_hex(format!("{i:064x}")).unwrap();
                    let entry = cache.entry(&key);
                    cache
                        .register_group_profile(
                            "concurrent-group",
                            EpContextProfileEntry {
                                profile_name: format!("profile-{i}"),
                                cache_key: key,
                                ctx_onnx_path: entry.ctx_onnx_path,
                                compat_path: entry.compat_path,
                                plugin_provider: "TestEp".into(),
                                weight_ids: vec![format!("{i:064x}")],
                                added_at_unix_secs: i as u64,
                            },
                            None,
                        )
                        .unwrap();
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        let cache = EpContextDiskCache::new(&dir);
        let manifest = cache
            .load_group_manifest("concurrent-group")
            .unwrap()
            .unwrap();
        assert_eq!(manifest.profiles.len(), 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_distinguishes_model_metadata_and_inline_string_tensors() {
        let store = WeightStore::new();
        let spec = make_spec(&[]);

        let g1 = make_graph(1, 1.0);
        let mut g2 = g1.clone();
        g2.model_metadata_props = Arc::from([onnx_runtime_ir::onnx::StringStringEntryProto {
            key: "calibration_version".into(),
            value: "v2".into(),
        }]);
        assert_ne!(
            compute_model_fingerprint(&g1, &store, &spec).unwrap(),
            compute_model_fingerprint(&g2, &store, &spec).unwrap(),
            "model_metadata_props changes must invalidate cache fingerprint"
        );

        let add_string_init = |g: &mut Graph, text: &[u8]| {
            let v = g.create_named_value("label", DataType::String, static_shape([1]));
            g.set_initializer(
                v,
                WeightRef::Inline(Arc::new(TensorData {
                    name: None,
                    dtype: DataType::String,
                    dims: vec![1],
                    data: onnx_runtime_ir::TensorBytes::from(Vec::new()),
                    strings: Arc::new(vec![text.to_vec()]),
                })),
            );
        };
        let mut gs1 = g1.clone();
        add_string_init(&mut gs1, b"alpha");
        let mut gs2 = g1;
        add_string_init(&mut gs2, b"beta");
        assert_ne!(
            compute_model_fingerprint(&gs1, &store, &spec).unwrap(),
            compute_model_fingerprint(&gs2, &store, &spec).unwrap(),
            "distinct inline string tensor payloads must produce distinct cache keys"
        );
    }
}
