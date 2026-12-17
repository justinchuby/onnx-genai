//! Optional host-side `EPContext` disk cache keyed by a deterministic
//! `(graph topology + resolved static shapes + initializer digest + plugin identity/options)`
//! SHA-256 fingerprint.
//!
//! Serialization, deserialization, and hardware/SDK compatibility verification
//! (`GetCompiledModelCompatibilityInfo` / `ValidateCompiledModelCompatibilityInfo`)
//! remain owned by the execution provider itself; this module only manages
//! cache-path naming and lookup.

use std::ffi::CStr;
use std::path::{Path, PathBuf};

use onnx_runtime_ep_api::abi::{
    NativePluginProfile, NativePluginSpec, PluginLibrary, PluginModelCompatibility,
};
use onnx_runtime_ir::{Attribute, Dim, Graph, WeightRef};
use onnx_runtime_loader::WeightStore;
use sha2::{Digest, Sha256};

use crate::error::{Result, SessionError};

const CACHE_SCHEMA_TAG: &[u8] = b"nxrt-epcontext-cache-v3";

/// Stable 64-hex-character SHA-256 fingerprint identifying one compiled
/// `(model, static shape profile, plugin EP)` artifact.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct EpContextCacheKey {
    hex: String,
}

impl EpContextCacheKey {
    pub fn as_str(&self) -> &str {
        &self.hex
    }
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

fn hash_attr(h: &mut Sha256, attr: &Attribute, weights: &WeightStore) -> Result<()> {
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
            hash_graph_body(h, sub, weights)?;
        }
        Attribute::Graphs(subs) => {
            h.update([9u8]);
            h.update((subs.len() as u64).to_le_bytes());
            for sub in subs {
                hash_graph_body(h, sub, weights)?;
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

fn hash_graph_body(h: &mut Sha256, graph: &Graph, weights: &WeightStore) -> Result<()> {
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
            hash_attr(h, v, weights)?;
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
            hash_graph_body(h, sub, weights)?;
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

    // 5. Initializers (sorted by value name / ValueId), always hashing full
    //    bound bytes so atomic file replacements or middle-byte edits can never
    //    collide.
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
            WeightRef::Inline(t) => {
                h.update([1u8]);
                hash_tensor_data(h, t);
            }
            WeightRef::External { dtype, dims, .. } => {
                h.update([2u8]);
                h.update((dtype.to_onnx() as u32).to_le_bytes());
                h.update((dims.len() as u64).to_le_bytes());
                for &d in dims {
                    h.update((d as u64).to_le_bytes());
                }
                let bytes = weights.bytes(weight).ok_or_else(|| {
                    SessionError::Internal(format!(
                        "cannot fingerprint unbound external initializer '{name}'; bind external weights before computing EPContext cache key"
                    ))
                })?;
                hash_bytes(h, bytes);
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
/// resolved static shapes, subgraphs, retained functions, full bound
/// initializer bytes, plugin binary metadata, and effective session +
/// pre-factory options (ignoring `ep.context_*` cache-control keys).
pub fn compute_model_fingerprint(
    graph: &Graph,
    weights: &WeightStore,
    plugin: &NativePluginSpec,
) -> Result<EpContextCacheKey> {
    let mut h = Sha256::new();
    h.update(CACHE_SCHEMA_TAG);

    hash_graph_body(&mut h, graph, weights)?;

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
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(EpContextCacheKey { hex })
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
