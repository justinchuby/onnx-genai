//! # `onnx-runtime-loader`
//!
//! Loads ONNX models from disk into the [`onnx_runtime_ir::Graph`] IR
//! (see `docs/architecture/ORT2.md` §19).
//!
//! Pipeline ([`load_model`] / [`load_model_with_weights`]):
//! 1. [`proto`] — decode the ONNX protobuf (`prost` types generated from the
//!    vendored `onnx.proto3`) into a `ModelProto`.
//! 2. [`graph_builder`] — build an [`onnx_runtime_ir::Graph`] (nodes, values,
//!    symbolic dim interning, opset imports), upholding the §3.5 invariants.
//! 3. [`weights`] — resolve inline and external initializer data (external
//!    files are memory-mapped into a [`WeightStore`]).
//! 4. Static/symbolic shape inference via
//!    [`onnx-runtime-shape-inference`](onnx_runtime_shape_inference): the loader
//!    owns the "loader = shape-inference" seam, so after the [`Graph`] is built
//!    (with initializers applied) it runs the extensible per-op registry to
//!    populate every value's shape and dtype. Values that cannot be resolved
//!    statically (genuinely data-dependent extents) are left symbolic for the
//!    session to resolve just-in-time.
//!
//! ## Obtaining weight bytes at session time
//!
//! Use [`load_model_with_weights`] (or [`load_model_bytes_with_weights`]) to
//! receive both the [`Graph`] and an [`Arc<WeightStore>`]. Then, given any
//! [`onnx_runtime_ir::WeightRef`] stored in `graph.initializers()`, call
//! [`WeightStore::bytes`] to get the raw little-endian byte slice:
//!
//! ```ignore
//! let (graph, store) = load_model_with_weights("model.onnx", &OnnxLoadLimits::default())?;
//! for (vid, weight_ref) in graph.initializers() {
//!     let bytes: &[u8] = store.bytes(weight_ref).expect("weight bytes live");
//!     // ... hand bytes to a kernel
//! }
//! ```
//!
//! The `Arc` keeps all memory maps alive as long as any clone of it exists, so
//! kernel dispatch can store `Arc<WeightStore>` alongside the `Graph` without
//! lifetime coupling.

use std::path::Path;
use std::sync::Arc;

use onnx_runtime_ir::{Graph, WeightRef};
use onnx_runtime_shape_inference::{InferenceRegistry, MergePolicy};
use onnx_runtime_tracer::{Args, SpanGuard};

use crate::graph_builder::{BuiltGraph, FunctionLoading};

mod graph_keyed_weights;
pub use graph_keyed_weights::bind_graph_keyed_weights;

mod declared_ports;
pub use declared_ports::{
    DeclaredGraphPorts, DeclaredPort, declared_graph_ports, read_declared_graph_ports,
};

pub mod encoder;
pub mod epcontext;
pub mod function_inline;
pub(crate) mod graph_builder;
pub use graph_builder::build_model_function;
mod keyed_weights;
mod opened_source;
pub use opened_source::{
    AdmittedGgufGroup, AdmittedGgufIndex, AdmittedWeightSource, OpenedWeightSource,
    SourceCheckError,
};
pub(crate) mod limits;
pub use limits::OnnxLoadLimits;
pub mod proto;
pub mod weights;
pub mod writer;

mod pathsafe;

pub use encoder::{
    DEFAULT_IR_VERSION, DEFAULT_OPSET_VERSION, Model, ModelMetadata, encode_gguf_model,
    encode_model, encode_model_function, encode_model_proto, write_model,
};
pub use epcontext::{
    EmbedMode, EpContextBlob, EpContextNode, ep_context_node_ids, ep_context_nodes,
    is_ep_context_op, resolve_ep_context,
};
pub use error::LoaderError;
pub use keyed_weights::{
    GgufGroupIndex, GgufHeaderSource, GgufIndex, GgufMemberHeader, GgufMetadataArray,
    GgufMetadataValue, GgufScalarType, GgufSplitInfo, GgufTensorMetadata, GgufViews,
    KeyedTensorMetadata, KeyedTensorView, KeyedWeightFile, gguf_group_index, gguf_index,
    gguf_split_filename, gguf_split_info, gguf_views, safetensors_index, safetensors_views,
    scan_gguf_header,
};
use onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission;
pub use weights::{NamedInitializer, RetainedExternalMapping, WeightStore};
pub use writer::{EpContextDumpConfig, EpContextPartition, dump_ep_context};

fn trace_span(name: &'static str, cat: &'static str) -> Option<SpanGuard> {
    onnx_runtime_tracer::global_context()
        .filter(|trace| trace.is_enabled())
        .map(|trace| trace.span(name, cat))
}

mod error;

/// Load a model from a filesystem path, producing a fully-built [`Graph`].
///
/// Runs the full pipeline: parse → build → load weights → shape inference.
/// External initializer data is resolved relative to the model file's
/// directory.
///
/// # Note on external weights
///
/// The returned `Graph` stores [`onnx_runtime_ir::WeightRef::External`]
/// descriptors (path / offset / length) for weights held in external data
/// files, but the memory maps that back those bytes are **dropped** when this
/// function returns. Callers that need to read external weight bytes must
/// either re-map the files themselves or use [`load_model_with_weights`] which
/// keeps the maps alive via the returned [`Arc<WeightStore>`].
pub fn load_model(
    path: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<Graph, LoaderError> {
    Ok(load_model_with_weights(path, limits)?.0)
}

/// Load a model into source-preserving IR without execution lowering.
///
/// Unlike [`load_model`], this keeps model-local function calls and their
/// declarations intact and does not run shape inference or execution-only
/// validation. Use this API for inspection, transformation, and round-tripping;
/// use [`load_model`] when preparing a graph for runtime execution.
pub fn load_model_ir(
    path: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<Graph, LoaderError> {
    Ok(load_model_ir_with_weights(path, limits)?.0)
}

/// Load a model from an in-memory protobuf buffer, producing a [`Graph`].
///
/// External initializer data (if any) is resolved relative to the current
/// working directory.
///
/// # Note on external weights
///
/// Same caveat as [`load_model`]: external weight bytes are not accessible
/// from the returned `Graph` alone. Use [`load_model_bytes_with_weights`] to
/// keep them live.
pub fn load_model_bytes(
    bytes: &[u8],
    limits: &crate::OnnxLoadLimits,
) -> Result<Graph, LoaderError> {
    Ok(load_model_bytes_with_weights(bytes, Path::new("."), limits)?.0)
}

/// Load in-memory ONNX bytes into source-preserving IR.
///
/// This is the byte-buffer counterpart of [`load_model_ir`].
pub fn load_model_ir_bytes(
    bytes: &[u8],
    limits: &crate::OnnxLoadLimits,
) -> Result<Graph, LoaderError> {
    Ok(load_model_ir_bytes_with_weights(bytes, Path::new("."), limits)?.0)
}

/// Load a model from a filesystem path, returning both the [`Graph`] and the
/// live [`WeightStore`] that backs all initializer data.
///
/// The [`Arc<WeightStore>`] keeps every external-data memory map alive for as
/// long as any clone of the `Arc` exists. At session time, given a
/// [`onnx_runtime_ir::WeightRef`] from `graph.initializers`, call
/// [`WeightStore::bytes`] to obtain the raw little-endian byte slice — this
/// works for both [`WeightRef::Inline`] and [`WeightRef::External`] weights.
///
/// External initializer data is resolved relative to the model file's
/// directory.
pub fn load_model_with_weights(
    path: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let path = path.as_ref();
    let bytes = read_model_binary(path, limits)?;
    let model_dir = path.parent().unwrap_or_else(|| Path::new("."));
    build_from_bytes_with_weights(
        &bytes,
        model_dir,
        FunctionLoading::InlineAll,
        &[],
        None,
        limits,
    )
}

/// Load a model and weights into source-preserving IR without lowering
/// model-local functions or applying runtime execution policy.
pub fn load_model_ir_with_weights(
    path: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let path = path.as_ref();
    let bytes = read_model_binary(path, limits)?;
    let model_dir = path.parent().unwrap_or_else(|| Path::new("."));
    build_source_ir_from_bytes_with_weights(&bytes, model_dir, limits)
}

/// Read a model file into the binary protobuf bytes of its `ModelProto`.
///
/// Detection is by filename suffix: a path ending in `.textproto` is parsed as
/// ONNX protobuf **TextFormat** and converted to the binary wire encoding (see
/// [`proto::textproto_to_binary`]); any other path is read verbatim as an
/// already-binary `.onnx` model. This is the single seam that lets every
/// path-based loader entry accept git-friendly textproto fixtures while keeping
/// binary `.onnx` loading unchanged.
///
/// Path-based callers still pass this file's parent directory to the weight
/// loader, so TextFormat graphs may reference external initializer data just
/// like binary ONNX graphs.
pub fn read_model_binary(
    path: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<Vec<u8>, LoaderError> {
    let path = path.as_ref();
    let mut span = trace_span("load.read_model_binary", "load");
    use std::io::Read;
    let textproto = is_textproto_path(path);
    let (limit_name, cap) = if textproto {
        ("text_bytes", limits.text_bytes.get())
    } else {
        ("binary_bytes", limits.binary_bytes.get())
    };
    let file = std::fs::File::open(path).map_err(|source| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    // A growing file must not bypass admission after a metadata size check.
    let mut raw = Vec::new();
    let read_cap = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
    file.take(read_cap)
        .read_to_end(&mut raw)
        .map_err(|source| LoaderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    limits::check(limit_name, raw.len(), cap)?;
    let raw_len = raw.len();
    if is_textproto_path(path) {
        let text = String::from_utf8(raw)
            .map_err(|e| LoaderError::TextProtoParse(format!("model is not valid UTF-8: {e}")))?;
        let binary = proto::textproto_to_binary(&text, limits)?;
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .bytes(binary.len() as u64)
                    .with("raw_bytes", raw_len as u64)
                    .with("textproto", true)
                    .with("path", path.display().to_string()),
            );
        }
        Ok(binary)
    } else {
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .bytes(raw_len as u64)
                    .with("textproto", false)
                    .with("path", path.display().to_string()),
            );
        }
        Ok(raw)
    }
}

/// Whether `path` names an ONNX protobuf TextFormat fixture (`*.textproto`).
pub fn is_textproto_path(path: impl AsRef<Path>) -> bool {
    path.as_ref()
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("textproto"))
}

/// Load a model from an in-memory protobuf buffer, returning both the
/// [`Graph`] and the live [`WeightStore`] that backs all initializer data.
///
/// External initializer data (if any) is resolved relative to `base_dir`.
/// The [`Arc<WeightStore>`] keeps every memory map alive for as long as any
/// clone of the `Arc` exists.
pub fn load_model_bytes_with_weights(
    bytes: &[u8],
    base_dir: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    load_model_bytes_with_keyed_weights(bytes, base_dir, &[], limits)
}

/// Load a model with caller-supplied GGUF or SafeTensors weight files.
pub fn load_model_with_keyed_weights(
    path: impl AsRef<Path>,
    files: &[KeyedWeightFile],
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let path = path.as_ref();
    let bytes = read_model_binary(path, limits)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    load_model_bytes_with_keyed_weights(&bytes, base_dir, files, limits)
}

/// Bind named weights to top-level external initializers with no ONNX location.
/// An explicit rename takes precedence over a same-name match. Initializers
/// with a nonempty ONNX location use ordinary model-relative external data.
pub fn load_model_bytes_with_keyed_weights(
    bytes: &[u8],
    base_dir: impl AsRef<Path>,
    files: &[KeyedWeightFile],
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    build_from_bytes_with_weights(
        bytes,
        base_dir.as_ref(),
        FunctionLoading::InlineAll,
        files,
        None,
        limits,
    )
}

/// Load in-memory ONNX bytes and weights into source-preserving IR.
///
/// Function calls, overloads, declarations, formal/default attributes,
/// `ref_attr_name` bindings, and function-local opset imports are retained.
/// Shape inference and execution-only validation are intentionally not run.
pub fn load_model_ir_bytes_with_weights(
    bytes: &[u8],
    base_dir: impl AsRef<Path>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    build_source_ir_from_bytes_with_weights(bytes, base_dir.as_ref(), limits)
}

/// Like [`load_model_bytes_with_weights`], but a matched function-call node is
/// **kept as an op** (not inlined) whenever `keep_as_op` returns `true` for it —
/// the general "keep-as-op iff a kernel claims it, else inline" policy used to
/// let a registered fused kernel dispatch on a call that would otherwise expand
/// into its function body. Passing `None` (or using the non-filtered entry) is
/// byte-identical to inlining every function.
pub fn load_model_bytes_with_weights_filtered(
    bytes: &[u8],
    base_dir: impl AsRef<Path>,
    keep_as_op: &function_inline::KeepAsOp<'_>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    load_model_bytes_with_keyed_weights_filtered(bytes, base_dir, &[], keep_as_op, None, limits)
}

/// Combine keyed weight resolution with the execution provider's function
/// inlining policy.
pub fn load_model_bytes_with_keyed_weights_filtered(
    bytes: &[u8],
    base_dir: impl AsRef<Path>,
    files: &[KeyedWeightFile],
    keep_as_op: &function_inline::KeepAsOp<'_>,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    build_from_bytes_with_weights(
        bytes,
        base_dir.as_ref(),
        FunctionLoading::InlineFiltered(keep_as_op),
        files,
        admission,
        limits,
    )
}

/// Load an ONNX model from already-validated bytes while sharing admitted
/// external file `mmap`s with `shared_mappings`. Newly mapped files are
/// published into `shared_mappings` only after all validation and shape
/// inference steps succeed, so rejected models never leak grants.
pub fn load_model_bytes_with_keyed_weights_filtered_and_shared_mappings(
    bytes: &[u8],
    base_dir: impl AsRef<Path>,
    files: &[KeyedWeightFile],
    keep_as_op: &function_inline::KeepAsOp<'_>,
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
    shared_mappings: &std::sync::Mutex<WeightStore>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let model_dir = base_dir.as_ref();
    let model = parse_model(bytes, limits)?;
    validate_proto(&model)?;
    let BuiltGraph {
        mut graph,
        name_map,
    } = build_graph(&model, FunctionLoading::InlineFiltered(keep_as_op), limits)?;
    validate_opset_imports(&graph)?;

    crate::limits::InlineTensorBudget::for_model(&model, limits)?;
    let mut store = admission.map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
    if let Ok(shared) = shared_mappings.lock() {
        store.seed_shared_external_mappings_from(&shared);
    }
    weights::load_weights_into_store(&mut store, &model, model_dir, &name_map, files, limits)?;
    attach_weights(&mut graph, &store);
    weights::resolve_nested_weights(&mut graph, model_dir, &mut store)?;

    validate_ir(&graph)?;
    validate_loaded_model(&graph)?;
    prepare_graph_for_execution_without_infer(&mut graph)?;
    infer_shapes(&mut graph)?;
    validate_topk_nodes(&graph)?;
    validate_split_to_sequence_nodes(&graph)?;
    validate_shape_only_types(&graph, graph.opset_imports().get("").copied())?;
    validate_compress_dtypes(&graph)?;

    if let Ok(mut shared) = shared_mappings.lock() {
        shared.seed_shared_external_mappings_from(&store);
    }
    Ok((graph, Arc::new(store)))
}

fn build_from_bytes_with_weights(
    bytes: &[u8],
    model_dir: &Path,
    function_loading: FunctionLoading<'_>,
    files: &[KeyedWeightFile],
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let model = parse_model(bytes, limits)?;
    validate_proto(&model)?;
    let BuiltGraph {
        mut graph,
        name_map,
    } = build_graph(&model, function_loading, limits)?;

    // Fail-fast legality check that needs no weights: reject illegal opset
    // imports before we touch the (potentially large) weight files.
    validate_opset_imports(&graph)?;

    let mut store = weights::load_weights_with_keyed_files(
        &model, model_dir, &name_map, files, admission, limits,
    )?;
    attach_weights(&mut graph, &store);
    weights::resolve_nested_weights(&mut graph, model_dir, &mut store)?;

    validate_ir(&graph)?;
    validate_loaded_model(&graph)?;
    prepare_graph_for_execution_without_infer(&mut graph)?;
    infer_shapes(&mut graph)?;
    // Serialized graphs can omit intermediate value types until inference.
    validate_topk_nodes(&graph)?;
    validate_split_to_sequence_nodes(&graph)?;
    validate_shape_only_types(&graph, graph.opset_imports().get("").copied())?;
    validate_compress_dtypes(&graph)?;

    Ok((graph, Arc::new(store)))
}

/// Lower a private execution graph without changing a source-preserving IR.
///
/// Pre-IR-4 initializer inputs are immutable, not runtime feeds. Missing output
/// slots retain their positions as anonymous scratch values when followed by a
/// present output; absent trailing outputs do not require kernel buffers.
/// Newly introduced scratch metadata is inferred, never copied from another slot.
pub fn prepare_graph_for_execution(graph: &mut Graph) -> Result<(), LoaderError> {
    if prepare_graph_for_execution_without_infer(graph)? {
        infer_shapes(graph)?;
    }
    Ok(())
}

fn prepare_graph_for_execution_without_infer(graph: &mut Graph) -> Result<bool, LoaderError> {
    fn lower(graph: &mut Graph) -> Result<bool, LoaderError> {
        let mut changed = false;
        if graph.ir_version.is_some_and(|version| version < 4) {
            let inputs: Vec<_> = graph
                .inputs()
                .iter()
                .copied()
                .filter(|value| !graph.is_initializer(*value))
                .collect();
            changed |= inputs.len() != graph.inputs().len();
            graph.set_inputs(inputs);
        }
        let nodes: Vec<_> = graph.nodes().keys().collect();
        for id in nodes {
            let node = graph.node(id);
            if node.domain() == onnx_runtime_ir::ai_ggml::DOMAIN {
                let node = node.clone();
                let lowered = onnx_runtime_ir::ai_ggml::lower(graph, &node).map_err(|detail| {
                    LoaderError::InvalidGgml {
                        node: format!("#{} ({}) {:?}", id.0, node.op_type, node.name),
                        detail,
                    }
                })?;
                // The node-local version selects the lowered schema. Keep
                // any original domain import for unrelated serialized nodes.
                graph.ensure_opset_import(
                    lowered.domain(),
                    lowered
                        .local_opset()
                        .expect("ai.ggml lowering sets a version"),
                );
                graph.replace_node(id, lowered);
                changed = true;
            }
            let outputs = &graph.node(id).outputs();
            let count = outputs
                .iter()
                .rposition(Option::is_some)
                .map_or(0, |i| i + 1);
            let holes: Vec<_> = outputs[..count]
                .iter()
                .enumerate()
                .filter_map(|(slot, output)| output.is_none().then_some(slot))
                .collect();
            changed |= count != outputs.len() || !holes.is_empty();
            graph.truncate_outputs(id, count);
            for slot in holes {
                let scratch = graph.create_value(onnx_runtime_ir::DataType::Undefined, vec![]);
                graph.mark_value_shape_unknown(scratch);
                graph.replace_output(id, slot, Some(scratch));
            }
            for attribute in graph.node_mut(id).attributes_mut().values_mut() {
                match attribute {
                    onnx_runtime_ir::Attribute::Graph(body) => changed |= lower(body)?,
                    onnx_runtime_ir::Attribute::Graphs(bodies) => {
                        for body in bodies {
                            changed |= lower(body)?;
                        }
                    }
                    _ => {}
                }
            }
        }
        for body in graph.subgraph_values_mut() {
            changed |= lower(body)?;
        }
        if changed && graph.ir_version.is_some_and(|version| version < 4) {
            graph.ir_version = Some(4);
        }
        Ok(changed)
    }

    validate_einsum_nodes_with_policy(graph, EinsumValidationPolicy::NativeRuntime)?;
    lower(graph)
}

fn build_source_ir_from_bytes_with_weights(
    bytes: &[u8],
    model_dir: &Path,
    limits: &crate::OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let model = parse_model(bytes, limits)?;
    validate_source_model_proto(&model)?;
    let BuiltGraph {
        mut graph,
        name_map,
    } = build_graph(&model, FunctionLoading::Preserve, limits)?;
    let mut store = load_weights(&model, model_dir, &name_map, limits)?;
    attach_weights(&mut graph, &store);
    weights::resolve_nested_weights(&mut graph, model_dir, &mut store)?;
    onnx_runtime_ir::pattern::MatchSession::new(&graph)
        .map_err(|error| LoaderError::GraphBuild(error.to_string()))?;
    validate_no_initializer_producer(&graph)?;
    Ok((graph, Arc::new(store)))
}

fn validate_source_model_proto(model: &proto::onnx::ModelProto) -> Result<(), LoaderError> {
    if model.ir_version < 1 {
        return Err(LoaderError::InvalidIrVersion {
            ir_version: model.ir_version,
        });
    }
    if model.ir_version >= 3 && model.opset_import.is_empty() {
        return Err(LoaderError::MissingModelOpsetImport {
            ir_version: model.ir_version,
        });
    }

    fn reject_root_refs(graph: &proto::onnx::GraphProto) -> Result<(), LoaderError> {
        for (index, node) in graph.node.iter().enumerate() {
            let node_name = if node.name.is_empty() {
                format!("<unnamed node #{index}>")
            } else {
                format!("{:?}", node.name)
            };
            for attribute in &node.attribute {
                if !attribute.ref_attr_name.is_empty() {
                    return Err(LoaderError::RefAttributeOutsideFunction {
                        op_type: node.op_type.clone(),
                        node: node_name.clone(),
                        domain: display_domain(&node.domain),
                        attr: attribute.name.clone(),
                        ref_attr_name: attribute.ref_attr_name.clone(),
                    });
                }
                for nested in attribute.g.iter().chain(&attribute.graphs) {
                    reject_root_refs(nested)?;
                }
            }
        }
        Ok(())
    }

    if let Some(graph) = &model.graph {
        reject_root_refs(graph)?;
    }
    Ok(())
}

fn parse_model(
    bytes: &[u8],
    limits: &crate::OnnxLoadLimits,
) -> Result<proto::onnx::ModelProto, LoaderError> {
    let mut span = trace_span("load.parse_model", "load");
    let model = proto::decode_model(bytes, limits)?;
    if let Some(span) = span.as_mut() {
        span.set_args(Args::new().bytes(bytes.len() as u64));
    }
    Ok(model)
}

/// Read only `ModelProto.metadata_props` from an ONNX model file without
/// reading or materializing its graph or tensor weights.
///
/// Streams top-level protobuf tags from a buffered file reader and seeks past
/// unrelated fields (such as field 7 `graph`), decoding only field 14
/// (`metadata_props`).
pub fn read_model_metadata_props(path: &Path) -> Result<Vec<(String, String)>, LoaderError> {
    read_model_metadata_props_filtered(path, None)
}

/// Stream-scan an ONNX `ModelProto` file and return only `metadata_props`
/// entries whose key starts with `key_prefix`.
pub fn read_model_metadata_props_with_prefix(
    path: &Path,
    key_prefix: &str,
) -> Result<Vec<(String, String)>, LoaderError> {
    read_model_metadata_props_filtered(path, Some(key_prefix))
}

fn read_model_metadata_props_filtered(
    path: &Path,
    key_prefix: Option<&str>,
) -> Result<Vec<(String, String)>, LoaderError> {
    use prost::Message as _;
    use std::io::{BufReader, Read, Seek, SeekFrom};

    const MAX_METADATA_ENTRY_BYTES: u64 = 16 * 1024 * 1024;
    const MAX_METADATA_TOTAL_BYTES: u64 = 32 * 1024 * 1024;
    const MAX_METADATA_ENTRIES: usize = 65_536;

    let file = std::fs::File::open(path).map_err(|source| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| LoaderError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    let mut reader = BufReader::new(file);

    let io_err = |source: std::io::Error| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    };
    let parse_err = |msg: String| LoaderError::ProtobufParse(format!("{}: {msg}", path.display()));

    let read_varint = |r: &mut BufReader<std::fs::File>| -> Result<Option<u64>, LoaderError> {
        let mut value = 0u64;
        let mut shift = 0u32;
        let mut byte = [0u8; 1];
        for i in 0..10 {
            match r.read(&mut byte).map_err(io_err)? {
                0 => {
                    if i == 0 {
                        return Ok(None);
                    }
                    return Err(parse_err("unexpected EOF while decoding varint".into()));
                }
                _ => {
                    let b = byte[0];
                    value |= u64::from(b & 0x7f) << shift;
                    if (b & 0x80) == 0 {
                        return Ok(Some(value));
                    }
                    shift += 7;
                }
            }
        }
        Err(parse_err("varint exceeded 10 bytes".into()))
    };

    let skip_bytes = |r: &mut BufReader<std::fs::File>, len: u64| -> Result<(), LoaderError> {
        let pos = r.stream_position().map_err(io_err)?;
        let target = pos
            .checked_add(len)
            .filter(|&end| end <= file_len)
            .ok_or_else(|| {
                parse_err(format!(
                    "truncated length-delimited field (offset {pos}, len {len}, file size {file_len})"
                ))
            })?;
        r.seek(SeekFrom::Start(target)).map_err(io_err)?;
        Ok(())
    };

    let mut props = Vec::new();
    let mut total_metadata_bytes: u64 = 0;
    let mut seen_metadata_entries: usize = 0;
    while let Some(key) = read_varint(&mut reader)? {
        let wire_type = (key & 0x7) as u8;
        let field_number = key >> 3;
        if field_number == 0 {
            return Err(parse_err("invalid protobuf field number 0".into()));
        }
        match wire_type {
            0 => {
                // Varint
                if read_varint(&mut reader)?.is_none() {
                    return Err(parse_err("unexpected EOF in varint field".into()));
                }
            }
            1 => skip_bytes(&mut reader, 8)?,
            2 => {
                let len = read_varint(&mut reader)?
                    .ok_or_else(|| parse_err("unexpected EOF in length prefix".into()))?;
                if field_number == 14 {
                    if seen_metadata_entries >= MAX_METADATA_ENTRIES {
                        return Err(parse_err(format!(
                            "metadata_props exceeds maximum entry count {MAX_METADATA_ENTRIES}"
                        )));
                    }
                    if len > MAX_METADATA_ENTRY_BYTES {
                        return Err(parse_err(format!(
                            "metadata_props entry size {len} exceeds {MAX_METADATA_ENTRY_BYTES} bytes"
                        )));
                    }
                    let next_total = total_metadata_bytes.checked_add(len).ok_or_else(|| {
                        parse_err(format!(
                            "metadata_props total size exceeds {MAX_METADATA_TOTAL_BYTES} bytes"
                        ))
                    })?;
                    if next_total > MAX_METADATA_TOTAL_BYTES {
                        return Err(parse_err(format!(
                            "metadata_props total size {next_total} exceeds {MAX_METADATA_TOTAL_BYTES} bytes"
                        )));
                    }
                    let pos = reader.stream_position().map_err(io_err)?;
                    if pos.checked_add(len).is_none_or(|end| end > file_len) {
                        return Err(parse_err(format!(
                            "truncated metadata_props entry (expected {len} bytes, {} remaining)",
                            file_len.saturating_sub(pos)
                        )));
                    }
                    total_metadata_bytes = next_total;
                    let mut entry_bytes = vec![0u8; len as usize];
                    reader.read_exact(&mut entry_bytes).map_err(io_err)?;
                    seen_metadata_entries += 1;
                    let entry = proto::onnx::StringStringEntryProto::decode(entry_bytes.as_slice())
                        .map_err(|e| parse_err(e.to_string()))?;
                    if key_prefix.is_none_or(|prefix| entry.key.starts_with(prefix)) {
                        props.push((entry.key, entry.value));
                    }
                } else {
                    skip_bytes(&mut reader, len)?;
                }
            }
            5 => skip_bytes(&mut reader, 4)?,
            other => {
                return Err(parse_err(format!(
                    "unsupported protobuf wire type {other} on field {field_number}"
                )));
            }
        }
    }
    Ok(props)
}

fn validate_proto(model: &proto::onnx::ModelProto) -> Result<(), LoaderError> {
    let mut span = trace_span("load.validate_model_proto", "load");
    validate_model_proto(model)?;
    if let Some(span) = span.as_mut() {
        span.set_args(
            Args::new()
                .with("graph_count", if model.graph.is_some() { 1_u64 } else { 0 })
                .with("metadata_props", model.metadata_props.len() as u64),
        );
    }
    Ok(())
}

fn build_graph(
    model: &proto::onnx::ModelProto,
    function_loading: FunctionLoading<'_>,
    limits: &crate::OnnxLoadLimits,
) -> Result<BuiltGraph, LoaderError> {
    let mut span = trace_span("load.build_graph", "load");
    let built = graph_builder::build_graph(model, function_loading, limits)?;
    if let Some(span) = span.as_mut() {
        span.set_args(
            Args::new()
                .with("nodes", built.graph.num_nodes() as u64)
                .with("values", built.graph.values().len() as u64)
                .with("inputs", built.graph.inputs().len() as u64)
                .with("outputs", built.graph.outputs().len() as u64)
                .with("initializers", built.graph.initializers().len() as u64),
        );
    }
    Ok(built)
}

fn load_weights(
    model: &proto::onnx::ModelProto,
    model_dir: &Path,
    name_map: &std::collections::HashMap<String, onnx_runtime_ir::ValueId>,
    limits: &crate::OnnxLoadLimits,
) -> Result<WeightStore, LoaderError> {
    let mut span = trace_span("load.external_weights", "load");
    let store = weights::load_weights(model, model_dir, name_map, limits)?;
    if let Some(span) = span.as_mut() {
        let mut unresolved_count = 0_u64;
        let mut inline_count = 0_u64;
        let mut inline_bytes = 0_u64;
        let mut external_count = 0_u64;
        let mut external_bytes = 0_u64;
        for weight in store.weights.values() {
            match weight {
                WeightRef::Unresolved { .. } => {
                    unresolved_count += 1;
                }
                WeightRef::Inline(tensor) => {
                    inline_count += 1;
                    inline_bytes += tensor.data.len() as u64;
                }
                WeightRef::External { length, .. } => {
                    external_count += 1;
                    external_bytes += *length as u64;
                }
            }
        }
        span.set_args(
            Args::new()
                .with("initializers", store.weights.len() as u64)
                .with("unresolved_initializers", unresolved_count)
                .with("inline_initializers", inline_count)
                .with("inline_bytes", inline_bytes)
                .with("external_initializers", external_count)
                .with("external_bytes", external_bytes)
                .with("model_dir", model_dir.display().to_string()),
        );
    }
    Ok(store)
}

fn attach_weights(graph: &mut Graph, store: &WeightStore) {
    // Copy descriptors into the graph; the store's mmaps stay alive via Arc.
    for (&value_id, weight) in &store.weights {
        graph.set_initializer(value_id, weight.clone());
    }
}

fn validate_ir(graph: &Graph) -> Result<(), LoaderError> {
    // Structural IR validation runs here — *after* initializers are attached —
    // rather than inside `graph_builder::build_graph`. A top-level initializer
    // is only recorded in `graph.initializers` by the weight-loading path above,
    // so validating earlier would mis-flag a legal initializer that is also a
    // graph output (constant pass-through) or a pre-IR-4 graph input that is
    // also an initializer as a producer-less `MissingProducer`. Validating the
    // fully-assembled graph recognizes those values as initializer sources.
    let mut span = trace_span("load.validate_graph", "load");
    graph
        .validate()
        .map_err(|errors| LoaderError::GraphBuild(format!("{errors:?}")))?;
    if let Some(span) = span.as_mut() {
        span.set_args(
            Args::new()
                .with("nodes", graph.num_nodes() as u64)
                .with("values", graph.values().len() as u64)
                .with("initializers", graph.initializers().len() as u64),
        );
    }
    Ok(())
}

fn validate_loaded_model(graph: &Graph) -> Result<(), LoaderError> {
    // Check structure before inference, once initializer-backed values are sourced.
    let mut span = trace_span("load.validate_model", "load");
    validate_model_structure(graph, EinsumValidationPolicy::NativeRuntime)?;
    if let Some(span) = span.as_mut() {
        span.set_args(Args::new().with("nodes", graph.num_nodes() as u64));
    }
    Ok(())
}

fn infer_shapes(graph: &mut Graph) -> Result<(), LoaderError> {
    // Static/symbolic shape inference (the loader owns this seam). Run the
    // extensible per-op registry over the fully-built graph — inputs,
    // initializers, and node outputs — to populate every value's shape and
    // dtype. `Permissive`: prefer the more specific dim on a benign
    // disagreement and keep going, and reconcile graph outputs with their
    // declared shapes rather than clobbering them. Values that stay symbolic
    // (genuinely data-dependent extents) are left for the session's JIT
    // fallback to resolve at run time.
    let registry = InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    let mut span = trace_span("load.shape_inference", "load");
    registry.infer_graph(graph, &opset_imports, MergePolicy::Permissive)?;
    if let Some(span) = span.as_mut() {
        span.set_args(
            Args::new()
                .with("nodes", graph.num_nodes() as u64)
                .with("values", graph.values().len() as u64)
                .with("opset_domains", graph.opset_imports().len() as u64),
        );
    }
    Ok(())
}

/// Fail-fast, load-time validation of everything statically knowable to be
/// illegal or unsupported (RULES #1: fail at *load*, never via a silent
/// sentinel at run time).
///
/// The same structural validator is wired into **both** load paths — the
/// disk/bytes loader ([`build_from_bytes_with_weights`]) and the session's
/// programmatic entry ([`onnx_runtime_session`]'s `from_parts`/`from_graph`) —
/// so the checks cannot drift between the two. Official validation uses the
/// schema dtype table; standalone execution uses the explicit native dtype
/// policy without changing graph or node opsets. It runs, in order:
///
/// Protobuf-only invariants (`ir_version`, raw SSA names, `ref_attr_name`,
/// subgraph shadows, and output names) run earlier in
/// [`validate_model_proto`], before graph construction coalesces names or drops
/// protobuf-only fields. This IR-level phase then runs:
///
/// 1. [`validate_opset_imports`] — every node's domain must declare an opset;
///    FP8 tensor-valued `Constant` attributes must meet their schema version.
/// 2. [`validate_einsum_nodes`] — resolve `Einsum-12`/`Einsum-28` from the
///    imported opset and validate every statically known equation/type/shape.
/// 3. [`validate_topk_nodes`] — check the BF16 TopK schema revision where X's
///    dtype is known.
/// 4. [`validate_split_to_sequence_nodes`] — enforce the v24 bfloat16 type
///    boundary before the executor's sequence-op routing bypasses EP claims.
/// 5. [`validate_no_control_flow`] — allow the implemented subgraph-bearing ops
///    (`If`/`Loop`/`Scan`) and reject any other op carrying a `GraphProto`
///    attribute the executor cannot run.
/// 6. [`validate_no_dangling_refs`] — every consumed tensor must be sourced
///    (graph input, initializer, or an upstream node output).
/// 7. [`validate_no_initializer_producer`] — an initializer must be a constant
///    source; reject any initializer value that is also a node output (shares a
///    `ValueId` with a producer), which the IR structural check does not cover.
/// 9. [`validate_compress_dtypes`] — check the versioned data/output dtype set
///    for Compress, including the BF16 boundary at opset 28.
///
/// Each rejection names the offending node/op/tensor and explains what is
/// expected. No sentinel defaults, no silent skips.
///
/// Structural invariants that the IR builder already enforces via
/// [`onnx_runtime_ir::Graph::validate`] at build time — duplicate output
/// names, dangling value ids, producer/consumer link consistency, and data
/// dependency cycles — are intentionally *not* re-checked here to avoid drift;
/// this function adds the checks that path does not cover.
pub fn validate_model(graph: &Graph) -> Result<(), LoaderError> {
    validate_model_structure(graph, EinsumValidationPolicy::OfficialSchema)?;
    validate_shape_only_types(graph, graph.opset_imports().get("").copied())
}

/// Validate a graph for standalone native execution.
///
/// The graph and each node's resolved opset remain unchanged. Only executable
/// dtype extensions whose operator semantics are unchanged may differ from
/// [`validate_model`]'s official schema boundary.
pub fn validate_model_for_native_execution(graph: &Graph) -> Result<(), LoaderError> {
    validate_model_structure(graph, EinsumValidationPolicy::NativeRuntime)?;
    validate_shape_only_types(graph, graph.opset_imports().get("").copied())
}

#[derive(Clone, Copy)]
enum EinsumValidationPolicy {
    OfficialSchema,
    NativeRuntime,
}

fn validate_model_structure(
    graph: &Graph,
    einsum_policy: EinsumValidationPolicy,
) -> Result<(), LoaderError> {
    validate_opset_imports(graph)?;
    validate_einsum_nodes_with_policy(graph, einsum_policy)?;
    validate_topk_nodes(graph)?;
    validate_split_to_sequence_nodes(graph)?;
    validate_no_control_flow(graph)?;
    validate_no_dangling_refs(graph)?;
    validate_no_initializer_producer(graph)?;
    validate_compress_dtypes(graph)?;
    Ok(())
}

fn validate_compress_dtypes(graph: &Graph) -> Result<(), LoaderError> {
    use onnx_runtime_ir::DataType;

    fn check_graph(graph: &Graph, model_opset: Option<u64>) -> Result<(), LoaderError> {
        for (_, node) in graph.nodes().iter() {
            if !node.is_default_domain() || node.op_type != "Compress" {
                continue;
            }
            let schema = match node.local_opset().or(model_opset) {
                Some(opset @ 9..=10) => (9, opset),
                Some(opset @ 11..=27) => (11, opset),
                Some(opset @ 28..) => (28, opset),
                // Missing imports and opsets predating the operator are handled
                // by the import validator and kernel registry, respectively.
                _ => continue,
            };
            let data = node.inputs().first().copied().flatten();
            let output = node.outputs().first().copied().flatten();
            for (port, id) in [("input", data), ("output", output)] {
                let Some(id) = id.filter(|&id| graph.value_type_is_known(id)) else {
                    continue;
                };
                let dtype = graph.value(id).dtype();
                // Compress-9/11 use all_tensor_types(); Compress-28 uses
                // all_tensor_types_ir4(), which adds only BF16.
                let allowed = match dtype {
                    DataType::Float16
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Uint8
                    | DataType::Uint16
                    | DataType::Uint32
                    | DataType::Uint64
                    | DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::Bool
                    | DataType::String
                    | DataType::Complex64
                    | DataType::Complex128 => true,
                    DataType::BFloat16 => schema.0 == 28,
                    _ => false,
                };
                if !allowed {
                    return Err(LoaderError::InvalidCompressDtype {
                        node: node_label(node),
                        port,
                        dtype,
                        schema: schema.0,
                        opset: schema.1,
                    });
                }
            }
        }
        for subgraph in graph.subgraphs().values() {
            check_graph(subgraph, model_opset)?;
        }
        Ok(())
    }

    check_graph(graph, graph.opset_imports().get("").copied())
}

fn validate_shape_only_types(
    graph: &Graph,
    imported_opset: Option<u64>,
) -> Result<(), LoaderError> {
    use onnx_runtime_ir::DataType;

    for node in graph
        .nodes()
        .values()
        .filter(|node| node.is_default_domain())
    {
        // Pinned ONNX 622adf94: only Reshape has a separate IR9 schema.
        let ir9_since = match node.op_type.as_str() {
            "Reshape" => 19,
            "Flatten" | "Squeeze" | "Unsqueeze" => 21,
            _ => continue,
        };
        let Some(opset) = node.local_opset().or(imported_opset) else {
            continue; // Structural admission reports missing imports.
        };
        // Both data input and output bind schema type T. Check either side
        // even if the other lacks type metadata; the shape/axes input is not T.
        for (slot, id) in [
            ("input", node.inputs().first().copied().flatten()),
            ("output", node.outputs().first().copied().flatten()),
        ] {
            let Some(dtype) = id
                .and_then(|id| graph.try_value(id))
                .and_then(|v| v.tensor_dtype())
            else {
                continue;
            };
            let since = match dtype {
                DataType::Float8E4M3FN
                | DataType::Float8E4M3FNUZ
                | DataType::Float8E5M2
                | DataType::Float8E5M2FNUZ => ir9_since,
                DataType::Int4 | DataType::Uint4 => 21,
                DataType::Float4E2M1 => 23,
                DataType::Float8E8M0 => 24,
                DataType::Int2 | DataType::Uint2 => 25,
                _ => continue,
            };
            if opset < since {
                return Err(LoaderError::InvalidShapeOnlyDtype {
                    node: node_label(node),
                    op: node.op_type.clone(),
                    slot,
                    dtype,
                    opset,
                    since,
                });
            }
        }
    }
    for subgraph in graph.subgraphs().values() {
        validate_shape_only_types(subgraph, imported_opset)?;
    }
    Ok(())
}

fn validate_topk_nodes(graph: &Graph) -> Result<(), LoaderError> {
    fn check(graph: &Graph, default_opset: Option<u64>) -> Result<(), LoaderError> {
        let default_opset = graph.opset_imports().get("").copied().or(default_opset);
        for (_, node) in graph.nodes().iter() {
            if let Some(opset) = node.local_opset().or(default_opset)
                && let Some(input) = node.inputs().first().copied().flatten()
                && let Some(value) = graph.values().get(input)
            {
                onnx_runtime_ir::topk::validate_bfloat16_opset(node, opset, value.dtype())
                    .map_err(|detail| LoaderError::InvalidTopK {
                        node: node_label(node),
                        detail,
                    })?;
            }
        }
        for subgraph in graph.subgraphs().values() {
            check(subgraph, default_opset)?;
        }
        Ok(())
    }

    check(graph, None)
}

/// Validate the versioned tensor-type constraint for default-domain
/// `SplitToSequence`.
pub fn validate_split_to_sequence_nodes(graph: &Graph) -> Result<(), LoaderError> {
    use onnx_runtime_ir::DataType;

    fn dtype_through_identity(graph: &Graph, mut value: onnx_runtime_ir::ValueId) -> DataType {
        let mut visited = std::collections::HashSet::new();
        loop {
            let value_info = graph.value(value);
            if value_info.dtype() != DataType::Undefined {
                return value_info.dtype();
            }
            if !visited.insert(value) {
                return DataType::Undefined;
            }
            let Some(producer) = value_info.producer().map(|id| graph.node(id)) else {
                return DataType::Undefined;
            };
            if !producer.is_default_domain()
                || producer.op_type != "Identity"
                || !producer.overload.is_empty()
                || producer.outputs() != [Some(value)]
            {
                return DataType::Undefined;
            }
            let Some(input) = producer.inputs().first().copied().flatten() else {
                return DataType::Undefined;
            };
            value = input;
        }
    }

    fn admitted(dtype: DataType, opset: u64) -> bool {
        matches!(
            dtype,
            DataType::Float32
                | DataType::Uint8
                | DataType::Int8
                | DataType::Uint16
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::String
                | DataType::Bool
                | DataType::Float16
                | DataType::Float64
                | DataType::Uint32
                | DataType::Uint64
                | DataType::Complex64
                | DataType::Complex128
        ) || (dtype == DataType::BFloat16 && opset >= 24)
    }

    fn check_graph(
        graph: &Graph,
        imports: &std::collections::HashMap<String, u64>,
    ) -> Result<(), LoaderError> {
        for (_, node) in graph.nodes().iter() {
            if !node.is_default_domain() || node.op_type != "SplitToSequence" {
                continue;
            }
            let opset = node
                .local_opset()
                .or_else(|| imports.get("").copied())
                .unwrap_or(1);
            if opset < 11 {
                return Err(LoaderError::InvalidSplitToSequence {
                    node: node_label(node),
                    detail: format!(
                        "opset {opset} predates SplitToSequence; import ai.onnx opset 11 or newer"
                    ),
                });
            }
            let Some(input_id) = node.inputs().first().copied().flatten() else {
                continue;
            };
            let dtype = dtype_through_identity(graph, input_id);
            if dtype == DataType::Undefined {
                continue;
            }
            if !admitted(dtype, opset) {
                let requirement = if dtype == DataType::BFloat16 {
                    "bfloat16 requires opset 24 or newer"
                } else {
                    "SplitToSequence-24 admits only the classic IR4 tensor types plus bfloat16; newer float and packed integer types are not legal"
                };
                return Err(LoaderError::InvalidSplitToSequence {
                    node: node_label(node),
                    detail: format!(
                        "input dtype {dtype:?} is unsupported at opset {opset}; {requirement}"
                    ),
                });
            }
        }
        for subgraph in graph.subgraphs().values() {
            check_graph(subgraph, imports)?;
        }
        Ok(())
    }

    check_graph(graph, graph.opset_imports())
}

/// Resolve and validate every default-domain `Einsum` against the model's
/// effective imported opset before shape inference or placement.
pub fn validate_einsum_nodes(graph: &Graph) -> Result<(), LoaderError> {
    validate_einsum_nodes_with_policy(graph, EinsumValidationPolicy::OfficialSchema)
}

fn validate_einsum_nodes_with_policy(
    graph: &Graph,
    policy: EinsumValidationPolicy,
) -> Result<(), LoaderError> {
    use onnx_runtime_ir::{Attribute, EinsumInput, EinsumPlan, EinsumSchema, EinsumShapePlan};

    fn check_graph(
        graph: &Graph,
        imports: &std::collections::HashMap<String, u64>,
        policy: EinsumValidationPolicy,
    ) -> Result<(), LoaderError> {
        for (_, node) in graph.nodes().iter() {
            if !node.is_default_domain() || node.op_type != "Einsum" {
                continue;
            }
            let imported_opset = node
                .local_opset()
                .or_else(|| imports.get("").copied())
                .unwrap_or(1);
            let equation = match node.attr("equation") {
                Some(Attribute::String(bytes)) => {
                    std::str::from_utf8(bytes).map_err(|error| LoaderError::InvalidEinsum {
                        node: node_label(node),
                        detail: format!(
                            "attribute `equation` is not valid UTF-8 at byte offset {}",
                            error.valid_up_to()
                        ),
                    })?
                }
                _ => {
                    return Err(LoaderError::InvalidEinsum {
                        node: node_label(node),
                        detail: "missing required STRING attribute `equation`".to_string(),
                    });
                }
            };
            if node.outputs().len() != 1 {
                return Err(LoaderError::InvalidEinsum {
                    node: node_label(node),
                    detail: format!(
                        "equation `{equation}` requires exactly 1 output, but the node declares {} outputs",
                        node.outputs().len()
                    ),
                });
            }
            let Some(output_id) = node.outputs()[0] else {
                return Err(LoaderError::InvalidEinsum {
                    node: node_label(node),
                    detail: format!(
                        "equation `{equation}` requires output slot 0 to be present, but it is omitted"
                    ),
                });
            };
            let output = graph.values().get(output_id).ok_or_else(|| LoaderError::InvalidEinsum {
                node: node_label(node),
                detail: format!(
                    "equation `{equation}` declares 1 output, but output #0 references missing value {output_id:?}"
                ),
            })?;
            if output.name.as_deref().is_none_or(str::is_empty) {
                return Err(LoaderError::InvalidEinsum {
                    node: node_label(node),
                    detail: format!(
                        "equation `{equation}` declares 1 output, but required output #0 has an empty or omitted name"
                    ),
                });
            }
            let mut metadata = Vec::with_capacity(node.inputs().len());
            for (input, slot) in node.inputs().iter().enumerate() {
                let value_id = slot.ok_or_else(|| LoaderError::InvalidEinsum {
                    node: node_label(node),
                    detail: format!("input #{input} is omitted from a variadic required operand"),
                })?;
                let value =
                    graph
                        .values()
                        .get(value_id)
                        .ok_or_else(|| LoaderError::InvalidEinsum {
                            node: node_label(node),
                            detail: format!("input #{input} references missing value {value_id:?}"),
                        })?;
                metadata.push(EinsumInput::from_optional(
                    graph.value_type_is_known(value_id).then_some(value.dtype()),
                    graph
                        .value_shape_is_known(value_id)
                        .then_some(value.shape()),
                ));
            }
            let planned = match policy {
                EinsumValidationPolicy::OfficialSchema => {
                    EinsumPlan::build_for_opset(equation, &metadata, imported_opset)
                }
                EinsumValidationPolicy::NativeRuntime => {
                    EinsumPlan::build_for_native_opset(equation, &metadata, imported_opset)
                }
            };
            let plan = match planned {
                Ok(plan) => Some(plan),
                Err(error) if error.is_incomplete_metadata() => {
                    if let Some(shapes) = metadata
                        .iter()
                        .map(|input| input.shape())
                        .collect::<Option<Vec<_>>>()
                    {
                        EinsumShapePlan::build_for_opset(equation, &shapes, imported_opset)
                            .map_err(|error| LoaderError::InvalidEinsum {
                                node: node_label(node),
                                detail: error.to_string(),
                            })?;
                    }
                    None
                }
                Err(error) => {
                    return Err(LoaderError::InvalidEinsum {
                        node: node_label(node),
                        detail: error.to_string(),
                    });
                }
            };
            if graph.value_type_is_known(output_id) {
                let schema = EinsumSchema::resolve(imported_opset).map_err(|error| {
                    LoaderError::InvalidEinsum {
                        node: node_label(node),
                        detail: error.to_string(),
                    }
                })?;
                let output_dtype_supported = match policy {
                    EinsumValidationPolicy::OfficialSchema => schema.supports_dtype(output.dtype()),
                    EinsumValidationPolicy::NativeRuntime => {
                        schema.supports_native_dtype(output.dtype())
                    }
                };
                if !output_dtype_supported {
                    return Err(LoaderError::InvalidEinsum {
                        node: node_label(node),
                        detail: format!(
                            "output dtype {:?} is not admitted by {schema}; cast the output and \
                             every operand to one homogeneous schema-supported dtype",
                            output.dtype()
                        ),
                    });
                }
                let input_dtype = plan
                    .as_ref()
                    .map(EinsumPlan::dtype)
                    .or_else(|| metadata.iter().find_map(|input| input.dtype()));
                if let Some(input_dtype) = input_dtype
                    && output.dtype() != input_dtype
                {
                    return Err(LoaderError::InvalidEinsum {
                        node: node_label(node),
                        detail: format!(
                            "output dtype {:?} does not match known homogeneous input dtype {:?}",
                            output.dtype(),
                            input_dtype
                        ),
                    });
                }
            }
        }
        for subgraph in graph.subgraphs().values() {
            check_graph(subgraph, imports, policy)?;
        }
        Ok(())
    }

    check_graph(graph, graph.opset_imports(), policy)
}

/// Validate ONNX model metadata and protobuf-level graph invariants before
/// graph construction and execution lowering.
///
/// This runs before graph construction, ensuring invalid names cannot be
/// coalesced into a single IR value and attribute references cannot be dropped.
pub fn validate_model_proto(model: &proto::onnx::ModelProto) -> Result<(), LoaderError> {
    use std::collections::HashSet;

    use proto::onnx::GraphProto;

    // Lower sanity bound only: `ir_version` is a required ONNX field and IR
    // versions start at 1, so reject an absent (0) or negative version.
    if model.ir_version < 1 {
        return Err(LoaderError::InvalidIrVersion {
            ir_version: model.ir_version,
        });
    }
    // No upper bound. Per the maintainer directive, new ONNX IR versions are
    // effectively always backward-compatible (they add fields/metadata rather
    // than breaking existing model semantics), so gating on a version ceiling
    // only produces false-positive rejections of otherwise-valid newer models.
    // If a genuinely unsupported construct ever ships, gate on that specific
    // FEATURE at load time — never on the IR version number.
    if model.ir_version >= 3 && model.opset_import.is_empty() {
        return Err(LoaderError::MissingModelOpsetImport {
            ir_version: model.ir_version,
        });
    }

    fn node_description(node: &proto::onnx::NodeProto, index: usize) -> String {
        if node.name.is_empty() {
            format!("<unnamed node #{index}>")
        } else {
            format!("{:?}", node.name)
        }
    }

    fn check_graph(graph: &GraphProto) -> Result<(), LoaderError> {
        let mut producers = std::collections::HashMap::new();
        for input in &graph.input {
            if !input.name.is_empty() {
                producers.insert(input.name.clone(), "graph input".to_string());
            }
        }
        for (index, node) in graph.node.iter().enumerate() {
            let node_description = node_description(node, index);
            for output in &node.output {
                if output.is_empty() {
                    continue;
                }
                let producer = format!("output of {node_description}");
                if let Some(first) = producers.insert(output.clone(), producer.clone()) {
                    return Err(LoaderError::DuplicateValueProducer {
                        tensor: output.clone(),
                        first,
                        second: producer,
                    });
                }
            }
            for attribute in &node.attribute {
                if !attribute.ref_attr_name.is_empty() {
                    return Err(LoaderError::RefAttributeOutsideFunction {
                        op_type: node.op_type.clone(),
                        node: node_description.clone(),
                        domain: display_domain(&node.domain),
                        attr: attribute.name.clone(),
                        ref_attr_name: attribute.ref_attr_name.clone(),
                    });
                }
            }
        }

        let sources: HashSet<&str> = graph
            .input
            .iter()
            .map(|input| input.name.as_str())
            .chain(
                graph
                    .initializer
                    .iter()
                    .map(|initializer| initializer.name.as_str()),
            )
            .chain(
                graph
                    .node
                    .iter()
                    .flat_map(|node| node.output.iter().map(String::as_str)),
            )
            .collect();
        for output in &graph.output {
            if !output.name.is_empty() && !sources.contains(output.name.as_str()) {
                return Err(LoaderError::GraphOutputMissingProducer {
                    tensor: output.name.clone(),
                });
            }
        }

        let outer_initializers: HashSet<&str> = graph
            .initializer
            .iter()
            .map(|initializer| initializer.name.as_str())
            .collect();
        for node in &graph.node {
            for attribute in &node.attribute {
                let subgraphs = attribute.g.iter().chain(attribute.graphs.iter());
                for subgraph in subgraphs {
                    if let Some(input) = subgraph
                        .input
                        .iter()
                        .find(|input| outer_initializers.contains(input.name.as_str()))
                    {
                        return Err(LoaderError::SubgraphInputShadowsInitializer {
                            tensor: input.name.clone(),
                        });
                    }
                    check_graph(subgraph)?;
                }
            }
        }
        Ok(())
    }

    if let Some(graph) = &model.graph {
        check_graph(graph)?;
    }
    Ok(())
}

/// Human-readable node label for diagnostics: the quoted ONNX node name, or a
/// synthetic `<unnamed node #id>` when the model left it blank.
fn node_label(node: &onnx_runtime_ir::Node) -> String {
    if node.name.is_empty() {
        format!("<unnamed node #{}>", node.id().0)
    } else {
        format!("{:?}", node.name)
    }
}

/// Canonical display domain for a node (`""` renders as `ai.onnx`).
fn display_domain(domain: &str) -> String {
    if domain.is_empty() {
        "ai.onnx".to_string()
    } else {
        domain.to_string()
    }
}

/// Reject subgraph-bearing (control-flow) ops the runtime cannot execute.
///
/// The CPU executor implements the three standard subgraph-bearing control-flow
/// ops — `If`, `Loop`, and `Scan` (default `ai.onnx` domain) — by recursively
/// executing their nested [`onnx_runtime_ir::Attribute::Graph`]/`Graphs` bodies.
/// Any *other* op that smuggles a subgraph attribute (a control-flow construct
/// this runtime does not implement, or a custom op hiding a nested graph) is
/// still rejected fast: the executor has no path to run it, so a silent skip or
/// a late panic would be worse than a clear load-time error.
///
/// The check descends into every nested subgraph as well, so an unimplemented
/// control-flow op buried inside an `If`/`Loop`/`Scan` body is caught at load
/// rather than surfacing only when that branch/iteration executes.
pub fn validate_no_control_flow(graph: &Graph) -> Result<(), LoaderError> {
    use onnx_runtime_ir::Attribute;

    /// The standard subgraph-bearing ops the CPU executor can run recursively.
    ///
    /// Operates on loaded IR, where the default domain is canonically `""`.
    fn is_implemented_control_flow(node: &onnx_runtime_ir::Node) -> bool {
        node.is_default_domain() && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
    }

    fn check_graph(graph: &Graph) -> Result<(), LoaderError> {
        for (_, node) in graph.nodes().iter() {
            // Report attributes in a deterministic order for stable diagnostics.
            let mut subgraph_attrs: Vec<&String> = node
                .attributes
                .iter()
                .filter(|(_, v)| matches!(v, Attribute::Graph(_) | Attribute::Graphs(_)))
                .map(|(k, _)| k)
                .collect();
            subgraph_attrs.sort();
            if let Some(attr) = subgraph_attrs.first() {
                // A subgraph body is fine when its owner is an implemented
                // control-flow op; otherwise fail fast.
                if !is_implemented_control_flow(node) {
                    return Err(LoaderError::UnsupportedControlFlow {
                        op_type: node.op_type.clone(),
                        node: node_label(node),
                        domain: display_domain(node.domain()),
                        attr: (*attr).clone(),
                    });
                }
            }
        }
        // Descend into nested bodies so an unimplemented construct inside an
        // implemented op's subgraph is still caught at load time.
        for subgraph in graph.subgraphs().values() {
            check_graph(subgraph)?;
        }
        Ok(())
    }

    check_graph(graph)
}

/// Reject graphs with a node input that has no source.
///
/// The graph builder materializes an unresolved input name as a fresh named
/// value with no producer (see `graph_builder::get_or_create`); such a value is
/// legal only if it is a graph input or an initializer. Any other producer-less
/// consumed value is a dangling reference — a structurally malformed graph that
/// [`onnx_runtime_ir::Graph::validate`] does not catch (it only requires graph
/// *outputs* to be sourced, not node inputs). We reject it at load, naming the
/// offending node and tensor.
///
/// Must run after initializers are attached to `graph.initializers` so
/// initializer-backed inputs are recognized as sourced.
pub fn validate_no_dangling_refs(graph: &Graph) -> Result<(), LoaderError> {
    use std::collections::HashSet;

    let graph_inputs: HashSet<_> = graph.inputs().iter().copied().collect();

    for (_, node) in graph.nodes().iter() {
        for vid in node.input_values() {
            let Some(value) = graph.values().get(vid) else {
                // A dangling value id is caught by IR-level structural
                // validation; nothing to report here.
                continue;
            };
            let is_sourced = value.producer().is_some()
                || graph_inputs.contains(&vid)
                || graph.is_initializer(vid);
            if !is_sourced {
                let tensor = value
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("<anonymous value #{}>", vid.0));
                return Err(LoaderError::DanglingTensorRef {
                    op_type: node.op_type.clone(),
                    node: node_label(node),
                    domain: display_domain(node.domain()),
                    tensor,
                });
            }
        }
    }
    Ok(())
}

/// Reject graphs where an initializer value is also produced by a node.
///
/// The graph builder maps tensor *names* → [`onnx_runtime_ir::ValueId`] for both
/// node inputs and node outputs (see `graph_builder::get_or_create`). If a node
/// output name collides with an initializer name, the node output reuses the
/// initializer's `ValueId` and `connect_edges` then sets `producer = Some(node)`
/// on that shared value. [`onnx_runtime_ir::Graph::validate`] rejects a *graph
/// input* with a producer but has no equivalent check for an *initializer*, so
/// such a malformed graph passes structural validation.
///
/// This matters for memory-safety: the session's weight-streaming path borrows
/// an initializer's read-only mmap bytes zero-copy. A producer-backed
/// initializer would let a kernel write through that read-only storage
/// (SIGSEGV on external data, aliasing UB inline). The executor already refuses
/// to borrow producer-backed initializers, but rejecting the graph here fails
/// fast and cleanly regardless of the execution path. We name the tensor and
/// the offending producing node.
pub fn validate_no_initializer_producer(graph: &Graph) -> Result<(), LoaderError> {
    for &vid in graph
        .initializers()
        .keys()
        .chain(graph.sparse_initializers().keys())
    {
        let Some(value) = graph.values().get(vid) else {
            continue;
        };
        if let Some(producer) = value.producer() {
            let tensor = value
                .name
                .clone()
                .unwrap_or_else(|| format!("<anonymous value #{}>", vid.0));
            let node = if graph.nodes().contains(producer) {
                node_label(graph.node(producer))
            } else {
                format!("<node #{}>", producer.0)
            };
            return Err(LoaderError::InitializerHasProducer { tensor, node });
        }
    }
    Ok(())
}
///
/// ONNX treats `""` and `"ai.onnx"` as equivalent spellings of the default
/// domain. Model-level imports also govern nodes nested in subgraphs.
pub fn validate_opset_imports(graph: &Graph) -> Result<(), LoaderError> {
    fn validate_graph(
        graph: &Graph,
        imports: &std::collections::HashMap<String, u64>,
    ) -> Result<(), LoaderError> {
        for (_, node) in graph.nodes().iter() {
            // Loaded IR uses canonical domains for both nodes and imports.
            if !imports.contains_key(node.domain()) {
                let domain = if node.domain().is_empty() {
                    "ai.onnx".to_string()
                } else {
                    node.domain().to_owned()
                };
                let node_name = if node.name.is_empty() {
                    format!("<unnamed node #{}>", node.id().0)
                } else {
                    format!("{:?}", node.name)
                };
                return Err(LoaderError::MissingOpsetImport {
                    op_type: node.op_type.clone(),
                    node: node_name,
                    domain,
                });
            }
        }
        for subgraph in graph.subgraphs().values() {
            validate_graph(subgraph, imports)?;
        }
        Ok(())
    }

    validate_graph(graph, graph.opset_imports())?;
    validate_constant_value_opsets(graph)
}

fn validate_constant_value_opset(
    dtype: onnx_runtime_ir::DataType,
    opset: u64,
    label: impl FnOnce() -> String,
) -> Result<(), LoaderError> {
    use onnx_runtime_ir::DataType;
    // Pinned ONNX Constant-19 uses IR9 types; Constant-24 uses IR12.
    let minimum = match dtype {
        DataType::Float8E4M3FN
        | DataType::Float8E4M3FNUZ
        | DataType::Float8E5M2
        | DataType::Float8E5M2FNUZ => 19,
        DataType::Float8E8M0 => 24,
        _ => return Ok(()),
    };
    if opset < minimum {
        return Err(LoaderError::ConstantValueOpset {
            node: label(),
            dtype,
            opset,
            minimum,
        });
    }
    Ok(())
}

fn validate_constant_value_opsets(graph: &Graph) -> Result<(), LoaderError> {
    fn walk(graph: &Graph, opset: u64) -> Result<(), LoaderError> {
        for (_, node) in graph.nodes().iter() {
            if node.op_type == "Constant"
                && node.is_default_domain()
                && let Some(onnx_runtime_ir::Attribute::Tensor(value)) = node.attr("value")
            {
                validate_constant_value_opset(
                    value.dtype,
                    node.local_opset().unwrap_or(opset),
                    || node_label(node),
                )?;
            }
        }
        for subgraph in graph.subgraphs().values() {
            walk(subgraph, opset)?;
        }
        for function in graph.model_functions.values() {
            validate_constant_value_opsets(&function.body)?;
        }
        Ok(())
    }
    walk(graph, graph.opset_imports().get("").copied().unwrap_or(0))
}
