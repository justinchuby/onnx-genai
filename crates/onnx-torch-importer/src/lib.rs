//! # `onnx-torch-importer`
//!
//! Pure, safe Rust importer for PyTorch 2.15 PT2 archives (`.pt2`) directly into
//! [`onnx_runtime_ir::Graph`], [`onnx_runtime_session::InferenceSession`], and
//! [`onnx_genai_metadata::InferenceMetadata`] — with zero Python or `libtorch` runtime
//! dependencies.
//!
//! ## Pipeline
//!
//! 1. **PT2 Archive Reader** ([`archive`]): Opens `.pt2` ZIP containers, detects root prefix,
//!    verifies `archive_format == "pt2"`, respects `byteorder` (`little`/`big`), parses weight
//!    and constant `PayloadConfig` manifests, materializes strided / offset raw tensors, and
//!    fails closed on pickled or custom/opaque payloads.
//! 2. **ExportedProgram Schema** ([`schema`]): Typed `serde::Deserialize` mirror of PyTorch's
//!    `torch/_export/serde/schema.py` (schema v8.x).
//! 3. **Signature & Stateful I/O Analysis** ([`signature`]): Maps parameters, buffers, and tensor
//!    constants to initializers; promotes mutated buffers and mutated parameters to paired
//!    `(state_input, state_output)` graph ports where each `state_input` is **both** a graph
//!    input and an ONNX IR >= 4 overridable initializer (`graph.ir_version = Some(14)`).
//! 4. **ATen / Prims / SymOps Lowering** ([`ops`], [`builder`], [`promotion`]): Lowers
//!    PyTorch operators directly onto ONNX opset 29 (and `pkg.torch.aten` opset 1 with portable
//!    model-local `FunctionProto` fallbacks for matrix decompositions) with PyTorch dtype
//!    promotion semantics, collecting all unsupported ops across the graph in one actionable
//!    diagnostic.
//! 5. **Shape Inference & Optimization**: Runs `onnx-runtime-shape-inference`
//!    (`native_runtime_registry`, `MergePolicy::Permissive`) and optional `ConstantFolding` +
//!    `DeadNodeElimination` via `onnx-runtime-optimizer`.
//! 6. **Stateful Metadata Synthesis** ([`metadata`]): For stateful models (or whenever requested),
//!    emits canonical [`onnx_genai_metadata::InferenceMetadata`] validated through
//!    [`onnx_genai_metadata::parse_metadata_json`].

#![forbid(unsafe_code)]

pub mod archive;
pub mod builder;
pub mod error;
pub mod metadata;
pub mod ops;
pub mod promotion;
pub mod schema;
pub mod signature;

use std::collections::BTreeMap;
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::Arc;

use onnx_genai_metadata::InferenceMetadata;
use onnx_runtime_ir::graph_rewrite::PassContext;
use onnx_runtime_ir::{Graph, TensorData, WeightRef};
use onnx_runtime_loader::{Model, ModelMetadata, WeightStore, write_model};
use onnx_runtime_optimizer::{default_passes, run_passes, standard_fusion_passes};
use onnx_runtime_shape_inference::{InferenceRegistry, MergePolicy};

/// Default ONNX IR version emitted by `onnx-torch-importer` (IR version 14).
pub const DEFAULT_IMPORT_IR_VERSION: i64 = 14;

/// Single target ONNX `ai.onnx` opset version emitted by `onnx-torch-importer` (opset 29).
pub const DEFAULT_IMPORT_OPSET_VERSION: u64 = 29;

pub use archive::{ArchiveInfo, ByteOrder, Pt2Archive};
pub use error::{ImportError, Result, UnsupportedOp};
pub use metadata::StateHint;
pub use signature::{
    PortDescriptor, ProgramSignature, StatePortPair, StateSourceKind, UserOutputSlot,
};

/// Controls when [`ImportedProgram::inference_metadata`] is synthesized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetadataPolicy {
    /// Emit `InferenceMetadata` automatically whenever the imported program has stateful I/O.
    #[default]
    Auto,
    /// Always emit `InferenceMetadata`, even for stateless models.
    Always,
    /// Never emit `InferenceMetadata`.
    Never,
}

/// Configuration options for [`import_pt2`] and [`import_pt2_bytes`].
#[derive(Debug, Clone)]
pub struct ImportOptions {
    /// Specific model name to import from a multi-model `.pt2` archive (`models/<name>.json`).
    /// When `None`, selects the sole model or `"model"`.
    pub model_name: Option<String>,
    /// Run `onnx-runtime-shape-inference` after lowering (default: `true`).
    pub run_shape_inference: bool,
    /// Run `ConstantFolding` + `DeadNodeElimination` (and [`Self::fuse_standard_ops`] when
    /// enabled) after shape inference (default: `true`).
    pub optimize: bool,
    /// When [`Self::optimize`] is `true`, also run `StandardOpFusion` (`RotaryEmbedding`,
    /// `LinearAttention`, `RMSNormalization`, `LayerNormalization`, `Attention`, `Gelu`, `Swish`)
    /// so imported graphs and converted `.onnx` files emit fused opset-29 standard operators
    /// directly (default: `true`).
    pub fuse_standard_ops: bool,
    /// When to synthesize [`InferenceMetadata`] (default: [`MetadataPolicy::Auto`]).
    pub metadata_policy: MetadataPolicy,
    /// Optional ONNX artifact path recorded inside synthesized `InferenceMetadata`
    /// (defaults to `<model_name>.onnx`).
    pub artifact_name: Option<String>,
    /// Optional per-state metadata hints keyed by PyTorch FQN or state port name.
    pub state_hints: BTreeMap<String, StateHint>,
    /// Opt in to zero-copy memory-mapped weight loading for on-disk uncompressed (`STORED`),
    /// little-endian, contiguous, zero-offset `.pt2` entries (`WeightRef::External`).
    ///
    /// Default is `false` so `import_pt2` produces self-contained owned inline weights that remain
    /// valid even if the `.pt2` file is deleted or modified after import. When `true`, callers
    /// must keep the backing `.pt2` file unchanged on disk for the lifetime of the imported
    /// `WeightStore` and any session built from it.
    pub zero_copy_mmap: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            model_name: None,
            run_shape_inference: true,
            optimize: true,
            fuse_standard_ops: true,
            metadata_policy: MetadataPolicy::Auto,
            artifact_name: None,
            state_hints: BTreeMap::new(),
            zero_copy_mmap: false,
        }
    }
}

/// Result of importing a PyTorch `.pt2` archive into ONNX IR.
pub struct ImportedProgram {
    /// Selected model name from `models/<model_name>.json`.
    pub model_name: String,
    /// Lowered, validated ONNX IR graph (IR version 14, opset 29).
    pub graph: Graph,
    /// Weight store associated with `graph` (for session construction and ONNX serialization).
    pub weights: Arc<WeightStore>,
    /// Public user inputs/outputs and stateful I/O summary.
    pub signature: ProgramSignature,
    /// Paired `(state_input, state_output)` ports for mutated buffers, parameters, and user inputs.
    pub stateful_io: Vec<StatePortPair>,
    /// Synthesized, validated `InferenceMetadata` (populated for stateful models or `MetadataPolicy::Always`).
    pub inference_metadata: Option<InferenceMetadata>,
    /// Canonical pretty-printed JSON of `inference_metadata`, when present.
    pub metadata_json: Option<String>,
}

impl ImportedProgram {
    /// Build an [`onnx_runtime_session::SessionBuilder`] bound directly to the imported graph
    /// and weights without writing an intermediate `.onnx` file.
    #[cfg(feature = "session")]
    pub fn into_session_builder(self) -> onnx_runtime_session::SessionBuilder {
        onnx_runtime_session::InferenceSession::builder().model_graph(self.graph, self.weights)
    }

    /// Borrow this imported program as an [`onnx_runtime_loader::Model`] ready for serialization.
    pub fn to_onnx_model(&self) -> Model<'_> {
        let mut meta = ModelMetadata {
            ir_version: self.graph.ir_version.unwrap_or(DEFAULT_IMPORT_IR_VERSION),
            producer_name: "onnx-torch-importer".to_string(),
            producer_version: env!("CARGO_PKG_VERSION").to_string(),
            graph_name: self.model_name.clone(),
            ..ModelMetadata::default()
        };
        if let Some(json) = &self.metadata_json {
            meta.metadata_props
                .push(("onnx_genai.inference_metadata".to_string(), json.clone()));
        }
        Model::new(&self.graph)
            .with_metadata(meta)
            .with_weights(&self.weights)
    }

    /// Serialize the imported graph and weights to an `.onnx` file on disk.
    pub fn write_onnx(&self, path: impl AsRef<Path>) -> Result<()> {
        let model = self.to_onnx_model();
        write_model(&model, path.as_ref()).map_err(|err| ImportError::Encode(format!("{err}")))
    }

    /// Access the initial default tensors attached as ONNX IR >= 4 overridable initializers
    /// on every stateful input port.
    pub fn initial_state_tensors(&self) -> Vec<(&StatePortPair, Option<&Arc<TensorData>>)> {
        self.stateful_io
            .iter()
            .map(|pair| {
                let tensor = self
                    .graph
                    .initializer(pair.input_value)
                    .and_then(|wref| match wref {
                        WeightRef::Inline(td) => Some(td),
                        _ => None,
                    });
                (pair, tensor)
            })
            .collect()
    }
}

/// List all model names (`models/<name>.json`) contained in a `.pt2` file on disk.
pub fn list_pt2_models(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let archive = Pt2Archive::open(path)?;
    Ok(archive.model_names().to_vec())
}

/// List all model names (`models/<name>.json`) contained in an in-memory `.pt2` byte slice.
pub fn list_pt2_models_bytes(bytes: &[u8]) -> Result<Vec<String>> {
    let archive = Pt2Archive::from_bytes(bytes)?;
    Ok(archive.model_names().to_vec())
}

/// Import a `.pt2` archive from disk into ONNX IR (and optional `InferenceMetadata`).
pub fn import_pt2(path: impl AsRef<Path>, options: &ImportOptions) -> Result<ImportedProgram> {
    let path_ref = path.as_ref();
    if options.zero_copy_mmap {
        let mut weights = WeightStore::new();
        weights
            .map_external(path_ref)
            .map_err(|err| ImportError::InvalidArchive {
                reason: format!(
                    "failed to memory-map `.pt2` archive '{}' for zero-copy import: {err}",
                    path_ref.display()
                ),
                suggestion: "Ensure the `.pt2` file exists and is readable on disk, or set `ImportOptions::zero_copy_mmap = false`.".to_string(),
            })?;
        // Parse the ZIP container directly from the exact immutable mmap backing held by
        // `WeightStore`, avoiding any second open or pathname TOCTOU race.
        let retained = weights.retained_external_mappings().next().ok_or_else(|| {
            ImportError::InvalidArchive {
                reason: format!(
                    "WeightStore did not retain an external mapping for '{}'",
                    path_ref.display()
                ),
                suggestion: "Retry with `ImportOptions::zero_copy_mmap = false`.".to_string(),
            }
        })?;
        let mut archive = Pt2Archive::from_mapped_bytes(path_ref, retained.bytes())?;
        return import_from_archive(&mut archive, options, weights, true);
    }
    let mut archive = Pt2Archive::open(path_ref)?;
    import_from_archive(&mut archive, options, WeightStore::new(), false)
}

/// Import a `.pt2` archive from in-memory bytes into ONNX IR (and optional `InferenceMetadata`).
pub fn import_pt2_bytes(bytes: &[u8], options: &ImportOptions) -> Result<ImportedProgram> {
    let mut archive = Pt2Archive::from_bytes(bytes)?;
    import_from_archive(&mut archive, options, WeightStore::new(), false)
}

fn import_from_archive<R: Read + Seek>(
    archive: &mut Pt2Archive<R>,
    options: &ImportOptions,
    weights: WeightStore,
    zero_copy_mmap: bool,
) -> Result<ImportedProgram> {
    let model_name = archive.resolve_model_name(options.model_name.as_deref())?;
    let ep = archive.load_exported_program(&model_name)?;
    let weights_cfg = archive.load_weights_config(&model_name)?;
    let constants_cfg = archive.load_constants_config(&model_name)?;

    let mut graph = Graph::new();
    graph.name = model_name.clone();

    let mut prepared = signature::analyze_and_prepare(
        &mut graph,
        &ep,
        archive,
        &weights_cfg,
        &constants_cfg,
        weights,
        zero_copy_mmap,
    )?;

    {
        let mut builder = builder::IrBuilder::new(&mut graph);
        ops::lower_fx_graph(&mut builder, &mut prepared, &ep.graph_module.graph)?;
        signature::finalize_outputs(
            &mut builder,
            &mut prepared,
            &ep.graph_module.graph.tensor_values,
        )?;
    }
    ops::linalg::reconcile_linalg_functions(&mut graph);

    // Stage 5: Shape inference & device-independent optimization.
    if options.run_shape_inference {
        let registry = InferenceRegistry::native_runtime_registry();
        let opsets = graph.opset_imports().clone();
        registry
            .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
            .map_err(|err| ImportError::ShapeInference(format!("{err}")))?;
    }

    if options.optimize {
        let passes = if options.fuse_standard_ops {
            standard_fusion_passes()
        } else {
            default_passes()
        };
        run_passes(&mut graph, &passes, &PassContext::new())
            .map_err(|err| ImportError::Optimization(format!("{err}")))?;
        // Reconcile model-local FunctionProtos after DCE/optimization so a dead complex linalg
        // call removed by DCE never strips the portable fallback from a surviving real call.
        ops::linalg::reconcile_linalg_functions(&mut graph);
        if options.run_shape_inference {
            let registry = InferenceRegistry::native_runtime_registry();
            let opsets = graph.opset_imports().clone();
            registry
                .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
                .map_err(|err| ImportError::ShapeInference(format!("{err}")))?;
        }
    }

    if let Err(errors) = graph.validate() {
        let joined = errors
            .into_iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(ImportError::GraphValidation(joined));
    }

    // Refresh final shapes/dtypes on signature descriptors after shape inference.
    let mut sig = prepared.signature;
    for port in &mut sig.user_inputs {
        if let Some(v) = graph.try_value(port.value_id) {
            port.dtype = v.dtype();
            port.shape = v.shape().to_vec();
        }
    }
    for port in &mut sig.user_outputs {
        if let Some(v) = graph.try_value(port.value_id) {
            port.dtype = v.dtype();
            port.shape = v.shape().to_vec();
        }
    }
    for pair in &mut sig.state_pairs {
        if let Some(v) = graph.try_value(pair.input_value) {
            pair.dtype = v.dtype();
            pair.shape = v.shape().to_vec();
        }
    }

    // Stage 6: Synthesize InferenceMetadata when stateful or explicitly requested.
    let should_emit_metadata = match options.metadata_policy {
        MetadataPolicy::Always => true,
        MetadataPolicy::Never => false,
        MetadataPolicy::Auto => metadata::has_stateful_io(&sig.state_pairs),
    };

    let (inference_metadata, metadata_json) = if should_emit_metadata {
        let artifact_name = options
            .artifact_name
            .clone()
            .unwrap_or_else(|| format!("{model_name}.onnx"));
        let (meta, json) = metadata::synthesize_inference_metadata(
            &model_name,
            &artifact_name,
            &graph,
            &sig,
            &options.state_hints,
        )?;
        (Some(meta), Some(json))
    } else {
        (None, None)
    };

    let stateful_io = sig.state_pairs.clone();
    Ok(ImportedProgram {
        model_name,
        graph,
        weights: Arc::new(prepared.weights),
        signature: sig,
        stateful_io,
        inference_metadata,
        metadata_json,
    })
}
