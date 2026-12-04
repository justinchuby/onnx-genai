//! Compatibility metadata derivation and ONNX graph inspection.

use super::*;

const MEBIBYTE: u64 = 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum MetadataDevice {
    Cpu,
    Cuda(u32),
}

/// Load and validate embedded `onnx_runtime.*` hints without materializing the
/// model's initializer payloads.
pub(crate) fn load_model_metadata_hints(
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<MetadataHints> {
    let model =
        scan_model_proto(model_path, limits).context("read admitted ONNX metadata hints")?;

    let mut entries = model
        .metadata_props
        .into_iter()
        .map(|entry| onnx_std::HintEntry {
            scope: onnx_std::HintScope::Model,
            source: onnx_std::HintSource::OnnxMetadata,
            key: entry.key,
            value: entry.value,
        })
        .collect::<Vec<_>>();
    if let Some(graph) = model.graph {
        collect_scan_graph_hint_entries(graph, &mut entries);
    }
    Ok(MetadataHints::scan(entries))
}

/// Scan metadata without copying inline payloads. The canonical wire admission
/// runs before the selective prost projection and checks every skipped payload.
fn scan_model_proto(
    path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<ScanModelProto> {
    use prost::Message;
    if onnx_runtime_loader::is_textproto_path(path) {
        let bytes = onnx_runtime_loader::read_model_binary(path, limits)?;
        onnx_runtime_loader::proto::admit_model(&bytes, limits)?;
        return Ok(ScanModelProto::decode(bytes.as_slice())?);
    }
    let file = std::fs::File::open(path)
        .with_context(|| format!("open ONNX metadata '{}'", path.display()))?;
    let requested = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    if requested > limits.binary_bytes.get() {
        return Err(onnx_runtime_loader::LoaderError::LoadLimit {
            limit: "binary_bytes",
            requested,
            maximum: limits.binary_bytes.get(),
        }
        .into());
    }
    // SAFETY: packages are immutable while loaded. Mapping is retained through
    // admission and selective decoding; no payload owner or pointer escapes.
    let bytes = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("map ONNX metadata '{}'", path.display()))?;
    onnx_runtime_loader::proto::admit_model(&bytes, limits)?;
    Ok(ScanModelProto::decode(&bytes[..])?)
}

fn collect_scan_graph_hint_entries(root: ScanGraphProto, entries: &mut Vec<onnx_std::HintEntry>) {
    enum Work {
        Graph {
            graph: ScanGraphProto,
            display_path: String,
            parent_path: Option<onnx_std::NodePath>,
        },
        Node {
            node: ScanNodeProto,
            structural_path: onnx_std::NodePath,
        },
    }

    let mut work = vec![Work::Graph {
        display_path: root.name.clone(),
        parent_path: None,
        graph: root,
    }];
    while let Some(item) = work.pop() {
        match item {
            Work::Graph {
                graph,
                display_path,
                parent_path,
            } => {
                entries.extend(
                    graph
                        .metadata_props
                        .into_iter()
                        .map(|entry| onnx_std::HintEntry {
                            scope: onnx_std::HintScope::Graph {
                                graph_name: display_path.clone(),
                            },
                            source: onnx_std::HintSource::OnnxMetadata,
                            key: entry.key,
                            value: entry.value,
                        }),
                );
                for (index, node) in graph.node.into_iter().enumerate().rev() {
                    let structural_path = match &parent_path {
                        Some(parent_path) => {
                            parent_path.clone().with_node(node.name.clone(), index)
                        }
                        None => onnx_std::NodePath::root_node(node.name.clone(), index),
                    };
                    work.push(Work::Node {
                        node,
                        structural_path,
                    });
                }
            }
            Work::Node {
                node,
                structural_path,
            } => {
                entries.extend(
                    node.metadata_props
                        .into_iter()
                        .map(|entry| onnx_std::HintEntry {
                            scope: onnx_std::HintScope::Node {
                                path: structural_path.clone(),
                            },
                            source: onnx_std::HintSource::OnnxMetadata,
                            key: entry.key,
                            value: entry.value,
                        }),
                );

                let mut subgraphs = Vec::new();
                for (attribute_index, attribute) in node.attribute.into_iter().enumerate() {
                    if let Some(graph) = attribute.g {
                        let path = structural_path.clone().with_attribute(
                            attribute.name.clone(),
                            attribute_index,
                            None,
                        );
                        subgraphs.push((*graph, path));
                    }
                    for (graph_index, graph) in attribute.graphs.into_iter().enumerate() {
                        let path = structural_path.clone().with_attribute(
                            attribute.name.clone(),
                            attribute_index,
                            Some(graph_index),
                        );
                        subgraphs.push((graph, path));
                    }
                }
                for (graph, parent_path) in subgraphs.into_iter().rev() {
                    work.push(Work::Graph {
                        graph,
                        display_path: parent_path.display_name(),
                        parent_path: Some(parent_path),
                    });
                }
            }
        }
    }
}

pub(crate) fn report_metadata_hint_warnings(hints: &MetadataHints) {
    for warning in &hints.warnings {
        match warning {
            MetadataWarning::UnknownKey { node, key } => tracing::warn!(
                location = node,
                key,
                "Ignoring unrecognized ONNX runtime metadata hint"
            ),
            MetadataWarning::InvalidValue {
                node,
                key,
                value,
                expected,
            } => tracing::warn!(
                location = node,
                key,
                value,
                expected,
                "Ignoring malformed ONNX runtime metadata hint"
            ),
            MetadataWarning::ConflictingForce {
                node,
                source_a,
                source_b,
            } => tracing::error!(
                node,
                source_a = ?source_a,
                source_b = ?source_b,
                "Conflicting forced ONNX runtime placement hints"
            ),
        }
    }
}

/// Apply model arena suggestions only while the corresponding programmatic
/// resource limit remains at its default. This preserves the documented source
/// priority: explicit engine configuration wins over embedded model metadata.
pub(crate) fn apply_model_memory_hints(
    config: &mut EngineConfig,
    hints: &MetadataHints,
) -> anyhow::Result<()> {
    let defaults = ResourceLimits::default();
    if config.limits.vram_limit == defaults.vram_limit
        && let Some(mebibytes) = hints.model.arena_gpu_mb
    {
        config.limits.vram_limit =
            ResourceLimit::Bytes(metadata_mebibytes_to_bytes("arena_gpu_mb", mebibytes)?);
    }
    if config.limits.host_ram_limit == defaults.host_ram_limit
        && let Some(mebibytes) = hints.model.arena_cpu_mb
    {
        config.limits.host_ram_limit =
            ResourceLimit::Bytes(metadata_mebibytes_to_bytes("arena_cpu_mb", mebibytes)?);
    }
    Ok(())
}

fn metadata_mebibytes_to_bytes(key: &str, value: i64) -> anyhow::Result<u64> {
    let value = u64::try_from(value).map_err(|_| {
        anyhow::anyhow!("onnx_runtime.memory.{key} must be a non-negative integer, got {value}")
    })?;
    value.checked_mul(MEBIBYTE).ok_or_else(|| {
        anyhow::anyhow!("onnx_runtime.memory.{key} is too large to represent in bytes: {value}")
    })
}

/// Resolve homogeneous model placement into the session's execution-provider
/// selection. The current engine has one provider per decoder session, so mixed
/// forced devices fail actionably instead of silently violating a hard hint.
///
/// Deferred: per-node heterogeneous placement, colocation groups, kernel
/// selection, pin/priority, overlap, and prefetch require planner-level consumer
/// APIs. The validated hints remain available through `Engine::metadata_hints`.
pub(crate) fn apply_model_placement_hints(
    options: &mut SessionOptions,
    hints: &MetadataHints,
    options_are_programmatic: bool,
) -> anyhow::Result<()> {
    let forced = hinted_devices(hints, PlacementStrength::Force)?;
    if forced.len() > 1 {
        anyhow::bail!(
            "ONNX model metadata forces nodes onto multiple devices ({forced:?}), but the decoder session currently supports one execution provider; use a homogeneous placement or remove force"
        );
    }
    let preferred = hinted_devices(hints, PlacementStrength::Prefer)?;
    let (target, forced_target) = if let Some(target) = forced.first().copied() {
        (Some(target), true)
    } else if preferred.len() == 1 {
        (preferred.first().copied(), false)
    } else {
        (None, false)
    };
    let Some(target) = target else {
        return Ok(());
    };

    if options_are_programmatic {
        if session_options_match_device(options, target) {
            return Ok(());
        }
        if forced_target {
            anyhow::bail!(
                "ONNX model metadata forces placement on {}, but programmatic session options select {}; force hints cannot be overridden",
                metadata_device_name(target),
                selected_session_device_name(options)
            );
        }
        return Ok(());
    }

    let selection = match target {
        MetadataDevice::Cpu => onnx_genai_ort::ep_selection("cpu"),
        MetadataDevice::Cuda(index) => {
            let mut selection = onnx_genai_ort::ep_selection("cuda");
            selection
                .options
                .insert("device_id".to_string(), index.to_string());
            selection
        }
    };
    let selected = SessionOptions::with_execution_provider(selection);
    options.execution_providers = selected.execution_providers;
    options.auto_selected = false;
    Ok(())
}

fn hinted_devices(
    hints: &MetadataHints,
    strength: PlacementStrength,
) -> anyhow::Result<std::collections::BTreeSet<MetadataDevice>> {
    let mut devices = std::collections::BTreeSet::new();
    for value in hints
        .nodes
        .values()
        .filter(|node| node.device_strength == Some(strength))
        .filter_map(|node| node.device.as_deref())
    {
        match parse_metadata_device(value) {
            Ok(device) => {
                devices.insert(device);
            }
            Err(error) if strength == PlacementStrength::Prefer => {
                tracing::warn!(
                    device = value,
                    error = %error,
                    "Ignoring unsupported preferred ONNX runtime device"
                );
            }
            Err(error) => return Err(error),
        }
    }
    Ok(devices)
}

fn parse_metadata_device(value: &str) -> anyhow::Result<MetadataDevice> {
    let normalized = value.trim().to_ascii_lowercase();
    if normalized == "cpu" || normalized == "cpu:0" {
        return Ok(MetadataDevice::Cpu);
    }
    if normalized == "gpu" || normalized == "cuda" {
        return Ok(MetadataDevice::Cuda(0));
    }
    if let Some(index) = normalized
        .strip_prefix("gpu:")
        .or_else(|| normalized.strip_prefix("cuda:"))
    {
        return index
            .parse::<u32>()
            .map(MetadataDevice::Cuda)
            .map_err(|_| {
                anyhow::anyhow!(
                    "unsupported onnx_runtime.device value {value:?}; expected cpu, gpu, gpu:<index>, cuda, or cuda:<index>"
                )
            });
    }
    anyhow::bail!(
        "unsupported onnx_runtime.device value {value:?}; this engine currently supports cpu and cuda placement"
    )
}

fn session_options_match_device(options: &SessionOptions, target: MetadataDevice) -> bool {
    options
        .execution_providers
        .iter()
        .any(|provider| match target {
            MetadataDevice::Cpu => provider.caps.is_host(),
            MetadataDevice::Cuda(index) => {
                provider.caps.is_gpu()
                    && provider.caps.is_nvidia()
                    && provider
                        .caps
                        .device_id()
                        .and_then(|value| u32::try_from(value).ok())
                        == Some(index)
            }
        })
}

fn selected_session_device_name(options: &SessionOptions) -> String {
    options
        .execution_providers
        .first()
        .map(|provider| provider.caps.name.clone())
        .unwrap_or_else(|| "no execution provider".to_string())
}

fn metadata_device_name(device: MetadataDevice) -> String {
    match device {
        MetadataDevice::Cpu => "cpu".to_string(),
        MetadataDevice::Cuda(index) => format!("cuda:{index}"),
    }
}

pub(crate) fn default_inference_metadata() -> InferenceMetadata {
    InferenceMetadata::default()
}

/// Like [`genai_config_compat_metadata`], but derives the decoder graph
/// inventory by inspecting the ONNX model file directly (used by the native
/// decoder constructor, which builds metadata before a `Session` exists).
///
/// The native decode loop binds exactly the ports the metadata names, so — like
/// the ORT path — a hybrid SSM/attention decoder must have its KV/state topology
/// read from the graph, not expanded from a uniform layer count. If the graph
/// cannot be inspected, this falls back to pattern-expanded metadata so no
/// currently loading model regresses.
/// Import a legacy `genai_config.json` through the fail-closed importer.
///
/// The runtime accepts a lossy import — refusing to load a package the stock
/// runtime can run would help nobody — but it does not accept a *silent* one.
/// Every key the new contract cannot carry is named in the log, with its reason
/// when one is recorded, so an operator sees exactly which package semantics
/// stopped at the boundary instead of discovering them as behaviour drift.
pub(crate) fn genai_config_compat_metadata_from_model_path(
    genai_config_path: Option<&Path>,
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<Option<InferenceMetadata>> {
    let decoder_graph = decoder_graph_info_from_model_path(model_path, limits)?;
    let kv_native_dtype = decoder_graph.as_ref().and_then(|graph| {
        graph
            .inputs
            .iter()
            .find(|info| crate::decode::is_kv_input(&info.name))
            .map(|info| info.dtype.as_str())
    });
    // Lossy is permitted, silence is not: the report is the whole point.
    let options = onnx_genai_genai_config::ImportOptions { allow_lossy: true };
    let result = match genai_config_path {
        Some(path) => onnx_genai_genai_config::import_from_path(
            path,
            kv_native_dtype,
            decoder_graph.as_ref(),
            options,
        )
        .map(Some),
        None => onnx_genai_genai_config::import_from_dir(
            model_path.parent().unwrap_or_else(|| Path::new(".")),
            kv_native_dtype,
            decoder_graph.as_ref(),
            options,
        ),
    };
    let imported =
        result.map_err(|e| anyhow::anyhow!("Failed to convert genai_config.json: {e}"))?;
    Ok(imported.map(|(metadata, report)| {
        if report.is_lossy() {
            tracing::warn!(
                dropped_keys = report.dropped_keys.len(),
                "genai_config.json import dropped keys the inference metadata contract does not \
                 carry: {}",
                report
                    .dropped_keys
                    .iter()
                    .map(|key| match onnx_genai_genai_config::drop_reason(key) {
                        Some(reason) => format!("{key} ({reason})"),
                        None => key.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        metadata
    }))
}

/// Best-effort decoder graph inventory read straight from an ONNX model file,
/// mirroring the ORT loader's graph inspection. Returns `None` when the model
/// cannot be loaded so callers fall back to pattern-expanded metadata. An
/// interface port with unknown rank fails conversion rather than masquerading
/// as a scalar. Only the graph interface (port names, dtypes, shapes) is needed
/// — external weight data is never read.
pub(crate) fn decoder_graph_info_from_model_path(
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<Option<onnx_genai_genai_config::ModelGraphInfo>> {
    let graph = match scan_model_proto(model_path, limits) {
        Ok(model) => match model.graph {
            Some(graph) => graph,
            None => return Ok(None),
        },
        Err(error)
            if matches!(
                error.downcast_ref::<onnx_runtime_loader::LoaderError>(),
                Some(onnx_runtime_loader::LoaderError::LoadLimit { .. })
            ) =>
        {
            return Err(error);
        }
        Err(_) => return Ok(None),
    };
    let (inputs, outputs) = declared_graph_ports(&graph, model_path)?;
    let convert = |ports: Vec<DeclaredGraphPort>| {
        ports
            .into_iter()
            .map(|port| onnx_genai_genai_config::GraphTensorInfo {
                name: port.name,
                dtype: ir_dtype_name(port.dtype).to_owned(),
                dimensions: port
                    .shape
                    .into_iter()
                    .map(|dim| match dim {
                        onnx_genai_metadata::TensorDimension::Fixed(value) => {
                            usize::try_from(value).ok()
                        }
                        _ => None,
                    })
                    .collect(),
            })
            .collect()
    };
    Ok(Some(onnx_genai_genai_config::ModelGraphInfo {
        inputs: convert(inputs),
        outputs: convert(outputs),
    }))
}

/// Canonical lowercase dtype spelling for an `onnx_runtime_ir` graph dtype.
pub(crate) fn ir_dtype_name(dtype: onnx_runtime_ir::DataType) -> &'static str {
    use onnx_runtime_ir::DataType;
    match dtype {
        DataType::Float32 => "float32",
        DataType::Float16 => "float16",
        DataType::BFloat16 => "bfloat16",
        DataType::Float64 => "float64",
        DataType::Uint8 => "uint8",
        DataType::Int8 => "int8",
        DataType::Uint16 => "uint16",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::Uint32 => "uint32",
        DataType::Uint64 => "uint64",
        DataType::Bool => "bool",
        DataType::String => "string",
        DataType::Complex64 => "complex64",
        DataType::Complex128 => "complex128",
        DataType::Float8E4M3FN => "float8_e4m3fn",
        DataType::Float8E4M3FNUZ => "float8_e4m3fnuz",
        DataType::Float8E5M2 => "float8_e5m2",
        DataType::Float8E5M2FNUZ => "float8_e5m2fnuz",
        DataType::Uint4 => "uint4",
        DataType::Int4 => "int4",
        _ => "undefined",
    }
}

/// Preserve explicit ORT graph settings and warn about known-unsafe opt-ins.
pub(crate) fn configure_ort_cuda_graph(
    options: &mut SessionOptions,
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<()> {
    if options.selects_cuda()
        && options.graph_capture
        && model_has_control_flow_nodes(model_path, limits)?
    {
        tracing::warn!(
            "ORT CUDA graph capture was explicitly enabled for model '{}', but it contains control-flow nodes (If/Loop/Scan); capture may fail or run substantially slower",
            model_path.display()
        );
    }
    Ok(())
}

/// Whether the ONNX model at `model_path` contains top-level control-flow nodes
/// (`If`/`Loop`/`Scan`). ORT cannot capture a CUDA graph for such models, and
/// requesting capture anyway (via the `enable_cuda_graph` provider option)
/// forces a pathological ~6× slower per-Run path, so the caller must leave graph
/// capture disabled when this returns `true`.
///
/// Returns `true` whenever the model cannot be inspected. CUDA graph capture is
/// an optional optimization, so uncertain models conservatively skip it rather
/// than risking ORT's pathological uncaptured per-Run path.
pub(crate) fn model_has_control_flow_nodes(
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<bool> {
    Ok(scan_top_level_control_flow(model_path, limits)?.unwrap_or(true))
}

/// Control-flow op names that block CUDA graph capture, in the default ONNX
/// domain (`""`/`ai.onnx`).
const CONTROL_FLOW_OPS: [&str; 3] = ["If", "Loop", "Scan"];

/// A deliberately minimal view of an ONNX `ModelProto` carrying only the fields
/// needed to reach each top-level node's `op_type`/`domain`.
///
/// Every other field is *absent* from these structs — crucially
/// `GraphProto.initializer` and its `TensorProto.raw_data`, which hold the
/// multi-gigabyte inline weights of models like the qwen3 exports (whose
/// `model.onnx` is over 1 GB). prost's decoder skips any field not declared here
/// with `Buf::advance` (pointer arithmetic), so those weight bytes are never
/// copied — and, when decoding from a memory map, never even faulted in. This
/// keeps the scan cheap regardless of weight size while reusing prost's
/// well-tested wire parser instead of a bespoke byte walker.
#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanModelProto {
    /// `ModelProto.graph`. Repeated occurrences merge per protobuf semantics, so
    /// nodes from every graph field accumulate here.
    #[prost(message, optional, tag = "7")]
    graph: Option<ScanGraphProto>,
    /// `ModelProto.metadata_props`.
    #[prost(message, repeated, tag = "14")]
    metadata_props: Vec<ScanStringEntryProto>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanGraphProto {
    /// `GraphProto.node`. Only selective metadata and port declarations are retained.
    #[prost(message, repeated, tag = "1")]
    node: Vec<ScanNodeProto>,
    /// `GraphProto.name`.
    #[prost(string, tag = "2")]
    name: String,
    /// Declared ports and initializer names only; no payload or external file is read.
    #[prost(message, repeated, tag = "11")]
    input: Vec<onnx_runtime_loader::proto::onnx::ValueInfoProto>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<onnx_runtime_loader::proto::onnx::ValueInfoProto>,
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<ScanInitializerName>,
    #[prost(message, repeated, tag = "15")]
    sparse_initializer: Vec<ScanSparseInitializerName>,
    /// `GraphProto.metadata_props`.
    #[prost(message, repeated, tag = "16")]
    metadata_props: Vec<ScanStringEntryProto>,
}
#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanInitializerName {
    #[prost(string, tag = "8")]
    name: String,
}
#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanSparseInitializerName {
    #[prost(message, optional, tag = "1")]
    values: Option<ScanInitializerName>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanNodeProto {
    /// `NodeProto.op_type`.
    #[prost(string, tag = "4")]
    op_type: String,
    /// `NodeProto.domain`.
    #[prost(string, tag = "7")]
    domain: String,
    /// `NodeProto.name`.
    #[prost(string, tag = "3")]
    name: String,
    /// `NodeProto.metadata_props`.
    #[prost(message, repeated, tag = "9")]
    metadata_props: Vec<ScanStringEntryProto>,
    /// `NodeProto.attribute`; only graph-valued payload fields are retained.
    #[prost(message, repeated, tag = "5")]
    attribute: Vec<ScanAttributeProto>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanAttributeProto {
    /// `AttributeProto.name`.
    #[prost(string, tag = "1")]
    name: String,
    /// Singular `GRAPH` payload.
    #[prost(message, optional, boxed, tag = "6")]
    g: Option<Box<ScanGraphProto>>,
    /// Repeated `GRAPHS` payload.
    #[prost(message, repeated, tag = "11")]
    graphs: Vec<ScanGraphProto>,
}

#[derive(Clone, PartialEq, ::prost::Message)]
struct ScanStringEntryProto {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

/// Scan for top-level control-flow ops in the ONNX model at `model_path`.
///
/// Returns `Some(true)`/`Some(false)` when the model's graph could be parsed, or
/// `None` when the file cannot be opened, memory-mapped, or decoded, or when it
/// carries no graph at all. The caller treats every `None` conservatively as
/// "has control flow".
///
/// Binary models are memory-mapped and decoded into [`ScanModelProto`], whose
/// minimal field set makes prost skip the inline weight tensors without reading
/// them. Textproto fixtures are first converted through the loader's canonical
/// path. An earlier revision gave up on any file over 512 MB and conservatively
/// reported "has control flow", which wrongly disabled CUDA graph capture for
/// large inline-weight models (a ~20% decode-throughput loss).
pub(crate) fn scan_top_level_control_flow(
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<Option<bool>> {
    let model = match scan_model_proto(model_path, limits) {
        Ok(model) => model,
        Err(error)
            if matches!(
                error.downcast_ref::<onnx_runtime_loader::LoaderError>(),
                Some(onnx_runtime_loader::LoaderError::LoadLimit { .. })
            ) =>
        {
            return Err(error);
        }
        Err(_) => return Ok(None),
    };
    Ok(model.graph.map(|graph| {
        graph.node.iter().any(|node| {
            matches!(node.domain.as_str(), "" | "ai.onnx")
                && CONTROL_FLOW_OPS.contains(&node.op_type.as_str())
        })
    }))
}

/// The dtype and rank of every port an ONNX graph exposes.
///
/// Used by the offline package conversion so a generated workflow states the
/// graph's real port contracts instead of a plausible guess. A guess is a lie
/// that fails at load for whichever package happens to disagree, which is
/// strictly worse than not converting.
pub fn graph_port_contracts(
    model_path: &Path,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<std::collections::BTreeMap<String, onnx_genai_metadata::TensorContract>> {
    let graph = scan_model_proto(model_path, limits)
        .with_context(|| {
            format!(
                "Failed to inspect ONNX graph ports in '{}'",
                model_path.display()
            )
        })?
        .graph
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Cannot inspect ONNX graph ports in '{}': model has no graph",
                model_path.display()
            )
        })?;
    let (inputs, outputs) = declared_graph_ports(&graph, model_path)?;
    Ok(inputs
        .into_iter()
        .chain(outputs)
        .map(|port| {
            (
                port.name,
                onnx_genai_metadata::TensorContract {
                    dtype: ir_dtype_name(port.dtype).to_owned(),
                    shape: port.shape,
                    optional: false,
                    batch_layout: onnx_genai_metadata::BatchLayout::RequestAligned { axis: 0 },
                    padding: Vec::new(),
                },
            )
        })
        .collect())
}

struct DeclaredGraphPort {
    name: String,
    dtype: onnx_runtime_ir::DataType,
    shape: Vec<onnx_genai_metadata::TensorDimension>,
}

/// Project declarations without lowering a graph or materializing any weights.
fn declared_graph_ports(
    graph: &ScanGraphProto,
    model_path: &Path,
) -> anyhow::Result<(Vec<DeclaredGraphPort>, Vec<DeclaredGraphPort>)> {
    use onnx_genai_metadata::TensorDimension;
    use onnx_runtime_loader::proto::onnx::{tensor_shape_proto::dimension::Value, type_proto};
    let initializers: std::collections::HashSet<&str> = graph
        .initializer
        .iter()
        .map(|tensor| tensor.name.as_str())
        .chain(
            graph
                .sparse_initializer
                .iter()
                .filter_map(|tensor| tensor.values.as_ref().map(|values| values.name.as_str())),
        )
        .collect();
    let port = |value: &onnx_runtime_loader::proto::onnx::ValueInfoProto,
                direction: &str|
     -> anyhow::Result<DeclaredGraphPort> {
        let tensor = match value.r#type.as_ref().and_then(|ty| ty.value.as_ref()) {
            Some(type_proto::Value::TensorType(tensor)) => Some(tensor),
            _ => None,
        };
        let shape = tensor.and_then(|tensor| tensor.shape.as_ref()).ok_or_else(|| anyhow::anyhow!(
            "Cannot derive portable metadata from ONNX model '{}': graph {direction} port '{}' has unknown rank/shape. Portable metadata requires an explicit shape/rank; `shape: []` is reserved for a known scalar.", model_path.display(), value.name
        ))?;
        let dtype_code = tensor.ok_or_else(|| anyhow::anyhow!("Cannot inspect graph {direction} port '{}': expected a dense tensor declaration", value.name))?.elem_type;
        let dtype = onnx_runtime_ir::DataType::from_onnx(dtype_code).ok_or_else(|| anyhow::anyhow!(
            "Cannot inspect ONNX model '{}': graph {direction} port '{}' has unsupported dtype code {dtype_code}; declare a supported tensor element type", model_path.display(), value.name
        ))?;
        let shape = shape
            .dim
            .iter()
            .map(|dimension| match &dimension.value {
                Some(Value::DimValue(value)) if *value >= 0 => TensorDimension::Fixed(*value),
                Some(Value::DimParam(name)) if !name.is_empty() => {
                    TensorDimension::Symbol(name.clone())
                }
                _ => TensorDimension::Any,
            })
            .collect();
        Ok(DeclaredGraphPort {
            name: value.name.clone(),
            dtype,
            shape,
        })
    };
    Ok((
        graph
            .input
            .iter()
            .filter(|value| !initializers.contains(value.name.as_str()))
            .map(|value| port(value, "input"))
            .collect::<anyhow::Result<_>>()?,
        graph
            .output
            .iter()
            .map(|value| port(value, "output"))
            .collect::<anyhow::Result<_>>()?,
    ))
}

#[cfg(test)]
mod graph_port_contract_tests {
    use super::*;
    use onnx_runtime_loader::proto::onnx;
    use prost::Message;

    #[test]
    fn selective_metadata_and_optional_planning_propagate_load_limits() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("model.onnx");
        std::fs::write(&path, port_model(false).encode_to_vec())?;
        let limits = onnx_runtime_loader::OnnxLoadLimits {
            binary_bytes: std::num::NonZeroUsize::new(1).unwrap(),
            ..Default::default()
        };
        let errors = [
            load_model_metadata_hints(&path, &limits).unwrap_err(),
            decoder_graph_info_from_model_path(&path, &limits).unwrap_err(),
            model_has_control_flow_nodes(&path, &limits).unwrap_err(),
            super::super::memory_strategy::analyze_model_memory(&path, &limits).unwrap_err(),
        ];
        for error in errors {
            assert!(
                matches!(
                    error.downcast_ref::<onnx_runtime_loader::LoaderError>(),
                    Some(onnx_runtime_loader::LoaderError::LoadLimit { .. })
                ),
                "{error:#}"
            );
        }
        let mut model = port_model(false);
        model
            .graph
            .as_mut()
            .unwrap()
            .initializer
            .push(onnx::TensorProto {
                name: "unused_inline_payload".into(),
                data_type: 1,
                dims: vec![16],
                raw_data: vec![0; 64],
                ..Default::default()
            });
        std::fs::write(&path, model.encode_to_vec())?;
        let limits = onnx_runtime_loader::OnnxLoadLimits {
            inline_tensor_bytes: std::num::NonZeroUsize::new(32).unwrap(),
            ..Default::default()
        };
        let error = load_model_metadata_hints(&path, &limits).unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<onnx_runtime_loader::LoaderError>(),
                Some(onnx_runtime_loader::LoaderError::LoadLimit {
                    limit: "inline_tensor_bytes",
                    ..
                })
            ),
            "selective projection must admit even skipped initializer payloads: {error:#}"
        );
        Ok(())
    }

    #[test]
    fn port_inspection_does_not_open_external_weights_and_excludes_initializer_inputs()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("external.onnx");
        let mut model = port_model(false);
        let graph = model.graph.as_mut().unwrap();
        graph.initializer.push(onnx::TensorProto {
            name: "weight".into(),
            data_type: 1,
            dims: vec![1],
            data_location: 1,
            external_data: vec![onnx::StringStringEntryProto {
                key: "location".into(),
                value: "absent.bin".into(),
            }],
            ..Default::default()
        });
        graph.input.push(value_info("weight", Some(&[1])));
        graph.sparse_initializer.push(onnx::SparseTensorProto {
            dims: vec![1],
            values: Some(onnx::TensorProto {
                name: "sparse_weight".into(),
                ..Default::default()
            }),
            ..Default::default()
        });
        graph.input.push(value_info("sparse_weight", Some(&[1])));
        std::fs::write(&path, model.encode_to_vec())?;
        let limits = onnx_runtime_loader::OnnxLoadLimits::default();
        let contracts = graph_port_contracts(&path, &limits)?;
        let decoder = decoder_graph_info_from_model_path(&path, &limits)?.unwrap();
        assert!(!contracts.contains_key("weight"));
        assert!(!contracts.contains_key("sparse_weight"));
        assert_eq!(decoder.inputs.len(), 2);
        assert!(
            decoder
                .inputs
                .iter()
                .all(|port| !port.name.contains("weight"))
        );
        assert!(!root.path().join("absent.bin").exists());
        Ok(())
    }

    #[test]
    fn projected_ports_preserve_symbol_zero_unknown_axis_and_native_dtypes() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("typed.onnx");
        let mut model = port_model(false);
        let graph = model.graph.as_mut().unwrap();
        let tensor = match graph.input[1]
            .r#type
            .as_mut()
            .unwrap()
            .value
            .as_mut()
            .unwrap()
        {
            onnx::type_proto::Value::TensorType(tensor) => tensor,
            _ => unreachable!(),
        };
        tensor.elem_type = 11;
        tensor.shape = Some(onnx::TensorShapeProto {
            dim: vec![
                onnx::tensor_shape_proto::Dimension {
                    value: Some(onnx::tensor_shape_proto::dimension::Value::DimParam(
                        "batch".into(),
                    )),
                    ..Default::default()
                },
                onnx::tensor_shape_proto::Dimension {
                    value: Some(onnx::tensor_shape_proto::dimension::Value::DimValue(0)),
                    ..Default::default()
                },
                onnx::tensor_shape_proto::Dimension::default(),
            ],
        });
        match graph.input[0]
            .r#type
            .as_mut()
            .unwrap()
            .value
            .as_mut()
            .unwrap()
        {
            onnx::type_proto::Value::TensorType(tensor) => tensor.elem_type = 8,
            _ => unreachable!(),
        }
        std::fs::write(&path, model.encode_to_vec())?;
        let limits = onnx_runtime_loader::OnnxLoadLimits::default();
        let contracts = graph_port_contracts(&path, &limits)?;
        assert_eq!(contracts["matrix_input"].dtype, "float64");
        assert_eq!(
            contracts["matrix_input"].shape,
            vec![
                onnx_genai_metadata::TensorDimension::Symbol("batch".into()),
                onnx_genai_metadata::TensorDimension::Fixed(0),
                onnx_genai_metadata::TensorDimension::Any
            ]
        );
        assert_eq!(contracts["scalar_input"].dtype, "string");
        assert!(contracts["scalar_input"].shape.is_empty());
        let decoder = decoder_graph_info_from_model_path(&path, &limits)?.unwrap();
        let matrix = decoder
            .inputs
            .iter()
            .find(|port| port.name == "matrix_input")
            .unwrap();
        assert_eq!(matrix.dtype, "float64");
        assert_eq!(matrix.dimensions, vec![None, Some(0), None]);
        Ok(())
    }

    #[test]
    fn both_projected_port_inspectors_preserve_typed_limits_and_healthy_retry() -> anyhow::Result<()>
    {
        let root = tempfile::tempdir()?;
        let path = root.path().join("bounded.onnx");
        std::fs::write(&path, port_model(false).encode_to_vec())?;
        for (name, limits) in [
            (
                "binary_bytes",
                onnx_runtime_loader::OnnxLoadLimits {
                    binary_bytes: std::num::NonZeroUsize::new(1).unwrap(),
                    ..Default::default()
                },
            ),
            (
                "proto_items",
                onnx_runtime_loader::OnnxLoadLimits {
                    proto_items: std::num::NonZeroUsize::new(1).unwrap(),
                    ..Default::default()
                },
            ),
        ] {
            for error in [
                decoder_graph_info_from_model_path(&path, &limits).unwrap_err(),
                graph_port_contracts(&path, &limits).unwrap_err(),
            ] {
                assert!(
                    matches!(error.downcast_ref::<onnx_runtime_loader::LoaderError>(), Some(onnx_runtime_loader::LoaderError::LoadLimit { limit, .. }) if *limit == name),
                    "{error:#}"
                );
            }
        }
        let limits = onnx_runtime_loader::OnnxLoadLimits::default();
        assert!(decoder_graph_info_from_model_path(&path, &limits)?.is_some());
        assert_eq!(graph_port_contracts(&path, &limits)?.len(), 4);
        Ok(())
    }

    fn value_info(name: &str, dimensions: Option<&[i64]>) -> onnx::ValueInfoProto {
        let shape = dimensions.map(|dimensions| onnx::TensorShapeProto {
            dim: dimensions
                .iter()
                .map(|extent| onnx::tensor_shape_proto::Dimension {
                    value: Some(onnx::tensor_shape_proto::dimension::Value::DimValue(
                        *extent,
                    )),
                    ..Default::default()
                })
                .collect(),
        });
        onnx::ValueInfoProto {
            name: name.to_owned(),
            r#type: Some(onnx::TypeProto {
                value: Some(onnx::type_proto::Value::TensorType(
                    onnx::type_proto::Tensor {
                        elem_type: onnx::tensor_proto::DataType::Float as i32,
                        shape,
                    },
                )),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn identity(input: &str, output: &str) -> onnx::NodeProto {
        onnx::NodeProto {
            op_type: "Identity".to_owned(),
            input: vec![input.to_owned()],
            output: vec![output.to_owned()],
            ..Default::default()
        }
    }

    fn port_model(unknown_input_shape: bool) -> onnx::ModelProto {
        let graph = if unknown_input_shape {
            onnx::GraphProto {
                name: "unknown_port_shape".to_owned(),
                input: vec![value_info("unknown_input", None)],
                output: vec![value_info("known_output", Some(&[1]))],
                node: vec![identity("unknown_input", "known_output")],
                ..Default::default()
            }
        } else {
            onnx::GraphProto {
                name: "known_port_shapes".to_owned(),
                input: vec![
                    value_info("scalar_input", Some(&[])),
                    value_info("matrix_input", Some(&[2, 3])),
                ],
                output: vec![
                    value_info("scalar_output", Some(&[])),
                    value_info("matrix_output", Some(&[2, 3])),
                ],
                node: vec![
                    identity("scalar_input", "scalar_output"),
                    identity("matrix_input", "matrix_output"),
                ],
                ..Default::default()
            }
        };
        onnx::ModelProto {
            ir_version: 8,
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            graph: Some(graph),
            ..Default::default()
        }
    }

    fn with_port_model<T>(
        file_name: &str,
        unknown_input_shape: bool,
        test: impl FnOnce(&Path) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/producer_shape_tests");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join(file_name);
        std::fs::write(&path, port_model(unknown_input_shape).encode_to_vec())?;
        let result = test(&path);
        std::fs::remove_file(path)?;
        result
    }

    fn assert_unknown_shape_error(message: &str, path: &str) {
        assert!(message.contains(path), "{message}");
        assert!(
            message.contains("graph input port 'unknown_input' has unknown rank/shape"),
            "{message}"
        );
        assert!(
            message.contains("Portable metadata requires an explicit shape/rank"),
            "{message}"
        );
        assert!(
            message.contains("`shape: []` is reserved for a known scalar"),
            "{message}"
        );
    }

    #[test]
    fn graph_port_contracts_preserves_known_shapes_and_rejects_unknown_rank() -> anyhow::Result<()>
    {
        let contracts = with_port_model("graph_port_contracts_known.onnx", false, |path| {
            graph_port_contracts(path, &onnx_runtime_loader::OnnxLoadLimits::default())
        })?;
        assert!(contracts["scalar_input"].shape.is_empty());
        assert!(contracts["scalar_output"].shape.is_empty());
        assert_eq!(
            contracts["matrix_input"].shape,
            vec![
                onnx_genai_metadata::TensorDimension::Fixed(2),
                onnx_genai_metadata::TensorDimension::Fixed(3),
            ]
        );
        assert_eq!(
            contracts["matrix_output"].shape,
            vec![
                onnx_genai_metadata::TensorDimension::Fixed(2),
                onnx_genai_metadata::TensorDimension::Fixed(3),
            ]
        );

        let (path, message) = with_port_model("graph_port_contracts_unknown.onnx", true, |path| {
            let path = path.display().to_string();
            let error = graph_port_contracts(
                Path::new(&path),
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
            .expect_err("unknown rank must not become scalar metadata");
            Ok((path, format!("{error:#}")))
        })?;
        assert_unknown_shape_error(&message, &path);
        Ok(())
    }

    #[test]
    fn decoder_graph_info_preserves_known_shapes_and_rejects_unknown_rank() -> anyhow::Result<()> {
        let graph = with_port_model("decoder_graph_info_known.onnx", false, |path| {
            decoder_graph_info_from_model_path(
                path,
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )?
            .ok_or_else(|| anyhow::anyhow!("known test model must produce graph information"))
        })?;
        assert!(
            graph
                .inputs
                .iter()
                .find(|value| value.name == "scalar_input")
                .expect("scalar input")
                .dimensions
                .is_empty()
        );
        assert!(
            graph
                .outputs
                .iter()
                .find(|value| value.name == "scalar_output")
                .expect("scalar output")
                .dimensions
                .is_empty()
        );
        assert_eq!(
            graph
                .inputs
                .iter()
                .find(|value| value.name == "matrix_input")
                .expect("matrix input")
                .dimensions,
            vec![Some(2), Some(3)]
        );
        assert_eq!(
            graph
                .outputs
                .iter()
                .find(|value| value.name == "matrix_output")
                .expect("matrix output")
                .dimensions,
            vec![Some(2), Some(3)]
        );

        let (path, message) = with_port_model("decoder_graph_info_unknown.onnx", true, |path| {
            let path = path.display().to_string();
            let error = decoder_graph_info_from_model_path(
                Path::new(&path),
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
            .expect_err("unknown rank must not become scalar graph information");
            Ok((path, format!("{error:#}")))
        })?;
        assert_unknown_shape_error(&message, &path);
        Ok(())
    }
}

#[cfg(test)]
mod metadata_hint_tests {
    use super::*;
    use onnx_std::{HintEntry, HintScope, HintSource};
    use prost::Message;

    fn node_hint(node: &str, key: &str, value: &str) -> HintEntry {
        HintEntry {
            scope: HintScope::NamedNode {
                name: node.to_string(),
            },
            source: HintSource::OnnxMetadata,
            key: key.to_string(),
            value: value.to_string(),
        }
    }

    fn model_hint(key: &str, value: &str) -> HintEntry {
        HintEntry {
            scope: HintScope::Model,
            source: HintSource::OnnxMetadata,
            key: key.to_string(),
            value: value.to_string(),
        }
    }

    #[test]
    fn lightweight_model_scan_reads_all_metadata_scopes() -> anyhow::Result<()> {
        let model = ScanModelProto {
            metadata_props: vec![ScanStringEntryProto {
                key: "onnx_runtime.memory.arena_cpu_mb".to_string(),
                value: "512".to_string(),
            }],
            graph: Some(ScanGraphProto {
                name: "decoder".to_string(),
                metadata_props: vec![ScanStringEntryProto {
                    key: "onnx_runtime.model.num_layers".to_string(),
                    value: "2".to_string(),
                }],
                node: vec![ScanNodeProto {
                    name: "attention".to_string(),
                    metadata_props: vec![
                        ScanStringEntryProto {
                            key: "onnx_runtime.device".to_string(),
                            value: "gpu:1".to_string(),
                        },
                        ScanStringEntryProto {
                            key: "onnx_runtime.layer".to_string(),
                            value: "0".to_string(),
                        },
                    ],
                    ..Default::default()
                }],
                ..Default::default()
            }),
        };
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("metadata_hints_scan.onnx");
        std::fs::write(&path, model.encode_to_vec())?;

        let hints =
            load_model_metadata_hints(&path, &onnx_runtime_loader::OnnxLoadLimits::default())?;
        std::fs::remove_file(path)?;

        assert!(hints.warnings.is_empty());
        assert_eq!(hints.model.arena_cpu_mb, Some(512));
        assert_eq!(hints.model.num_layers, Some(2));
        let node = hints.nodes.get("attention").expect("node hints");
        assert_eq!(node.device.as_deref(), Some("gpu:1"));
        assert_eq!(node.layer, Some(0));
        Ok(())
    }

    #[test]
    fn lightweight_model_scan_recurses_graph_attributes() -> anyhow::Result<()> {
        let model = ScanModelProto {
            graph: Some(ScanGraphProto {
                node: vec![ScanNodeProto {
                    name: "loop".to_string(),
                    op_type: "Loop".to_string(),
                    attribute: vec![ScanAttributeProto {
                        name: "body".to_string(),
                        g: Some(Box::new(ScanGraphProto {
                            metadata_props: vec![ScanStringEntryProto {
                                key: "onnx_runtime.model.architecture".to_string(),
                                value: "nested".to_string(),
                            }],
                            node: vec![ScanNodeProto {
                                name: "inner".to_string(),
                                metadata_props: vec![ScanStringEntryProto {
                                    key: "onnx_runtime.kernel".to_string(),
                                    value: "nested_kernel".to_string(),
                                }],
                                ..Default::default()
                            }],
                            ..Default::default()
                        })),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("metadata_hints_subgraph_scan.onnx");
        std::fs::write(&path, model.encode_to_vec())?;

        let hints =
            load_model_metadata_hints(&path, &onnx_runtime_loader::OnnxLoadLimits::default())?;
        std::fs::remove_file(path)?;

        assert!(hints.warnings.is_empty());
        assert_eq!(hints.model.architecture.as_deref(), Some("nested"));
        assert_eq!(
            hints
                .nodes
                .get("loop/body/inner")
                .and_then(|node| node.kernel.as_deref()),
            Some("nested_kernel")
        );
        Ok(())
    }

    #[test]
    fn lightweight_scan_keeps_slash_named_top_level_and_nested_nodes_distinct() -> anyhow::Result<()>
    {
        let nested_path = onnx_std::NodePath::root_node("owner".to_string(), 1)
            .with_attribute("body".to_string(), 0, None)
            .with_node("inner".to_string(), 0);
        let model = ScanModelProto {
            graph: Some(ScanGraphProto {
                node: vec![
                    ScanNodeProto {
                        name: "owner/body/inner".to_string(),
                        metadata_props: vec![ScanStringEntryProto {
                            key: "onnx_runtime.layer".to_string(),
                            value: "1".to_string(),
                        }],
                        ..Default::default()
                    },
                    ScanNodeProto {
                        name: "owner".to_string(),
                        attribute: vec![ScanAttributeProto {
                            name: "body".to_string(),
                            g: Some(Box::new(ScanGraphProto {
                                node: vec![ScanNodeProto {
                                    name: "inner".to_string(),
                                    metadata_props: vec![ScanStringEntryProto {
                                        key: "onnx_runtime.layer".to_string(),
                                        value: "2".to_string(),
                                    }],
                                    ..Default::default()
                                }],
                                ..Default::default()
                            })),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("metadata_hints_collision.onnx");
        std::fs::write(&path, model.encode_to_vec())?;

        let hints =
            load_model_metadata_hints(&path, &onnx_runtime_loader::OnnxLoadLimits::default())?;
        std::fs::remove_file(path)?;

        assert_eq!(hints.nodes.len(), 2);
        assert_eq!(
            hints
                .nodes
                .get("owner/body/inner")
                .and_then(|node| node.layer),
            Some(1)
        );
        assert_eq!(
            hints
                .nodes
                .get_path(&nested_path)
                .and_then(|node| node.layer),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn lightweight_model_scan_reports_unknown_and_malformed_values() -> anyhow::Result<()> {
        let model = ScanModelProto {
            graph: Some(ScanGraphProto {
                node: vec![ScanNodeProto {
                    name: "attention".to_string(),
                    metadata_props: vec![
                        ScanStringEntryProto {
                            key: "onnx_runtime.devcie".to_string(),
                            value: "gpu".to_string(),
                        },
                        ScanStringEntryProto {
                            key: "onnx_runtime.layer".to_string(),
                            value: "first".to_string(),
                        },
                    ],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("metadata_hints_warnings.onnx");
        std::fs::write(&path, model.encode_to_vec())?;

        let hints =
            load_model_metadata_hints(&path, &onnx_runtime_loader::OnnxLoadLimits::default())?;
        std::fs::remove_file(path)?;

        assert!(hints.warnings.iter().any(|warning| matches!(
            warning,
            MetadataWarning::UnknownKey { key, .. } if key == "onnx_runtime.devcie"
        )));
        assert!(hints.warnings.iter().any(|warning| matches!(
            warning,
            MetadataWarning::InvalidValue { key, expected, .. }
                if key == "onnx_runtime.layer" && *expected == "an integer"
        )));
        Ok(())
    }

    #[test]
    fn lightweight_scan_keeps_anonymous_top_level_nodes_distinct() -> anyhow::Result<()> {
        // Round-3 reviewer probe through the real load path: two unnamed
        // top-level nodes must each keep their hints instead of collapsing under
        // an empty-string key.
        let model = ScanModelProto {
            graph: Some(ScanGraphProto {
                node: vec![
                    ScanNodeProto {
                        name: String::new(),
                        metadata_props: vec![ScanStringEntryProto {
                            key: "onnx_runtime.layer".to_string(),
                            value: "1".to_string(),
                        }],
                        ..Default::default()
                    },
                    ScanNodeProto {
                        name: String::new(),
                        metadata_props: vec![ScanStringEntryProto {
                            key: "onnx_runtime.layer".to_string(),
                            value: "2".to_string(),
                        }],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join("metadata_hints_anonymous.onnx");
        std::fs::write(&path, model.encode_to_vec())?;

        let hints =
            load_model_metadata_hints(&path, &onnx_runtime_loader::OnnxLoadLimits::default())?;
        std::fs::remove_file(path)?;

        assert_eq!(hints.nodes.len(), 2);
        let mut layers: Vec<i64> = hints.nodes.values().filter_map(|node| node.layer).collect();
        layers.sort_unstable();
        assert_eq!(layers, vec![1, 2]);
        assert_eq!(
            hints
                .nodes
                .get_path(&onnx_std::NodePath::root_node(String::new(), 0))
                .and_then(|node| node.layer),
            Some(1)
        );
        assert_eq!(
            hints
                .nodes
                .get_path(&onnx_std::NodePath::root_node(String::new(), 1))
                .and_then(|node| node.layer),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn model_arena_hints_configure_default_governor_limits() -> anyhow::Result<()> {
        let hints = MetadataHints::scan([
            model_hint("onnx_runtime.memory.arena_gpu_mb", "4096"),
            model_hint("onnx_runtime.memory.arena_cpu_mb", "8192"),
        ]);
        let mut config = EngineConfig::default();

        apply_model_memory_hints(&mut config, &hints)?;

        assert_eq!(
            config.limits.vram_limit,
            ResourceLimit::Bytes(4096 * MEBIBYTE)
        );
        assert_eq!(
            config.limits.host_ram_limit,
            ResourceLimit::Bytes(8192 * MEBIBYTE)
        );
        Ok(())
    }

    #[test]
    fn programmatic_memory_limit_has_priority_over_model_hint() -> anyhow::Result<()> {
        let hints = MetadataHints::scan([model_hint("onnx_runtime.memory.arena_gpu_mb", "4096")]);
        let mut config = EngineConfig::default();
        config.limits.vram_limit = ResourceLimit::Bytes(1234);

        apply_model_memory_hints(&mut config, &hints)?;

        assert_eq!(config.limits.vram_limit, ResourceLimit::Bytes(1234));
        Ok(())
    }

    #[test]
    fn forced_model_device_reaches_default_session_options() -> anyhow::Result<()> {
        let hints = MetadataHints::scan([
            node_hint("attention", "onnx_runtime.device", "gpu:3"),
            node_hint("attention", "onnx_runtime.device.strength", "force"),
        ]);
        let mut options = SessionOptions::default();

        apply_model_placement_hints(&mut options, &hints, false)?;

        let provider = options.execution_providers.first().expect("provider");
        assert!(provider.caps.is_gpu());
        assert!(provider.caps.is_nvidia());
        assert_eq!(provider.caps.device_id(), Some(3));
        Ok(())
    }

    #[test]
    fn forced_model_device_cannot_override_programmatic_device() {
        let hints = MetadataHints::scan([
            node_hint("attention", "onnx_runtime.device", "gpu"),
            node_hint("attention", "onnx_runtime.device.strength", "force"),
        ]);
        let mut options =
            SessionOptions::with_execution_provider(onnx_genai_ort::ep_selection("cpu"));

        let error = apply_model_placement_hints(&mut options, &hints, true)
            .expect_err("forced mismatch must fail")
            .to_string();

        assert!(
            error.contains("force hints cannot be overridden"),
            "{error}"
        );
    }

    #[test]
    fn programmatic_device_overrides_model_preference() -> anyhow::Result<()> {
        let hints = MetadataHints::scan([node_hint("attention", "onnx_runtime.device", "gpu")]);
        let mut options =
            SessionOptions::with_execution_provider(onnx_genai_ort::ep_selection("cpu"));

        apply_model_placement_hints(&mut options, &hints, true)?;

        assert!(options.execution_providers[0].caps.is_host());
        Ok(())
    }

    #[test]
    fn unsupported_preferred_device_is_advisory() -> anyhow::Result<()> {
        let hints = MetadataHints::scan([node_hint("attention", "onnx_runtime.device", "npu")]);
        let mut options = SessionOptions::default();

        apply_model_placement_hints(&mut options, &hints, false)?;

        assert!(!options.execution_providers.is_empty());
        Ok(())
    }

    #[test]
    fn heterogeneous_forced_model_devices_fail_actionably() {
        let hints = MetadataHints::scan([
            node_hint("cpu_node", "onnx_runtime.device", "cpu"),
            node_hint("cpu_node", "onnx_runtime.device.strength", "force"),
            node_hint("gpu_node", "onnx_runtime.device", "gpu"),
            node_hint("gpu_node", "onnx_runtime.device.strength", "force"),
        ]);

        let error = apply_model_placement_hints(&mut SessionOptions::default(), &hints, false)
            .expect_err("heterogeneous force must fail")
            .to_string();

        assert!(
            error.contains("currently supports one execution provider"),
            "{error}"
        );
    }
}
