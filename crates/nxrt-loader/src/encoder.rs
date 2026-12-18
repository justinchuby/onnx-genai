//! ONNX protobuf **encoding** — the inverse of [`graph_builder`](crate::graph_builder)
//! and [`weights`](crate::weights) (§19.1, §55.4 dump path).
//!
//! Serialises an [`nxrt_ir::Graph`] (plus model-level metadata that the
//! IR does not itself store) back into an ONNX `ModelProto`, then to protobuf
//! bytes via `prost`. This is the foundational capability the EPContext writer
//! (§55.4) builds on, but it is deliberately **model-agnostic**: it hardcodes no
//! op type, vendor, or model name.
//!
//! ## Round-trip contract
//!
//! Everything the load path (`decode → build → weights`) preserves survives an
//! `encode → decode` round-trip byte-for-byte:
//!
//! * nodes: `op_type`, `domain`, `input`/`output` order (incl. skipped optional
//!   slots), attributes, `doc_string`;
//! * graph inputs / outputs / interior `value_info` (dtype + static & symbolic
//!   dims, symbols re-emitted by their interned name);
//! * initializers: all supported dtypes, raw little-endian bytes byte-exact
//!   (including `STRING` payloads);
//! * opset imports, `ir_version`, producer fields, model `doc_string`,
//!   `metadata_props`.
//!
//! Anonymous live SSA values receive deterministic export-only names. Explicit
//! names stay unchanged, None slots remain optional holes, and generated names
//! avoid explicit names across nested scopes/functions. Indexed subgraph bodies
//! are exported even without an inline attribute descriptor. No IR or weight
//! payload is cloned to assign names. Exported nodes are topologically ordered
//! using positional edges and captures from these same effective bodies.
//!
//! Version checks use the import table actually written to the enclosing model
//! or function. Nested graph attributes inherit that table. Node-local versions
//! and conflicting local graph imports that cannot be represented are rejected
//! with their nested location instead of silently changing operator semantics.
//!
//! ### STRING attributes are byte-preserving (§55.3/§55.4)
//!
//! ONNX `STRING` attributes are arbitrary byte strings — a compiled-vendor blob,
//! a relative path, or text — that are not guaranteed to be valid UTF-8. The IR
//! stores them as raw bytes ([`Attribute::String`](nxrt_ir::Attribute)),
//! so both decode and encode round-trip the bytes exactly with **zero** op or
//! attribute-name knowledge. The `EPContext` `ep_cache_context` opaque blob is
//! preserved purely by this generic mechanism — the encoder contains no
//! op-specific branch.
//!
//! ## Fields deliberately not encoded
//!
//! The IR `Graph` does not model these, so they cannot be reproduced and are
//! emitted with export defaults:
//!
//! * `TrainingInfoProto` and quantization annotations (not represented in the
//!   IR). Model-local functions are retained and re-emitted;
//! * nested `GraphProto.name` values — the IR does not retain graph names for
//!   control-flow bodies, so unnamed graphs receive the valid name `nxrt_graph`.

mod attributes;
mod names;
use attributes::{ExportAttribute, ExportAttributes};
use names::{ExportNames, GraphNames};

use std::collections::{HashMap, HashSet};
use std::path::Path;

use prost::Message;

use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, TensorData, TypeProto, ValueId, WeightRef};

use crate::LoaderError;
use crate::proto::onnx::{
    self, AttributeProto, FunctionProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto,
    StringStringEntryProto, TensorProto, TensorShapeProto, ValueInfoProto,
    attribute_proto::AttributeType, tensor_shape_proto, type_proto,
};
use crate::weights::WeightStore;

/// Default ONNX `ir_version` stamped when [`ModelMetadata`] does not override it
/// (IR version 11, matching the maintained-fixture floor enforced by
/// `onnx-std`'s `fixture_ir_opset_guard` and paired with default opset 24).
pub const DEFAULT_IR_VERSION: i64 = 11;

/// Default `ai.onnx` opset stamped for a graph that declares no default-domain
/// opset import (IR >= 3 requires one). Kept in lock-step with
/// [`DEFAULT_IR_VERSION`] and the maintained-fixture opset floor (24).
pub const DEFAULT_OPSET_VERSION: i64 = 24;

/// Model-level metadata that the IR [`Graph`] does not itself carry.
///
/// Except for `ir_version`, the load path does not retain these on `Graph`, so
/// a caller that wants a faithful `ModelProto` supplies them here. All fields
/// default to empty/zero except [`ir_version`](ModelMetadata::ir_version).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelMetadata {
    /// `ModelProto.ir_version`.
    pub ir_version: i64,
    /// `ModelProto.producer_name`.
    pub producer_name: String,
    /// `ModelProto.producer_version`.
    pub producer_version: String,
    /// `ModelProto.domain`.
    pub domain: String,
    /// `ModelProto.model_version`.
    pub model_version: i64,
    /// `ModelProto.doc_string`.
    pub doc_string: Option<String>,
    /// `GraphProto.name` for the top-level graph.
    pub graph_name: String,
    /// `ModelProto.metadata_props` (`key → value`), emitted in order.
    pub metadata_props: Vec<(String, String)>,
}

impl Default for ModelMetadata {
    fn default() -> Self {
        Self {
            ir_version: DEFAULT_IR_VERSION,
            producer_name: String::new(),
            producer_version: String::new(),
            domain: String::new(),
            model_version: 0,
            doc_string: None,
            graph_name: String::new(),
            metadata_props: Vec::new(),
        }
    }
}

/// An IR [`Graph`] bundled with the model-level metadata and live weight bytes
/// needed to encode a complete ONNX `ModelProto`.
///
/// Construct with [`Model::new`] and refine via [`Model::with_metadata`] /
/// [`Model::with_weights`]. A [`WeightStore`] is required only when the graph
/// has `External`-backed initializers (inline initializers carry their own
/// bytes).
pub struct Model<'a> {
    /// The graph to encode.
    pub graph: &'a Graph,
    /// Model-level metadata (see [`ModelMetadata`]).
    pub metadata: ModelMetadata,
    /// Live weight store backing any [`WeightRef::External`] initializers.
    pub weights: Option<&'a WeightStore>,
}

impl<'a> Model<'a> {
    /// A model over `graph` with default metadata and no external weight store.
    ///
    /// **Note on defaulted metadata:** the load path does not preserve
    /// other model-level metadata, so a model built this way retains the graph's
    /// IR version (or [`DEFAULT_IR_VERSION`]) and stamps empty producer /
    /// version fields, while retaining custom `metadata_props`. A rewrite path that must reproduce the
    /// original model faithfully should capture the source metadata and pass it
    /// via [`Model::with_metadata`] rather than relying on these defaults.
    pub fn new(graph: &'a Graph) -> Self {
        let mut metadata = ModelMetadata {
            ir_version: graph.ir_version.unwrap_or(DEFAULT_IR_VERSION),
            metadata_props: graph
                .model_metadata_props
                .iter()
                .map(|entry| (entry.key.clone(), entry.value.clone()))
                .collect(),
            ..ModelMetadata::default()
        };
        if !graph.name.is_empty() {
            metadata.graph_name = graph.name.clone();
        }
        Self {
            graph,
            metadata,
            weights: None,
        }
    }

    /// Attach model-level metadata.
    pub fn with_metadata(mut self, metadata: ModelMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Attach the live [`WeightStore`] backing external initializers.
    pub fn with_weights(mut self, weights: &'a WeightStore) -> Self {
        self.weights = Some(weights);
        self
    }
}

/// Encode `model` into serialized ONNX protobuf bytes.
/// Refuse to write a graph whose nodes disagree with its opset imports.
///
/// `Node::version` lets a rewrite emit a newer standard operator without
/// claiming the rest of the graph was upgraded with it, which is what makes
/// mixed-opset transformations possible. ONNX's protobuf has nowhere to put
/// it, so writing such a graph out would silently produce a model asserting
/// the wrong version for that operator.
///
/// Checked here rather than at each caller: this is the single funnel every
/// serialisation path goes through, so no future writer can bypass it.
fn reject_unrepresentable_node_versions(
    graph: &Graph,
    imports: &HashMap<String, u64>,
    scope: &str,
) -> Result<(), LoaderError> {
    let mut local_imports = HashMap::with_capacity(graph.opset_imports().len());
    for (domain, &version) in graph.opset_imports() {
        let domain = nxrt_ir::normalize_domain(domain);
        if version == 0 || version > i64::MAX as u64 {
            return Err(names::invalid(
                scope,
                format!(
                    "local domain {domain:?} has invalid opset {version}; declare a positive version representable by ONNX's signed 64-bit import field"
                ),
            ));
        }
        if local_imports.insert(domain, version).is_some() {
            return Err(names::invalid(
                scope,
                format!(
                    "local domain {domain:?} has duplicate canonical opset imports; declare each canonical domain once"
                ),
            ));
        }
    }
    for node in graph.nodes().values() {
        if node.requires_runtime_artifact() {
            return Err(names::invalid(
                scope,
                format!(
                    "node #{} {:?} ({}::{}) requires a runtime-only artifact that ONNX cannot serialize; export the portable source graph or replace the node with its compiled EPContext partition",
                    node.id().0,
                    node.name,
                    node.domain(),
                    node.op_type,
                ),
            ));
        }
        let domain = nxrt_ir::normalize_domain(node.domain());
        let graph_version = imports.get(domain).copied().unwrap_or(0);
        if let Some(node_version) = node.version {
            if u64::try_from(node_version)
                .is_ok_and(|version| version > 0 && version == graph_version)
            {
                continue;
            }
            return Err(LoaderError::NodeVersionNotRepresentable {
                scope: scope.to_owned(),
                node: if node.name.is_empty() {
                    format!("#{}", node.id().0)
                } else {
                    node.name.clone()
                },
                op_type: node.op_type.clone(),
                domain: node.domain().to_owned(),
                node_version,
                graph_version,
            });
        }
        if let Some(&local_version) = local_imports.get(domain)
            && local_version != graph_version
        {
            return Err(names::invalid(
                scope,
                format!(
                    "node #{} {:?} ({}) resolves domain {domain:?} at local opset {local_version}, but the serialized scope imports {graph_version}; align the enclosing model/function imports or preserve this node's intended version explicitly before exporting",
                    node.id().0,
                    node.name,
                    node.op_type
                ),
            ));
        }
    }
    Ok(())
}

pub fn encode_model(model: &Model) -> Result<Vec<u8>, LoaderError> {
    Ok(encode_model_proto(model)?.encode_to_vec())
}

/// Serialize a graph with portable GGUF model-local functions for supported
/// wire operators. Other operators retain their original wire representation.
pub fn encode_gguf_model(model: &Model) -> Result<Vec<u8>, LoaderError> {
    use nxrt_ir::{ai_ggml, dequantize_packed::Format, gguf_functions};

    let mut proto = encode_model_proto(model)?;
    let mut existing = proto
        .functions
        .iter()
        .map(|function| {
            (
                nxrt_ir::ModelFunctionKey::from_function(function),
                function.clone(),
            )
        })
        .collect::<std::collections::HashMap<_, _>>();
    let Some(graph) = proto.graph.as_mut() else {
        return Ok(proto.encode_to_vec());
    };
    let ranks: HashMap<_, _> = graph
        .input
        .iter()
        .chain(&graph.value_info)
        .filter_map(|value| {
            let Some(onnx::type_proto::Value::TensorType(tensor)) =
                value.r#type.as_ref().and_then(|value| value.value.as_ref())
            else {
                return None;
            };
            Some((value.name.as_str(), tensor.shape.as_ref()?.dim.len()))
        })
        .collect();
    let mut names = ExportNames::new(model.graph)?;
    let graph_names = GraphNames::new(model.graph, &mut names, "model graph", None)?;
    let captures = names.captured_inputs(model.graph, &graph_names);
    let order = model
        .graph
        .topological_order_with_captured_inputs(&captures)
        .map_err(|error| LoaderError::GraphBuild(error.to_string()))?;
    let mut shared_bodies = HashMap::new();
    let mut converted = false;
    for (node, id) in graph.node.iter_mut().zip(order) {
        if node.domain != ai_ggml::DOMAIN || !node.overload.is_empty() {
            continue;
        }
        let source_node = model.graph.node(id);
        let port_dtype = |slot: Option<nxrt_ir::ValueId>, default: DataType| {
            slot.map(|val| model.graph.value(val).dtype())
                .filter(|&dt| dt != DataType::Undefined)
                .unwrap_or(default)
        };
        let function = (|| {
            if node.output.len() != 1 {
                return None;
            }
            let attr = |name: &str| node.attribute.iter().find(|attr| attr.name == name);
            if attr("activation_arithmetic")
                .is_some_and(|attr| attr.s.as_deref().unwrap_or(&[]) != b"float32")
            {
                return None;
            }
            let format = |name| {
                attr(name)
                    .and_then(|attr| std::str::from_utf8(attr.s.as_deref().unwrap_or(&[])).ok())
                    .and_then(Format::parse)
            };
            let shape = |name| attr(name).map(|attr| attr.ints.as_slice());
            let explicit_output_dtype = attr("output_dtype")
                .and_then(|attr| i32::try_from(attr.i.unwrap_or(0)).ok())
                .and_then(DataType::from_onnx);
            let y_dtype = explicit_output_dtype.unwrap_or_else(|| {
                port_dtype(
                    source_node.outputs().first().copied().flatten(),
                    DataType::Float32,
                )
            });
            match node.op_type.as_str() {
                ai_ggml::MUL_MAT if node.input.len() == 2 && node.attribute.is_empty() => {
                    let x_dtype = port_dtype(
                        source_node.inputs().first().copied().flatten(),
                        DataType::Float32,
                    );
                    let w_id = source_node.inputs().get(1).copied().flatten()?;
                    let w_val = model.graph.value(w_id);
                    let w_dtype = w_val.dtype();
                    if !matches!(w_dtype, DataType::Float16 | DataType::BFloat16) {
                        return None;
                    }
                    let [width, depth] = w_val.tensor_shape()?.as_slice() else {
                        return None;
                    };
                    let (width, depth) = (
                        i64::try_from(width.as_static()?).ok()?,
                        i64::try_from(depth.as_static()?).ok()?,
                    );
                    gguf_functions::HalfMulMat {
                        weight_dtype: w_dtype,
                        width,
                        depth,
                        activation_dtype: x_dtype,
                        output_dtype: y_dtype,
                    }
                    .function()
                }
                ai_ggml::MUL_MAT
                    if node.input.len() == 2
                        && node.attribute.iter().all(|attr| {
                            matches!(
                                attr.name.as_str(),
                                "format" | "shape" | "output_dtype" | "activation_arithmetic"
                            )
                        }) =>
                {
                    let (Some(format), Some([width, depth])) = (format("format"), shape("shape"))
                    else {
                        return None;
                    };
                    let x_dtype = port_dtype(
                        source_node.inputs().first().copied().flatten(),
                        DataType::Float32,
                    );
                    gguf_functions::packed_mul_mat_typed(format, *width, *depth, x_dtype, y_dtype)
                }
                ai_ggml::GET_ROWS
                    if node.input.len() == 2
                        && node.attribute.iter().all(|attr| {
                            matches!(attr.name.as_str(), "format" | "shape" | "output_dtype")
                        }) =>
                {
                    let (Some(format), Some(dims)) = (format("format"), shape("shape")) else {
                        return None;
                    };
                    if dims.len() < 2 || dims.len() > 4 {
                        return None;
                    }
                    gguf_functions::PackedGetRows {
                        format,
                        shape: dims.to_vec(),
                        batch_dims: (dims.len() - 2) as i64,
                        output_dtype: y_dtype,
                    }
                    .function()
                }
                ai_ggml::DEQUANTIZE
                    if node.input.len() == 1
                        && node.attribute.iter().all(|attr| {
                            matches!(attr.name.as_str(), "format" | "shape" | "output_dtype")
                        }) =>
                {
                    let (Some(format), Some(dims)) = (format("format"), shape("shape")) else {
                        return None;
                    };
                    gguf_functions::PackedDequantize {
                        format,
                        shape: dims.to_vec(),
                        output_dtype: y_dtype,
                    }
                    .function()
                }
                ai_ggml::MUL_MAT_ID | ai_ggml::MUL_MAT_ID_SWIGLU
                    if ranks.get(node.input.first()?.as_str()) == Some(&2) =>
                {
                    let (ports, up) = if node.op_type == ai_ggml::MUL_MAT_ID {
                        (3, None)
                    } else {
                        (4, Some(format("up_format")?))
                    };
                    if node.input.len() != ports
                        || !node.attribute.iter().all(|attr| {
                            matches!(attr.name.as_str(), "format" | "shape" | "output_dtype")
                                || (up.is_some() && attr.name == "up_format")
                                || (up.is_none() && attr.name == "activation_arithmetic")
                        })
                    {
                        return None;
                    }
                    let shape = <[i64; 3]>::try_from(shape("shape")?).ok()?;
                    let x_dtype = port_dtype(
                        source_node.inputs().first().copied().flatten(),
                        DataType::Float32,
                    );
                    gguf_functions::PackedRouted {
                        gate: format("format")?,
                        up,
                        shape,
                        skip_minus_one: true,
                    }
                    .function_typed(x_dtype, y_dtype)
                }
                ai_ggml::PACKED_EXPERT_MLP
                    if node.input.len() == 6
                        && ranks.get(node.input[0].as_str()) == Some(&2)
                        && node.attribute.iter().all(|attr| {
                            matches!(
                                attr.name.as_str(),
                                "format"
                                    | "shape"
                                    | "up_format"
                                    | "down_format"
                                    | "down_shape"
                                    | "mixture_selections"
                                    | "output_dtype"
                            )
                        }) =>
                {
                    let (
                        Some(gate),
                        Some(up),
                        Some(down),
                        Some([experts, hidden, depth]),
                        Some([down_experts, width, down_hidden]),
                        Some(selections),
                    ) = (
                        format("format"),
                        format("up_format"),
                        format("down_format"),
                        shape("shape"),
                        shape("down_shape"),
                        attr("mixture_selections"),
                    )
                    else {
                        return None;
                    };
                    if experts != down_experts || hidden != down_hidden {
                        return None;
                    }
                    let x_dtype = port_dtype(
                        source_node.inputs().first().copied().flatten(),
                        DataType::Float32,
                    );
                    gguf_functions::PackedExpertMlp {
                        formats: [gate, up, down],
                        experts: *experts,
                        hidden: *hidden,
                        depth: *depth,
                        width: *width,
                        selections: selections.i.unwrap_or(0),
                    }
                    .function_typed(x_dtype, y_dtype)
                }
                _ => None,
            }
        })()
        .or_else(|| standard_gguf_function(model.graph, source_node));
        let Some(mut function) = function else {
            continue;
        };
        if function.overload.starts_with("lowered_") {
            let proposed = std::mem::take(&mut function.overload);
            let signature = function.encode_to_vec();
            function.overload = shared_bodies.entry(signature).or_insert(proposed).clone();
        }

        let key = nxrt_ir::ModelFunctionKey::from_function(&function);
        match existing.get(&key) {
            Some(previous) if previous != &function => {
                return Err(LoaderError::GraphBuild(format!(
                    "model already defines a different {}::{} overload {:?}",
                    function.domain, function.name, function.overload
                )));
            }
            Some(_) => {}
            None => {
                existing.insert(key, function.clone());
                proto.functions.push(function.clone());
            }
        }
        node.domain = function.domain;
        node.op_type = function.name;
        node.overload = function.overload;
        node.attribute.clear();
        node.input.retain(|name| !name.is_empty());
        node.output.retain(|name| !name.is_empty());
        converted = true;
    }
    if converted {
        if let Some(import) = proto
            .opset_import
            .iter()
            .find(|import| import.domain == gguf_functions::DOMAIN)
        {
            if import.version != gguf_functions::VERSION {
                return Err(LoaderError::GraphBuild(
                    "pkg.gguf model functions require opset 1".into(),
                ));
            }
        } else {
            proto.opset_import.push(OperatorSetIdProto {
                domain: gguf_functions::DOMAIN.into(),
                version: gguf_functions::VERSION,
            });
        }
        proto.ir_version = proto.ir_version.max(10);
    }
    Ok(proto.encode_to_vec())
}

/// Materialize existing standard lowerings as call-local functions. The body
/// has one ONNX import, so supported revisions must share a compatible import.
fn standard_gguf_function(source: &Graph, call: &Node) -> Option<FunctionProto> {
    use nxrt_ir::{ai_ggml, gguf_functions};

    let mut body = Graph::new();
    body.set_opset_imports(source.opset_imports().clone());
    let mut lowered = call.clone();
    lowered.name.clear();
    let mut lowered_inputs = lowered.inputs().to_vec();
    let mut lowered_outputs = lowered.outputs().to_vec();
    for (is_input, slots) in [(true, &mut lowered_inputs), (false, &mut lowered_outputs)] {
        for (index, slot) in slots.iter_mut().enumerate() {
            let Some(original) = *slot else { continue };
            let value = source.value(original);
            let name = if is_input { "input" } else { "output" };
            let id = body.create_named_value(
                format!("{name}_{index}"),
                value.dtype(),
                value.shape().to_vec(),
            );
            if !source.value_shape_is_known(original) {
                body.mark_value_shape_unknown(id);
            }
            if !source.value_type_is_known(original) {
                body.mark_value_type_unknown(id);
            }
            if is_input {
                body.add_input(id);
            } else {
                body.add_output(id);
            }
            *slot = Some(id);
        }
    }
    lowered.set_inputs(lowered_inputs);
    lowered.set_outputs(lowered_outputs);
    ai_ggml::lower_portable_body(&mut body, lowered)?;
    let version = gguf_body_version(&body)?;
    set_gguf_body_version(&mut body, version)?;
    let proto = encode_model_proto(&Model::new(&body)).ok()?.graph?;
    let mut node = Vec::with_capacity(proto.initializer.len() + proto.node.len());
    for tensor in proto.initializer {
        node.push(NodeProto {
            op_type: "Constant".into(),
            output: vec![tensor.name.clone()],
            attribute: vec![AttributeProto {
                name: "value".into(),
                r#type: AttributeType::Tensor as i32,
                t: Some(tensor),
                ..Default::default()
            }],
            ..Default::default()
        });
    }
    node.extend(proto.node);
    Some(FunctionProto {
        domain: gguf_functions::DOMAIN.into(),
        name: call.op_type.clone(),
        overload: format!("lowered_{}", call.id().0),
        input: proto.input.into_iter().map(|value| value.name).collect(),
        output: proto.output.into_iter().map(|value| value.name).collect(),
        node,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: version as i64,
        }],
        ..Default::default()
    })
}

fn gguf_body_version(graph: &Graph) -> Option<u64> {
    if !graph.sparse_initializers().is_empty() {
        return None;
    }
    let local = graph.nodes().values().try_fold(1, |max, node| {
        if node.is_default_domain() && node.overload.is_empty() {
            Some(max.max(graph.effective_opset(node)?))
        } else {
            None
        }
    })?;
    graph
        .subgraphs()
        .values()
        .try_fold(local, |max, body| Some(max.max(gguf_body_version(body)?)))
}

fn set_gguf_body_version(graph: &mut Graph, version: u64) -> Option<()> {
    let ids: Vec<_> = graph.nodes().keys().collect();
    for id in ids {
        let node = graph.node(id);
        let from = graph.effective_opset(node)?;
        if from != version && !portable_gguf_revision(node, from, version) {
            return None;
        }
        graph.node_mut(id).set_version(Some(version as i64));
    }
    graph.clear_opset_imports();
    graph.set_opset_import(String::new(), version);
    for body in graph.subgraph_values_mut() {
        set_gguf_body_version(body, version)?;
    }
    Some(())
}

// These revisions preserve the signatures and arithmetic used by the lowering.
// Expand, Gather and Unsqueeze use their tensor-input forms. Where and ReduceSum
// use their existing input forms, including the latter's axes tensor.
fn portable_gguf_revision(node: &Node, from: u64, to: u64) -> bool {
    let baseline = match node.op_type.as_str() {
        "Softplus" => 1,
        // Elementwise operators with unchanged FLOAT arithmetic. Later revisions
        // widen type support without changing the existing operands.
        "Abs" | "Add" | "Div" | "Erf" | "Exp" | "Log" | "Mul" | "Neg" | "Sqrt" | "Sub" | "Tanh"
        | "Cos" | "Sin" | "Sigmoid" => 7,
        "MatMul" | "Max" | "Min" | "Where" => 9,
        "AveragePool" | "Conv" | "ConvTranspose" | "MaxPool" | "Range" | "TopK" => 11,
        "ArgMax" => 12,
        "Cast" | "Clip" | "Concat" | "Equal" | "Expand" | "Gather" | "GatherND" | "Greater"
        | "Less" | "Pad" | "ReduceSum" | "Relu" | "Slice" | "Softmax" | "Squeeze" | "Transpose"
        | "Unsqueeze" | "Identity" | "GatherElements" | "LogSoftmax" | "Loop" | "Mod"
        | "ScatterND" | "Tile" => 13,
        "Reshape" | "Trilu" => 14,
        "Shape" => 15,
        "ReduceMax" | "ReduceMean" | "ReduceMin" | "Scan" | "ScatterElements" => 18,
        "Attention" => 24,
        _ => return false,
    };
    from >= baseline && to <= 29
}

/// Encode `model` and write the serialized bytes to `path`.
pub fn write_model(model: &Model, path: impl AsRef<Path>) -> Result<(), LoaderError> {
    let bytes = encode_model(model)?;
    let path = path.as_ref();
    std::fs::write(path, bytes).map_err(|source| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Build the [`ModelProto`] for `model` without serialising it (useful when the
/// caller wants to mutate the proto before encoding, e.g. the §55.4 writer
/// splicing in `EPContext` nodes).
pub fn encode_model_proto(model: &Model) -> Result<ModelProto, LoaderError> {
    project_model(model, Initializers::Export(model.weights))
}

/// Digest the generated graph before keyed weight binding. The caller must
/// separately bind the admitted containers and key mapping. Only this digest
/// can leave the projection: unresolved declarations are never exported.
pub fn keyed_graph_digest(graph: &Graph) -> Result<[u8; 32], LoaderError> {
    use sha2::{Digest, Sha256};
    let model = project_model(&Model::new(graph), Initializers::KeyedIdentity)?;
    Ok(Sha256::digest(model.encode_to_vec()).into())
}

#[derive(Clone, Copy)]
enum Initializers<'a> {
    Export(Option<&'a WeightStore>),
    KeyedIdentity,
}

fn project_model(model: &Model, weights: Initializers<'_>) -> Result<ModelProto, LoaderError> {
    let meta = &model.metadata;
    let mut names = ExportNames::new(model.graph)?;

    // Opset imports sorted by domain for deterministic output.
    let mut opset_import: Vec<OperatorSetIdProto> = model
        .graph
        .opset_imports()
        .iter()
        .map(|(domain, &version)| OperatorSetIdProto {
            domain: domain.clone(),
            version: version as i64,
        })
        .collect();
    if meta.ir_version >= 3
        && !opset_import
            .iter()
            .any(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
    {
        // IR >= 3 requires a default-domain import even for an empty graph.
        opset_import.push(OperatorSetIdProto {
            domain: String::new(),
            version: DEFAULT_OPSET_VERSION,
        });
    }
    opset_import.sort_by(|a, b| a.domain.cmp(&b.domain));
    let imports = crate::graph_builder::import_opsets(&opset_import, "model export")?;
    let graph = encode_graph_proto(
        model.graph,
        weights,
        &meta.graph_name,
        &mut names,
        None,
        &ExportScope {
            imports: &imports,
            path: &format!("model graph {:?}", meta.graph_name),
        },
    )?;

    let metadata_props = meta
        .metadata_props
        .iter()
        .map(|(key, value)| StringStringEntryProto {
            key: key.clone(),
            value: value.clone(),
        })
        .collect();
    let mut function_entries: Vec<_> = model.graph.model_functions.iter().collect();
    function_entries.sort_by_key(|(key, _)| *key);
    let functions = function_entries
        .into_iter()
        .map(|(_, function)| encode_function_proto(function, weights, &mut names))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(ModelProto {
        ir_version: meta.ir_version,
        opset_import,
        producer_name: meta.producer_name.clone(),
        producer_version: meta.producer_version.clone(),
        domain: meta.domain.clone(),
        model_version: meta.model_version,
        doc_string: meta.doc_string.clone().unwrap_or_default(),
        graph: Some(graph),
        metadata_props,
        functions,
        ..Default::default()
    })
}

/// Project the executable model-function IR body back to its declaration ABI.
/// Reject local initializer storage and conflicting import scopes, which a
/// FunctionProto cannot encode independently of its declaration.
pub fn encode_model_function(
    function: &nxrt_ir::ModelFunction,
) -> Result<FunctionProto, LoaderError> {
    let imports = crate::graph_builder::import_opsets(
        &function.declaration.opset_import,
        "model-local function verification",
    )?;
    if !function.body.initializers().is_empty() || function.body.opset_imports() != &imports {
        return Err(LoaderError::GraphBuild(
            "model-local function body has initializers or imports inconsistent with its declaration".into(),
        ));
    }
    let mut names = ExportNames::new(&function.body)?;
    encode_function_proto(function, Initializers::Export(None), &mut names)
}

fn encode_function_proto<'a>(
    function: &'a nxrt_ir::ModelFunction,
    weights: Initializers<'_>,
    names: &mut ExportNames<'a>,
) -> Result<FunctionProto, LoaderError> {
    let scope = format!(
        "function {}::{} [{}]",
        function.declaration.domain, function.declaration.name, function.declaration.overload
    );
    let imports = crate::graph_builder::import_opsets(&function.declaration.opset_import, &scope)?;
    let mut declaration = function.declaration.clone();
    let encoded = encode_graph_proto(
        &function.body,
        weights,
        "",
        names,
        Some(&function.declaration),
        &ExportScope {
            imports: &imports,
            path: &scope,
        },
    )?;
    declaration.node = encoded.node;
    Ok(declaration)
}

/// ONNX graph attributes inherit imports; only a model or function introduces
/// an import scope. Diagnostic paths are independent of serialized graph names.
struct ExportScope<'a> {
    imports: &'a HashMap<String, u64>,
    path: &'a str,
}

/// Encode one lexical graph scope, keeping its live edges distinct from holes.
fn encode_graph_proto<'a>(
    graph: &'a Graph,
    weights: Initializers<'_>,
    name: &str,
    allocator: &mut ExportNames<'a>,
    formal: Option<&'a FunctionProto>,
    scope: &ExportScope,
) -> Result<GraphProto, LoaderError> {
    reject_unrepresentable_node_versions(graph, scope.imports, scope.path)?;
    let names = GraphNames::new(graph, allocator, scope.path, formal)?;
    let attributes = ExportAttributes::new(graph)?;
    // 1. Initializers, ordered by value id for determinism.
    let mut init_ids: Vec<ValueId> = graph.initializers().keys().copied().collect();
    init_ids.sort_by_key(|v| v.0);
    let mut initializer = Vec::with_capacity(init_ids.len());
    for vid in &init_ids {
        let weight = &graph.initializers()[vid];
        let iname = names.get(*vid).to_string();
        let mut encoded = encode_weight(iname, weight, weights)?;
        encoded.metadata_props = graph.value(*vid).initializer_metadata_props.clone();
        initializer.push(encoded);
    }

    // 2. Graph inputs / outputs as ValueInfoProtos.
    let input: Vec<ValueInfoProto> = graph
        .inputs()
        .iter()
        .map(|&vid| encode_value_info(graph, vid, &names))
        .collect();
    let output: Vec<ValueInfoProto> = graph
        .outputs()
        .iter()
        .map(|&vid| encode_value_info(graph, vid, &names))
        .collect();

    // 3. Include live anonymous edges under their assigned export names.
    // Unreferenced anonymous arena values are omitted; None slots stay holes.
    let mut excluded: HashSet<ValueId> = HashSet::new();
    excluded.extend(graph.inputs().iter().copied());
    excluded.extend(graph.outputs().iter().copied());
    excluded.extend(
        init_ids
            .iter()
            .copied()
            .filter(|&id| graph.value(id).metadata_props.is_empty()),
    );
    excluded.extend(
        graph
            .sparse_initializers()
            .keys()
            .copied()
            .filter(|&id| graph.value(id).metadata_props.is_empty()),
    );
    let mut value_info = Vec::new();
    for (vid, _) in graph.values().iter() {
        if excluded.contains(&vid) {
            continue;
        }
        if names.contains(vid) {
            value_info.push(encode_value_info(graph, vid, &names));
        }
    }

    // 4. Arena slots can be reused by rewrites. Order by live positional and
    // effective lexical edges, using the same borrowed bodies as the encoder.
    let captures = allocator.captured_inputs(graph, &names);
    let order = graph.topological_order_with_captured_inputs(&captures).map_err(|_| {
        names::invalid(scope.path, "dataflow or lexical captures contain a cycle; disconnect the cyclic edge or capture before exporting".into())
    })?;
    let mut node = Vec::with_capacity(graph.num_nodes());
    for id in order {
        let n = graph.node(id);
        node.push(encode_node(
            n,
            weights,
            &names,
            allocator,
            &attributes,
            scope,
        )?);
    }

    Ok(GraphProto {
        node,
        name: if name.is_empty() { "nxrt_graph" } else { name }.to_string(),
        initializer,
        sparse_initializer: {
            let mut initializers: Vec<_> = graph.sparse_initializers().iter().collect();
            initializers.sort_by_key(|(id, _)| id.0);
            initializers
                .into_iter()
                .map(|(id, sparse)| {
                    let mut sparse = sparse.clone();
                    if let Some(values) = &mut sparse.values {
                        values.name = names.get(*id).to_string();
                    }
                    sparse
                })
                .collect()
        },
        input,
        output,
        value_info,
        ..Default::default()
    })
}

/// Encode a single node into a `NodeProto`.
fn encode_node<'a>(
    node: &'a Node,
    weights: Initializers<'_>,
    names: &GraphNames<'a>,
    allocator: &mut ExportNames<'a>,
    attributes: &ExportAttributes<'a>,
    scope: &ExportScope,
) -> Result<NodeProto, LoaderError> {
    let input: Vec<String> = node
        .inputs()
        .iter()
        .map(|slot| match slot {
            Some(vid) => names.get(*vid).to_string(),
            None => String::new(),
        })
        .collect();
    let output: Vec<String> = node
        .outputs()
        .iter()
        .map(|slot| match slot {
            Some(vid) => names.get(*vid).to_string(),
            None => String::new(),
        })
        .collect();

    let mut attribute = Vec::new();
    for (key, value) in attributes.for_node(node)? {
        attribute.push(encode_attribute(
            key, value, weights, allocator, scope, node,
        )?);
    }

    Ok(NodeProto {
        input,
        output,
        name: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().to_owned(),
        overload: node.overload.clone(),
        attribute,
        doc_string: node.doc_string.clone().unwrap_or_default(),
        ..Default::default()
    })
}

/// Encode one IR [`Attribute`] into an `AttributeProto`, setting the `type`
/// discriminator to match the populated field (required for IR ≥ 0.0.2).
fn encode_attribute<'a>(
    name: &str,
    attr: ExportAttribute<'a>,
    weights: Initializers<'_>,
    allocator: &mut ExportNames<'a>,
    scope: &ExportScope,
    node: &Node,
) -> Result<AttributeProto, LoaderError> {
    let mut ap = AttributeProto {
        name: name.to_string(),
        ..Default::default()
    };
    // Build diagnostic paths only for graph-valued attributes.
    let body_path = || {
        format!(
            "{} / node {} ({}) attribute {name:?}",
            scope.path,
            node.id().0,
            node.op_type
        )
    };
    let attr = match attr {
        ExportAttribute::Graph(body) => {
            ap.g = Some(encode_graph_proto(
                body,
                weights,
                "",
                allocator,
                None,
                &ExportScope {
                    imports: scope.imports,
                    path: &body_path(),
                },
            )?);
            ap.r#type = AttributeType::Graph as i32;
            return Ok(ap);
        }
        ExportAttribute::Graphs(bodies) => {
            ap.graphs = bodies
                .into_iter()
                .enumerate()
                .map(|(index, body)| {
                    encode_graph_proto(
                        body,
                        weights,
                        "",
                        allocator,
                        None,
                        &ExportScope {
                            imports: scope.imports,
                            path: &format!("{}[{index}]", body_path()),
                        },
                    )
                })
                .collect::<Result<_, _>>()?;
            ap.r#type = AttributeType::Graphs as i32;
            return Ok(ap);
        }
        ExportAttribute::Value(value) => value,
    };
    match attr {
        Attribute::Ref { name, kind } => {
            ap.ref_attr_name = name.clone();
            ap.r#type = *kind as i32;
        }
        Attribute::Int(v) => {
            ap.i = Some(*v);
            ap.r#type = AttributeType::Int as i32;
        }
        Attribute::Float(v) => {
            ap.f = Some(*v);
            ap.r#type = AttributeType::Float as i32;
        }
        Attribute::String(s) => {
            ap.s = Some(s.clone());
            ap.r#type = AttributeType::String as i32;
        }
        Attribute::Ints(v) => {
            ap.ints = v.clone();
            ap.r#type = AttributeType::Ints as i32;
        }
        Attribute::Floats(v) => {
            ap.floats = v.clone();
            ap.r#type = AttributeType::Floats as i32;
        }
        Attribute::Strings(v) => {
            ap.strings = v.clone();
            ap.r#type = AttributeType::Strings as i32;
        }
        Attribute::Tensor(t) => {
            ap.t = Some(encode_tensor(t));
            ap.r#type = AttributeType::Tensor as i32;
        }
        Attribute::Tensors(tensors) => {
            ap.tensors = tensors.iter().map(encode_tensor).collect();
            ap.r#type = AttributeType::Tensors as i32;
        }
        Attribute::Graph(_) | Attribute::Graphs(_) => {
            unreachable!("graph attributes are classified before encoding")
        }
        Attribute::TypeProto(tp) => {
            ap.tp = Some(encode_type_proto(tp));
            ap.r#type = AttributeType::TypeProto as i32;
        }
        Attribute::TypeProtos(types) => {
            ap.type_protos = types.iter().map(encode_type_proto).collect();
            ap.r#type = AttributeType::TypeProtos as i32;
        }
        Attribute::SparseTensor(tensor) => {
            ap.sparse_tensor = Some(encode_sparse_tensor(tensor));
            ap.r#type = AttributeType::SparseTensor as i32;
        }
        Attribute::SparseTensors(tensors) => {
            ap.sparse_tensors = tensors.iter().map(encode_sparse_tensor).collect();
            ap.r#type = AttributeType::SparseTensors as i32;
        }
    }
    Ok(ap)
}

/// Encode a [`TensorData`] into a `TensorProto`, preserving raw little-endian
/// bytes (or `STRING` payloads) byte-exactly.
fn encode_tensor(t: &TensorData) -> TensorProto {
    let mut tp = TensorProto {
        dims: t.dims.iter().map(|&d| d as i64).collect(),
        data_type: t.dtype.to_onnx(),
        name: t.name.clone().unwrap_or_default(),
        ..Default::default()
    };
    if t.dtype == DataType::String {
        tp.string_data = t.strings.to_vec();
    } else {
        tp.raw_data = t.data.to_vec();
    }

    tp
}

fn encode_sparse_tensor(tensor: &nxrt_ir::SparseTensorData) -> onnx::SparseTensorProto {
    onnx::SparseTensorProto {
        values: Some(encode_tensor(&tensor.values)),
        indices: Some(encode_tensor(&tensor.indices)),
        dims: tensor.dims.iter().map(|&dim| dim as i64).collect(),
    }
}

/// Encode an initializer [`WeightRef`] into a `TensorProto` named `name`.
///
/// Inline weights are emitted directly; external weights are materialised inline
/// (as `raw_data`) from the provided [`WeightStore`]. Preserving the external
/// `data_location` reference on write is a follow-up (see the decision note).
fn encode_weight(
    name: String,
    weight: &WeightRef,
    weights: Initializers<'_>,
) -> Result<TensorProto, LoaderError> {
    match weight {
        WeightRef::Unresolved { dtype, dims } if matches!(weights, Initializers::KeyedIdentity) => {
            Ok(TensorProto {
                name,
                data_type: dtype.to_onnx(),
                dims: dims.iter().map(|&d| d as i64).collect(),
                // Keep an unresolved key distinct from an empty inline tensor.
                data_location: onnx::tensor_proto::DataLocation::External as i32,
                ..Default::default()
            })
        }
        WeightRef::Unresolved { dtype, dims } => Err(LoaderError::GraphBuild(format!(
            "initializer {name:?} has unresolved {dtype:?} storage for shape {dims:?}; bind inline or external storage before encoding the model"
        ))),
        WeightRef::Inline(t) => {
            let mut tp = encode_tensor(t);
            tp.name = name;
            Ok(tp)
        }
        WeightRef::External { dtype, dims, .. } => {
            if *dtype == DataType::String {
                return Err(LoaderError::GraphBuild(format!(
                    "external initializer {name:?}: STRING external data is unsupported"
                )));
            }
            let Initializers::Export(store) = weights else {
                return Err(LoaderError::GraphBuild(format!(
                    "external initializer {name:?} requires bound storage; compute the keyed graph digest before binding"
                )));
            };
            let bytes = store.and_then(|s| s.bytes(weight)).ok_or_else(|| {
                LoaderError::GraphBuild(format!(
                    "external initializer {name:?}: weight bytes unavailable \
                     (attach a WeightStore via Model::with_weights)"
                ))
            })?;
            Ok(TensorProto {
                name,
                data_type: dtype.to_onnx(),
                dims: dims.iter().map(|&d| d as i64).collect(),
                raw_data: bytes.to_vec(),
                ..Default::default()
            })
        }
    }
}

/// Encode a value's `(dtype, shape)` into a `ValueInfoProto`.
fn encode_value_info(graph: &Graph, vid: ValueId, names: &GraphNames) -> ValueInfoProto {
    let value = graph.value(vid);
    ValueInfoProto {
        name: names.get(vid).to_string(),
        metadata_props: value.metadata_props.clone(),
        r#type: value.declared_type.clone().or_else(|| {
            graph.value_type_is_known(vid).then(|| {
                let mut tp = encode_tensor_type(graph, value.dtype(), value.shape());
                if !graph.value_shape_is_known(vid)
                    && let Some(type_proto::Value::TensorType(tensor)) = &mut tp.value
                {
                    tensor.shape = None;
                }
                tp
            })
        }),
        ..Default::default()
    }
}

/// Build a tensor `TypeProto` from an element type and shape.
fn encode_tensor_type(graph: &Graph, dtype: DataType, shape: &[Dim]) -> onnx::TypeProto {
    onnx::TypeProto {
        value: Some(type_proto::Value::TensorType(type_proto::Tensor {
            elem_type: dtype.to_onnx(),
            shape: Some(encode_shape(graph, shape)),
        })),
        ..Default::default()
    }
}

/// Encode an IR [`Shape`] into a `TensorShapeProto`. Static dims become
/// `dim_value`; symbolic dims are re-emitted by their interned name as
/// `dim_param`, or as a valueless (unknown) dimension when unnamed.
fn encode_shape(graph: &Graph, shape: &[Dim]) -> TensorShapeProto {
    use tensor_shape_proto::{Dimension, dimension::Value as DV};
    let dim = shape
        .iter()
        .map(|d| {
            let value = match d {
                Dim::Static(n) => Some(DV::DimValue(*n as i64)),
                Dim::Symbolic(sym) => graph
                    .symbol_constraints
                    .get(sym)
                    .and_then(|c| c.name.clone())
                    .map(DV::DimParam),
            };
            Dimension {
                value,
                ..Default::default()
            }
        })
        .collect();
    TensorShapeProto { dim }
}

/// Encode an IR [`TypeProto`] (the inverse of `graph_builder::convert_type_proto`).
fn encode_type_proto(tp: &TypeProto) -> onnx::TypeProto {
    tp.clone()
}

#[cfg(test)]
mod node_version_tests {
    use super::*;
    use nxrt_ir::{DataType, Dim, Node, NodeId};

    fn graph_with_node_version(version: Option<i64>) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(2)]);
        let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(2)]);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Swish", vec![Some(x)], vec![y]);
        node.version = version;
        node.name = "swish".to_string();
        graph.insert_node(node);
        graph
    }

    #[test]
    fn keyed_digest_scopes_unresolved_declarations_to_identity() {
        let mut graph = graph_with_node_version(None);
        let id = graph.inputs()[0];
        let keyed = |n| WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![n],
        };
        graph.set_initializer(id, keyed(2));
        let digest = keyed_graph_digest(&graph).unwrap();
        assert_eq!(digest, keyed_graph_digest(&graph.clone()).unwrap());
        let error = encode_model(&Model::new(&graph)).unwrap_err();
        assert!(error.to_string().contains("unresolved"));

        graph.set_initializer(id, keyed(3));
        assert_ne!(digest, keyed_graph_digest(&graph).unwrap());
        graph.set_initializer(
            id,
            WeightRef::External {
                path: "weights.bin".into(),
                offset: 0,
                length: 8,
                dtype: DataType::Float32,
                dims: vec![2],
            },
        );
        let error = keyed_graph_digest(&graph).unwrap_err();
        assert!(error.to_string().contains("before binding"));
    }

    #[test]
    fn runtime_artifact_is_shared_by_clone_but_never_encoded_in_onnx() {
        struct NativeOwner;
        let mut graph = graph_with_node_version(None);
        let id = graph.nodes().keys().next().unwrap();
        graph.node_mut(id).set_op_type("Identity");
        let original = encode_model(&Model::new(&graph)).unwrap();
        graph
            .node_mut(id)
            .set_runtime_artifact(std::sync::Arc::new(NativeOwner));
        assert!(
            graph
                .clone()
                .node(id)
                .runtime_artifact::<NativeOwner>()
                .is_some()
        );
        let encoded = encode_model(&Model::new(&graph)).unwrap();
        assert_eq!(
            encoded, original,
            "native owners are never model attributes or serialized handles"
        );
        let loaded = crate::load_model_ir_bytes(&encoded, &Default::default()).unwrap();
        assert!(
            loaded
                .nodes()
                .values()
                .all(|node| !node.has_runtime_artifact())
        );
    }

    /// Writing a node whose opset disagrees with the graph must fail loudly.
    ///
    /// ONNX's protobuf has nowhere to record a per-node version, so the value
    /// would simply vanish and the file would assert this operator is at the
    /// graph's version. Nothing downstream could tell — which is exactly why
    /// this refuses rather than truncating.
    #[test]
    fn refuses_to_write_a_node_whose_version_the_format_cannot_hold() {
        let graph = graph_with_node_version(Some(24));
        let error =
            reject_unrepresentable_node_versions(&graph, graph.opset_imports(), "test graph")
                .expect_err("a mixed-version graph must not serialise");
        let text = error.to_string();
        assert!(text.contains("swish"), "must name the node: {text}");
        assert!(text.contains("24"), "must give the node's version: {text}");
        assert!(text.contains("13"), "must give the graph's version: {text}");
        assert!(
            text.contains("serialise before") || text.contains("fusion disabled"),
            "must say how to proceed: {text}"
        );
    }

    /// A node that agrees with the graph, or states nothing, writes normally.
    #[test]
    fn allows_versions_the_format_can_represent() {
        reject_unrepresentable_node_versions(
            &graph_with_node_version(None),
            graph_with_node_version(None).opset_imports(),
            "test graph",
        )
        .expect("an unversioned node is the ordinary case");
        reject_unrepresentable_node_versions(
            &graph_with_node_version(Some(13)),
            graph_with_node_version(Some(13)).opset_imports(),
            "test graph",
        )
        .expect("a node agreeing with the graph loses nothing when written");
    }
}
