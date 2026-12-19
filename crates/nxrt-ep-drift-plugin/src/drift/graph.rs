//! Translate a concrete ONNX graph to one primitive Drift executable.

use std::{
    cell::OnceCell,
    collections::{BTreeSet, HashMap},
    sync::{LazyLock, Mutex},
};

use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView, resources::KernelExecutionContext,
};
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
use nxrt_ir::pattern::{MatchSession, Pattern};
use nxrt_ir::{DataType, Graph, Node, NodeId, ValueId, WeightRef, as_static_shape};
use nxrt_optimizer::recognition::{capture_node, capture_value};
use nxrt_optimizer::{
    ConstantFolding, DeadNodeElimination,
    packed_matmul::PackedMatMulFusion,
    quantized_grouped::{
        PackedGroupedSwiGluFusion, QuantizedGroupedFusion, closed_packed_replacement,
    },
};

use crate::{elementwise::NarrowAddGeometry, scatter::TensorScatterBounds};

use super::{
    Api, Buffer, Device, Dispatch, Result,
    builder::{Binary, Builder, Executable, Scalar, Tensor, Unary, Value},
    ffi, invalid,
    rewrite::{
        closed_options, compile_pattern, is_drift_op, no_artifacts_or_overload, structural_options,
    },
    row_binding::{RowBinding, RowIndexCompiler},
};

static L2_NORMALIZATION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, axes, epsilon) => {
            sq = Mul(x, x)
            sum = ReduceSum(sq, axes)
            shifted = Add(sum, epsilon)
            norm = Sqrt(shifted)
            out = Div(x, norm)
            return out
        }",
    )
});

static FLAT_STREAM_RMS_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(input, expand_shape, scale, target_shape) => {
            expanded = Reshape(input, expand_shape)
            normalized = RMSNormalization(expanded, scale)
            out = Reshape(normalized, target_shape)
            return out
        }",
    )
});

static GATED_RMS_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(input, scale, gate) => {
            norm = RMSNormalization(input, scale)
            sig = Sigmoid(gate)
            out = Mul(norm, sig) | Mul(sig, norm)
            return out
        }",
    )
});

static PACKED_SWIGLU_PAIR_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, gw, uw) => {
            gate_proj = pkg.nxrt._private::PackedMatMul(x, gw)
            swish = Swish(gate_proj)
            up_proj = pkg.nxrt._private::PackedMatMul(x, uw)
            out = Mul(swish, up_proj) | Mul(up_proj, swish)
            return out
        }",
    )
});

static Q8_SCALAR_GATE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, w, gate_scalar) => {
            proj = pkg.nxrt._private::PackedMatMul(x, w)
            out = Mul(proj, gate_scalar) | Mul(gate_scalar, proj)
            return out
        }",
    )
});

static ROUTER_PROJECTION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(scores, k, axes, minimum) => {
            soft = Softmax(scores)
            selected, indices = TopK(soft, k)
            sum = ReduceSum(selected, axes)
            clamped = Clip(sum, minimum)
            weights = Div(selected, clamped)
            return weights, indices
        }",
    )
});

// Consecutive Reshapes can be folded before the EP sees the graph.
static DIRECT_SIGMOID_GATE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(src, data, r2_shape) => {
            permuted = Transpose(src)
            view = Reshape(permuted, r2_shape)
            gate = Sigmoid(view)
            out = Mul(gate, data) | Mul(data, gate)
            return out
        }",
    )
});

static PERMUTED_SIGMOID_GATE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(src, data, r1_shape, r2_shape) => {
            permuted = Transpose(src)
            flat = Reshape(permuted, r1_shape)
            view = Reshape(flat, r2_shape)
            gate = Sigmoid(view)
            out = Mul(gate, data) | Mul(data, gate)
            return out
        }",
    )
});

static SPARSE_INDEXED_ATTENTION_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(q, k, v, indices, axes:slots[0:*], rest:slots[0:*]) => {
            vis = pkg.nxrt._private.drift::IndexVisibility(indices)
            mask = Unsqueeze(vis, ...axes)
            out = Attention(q, k, v, mask, ...rest)
            return out
        }",
    )
});

#[cfg(test)]
pub(crate) fn compile(device: &Device, graph: &Graph) -> Result<Executable> {
    let (executable, index_status, _, _) = compile_graph(
        device,
        graph,
        crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
        &[],
        None,
    )?;
    if index_status.checked {
        return Err(invalid(
            "use the checked graph kernel for bounds-checked indexing",
        ));
    }
    Ok(executable)
}

/// Whether `id` is derivable purely from graph constants and tensor `Shape`
/// metadata (so whole-graph specialization + `ConstantFolding` can resolve it
/// to a static int64 vector without reading runtime tensor values).
fn is_shape_or_const_derived(
    graph: &Graph,
    id: ValueId,
    visited: &mut std::collections::HashSet<ValueId>,
) -> bool {
    if graph.is_constant_initializer(id) {
        return true;
    }
    if !visited.insert(id) {
        return true;
    }
    let Some(pid) = graph.value(id).producer() else {
        return false;
    };
    let p = graph.node(pid);
    if !p.is_default_domain() {
        return false;
    }
    if matches!(p.op_type.as_str(), "Constant" | "Shape") {
        return true;
    }
    // Only admit integer ops that `nxrt_optimizer::ConstantFolding`
    // can evaluate after symbolic specialization resolves `Shape`.
    if matches!(
        p.op_type.as_str(),
        "Concat"
            | "Add"
            | "Sub"
            | "Mul"
            | "Div"
            | "Min"
            | "Max"
            | "Slice"
            | "Gather"
            | "Unsqueeze"
            | "Squeeze"
            | "Reshape"
            | "Identity"
            | "Range"
    ) {
        return p
            .inputs()
            .iter()
            .flatten()
            .all(|&inp| is_shape_or_const_derived(graph, inp, visited));
    }
    false
}

/// Source operator families handled by this compiler or removed by its
/// mandatory Rust rewrites. Concrete shape and operand checks occur in lowering.
fn has_static_int64_param(graph: &Graph, node: &Node, slot: usize) -> bool {
    let Some(id) = node.inputs().get(slot).copied().flatten() else {
        return true;
    };
    let mut visited = std::collections::HashSet::new();
    is_shape_or_const_derived(graph, id, &mut visited)
}

/// Non-strict default whole-partition gate: requires GPU compute and rejects
/// symbolic graphs whose `Slice`/`Reshape`/`Expand`/`Tile`/`Pad` parameters
/// depend on runtime inputs that whole-graph lowering cannot specialize.
pub(crate) fn diagnose_default_rejection(graph: &Graph) -> String {
    if !has_gpu_compute(graph) {
        return "no GPU compute op".into();
    }
    let mut bad = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain() {
            continue;
        }
        match node.op_type.as_str() {
            "Slice" => {
                if let Some(s) = (1..node.inputs().len().min(5))
                    .find(|&s| !has_static_int64_param(graph, node, s))
                {
                    bad.push(format!("Slice {} slot {s}", node.name));
                }
            }
            "Reshape" | "Expand" | "Tile" | "Pad" | "Split"
                if !has_static_int64_param(graph, node, 1) =>
            {
                bad.push(format!("{} {} slot 1", node.op_type, node.name));
            }
            _ => {}
        }
        if bad.len() >= 8 {
            break;
        }
    }
    bad.join(", ")
}

fn specialize_gguf_for_graph(node: &Node) -> Option<Node> {
    let specialized = nxrt_ep_ops::gguf::specialize_verified(node)?;
    if crate::packed_matmul::accepts_graph(&specialized)
        || crate::packed_grouped::accepts_graph(&specialized)
        || crate::packed_codecs::is_dequantize_gather(&specialized, 1)
        || crate::packed_codecs::is_dequantize(&specialized, 29)
    {
        Some(specialized)
    } else {
        None
    }
}

fn is_graph_layer_norm(node: &Node, version: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "LayerNormalization"
        && version >= 17
        && node.outputs().len() == 1
        && node
            .attr("stash_type")
            .and_then(|a| a.as_int())
            .unwrap_or(1)
            == 1
}

fn has_unspecialized_model_function_call(graph: &Graph) -> bool {
    !graph.model_functions.is_empty()
        && graph.nodes().values().any(|node| {
            let key = nxrt_ir::ModelFunctionKey::from_node(node);
            graph.model_functions.contains_key(&key)
                && (nxrt_ir::gguf_functions::verify_model_function_in_catalog(
                    &graph.model_functions,
                    &key,
                )
                .is_none()
                    || specialize_gguf_for_graph(node).is_none())
        })
}

fn admits_grouped_projection<'g>(
    graph: &'g Graph,
    node: &Node,
    matcher: &OnceCell<Option<MatchSession<'g>>>,
    supports_whole_graph: &impl Fn() -> bool,
) -> bool {
    if !crate::grouped_matmul::matches(node) {
        return false;
    }
    // The whole-graph emitter only lowers the packed replacement. Unfused
    // dense banks belong to Drift's standalone GroupedMatMul kernel.
    let Ok((mut folded, replacement)) = nxrt_ir::quantized_grouped::recognize_packed(graph, node)
    else {
        // A newly admitted retained pair needs the whole-graph device contract
        // even when the caller forces whole-partition compilation.
        return retained_grouped_replacement(graph, node, matcher).is_some()
            && supports_whole_graph();
    };
    if !crate::packed_grouped::accepts_graph(&replacement)
        || folded
            .iter()
            .any(|id| graph.node(*id).has_runtime_artifact())
    {
        return false;
    }
    folded.push(node.id());
    matcher
        .get_or_init(|| MatchSession::new(graph).ok())
        .as_ref()
        .is_some_and(|session| {
            let outputs: Vec<_> = node.output_values().collect();
            session.first_escaping_use(&folded, &outputs).is_none()
        })
}

fn retained_grouped_replacement<'g>(
    graph: &'g Graph,
    node: &Node,
    matcher: &OnceCell<Option<MatchSession<'g>>>,
) -> Option<(NodeId, Node)> {
    // This proof owns the retained producer and its projection, not any
    // neighboring kernels. Mixed partitions use ordinary plugin dispatch.
    let [output] = graph.outputs() else {
        return None;
    };
    if graph.num_nodes() != 2 || node.outputs() != [Some(*output)] {
        return None;
    }
    let [_, Some(decoded), _] = node.inputs() else {
        return None;
    };
    let producer = graph.value(*decoded).producer()?;
    let specialized = nxrt_ep_ops::gguf::specialize_packed_dequantize(graph.node(producer))?;
    let session = matcher
        .get_or_init(|| MatchSession::new(graph).ok())
        .as_ref()?;
    let replacement = closed_packed_replacement(graph, session, node, |_| Some(specialized))?;
    if !crate::packed_grouped::accepts_graph(&replacement) {
        return None;
    }
    let [Some(activation), Some(bank), Some(routes)] = replacement.inputs() else {
        return None;
    };
    if graph.value(*routes).dtype() != DataType::Int64
        || graph
            .inputs()
            .iter()
            .any(|id| !replacement.inputs().contains(&Some(*id)))
        || [activation, bank, routes].into_iter().any(|id| {
            !graph.inputs().contains(id)
                && !(graph.is_constant_initializer(*id)
                    && matches!(graph.initializer(*id), Some(WeightRef::Inline(_))))
        })
    {
        return None;
    }
    for &id in [activation, bank, routes, output] {
        tensor(graph, id).ok()?;
    }
    let bank_bytes = graph.value(*bank).shape()[0].as_static()?;
    let [rows, selections]: [usize; 2] = logical_shape(graph, *routes).ok()?.try_into().ok()?;
    crate::packed_grouped::supports_graph_geometry(bank_bytes, rows.checked_mul(selections)?)
        .then_some((producer, replacement))
}

fn admits_source_port(graph: &Graph, id: ValueId) -> bool {
    let value = graph.value(id);
    value.tensor_shape().is_some()
        && matches!(
            value.dtype(),
            DataType::Float32
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Float8E4M3FN
                | DataType::Int64
                | DataType::Uint8
        )
}

fn all_outputs_statically_empty(graph: &Graph) -> bool {
    !graph.outputs().is_empty()
        && graph.outputs().iter().all(|&out| {
            graph
                .value(out)
                .tensor_shape()
                .is_some_and(|shape| shape.iter().any(|dim| dim.as_static() == Some(0)))
        })
}

fn has_half_word_padding(dtype: DataType, bytes: usize) -> bool {
    matches!(dtype, DataType::Float16 | DataType::BFloat16) && bytes % 4 == 2
}

fn widened_f16(graph: &Graph, mut id: ValueId) -> bool {
    while let Some(producer) = graph.value(id).producer().map(|id| graph.node(id)) {
        if !producer.is_default_domain()
            || !producer.overload.is_empty()
            || producer.has_runtime_artifact()
        {
            return false;
        }
        let [Some(input)] = producer.inputs() else {
            return false;
        };
        if matches!(producer.op_type.as_str(), "Transpose" | "Identity") {
            id = *input;
            continue;
        }
        return graph.value(*input).dtype() == DataType::Float16
            && graph
                .effective_opset(producer)
                .and_then(|opset| crate::cast::cast_target(producer, opset))
                == Some(DataType::Float32);
    }
    false
}

fn graph_float_matmul_fits_primitive(graph: &Graph, node: &Node) -> bool {
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return false;
    };
    let [a, b, y] = [a, b, y].map(|&id| graph.value(id));
    if !node.attributes.is_empty()
        || [a, b, y]
            .iter()
            .any(|value| value.dtype() != DataType::Float32)
    {
        return false;
    }
    let (Some(a), Some(b)) = (a.tensor_shape(), b.tensor_shape()) else {
        return false;
    };
    let wire_batch = |shape: &[nxrt_ir::Dim]| match shape {
        [_, _] => Some(nxrt_ir::Dim::Static(1)),
        [batch, _, _] | [nxrt_ir::Dim::Static(1), batch, _, _] => Some(*batch),
        _ => None,
    };
    matches!(
        (wire_batch(a), wire_batch(b)),
        (Some(left), Some(right))
            if (right == nxrt_ir::Dim::Static(1) || left == right)
                && a.last().and_then(|dim| dim.as_static()).is_some_and(|k| k > 0)
                && a.last() == b.get(b.len() - 2)
    )
}

fn is_flat_packed_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
    )
}

fn packed_transpose_keeps_element_order(graph: &Graph, node: &Node) -> bool {
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return false;
    };
    let (input, output) = (graph.value(*input), graph.value(*output));
    let (Some(shape), Some(result)) = (input.tensor_shape(), output.tensor_shape()) else {
        return false;
    };
    if input.dtype() != output.dtype()
        || shape.len() != result.len()
        || node.attributes.keys().any(|key| key != "perm")
    {
        return false;
    }
    let perm = match node.attr("perm") {
        Some(attr) => {
            let Some(perm) = attr.as_ints().filter(|perm| perm.len() == shape.len()) else {
                return false;
            };
            let Some(perm) = perm
                .iter()
                .map(|&axis| usize::try_from(axis).ok())
                .collect::<Option<Vec<_>>>()
            else {
                return false;
            };
            perm
        }
        None => (0..shape.len()).rev().collect(),
    };
    let mut seen = vec![false; shape.len()];
    perm.iter().zip(result).all(|(&axis, dim)| {
        shape.get(axis) == Some(dim) && !std::mem::replace(&mut seen[axis], true)
    }) && perm
        .iter()
        .copied()
        .filter(|&axis| shape[axis].as_static() != Some(1))
        .is_sorted()
}

fn matmul_result_is_shape_only(graph: &Graph, node: &Node) -> bool {
    let [Some(output)] = node.outputs() else {
        return false;
    };
    if graph.outputs().contains(output) || !graph.subgraphs().is_empty() {
        return false;
    }
    let uses = graph.uses(*output);
    !uses.is_empty()
        && uses.into_iter().all(|(consumer, slot)| {
            let consumer = graph.node(consumer);
            slot == 0
                && consumer.is_default_domain()
                && consumer.op_type == "Shape"
                && graph
                    .effective_opset(consumer)
                    .is_some_and(|version| version >= 1)
                && consumer.overload.is_empty()
                && !consumer.has_runtime_artifact()
        })
}

fn recurrence_ports_have_dtype(
    graph: &Graph,
    node: &Node,
    admits: impl Fn(DataType) -> bool,
) -> bool {
    node.input_values()
        .chain(node.output_values())
        .all(|id| admits(graph.value(id).dtype()))
}

fn range_needs_value_sized_standalone(graph: &Graph, node: &Node) -> bool {
    graph.nodes().len() == 1
        && node
            .input_values()
            .any(|id| graph.inputs().contains(&id) && !graph.is_constant_initializer(id))
        && node.output_values().any(|id| {
            graph.value(id).tensor_shape().is_none_or(|shape| {
                shape.iter().any(|extent| {
                    !extent.is_static()
                        && !graph.inputs().iter().any(|&id| {
                            graph
                                .value(id)
                                .tensor_shape()
                                .is_some_and(|shape| shape.contains(extent))
                        })
                })
            })
        })
}

fn admits_source_node<'g>(
    graph: &'g Graph,
    node: &Node,
    grouped_matcher: &OnceCell<Option<MatchSession<'g>>>,
    supports_whole_graph: &impl Fn() -> bool,
) -> bool {
    let specialized = specialize_gguf_for_graph(node);
    let effective = specialized.as_ref().unwrap_or(node);
    let version = if specialized.is_some() {
        if effective.is_default_domain() { 29 } else { 1 }
    } else {
        graph.effective_opset(node).unwrap_or(0)
    };
    if !effective.overload.is_empty()
        || effective.has_runtime_artifact()
        || effective.attributes.values().any(|attr| {
            matches!(
                attr,
                nxrt_ir::Attribute::Graph(_) | nxrt_ir::Attribute::Graphs(_)
            )
        })
    {
        return false;
    }
    if !effective.is_default_domain() {
        return crate::packed_codecs::is_dequantize_gather(effective, version)
            || crate::packed_matmul::accepts_graph(effective)
            || crate::packed_grouped::accepts_graph(effective);
    }
    if effective.op_type == "MatMul" {
        return graph_float_matmul_fits_primitive(graph, effective)
            || matmul_result_is_shape_only(graph, effective);
    }
    if effective.op_type == "Transpose"
        && effective
            .input_values()
            .any(|id| is_flat_packed_float(graph.value(id).dtype()))
    {
        return packed_transpose_keeps_element_order(graph, effective);
    }
    if effective.op_type == "RMSNormalization" {
        return crate::layer_normalization::admits_graph_rms_fp32(effective, graph, version);
    }
    if effective.op_type == "Range" && range_needs_value_sized_standalone(graph, effective) {
        // Unlike a shape-derived Range in a larger graph, an isolated Range
        // with an unbound extent needs the per-node runtime scalar sizing path.
        return false;
    }
    if effective.op_type == "Swish" {
        return crate::elementwise::swish_alpha(effective, version).is_some()
            && effective
                .input_values()
                .chain(effective.output_values())
                .all(|id| {
                    matches!(
                        graph.value(id).dtype(),
                        DataType::Float32 | DataType::Undefined
                    )
                });
    }
    if effective.op_type == "Add"
        && effective
            .input_values()
            .chain(effective.output_values())
            .any(|id| crate::elementwise::narrow_add_format(graph.value(id).dtype()).is_some())
    {
        let Some(ports) = crate::elementwise::narrow_add_ports(effective, graph, version) else {
            return false;
        };
        // Whole-graph output binding can skip specialization for empty runs.
        // Leave unresolved narrow broadcasts to the checked per-node path.
        let [Some(a), Some(b), Some(y)] = ports.map(|value| {
            value
                .tensor_shape()
                .and_then(|shape| as_static_shape(shape))
        }) else {
            return false;
        };
        return matches!(
            NarrowAddGeometry::checked(&a, &b),
            Ok(NarrowAddGeometry::Dense(geometry)) if geometry.output == y
        );
    }
    if crate::linear_attention::matches(effective, version) {
        // A standalone recurrence can handle an empty update without a GPU
        // graph, while still validating its inputs and copying the carry.
        let prefer_standalone = graph.nodes().len() == 1
            && !effective
                .input_values()
                .next()
                .and_then(|query| graph.value(query).tensor_shape())
                .is_some_and(|shape| {
                    matches!(shape.as_slice(), [batch, tokens, _]
                        if [batch, tokens].iter().all(|dim| dim.as_static().is_some_and(|n| n > 0)))
                });
        return !prefer_standalone
            && recurrence_ports_have_dtype(graph, effective, |dtype| {
                matches!(dtype, DataType::Float32 | DataType::Undefined)
            })
            && crate::linear_attention::Spec::parse(effective, version).is_ok();
    }
    admits_grouped_projection(graph, effective, grouped_matcher, supports_whole_graph)
        || is_static_view(effective)
        || graph_reduction(graph, effective).is_some()
        || crate::cast::cast_target(effective, version).is_some()
        || crate::cast::is_cast_like(effective, version)
        || crate::SelectOp::for_node(effective, version).is_some()
        || crate::attention::AttentionSpec::parse(effective, version).is_some()
        || crate::rotary::Rotary::accepts_graph_node(effective, version)
        || (crate::causal_conv::matches(effective, version)
            && crate::causal_conv::Spec::parse(effective, version).is_ok())
        || crate::gather_elements::is_gather_elements(effective, version)
        || crate::scatter::is_scatter_elements(effective, version)
        || crate::scatter::is_tensor_scatter(effective, version)
        || nxrt_ir::packed_matmul::is_transposed_gemm(graph, effective)
        || is_graph_conv_or_transpose(graph, effective)
        || is_graph_layer_norm(effective, version)
        || is_graph_resize(graph, effective)
        || (effective.op_type == "ConstantOfShape"
            && matches!(
                effective.outputs(),
                [Some(out)]
                    if matches!(
                        graph.value(*out).dtype(),
                        DataType::Float32 | DataType::Int64
                    )
            ))
        || matches!(
            effective.op_type.as_str(),
            "Shape"
                | "Constant"
                | "Range"
                | "Abs"
                | "Add"
                | "BitwiseXor"
                | "Clip"
                | "Concat"
                | "Cos"
                | "DequantizePacked"
                | "Div"
                | "Gelu"
                | "Max"
                | "Min"
                | "Mod"
                | "Mul"
                | "Neg"
                | "Relu"
                | "Sigmoid"
                | "Sign"
                | "Sin"
                | "Softmax"
                | "Softplus"
                | "Split"
                | "Sqrt"
                | "Sub"
                | "TopK"
                | "Transpose"
        )
}

pub(crate) fn diagnose_source_rejection(graph: &Graph) -> String {
    if has_unspecialized_model_function_call(graph) {
        return "has unspecialized model_functions call".into();
    }
    if let Err(errs) = graph.validate() {
        return format!("invalid IR: {:?}", &errs[..errs.len().min(3)]);
    }
    if all_outputs_statically_empty(graph) {
        return "all output tensors are empty; use standalone shape-checked dispatch".into();
    }
    let mut bad = Vec::new();
    for &id in graph.inputs().iter().chain(graph.outputs()) {
        if !admits_source_port(graph, id) {
            let v = graph.value(id);
            bad.push(format!(
                "port {:?} {:?} {:?}",
                v.name,
                v.dtype(),
                v.tensor_shape()
            ));
        }
    }
    let grouped_matcher = OnceCell::new();
    for node in graph.nodes().values() {
        if !admits_source_node(graph, node, &grouped_matcher, &|| true) {
            bad.push(format!(
                "node({}::{} v{} name={})",
                node.domain(),
                node.op_type,
                graph.effective_opset(node).unwrap_or(0),
                node.name
            ));
            if bad.len() >= 10 {
                break;
            }
        }
    }
    bad.join(", ")
}

pub(crate) fn admits_default_whole_partition(graph: &Graph) -> bool {
    if !has_gpu_compute(graph) {
        return false;
    }
    for node in graph.nodes().values() {
        if !node.is_default_domain() {
            continue;
        }
        match node.op_type.as_str() {
            "Slice" => {
                // starts (1), ends (2), axes (3), steps (4) must be constant/shape-derived.
                if (1..node.inputs().len().min(5)).any(|s| !has_static_int64_param(graph, node, s))
                {
                    return false;
                }
            }
            "Reshape" | "Expand" | "Tile" | "Pad" | "Split"
                if !has_static_int64_param(graph, node, 1) =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

pub(crate) fn has_gpu_compute(graph: &Graph) -> bool {
    graph.nodes().values().any(|node| {
        let Some(version) = graph.effective_opset(node) else {
            return false;
        };
        let specialized = specialize_gguf_for_graph(node);
        let effective = specialized.as_ref().unwrap_or(node);
        crate::attention::AttentionSpec::parse(effective, version).is_some()
            || crate::packed_matmul::accepts_graph(effective)
            || crate::packed_grouped::accepts_graph(effective)
            || crate::scatter::is_scatter_elements(effective, version)
            || crate::scatter::is_tensor_scatter(effective, version)
            || crate::causal_conv::matches(effective, version)
            || crate::linear_attention::matches(effective, version)
            || nxrt_ir::packed_matmul::is_transposed_gemm(graph, effective)
            || is_graph_conv_or_transpose(graph, effective)
            || (effective.is_default_domain()
                && matches!(
                    effective.op_type.as_str(),
                    "MatMul" | "GroupedMatMul" | "DequantizePacked" | "RMSNormalization"
                ))
    })
}

pub(super) fn whole_graph_capable(capabilities: u64) -> bool {
    let required =
        u64::from(ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER | ffi::NXRT_DRIFT_FFI_HOST_VISIBLE);
    capabilities & required == required
}

pub(crate) fn backend_supports_whole_graph(api: &Api) -> bool {
    Device::open_device(api.clone(), 0)
        .and_then(|device| device.info())
        .is_ok_and(|info| whole_graph_capable(info.capabilities))
}

#[cfg(test)]
pub(crate) fn admits_source(graph: &Graph) -> bool {
    admits_source_on_backend(graph, || true)
}

pub(crate) fn admits_source_on_backend(
    graph: &Graph,
    supports_whole_graph: impl Fn() -> bool,
) -> bool {
    let grouped_matcher = OnceCell::new();
    graph.validate().is_ok()
        && !all_outputs_statically_empty(graph)
        && !has_unspecialized_model_function_call(graph)
        && graph
            .inputs()
            .iter()
            .chain(graph.outputs())
            .all(|&id| admits_source_port(graph, id))
        && graph
            .nodes()
            .values()
            .all(|node| admits_source_node(graph, node, &grouped_matcher, &supports_whole_graph))
}

fn graph_timer() -> Option<std::time::Instant> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ENABLED
        .get_or_init(|| std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some())
        .then(std::time::Instant::now)
}

type InputBinding = (usize, std::ops::Range<usize>);

struct GraphIndexStatus {
    checked: bool,
    tensor_scatter_inputs: Vec<(usize, TensorScatterBounds)>,
}

/// Only immutable, valid indices can narrow the binding. Runtime indices keep
/// the full-bank path, including its device-side validation behavior.
pub(super) fn static_packed_gather_window(
    graph: &Graph,
    bank: ValueId,
    limit: usize,
) -> Option<(std::ops::Range<usize>, usize)> {
    use nxrt_ir::dequantize_packed::Metadata;
    use nxrt_ir::dequantize_packed_gather::row_geometry;
    let mut geometry = None;
    let mut min = usize::MAX;
    let mut max = 0;
    for id in graph.consumers(bank) {
        let node = graph.node(id);
        let metadata = Metadata::from_node(node).ok()?;
        let (rows, elements) = row_geometry(&metadata).ok()?;
        let (block, bytes) = metadata.format().block();
        let row_bytes = elements.checked_div(block)?.checked_mul(bytes)?;
        if row_bytes == 0
            || geometry
                .replace((rows, row_bytes))
                .is_some_and(|prior| prior != (rows, row_bytes))
        {
            return None;
        }
        let indices = node.inputs().get(1).copied().flatten()?;
        if !graph.is_constant_initializer(indices) {
            return None;
        }
        let WeightRef::Inline(data) = graph.initializers().get(&indices)? else {
            return None;
        };
        if data.checked_expected_bytes() != Some(data.data.len()) {
            return None;
        }
        let indices = match data.dtype {
            DataType::Int32 => nxrt_ir::read_vec_le::<i32>(&data.data)
                .ok()?
                .into_iter()
                .map(i64::from)
                .collect(),
            DataType::Int64 => nxrt_ir::read_vec_le::<i64>(&data.data).ok()?,
            _ => return None,
        };
        let row_limit = i64::try_from(rows).ok()?;
        for index in indices {
            let row = if index < 0 {
                row_limit.checked_add(index)?
            } else {
                index
            };
            let row = usize::try_from(row).ok().filter(|&row| row < rows)?;
            min = min.min(row);
            max = max.max(row);
        }
    }
    let (rows, row_bytes) = geometry?;
    if min == usize::MAX {
        return None;
    }
    // Align the beginning to four Metal words and preserve complete rows.
    let align = 16 >> row_bytes.trailing_zeros().min(4);
    let start = min / align * align;
    let end = (max + 1).div_ceil(align).checked_mul(align)?.min(rows);
    let byte_range = start.checked_mul(row_bytes)?..end.checked_mul(row_bytes)?;
    (byte_range.len() <= limit && byte_range.len().is_multiple_of(4)).then_some((byte_range, start))
}

fn recurrent_boundary_layouts(graph: &Graph, subgroup: bool) -> Result<HashMap<ValueId, Tensor>> {
    let mut layouts = HashMap::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        let convolution = crate::causal_conv::matches(node, opset);
        let linear_attention = crate::linear_attention::matches(node, opset);
        if !(convolution || linear_attention)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        if convolution {
            let valid_gather = node
                .inputs()
                .first()
                .copied()
                .flatten()
                .zip(node.inputs().get(1).copied().flatten())
                .zip(node.inputs().get(3).copied().flatten())
                .and_then(|((x_id, w_id), past_id)| {
                    let spec = crate::causal_conv::Spec::parse(node, opset).ok()?;
                    let x_shape = logical_shape(graph, x_id).ok()?;
                    let w_shape = logical_shape(graph, w_id).ok()?;
                    let past_shape = logical_shape(graph, past_id).ok()?;
                    let [1, channels, length] = *x_shape.as_slice() else {
                        return None;
                    };
                    let [wc, 1, 4] = *w_shape.as_slice() else {
                        return None;
                    };
                    if wc != channels
                        || length < 2
                        || channels % 4 != 0
                        || !spec.supports_single_token_prefix(4)
                        || spec
                            .geometry(&x_shape, &w_shape, None, Some(&past_shape))
                            .ok()
                            .is_none_or(|[b, _, _, k, h, d]| b != 1 || k != 4 || h != 3 || d != 1)
                    {
                        return None;
                    }
                    let y_id = node.outputs().first().copied().flatten()?;
                    if graph.outputs().contains(&x_id) || graph.outputs().contains(&y_id) {
                        return None;
                    }
                    if node
                        .input_values()
                        .chain(node.output_values())
                        .any(|id| graph.value(id).dtype() != DataType::Float32)
                    {
                        return None;
                    }
                    let in_t = graph.node(graph.value(x_id).producer()?);
                    let &[(out_tid, 0)] = graph.uses(y_id).as_slice() else {
                        return None;
                    };
                    let out_t = graph.node(out_tid);
                    let is_perm_021 = |n: &Node| {
                        n.is_default_domain()
                            && n.op_type == "Transpose"
                            && n.overload.is_empty()
                            && !n.has_runtime_artifact()
                            && n.attributes.len() == 1
                            && n.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1])
                    };
                    if !is_perm_021(in_t) || !is_perm_021(out_t) {
                        return None;
                    }
                    let ([Some(src_val)], [Some(out_val)]) = (in_t.inputs(), out_t.outputs())
                    else {
                        return None;
                    };
                    let expected_tm = [1, length, channels];
                    if logical_shape(graph, *src_val).ok().as_deref()
                        != Some(expected_tm.as_slice())
                        || logical_shape(graph, *out_val).ok().as_deref()
                            != Some(expected_tm.as_slice())
                    {
                        return None;
                    }
                    match_conv_valid_gather(graph, node, x_id, past_id, 3)
                })
                .filter(|(vt_id, ..)| graph.value(*vt_id).name.as_deref() == Some("valid_tokens"));
            let past = node.inputs().get(3).copied().flatten().filter(|id| {
                if !graph.inputs().contains(id)
                    || graph.outputs().contains(id)
                    || node.input_values().filter(|other| other == id).count() != 1
                {
                    return false;
                }
                let consumers = graph.consumers(*id);
                if consumers.as_slice() == [node.id()] {
                    return true;
                }
                valid_gather.is_some_and(|(_, _, concat_id, _, _)| {
                    consumers.len() == 2
                        && consumers.contains(&node.id())
                        && consumers.contains(&concat_id)
                })
            });
            let present = valid_gather
                .map(|(_, gather_out, ..)| gather_out)
                .or_else(|| node.outputs().get(1).copied().flatten())
                .filter(|id| graph.outputs().contains(id) && graph.consumers(*id).is_empty());
            for id in past.into_iter().chain(present) {
                let shape = logical_shape(graph, id)?;
                if graph.value(id).dtype() == DataType::Float32
                    && shape.len() == 3
                    && let Some(words) = nxrt_ir::checked_numel(&shape)
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0 && n <= i32::MAX - 3)
                {
                    layouts.insert(id, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                }
            }
        } else {
            let past = node.inputs().get(3).copied().flatten().filter(|id| {
                graph.inputs().contains(id)
                    && !graph.outputs().contains(id)
                    && graph.consumers(*id).as_slice() == [node.id()]
                    && node.input_values().filter(|other| other == id).count() == 1
            });
            let present = node
                .outputs()
                .get(1)
                .copied()
                .flatten()
                .filter(|id| graph.outputs().contains(id) && graph.consumers(*id).is_empty());
            let trajectory_out = node
                .outputs()
                .get(2)
                .copied()
                .flatten()
                .filter(|id| graph.outputs().contains(id) && graph.consumers(*id).is_empty());
            let spec = crate::linear_attention::Spec::parse(node, opset)
                .map_err(|error| unsupported(node, error))?;
            let Some(query) = node.inputs().first().copied().flatten() else {
                continue;
            };
            let query_shape = logical_shape(graph, query)?;
            for id in past.into_iter().chain(present) {
                if graph.value(id).dtype() == DataType::Float32
                    && let Some(wire) =
                        spec.graph_state_wire(&query_shape, &logical_shape(graph, id)?, subgroup)
                {
                    layouts.insert(id, Tensor::new(wire, Scalar::F32)?);
                }
            }
            if let Some(traj_id) = trajectory_out
                && graph.value(traj_id).dtype() == DataType::Float32
                && subgroup
                && query_shape.get(1).copied().unwrap_or(0) > 1
            {
                let traj_shape = logical_shape(graph, traj_id)?;
                if let &[b, _s, h, k, v] = traj_shape.as_slice()
                    && spec.supports_prefill_simd_sum(&[b, h, k, v])
                    && let Some(words) = nxrt_ir::checked_numel(&traj_shape)
                        .and_then(|n| i32::try_from(n).ok())
                        .filter(|&n| n > 0 && n <= i32::MAX - 3)
                {
                    layouts.insert(traj_id, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                }
            }
        }
    }
    Ok(layouts)
}

// The GEMV reads original [N,K] rows. The transpose can be omitted only
// when this MatMul exclusively consumes it and its wire shapes match the shader.
fn direct_matmul_source(graph: &Graph, transpose: &Node) -> Option<(NodeId, ValueId, i32)> {
    let plain = |node: &Node, op| {
        node.is_default_domain()
            && node.op_type == op
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
    };
    if !plain(transpose, "Transpose") {
        return None;
    }
    let ([Some(right)], [Some(view)]) = (transpose.inputs(), transpose.outputs()) else {
        return None;
    };
    if graph.outputs().contains(view)
        || !(transpose.attributes.is_empty()
            || (transpose.attributes.len() == 1
                && transpose.attr("perm")?.as_ints() == Some(&[1, 0])))
    {
        return None;
    }
    let uses = graph.uses(*view);
    let [(consumer, 1)] = uses.as_slice() else {
        return None;
    };
    let matmul = graph.node(*consumer);
    let ([Some(left), Some(_)], [Some(output)]) = (matmul.inputs(), matmul.outputs()) else {
        return None;
    };
    if !plain(matmul, "MatMul")
        || !matmul.attributes.is_empty()
        || [left, right, view, output]
            .into_iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
        || logical_shape(graph, *right).ok()?.len() != 2
    {
        return None;
    }
    let [1, 1, rows, inner] = tensor(graph, *left).ok()?.shape() else {
        return None;
    };
    let [1, 1, columns, rhs_inner] = tensor(graph, *right).ok()?.shape() else {
        return None;
    };
    const SHORT_PREFILL_ROWS: i32 = 16;
    (rows <= SHORT_PREFILL_ROWS
        && inner == rhs_inner
        && inner <= i32::MAX - 128
        && tensor(graph, *output).ok()?.shape() == [1, 1, rows, columns])
    .then_some((*consumer, *right, rows))
}

#[derive(Clone, Copy)]
enum ProjectionRhs {
    Transposed(ValueId),
    Column,
}

#[derive(Clone, Copy)]
struct ProjectionPort {
    weights: ValueId,
    rhs: ProjectionRhs,
    layout: Tensor,
    output: ValueId,
}

// A [K, 1] column and a [1, K] row have identical dense storage. A
// singleton-axis transpose can disappear before projection pairing.
fn column_projection(graph: &Graph, node: &Node) -> Option<(ValueId, ProjectionPort)> {
    if !node.is_default_domain()
        || node.op_type != "MatMul"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || !node.attributes.is_empty()
    {
        return None;
    }
    let ([Some(left), Some(rhs)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    if !graph.inputs().contains(rhs)
        || graph.value(*rhs).producer().is_some()
        || graph.outputs().contains(rhs)
        || graph.uses(*rhs).len() != 1
        || [left, rhs, output]
            .into_iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let [1, 1, rows, inner] = tensor(graph, *left).ok()?.shape() else {
        return None;
    };
    // The ordered column kernel handles one row and complete 8-float4 tiles.
    // Multi-row MatMul keeps its native prefill accumulation.
    if rows != 1
        || inner % 32 != 0
        || logical_shape(graph, *rhs).ok()? != [inner as usize, 1]
        || tensor(graph, *output).ok()?.shape() != [1, 1, rows, 1]
    {
        return None;
    }
    Some((
        *left,
        ProjectionPort {
            weights: *rhs,
            rhs: ProjectionRhs::Column,
            layout: Tensor::new([1, 1, 1, inner], Scalar::F32).ok()?,
            output: *output,
        },
    ))
}

fn pair_ordered_matmuls(
    graph: &Graph,
    order: &[NodeId],
    separate: &mut HashMap<NodeId, ValueId>,
    skipped: &mut std::collections::HashSet<NodeId>,
) -> Result<HashMap<NodeId, [ProjectionPort; 2]>> {
    if separate.is_empty() {
        return Ok(HashMap::new());
    }
    let mut by_activation = HashMap::<_, Vec<_>>::new();
    for &id in order {
        let node = graph.node(id);
        let Some(&right) = separate.get(&id) else {
            if !skipped.contains(&id)
                && let Some((left, port)) = column_projection(graph, node)
            {
                by_activation.entry(left).or_default().push((id, port));
            }
            continue;
        };
        let left = node.inputs()[0].expect("validated MatMul input");
        let output = node.outputs()[0].expect("validated MatMul output");
        // Both matrices must be ready at the first projection. A static
        // reshape of a graph input preserves its dense storage order.
        let weights = if let Some(producer) = graph.value(right).producer() {
            let reshape = graph.node(producer);
            let [Some(data), Some(shape)] = reshape.inputs() else {
                continue;
            };
            if !reshape.is_default_domain()
                || reshape.op_type != "Reshape"
                || !reshape.overload.is_empty()
                || reshape.has_runtime_artifact()
                || !graph.is_constant_initializer(*shape)
            {
                continue;
            }
            *data
        } else {
            right
        };
        if !graph.inputs().contains(&weights) || graph.value(weights).dtype() != DataType::Float32 {
            continue;
        }
        let layout = tensor(graph, right)?;
        if tensor(graph, weights)?.bytes != layout.bytes {
            continue;
        }
        by_activation.entry(left).or_default().push((
            id,
            ProjectionPort {
                weights,
                rhs: ProjectionRhs::Transposed(right),
                layout,
                output,
            },
        ));
    }
    let mut paired = HashMap::new();
    for group in by_activation.into_values() {
        let [(first, a), (second, b)] = group.as_slice() else {
            continue;
        };
        // The two projections share a ready activation and independent weights.
        // Emit both at the first projection, whichever output is ordered first.
        let (wide, gate) = if tensor(graph, a.output)?.shape()[3] == 1 {
            (b, a)
        } else {
            (a, b)
        };
        let [1, 1, rows, columns] = tensor(graph, wide.output)?.shape() else {
            continue;
        };
        if columns < 4
            || (matches!(gate.rhs, ProjectionRhs::Column) && columns % 4 != 0)
            || tensor(graph, gate.output)?.shape() != [1, 1, rows, 1]
            || graph.outputs().contains(&gate.output)
        {
            continue;
        }
        let uses = graph.uses(gate.output);
        let [(sigmoid, 0)] = uses.as_slice() else {
            continue;
        };
        let node = graph.node(*sigmoid);
        let [Some(output)] = node.outputs() else {
            continue;
        };
        if !node.is_default_domain()
            || node.op_type != "Sigmoid"
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || !node.attributes.is_empty()
            || node.inputs() != [Some(gate.output)]
            || graph.value(*output).dtype() != DataType::Float32
            || tensor(graph, *output)?.shape() != [1, 1, rows, 1]
        {
            continue;
        }
        paired.insert(
            *first,
            [
                *wide,
                ProjectionPort {
                    output: *output,
                    ..*gate
                },
            ],
        );
        separate.remove(first);
        separate.remove(second);
        skipped.extend([*second, *sigmoid]);
    }
    if graph_timer().is_some() {
        eprintln!("drift-ordered-pairs count={}", paired.len());
    }
    Ok(paired)
}

// ScatterElements already operates on dense words. Keep an exported cache
// in that layout when its only consumer can index the same dense storage.
// Keep ONNX Attention's FP32 K/V signature while reading the original F16
// cache directly. Only elide casts whose results are private to these reads.
fn packed_attention_casts(graph: &Graph) -> HashMap<ValueId, ValueId> {
    graph.nodes().values().filter_map(|cast| {
        let ([Some(input)], [Some(output)]) = (cast.inputs(), cast.outputs()) else {
            return None;
        };
        let in_dtype = graph.value(*input).dtype();
        let align = match in_dtype {
            DataType::Float16 => 8,
            DataType::Float8E4M3FN => 16,
            _ => return None,
        };
        if cast.has_runtime_artifact()
            || !cast.overload.is_empty()
            || crate::cast::cast_target(cast, graph.effective_opset(cast)?) != Some(DataType::Float32)
            || graph.value(*output).dtype() != DataType::Float32
            || graph.outputs().contains(output)
        {
            return None;
        }
        let shape = logical_shape(graph, *input).ok()?;
        if !matches!(shape.as_slice(), [1, _, _, width] if *width > 0 && width.is_multiple_of(align))
            || shape != logical_shape(graph, *output).ok()?
        {
            return None;
        }
        let uses = graph.uses(*output);
        (!uses.is_empty() && uses.iter().all(|(id, slot)| {
            let node = graph.node(*id);
            matches!(slot, 1 | 2)
                && node.inputs().get(4..).is_none_or(|past| past.iter().all(Option::is_none))
                && matches!(node.outputs(), [Some(_)])
                && crate::attention::AttentionSpec::parse(node, graph.effective_opset(node).unwrap_or(0)).is_some()
        })).then_some((*output, *input))
    }).collect()
}

fn flat_scatter_cache_layouts(graph: &Graph) -> Result<HashMap<ValueId, Tensor>> {
    let mut layouts = HashMap::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        let is_elements = crate::scatter::is_scatter_elements(node, opset);
        let is_tensor = crate::scatter::is_tensor_scatter(node, opset);
        if !is_elements && !is_tensor {
            continue;
        }
        let Some(Some(data)) = node.inputs().first() else {
            continue;
        };
        let [Some(output)] = node.outputs() else {
            continue;
        };
        if !graph.inputs().contains(data)
            || graph.outputs().contains(data)
            || graph.consumers(*data).as_slice() != [node.id()]
            || !graph.outputs().contains(output)
            || graph.value(*data).dtype() != DataType::Float32
            || graph.value(*output).dtype() != DataType::Float32
        {
            continue;
        }
        let consumers = graph.consumers(*output);
        let [consumer] = consumers.as_slice() else {
            continue;
        };
        let consumer = graph.node(*consumer);
        let shape = logical_shape(graph, *data)?;
        if shape != logical_shape(graph, *output)? {
            continue;
        }
        let axis = if is_tensor {
            crate::scatter::tensor_scatter_axis_mode(node, shape.len()).map(|(axis, _)| axis)
        } else {
            crate::scatter::elements_axis(node, shape.len())
        };
        let supported = match (shape.as_slice(), axis) {
            ([1, _, _, channels], Some(2)) => {
                let [Some(query), Some(key), Some(value), Some(mask)] = consumer.inputs() else {
                    continue;
                };
                channels.is_multiple_of(4)
                    && (*output == *key || *output == *value)
                    && *output != *query
                    && *output != *mask
                    && consumer.outputs().len() == 1
                    && crate::attention::AttentionSpec::parse(
                        consumer,
                        graph.effective_opset(consumer).unwrap_or(0),
                    )
                    .is_some()
                    && logical_shape(graph, *query)?.len() == 4
            }
            ([1, _, channels], Some(1)) => {
                channels.is_multiple_of(4)
                    && consumer.is_default_domain()
                    && consumer.op_type == "Transpose"
                    && consumer.overload.is_empty()
                    && !consumer.has_runtime_artifact()
                    && consumer.inputs() == [Some(*output)]
                    && consumer.attributes.len() == 1
                    && consumer.attr("perm").and_then(|attr| attr.as_ints()) == Some(&[0, 2, 1])
            }
            _ => false,
        };
        if !supported {
            continue;
        }
        if let Some(words) = nxrt_ir::checked_numel(&shape)
            .and_then(|words| i32::try_from(words).ok())
            .filter(|&words| words > 0 && words <= i32::MAX - 3)
        {
            let wire = Tensor::new([1, 1, 1, words], Scalar::F32)?;
            layouts.insert(*data, wire);
            layouts.insert(*output, wire);
        }
    }
    Ok(layouts)
}

// A unit-axis transpose preserves the contiguous prefix consumed by a
// single-token convolution. Record the source before lowering Slice.
fn conv_input_prefix(graph: &Graph, slice: &Node) -> Option<(NodeId, NodeId, ValueId, i32)> {
    if !crate::slice::is_slice(slice, graph.effective_opset(slice)?)
        || !slice.overload.is_empty()
        || slice.has_runtime_artifact()
        || !slice.attributes.is_empty()
        || slice.inputs().len() != 4
        || constant_i64(graph, slice, 1).ok()?.as_slice() != [0]
        || !matches!(constant_i64(graph, slice, 3).ok()?.as_slice(), [-1] | [2])
    {
        return None;
    }
    let source = slice.inputs()[0]?;
    let [Some(prefix)] = slice.outputs() else {
        return None;
    };
    let [1, 1, full] = *logical_shape(graph, source).ok()?.as_slice() else {
        return None;
    };
    let [1, 1, channels] = *logical_shape(graph, *prefix).ok()?.as_slice() else {
        return None;
    };
    let [end] = *constant_i64(graph, slice, 2).ok()?.as_slice() else {
        return None;
    };
    if !(0 < channels && channels < full && usize::try_from(end).ok()? == channels)
        || graph.value(source).dtype() != DataType::Float32
        || graph.value(*prefix).dtype() != DataType::Float32
        || graph.outputs().contains(prefix)
    {
        return None;
    }
    let uses = graph.uses(*prefix);
    let [(transpose, 0)] = uses.as_slice() else {
        return None;
    };
    let view = graph.node(*transpose);
    let [Some(view_output)] = view.outputs() else {
        return None;
    };
    if !view.is_default_domain()
        || view.op_type != "Transpose"
        || !view.overload.is_empty()
        || view.has_runtime_artifact()
        || view.attributes.len() != 1
        || view.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 2, 1])
        || logical_shape(graph, *view_output).ok()? != [1, channels, 1]
        || graph.outputs().contains(view_output)
    {
        return None;
    }
    let uses = graph.uses(*view_output);
    let [(conv, 0)] = uses.as_slice() else {
        return None;
    };
    let conv_node = graph.node(*conv);
    if !crate::causal_conv::matches(conv_node, graph.effective_opset(conv_node)?)
        || !conv_node.overload.is_empty()
        || conv_node.has_runtime_artifact()
    {
        return None;
    }
    let [_, _, taps] = *logical_shape(graph, conv_node.inputs().get(1).copied().flatten()?)
        .ok()?
        .as_slice()
    else {
        return None;
    };
    let spec =
        crate::causal_conv::Spec::parse(conv_node, graph.effective_opset(conv_node)?).ok()?;
    if !spec.supports_single_token_prefix(taps) {
        return None;
    }
    Some((*conv, *transpose, source, i32::try_from(full).ok()?))
}

// A single-token convolution transposes only unit axes before its channel slices.
#[allow(clippy::type_complexity)]
fn conv_channel_parts(
    graph: &Graph,
    output: ValueId,
) -> Option<(NodeId, [(NodeId, ValueId, i32); 3])> {
    let [1, channels, 1] = *logical_shape(graph, output).ok()?.as_slice() else {
        return None;
    };
    if graph.outputs().contains(&output) {
        return None;
    }
    let uses = graph.uses(output);
    let [(transpose, 0)] = uses.as_slice() else {
        return None;
    };
    let node = graph.node(*transpose);
    let [Some(view)] = node.outputs() else {
        return None;
    };
    if !node.is_default_domain()
        || node.op_type != "Transpose"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || node.attributes.len() != 1
        || node.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 2, 1])
        || logical_shape(graph, *view).ok()? != [1, 1, channels]
        || graph.outputs().contains(view)
    {
        return None;
    }
    let mut slices = Vec::new();
    for (id, slot) in graph.uses(*view) {
        let slice = graph.node(id);
        if slot != 0
            || !crate::slice::is_slice(slice, graph.effective_opset(slice)?)
            || !slice.overload.is_empty()
            || slice.has_runtime_artifact()
            || slice.inputs().len() != 4
            || !matches!(constant_i64(graph, slice, 3).ok()?.as_slice(), [-1] | [2])
        {
            return None;
        }
        let [Some(part)] = slice.outputs() else {
            return None;
        };
        let [start] = *constant_i64(graph, slice, 1).ok()?.as_slice() else {
            return None;
        };
        let [end] = *constant_i64(graph, slice, 2).ok()?.as_slice() else {
            return None;
        };
        let (start, end) = (usize::try_from(start).ok()?, usize::try_from(end).ok()?);
        let width = end.checked_sub(start)?;
        if width == 0
            || !width.is_multiple_of(4)
            || graph.value(*part).dtype() != DataType::Float32
            || logical_shape(graph, *part).ok()? != [1, 1, width]
        {
            return None;
        }
        slices.push((start, end, (id, *part, i32::try_from(width).ok()?)));
    }
    slices.sort_unstable_by_key(|&(start, _, _)| start);
    let [(0, a, first), (b, c, second), (d, e, third)] = *slices.as_slice() else {
        return None;
    };
    (a == b && c == d && e == channels).then_some((*transpose, [first, second, third]))
}

// A sole static reshape can consume the convolution directly in head layout.
fn conv_part_reshape(
    graph: &Graph,
    part: ValueId,
    width: i32,
) -> Option<(NodeId, ValueId, [i32; 2])> {
    if graph.outputs().contains(&part) {
        return None;
    }
    let uses = graph.uses(part);
    let [(id, 0)] = uses.as_slice() else {
        return None;
    };
    let reshape = graph.node(*id);
    let ([Some(_), Some(shape)], [Some(output)]) = (reshape.inputs(), reshape.outputs()) else {
        return None;
    };
    if !reshape.is_default_domain()
        || reshape.op_type != "Reshape"
        || !reshape.overload.is_empty()
        || reshape.has_runtime_artifact()
        || !reshape.attributes.is_empty()
        || !graph.is_constant_initializer(*shape)
        || graph.value(*output).dtype() != DataType::Float32
    {
        return None;
    }
    let [1, 1, heads, depth] = tensor(graph, *output).ok()?.shape() else {
        return None;
    };
    (heads > 1 && depth > 0 && depth % 4 == 0 && heads.checked_mul(depth) == Some(width))
        .then_some((*id, *output, [heads, depth]))
}

// Track the permutation separately when a scalar gate transpose feeds
// only a shape view and that view feeds only recurrence.
fn recurrent_gate_transposes(graph: &Graph) -> Result<HashMap<ValueId, (ValueId, [i32; 2])>> {
    let mut gates = HashMap::new();
    for recurrence in graph.nodes().values() {
        let opset = graph.effective_opset(recurrence).unwrap_or(0);
        if !crate::linear_attention::matches(recurrence, opset)
            || !recurrence.overload.is_empty()
            || recurrence.has_runtime_artifact()
        {
            continue;
        }
        let spec = crate::linear_attention::Spec::parse(recurrence, opset)
            .map_err(|error| unsupported(recurrence, error))?;
        let valid_where_pair = match_la_valid_where_pair(graph, recurrence, None);
        for slot in [4, 5] {
            let Some(heads) = spec.scalar_gate_heads(slot) else {
                continue;
            };
            let Some(mut gate) = recurrence.inputs().get(slot).copied().flatten() else {
                continue;
            };
            let mut consumer_id = recurrence.id();
            let mut consumer_slot = slot as u32;
            if graph.outputs().contains(&gate)
                || graph.uses(gate).as_slice() != [(consumer_id, consumer_slot)]
            {
                continue;
            }
            if let Some(ref pair) = valid_where_pair {
                let (wid, inner) = if slot == 4 {
                    (pair.decay_where, pair.decay_inner)
                } else {
                    (pair.beta_where, pair.beta_inner)
                };
                gate = inner;
                consumer_id = wid;
                consumer_slot = 1;
                if graph.outputs().contains(&gate)
                    || graph.uses(gate).as_slice() != [(consumer_id, consumer_slot)]
                {
                    continue;
                }
            }
            let Some(view) = graph.value(gate).producer().map(|id| graph.node(id)) else {
                continue;
            };
            let [Some(transposed), Some(_)] = view.inputs() else {
                continue;
            };
            if !view.is_default_domain()
                || view.op_type != "Reshape"
                || !view.overload.is_empty()
                || view.has_runtime_artifact()
                || graph.outputs().contains(transposed)
                || graph.uses(*transposed).as_slice() != [(view.id(), 0)]
            {
                continue;
            }
            let Some(op) = graph.value(*transposed).producer().map(|id| graph.node(id)) else {
                continue;
            };
            let [Some(source)] = op.inputs() else {
                continue;
            };
            if !op.is_default_domain()
                || op.op_type != "Transpose"
                || !op.overload.is_empty()
                || op.has_runtime_artifact()
                || op.outputs() != [Some(*transposed)]
                || op.attributes.len() != 1
                || op.attr("perm").and_then(nxrt_ir::Attribute::as_ints) != Some(&[0, 1, 3, 2, 4])
                || [*source, *transposed, gate]
                    .iter()
                    .any(|&id| graph.value(id).dtype() != DataType::Float32)
            {
                continue;
            }
            let source_shape = logical_shape(graph, *source)?;
            let [1, rows, groups, channels, 1] = source_shape.as_slice() else {
                continue;
            };
            if groups.checked_mul(*channels) != Some(heads)
                || logical_shape(graph, *transposed)? != [1, *rows, *channels, *groups, 1]
                || logical_shape(graph, gate)? != [1, *rows, heads]
                || *groups <= 1
                || *channels <= 1
            {
                continue;
            }
            let (Ok(groups), Ok(channels)) = (i32::try_from(*groups), i32::try_from(*channels))
            else {
                continue;
            };
            gates.insert(*transposed, (gate, [groups, channels]));
        }
    }
    Ok(gates)
}

pub(super) fn combine_index_status(
    builder: &mut Builder,
    mut flags: Vec<Value>,
    max_buffers: u32,
) -> Result<Option<Value>> {
    // One output binding is reserved for the group result.
    let group_size = max_buffers.saturating_sub(1).min(16) as usize;
    if group_size < 4 || flags.iter().any(|flag| flag.shape() != [1; 4]) {
        let mut merged = None;
        for flag in flags {
            merged = Some(match merged {
                Some(previous) => builder.binary(Binary::Max, &previous, &flag)?,
                None => flag,
            });
        }
        return Ok(merged);
    }

    while flags.len() > 1 {
        flags = flags
            .chunks(group_size)
            .map(|group| {
                if let [flag] = group {
                    return Ok(flag.clone());
                }
                let names = (0..group.len())
                    .map(|index| {
                        std::ffi::CString::new(format!("flag{index}"))
                            .expect("flag name contains no NUL")
                    })
                    .collect::<Vec<_>>();
                let inputs = names
                    .iter()
                    .map(|name| name.as_c_str())
                    .zip(group)
                    .collect::<Vec<_>>();
                let mut code =
                    String::from("MAIN_FUNCTION($0) { float failed = args.flag0.Read(0, 0, 0).x;");
                for index in 1..group.len() {
                    code.push_str(&format!(
                        "failed = max(failed, args.flag{index}.Read(0, 0, 0).x);"
                    ));
                }
                code.push_str("args.output.Write(ucl::Init<float4>(failed), 0, 0, 0); }");
                let output = Tensor::new([1; 4], Scalar::F32)?;
                // SAFETY: all flags and the result are scalars read or written by one thread.
                let mut values = unsafe {
                    builder.shader(
                        &code,
                        &inputs,
                        &[(c"output", output)],
                        Some([1; 3]),
                        Some([1; 3]),
                    )
                }?;
                Ok(values.remove(0))
            })
            .collect::<Result<Vec<_>>>()?;
    }
    Ok(flags.pop())
}

fn is_zero_f32_constant(graph: &Graph, id: ValueId) -> bool {
    let Some(WeightRef::Inline(data)) = graph.initializers().get(&id) else {
        return false;
    };
    data.dtype == DataType::Float32
        && data.dims.iter().product::<usize>() == 1
        && nxrt_ir::read_vec_le::<f32>(&data.data).ok().as_deref() == Some(&[0.0])
}

fn inline_i64_values(graph: &Graph, id: ValueId) -> Option<Vec<i64>> {
    let WeightRef::Inline(data) = graph.initializers().get(&id)? else {
        return None;
    };
    if data.dtype != DataType::Int64 {
        return None;
    }
    nxrt_ir::read_vec_le::<i64>(&data.data).ok()
}

/// Match `Unsqueeze(Less(indices, valid_tokens), [0, 2])` where `valid_tokens`
/// is a `[1]` INT64 graph input and `indices` is `0..sequence`.
fn match_valid_tokens_mask(
    graph: &Graph,
    mask_id: ValueId,
    sequence: usize,
) -> Option<(ValueId, Vec<NodeId>)> {
    let unsqueeze = graph.node(graph.value(mask_id).producer()?);
    if !unsqueeze.is_default_domain()
        || unsqueeze.op_type != "Unsqueeze"
        || !unsqueeze.overload.is_empty()
        || unsqueeze.has_runtime_artifact()
    {
        return None;
    }
    let less_out = unsqueeze.inputs().first().copied().flatten()?;
    let axes = match unsqueeze.inputs().get(1).copied().flatten() {
        Some(axes_id) => inline_i64_values(graph, axes_id)?,
        None => unsqueeze.attr("axes")?.as_ints()?.to_vec(),
    };
    if axes != [0, 2] {
        return None;
    }
    let less = graph.node(graph.value(less_out).producer()?);
    if !less.is_default_domain()
        || less.op_type != "Less"
        || !less.overload.is_empty()
        || less.has_runtime_artifact()
    {
        return None;
    }
    let [Some(indices_id), Some(vt_id)] = less.inputs() else {
        return None;
    };
    if !graph.inputs().contains(vt_id)
        || graph.value(*vt_id).dtype() != DataType::Int64
        || logical_shape(graph, *vt_id).ok().as_deref() != Some(&[1])
    {
        return None;
    }
    let mut nodes = vec![unsqueeze.id(), less.id()];
    if let Some(vals) = inline_i64_values(graph, *indices_id) {
        if vals.len() != sequence || !vals.iter().enumerate().all(|(i, &v)| v == i as i64) {
            return None;
        }
    } else {
        let range = graph.node(graph.value(*indices_id).producer()?);
        if !range.is_default_domain()
            || range.op_type != "Range"
            || !range.overload.is_empty()
            || range.has_runtime_artifact()
        {
            return None;
        }
        let [Some(start), Some(limit), Some(delta)] = range.inputs() else {
            return None;
        };
        if inline_i64_values(graph, *start).as_deref() != Some(&[0])
            || inline_i64_values(graph, *limit).as_deref() != Some(&[sequence as i64])
            || inline_i64_values(graph, *delta).as_deref() != Some(&[1])
        {
            return None;
        }
        nodes.push(range.id());
    }
    Some((*vt_id, nodes))
}

/// Match `Add(valid_tokens, [0, 1, ..., history - 1])` for convolution history gather.
fn match_conv_valid_indices(
    graph: &Graph,
    indices_id: ValueId,
    history: usize,
) -> Option<(ValueId, NodeId)> {
    let add = graph.node(graph.value(indices_id).producer()?);
    if !add.is_default_domain()
        || add.op_type != "Add"
        || !add.overload.is_empty()
        || add.has_runtime_artifact()
    {
        return None;
    }
    let [Some(lhs), Some(rhs)] = add.inputs() else {
        return None;
    };
    let check_pair = |vt: ValueId, offs: ValueId| -> Option<ValueId> {
        if !graph.inputs().contains(&vt)
            || graph.value(vt).dtype() != DataType::Int64
            || logical_shape(graph, vt).ok().as_deref() != Some(&[1])
        {
            return None;
        }
        let vals = inline_i64_values(graph, offs)?;
        (vals.len() == history && vals.iter().enumerate().all(|(i, &v)| v == i as i64))
            .then_some(vt)
    };
    check_pair(*lhs, *rhs)
        .or_else(|| check_pair(*rhs, *lhs))
        .map(|vt| (vt, add.id()))
}

/// Match `Gather(Concat(past, x, axis=2), Add(valid_tokens, 0..history), axis=2)`
/// paired with a `CausalConvWithState(x, _, _, past)` node.
fn match_conv_valid_gather(
    graph: &Graph,
    conv_node: &Node,
    x_id: ValueId,
    past_id: ValueId,
    history: usize,
) -> Option<(ValueId, ValueId, NodeId, NodeId, NodeId)> {
    let conv_present = conv_node.outputs().get(1).copied().flatten()?;
    if graph.outputs().contains(&conv_present) || !graph.uses(conv_present).is_empty() {
        return None;
    }
    let x_uses = graph.uses(x_id);
    if x_uses.len() != 2 {
        return None;
    }
    let concat_id = x_uses
        .iter()
        .find_map(|&(nid, slot)| (nid != conv_node.id() && slot == 1).then_some(nid))?;
    let concat = graph.node(concat_id);
    if !concat.is_default_domain()
        || concat.op_type != "Concat"
        || !concat.overload.is_empty()
        || concat.has_runtime_artifact()
        || concat.attr("axis").and_then(|a| a.as_int()) != Some(2)
        || concat.inputs() != [Some(past_id), Some(x_id)]
    {
        return None;
    }
    let concat_out = concat.outputs().first().copied().flatten()?;
    if graph.outputs().contains(&concat_out) {
        return None;
    }
    let &[(gather_id, 0)] = graph.uses(concat_out).as_slice() else {
        return None;
    };
    let gather = graph.node(gather_id);
    if !gather.is_default_domain()
        || gather.op_type != "Gather"
        || !gather.overload.is_empty()
        || gather.has_runtime_artifact()
        || gather.attr("axis").and_then(|a| a.as_int()).unwrap_or(0) != 2
    {
        return None;
    }
    let [Some(data), Some(indices_id)] = gather.inputs() else {
        return None;
    };
    if *data != concat_out {
        return None;
    }
    let (vt_id, add_id) = match_conv_valid_indices(graph, *indices_id, history)?;
    let gather_out = gather.outputs().first().copied().flatten()?;
    Some((vt_id, gather_out, concat_id, gather_id, add_id))
}

struct LaValidWherePair {
    vt_id: ValueId,
    mask_id: ValueId,
    mask_nodes: Vec<NodeId>,
    decay_where: NodeId,
    decay_inner: ValueId,
    beta_where: NodeId,
    beta_inner: ValueId,
}

/// Shared matcher ensuring `recurrent_gate_transposes` and `la_valid_tokens`
/// only look through `Where(valid_mask, gate, 0.0)` when BOTH decay and beta
/// share the same valid-tokens mask and the recurrence has no trajectory or
/// window state outputs.
fn match_la_valid_where_pair(
    graph: &Graph,
    node: &Node,
    skipped: Option<&std::collections::HashSet<NodeId>>,
) -> Option<LaValidWherePair> {
    let opset = graph.effective_opset(node)?;
    if skipped.is_some_and(|s| s.contains(&node.id()))
        || !crate::linear_attention::matches(node, opset)
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
    {
        return None;
    }
    let spec = crate::linear_attention::Spec::parse(node, opset).ok()?;
    if !spec.supports_valid_tokens_fusion() {
        return None;
    }
    let (Some(Some(q_id)), Some(Some(d_id)), Some(Some(b_id))) = (
        node.inputs().first(),
        node.inputs().get(4),
        node.inputs().get(5),
    ) else {
        return None;
    };
    let q_shape = logical_shape(graph, *q_id).ok()?;
    let [1, seq, _] = q_shape.as_slice() else {
        return None;
    };
    if *seq <= 1 {
        return None;
    }
    let unwrap_where =
        |val: ValueId, slot: u32| -> Option<(NodeId, ValueId, ValueId, ValueId, Vec<NodeId>)> {
            if graph.outputs().contains(&val) || graph.uses(val).as_slice() != [(node.id(), slot)] {
                return None;
            }
            let wid = graph.value(val).producer()?;
            if skipped.is_some_and(|s| s.contains(&wid)) {
                return None;
            }
            let wn = graph.node(wid);
            if !wn.is_default_domain()
                || wn.op_type != "Where"
                || !wn.overload.is_empty()
                || wn.has_runtime_artifact()
            {
                return None;
            }
            let [Some(mask), Some(inner), Some(zero)] = wn.inputs() else {
                return None;
            };
            if !is_zero_f32_constant(graph, *zero)
                || logical_shape(graph, *inner).ok() != logical_shape(graph, val).ok()
            {
                return None;
            }
            let (vt_id, mask_nodes) = match_valid_tokens_mask(graph, *mask, *seq)?;
            Some((wid, *mask, *inner, vt_id, mask_nodes))
        };
    let (decay_where, d_mask, decay_inner, vt_id, mask_nodes) = unwrap_where(*d_id, 4)?;
    let (beta_where, b_mask, beta_inner, _, _) = unwrap_where(*b_id, 5)?;
    if d_mask != b_mask {
        return None;
    }
    Some(LaValidWherePair {
        vt_id,
        mask_id: d_mask,
        mask_nodes,
        decay_where,
        decay_inner,
        beta_where,
        beta_inner,
    })
}

/// Under the declared `valid_tokens` port contract (`1 <= valid_tokens <= sequence`),
/// a single-token (`single_query_past(graph).is_some()`) specialization always has
/// `valid_tokens == 1`, so prefix masks on `LinearAttention`, tail gathers on
/// `CausalConvWithState`/PLE, and `Min([0, 1], valid_tokens)` are exact identities.
/// Requires both a proved single-query specialization and the named `valid_tokens`
/// graph input so ordinary ONNX graphs with arbitrary rank-1 INT64 inputs are never
/// rewritten.
/// Simplifies constant-predicate `Where` guards (used by standard-ONNX bounded
/// verify-trajectory outputs) so that when `S == 1` or `S > 12` (`active = false`)
/// every trajectory `Slice` becomes dead and `LinearAttention` drops its unused
/// `trajectory` output slot (`spec.trajectory = false`), keeping `present`
/// consumer-free and zero-copy. When `2 <= S <= 12` (`active = true`), bypasses
/// full-extent identity `Slice` nodes to avoid copying trajectory tensors.
fn elide_terminal_trajectory_slices(graph: &mut Graph) {
    let rewire_value = |g: &mut Graph, old: ValueId, new: ValueId| {
        let consumers: Vec<(NodeId, u32)> = g.uses(old).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < g.node(cid).inputs().len() {
                g.replace_input(cid, slot as usize, Some(new));
            }
        }
        let mut changed = false;
        let mut new_outputs = g.outputs().to_vec();
        for out in &mut new_outputs {
            if *out == old {
                *out = new;
                changed = true;
            }
        }
        if changed {
            g.set_outputs(new_outputs);
            if let Some(name) = g.value(old).name.clone()
                && g.value(new).name.is_none()
            {
                g.value_mut(new).set_name(Some(name));
                g.value_mut(old).set_name(None);
            }
        }
    };

    // 1. Simplify `Where(const_scalar_bool, x, y)`.
    let mut where_true = Vec::new();
    let mut where_false = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain()
            || node.op_type != "Where"
            || !node.overload.is_empty()
            || !node.attributes.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        let [Some(cond), Some(x), Some(y)] = node.inputs() else {
            continue;
        };
        let Some(out) = node.outputs().first().copied().flatten() else {
            continue;
        };
        // Scope to terminal graph-output trajectory guards so chained internal
        // `Where` nodes cannot alias or delete another queued replacement.
        if !graph.outputs().contains(&out) {
            continue;
        }
        let Some(WeightRef::Inline(cond_init)) = graph.initializers().get(cond) else {
            continue;
        };
        if cond_init.dtype != DataType::Bool || cond_init.data.len() != 1 {
            continue;
        }
        let Ok(out_shape) = logical_shape(graph, out) else {
            continue;
        };
        if cond_init.data[0] != 0 {
            if logical_shape(graph, *x).ok().as_deref() == Some(out_shape.as_slice())
                && !graph.outputs().contains(x)
            {
                where_true.push((node.id(), out, *x));
            }
        } else if let Some(WeightRef::Inline(y_init)) = graph.initializers().get(y)
            && y_init.dtype == DataType::Float32
            && y_init.data.len() == 4
            && out_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) == Some(1)
        {
            where_false.push((node.id(), out, out_shape, y_init.data.clone()));
        }
    }
    for (wid, out, x) in where_true {
        rewire_value(graph, out, x);
        graph.remove_node(wid);
    }
    for (wid, out, shape, elem_bytes) in where_false {
        let name = graph.value(out).name.clone();
        let dims: Vec<nxrt_ir::Dim> = shape.iter().copied().map(nxrt_ir::Dim::Static).collect();
        let replacement = graph.create_value(DataType::Float32, dims);
        if let Some(n) = name {
            graph.value_mut(out).set_name(None);
            graph.value_mut(replacement).set_name(Some(n));
        }
        graph.set_initializer(
            replacement,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Float32, shape, elem_bytes.to_vec()).into(),
            ),
        );
        rewire_value(graph, out, replacement);
        graph.remove_node(wid);
    }

    // 2. Remove dead `Slice` nodes left behind by false `Where` guards so
    //    `LinearAttention` trajectory outputs and conv inputs become single-use/dead.
    let dead_slices: Vec<NodeId> = graph
        .nodes()
        .values()
        .filter(|node| {
            node.is_default_domain()
                && node.op_type == "Slice"
                && node.overload.is_empty()
                && !node.has_runtime_artifact()
                && node
                    .output_values()
                    .all(|vid| !graph.outputs().contains(&vid) && graph.uses(vid).is_empty())
        })
        .map(|node| node.id())
        .collect();
    for sid in dead_slices {
        graph.remove_node(sid);
    }

    // 3. Drop unused `trajectory` (output slot 2) from `LinearAttention` nodes.
    let dead_trajs: Vec<NodeId> = graph
        .nodes()
        .values()
        .filter(|node| {
            let opset = graph.effective_opset(node).unwrap_or(0);
            crate::linear_attention::matches(node, opset)
                && node.overload.is_empty()
                && !node.has_runtime_artifact()
                && node
                    .outputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .is_some_and(|traj| {
                        !graph.outputs().contains(&traj) && graph.uses(traj).is_empty()
                    })
        })
        .map(|node| node.id())
        .collect();
    for la_id in dead_trajs {
        if graph.node(la_id).outputs().len() > 2 {
            graph.replace_output(la_id, 2, None);
        }
        let mut new_len = graph.node(la_id).outputs().len();
        while new_len > 0 && graph.node(la_id).outputs()[new_len - 1].is_none() {
            new_len -= 1;
        }
        graph.truncate_outputs(la_id, new_len);
    }

    // 4. Bypass full-extent identity `Slice` nodes on non-output sources (active verify).
    let mut identity_slices = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain()
            || node.op_type != "Slice"
            || !node.overload.is_empty()
            || !node.attributes.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        let Some(data) = node.inputs().first().copied().flatten() else {
            continue;
        };
        let Some(out) = node.outputs().first().copied().flatten() else {
            continue;
        };
        if graph.outputs().contains(&data) || graph.inputs().contains(&data) {
            continue;
        }
        let (Ok(data_shape), Ok(out_shape)) =
            (logical_shape(graph, data), logical_shape(graph, out))
        else {
            continue;
        };
        if data_shape != out_shape {
            continue;
        }
        let Some(starts) = node
            .inputs()
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| inline_i64_values(graph, id))
        else {
            continue;
        };
        let Some(ends) = node
            .inputs()
            .get(2)
            .copied()
            .flatten()
            .and_then(|id| inline_i64_values(graph, id))
        else {
            continue;
        };
        let axes = match node.inputs().get(3).copied().flatten() {
            Some(axes_id) => match inline_i64_values(graph, axes_id) {
                Some(v) => v,
                None => continue,
            },
            None => (0..starts.len() as i64).collect(),
        };
        if starts.len() != ends.len() || starts.len() != axes.len() {
            continue;
        }
        if let Some(steps_id) = node.inputs().get(4).copied().flatten() {
            let Some(steps) = inline_i64_values(graph, steps_id) else {
                continue;
            };
            if steps.len() != starts.len() || steps.iter().any(|&s| s != 1) {
                continue;
            }
        }
        let rank = data_shape.len() as i64;
        let full = starts.iter().zip(&ends).zip(&axes).all(|((&s, &e), &a)| {
            let axis = if a < 0 { a + rank } else { a };
            axis >= 0 && axis < rank && s == 0 && e >= data_shape[axis as usize] as i64
        });
        if full {
            identity_slices.push((out, data));
        }
    }
    for (out, data) in identity_slices {
        rewire_value(graph, out, data);
    }
}

fn simplify_single_token_valid_prefix(graph: &mut Graph) {
    if single_query_past(graph).is_none() {
        return;
    }
    let is_named_valid_tokens = |g: &Graph, id: ValueId| -> bool {
        g.inputs().contains(&id)
            && g.value(id).name.as_deref() == Some("valid_tokens")
            && g.value(id).dtype() == DataType::Int64
            && logical_shape(g, id).ok().as_deref() == Some(&[1])
    };
    let mut la_rewires: Vec<(NodeId, usize, ValueId)> = Vec::new();
    let mut conv_rewires: Vec<(ValueId, ValueId)> = Vec::new();
    let mut min_rewires: Vec<(ValueId, ValueId)> = Vec::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        if node.is_default_domain()
            && node.op_type == "Min"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(lhs), Some(rhs)] = node.inputs()
            && let Some(out_id) = node.outputs().first().copied().flatten()
            && !graph.outputs().contains(&out_id)
        {
            if is_named_valid_tokens(graph, *rhs)
                && inline_i64_values(graph, *lhs).as_deref() == Some(&[0, 1])
            {
                min_rewires.push((out_id, *lhs));
            } else if is_named_valid_tokens(graph, *lhs)
                && inline_i64_values(graph, *rhs).as_deref() == Some(&[0, 1])
            {
                min_rewires.push((out_id, *rhs));
            }
        } else if crate::linear_attention::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let Some(q_id) = node.inputs().first().copied().flatten()
            && logical_shape(graph, q_id)
                .ok()
                .is_some_and(|shape| matches!(shape.as_slice(), [1, 1, _]))
        {
            for slot in [4usize, 5usize] {
                let Some(gate_id) = node.inputs().get(slot).copied().flatten() else {
                    continue;
                };
                let Some(where_id) = graph.value(gate_id).producer() else {
                    continue;
                };
                let where_node = graph.node(where_id);
                if where_node.is_default_domain()
                    && where_node.op_type == "Where"
                    && where_node.overload.is_empty()
                    && !where_node.has_runtime_artifact()
                    && let [Some(mask), Some(inner), Some(zero)] = where_node.inputs()
                    && is_zero_f32_constant(graph, *zero)
                    && let Some((vt_id, _)) = match_valid_tokens_mask(graph, *mask, 1)
                    && is_named_valid_tokens(graph, vt_id)
                {
                    la_rewires.push((node.id(), slot, *inner));
                }
            }
        } else if crate::causal_conv::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(x_id), _, _, Some(past_id)] = node.inputs()
            && let Some(conv_present) = node.outputs().get(1).copied().flatten()
            && let (Ok(x_shape), Ok(past_shape)) =
                (logical_shape(graph, *x_id), logical_shape(graph, *past_id))
            && let ([1, _, 1], [1, _, history]) = (x_shape.as_slice(), past_shape.as_slice())
            && let Some((vt_id, gather_out, _, _, _)) =
                match_conv_valid_gather(graph, node, *x_id, *past_id, *history)
            && is_named_valid_tokens(graph, vt_id)
        {
            conv_rewires.push((gather_out, conv_present));
        }
    }
    for (nid, slot, inner) in la_rewires {
        let mut node = graph.node(nid).clone();
        node.set_input(slot, Some(inner));
        graph.replace_node(nid, node);
    }
    for (min_out, const_01) in min_rewires {
        let consumers: Vec<(NodeId, u32)> = graph.uses(min_out).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < graph.node(cid).inputs().len() {
                graph.replace_input(cid, slot as usize, Some(const_01));
            }
        }
    }
    let mut outputs_changed = false;
    let mut new_outputs = graph.outputs().to_vec();
    for (gather_out, conv_present) in conv_rewires {
        let consumers: Vec<(NodeId, u32)> = graph.uses(gather_out).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < graph.node(cid).inputs().len() {
                graph.replace_input(cid, slot as usize, Some(conv_present));
            }
        }
        let gather_name = graph.value(gather_out).name.clone();
        for output in &mut new_outputs {
            if *output == gather_out {
                *output = conv_present;
                outputs_changed = true;
            }
        }
        if let Some(name) = gather_name {
            graph.value_mut(conv_present).set_name(Some(name));
            graph.value_mut(gather_out).set_name(None);
        }
    }
    // For PLE token history on S == 1, `GatherElements(Concat(past [1,H], tok [1,1], axis=1), Unsqueeze(Add(vt, [0..H]), [0]), axis=1)`
    // equals `Reshape(Slice(hist, -H, i64::MAX, axis=1), [1,H])` on NGramLookup's `Concat(past, tok, axis=1)`.
    // Rewriting it into that canonical form keeps `prologue_fusion::match_ngram_hash` active on S == 1 decode
    // and drops the last S == 1 use of `valid_tokens`.
    let mut ple_tok_rewires: Vec<(ValueId, ValueId, usize)> = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain()
            || !matches!(node.op_type.as_str(), "Gather" | "GatherElements")
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0) != 1
        {
            continue;
        }
        let [Some(data), Some(indices)] = node.inputs() else {
            continue;
        };
        let Some(gather_out) = node.outputs().first().copied().flatten() else {
            continue;
        };
        let Some(concat_id) = graph.value(*data).producer() else {
            continue;
        };
        let concat = graph.node(concat_id);
        if !concat.is_default_domain()
            || concat.op_type != "Concat"
            || concat.attr("axis").and_then(|a| a.as_int()) != Some(1)
        {
            continue;
        }
        let [Some(past), Some(tok)] = concat.inputs() else {
            continue;
        };
        let (Ok(past_shape), Ok(tok_shape)) =
            (logical_shape(graph, *past), logical_shape(graph, *tok))
        else {
            continue;
        };
        let ([1, history], [1, 1]) = (past_shape.as_slice(), tok_shape.as_slice()) else {
            continue;
        };
        let raw_indices = if node.op_type == "GatherElements" {
            let Some(unsq) = graph.value(*indices).producer().map(|id| graph.node(id)) else {
                continue;
            };
            if !unsq.is_default_domain() || unsq.op_type != "Unsqueeze" {
                continue;
            }
            let Some(inner) = unsq.inputs().first().copied().flatten() else {
                continue;
            };
            inner
        } else {
            *indices
        };
        let Some((vt_id, _)) = match_conv_valid_indices(graph, raw_indices, *history) else {
            continue;
        };
        if !is_named_valid_tokens(graph, vt_id) {
            continue;
        }
        // Prefer NGramLookup's sibling `Concat(past, tok, axis=1)` (which has Slice consumers)
        // so `match_ngram_hash` sees `present_tokens` directly on the same `history` value.
        let history_val = graph
            .nodes()
            .values()
            .find_map(|cand| {
                if cand.id() != concat_id
                    && cand.is_default_domain()
                    && cand.op_type == "Concat"
                    && cand.attr("axis").and_then(|a| a.as_int()) == Some(1)
                    && cand.inputs() == [Some(*past), Some(*tok)]
                {
                    cand.outputs().first().copied().flatten()
                } else {
                    None
                }
            })
            .unwrap_or(*data);
        ple_tok_rewires.push((gather_out, history_val, *history));
    }
    for (gather_out, history_val, history) in ple_tok_rewires {
        let make_i64_const = |g: &mut Graph, vals: &[i64]| -> ValueId {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let data = nxrt_ir::TensorData::from_raw(DataType::Int64, vec![vals.len()], bytes);
            let id = g.create_value(DataType::Int64, nxrt_ir::static_shape([vals.len()]));
            g.set_initializer(id, WeightRef::Inline(data.into()));
            id
        };
        let next_id = |g: &Graph| -> NodeId {
            NodeId(g.nodes().keys().map(|id| id.0).max().unwrap_or(0) + 1)
        };
        let starts = make_i64_const(graph, &[-(history as i64)]);
        let ends = make_i64_const(graph, &[i64::MAX]);
        let axes = make_i64_const(graph, &[1]);
        let shape_const = make_i64_const(graph, &[1, history as i64]);
        let sl_out = graph.create_value(DataType::Int64, nxrt_ir::static_shape([1, history]));
        let sl_id = next_id(graph);
        graph.insert_node(Node::new(
            sl_id,
            "Slice",
            vec![Some(history_val), Some(starts), Some(ends), Some(axes)],
            vec![sl_out],
        ));
        let target = graph.create_value(DataType::Int64, nxrt_ir::static_shape([1, history]));
        let rs_id = next_id(graph);
        graph.insert_node(Node::new(
            rs_id,
            "Reshape",
            vec![Some(sl_out), Some(shape_const)],
            vec![target],
        ));
        let consumers: Vec<(NodeId, u32)> = graph.uses(gather_out).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < graph.node(cid).inputs().len() {
                graph.replace_input(cid, slot as usize, Some(target));
            }
        }
        let gather_name = graph.value(gather_out).name.clone();
        for output in &mut new_outputs {
            if *output == gather_out {
                *output = target;
                outputs_changed = true;
            }
        }
        if let Some(name) = gather_name {
            graph.value_mut(target).set_name(Some(name));
            graph.value_mut(gather_out).set_name(None);
        }
    }
    if outputs_changed {
        graph.set_outputs(new_outputs);
    }
}

fn compile_graph(
    device: &Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<(
    Executable,
    GraphIndexStatus,
    Vec<InputBinding>,
    Vec<RowBinding>,
)> {
    let started = graph_timer();
    let operations = graph.nodes().len();
    graph
        .validate()
        .map_err(|errors| invalid(format!("invalid ONNX graph: {errors:?}")))?;
    let device_info = device.info()?;
    let subgroup = device_info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    let fuse_stream_slices = subgroup
        && graph
            .nodes()
            .values()
            .any(|node| node.op_type == "Slice" && node.is_default_domain());
    let fold_shapes = graph
        .nodes()
        .values()
        .any(|node| node.is_default_domain() && node.op_type == "Shape");
    let normalize_cast_like = graph
        .nodes()
        .values()
        .any(|node| node.is_default_domain() && node.op_type == "CastLike");
    let retained_projection = graph
        .outputs()
        .first()
        .and_then(|&id| graph.value(id).producer())
        .and_then(|id| retained_grouped_replacement(graph, graph.node(id), &OnceCell::new()));
    let gguf_rewrites: Vec<(NodeId, Node)> = graph
        .nodes()
        .iter()
        .filter(|(id, _)| {
            retained_projection
                .as_ref()
                .is_none_or(|(producer, _)| id != producer)
        })
        .filter_map(|(node_id, node)| specialize_gguf_for_graph(node).map(|n| (node_id, n)))
        .collect();
    let fuse_packed = graph.nodes().values().any(|node| {
        node.is_default_domain()
            && matches!(
                node.op_type.as_str(),
                "DequantizePacked" | "Cast" | "CastLike"
            )
    });
    let fuse_writeback = graph
        .nodes()
        .values()
        .any(|node| node.is_default_domain() && node.op_type == "Reshape");
    let transposed_gemms: Vec<_> = graph
        .nodes()
        .values()
        .filter(|node| nxrt_ir::packed_matmul::is_transposed_gemm(graph, node))
        .map(|node| node.id())
        .collect();
    let rewritten;
    let graph = if fold_shapes
        || normalize_cast_like
        || retained_projection.is_some()
        || !gguf_rewrites.is_empty()
        || fuse_packed
        || fuse_writeback
        || fuse_stream_slices
        || !transposed_gemms.is_empty()
    {
        let mut candidate = graph.clone();
        let context = PassContext::new();
        if let Some((producer, replacement)) = retained_projection {
            candidate.replace_node(replacement.id(), replacement);
            candidate.remove_nodes(&[producer]);
            candidate.ensure_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        }
        for (node_id, specialized) in gguf_rewrites {
            candidate.replace_node(node_id, specialized);
        }
        if normalize_cast_like {
            let cast_like_rewrites: Vec<(NodeId, Node)> = candidate
                .nodes()
                .iter()
                .filter_map(|(node_id, node)| {
                    let opset = candidate.effective_opset(node).unwrap_or(0);
                    if !crate::cast::is_cast_like(node, opset) {
                        return None;
                    }
                    let [Some(data), Some(target)] = node.inputs() else {
                        return None;
                    };
                    let src_dtype = candidate.value(*data).dtype();
                    let dst_dtype = candidate.value(*target).dtype();
                    let mut updated = node.clone();
                    if src_dtype == dst_dtype {
                        updated.op_type = "Identity".to_string();
                        updated.attributes.clear();
                    } else {
                        updated.op_type = "Cast".to_string();
                        updated.attributes.insert(
                            "to".to_string(),
                            nxrt_ir::Attribute::Int(i64::from(dst_dtype.to_onnx())),
                        );
                    }
                    Some((node_id, updated.with_inputs(vec![Some(*data)])))
                })
                .collect();
            for (node_id, updated) in cast_like_rewrites {
                candidate.replace_node(node_id, updated);
            }
        }
        if fuse_packed {
            PackedMatMulFusion::selecting(crate::packed_matmul::accepts_graph)
                .run(&mut candidate, &context)
                .map_err(|error| invalid(format!("rewriting packed Drift projections: {error}")))?;
            QuantizedGroupedFusion::selecting(crate::packed_grouped::accepts)
                .run(&mut candidate, &context)
                .map_err(|error| {
                    invalid(format!(
                        "rewriting packed Drift expert projections: {error}"
                    ))
                })?;
        }
        // Express unclaimed Gemm projections in the shared internal MatMul
        // representation so the existing ordered projection and pairing passes
        // can bind the original RHS storage.
        for id in transposed_gemms {
            let mut node = candidate.node(id).clone();
            if !nxrt_ir::packed_matmul::is_transposed_gemm(&candidate, &node) {
                continue;
            }
            let right = node.inputs()[1].expect("validated Gemm right input");
            let info = candidate.value(right);
            let mut shape = info.shape().to_vec();
            if shape.len() != 2 {
                return Err(unsupported(
                    &node,
                    "Gemm transB requires a rank-two weight matrix",
                ));
            }
            shape.swap(0, 1);
            let transposed = candidate.create_value(info.dtype(), shape);
            let transpose = Node::new(id, "Transpose", vec![Some(right)], vec![transposed]);
            candidate.insert_node(transpose);
            node.op_type = "MatMul".into();
            node.version = None;
            node.attributes.clear();
            node.set_input(1, Some(transposed));
            candidate.replace_node(id, node);
        }
        PackedGroupedSwiGluFusion::selecting(crate::packed_grouped::accepts_graph)
            .run(&mut candidate, &context)
            .map_err(|error| invalid(format!("rewriting packed Drift expert SwiGLU: {error}")))?;
        if fold_shapes {
            // Folding can expose layout parameters. Infer the resulting layouts
            // before folding Shape consumers in the next round.
            loop {
                let before = candidate.nodes().len();
                ConstantFolding
                    .run(&mut candidate, &context)
                    .map_err(|error| {
                        invalid(format!("folding concrete Drift graph constants: {error}"))
                    })?;
                if candidate.nodes().len() == before || !has_symbolic_shapes(&candidate) {
                    break;
                }
                infer_shapes(&mut candidate)?;
            }
        }
        nxrt_optimizer::rank_histogram::RankHistogramLookup
            .run(&mut candidate, &context)
            .map_err(|error| invalid(format!("rewriting Drift rank lookup: {error}")))?;
        super::visibility::Fuse
            .run(&mut candidate, &context)
            .map_err(|error| invalid(format!("rewriting Drift index visibility: {error}")))?;
        super::share_indices::ShareIndexExpressions
            .run(&mut candidate, &context)
            .map_err(|error| invalid(format!("sharing Drift index expressions: {error}")))?;
        simplify_single_token_valid_prefix(&mut candidate);
        elide_terminal_trajectory_slices(&mut candidate);
        DeadNodeElimination
            .run(&mut candidate, &context)
            .map_err(|error| invalid(format!("pruning the concrete Drift graph: {error}")))?;
        if fold_shapes && has_symbolic_shapes(&candidate) {
            infer_shapes(&mut candidate)?;
        }
        if fuse_writeback {
            super::stream_writeback::Fuse
                .run(&mut candidate, &context)
                .map_err(|error| invalid(format!("rewriting Drift stream writeback: {error}")))?;
        }
        if std::env::var_os("NXRT_DRIFT_FUSE_STREAM_MIX").is_some() {
            super::stream_writeback::FuseMix
                .run(&mut candidate, &context)
                .map_err(|error| invalid(format!("rewriting Drift stream mix: {error}")))?;
            DeadNodeElimination
                .run(&mut candidate, &context)
                .map_err(|error| invalid(format!("pruning Drift stream mix: {error}")))?;
        }
        if fuse_stream_slices {
            super::stream_writeback::FuseProjectionSlices
                .run(&mut candidate, &context)
                .map_err(|error| {
                    invalid(format!("pairing Drift stream projection slices: {error}"))
                })?;
            DeadNodeElimination
                .run(&mut candidate, &context)
                .map_err(|error| {
                    invalid(format!(
                        "pruning paired Drift stream projection slices: {error}"
                    ))
                })?;
        }
        rewritten = candidate;
        &rewritten
    } else {
        graph
    };
    if graph
        .inputs()
        .iter()
        .chain(graph.outputs())
        .any(|&id| graph.value(id).dtype() == DataType::Bool)
    {
        return Err(invalid(
            "whole graph BOOL masks use internal word storage and cannot be boundary tensors",
        ));
    }
    let order = graph
        .topological_order()
        .map_err(|error| invalid(format!("ONNX graph order: {error:?}")))?;
    let matcher = MatchSession::new(graph)
        .map_err(|error| invalid(format!("indexing Drift whole-graph IR patterns: {error}")))?;
    let recurrent_layouts = recurrent_boundary_layouts(graph, subgroup)?;
    let flat_cache_layouts = flat_scatter_cache_layouts(graph)?;
    let tail_layouts = super::tail_state::TailLayouts::recognize(graph)?;

    let packed_cache_casts = packed_attention_casts(graph);
    let packed_update_casts = packed_scatter_casts(graph, aliased_outputs);
    let half_conv_casts = half_conv_weight_casts(graph);
    // Identify single-row fixed-KV ScatterElements whose input and output alias
    // the exact same live MetalSharedTensor so we can omit the input port and
    // update only the single target row in place (O(head_dim) instead of O(ctx)).
    let mut aliased_inputs: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    let mut in_place_scatter_outputs: std::collections::HashSet<ValueId> =
        std::collections::HashSet::new();
    for (out_slot, &out_id) in graph.outputs().iter().enumerate() {
        if !aliased_outputs.get(out_slot).copied().unwrap_or(false) {
            continue;
        }
        let Some(prod_id) = graph.value(out_id).producer() else {
            continue;
        };
        let prod = graph.node(prod_id);
        let opset = graph.effective_opset(prod).unwrap_or(0);
        if !prod.overload.is_empty() || prod.has_runtime_artifact() {
            continue;
        }
        let is_tensor_scatter = crate::scatter::is_tensor_scatter(prod, opset);
        let is_elements = crate::scatter::is_scatter_elements(prod, opset)
            && !prod
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none");
        if !is_tensor_scatter && !is_elements {
            continue;
        }
        let (data, updates, indices_opt) = if is_tensor_scatter {
            match prod.inputs() {
                [Some(data), Some(updates)] => (*data, *updates, None),
                [Some(data), Some(updates), opt_idx] => (*data, *updates, *opt_idx),
                _ => continue,
            }
        } else {
            let [Some(data), Some(indices), Some(updates)] = prod.inputs() else {
                continue;
            };
            (*data, *updates, Some(*indices))
        };
        if !graph.inputs().contains(&data)
            || graph.outputs().contains(&data)
            || graph.uses(data).as_slice() != [(prod_id, 0)]
        {
            continue;
        }
        let dtype = graph.value(data).dtype();
        let narrow = packed_update_casts.contains_key(&updates);
        let dtype_ok = if is_tensor_scatter {
            matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, _)
                    | (DataType::Float32 | DataType::BFloat16, false)
            )
        } else {
            matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, true) | (DataType::Float32, false)
            )
        };
        if !dtype_ok {
            continue;
        }
        let (Ok(shape), Ok(upd_shape)) =
            (logical_shape(graph, data), logical_shape(graph, updates))
        else {
            continue;
        };
        let axis = if is_tensor_scatter {
            let Some((axis, _)) = crate::scatter::tensor_scatter_axis_mode(prod, shape.len())
            else {
                continue;
            };
            axis
        } else {
            let Some(axis) = crate::scatter::elements_axis(prod, shape.len()) else {
                continue;
            };
            axis
        };
        let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
        let index_ok = if is_tensor_scatter {
            upd_rows >= 1
                && upd_rows <= shape[axis]
                && indices_opt.is_none_or(|idx| {
                    graph.value(idx).dtype() == DataType::Int64
                        && logical_shape(graph, idx).is_ok_and(|s| s == [shape[0]])
                })
        } else {
            let indices = indices_opt.expect("ScatterElements indices");
            let idx_src = graph
                .value(indices)
                .producer()
                .and_then(|pid| {
                    let pn = graph.node(pid);
                    scatter_index_expand(graph, pn, graph.effective_opset(pn).unwrap_or(0))
                        .map(|(src, _, _)| src)
                })
                .unwrap_or(indices);
            let Ok(idx_shape) = logical_shape(graph, idx_src) else {
                continue;
            };
            upd_rows >= 1 && nxrt_ir::checked_numel(&idx_shape) == Some(upd_rows)
        };
        let direct_metal_unified = cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && device_info.capabilities
                & u64::from(
                    ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
                        | ffi::NXRT_DRIFT_FFI_IMPORT_HOST
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER,
                )
                == u64::from(
                    ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
                        | ffi::NXRT_DRIFT_FFI_IMPORT_HOST
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER,
                );
        let lowered_output = flat_cache_layouts
            .get(&out_id)
            .copied()
            .or_else(|| tensor(graph, out_id).ok());
        let flat_output = lowered_output.is_some_and(|t| matches!(t.shape(), [1, 1, 1, _]));
        if direct_metal_unified
            && flat_output
            && index_ok
            && shape == logical_shape(graph, out_id).unwrap_or_default()
        {
            aliased_inputs.insert(data);
            in_place_scatter_outputs.insert(out_id);
        }
    }
    let gate_views = recurrent_gate_transposes(graph)?;
    let mut gate_transposes = HashMap::new();
    let mut builder = device.builder()?;
    let mut values = HashMap::new();

    let mut skipped_views = std::collections::HashSet::new();
    let mut l2_normalizations = HashMap::new();
    let mut l2_divides = HashMap::new();
    let mut direct_matmuls = HashMap::new();
    let mut packed_rhs_matmuls = HashMap::new();
    if subgroup && builder.supports_x_workgroup(32)? {
        for node in graph.nodes().values() {
            if let Some(pattern) = super::packed_rhs_matmul::Match::recognize(graph, &matcher, node)
            {
                let sum = pattern.relu.and_then(|(_, activated)| {
                    super::packed_rhs_matmul::private_head_sum(graph, activated)
                });
                let sum = if let Some(sum) = sum
                    && let [1, _, heads, _] = tensor(graph, pattern.left)?.shape()
                    && builder.supports_x_workgroup(heads as u32 * 32)?
                {
                    Some(sum)
                } else {
                    None
                };
                let masked = sum.and_then(|(_, output)| {
                    super::packed_rhs_matmul::masked_scores(graph, &matcher, output)
                });
                let queries = logical_shape(graph, pattern.left)?
                    .get(1)
                    .copied()
                    .unwrap_or(0);
                // Wide queries (> 16) only use packed_rhs_matmul when the full
                // masked head-sum lightning indexer matches so unmasked GEMMs keep
                // their tiled matmul path.
                if queries > 16 && masked.is_none() {
                    continue;
                }
                skipped_views.extend(pattern.views);
                skipped_views.extend(pattern.relu.map(|(id, _)| id));
                if let Some((sum_id, _)) = sum {
                    skipped_views.insert(sum_id);
                }
                let dispatch = if let Some(masked) = &masked {
                    skipped_views.extend([node.id(), masked.divide]);
                    masked.select
                } else {
                    node.id()
                };
                packed_rhs_matmuls.insert(dispatch, (pattern, sum.map(|(_, out)| out), masked));
            }
        }
    }
    if graph_timer().is_some() {
        eprintln!(
            "drift-packed-f16-cache attention_reads={} rhs_matmuls={} scatter_updates={} rhs_relu={} rhs_head_sums={} rhs_masked={}",
            packed_cache_casts.len(),
            packed_rhs_matmuls.len(),
            packed_update_casts.len(),
            packed_rhs_matmuls
                .values()
                .filter(|(pattern, _, _)| pattern.relu.is_some())
                .count(),
            packed_rhs_matmuls
                .values()
                .filter(|(_, sum, _)| sum.is_some())
                .count(),
            packed_rhs_matmuls
                .values()
                .filter(|(_, _, masked)| masked.is_some())
                .count()
        );
    }
    let mut prefill_transposes = Vec::new();
    if subgroup && builder.supports_x_workgroup(32)? {
        for matched in matcher
            .find_matches(&L2_NORMALIZATION_PATTERN, closed_options())
            .map_err(|error| invalid(format!("matching L2 normalization patterns: {error}")))?
        {
            if let Some(norm) = l2_square_reduction(graph, &matched) {
                skipped_views.insert(norm.square);
                l2_normalizations.insert(norm.reduce, norm.input);
                l2_divides.insert(norm.divide, norm);
            }
        }
        for transpose in graph.nodes().values() {
            if let Some((matmul, right, rows)) = direct_matmul_source(graph, transpose) {
                direct_matmuls.insert(matmul, right);
                skipped_views.insert(transpose.id());
                if rows > 1 {
                    prefill_transposes.push((matmul, transpose.id()));
                }
            }
        }
    }
    let conv_normalization =
        subgroup && builder.supports_x_workgroup(crate::causal_conv::NORMALIZATION_WORKGROUP)?;
    let mut conv_norm_pairs = HashMap::new();
    let paired_recurrent_l2: HashMap<_, _> = graph
        .nodes()
        .values()
        .filter_map(|node| {
            if !crate::linear_attention::matches(node, graph.effective_opset(node)?)
                || !node.overload.is_empty()
                || node.has_runtime_artifact()
            {
                return None;
            }
            let pair = |slot: u32| {
                let output = node.inputs().get(slot as usize).copied().flatten()?;
                let reshape = graph.node(graph.value(output).producer()?);
                let [Some(divided), Some(shape)] = reshape.inputs() else {
                    return None;
                };
                if !reshape.is_default_domain()
                    || reshape.op_type != "Reshape"
                    || !reshape.overload.is_empty()
                    || reshape.has_runtime_artifact()
                    || !reshape.attributes.is_empty()
                    || !graph.is_constant_initializer(*shape)
                    || graph.outputs().contains(&output)
                    || graph.uses(output).as_slice() != [(node.id(), slot)]
                    || graph.outputs().contains(divided)
                    || graph.uses(*divided).as_slice() != [(reshape.id(), 0)]
                {
                    return None;
                }
                let norm = l2_divides.get(&graph.value(*divided).producer()?)?;
                Some((norm, reshape.id(), output))
            };
            let (q, q_view, q_output) = pair(0)?;
            let (k, k_view, k_output) = pair(1)?;
            if logical_shape(graph, q.input).ok()? != logical_shape(graph, k.input).ok()?
                || device_info.max_buffer_arguments < 6
            {
                return None;
            }
            for (norm, view) in [(q, q_view), (k, k_view)] {
                skipped_views.extend([norm.reduce, norm.shift, norm.root, norm.divide, view]);
            }
            // Convolution may replace these values only when the L2 expression
            // consumes every use of the unnormalized tensor.
            let private_input = |norm: &L2Normalization| {
                let uses = graph.uses(norm.input);
                !graph.outputs().contains(&norm.input)
                    && uses.len() == 3
                    && uses
                        .iter()
                        .all(|&(consumer, _)| consumer == norm.square || consumer == norm.divide)
            };
            if conv_normalization && private_input(q) && private_input(k) {
                conv_norm_pairs.insert(
                    [q.input, k.input],
                    ([q.epsilon_bits, k.epsilon_bits], [q_output, k_output]),
                );
            }
            let q = (q.input, q.epsilon_bits, q_output);
            let k = (k.input, k.epsilon_bits, k_output);
            Some((node.id(), [q, k]))
        })
        .collect();
    let mut paired_matmuls =
        pair_ordered_matmuls(graph, &order, &mut direct_matmuls, &mut skipped_views)?;
    // Keep unmatched prefill projections on the native matrix path.
    for (matmul, transpose) in prefill_transposes {
        if direct_matmuls.remove(&matmul).is_some() {
            skipped_views.remove(&transpose);
        }
    }
    let mut ordered_weight_layouts = HashMap::new();
    for [wide, gate] in paired_matmuls.values() {
        // A direct column is private by construction. Bind its backing as a
        // single channel row so the shader needs no physical reshape.
        if matches!(gate.rhs, ProjectionRhs::Column) {
            ordered_weight_layouts.insert(gate.weights, gate.layout);
        }
        let [1, 1, _, inner] = wide.layout.shape() else {
            continue;
        };
        // The SIMD kernel can read a flat bank when each weight row is
        // vector-aligned and the transpose is its only logical consumer.
        if inner % 4 == 0
            && !graph.outputs().contains(&wide.weights)
            && let ProjectionRhs::Transposed(rhs) = wide.rhs
            && !graph.outputs().contains(&rhs)
            && graph.uses(wide.weights).len() == 1
            && graph.uses(rhs).len() == 1
            && let Ok(words) = i32::try_from(wide.layout.bytes / 4)
        {
            ordered_weight_layouts
                .insert(wide.weights, Tensor::new([1, 1, 1, words], Scalar::F32)?);
        }
    }

    // Preserve the caller's slot numbers while omitting values that cannot
    // reach an executable output after graph rewriting.
    let mut bindings = Vec::new();
    let mut chunked = HashMap::new();
    let mut compact = HashMap::new();
    let mut row_bindings = Vec::new();
    for (slot, &id) in graph.inputs().iter().enumerate() {
        if (graph.uses(id).is_empty() && !graph.outputs().contains(&id))
            || logical_shape(graph, id)?.contains(&0)
        {
            continue;
        }
        let packed_bytes = if graph.value(id).dtype() == DataType::Uint8 {
            let shape = logical_shape(graph, id)?;
            match shape.as_slice() {
                &[bytes] if bytes > chunk_limit => Some(bytes),
                _ => None,
            }
        } else {
            None
        };
        if let Some(bytes) = packed_bytes {
            let mut chunks = None;
            for consumer in graph.consumers(id) {
                let node = graph.node(consumer);
                if !crate::packed_codecs::is_dequantize_gather(
                    node,
                    graph.effective_opset(node).unwrap_or(0),
                ) || node.inputs()[0] != Some(id)
                    || node.inputs()[1] == Some(id)
                {
                    return Err(unsupported(
                        node,
                        "oversized packed input requires row gather consumers",
                    ));
                }
                let layout = crate::packed_codecs::packed_row_chunks(node, chunk_limit)?;
                if chunks.as_ref().is_some_and(|prior| prior != &layout) {
                    return Err(unsupported(
                        node,
                        "packed row consumers disagree on chunk boundaries",
                    ));
                }
                chunks = Some(layout);
            }
            let Some((_, chunks)) =
                chunks.filter(|(_, chunks)| chunks.iter().sum::<usize>() == bytes)
            else {
                return Err(invalid(format!(
                    "oversized packed input {id:?} has no matching row metadata"
                )));
            };
            if let Some((window, start_row)) = static_packed_gather_window(graph, id, chunk_limit) {
                let words = (window.len() / 4) as i32;
                let port = builder.input(Tensor::new([1, 1, 1, words], Scalar::I32)?)?;
                chunked.insert(id, (vec![port], Some(start_row)));
                bindings.push((slot, window));
                continue;
            }
            if let [consumer] = graph.consumers(id).as_slice() {
                let node = graph.node(*consumer);
                let metadata = nxrt_ir::dequantize_packed::Metadata::from_node(node)
                    .map_err(|error| unsupported(node, error))?;
                let (rows, elements) = nxrt_ir::dequantize_packed_gather::row_geometry(&metadata)
                    .map_err(|error| unsupported(node, error))?;
                let (block, size) = metadata.format().block();
                let plan = match RowBinding::plan(
                    graph,
                    slot,
                    node.inputs()[1].expect("validated gather indices"),
                    bindings.len(),
                    rows,
                    elements / block * size,
                    row_compiler,
                ) {
                    Ok(plan) => plan,
                    Err(error) => {
                        if graph_timer().is_some() {
                            eprintln!(
                                "drift-compact-row-binding-declined node={} reason={error}",
                                node.id().0,
                            );
                        }
                        None
                    }
                };
                if let Some(plan) = plan {
                    let data = builder.input(Tensor::new(
                        [1, 1, 1, (plan.data_bytes() / 4) as i32],
                        Scalar::I32,
                    )?)?;
                    let identities =
                        builder.input(Tensor::new([1, 1, 1, plan.count as i32], Scalar::I32)?)?;
                    bindings.extend([
                        (slot, 0..plan.data_bytes()),
                        (slot, 0..plan.identities_bytes()),
                    ]);
                    chunked.insert(id, (vec![data], None));
                    compact.insert(id, identities);
                    row_bindings.push(plan);
                    continue;
                }
            }
            let mut offset = 0;
            let mut ports = Vec::with_capacity(chunks.len());
            for bytes in chunks {
                ports
                    .push(builder.input(Tensor::new([1, 1, 1, (bytes / 4) as i32], Scalar::I32)?)?);
                bindings.push((slot, offset..offset + bytes));
                offset += bytes;
            }
            chunked.insert(id, (ports, None));
        } else {
            if aliased_inputs.contains(&id) {
                continue;
            }
            if let Some(&descriptor) = tail_layouts.inputs.get(&id) {
                bindings.push((slot, 0..descriptor.bytes));
                values.insert(id, builder.input(descriptor)?);
                continue;
            }
            if let Some(&descriptor) = ordered_weight_layouts.get(&id) {
                bindings.push((slot, 0..descriptor.bytes));
                let backing = builder.input(descriptor)?;
                let logical = builder.reshape(&backing, tensor(graph, id)?.shape())?;
                values.insert(id, logical);
                continue;
            }
            let descriptor = match recurrent_layouts
                .get(&id)
                .or_else(|| flat_cache_layouts.get(&id))
            {
                Some(descriptor) => *descriptor,
                None => tensor(graph, id)?,
            };
            bindings.push((slot, 0..descriptor.bytes));
            values.insert(id, builder.input(descriptor)?);
        }
    }
    let mut failed = Vec::new();
    let mut broadcast_indices = HashMap::new();
    let mut checked_scatter_indices = std::collections::HashSet::new();
    let mut checked_tensor_scatter_indices = BTreeSet::new();
    let mut projection_views = HashMap::new();
    let mut recurrent_value_views = HashMap::new();
    let mut shared_mask_bounds = HashMap::new();
    let bounded_decode_keys =
        crate::attention::bounded_decode_keys(device_info.max_workgroup_bytes);
    let parallel_mask_bounds =
        subgroup && bounded_decode_keys > 1024 && builder.supports_x_workgroup(32)?;
    let mut conv_prefixes = HashMap::new();
    let mut topk_index_limits = HashMap::new();
    let mut permuted_gates = HashMap::new();
    for node in graph.nodes().values() {
        if let Some(pattern) = permuted_sigmoid_gate(graph, &matcher, node) {
            skipped_views.extend(pattern.4.iter().copied());
            permuted_gates.insert(node.id(), pattern);
        }
    }
    let mut routers = HashMap::new();
    if subgroup && builder.supports_x_workgroup(32)? {
        for matched in matcher
            .find_matches(&ROUTER_PROJECTION_PATTERN, closed_options())
            .map_err(|error| invalid(format!("matching router projection patterns: {error}")))?
        {
            if let Some((topk_id, router)) = router_projection(graph, &matched) {
                skipped_views.extend(router.skipped);
                routers.insert(topk_id, router);
            }
        }
    }
    let mut stream_tails = HashMap::new();
    let mut fused_writeback_gates = HashMap::new();
    if subgroup {
        for node in graph.nodes().values() {
            if let Some(tail) = super::stream_writeback::projection_tail(graph, &matcher, node)
                && builder.supports_x_workgroup(tail.threads())?
            {
                skipped_views.extend(tail.skipped.iter().copied());
                stream_tails.insert(node.id(), tail);
            }
        }
        // Fuse `StreamProjectionSlices` directly into its sole
        // `ProjectionTail` (`normalized` input) and `StreamWriteback`
        // (`gate` input) consumers when neither output is observable.
        let mut tail_by_x: HashMap<ValueId, NodeId> = HashMap::new();
        for (&tail_id, tail) in &stream_tails {
            tail_by_x.insert(tail.x, tail_id);
        }
        for node in graph.nodes().values() {
            if skipped_views.contains(&node.id())
                || !is_drift_op(node, super::stream_writeback::PROJECTION_SLICES_OP)
            {
                continue;
            }
            let ([Some(src)], [Some(norm), Some(gate)]) = (node.inputs(), node.outputs()) else {
                continue;
            };
            if graph.outputs().contains(norm) || graph.outputs().contains(gate) {
                continue;
            }
            let Some(&tail_id) = tail_by_x.get(norm) else {
                continue;
            };
            if graph.uses(*norm).len() != 1 {
                continue;
            }
            let gate_uses = graph.uses(*gate);
            let [(wb_id, 2)] = gate_uses.as_slice() else {
                continue;
            };
            let wb = graph.node(*wb_id);
            if skipped_views.contains(wb_id) || !is_drift_op(wb, super::stream_writeback::OP) {
                continue;
            }
            let Some(wb_out) = wb.outputs().first().copied().flatten() else {
                continue;
            };
            let Ok(wb_tensor) = tensor(graph, wb_out) else {
                continue;
            };
            let [1, 1, 1, _] = wb_tensor.shape() else {
                continue;
            };
            let Ok(norm_tensor) = tensor(graph, *norm) else {
                continue;
            };
            let [1, 1, 1, norm_channels] = norm_tensor.shape() else {
                continue;
            };
            let Some(divisor_bits) = node
                .attr("divisor_bits")
                .and_then(|v| v.as_int())
                .and_then(|v| u32::try_from(v).ok())
            else {
                continue;
            };
            let Some(multiplier_bits) = node
                .attr("multiplier_bits")
                .and_then(|v| v.as_int())
                .and_then(|v| u32::try_from(v).ok())
            else {
                continue;
            };
            let swish = node.attr("swish").and_then(|v| v.as_int()) == Some(1);
            if let Some(tail) = stream_tails.get_mut(&tail_id) {
                tail.x = *src;
                tail.input_epilogue = Some((divisor_bits, swish));
                fused_writeback_gates.insert(
                    *wb_id,
                    (*src, norm_channels / 4, divisor_bits, multiplier_bits),
                );
                skipped_views.insert(node.id());
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-fused-stream-slices count={}",
                fused_writeback_gates.len()
            );
        }
    }
    let mut rotary_layouts = HashMap::new();
    let allow_rms_rotary = subgroup && builder.supports_x_workgroup(32)?;
    let mut fused_rms_rotary_count = 0usize;
    for node in graph
        .nodes()
        .values()
        .filter(|node| matches!(node.op_type.as_str(), "Concat" | "Add"))
    {
        if let Some(layout) =
            super::rotary_layout::recognize(graph, node, &matcher, allow_rms_rotary)
        {
            if layout.rms.is_some() {
                fused_rms_rotary_count += 1;
            }
            skipped_views.extend(layout.removed.iter().copied());
            rotary_layouts.insert(node.id(), layout);
        }
    }
    if graph_timer().is_some() {
        eprintln!(
            "drift-rotary-layouts total={} fused_rms={}",
            rotary_layouts.len(),
            fused_rms_rotary_count
        );
    }
    let fused_visibility_bound = parallel_mask_bounds && builder.supports_x_workgroup(128)?;
    let mut gated_norms = HashMap::new();
    if subgroup && builder.supports_x_workgroup(32)? {
        for node in graph.nodes().values() {
            if let Some(mut fusion) = match_gated_rms(graph, &matcher, node) {
                if skipped_views.contains(&node.id()) || skipped_views.contains(&fusion.norm) {
                    continue;
                }
                if let Some(&(source, _, _, [groups, channels, width], _)) =
                    permuted_gates.get(&node.id())
                {
                    let Some(heads) = groups.checked_mul(channels) else {
                        continue;
                    };
                    if tensor(graph, fusion.input)?.shape() != [1, 1, heads, width] {
                        continue;
                    }
                    permuted_gates.remove(&node.id());
                    fusion.gate = source;
                    fusion.permuted = Some([groups, channels, width]);
                    // If `source` comes from a private channel Slice (with optional
                    // private Reshape) of a flat `[1, 1, full]` tensor (e.g. GDN
                    // `Z = ssm_in[8192..12288]`), read it directly at a float4 offset.
                    if let Some((to_skip, parent, offset_slices)) = unwrap_private_channel_slice(
                        graph,
                        source,
                        (heads as usize) * (width as usize),
                        &skipped_views,
                    ) {
                        skipped_views.extend(to_skip);
                        fusion.gate = parent;
                        fusion.gate_slice_offset = offset_slices;
                    }
                } else if skipped_views.contains(&fusion.sigmoid) {
                    continue;
                }
                skipped_views.extend([fusion.norm, fusion.sigmoid]);
                gated_norms.insert(node.id(), fusion);
            }
        }
        if graph_timer().is_some() {
            eprintln!("drift-gated-rms count={}", gated_norms.len());
        }
    }
    let mut packed_swiglu_pairs = HashMap::new();
    let mut q8_gated_projs = HashMap::new();
    let mut q8_split_gates = HashMap::new();
    let mut q8_kv_pairs = HashMap::new();
    let mut q8_qkv_gates: HashMap<NodeId, (Q8SplitGate, Q8KvPair, NodeId)> = HashMap::new();
    let mut q8_swiglu_routers: HashMap<NodeId, (PackedSwiGluPair, [ProjectionPort; 2])> =
        HashMap::new();
    let mut fused_grouped_shared_downs: HashMap<NodeId, (Q8ScalarGate, usize)> = HashMap::new();
    let mut fused_router_grouped: HashMap<NodeId, RouterProjection> = HashMap::new();
    let mut wb_combined_block: HashMap<NodeId, ValueId> = HashMap::new();
    let mut rotary_rms_pairs: HashMap<
        NodeId,
        (
            super::rotary_layout::RotaryLayout,
            super::rotary_layout::RotaryLayout,
        ),
    > = HashMap::new();
    let mut q8_half_pairs: HashMap<NodeId, Q8HalfPair> = HashMap::new();
    let mut q8_input_gated_projs: HashMap<NodeId, Q8VectorInputGate> = HashMap::new();
    struct FusedConvLa {
        conv_id: NodeId,
        conv_x: ValueId,
        conv_w: ValueId,
        conv_past: ValueId,
        conv_present: ValueId,
        channels: i32,
        q_eps_bits: u32,
        k_eps_bits: u32,
        value_view: Option<([i32; 3], bool)>,
    }
    let mut fused_la_gated_rms: HashMap<NodeId, GatedRms> = HashMap::new();
    let mut fused_conv_la: HashMap<NodeId, FusedConvLa> = HashMap::new();
    if subgroup && builder.supports_x_workgroup(32)? {
        for node in graph.nodes().values() {
            if skipped_views.contains(&node.id()) || gated_norms.contains_key(&node.id()) {
                continue;
            }
            if let Some(pair) = match_packed_swiglu_pair(graph, &matcher, node, &skipped_views) {
                skipped_views.extend([pair.gate_proj, pair.up_proj, pair.swish]);
                packed_swiglu_pairs.insert(node.id(), pair);
            }
        }
        for node in graph.nodes().values() {
            if skipped_views.contains(&node.id())
                || gated_norms.contains_key(&node.id())
                || packed_swiglu_pairs.contains_key(&node.id())
            {
                continue;
            }
            if let Some(gated) = match_q8_scalar_gate(graph, &matcher, node, &skipped_views) {
                skipped_views.insert(gated.proj);
                q8_gated_projs.insert(node.id(), gated);
            }
        }
        // Match QSA Q+gate: single-row Q8_0 PackedMatMul -> Reshape([..., G, 2*W])
        // -> Slice(0..W) & Slice(W..2*W) [+ optional Reshape + optional Sigmoid].
        for node in graph.nodes().values() {
            if skipped_views.contains(&node.id()) {
                continue;
            }
            if let Some(sg) = match_q8_split_gate(graph, node, &skipped_views) {
                skipped_views.extend(sg.skipped.iter().copied());
                q8_split_gates.insert(node.id(), sg);
            }
        }
        // Match QSA K + V: two single-row Q8_0 PackedMatMul nodes sharing one
        // activation with identical [n, k] (n <= 1024, n % 4 == 0).
        let mut by_act_nk: HashMap<(ValueId, usize, usize), Vec<NodeId>> = HashMap::new();
        for &nid in &order {
            if skipped_views.contains(&nid) || q8_split_gates.contains_key(&nid) {
                continue;
            }
            let node = graph.node(nid);
            if node.domain() != nxrt_ir::RUNTIME_DOMAIN
                || node.op_type != nxrt_ir::packed_matmul::OP
                || node.version != Some(1)
            {
                continue;
            }
            let Ok(meta) = nxrt_ir::dequantize_packed::Metadata::from_node(node) else {
                continue;
            };
            let &[n, k] = meta.shape() else { continue };
            if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
                || meta.dtype() != DataType::Float32
                || n == 0
                || n > 1024
                || !n.is_multiple_of(4)
                || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
            {
                continue;
            }
            let ([Some(x), Some(w)], [Some(_)]) = (node.inputs(), node.outputs()) else {
                continue;
            };
            if graph.value(*w).dtype() != DataType::Uint8 {
                continue;
            }
            let Ok(in_shape) = logical_shape(graph, *x) else {
                continue;
            };
            let Some((&depth, prefix)) = in_shape.split_last() else {
                continue;
            };
            if depth != k || nxrt_ir::checked_numel(prefix) != Some(1) {
                continue;
            }
            by_act_nk.entry((*x, n, k)).or_default().push(nid);
        }
        for ((act, _, _), ids) in by_act_nk {
            if let [first, second] = ids.as_slice() {
                let n1 = graph.node(*first);
                let n2 = graph.node(*second);
                let w1 = n1.inputs()[1].unwrap();
                let w2 = n2.inputs()[1].unwrap();
                let o1 = n1.outputs()[0].unwrap();
                let o2 = n2.outputs()[0].unwrap();
                skipped_views.insert(*second);
                q8_kv_pairs.insert(
                    *first,
                    Q8KvPair {
                        activation: act,
                        proj_a: *first,
                        proj_b: *second,
                        weights_a: w1,
                        weights_b: w2,
                        out_a: o1,
                        out_b: o2,
                    },
                );
            }
        }
        for &nid in &order {
            let proj = graph.node(nid);
            if q8_split_gates.contains_key(&nid) || q8_kv_pairs.contains_key(&nid) {
                continue;
            }
            if let Some(ig) = match_q8_vector_input_gate(graph, proj, &skipped_views) {
                if ig.skipped.iter().any(|s| {
                    packed_swiglu_pairs.contains_key(s)
                        || gated_norms.contains_key(s)
                        || q8_gated_projs.contains_key(s)
                }) {
                    continue;
                }
                skipped_views.extend(ig.skipped.iter().copied());
                q8_input_gated_projs.insert(nid, ig);
            }
        }
        // Match GDN `in_proj_qkvz` (Q8_0, N >= 2048) + `in_proj_ba` (BF16/F16, N <= 512)
        // sharing the exact same single-row activation into one 2-output shader.
        let order_pos: HashMap<NodeId, usize> = order
            .iter()
            .enumerate()
            .map(|(idx, &nid)| (nid, idx))
            .collect();
        let mut q8_by_act: HashMap<(ValueId, usize), Vec<NodeId>> = HashMap::new();
        let mut half_by_act: HashMap<(ValueId, usize), Vec<NodeId>> = HashMap::new();
        for &nid in &order {
            if skipped_views.contains(&nid)
                || q8_split_gates.contains_key(&nid)
                || q8_kv_pairs.contains_key(&nid)
                || q8_input_gated_projs.contains_key(&nid)
                || stream_tails.contains_key(&nid)
            {
                continue;
            }
            let node = graph.node(nid);
            if node.domain() != nxrt_ir::RUNTIME_DOMAIN || node.version != Some(1) {
                continue;
            }
            let ([Some(x), Some(w)], [Some(out)]) = (node.inputs(), node.outputs()) else {
                continue;
            };
            if graph.value(*x).dtype() != DataType::Float32
                || graph.value(*out).dtype() != DataType::Float32
                || graph.value(*w).producer().is_some()
            {
                continue;
            }
            let Ok(in_shape) = logical_shape(graph, *x) else {
                continue;
            };
            let Some((&depth, prefix)) = in_shape.split_last() else {
                continue;
            };
            if nxrt_ir::checked_numel(prefix) != Some(1)
                || !depth.is_multiple_of(32)
                || depth / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
            {
                continue;
            }
            if node.op_type == nxrt_ir::packed_matmul::OP
                && graph.value(*w).dtype() == DataType::Uint8
                && let Ok(meta) = nxrt_ir::dequantize_packed::Metadata::from_node(node)
                && meta.format() == nxrt_ir::dequantize_packed::Format::Q8_0
                && meta.dtype() == DataType::Float32
                && let &[n, k] = meta.shape()
                && k == depth
                && n >= 2048
                && n.is_multiple_of(4)
            {
                q8_by_act.entry((*x, depth)).or_default().push(nid);
            } else if node.op_type == nxrt_ir::packed_matmul::HALF_OP
                && matches!(
                    graph.value(*w).dtype(),
                    DataType::BFloat16 | DataType::Float16
                )
                && let Ok(([n, k], _)) = nxrt_ir::packed_matmul::half_metadata(node)
                && k == depth
                && n > 0
                && n <= 512
                && n.is_multiple_of(4)
            {
                half_by_act.entry((*x, depth)).or_default().push(nid);
            }
        }
        for ((act, _depth), q8_ids) in q8_by_act {
            if let ([q8_id], Some(half_ids)) = (q8_ids.as_slice(), half_by_act.get(&(act, _depth)))
                && let [half_id] = half_ids.as_slice()
            {
                let (anchor, other) = if order_pos[q8_id] < order_pos[half_id] {
                    (*q8_id, *half_id)
                } else {
                    (*half_id, *q8_id)
                };
                let nq = graph.node(*q8_id);
                let nh = graph.node(*half_id);
                skipped_views.insert(other);
                q8_half_pairs.insert(
                    anchor,
                    Q8HalfPair {
                        activation: act,
                        q8_proj: *q8_id,
                        half_proj: *half_id,
                        q8_weights: nq.inputs()[1].unwrap(),
                        half_weights: nh.inputs()[1].unwrap(),
                        out_q8: nq.outputs()[0].unwrap(),
                        out_half: nh.outputs()[0].unwrap(),
                    },
                );
            }
        }
        // Fuse GDN `LinearAttention` single-step tiled readout with its immediately
        // following `GatedRms` (`RMSNorm(out) * sigmoid(Z)`) into one 512-thread WG
        // (keeping TILED_KEY_PARTS=16, key_tiles=8 = 32 float regs/thread).
        if builder.supports_x_workgroup(512)? {
            let mut matched_gn = Vec::new();
            for (&gn_id, fusion) in &gated_norms {
                // Unwrap optional private Reshape between LinearAttention output and RMSNorm input.
                let (la_out, private_reshape) = if let Some(pid) =
                    graph.value(fusion.input).producer()
                    && !skipped_views.contains(&pid)
                    && !graph.outputs().contains(&fusion.input)
                    && graph.uses(fusion.input).as_slice() == [(fusion.norm, 0)]
                    && graph.node(pid).is_default_domain()
                    && graph.node(pid).op_type == "Reshape"
                    && graph.node(pid).overload.is_empty()
                    && !graph.node(pid).has_runtime_artifact()
                    && let [Some(src), Some(sh)] = graph.node(pid).inputs()
                    && graph.is_constant_initializer(*sh)
                {
                    (*src, Some(pid))
                } else {
                    (fusion.input, None)
                };
                let expected_use = match private_reshape {
                    Some(rid) => (rid, 0u32),
                    None => (fusion.norm, 0u32),
                };
                if graph.outputs().contains(&la_out)
                    || graph.uses(la_out).as_slice() != [expected_use]
                {
                    continue;
                }
                let Some(la_id) = graph.value(la_out).producer() else {
                    continue;
                };
                let Some(&la_pos) = order_pos.get(&la_id) else {
                    continue;
                };
                if skipped_views.contains(&la_id) || fused_la_gated_rms.contains_key(&la_id) {
                    continue;
                }
                let la = graph.node(la_id);
                let la_opset = graph.effective_opset(la).unwrap_or(0);
                if !crate::linear_attention::matches(la, la_opset) {
                    continue;
                }
                if la.outputs().first().copied().flatten() != Some(la_out) {
                    continue;
                }
                let ready = |vid: ValueId| match graph.value(vid).producer() {
                    None => true,
                    Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < la_pos),
                };
                if !ready(fusion.scale) || !ready(fusion.gate) {
                    continue;
                }
                // Check single-step decode geometry compatible with 256-thread tiled shader.
                let Ok(gn_shape) = logical_shape(graph, fusion.input) else {
                    continue;
                };
                let Some(&value_width) = gn_shape.last() else {
                    continue;
                };
                let Ok(v_shape) = logical_shape(graph, la.inputs()[2].unwrap()) else {
                    continue;
                };
                let Ok(k_shape) = logical_shape(graph, la.inputs()[1].unwrap()) else {
                    continue;
                };
                let Ok(q_shape) = logical_shape(graph, la.inputs()[0].unwrap()) else {
                    continue;
                };
                let ([1, 1, _], [1, 1, _], [1, 1, _]) =
                    (q_shape.as_slice(), k_shape.as_slice(), v_shape.as_slice())
                else {
                    continue;
                };
                let Ok(la_spec) = crate::linear_attention::Spec::parse(la, la_opset) else {
                    continue;
                };
                let _ = la_spec;
                let Ok(in_t) = tensor(graph, fusion.input) else {
                    continue;
                };
                let [1, 1, heads, width] = in_t.shape() else {
                    continue;
                };
                if width as usize != value_width
                    || value_width == 0
                    || !value_width.is_multiple_of(4)
                    || value_width > 128
                    || heads <= 0
                    || la.inputs().get(3).and_then(|s| *s).is_none()
                    || la.outputs().get(1).and_then(|s| *s).is_none()
                    || la.outputs().len() > 2
                {
                    continue;
                }
                let Ok(past_shape) = logical_shape(graph, la.inputs()[3].unwrap()) else {
                    continue;
                };
                let [1, sh, dk, dv] = *past_shape.as_slice() else {
                    continue;
                };
                let q_heads = if dk > 0 && q_shape[2].is_multiple_of(dk) {
                    q_shape[2] / dk
                } else {
                    0
                };
                if sh != heads as usize
                    || dv != value_width
                    || dv < 32
                    || dk < 64
                    || !dk.is_multiple_of(8)
                    || dk / 8 > 16
                    || q_heads == 0
                    || !sh.is_multiple_of(q_heads)
                {
                    continue;
                }
                matched_gn.push((gn_id, la_id, private_reshape));
            }
            for (gn_id, la_id, private_reshape) in matched_gn {
                if let Some(fusion) = gated_norms.remove(&gn_id) {
                    skipped_views.insert(gn_id);
                    if let Some(rid) = private_reshape {
                        skipped_views.insert(rid);
                    }
                    fused_la_gated_rms.insert(la_id, fusion);
                }
            }
        }
        // Fuse single-step CausalConvWithState + SiLU + Q/K L2 norm directly into
        // single-step tiled LinearAttention + GatedRms (-30 dispatches on Qwen4).
        if device_info.max_buffer_arguments >= 13 {
            let mut matched_conv_la = Vec::new();
            for &la_id in fused_la_gated_rms.keys() {
                let Some(&la_pos) = order_pos.get(&la_id) else {
                    continue;
                };
                let la = graph.node(la_id);
                let Some(&[(q_in, q_eps, q_out), (k_in, k_eps, k_out)]) =
                    paired_recurrent_l2.get(&la_id)
                else {
                    continue;
                };
                if !conv_norm_pairs.contains_key(&[q_in, k_in]) {
                    continue;
                }
                if la.inputs().first().copied().flatten() != Some(q_out)
                    || la.inputs().get(1).copied().flatten() != Some(k_out)
                {
                    continue;
                }
                let Some(la_v_in) = la.inputs().get(2).copied().flatten() else {
                    continue;
                };
                // Trace q_in back: q_reshape <- slice0 <- transpose <- conv_out <- conv_id
                let Some(q_reshape_id) = graph.value(q_in).producer() else {
                    continue;
                };
                let q_reshape = graph.node(q_reshape_id);
                let Some(q_slice_out) = q_reshape.inputs().first().copied().flatten() else {
                    continue;
                };
                let Some(q_slice_id) = graph.value(q_slice_out).producer() else {
                    continue;
                };
                let Some(tp_out) = graph.node(q_slice_id).inputs().first().copied().flatten()
                else {
                    continue;
                };
                let Some(tp_id) = graph.value(tp_out).producer() else {
                    continue;
                };
                let Some(conv_out) = graph.node(tp_id).inputs().first().copied().flatten() else {
                    continue;
                };
                let Some(conv_id) = graph.value(conv_out).producer() else {
                    continue;
                };
                if skipped_views.contains(&conv_id) {
                    continue;
                }
                let conv_node = graph.node(conv_id);
                let conv_opset = graph.effective_opset(conv_node).unwrap_or(0);
                if !crate::causal_conv::matches(conv_node, conv_opset)
                    || !conv_node.overload.is_empty()
                    || conv_node.has_runtime_artifact()
                    || conv_node
                        .input_values()
                        .chain(conv_node.output_values())
                        .any(|vid| graph.value(vid).dtype() != DataType::Float32)
                {
                    continue;
                }
                let Ok(conv_spec) = crate::causal_conv::Spec::parse(conv_node, conv_opset) else {
                    continue;
                };
                if !conv_spec.silu || !conv_spec.present {
                    continue;
                }
                let [Some(conv_x), Some(conv_w), None, Some(conv_past)] = conv_node.inputs() else {
                    continue;
                };
                let [Some(conv_y), Some(conv_present)] = conv_node.outputs() else {
                    continue;
                };
                if *conv_y != conv_out {
                    continue;
                }
                let (Ok(sx), Ok(sw), Ok(sp)) = (
                    logical_shape(graph, *conv_x),
                    logical_shape(graph, *conv_w),
                    logical_shape(graph, *conv_past),
                ) else {
                    continue;
                };
                let Ok([batch, channels, length, taps, history, dilation]) =
                    conv_spec.geometry(&sx, &sw, None, Some(&sp))
                else {
                    continue;
                };
                if batch != 1 || length != 1 || taps != 4 || history != 3 || dilation != 1 {
                    continue;
                }
                let Some((tp_check, [(s0, v0, w0), (s1, v1, w1), (s2, v2, w2)])) =
                    conv_channel_parts(graph, conv_out)
                else {
                    continue;
                };
                if tp_check != tp_id || s0 != q_slice_id || v0 != q_slice_out {
                    continue;
                }
                let Some((qr_id, qr_out, [qh, qw])) = conv_part_reshape(graph, v0, w0) else {
                    continue;
                };
                let Some((kr_id, kr_out, [kh, kw])) = conv_part_reshape(graph, v1, w1) else {
                    continue;
                };
                let head_dim = crate::causal_conv::NORMALIZATION_HEAD_WIDTH;
                if qr_id != q_reshape_id
                    || qr_out != q_in
                    || kr_out != k_in
                    || qw != head_dim
                    || kw != head_dim
                {
                    continue;
                }
                // Verify LA geometry matches head_dim=128 and total channels.
                let Ok(la_past_shape) = logical_shape(graph, la.inputs()[3].unwrap()) else {
                    continue;
                };
                let [1, sh, dk, dv] = *la_past_shape.as_slice() else {
                    continue;
                };
                if dk != head_dim as usize
                    || dv != head_dim as usize
                    || qh * head_dim != w0
                    || kh * head_dim != w1
                    || (sh as i32) * head_dim != w2
                    || (w0 + w1 + w2) as usize != channels
                {
                    continue;
                }
                // Match V path: either direct `la_v_in == v2` or `packed_head_view`
                // (`v2 -> [optional Reshape] -> Transpose([0,1,3,2,4]) -> Reshape -> la_v_in`).
                let mut extra_skip = vec![conv_id, tp_id, s0, s1, s2, qr_id, kr_id];
                let value_view = if la_v_in == v2 {
                    if graph.outputs().contains(&v2) || graph.uses(v2).as_slice() != [(la_id, 2)] {
                        continue;
                    }
                    None
                } else if let Some((v_src, [vg, vc, vw])) = packed_head_view(graph, la_v_in)
                    && vw == head_dim
                    && vg * vc == sh as i32
                    && !graph.outputs().contains(&la_v_in)
                    && graph.uses(la_v_in).as_slice() == [(la_id, 2)]
                {
                    let la_opset = graph.effective_opset(la).unwrap_or(0);
                    if !crate::linear_attention::Spec::parse(la, la_opset)
                        .is_ok_and(|spec| spec.admits_value_head_view(vg, vc))
                    {
                        continue;
                    }
                    let v_out_reshape = graph.value(la_v_in).producer().unwrap();
                    let v_perm_val = graph.node(v_out_reshape).inputs()[0].unwrap();
                    let v_perm_node = graph.value(v_perm_val).producer().unwrap();
                    if graph.outputs().contains(&v_perm_val)
                        || graph.uses(v_perm_val).as_slice() != [(v_out_reshape, 0)]
                    {
                        continue;
                    }
                    extra_skip.push(v_out_reshape);
                    extra_skip.push(v_perm_node);
                    if v_src == v2 {
                        if graph.outputs().contains(&v2)
                            || graph.uses(v2).as_slice() != [(v_perm_node, 0)]
                        {
                            continue;
                        }
                    } else if let Some(v_in_reshape) = graph.value(v_src).producer()
                        && graph.node(v_in_reshape).is_default_domain()
                        && graph.node(v_in_reshape).op_type == "Reshape"
                        && graph.node(v_in_reshape).inputs().first().copied().flatten() == Some(v2)
                        && !graph.outputs().contains(&v_src)
                        && graph.uses(v_src).as_slice() == [(v_perm_node, 0)]
                        && !graph.outputs().contains(&v2)
                        && graph.uses(v2).as_slice() == [(v_in_reshape, 0)]
                    {
                        extra_skip.push(v_in_reshape);
                    } else {
                        continue;
                    }
                    Some(([vg, vc, vw], true))
                } else {
                    continue;
                };
                // Ensure conv_present is not consumed before la_pos and all conv inputs are ready before la_pos.
                let ready = |vid: ValueId| match graph.value(vid).producer() {
                    None => true,
                    Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < la_pos),
                };
                if !ready(*conv_x) || !ready(*conv_w) || !ready(*conv_past) {
                    continue;
                }
                if graph
                    .uses(*conv_present)
                    .iter()
                    .any(|&(consumer, _)| order_pos.get(&consumer).is_some_and(|&p| p <= la_pos))
                {
                    continue;
                }
                matched_conv_la.push((
                    la_id,
                    FusedConvLa {
                        conv_id,
                        conv_x: *conv_x,
                        conv_w: *conv_w,
                        conv_past: *conv_past,
                        conv_present: *conv_present,
                        channels: channels as i32,
                        q_eps_bits: q_eps,
                        k_eps_bits: k_eps,
                        value_view,
                    },
                    extra_skip,
                ));
            }
            for (la_id, fusion, skips) in matched_conv_la {
                skipped_views.extend(skips);
                fused_conv_la.insert(la_id, fusion);
            }
        }
        // Merge Q8SplitGate + Q8KvPair sharing the same activation into one 4-output shader.
        {
            let mut kv_by_act: HashMap<ValueId, NodeId> = HashMap::new();
            for (&kv_id, kv) in &q8_kv_pairs {
                kv_by_act.insert(kv.activation, kv_id);
            }
            let mut matched = Vec::new();
            for (&sg_id, sg) in &q8_split_gates {
                if let Some(&kv_id) = kv_by_act.get(&sg.activation) {
                    let kv = &q8_kv_pairs[&kv_id];
                    if graph.value(sg.weights).producer().is_none()
                        && graph.value(kv.weights_a).producer().is_none()
                        && graph.value(kv.weights_b).producer().is_none()
                    {
                        matched.push((sg_id, kv_id));
                    }
                }
            }
            for (sg_id, kv_id) in matched {
                if let (Some(sg), Some(kv)) =
                    (q8_split_gates.remove(&sg_id), q8_kv_pairs.remove(&kv_id))
                {
                    let (anchor, other) = if order_pos[&sg_id] < order_pos[&kv_id] {
                        (sg_id, kv_id)
                    } else {
                        (kv_id, sg_id)
                    };
                    skipped_views.insert(other);
                    q8_qkv_gates.insert(anchor, (sg, kv, sg_id));
                }
            }
        }
        // Merge PackedSwiGluPair (`shared_expert`) + single-row paired FP32 MatMul
        // (`MoE router [256, 2048]` + `shared_expert_gate [1, 2048]`) sharing the
        // exact same activation into one 3-output shader (`-40` dispatches).
        if builder.supports_x_workgroup(64)? {
            let mut sw_by_act: HashMap<ValueId, NodeId> = HashMap::new();
            for (&sw_id, sw) in &packed_swiglu_pairs {
                if sw.format == nxrt_ir::dequantize_packed::Format::Q8_0
                    && let Ok(in_s) = logical_shape(graph, sw.activation)
                    && let Ok(out_s) = logical_shape(graph, sw.output)
                    && let Some((&depth, in_p)) = in_s.split_last()
                    && let Some((&cols, out_p)) = out_s.split_last()
                    && nxrt_ir::checked_numel(in_p) == Some(1)
                    && in_p == out_p
                    && depth.is_multiple_of(32)
                    && depth / 32 >= 32
                    && cols.is_multiple_of(4)
                    && graph.value(sw.gate_weights).producer().is_none()
                    && graph.value(sw.up_weights).producer().is_none()
                {
                    sw_by_act.insert(sw.activation, sw_id);
                }
            }
            let mut matched = Vec::new();
            for (&pm_id, &[wide, gate]) in &paired_matmuls {
                if skipped_views.contains(&pm_id)
                    || graph.value(wide.weights).producer().is_some()
                    || graph.value(gate.weights).producer().is_some()
                {
                    continue;
                }
                let pm = graph.node(pm_id);
                let Some(left) = pm.inputs().first().copied().flatten() else {
                    continue;
                };
                let Ok(wide_out_t) = tensor(graph, wide.output) else {
                    continue;
                };
                let Ok(gate_out_t) = tensor(graph, gate.output) else {
                    continue;
                };
                if wide_out_t.shape()[0] != 1
                    || wide_out_t.shape()[1] != 1
                    || wide_out_t.shape()[2] != 1
                    || wide_out_t.shape()[3] % 4 != 0
                    || gate_out_t.shape() != [1, 1, 1, 1]
                {
                    continue;
                }
                let Some(&sw_id) = sw_by_act.get(&left) else {
                    continue;
                };
                matched.push((pm_id, sw_id));
            }
            for (pm_id, sw_id) in matched {
                if let (Some(pair_ports), Some(sw)) = (
                    paired_matmuls.remove(&pm_id),
                    packed_swiglu_pairs.remove(&sw_id),
                ) {
                    let (anchor, other) = if order_pos[&pm_id] < order_pos[&sw_id] {
                        (pm_id, sw_id)
                    } else {
                        (sw_id, pm_id)
                    };
                    skipped_views.insert(other);
                    q8_swiglu_routers.insert(anchor, (sw, pair_ports));
                }
            }
        }
        // Merge paired single-row QSA `RMSNorm+RoPE` layouts sharing (cos, sin, width, rotary).
        {
            let mut by_key: HashMap<(ValueId, ValueId, i32, usize), Vec<NodeId>> = HashMap::new();
            for &nid in &order {
                if let Some(layout) = rotary_layouts.get(&nid)
                    && layout.rms.is_some()
                    && let Ok(out_t) = tensor(graph, layout.output)
                    && let [1, 1, _, width] = out_t.shape()
                {
                    by_key
                        .entry((layout.cos, layout.sin, width, layout.rotary))
                        .or_default()
                        .push(nid);
                }
            }
            for (_, ids) in by_key {
                for chunk in ids.chunks_exact(2) {
                    let (a_id, b_id) = (chunk[0], chunk[1]);
                    let out_a = rotary_layouts[&a_id].output;
                    let a_used_before_b = graph
                        .consumers(out_a)
                        .into_iter()
                        .any(|cid| order_pos.get(&cid).is_some_and(|&p| p < order_pos[&b_id]));
                    if a_used_before_b {
                        continue;
                    }
                    if let (Some(la), Some(lb)) =
                        (rotary_layouts.remove(&a_id), rotary_layouts.remove(&b_id))
                    {
                        skipped_views.insert(a_id);
                        rotary_rms_pairs.insert(b_id, (la, lb));
                    }
                }
            }
        }
        // Fuse FFN `shared_expert down + scalar gate` (`q8_gated_projs`) directly
        // into `expert_weighted_down` (`PackedGroupedMatMul` Q4_K down mixture) when
        // both feed the same 4-input `DriftStreamWriteback` (`-40` dispatches,
        // overlapping 44 MB shared_down with MoE down and dropping `second_block`).
        if builder.supports_x_workgroup(96)? {
            // Map each output produced by `q8_swiglu_routers` to its anchor position.
            let mut anchor_pos_by_val: HashMap<ValueId, usize> = HashMap::new();
            for (&anchor_id, (sw, [wide, gate])) in &q8_swiglu_routers {
                if let Some(&pos) = order_pos.get(&anchor_id) {
                    anchor_pos_by_val.insert(sw.output, pos);
                    anchor_pos_by_val.insert(wide.output, pos);
                    anchor_pos_by_val.insert(gate.output, pos);
                }
            }
            let ready_before = |vid: ValueId, position: usize| {
                if let Some(&anchor) = anchor_pos_by_val.get(&vid) {
                    return anchor < position;
                }
                // Inputs and initializers are available even to the first node.
                graph.value(vid).producer().is_none_or(|pid| {
                    order_pos
                        .get(&pid)
                        .is_some_and(|&producer| producer < position)
                })
            };
            let mut matched_sd = Vec::new();
            for &wb_id in &order {
                let wb = graph.node(wb_id);
                if !is_drift_op(wb, super::stream_writeback::OP) {
                    continue;
                }
                let [Some(_orig), Some(b0), Some(_gates), Some(b1)] = wb.inputs() else {
                    continue;
                };
                for &(moe_val, sh_val) in &[(*b0, *b1), (*b1, *b0)] {
                    let Some(sh_id) = graph.value(sh_val).producer() else {
                        continue;
                    };
                    let Some(sh_gated) = q8_gated_projs.get(&sh_id) else {
                        continue;
                    };
                    if graph.outputs().contains(&sh_val) || graph.uses(sh_val).len() != 1 {
                        continue;
                    }
                    // Unwrap optional private Reshape on MoE down mixture output.
                    let pg_out = if let Some(pid) = graph.value(moe_val).producer()
                        && !graph.outputs().contains(&moe_val)
                        && graph.uses(moe_val).len() == 1
                        && graph.node(pid).is_default_domain()
                        && graph.node(pid).op_type == "Reshape"
                        && graph.node(pid).overload.is_empty()
                        && !graph.node(pid).has_runtime_artifact()
                        && let [Some(src), Some(sh)] = graph.node(pid).inputs()
                        && graph.is_constant_initializer(*sh)
                    {
                        *src
                    } else {
                        moe_val
                    };
                    if graph.outputs().contains(&pg_out) || graph.uses(pg_out).len() != 1 {
                        continue;
                    }
                    let Some(pg_id) = graph.value(pg_out).producer() else {
                        continue;
                    };
                    let Some(&pg_pos) = order_pos.get(&pg_id) else {
                        continue;
                    };
                    if skipped_views.contains(&pg_id)
                        || fused_grouped_shared_downs.contains_key(&pg_id)
                    {
                        continue;
                    }
                    let pg = graph.node(pg_id);
                    if !crate::packed_grouped::accepts_graph(pg) || pg.inputs().len() != 6 {
                        continue;
                    }
                    let Ok(act_shape) = logical_shape(graph, pg.inputs()[0].unwrap()) else {
                        continue;
                    };
                    let Ok(out_shape) = logical_shape(graph, pg_out) else {
                        continue;
                    };
                    if act_shape.first().copied() != Some(1) {
                        continue;
                    }
                    let Some(&width) = out_shape.last() else {
                        continue;
                    };
                    let Ok(sh_in_shape) = logical_shape(graph, sh_gated.activation) else {
                        continue;
                    };
                    let Ok(sh_out_shape) = logical_shape(graph, sh_gated.output) else {
                        continue;
                    };
                    let Some((&sh_k, sh_in_p)) = sh_in_shape.split_last() else {
                        continue;
                    };
                    if sh_out_shape.last().copied() != Some(width)
                        || nxrt_ir::checked_numel(sh_in_p) != Some(1)
                        || sh_k == 0
                        || !sh_k.is_multiple_of(32)
                    {
                        continue;
                    }
                    // Verify down bank is Q4_K and selections <= 8 and all shared inputs are ready before pg_id.
                    let Ok(down_meta) = nxrt_ir::dequantize_packed::Metadata::from_node(pg) else {
                        continue;
                    };
                    if down_meta.format() != nxrt_ir::dequantize_packed::Format::Q4K {
                        continue;
                    }
                    if pg.attr("down_format").and_then(|v| v.as_str())
                        != Some(nxrt_ir::dequantize_packed::Format::Q4K.name())
                    {
                        continue;
                    }
                    let Some(sel) = pg.attr("mixture_selections").and_then(|v| v.as_int()) else {
                        continue;
                    };
                    if !(1..=8).contains(&sel) {
                        continue;
                    }
                    if ![sh_gated.activation, sh_gated.weights, sh_gated.gate_scalar]
                        .into_iter()
                        .all(|value| ready_before(value, pg_pos))
                    {
                        continue;
                    }
                    matched_sd.push((wb_id, pg_id, sh_id, moe_val, sh_k));
                    break;
                }
            }
            for (wb_id, pg_id, sh_id, moe_val, sh_k) in matched_sd {
                if let Some(sh_gated) = q8_gated_projs.remove(&sh_id) {
                    skipped_views.insert(sh_id);
                    fused_grouped_shared_downs.insert(pg_id, (sh_gated, sh_k));
                    wb_combined_block.insert(wb_id, moe_val);
                }
            }
        }
        // Fuse single-token `TopK` router (`Softmax + TopK + normalize`) directly
        // into `fast_q4k_swiglu` when its weights and indices feed only one
        // `PackedGrouped` Q4_K SwiGLU + down mixture node.
        {
            let mut matched_rg = Vec::new();
            for (&topk_id, router) in &routers {
                if graph.outputs().contains(&router.weights)
                    || graph.outputs().contains(&router.indices)
                {
                    continue;
                }
                let Ok(score_shape) = logical_shape(graph, router.scores) else {
                    continue;
                };
                if score_shape != [1, router.channels] {
                    continue;
                }
                let [(pg_id, 2)] = *graph.uses(router.indices).as_slice() else {
                    continue;
                };
                let [(pg_id_w, 5)] = *graph.uses(router.weights).as_slice() else {
                    continue;
                };
                if pg_id != pg_id_w
                    || skipped_views.contains(&pg_id)
                    || fused_router_grouped.contains_key(&pg_id)
                {
                    continue;
                }
                let pg_node = graph.node(pg_id);
                if !crate::packed_grouped::accepts_graph(pg_node)
                    || pg_node.inputs().len() != 6
                    || pg_node.outputs().len() != 1
                {
                    continue;
                }
                let Some(pg_out) = pg_node.outputs()[0] else {
                    continue;
                };
                if graph.value(pg_out).dtype() != DataType::Float32 {
                    continue;
                }
                let Some(act_id) = pg_node.inputs()[0] else {
                    continue;
                };
                let Ok(act_shape) = logical_shape(graph, act_id) else {
                    continue;
                };
                if act_shape.first().copied() != Some(1) {
                    continue;
                }
                if !crate::packed_grouped::can_fuse_router(
                    pg_node,
                    1,
                    router.channels,
                    router.k,
                    subgroup,
                ) {
                    continue;
                }
                matched_rg.push((topk_id, pg_id));
            }
            for (topk_id, pg_id) in matched_rg {
                if let Some(router) = routers.remove(&topk_id) {
                    skipped_views.insert(topk_id);
                    fused_router_grouped.insert(pg_id, router);
                }
            }
        }
        if graph_timer().is_some() {
            let q4_pairs = packed_swiglu_pairs
                .values()
                .filter(|pair| pair.format == nxrt_ir::dequantize_packed::Format::Q4_0)
                .count();
            eprintln!("drift-q4_0-fusions swiglu={q4_pairs}");
            eprintln!(
                "drift-q8-fusions swiglu={} scalar_gated={} split_gate={} kv_pair={} qkv_gate={} swiglu_router={} rotary_pair={} input_gated={} q8_half_pair={} la_gated_rms={} conv_la={} grouped_shared_down={} router_grouped={}",
                packed_swiglu_pairs.len() - q4_pairs,
                q8_gated_projs.len(),
                q8_split_gates.len(),
                q8_kv_pairs.len(),
                q8_qkv_gates.len(),
                q8_swiglu_routers.len(),
                rotary_rms_pairs.len(),
                q8_input_gated_projs.len(),
                q8_half_pairs.len(),
                fused_la_gated_rms.len(),
                fused_conv_la.len(),
                fused_grouped_shared_downs.len(),
                fused_router_grouped.len(),
            );
        }
    }
    let mut la_valid_tokens: HashMap<NodeId, (ValueId, ValueId, ValueId)> = HashMap::new();
    let mut la_valid_where_consumers: HashMap<NodeId, (NodeId, NodeId)> = HashMap::new();
    let mut valid_mask_candidates: Vec<(ValueId, Vec<NodeId>)> = Vec::new();
    for node in graph.nodes().values() {
        let Some(pair) = match_la_valid_where_pair(graph, node, Some(&skipped_views)) else {
            continue;
        };
        skipped_views.insert(pair.decay_where);
        skipped_views.insert(pair.beta_where);
        la_valid_tokens.insert(node.id(), (pair.vt_id, pair.decay_inner, pair.beta_inner));
        la_valid_where_consumers.insert(node.id(), (pair.decay_where, pair.beta_where));
        valid_mask_candidates.push((pair.mask_id, pair.mask_nodes));
    }
    for (mask_id, mask_nodes) in valid_mask_candidates {
        if !graph.outputs().contains(&mask_id)
            && graph
                .uses(mask_id)
                .iter()
                .all(|(cid, _)| skipped_views.contains(cid))
        {
            for nid in mask_nodes {
                let outs_dead = graph.node(nid).output_values().all(|vid| {
                    !graph.outputs().contains(&vid)
                        && graph
                            .uses(vid)
                            .iter()
                            .all(|(cid, _)| skipped_views.contains(cid))
                });
                if outs_dead {
                    skipped_views.insert(nid);
                }
            }
        }
    }
    let mut fused_recurrent_gates = HashMap::new();
    if subgroup && builder.supports_x_workgroup(128)? {
        for node in graph.nodes().values() {
            let opset = graph.effective_opset(node).unwrap_or(0);
            if !crate::linear_attention::matches(node, opset) {
                continue;
            }
            let override_gates = la_valid_tokens
                .get(&node.id())
                .zip(la_valid_where_consumers.get(&node.id()))
                .map(|(&(_, d_inner, b_inner), &(d_where, b_where))| {
                    ((d_inner, d_where, 1u32), (b_inner, b_where, 1u32))
                });
            if let Some(fused) = match_recurrent_gates(graph, node, &skipped_views, override_gates)
            {
                skipped_views.extend(fused.skipped.iter().copied());
                fused_recurrent_gates.insert(node.id(), fused);
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-fused-recurrent-gates count={}",
                fused_recurrent_gates.len()
            );
        }
    }
    struct TokenMajorConv {
        src: ValueId,
        out: ValueId,
        valid_present: Option<(ValueId, ValueId)>,
    }
    let mut token_major_convs: HashMap<NodeId, TokenMajorConv> = HashMap::new();
    let mut conv_valid_add_candidates: Vec<NodeId> = Vec::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        if skipped_views.contains(&node.id())
            || !crate::causal_conv::matches(node, opset)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        let Ok(spec) = crate::causal_conv::Spec::parse(node, opset) else {
            continue;
        };
        if node
            .input_values()
            .chain(node.output_values())
            .any(|id| graph.value(id).dtype() != DataType::Float32)
        {
            continue;
        }
        let (Some(Some(x_id)), Some(Some(w_id)), Some(Some(y_id))) = (
            node.inputs().first(),
            node.inputs().get(1),
            node.outputs().first(),
        ) else {
            continue;
        };
        let Ok(x_shape) = logical_shape(graph, *x_id) else {
            continue;
        };
        let Ok(w_shape) = logical_shape(graph, *w_id) else {
            continue;
        };
        let ([1, channels, length], [wc, 1, 4]) = (x_shape.as_slice(), w_shape.as_slice()) else {
            continue;
        };
        if *wc != *channels
            || *length < 2
            || *channels % 4 != 0
            || !spec.supports_single_token_prefix(4)
            || spec
                .geometry(
                    &x_shape,
                    &w_shape,
                    None,
                    node.inputs()
                        .get(3)
                        .and_then(|s| s.and_then(|id| logical_shape(graph, id).ok()))
                        .as_deref(),
                )
                .ok()
                .is_none_or(|[b, _, _, k, h, d]| b != 1 || k != 4 || h != 3 || d != 1)
        {
            continue;
        }
        let valid_gather = node
            .inputs()
            .get(3)
            .copied()
            .flatten()
            .and_then(|past_id| match_conv_valid_gather(graph, node, *x_id, past_id, 3))
            .filter(|(vt_id, ..)| graph.value(*vt_id).name.as_deref() == Some("valid_tokens"));
        if graph.outputs().contains(x_id) || graph.outputs().contains(y_id) {
            continue;
        }
        if valid_gather.is_none() && graph.uses(*x_id).as_slice() != [(node.id(), 0)] {
            continue;
        }
        let Some(in_tid) = graph.value(*x_id).producer() else {
            continue;
        };
        let y_uses = graph.uses(*y_id);
        let &[(out_tid, 0)] = y_uses.as_slice() else {
            continue;
        };
        if skipped_views.contains(&in_tid) || skipped_views.contains(&out_tid) {
            continue;
        }
        let in_t = graph.node(in_tid);
        let out_t = graph.node(out_tid);
        let is_perm_021 = |n: &Node| {
            n.is_default_domain()
                && n.op_type == "Transpose"
                && n.overload.is_empty()
                && !n.has_runtime_artifact()
                && n.attributes.len() == 1
                && n.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1])
        };
        if !is_perm_021(in_t) || !is_perm_021(out_t) {
            continue;
        }
        let ([Some(src_val)], [Some(out_val)]) = (in_t.inputs(), out_t.outputs()) else {
            continue;
        };
        let expected_tm = [1, *length, *channels];
        if logical_shape(graph, *src_val).ok().as_deref() != Some(expected_tm.as_slice())
            || logical_shape(graph, *out_val).ok().as_deref() != Some(expected_tm.as_slice())
        {
            continue;
        }
        skipped_views.insert(in_tid);
        skipped_views.insert(out_tid);
        let valid_pair =
            if let Some((vt_id, gather_out, concat_id, gather_id, add_id)) = valid_gather {
                skipped_views.insert(concat_id);
                skipped_views.insert(gather_id);
                conv_valid_add_candidates.push(add_id);
                Some((vt_id, gather_out))
            } else {
                None
            };
        token_major_convs.insert(
            node.id(),
            TokenMajorConv {
                src: *src_val,
                out: *out_val,
                valid_present: valid_pair,
            },
        );
    }
    for add_id in conv_valid_add_candidates {
        let outs_dead = graph.node(add_id).output_values().all(|vid| {
            !graph.outputs().contains(&vid)
                && graph
                    .uses(vid)
                    .iter()
                    .all(|(cid, _)| skipped_views.contains(cid))
        });
        if outs_dead {
            skipped_views.insert(add_id);
        }
    }

    let mut flat_norms = HashMap::new();
    let mut fused_wb_rms: HashMap<NodeId, FlatStreamRms> = HashMap::new();
    if subgroup && builder.supports_x_workgroup(32)? {
        let supports_128 = builder.supports_x_workgroup(128)?;
        for node in graph.nodes().values() {
            if let Some(fusion) = match_flat_stream_rms(graph, &matcher, node)
                && (fusion.tokens == 1 || supports_128)
                && !skipped_views.contains(&node.id())
                && !skipped_views.contains(&fusion.norm)
            {
                skipped_views.insert(fusion.norm);
                if let Some(reshape) = fusion.private_input_view {
                    skipped_views.insert(reshape);
                }
                flat_norms.insert(node.id(), fusion);
            }
        }
        // Fuse `StreamWriteback` with an immediately following `flat_grouped_rms`
        // consuming its updated 4-stream residual (`[1, 1, tokens, 4 * width]`, `width <= 2048`).
        if supports_128 {
            let order_pos: HashMap<NodeId, usize> = order
                .iter()
                .enumerate()
                .map(|(idx, &nid)| (nid, idx))
                .collect();
            let mut matched_flats = Vec::new();
            for (&flat_id, fusion) in &flat_norms {
                if fusion.streams != 4 || fusion.width % 4 != 0 || fusion.width > 2048 {
                    continue;
                }
                let Some(wb_id) = graph.value(fusion.input).producer() else {
                    continue;
                };
                let Some(&wb_pos) = order_pos.get(&wb_id) else {
                    continue;
                };
                if skipped_views.contains(&wb_id) || fused_wb_rms.contains_key(&wb_id) {
                    continue;
                }
                let wb = graph.node(wb_id);
                if !is_drift_op(wb, super::stream_writeback::OP)
                    || wb.outputs() != [Some(fusion.input)]
                {
                    continue;
                }
                let Ok(wb_tensor) = tensor(graph, fusion.input) else {
                    continue;
                };
                if wb_tensor.shape() != [1, 1, fusion.tokens, fusion.streams * fusion.width] {
                    continue;
                }
                let Ok(norm_tensor) = tensor(graph, fusion.output) else {
                    continue;
                };
                if norm_tensor.shape() != wb_tensor.shape() {
                    continue;
                }
                if wb
                    .input_values()
                    .any(|vid| graph.value(vid).dtype() != DataType::Float32)
                {
                    continue;
                }
                // Ensure `scale` is available before `wb_id`: either already ready in
                // topological order, or a constant-shape Reshape of an already-ready
                // flat/grouped weight (whose storage_view emit_with_grouped_rms reads directly).
                let scale_ready = |vid: ValueId| -> bool {
                    match graph.value(vid).producer() {
                        None => true,
                        Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < wb_pos),
                    }
                };
                let (effective_scale, skip_scale_reshape) = if scale_ready(fusion.scale) {
                    (fusion.scale, None)
                } else if let Some(spid) = graph.value(fusion.scale).producer()
                    && !skipped_views.contains(&spid)
                {
                    let sn = graph.node(spid);
                    if sn.is_default_domain()
                        && sn.op_type == "Reshape"
                        && sn.overload.is_empty()
                        && !sn.has_runtime_artifact()
                        && let [Some(raw_scale), Some(sh)] = sn.inputs()
                        && graph.is_constant_initializer(*sh)
                        && graph.value(*raw_scale).dtype() == DataType::Float32
                        && scale_ready(*raw_scale)
                        && let Ok(rt) = tensor(graph, *raw_scale)
                        && (rt.shape() == [1, 1, 1, fusion.streams * fusion.width]
                            || rt.shape() == [1, 1, fusion.streams, fusion.width])
                    {
                        let private_scale = !graph.outputs().contains(&fusion.scale)
                            && graph.uses(fusion.scale).as_slice() == [(fusion.norm, 1)];
                        (*raw_scale, private_scale.then_some(spid))
                    } else {
                        continue;
                    }
                } else {
                    continue;
                };
                matched_flats.push((flat_id, wb_id, effective_scale, skip_scale_reshape));
            }
            for (flat_id, wb_id, effective_scale, skip_scale_reshape) in matched_flats {
                if let Some(mut fusion) = flat_norms.remove(&flat_id) {
                    fusion.scale = effective_scale;
                    skipped_views.insert(flat_id);
                    if let Some(spid) = skip_scale_reshape {
                        skipped_views.insert(spid);
                    }
                    fused_wb_rms.insert(wb_id, fusion);
                }
            }
        }
    }
    let mut fused_ngram_gates: HashMap<NodeId, super::prologue_fusion::FusedConditionedNgramGate> =
        HashMap::new();
    let mut fused_residual_add_rms: HashMap<NodeId, super::prologue_fusion::FusedResidualAddRms> =
        HashMap::new();
    let mut fused_ngram_hashes: HashMap<NodeId, super::prologue_fusion::FusedNgramHash> =
        HashMap::new();
    {
        let order_pos: HashMap<NodeId, usize> = order
            .iter()
            .enumerate()
            .map(|(idx, &nid)| (nid, idx))
            .collect();
        if subgroup && builder.supports_x_workgroup(128)? {
            for (anchor, spec) in super::prologue_fusion::match_conditioned_ngram_gate(
                graph,
                &matcher,
                &flat_norms,
                &order_pos,
                &skipped_views,
            ) {
                for &fid in &spec.consumed_flat_norms {
                    flat_norms.remove(&fid);
                }
                skipped_views.extend(spec.skipped.iter().copied());
                fused_ngram_gates.insert(anchor, spec);
            }
            for (anchor, spec) in super::prologue_fusion::match_residual_add_rms(
                graph,
                &matcher,
                &flat_norms,
                &order_pos,
                &skipped_views,
            ) {
                flat_norms.remove(&spec.flat_id);
                skipped_views.extend(spec.skipped.iter().copied());
                fused_residual_add_rms.insert(anchor, spec);
            }
        }
        for (anchor, spec) in
            super::prologue_fusion::match_ngram_hash(graph, &order, &order_pos, &skipped_views)
        {
            skipped_views.extend(spec.skipped.iter().copied());
            fused_ngram_hashes.insert(anchor, spec);
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-flat-stream-rms standalone={} fused_with_writeback={} ngram_gate={} residual_add_rms={} ngram_hash={}",
                flat_norms.len(),
                fused_wb_rms.len(),
                fused_ngram_gates.len(),
                fused_residual_add_rms.len(),
                fused_ngram_hashes.len(),
            );
        }
    }
    let mut scatter_pairs: HashMap<NodeId, (NodeId, NodeId)> = HashMap::new();
    let mut tensor_scatter_pairs: HashMap<NodeId, (NodeId, NodeId)> = HashMap::new();
    {
        // Pair single-token KV `ScatterElements` and `TensorScatter` nodes sharing
        // identical index, axis, cache shape, update shape, dtype, and narrow_updates
        // into one 2-output shader, anchoring on the later node in topological order
        // so both updates are ready.
        let order_pos: HashMap<NodeId, usize> = order
            .iter()
            .enumerate()
            .map(|(idx, &nid)| (nid, idx))
            .collect();
        #[allow(clippy::type_complexity)]
        let mut by_key: HashMap<
            (ValueId, usize, Vec<usize>, Vec<usize>, DataType, bool, bool),
            Vec<NodeId>,
        > = HashMap::new();
        #[allow(clippy::type_complexity)]
        let mut ts_by_key: HashMap<
            (
                Option<ValueId>,
                usize,
                bool,
                Vec<usize>,
                Vec<usize>,
                DataType,
                bool,
                bool,
            ),
            Vec<NodeId>,
        > = HashMap::new();
        for &nid in &order {
            if skipped_views.contains(&nid) {
                continue;
            }
            let node = graph.node(nid);
            let version = graph.effective_opset(node).unwrap_or(0);
            if !node.is_default_domain() || !node.overload.is_empty() || node.has_runtime_artifact()
            {
                continue;
            }
            if crate::scatter::is_tensor_scatter(node, version) {
                let (data, updates, indices_opt) = match node.inputs() {
                    [Some(data), Some(updates)] => (*data, *updates, None),
                    [Some(data), Some(updates), opt_idx] => (*data, *updates, *opt_idx),
                    _ => continue,
                };
                let [Some(output)] = node.outputs() else {
                    continue;
                };
                let dtype = graph.value(data).dtype();
                let narrow = packed_update_casts.contains_key(&updates);
                if !matches!(
                    (dtype, narrow),
                    (DataType::Float16 | DataType::Float8E4M3FN, _)
                        | (DataType::Float32 | DataType::BFloat16, false)
                ) {
                    continue;
                }
                let (Ok(shape), Ok(upd_shape)) =
                    (logical_shape(graph, data), logical_shape(graph, updates))
                else {
                    continue;
                };
                let Some((axis, circular)) =
                    crate::scatter::tensor_scatter_axis_mode(node, shape.len())
                else {
                    continue;
                };
                let align = match dtype {
                    DataType::Float8E4M3FN => 16,
                    DataType::Float16 => 8,
                    _ => 4,
                };
                let inner_elems = nxrt_ir::checked_numel(&shape[axis + 1..]).unwrap_or(0);
                let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
                if axis + 1 >= shape.len()
                    || !inner_elems.is_multiple_of(align)
                    || upd_rows == 0
                    || upd_rows > shape[axis]
                    || shape != logical_shape(graph, *output).unwrap_or_default()
                    || indices_opt.is_some_and(|idx| {
                        graph.value(idx).dtype() != DataType::Int64
                            || logical_shape(graph, idx).ok().as_deref() != Some(&[shape[0]][..])
                    })
                {
                    continue;
                }
                let in_place = in_place_scatter_outputs.contains(output);
                ts_by_key
                    .entry((
                        indices_opt,
                        axis,
                        circular,
                        shape,
                        upd_shape,
                        dtype,
                        narrow,
                        in_place,
                    ))
                    .or_default()
                    .push(nid);
                continue;
            }
            if node.op_type != "ScatterElements" || version < 11 {
                continue;
            }
            let ([Some(data), Some(indices), Some(updates)], [Some(output)]) =
                (node.inputs(), node.outputs())
            else {
                continue;
            };
            let dtype = graph.value(*data).dtype();
            let narrow = packed_update_casts.contains_key(updates);
            if !matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, true) | (DataType::Float32, false)
            ) {
                continue;
            }
            if node
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none")
            {
                continue;
            }
            let (Ok(shape), Ok(upd_shape)) =
                (logical_shape(graph, *data), logical_shape(graph, *updates))
            else {
                continue;
            };
            let Some(axis) = crate::scatter::elements_axis(node, shape.len()) else {
                continue;
            };
            // Resolve broadcast Expand on `indices` (which `broadcast_indices` records during lowering).
            let idx_src = graph
                .value(*indices)
                .producer()
                .and_then(|pid| {
                    let pn = graph.node(pid);
                    scatter_index_expand(graph, pn, graph.effective_opset(pn).unwrap_or(0))
                        .map(|(src, _, _)| src)
                })
                .unwrap_or(*indices);
            let Ok(idx_shape) = logical_shape(graph, idx_src) else {
                continue;
            };
            let in_place = in_place_scatter_outputs.contains(output);
            let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
            if upd_rows == 0
                || nxrt_ir::checked_numel(&idx_shape) != Some(upd_rows)
                || (!in_place && upd_rows != 1)
                || shape != logical_shape(graph, *output).unwrap_or_default()
            {
                continue;
            }
            by_key
                .entry((idx_src, axis, shape, upd_shape, dtype, narrow, in_place))
                .or_default()
                .push(nid);
        }
        for (_, ids) in by_key {
            // Pair adjacent scatters within the same layer (each layer has 2: K and V).
            for chunk in ids.chunks_exact(2) {
                let (a, b) = (chunk[0], chunk[1]);
                let out_a = graph.node(a).outputs()[0].unwrap();
                // Ensure no consumer of `a` runs before `b` in topological order.
                let a_used_before_b = graph
                    .consumers(out_a)
                    .into_iter()
                    .any(|cid| order_pos.get(&cid).is_some_and(|&p| p <= order_pos[&b]));
                if a_used_before_b {
                    continue;
                }
                skipped_views.insert(a);
                scatter_pairs.insert(b, (a, b));
            }
        }
        for (_, ids) in ts_by_key {
            for chunk in ids.chunks_exact(2) {
                let (a, b) = (chunk[0], chunk[1]);
                let out_a = graph.node(a).outputs()[0].unwrap();
                let a_used_before_b = graph
                    .consumers(out_a)
                    .into_iter()
                    .any(|cid| order_pos.get(&cid).is_some_and(|&p| p <= order_pos[&b]));
                if a_used_before_b {
                    continue;
                }
                skipped_views.insert(a);
                tensor_scatter_pairs.insert(b, (a, b));
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-scatter-pairs count={}",
                scatter_pairs.len() + tensor_scatter_pairs.len()
            );
        }
    }
    let mut visibility_bounds = HashMap::new();
    // Fuse private `pkg.nxrt._private.drift::IndexVisibility(indices [1, S, W]) -> Unsqueeze -> Attention`
    // directly into compact sparse-indexed Attention, skipping the O(S * ctx) bool mask.
    let mut sparse_attention_indices: HashMap<NodeId, (ValueId, usize)> = HashMap::new();
    if subgroup && builder.supports_x_workgroup(128)? {
        for matched in matcher
            .find_matches(&SPARSE_INDEXED_ATTENTION_PATTERN, closed_options())
            .map_err(|error| invalid(format!("matching sparse-indexed Attention: {error}")))?
        {
            if !no_artifacts_or_overload(graph, &matched) {
                continue;
            }
            let (Ok(vis_id), Ok(unsq_id), Ok(attn_id)) = (
                capture_node(&matched, "vis"),
                capture_node(&matched, "mask"),
                capture_node(&matched, "out"),
            ) else {
                continue;
            };
            let (Ok(src_indices), Ok(vis_out), Ok(attn_mask)) = (
                capture_value(&matched, "indices"),
                capture_value(&matched, "vis"),
                capture_value(&matched, "mask"),
            ) else {
                continue;
            };
            let vis = graph.node(vis_id);
            let attn = graph.node(attn_id);
            if !is_drift_op(vis, super::visibility::OP)
                || graph.value(src_indices).dtype() != DataType::Int64
                || graph.value(vis_out).dtype() != DataType::Bool
            {
                continue;
            }
            let (Ok(src_shape), Ok(vis_shape)) = (
                logical_shape(graph, src_indices),
                logical_shape(graph, vis_out),
            ) else {
                continue;
            };
            let ([1, s_rows, count], [1, v_rows, width]) =
                (src_shape.as_slice(), vis_shape.as_slice())
            else {
                continue;
            };
            if *s_rows == 0
                || s_rows != v_rows
                || !(1..=super::visibility::MAX_COMPACT_COUNT).contains(count)
                || !(1..=1_048_576).contains(width)
                || logical_shape(graph, attn_mask).ok().as_deref() != Some(&[1, 1, *v_rows, *width])
            {
                continue;
            }
            let attn_opset = graph.effective_opset(attn).unwrap_or(0);
            let Some(spec) = crate::attention::AttentionSpec::parse(attn, attn_opset) else {
                continue;
            };
            if attn.outputs().len() != 1 || attn.inputs().get(4).is_some_and(Option::is_some) {
                continue;
            }
            let Ok(attn_shapes) = attn
                .inputs()
                .iter()
                .map(|id| id.map_or(Ok(Vec::new()), |id| logical_shape(graph, id)))
                .collect::<Result<Vec<_>>>()
            else {
                continue;
            };
            if spec.supports_sparse_indexed(&attn_shapes, *v_rows, *width) {
                skipped_views.insert(vis_id);
                skipped_views.insert(unsq_id);
                sparse_attention_indices.insert(attn_id, (src_indices, *width));
            }
        }
        if graph_timer().is_some() && !sparse_attention_indices.is_empty() {
            eprintln!(
                "drift-sparse-indexed-attention count={}",
                sparse_attention_indices.len()
            );
        }
    }
    for id in order {
        let node = graph.node(id);
        if fused_visibility_bound
            && !skipped_views.contains(&id)
            && is_drift_op(node, super::visibility::OP)
            && let ([Some(source)], [Some(output)]) = (node.inputs(), node.outputs())
            && graph.value(*source).dtype() == DataType::Int64
            && graph.value(*output).dtype() == DataType::Bool
            && let [1, 1, width] = logical_shape(graph, *output)?.as_slice()
            && (1025..=1_048_576).contains(width)
            && width.is_multiple_of(4)
            && graph.consumers(*output).into_iter().any(|id| {
                let view = graph.node(id);
                view.is_default_domain()
                    && view.op_type == "Unsqueeze"
                    && view.output_values().any(|mask| {
                        graph.uses(mask).iter().any(|&(consumer, slot)| {
                            slot == 3
                                && crate::attention::AttentionSpec::parse(
                                    graph.node(consumer),
                                    graph.effective_opset(graph.node(consumer)).unwrap_or(0),
                                )
                                .is_some()
                        })
                    })
            })
        {
            let source = bind_value(graph, &mut builder, &mut values, *source)?;
            let (mask, limit) =
                super::visibility::emit_mask(&mut builder, &source, tensor(graph, *output)?, true)?;
            values.insert(*output, mask);
            visibility_bounds.insert(*output, limit.expect("visibility emits one limit"));
            continue;
        }
        let wb_gate_fusion = fused_writeback_gates.remove(&id);
        let wb_rms_fusion = fused_wb_rms.remove(&id);
        let wb_combined = wb_combined_block.remove(&id);
        if wb_gate_fusion.is_some() || wb_rms_fusion.is_some() || wb_combined.is_some() {
            let output = node
                .outputs()
                .first()
                .copied()
                .flatten()
                .ok_or_else(|| unsupported(node, "stream writeback missing output"))?;
            let order = node
                .attr("order")
                .and_then(|value| value.as_int())
                .ok_or_else(|| {
                    unsupported(node, "stream writeback requires the original operand order")
                })?;
            let expected = tensor(graph, output)?;
            let original = bind_value(
                graph,
                &mut builder,
                &mut values,
                node.inputs()[0].expect("stream writeback original"),
            )?;
            let (block, second_block) = if let Some(combined_id) = wb_combined {
                (
                    bind_value(graph, &mut builder, &mut values, combined_id)?,
                    None,
                )
            } else {
                let block = bind_value(
                    graph,
                    &mut builder,
                    &mut values,
                    node.inputs()[1].expect("stream writeback block"),
                )?;
                let second_block = node
                    .inputs()
                    .get(3)
                    .copied()
                    .flatten()
                    .map(|id| bind_value(graph, &mut builder, &mut values, id))
                    .transpose()?;
                (block, second_block)
            };
            let (gates, gate_slice_opt) = match wb_gate_fusion {
                Some((gate_src, gate_slice, divisor_bits, multiplier_bits)) => (
                    bind_value(graph, &mut builder, &mut values, gate_src)?,
                    Some((gate_slice, divisor_bits, multiplier_bits)),
                ),
                None => (
                    bind_value(
                        graph,
                        &mut builder,
                        &mut values,
                        node.inputs()[2].expect("stream writeback gates"),
                    )?,
                    None,
                ),
            };
            if let Some(rms) = wb_rms_fusion {
                let norm_node = graph.node(rms.norm);
                let rank = logical_shape(graph, norm_node.inputs()[0].unwrap())?.len();
                let spec = crate::layer_normalization::Spec::rms(
                    norm_node,
                    graph.effective_opset(norm_node).unwrap_or(0),
                    rank,
                )
                .expect("matched grouped RMSNormalization");
                let scale = bind_value(graph, &mut builder, &mut values, rms.scale)?;
                let norm_expected = tensor(graph, rms.output)?;
                let (raw_val, rms_val) = super::stream_writeback::emit_with_grouped_rms(
                    &mut builder,
                    &original,
                    &block,
                    &gates,
                    second_block.as_ref(),
                    &scale,
                    expected,
                    norm_expected,
                    order,
                    gate_slice_opt,
                    rms.streams,
                    rms.width,
                    spec.epsilon_value(),
                )?;
                values.insert(output, raw_val);
                values.insert(rms.output, rms_val);
            } else {
                let result = super::stream_writeback::emit(
                    &mut builder,
                    &original,
                    &block,
                    &gates,
                    second_block.as_ref(),
                    expected,
                    order,
                    gate_slice_opt,
                )?;
                values.insert(output, result);
            }
            continue;
        }
        if let Some(tail) = stream_tails.remove(&id) {
            let x = bind_value(graph, &mut builder, &mut values, tail.x)?;
            let weights = bind_value(graph, &mut builder, &mut values, tail.weights)?;
            let residual = bind_value(graph, &mut builder, &mut values, tail.residual)?;
            let output = tensor(graph, tail.output)?;
            let value = tail
                .emit(&mut builder, &x, &weights, &residual, output)
                .map_err(|error| unsupported(node, error))?;
            values.insert(tail.output, value);
            continue;
        }
        if let Some((la, lb)) = rotary_rms_pairs.remove(&id) {
            let in_a = bind_value(graph, &mut builder, &mut values, la.input)?;
            let in_b = bind_value(graph, &mut builder, &mut values, lb.input)?;
            let sc_a = bind_value(
                graph,
                &mut builder,
                &mut values,
                la.rms.as_ref().unwrap().scale,
            )?;
            let sc_b = bind_value(
                graph,
                &mut builder,
                &mut values,
                lb.rms.as_ref().unwrap().scale,
            )?;
            let cos = bind_value(graph, &mut builder, &mut values, la.cos)?;
            let sin = bind_value(graph, &mut builder, &mut values, la.sin)?;
            let out_a = tensor(graph, la.output)?;
            let out_b = tensor(graph, lb.output)?;
            let (va, vb) = super::rotary_layout::emit_pair(
                &mut builder,
                &la,
                &lb,
                &in_a,
                &in_b,
                &sc_a,
                &sc_b,
                &cos,
                &sin,
                out_a,
                out_b,
                subgroup,
            )
            .map_err(|error| unsupported(node, error))?;
            values.insert(la.output, va);
            values.insert(lb.output, vb);
            continue;
        }
        if let Some((sg, kv, q_proj_id)) = q8_qkv_gates.remove(&id) {
            let input_shape = logical_shape(graph, sg.activation)?;
            let activation = bind_value(graph, &mut builder, &mut values, sg.activation)?;
            let w_q = bind_value(graph, &mut builder, &mut values, sg.weights)?;
            let w_k = bind_value(graph, &mut builder, &mut values, kv.weights_a)?;
            let w_v = bind_value(graph, &mut builder, &mut values, kv.weights_b)?;
            let out_q_shape = tensor(graph, sg.out0)?.shape();
            let out_g_shape = tensor(graph, sg.out1)?.shape();
            let out_k_shape = tensor(graph, kv.out_a)?.shape();
            let out_v_shape = tensor(graph, kv.out_b)?.shape();
            let (vq, vg, vk, vv) = crate::packed_matmul::emit_graph_q8_qkv_gate(
                &mut builder,
                graph.node(q_proj_id),
                graph.node(kv.proj_a),
                graph.node(kv.proj_b),
                &activation,
                &w_q,
                &w_k,
                &w_v,
                &input_shape,
                sg.groups,
                sg.half_width,
                out_q_shape,
                out_g_shape,
                out_k_shape,
                out_v_shape,
                sg.out1_flat,
                sg.apply_sigmoid,
            )?;
            values.insert(sg.out0, vq);
            values.insert(sg.out1, vg);
            values.insert(kv.out_a, vk);
            values.insert(kv.out_b, vv);
            continue;
        }
        if let Some((pair, [wide, gate])) = q8_swiglu_routers.remove(&id) {
            let input_shape = logical_shape(graph, pair.activation)?;
            let swiglu_out_shape = logical_shape(graph, pair.output)?;
            let router_out_shape = tensor(graph, wide.output)?.shape();
            let scalar_out_shape = tensor(graph, gate.output)?.shape();
            let activation = bind_value(graph, &mut builder, &mut values, pair.activation)?;
            let gate_weights = bind_value(graph, &mut builder, &mut values, pair.gate_weights)?;
            let up_weights = bind_value(graph, &mut builder, &mut values, pair.up_weights)?;
            let right_raw = bind_value(graph, &mut builder, &mut values, wide.weights)?;
            let flat_router_weights = ordered_weight_layouts.contains_key(&wide.weights);
            let router_weights = if flat_router_weights {
                right_raw.storage_view()?
            } else {
                builder.reshape(&right_raw, wide.layout.shape())?
            };
            let scalar_raw = bind_value(graph, &mut builder, &mut values, gate.weights)?;
            let scalar_weights = builder.reshape(&scalar_raw, gate.layout.shape())?;
            let (v_sw, v_rt, v_sc) = crate::packed_matmul::emit_graph_q8_swiglu_router(
                &mut builder,
                graph.node(pair.gate_proj),
                graph.node(pair.up_proj),
                &activation,
                &gate_weights,
                &up_weights,
                &router_weights,
                &scalar_weights,
                flat_router_weights,
                matches!(gate.rhs, ProjectionRhs::Column),
                &input_shape,
                &swiglu_out_shape,
                router_out_shape,
                scalar_out_shape,
            )?;
            values.insert(pair.output, v_sw);
            values.insert(wide.output, v_rt);
            values.insert(gate.output, v_sc);
            continue;
        }
        if let Some(layout) = rotary_layouts.remove(&id) {
            let input = bind_value(graph, &mut builder, &mut values, layout.input)?;
            let cos = bind_value(graph, &mut builder, &mut values, layout.cos)?;
            let sin = bind_value(graph, &mut builder, &mut values, layout.sin)?;
            let rms_scale = layout
                .rms
                .as_ref()
                .map(|r| bind_value(graph, &mut builder, &mut values, r.scale))
                .transpose()?;
            let output = tensor(graph, layout.output)?;
            let result = super::rotary_layout::emit(
                &mut builder,
                &layout,
                &input,
                &cos,
                &sin,
                rms_scale.as_ref(),
                output,
                subgroup,
            )
            .map_err(|error| unsupported(node, error))?;
            values.insert(layout.output, result);
            continue;
        }
        if let Some(router) = routers.remove(&id) {
            let scores = bind_value(graph, &mut builder, &mut values, router.scores)?;
            let pair = crate::top_k::emit_router(
                &mut builder,
                &scores,
                router.channels,
                router.k,
                router.floor,
            )?;
            values.insert(router.weights, pair[0].clone());
            values.insert(router.indices, pair[1].clone());
            topk_index_limits.insert(router.indices, router.channels);
            continue;
        }
        if let Some(router) = fused_router_grouped.remove(&id) {
            let [Some(output)] = node.outputs() else {
                return Err(unsupported(node, "expected one tensor output"));
            };
            let expected = match flat_cache_layouts.get(output) {
                Some(wire) => *wire,
                None => tensor(graph, *output)?,
            };
            let ids = node.input_values().collect::<Vec<_>>();
            let shapes = ids
                .iter()
                .map(|&vid| logical_shape(graph, vid))
                .collect::<Result<Vec<_>>>()?;
            let facts = ids
                .iter()
                .zip(&shapes)
                .map(|(&vid, shape)| TensorMetadata::new(graph.value(vid).dtype(), shape, true))
                .collect::<Vec<_>>();
            let scores = bind_value(graph, &mut builder, &mut values, router.scores)?;
            let mut pg_inputs = Vec::with_capacity(ids.len());
            for (slot_idx, &vid) in ids.iter().enumerate() {
                if slot_idx == 2 || slot_idx == 5 {
                    pg_inputs.push(scores.clone());
                } else {
                    pg_inputs.push(
                        bind_value(graph, &mut builder, &mut values, vid)
                            .map_err(|error| unsupported(node, error))?,
                    );
                }
            }
            let shared_down_vals = fused_grouped_shared_downs
                .remove(&id)
                .map(|(sh, sh_k)| {
                    Ok::<_, nxrt_ep_api::EpError>((
                        bind_value(graph, &mut builder, &mut values, sh.activation)?,
                        bind_value(graph, &mut builder, &mut values, sh.weights)?,
                        bind_value(graph, &mut builder, &mut values, sh.gate_scalar)?,
                        sh_k,
                    ))
                })
                .transpose()?;
            let shared_down = shared_down_vals.as_ref().map(|(sx, sw, sg, sh_k)| {
                crate::packed_grouped::FusedSharedDown {
                    x: sx,
                    weights: sw,
                    gate_scalar: sg,
                    k: *sh_k,
                }
            });
            let (value, status) = crate::packed_grouped::emit_graph(
                &mut builder,
                node,
                &pg_inputs,
                &facts,
                &logical_shape(graph, *output)?,
                expected,
                subgroup,
                None,
                shared_down,
                Some(crate::packed_grouped::FusedRouter {
                    scores: &scores,
                    channels: router.channels,
                    k: router.k,
                    floor: router.floor,
                }),
            )
            .map_err(|error| unsupported(node, error))?;
            failed.extend(status);
            values.insert(*output, value);
            continue;
        }
        if let Some((source, data, output, [groups, channels, width], _)) =
            permuted_gates.remove(&id)
        {
            let data = bind_value(graph, &mut builder, &mut values, data)?;
            let gate = bind_value(graph, &mut builder, &mut values, source)?.storage_view()?;
            let wire = tensor(graph, output)?;
            let heads = groups * channels;
            let internal = Tensor::new([1, 1, heads, width], Scalar::F32)?;
            let data = builder.reshape(&data, internal.shape())?;
            let (gate, gate_read) = match gate.shape() {
                [1, 1, 1, words] if heads.checked_mul(width) == Some(words) => (
                    gate,
                    "args.gate.Read(0, 0, source_head * args.output.Slices() + slice)",
                ),
                [1, h, w, c] if [h, w, c] == [groups, channels, width] => (
                    gate,
                    "args.gate.Read(source_head % CHANNELS, source_head / CHANNELS, slice)",
                ),
                _ => (
                    builder.reshape(&gate, internal.shape())?,
                    "args.gate.Read(source_head, 0, slice)",
                ),
            };
            let gate_read = gate_read.replace("CHANNELS", &channels.to_string());
            let code = format!(
                r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (head >= args.output.Width() || slice >= args.output.Slices()) return;
  int source_head = (head % {groups}) * {channels} + head / {groups};
  float4 gate = {gate_read};
  float4 activated = 1.0f / (1.0f + exp(-gate));
  float4 result = args.data.Read(head, 0, slice) * activated;
  args.output.Write(result, head, 0, slice);
}}
"#
            );
            // SAFETY: the permutation is a bijection over the validated head axes.
            let result = unsafe {
                builder.shader(
                    &code,
                    &[(c"data", &data), (c"gate", &gate)],
                    &[(c"output", internal)],
                    Some([heads as u32, 1, width as u32 / 4]),
                    None,
                )
            }?;
            values.insert(output, builder.reshape(&result[0], wire.shape())?);
            continue;
        }
        if let Some([wide, gate]) = paired_matmuls.remove(&id) {
            let left = node.inputs()[0].expect("validated MatMul left input");
            let left = bind_value(graph, &mut builder, &mut values, left)?;
            let right = bind_value(graph, &mut builder, &mut values, wide.weights)?;
            let scalar = bind_value(graph, &mut builder, &mut values, gate.weights)?;
            let flat = ordered_weight_layouts.contains_key(&wide.weights);
            let right = if flat {
                right.storage_view()?
            } else {
                builder.reshape(&right, wide.layout.shape())?
            };
            let scalar = builder.reshape(&scalar, gate.layout.shape())?;
            let output_wire = tensor(graph, wide.output)?;
            let gate_wire = tensor(graph, gate.output)?;
            let columns = output_wire.shape()[3] as u32;
            let source = crate::region::matmul_shader::projection_pair(
                columns,
                flat,
                matches!(gate.rhs, ProjectionRhs::Column),
            );
            // SAFETY: one disjoint subgroup writes each wide slice or the gate.
            let result = unsafe {
                builder.shader(
                    &source,
                    &[
                        (c"x", &left),
                        (c"router_weights", &right),
                        (c"scalar_weights", &scalar),
                    ],
                    &[(c"out_router", output_wire), (c"out_scalar", gate_wire)],
                    Some([32, output_wire.shape()[2] as u32, columns.div_ceil(4) + 1]),
                    Some([32, 1, 1]),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            values.insert(wide.output, result[0].clone());
            values.insert(gate.output, result[1].clone());
            continue;
        }
        if let Some((pattern, sum, masked)) = packed_rhs_matmuls.remove(&id) {
            let output = masked
                .as_ref()
                .map(|entry| entry.output)
                .or(sum)
                .or(pattern.relu.map(|(_, output)| output))
                .unwrap_or_else(|| {
                    node.output_values()
                        .next()
                        .expect("validated MatMul output")
                });
            let left = bind_value(graph, &mut builder, &mut values, pattern.left)?;
            let right = bind_value(graph, &mut builder, &mut values, pattern.right)?;
            let mask = masked
                .map(|entry| {
                    bind_value(graph, &mut builder, &mut values, entry.mask)
                        .map(|mask| (mask, entry.scale))
                })
                .transpose()?;
            let result = super::packed_rhs_matmul::emit(
                &mut builder,
                &left,
                &right,
                pattern.right_dtype,
                tensor(graph, output)?,
                pattern.relu.is_some(),
                sum.is_some(),
                mask.as_ref().map(|(mask, scale)| (mask, *scale)),
            )
            .map_err(|error| unsupported(node, error))?;
            values.insert(output, result);
            continue;
        }
        if let Some(right) = direct_matmuls.remove(&id) {
            let left = node.inputs()[0].expect("validated MatMul left input");
            let output = node.outputs()[0].expect("validated MatMul output");
            let left = bind_value(graph, &mut builder, &mut values, left)?;
            let right = bind_value(graph, &mut builder, &mut values, right)?;
            let target = tensor(graph, output)?;
            let columns = target.shape()[3] as u32;
            // SAFETY: each 32-lane group writes one disjoint output slice and
            // the shader bounds both inputs by their matching inner extent.
            let result = unsafe {
                builder.shader(
                    crate::region::matmul_shader::TRANSPOSED_RHS_ORDERED_TILES,
                    &[(c"left", &left), (c"right", &right)],
                    &[(c"output", target)],
                    Some([32, 1, columns.div_ceil(4)]),
                    Some([32, 1, 1]),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            values.insert(output, result[0].clone());
            continue;
        }
        if skipped_views.contains(&id)
            || matches!(
                node.outputs(),
                [Some(output)]
                    if packed_cache_casts.contains_key(output)
                        || packed_update_casts.contains_key(output)
                        || half_conv_casts.contains_key(output)
            )
        {
            continue;
        }
        if crate::sample_logits::matches(node) {
            let [Some(logits_id), Some(params_id)] = node.inputs() else {
                return Err(unsupported(
                    node,
                    "SampleLogits expects logits and params inputs",
                ));
            };
            let [Some(out_id)] = node.outputs() else {
                return Err(unsupported(node, "SampleLogits expects one output"));
            };
            let logits_shape = logical_shape(graph, *logits_id)?;
            let vocab = nxrt_ir::sample_logits::single_row_vocab(&logits_shape)
                .ok_or_else(|| unsupported(node, "SampleLogits requires single-row logits"))?;
            let logits_v = bind_value(graph, &mut builder, &mut values, *logits_id)?;
            let params_v = bind_value(graph, &mut builder, &mut values, *params_id)?;
            let out_v = crate::sample_logits::emit_graph(
                &mut builder,
                &logits_v,
                &params_v,
                vocab,
                subgroup,
            )?;
            values.insert(*out_id, out_v);
            continue;
        }
        if is_drift_op(node, super::stream_writeback::PROJECTION_SLICES_OP) {
            let [Some(input)] = node.inputs() else {
                return Err(unsupported(
                    node,
                    "paired stream projection expects one input",
                ));
            };
            let [Some(normalized), Some(gate)] = node.outputs() else {
                return Err(unsupported(
                    node,
                    "paired stream projection expects two outputs",
                ));
            };
            let input = bind_value(graph, &mut builder, &mut values, *input)?;
            let result = super::stream_writeback::emit_projection_slices(
                &mut builder,
                node,
                &input,
                tensor(graph, *normalized)?,
                tensor(graph, *gate)?,
            )?;
            values.insert(*normalized, result[0].clone());
            values.insert(*gate, result[1].clone());
            continue;
        }
        if let Some(spec) = fused_ngram_gates.remove(&id) {
            let keys_raw = bind_value(graph, &mut builder, &mut values, spec.keys_raw)?;
            let scale_k = bind_value(graph, &mut builder, &mut values, spec.scale_k)?;
            let query_src = bind_value(graph, &mut builder, &mut values, spec.query_src)?;
            let scale_q = match spec.query_norm {
                Some((sq, _)) => Some(bind_value(graph, &mut builder, &mut values, sq)?),
                None => None,
            };
            let values_in = bind_value(graph, &mut builder, &mut values, spec.values)?;
            let scale_c = bind_value(graph, &mut builder, &mut values, spec.scale_c)?;
            let raw_t = tensor(graph, spec.raw_out)?;
            let norm_t = tensor(graph, spec.norm_out)?;
            let (raw_v, norm_v) = super::prologue_fusion::emit_conditioned_ngram_gate(
                &mut builder,
                &spec,
                &keys_raw,
                &scale_k,
                &query_src,
                scale_q.as_ref(),
                &values_in,
                &scale_c,
                raw_t,
                norm_t,
            )?;
            values.insert(spec.raw_out, raw_v);
            values.insert(spec.norm_out, norm_v);
            continue;
        }
        if let Some(spec) = fused_residual_add_rms.remove(&id) {
            let inner_a = bind_value(graph, &mut builder, &mut values, spec.inner_a)?;
            let inner_b = bind_value(graph, &mut builder, &mut values, spec.inner_b)?;
            let outer_other = bind_value(graph, &mut builder, &mut values, spec.outer_other)?;
            let scale = bind_value(graph, &mut builder, &mut values, spec.scale)?;
            let sum_t = tensor(graph, spec.sum_out)?;
            let norm_t = tensor(graph, spec.norm_out)?;
            let (sum_v, norm_v) = super::prologue_fusion::emit_residual_add_rms(
                &mut builder,
                &spec,
                &inner_a,
                &inner_b,
                &outer_other,
                &scale,
                sum_t,
                norm_t,
            )?;
            values.insert(spec.sum_out, sum_v);
            values.insert(spec.norm_out, norm_v);
            continue;
        }
        if let Some(spec) = fused_ngram_hashes.remove(&id) {
            let past = bind_value(graph, &mut builder, &mut values, spec.past_tokens)?;
            let toks = bind_value(graph, &mut builder, &mut values, spec.token_ids)?;
            let pres_t = tensor(graph, spec.present_tokens)?;
            let idx_t = tensor(graph, spec.indices)?;
            let (pres_v, idx_v) = super::prologue_fusion::emit_ngram_hash(
                &mut builder,
                &spec,
                &past,
                &toks,
                pres_t,
                idx_t,
            )?;
            values.insert(spec.present_tokens, pres_v);
            values.insert(spec.indices, idx_v);
            continue;
        }
        if let Some(fusion) = flat_norms.remove(&id) {
            let node = graph.node(fusion.norm);
            let rank = logical_shape(graph, node.inputs()[0].unwrap())?.len();
            let spec = crate::layer_normalization::Spec::rms(
                node,
                graph.effective_opset(node).unwrap_or(0),
                rank,
            )
            .expect("matched grouped RMSNormalization");
            let input = bind_value(graph, &mut builder, &mut values, fusion.input)?;
            let scale = bind_value(graph, &mut builder, &mut values, fusion.scale)?;
            let result = spec.emit_flat_grouped_rms(
                &mut builder,
                &input,
                &scale,
                fusion.tokens,
                fusion.streams,
                fusion.width,
                subgroup,
            )?;
            values.insert(fusion.output, result);
            continue;
        }
        if let Some(sg) = q8_split_gates.remove(&id) {
            let input_shape = logical_shape(graph, sg.activation)?;
            let activation = bind_value(graph, &mut builder, &mut values, sg.activation)?;
            let weights = bind_value(graph, &mut builder, &mut values, sg.weights)?;
            let out0_shape = tensor(graph, sg.out0)?.shape();
            let out1_shape = tensor(graph, sg.out1)?.shape();
            let (v0, v1) = crate::packed_matmul::emit_graph_q8_split_gate(
                &mut builder,
                node,
                &activation,
                &weights,
                &input_shape,
                sg.groups,
                sg.half_width,
                out0_shape,
                out1_shape,
                sg.out1_flat,
                sg.apply_sigmoid,
            )?;
            values.insert(sg.out0, v0);
            values.insert(sg.out1, v1);
            continue;
        }
        if let Some(kv) = q8_kv_pairs.remove(&id) {
            let input_shape = logical_shape(graph, kv.activation)?;
            let activation = bind_value(graph, &mut builder, &mut values, kv.activation)?;
            let weights_a = bind_value(graph, &mut builder, &mut values, kv.weights_a)?;
            let weights_b = bind_value(graph, &mut builder, &mut values, kv.weights_b)?;
            let out_a_shape = tensor(graph, kv.out_a)?.shape();
            let out_b_shape = tensor(graph, kv.out_b)?.shape();
            let (va, vb) = crate::packed_matmul::emit_graph_q8_kv_pair(
                &mut builder,
                graph.node(kv.proj_a),
                graph.node(kv.proj_b),
                &activation,
                &weights_a,
                &weights_b,
                &input_shape,
                out_a_shape,
                out_b_shape,
            )?;
            values.insert(kv.out_a, va);
            values.insert(kv.out_b, vb);
            continue;
        }
        if let Some(qh) = q8_half_pairs.remove(&id) {
            let input_shape = logical_shape(graph, qh.activation)?;
            let activation = bind_value(graph, &mut builder, &mut values, qh.activation)?;
            let q8_weights = bind_value(graph, &mut builder, &mut values, qh.q8_weights)?;
            let half_weights = bind_value(graph, &mut builder, &mut values, qh.half_weights)?;
            let out_q8_shape = tensor(graph, qh.out_q8)?.shape();
            let out_half_shape = tensor(graph, qh.out_half)?.shape();
            let (vq, vh) = crate::packed_matmul::emit_graph_q8_half_pair(
                &mut builder,
                graph.node(qh.q8_proj),
                graph.node(qh.half_proj),
                &activation,
                &q8_weights,
                &half_weights,
                &input_shape,
                out_q8_shape,
                out_half_shape,
            )?;
            values.insert(qh.out_q8, vq);
            values.insert(qh.out_half, vh);
            continue;
        }
        if let Some((sa_id, sb_id)) = scatter_pairs.remove(&id) {
            let na = graph.node(sa_id);
            let nb = graph.node(sb_id);
            let [Some(da), Some(ia), Some(ua)] = na.inputs() else {
                return Err(unsupported(na, "paired ScatterElements missing inputs"));
            };
            let [Some(db), Some(_ib), Some(ub)] = nb.inputs() else {
                return Err(unsupported(nb, "paired ScatterElements missing inputs"));
            };
            let out_a = na.outputs()[0].expect("paired scatter output a");
            let out_b = nb.outputs()[0].expect("paired scatter output b");
            let idx_src = broadcast_indices.get(ia).copied().unwrap_or(*ia);
            let ua_src = packed_update_casts.get(ua).copied().unwrap_or(*ua);
            let ub_src = packed_update_casts.get(ub).copied().unwrap_or(*ub);
            let in_place = in_place_scatter_outputs.contains(&out_a)
                && in_place_scatter_outputs.contains(&out_b);
            let data_a = if in_place {
                None
            } else {
                Some(bind_value(graph, &mut builder, &mut values, *da)?)
            };
            let data_b = if in_place {
                None
            } else {
                Some(bind_value(graph, &mut builder, &mut values, *db)?)
            };
            let idx_val = bind_value(graph, &mut builder, &mut values, idx_src)?;
            let upd_a = bind_value(graph, &mut builder, &mut values, ua_src)?;
            let upd_b = bind_value(graph, &mut builder, &mut values, ub_src)?;
            let shape = logical_shape(graph, *da)?;
            let idx_shape = logical_shape(graph, idx_src)?;
            let upd_shape = logical_shape(graph, *ua)?;
            let axis = crate::scatter::elements_axis(na, shape.len())
                .ok_or_else(|| unsupported(na, "invalid ScatterElements axis"))?;
            let report_invalid =
                checked_scatter_indices.insert((idx_src, axis, shape.clone(), upd_shape.clone()));
            let exp_a = match flat_cache_layouts.get(&out_a) {
                Some(wire) => *wire,
                None => tensor(graph, out_a)?,
            };
            let exp_b = match flat_cache_layouts.get(&out_b) {
                Some(wire) => *wire,
                None => tensor(graph, out_b)?,
            };
            let (va, vb, status) = crate::scatter::emit_checked_pair(
                &mut builder,
                na,
                graph.effective_opset(na).unwrap_or(0),
                data_a.as_ref(),
                data_b.as_ref(),
                &idx_val,
                &upd_a,
                &upd_b,
                &[shape, idx_shape, upd_shape],
                graph.value(*da).dtype(),
                exp_a,
                exp_b,
                report_invalid,
                packed_update_casts.contains_key(ua),
            )
            .map_err(|error| unsupported(nb, error))?;
            if let Some(status) = status {
                failed.push(status);
            }
            values.insert(out_a, va);
            values.insert(out_b, vb);
            continue;
        }
        if let Some((sa_id, sb_id)) = tensor_scatter_pairs.remove(&id) {
            let na = graph.node(sa_id);
            let nb = graph.node(sb_id);
            let (da, ua, idx_opt) = match na.inputs() {
                [Some(d), Some(u)] => (*d, *u, None),
                [Some(d), Some(u), opt] => (*d, *u, *opt),
                _ => return Err(unsupported(na, "paired TensorScatter missing inputs")),
            };
            let (db, ub) = match nb.inputs() {
                [Some(d), Some(u)] | [Some(d), Some(u), _] => (*d, *u),
                _ => return Err(unsupported(nb, "paired TensorScatter missing inputs")),
            };
            let out_a = na.outputs()[0].expect("paired tensor_scatter output a");
            let out_b = nb.outputs()[0].expect("paired tensor_scatter output b");
            let ua_src = packed_update_casts.get(&ua).copied().unwrap_or(ua);
            let ub_src = packed_update_casts.get(&ub).copied().unwrap_or(ub);
            let in_place = in_place_scatter_outputs.contains(&out_a)
                && in_place_scatter_outputs.contains(&out_b);
            let data_a = if in_place {
                None
            } else {
                Some(bind_value(graph, &mut builder, &mut values, da)?)
            };
            let data_b = if in_place {
                None
            } else {
                Some(bind_value(graph, &mut builder, &mut values, db)?)
            };
            let idx_val = idx_opt
                .map(|i| bind_value(graph, &mut builder, &mut values, i))
                .transpose()?;
            let upd_a = bind_value(graph, &mut builder, &mut values, ua_src)?;
            let upd_b = bind_value(graph, &mut builder, &mut values, ub_src)?;
            let shape = logical_shape(graph, da)?;
            let idx_shape = idx_opt.map(|i| logical_shape(graph, i)).transpose()?;
            let upd_shape = logical_shape(graph, ua)?;
            let (axis, circular) = crate::scatter::tensor_scatter_axis_mode(na, shape.len())
                .ok_or_else(|| unsupported(na, "invalid TensorScatter axis or mode"))?;
            let report_invalid = idx_opt.is_some_and(|idx_id| {
                checked_tensor_scatter_indices.insert((
                    idx_id,
                    TensorScatterBounds {
                        capacity: shape[axis],
                        sequence: upd_shape[axis],
                        circular,
                    },
                ))
            });
            let exp_a = match flat_cache_layouts.get(&out_a) {
                Some(wire) => *wire,
                None => tensor(graph, out_a)?,
            };
            let exp_b = match flat_cache_layouts.get(&out_b) {
                Some(wire) => *wire,
                None => tensor(graph, out_b)?,
            };
            let (va, vb, status) = crate::scatter::emit_tensor_scatter_checked_pair(
                &mut builder,
                na,
                data_a.as_ref(),
                data_b.as_ref(),
                idx_val.as_ref(),
                &upd_a,
                &upd_b,
                &shape,
                &upd_shape,
                idx_shape.as_deref(),
                graph.value(da).dtype(),
                exp_a,
                exp_b,
                report_invalid,
                packed_update_casts.contains_key(&ua),
            )
            .map_err(|error| unsupported(nb, error))?;
            if let Some(status) = status {
                failed.push(status);
            }
            values.insert(out_a, va);
            values.insert(out_b, vb);
            continue;
        }
        if let Some(pair) = packed_swiglu_pairs.remove(&id) {
            let input_shape = logical_shape(graph, pair.activation)?;
            let output_shape = logical_shape(graph, pair.output)?;
            let activation = bind_value(graph, &mut builder, &mut values, pair.activation)?;
            let gate_weights = bind_value(graph, &mut builder, &mut values, pair.gate_weights)?;
            let up_weights = bind_value(graph, &mut builder, &mut values, pair.up_weights)?;
            let result = crate::packed_matmul::emit_graph_packed_swiglu(
                &mut builder,
                graph.node(pair.gate_proj),
                graph.node(pair.up_proj),
                &activation,
                &gate_weights,
                &up_weights,
                &input_shape,
                &output_shape,
            )?;
            values.insert(pair.output, result);
            continue;
        }
        if let Some(gated) = q8_gated_projs.remove(&id) {
            let input_shape = logical_shape(graph, gated.activation)?;
            let weight_shape = logical_shape(graph, gated.weights)?;
            let output_shape = logical_shape(graph, gated.output)?;
            let activation = bind_value(graph, &mut builder, &mut values, gated.activation)?;
            let weights = bind_value(graph, &mut builder, &mut values, gated.weights)?;
            let gate_scalar = bind_value(graph, &mut builder, &mut values, gated.gate_scalar)?;
            let result = crate::packed_matmul::emit_graph_with_gate(
                &mut builder,
                graph.node(gated.proj),
                &activation,
                &weights,
                &input_shape,
                (DataType::Uint8, &weight_shape),
                &output_shape,
                subgroup,
                None,
                Some(&gate_scalar),
                None,
            )?;
            values.insert(gated.output, result);
            continue;
        }
        if let Some(ig) = q8_input_gated_projs.remove(&id) {
            let input_shape = logical_shape(graph, ig.mul_output)?;
            let weight_shape = logical_shape(graph, ig.weights)?;
            let output_shape = logical_shape(graph, ig.output)?;
            let activation = bind_value(graph, &mut builder, &mut values, ig.activation)?;
            let gate = bind_value(graph, &mut builder, &mut values, ig.gate)?;
            let weights = bind_value(graph, &mut builder, &mut values, ig.weights)?;
            let result = crate::packed_matmul::emit_graph_with_gate(
                &mut builder,
                node,
                &activation,
                &weights,
                &input_shape,
                (DataType::Uint8, &weight_shape),
                &output_shape,
                subgroup,
                None,
                None,
                Some(&gate),
            )?;
            values.insert(ig.output, result);
            continue;
        }
        if let Some(fusion) = gated_norms.remove(&id) {
            let norm = graph.node(fusion.norm);
            let shape = logical_shape(graph, fusion.input)?;
            let scale_shape = logical_shape(graph, fusion.scale)?;
            let spec = crate::layer_normalization::Spec::rms(
                norm,
                graph.effective_opset(norm).unwrap_or(0),
                shape.len(),
            )
            .expect("matched RMSNormalization");
            let wire = aligned_wire(&scale_shape, &shape)
                .ok_or_else(|| unsupported(node, "gated RMS scale exceeds BHWC limits"))?;
            let input = bind_value(graph, &mut builder, &mut values, fusion.input)?;
            let scale = bind_value(graph, &mut builder, &mut values, fusion.scale)?;
            let scale = builder.reshape(&scale, wire)?;
            let gate = bind_value(graph, &mut builder, &mut values, fusion.gate)?;
            let (gate, gate_read) = if let Some([groups, channels, width]) = fusion.permuted {
                let heads = groups * channels;
                let layout = [1, 1, heads, width];
                if input.shape() != layout {
                    return Err(unsupported(
                        node,
                        "permuted gated RMS requires a single row of heads",
                    ));
                }
                let gate = gate.storage_view()?;
                let slice_off = fusion.gate_slice_offset;
                let (gate, read) = match gate.shape() {
                    [1, 1, 1, words]
                        if heads
                            .checked_mul(width)
                            .and_then(|n| slice_off.checked_mul(4)?.checked_add(n))
                            .is_some_and(|end| end <= words) =>
                    {
                        let expr = if slice_off == 0 {
                            "args.gate.Read(0, 0, source_head * args.output.Slices() + slice)"
                                .to_owned()
                        } else {
                            format!(
                                "args.gate.Read(0, 0, {slice_off} + source_head * args.output.Slices() + slice)"
                            )
                        };
                        (gate, expr)
                    }
                    [1, h, w, c] if slice_off == 0 && [h, w, c] == [groups, channels, width] => (
                        gate,
                        "args.gate.Read(source_head % CHANNELS, source_head / CHANNELS, slice)"
                            .to_owned(),
                    ),
                    _ if slice_off == 0 => (
                        builder.reshape(&gate, layout)?,
                        "args.gate.Read(source_head, 0, slice)".to_owned(),
                    ),
                    _ => {
                        return Err(unsupported(
                            node,
                            "sliced gated RMS requires flat channel storage",
                        ));
                    }
                };
                let read = read.replace("CHANNELS", &channels.to_string());
                (
                    gate,
                    Some(format!(
                        "int source_head = (x % {groups}) * {channels} + x / {groups}; float4 gate = {read};"
                    )),
                )
            } else {
                (gate, None)
            };
            let result = spec.emit_graph_gated_rms(
                &mut builder,
                &input,
                &scale,
                Some((&gate, gate_read.as_deref())),
                &retained_axes(&shape),
                subgroup,
            )?;
            values.insert(fusion.output, result);
            continue;
        }
        if let Some((conv, view, source, full)) = conv_input_prefix(graph, node) {
            let backing = bind_value(graph, &mut builder, &mut values, source)?.storage_view()?;
            if backing.shape() == [1, 1, 1, full] {
                conv_prefixes.insert(conv, backing);
                skipped_views.insert(view);
                continue;
            }
        }
        if let Some(x) = l2_normalizations.remove(&id) {
            let x = bind_value(graph, &mut builder, &mut values, x)?;
            let output = node.output_values().next().expect("normalized output");
            let target = tensor(graph, output)?;
            let heads = target.shape()[2] as u32;
            // SAFETY: one group computes a complete head of 32 aligned vectors.
            let result = unsafe {
                builder.shader(
                    L2_SUM_OF_SQUARES,
                    &[(c"x", &x)],
                    &[(c"output", target)],
                    Some([heads * 32, 1, 1]),
                    Some([32, 1, 1]),
                )
            }?;
            values.insert(
                output,
                result.into_iter().next().expect("one normalized output"),
            );
            continue;
        }
        if subgroup
            && node.is_default_domain()
            && node.op_type == "Transpose"
            && let [Some(permuted)] = node.outputs()
            && !graph.outputs().contains(permuted)
            && let [(reshape, 0)] = graph.uses(*permuted).as_slice()
            && let [Some(flattened)] = graph.node(*reshape).outputs()
            && !graph.outputs().contains(flattened)
            && let Some((source, [groups, channels, width])) = packed_head_view(graph, *flattened)
            && let consumers = graph.uses(*flattened)
            && !consumers.is_empty()
        {
            let recurrent_value = consumers.iter().all(|&(consumer, slot)| {
                let node = graph.node(consumer);
                slot == 2
                    && node.is_default_domain()
                    && node.op_type == "LinearAttention"
                    && node.overload.is_empty()
                    && !node.has_runtime_artifact()
                    && crate::linear_attention::Spec::parse(
                        node,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_ok_and(|spec| spec.admits_value_head_view(groups, channels))
            });
            let packed_projection = consumers.iter().all(|&(consumer, slot)| {
                let projection = graph.node(consumer);
                slot == 0
                    && crate::packed_matmul::accepts_graph(projection)
                    && matches!(projection.inputs(), [Some(_), Some(weights)]
                        if graph.value(*weights).dtype() == DataType::Uint8)
                    && nxrt_ir::dequantize_packed::Metadata::from_node(projection)
                        .is_ok_and(|meta| meta.format() == nxrt_ir::dequantize_packed::Format::Q8_0)
            });
            if recurrent_value || packed_projection {
                let backing =
                    bind_value(graph, &mut builder, &mut values, source)?.storage_view()?;
                let heads = groups
                    .checked_mul(channels)
                    .ok_or_else(|| invalid("recurrent value head count exceeds Drift limits"))?;
                let flat = heads
                    .checked_mul(width)
                    .is_some_and(|words| backing.shape() == [1, 1, 1, words]);
                if recurrent_value && (flat || backing.shape() == [1, 1, heads, width]) {
                    recurrent_value_views.insert(*flattened, ([groups, channels, width], flat));
                    values.insert(
                        *flattened,
                        builder.reshape(&backing, tensor(graph, *flattened)?.shape())?,
                    );
                    skipped_views.insert(*reshape);
                    continue;
                }
                if packed_projection && backing.shape() == [1, 1, heads, width] {
                    projection_views.insert(*flattened, (backing, [groups, channels, width]));
                    skipped_views.insert(*reshape);
                    continue;
                }
            }
        }
        let opset = graph.effective_opset(node).unwrap_or(0);
        if let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs())
            && let Some(&(gate, [groups, channels])) = gate_views.get(output)
        {
            let value = bind_value(graph, &mut builder, &mut values, *input)?;
            let rows = i32::try_from(logical_shape(graph, gate)?[1])
                .map_err(|_| invalid("scalar gate rows exceed Drift limits"))?;
            let heads = groups
                .checked_mul(channels)
                .ok_or_else(|| invalid("scalar gate heads exceed Drift limits"))?;
            let [batch, height, width, depth] = value.storage_view()?.shape();
            if [batch, height, width, depth] == [1, 1, rows, heads]
                || (batch == 1
                    && height == rows
                    && depth > 1
                    && width.checked_mul(depth) == Some(heads))
            {
                values.insert(
                    *output,
                    builder.reshape(&value, tensor(graph, *output)?.shape())?,
                );
                gate_transposes.insert(gate, [groups, channels]);
                continue;
            }
        }
        if let Some((input, expanded, elide)) = scatter_index_expand(graph, node, opset) {
            broadcast_indices.insert(expanded, input);
            if elide {
                continue;
            }
        }
        if crate::causal_conv::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let spec = crate::causal_conv::Spec::parse(node, opset)
                .map_err(|error| unsupported(node, error))?;
            if node
                .input_values()
                .chain(node.output_values())
                .any(|id| graph.value(id).dtype() != DataType::Float32)
            {
                return Err(unsupported(
                    node,
                    "whole-graph convolution requires FP32 ports",
                ));
            }
            if let Some(TokenMajorConv {
                src: src_val,
                out: out_val,
                valid_present: valid_pair,
            }) = token_major_convs.remove(&id)
            {
                let src = bind_value(graph, &mut builder, &mut values, src_val)?;
                let weight = bind_value(
                    graph,
                    &mut builder,
                    &mut values,
                    node.inputs()[1].expect("conv weight"),
                )?;
                let bias = node
                    .inputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .map(|vid| bind_value(graph, &mut builder, &mut values, vid))
                    .transpose()?;
                let past = node
                    .inputs()
                    .get(3)
                    .copied()
                    .flatten()
                    .map(|vid| bind_value(graph, &mut builder, &mut values, vid))
                    .transpose()?;
                let valid_tokens_val = valid_pair
                    .map(|(vt_id, _)| bind_value(graph, &mut builder, &mut values, vt_id))
                    .transpose()?;
                let shapes = node
                    .inputs()
                    .iter()
                    .map(|slot| {
                        slot.map(|vid| logical_shape(graph, vid))
                            .transpose()
                            .map(Option::unwrap_or_default)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut results = spec
                    .emit_graph_token_major(
                        &mut builder,
                        &src,
                        &weight,
                        bias.as_ref(),
                        past.as_ref(),
                        valid_tokens_val.as_ref(),
                        &shapes,
                    )
                    .map_err(|error| unsupported(node, error))?
                    .into_iter();
                values.insert(out_val, results.next().expect("token-major conv output"));
                if let Some(present_val) = results.next() {
                    if let Some((_, present_target)) = valid_pair {
                        let target_shape =
                            if let Some(layout) = recurrent_layouts.get(&present_target) {
                                layout.shape()
                            } else {
                                tensor(graph, present_target)?.shape()
                            };
                        values.insert(present_target, builder.reshape(&present_val, target_shape)?);
                    } else if let Some(Some(present_id)) = node.outputs().get(1) {
                        values.insert(*present_id, present_val);
                    }
                }
                continue;
            }
            let prefix = conv_prefixes.remove(&id);
            let inputs = node
                .inputs()
                .iter()
                .enumerate()
                .map(|(index, slot)| {
                    if index == 0
                        && let Some(backing) = &prefix
                    {
                        return Ok(Some(backing.clone()));
                    }
                    slot.map(|id| bind_value(graph, &mut builder, &mut values, id))
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let shapes = node
                .inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(Option::unwrap_or_default)
                })
                .collect::<Result<Vec<_>>>()?;
            let parts = if device_info.max_buffer_arguments >= 8 {
                node.outputs()
                    .first()
                    .copied()
                    .flatten()
                    .and_then(|output| conv_channel_parts(graph, output))
            } else {
                None
            };
            let part_views = parts.map(|(_, slots)| {
                slots.map(|(_, part, width)| {
                    conv_part_reshape(graph, part, width).filter(|&(_, output, _)| {
                        l2_normalizations.values().any(|&input| input == output)
                    })
                })
            });
            let part_layouts = parts.zip(part_views).map(|((_, slots), views)| {
                std::array::from_fn(|i| views[i].map_or([1, slots[i].2], |(_, _, layout)| layout))
            });
            let part_norm = part_views.and_then(|[q, k, _]| {
                let (_, q, [_, q_width]) = q?;
                let (_, k, [_, k_width]) = k?;
                let width = crate::causal_conv::NORMALIZATION_HEAD_WIDTH;
                if q_width == width && k_width == width {
                    conv_norm_pairs.get(&[q, k]).copied()
                } else {
                    None
                }
            });
            let mut results = spec
                .emit_graph(
                    &mut builder,
                    &inputs,
                    &shapes,
                    part_layouts,
                    prefix.is_some(),
                    part_norm.map(|(epsilon, _)| epsilon),
                )
                .map_err(|error| unsupported(node, error))?
                .into_iter();
            let mut outputs = node.output_values();
            if let Some(((transpose, parts), views)) = parts.zip(part_views) {
                skipped_views.insert(transpose);
                outputs.next();
                for (index, ((slice, mut value, _), view)) in
                    parts.into_iter().zip(views).enumerate()
                {
                    skipped_views.insert(slice);
                    if let Some((reshape, output, _)) = view {
                        skipped_views.insert(reshape);
                        value = output;
                    }
                    let mut result = results.next().expect("three convolution channel outputs");
                    if let Some(output) =
                        part_norm.and_then(|(_, outputs)| outputs.get(index).copied())
                    {
                        value = output;
                        result = builder.reshape(&result, tensor(graph, output)?.shape())?;
                    }
                    values.insert(value, result);
                }
            }
            for (id, value) in outputs.zip(results) {
                if value.shape() != tensor(graph, id)?.shape() {
                    return Err(unsupported(
                        node,
                        "convolution output shape differs from its declaration",
                    ));
                }
                let value = if let Some(layout) = recurrent_layouts.get(&id) {
                    builder.reshape(&value, layout.shape())?
                } else {
                    value
                };
                values.insert(id, value);
            }
            continue;
        }
        if crate::linear_attention::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let spec = crate::linear_attention::Spec::parse(node, opset)
                .map_err(|error| unsupported(node, error))?;
            if !recurrence_ports_have_dtype(graph, node, |dtype| dtype == DataType::Float32) {
                return Err(unsupported(
                    node,
                    "whole-graph recurrence requires FP32 ports",
                ));
            }
            let conv_la_fusion = fused_conv_la.remove(&id);
            if conv_la_fusion.is_none()
                && let Some(&[(q, q_epsilon, q_out), (k, k_epsilon, k_out)]) =
                    paired_recurrent_l2.get(&node.id())
                && !values.contains_key(&q_out)
                && !values.contains_key(&k_out)
            {
                let target = tensor(graph, q)?;
                let q = bind_value(graph, &mut builder, &mut values, q)?;
                let k = bind_value(graph, &mut builder, &mut values, k)?;
                let heads = target.shape()[2] as u32;
                let shader = paired_l2_normalize(q_epsilon, k_epsilon);
                // SAFETY: each 32-thread group reads one complete head and
                // writes to disjoint channel slices of exactly one port.
                let outputs = unsafe {
                    builder.shader(
                        &shader,
                        &[(c"q", &q), (c"k", &k)],
                        &[(c"q_out", target), (c"k_out", target)],
                        Some([heads * 32, 1, 2]),
                        Some([32, 1, 1]),
                    )
                }?;
                for (output, normalized) in [q_out, k_out].into_iter().zip(outputs) {
                    let logical = tensor(graph, output)?.shape();
                    values.insert(output, builder.reshape(&normalized, logical)?);
                }
            }
            let fused_plan = fused_recurrent_gates.remove(&id);
            let valid_plan = la_valid_tokens.remove(&id);
            let resolved_slot = |slot: usize, slot_id: Option<ValueId>| -> Option<ValueId> {
                match (slot, &fused_plan, valid_plan) {
                    (4, Some(plan), _) if plan.decay_source.is_some() => plan.decay_source,
                    (5, Some(plan), _) if plan.beta_source.is_some() => plan.beta_source,
                    (4, _, Some((_, d_inner, _))) => Some(d_inner),
                    (5, _, Some((_, _, b_inner))) => Some(b_inner),
                    _ => slot_id,
                }
            };
            let inputs = node
                .inputs()
                .iter()
                .enumerate()
                .map(|(slot, slot_id)| {
                    if conv_la_fusion.is_some() && slot < 3 {
                        return Ok(None);
                    }
                    resolved_slot(slot, *slot_id)
                        .map(|id| bind_value(graph, &mut builder, &mut values, id))
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let valid_tokens_val = valid_plan
                .map(|(vt_id, _, _)| bind_value(graph, &mut builder, &mut values, vt_id))
                .transpose()?;
            let shapes = node
                .inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(Option::unwrap_or_default)
                })
                .collect::<Result<Vec<_>>>()?;
            let outputs = node
                .output_values()
                .map(|id| {
                    let wire = match recurrent_layouts.get(&id) {
                        Some(wire) => *wire,
                        None => tensor(graph, id)?,
                    };
                    Ok((logical_shape(graph, id)?, wire))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut transposes = [4, 5].map(|slot| {
                resolved_slot(slot, node.inputs().get(slot).copied().flatten())
                    .and_then(|id| gate_transposes.get(&id))
                    .copied()
            });
            let fused_gates = if let Some(plan) = fused_plan {
                if let Some(t) = plan.decay_transpose {
                    transposes[0] = Some(t);
                }
                if let Some(t) = plan.beta_transpose {
                    transposes[1] = Some(t);
                }
                let decay_softplus = plan
                    .decay_params
                    .map(|(dt, mult)| {
                        Ok::<_, nxrt_ep_api::EpError>((
                            bind_value(graph, &mut builder, &mut values, dt)?,
                            bind_value(graph, &mut builder, &mut values, mult)?,
                        ))
                    })
                    .transpose()?;
                Some(crate::linear_attention::FusedRecurrentGates {
                    decay_softplus,
                    beta_sigmoid: plan.beta_sigmoid,
                    gate_offsets: [plan.decay_offset, plan.beta_offset],
                })
            } else {
                None
            };
            let la_rms_fusion = fused_la_gated_rms.remove(&id);
            let fused_gated_rms = if let Some(ref fusion) = la_rms_fusion {
                let norm = graph.node(fusion.norm);
                let gn_shape = logical_shape(graph, fusion.input)?;
                let rms_spec = crate::layer_normalization::Spec::rms(
                    norm,
                    graph.effective_opset(norm).unwrap_or(0),
                    gn_shape.len(),
                )
                .expect("matched RMSNormalization");
                let scale_val = bind_value(graph, &mut builder, &mut values, fusion.scale)?;
                let width = *gn_shape.last().unwrap() as i32;
                let slices = width / 4;
                let scale_wire = builder.reshape(&scale_val, [1, 1, 1, width])?;
                let gate_val = bind_value(graph, &mut builder, &mut values, fusion.gate)?;
                let (gate_port, gate_read) = if let Some([groups, channels, w]) = fusion.permuted {
                    let heads = groups * channels;
                    let layout = [1, 1, heads, w];
                    let gate_sv = gate_val.storage_view()?;
                    let slice_off = fusion.gate_slice_offset;
                    let (gp, read) = match gate_sv.shape() {
                        [1, 1, 1, words]
                            if heads
                                .checked_mul(w)
                                .and_then(|n| slice_off.checked_mul(4)?.checked_add(n))
                                .is_some_and(|end| end <= words) =>
                        {
                            let expr = if slice_off == 0 {
                                format!("args.rms_gate.Read(0, 0, source_head * {slices} + slice)")
                            } else {
                                format!(
                                    "args.rms_gate.Read(0, 0, {slice_off} + source_head * {slices} + slice)"
                                )
                            };
                            (gate_sv, expr)
                        }
                        [1, h, ww, c] if slice_off == 0 && [h, ww, c] == [groups, channels, w] => (
                            gate_sv,
                            format!(
                                "args.rms_gate.Read(source_head % {channels}, source_head / {channels}, slice)"
                            ),
                        ),
                        _ => (
                            builder.reshape(&gate_sv, layout)?,
                            "args.rms_gate.Read(source_head, 0, slice)".to_owned(),
                        ),
                    };
                    (
                        gp,
                        format!(
                            "int source_head = (head % {groups}) * {channels} + head / {groups}; float4 gate = {read};"
                        ),
                    )
                } else {
                    let gn_t = tensor(graph, fusion.input)?;
                    let gp = builder.reshape(&gate_val, gn_t.shape())?;
                    (
                        gp,
                        "float4 gate = args.rms_gate.Read(head, token_row, slice);".to_owned(),
                    )
                };
                Some(crate::linear_attention::FusedGatedRms {
                    scale: scale_wire,
                    gate: gate_port,
                    gate_read,
                    epsilon: rms_spec.epsilon_value(),
                })
            } else {
                None
            };
            let fused_conv = if let Some(ref cf) = conv_la_fusion {
                let conv_x = if let Some(backing) = conv_prefixes.remove(&cf.conv_id) {
                    backing
                } else {
                    let raw = bind_value(graph, &mut builder, &mut values, cf.conv_x)?;
                    builder.reshape(&raw, [1, 1, 1, cf.channels])?
                };
                let raw_w = bind_value(graph, &mut builder, &mut values, cf.conv_w)?;
                let stored_w = raw_w.storage_view()?;
                let channel_weights = stored_w.shape() == [1, 1, cf.channels, 4];
                let conv_w = if channel_weights {
                    stored_w
                } else {
                    builder.reshape(&raw_w, [1, 1, 1, cf.channels * 4])?
                };
                let raw_past = bind_value(graph, &mut builder, &mut values, cf.conv_past)?;
                let conv_past = builder.reshape(&raw_past, [1, 1, 1, cf.channels * 3])?;
                Some(crate::linear_attention::FusedConv {
                    x: conv_x,
                    w: conv_w,
                    past: conv_past,
                    channel_weights,
                    q_eps_bits: cf.q_eps_bits,
                    k_eps_bits: cf.k_eps_bits,
                })
            } else {
                None
            };
            let value_view = if let Some(ref cf) = conv_la_fusion {
                cf.value_view
            } else {
                node.inputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .and_then(|id| recurrent_value_views.get(&id))
                    .copied()
            };
            let mut results = spec
                .emit_graph(
                    &mut builder,
                    &inputs,
                    &shapes,
                    &outputs,
                    transposes,
                    value_view,
                    fused_gates,
                    fused_gated_rms,
                    fused_conv,
                    valid_tokens_val.as_ref(),
                    subgroup,
                )
                .map_err(|error| unsupported(node, error))?;
            if let Some(cf) = conv_la_fusion {
                let conv_present_val = results.pop().expect("fused conv present output");
                let target_shape = if let Some(layout) = recurrent_layouts.get(&cf.conv_present) {
                    layout.shape()
                } else {
                    tensor(graph, cf.conv_present)?.shape()
                };
                let reshaped = builder.reshape(&conv_present_val, target_shape)?;
                values.insert(cf.conv_present, reshaped);
            }
            if let Some(fusion) = la_rms_fusion {
                let mut iter = node.output_values().zip(results);
                if let Some((out0_id, out0_val)) = iter.next() {
                    let target_shape = tensor(graph, fusion.output)?.shape();
                    let reshaped = builder.reshape(&out0_val, target_shape)?;
                    values.insert(fusion.output, reshaped);
                    values.insert(out0_id, out0_val);
                }
                values.extend(iter);
            } else {
                values.extend(node.output_values().zip(results));
            }
            continue;
        }
        if let Some(attention) =
            crate::attention::AttentionSpec::parse(node, graph.effective_opset(node).unwrap_or(0))
        {
            let shapes = node
                .inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(|shape| shape.unwrap_or_default())
                })
                .collect::<Result<Vec<_>>>()?;
            let sparse_source = sparse_attention_indices.remove(&id);
            let inputs = node
                .inputs()
                .iter()
                .zip(&shapes)
                .enumerate()
                .map(|(idx, (slot, shape))| {
                    if idx == 3 && sparse_source.is_some() {
                        return Ok(None);
                    }
                    let empty_cache = shape.contains(&0);
                    slot.filter(|_| !empty_cache)
                        .map(|id| {
                            let input = packed_cache_casts.get(&id).copied().unwrap_or(id);
                            bind_value(graph, &mut builder, &mut values, input)
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let bool_mask = node
                .inputs()
                .get(3)
                .copied()
                .flatten()
                .is_some_and(|id| graph.value(id).dtype() == DataType::Bool);
            if node.inputs().iter().enumerate().any(|(slot, id)| {
                id.is_some_and(|id| {
                    graph.value(id).dtype() != DataType::Float32 && !(slot == 3 && bool_mask)
                })
            }) || node
                .output_values()
                .any(|id| graph.value(id).dtype() != DataType::Float32)
            {
                return Err(unsupported(
                    node,
                    "whole-graph Attention requires FP32 input and cache, with an optional FP32 bias or BOOL mask",
                ));
            }
            let flat_caches = [1, 2].map(|slot| {
                let id = node.inputs().get(slot).copied().flatten()?;
                if let Some(&src) = packed_cache_casts.get(&id) {
                    match graph.value(src).dtype() {
                        DataType::Float8E4M3FN => Some(crate::attention::FlatCache::PackedF8E4M3),
                        _ => Some(crate::attention::FlatCache::PackedF16),
                    }
                } else {
                    flat_cache_layouts
                        .contains_key(&id)
                        .then_some(crate::attention::FlatCache::Float32)
                }
            });
            let results = if let Some((src_indices_id, width)) = sparse_source {
                let src_indices = bind_value(graph, &mut builder, &mut values, src_indices_id)?;
                let (unique_keys, counts) =
                    super::visibility::emit_compact_indices(&mut builder, &src_indices, width)?;
                attention
                    .emit_graph_sparse_indexed(
                        &mut builder,
                        &inputs,
                        &shapes,
                        flat_caches,
                        unique_keys,
                        counts,
                    )
                    .map_err(|error| unsupported(node, error))?
            } else {
                // Small masks are cheaper to scan without a separate shared pass.
                let limit = if bool_mask
                    && let Some(mask) = node.inputs().get(3).copied().flatten()
                    && let [1, 1, 1, keys] = *shapes[3].as_slice()
                    && (1024..=1_048_576).contains(&keys)
                    && (graph.uses(mask).len() > 1
                        || (parallel_mask_bounds
                            && keys.is_multiple_of(4)
                            && (1025..=1_048_576).contains(&keys)))
                    && matches!(shapes[0].as_slice(), [1, _, 1, _])
                    && matches!(shapes[1].as_slice(), [1, _, width, _] if *width == keys)
                    && node.inputs().get(4).is_none_or(Option::is_none)
                {
                    let limit = match shared_mask_bounds.entry(mask) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let fused_limit = graph
                                .value(mask)
                                .producer()
                                .map(|id| graph.node(id))
                                .filter(|node| {
                                    node.is_default_domain() && node.op_type == "Unsqueeze"
                                })
                                .and_then(|view| view.inputs().first().copied().flatten())
                                .and_then(|source| visibility_bounds.get(&source))
                                .cloned();
                            let limit = if let Some(limit) = fused_limit {
                                limit
                            } else {
                                let mask = inputs[3].as_ref().expect("boolean mask input");
                                crate::attention::mask_bound(
                                    &mut builder,
                                    mask,
                                    parallel_mask_bounds
                                        && (1025..=bounded_decode_keys).contains(&keys),
                                )?
                            };
                            entry.insert(limit)
                        }
                    };
                    Some(limit.clone())
                } else {
                    None
                };
                attention
                    .emit_graph(
                        &mut builder,
                        &inputs,
                        &shapes,
                        bool_mask,
                        flat_caches,
                        limit,
                        bounded_decode_keys as i32,
                        subgroup,
                    )
                    .map_err(|error| unsupported(node, error))?
            };
            for (output, result) in node.output_values().zip(results) {
                if result.shape() != tensor(graph, output)?.shape() {
                    return Err(unsupported(
                        node,
                        "Attention output shape differs from its declaration",
                    ));
                }
                values.insert(output, result);
            }
            continue;
        }
        if node.is_default_domain()
            && node.op_type == "Range"
            && opset >= 11
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && node.attributes.is_empty()
            && let ([Some(start), Some(limit), Some(delta)], [Some(output)]) =
                (node.inputs(), node.outputs())
            && [*start, *limit, *delta, *output]
                .into_iter()
                .all(|value| graph.value(value).dtype() == DataType::Int64)
            && [*start, *limit, *delta]
                .into_iter()
                .all(|value| logical_shape(graph, value).is_ok_and(|shape| shape.is_empty()))
            && constant_i64_tensor(graph, node, 2, 0).is_ok_and(|delta| delta == [1])
            && let [count] = logical_shape(graph, *output)?.as_slice()
            && let Ok(count) = i32::try_from(*count)
            && (1..=(i32::MAX - 3) / 2).contains(&count)
        {
            let start = bind_value(graph, &mut builder, &mut values, *start)?;
            let limit = bind_value(graph, &mut builder, &mut values, *limit)?;
            let target = tensor(graph, *output)?;
            let (value, status) =
                crate::range::emit_unit_i64_graph(&mut builder, &start, &limit, target, count)
                    .map_err(|error| unsupported(node, error))?;
            values.insert(*output, value);
            failed.push(status);
            continue;
        }
        if node.is_default_domain()
            && node.op_type == "TopK"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let [Some(scores), ..] = node.inputs() else {
                return Err(unsupported(node, "TopK requires scores"));
            };
            let [Some(selected), Some(indices)] = node.outputs() else {
                return Err(unsupported(
                    node,
                    "TopK requires values and indices outputs",
                ));
            };
            let shape = logical_shape(graph, *scores)?;
            let spec = crate::top_k::TopK::parse(
                node,
                graph.effective_opset(node).unwrap_or(0),
                shape.len(),
            )
            .ok_or_else(|| unsupported(node, "invalid TopK signature"))?;
            let expected = logical_shape(graph, *selected)?;
            if logical_shape(graph, *indices)? != expected
                || graph.value(*scores).dtype() != DataType::Float32
                || graph.value(*selected).dtype() != DataType::Float32
                || graph.value(*indices).dtype() != DataType::Int64
            {
                return Err(unsupported(
                    node,
                    "whole-graph TopK requires FP32 scores, FP32 values and matched INT64 indices",
                ));
            }
            let k = if node.inputs().len() == 2 {
                let [k] = constant_i64(graph, node, 1)?
                    .as_slice()
                    .try_into()
                    .map_err(|_| unsupported(node, "TopK K must contain one element"))?;
                Some(k)
            } else {
                None
            };
            let constant_tail_start = constant_pad_tail(graph, *scores, &shape);
            let scores = bind_value(graph, &mut builder, &mut values, *scores)?;
            let (selected_value, index_value) = spec
                .emit_graph(
                    &mut builder,
                    &scores,
                    &shape,
                    k,
                    &expected,
                    constant_tail_start,
                    subgroup,
                )
                .map_err(|error| unsupported(node, error))?;
            values.insert(*selected, selected_value);
            values.insert(*indices, index_value);
            // Record the actual compiled domain of locally produced indices.
            if constant_tail_start.is_none() {
                topk_index_limits.insert(*indices, scores.shape()[3] as usize);
            }
            continue;
        }
        if node.is_default_domain()
            && node.op_type == "Split"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && !node.outputs().is_empty()
        {
            emit_graph_split(graph, &mut builder, &mut values, node, opset)?;
            continue;
        }
        if node.is_default_domain()
            && node.op_type == "Pad"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let (Some(Some(input)), [Some(output)]) = (node.inputs().first(), node.outputs())
        {
            let shape = logical_shape(graph, *input)?;
            if shape.contains(&0) {
                if graph.value(*input).dtype() != DataType::Float32 {
                    return Err(unsupported(node, "empty Pad requires FP32 input"));
                }
                let result = emit_pad(graph, &mut builder, node, None, &shape, *output, opset)?;
                values.insert(*output, result);
                continue;
            }
        }
        if node.is_default_domain()
            && node.op_type == "ConstantOfShape"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(output)] = node.outputs()
        {
            let value = emit_static_fill(graph, &mut builder, node, *output)?;
            values.insert(*output, value);
            continue;
        }
        if let Some(&tail) = tail_layouts.concats.get(&id) {
            let suffix = node.inputs()[1].expect("matched tail concat suffix");
            let output = node.outputs()[0].expect("matched tail concat output");
            let first = bind_value(graph, &mut builder, &mut values, tail)?;
            let second = bind_value(graph, &mut builder, &mut values, suffix)?;
            let result = super::tail_state::concat(
                &mut builder,
                &first,
                &second,
                tensor(graph, tail)?,
                tensor(graph, output)?,
            )?;
            values.insert(output, result);
            continue;
        }
        let runtime_gather = node.is_default_domain()
            && node.op_type == "Gather"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && matches!(node.inputs(), [Some(data), Some(indices)]
                if matches!(
                    graph.value(*data).dtype(),
                    DataType::Float32
                        | DataType::Float16
                        | DataType::BFloat16
                        | DataType::Int64
                )
                    && graph.value(*indices).dtype() == DataType::Int64
                    && (matches!(
                        graph.value(*data).dtype(),
                        DataType::Float16 | DataType::BFloat16
                    ) || !graph.is_constant_initializer(*indices)
                        || !logical_shape(graph, *indices).is_ok_and(|shape| shape.is_empty())));
        let projection_view = node
            .inputs()
            .first()
            .copied()
            .flatten()
            .and_then(|id| projection_views.get(&id));
        let mut inputs = Vec::with_capacity(node.inputs().len());
        let operands = if (is_static_view(node) && !runtime_gather)
            || graph_reduction(graph, node).is_some()
            || is_graph_resize(graph, node)
        {
            // Slice, Reshape, Reduction, and Resize parameters are compiler facts, not GPU ports.
            &node.inputs()[..node.inputs().len().min(1)]
        } else {
            node.inputs()
        };
        let skip_in_place_data = matches!(
            node.outputs(),
            [Some(out_id)] if in_place_scatter_outputs.contains(out_id)
        );
        for (index, slot) in operands.iter().enumerate() {
            if index == 0 && skip_in_place_data {
                continue;
            }
            if index == 0
                && let Some((source, _)) = &projection_view
            {
                inputs.push(source.clone());
                continue;
            }
            if slot.is_none()
                && node.is_default_domain()
                && (node.op_type == "Clip"
                    || (node.op_type == "RotaryEmbedding" && index == 3)
                    || (matches!(
                        node.op_type.as_str(),
                        "TensorScatter" | "Conv" | "ConvTranspose"
                    ) && index == 2))
            {
                continue;
            }
            let id = slot.ok_or_else(|| unsupported(node, "missing input slot"))?;
            if index == 1
                && node.is_default_domain()
                && node.op_type == "TensorScatter"
                && logical_shape(graph, id).is_ok_and(|shape| shape.contains(&0))
            {
                // Zero-length TensorScatter updates leave `past_cache` unchanged
                // and have no GPU tensor backing to bind.
                continue;
            }
            let index_source = (index == 1 && reads_scatter_index(graph, node, id))
                .then(|| broadcast_indices.get(&id))
                .flatten();
            let id = index_source
                .or_else(|| packed_update_casts.get(&id))
                .or_else(|| {
                    (node.is_default_domain() && node.op_type == "Conv" && matches!(index, 1 | 2))
                        .then(|| half_conv_casts.get(&id))
                        .flatten()
                })
                .copied()
                .unwrap_or(id);
            if !chunked.contains_key(&id) {
                let mut value = bind_value(graph, &mut builder, &mut values, id)
                    .map_err(|error| unsupported(node, error))?;
                if node.op_type == "Transpose" && flat_cache_layouts.contains_key(&id) {
                    // The transpose can read the contiguous row storage directly.
                    value = builder.reshape(&value, tensor(graph, id)?.shape())?;
                }
                inputs.push(value);
            }
        }
        let [Some(output)] = node.outputs() else {
            return Err(unsupported(node, "expected one tensor output"));
        };
        let expected = match flat_cache_layouts.get(output) {
            Some(wire) => *wire,
            None => tensor(graph, *output)?,
        };
        let version = graph.effective_opset(node).unwrap_or(0);
        let checked = if crate::packed_codecs::is_dequantize_gather(node, version) {
            let [Some(bank), Some(indices)] = node.inputs() else {
                return Err(unsupported(
                    node,
                    "expected compressed rows and signed indices",
                ));
            };
            let bank_shape = logical_shape(graph, *bank)?;
            let index_shape = logical_shape(graph, *indices)?;
            let facts = [
                TensorMetadata::new(graph.value(*bank).dtype(), &bank_shape, true),
                TensorMetadata::new(graph.value(*indices).dtype(), &index_shape, true),
            ];
            let (packed, indices, first_row) = match (chunked.get(bank), inputs.as_slice()) {
                (Some((parts, first_row)), [indices]) => (parts.as_slice(), indices, *first_row),
                (None, [packed, indices]) => (std::slice::from_ref(packed), indices, None),
                _ => {
                    return Err(unsupported(
                        node,
                        "expected compressed row inputs and indices",
                    ));
                }
            };
            Some(
                crate::packed_codecs::emit_graph_gather(
                    &mut builder,
                    node,
                    packed,
                    indices,
                    chunk_limit,
                    first_row,
                    compact.get(bank),
                    &facts,
                    graph.value(*output).dtype(),
                    &logical_shape(graph, *output)?,
                    expected,
                )
                .map_err(|error| unsupported(node, error))?,
            )
        } else if crate::packed_grouped::accepts_graph(node) {
            if graph.value(*output).dtype() != DataType::Float32 {
                return Err(unsupported(node, "packed projection requires FLOAT output"));
            }
            let ids = node.input_values().collect::<Vec<_>>();
            let shapes = ids
                .iter()
                .map(|&id| logical_shape(graph, id))
                .collect::<Result<Vec<_>>>()?;
            let facts = ids
                .iter()
                .zip(&shapes)
                .map(|(&id, shape)| TensorMetadata::new(graph.value(id).dtype(), shape, true))
                .collect::<Vec<_>>();
            let shared_down_vals = fused_grouped_shared_downs
                .remove(&id)
                .map(|(sh, sh_k)| {
                    Ok::<_, nxrt_ep_api::EpError>((
                        bind_value(graph, &mut builder, &mut values, sh.activation)?,
                        bind_value(graph, &mut builder, &mut values, sh.weights)?,
                        bind_value(graph, &mut builder, &mut values, sh.gate_scalar)?,
                        sh_k,
                    ))
                })
                .transpose()?;
            let shared_down = shared_down_vals.as_ref().map(|(sx, sw, sg, sh_k)| {
                crate::packed_grouped::FusedSharedDown {
                    x: sx,
                    weights: sw,
                    gate_scalar: sg,
                    k: *sh_k,
                }
            });
            let (value, status) = crate::packed_grouped::emit_graph(
                &mut builder,
                node,
                &inputs,
                &facts,
                &logical_shape(graph, *output)?,
                expected,
                subgroup,
                ids.get(2).and_then(|id| topk_index_limits.get(id)).copied(),
                shared_down,
                None,
            )
            .map_err(|error| unsupported(node, error))?;
            failed.extend(status);
            values.insert(*output, value);
            continue;
        } else if runtime_gather
            && let [Some(data), Some(indices)] = node.inputs()
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            Some(
                crate::gather::emit_checked(
                    &mut builder,
                    node,
                    version,
                    &inputs,
                    &[
                        logical_shape(graph, *data)?,
                        logical_shape(graph, *indices)?,
                    ],
                    graph.value(*data).dtype(),
                    &logical_shape(graph, *output)?,
                    expected,
                )
                .map_err(|error| unsupported(node, error))?,
            )
        } else if crate::gather_elements::is_gather_elements(node, version)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(data), Some(indices)] = node.inputs()
            && matches!(
                graph.value(*data).dtype(),
                DataType::Float32 | DataType::Int64
            )
            && graph.value(*indices).dtype() == DataType::Int64
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            let shape = logical_shape(graph, *indices)?;
            if shape != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "GatherElements output shape differs from indices",
                ));
            }
            Some(
                crate::gather_elements::emit_checked(
                    &mut builder,
                    node,
                    &inputs,
                    &logical_shape(graph, *data)?,
                    &shape,
                    graph.value(*data).dtype(),
                    expected,
                )
                .map_err(|error| unsupported(node, error))?,
            )
        } else if crate::scatter::is_scatter_elements(node, version)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(data), Some(indices), Some(updates)] = node.inputs()
            && matches!(
                graph.value(*data).dtype(),
                DataType::Float32
                    | DataType::Float16
                    | DataType::BFloat16
                    | DataType::Float8E4M3FN
                    | DataType::Int64
            )
            && graph.value(*indices).dtype() == DataType::Int64
            && graph.value(*updates).dtype() == graph.value(*data).dtype()
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            let shape = logical_shape(graph, *data)?;
            if shape != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "ScatterElements output shape differs from data",
                ));
            }
            let update_shape = logical_shape(graph, *updates)?;
            if logical_shape(graph, *indices)? != update_shape {
                return Err(unsupported(
                    node,
                    "ScatterElements indices must match updates",
                ));
            }
            let index_source = broadcast_indices.get(indices).copied().unwrap_or(*indices);
            let axis = crate::scatter::elements_axis(node, shape.len())
                .ok_or_else(|| unsupported(node, "invalid ScatterElements axis"))?;
            // Equal index sources, geometry and axes encounter the same
            // invalid indices even when the updates and data values differ.
            let report_invalid = checked_scatter_indices.insert((
                index_source,
                axis,
                shape.clone(),
                update_shape.clone(),
            ));
            let (value, status) = if in_place_scatter_outputs.contains(output) {
                crate::scatter::emit_checked_in_place(
                    &mut builder,
                    node,
                    version,
                    &inputs[0],
                    &inputs[1],
                    &[shape, logical_shape(graph, index_source)?, update_shape],
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    packed_update_casts.contains_key(updates),
                )
            } else {
                crate::scatter::emit_checked(
                    &mut builder,
                    node,
                    version,
                    &inputs,
                    &[shape, logical_shape(graph, index_source)?, update_shape],
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    packed_update_casts.contains_key(updates),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            if let Some(status) = status {
                Some((value, status))
            } else {
                values.insert(*output, value);
                continue;
            }
        } else if crate::scatter::is_tensor_scatter(node, version)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(data), Some(updates)] | [Some(data), Some(updates), _] = node.inputs()
            && matches!(
                graph.value(*data).dtype(),
                DataType::Float32
                    | DataType::Float16
                    | DataType::BFloat16
                    | DataType::Float8E4M3FN
                    | DataType::Int64
            )
            && graph.value(*updates).dtype() == graph.value(*data).dtype()
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            let write_indices_id = node.inputs().get(2).copied().flatten();
            if write_indices_id.is_some_and(|idx| graph.value(idx).dtype() != DataType::Int64) {
                return Err(unsupported(
                    node,
                    "TensorScatter write_indices must be INT64",
                ));
            }
            let shape = logical_shape(graph, *data)?;
            if shape != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "TensorScatter output shape differs from past_cache",
                ));
            }
            let update_shape = logical_shape(graph, *updates)?;
            if update_shape.len() != shape.len() {
                return Err(unsupported(
                    node,
                    "TensorScatter update rank must match past_cache rank",
                ));
            }
            let index_shape = write_indices_id
                .map(|idx| logical_shape(graph, idx))
                .transpose()?;
            let (axis, circular) = crate::scatter::tensor_scatter_axis_mode(node, shape.len())
                .ok_or_else(|| unsupported(node, "invalid TensorScatter axis or mode"))?;
            if update_shape[axis] == 0 {
                if shape
                    .iter()
                    .zip(&update_shape)
                    .enumerate()
                    .any(|(d, (a, b))| d != axis && a != b)
                    || index_shape.as_deref().is_some_and(|idx| idx != [shape[0]])
                {
                    return Err(unsupported(
                        node,
                        "TensorScatter zero-length update shape or write_indices mismatch",
                    ));
                }
                values.insert(*output, inputs[0].clone());
                continue;
            }
            let report_invalid = write_indices_id.is_some_and(|idx| {
                checked_tensor_scatter_indices.insert((
                    idx,
                    TensorScatterBounds {
                        capacity: shape[axis],
                        sequence: update_shape[axis],
                        circular,
                    },
                ))
            });
            let (value, status) = if in_place_scatter_outputs.contains(output) {
                let upd_val = &inputs[0];
                let idx_val = write_indices_id.map(|_| &inputs[1]);
                crate::scatter::emit_tensor_scatter_checked_in_place(
                    &mut builder,
                    node,
                    upd_val,
                    idx_val,
                    &shape,
                    &update_shape,
                    index_shape.as_deref(),
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    packed_update_casts.contains_key(updates),
                )
            } else {
                let data_val = &inputs[0];
                let upd_val = &inputs[1];
                let idx_val = write_indices_id.map(|_| &inputs[2]);
                crate::scatter::emit_tensor_scatter_checked(
                    &mut builder,
                    node,
                    data_val,
                    upd_val,
                    idx_val,
                    &shape,
                    &update_shape,
                    index_shape.as_deref(),
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    packed_update_casts.contains_key(updates),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            if let Some(status) = status {
                Some((value, status))
            } else {
                values.insert(*output, value);
                continue;
            }
        } else {
            None
        };
        let result = if let Some((value, status)) = checked {
            failed.push(status);
            value
        } else {
            emit(
                graph,
                &mut builder,
                node,
                &inputs,
                *output,
                subgroup,
                projection_view.map(|(_, layout)| *layout),
            )?
        };
        if result.shape() != expected.shape() {
            return Err(unsupported(
                node,
                format!(
                    "Drift inferred {:?}, graph declares {:?}",
                    result.shape(),
                    expected.shape()
                ),
            ));
        }
        values.insert(*output, result);
    }
    let mut outputs = graph
        .outputs()
        .iter()
        .map(|&id| {
            let value = bind_value(graph, &mut builder, &mut values, id)?;
            if let Some(wire) = tail_layouts.outputs.get(&id) {
                return builder.reshape(&value, wire.shape());
            }
            Ok(value)
        })
        .collect::<Result<Vec<_>>>()?;
    let index_status = GraphIndexStatus {
        checked: !failed.is_empty(),
        tensor_scatter_inputs: checked_tensor_scatter_indices
            .into_iter()
            .filter_map(|(value, bounds)| {
                graph
                    .inputs()
                    .iter()
                    .position(|&input| input == value)
                    .map(|slot| (slot, bounds))
            })
            .collect(),
    };
    outputs.extend(combine_index_status(
        &mut builder,
        failed,
        device_info.max_buffer_arguments,
    )?);
    let compile_started = graph_timer();
    let executable = builder.compile(&outputs)?;
    let resident_initializers = graph
        .initializers()
        .iter()
        .filter(|(id, weight)| {
            matches!(weight, WeightRef::Inline(_))
                && !graph.inputs().contains(id)
                && values.contains_key(id)
        })
        .count();
    crate::region::record_compiled_region(operations, resident_initializers);
    if let Some((started, compile_started)) = started.zip(compile_started) {
        eprintln!(
            "drift-graph-compile nodes={} inputs={} outputs={} lower_ms={:.3} compile_ms={:.3}",
            graph.nodes().len(),
            bindings.len(),
            outputs.len(),
            (compile_started - started).as_secs_f64() * 1000.0,
            compile_started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok((executable, index_status, bindings, row_bindings))
}

fn bind_value(
    graph: &Graph,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    id: ValueId,
) -> Result<Value> {
    if let Some(value) = values.get(&id) {
        return Ok(value.clone());
    }
    let Some(WeightRef::Inline(data)) = graph
        .initializers()
        .get(&id)
        .filter(|_| graph.is_constant_initializer(id))
    else {
        let value = graph.value(id);
        let source = match (value.producer(), graph.initializers().get(&id)) {
            (Some(producer), _) => format!(
                "produced by {producer:?} ({})",
                graph.node(producer).op_type
            ),
            (None, Some(WeightRef::External { .. })) => {
                "external initializer needs a mapped input".into()
            }
            (None, Some(WeightRef::Unresolved { .. })) => "initializer has no bound payload".into(),
            (None, Some(WeightRef::Inline(_))) => {
                "initializer is an overridable graph input".into()
            }
            (None, None) if graph.inputs().contains(&id) => {
                "graph input has no Drift storage".into()
            }
            (None, None) => "no producer or initializer".into(),
        };
        return Err(invalid(format!(
            "whole-graph value {id:?} {:?} {:?} {:?} has no bound Drift value: {source}",
            value.name,
            value.dtype(),
            value.tensor_shape(),
        )));
    };
    let descriptor = tensor(graph, id)?;
    let value = if data.dtype == DataType::Bool {
        let words: Vec<_> = data
            .data
            .iter()
            .flat_map(|&byte| i32::from(byte != 0).to_le_bytes())
            .collect();
        builder.constant(descriptor, &words)?
    } else if has_half_word_padding(data.dtype, data.data.len())
        && data.checked_expected_bytes() == Some(data.data.len())
        && descriptor.bytes == data.data.len() + 2
    {
        let mut words = data.data.to_vec();
        words.extend([0, 0]);
        builder.constant(descriptor, &words)?
    } else {
        builder.constant(descriptor, &data.data)?
    };
    values.insert(id, value.clone());
    Ok(value)
}

fn shape_dependencies(graph: &Graph, value: ValueId) -> String {
    use std::collections::{HashSet, VecDeque};
    use std::fmt::Write;

    let mut pending = VecDeque::from([value]);
    let mut seen = HashSet::new();
    let mut detail = String::new();
    while let Some(id) = pending.pop_front() {
        if seen.len() >= 16 {
            break;
        }
        if !seen.insert(id) {
            continue;
        }
        let value = graph.value(id);
        let producer = value.producer().map(|id| graph.node(id));
        let source = match producer {
            Some(node) => {
                pending.extend(node.input_values());
                format!("{} {:?}", node.op_type, node.id())
            }
            None if graph.is_initializer(id) => "initializer".into(),
            None if graph.inputs().contains(&id) => "boundary input".into(),
            None => "unbound".into(),
        };
        let _ = write!(
            detail,
            "; {id:?} {:?} {:?} from {source}",
            value.name,
            value.tensor_shape()
        );
    }
    detail
}

pub(super) fn logical_shape(graph: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let value = graph.value(id);
    value
        .tensor_shape()
        .and_then(|shape| as_static_shape(shape))
        .ok_or_else(|| {
            let producer = value.producer().map(|id| (id, graph.node(id).op_type.as_str()));
            invalid(format!(
                "whole-graph value {id:?} {:?} with shape {:?} from {producer:?} needs concrete extents before compilation; shape dependencies{}",
                value.name, value.tensor_shape(), shape_dependencies(graph, id)
            ))
        })
}

fn retained_axes(shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| (shape.len() <= 4 || extent != 1).then_some(axis))
        .collect()
}

fn wire_shape(shape: &[usize]) -> Option<[i32; 4]> {
    if shape.len() <= 4 {
        return crate::bhwc(shape);
    }
    let mut compact: Vec<_> = shape
        .iter()
        .copied()
        .filter(|&extent| extent != 1)
        .collect();
    while compact.len() > 4 {
        let leading = compact.remove(0);
        compact[0] = leading.checked_mul(compact[0])?;
    }
    crate::bhwc(&compact)
}

fn aligned_wire(shape: &[usize], output: &[usize]) -> Option<[i32; 4]> {
    let leading = output.len().checked_sub(shape.len())?;
    let kept: Vec<_> = retained_axes(output)
        .into_iter()
        .map(|axis| axis.checked_sub(leading).map_or(1, |axis| shape[axis]))
        .collect();
    crate::bhwc(&kept)
}

pub(super) fn tensor(graph: &Graph, id: ValueId) -> Result<Tensor> {
    let shape = logical_shape(graph, id)?;
    match graph.value(id).dtype() {
        DataType::Float32 => {
            let shape = wire_shape(&shape).ok_or_else(|| {
                invalid(format!(
                    "whole-graph value {id:?} {:?} shape {shape:?} exceeds positive BHWC limits",
                    graph.value(id).name
                ))
            })?;
            Tensor::new(shape, Scalar::F32)
        }
        DataType::Bool => {
            let shape = crate::bhwc(&shape)
                .ok_or_else(|| invalid(format!("BOOL value {id:?} exceeds BHWC limits")))?;
            Tensor::new(shape, Scalar::I32)
        }
        DataType::Int64 if cfg!(target_endian = "little") => {
            let mut wire = crate::bhwc(&shape)
                .ok_or_else(|| invalid(format!("INT64 value {id:?} exceeds BHWC limits")))?;
            wire[3] = wire[3].checked_mul(2).ok_or_else(|| {
                invalid(format!("INT64 value {id:?} exceeds paired word capacity"))
            })?;
            Tensor::new(wire, Scalar::I32)
        }
        DataType::BFloat16 | DataType::Float16 if cfg!(target_endian = "little") => {
            let words = nxrt_ir::checked_numel(&shape)
                .map(|elements| elements.div_ceil(2))
                .and_then(|words| crate::bhwc(&[words]))
                .ok_or_else(|| {
                    invalid(format!(
                        "half-weight value {id:?} exceeds packed GPU word capacity"
                    ))
                })?;
            Tensor::new(words, Scalar::I32)
        }
        DataType::Float8E4M3FN if cfg!(target_endian = "little") => {
            let words = nxrt_ir::checked_numel(&shape)
                .filter(|&elements| elements % 4 == 0)
                .map(|elements| elements / 4)
                .and_then(|words| crate::bhwc(&[words]))
                .ok_or_else(|| {
                    invalid(format!(
                        "FP8 value {id:?} requires 4-byte word-aligned GPU storage"
                    ))
                })?;
            Tensor::new(words, Scalar::I32)
        }
        DataType::Uint8
            if cfg!(target_endian = "little")
                && matches!(shape.as_slice(), [bytes] if bytes % 4 == 0) =>
        {
            let words = crate::bhwc(&[shape[0] / 4])
                .ok_or_else(|| invalid(format!("packed value {id:?} exceeds GPU word capacity")))?;
            Tensor::new(words, Scalar::I32)
        }
        dtype => Err(invalid(format!(
            "whole-graph value {id:?} shape {shape:?} has unsupported {dtype:?} storage"
        ))),
    }
}

fn unsupported(node: &Node, detail: impl std::fmt::Display) -> nxrt_ep_api::EpError {
    invalid(format!(
        "whole-graph node {:?} ({}::{}) cannot lower: {detail}",
        node.id(),
        node.domain(),
        node.op_type
    ))
}

fn is_static_view(node: &Node) -> bool {
    node.is_default_domain()
        && matches!(
            node.op_type.as_str(),
            "Slice"
                | "Reshape"
                | "Identity"
                | "Flatten"
                | "Squeeze"
                | "Unsqueeze"
                | "Expand"
                | "Tile"
                | "Gather"
                | "GatherND"
                | "Pad"
        )
}

// Match the scalar-index, aligned overwrite path before eliding a private
// Cast. The scatter shader then narrows only the replacement rows.
fn packed_scatter_casts(graph: &Graph, aliased_outputs: &[bool]) -> HashMap<ValueId, ValueId> {
    graph
        .nodes()
        .values()
        .filter_map(|node| {
            let opset = graph.effective_opset(node)?;
            if node.has_runtime_artifact() || !node.overload.is_empty() {
                return None;
            }
            let is_tensor_scatter = crate::scatter::is_tensor_scatter(node, opset);
            let is_elements = crate::scatter::is_scatter_elements(node, opset)
                && matches!(
                    nxrt_ir::scatter::ScatterReduction::parse(node, opset).ok()?,
                    nxrt_ir::scatter::ScatterReduction::None
                );
            if !is_tensor_scatter && !is_elements {
                return None;
            }
            let [Some(output)] = node.outputs() else {
                return None;
            };
            let (data, updates, update_slot, indices_opt) = if is_tensor_scatter {
                match node.inputs() {
                    [Some(data), Some(updates)] => (*data, *updates, 1u32, None),
                    [Some(data), Some(updates), opt_idx] => (*data, *updates, 1u32, *opt_idx),
                    _ => return None,
                }
            } else {
                let [Some(data), Some(indices), Some(updates)] = node.inputs() else {
                    return None;
                };
                (*data, *updates, 2u32, Some(*indices))
            };
            let narrow_dtype = graph.value(data).dtype();
            let align = match narrow_dtype {
                DataType::Float16 => 8,
                DataType::Float8E4M3FN => 16,
                _ => return None,
            };
            if [data, updates, *output]
                .into_iter()
                .any(|id| graph.value(id).dtype() != narrow_dtype)
                || graph.outputs().contains(&updates)
                || graph.uses(updates).as_slice() != [(node.id(), update_slot)]
            {
                return None;
            }
            let cast = graph.node(graph.value(updates).producer()?);
            let ([Some(source)], [Some(target)]) = (cast.inputs(), cast.outputs()) else {
                return None;
            };
            if *target != updates
                || graph.value(*source).dtype() != DataType::Float32
                || cast.has_runtime_artifact()
                || !cast.overload.is_empty()
                || crate::cast::cast_target(cast, graph.effective_opset(cast)?)
                    != Some(narrow_dtype)
                || (narrow_dtype == DataType::Float8E4M3FN
                    && cast.attr("saturate").and_then(|v| v.as_int()).unwrap_or(1) == 0)
            {
                return None;
            }
            let data_shape = logical_shape(graph, data).ok()?;
            let update_shape = logical_shape(graph, updates).ok()?;
            let axis = if is_tensor_scatter {
                crate::scatter::tensor_scatter_axis_mode(node, data_shape.len())?.0
            } else {
                crate::scatter::elements_axis(node, data_shape.len())?
            };
            let is_aliased = graph
                .outputs()
                .iter()
                .position(|&id| id == *output)
                .is_some_and(|slot| aliased_outputs.get(slot).copied().unwrap_or(false));
            let upd_rows = *update_shape.get(axis)?;
            let inner_elems = nxrt_ir::checked_numel(&data_shape[axis + 1..])?;
            if axis + 1 >= data_shape.len()
                || data_shape.len() != update_shape.len()
                || upd_rows == 0
                || upd_rows > data_shape[axis]
                || data_shape
                    .iter()
                    .zip(&update_shape)
                    .enumerate()
                    .any(|(i, (a, b))| i != axis && a != b)
                || update_shape != logical_shape(graph, *source).ok()?
                || data_shape != logical_shape(graph, *output).ok()?
            {
                return None;
            }
            if is_tensor_scatter {
                let idx_ok = indices_opt.is_none_or(|idx| {
                    graph.value(idx).dtype() == DataType::Int64
                        && logical_shape(graph, idx).ok().as_deref() == Some(&[data_shape[0]][..])
                });
                return (inner_elems.is_multiple_of(align) && idx_ok).then_some((updates, *source));
            }
            let indices = indices_opt?;
            if !data_shape
                .last()
                .is_some_and(|&n| n > 0 && n.is_multiple_of(align))
                || (!is_aliased && upd_rows != 1)
                || update_shape != logical_shape(graph, indices).ok()?
            {
                return None;
            }
            let expand = graph.node(graph.value(indices).producer()?);
            let (index_source, _, _) =
                scatter_index_expand(graph, expand, graph.effective_opset(expand)?)?;
            let index_shape = logical_shape(graph, index_source).ok()?;
            let index_ok = index_shape.len() == update_shape.len()
                && index_shape
                    .iter()
                    .enumerate()
                    .all(|(i, &n)| if i == axis { n == upd_rows } else { n == 1 });
            index_ok.then_some((updates, *source))
        })
        .collect()
}

// Scatter can address an immutable broadcast index view directly. Skip
// materializing Expand only when every consumer uses it in the indices slot.
fn scatter_index_expand(
    graph: &Graph,
    node: &Node,
    opset: u64,
) -> Option<(ValueId, ValueId, bool)> {
    if !crate::repeat::is_expand(node, opset)
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
    {
        return None;
    }
    let ([Some(input), Some(_)], [Some(expanded)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    if graph.value(*input).dtype() != DataType::Int64
        || graph.value(*expanded).dtype() != DataType::Int64
    {
        return None;
    }
    let shape = logical_shape(graph, *input).ok()?;
    let output = logical_shape(graph, *expanded).ok()?;
    let target = constant_i64(graph, node, 1)
        .ok()?
        .into_iter()
        .map(usize::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .ok()?;
    if shape.len() != output.len()
        || shape == output
        || nxrt_ir::broadcast_shapes(&shape, &target).ok()? != output
    {
        return None;
    }
    let consumers = graph.consumers(*expanded);
    let scatter_consumers = consumers
        .iter()
        .filter(|&&id| reads_scatter_index(graph, graph.node(id), *expanded))
        .count();
    let elide = !graph.outputs().contains(expanded) && scatter_consumers == consumers.len();
    (scatter_consumers != 0).then_some((*input, *expanded, elide))
}

fn reads_scatter_index(graph: &Graph, node: &Node, expanded: ValueId) -> bool {
    crate::scatter::is_scatter_elements(node, graph.effective_opset(node).unwrap_or(0))
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && matches!(node.inputs(), [Some(data), Some(indices), Some(updates)]
            if *indices == expanded && *data != expanded && *updates != expanded)
}

// Use the same groups of four channel slices as the native 32-thread reduction.
const L2_SUM_OF_SQUARES: &str = r#"
MAIN_FUNCTION($0) {
  __local float4 partial[32];
  int slice = ucl::GetLocalId<0>();
  int head = ucl::GetGroupId<0>();
  float4 x = args.x.Read(head, 0, slice);
  partial[slice] = x * x;
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice < 8) {
    int at = slice * 4;
    float4 subtotal = partial[at];
    subtotal += partial[at + 1];
    subtotal += partial[at + 2];
    subtotal += partial[at + 3];
    partial[at] = subtotal;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice == 0) {
    float4 sum = partial[0];
    for (int i = 4; i < 32; i += 4) sum += partial[i];
    sum.x += sum.y;
    sum.x += sum.z;
    sum.x += sum.w;
    args.output.Write(sum, head, 0, 0);
  }
}
"#;

fn paired_l2_normalize(q_epsilon: u32, k_epsilon: u32) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  __local float4 partial[32];
  __local float denominator;
  int slice = ucl::GetLocalId<0>();
  int head = ucl::GetGroupId<0>();
  int port = ucl::GetGlobalId<2>();
  float4 value;
  if (port == 0) value = args.q.Read(head, 0, slice);
  else value = args.k.Read(head, 0, slice);
  partial[slice] = value * value;
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice < 8) {{
    int at = slice * 4;
    float4 subtotal = partial[at];
    subtotal += partial[at + 1];
    subtotal += partial[at + 2];
    subtotal += partial[at + 3];
    partial[at] = subtotal;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (slice == 0) {{
    float4 sum = partial[0];
    for (int i = 4; i < 32; i += 4) sum += partial[i];
    sum.x += sum.y;
    sum.x += sum.z;
    sum.x += sum.w;
    float epsilon = ucl::Reinterpret<uint, float>(port == 0 ? {q_epsilon}u : {k_epsilon}u);
    denominator = sqrt(sum.x + epsilon);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  float4 result = value / ucl::Init<float4>(denominator);
  if (port == 0) {{
    args.q_out.Write(result, head, 0, slice);
  }} else {{
    args.k_out.Write(result, head, 0, slice);
  }}
}}
"#
    )
}

struct L2Normalization {
    input: ValueId,
    square: NodeId,
    reduce: NodeId,
    shift: NodeId,
    root: NodeId,
    divide: NodeId,
    epsilon_bits: u32,
}

// Recognize the exclusive square and sum in a per-head L2 normalization.
fn l2_square_reduction(
    graph: &Graph,
    matched: &nxrt_ir::pattern::Match<'_>,
) -> Option<L2Normalization> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let standard = |node: &Node, version| {
        node.is_default_domain()
            && node.attributes.is_empty()
            && graph.effective_opset(node).is_some_and(|v| v >= version)
    };
    let square = graph.node(capture_node(matched, "sq").ok()?);
    let reduction = graph.node(capture_node(matched, "sum").ok()?);
    let add = graph.node(capture_node(matched, "shifted").ok()?);
    let root = graph.node(capture_node(matched, "norm").ok()?);
    let divide = graph.node(capture_node(matched, "out").ok()?);
    if !standard(square, 7)
        || !standard(add, 7)
        || !standard(root, 6)
        || !standard(divide, 7)
        || !reduction.is_default_domain()
        || graph
            .effective_opset(reduction)
            .is_none_or(|version| version < 13)
        || reduction
            .attr("keepdims")
            .is_some_and(|attr| attr.as_int() != Some(1))
        || !reduction.attributes.keys().all(|name| name == "keepdims")
        || !matches!(
            constant_i64(graph, reduction, 1).ok()?.as_slice(),
            [-1] | [3]
        )
    {
        return None;
    }
    let x = capture_value(matched, "x").ok()?;
    let square_value = capture_value(matched, "sq").ok()?;
    let sum = capture_value(matched, "sum").ok()?;
    let epsilon = capture_value(matched, "epsilon").ok()?;
    let shifted = capture_value(matched, "shifted").ok()?;
    let norm = capture_value(matched, "norm").ok()?;
    let out = capture_value(matched, "out").ok()?;
    if !graph.is_constant_initializer(epsilon)
        || [x, square_value, sum, shifted, norm, out]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let WeightRef::Inline(data) = graph.initializers().get(&epsilon)? else {
        return None;
    };
    if data.dtype != DataType::Float32 || !matches!(data.dims.as_slice(), [] | [1]) {
        return None;
    }
    let epsilon_val = f32::from_le_bytes(data.data.as_ref().try_into().ok()?);
    if !epsilon_val.is_finite() || epsilon_val <= 0.0 {
        return None;
    }
    let shape = logical_shape(graph, x).ok()?;
    let [1, 1, heads, width] = *shape.as_slice() else {
        return None;
    };
    if width != 4 * 32
        || logical_shape(graph, out).ok()? != shape
        || logical_shape(graph, square_value).ok()? != shape
        || [sum, shifted, norm]
            .into_iter()
            .any(|id| logical_shape(graph, id).ok().as_deref() != Some(&[1, 1, heads, 1]))
    {
        return None;
    }
    Some(L2Normalization {
        input: x,
        square: square.id(),
        reduce: reduction.id(),
        shift: add.id(),
        root: root.id(),
        divide: divide.id(),
        epsilon_bits: epsilon_val.to_bits(),
    })
}

fn graph_reduction(graph: &Graph, node: &Node) -> Option<crate::reduction::Reduction> {
    let spec = crate::reduction::Reduction::for_node(node, graph.effective_opset(node)?)?;
    (spec.graph_primitive().is_some() || spec.graph_int64_scan() || spec.graph_l2()).then_some(spec)
}

pub(super) fn constant_i64(graph: &Graph, node: &Node, slot: usize) -> Result<Vec<i64>> {
    constant_i64_tensor(graph, node, slot, 1)
}

fn constant_i64_tensor(graph: &Graph, node: &Node, slot: usize, rank: usize) -> Result<Vec<i64>> {
    let id = node.inputs().get(slot).copied().flatten().ok_or_else(|| {
        unsupported(
            node,
            format!("input slot {slot} requires an immutable rank-{rank} INT64 parameter"),
        )
    })?;
    if let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&id)
        && graph.is_constant_initializer(id)
    {
        if tensor.dtype != DataType::Int64
            || tensor.dims.len() != rank
            || tensor.checked_expected_bytes() != Some(tensor.data.len())
        {
            return Err(unsupported(
                node,
                format!("input slot {slot} has invalid INT64 parameter storage"),
            ));
        }
        return nxrt_ir::read_vec_le::<i64>(&tensor.data).map_err(|error| unsupported(node, error));
    }
    if let Some(producer_id) = graph.value(id).producer() {
        let producer = graph.node(producer_id);
        if producer.is_default_domain() && producer.op_type == "Constant" {
            if let Some(nxrt_ir::Attribute::Tensor(tensor)) = producer.attr("value") {
                if tensor.dtype != DataType::Int64
                    || tensor.dims.len() != rank
                    || tensor.checked_expected_bytes() != Some(tensor.data.len())
                {
                    return Err(unsupported(
                        node,
                        format!("input slot {slot} has invalid Constant INT64 parameter storage"),
                    ));
                }
                return nxrt_ir::read_vec_le::<i64>(&tensor.data)
                    .map_err(|error| unsupported(node, error));
            }
            if rank == 1
                && let Some(nxrt_ir::Attribute::Ints(values)) = producer.attr("value_ints")
            {
                return Ok(values.clone());
            }
            if rank == 0
                && let Some(nxrt_ir::Attribute::Int(value)) = producer.attr("value_int")
            {
                return Ok(vec![*value]);
            }
        }
    }
    Err(unsupported(
        node,
        format!("input slot {slot} requires an immutable rank-{rank} INT64 parameter"),
    ))
}

fn emit_static_fill(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    output: ValueId,
) -> Result<Value> {
    let shape = logical_shape(graph, output)?;
    let dtype = graph.value(output).dtype();
    let invalid_value = || unsupported(node, "fill requires a matching static shape and one value");
    let vector = match dtype {
        DataType::Int64 => {
            let value = int64_fill_value(graph, node, &shape).ok_or_else(invalid_value)?;
            let low = value as u32;
            let high = (value >> 32) as u32;
            format!(
                "int4(ucl::Reinterpret<uint, int>({low}u), ucl::Reinterpret<uint, int>({high}u), \
                 ucl::Reinterpret<uint, int>({low}u), ucl::Reinterpret<uint, int>({high}u))"
            )
        }
        DataType::Float32 if static_fill_shape(graph, node, &shape).is_some() => {
            let bits = match node.attr("value") {
                None if node.attributes.is_empty() => 0,
                Some(nxrt_ir::Attribute::Tensor(value))
                    if node.attributes.len() == 1 && value.dtype == dtype && value.dims == [1] =>
                {
                    u32::from_le_bytes(
                        value
                            .data
                            .as_slice()
                            .try_into()
                            .map_err(|_| invalid_value())?,
                    )
                }
                _ => return Err(invalid_value()),
            };
            format!("float4(ucl::Reinterpret<uint, float>({bits}u))")
        }
        _ => return Err(invalid_value()),
    };
    let result = tensor(graph, output)?;
    let words = i32::try_from(result.bytes / 4)
        .map_err(|_| unsupported(node, "static fill exceeds Metal word indexing limits"))?;
    let scalar = if dtype == DataType::Int64 {
        Scalar::I32
    } else {
        Scalar::F32
    };
    let flat = Tensor::new([1, 1, 1, words], scalar)?;
    let grid = crate::region::builder::word_grid(words as usize);
    let [gx, gy, _] = grid;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  args.output.Write({vector}, 0, 0, slice);
}}
"#
    );
    // SAFETY: each invocation owns an output slice. INT64 uses one
    // low/high word pair per element and FP32 uses one scalar per element.
    let values = unsafe {
        builder.shader(
            &shader,
            &[],
            &[(c"output", flat)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    builder.reshape(&values[0], result.shape())
}

fn static_fill_shape(graph: &Graph, node: &Node, shape: &[usize]) -> Option<()> {
    if !node.is_default_domain()
        || node.op_type != "ConstantOfShape"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || node.inputs().len() != 1
        || graph.effective_opset(node)? < 9
        || constant_i64(graph, node, 0)
            .ok()?
            .into_iter()
            .map(usize::try_from)
            .ne(shape.iter().copied().map(Ok))
    {
        return None;
    }
    Some(())
}

pub(super) fn int64_fill_value(graph: &Graph, node: &Node, shape: &[usize]) -> Option<i64> {
    static_fill_shape(graph, node, shape)?;
    if node.attributes.len() != 1 {
        return None;
    }
    let nxrt_ir::Attribute::Tensor(value) = node.attr("value")? else {
        return None;
    };
    if value.dtype != DataType::Int64 || value.dims != [1] {
        return None;
    }
    Some(i64::from_le_bytes(value.data.as_slice().try_into().ok()?))
}

fn emit_view(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    output: ValueId,
    opset: u64,
) -> Result<Value> {
    let input_id = node
        .inputs()
        .first()
        .copied()
        .flatten()
        .ok_or_else(|| unsupported(node, "missing data input"))?;
    let shape = logical_shape(graph, input_id)?;
    let expected = logical_shape(graph, output)?;
    let dtype = graph.value(input_id).dtype();
    if dtype != graph.value(output).dtype()
        || !matches!(dtype, DataType::Float32 | DataType::Bool | DataType::Int64)
    {
        return Err(unsupported(
            node,
            "view input and output must have matching FP32, BOOL, or INT64 storage",
        ));
    }
    if node.op_type == "Pad" {
        return emit_pad(graph, builder, node, Some(input), &shape, output, opset);
    }
    if matches!(node.op_type.as_str(), "Gather" | "GatherND") {
        let coordinates = if node.op_type == "Gather" {
            let axis = crate::gather::GatherShape::axis(node, opset, shape.len())
                .ok_or_else(|| unsupported(node, "unsupported Gather signature or axis"))?;
            vec![(axis, constant_i64_tensor(graph, node, 1, 0)?[0])]
        } else {
            if crate::gather::GatherNd::batch_dims(node, opset) != Some(0) {
                return Err(unsupported(
                    node,
                    "whole-graph GatherND requires an unbatched constant tuple",
                ));
            }
            let tuple = constant_i64(graph, node, 1)?;
            if !(1..=shape.len()).contains(&tuple.len()) {
                return Err(unsupported(
                    node,
                    "GatherND tuple length exceeds data rank or is empty",
                ));
            }
            tuple.into_iter().enumerate().collect()
        };
        let kept = retained_axes(&shape);
        if kept.len() > 4 {
            return Err(unsupported(node, "Gather exceeds four non-unit axes"));
        }
        let mut start = [0; 4];
        let mut end = input.shape();
        for &(axis, index) in &coordinates {
            let extent = i64::try_from(shape[axis])
                .map_err(|_| unsupported(node, "gather extent exceeds signed index range"))?;
            let index = if index < 0 { index + extent } else { index };
            if !(0..extent).contains(&index) {
                return Err(unsupported(
                    node,
                    "gather index is outside the selected axis",
                ));
            }
            if let Some(slot) = kept.iter().position(|&candidate| candidate == axis) {
                let wire_axis = 4 - kept.len() + slot;
                let words = if dtype == DataType::Int64 && wire_axis == 3 {
                    2
                } else {
                    1
                };
                start[wire_axis] = i32::try_from(index * words)
                    .map_err(|_| unsupported(node, "gather offset exceeds GPU index range"))?;
                end[wire_axis] = start[wire_axis] + words as i32;
            }
        }
        let mut gathered = shape.clone();
        for (axis, _) in coordinates.into_iter().rev() {
            gathered.remove(axis);
        }
        if gathered != expected {
            return Err(unsupported(
                node,
                "gather output shape differs from the declaration",
            ));
        }
        let selected = if start == [0; 4] && end == input.shape() {
            input.clone()
        } else {
            builder.slice(input, start, end, [1; 4])?
        };
        return builder.reshape(&selected, tensor(graph, output)?.shape());
    }
    if crate::repeat::is_tile(node, opset) {
        let repeats = constant_i64(graph, node, 1)?;
        if repeats.len() != shape.len()
            || expected.len() != shape.len()
            || shape
                .iter()
                .zip(&repeats)
                .zip(&expected)
                .any(|((&extent, &repeat), &out)| {
                    usize::try_from(repeat)
                        .ok()
                        .and_then(|n| extent.checked_mul(n))
                        != Some(out)
                })
        {
            return Err(unsupported(
                node,
                format!("Tile repeats {repeats:?} do not map {shape:?} to {expected:?}"),
            ));
        }
        let target = tensor(graph, output)?.shape();
        if dtype == DataType::Float32
            && (retained_axes(&shape).len() > 4 || retained_axes(&expected).len() > 4)
        {
            return emit_nd_tile(builder, node, input, &shape, &expected, target);
        }
        let input_wire = if dtype == DataType::Float32 {
            aligned_wire(&shape, &expected)
                .ok_or_else(|| unsupported(node, "Tile alignment exceeds BHWC limits"))?
        } else {
            input.shape()
        };
        let input = builder.reshape(input, input_wire)?;
        return if target == input_wire {
            Ok(input)
        } else {
            builder.tile(&input, target)
        };
    }
    if crate::repeat::is_expand(node, opset) {
        let target = constant_i64(graph, node, 1)?
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| unsupported(node, format!("invalid Expand extent: {error}")))?;
        let inferred =
            nxrt_ir::broadcast_shapes(&shape, &target).map_err(|error| unsupported(node, error))?;
        if inferred != expected {
            return Err(unsupported(
                node,
                "Expand result disagrees with the declared shape",
            ));
        }
        let descriptor = tensor(graph, output)?;
        if inferred.len() > 4 {
            let wire = aligned_wire(&shape, &inferred)
                .ok_or_else(|| unsupported(node, "Expand alignment exceeds BHWC limits"))?;
            let input = builder.reshape(input, wire)?;
            return expand_wire(builder, &input, descriptor.shape());
        }
        return expand_wire(builder, input, descriptor.shape());
    }
    if node.op_type != "Slice" {
        let layout = crate::word_layout::WordLayout::for_node(node, opset)
            .ok_or_else(|| unsupported(node, "unsupported layout operator signature"))?;
        let parameters = if layout.has_parameters() {
            constant_i64(graph, node, 1)?
        } else {
            Vec::new()
        };
        if layout.output_shape(&shape, &parameters) != Some(expected) {
            return Err(unsupported(
                node,
                "layout result disagrees with the declared output shape",
            ));
        }
        return builder.reshape(input, tensor(graph, output)?.shape());
    }
    if !crate::slice::is_slice(node, opset) {
        return Err(unsupported(node, "unsupported Slice signature"));
    }
    let starts = constant_i64(graph, node, 1)?;
    let ends = constant_i64(graph, node, 2)?;
    let optional = |slot| {
        node.inputs()
            .get(slot)
            .copied()
            .flatten()
            .map(|_| constant_i64(graph, node, slot))
            .transpose()
    };
    let axes = optional(3)?;
    let steps = optional(4)?;
    let (axes, steps) =
        nxrt_ep_api::slice::slice_axes_steps(starts.len(), axes.as_deref(), steps.as_deref());
    let plan = nxrt_ep_api::slice::slice_plan(&shape, &starts, &ends, &axes, &steps)?;
    if !plan
        .iter()
        .map(|axis| axis.count)
        .eq(expected.iter().copied())
        || expected.contains(&0)
    {
        return Err(unsupported(
            node,
            "Slice needs a nonempty result matching its declared output",
        ));
    }
    let paired = dtype == DataType::Int64;
    let axes = if dtype == DataType::Float32 {
        retained_axes(&shape)
    } else {
        (0..shape.len()).collect()
    };
    if axes.len() > 4 {
        return Err(unsupported(node, "Slice exceeds four non-unit axes"));
    }
    let unpack_axis = paired
        && plan
            .last()
            .is_some_and(|axis| axis.count > 1 && axis.step != 1);
    let source = if unpack_axis {
        let mut pair_shape = shape.clone();
        pair_shape.push(2);
        let wire = crate::bhwc(&pair_shape).ok_or_else(|| {
            unsupported(
                node,
                "strided INT64 channel slice needs room for a paired word axis",
            )
        })?;
        builder.reshape(input, wire)?
    } else {
        input.clone()
    };
    let (mut start, mut end, mut step) = ([0; 4], [1; 4], [1; 4]);
    if paired {
        end[3] = 2;
    }
    for (i, &logical_axis) in axes.iter().enumerate() {
        let axis = &plan[logical_axis];
        let wire_axis = 4 - axes.len() - usize::from(unpack_axis) + i;
        let stride = if axis.count == 1 { 1 } else { axis.step };
        let limit = axis.start + (axis.count as i64 - 1) * stride + stride.signum();
        let words = if paired && wire_axis == 3 { 2 } else { 1 };
        start[wire_axis] = i32::try_from(axis.start * words)
            .map_err(|_| unsupported(node, "slice start exceeds GPU index range"))?;
        end[wire_axis] = i32::try_from(limit * words)
            .map_err(|_| unsupported(node, "slice end exceeds GPU index range"))?;
        step[wire_axis] = i32::try_from(stride)
            .map_err(|_| unsupported(node, "slice step exceeds GPU index range"))?;
    }
    let result = builder.slice(&source, start, end, step)?;
    let expected = tensor(graph, output)?.shape();
    if result.shape() == expected {
        Ok(result)
    } else {
        builder.reshape(&result, expected)
    }
}

// The producer has already been lowered, so its constant mode, output
// geometry and immutable fill were validated by emit_pad.
fn constant_pad_tail(graph: &Graph, value: ValueId, shape: &[usize]) -> Option<usize> {
    let pad = graph.node(graph.value(value).producer()?);
    if !pad.is_default_domain()
        || pad.op_type != "Pad"
        || !pad.overload.is_empty()
        || pad.has_runtime_artifact()
        || pad.inputs().get(3).is_some_and(Option::is_some)
    {
        return None;
    }
    let extent = *shape.last()?;
    let pads = constant_i64(graph, pad, 1).ok()?;
    let (tail, other) = pads.split_last()?;
    if pads.len() != 2 * shape.len() || other.iter().any(|&pad| pad != 0) {
        return None;
    }
    let tail = usize::try_from(*tail).ok().filter(|&tail| tail > 0)?;
    extent.checked_sub(tail)
}

fn emit_pad(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    input: Option<&Value>,
    shape: &[usize],
    output: ValueId,
    opset: u64,
) -> Result<Value> {
    use nxrt_ir::Attribute;
    if graph.value(output).dtype() != DataType::Float32
        || opset < 11
        || !(2..=if opset >= 18 { 4 } else { 3 }).contains(&node.inputs().len())
        || !node.attributes.iter().all(|(key, attr)| {
            key == "mode" && matches!(attr, Attribute::String(mode) if mode == b"constant")
        })
    {
        return Err(unsupported(node, "Pad requires constant FP32 padding"));
    }
    let pads = constant_i64(graph, node, 1)?;
    let axes = if node.inputs().get(3).is_some_and(Option::is_some) {
        let axes = constant_i64(graph, node, 3)?;
        nxrt_ir::squeeze::normalize_axes(&axes, shape.len())
            .map_err(|error| unsupported(node, error))?
    } else {
        (0..shape.len()).collect()
    };
    if pads.len() != axes.len() * 2 {
        return Err(unsupported(
            node,
            "Pad needs one before/after extent per axis",
        ));
    }
    let mut result = shape.to_vec();
    let mut per_axis = vec![(0i32, 0i32); shape.len()];
    for (slot, axis) in axes.iter().copied().enumerate() {
        let extent = |pad| {
            i32::try_from(pad)
                .ok()
                .filter(|&n| n >= 0)
                .ok_or_else(|| unsupported(node, "Pad requires nonnegative i32 extents"))
        };
        let lo = extent(pads[slot])?;
        let hi = extent(pads[axes.len() + slot])?;
        per_axis[axis] = (lo, hi);
        result[axis] += lo as usize + hi as usize;
    }
    if result != logical_shape(graph, output)? {
        return Err(unsupported(
            node,
            "Pad output shape differs from the declaration",
        ));
    }
    let fill = if let Some(Some(id)) = node.inputs().get(2) {
        let Some(WeightRef::Inline(value)) = graph
            .initializers()
            .get(id)
            .filter(|_| graph.is_constant_initializer(*id))
        else {
            return Err(unsupported(
                node,
                "Pad requires an immutable FP32 fill scalar",
            ));
        };
        if value.dtype != DataType::Float32 || !value.dims.is_empty() {
            return Err(unsupported(node, "Pad fill must be FP32 with scalar shape"));
        }
        let bits = value
            .data
            .as_ref()
            .try_into()
            .map_err(|_| unsupported(node, "invalid Pad fill storage"))?;
        u32::from_le_bytes(bits)
    } else {
        0
    };
    match input {
        Some(input) if result == shape => Ok(input.clone()),
        Some(input) => {
            let kept = retained_axes(&result);
            if kept.len() > 4 {
                return Err(unsupported(node, "Pad output exceeds four non-unit axes"));
            }
            let (mut before, mut after) = ([0; 4], [0; 4]);
            for (axis, &(lo, hi)) in per_axis.iter().enumerate() {
                if let Some(slot) = kept.iter().position(|&k| k == axis) {
                    let wire = 4 - kept.len() + slot;
                    before[wire] = lo;
                    after[wire] = hi;
                } else if lo != 0 || hi != 0 {
                    return Err(unsupported(node, "Pad cannot pad a dropped unit axis"));
                }
            }
            let aligned = if shape.len() > 4 {
                let wire = aligned_wire(shape, &result)
                    .ok_or_else(|| unsupported(node, "Pad input alignment exceeds BHWC limits"))?;
                if input.shape() == wire {
                    input.clone()
                } else {
                    builder.reshape(input, wire)?
                }
            } else {
                input.clone()
            };
            let padded = builder.pad(&aligned, before, after, fill)?;
            let target = tensor(graph, output)?.shape();
            if padded.shape() == target {
                Ok(padded)
            } else {
                builder.reshape(&padded, target)
            }
        }
        None => {
            let target = tensor(graph, output)?;
            let scalar =
                builder.constant(Tensor::new([1; 4], Scalar::F32)?, &fill.to_le_bytes())?;
            expand_wire(builder, &scalar, target.shape())
        }
    }
}

fn expand_wire(builder: &mut Builder, input: &Value, shape: [i32; 4]) -> Result<Value> {
    if input.shape() == shape {
        Ok(input.clone())
    } else {
        builder.tile(input, shape)
    }
}

fn broadcast_binary(
    builder: &mut Builder,
    node: &Node,
    op: Binary,
    left: &Value,
    right: &Value,
) -> Result<Value> {
    let a = left.shape();
    let b = right.shape();
    let mut shape = a;
    for ((extent, left), right) in shape.iter_mut().zip(a).zip(b) {
        if left != right && left != 1 && right != 1 {
            return Err(unsupported(
                node,
                format!("incompatible broadcast shapes {a:?} and {b:?}"),
            ));
        }
        *extent = left.max(right);
    }
    if a == shape {
        return builder.binary(op, left, right);
    }
    if b == shape && matches!(op, Binary::Add | Binary::Mul) {
        return builder.binary(op, right, left);
    }
    let left = expand_wire(builder, left, shape)?;
    builder.binary(op, &left, right)
}

fn emit_selection(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    op: crate::SelectOp,
    inputs: &[Value],
    output: ValueId,
) -> Result<Option<Value>> {
    use crate::SelectOp;
    let types: Vec<_> = node
        .input_values()
        .map(|id| graph.value(id).dtype())
        .collect();
    let output_type = graph.value(output).dtype();
    let word_predicate = matches!(
        (op, types.as_slice(), output_type),
        (
            SelectOp::And | SelectOp::Or | SelectOp::Xor,
            [DataType::Bool, DataType::Bool],
            DataType::Bool
        ) | (SelectOp::Not, [DataType::Bool], DataType::Bool)
            | (
                SelectOp::Equal,
                [DataType::Bool, DataType::Bool],
                DataType::Bool
            )
            | (
                SelectOp::Equal
                    | SelectOp::Less
                    | SelectOp::LessOrEqual
                    | SelectOp::Greater
                    | SelectOp::GreaterOrEqual,
                [DataType::Float32, DataType::Float32],
                DataType::Bool
            )
    );
    let integer = match (op, types.as_slice(), output_type) {
        (
            SelectOp::Where,
            [DataType::Bool, DataType::Float32, DataType::Float32],
            DataType::Float32,
        ) => false,
        (SelectOp::Where, [DataType::Bool, DataType::Int64, DataType::Int64], DataType::Int64)
        | (
            SelectOp::Equal
            | SelectOp::Less
            | SelectOp::LessOrEqual
            | SelectOp::Greater
            | SelectOp::GreaterOrEqual,
            [DataType::Int64, DataType::Int64],
            DataType::Bool,
        ) => true,
        _ if word_predicate => false,
        _ => return Ok(None),
    };
    let shapes = node
        .input_values()
        .map(|id| logical_shape(graph, id))
        .collect::<Result<Vec<_>>>()?;
    let shape = shapes.iter().try_fold(Vec::new(), |out, shape| {
        nxrt_ir::broadcast_shapes(&out, shape).map_err(|error| unsupported(node, error))
    })?;
    if shape != logical_shape(graph, output)? {
        return Err(unsupported(
            node,
            "selection broadcast result differs from the declared shape",
        ));
    }
    let tensor = tensor(graph, output)?;
    let wire_shapes = shapes
        .iter()
        .map(|s| {
            crate::bhwc(s).ok_or_else(|| unsupported(node, "selection operand exceeds BHWC limits"))
        })
        .collect::<Result<Vec<_>>>()?;
    let (source, operands) = if integer {
        (
            crate::select_shader::int64_predicate_source(op, &wire_shapes)?,
            inputs.to_vec(),
        )
    } else {
        let operands = inputs
            .iter()
            .map(|input| expand_wire(builder, input, tensor.shape()))
            .collect::<Result<Vec<_>>>()?;
        let source = if word_predicate {
            crate::select_shader::word_predicate_source(op, inputs.len())?
        } else {
            crate::select_shader::fp32_where_source()?
        };
        (source, operands)
    };
    let bindings: Vec<_> = [c"left", c"right", c"other"]
        .into_iter()
        .zip(&operands)
        .collect();
    // SAFETY: the shared selection shaders read validated broadcast operands
    // and emit one matching result with the declared word or FP32 storage.
    let result = unsafe { builder.shader(&source, &bindings, &[(c"output", tensor)], None, None) }?;
    Ok(Some(result[0].clone()))
}

pub(super) struct FlatStreamRms {
    pub(super) input: ValueId,
    pub(super) scale: ValueId,
    pub(super) output: ValueId,
    pub(super) norm: NodeId,
    pub(super) private_input_view: Option<NodeId>,
    pub(super) tokens: i32,
    pub(super) streams: i32,
    pub(super) width: i32,
}

fn match_flat_stream_rms(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    flatten: &Node,
) -> Option<FlatStreamRms> {
    let matched = matcher
        .match_at(&FLAT_STREAM_RMS_PATTERN, flatten.id(), structural_options())
        .ok()??;
    if !no_artifacts_or_overload(graph, &matched) {
        return None;
    }
    let reshape = graph.node(capture_node(&matched, "expanded").ok()?);
    let norm = graph.node(capture_node(&matched, "normalized").ok()?);
    let input = capture_value(&matched, "input").ok()?;
    let expand_shape = capture_value(&matched, "expand_shape").ok()?;
    let expanded = capture_value(&matched, "expanded").ok()?;
    let scale = capture_value(&matched, "scale").ok()?;
    let normalized = capture_value(&matched, "normalized").ok()?;
    let target = capture_value(&matched, "target_shape").ok()?;
    let output = capture_value(&matched, "out").ok()?;
    if !flatten.attributes.is_empty()
        || !reshape.attributes.is_empty()
        || !graph.is_constant_initializer(target)
        || !graph.is_constant_initializer(expand_shape)
        || graph.outputs().contains(&normalized)
        || graph.uses(normalized).as_slice() != [(flatten.id(), 0)]
        || norm.attr("axis").and_then(|v| v.as_int()) != Some(-1)
        || norm
            .attr("stash_type")
            .is_some_and(|v| v.as_int() != Some(1))
        || !norm
            .attributes
            .keys()
            .all(|name| matches!(name.as_str(), "axis" | "epsilon" | "stash_type"))
        || [input, expanded, scale, normalized, output]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let [1, tokens, streams, width] = tensor(graph, expanded).ok()?.shape() else {
        return None;
    };
    if tokens < 1
        || streams < 2
        || !(4..=2048).contains(&width)
        || width % 4 != 0
        || tensor(graph, normalized).ok()?.shape() != [1, tokens, streams, width]
        || tensor(graph, scale).ok()?.shape() != [1, 1, streams, width]
        || tensor(graph, input).ok()?.shape() != [1, 1, tokens, streams.checked_mul(width)?]
        || tensor(graph, output).ok()?.shape() != tensor(graph, input).ok()?.shape()
    {
        return None;
    }
    let rank = logical_shape(graph, expanded).ok()?.len();
    crate::layer_normalization::Spec::rms(norm, graph.effective_opset(norm)?, rank)?;
    Some(FlatStreamRms {
        input,
        scale,
        output,
        norm: norm.id(),
        tokens,
        streams,
        width,
        private_input_view: (!graph.outputs().contains(&expanded)
            && graph.uses(expanded).as_slice() == [(norm.id(), 0)])
        .then_some(reshape.id()),
    })
}

struct GatedRms {
    norm: NodeId,
    sigmoid: NodeId,
    input: ValueId,
    scale: ValueId,
    gate: ValueId,
    output: ValueId,
    permuted: Option<[i32; 3]>,
    gate_slice_offset: i32,
}

/// If `val` is produced by a private contiguous channel `Slice` (optionally
/// followed by private `Reshape` views) over the last axis of a `[1, 1, full]`
/// FP32 tensor with a 4-aligned start offset, return `(nodes_to_skip,
/// source_value_id, start_slices)` so the consumer shader can read directly at
/// `start_slices` without emitting a GPU `strided_slice`.
fn unwrap_private_channel_slice(
    graph: &Graph,
    mut val: ValueId,
    expected_len: usize,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<(Vec<NodeId>, ValueId, i32)> {
    let mut to_skip = Vec::new();
    for _ in 0..4 {
        if graph.outputs().contains(&val) || graph.value(val).is_graph_input() {
            return None;
        }
        if graph.uses(val).len() != 1 {
            return None;
        }
        let node = graph.try_node(graph.value(val).producer()?)?;
        if skipped.contains(&node.id())
            || !node.is_default_domain()
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            return None;
        }
        if node.op_type == "Reshape" && node.attributes.is_empty() {
            let [Some(inner), Some(shape_val)] = node.inputs() else {
                return None;
            };
            if !graph.is_constant_initializer(*shape_val) {
                return None;
            }
            to_skip.push(node.id());
            val = *inner;
            continue;
        }
        if node.op_type != "Slice" {
            return None;
        }
        let src = node.inputs().first().copied().flatten()?;
        let starts = constant_i64(graph, node, 1).ok()?;
        let ends = constant_i64(graph, node, 2).ok()?;
        let axes = constant_i64(graph, node, 3).ok()?;
        if node.inputs().get(4).is_some_and(Option::is_some)
            && constant_i64(graph, node, 4).ok().as_deref() != Some(&[1])
        {
            return None;
        }
        let ([start], [end], [axis]) = (starts.as_slice(), ends.as_slice(), axes.as_slice()) else {
            return None;
        };
        let src_shape = logical_shape(graph, src).ok()?;
        let rank = src_shape.len();
        if rank < 2
            || src_shape[..rank - 1].iter().any(|&d| d != 1)
            || graph.value(src).dtype() != DataType::Float32
            || (*axis != -1 && *axis != (rank - 1) as i64)
            || *start < 0
            || *start % 4 != 0
            || *end <= *start
            || (*end - *start) as usize != expected_len
            || (*end as usize) > src_shape[rank - 1]
        {
            return None;
        }
        to_skip.push(node.id());
        return Some((to_skip, src, i32::try_from(*start / 4).ok()?));
    }
    None
}

fn match_gated_rms(graph: &Graph, matcher: &MatchSession<'_>, node: &Node) -> Option<GatedRms> {
    if !node.is_default_domain() || node.op_type != "Mul" || !node.attributes.is_empty() {
        return None;
    }
    let matched = matcher
        .match_at(&GATED_RMS_PATTERN, node.id(), closed_options())
        .ok()??;
    if !no_artifacts_or_overload(graph, &matched) {
        return None;
    }
    let norm = graph.node(capture_node(&matched, "norm").ok()?);
    let sigmoid = graph.node(capture_node(&matched, "sig").ok()?);
    let input = capture_value(&matched, "input").ok()?;
    let scale = capture_value(&matched, "scale").ok()?;
    let gate = capture_value(&matched, "gate").ok()?;
    let output = capture_value(&matched, "out").ok()?;
    let shape = logical_shape(graph, input).ok()?;
    let &[channels] = logical_shape(graph, scale).ok()?.as_slice() else {
        return None;
    };
    let rank = i64::try_from(shape.len()).ok()?;
    if !graph
        .effective_opset(node)
        .is_some_and(|version| version >= 7)
        || !graph
            .effective_opset(sigmoid)
            .is_some_and(|version| version >= 6)
        || !(4..=2048).contains(&channels)
        || channels % 4 != 0
    {
        return None;
    }
    let axis = norm
        .attr("axis")
        .and_then(|axis| axis.as_int())
        .unwrap_or(-1);
    if !sigmoid.attributes.is_empty()
        || norm
            .attr("stash_type")
            .is_some_and(|stash| stash.as_int() != Some(1))
        || (axis != -1 && axis != rank - 1)
        || shape.last() != Some(&channels)
        || [input, scale, gate, output]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
        || logical_shape(graph, gate).ok()? != shape
        || logical_shape(graph, output).ok()? != shape
    {
        return None;
    }
    crate::layer_normalization::Spec::rms(norm, graph.effective_opset(norm)?, shape.len())?;
    Some(GatedRms {
        norm: norm.id(),
        sigmoid: sigmoid.id(),
        input,
        scale,
        gate,
        output,
        permuted: None,
        gate_slice_offset: 0,
    })
}

/// Private gate and up projections sharing an activation and packed layout.
struct PackedSwiGluPair {
    format: nxrt_ir::dequantize_packed::Format,
    activation: ValueId,
    gate_weights: ValueId,
    up_weights: ValueId,
    output: ValueId,
    gate_proj: NodeId,
    up_proj: NodeId,
    swish: NodeId,
}

fn match_packed_swiglu_pair(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<PackedSwiGluPair> {
    if !mul.is_default_domain() || mul.op_type != "Mul" || !mul.attributes.is_empty() {
        return None;
    }
    use nxrt_ir::dequantize_packed::Format;
    let projection = |n: &Node| -> Option<(usize, usize, Format)> {
        if skipped.contains(&n.id()) || n.version != Some(1) {
            return None;
        }
        let meta = nxrt_ir::dequantize_packed::Metadata::from_node(n).ok()?;
        let &[columns, depth] = meta.shape() else {
            return None;
        };
        if !matches!(meta.format(), Format::Q8_0 | Format::Q4_0)
            || meta.dtype() != DataType::Float32
            || depth / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        {
            return None;
        }
        Some((columns, depth, meta.format()))
    };
    let mut found = None;
    let _ = matcher.visit_at(
        &PACKED_SWIGLU_PAIR_PATTERN,
        mul.id(),
        closed_options(),
        |matched| {
            if !no_artifacts_or_overload(graph, &matched)
                || matched.nodes().iter().any(|id| skipped.contains(id))
            {
                return Ok(true);
            }
            let gate_proj_id = capture_node(&matched, "gate_proj")?;
            let up_proj_id = capture_node(&matched, "up_proj")?;
            let swish_id = capture_node(&matched, "swish")?;
            if gate_proj_id == up_proj_id {
                return Ok(true);
            }
            let swish = graph.node(swish_id);
            if crate::elementwise::swish_alpha(swish, graph.effective_opset(swish).unwrap_or(0))
                != Some(1.0)
            {
                return Ok(true);
            }
            let (Some((gn, gk, format)), Some((un, uk, up_format))) = (
                projection(graph.node(gate_proj_id)),
                projection(graph.node(up_proj_id)),
            ) else {
                return Ok(true);
            };
            let gx = capture_value(&matched, "x")?;
            let gw = capture_value(&matched, "gw")?;
            let uw = capture_value(&matched, "uw")?;
            let output = capture_value(&matched, "out")?;
            if format != up_format
                || gn != un
                || gk != uk
                || graph.value(gw).dtype() != DataType::Uint8
                || graph.value(uw).dtype() != DataType::Uint8
            {
                return Ok(true);
            }
            let (Ok(in_shape), Ok(out_shape)) =
                (logical_shape(graph, gx), logical_shape(graph, output))
            else {
                return Ok(true);
            };
            let (Some((&depth, prefix)), Some((&cols, out_prefix))) =
                (in_shape.split_last(), out_shape.split_last())
            else {
                return Ok(true);
            };
            let Some(rows) = nxrt_ir::checked_numel(prefix) else {
                return Ok(true);
            };
            if depth != gk || cols != gn || prefix != out_prefix || rows == 0 || rows > 8 {
                return Ok(true);
            }
            found = Some(PackedSwiGluPair {
                format,
                activation: gx,
                gate_weights: gw,
                up_weights: uw,
                output,
                gate_proj: gate_proj_id,
                up_proj: up_proj_id,
                swish: swish_id,
            });
            Ok(false)
        },
    );
    found
}

struct FusedRecurrentGatePlan {
    decay_source: Option<ValueId>,
    decay_offset: i32,
    decay_transpose: Option<[i32; 2]>,
    decay_params: Option<(ValueId, ValueId)>,
    beta_source: Option<ValueId>,
    beta_offset: i32,
    beta_transpose: Option<[i32; 2]>,
    beta_sigmoid: bool,
    skipped: Vec<NodeId>,
}

type RecurrentGateOverride = ((ValueId, NodeId, u32), (ValueId, NodeId, u32));

fn match_recurrent_gates(
    graph: &Graph,
    recurrence: &Node,
    already_skipped: &std::collections::HashSet<NodeId>,
    override_gates: Option<RecurrentGateOverride>,
) -> Option<FusedRecurrentGatePlan> {
    let opset = graph.effective_opset(recurrence).unwrap_or(0);
    let spec = crate::linear_attention::Spec::parse(recurrence, opset).ok()?;
    let q = recurrence.inputs().first().copied().flatten()?;
    let [1, seq, _] = *logical_shape(graph, q).ok()?.as_slice() else {
        return None;
    };
    if seq == 0 {
        return None;
    }
    if seq > 1 {
        // Multi-token fused gate lowering uses the `prefill_simd_sum` path;
        // share its exact eligibility predicate with `graph_state_wire`.
        let past_id = recurrence.inputs().get(3).copied().flatten()?;
        let past_shape = logical_shape(graph, past_id).ok()?;
        if !spec.supports_prefill_simd_sum(&past_shape) {
            return None;
        }
    }
    let heads = spec.scalar_gate_heads(4)?;
    if spec.scalar_gate_heads(5) != Some(heads) || heads % 4 != 0 {
        return None;
    }
    let producer = |id| {
        graph
            .value(id)
            .producer()
            .and_then(|nid| graph.try_node(nid))
    };
    let private_to = |id: ValueId, consumer: NodeId, slot: u32| {
        !graph.outputs().contains(&id)
            && !graph.value(id).is_graph_input()
            && graph.uses(id).as_slice() == [(consumer, slot)]
    };
    let plain = |n: &Node, op: &str| {
        !already_skipped.contains(&n.id())
            && n.is_default_domain()
            && n.op_type == op
            && n.overload.is_empty()
            && !n.has_runtime_artifact()
    };
    // Strip optional head-order Reshape -> Transpose -> Reshape wrapping a [1, seq, heads] gate.
    let strip_order = |mut val: ValueId,
                       consumer: NodeId,
                       slot: u32,
                       skipped: &mut Vec<NodeId>|
     -> (ValueId, Option<[i32; 2]>, NodeId, u32) {
        if !private_to(val, consumer, slot) {
            return (val, None, consumer, slot);
        }
        let Some(r2) = producer(val) else {
            return (val, None, consumer, slot);
        };
        if plain(r2, "Reshape")
            && let [Some(t_out), Some(_)] = r2.inputs()
            && private_to(*t_out, r2.id(), 0)
            && let Some(tr) = producer(*t_out)
            && plain(tr, "Transpose")
            && let [Some(r1_out)] = tr.inputs()
            && private_to(*r1_out, tr.id(), 0)
            && let Some(r1) = producer(*r1_out)
            && plain(r1, "Reshape")
            && let [Some(src), Some(_)] = r1.inputs()
            && logical_shape(graph, *src).ok().as_deref() == Some(&[1, seq, heads])
        {
            let perm = tr.attr("perm").and_then(|a| a.as_ints());
            let gc = match (logical_shape(graph, *r1_out).ok().as_deref(), perm) {
                (Some(&[1, r, groups, channels, 1]), Some(&[0, 1, 3, 2, 4])) if r == seq => {
                    Some((groups, channels))
                }
                (Some(&[1, r, groups, channels]), Some(&[0, 1, 3, 2])) if r == seq => {
                    Some((groups, channels))
                }
                _ => None,
            };
            if let Some((groups, channels)) = gc
                && groups > 1
                && channels > 1
                && groups * channels == heads
            {
                skipped.extend([r2.id(), tr.id(), r1.id()]);
                val = *src;
                return (val, Some([groups as i32, channels as i32]), r1.id(), 0);
            }
        }
        (val, None, consumer, slot)
    };
    // Optionally unwrap Slice(src, start, end, axis=-1) returning (src, start_offset).
    let unwrap_slice =
        |val: ValueId, consumer: NodeId, slot: u32, skipped: &mut Vec<NodeId>| -> (ValueId, i32) {
            if !private_to(val, consumer, slot) {
                return (val, 0);
            }
            let Some(sl) = producer(val) else {
                return (val, 0);
            };
            if !plain(sl, "Slice") {
                return (val, 0);
            }
            let Some(src) = sl.inputs().first().copied().flatten() else {
                return (val, 0);
            };
            let (Ok(starts), Ok(ends), Ok(axes)) = (
                constant_i64(graph, sl, 1),
                constant_i64(graph, sl, 2),
                constant_i64(graph, sl, 3),
            ) else {
                return (val, 0);
            };
            if sl.inputs().get(4).is_some_and(Option::is_some)
                && constant_i64(graph, sl, 4).ok().as_deref() != Some(&[1])
            {
                return (val, 0);
            }
            if let ([start], [end], [axis]) = (starts.as_slice(), ends.as_slice(), axes.as_slice())
                && (*axis == -1 || *axis == 2)
                && *start >= 0
                && *end - *start == heads as i64
                && let Ok(src_shape) = logical_shape(graph, src)
                && src_shape.len() == 3
                && src_shape[0] == 1
                && src_shape[1] == seq
                && src_shape[2] >= *end as usize
                && graph.value(src).dtype() == DataType::Float32
            {
                skipped.push(sl.id());
                return (src, *start as i32);
            }
            (val, 0)
        };

    let mut skipped = Vec::new();
    let mut decay_source = None;
    let mut decay_offset = 0;
    let mut decay_transpose = None;
    let mut decay_params = None;
    let decay_entry = override_gates.map(|(d, _)| d).or_else(|| {
        recurrence
            .inputs()
            .get(4)
            .copied()
            .flatten()
            .map(|v| (v, recurrence.id(), 4u32))
    });
    if let Some((decay_val, decay_consumer, decay_slot)) = decay_entry {
        let mut d_skipped = Vec::new();
        let (d_val, d_tr, d_cons, d_slot) =
            strip_order(decay_val, decay_consumer, decay_slot, &mut d_skipped);
        if private_to(d_val, d_cons, d_slot)
            && let Some(mul) = producer(d_val)
            && plain(mul, "Mul")
            && mul.attributes.is_empty()
            && let [Some(ma), Some(mb)] = mul.inputs()
        {
            for (sp_slot, sp_val, mult_val) in [(0u32, *ma, *mb), (1u32, *mb, *ma)] {
                if !private_to(sp_val, mul.id(), sp_slot)
                    || logical_shape(graph, mult_val).ok().as_deref() != Some(&[heads])
                    || graph.value(mult_val).dtype() != DataType::Float32
                {
                    continue;
                }
                let Some(sp) = producer(sp_val) else {
                    continue;
                };
                if !plain(sp, "Softplus") || !sp.attributes.is_empty() {
                    continue;
                }
                let [Some(add_val)] = sp.inputs() else {
                    continue;
                };
                if !private_to(*add_val, sp.id(), 0) {
                    continue;
                }
                let Some(add) = producer(*add_val) else {
                    continue;
                };
                if !plain(add, "Add") || !add.attributes.is_empty() {
                    continue;
                }
                let [Some(aa), Some(ab)] = add.inputs() else {
                    continue;
                };
                for (a_slot, a_val, dt_val) in [(0u32, *aa, *ab), (1u32, *ab, *aa)] {
                    if logical_shape(graph, dt_val).ok().as_deref() != Some(&[heads])
                        || logical_shape(graph, a_val).ok().as_deref() != Some(&[1, seq, heads])
                        || graph.value(dt_val).dtype() != DataType::Float32
                        || graph.value(a_val).dtype() != DataType::Float32
                    {
                        continue;
                    }
                    d_skipped.extend([mul.id(), sp.id(), add.id()]);
                    let (src, off) = unwrap_slice(a_val, add.id(), a_slot, &mut d_skipped);
                    decay_source = Some(src);
                    decay_offset = off;
                    decay_transpose = d_tr;
                    decay_params = Some((dt_val, mult_val));
                    skipped.extend(d_skipped.iter().copied());
                    break;
                }
                if decay_source.is_some() {
                    break;
                }
            }
        }
    }

    let mut beta_source = None;
    let mut beta_offset = 0;
    let mut beta_transpose = None;
    let mut beta_sigmoid = false;
    let beta_entry = override_gates.map(|(_, b)| b).or_else(|| {
        recurrence
            .inputs()
            .get(5)
            .copied()
            .flatten()
            .map(|v| (v, recurrence.id(), 5u32))
    });
    if let Some((beta_val, beta_consumer, beta_slot)) = beta_entry {
        let mut b_skipped = Vec::new();
        let (b_val, b_tr, b_cons, b_slot) =
            strip_order(beta_val, beta_consumer, beta_slot, &mut b_skipped);
        if private_to(b_val, b_cons, b_slot)
            && let Some(sig) = producer(b_val)
            && plain(sig, "Sigmoid")
            && sig.attributes.is_empty()
            && let [Some(raw_b)] = sig.inputs()
            && logical_shape(graph, *raw_b).ok().as_deref() == Some(&[1, seq, heads])
            && graph.value(*raw_b).dtype() == DataType::Float32
        {
            b_skipped.push(sig.id());
            let (src, off) = unwrap_slice(*raw_b, sig.id(), 0, &mut b_skipped);
            beta_source = Some(src);
            beta_offset = off;
            beta_transpose = b_tr;
            beta_sigmoid = true;
            skipped.extend(b_skipped);
        }
    }

    if decay_source.is_none() && !beta_sigmoid {
        return None;
    }
    Some(FusedRecurrentGatePlan {
        decay_source,
        decay_offset,
        decay_transpose,
        decay_params,
        beta_source,
        beta_offset,
        beta_transpose,
        beta_sigmoid,
        skipped,
    })
}

struct Q8SplitGate {
    activation: ValueId,
    weights: ValueId,
    groups: usize,
    half_width: usize,
    out0: ValueId,
    out1: ValueId,
    out1_flat: bool,
    apply_sigmoid: bool,
    skipped: Vec<NodeId>,
}

struct Q8KvPair {
    activation: ValueId,
    proj_a: NodeId,
    proj_b: NodeId,
    weights_a: ValueId,
    weights_b: ValueId,
    out_a: ValueId,
    out_b: ValueId,
}

struct Q8HalfPair {
    activation: ValueId,
    q8_proj: NodeId,
    half_proj: NodeId,
    q8_weights: ValueId,
    half_weights: ValueId,
    out_q8: ValueId,
    out_half: ValueId,
}

fn match_q8_split_gate(
    graph: &Graph,
    proj: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Q8SplitGate> {
    if skipped.contains(&proj.id())
        || proj.domain() != nxrt_ir::RUNTIME_DOMAIN
        || proj.op_type != nxrt_ir::packed_matmul::OP
        || proj.version != Some(1)
    {
        return None;
    }
    let meta = nxrt_ir::dequantize_packed::Metadata::from_node(proj).ok()?;
    let &[n, k] = meta.shape() else {
        return None;
    };
    if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
        || meta.dtype() != DataType::Float32
        || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        || !n.is_multiple_of(8)
    {
        return None;
    }
    let ([Some(x), Some(w)], [Some(proj_out)]) = (proj.inputs(), proj.outputs()) else {
        return None;
    };
    if graph.value(*w).dtype() != DataType::Uint8 || graph.outputs().contains(proj_out) {
        return None;
    }
    let in_shape = logical_shape(graph, *x).ok()?;
    let (&depth, in_prefix) = in_shape.split_last()?;
    if depth != k || nxrt_ir::checked_numel(in_prefix) != Some(1) {
        return None;
    }
    let uses = graph.uses(*proj_out);
    let [(reshape_id, 0)] = uses.as_slice() else {
        return None;
    };
    let reshape = graph.node(*reshape_id);
    if skipped.contains(&reshape.id())
        || !reshape.is_default_domain()
        || reshape.op_type != "Reshape"
        || !reshape.overload.is_empty()
        || reshape.has_runtime_artifact()
    {
        return None;
    }
    let [Some(_), Some(shape_init)] = reshape.inputs() else {
        return None;
    };
    let [Some(grouped)] = reshape.outputs() else {
        return None;
    };
    if !graph.is_constant_initializer(*shape_init) || graph.outputs().contains(grouped) {
        return None;
    }
    let grouped_shape = logical_shape(graph, *grouped).ok()?;
    let [prefix @ .., groups, per_group] = grouped_shape.as_slice() else {
        return None;
    };
    if nxrt_ir::checked_numel(prefix) != Some(1)
        || *groups < 2
        || *per_group < 8
        || !per_group.is_multiple_of(8)
        || groups.checked_mul(*per_group) != Some(n)
    {
        return None;
    }
    let half_w = *per_group / 2;
    let grouped_uses = graph.uses(*grouped);
    if grouped_uses.len() != 2 || grouped_uses.iter().any(|&(_, slot)| slot != 0) {
        return None;
    }
    let mut part0: Option<(NodeId, ValueId)> = None;
    let mut part1: Option<(NodeId, ValueId)> = None;
    let grouped_rank = grouped_shape.len() as i64;
    for &(sl_id, _) in &grouped_uses {
        let sl = graph.node(sl_id);
        if skipped.contains(&sl.id())
            || !sl.is_default_domain()
            || sl.op_type != "Slice"
            || !sl.overload.is_empty()
            || sl.has_runtime_artifact()
        {
            return None;
        }
        let starts = constant_i64(graph, sl, 1).ok()?;
        let ends = constant_i64(graph, sl, 2).ok()?;
        let axes = constant_i64(graph, sl, 3).ok()?;
        if sl.inputs().get(4).is_some_and(Option::is_some)
            && constant_i64(graph, sl, 4).ok().as_deref() != Some(&[1])
        {
            return None;
        }
        let ([start], [end], [axis]) = (starts.as_slice(), ends.as_slice(), axes.as_slice()) else {
            return None;
        };
        if *axis != -1 && *axis != grouped_rank - 1 {
            return None;
        }
        let [Some(sl_out)] = sl.outputs() else {
            return None;
        };
        if *start == 0 && *end == half_w as i64 {
            part0 = Some((sl.id(), *sl_out));
        } else if *start == half_w as i64 && *end == *per_group as i64 {
            part1 = Some((sl.id(), *sl_out));
        } else {
            return None;
        }
    }
    let (sl0_id, mut out0) = part0?;
    let (sl1_id, mut out1) = part1?;
    let mut to_skip = vec![reshape.id(), sl0_id, sl1_id];

    // Optionally absorb a private trailing Reshape on out0 (e.g. [1,1,16,256] -> [1,1,4096] -> [1,1,16,256])
    // only if it keeps the exact [1,1,groups,half_w] wire or flat wire.
    let absorb_private_reshape = |val: &mut ValueId, skip: &mut Vec<NodeId>| {
        if graph.outputs().contains(val) {
            return;
        }
        let uses = graph.uses(*val);
        if let [(rid, 0)] = uses.as_slice() {
            let r = graph.node(*rid);
            if !skipped.contains(&r.id())
                && r.is_default_domain()
                && r.op_type == "Reshape"
                && r.overload.is_empty()
                && !r.has_runtime_artifact()
                && let [Some(_), Some(sh)] = r.inputs()
                && graph.is_constant_initializer(*sh)
                && let [Some(next)] = r.outputs()
            {
                skip.push(r.id());
                *val = *next;
            }
        }
    };
    absorb_private_reshape(&mut out0, &mut to_skip);
    absorb_private_reshape(&mut out1, &mut to_skip);

    // Optionally absorb a private Sigmoid on out1 (the QSA attention gate!).
    let mut apply_sigmoid = false;
    if !graph.outputs().contains(&out1)
        && let [(sig_id, 0)] = graph.uses(out1).as_slice()
    {
        let sig = graph.node(*sig_id);
        if !skipped.contains(&sig.id())
            && sig.is_default_domain()
            && sig.op_type == "Sigmoid"
            && sig.overload.is_empty()
            && !sig.has_runtime_artifact()
            && sig.attributes.is_empty()
            && let [Some(sig_out)] = sig.outputs()
        {
            to_skip.push(sig.id());
            out1 = *sig_out;
            apply_sigmoid = true;
        }
    }
    let out1_flat = tensor(graph, out1).ok()?.shape() == [1, 1, 1, (*groups * half_w) as i32];
    Some(Q8SplitGate {
        activation: *x,
        weights: *w,
        groups: *groups,
        half_width: half_w,
        out0,
        out1,
        out1_flat,
        apply_sigmoid,
        skipped: to_skip,
    })
}

struct Q8VectorInputGate {
    activation: ValueId,
    gate: ValueId,
    mul_output: ValueId,
    weights: ValueId,
    output: ValueId,
    skipped: Vec<NodeId>,
}

/// Match single-row Q8_0 `PackedMatMul(Mul(x, gate), W)` (e.g. QSA
/// `o_proj(Reshape(Transpose(attn_out)) * sigmoid(gate))`) so the elementwise
/// vector gate and optional layout-only reshape/transpose fuse directly into
/// the Q8_0 GEMV input read.
fn match_q8_vector_input_gate(
    graph: &Graph,
    proj: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Q8VectorInputGate> {
    if skipped.contains(&proj.id())
        || proj.domain() != nxrt_ir::RUNTIME_DOMAIN
        || proj.op_type != nxrt_ir::packed_matmul::OP
        || proj.version != Some(1)
    {
        return None;
    }
    let meta = nxrt_ir::dequantize_packed::Metadata::from_node(proj).ok()?;
    let &[n, k] = meta.shape() else {
        return None;
    };
    if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
        || meta.dtype() != DataType::Float32
        || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        || !n.is_multiple_of(4)
    {
        return None;
    }
    let ([Some(mul_out), Some(weights)], [Some(output)]) = (proj.inputs(), proj.outputs()) else {
        return None;
    };
    if graph.value(*weights).dtype() != DataType::Uint8
        || graph.value(*mul_out).dtype() != DataType::Float32
        || graph.value(*output).dtype() != DataType::Float32
        || graph.outputs().contains(mul_out)
        || graph.value(*mul_out).is_graph_input()
        || graph.uses(*mul_out).as_slice() != [(proj.id(), 0)]
    {
        return None;
    }
    let mul_shape = logical_shape(graph, *mul_out).ok()?;
    let (&depth, prefix) = mul_shape.split_last()?;
    if depth != k || nxrt_ir::checked_numel(prefix) != Some(1) {
        return None;
    }
    let mul_id = graph.value(*mul_out).producer()?;
    if skipped.contains(&mul_id) {
        return None;
    }
    let mul = graph.node(mul_id);
    if !mul.is_default_domain()
        || mul.op_type != "Mul"
        || !mul.overload.is_empty()
        || mul.has_runtime_artifact()
        || !mul.attributes.is_empty()
    {
        return None;
    }
    let ([Some(a), Some(b)], [Some(mo)]) = (mul.inputs(), mul.outputs()) else {
        return None;
    };
    if *mo != *mul_out
        || graph.value(*a).dtype() != DataType::Float32
        || graph.value(*b).dtype() != DataType::Float32
        || logical_shape(graph, *a).ok().as_deref() != Some(mul_shape.as_slice())
        || logical_shape(graph, *b).ok().as_deref() != Some(mul_shape.as_slice())
    {
        return None;
    }
    let try_unwrap_view =
        |val: ValueId, consumer: NodeId, slot: u32| -> Option<(ValueId, Vec<NodeId>)> {
            if graph.outputs().contains(&val)
                || graph.value(val).is_graph_input()
                || graph.uses(val).as_slice() != [(consumer, slot)]
            {
                return None;
            }
            let nid = graph.value(val).producer()?;
            if skipped.contains(&nid) {
                return None;
            }
            let n = graph.node(nid);
            if !n.is_default_domain()
                || n.op_type != "Reshape"
                || !n.overload.is_empty()
                || n.has_runtime_artifact()
            {
                return None;
            }
            let [Some(src), Some(shape_init)] = n.inputs() else {
                return None;
            };
            if !graph.is_constant_initializer(*shape_init) {
                return None;
            }
            let mut extra = vec![nid];
            let mut cur = *src;
            // Also unwrap a private no-op Transpose([0, 2, 1, 3]) on [1, H, 1, D] <-> [1, 1, H, D].
            if !graph.outputs().contains(&cur)
                && !graph.value(cur).is_graph_input()
                && graph.uses(cur).as_slice() == [(nid, 0)]
                && let Some(tid) = graph.value(cur).producer()
                && !skipped.contains(&tid)
            {
                let tn = graph.node(tid);
                if tn.is_default_domain()
                    && tn.op_type == "Transpose"
                    && tn.overload.is_empty()
                    && !tn.has_runtime_artifact()
                    && tn.attr("perm").and_then(|v| v.as_ints()) == Some(&[0, 2, 1, 3])
                    && let [Some(tsrc)] = tn.inputs()
                    && let Ok(ts) = logical_shape(graph, *tsrc)
                    && matches!(ts.as_slice(), [1, _, 1, _] | [1, 1, _, _])
                {
                    extra.push(tid);
                    cur = *tsrc;
                }
            }
            Some((cur, extra))
        };
    let mut to_skip = vec![mul_id];
    let (activation, gate) = if let Some((inner, extra)) = try_unwrap_view(*a, mul_id, 0) {
        to_skip.extend(extra);
        (inner, *b)
    } else if let Some((inner, extra)) = try_unwrap_view(*b, mul_id, 1) {
        to_skip.extend(extra);
        (inner, *a)
    } else {
        (*a, *b)
    };
    Some(Q8VectorInputGate {
        activation,
        gate,
        mul_output: *mul_out,
        weights: *weights,
        output: *output,
        skipped: to_skip,
    })
}

struct Q8ScalarGate {
    activation: ValueId,
    weights: ValueId,
    gate_scalar: ValueId,
    output: ValueId,
    proj: NodeId,
}

fn match_q8_scalar_gate(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Q8ScalarGate> {
    if !mul.is_default_domain() || mul.op_type != "Mul" || !mul.attributes.is_empty() {
        return None;
    }
    let [Some(output)] = mul.outputs() else {
        return None;
    };
    let out_shape = logical_shape(graph, *output).ok()?;
    let (&cols, out_prefix) = out_shape.split_last()?;
    let rows = nxrt_ir::checked_numel(out_prefix)?;
    if rows == 0 || rows > 8 {
        return None;
    }
    let mut found = None;
    let _ = matcher.visit_at(
        &Q8_SCALAR_GATE_PATTERN,
        mul.id(),
        closed_options(),
        |matched| {
            if !no_artifacts_or_overload(graph, &matched)
                || matched.nodes().iter().any(|id| skipped.contains(id))
            {
                return Ok(true);
            }
            let proj_id = capture_node(&matched, "proj")?;
            let proj = graph.node(proj_id);
            if proj.version != Some(1) {
                return Ok(true);
            }
            let Ok(meta) = nxrt_ir::dequantize_packed::Metadata::from_node(proj) else {
                return Ok(true);
            };
            let &[n, k] = meta.shape() else {
                return Ok(true);
            };
            if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
                || meta.dtype() != DataType::Float32
                || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
                || n != cols
            {
                return Ok(true);
            }
            let x = capture_value(&matched, "x")?;
            let w = capture_value(&matched, "w")?;
            let gate_val = capture_value(&matched, "gate_scalar")?;
            if graph.value(w).dtype() != DataType::Uint8
                || graph.value(gate_val).dtype() != DataType::Float32
            {
                return Ok(true);
            }
            let (Ok(in_shape), Ok(gate_shape)) =
                (logical_shape(graph, x), logical_shape(graph, gate_val))
            else {
                return Ok(true);
            };
            let (Some((&depth, in_prefix)), Some((&1, gate_prefix))) =
                (in_shape.split_last(), gate_shape.split_last())
            else {
                return Ok(true);
            };
            if depth != k || in_prefix != out_prefix || gate_prefix != out_prefix {
                return Ok(true);
            }
            found = Some(Q8ScalarGate {
                activation: x,
                weights: w,
                gate_scalar: gate_val,
                output: *output,
                proj: proj_id,
            });
            Ok(false)
        },
    );
    found
}

#[allow(clippy::type_complexity)]
fn permuted_sigmoid_gate(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
) -> Option<(ValueId, ValueId, ValueId, [i32; 3], Vec<NodeId>)> {
    if !mul.is_default_domain() || mul.op_type != "Mul" || !mul.attributes.is_empty() {
        return None;
    }
    for (pattern, layout) in [
        (&*DIRECT_SIGMOID_GATE_PATTERN, HeadView::Grouped),
        (&*PERMUTED_SIGMOID_GATE_PATTERN, HeadView::Flat),
    ] {
        let mut found = None;
        let _ = matcher.visit_at(pattern, mul.id(), closed_options(), |matched| {
            if !no_artifacts_or_overload(graph, &matched) {
                return Ok(true);
            }
            let transpose_id = capture_node(&matched, "permuted")?;
            let reshape_id = capture_node(&matched, "view")?;
            let sigmoid_id = capture_node(&matched, "gate")?;
            let reshape = graph.node(reshape_id);
            let sigmoid = graph.node(sigmoid_id);
            let view = capture_value(&matched, "view")?;
            let gate = capture_value(&matched, "gate")?;
            let data = capture_value(&matched, "data")?;
            let output = capture_value(&matched, "out")?;
            let r2_shape = capture_value(&matched, "r2_shape")?;
            let input = match layout {
                HeadView::Flat => capture_value(&matched, "flat")?,
                HeadView::Grouped => view,
            };
            let Some((source, geometry @ [groups, channels, width])) =
                head_view(graph, input, layout)
            else {
                return Ok(true);
            };
            let Some(elements) = groups
                .checked_mul(channels)
                .and_then(|n| n.checked_mul(width))
                .and_then(|n| usize::try_from(n).ok())
            else {
                return Ok(true);
            };
            if !sigmoid.attributes.is_empty()
                || !reshape.attributes.is_empty()
                || !graph.is_constant_initializer(r2_shape)
                || [data, output, gate, view].into_iter().any(|value| {
                    graph.value(value).dtype() != DataType::Float32
                        || logical_shape(graph, value)
                            .ok()
                            .and_then(|shape| nxrt_ir::checked_numel(&shape))
                            != Some(elements)
                })
                || logical_shape(graph, data).ok() != logical_shape(graph, output).ok()
                || logical_shape(graph, gate).ok() != logical_shape(graph, output).ok()
            {
                return Ok(true);
            }
            let mut skipped = vec![transpose_id, reshape_id, sigmoid_id];
            if matches!(layout, HeadView::Flat) {
                skipped.push(capture_node(&matched, "flat")?);
            }
            found = Some((source, data, output, geometry, skipped));
            Ok(false)
        });
        if found.is_some() {
            return found;
        }
    }
    None
}

struct RouterProjection {
    scores: ValueId,
    weights: ValueId,
    indices: ValueId,
    channels: usize,
    k: usize,
    floor: f32,
    skipped: [NodeId; 4],
}

fn router_projection(
    graph: &Graph,
    matched: &nxrt_ir::pattern::Match<'_>,
) -> Option<(NodeId, RouterProjection)> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let opset_ok = |node: &Node, version| {
        node.is_default_domain() && graph.effective_opset(node).is_some_and(|v| v >= version)
    };
    let softmax = graph.node(capture_node(matched, "soft").ok()?);
    let top = graph.node(capture_node(matched, "selected").ok()?);
    let reduction = graph.node(capture_node(matched, "sum").ok()?);
    let clip = graph.node(capture_node(matched, "clamped").ok()?);
    let divide = graph.node(capture_node(matched, "weights").ok()?);
    let scores = capture_value(matched, "scores").ok()?;
    let soft = capture_value(matched, "soft").ok()?;
    let selected = capture_value(matched, "selected").ok()?;
    let indices = capture_value(matched, "indices").ok()?;
    let sum = capture_value(matched, "sum").ok()?;
    let clamped = capture_value(matched, "clamped").ok()?;
    let minimum = capture_value(matched, "minimum").ok()?;
    let weights = capture_value(matched, "weights").ok()?;

    let [rows, channels] = *logical_shape(graph, scores).ok()?.as_slice() else {
        return None;
    };
    let [k] = *constant_i64(graph, top, 1).ok()?.as_slice() else {
        return None;
    };
    let k = usize::try_from(k).ok()?;
    if !opset_ok(top, 11)
        || !opset_ok(softmax, 13)
        || !opset_ok(reduction, 13)
        || !opset_ok(clip, 11)
        || !opset_ok(divide, 7)
        || rows == 0
        || !(128..=1024).contains(&channels)
        || !channels.is_multiple_of(128)
        || !(4..=16).contains(&k)
        || !k.is_multiple_of(4)
        || !top
            .attributes
            .iter()
            .all(|(key, value)| match key.as_str() {
                "axis" => matches!(value.as_int(), Some(-1 | 1)),
                "largest" | "sorted" => value.as_int() == Some(1),
                _ => false,
            })
        || !softmax
            .attributes
            .iter()
            .all(|(key, value)| key == "axis" && matches!(value.as_int(), Some(-1 | 1)))
        || !reduction
            .attributes
            .iter()
            .all(|(key, val)| key == "keepdims" && val.as_int() == Some(1))
        || !matches!(
            constant_i64(graph, reduction, 1).ok()?.as_slice(),
            [-1] | [1]
        )
        || !clip.attributes.is_empty()
        || !divide.attributes.is_empty()
        || graph.value(indices).dtype() != DataType::Int64
        || !graph.is_constant_initializer(minimum)
    {
        return None;
    }
    let WeightRef::Inline(floor) = graph.initializers().get(&minimum)? else {
        return None;
    };
    if floor.dtype != DataType::Float32 {
        return None;
    }
    let [floor] = *nxrt_ir::read_vec_le::<f32>(&floor.data).ok()?.as_slice() else {
        return None;
    };
    if !floor.is_finite()
        || floor <= 0.0
        || [scores, soft, selected, sum, clamped, weights]
            .into_iter()
            .any(|v| graph.value(v).dtype() != DataType::Float32)
        || logical_shape(graph, soft).ok()? != [rows, channels]
        || logical_shape(graph, selected).ok()? != [rows, k]
        || logical_shape(graph, sum).ok()? != [rows, 1]
        || logical_shape(graph, clamped).ok()? != [rows, 1]
        || logical_shape(graph, indices).ok()? != [rows, k]
        || logical_shape(graph, weights).ok()? != [rows, k]
    {
        return None;
    }
    Some((
        top.id(),
        RouterProjection {
            scores,
            weights,
            indices,
            channels,
            k,
            floor,
            skipped: [softmax.id(), reduction.id(), clip.id(), divide.id()],
        },
    ))
}

#[derive(Clone, Copy)]
enum HeadView {
    Flat,
    Grouped,
}

fn packed_head_view(graph: &Graph, input: ValueId) -> Option<(ValueId, [i32; 3])> {
    head_view(graph, input, HeadView::Flat)
}

fn head_view(graph: &Graph, input: ValueId, layout: HeadView) -> Option<(ValueId, [i32; 3])> {
    let producer = |value| {
        graph
            .value(value)
            .producer()
            .and_then(|id| graph.try_node(id))
    };
    let reshape = producer(input)?;
    let [Some(permuted), Some(_)] = reshape.inputs() else {
        return None;
    };
    if !reshape.is_default_domain()
        || reshape.op_type != "Reshape"
        || !reshape.overload.is_empty()
        || reshape.has_runtime_artifact()
        || !reshape.attributes.is_empty()
    {
        return None;
    }
    let permute = producer(*permuted)?;
    let [Some(source)] = permute.inputs() else {
        return None;
    };
    if !permute.is_default_domain()
        || permute.op_type != "Transpose"
        || !permute.overload.is_empty()
        || permute.has_runtime_artifact()
        || permute.attributes.len() != 1
        || permute.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 1, 3, 2, 4])
        || [input, *permuted, *source]
            .iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let source_shape = logical_shape(graph, *source).ok()?;
    let [1, 1, groups, channels, width] = source_shape.as_slice() else {
        return None;
    };
    let heads = groups.checked_mul(*channels)?;
    let permuted_shape = [1, 1, *channels, *groups, *width];
    if *groups < 2
        || *channels < 2
        || !width.is_multiple_of(4)
        || logical_shape(graph, *permuted).ok()? != permuted_shape
    {
        return None;
    }
    let target = constant_i64(graph, reshape, 1).ok()?;
    let actual = logical_shape(graph, input).ok()?;
    let expected = match layout {
        HeadView::Flat => vec![1, 1, heads.checked_mul(*width)?],
        HeadView::Grouped => vec![1, 1, heads, *width],
    };
    if actual != expected
        || nxrt_ir::shape_transform::reshape(&permuted_shape, &target, false).ok()? != expected
    {
        return None;
    }
    Some((
        *source,
        [
            i32::try_from(*groups).ok()?,
            i32::try_from(*channels).ok()?,
            i32::try_from(*width).ok()?,
        ],
    ))
}

fn emit(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
    projection_view: Option<[i32; 3]>,
) -> Result<Value> {
    if is_drift_op(node, super::visibility::OP) {
        let ([indices], [Some(index_id)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "index visibility requires one tensor"));
        };
        if graph.value(*index_id).dtype() != DataType::Int64
            || graph.value(output).dtype() != DataType::Bool
        {
            return Err(unsupported(
                node,
                "index visibility requires INT64 indices and BOOL output",
            ));
        }
        return super::visibility::emit(builder, indices, tensor(graph, output)?)
            .map_err(|error| unsupported(node, error));
    }
    if node.domain() == nxrt_ir::RUNTIME_DOMAIN
        && node.op_type == nxrt_optimizer::rank_histogram::OP
        && node.version == Some(1)
    {
        let ([counts, ranks], [Some(c), Some(r)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "rank lookup requires counts and ranks"));
        };
        return super::rank_lookup::emit(
            builder,
            counts,
            ranks,
            &logical_shape(graph, *c)?,
            &logical_shape(graph, *r)?,
            tensor(graph, output)?,
        )
        .map_err(|error| unsupported(node, error));
    }
    if is_drift_op(node, super::stream_writeback::MIX_OP) {
        let [projection, input] = inputs else {
            return Err(unsupported(
                node,
                "stream mix requires a projection and input",
            ));
        };
        let Some(order @ (0 | 1)) = node.attr("gate_first").and_then(|value| value.as_int()) else {
            return Err(unsupported(
                node,
                "stream mix requires the original multiply order",
            ));
        };
        if node
            .input_values()
            .chain([output])
            .any(|id| graph.value(id).dtype() != DataType::Float32)
        {
            return Err(unsupported(node, "stream mix requires FP32 tensors"));
        }
        let gate_first = order == 1;
        return super::stream_writeback::emit_mix(
            builder,
            projection,
            input,
            tensor(graph, output)?,
            gate_first,
        );
    }
    if is_drift_op(node, super::stream_writeback::OP) {
        let (original, block, gates, second_block) = match inputs {
            [original, block, gates] => (original, block, gates, None),
            [original, block, gates, second] => (original, block, gates, Some(second)),
            _ => {
                return Err(unsupported(
                    node,
                    "stream writeback requires three or four inputs",
                ));
            }
        };
        let expected = tensor(graph, output)?;
        let order = node
            .attr("order")
            .and_then(|value| value.as_int())
            .ok_or_else(|| {
                unsupported(node, "stream writeback requires the original operand order")
            })?;
        let [batch, height, width, channels] = expected.shape();
        if channels % 16 != 0
            || original.shape() != expected.shape()
            || block.shape() != [batch, height, width, channels / 4]
            || gates.shape() != [batch, height, width, 4]
            || second_block.is_some_and(|value| value.shape() != block.shape())
            || node
                .input_values()
                .chain([output])
                .any(|id| graph.value(id).dtype() != DataType::Float32)
        {
            return Err(unsupported(
                node,
                "stream writeback requires matching FP32 leading coordinates and four aligned streams",
            ));
        }
        return super::stream_writeback::emit(
            builder,
            original,
            block,
            gates,
            second_block,
            expected,
            order,
            None,
        );
    }
    if crate::packed_matmul::accepts_graph(node) {
        let ([activation, weights], [Some(x), Some(w)]) = (inputs, node.inputs()) else {
            return Err(unsupported(
                node,
                "packed projection requires an activation and a weight",
            ));
        };
        if graph.value(*x).dtype() != DataType::Float32
            || !matches!(
                graph.value(*w).dtype(),
                DataType::Uint8 | DataType::BFloat16 | DataType::Float16
            )
            || graph.value(output).dtype() != DataType::Float32
        {
            return Err(unsupported(
                node,
                "packed projection requires FP32 activation and output and quantized or half weights",
            ));
        }
        return crate::packed_matmul::emit_graph(
            builder,
            node,
            activation,
            weights,
            &logical_shape(graph, *x)?,
            (graph.value(*w).dtype(), &logical_shape(graph, *w)?),
            &logical_shape(graph, output)?,
            subgroup,
            projection_view,
        );
    }
    let version = graph
        .effective_opset(node)
        .filter(|_| {
            node.is_default_domain() && node.overload.is_empty() && !node.has_runtime_artifact()
        })
        .ok_or_else(|| unsupported(node, "requires a standard ONNX operator"))?;
    if let Some(target) = crate::cast::cast_target(node, version)
        && let ([input], [Some(source)]) = (inputs, node.inputs())
    {
        let shape = logical_shape(graph, *source)?;
        if target != graph.value(output).dtype() || shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "Cast type or shape differs from the declaration",
            ));
        }
        let dtype = graph.value(*source).dtype();
        if dtype == target {
            return Ok(input.clone());
        }
        if dtype == DataType::Bool && matches!(target, DataType::Float32 | DataType::Int64) {
            let count = nxrt_ir::checked_numel(&shape)
                .ok_or_else(|| unsupported(node, "Cast element count overflows"))?;
            return crate::cast::emit_graph_bool(
                builder,
                input,
                target,
                tensor(graph, output)?,
                count,
            )
            .map_err(|error| unsupported(node, error));
        }
        if let (
            DataType::Float32,
            narrow @ (DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN),
        )
        | (
            narrow @ (DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN),
            DataType::Float32,
        ) = (dtype, target)
        {
            let count = nxrt_ir::checked_numel(&shape)
                .ok_or_else(|| unsupported(node, "Cast element count overflows"))?;
            return crate::cast::emit_graph_packed_float(
                builder,
                input,
                narrow,
                tensor(graph, output)?,
                count,
                target == DataType::Float32,
            )
            .map_err(|error| unsupported(node, error));
        }
        if dtype == DataType::Int64 && matches!(target, DataType::Float32 | DataType::Bool) {
            let count = nxrt_ir::checked_numel(&shape)
                .ok_or_else(|| unsupported(node, "Cast element count overflows"))?;
            return crate::cast::emit_graph_int64(
                builder,
                target,
                input,
                tensor(graph, output)?,
                count,
            )
            .map_err(|error| unsupported(node, error));
        }
        return Err(unsupported(
            node,
            format!("Cast from {dtype:?} to {target:?} is unavailable"),
        ));
    }
    if is_static_view(node) {
        let [input] = inputs else {
            return Err(unsupported(node, "expected one data operand"));
        };
        return emit_view(graph, builder, node, input, output, version);
    }
    if let Some(spec) = graph_reduction(graph, node) {
        let ([input], Some(data)) = (inputs, node.input_values().next()) else {
            return Err(unsupported(node, "expected one data operand for reduction"));
        };
        let dtype = graph.value(data).dtype();
        if spec.graph_int64_scan() {
            let shape = logical_shape(graph, data)?;
            if dtype != DataType::Int64
                || graph.value(output).dtype() != dtype
                || shape != logical_shape(graph, output)?
            {
                return Err(unsupported(
                    node,
                    "whole-graph CumSum needs matching INT64 shapes",
                ));
            }
            let axis = constant_i64_tensor(graph, node, 1, 0)?[0];
            return spec
                .emit_graph_int64_scan(builder, input, &shape, axis)
                .map_err(|error| unsupported(node, error));
        }
        if graph.value(output).dtype() != dtype
            || !(dtype == DataType::Float32
                || (dtype == DataType::Int64 && spec.graph_int64_extreme()))
        {
            return Err(unsupported(
                node,
                "whole-graph reduction requires FP32 data or INT64 extrema",
            ));
        }
        let axes = match node.inputs().get(1).copied().flatten() {
            Some(_) => Some(constant_i64(graph, node, 1)?),
            None => None,
        };
        let shape = logical_shape(graph, data)?;
        let (mask, reduced_shape, collapsed) = spec
            .graph_axes_collapsed(&shape, axes.as_deref())
            .map_err(|error| unsupported(node, error))?;
        if reduced_shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "reduction result disagrees with the declared shape",
            ));
        }
        let result = if mask == 0 {
            if spec.graph_l2()
                && dtype == DataType::Float32
                && !(shape.is_empty() && spec.is_noop_empty_axes())
                && !(axes.as_deref().is_some_and(|a| a.is_empty()) && spec.is_noop_empty_axes())
            {
                // Scalar ReduceL2 (or empty-axes ReduceL2 with noop_with_empty_axes=0)
                // still computes sqrt(x^2) = |x|, never returning negative values unchanged.
                if shape.is_empty() {
                    builder.unary(Unary::Abs, input)?
                } else {
                    input.clone()
                }
            } else {
                input.clone()
            }
        } else if dtype == DataType::Int64 {
            if shape.len() > 4 {
                return Err(unsupported(
                    node,
                    "INT64 reduction requires a rank-four logical shape",
                ));
            }
            spec.emit_graph_int64(builder, input, &shape, &reduced_shape, mask)
                .map_err(|error| unsupported(node, error))?
        } else {
            let collapsed_wire = crate::bhwc(&collapsed).ok_or_else(|| {
                unsupported(node, "collapsed reduction shape exceeds BHWC limits")
            })?;
            let prepared = if input.shape() == collapsed_wire {
                input.clone()
            } else {
                builder.reshape(input, collapsed_wire)?
            };
            if spec.graph_l2() {
                emit_graph_reduce_l2(builder, &prepared, mask)?
            } else {
                builder.reduce(
                    spec.graph_primitive().expect("admitted primitive"),
                    &prepared,
                    mask,
                )?
            }
        };
        let expected = tensor(graph, output)?.shape();
        return if result.shape() == expected {
            Ok(result)
        } else {
            builder.reshape(&result, expected)
        };
    }
    if node.op_type == "Concat" && version >= 4 && node.attributes.len() == 1 {
        let dtype = graph.value(output).dtype();
        if !matches!(dtype, DataType::Float32 | DataType::Int64 | DataType::Bool)
            || node
                .input_values()
                .any(|id| graph.value(id).dtype() != dtype)
        {
            return Err(unsupported(
                node,
                "Concat requires a common FP32, INT64, or BOOL type",
            ));
        }
        let shapes = node
            .input_values()
            .map(|id| logical_shape(graph, id))
            .collect::<Result<Vec<_>>>()?;
        let (axis, shape) = node
            .attr("axis")
            .and_then(|attr| attr.as_int())
            .and_then(|axis| crate::concat::output_shape(axis, &shapes))
            .ok_or_else(|| unsupported(node, "Concat axis or operand shapes are invalid"))?;
        if shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "Concat result differs from the declared shape",
            ));
        }
        if shape.len() <= 4 {
            return builder.concat(inputs, 4 - shape.len() + axis);
        }
        let axes = retained_axes(&shape);
        if dtype != DataType::Float32 {
            return Err(unsupported(node, "rank above four requires FP32 Concat"));
        }
        if inputs.len() == 1 {
            return Ok(inputs[0].clone());
        }
        let slot = axes
            .iter()
            .position(|&candidate| candidate == axis)
            .ok_or_else(|| unsupported(node, "Concat axis is absent from the output layout"))?;
        let operands = inputs
            .iter()
            .zip(&shapes)
            .map(|(value, input)| {
                let wire = aligned_wire(input, &shape)
                    .ok_or_else(|| unsupported(node, "Concat exceeds BHWC limits"))?;
                builder.reshape(value, wire)
            })
            .collect::<Result<Vec<_>>>()?;
        return builder.concat(&operands, 4 - axes.len() + slot);
    }
    if let Some(op) = crate::SelectOp::for_node(node, version)
        && let Some(result) = emit_selection(graph, builder, node, op, inputs, output)?
    {
        return Ok(result);
    }
    if graph.value(output).dtype() == DataType::Int64
        && let Some(code) = crate::bitwise::integer_arithmetic(node, version)
            .map(|op| op.integer)
            .or_else(|| {
                matches!(node.op_type.as_str(), "BitwiseXor" | "Mod")
                    .then(|| crate::bitwise::Bitwise::opcode(node, version))
                    .flatten()
            })
    {
        let ([left, right], [Some(a), Some(b)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "INT64 arithmetic needs two input values"));
        };
        if [*a, *b]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Int64)
        {
            return Err(unsupported(node, "INT64 arithmetic needs INT64 operands"));
        }
        let shape =
            nxrt_ir::broadcast_shapes(&logical_shape(graph, *a)?, &logical_shape(graph, *b)?)
                .map_err(|error| unsupported(node, error))?;
        if shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "INT64 broadcast result differs from the declared shape",
            ));
        }
        let tensor = tensor(graph, output)?;
        let left = expand_wire(builder, left, tensor.shape())?;
        let right = expand_wire(builder, right, tensor.shape())?;
        let source = crate::select_shader::int64_arithmetic_source(code)?;
        // SAFETY: the shared signed-word shader reads paired INT64 words in
        // operands expanded to the exact validated output geometry.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"left", &left), (c"right", &right)],
                &[(c"output", tensor)],
                None,
                None,
            )
        }?;
        return Ok(result[0].clone());
    }
    let dtype = graph.value(output).dtype();
    if crate::elementwise::narrow_add_ports(node, graph, version).is_some() {
        let ([left, right], [Some(a), Some(b)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "narrow Add requires two inputs"));
        };
        let geometry =
            NarrowAddGeometry::checked(&logical_shape(graph, *a)?, &logical_shape(graph, *b)?)
                .map_err(|error| unsupported(node, error))?;
        let NarrowAddGeometry::Dense(geometry) = geometry else {
            return Err(unsupported(
                node,
                "empty narrow Add requires per-node dispatch",
            ));
        };
        if geometry.output != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "narrow Add broadcast result differs from the declared shape",
            ));
        }
        let mut unpack = |value, shape: [i32; 4]| {
            crate::cast::emit_graph_packed_float(
                builder,
                value,
                dtype,
                Tensor::new(shape, Scalar::F32)?,
                shape.into_iter().map(|n| n as usize).product(),
                true,
            )
        };
        let left = unpack(left, geometry.left)?;
        let right = unpack(right, geometry.right)?;
        let sum = broadcast_binary(builder, node, Binary::Add, &left, &right)?;
        return crate::cast::emit_graph_packed_float(
            builder,
            &sum,
            dtype,
            tensor(graph, output)?,
            geometry
                .output_bhwc
                .into_iter()
                .map(|n| n as usize)
                .product(),
            false,
        )
        .map_err(|error| unsupported(node, error));
    }
    if node.op_type == "Transpose"
        && node
            .input_values()
            .any(|id| is_flat_packed_float(graph.value(id).dtype()))
    {
        if let [input] = inputs
            && packed_transpose_keeps_element_order(graph, node)
        {
            return Ok(input.clone());
        }
        return Err(unsupported(
            node,
            "packed float Transpose must preserve logical element order",
        ));
    }
    if node
        .input_values()
        .chain([output])
        .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return Err(unsupported(node, "this operator requires FP32 tensors"));
    }
    let first = logical_shape(
        graph,
        node.input_values()
            .next()
            .ok_or_else(|| unsupported(node, "no operands"))?,
    )?;
    if node.op_type == "Clip" {
        let shapes = node
            .input_values()
            .map(|id| logical_shape(graph, id))
            .collect::<Result<Vec<_>>>()?;
        let spec = crate::region::Clip::new_graph(node, version, &shapes)
            .ok_or_else(|| unsupported(node, "invalid Clip signature or nonscalar bounds"))?;
        if first != logical_shape(graph, output)? {
            return Err(unsupported(node, "Clip must preserve its input shape"));
        }
        return spec
            .emit_graph(builder, inputs)
            .map_err(|error| unsupported(node, error));
    }
    if crate::rotary::Rotary::accepts_graph_node(node, version) {
        let mut shapes = Vec::with_capacity(node.inputs().len());
        let mut dtypes = Vec::with_capacity(node.inputs().len());
        for slot in node.inputs() {
            if let Some(id) = slot {
                shapes.push(logical_shape(graph, *id)?);
                dtypes.push(graph.value(*id).dtype());
            } else {
                shapes.push(Vec::new());
                dtypes.push(DataType::Float32);
            }
        }
        return crate::rotary::Rotary::emit_graph(builder, node, version, inputs, &shapes, &dtypes)
            .map_err(|error| unsupported(node, error));
    }
    if is_graph_resize(graph, node) {
        let [x] = inputs else {
            return Err(unsupported(node, "Resize expects one data operand"));
        };
        return emit_graph_resize(graph, builder, node, x, output);
    }
    if is_graph_conv_or_transpose(graph, node) {
        return emit_graph_conv_or_transpose(graph, builder, node, inputs, output, subgroup);
    }
    let rank = first.len();
    let kept = retained_axes(&first);
    let axis = |raw: i64| {
        if kept.len() > 4 {
            return None;
        }
        let rank = rank as i64;
        let normalized = if raw < 0 { raw + rank } else { raw };
        kept.iter()
            .position(|&axis| axis as i64 == normalized)
            .map(|slot| 4 - kept.len() + slot)
    };
    let attributes = &node.attributes;
    let value = match (node.op_type.as_str(), inputs) {
        ("MatMul", [a, b])
            if attributes.is_empty()
                && graph_float_matmul_fits_primitive(graph, node)
                && (2..=4).contains(&rank)
                && version >= 1
                && (2..=4).contains(
                    &logical_shape(graph, node.input_values().nth(1).unwrap())?.len(),
                ) =>
        {
            let a_sh = a.shape();
            let b_sh = b.shape();
            if a_sh[0] == 1
                && a_sh[1] == 1
                && b_sh[0] == 1
                && b_sh[1] == 1
                && a_sh[3] == b_sh[2]
                && a_sh[2] >= 32
                && a_sh[3] >= 64
                && a_sh[3] % 32 == 0
                && b_sh[3] >= 32
                && b_sh[3] % 4 == 0
                && node.input_values().all(|id| widened_f16(graph, id))
                && builder.supports_tensor_ops()?
                && builder.supports_x_workgroup(128)?
            {
                let rows = a_sh[2] as usize;
                let k = a_sh[3] as usize;
                let cols = b_sh[3] as usize;
                let blocks = k / 32;
                let source = format!(
                    r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[1024];
  threadgroup half* As = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* Bs = As + 32 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 32;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_k = local >> 2;
  int b_vec = local & 3;
  int r_in = row0 + a_row;
  int slice0 = col0 >> 2;
  int b_slices = args.b.Slices();
  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  int ao = a_row * 32 + a_vec * 8;
  int bo = b_k * 32 + b_vec * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup half4*>(As + ao) = half4((r_in < {rows}) ? args.a.Read(r_in, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4((r_in < {rows}) ? args.a.Read(r_in, 0, k_slice + 1) : float4(0.0f));
    int k_row = block * 32 + b_k;
    int cs0 = slice0 + b_vec * 2;
    int cs1 = cs0 + 1;
    *reinterpret_cast<threadgroup half4*>(Bs + bo) = half4((cs0 < b_slices) ? args.b.Read(k_row, 0, cs0) : float4(0.0f));
    *reinterpret_cast<threadgroup half4*>(Bs + bo + 4) = half4((cs1 < b_slices) ? args.b.Read(k_row, 0, cs1) : float4(0.0f));
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA, tB, c0);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(32, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in < {rows}) {{
    for (int p = 0; p < 2; ++p) {{
      int s = slice0 + a_vec * 2 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 32 + (a_vec * 2 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
                );
                // SAFETY: 128-thread workgroups cover disjoint 32x32 output tiles.
                unsafe {
                    builder.shader(
                        &source,
                        &[(c"a", a), (c"b", b)],
                        &[(
                            c"output",
                            Tensor::new([1, 1, rows as i32, cols as i32], Scalar::F32)?,
                        )],
                        Some([128, rows.div_ceil(32) as u32, cols.div_ceil(32) as u32]),
                        Some([128, 1, 1]),
                    )
                }
                .map(|mut outs| outs.pop().expect("matmul output"))
            } else {
                builder.matmul(a, b)
            }
        }
        (op @ ("Add" | "Mul" | "Sub" | "Div" | "Min" | "Max"), [a, b])
            if attributes.is_empty()
                && version >= if matches!(op, "Min" | "Max") { 8 } else { 7 } =>
        {
            let op = match node.op_type.as_str() {
                "Add" => Binary::Add,
                "Mul" => Binary::Mul,
                "Sub" => Binary::Sub,
                "Min" => Binary::Min,
                "Max" => Binary::Max,
                _ => Binary::Div,
            };
            let rhs = logical_shape(graph, node.input_values().nth(1).unwrap())?;
            let shape = nxrt_ir::broadcast_shapes(&first, &rhs)
                .map_err(|error| unsupported(node, error))?;
            if shape != logical_shape(graph, output)? {
                return Err(unsupported(
                    node,
                    "binary broadcast shape differs from the declaration",
                ));
            }
            if shape.len() > 4 {
                let align = |input| {
                    aligned_wire(input, &shape)
                        .ok_or_else(|| unsupported(node, "broadcast exceeds BHWC limits"))
                };
                let left = builder.reshape(a, align(&first)?)?;
                let right = builder.reshape(b, align(&rhs)?)?;
                broadcast_binary(builder, node, op, &left, &right)
            } else {
                broadcast_binary(builder, node, op, a, b)
            }
        }
        ("Gelu", [x]) if version >= 20 => {
            let approx = node
                .attr("approximate")
                .and_then(|a| a.as_str())
                .unwrap_or("none");
            let [b, h, w, c] = x.shape();
            let slices = (c as usize).div_ceil(4) as u32;
            let body = match approx {
                "tanh" => {
                    r#"
  float4 v = args.src.Read(x, y, s, b);
  float4 k = ucl::Init<float4>(0.7978845608f) * (v + ucl::Init<float4>(0.044715f) * v * v * v);
  float4 res = select(ucl::Init<float4>(0.5f) * v * (ucl::Init<float4>(1.0f) + tanh(k)), ucl::Init<float4>(0.0f), isinf(v) && (v < ucl::Init<float4>(0.0f)));
  args.output.Write(res, x, y, s, b);
"#
                }
                "none" => {
                    r#"
  float4 v = args.src.Read(x, y, s, b);
  float4 z = fabs(v) * ucl::Init<float4>(0.7071067811865475f);
  float4 t = ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + ucl::Init<float4>(0.3275911f) * z);
  float4 poly = t * (ucl::Init<float4>(0.254829592f) + t * (ucl::Init<float4>(-0.284496736f) + t * (ucl::Init<float4>(1.421413741f) + t * (ucl::Init<float4>(-1.453152027f) + t * ucl::Init<float4>(1.061405429f)))));
  float4 erf_abs = ucl::Init<float4>(1.0f) - poly * exp(-z * z);
  float4 erf_v = copysign(erf_abs, v);
  float4 res = select(ucl::Init<float4>(0.5f) * v * (ucl::Init<float4>(1.0f) + erf_v), ucl::Init<float4>(0.0f), isinf(v) && (v < ucl::Init<float4>(0.0f)));
  args.output.Write(res, x, y, s, b);
"#
                }
                _ => return Err(unsupported(node, "unsupported Gelu approximate mode")),
            };
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int b_y = ucl::GetGlobalId<2>();
  int b = b_y / {h};
  int y = b_y % {h};
  if (s >= args.output.Slices() || x >= {w} || b >= {b}) return;
{body}}}
"#
            );
            // SAFETY: grid coordinates match exact `[b, h, w, c]` tensor bounds.
            unsafe {
                builder.shader(
                    &shader,
                    &[(c"src", x)],
                    &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                    Some([slices, w as u32, (b * h) as u32]),
                    None,
                )
            }
            .map(|mut outs| outs.pop().expect("gelu output"))
        }
        ("LayerNormalization", [x, scale] | [x, scale, _])
            if version >= 17
                && node.outputs().len() == 1
                && node
                    .attr("stash_type")
                    .and_then(|a| a.as_int())
                    .unwrap_or(1)
                    == 1 =>
        {
            let raw_axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1);
            let norm_axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank)
                .map_err(|error| unsupported(node, error))?[0];
            let eps = node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5);
            if !eps.is_finite() || eps < 0.0 || kept.len() > 4 {
                return Err(unsupported(
                    node,
                    "LayerNormalization invalid epsilon or rank",
                ));
            }
            let mut mask = 0u32;
            for (slot, &logical) in kept.iter().enumerate() {
                if logical >= norm_axis {
                    mask |= 1u32 << (4 - kept.len() + slot);
                }
            }
            let mean = builder.reduce(crate::drift::builder::Reduction::Mean, x, mask)?;
            let centered = builder.binary(Binary::Sub, x, &mean)?;
            let sq = builder.binary(Binary::Mul, &centered, &centered)?;
            let var = builder.reduce(crate::drift::builder::Reduction::Mean, &sq, mask)?;
            let eps_c = builder.constant(Tensor::new([1; 4], Scalar::F32)?, &eps.to_le_bytes())?;
            let var_eps = builder.binary(Binary::Add, &var, &eps_c)?;
            let std = builder.unary(Unary::Sqrt, &var_eps)?;
            let normed = builder.binary(Binary::Div, &centered, &std)?;
            let scale_shape = logical_shape(graph, node.inputs()[1].unwrap())?;
            let scale_wire = aligned_wire(&scale_shape, &first)
                .ok_or_else(|| unsupported(node, "LayerNormalization scale exceeds BHWC limits"))?;
            let scale_aligned = builder.reshape(scale, scale_wire)?;
            let scaled = builder.binary(Binary::Mul, &normed, &scale_aligned)?;
            if let Some(bias) = inputs.get(2) {
                let bias_shape = logical_shape(graph, node.inputs()[2].unwrap())?;
                let bias_wire = aligned_wire(&bias_shape, &first).ok_or_else(|| {
                    unsupported(node, "LayerNormalization bias exceeds BHWC limits")
                })?;
                let bias_aligned = builder.reshape(bias, bias_wire)?;
                builder.binary(Binary::Add, &scaled, &bias_aligned)
            } else {
                Ok(scaled)
            }
        }
        ("RMSNormalization", [x, scale]) => {
            let scale_shape = logical_shape(graph, node.input_values().nth(1).unwrap())?;
            let spec = crate::layer_normalization::graph_rms_fp32(node, graph, version)
                .ok_or_else(|| unsupported(node, format!("RMSNormalization cannot use input shape {first:?} with scale shape {scale_shape:?}; use broadcastable FP32 ports, FLOAT stash and a valid suffix axis")))?;
            let scale_wire = aligned_wire(&scale_shape, &first)
                .ok_or_else(|| unsupported(node, "RMSNormalization scale exceeds BHWC limits"))?;
            let scale = builder.reshape(scale, scale_wire)?;
            spec.emit_graph_rms(builder, x, &scale, &kept, subgroup)
        }
        ("Swish", [x]) => {
            let alpha = crate::elementwise::swish_alpha(node, version)
                .ok_or_else(|| unsupported(node, "invalid Swish signature or alpha"))?;
            let alpha_bits = alpha.to_bits();
            let scale_expr = if alpha == 1.0 {
                "float4 s = v;".to_owned()
            } else {
                format!("float4 s = v * ucl::Reinterpret<uint, float>({alpha_bits}u);")
            };
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  int linear_x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  int b = linear_x / args.output.Width();
  int x = linear_x % args.output.Width();
  if (b >= args.output.Batch() || y >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 v = args.input.Read(x, y, slice, b);
  {scale_expr}
  float4 e = exp(-abs(s));
  float4 gate = select(e / (1.0f + e), 1.0f / (1.0f + e), s >= 0.0f);
  float4 result = v * gate;
  args.output.Write(result, x, y, slice, b);
}}
"#
            );
            // SAFETY: elementwise single-dispatch Swish reads and writes the same checked geometry.
            let result = unsafe {
                builder.shader(
                    &source,
                    &[(c"input", x)],
                    &[(c"output", tensor(graph, output)?)],
                    None,
                    None,
                )
            }?;
            Ok(result[0].clone())
        }
        ("Relu" | "Softplus" | "Cos" | "Sin", [x])
            if attributes.is_empty()
                && let Some(crate::Lowering::Elementwise {
                    code: opcode,
                    inputs: 1,
                }) = crate::opcode(node, version) =>
        {
            let shader = crate::unary_shader::shader_source(opcode)?;
            // SAFETY: this shared unary shader reads and writes the same checked geometry.
            let result = unsafe {
                builder.shader(
                    &shader,
                    &[(c"input", x)],
                    &[(c"output", tensor(graph, output)?)],
                    None,
                    None,
                )
            }?;
            Ok(result[0].clone())
        }
        ("Abs", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Abs, x),
        ("Sign", [x]) if attributes.is_empty() && version >= 9 => builder.unary(Unary::Sign, x),
        ("Neg", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Neg, x),
        ("Sqrt", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Sqrt, x),
        ("Sigmoid", [x]) if attributes.is_empty() && version >= 6 => {
            builder.unary(Unary::Sigmoid, x)
        }
        ("Softmax", [x])
            if version >= 13
                && rank > 0
                && axis(-1) == Some(3)
                && (attributes.is_empty()
                    || (attributes.len() == 1
                        && node.attr("axis").and_then(|a| a.as_int()).and_then(axis)
                            == Some(3))) =>
        {
            builder.softmax(x)
        }
        ("Transpose", [x])
            if version >= 1
                && (attributes.is_empty()
                    || (attributes.len() == 1 && node.attr("perm").is_some())) =>
        {
            let perm = if let Some(value) = node.attr("perm") {
                value
                    .as_ints()
                    .ok_or_else(|| unsupported(node, "perm must be an integer list"))?
                    .to_vec()
            } else {
                (0..rank as i64).rev().collect()
            };
            let unique: std::collections::HashSet<_> = perm.iter().copied().collect();
            if unique.len() != rank
                || perm.len() != rank
                || perm.iter().any(|&index| !(0..rank as i64).contains(&index))
            {
                return Err(unsupported(
                    node,
                    "perm must permute the logical input axes",
                ));
            }
            let shape: Vec<_> = perm.iter().map(|&axis| first[axis as usize]).collect();
            if shape != logical_shape(graph, output)? {
                return Err(unsupported(
                    node,
                    "Transpose shape differs from the declaration",
                ));
            }
            if kept.len() > 4 || retained_axes(&shape).len() > 4 {
                let target = tensor(graph, output)?.shape();
                emit_nd_transpose(builder, node, x, &first, &shape, &perm, target)
            } else {
                let shift = 4 - kept.len();
                let mut axes = [0, 1, 2, 3];
                let logical = perm
                    .into_iter()
                    .filter_map(|axis| kept.iter().position(|&index| index == axis as usize));
                for (target, index) in axes[shift..].iter_mut().zip(logical) {
                    *target = (shift + index) as u32;
                }
                builder.transpose(x, axes)
            }
        }
        _ => {
            return Err(unsupported(
                node,
                format!("unsupported signature at opset {version}"),
            ));
        }
    };
    value.map_err(|error| unsupported(node, error))
}

fn has_symbolic_shapes(graph: &Graph) -> bool {
    graph.values().values().any(|value| {
        value
            .tensor_shape()
            .is_some_and(|shape| shape.iter().any(|dim| !dim.is_static()))
    })
}

pub(crate) fn prepare(api: Api, graph: &Graph) -> Result<Box<dyn Kernel>> {
    prepare_partition(
        api,
        graph,
        crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
        None,
    )
}

pub(crate) fn prepare_partition(
    api: Api,
    graph: &Graph,
    chunk_limit: usize,
    row_compiler: Option<RowIndexCompiler>,
) -> Result<Box<dyn Kernel>> {
    if has_symbolic_shapes(graph) {
        if graph.inputs().iter().all(|&id| {
            graph
                .value(id)
                .tensor_shape()
                .is_some_and(|shape| shape.iter().all(|dim| dim.is_static()))
        }) {
            let mut concrete = graph.clone();
            infer_shapes(&mut concrete)?;
            return prepare_concrete(api, &concrete, chunk_limit, row_compiler.as_ref());
        }
        let host_alias_pairs = if api.borrow_host_buffer.is_some() {
            discover_host_alias_pairs(graph)
        } else {
            Vec::new()
        };
        return Ok(Box::new(SymbolicGraph {
            mapped_slots: if api.table().import_host_buffer.is_some() {
                mapped_weight_slots(graph)
            } else {
                Vec::new()
            },
            host_alias_pairs,
            api,
            graph: graph.clone(),
            chunk_limit,
            row_compiler,
            specializations: Mutex::new(Specializations::default()),
        }));
    }
    prepare_concrete(api, graph, chunk_limit, row_compiler.as_ref())
}

/// Whole-graph admission for ungrouped FP32 1D `Conv`/`ConvTranspose` (rank 3)
/// and ungrouped FP32 2D/3D `Conv` (rank 4/5, including `Cast(BF16|FP16->F32) -> Conv`).
fn is_graph_conv_or_transpose(graph: &Graph, node: &Node) -> bool {
    if !node.is_default_domain()
        || !matches!(node.op_type.as_str(), "Conv" | "ConvTranspose")
        || !matches!(node.inputs().len(), 2 | 3)
        || node.outputs().len() != 1
    {
        return false;
    }
    let (Some(Some(x_id)), Some(Some(w_id)), Some(Some(y_id))) = (
        node.inputs().first(),
        node.inputs().get(1),
        node.outputs().first(),
    ) else {
        return false;
    };
    let (xv, wv, yv) = (graph.value(*x_id), graph.value(*w_id), graph.value(*y_id));
    if xv.dtype() != DataType::Float32
        || wv.dtype() != DataType::Float32
        || yv.dtype() != DataType::Float32
    {
        return false;
    }
    if let Some(Some(b_id)) = node.inputs().get(2)
        && graph.value(*b_id).dtype() != DataType::Float32
    {
        return false;
    }
    let (Some(xs), Some(ws), Some(ys)) = (xv.tensor_shape(), wv.tensor_shape(), yv.tensor_shape())
    else {
        return false;
    };
    let rank = xs.len();
    if ws.len() != rank || ys.len() != rank {
        return false;
    }
    let rank_ok = if node.op_type == "ConvTranspose" {
        rank == 3
    } else {
        matches!(rank, 3..=5)
    };
    if !rank_ok {
        return false;
    }
    let group = node.attr("group").and_then(|a| a.as_int()).unwrap_or(1);
    if group < 1 || (rank == 3 && group != 1) {
        return false;
    }
    if node
        .attr("auto_pad")
        .and_then(|a| a.as_str())
        .is_some_and(|s| s != "NOTSET")
    {
        return false;
    }
    if node.op_type == "ConvTranspose"
        && (node.attr("output_shape").is_some()
            || node
                .attr("dilations")
                .and_then(|a| a.as_ints())
                .is_some_and(|d| d != [1]))
    {
        return false;
    }
    true
}

fn half_conv_cast_input(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    if graph.value(value).dtype() != DataType::Float32 || graph.outputs().contains(&value) {
        return None;
    }
    let prod_id = graph.value(value).producer()?;
    let prod = graph.node(prod_id);
    if !prod.is_default_domain()
        || prod.op_type != "Cast"
        || !prod.overload.is_empty()
        || prod.has_runtime_artifact()
    {
        return None;
    }
    let ([Some(raw_id)], [Some(out_id)]) = (prod.inputs(), prod.outputs()) else {
        return None;
    };
    if *out_id != value {
        return None;
    }
    let raw_dtype = graph.value(*raw_id).dtype();
    if !matches!(raw_dtype, DataType::BFloat16 | DataType::Float16) {
        return None;
    }
    let raw_shape = logical_shape(graph, *raw_id).ok()?;
    let numel = nxrt_ir::checked_numel(&raw_shape)?;
    if numel == 0 || !numel.is_multiple_of(2) {
        return None;
    }
    Some((*raw_id, raw_dtype))
}

fn half_conv_weight_source(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    let (raw_id, raw_dtype) = half_conv_cast_input(graph, value)?;
    let uses = graph.uses(value);
    if uses.is_empty() {
        return None;
    }
    let ok = uses.iter().all(|&(consumer_id, slot)| {
        let consumer = graph.node(consumer_id);
        slot == 1
            && is_graph_conv_or_transpose(graph, consumer)
            && consumer.op_type == "Conv"
            && consumer.attr("group").and_then(|a| a.as_int()).unwrap_or(1) == 1
            && consumer
                .inputs()
                .first()
                .copied()
                .flatten()
                .and_then(|x_id| graph.value(x_id).tensor_shape())
                .is_some_and(|s| matches!(s.len(), 4..=5))
    });
    ok.then_some((raw_id, raw_dtype))
}

/// Identifies `Cast(BF16|FP16 -> F32)` outputs consumed exclusively as weight
/// or bias operands of rank-4/5 ungrouped `Conv` nodes so whole-graph lowering
/// binds the raw half-precision port directly into `emit_graph_conv3d_half`.
/// Bias casts are only elided when every consumer Conv actually fuses its weight.
fn half_conv_source(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    if let Some(found) = half_conv_weight_source(graph, value) {
        return Some(found);
    }
    let (raw_id, raw_dtype) = half_conv_cast_input(graph, value)?;
    let uses = graph.uses(value);
    if uses.is_empty() {
        return None;
    }
    let ok = uses.iter().all(|&(consumer_id, slot)| {
        let consumer = graph.node(consumer_id);
        if !is_graph_conv_or_transpose(graph, consumer)
            || consumer.op_type != "Conv"
            || consumer.attr("group").and_then(|a| a.as_int()).unwrap_or(1) != 1
            || !matches!(slot, 1 | 2)
        {
            return false;
        }
        let Some(Some(x_id)) = consumer.inputs().first() else {
            return false;
        };
        if !graph
            .value(*x_id)
            .tensor_shape()
            .is_some_and(|s| matches!(s.len(), 4..=5))
        {
            return false;
        }
        if slot == 2 {
            // Bias can remain half only when the Conv weight itself actually fuses.
            consumer
                .inputs()
                .get(1)
                .copied()
                .flatten()
                .and_then(|w_id| half_conv_weight_source(graph, w_id))
                .is_some()
        } else {
            true
        }
    });
    ok.then_some((raw_id, raw_dtype))
}

fn half_conv_weight_casts(graph: &Graph) -> HashMap<ValueId, ValueId> {
    let mut casts = HashMap::new();
    for node in graph.nodes().values() {
        if !is_graph_conv_or_transpose(graph, node) || node.op_type != "Conv" {
            continue;
        }
        for slot in [1usize, 2usize] {
            if let Some(Some(id)) = node.inputs().get(slot)
                && let Some((raw_id, _)) = half_conv_source(graph, *id)
            {
                casts.insert(*id, raw_id);
            }
        }
    }
    casts
}

fn emit_graph_conv_or_transpose(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
) -> Result<Value> {
    let x_shape = logical_shape(graph, node.inputs()[0].unwrap())?;
    match x_shape.len() {
        3 => emit_graph_conv1d_or_transpose(graph, builder, node, inputs, output),
        4 | 5 if node.op_type == "Conv" => {
            emit_graph_conv2d_or_3d(graph, builder, node, inputs, output, subgroup)
        }
        _ => Err(unsupported(node, "unsupported Conv rank")),
    }
}

fn emit_graph_conv2d_or_3d(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
) -> Result<Value> {
    let (x, w, bias) = match inputs {
        [x, w] => (x, w, None),
        [x, w, b] => (x, w, Some(b)),
        _ => return Err(unsupported(node, "Conv expects 2 or 3 inputs")),
    };
    let x_id = node.inputs()[0].unwrap();
    let w_id = node.inputs()[1].unwrap();
    let b_id = node.inputs().get(2).copied().flatten();
    let x_shape = logical_shape(graph, x_id)?;
    let w_shape = logical_shape(graph, w_id)?;
    let y_shape = logical_shape(graph, output)?;
    let spatial_rank = x_shape.len() - 2;
    let (batch, ic, id, ih, iw, oc, w_ic, kd, kh, kw, out_b, out_oc, od, oh, ow) =
        match (x_shape.as_slice(), w_shape.as_slice(), y_shape.as_slice()) {
            ([b, ic, ih, iw], [oc, wic, kh, kw], [ob, ooc, oh, ow]) => (
                *b, *ic, 1usize, *ih, *iw, *oc, *wic, 1usize, *kh, *kw, *ob, *ooc, 1usize, *oh, *ow,
            ),
            ([b, ic, id, ih, iw], [oc, wic, kd, kh, kw], [ob, ooc, od, oh, ow]) => (
                *b, *ic, *id, *ih, *iw, *oc, *wic, *kd, *kh, *kw, *ob, *ooc, *od, *oh, *ow,
            ),
            _ => return Err(unsupported(node, "Conv expects rank 4 or 5 tensors")),
        };
    let group = usize::try_from(node.attr("group").and_then(|a| a.as_int()).unwrap_or(1))
        .ok()
        .filter(|&g| g >= 1)
        .ok_or_else(|| unsupported(node, "Conv invalid group"))?;
    if batch == 0
        || out_b != batch
        || ic == 0
        || !ic.is_multiple_of(group)
        || w_ic != ic / group
        || oc == 0
        || !oc.is_multiple_of(group)
        || out_oc != oc
        || id == 0
        || ih == 0
        || iw == 0
        || kd == 0
        || kh == 0
        || kw == 0
        || od == 0
        || oh == 0
        || ow == 0
    {
        return Err(unsupported(node, "Conv dimension mismatch or empty tensor"));
    }
    let read_spatial = |name: &str, default: i64| -> Result<[i32; 3]> {
        let vals = node
            .attr(name)
            .and_then(|a| a.as_ints())
            .map(|v| v.to_vec())
            .unwrap_or_else(|| vec![default; spatial_rank]);
        if vals.len() != spatial_rank {
            return Err(unsupported(node, format!("Conv invalid {name} length")));
        }
        let to_i32 = |v: i64| {
            i32::try_from(v)
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| unsupported(node, format!("Conv invalid {name}")))
        };
        if spatial_rank == 2 {
            Ok([1, to_i32(vals[0])?, to_i32(vals[1])?])
        } else {
            Ok([to_i32(vals[0])?, to_i32(vals[1])?, to_i32(vals[2])?])
        }
    };
    let strides = read_spatial("strides", 1)?;
    let dilations = read_spatial("dilations", 1)?;
    let pads_raw = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .map(|v| v.to_vec())
        .unwrap_or_else(|| vec![0; spatial_rank * 2]);
    if pads_raw.len() != spatial_rank * 2 {
        return Err(unsupported(node, "Conv invalid pads length"));
    }
    let pad_i32 = |v: i64| {
        i32::try_from(v)
            .ok()
            .filter(|&n| n >= 0)
            .ok_or_else(|| unsupported(node, "Conv negative pad"))
    };
    let (pads_before, pads_after) = if spatial_rank == 2 {
        (
            [0, pad_i32(pads_raw[0])?, pad_i32(pads_raw[1])?],
            [0, pad_i32(pads_raw[2])?, pad_i32(pads_raw[3])?],
        )
    } else {
        (
            [
                pad_i32(pads_raw[0])?,
                pad_i32(pads_raw[1])?,
                pad_i32(pads_raw[2])?,
            ],
            [
                pad_i32(pads_raw[3])?,
                pad_i32(pads_raw[4])?,
                pad_i32(pads_raw[5])?,
            ],
        )
    };
    let in_dhw = [
        i32::try_from(id).map_err(|_| unsupported(node, "Conv id overflow"))?,
        i32::try_from(ih).map_err(|_| unsupported(node, "Conv ih overflow"))?,
        i32::try_from(iw).map_err(|_| unsupported(node, "Conv iw overflow"))?,
    ];
    let k_dhw = [
        i32::try_from(kd).map_err(|_| unsupported(node, "Conv kd overflow"))?,
        i32::try_from(kh).map_err(|_| unsupported(node, "Conv kh overflow"))?,
        i32::try_from(kw).map_err(|_| unsupported(node, "Conv kw overflow"))?,
    ];
    let out_dhw = [
        i32::try_from(od).map_err(|_| unsupported(node, "Conv od overflow"))?,
        i32::try_from(oh).map_err(|_| unsupported(node, "Conv oh overflow"))?,
        i32::try_from(ow).map_err(|_| unsupported(node, "Conv ow overflow"))?,
    ];
    for d in 0..3 {
        let eff_k = (k_dhw[d] as i64 - 1) * dilations[d] as i64 + 1;
        let numer = in_dhw[d] as i64 + pads_before[d] as i64 + pads_after[d] as i64 - eff_k;
        if numer < 0 || numer / strides[d] as i64 + 1 != out_dhw[d] as i64 {
            return Err(unsupported(node, "Conv output shape mismatch"));
        }
    }
    let b_i32 = i32::try_from(batch).map_err(|_| unsupported(node, "Conv batch overflow"))?;
    let ic_i32 = i32::try_from(ic).map_err(|_| unsupported(node, "Conv ic overflow"))?;
    let oc_i32 = i32::try_from(oc).map_err(|_| unsupported(node, "Conv oc overflow"))?;
    let id_ih = in_dhw[0]
        .checked_mul(in_dhw[1])
        .ok_or_else(|| unsupported(node, "Conv id*ih overflow"))?;
    let x_4d = builder.reshape(x, [b_i32, ic_i32, id_ih, in_dhw[2]])?;

    let conv_out = if let Some((_, w_dtype)) = half_conv_source(graph, w_id) {
        let bias_arg = match (bias, b_id) {
            (Some(b_val), Some(bid)) => {
                if let Some((_, b_dtype)) = half_conv_source(graph, bid) {
                    Some((b_val.clone(), b_dtype))
                } else {
                    Some((
                        builder.reshape(b_val, [1, oc_i32, 1, 1])?,
                        DataType::Float32,
                    ))
                }
            }
            _ => None,
        };
        let bias_ref = bias_arg.as_ref().map(|(v, dt)| (v, *dt));
        crate::region::spatial::emit_graph_conv3d_half(
            builder,
            subgroup,
            &x_4d,
            w,
            bias_ref,
            w_dtype,
            in_dhw,
            k_dhw,
            out_dhw,
            strides,
            dilations,
            pads_before,
            oc_i32,
        )?
    } else {
        let kd_kh = k_dhw[0]
            .checked_mul(k_dhw[1])
            .ok_or_else(|| unsupported(node, "Conv kd*kh overflow"))?;
        let w_ic_i32 = i32::try_from(w_ic).map_err(|_| unsupported(node, "Conv w_ic overflow"))?;
        let group_i32 =
            i32::try_from(group).map_err(|_| unsupported(node, "Conv group overflow"))?;
        let w_4d = builder.reshape(w, [oc_i32, w_ic_i32, kd_kh, k_dhw[2]])?;
        let b_4d = bias
            .map(|b_val| builder.reshape(b_val, [1, oc_i32, 1, 1]))
            .transpose()?;
        crate::region::spatial::emit_graph_conv3d(
            builder,
            subgroup,
            &x_4d,
            &w_4d,
            b_4d.as_ref(),
            in_dhw,
            k_dhw,
            out_dhw,
            strides,
            dilations,
            pads_before,
            group_i32,
        )?
    };
    let target = tensor(graph, output)?.shape();
    if conv_out.shape() == target {
        Ok(conv_out)
    } else {
        builder.reshape(&conv_out, target)
    }
}

fn constant_f32_vec(graph: &Graph, node: &Node, slot: usize) -> Result<Vec<f32>> {
    let id = node.inputs().get(slot).copied().flatten().ok_or_else(|| {
        unsupported(
            node,
            format!("input slot {slot} requires a constant 1D FP32 parameter"),
        )
    })?;
    if let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&id)
        && graph.is_constant_initializer(id)
    {
        if tensor.dtype != DataType::Float32
            || tensor.dims.len() != 1
            || tensor.checked_expected_bytes() != Some(tensor.data.len())
        {
            return Err(unsupported(
                node,
                format!("input slot {slot} has invalid FP32 parameter storage"),
            ));
        }
        return nxrt_ir::read_vec_le::<f32>(&tensor.data).map_err(|error| unsupported(node, error));
    }
    if let Some(producer_id) = graph.value(id).producer() {
        let producer = graph.node(producer_id);
        if producer.is_default_domain() && producer.op_type == "Constant" {
            if let Some(nxrt_ir::Attribute::Tensor(tensor)) = producer.attr("value") {
                if tensor.dtype != DataType::Float32
                    || tensor.dims.len() != 1
                    || tensor.checked_expected_bytes() != Some(tensor.data.len())
                {
                    return Err(unsupported(
                        node,
                        format!("input slot {slot} has invalid Constant FP32 parameter storage"),
                    ));
                }
                return nxrt_ir::read_vec_le::<f32>(&tensor.data)
                    .map_err(|error| unsupported(node, error));
            }
            if let Some(nxrt_ir::Attribute::Floats(values)) = producer.attr("value_floats") {
                return Ok(values.clone());
            }
        }
    }
    Err(unsupported(
        node,
        format!("input slot {slot} requires a constant 1D FP32 parameter"),
    ))
}

fn is_graph_resize(graph: &Graph, node: &Node) -> bool {
    if !node.is_default_domain()
        || node.op_type != "Resize"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || graph.effective_opset(node).unwrap_or(0) < 11
        || node.outputs().len() != 1
    {
        return false;
    }
    let (Some(Some(x_id)), Some(Some(y_id))) = (node.inputs().first(), node.outputs().first())
    else {
        return false;
    };
    if graph.value(*x_id).dtype() != DataType::Float32
        || graph.value(*y_id).dtype() != DataType::Float32
    {
        return false;
    }
    let mode = node
        .attr("mode")
        .and_then(|a| a.as_str())
        .unwrap_or("nearest");
    if mode != "nearest" {
        return false;
    }
    let coord_mode = node
        .attr("coordinate_transformation_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("half_pixel");
    if !matches!(
        coord_mode,
        "asymmetric" | "half_pixel" | "pytorch_half_pixel" | "align_corners"
    ) {
        return false;
    }
    let nearest_mode = node
        .attr("nearest_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("round_prefer_floor");
    if !matches!(nearest_mode, "floor" | "ceil" | "round_prefer_floor") {
        return false;
    }
    if node.attr("axes").is_some()
        || node
            .attr("keep_aspect_ratio_policy")
            .and_then(|a| a.as_str())
            .is_some_and(|s| s != "stretch")
        || node
            .attr("antialias")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0)
        || node
            .attr("exclude_outside")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0)
    {
        return false;
    }
    let has_scales = node.inputs().get(2).copied().flatten().is_some();
    let has_sizes = node.inputs().get(3).copied().flatten().is_some();
    if !has_scales && !has_sizes {
        return false;
    }
    if has_scales && constant_f32_vec(graph, node, 2).is_err() {
        return false;
    }
    if has_sizes && !has_static_int64_param(graph, node, 3) {
        return false;
    }
    true
}

fn emit_graph_resize(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    x: &Value,
    output: ValueId,
) -> Result<Value> {
    let x_id = node.inputs()[0].unwrap();
    let in_shape = logical_shape(graph, x_id)?;
    let out_shape = logical_shape(graph, output)?;
    if in_shape.len() != out_shape.len() || in_shape.contains(&0) || out_shape.contains(&0) {
        return Err(unsupported(node, "Resize rank mismatch or empty shape"));
    }
    let scales: Vec<f32> = if node.inputs().get(2).copied().flatten().is_some() {
        let s = constant_f32_vec(graph, node, 2)?;
        if s.len() != in_shape.len() || s.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(unsupported(node, "Resize invalid scales"));
        }
        s
    } else {
        let sizes = constant_i64(graph, node, 3)?;
        if sizes.len() != in_shape.len() {
            return Err(unsupported(node, "Resize invalid sizes"));
        }
        in_shape
            .iter()
            .zip(&sizes)
            .map(|(&i, &o)| o as f32 / i as f32)
            .collect()
    };
    let kept = retained_axes(&out_shape);
    if kept.len() > 4 {
        return Err(unsupported(node, "Resize exceeds four non-unit axes"));
    }
    let in_wire = aligned_wire(&in_shape, &out_shape)
        .ok_or_else(|| unsupported(node, "Resize input exceeds BHWC limits"))?;
    let out_wire = tensor(graph, output)?.shape();
    let x_aligned = if x.shape() == in_wire {
        x.clone()
    } else {
        builder.reshape(x, in_wire)?
    };
    let mut wire_scales = [1.0f32; 4];
    for (slot, &axis) in kept.iter().enumerate() {
        wire_scales[4 - kept.len() + slot] = scales[axis];
    }
    let coord_mode = node
        .attr("coordinate_transformation_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("half_pixel");
    let nearest_mode = node
        .attr("nearest_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("round_prefer_floor");
    let map_expr = |out_var: &str, in_dim: i32, out_dim: i32, scale: f32| -> String {
        if in_dim == out_dim && scale == 1.0 {
            return out_var.to_string();
        }
        let raw = match coord_mode {
            "asymmetric" => format!("(float({out_var}) / {scale:.9e}f)"),
            "half_pixel" => format!("((float({out_var}) + 0.5f) / {scale:.9e}f - 0.5f)"),
            "pytorch_half_pixel" => {
                if out_dim > 1 {
                    format!("((float({out_var}) + 0.5f) / {scale:.9e}f - 0.5f)")
                } else {
                    "0.0f".to_string()
                }
            }
            "align_corners" => {
                if out_dim > 1 {
                    format!(
                        "(float({out_var}) * float({in_m1}) / float({out_m1}))",
                        in_m1 = in_dim - 1,
                        out_m1 = out_dim - 1
                    )
                } else {
                    "0.0f".to_string()
                }
            }
            _ => unreachable!("validated coord_mode"),
        };
        let rounded = match nearest_mode {
            "floor" => format!("int(floor({raw}))"),
            "ceil" => format!("int(ceil({raw}))"),
            "round_prefer_floor" => format!("int(ceil({raw} - 0.5f))"),
            _ => unreachable!("validated nearest_mode"),
        };
        format!("clamp({rounded}, 0, {})", in_dim - 1)
    };
    let [ib, ih, iw, ic] = in_wire;
    let [ob, oh, ow, oc] = out_wire;
    let mb = map_expr("ob", ib, ob, wire_scales[0]);
    let my = map_expr("oy", ih, oh, wire_scales[1]);
    let mx = map_expr("ox", iw, ow, wire_scales[2]);
    let mc = map_expr("oc", ic, oc, wire_scales[3]);
    let slices = (oc as usize).div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  int ib = {mb};
  int iy = {my};
  int ix = {mx};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int oc = os * 4 + lane;
    if (oc >= {oc}) break;
    int ic_i = {mc};
    res[lane] = args.src.Read(ix, iy, ic_i / 4, ib)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: coordinates are clamped to `[0, in_dim - 1]` and output writes are bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", &x_aligned)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

fn emit_graph_split(
    graph: &Graph,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    node: &Node,
    opset: u64,
) -> Result<()> {
    if opset < 11 {
        return Err(unsupported(node, "Split requires opset >= 11"));
    }
    let Some(Some(input_id)) = node.inputs().first() else {
        return Err(unsupported(node, "Split missing data input"));
    };
    let dtype = graph.value(*input_id).dtype();
    if !matches!(dtype, DataType::Float32 | DataType::Int64 | DataType::Bool) {
        return Err(unsupported(node, "Split requires FP32, INT64, or BOOL"));
    }
    let shape = logical_shape(graph, *input_id)?;
    let rank = shape.len();
    let raw_axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0);
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank)
        .map_err(|error| unsupported(node, error))?[0];
    let num_outputs = node.outputs().len();
    if let Some(attr_n) = node.attr("num_outputs").and_then(|a| a.as_int())
        && attr_n as usize != num_outputs
    {
        return Err(unsupported(
            node,
            "Split num_outputs disagrees with output count",
        ));
    }
    let extent = shape[axis];
    let sizes: Vec<usize> = if node.inputs().get(1).copied().flatten().is_some() {
        constant_i64(graph, node, 1)?
            .into_iter()
            .map(|v| usize::try_from(v).map_err(|_| unsupported(node, "negative Split size")))
            .collect::<Result<Vec<_>>>()?
    } else if let Some(attr_split) = node.attr("split").and_then(|a| a.as_ints()) {
        attr_split
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| unsupported(node, "negative Split size")))
            .collect::<Result<Vec<_>>>()?
    } else {
        let chunk = extent.div_ceil(num_outputs);
        let mut remaining = extent;
        (0..num_outputs)
            .map(|_| {
                let take = remaining.min(chunk);
                remaining -= take;
                take
            })
            .collect()
    };
    if sizes.len() != num_outputs || sizes.iter().sum::<usize>() != extent {
        return Err(unsupported(node, "Split sizes do not partition axis"));
    }
    let kept = if dtype == DataType::Float32 {
        retained_axes(&shape)
    } else {
        (0..rank).collect()
    };
    if kept.len() > 4 {
        return Err(unsupported(node, "Split exceeds four non-unit axes"));
    }
    let input = bind_value(graph, builder, values, *input_id)?;
    let mut offset = 0usize;
    for (slot, &size) in sizes.iter().enumerate() {
        let Some(out_id) = node.outputs()[slot] else {
            offset += size;
            continue;
        };
        if graph.value(out_id).dtype() != dtype {
            return Err(unsupported(node, "Split output dtype mismatch"));
        }
        let mut expected = shape.clone();
        expected[axis] = size;
        if expected != logical_shape(graph, out_id)? || size == 0 {
            return Err(unsupported(node, "Split output shape mismatch or empty"));
        }
        let target = tensor(graph, out_id)?.shape();
        let sliced = if size == extent {
            input.clone()
        } else {
            let wire_pos = kept
                .iter()
                .position(|&a| a == axis)
                .ok_or_else(|| unsupported(node, "Split axis not retained in wire shape"))?;
            let wire_axis = 4 - kept.len() + wire_pos;
            let words = if dtype == DataType::Int64 && wire_axis == 3 {
                2
            } else {
                1
            };
            let mut start = [0; 4];
            let mut end = input.shape();
            start[wire_axis] = i32::try_from(offset * words)
                .map_err(|_| unsupported(node, "Split start overflow"))?;
            end[wire_axis] = i32::try_from((offset + size) * words)
                .map_err(|_| unsupported(node, "Split end overflow"))?;
            builder.slice(&input, start, end, [1; 4])?
        };
        let result = if sliced.shape() == target {
            sliced
        } else {
            builder.reshape(&sliced, target)?
        };
        values.insert(out_id, result);
        offset += size;
    }
    Ok(())
}

fn emit_graph_reduce_l2(builder: &mut Builder, input: &Value, mask: u32) -> Result<Value> {
    let [b, h, w, c] = input.shape();
    let slices = (c as usize).div_ceil(4) as u32;
    // Fast single-pass coalesced ReduceL2 shader when reducing a single non-C axis
    // (`b`, `h`, or `w`), keeping `s = C/4` 100% coalesced with zero squared scratch tensor.
    if mask.count_ones() == 1 && (mask & 8) == 0 {
        let (out_shape, grid, shader) = match mask {
            1 => (
                [1, h, w, c],
                [slices, w as u32, h as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int y = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || x >= {w} || y >= {h}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int bi = 0; bi < {b}; ++bi) {{
    float4 v = args.src.Read(x, y, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, x, y, s, 0);
}}
"#
                ),
            ),
            2 => (
                [b, 1, w, c],
                [slices, w as u32, b as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int bi = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || x >= {w} || bi >= {b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int yi = 0; yi < {h}; ++yi) {{
    float4 v = args.src.Read(x, yi, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, x, 0, s, bi);
}}
"#
                ),
            ),
            4 => (
                [b, h, 1, c],
                [slices, h as u32, b as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int yi = ucl::GetGlobalId<1>();
  int bi = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || yi >= {h} || bi >= {b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int xi = 0; xi < {w}; ++xi) {{
    float4 v = args.src.Read(xi, yi, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, 0, yi, s, bi);
}}
"#
                ),
            ),
            _ => unreachable!("validated mask"),
        };
        // SAFETY: grid coordinates and loop bounds match exact `[b, h, w, c]` extents.
        let res = unsafe {
            builder.shader(
                &shader,
                &[(c"src", input)],
                &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                Some(grid),
                None,
            )
        }?;
        return Ok(res[0].clone());
    }
    let sq = builder.binary(Binary::Mul, input, input)?;
    let sum = builder.reduce(crate::drift::builder::Reduction::Sum, &sq, mask)?;
    builder.unary(Unary::Sqrt, &sum)
}

fn row_major_strides(dims: &[usize]) -> Result<Vec<i32>> {
    let mut strides = vec![1i32; dims.len()];
    let mut acc = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] =
            i32::try_from(acc).map_err(|_| invalid("high-rank tensor stride exceeds i32 range"))?;
        acc = acc
            .checked_mul(dims[i])
            .ok_or_else(|| invalid("high-rank tensor element count overflows"))?;
    }
    if acc > i32::MAX as usize {
        return Err(invalid("high-rank tensor element count exceeds i32 range"));
    }
    Ok(strides)
}

fn emit_nd_tile(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    in_dims: &[usize],
    out_dims: &[usize],
    out_wire: [i32; 4],
) -> Result<Value> {
    let in_strides = row_major_strides(in_dims).map_err(|e| unsupported(node, e))?;
    let out_strides = row_major_strides(out_dims).map_err(|e| unsupported(node, e))?;
    let [_ib, ih, iw, ic] = input.shape();
    let [ob, oh, ow, oc] = out_wire;
    let mut coord_map = String::new();
    for d in 0..out_dims.len() {
        let os = out_strides[d];
        let id = in_dims[d] as i32;
        let is = in_strides[d];
        coord_map.push_str(&format!(
            "    {{ int coord = rem / {os}; rem -= coord * {os}; in_flat += (coord % {id}) * {is}; }}\n"
        ));
    }
    let slices = (oc as usize).div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  float4 res = ucl::Init<float4>(0.0f);
  int base_flat = ((ob * {oh} + oy) * {ow} + ox) * {oc} + os * 4;
  for (int lane = 0; lane < 4; ++lane) {{
    int c_lane = os * 4 + lane;
    if (c_lane >= {oc}) break;
    int rem = base_flat + lane;
    int in_flat = 0;
{coord_map}    int ic_i = in_flat % {ic};
    int t = in_flat / {ic};
    int ix_i = t % {iw};
    t /= {iw};
    int iy_i = t % {ih};
    int ib_i = t / {ih};
    res[lane] = args.src.Read(ix_i, iy_i, ic_i / 4, ib_i)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: `in_flat` is bounded by input numel and output indices are bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", input)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

fn emit_nd_transpose(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    in_dims: &[usize],
    out_dims: &[usize],
    perm: &[i64],
    out_wire: [i32; 4],
) -> Result<Value> {
    let in_strides = row_major_strides(in_dims).map_err(|e| unsupported(node, e))?;
    let out_strides = row_major_strides(out_dims).map_err(|e| unsupported(node, e))?;
    let [_ib, ih, iw, ic] = input.shape();
    let [ob, oh, ow, oc] = out_wire;
    let mut coord_map = String::new();
    for (d, &src_axis) in perm.iter().enumerate() {
        let os = out_strides[d];
        let is = in_strides[src_axis as usize];
        coord_map.push_str(&format!(
            "    {{ int coord = rem / {os}; rem -= coord * {os}; in_flat += coord * {is}; }}\n"
        ));
    }
    let slices = (oc as usize).div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  float4 res = ucl::Init<float4>(0.0f);
  int base_flat = ((ob * {oh} + oy) * {ow} + ox) * {oc} + os * 4;
  for (int lane = 0; lane < 4; ++lane) {{
    int c_lane = os * 4 + lane;
    if (c_lane >= {oc}) break;
    int rem = base_flat + lane;
    int in_flat = 0;
{coord_map}    int ic_i = in_flat % {ic};
    int t = in_flat / {ic};
    int ix_i = t % {iw};
    t /= {iw};
    int iy_i = t % {ih};
    int ib_i = t / {ih};
    res[lane] = args.src.Read(ix_i, iy_i, ic_i / 4, ib_i)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: `perm` is a validated bijection so `in_flat` is strictly within input bounds.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", input)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

fn emit_graph_conv1d_bias(
    builder: &mut Builder,
    y: &Value,
    bias: &Value,
    batch: usize,
    oc: usize,
    ow: usize,
) -> Result<Value> {
    let b_flat = builder.reshape(bias, [1, 1, 1, oc as i32])?;
    let out_shape = [1, batch as i32, oc as i32, ow as i32];
    let slices = ow.div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float4 v = args.src.Read(c, b, s, 0);
  float bv = args.bias.Read(0, 0, c / 4, 0)[c % 4];
  args.output.Write(v + ucl::Init<float4>(bv), c, b, s, 0);
}}
"#
    );
    // SAFETY: coordinates are bounds-checked against exact `[1, batch, oc, ow]` and `[1, 1, 1, oc]` extents.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", y), (c"bias", &b_flat)],
            &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
            Some([slices, oc as u32, batch as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

fn emit_graph_conv1d_or_transpose(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
) -> Result<Value> {
    let transposed = node.op_type == "ConvTranspose";
    let (x, w, bias) = match inputs {
        [x, w] => (x, w, None),
        [x, w, b] => (x, w, Some(b)),
        _ => return Err(unsupported(node, "Conv1d expects 2 or 3 inputs")),
    };
    let x_shape = logical_shape(graph, node.inputs()[0].unwrap())?;
    let w_shape = logical_shape(graph, node.inputs()[1].unwrap())?;
    let y_shape = logical_shape(graph, output)?;
    let ([batch, ic, iw], [w0, w1, kw], [out_b, oc, ow]) =
        (x_shape.as_slice(), w_shape.as_slice(), y_shape.as_slice())
    else {
        return Err(unsupported(node, "Conv1d expects rank-3 tensors"));
    };
    let (&batch, &ic, &iw, &w0, &w1, &kw, &out_b, &oc, &ow) =
        (batch, ic, iw, w0, w1, kw, out_b, oc, ow);
    if batch == 0 || out_b != batch || ic == 0 || oc == 0 || kw == 0 || iw == 0 || ow == 0 {
        return Err(unsupported(node, "Conv1d expects nonempty dimensions"));
    }
    if transposed {
        if w0 != ic || w1 != oc {
            return Err(unsupported(node, "ConvTranspose1d weight shape mismatch"));
        }
    } else if w0 != oc || w1 != ic {
        return Err(unsupported(node, "Conv1d weight shape mismatch"));
    }
    let sw = node
        .attr("strides")
        .and_then(|a| a.as_ints())
        .and_then(|s| s.first().copied())
        .unwrap_or(1) as i32;
    let dw = node
        .attr("dilations")
        .and_then(|a| a.as_ints())
        .and_then(|d| d.first().copied())
        .unwrap_or(1) as i32;
    let pl = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .and_then(|p| p.first().copied())
        .unwrap_or(0) as i32;
    let pr = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .and_then(|p| p.get(1).copied())
        .unwrap_or(pl as i64) as i32;
    if sw <= 0 || dw <= 0 || pl < 0 || pr < 0 {
        return Err(unsupported(node, "Conv1d invalid stride/dilation/pad"));
    }

    let x_4d = builder.reshape(x, [1, batch as i32, ic as i32, iw as i32])?;
    let out_shape = [1, batch as i32, oc as i32, ow as i32];
    let slices = ow.div_ceil(4) as u32;

    if transposed {
        if batch == 1
            && dw == 1
            && let Some(oc_kw) = oc.checked_mul(kw)
            && oc_kw.checked_mul(iw).is_some_and(|n| n <= 16_000_000)
        {
            // Fast GEMM + col2im path (covers all Oobleck/HiFi-GAN upsample layers).
            let w_flat = builder.reshape(w, [1, 1, ic as i32, oc_kw as i32])?;
            let w_t = builder.transpose(&w_flat, [0, 1, 3, 2])?;
            let col = builder.matmul(&w_t, &x_4d)?;
            let bias_expr = if bias.is_some() {
                "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
            } else {
                "0.0f"
            };
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  if (s >= args.output.Slices() || c >= {oc}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = s * 4 + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix = (x_pad - kx0) / {sw};
    float sum = b_val;
    int row_base = c * {kw};
    for (int kx = kx0; kx < {kw}; kx += {sw}) {{
      if (ix < 0) break;
      if (ix < {iw}) {{
        sum += args.col.Read(row_base + kx, 0, ix / 4, 0)[ix % 4];
      }}
      ix -= 1;
    }}
    res[lane] = sum;
  }}
  args.output.Write(res, c, 0, s, 0);
}}
"#
            );
            let b_flat = bias
                .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
                .transpose()?;
            let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"col", &col)];
            if let Some(bf) = b_flat.as_ref() {
                sh_ins.push((c"bias", bf));
            }
            // SAFETY: all coordinates are checked against `[1, 1, oc*kw, iw]` and `[1, 1, oc, ow]`.
            let res = unsafe {
                builder.shader(
                    &shader,
                    &sh_ins,
                    &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                    Some([slices, oc as u32, 1]),
                    None,
                )
            }?;
            return Ok(res[0].clone());
        }
        // General direct 1D ConvTranspose fallback.
        let w_4d = builder.reshape(w, [1, ic as i32, oc as i32, kw as i32])?;
        let bias_expr = if bias.is_some() {
            "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
        } else {
            "0.0f"
        };
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = s * 4 + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix0 = (x_pad - kx0) / {sw};
    float sum = b_val;
    for (int ic_i = 0; ic_i < {ic}; ++ic_i) {{
      int ix = ix0;
      for (int kx = kx0; kx < {kw}; kx += {sw}) {{
        if (ix < 0) break;
        if (ix < {iw}) {{
          float xv = args.src.Read(ic_i, b, ix / 4, 0)[ix % 4];
          float wv = args.weights.Read(c, ic_i, kx / 4, 0)[kx % 4];
          sum += xv * wv;
        }}
        ix -= 1;
      }}
    }}
    res[lane] = sum;
  }}
  args.output.Write(res, c, b, s, 0);
}}
"#
        );
        let b_flat = bias
            .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
            .transpose()?;
        let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"src", &x_4d), (c"weights", &w_4d)];
        if let Some(bf) = b_flat.as_ref() {
            sh_ins.push((c"bias", bf));
        }
        // SAFETY: coordinates are checked against `[1, batch, ic, iw]`, `[1, ic, oc, kw]`, `[1, batch, oc, ow]`.
        let res = unsafe {
            builder.shader(
                &shader,
                &sh_ins,
                &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                Some([slices, oc as u32, batch as u32]),
                None,
            )
        }?;
        return Ok(res[0].clone());
    }

    // Non-transposed 1D Conv:
    // Case 1: Pointwise kw==1, sw==1, pads==0 -> direct GPU GEMM.
    if batch == 1 && kw == 1 && sw == 1 && pl == 0 && pr == 0 && iw == ow {
        let w_mat = builder.reshape(w, [1, 1, oc as i32, ic as i32])?;
        let y = builder.matmul(&w_mat, &x_4d)?;
        return match bias {
            Some(b) => emit_graph_conv1d_bias(builder, &y, b, batch, oc, ow),
            None => Ok(y),
        };
    }

    // Case 2: im2col + GPU GEMM (fast tiled Metal matmul). Only materialize zero-padded
    // im2col entries when there are no padded taps OR weights are constant finite initializers
    // (preserving IEEE-754 `0 * Inf` semantics for runtime weights with padded borders).
    let last_tap = (ow as i64 - 1)
        .checked_mul(sw as i64)
        .and_then(|a| a.checked_add((kw as i64 - 1).checked_mul(dw as i64)?));
    let no_pad_taps = pl == 0 && last_tap.is_some_and(|t| t < iw as i64);
    let weights_finite_const = node
        .inputs()
        .get(1)
        .copied()
        .flatten()
        .filter(|&id| graph.is_constant_initializer(id))
        .and_then(|id| graph.initializers().get(&id))
        .is_some_and(|wref| match wref {
            WeightRef::Inline(td) if td.dtype == DataType::Float32 => td
                .data
                .chunks_exact(4)
                .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()),
            _ => false,
        });
    if batch == 1
        && (no_pad_taps || weights_finite_const)
        && let Some(ic_kw) = ic.checked_mul(kw)
        && ic_kw > 0
        && ic_kw <= 16_000_000 / 64
    {
        let w_mat = builder.reshape(w, [1, 1, oc as i32, ic_kw as i32])?;
        let emit_im2col_chunk = |builder: &mut Builder,
                                 x_4d: &Value,
                                 start_ox: usize,
                                 chunk_w: usize|
         -> Result<Value> {
            let col_shape = [1, 1, ic_kw as i32, chunk_w as i32];
            let chunk_slices = chunk_w.div_ceil(4) as u32;
            let im2col_shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  if (s >= args.output.Slices() || row >= {ic_kw}) return;
  int ic_i = row / {kw};
  int fx = row % {kw};
  int tap_off = fx * {dw} - {pl};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int local_ox = s * 4 + lane;
    if (local_ox >= {chunk_w}) continue;
    int ox = {start_ox} + local_ox;
    int ix = ox * {sw} + tap_off;
    if (ix >= 0 && ix < {iw}) {{
      res[lane] = args.src.Read(ic_i, 0, ix / 4, 0)[ix % 4];
    }}
  }}
  args.output.Write(res, row, 0, s, 0);
}}
"#
            );
            // SAFETY: `row < ic*kw` and `0 <= ix < iw` are explicitly guarded.
            let col = unsafe {
                builder.shader(
                    &im2col_shader,
                    &[(c"src", x_4d)],
                    &[(c"output", Tensor::new(col_shape, Scalar::F32)?)],
                    Some([chunk_slices, ic_kw as u32, 1]),
                    None,
                )
            }?;
            builder.matmul(&w_mat, &col[0])
        };

        let y = if ic_kw.checked_mul(ow).is_some_and(|n| n <= 16_000_000) {
            emit_im2col_chunk(builder, &x_4d, 0, ow)?
        } else {
            let max_chunk_w = ((16_000_000 / ic_kw) & !3).max(64);
            let mut chunks = Vec::new();
            let mut pos = 0usize;
            while pos < ow {
                let cw = (ow - pos).min(max_chunk_w);
                chunks.push(emit_im2col_chunk(builder, &x_4d, pos, cw)?);
                pos += cw;
            }
            builder.concat(&chunks, 3)?
        };
        return match bias {
            Some(b) => emit_graph_conv1d_bias(builder, &y, b, batch, oc, ow),
            None => Ok(y),
        };
    }

    // Case 3: Zero-scratch direct weight-hoisted 1D Conv for long sequences
    // (e.g. final 48 kHz waveform layers with L=36480, IC<=320).
    let w_4d = builder.reshape(w, [1, oc as i32, ic as i32, kw as i32])?;
    let bias_expr = if bias.is_some() {
        "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
    } else {
        "0.0f"
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(b_val);
  int ox0 = s * 4;
  for (int ic_i = 0; ic_i < {ic}; ++ic_i) {{
    for (int fx = 0; fx < {kw}; ++fx) {{
      float wv = args.weights.Read(ic_i, c, fx / 4, 0)[fx % 4];
      int tap_off = fx * {dw} - {pl};
      for (int lane = 0; lane < 4; ++lane) {{
        int ox = ox0 + lane;
        if (ox >= {ow}) continue;
        int ix = ox * {sw} + tap_off;
        if (ix >= 0 && ix < {iw}) {{
          res[lane] += args.src.Read(ic_i, b, ix / 4, 0)[ix % 4] * wv;
        }}
      }}
    }}
  }}
  for (int lane = 0; lane < 4; ++lane) {{
    if (ox0 + lane >= {ow}) res[lane] = 0.0f;
  }}
  args.output.Write(res, c, b, s, 0);
}}
"#
    );
    let b_flat = bias
        .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
        .transpose()?;
    let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"src", &x_4d), (c"weights", &w_4d)];
    if let Some(bf) = b_flat.as_ref() {
        sh_ins.push((c"bias", bf));
    }
    // SAFETY: all source/weight/output accesses are explicitly bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &sh_ins,
            &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
            Some([slices, oc as u32, batch as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

fn mapped_weight_slots(graph: &Graph) -> Vec<usize> {
    graph
        .inputs()
        .iter()
        .enumerate()
        .filter_map(|(slot, &id)| {
            (graph.initializers().contains_key(&id)
                || matches!(
                    graph.value(id).dtype(),
                    DataType::Uint8
                        | DataType::BFloat16
                        | DataType::Float16
                        | DataType::Float8E4M3FN
                ))
            .then_some(slot)
        })
        .collect()
}

/// Discover fixed-capacity axis-2 `ScatterElements` / `TensorScatter` state pairs
/// `(in_slot, out_slot, slot_input)` in the symbolic partition graph that are
/// safe for in-place host aliasing.
fn discover_host_alias_pairs(graph: &Graph) -> Vec<(usize, usize, ValueId)> {
    let mut pairs = Vec::new();
    for (out_slot, &out_id) in graph.outputs().iter().enumerate() {
        let Some(prod_id) = graph.value(out_id).producer() else {
            continue;
        };
        let prod = graph.node(prod_id);
        let opset = graph.effective_opset(prod).unwrap_or(0);
        if !prod.overload.is_empty() || prod.has_runtime_artifact() {
            continue;
        }
        let is_tensor_scatter = crate::scatter::is_tensor_scatter(prod, opset);
        let is_elements = crate::scatter::is_scatter_elements(prod, opset)
            && !prod
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none");
        if !is_tensor_scatter && !is_elements {
            continue;
        }
        let (data, indices, updates) = if is_tensor_scatter {
            let [Some(data), Some(updates), Some(write_indices)] = prod.inputs() else {
                continue;
            };
            (data, write_indices, updates)
        } else {
            let [Some(data), Some(indices), Some(updates)] = prod.inputs() else {
                continue;
            };
            (data, indices, updates)
        };
        let Some(in_slot) = graph.inputs().iter().position(|&id| id == *data) else {
            continue;
        };
        if graph.outputs().contains(data) || graph.uses(*data).as_slice() != [(prod_id, 0)] {
            continue;
        }
        let dtype = graph.value(*data).dtype();
        let align = match dtype {
            DataType::Float32 => 4usize,
            DataType::Float16 => 8,
            DataType::BFloat16 if is_tensor_scatter => 8,
            DataType::Float8E4M3FN => 16,
            _ => continue,
        };
        if graph.value(out_id).dtype() != dtype || graph.value(*updates).dtype() != dtype {
            continue;
        }
        let Some(shape) = graph.value(*data).tensor_shape() else {
            continue;
        };
        let axis_ok = if is_tensor_scatter {
            shape.len() == 4
                && matches!(
                    crate::scatter::tensor_scatter_axis_mode(prod, 4),
                    Some((2, _))
                )
        } else {
            shape.len() == 4 && crate::scatter::elements_axis(prod, 4) == Some(2)
        };
        if !axis_ok {
            continue;
        }
        if !shape[3]
            .as_static()
            .is_some_and(|w| w > 0 && w.is_multiple_of(align))
        {
            continue;
        }
        // Trace `indices` back through shape/slice view ops to its root graph input.
        let mut cur = *indices;
        for _ in 0..6 {
            if graph.inputs().contains(&cur) {
                break;
            }
            let Some(pid) = graph.value(cur).producer() else {
                break;
            };
            let pn = graph.node(pid);
            let view_ok = if is_tensor_scatter {
                matches!(
                    pn.op_type.as_str(),
                    "Expand" | "Unsqueeze" | "Squeeze" | "Reshape" | "Slice" | "Gather"
                )
            } else {
                matches!(pn.op_type.as_str(), "Expand" | "Unsqueeze" | "Reshape")
            };
            if pn.is_default_domain()
                && view_ok
                && let Some(Some(src)) = pn.inputs().first()
            {
                cur = *src;
            } else {
                break;
            }
        }
        if graph.inputs().contains(&cur) {
            pairs.push((in_slot, out_slot, cur));
        }
    }
    pairs
}

pub(crate) struct SymbolicGraph {
    mapped_slots: Vec<usize>,
    host_alias_pairs: Vec<(usize, usize, ValueId)>,
    api: Api,
    graph: Graph,
    chunk_limit: usize,
    row_compiler: Option<RowIndexCompiler>,
    specializations: Mutex<Specializations>,
}

impl SymbolicGraph {
    pub(crate) fn supports_host_alias(
        &self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> bool {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64"))
            || axis != 2
            || rows == 0
            || self.api.borrow_host_buffer.is_none()
        {
            return false;
        }
        self.host_alias_pairs
            .iter()
            .any(|&(in_slot, out_slot, slot_id)| {
                self.graph
                    .value(self.graph.inputs()[in_slot])
                    .name
                    .as_deref()
                    == Some(input)
                    && self
                        .graph
                        .value(self.graph.outputs()[out_slot])
                        .name
                        .as_deref()
                        == Some(output)
                    && self.graph.value(slot_id).name.as_deref() == Some(slot)
            })
    }
}

// Keep short decode geometries warm across requests. Never retain one
// executable for every KV length encountered during a long decode.
const MAX_CACHED_DECODE_SHAPES: usize = 4;
const MAX_CACHED_PREFILL_SHAPES: usize = 16;

#[derive(Default)]
struct Specializations {
    current: Option<Specialization>,
    prefill: Vec<Specialization>,
    decode: Vec<Specialization>,
    pending: Option<ResolvedGeometry>,
}

struct ResolvedGeometry {
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    graph: Graph,
}

fn same_geometry<'a>(saved: &[Vec<usize>], shapes: impl Iterator<Item = &'a [usize]>) -> bool {
    saved.iter().map(Vec::as_slice).eq(shapes)
}

struct Specialization {
    inputs: Vec<Vec<usize>>,
    aliased_outputs: Vec<bool>,
    // A populated value certifies a single-query attention or recurrent
    // geometry and records the maximum growing past length, if any.
    decode_past: Option<usize>,
    kernel: GraphKernel,
}

impl Specialization {
    fn matches<'a>(
        &self,
        shapes: impl Iterator<Item = &'a [usize]>,
        aliased_outputs: &[bool],
    ) -> bool {
        self.aliased_outputs == aliased_outputs && same_geometry(&self.inputs, shapes)
    }
}

impl Specializations {
    fn take(
        &mut self,
        inputs: &[TensorView<'_>],
        aliased_outputs: &[bool],
    ) -> Option<Specialization> {
        let matches = |profile: &Specialization| {
            profile.matches(inputs.iter().map(|input| input.shape), aliased_outputs)
        };
        if let Some(index) = self.prefill.iter().position(matches) {
            return Some(self.prefill.remove(index));
        }
        let index = self.decode.iter().position(matches)?;
        Some(self.decode.swap_remove(index))
    }

    fn retain(&mut self, profile: Specialization) {
        let Some(past) = profile.decode_past else {
            if self.prefill.len() == MAX_CACHED_PREFILL_SHAPES {
                self.prefill.remove(0);
            }
            self.prefill.push(profile);
            return;
        };
        if self.decode.len() < MAX_CACHED_DECODE_SHAPES {
            self.decode.push(profile);
        } else if let Some((index, largest)) = self
            .decode
            .iter()
            .enumerate()
            .max_by_key(|(_, entry)| entry.decode_past)
            && largest.decode_past.is_some_and(|length| length > past)
        {
            self.decode[index] = profile;
        }
    }
}

fn single_query_past(graph: &Graph) -> Option<usize> {
    let mut greatest = None;
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        let attention = crate::attention::AttentionSpec::parse(node, opset).is_some();
        let recurrent = crate::linear_attention::matches(node, opset);
        if !attention && !recurrent {
            continue;
        }
        let q = logical_shape(graph, node.inputs().first().copied().flatten()?).ok()?;
        if recurrent {
            if !matches!(q.as_slice(), [_, 1, _]) {
                return None;
            }
            // Recurrent state has no growing token axis. It can still
            // identify decode when sparse attention is expressed as primitives.
            greatest.get_or_insert(0);
            continue;
        }
        if !matches!(q.as_slice(), [_, 1, _] | [_, _, 1, _]) {
            return None;
        }
        let past = if let Some(id) = node.inputs().get(4).copied().flatten() {
            *logical_shape(graph, id).ok()?.get(2)?
        } else {
            0
        };
        greatest = Some(greatest.unwrap_or(0).max(past));
    }
    greatest
}

impl SymbolicGraph {
    fn bindings(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<HashMap<nxrt_ir::SymbolId, usize>> {
        use nxrt_ir::Dim;

        if inputs.len() != self.graph.inputs().len() {
            return Err(invalid(
                "whole graph concrete input count differs from its declaration",
            ));
        }
        let mut bindings = HashMap::new();
        for (slot, (&id, actual)) in self.graph.inputs().iter().zip(inputs).enumerate() {
            let port = self.graph.value(id);
            let shape = port
                .tensor_shape()
                .filter(|shape| shape.len() == actual.shape.len())
                .ok_or_else(|| {
                    invalid(format!(
                        "whole graph input {slot} needs a declared rank matching {:?}",
                        actual.shape
                    ))
                })?;
            if !actual.present || actual.dtype != port.dtype() {
                return Err(invalid(format!(
                    "whole graph input {slot} requires a present {:?} tensor",
                    port.dtype()
                )));
            }
            for (&fact, &extent) in shape.iter().zip(actual.shape) {
                match fact {
                    Dim::Static(expected) if expected != extent => {
                        return Err(invalid(format!(
                            "whole graph input {slot} requires extent {expected}, got {extent}"
                        )));
                    }
                    Dim::Symbolic(symbol) => {
                        if self
                            .graph
                            .symbol_constraints
                            .get(&symbol)
                            .is_some_and(|constraint| !constraint.accepts(extent))
                            || bindings
                                .insert(symbol, extent)
                                .is_some_and(|prior| prior != extent)
                        {
                            return Err(invalid(format!(
                                "whole graph input {slot} has conflicting extent {extent} for {symbol:?}"
                            )));
                        }
                    }
                    Dim::Static(_) => {}
                }
            }
        }
        Ok(bindings)
    }

    fn specialize(&self, bindings: &HashMap<nxrt_ir::SymbolId, usize>) -> Result<Graph> {
        let mut graph = self.graph.clone();
        for mut value in graph.values_mut() {
            value.map_shape_dims(|dim| match dim {
                nxrt_ir::Dim::Symbolic(symbol) => bindings
                    .get(&symbol)
                    .copied()
                    .map_or(dim, nxrt_ir::Dim::Static),
                other => other,
            });
        }
        if graph.values().values().any(|v| {
            v.tensor_shape()
                .is_none_or(|shape| shape.iter().any(|dim| !dim.is_static()))
        }) {
            infer_shapes(&mut graph)?;
            if has_symbolic_shapes(&graph) {
                let context = PassContext::new();
                for _ in 0..4 {
                    let before = graph.nodes().len();
                    ConstantFolding.run(&mut graph, &context).map_err(|error| {
                        invalid(format!(
                            "folding specialized Drift graph constants: {error}"
                        ))
                    })?;
                    infer_shapes(&mut graph)?;
                    if !has_symbolic_shapes(&graph) || graph.nodes().len() == before {
                        break;
                    }
                }
            }
        }
        Ok(graph)
    }
}

impl Kernel for SymbolicGraph {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn mapped_input_slots(&self) -> &[usize] {
        &self.mapped_slots
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let mut cache = self
            .specializations
            .lock()
            .map_err(|_| invalid("whole graph specialization lock is poisoned"))?;
        let matches_profile = |profile: &Specialization| {
            inputs.len() == profile.kernel.input_shapes.len()
                && inputs.iter().zip(&profile.kernel.input_shapes).all(
                    |(actual, (dtype, shape))| {
                        actual.present && actual.dtype == *dtype && actual.shape == shape.as_slice()
                    },
                )
        };
        if let Some(profile) = cache
            .current
            .iter()
            .chain(cache.prefill.iter())
            .chain(&cache.decode)
            .find(|profile| matches_profile(profile))
        {
            return Ok(Some(
                profile
                    .kernel
                    .output_shapes
                    .iter()
                    .map(|(_, shape)| shape.clone())
                    .collect(),
            ));
        }
        let bindings = self.bindings(inputs)?;
        if let Some(pending) = &cache.pending
            && same_geometry(&pending.inputs, inputs.iter().map(|input| input.shape))
        {
            return Ok(Some(pending.outputs.clone()));
        }
        let directly_bound = self
            .graph
            .outputs()
            .iter()
            .map(|&id| {
                self.graph
                    .value(id)
                    .tensor_shape()?
                    .iter()
                    .map(|dim| match dim {
                        nxrt_ir::Dim::Static(extent) => Some(*extent),
                        nxrt_ir::Dim::Symbolic(symbol) => bindings.get(symbol).copied(),
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>();
        if let Some(shapes) = directly_bound {
            return Ok(Some(shapes));
        }

        let graph = self.specialize(&bindings)?;
        let outputs = graph
            .outputs()
            .iter()
            .map(|&id| logical_shape(&graph, id))
            .collect::<Result<Vec<_>>>()?;
        cache.pending = Some(ResolvedGeometry {
            inputs: inputs.iter().map(|input| input.shape.to_vec()).collect(),
            outputs: outputs.clone(),
            graph,
        });
        Ok(Some(outputs))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        // A pure side-effect-free subgraph whose every output tensor has zero
        // elements writes zero bytes; validate descriptors and symbolic input
        // bindings without compiling a 0-element GPU graph (for example unused
        // optional modality branches such as empty audio tokens in omnimodal
        // world models).
        if !outputs.is_empty() && outputs.iter().all(|out| out.shape.contains(&0)) {
            if inputs.len() != self.graph.inputs().len()
                || outputs.len() != self.graph.outputs().len()
            {
                return Err(invalid(
                    "whole graph boundary arity differs from the compiled model",
                ));
            }
            for input in inputs {
                input.validate()?;
            }
            for (slot, (output, &id)) in outputs.iter().zip(self.graph.outputs()).enumerate() {
                output.validate()?;
                let expected_dtype = self.graph.value(id).dtype();
                if output.dtype != expected_dtype {
                    return Err(invalid(format!(
                        "whole graph output {slot} requires {:?}, got {:?}",
                        expected_dtype, output.dtype
                    )));
                }
            }
            let metadata: Vec<_> = inputs
                .iter()
                .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
                .collect();
            let _ = self.bindings(&metadata)?;
            return Ok(());
        }
        let mut aliased_outputs = vec![false; outputs.len()];
        // Mirror `kMinBorrowableInputBytes` in `metal_backend.mm`: only outputs
        // of at least 4 KiB are registered as external zero-copy Metal ports.
        const MIN_EXTERNAL_PORT_BYTES: usize = 4 * 1024;
        for &(in_slot, out_slot, _) in &self.host_alias_pairs {
            if let (Some(inp), Some(out)) = (inputs.get(in_slot), outputs.get_mut(out_slot))
                && out.byte_size() >= MIN_EXTERNAL_PORT_BYTES
                && !has_half_word_padding(out.dtype, out.byte_size())
                && inp.byte_size() == out.byte_size()
                && std::ptr::eq(inp.data_ptr::<u8>(), out.data_ptr_mut::<u8>())
                && crate::shared_tensor::is_scratch_output(out)
            {
                aliased_outputs[out_slot] = true;
            }
        }
        let mut cache = self
            .specializations
            .lock()
            .map_err(|_| invalid("whole graph specialization lock is poisoned"))?;
        if let Some(current) = cache.current.as_ref()
            && current.matches(inputs.iter().map(|input| input.shape), &aliased_outputs)
        {
            return current.kernel.execute_in_context(inputs, outputs, context);
        }

        let mut next = if let Some(next) = cache.take(inputs, &aliased_outputs) {
            if graph_timer().is_some() {
                eprintln!(
                    "drift-graph-cache-hit single_query={}",
                    next.decode_past.is_some()
                );
            }
            next
        } else {
            let metadata: Vec<_> = inputs
                .iter()
                .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
                .collect();
            let started = graph_timer();
            let bindings = self.bindings(&metadata)?;
            let graph = if let Some(pending) = cache.pending.take()
                && same_geometry(&pending.inputs, inputs.iter().map(|input| input.shape))
            {
                if graph_timer().is_some() {
                    eprintln!(
                        "drift-graph-reuse-resolved-geometry nodes={}",
                        pending.graph.nodes().len()
                    );
                }
                pending.graph
            } else {
                let graph = self.specialize(&bindings)?;
                if let Some(started) = started {
                    eprintln!(
                        "drift-graph-specialize nodes={} symbols={} infer_ms={:.3}",
                        graph.nodes().len(),
                        bindings.len(),
                        started.elapsed().as_secs_f64() * 1000.0,
                    );
                }
                graph
            };
            let decode_past = single_query_past(&graph);
            if let Some(new_past) = decode_past
                && new_past > 0
                && !crate::allow_dynamic_kv()
                && (cache
                    .current
                    .as_ref()
                    .and_then(|prev| prev.decode_past)
                    .is_some_and(|prev_past| prev_past > 0 && prev_past != new_past)
                    || cache.decode.iter().any(|prev| {
                        prev.decode_past
                            .is_some_and(|prev_past| prev_past > 0 && prev_past != new_past)
                    }))
            {
                return Err(invalid(format!(
                    "ML Drift whole-graph compiler refused to recompile a growing dynamic KV cache (past sequence length changed to {new_past}). \
                     Export fixed-capacity in-place KV (ScatterElements along axis 2 with a LessOrEqual position mask) so the graph compiles once and updates KV in place; \
                     set NXRT_DRIFT_ALLOW_DYNAMIC_KV=1 only to debug legacy dynamic KV models."
                )));
            }
            let device = match cache.current.as_mut() {
                Some(profile) => profile
                    .kernel
                    .execution
                    .get_mut()
                    .map_err(|_| invalid("whole graph execution lock is poisoned"))?
                    .device
                    .clone(),
                None => Device::open_device(self.api.clone(), 0)?,
            };
            Specialization {
                inputs: inputs.iter().map(|input| input.shape.to_vec()).collect(),
                decode_past,
                kernel: prepare_graph_kernel(
                    device,
                    &graph,
                    self.chunk_limit,
                    &aliased_outputs,
                    self.row_compiler.as_ref(),
                )?,
                aliased_outputs,
            }
        };
        if let Some(mut previous) = cache.current.take() {
            let prior = previous
                .kernel
                .execution
                .get_mut()
                .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
            let dest = next
                .kernel
                .execution
                .get_mut()
                .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
            // A cached profile carries only its executable. Transfer the sole
            // live request state, imported weights and compatible staging.
            dest.recurrent = std::mem::take(&mut prior.recurrent);
            dest.mappings = std::mem::take(&mut prior.mappings);
            reuse_staging(&mut prior.inputs, &mut dest.inputs, &dest.executable.inputs);
            reuse_staging(
                &mut prior.outputs,
                &mut dest.outputs,
                &dest.executable.outputs,
            );
            prior.inputs.iter_mut().for_each(|slot| *slot = None);
            prior.outputs.iter_mut().for_each(|slot| *slot = None);
            cache.retain(previous);
        }
        cache
            .current
            .insert(next)
            .kernel
            .execute_in_context(inputs, outputs, context)
    }
}

fn infer_shapes(graph: &mut Graph) -> Result<()> {
    use nxrt_shape_inference::{InferenceRegistry, MergePolicy};
    let opsets = graph.opset_imports().clone();
    InferenceRegistry::default_registry()
        .infer_graph(graph, &opsets, MergePolicy::Strict)
        .map_err(|error| invalid(format!("inferring specialized Drift graph shapes: {error}")))?;
    Ok(())
}

fn prepare_concrete(
    api: Api,
    graph: &Graph,
    chunk_limit: usize,
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<Box<dyn Kernel>> {
    let device = Device::open_device(api, 0)?;
    Ok(Box::new(prepare_graph_kernel(
        device,
        graph,
        chunk_limit,
        &[],
        row_compiler,
    )?))
}

/// Prune zero-element outputs, zero-element `Concat` operands, and unreachable
/// producer nodes from a concrete specialized graph before ML Drift compilation.
///
/// Omnimodal models (e.g. Mixture-of-Transformers world models with optional
/// audio/action branches) routinely specialize a shared fused subgraph where
/// active modality outputs are non-empty while inactive modality inputs/outputs
/// have a zero dimension. Dropping dead zero-element outputs and simplifying
/// `Concat` avoids compiling 0-byte Metal buffers/dispatches while keeping the
/// outer `graph.inputs` slot numbering intact.
fn prune_empty_branches(graph: &Graph, output_bytes: &[usize]) -> Option<(Graph, Vec<usize>)> {
    let active_outputs: Vec<usize> = output_bytes
        .iter()
        .enumerate()
        .filter_map(|(slot, &bytes)| (bytes > 0).then_some(slot))
        .collect();
    let is_empty_value = |id: ValueId| {
        graph.value(id).tensor_shape().is_some_and(|shape| {
            shape
                .iter()
                .any(|dim| matches!(dim, nxrt_ir::Dim::Static(0)))
        })
    };
    let has_empty_concat_input = graph.nodes().values().any(|node| {
        node.is_default_domain()
            && node.op_type == "Concat"
            && node.inputs().iter().flatten().any(|&id| is_empty_value(id))
    });
    if active_outputs.len() == graph.outputs().len() && !has_empty_concat_input {
        return None;
    }

    let mut pruned = graph.clone();
    pruned.set_outputs(
        active_outputs
            .iter()
            .map(|&slot| graph.outputs()[slot])
            .collect(),
    );

    // Drop zero-element inputs from Concat nodes using `replace_node` so IR
    // producer/consumer link metadata stays consistent. A Concat with one
    // surviving non-empty input lowers cleanly as Identity without renumbering
    // output ValueIds.
    let concat_rewrites: Vec<(NodeId, Node)> = pruned
        .nodes()
        .iter()
        .filter_map(|(node_id, node)| {
            if !node.is_default_domain() || node.op_type != "Concat" {
                return None;
            }
            let surviving: Vec<Option<ValueId>> = node
                .inputs()
                .iter()
                .copied()
                .filter(|opt| opt.is_some_and(|id| !is_empty_value(id)))
                .collect();
            if surviving.len() < node.inputs().len() && !surviving.is_empty() {
                let mut updated = node.clone();
                if surviving.len() == 1 {
                    updated.op_type = "Identity".to_string();
                    updated.attributes.clear();
                }
                let updated = updated.with_inputs(surviving);
                Some((node_id, updated))
            } else {
                None
            }
        })
        .collect();
    for (node_id, updated) in concat_rewrites {
        pruned.replace_node(node_id, updated);
    }

    // Backward reachability DCE from `pruned.outputs()`.
    let mut producer: HashMap<ValueId, NodeId> = HashMap::new();
    for (node_id, node) in pruned.nodes().iter() {
        for &out_id in node.outputs() {
            if let Some(out_id) = out_id {
                producer.insert(out_id, node_id);
            }
        }
    }
    let mut live_nodes: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    let mut worklist: Vec<ValueId> = pruned.outputs().to_vec();
    while let Some(val_id) = worklist.pop() {
        if let Some(&node_id) = producer.get(&val_id)
            && live_nodes.insert(node_id)
        {
            for &inp in pruned.node(node_id).inputs() {
                if let Some(inp_id) = inp {
                    worklist.push(inp_id);
                }
            }
        }
    }
    let dead: Vec<NodeId> = pruned
        .nodes()
        .keys()
        .filter(|id| !live_nodes.contains(id))
        .collect();
    // Preserve runtime index bounds validation: do not prune a dead indexing
    // node if its index operand is non-empty (it could still reject an invalid
    // runtime index even when the data/output tensor has zero elements).
    for &id in &dead {
        let node = pruned.node(id);
        let index_slot = if node.op_type == "TensorScatter" {
            Some(2usize)
        } else if matches!(
            node.op_type.as_str(),
            "Gather" | "GatherND" | "GatherElements" | "ScatterElements" | "ScatterND"
        ) || crate::packed_codecs::is_dequantize_gather(
            node,
            pruned.effective_opset(node).unwrap_or(0),
        ) {
            Some(1usize)
        } else {
            None
        };
        if let Some(slot) = index_slot
            && node
                .inputs()
                .get(slot)
                .copied()
                .flatten()
                .is_some_and(|idx| !is_empty_value(idx))
        {
            return None;
        }
    }
    if !dead.is_empty() {
        pruned.remove_nodes(&dead);
    }

    Some((pruned, active_outputs))
}

fn prepare_graph_kernel(
    device: Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<GraphKernel> {
    let capabilities = device.info()?.capabilities;
    if !whole_graph_capable(capabilities) {
        return Err(invalid(
            "whole graph needs a transferable device with host-visible boundary buffers",
        ));
    }
    let shapes = |ports: &[ValueId]| {
        ports
            .iter()
            .map(|&id| {
                let dtype = graph.value(id).dtype();
                let shape = logical_shape(graph, id)?;
                let bytes = nxrt_ir::checked_expected_bytes(dtype, &shape)
                    .ok_or_else(|| invalid("whole graph boundary byte size overflows"))?;
                Ok((dtype, shape, bytes))
            })
            .collect::<Result<Vec<_>>>()
    };
    let input_meta = shapes(graph.inputs())?;
    let output_meta = shapes(graph.outputs())?;
    let input_bytes: Vec<usize> = input_meta.iter().map(|(_, _, b)| *b).collect();
    let output_bytes: Vec<usize> = output_meta.iter().map(|(_, _, b)| *b).collect();
    let input_shapes: Vec<(DataType, Vec<usize>)> =
        input_meta.into_iter().map(|(d, s, _)| (d, s)).collect();
    let output_shapes: Vec<(DataType, Vec<usize>)> =
        output_meta.into_iter().map(|(d, s, _)| (d, s)).collect();
    let pruned_storage;
    let active_outputs: Vec<usize>;
    let pruned_aliased: Vec<bool>;
    let (compile_target, compile_aliased) =
        if let Some((pruned, active)) = prune_empty_branches(graph, &output_bytes) {
            pruned_aliased = active
                .iter()
                .map(|&slot| aliased_outputs.get(slot).copied().unwrap_or(false))
                .collect();
            active_outputs = active;
            pruned_storage = pruned;
            (&pruned_storage, pruned_aliased.as_slice())
        } else {
            active_outputs = (0..output_shapes.len()).collect();
            (graph, aliased_outputs)
        };
    let (executable, index_status, bindings, row_bindings) = compile_graph(
        &device,
        compile_target,
        chunk_limit,
        compile_aliased,
        row_compiler,
    )?;
    let padded_inputs: Vec<_> = input_shapes
        .iter()
        .zip(&input_bytes)
        .map(|((dtype, _), &bytes)| has_half_word_padding(*dtype, bytes))
        .collect();
    for (port, (slot, range)) in bindings.iter().enumerate() {
        if row_bindings
            .iter()
            .any(|plan| port == plan.first_port || port == plan.first_port + 1)
        {
            continue;
        }

        let bytes = input_bytes[*slot];
        if range.end > bytes
            && !(padded_inputs[*slot]
                && range.start == 0
                && range.end.checked_sub(bytes) == Some(2))
        {
            return Err(invalid(format!(
                "whole graph input {slot} has {bytes} host bytes but needs wire range {range:?}; choose a compatible graph input layout"
            )));
        }
    }
    for (&slot, port) in active_outputs.iter().zip(&executable.outputs) {
        let bytes = output_bytes[slot];
        if port.bytes != bytes
            && !(has_half_word_padding(output_shapes[slot].0, bytes)
                && port.bytes.checked_sub(bytes) == Some(2))
        {
            return Err(invalid(format!(
                "whole graph output {slot} has {bytes} host bytes but needs {} wire bytes; choose a compatible graph output layout",
                port.bytes
            )));
        }
    }
    let import_host = capabilities & u64::from(ffi::NXRT_DRIFT_FFI_IMPORT_HOST) != 0;
    let mapped_slots = if import_host {
        mapped_weight_slots(compile_target)
            .into_iter()
            .filter(|slot| {
                !padded_inputs[*slot]
                    && bindings
                        .binary_search_by_key(slot, |(bound, _)| *bound)
                        .is_ok()
            })
            .collect()
    } else {
        Vec::new()
    };
    let weight_inputs = graph
        .inputs()
        .iter()
        .map(|&id| graph.initializers().contains_key(&id))
        .collect();
    let subgroup = capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    let state_layouts = recurrent_boundary_layouts(compile_target, subgroup)?;
    let boundary_pair = |node: &Node, input_port, output_port| {
        let past = node.inputs().get(input_port).copied().flatten()?;
        let present = node.outputs().get(output_port).copied().flatten()?;
        let input = compile_target.inputs().iter().position(|&id| id == past)?;
        let exec_output = compile_target
            .outputs()
            .iter()
            .position(|&id| id == present)?;
        let outer_output = active_outputs[exec_output];
        Some((past, present, input, outer_output, exec_output))
    };
    let mut state_pairs = Vec::new();
    for node in compile_target.nodes().values() {
        let opset = compile_target.effective_opset(node).unwrap_or(0);
        let state_kind = if crate::linear_attention::matches(node, opset) {
            Some(StateKind::Recurrent)
        } else if crate::causal_conv::matches(node, opset) {
            Some(StateKind::Convolution)
        } else {
            None
        };
        if let Some(kind) = state_kind {
            if let Some((past, present, input, output, exec_output)) = boundary_pair(node, 3, 1)
                && let (Some(past_layout), Some(present_layout)) =
                    (state_layouts.get(&past), state_layouts.get(&present))
                && past_layout.shape() == present_layout.shape()
                && logical_shape(compile_target, past)? == logical_shape(compile_target, present)?
            {
                state_pairs.push(StatePair {
                    input,
                    output,
                    exec_output,
                    kind,
                });
            }
        } else if crate::attention::AttentionSpec::parse(node, opset).is_some() {
            for (input_port, output_port) in [(4, 1), (5, 2)] {
                if let Some((past, present, input, output, exec_output)) =
                    boundary_pair(node, input_port, output_port)
                    && compile_target.value(past).dtype() == DataType::Float32
                    && compile_target.value(present).dtype() == DataType::Float32
                    && let (Ok(past_shape), Ok(present_shape)) = (
                        logical_shape(compile_target, past),
                        logical_shape(compile_target, present),
                    )
                    && let ([pb, ph, pl, pw], [nb, nh, nl, nw]) =
                        (past_shape.as_slice(), present_shape.as_slice())
                    && (pb, ph, pw) == (nb, nh, nw)
                    && nl >= pl
                {
                    state_pairs.push(StatePair {
                        input,
                        output,
                        exec_output,
                        kind: StateKind::Attention,
                    });
                }
            }
        }
    }
    let inputs = (0..executable.inputs.len()).map(|_| None).collect();
    let outputs = (0..executable.outputs.len()).map(|_| None).collect();
    let mut is_mapped_slot = vec![false; input_shapes.len()];
    for &slot in &mapped_slots {
        if let Some(flag) = is_mapped_slot.get_mut(slot) {
            *flag = true;
        }
    }
    let mut is_compact_bank = vec![false; input_shapes.len()];
    for plan in &row_bindings {
        if let Some(flag) = is_compact_bank.get_mut(plan.bank_slot) {
            *flag = true;
        }
    }
    Ok(GraphKernel {
        input_shapes,
        input_bytes,
        padded_inputs,
        output_shapes,
        output_bytes,
        active_outputs,
        mapped_slots,
        is_mapped_slot,
        is_compact_bank,
        bindings,
        weight_inputs,
        state_pairs,
        index_status,
        execution: Mutex::new(GraphExecution {
            device,
            executable,
            inputs,
            outputs,
            row_bindings,
            recurrent: HashMap::new(),
            mappings: Vec::new(),
        }),
    })
}

fn reuse_staging(
    previous: &mut [Option<Buffer<'static>>],
    next: &mut [Option<Buffer<'static>>],
    ports: &[Tensor],
) {
    for ((previous, next), port) in previous.iter_mut().zip(next).zip(ports) {
        if previous
            .as_ref()
            .is_some_and(|buffer| buffer.bytes == port.bytes)
        {
            *next = previous.take();
        }
    }
}

struct StatePair {
    input: usize,
    output: usize,
    exec_output: usize,
    kind: StateKind,
}

#[derive(Clone, Copy)]
enum StateKind {
    Attention,
    Convolution,
    Recurrent,
}

struct GraphKernel {
    input_shapes: Vec<(DataType, Vec<usize>)>,
    input_bytes: Vec<usize>,
    padded_inputs: Vec<bool>,
    output_shapes: Vec<(DataType, Vec<usize>)>,
    output_bytes: Vec<usize>,
    active_outputs: Vec<usize>,
    mapped_slots: Vec<usize>,
    is_mapped_slot: Vec<bool>,
    is_compact_bank: Vec<bool>,
    bindings: Vec<InputBinding>,
    weight_inputs: Vec<bool>,
    state_pairs: Vec<StatePair>,
    index_status: GraphIndexStatus,
    execution: Mutex<GraphExecution>,
}

struct GraphExecution {
    device: Device,
    executable: Executable,
    inputs: Vec<Option<Buffer<'static>>>,
    outputs: Vec<Option<Buffer<'static>>>,
    row_bindings: Vec<RowBinding>,
    recurrent: HashMap<usize, Buffer<'static>>,
    mappings: Vec<(u64, RetainedMapping)>,
}

struct RetainedMapping {
    // The imported handle must be dropped before its host lease.
    buffer: Buffer<'static>,
    source: nxrt_ep_api::abi::resources::RetainedMappedSource,
}

// Host row bindings must satisfy Send independently of the device handles.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<RowBinding>();
};

// SAFETY: prepare checks the backend's thread-transfer capability. These handles
// and their Device references are confined to one owner under the execution mutex.
unsafe impl Send for GraphExecution {}

#[cfg(test)]
pub(super) fn import_input<'a>(
    device: &Device,
    backing: &'a [u8],
    data: *const u8,
    bytes: usize,
) -> Result<(Buffer<'a>, std::ops::Range<usize>)> {
    let range = imported_range(backing, data, bytes)?;
    Ok((device.import(backing)?, range))
}

fn imported_range(backing: &[u8], data: *const u8, bytes: usize) -> Result<std::ops::Range<usize>> {
    (data as usize)
        .checked_sub(backing.as_ptr() as usize)
        .and_then(|offset| offset.checked_add(bytes).map(|end| offset..end))
        .filter(|range| range.end <= backing.len())
        .ok_or_else(|| invalid("whole-graph mapped input exceeds its certified backing"))
}

impl Kernel for GraphKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn mapped_input_slots(&self) -> &[usize] {
        &self.mapped_slots
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        if inputs.len() != self.input_shapes.len() || outputs.len() != self.output_shapes.len() {
            return Err(invalid(
                "whole graph boundary arity differs from the compiled model",
            ));
        }
        for (slot, ((input, (dtype, shape)), &bytes)) in inputs
            .iter()
            .zip(&self.input_shapes)
            .zip(&self.input_bytes)
            .enumerate()
        {
            if input.dtype != *dtype
                || input.shape != shape
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(invalid(format!(
                    "whole graph input {slot} must be dense host {dtype:?} {shape:?}"
                )));
            }
            if input.byte_offset != 0
                || (bytes > 0
                    && (input.data.0.is_null()
                        || bytes > isize::MAX as usize
                        || (input.data.0 as usize).checked_add(bytes).is_none()))
            {
                input.validate()?;
            }
        }
        for (slot, ((output, (dtype, shape)), &bytes)) in outputs
            .iter()
            .zip(&self.output_shapes)
            .zip(&self.output_bytes)
            .enumerate()
        {
            if output.dtype != *dtype
                || output.shape != shape
                || output.is_absent()
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(invalid(format!(
                    "whole graph output {slot} must be dense host {dtype:?} {shape:?}"
                )));
            }
            if output.byte_offset != 0
                || (bytes > 0
                    && (output.data.0.is_null()
                        || bytes > isize::MAX as usize
                        || (output.data.0 as usize).checked_add(bytes).is_none()))
            {
                output.validate()?;
            }
        }
        let mut execution = self
            .execution
            .lock()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        let GraphExecution {
            device,
            executable,
            inputs: bound_inputs,
            outputs: bound_outputs,
            row_bindings,
            recurrent,
            mappings,
        } = &mut *execution;
        let input_started = graph_timer();
        let mut reusable_states = HashMap::new();
        let mut reused_state_bytes = 0;
        let mut reused_kv_bytes = 0;
        let mut reused_convolution_bytes = 0;
        if !recurrent.is_empty() {
            for pair in &self.state_pairs {
                let input = &inputs[pair.input];
                let bytes = input.byte_size();
                let Some(resident) = recurrent
                    .get_mut(&pair.output)
                    .filter(|buffer| buffer.bytes == bytes && bytes != 0)
                else {
                    continue;
                };
                // SAFETY: the dispatcher validated this dense host input. Comparing
                // the contents allows callers to reset or substitute state freely.
                let supplied = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), bytes) };
                if resident.host_bytes()? == supplied {
                    reusable_states.insert(pair.input, pair.output);
                    reused_state_bytes += bytes;
                    match pair.kind {
                        StateKind::Attention => reused_kv_bytes += bytes,
                        StateKind::Convolution => reused_convolution_bytes += bytes,
                        StateKind::Recurrent => {}
                    }
                }
            }
        }
        let mut input_allocations = 0;
        let mut staged_input_bytes = 0;
        let mut staged_weight_bytes = 0;
        // Weight views share the retained backing across executions and graph
        // specializations. Each port still binds exactly its declared subrange.
        let mut compact_inputs = HashMap::new();
        if !row_bindings.is_empty() {
            for plan in row_bindings.iter_mut() {
                let [rows, identities] = plan.prepare(inputs, context)?;
                compact_inputs.insert(plan.first_port, rows);
                compact_inputs.insert(plan.first_port + 1, identities);
            }
        }
        let mut mapping_used = vec![false; mappings.len()];
        let mut last_mapping_idx = 0usize;
        let mut imported = Vec::with_capacity(inputs.len());
        for (slot, input) in inputs.iter().enumerate() {
            let entry = if self.is_mapped_slot[slot] && !self.is_compact_bank[slot] {
                if let Some(backing) = input.mapped_source() {
                    let range = imported_range(backing, input.data_ptr(), input.byte_size())?;
                    let key = input.mapped_source_identity().ok_or_else(|| {
                        invalid("whole graph mapped input has no certified source identity")
                    })?;
                    let idx = if let Some((cached_key, cached)) = mappings.get(last_mapping_idx)
                        && *cached_key == key
                    {
                        let retained = cached.source.bytes();
                        if retained.as_ptr() != backing.as_ptr() || retained.len() != backing.len()
                        {
                            return Err(invalid(
                                "whole graph mapped source identity changed its backing",
                            ));
                        }
                        last_mapping_idx
                    } else if let Some(idx) = mappings.iter().position(|(k, _)| *k == key) {
                        let retained = mappings[idx].1.source.bytes();
                        if retained.as_ptr() != backing.as_ptr() || retained.len() != backing.len()
                        {
                            return Err(invalid(
                                "whole graph mapped source identity changed its backing",
                            ));
                        }
                        last_mapping_idx = idx;
                        idx
                    } else {
                        let source = input.retain_mapped_source()?.ok_or_else(|| {
                            invalid("whole graph cannot retain the certified input mapping")
                        })?;
                        let bytes = source.bytes();
                        // SAFETY: the handle and source move together into
                        // RetainedMapping, whose handle is dropped first.
                        let bytes =
                            unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
                        // SAFETY: the retained host source certifies the
                        // readable import extent and owns it until drop.
                        let buffer =
                            unsafe { device.import_backing(bytes, source.import_backing_len())? };
                        let idx = mappings.len();
                        mappings.push((key, RetainedMapping { buffer, source }));
                        mapping_used.push(true);
                        last_mapping_idx = idx;
                        idx
                    };
                    mapping_used[idx] = true;
                    Some((idx, range))
                } else {
                    None
                }
            } else {
                None
            };
            imported.push(entry);
        }
        if mapping_used.iter().any(|&used| !used) {
            let mut remap = vec![0usize; mappings.len()];
            let mut write = 0usize;
            for (read, &used) in mapping_used.iter().enumerate() {
                if used {
                    remap[read] = write;
                    write += 1;
                }
            }
            let mut iter = mapping_used.iter();
            mappings.retain(|_| *iter.next().unwrap_or(&false));
            for slot in imported.iter_mut().flatten() {
                slot.0 = remap[slot.0];
            }
        }
        let can_borrow_host = device.can_borrow_host();
        let has_reusable_states = !reusable_states.is_empty();
        let borrowed = inputs
            .iter()
            .zip(&imported)
            .enumerate()
            .map(|(slot, (input, imported))| {
                if !can_borrow_host
                    || imported.is_some()
                    || input.byte_size() == 0
                    || self.padded_inputs[slot]
                    || self.is_compact_bank[slot]
                    || self
                        .bindings
                        .binary_search_by_key(&slot, |(s, _)| *s)
                        .is_err()
                    || (has_reusable_states && reusable_states.contains_key(&slot))
                {
                    return Ok(None);
                }
                // SAFETY: validation established a live, dense host input.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                device.borrow_input(bytes).map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        for (port, ((slot, range), staging)) in self
            .bindings
            .iter()
            .zip(bound_inputs.iter_mut())
            .enumerate()
        {
            if imported[*slot].is_some()
                || borrowed[*slot].is_some()
                || (has_reusable_states && reusable_states.contains_key(slot))
            {
                // This port already has live backing. Retaining a copy from a
                // staged call can keep an entire KV input allocation resident.
                *staging = None;
                continue;
            }
            let size = range.len();
            staged_input_bytes += size;
            if self.weight_inputs[*slot] {
                staged_weight_bytes += size;
            }
            if staging.is_none() {
                *staging = Some(device.allocate(size, true)?);
                input_allocations += 1;
            }
            let buffer = staging.as_mut().expect("staging buffer was allocated");
            let bytes = if let Some(prepared) = compact_inputs.get(&port) {
                prepared
            } else {
                let end = range.end.min(self.input_bytes[*slot]);
                // SAFETY: compilation validated the host range. Its only
                // permitted overrun is the internal half-word padding.
                unsafe {
                    std::slice::from_raw_parts(
                        inputs[*slot].data_ptr::<u8>().add(range.start),
                        end - range.start,
                    )
                }
            };
            let (data, padding) = buffer.host_bytes()?.split_at_mut(bytes.len());
            data.copy_from_slice(bytes);
            padding.fill(0);
        }
        let input_spans = self
            .bindings
            .iter()
            .zip(bound_inputs.iter())
            .map(|((slot, part), staging)| match &imported[*slot] {
                Some((idx, whole)) => mappings[*idx]
                    .1
                    .buffer
                    .span(whole.start + part.start..whole.start + part.end),
                None => {
                    if has_reusable_states && let Some(output) = reusable_states.get(slot) {
                        recurrent[output].span(part.clone())
                    } else if let Some(buffer) = &borrowed[*slot] {
                        buffer.span(part.clone())
                    } else {
                        staging
                            .as_ref()
                            .expect("staging buffer was allocated")
                            .span(0..part.len())
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let active_count = self.active_outputs.len();
        if active_count == 0 {
            return Ok(());
        }
        // Ordinary outputs of checked graphs publish only after the device
        // status is valid. Explicit owner scratch is discardable on failure.
        let mut direct = if device.can_borrow_host() {
            if !self.index_status.checked && self.state_pairs.is_empty() {
                vec![true; active_count]
            } else {
                let all_scratch = crate::shared_tensor::scratch_outputs(outputs);
                self.active_outputs
                    .iter()
                    .map(|&outer| all_scratch[outer])
                    .collect()
            }
        } else {
            vec![false; active_count]
        };
        for ((direct, &outer), port) in direct
            .iter_mut()
            .zip(&self.active_outputs)
            .zip(&executable.outputs)
        {
            *direct &= self.output_bytes[outer] == port.bytes;
        }
        let mut active_exec_slot = vec![None; outputs.len()];
        for (exec_slot, &outer_slot) in self.active_outputs.iter().enumerate() {
            active_exec_slot[outer_slot] = Some(exec_slot);
        }
        let mut output_allocations = 0;
        for (slot, (staging, port)) in bound_outputs
            .iter_mut()
            .zip(&executable.outputs)
            .enumerate()
        {
            if direct.get(slot).copied().unwrap_or(false) {
                // The caller's shared scratch is the output allocation. A
                // previous staged call may have left a full state buffer here.
                *staging = None;
            } else if staging.is_none() {
                *staging = Some(device.allocate(port.bytes, true)?);
                output_allocations += 1;
            }
        }
        let run_started;
        {
            let mut borrowed: Vec<Option<Buffer<'_>>> = (0..active_count).map(|_| None).collect();
            for (outer_slot, output) in outputs.iter_mut().enumerate() {
                if let Some(exec_slot) = active_exec_slot[outer_slot]
                    && direct[exec_slot]
                {
                    // SAFETY: all outputs were validated as writable dense host
                    // tensors. The buffer cannot outlive this dispatch.
                    borrowed[exec_slot] = Some(unsafe { device.borrow_output(output) }?);
                }
            }
            let output_spans = bound_outputs
                .iter()
                .zip(&executable.outputs)
                .enumerate()
                .map(|(slot, (staging, port))| {
                    if let Some(buffer) = borrowed.get(slot).and_then(Option::as_ref) {
                        buffer.span(0..port.bytes)
                    } else {
                        staging
                            .as_ref()
                            .expect("output staging was allocated")
                            .span(0..port.bytes)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            run_started = graph_timer();
            device.execute(&[Dispatch {
                executable,
                inputs: &input_spans,
                outputs: &output_spans,
            }])?;
        }
        if self.index_status.checked {
            let status = bound_outputs[active_count]
                .as_mut()
                .expect("status staging was allocated")
                .host_bytes()?;
            if status != 0_f32.to_ne_bytes() {
                // The GPU status owns rejection and output publication. Only
                // replay direct host operands on failure to recover diagnostics.
                for &(slot, bounds) in &self.index_status.tensor_scatter_inputs {
                    bounds.validate(&inputs[slot])?;
                }
                return Err(invalid(
                    "whole graph index is outside the selected axis, packed row table, or packed expert bank, or Range limits disagree with its output shape",
                ));
            }
        }
        let output_started = graph_timer();
        let mut copied_output_bytes = 0;
        let mut direct_output_bytes = 0;
        for (exec_slot, &outer_slot) in self.active_outputs.iter().enumerate() {
            let output = &mut outputs[outer_slot];
            if direct[exec_slot] {
                direct_output_bytes += output.byte_size();
                continue;
            }
            copied_output_bytes += output.byte_size();
            let src = &bound_outputs[exec_slot]
                .as_mut()
                .expect("output staging was allocated")
                .host_bytes()?[..self.output_bytes[outer_slot]];
            // SAFETY: the validated host destination is disjoint from staging
            // and covers exactly these logical bytes, excluding wire padding.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), output.data_ptr_mut::<u8>(), src.len());
            }
        }
        // Rotate only a successful staged state. A caller with explicit scratch
        // owns its own committed/scratch lifetime and never needs this copy.
        recurrent.retain(|outer_output, _| {
            self.state_pairs
                .iter()
                .find(|pair| pair.output == *outer_output)
                .is_some_and(|pair| !direct[pair.exec_output])
        });
        for pair in &self.state_pairs {
            if direct[pair.exec_output] {
                continue;
            }
            let produced = bound_outputs[pair.exec_output]
                .take()
                .expect("state staging was allocated");
            let previous = recurrent.insert(pair.output, produced);
            bound_outputs[pair.exec_output] = previous
                .filter(|buffer| buffer.bytes == executable.outputs[pair.exec_output].bytes);
        }
        if let Some(((input_started, run_started), output_started)) =
            input_started.zip(run_started).zip(output_started)
        {
            eprintln!(
                "drift-graph-run inputs={} outputs={} host_upload_bytes={} host_weight_upload_bytes={} host_download_bytes={} direct_output_bytes={} reused_state_bytes={} reused_kv_bytes={} reused_convolution_bytes={} imported_mappings={} staging_allocations={}/{} bind_ms={:.3} run_ms={:.3} publish_ms={:.3}",
                self.bindings.len(),
                outputs.len(),
                staged_input_bytes,
                staged_weight_bytes,
                copied_output_bytes,
                direct_output_bytes,
                reused_state_bytes,
                reused_kv_bytes,
                reused_convolution_bytes,
                mappings.len(),
                input_allocations,
                output_allocations,
                (run_started - input_started).as_secs_f64() * 1000.0,
                (output_started - run_started).as_secs_f64() * 1000.0,
                output_started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn paired_projection_reuses_only_a_private_column() {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let mut value = |shape| graph.create_value(DataType::Float32, static_shape(shape));
    let x = value([1, 32]);
    let column = value([32, 1]);
    let wide = value([4, 32]);
    let tr = value([32, 4]);
    let raw = value([1, 1]);
    let gate = value([1, 1]);
    let scores = value([1, 4]);
    for input in [x, column, wide] {
        graph.add_input(input);
    }
    graph.add_output(gate);
    graph.add_output(scores);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(column)],
        vec![raw],
    ));
    graph.insert_node(Node::new(NodeId(1), "Sigmoid", vec![Some(raw)], vec![gate]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Transpose",
        vec![Some(wide)],
        vec![tr],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(x), Some(tr)],
        vec![scores],
    ));
    let pairs = |g: &Graph| {
        let (id, weight, _) = direct_matmul_source(g, g.node(NodeId(2))).unwrap();
        pair_ordered_matmuls(
            g,
            &[NodeId(0), NodeId(1), NodeId(2), NodeId(3)],
            &mut HashMap::from([(id, weight)]),
            &mut Default::default(),
        )
        .unwrap()
    };
    let [router, scalar] = pairs(&graph)[&NodeId(0)];
    assert_eq!(router.output, scores);
    assert_eq!(scalar.output, gate);
    assert_eq!(scalar.weights, column);
    assert_eq!(scalar.layout.shape(), [1, 1, 1, 32]);
    let mut prefill = graph.clone();
    for (id, cols) in [(x, 32), (raw, 1), (gate, 1), (scores, 4)] {
        prefill.value_mut(id).set_shape(static_shape([3, cols]));
    }
    assert!(pairs(&prefill).is_empty());
    graph.add_output(column);
    assert!(pairs(&graph).is_empty());
}

#[cfg(test)]
#[test]
fn folded_gate_requires_private_views() {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let src = graph.create_value(DataType::Float32, static_shape([1, 1, 2, 3, 8]));
    let tr = graph.create_value(DataType::Float32, static_shape([1, 1, 3, 2, 8]));
    let [view, sig, data, out] =
        std::array::from_fn(|_| graph.create_value(DataType::Float32, static_shape([1, 1, 6, 8])));
    graph.add_input(src);
    graph.add_input(data);
    graph.add_output(out);
    let shape = graph.create_value(DataType::Int64, static_shape([4]));
    graph.set_initializer(
        shape,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![4],
                [1_i64, 1, 6, 8]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(src)], vec![tr]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
    graph.insert_node(transpose);
    graph.insert_node(Node::new(
        NodeId(1),
        "Reshape",
        vec![Some(tr), Some(shape)],
        vec![view],
    ));
    graph.insert_node(Node::new(NodeId(2), "Sigmoid", vec![Some(view)], vec![sig]));
    graph.insert_node(Node::new(
        NodeId(3),
        "Mul",
        vec![Some(sig), Some(data)],
        vec![out],
    ));
    let matches = |g: &Graph| {
        permuted_sigmoid_gate(g, &MatchSession::new(g).unwrap(), g.node(NodeId(3))).is_some()
    };
    assert!(matches(&graph));
    graph.add_output(tr);
    assert!(!matches(&graph));
}

#[cfg(test)]
#[test]
fn recurrent_query_geometry_uses_decode_cache_only_for_one_row() {
    use nxrt_ir::{Attribute, NodeId, static_shape};

    for rows in [1, 3] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let input = graph.create_value(DataType::Float32, static_shape([1, rows, 4]));
        let output = graph.create_value(DataType::Float32, static_shape([1, rows, 4]));
        let mut recurrent = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(input); 3],
            vec![output],
        );
        for name in ["q_num_heads", "kv_num_heads"] {
            recurrent.attributes.insert(name.into(), Attribute::Int(1));
        }
        graph.insert_node(recurrent);
        assert_eq!(single_query_past(&graph), (rows == 1).then_some(0));
    }
}

#[cfg(test)]
#[test]
fn packed_attention_cache_keeps_casts_that_are_observable() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let cache = graph.create_value(DataType::Float16, static_shape([1, 1, 8, 8]));
    let cast = graph.create_value(DataType::Float32, static_shape([1, 1, 8, 8]));
    let query = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    let result = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    for input in [cache, query] {
        graph.add_input(input);
    }
    graph.add_output(result);
    let mut widen = Node::new(NodeId(0), "Cast", vec![Some(cache)], vec![cast]);
    widen
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(widen);
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(query), Some(cast), Some(cast)],
        vec![result],
    ));
    assert_eq!(
        packed_attention_casts(&graph),
        HashMap::from([(cast, cache)])
    );
    graph.add_output(cast);
    assert!(packed_attention_casts(&graph).is_empty());
}

#[cfg(test)]
#[test]
fn flat_attention_cache_requires_a_single_layout_aware_consumer() {
    use nxrt_ir::{Attribute, NodeId, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let past = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    let present = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    let updates = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
    let indices = graph.create_value(DataType::Int64, static_shape([1, 2, 1, 4]));
    let query = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
    let value = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, 8]));
    let result = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
    for input in [past, updates, indices, query, value, mask] {
        graph.add_input(input);
    }
    graph.set_outputs(vec![result, present]);
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(past), Some(indices), Some(updates)],
        vec![present],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(scatter);
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(query), Some(present), Some(value), Some(mask)],
        vec![result],
    ));
    let layouts = flat_scatter_cache_layouts(&graph).unwrap();
    assert_eq!(layouts.len(), 2);
    assert_eq!(layouts[&past].shape(), [1, 1, 1, 64]);
    assert_eq!(layouts[&present].shape(), [1, 1, 1, 64]);

    let other = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Identity",
        vec![Some(present)],
        vec![other],
    ));
    graph.add_output(other);
    assert!(flat_scatter_cache_layouts(&graph).unwrap().is_empty());
}

#[test]
fn scatter_can_read_an_index_view_with_an_observable_expand() {
    use nxrt_ir::{Attribute, TensorData, static_shape};

    let mut graph = Graph::default();
    graph.set_opset_import(String::new(), 29);
    let scalar = graph.create_value(DataType::Int64, static_shape([1, 1, 1]));
    let shape = graph.create_value(DataType::Int64, static_shape([3]));
    let expanded = graph.create_value(DataType::Int64, static_shape([1, 1, 8]));
    let data = graph.create_value(DataType::Float16, static_shape([1, 4, 8]));
    let update = graph.create_value(DataType::Float16, static_shape([1, 1, 8]));
    let output = graph.create_value(DataType::Float16, static_shape([1, 4, 8]));
    for input in [scalar, data, update] {
        graph.add_input(input);
    }
    graph.set_initializer(
        shape,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [1_i64, 1, 8]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(scalar), Some(shape)],
        vec![expanded],
    ));
    let mut scatter = Node::new(
        NodeId(1),
        "ScatterElements",
        vec![Some(data), Some(expanded), Some(update)],
        vec![output],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(scatter);
    graph.add_output(output);
    assert_eq!(
        scatter_index_expand(&graph, graph.node(NodeId(0)), 29),
        Some((scalar, expanded, true))
    );

    graph.add_output(expanded);
    assert_eq!(
        scatter_index_expand(&graph, graph.node(NodeId(0)), 29),
        Some((scalar, expanded, false))
    );
    assert!(reads_scatter_index(&graph, graph.node(NodeId(1)), expanded));
}

#[cfg(test)]
#[test]
fn whole_partition_admits_shape_derived_reshape_cast_like_and_prunes_empty_branches() {
    use nxrt_ir::{Attribute, Dim, NodeId, SymbolId, TensorData, static_shape};

    // 1) Shape-derived Reshape (Concat(Shape(x), Const)) + CastLike admission.
    let mut graph = Graph::new();
    graph.set_opset_import("", 24);
    let seq = Dim::Symbolic(SymbolId(0));
    let x = graph.create_value(DataType::Float32, vec![Dim::Static(1), seq, Dim::Static(8)]);
    let w = graph.create_value(DataType::Float32, static_shape([8, 8]));
    let mm = graph.create_value(DataType::Float32, vec![Dim::Static(1), seq, Dim::Static(8)]);
    let x_shape = graph.create_value(DataType::Int64, static_shape([3]));
    let tail = graph.create_value(DataType::Int64, static_shape([2]));
    let target = graph.create_value(DataType::Int64, static_shape([5]));
    let reshaped = graph.create_value(
        DataType::Float32,
        vec![Dim::Static(1), seq, Dim::Static(2), Dim::Static(4)],
    );
    let cast_out = graph.create_value(
        DataType::Float32,
        vec![Dim::Static(1), seq, Dim::Static(2), Dim::Static(4)],
    );
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(cast_out);
    graph.set_initializer(
        tail,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [2_i64, 4].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![mm],
    ));
    graph.insert_node(Node::new(NodeId(1), "Shape", vec![Some(mm)], vec![x_shape]));
    let mut concat = Node::new(
        NodeId(2),
        "Concat",
        vec![Some(x_shape), Some(tail)],
        vec![target],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(concat);
    graph.insert_node(Node::new(
        NodeId(3),
        "Reshape",
        vec![Some(mm), Some(target)],
        vec![reshaped],
    ));
    graph.insert_node(Node::new(
        NodeId(4),
        "CastLike",
        vec![Some(reshaped), Some(mm)],
        vec![cast_out],
    ));
    assert!(admits_source(&graph));
    assert!(admits_default_whole_partition(&graph));

    // A genuinely runtime-data-derived Reshape shape must still be rejected.
    let dyn_shape = graph.create_value(DataType::Int64, static_shape([4]));
    graph.add_input(dyn_shape);
    graph.replace_input(NodeId(3), 1, Some(dyn_shape));
    assert!(!admits_default_whole_partition(&graph));

    // 2) Empty-branch pruning drops zero-byte outputs and zero-element Concat operands.
    let mut multi = Graph::new();
    multi.set_opset_import("", 24);
    let active = multi.create_value(DataType::Float32, static_shape([1, 4, 8]));
    let empty = multi.create_value(DataType::Float32, static_shape([1, 0, 8]));
    let empty_neg = multi.create_value(DataType::Float32, static_shape([1, 0, 8]));
    let joined = multi.create_value(DataType::Float32, static_shape([1, 4, 8]));
    multi.add_input(active);
    multi.add_input(empty);
    multi.add_output(joined);
    multi.add_output(empty_neg);
    multi.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(empty)],
        vec![empty_neg],
    ));
    let mut join = Node::new(
        NodeId(1),
        "Concat",
        vec![Some(active), Some(empty_neg)],
        vec![joined],
    );
    join.attributes.insert("axis".into(), Attribute::Int(1));
    multi.insert_node(join);
    let (pruned, active_outputs) =
        prune_empty_branches(&multi, &[128, 0]).expect("empty branch should prune");
    assert_eq!(active_outputs, vec![0]);
    assert_eq!(pruned.outputs(), &[joined]);
    assert_eq!(pruned.num_nodes(), 1);
    let remaining = pruned.nodes().values().next().unwrap();
    assert_eq!(remaining.op_type, "Identity");
    assert_eq!(remaining.inputs(), &[Some(active)]);

    // Empty-output Gather with non-empty indices must NOT be pruned (preserves runtime OOB validation).
    let mut checked = Graph::new();
    checked.set_opset_import("", 24);
    let live_in = checked.create_value(DataType::Float32, static_shape([1, 4]));
    let empty_table = checked.create_value(DataType::Float32, static_shape([2, 0]));
    let nonempty_idx = checked.create_value(DataType::Int64, static_shape([1]));
    let live_out = checked.create_value(DataType::Float32, static_shape([1, 4]));
    let empty_out = checked.create_value(DataType::Float32, static_shape([1, 0]));
    checked.add_input(live_in);
    checked.add_input(empty_table);
    checked.add_input(nonempty_idx);
    checked.add_output(live_out);
    checked.add_output(empty_out);
    checked.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(live_in)],
        vec![live_out],
    ));
    checked.insert_node(Node::new(
        NodeId(1),
        "Gather",
        vec![Some(empty_table), Some(nonempty_idx)],
        vec![empty_out],
    ));
    assert!(prune_empty_branches(&checked, &[16, 0]).is_none());
}

#[cfg(test)]
#[test]
fn whole_graph_only_admits_narrow_matmul_when_its_result_is_shape_metadata() {
    use nxrt_ir::{Dim, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let batch = Dim::Symbolic(graph.intern_symbol("batch"));
    let left = graph.create_value(
        DataType::Float16,
        vec![batch, Dim::Static(4), Dim::Static(6)],
    );
    let right = graph.create_value(DataType::Float16, static_shape([6, 8]));
    let product = graph.create_value(
        DataType::Float16,
        vec![batch, Dim::Static(4), Dim::Static(8)],
    );
    let shape = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_inputs(vec![left, right]);
    graph.set_outputs(vec![shape]);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(left), Some(right)],
        vec![product],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(product)],
        vec![shape],
    ));
    assert!(admits_source(&graph));
    graph.add_output(product);
    assert!(!admits_source(&graph));
}

#[cfg(test)]
#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_symbolic_graph_stages_half_word_tails_without_writing_past_output() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, Dim};

    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let shape = vec![rows, Dim::Static(3)];
    let x = graph.create_value(DataType::BFloat16, shape.clone());
    let wide = graph.create_value(DataType::Float32, shape.clone());
    let y = graph.create_value(DataType::BFloat16, shape);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    for (input, output, dtype) in [(x, wide, DataType::Float32), (wide, y, DataType::BFloat16)] {
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        node.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        graph.insert_node(node);
    }
    let kernel = prepare(backend.primitive_api.clone(), &graph)?;
    let input = [65_536., -3., 0.5, 7., 0., 4.].map(|x| half::bf16::from_f32(x).to_bits());
    let cpu = DeviceId::cpu();
    for rows in [1, 2, 1] {
        let shape = [rows, 3];
        let len = rows * 3;
        let mut output = [0xdead_u16; 7];
        kernel.execute(
            &[TensorView::new(
                DevicePtr(input[..len].as_ptr().cast()),
                DataType::BFloat16,
                &shape,
                &[3, 1],
                cpu,
            )],
            &mut [TensorMut::new(
                DevicePtrMut(output[..len].as_mut_ptr().cast()),
                DataType::BFloat16,
                &shape,
                &[3, 1],
                cpu,
            )],
        )?;
        assert_eq!(&output[..len], &input[..len]);
        assert!(output[len..].iter().all(|&lane| lane == 0xdead));
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn whole_graph_rms_admission_proves_scale_broadcast_and_storage() {
    for (dtype, channels, accepted) in [
        (DataType::Float32, 3, true),
        (DataType::Float32, 4, false),
        (DataType::Float16, 3, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 23);
        let batch = graph.intern_symbol("batch");
        let shape = vec![nxrt_ir::Dim::Symbolic(batch), nxrt_ir::Dim::Static(3)];
        let x = graph.create_value(dtype, shape.clone());
        let scale = graph.create_value(dtype, nxrt_ir::static_shape([channels]));
        let y = graph.create_value(dtype, shape);
        graph.set_inputs(vec![x, scale]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![y],
        ));
        assert_eq!(
            admits_source(&graph),
            accepted,
            "{dtype:?} scale [{channels}]"
        );
    }
}

#[cfg(test)]
#[test]
fn narrow_add_uses_whole_graph_only_for_a_proven_nonempty_broadcast() {
    use nxrt_ir::{Dim, static_shape};

    for (symbolic, whole) in [(false, true), (true, false)] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let width = if symbolic {
            Dim::Symbolic(graph.intern_symbol("width"))
        } else {
            Dim::Static(1)
        };
        let dtype = DataType::Float16;
        let left = graph.create_named_value("left", dtype, vec![Dim::Static(2), width]);
        let right = graph.create_named_value("right", dtype, static_shape([1, 3]));
        let output = graph.create_named_value("output", dtype, static_shape([2, 3]));
        graph.set_inputs(vec![left, right]);
        graph.set_outputs(vec![output]);
        let id = NodeId(0);
        graph.insert_node(Node::new(
            id,
            "Add",
            vec![Some(left), Some(right)],
            vec![output],
        ));
        assert!(crate::elementwise::claims_narrow_add(
            graph.node(id),
            &graph,
            13
        ));
        assert_eq!(admits_source(&graph), whole);
    }
}

#[cfg(test)]
#[test]
fn standalone_value_sized_range_does_not_take_shape_specialization() {
    use nxrt_ir::{Dim, TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let start = graph.create_named_value("start", DataType::Int64, vec![]);
    let limit = graph.create_named_value("limit", DataType::Int64, vec![]);
    let delta = graph.create_named_value("delta", DataType::Int64, vec![]);
    let length = Dim::Symbolic(graph.intern_symbol("length"));
    let output = graph.create_named_value("output", DataType::Int64, vec![length]);
    graph.set_inputs(vec![start, limit, delta]);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Range",
        vec![Some(start), Some(limit), Some(delta)],
        vec![output],
    ));
    assert!(!admits_source(&graph));

    for (id, value) in [(start, 0_i64), (delta, 2)] {
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![], value.to_le_bytes().to_vec()).into(),
            ),
        );
    }
    let source_length = Dim::Symbolic(graph.intern_symbol("source_length"));
    let input = graph.create_named_value("x", DataType::Float32, vec![source_length]);
    let shape = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_inputs(vec![input]);
    graph.insert_node(Node::new(
        NodeId(1),
        "Shape",
        vec![Some(input)],
        vec![shape],
    ));
    let mut reduction = Node::new(NodeId(2), "ReduceMax", vec![Some(shape)], vec![limit]);
    reduction
        .attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    graph.insert_node(reduction);
    graph.validate().unwrap();
    assert!(admits_source(&graph), "retain shape-derived specialization");
}

#[cfg(test)]
#[test]
fn whole_graph_swish_admission_preserves_the_typed_execution_boundary() {
    for (dtype, accepted) in [
        (DataType::Float32, true),
        (DataType::Float16, false),
        (DataType::BFloat16, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let input = graph.create_named_value("x", dtype, nxrt_ir::static_shape([5]));
        let output = graph.create_named_value("y", dtype, nxrt_ir::static_shape([5]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(input)],
            vec![output],
        ));
        graph.validate().unwrap();
        assert_eq!(admits_source(&graph), accepted, "{dtype:?} Swish");
    }
}

#[cfg(test)]
#[test]
fn whole_graph_recurrence_admission_preserves_typed_singletons_and_fusion() {
    use nxrt_ir::{Attribute, Dim, static_shape};

    for (tokens, state_type, fused, accepted) in [
        (None, DataType::Float32, false, false),
        (Some(0), DataType::Float32, false, false),
        (Some(2), DataType::BFloat16, false, false),
        (Some(2), DataType::Float32, false, true),
        (None, DataType::Float32, true, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let time = match tokens {
            Some(count) => Dim::Static(count),
            None => Dim::Symbolic(graph.intern_symbol("time")),
        };
        let token_shape = vec![Dim::Static(1), time, Dim::Static(2)];
        let [q, k, v, y] =
            [(); 4].map(|()| graph.create_value(DataType::Float32, token_shape.clone()));
        let [past, present] =
            [(); 2].map(|()| graph.create_value(state_type, static_shape([1, 1, 2, 2])));
        graph.set_inputs(vec![q, k, v, past]);
        let mut node = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(q), Some(k), Some(v), Some(past)],
            vec![y, present],
        );
        for name in ["q_num_heads", "kv_num_heads"] {
            node.attributes.insert(name.into(), Attribute::Int(1));
        }
        node.attributes
            .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));
        graph.insert_node(node);
        let output = if fused {
            let output = graph.create_value(DataType::Float32, token_shape);
            graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![output]));
            output
        } else {
            y
        };
        graph.set_outputs(vec![output, present]);
        graph.validate().unwrap();
        assert_eq!(
            admits_source(&graph),
            accepted,
            "{tokens:?} tokens, {state_type:?} state, adjacent compute={fused}"
        );
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_rms_accepts_intermediate_rank_resolved_by_shape_specialization() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, Dim, TensorData, static_shape};
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 23);
    let rank_cut = Dim::Symbolic(graph.intern_symbol("rank_cut"));
    let x = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
    let control = graph.create_value(DataType::Float32, vec![rank_cut]);
    let scale = graph.create_value(DataType::Float32, static_shape([3]));
    let complete = graph.create_value(DataType::Int64, static_shape([3]));
    let start = graph.create_value(DataType::Int64, static_shape([1]));
    let tail_rank = Dim::Symbolic(graph.intern_symbol("tail_rank"));
    let tail = graph.create_value(DataType::Int64, vec![tail_rank]);
    let end = graph.create_value(DataType::Int64, static_shape([1]));
    let compact = graph.create_value(DataType::Float32, Vec::new());
    let normalized = graph.create_value(DataType::Undefined, Vec::new());
    graph.mark_value_shape_unknown(compact);
    graph.mark_value_shape_unknown(normalized);
    let final_shape = graph.create_value(DataType::Int64, static_shape([1]));
    for id in [end, final_shape] {
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 3_i64.to_le_bytes().to_vec()).into(),
            ),
        );
    }
    let output = graph.create_value(DataType::Float32, static_shape([3]));
    graph.set_inputs(vec![x, control, scale]);
    graph.set_outputs(vec![output]);
    for (op, input, out) in [
        ("Shape", vec![x], complete),
        ("Shape", vec![control], start),
        ("Slice", vec![complete, start, end], tail),
        ("Reshape", vec![x, tail], compact),
        ("RMSNormalization", vec![compact, scale], normalized),
        ("Reshape", vec![normalized, final_shape], output),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            input.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    assert!(admits_source(&graph));
    let kernel = prepare(backend.primitive_api.clone(), &graph)?;
    let data = [1_f32, 2., 3.];
    let control = [0_f32; 2];
    let gains = [1_f32; 3];
    let cpu = DeviceId::cpu();
    let d = (14_f32 / 3. + 1e-5).sqrt();
    for cut in [1, 2, 1] {
        let mut out = [f32::NAN; 3];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 1, 3],
                    &[3, 3, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(control.as_ptr().cast()),
                    DataType::Float32,
                    &[cut],
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(gains.as_ptr().cast()),
                    DataType::Float32,
                    &[3],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &[3],
                &[1],
                cpu,
            )],
        )?;
        assert!(
            out.into_iter()
                .zip(data)
                .all(|(actual, x)| (actual - x / d).abs() < 1e-6),
            "{out:?}"
        );
    }
    Ok(())
}
