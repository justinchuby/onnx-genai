//! Recognize a private FP32 normalized, gated readout of LinearAttention.

use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, RUNTIME_DOMAIN, ValueId, WeightRef,
    graph_rewrite::ClosedReplacement, linear_attention::READOUT_OP, pattern::MatchSession,
};

use crate::{OptimizationPass, PassContext, Result};

pub struct LinearAttentionReadoutFusion;

fn standard(graph: &Graph, node: &Node, op: &str, minimum_opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && graph
            .effective_opset(node)
            .is_some_and(|v| v >= minimum_opset)
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
}

fn reshape(graph: &Graph, node: &Node) -> Option<(ValueId, Vec<i64>)> {
    let [Some(data), Some(target)] = node.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, node, "Reshape", 14)
        || !node
            .attributes
            .iter()
            .all(|(name, value)| name == "allowzero" && value.as_int() == Some(0))
        || graph.value(*target).dtype() != DataType::Int64
        || !graph.is_constant_initializer(*target)
    {
        return None;
    }
    let WeightRef::Inline(value) = graph.initializers().get(target)? else {
        return None;
    };
    let values = onnx_runtime_ir::read_vec_le::<i64>(&value.data).ok()?;
    (value.dims.as_slice() == [values.len()]).then_some((*data, values))
}

fn recognize(
    graph: &Graph,
    root: &Node,
    weighted: ValueId,
    activated: ValueId,
) -> Option<ClosedReplacement> {
    let producer = |value| graph.value(value).producer().map(|id| graph.node(id));
    let rms = producer(weighted)?;
    let [Some(readout), Some(scale)] = rms.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, rms, "RMSNormalization", 23)
        || rms.outputs.as_slice() != [Some(weighted)]
        || !rms
            .attributes
            .keys()
            .all(|k| matches!(k.as_str(), "epsilon" | "axis" | "stash_type"))
        || rms
            .attr("axis")
            .is_some_and(|v| !matches!(v.as_int(), Some(-1 | 3)))
        || rms
            .attr("stash_type")
            .is_some_and(|v| v.as_int() != Some(1))
    {
        return None;
    }
    let epsilon = match rms.attr("epsilon") {
        None => 1e-5,
        Some(value) => value.as_float().filter(|e| e.is_finite() && *e >= 0.0)?,
    };
    let act = producer(activated)?;
    let [Some(gate)] = act.inputs.as_slice() else {
        return None;
    };
    let sigmoid = standard(graph, act, "Sigmoid", 13) && act.attributes.is_empty();
    if act.outputs.as_slice() != [Some(activated)]
        || !(sigmoid
            || standard(graph, act, "Swish", 24)
                && act.attributes.iter().all(|(k, v)| {
                    k == "alpha" && matches!(v, Attribute::Float(alpha) if *alpha == 1.0)
                }))
    {
        return None;
    }
    let split = producer(*readout)?;
    let (original, target) = reshape(graph, split)?;
    let [0, 0, heads, width] = target.as_slice() else {
        return None;
    };
    let [Some(input), Some(_)] = root.inputs.as_slice() else {
        return None;
    };
    let [Some(output)] = root.outputs.as_slice() else {
        return None;
    };
    if *heads <= 0 || *width <= 0 {
        return None;
    }
    let reshape_output = [0, 0, heads.checked_mul(*width)?];
    if reshape(graph, root)?.1 != reshape_output {
        return None;
    }
    let shape = graph.value(*readout).tensor_shape()?;
    if [
        *readout, *scale, *gate, weighted, activated, original, *input, *output,
    ]
    .into_iter()
    .any(|id| graph.value(id).dtype() != DataType::Float32)
        || graph.value(*gate).tensor_shape()? != shape
        || graph.value(*scale).tensor_shape()?.as_slice()
            != [Dim::Static(usize::try_from(*width).ok()?)]
    {
        return None;
    }
    let attention = producer(original)?;
    if !standard(graph, attention, "LinearAttention", 29)
        || attention.outputs.first().copied().flatten() != Some(original)
        || attention.inputs.len() > 6
    {
        return None;
    }
    let geometry = onnx_runtime_ir::linear_attention::Heads::from_node(attention, Some(29)).ok()?;
    if geometry.output != usize::try_from(*heads).ok()? {
        return None;
    }
    let multiply = producer(*input)?;
    let mut replacement = attention.clone();
    replacement.id = root.id;
    replacement.op_type = READOUT_OP.into();
    replacement.domain = RUNTIME_DOMAIN.into();
    replacement.version = Some(1);
    replacement.inputs.resize(6, None);
    replacement.inputs.extend([Some(*scale), Some(*gate)]);
    replacement.outputs[0] = Some(*output);
    replacement
        .attributes
        .insert("readout_epsilon".into(), Attribute::Float(epsilon));
    replacement
        .attributes
        .insert("readout_gate".into(), Attribute::Int(i64::from(sigmoid)));
    Some(ClosedReplacement {
        source_nodes: vec![attention.id, split.id, rms.id, act.id, multiply.id, root.id],
        replacement,
    })
}

// Exchange the two axes of a factored head dimension while preserving each
// head's channels and the batch/token axes.
fn extend_head_transpose(graph: &Graph, proposal: &mut ClosedReplacement) -> Option<()> {
    let next = |value| {
        let consumers = graph.consumers(value);
        let [id] = consumers.as_slice() else {
            return None;
        };
        Some(graph.node(*id))
    };
    let primary = proposal.replacement.outputs[0]?;
    let gate = proposal.replacement.inputs[7]?;
    let shape = graph.value(gate).tensor_shape()?;
    let [_, _, Dim::Static(heads), Dim::Static(width)] = shape.as_slice() else {
        return None;
    };
    let split = next(primary)?;
    let (input, target) = reshape(graph, split)?;
    let [0, 0, outer, inner, channels] = target.as_slice() else {
        return None;
    };
    if input != primary
        || *outer <= 1
        || *inner <= 1
        || usize::try_from(outer.checked_mul(*inner)?).ok()? != *heads
        || usize::try_from(*channels).ok()? != *width
    {
        return None;
    }
    let [Some(split_value)] = split.outputs.as_slice() else {
        return None;
    };
    let transpose = next(*split_value)?;
    if !standard(graph, transpose, "Transpose", 1)
        || transpose.inputs.as_slice() != [Some(*split_value)]
        || transpose.attributes.len() != 1
        || transpose.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 1, 3, 2, 4])
    {
        return None;
    }
    let [Some(transposed)] = transpose.outputs.as_slice() else {
        return None;
    };
    let flatten = next(*transposed)?;
    let (input, target) = reshape(graph, flatten)?;
    let [Some(output)] = flatten.outputs.as_slice() else {
        return None;
    };
    if input != *transposed
        || target != [0, 0, i64::try_from(heads.checked_mul(*width)?).ok()?]
        || graph.value(*output).dtype() != DataType::Float32
    {
        return None;
    }
    proposal
        .source_nodes
        .extend([split.id, transpose.id, flatten.id]);
    proposal.replacement.id = flatten.id;
    proposal.replacement.outputs[0] = Some(*output);
    proposal
        .replacement
        .attributes
        .insert("readout_head_group".into(), Attribute::Int(*inner));
    Some(())
}

fn extend_projection(
    graph: &Graph,
    captured: &std::collections::HashSet<ValueId>,
    proposal: &mut ClosedReplacement,
) -> Option<()> {
    use onnx_runtime_ir::dequantize_packed::{Format, Metadata};

    let primary = proposal.replacement.outputs[0]?;
    let users = graph.consumers(primary);
    let [id] = users.as_slice() else { return None };
    let matmul = graph.node(*id);
    let (removed, packed) = if matmul.domain == RUNTIME_DOMAIN
        && matmul.op_type == onnx_runtime_ir::packed_matmul::OP
        && matmul.version == Some(1)
        && matmul.overload.is_empty()
        && !matmul.has_runtime_artifact()
    {
        (Vec::new(), matmul.clone())
    } else {
        crate::packed_matmul::projection(graph, matmul, captured)?
    };
    let [Some(activation), Some(weight)] = packed.inputs.as_slice() else {
        return None;
    };
    let [Some(output)] = packed.outputs.as_slice() else {
        return None;
    };
    let metadata = Metadata::from_node(&packed).ok()?;
    let &[columns, depth] = metadata.shape() else {
        return None;
    };
    if *activation != primary
        || metadata.format() != Format::Q8_0
        || metadata.dtype() != DataType::Float32
        || !depth.is_multiple_of(Format::Q8_0.block().0)
        || metadata.packed_bytes() > 32 * 1024 * 1024
        || graph.value(primary).tensor_shape()?.last()?.as_static() != Some(depth)
    {
        return None;
    }
    proposal.source_nodes.extend(removed);
    proposal.source_nodes.push(matmul.id);
    proposal.replacement.id = matmul.id;
    proposal.replacement.outputs[0] = Some(*output);
    proposal.replacement.inputs.push(Some(*weight));
    proposal.replacement.attributes.insert(
        "readout_projection".into(),
        Attribute::Ints(vec![
            i64::try_from(columns).ok()?,
            i64::try_from(depth).ok()?,
        ]),
    );
    Some(())
}

fn input_head_transpose(
    graph: &Graph,
    output: ValueId,
    expected_heads: usize,
) -> Option<([onnx_runtime_ir::NodeId; 3], ValueId, i64)> {
    let producer = |value: ValueId| graph.value(value).producer().map(|id| graph.node(id));
    let flatten = producer(output)?;
    let (transposed, flat_shape) = reshape(graph, flatten)?;
    let transpose = producer(transposed)?;
    let [Some(factored)] = transpose.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, transpose, "Transpose", 1)
        || transpose.outputs.as_slice() != [Some(transposed)]
        || transpose.attributes.len() != 1
        || transpose.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 1, 3, 2, 4])
    {
        return None;
    }
    let split = producer(*factored)?;
    let (input, target) = reshape(graph, split)?;
    let [0, 0, outer, inner, channels] = target.as_slice() else {
        return None;
    };
    let heads = outer.checked_mul(*inner)?;
    let width = heads.checked_mul(*channels)?;
    if *outer <= 1
        || *inner <= 1
        || *channels <= 0
        || usize::try_from(heads).ok()? != expected_heads
        || flat_shape != [0, 0, width]
        || graph.value(input).dtype() != DataType::Float32
        || graph.value(input).tensor_shape()? != graph.value(output).tensor_shape()?
        || graph.value(input).tensor_shape()?.last()?.as_static() != usize::try_from(width).ok()
    {
        return None;
    }
    Some(([split.id, transpose.id, flatten.id], input, *outer))
}

fn flatten_readout_gate(
    graph: &Graph,
    output: ValueId,
    heads: usize,
) -> Option<(Vec<onnx_runtime_ir::NodeId>, ValueId, i64)> {
    let reshape_node = graph.node(graph.value(output).producer()?);
    let (mut input, target) = reshape(graph, reshape_node)?;
    let [0, 0, count, channels] = target.as_slice() else {
        return None;
    };
    let depth = count.checked_mul(*channels)?;
    if usize::try_from(*count).ok()? != heads
        || *channels <= 0
        || graph.value(input).dtype() != DataType::Float32
        || graph.value(input).tensor_shape()?.len() != 3
        || graph.value(input).tensor_shape()?.last()?.as_static()? != usize::try_from(depth).ok()?
    {
        return None;
    }
    let mut nodes = vec![reshape_node.id];
    let mut group = 1;
    if let Some((shuffle, original, outer)) = input_head_transpose(graph, input, heads) {
        nodes.extend(shuffle);
        input = original;
        group = outer;
    }
    Some((nodes, input, group))
}

fn input_beta_sigmoid(
    graph: &Graph,
    output: ValueId,
) -> Option<(onnx_runtime_ir::NodeId, ValueId)> {
    let sigmoid = graph.node(graph.value(output).producer()?);
    let [Some(input)] = sigmoid.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, sigmoid, "Sigmoid", 13)
        || !sigmoid.attributes.is_empty()
        || sigmoid.outputs.as_slice() != [Some(output)]
        || graph.value(*input).dtype() != DataType::Float32
        || graph.value(*input).tensor_shape()? != graph.value(output).tensor_shape()?
    {
        return None;
    }
    Some((sigmoid.id, *input))
}

// Recognize a per-head log decay without moving the bias or multiplier
// across the nonlinear Softplus.
fn input_decay(
    graph: &Graph,
    output: ValueId,
    heads: usize,
) -> Option<([onnx_runtime_ir::NodeId; 3], ValueId, ValueId, ValueId)> {
    let producer = |value: ValueId, op, since| {
        let node = graph.node(graph.value(value).producer()?);
        (standard(graph, node, op, since)
            && node.outputs.as_slice() == [Some(value)]
            && node.attributes.is_empty()
            && graph.value(value).dtype() == DataType::Float32)
            .then_some(node)
    };
    let output_shape = graph.value(output).tensor_shape()?;
    if output_shape.len() != 3 || output_shape[2] != Dim::Static(heads) {
        return None;
    }
    let vector = |value| {
        graph.value(value).dtype() == DataType::Float32
            && graph
                .value(value)
                .tensor_shape()
                .is_some_and(|shape| shape.as_slice() == [Dim::Static(heads)])
    };
    let mul = producer(output, "Mul", 13)?;
    let [Some(step), Some(multiplier)] = mul.inputs.as_slice() else {
        return None;
    };
    let softplus = producer(*step, "Softplus", 1)?;
    let [Some(shifted)] = softplus.inputs.as_slice() else {
        return None;
    };
    let add = producer(*shifted, "Add", 13)?;
    let [Some(input), Some(bias)] = add.inputs.as_slice() else {
        return None;
    };
    if !vector(*bias)
        || !vector(*multiplier)
        || graph.value(*input).dtype() != DataType::Float32
        || graph.value(*input).tensor_shape()? != output_shape
    {
        return None;
    }
    Some(([add.id, softplus.id, mul.id], *input, *bias, *multiplier))
}

// Match X / sqrt(sum(X², axis=-1, keepdims=1) + epsilon) on individual heads.
fn head_l2(
    graph: &Graph,
    output: ValueId,
    expected_heads: usize,
) -> Option<([onnx_runtime_ir::NodeId; 7], ValueId, f32)> {
    let producer = |value| graph.value(value).producer().map(|id| graph.node(id));
    let pure = |value, op, since| {
        let node = producer(value)?;
        (standard(graph, node, op, since)
            && node.outputs.as_slice() == [Some(value)]
            && node.attributes.is_empty()
            && graph.value(value).dtype() == DataType::Float32)
            .then_some(node)
    };
    let flatten = producer(output)?;
    let (normalized, flat) = reshape(graph, flatten)?;
    let divide = pure(normalized, "Div", 13)?;
    let [Some(grouped), Some(norm)] = divide.inputs.as_slice() else {
        return None;
    };
    let split = producer(*grouped)?;
    let (input, shape) = reshape(graph, split)?;
    let [0, 0, heads, width] = shape.as_slice() else {
        return None;
    };
    if usize::try_from(*heads).ok()? != expected_heads
        || *width <= 0
        || flat != [0, 0, heads.checked_mul(*width)?]
        || graph.value(input).dtype() != DataType::Float32
        || graph.value(input).tensor_shape()? != graph.value(output).tensor_shape()?
    {
        return None;
    }
    let sqrt = pure(*norm, "Sqrt", 13)?;
    let [Some(shifted)] = sqrt.inputs.as_slice() else {
        return None;
    };
    let add = pure(*shifted, "Add", 13)?;
    let [Some(sum), Some(epsilon)] = add.inputs.as_slice() else {
        return None;
    };
    let inline = |value| {
        if !graph.is_constant_initializer(value) {
            return None;
        }
        let WeightRef::Inline(data) = graph.initializers().get(&value)? else {
            return None;
        };
        Some(data.as_ref())
    };
    let epsilon = inline(*epsilon)?;
    if epsilon.dtype != DataType::Float32 || !matches!(epsilon.dims.as_slice(), [] | [1]) {
        return None;
    }
    let epsilon = f32::from_le_bytes(epsilon.data.as_ref().try_into().ok()?);
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return None;
    }
    let sum = producer(*sum)?;
    let [Some(squared), Some(axes)] = sum.inputs.as_slice() else {
        return None;
    };
    if !standard(graph, sum, "ReduceSum", 13)
        || sum
            .attr("keepdims")
            .is_some_and(|attr| attr.as_int() != Some(1))
        || !sum.attributes.keys().all(|key| key == "keepdims")
    {
        return None;
    }
    let axes = inline(*axes)?;
    if axes.dtype != DataType::Int64
        || axes.dims != [1]
        || !matches!(
            i64::from_le_bytes(axes.data.as_ref().try_into().ok()?),
            -1 | 3
        )
    {
        return None;
    }
    let square = pure(*squared, "Mul", 13)?;
    if square.inputs.as_slice() != [Some(*grouped), Some(*grouped)] {
        return None;
    }
    Some((
        [
            split.id, square.id, sum.id, add.id, sqrt.id, divide.id, flatten.id,
        ],
        input,
        epsilon,
    ))
}

fn convolution_qkv(graph: &Graph, proposal: &mut ClosedReplacement) -> Option<()> {
    let producer = |value: ValueId| graph.value(value).producer().map(|id| graph.node(id));
    let scalar = |id| {
        if !graph.is_constant_initializer(id) {
            return None;
        }
        let WeightRef::Inline(value) = graph.initializers().get(&id)? else {
            return None;
        };
        if value.dtype != DataType::Int64 || value.dims != [1] {
            return None;
        }
        Some(i64::from_le_bytes(value.data.as_slice().try_into().ok()?))
    };
    let mut slices = Vec::new();
    let mut widths = Vec::new();
    let mut common = None;
    let mut start = 0i64;
    for input in &proposal.replacement.inputs[..3] {
        let output = (*input)?;
        let node = producer(output)?;
        let [Some(x), Some(begin), Some(end), Some(axis), steps @ ..] = node.inputs.as_slice()
        else {
            return None;
        };
        if !standard(graph, node, "Slice", 10)
            || !node.attributes.is_empty()
            || node.outputs.as_slice() != [Some(output)]
            || !matches!(steps, [] | [None] | [Some(_)])
            || matches!(steps, [Some(step)] if scalar(*step) != Some(1))
            || scalar(*begin)? != start
            || !matches!(scalar(*axis)?, -1 | 2)
            || common.is_some_and(|previous| previous != *x)
        {
            return None;
        }
        let end = scalar(*end)?;
        let width = end.checked_sub(start)?;
        if width <= 0
            || graph.value(output).dtype() != DataType::Float32
            || graph.value(output).tensor_shape()?.last()?.as_static()?
                != usize::try_from(width).ok()?
        {
            return None;
        }
        widths.push(width);
        slices.push(node.id);
        common = Some(*x);
        start = end;
    }
    let transpose = producer(common?)?;
    let [Some(input)] = transpose.inputs.as_slice() else {
        return None;
    };
    let source = graph.value(*input);
    let shape = source.tensor_shape()?;
    if !standard(graph, transpose, "Transpose", 1)
        || transpose.attributes.len() != 1
        || transpose.attr("perm").and_then(Attribute::as_ints) != Some(&[0, 2, 1])
        || shape.len() != 3
        || shape[1].as_static()? != usize::try_from(start).ok()?
        || source.dtype() != DataType::Float32
    {
        return None;
    }
    proposal.source_nodes.extend(slices);
    proposal.source_nodes.push(transpose.id);
    proposal.replacement.inputs[..3].copy_from_slice(&[Some(*input), None, None]);
    proposal
        .replacement
        .attributes
        .insert("convolution_qkv_widths".into(), Attribute::Ints(widths));
    Some(())
}

fn extend_convolution(graph: &Graph, proposal: &mut ClosedReplacement) -> Option<()> {
    use onnx_runtime_ir::causal_conv_with_state::Dilation;

    let input = proposal.replacement.inputs[0]?;
    let conv = graph.node(graph.value(input).producer()?);
    if !standard(graph, conv, "CausalConvWithState", 29)
        || !conv
            .attributes
            .keys()
            .all(|name| matches!(name.as_str(), "dilation" | "activation"))
    {
        return None;
    }
    let [Some(x), Some(w), None, Some(past)] = conv.inputs.as_slice() else {
        return None;
    };
    let [Some(y), Some(present)] = conv.outputs.as_slice() else {
        return None;
    };
    if *y != input
        || graph.value(*x).tensor_shape()? != graph.value(input).tensor_shape()?
        || [*x, *w, *past, *present]
            .iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let [Dim::Static(channels), Dim::Static(1), Dim::Static(taps)] =
        graph.value(*w).tensor_shape()?.as_slice()
    else {
        return None;
    };
    let source_shape = graph.value(*x).tensor_shape()?;
    if source_shape.len() != 3 || source_shape[1].as_static() != Some(*channels) {
        return None;
    }
    let dilation = Dilation::parse(conv, graph.effective_opset(conv)?).ok()?;
    let history = dilation.history_usize(*taps).ok()?;
    if history == 0 || i32::try_from(history).is_err() {
        return None;
    }
    let silu = match conv.attr("activation").and_then(Attribute::as_str) {
        Some("silu" | "swish") => 1,
        None | Some("none") => 0,
        _ => return None,
    };
    let taps = i64::try_from(*taps).ok()?;
    proposal.source_nodes.push(conv.id);
    let transpose = graph.value(*x).producer().map(|id| graph.node(id));
    let source = transpose.and_then(|node| {
        let [Some(source)] = node.inputs.as_slice() else {
            return None;
        };
        let original = graph.value(*source);
        if standard(graph, node, "Transpose", 1)
            && node.outputs.as_slice() == [Some(*x)]
            && node.attributes.len() == 1
            && node.attr("perm").and_then(Attribute::as_ints) == Some(&[0, 2, 1])
            && graph.consumers(*x) == [conv.id]
            && original.dtype() == DataType::Float32
            && original
                .tensor_shape()
                .is_some_and(|shape| shape.len() == 3 && shape[2].as_static() == Some(*channels))
        {
            Some((node.id, *source))
        } else {
            None
        }
    });
    let (input, token_major) = if let Some((id, source)) = source {
        proposal.source_nodes.push(id);
        (source, 1)
    } else {
        (*x, 0)
    };
    proposal.replacement.inputs[0] = Some(input);
    proposal.replacement.inputs.resize(11, None);
    let mut weight = *w;
    if let Some(view) = graph.value(*w).producer().map(|id| graph.node(id))
        && let Some((matrix, target)) = reshape(graph, view)
        && target == [i64::try_from(*channels).ok()?, 1, taps]
        && graph.consumers(*w) == [conv.id]
        && graph.value(matrix).dtype() == DataType::Float32
        && graph.value(matrix).tensor_shape()?.as_slice()
            == [
                Dim::Static(*channels),
                Dim::Static(usize::try_from(taps).ok()?),
            ]
    {
        proposal.source_nodes.push(view.id);
        weight = matrix;
    }
    proposal
        .replacement
        .inputs
        .extend([Some(weight), Some(*past)]);
    if proposal.replacement.outputs.last() == Some(&None) {
        proposal.replacement.outputs.pop();
    }
    proposal.replacement.outputs.push(Some(*present));
    proposal.replacement.attributes.insert(
        "qkv_convolution".into(),
        Attribute::Ints(vec![taps, dilation.value(), silu, token_major]),
    );
    Some(())
}

fn projection_pair(
    graph: &Graph,
    first: ValueId,
    second: ValueId,
    captured: &std::collections::HashSet<ValueId>,
) -> Option<(Vec<onnx_runtime_ir::NodeId>, Node, [usize; 2])> {
    let slice = |value| {
        let node = graph.node(graph.value(value).producer()?);
        let [Some(x), Some(start), Some(end), Some(axis), steps @ ..] = node.inputs.as_slice()
        else {
            return None;
        };
        let literal = |id| {
            let WeightRef::Inline(data) = graph.initializers().get(&id)? else {
                return None;
            };
            if !graph.is_constant_initializer(id)
                || data.dtype != DataType::Int64
                || data.dims != [1]
            {
                return None;
            }
            Some(i64::from_le_bytes(data.data.as_slice().try_into().ok()?))
        };
        if !standard(graph, node, "Slice", 10)
            || !node.attributes.is_empty()
            || !matches!(literal(*axis)?, -1 | 2)
            || !matches!(steps, [] | [None] | [Some(_)])
            || matches!(steps, [Some(step)] if literal(*step) != Some(1))
            || graph.value(value).dtype() != DataType::Float32
            || graph.value(value).tensor_shape()?.len() != 3
        {
            return None;
        }
        Some((
            node.id,
            *x,
            usize::try_from(literal(*start)?).ok()?,
            usize::try_from(literal(*end)?).ok()?,
        ))
    };
    let (left, producer, start, mid) = slice(first)?;
    let (right, same, split, end) = slice(second)?;
    if producer != same
        || start != 0
        || split != mid
        || !(0 < mid && mid < end)
        || graph.value(producer).tensor_shape()?.last()?.as_static() != Some(end)
    {
        return None;
    }
    let matmul = graph.node(graph.value(producer).producer()?);
    let (mut nodes, packed) = crate::packed_matmul::projection(graph, matmul, captured)?;
    nodes.extend([matmul.id, left, right]);
    Some((nodes, packed, [mid, end - mid]))
}

fn extend_input_projections(
    graph: &Graph,
    captured: &std::collections::HashSet<ValueId>,
    proposal: &mut ClosedReplacement,
) -> Option<()> {
    use onnx_runtime_ir::dequantize_packed::{Format, Metadata};
    let op = &proposal.replacement;
    if !matches!(op.attr("qkv_convolution")?.as_ints(), Some([_, _, _, 1]))
        || op.attr("readout_gate_input_group").is_none()
        || op.inputs.len() != 13
    {
        return None;
    }
    let (mut nodes, qkv, widths) = projection_pair(graph, op.inputs[0]?, op.inputs[7]?, captured)?;
    let (gates, beta, gate_widths) =
        projection_pair(graph, op.inputs[5]?, op.inputs[4]?, captured)?;
    let [Some(source), Some(qkv_weight)] = qkv.inputs.as_slice() else {
        return None;
    };
    let [Some(same), Some(gate_weight)] = beta.inputs.as_slice() else {
        return None;
    };
    if source != same || gate_widths[0] != gate_widths[1] {
        return None;
    }
    let metadata = Metadata::from_node(&qkv).ok()?;
    let &[columns, depth] = metadata.shape() else {
        return None;
    };
    let ([gate_columns, gate_depth], dtype) =
        onnx_runtime_ir::packed_matmul::half_metadata(&beta).ok()?;
    if metadata.format() != Format::Q8_0
        || metadata.dtype() != DataType::Float32
        || columns != widths[0].checked_add(widths[1])?
        || gate_columns != gate_widths[0].checked_mul(2)?
        || depth != gate_depth
        || !depth.is_multiple_of(32)
        || metadata.packed_bytes() > 32 * 1024 * 1024
        || !matches!(dtype, DataType::Float16 | DataType::BFloat16)
    {
        return None;
    }
    nodes.extend(gates);
    proposal.source_nodes.extend(nodes);
    for slot in [0, 4, 5, 7] {
        proposal.replacement.inputs[slot] = Some(*source);
    }
    proposal
        .replacement
        .inputs
        .extend([Some(*qkv_weight), Some(*gate_weight)]);
    proposal.replacement.attributes.insert(
        "attention_input_projections".into(),
        Attribute::Ints(
            [depth, columns, gate_columns, dtype as usize]
                .into_iter()
                .map(i64::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()?,
        ),
    );
    Some(())
}

impl OptimizationPass for LinearAttentionReadoutFusion {
    fn name(&self) -> &str {
        "LinearAttentionReadoutFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        let matcher = MatchSession::new(graph)?;
        let captured = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let mut proposals = Vec::new();
        let mut taken = std::collections::HashSet::new();
        for root in graph
            .nodes
            .values()
            .filter(|node| node.op_type == "Reshape")
        {
            let Some((product, _)) = reshape(graph, root) else {
                continue;
            };
            let Some(mul) = graph.value(product).producer().map(|id| graph.node(id)) else {
                continue;
            };
            let [Some(left), Some(right)] = mul.inputs.as_slice() else {
                continue;
            };
            if !standard(graph, mul, "Mul", 13)
                || !mul.attributes.is_empty()
                || mul.outputs.as_slice() != [Some(product)]
            {
                continue;
            }
            let Some(proposal) = recognize(graph, root, *left, *right)
                .or_else(|| recognize(graph, root, *right, *left))
            else {
                continue;
            };
            let closed = |candidate: &ClosedReplacement| {
                let visible: Vec<_> = candidate.replacement.output_values().collect();
                candidate.source_nodes.iter().all(|id| !taken.contains(id))
                    && matcher
                        .first_escaping_use(&candidate.source_nodes, &visible)
                        .is_none()
            };
            let mut extended = ClosedReplacement {
                source_nodes: proposal.source_nodes.clone(),
                replacement: proposal.replacement.clone(),
            };
            let proposal =
                if extend_head_transpose(graph, &mut extended).is_some() && closed(&extended) {
                    extended
                } else {
                    proposal
                };
            let mut projected = ClosedReplacement {
                source_nodes: proposal.source_nodes.clone(),
                replacement: proposal.replacement.clone(),
            };
            let proposal = if extend_projection(graph, &captured, &mut projected).is_some()
                && closed(&projected)
            {
                projected
            } else {
                proposal
            };
            let mut proposal = proposal;
            if let Ok(heads) =
                onnx_runtime_ir::linear_attention::Heads::from_node(&proposal.replacement, Some(29))
            {
                if let Some(output) = proposal.replacement.inputs[7]
                    && let Some((nodes, input, group)) =
                        flatten_readout_gate(graph, output, heads.output)
                {
                    let mut flattened = ClosedReplacement {
                        source_nodes: proposal.source_nodes.clone(),
                        replacement: proposal.replacement.clone(),
                    };
                    flattened.source_nodes.extend(nodes);
                    flattened.replacement.inputs[7] = Some(input);
                    flattened
                        .replacement
                        .attributes
                        .insert("readout_gate_input_group".into(), Attribute::Int(group));
                    if closed(&flattened) {
                        proposal = flattened;
                    }
                }
                let mut groups = [1; 3];
                for (group, slot) in groups.iter_mut().zip([2, 4, 5]) {
                    let Some(output) = proposal.replacement.inputs[slot] else {
                        continue;
                    };
                    let Some((nodes, input, outer)) =
                        input_head_transpose(graph, output, heads.state)
                    else {
                        continue;
                    };
                    let mut reordered = ClosedReplacement {
                        source_nodes: proposal.source_nodes.clone(),
                        replacement: proposal.replacement.clone(),
                    };
                    reordered.source_nodes.extend(nodes);
                    reordered.replacement.inputs[slot] = Some(input);
                    if closed(&reordered) {
                        proposal = reordered;
                        *group = outer;
                    }
                }
                if groups != [1; 3] {
                    proposal.replacement.attributes.insert(
                        "gate_input_head_groups".into(),
                        Attribute::Ints(groups.to_vec()),
                    );
                }
                if let Some(output) = proposal.replacement.inputs[5]
                    && let Some((node, input)) = input_beta_sigmoid(graph, output)
                {
                    let mut activated = ClosedReplacement {
                        source_nodes: proposal.source_nodes.clone(),
                        replacement: proposal.replacement.clone(),
                    };
                    activated.source_nodes.push(node);
                    activated.replacement.inputs[5] = Some(input);
                    if closed(&activated) {
                        proposal = activated;
                        proposal
                            .replacement
                            .attributes
                            .insert("beta_sigmoid".into(), Attribute::Int(1));
                    }
                }
                if let Some(output) = proposal.replacement.inputs[4]
                    && let Some((nodes, input, bias, multiplier)) =
                        input_decay(graph, output, heads.state)
                {
                    let mut fused_decay = ClosedReplacement {
                        source_nodes: proposal.source_nodes.clone(),
                        replacement: proposal.replacement.clone(),
                    };
                    fused_decay.source_nodes.extend(nodes);
                    fused_decay.replacement.inputs[4] = Some(input);
                    fused_decay.replacement.inputs.resize(9, None);
                    fused_decay
                        .replacement
                        .inputs
                        .extend([Some(bias), Some(multiplier)]);
                    fused_decay
                        .replacement
                        .attributes
                        .insert("decay_softplus".into(), Attribute::Int(1));
                    if closed(&fused_decay) {
                        proposal = fused_decay;
                    }
                }
                for (slot, count, attr) in [
                    (0, heads.query, "query_l2_epsilon"),
                    (1, heads.key, "key_l2_epsilon"),
                ] {
                    let Some(output) = proposal.replacement.inputs[slot] else {
                        continue;
                    };
                    let Some((nodes, activation, epsilon)) = head_l2(graph, output, count) else {
                        continue;
                    };
                    let mut normalized = ClosedReplacement {
                        source_nodes: proposal.source_nodes.clone(),
                        replacement: proposal.replacement.clone(),
                    };
                    normalized.source_nodes.extend(nodes);
                    normalized.replacement.inputs[slot] = Some(activation);
                    normalized
                        .replacement
                        .attributes
                        .insert(attr.into(), Attribute::Float(epsilon));
                    if closed(&normalized) {
                        proposal = normalized;
                    }
                }
            }
            let mut packed = ClosedReplacement {
                source_nodes: proposal.source_nodes.clone(),
                replacement: proposal.replacement.clone(),
            };
            if convolution_qkv(graph, &mut packed).is_some() && closed(&packed) {
                let mut convolved = ClosedReplacement {
                    source_nodes: packed.source_nodes.clone(),
                    replacement: packed.replacement.clone(),
                };
                if extend_convolution(graph, &mut convolved).is_some() && closed(&convolved) {
                    packed = convolved;
                }
                proposal = packed;
            }
            let mut extended = ClosedReplacement {
                source_nodes: proposal.source_nodes.clone(),
                replacement: proposal.replacement.clone(),
            };
            if extend_input_projections(graph, &captured, &mut extended).is_some()
                && closed(&extended)
            {
                proposal = extended;
            }
            if closed(&proposal) {
                taken.extend(proposal.source_nodes.iter().copied());
                proposals.push(proposal);
            }
        }
        Ok(proposals)
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let proposals = self.closed_replacements(graph)?;
        if !proposals.is_empty() {
            let outputs = graph.outputs().iter().copied().collect();
            graph.replace_node_groups(
                proposals
                    .into_iter()
                    .map(|proposal| (proposal.source_nodes, proposal.replacement))
                    .collect(),
                &outputs,
            );
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        Ok(())
    }
}

/// Combine a closed stream mixing projection with its directly dependent
/// projected attention while preserving the upstream injection projection.
pub struct StreamAttentionFusion;

impl OptimizationPass for StreamAttentionFusion {
    fn name(&self) -> &str {
        "StreamAttentionFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        use crate::packed_matmul::ParallelPackedMatMulFusion;
        use onnx_runtime_ir::packed_matmul::{ProjectionStage, parallel_metadata};

        let streams =
            ParallelPackedMatMulFusion::selecting(|_| true).independent_replacements(graph)?;
        let streams: std::collections::HashMap<_, _> = streams
            .iter()
            .filter_map(|stream| {
                Some((
                    stream.replacement.outputs.get(1).copied().flatten()?,
                    stream,
                ))
            })
            .collect();
        let matcher = MatchSession::new(graph)?;
        let mut selected = std::collections::HashSet::new();
        let mut proposals = Vec::new();
        for mut attention in LinearAttentionReadoutFusion.closed_replacements(graph)? {
            let node = &mut attention.replacement;
            let Some([depth, ..]) = node
                .attr("attention_input_projections")
                .and_then(Attribute::as_ints)
            else {
                continue;
            };
            let [Some(y), Some(state), Some(history)] = node.outputs.as_slice() else {
                continue;
            };
            let Some(mixed) = node.inputs[0] else {
                continue;
            };
            let Some(stream) = streams.get(&mixed) else {
                continue;
            };
            let Ok(metadata) = parallel_metadata(&stream.replacement) else {
                continue;
            };
            let ([(columns, DataType::Uint8)], Some(ProjectionStage::SliceSwish(stage))) =
                (metadata.banks.as_slice(), metadata.stage)
            else {
                continue;
            };
            let [Some(source), Some(up), Some(down)] = stream.replacement.inputs.as_slice() else {
                continue;
            };
            let [Some(projected), Some(_)] = stream.replacement.outputs.as_slice() else {
                continue;
            };
            if stage.down_dtype != DataType::Uint8
                || stage.mean_groups < 2
                || stage.down_width / stage.mean_groups != *depth as usize
                || ![0, 4, 5, 7]
                    .into_iter()
                    .all(|slot| node.inputs[slot] == Some(mixed))
                || ![3, 8, 11, 12, 13, 14]
                    .into_iter()
                    .all(|slot| node.inputs[slot] != Some(mixed))
            {
                continue;
            }
            let mut region = attention.source_nodes;
            region.extend(stream.source_nodes.iter().copied());
            let visible = [*y, *state, *history, *projected];
            if region.iter().any(|id| selected.contains(id))
                || matcher.first_escaping_use(&region, &visible).is_some()
            {
                continue;
            }
            let Some(geometry) = [
                metadata.depth,
                *columns,
                stage.start,
                stage.width,
                stage.down_width,
                stage.mean_groups,
            ]
            .into_iter()
            .map(|v| i64::try_from(v).ok())
            .collect::<Option<Vec<_>>>() else {
                continue;
            };
            for slot in [0, 4, 5, 7] {
                node.inputs[slot] = Some(*source);
            }
            node.inputs.extend([Some(*up), Some(*down)]);
            node.outputs.push(Some(*projected));
            node.attributes
                .insert("stream_mix_projection".into(), Attribute::Ints(geometry));
            node.attributes
                .insert("stream_mix_divisor".into(), Attribute::Float(stage.divisor));
            selected.extend(region.iter().copied());
            proposals.push(ClosedReplacement {
                source_nodes: region,
                replacement: node.clone(),
            });
        }
        Ok(proposals)
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let proposals = self.closed_replacements(graph)?;
        if !proposals.is_empty() {
            let outputs = graph.outputs().iter().copied().collect();
            graph.replace_node_groups(
                proposals
                    .into_iter()
                    .map(|r| (r.source_nodes, r.replacement))
                    .collect(),
                &outputs,
            );
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{NodeId, TensorData, static_shape};
    use std::sync::Arc;

    #[test]
    fn readout_preserves_state_and_declines_an_escaping_attention_value() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 29);
        let mut arg = |dims: &[usize]| {
            let id = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
            graph.add_input(id);
            id
        };
        let q = arg(&[1, 2, 32]);
        let k = arg(&[1, 2, 32]);
        let v = arg(&[1, 2, 32]);
        let gate = arg(&[1, 2, 4, 8]);
        let scale = arg(&[8]);
        let output = graph.create_value(DataType::Float32, static_shape([1, 2, 32]));
        let state = graph.create_value(DataType::Float32, static_shape([1, 4, 8, 8]));
        let mut attention = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(q), Some(k), Some(v)],
            vec![output, state],
        );
        attention
            .attributes
            .insert("q_num_heads".into(), Attribute::Int(4));
        attention
            .attributes
            .insert("kv_num_heads".into(), Attribute::Int(4));
        attention
            .attributes
            .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));
        graph.insert_node(attention);
        let shape = |graph: &mut Graph, dims: &[i64]| {
            let id = graph.create_value(DataType::Int64, static_shape([dims.len()]));
            let bytes = dims.iter().flat_map(|n| n.to_le_bytes()).collect();
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![dims.len()],
                    bytes,
                ))),
            );
            id
        };
        let tensor =
            |graph: &mut Graph| graph.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
        let split = tensor(&mut graph);
        let split_shape = shape(&mut graph, &[0, 0, 4, 8]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(output), Some(split_shape)],
            vec![split],
        ));
        let rms = tensor(&mut graph);
        graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(split), Some(scale)],
            vec![rms],
        ));
        let activated = tensor(&mut graph);
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(gate)],
            vec![activated],
        ));
        let product = tensor(&mut graph);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(activated), Some(rms)],
            vec![product],
        ));
        let flatten_shape = shape(&mut graph, &[0, 0, 32]);
        let readout = graph.create_value(DataType::Float32, static_shape([1, 2, 32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(product), Some(flatten_shape)],
            vec![readout],
        ));
        graph.set_outputs(vec![readout, state]);

        let matched = LinearAttentionReadoutFusion
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].source_nodes.len(), 6);
        assert_eq!(matched[0].replacement.outputs, [Some(readout), Some(state)]);
        assert_eq!(
            matched[0].replacement.inputs[6..],
            [Some(scale), Some(gate)]
        );
        let factored = graph.create_value(DataType::Float32, static_shape([1, 2, 2, 2, 8]));
        let factored_shape = shape(&mut graph, &[0, 0, 2, 2, 8]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(readout), Some(factored_shape)],
            vec![factored],
        ));
        let transposed = graph.create_value(DataType::Float32, static_shape([1, 2, 2, 2, 8]));
        let mut transpose = Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(factored)],
            vec![transposed],
        );
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
        graph.insert_node(transpose);
        let reordered = graph.create_value(DataType::Float32, static_shape([1, 2, 32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(transposed), Some(flatten_shape)],
            vec![reordered],
        ));
        graph.set_outputs(vec![reordered, state]);
        let matched = LinearAttentionReadoutFusion
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].source_nodes.len(), 9);
        assert_eq!(
            matched[0].replacement.outputs,
            [Some(reordered), Some(state)]
        );
        assert_eq!(
            matched[0]
                .replacement
                .attr("readout_head_group")
                .and_then(Attribute::as_int),
            Some(2)
        );

        let weights = graph.create_value(DataType::Uint8, static_shape([3 * 34]));
        graph.add_input(weights);
        let projected = graph.create_value(DataType::Float32, static_shape([1, 2, 3]));
        let mut projection = Node::new(
            NodeId(0),
            onnx_runtime_ir::packed_matmul::OP,
            vec![Some(reordered), Some(weights)],
            vec![projected],
        );
        projection.domain = RUNTIME_DOMAIN.into();
        projection.version = Some(1);
        projection
            .attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        projection
            .attributes
            .insert("shape".into(), Attribute::Ints(vec![3, 32]));
        graph.insert_node(projection);
        graph.set_outputs(vec![projected, state]);
        let matched = LinearAttentionReadoutFusion
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].source_nodes.len(), 10);
        assert_eq!(matched[0].replacement.inputs[8], Some(weights));
        assert_eq!(
            matched[0].replacement.outputs,
            [Some(projected), Some(state)]
        );

        graph.add_output(readout);
        let fallback = LinearAttentionReadoutFusion
            .closed_replacements(&graph)
            .unwrap();
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].source_nodes.len(), 6);

        graph.add_output(output);
        assert!(
            LinearAttentionReadoutFusion
                .closed_replacements(&graph)
                .unwrap()
                .is_empty()
        );
    }
}
