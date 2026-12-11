//! Lower the gated four-stream residual writeback without a broadcast product.

use onnx_runtime_ir::graph_rewrite::{ClosedReplacement, OptimizationPass, PassContext};
use onnx_runtime_ir::pattern::MatchSession;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, RUNTIME_DOMAIN, ValueId, as_static_shape};

use super::Result;
use super::builder::{Builder, Tensor, Value};
use super::graph::constant_i64;

pub(super) const OP: &str = "DriftStreamWriteback";

pub(super) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        OP
    }

    fn closed_replacements(
        &self,
        graph: &Graph,
    ) -> onnx_runtime_ir::graph_rewrite::Result<Vec<ClosedReplacement>> {
        let session = MatchSession::new(graph)?;
        Ok(graph
            .nodes
            .values()
            .filter_map(|add| {
                let proposal = recognize(graph, add)?;
                let output = proposal.replacement.output_values().next()?;
                session
                    .first_escaping_use(&proposal.source_nodes, &[output])
                    .is_none()
                    .then_some(proposal)
            })
            .collect())
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let groups = self
            .closed_replacements(graph)?
            .into_iter()
            .map(|replacement| (replacement.source_nodes, replacement.replacement))
            .collect();
        let outputs = graph.outputs.iter().copied().collect();
        graph.replace_node_groups(groups, &outputs);
        Ok(())
    }
}

fn standard(graph: &Graph, node: &Node, op: &str, since: u64) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && node.overload.is_empty()
        && node.attributes.is_empty()
        && !node.has_runtime_artifact()
        && graph.effective_opset(node).is_some_and(|v| v >= since)
}

fn shape(graph: &Graph, id: ValueId) -> Option<Vec<usize>> {
    let info = graph.value(id);
    if info.dtype != DataType::Float32 {
        return None;
    }
    as_static_shape(info.tensor_shape()?)
}

fn recognize(graph: &Graph, add: &Node) -> Option<ClosedReplacement> {
    if !standard(graph, add, "Add", 7) {
        return None;
    }
    let ([Some(left), Some(right)], [Some(output)]) =
        (add.inputs.as_slice(), add.outputs.as_slice())
    else {
        return None;
    };
    let producer = |id| graph.value(id).producer.and_then(|id| graph.try_node(id));
    let output_shape = shape(graph, *output)?;
    let (&channels, prefix) = output_shape.split_last()?;
    if !(1..=3).contains(&prefix.len()) || channels == 0 || channels % 16 != 0 {
        return None;
    }
    let width = channels / 4;
    let reshape_target: Vec<_> = std::iter::repeat_n(0, prefix.len())
        .chain([i64::try_from(channels).ok()?])
        .collect();
    let block_shape: Vec<_> = prefix.iter().copied().chain([width]).collect();
    let gates_shape: Vec<_> = prefix.iter().copied().chain([4]).collect();
    let product_shape: Vec<_> = prefix.iter().copied().chain([4, width]).collect();
    let expand = |value, suffix: &[usize], axis, expected: &[usize]| {
        let node = producer(value)?;
        let [Some(source), Some(_)] = node.inputs.as_slice() else {
            return None;
        };
        if !standard(graph, node, "Unsqueeze", 13)
            || node.outputs.as_slice() != [Some(value)]
            || constant_i64(graph, node, 1).ok()?.as_slice() != [axis]
            || shape(graph, *source)? != expected
            || shape(graph, value)?.as_slice()
                != prefix
                    .iter()
                    .copied()
                    .chain(suffix.iter().copied())
                    .collect::<Vec<_>>()
        {
            return None;
        }
        Some((node.id, *source))
    };
    for (original_first, original, reshaped) in [(true, *left, *right), (false, *right, *left)] {
        let attempt = || {
            let reshape = producer(reshaped)?;
            let [Some(product), Some(_)] = reshape.inputs.as_slice() else {
                return None;
            };
            if !standard(graph, reshape, "Reshape", 5)
                || reshape.outputs.as_slice() != [Some(reshaped)]
                || constant_i64(graph, reshape, 1).ok()? != reshape_target
                || shape(graph, original)? != output_shape
                || shape(graph, reshaped)? != output_shape
                || shape(graph, *product)? != product_shape
            {
                return None;
            }
            let mul = producer(*product)?;
            let [Some(a), Some(b)] = mul.inputs.as_slice() else {
                return None;
            };
            if !standard(graph, mul, "Mul", 7) || mul.outputs.as_slice() != [Some(*product)] {
                return None;
            }
            for (block_first, block, gates) in [(true, *a, *b), (false, *b, *a)] {
                let Some((block_node, block)) = expand(block, &[1, width], -2, &block_shape) else {
                    continue;
                };
                let Some((gate_node, gates)) = expand(gates, &[4, 1], -1, &gates_shape) else {
                    continue;
                };
                let mut inputs = vec![Some(original), Some(block), Some(gates)];
                let mut source_nodes = vec![block_node, gate_node, mul.id, reshape.id, add.id];
                if !graph.outputs.contains(&block)
                    && graph.uses(block).as_slice() == [(block_node, 0)]
                    && let Some(combine) = producer(block)
                    && standard(graph, combine, "Add", 7)
                    && let [Some(lhs), Some(rhs)] = combine.inputs.as_slice()
                    && combine.outputs.as_slice() == [Some(block)]
                    && shape(graph, *lhs)? == block_shape
                    && shape(graph, *rhs)? == block_shape
                {
                    inputs[1] = Some(*lhs);
                    inputs.push(Some(*rhs));
                    source_nodes.push(combine.id);
                }
                let mut replacement = Node::new(add.id, OP, inputs, vec![*output]);
                replacement.domain = RUNTIME_DOMAIN.into();
                replacement.version = Some(1);
                replacement.attributes.insert(
                    "order".into(),
                    Attribute::Int(i64::from(original_first) | (i64::from(block_first) << 1)),
                );
                return Some(ClosedReplacement {
                    source_nodes,
                    replacement,
                });
            }
            None
        };
        if let Some(replacement) = attempt() {
            return Some(replacement);
        }
    }
    None
}

pub(super) fn emit(
    builder: &mut Builder,
    original: &Value,
    block: &Value,
    gates: &Value,
    second_block: Option<&Value>,
    output: Tensor,
    order: i64,
) -> Result<Value> {
    let multiply = if order & 2 == 0 {
        "gate * block"
    } else {
        "block * gate"
    };
    let add = if order & 1 == 0 {
        "product + original"
    } else {
        "original + product"
    };
    let combine = if second_block.is_some() {
        "block += args.second_block.Read(x, y, s % slices, b);"
    } else {
        ""
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int linear_x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  int b = linear_x / args.output.Width();
  int x = linear_x % args.output.Width();
  if (b >= args.output.Batch() || y >= args.output.Height() || s >= args.output.Slices()) return;
  int slices = args.block.Slices();
  float gate = args.gates.Read(x, y, 0, b)[s / slices];
  float4 block = args.block.Read(x, y, s % slices, b);
  {combine}
  float4 original = args.original.Read(x, y, s, b);
  float4 product = {multiply};
  args.output.Write({add}, x, y, s, b);
}}
"#
    );
    let mut ports = vec![(c"original", original), (c"block", block), (c"gates", gates)];
    ports.extend(second_block.map(|value| (c"second_block", value)));
    // SAFETY: the matched geometry has four whole streams of equally wide
    // vectors. All operands share the same leading coordinates.
    let out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", output)],
            None,
            None,
        )?
    };
    Ok(out.into_iter().next().expect("one stream writeback output"))
}

pub(super) const MIX_OP: &str = "DriftStreamMix";

pub(super) struct FuseMix;

impl OptimizationPass for FuseMix {
    fn name(&self) -> &str {
        MIX_OP
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let replacements: Vec<_> = graph
            .nodes
            .values()
            .filter_map(|node| match_mix(graph, node).map(|(replacement, _)| replacement))
            .collect();
        if !replacements.is_empty() {
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        for node in replacements {
            graph.replace_node(node.id, node);
        }
        Ok(())
    }
}

fn match_mix(graph: &Graph, mean: &Node) -> Option<(Node, [onnx_runtime_ir::NodeId; 3])> {
    if !mean.is_default_domain()
        || mean.op_type != "ReduceMean"
        || !mean.overload.is_empty()
        || mean.has_runtime_artifact()
        || mean.attributes.len() != 1
        || mean.attr("keepdims").and_then(Attribute::as_int) != Some(0)
        || graph.effective_opset(mean)? < 18
    {
        return None;
    }
    let ([Some(expanded), Some(_)], [Some(output)]) =
        (mean.inputs.as_slice(), mean.outputs.as_slice())
    else {
        return None;
    };
    let output_shape = shape(graph, *output)?;
    let (&width, leading) = output_shape.split_last()?;
    let full_shape = shape(graph, *expanded)?;
    let [prefix @ .., streams, channels] = full_shape.as_slice() else {
        return None;
    };
    let axis = i64::try_from(full_shape.len()).ok()? - 2;
    let axes = constant_i64(graph, mean, 1).ok()?;
    if prefix != leading
        || *channels != width
        || width == 0
        || !width.is_multiple_of(4)
        || !(2..=8).contains(streams)
        || (axes.as_slice() != [-2] && axes.as_slice() != [axis])
    {
        return None;
    }
    let producer = |value| {
        graph
            .value(value)
            .producer
            .and_then(|id| graph.try_node(id))
    };
    let reshape = producer(*expanded)?;
    if !standard(graph, reshape, "Reshape", 5) {
        return None;
    }
    let [Some(product), Some(_)] = reshape.inputs.as_slice() else {
        return None;
    };
    let requested = constant_i64(graph, reshape, 1).ok()?;
    if requested.len() != full_shape.len()
        || requested
            .iter()
            .zip(&full_shape)
            .enumerate()
            .any(|(axis, (&extent, &expected))| {
                usize::try_from(extent).ok() != Some(expected)
                    && !(extent == 0 && axis < leading.len())
            })
    {
        return None;
    }
    let flat_shape: Vec<_> = leading
        .iter()
        .copied()
        .chain([width.checked_mul(*streams)?])
        .collect();
    let mul = producer(*product)?;
    if !standard(graph, mul, "Mul", 7) || shape(graph, *product)? != flat_shape {
        return None;
    }
    let [Some(a), Some(b)] = mul.inputs.as_slice() else {
        return None;
    };
    for (gate_first, gate, input) in [(true, *a, *b), (false, *b, *a)] {
        let Some(sigmoid) = producer(gate) else {
            continue;
        };
        let [Some(projected)] = sigmoid.inputs.as_slice() else {
            continue;
        };
        if !standard(graph, sigmoid, "Sigmoid", 6)
            || shape(graph, *projected)? != flat_shape
            || shape(graph, gate)? != flat_shape
            || shape(graph, input)? != flat_shape
        {
            continue;
        }
        let mut replacement = Node::new(
            mean.id,
            MIX_OP,
            vec![Some(*projected), Some(input)],
            vec![*output],
        );
        replacement.domain = RUNTIME_DOMAIN.into();
        replacement.version = Some(1);
        replacement
            .attributes
            .insert("gate_first".into(), Attribute::Int(i64::from(gate_first)));
        return Some((replacement, [sigmoid.id, mul.id, reshape.id]));
    }
    None
}

pub(super) fn emit_mix(
    builder: &mut Builder,
    projection: &Value,
    input: &Value,
    output: Tensor,
    gate_first: bool,
) -> Result<Value> {
    let [batch, height, width, channels] = output.shape();
    let [input_batch, input_height, input_width, flat] = input.shape();
    if [input_batch, input_height, input_width] != [batch, height, width]
        || projection.shape() != input.shape()
        || channels % 4 != 0
        || flat % channels != 0
        || !(2..=8).contains(&(flat / channels))
    {
        return Err(super::invalid(
            "stream mix requires matching aligned FP32 stream rows",
        ));
    }
    let streams = flat / channels;
    let inverse = 1.0f32 / streams as f32;
    let multiplier = inverse.to_bits();
    let multiply = if gate_first { "gates * x" } else { "x * gates" };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
#pragma clang fp contract(off)
  int linear = ucl::GetGlobalId<0>();
  int batch = linear % args.output.Batch();
  int x_coord = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (x_coord >= args.output.Width() || y >= args.output.Height() ||
      slice >= args.output.Slices()) return;
  float4 sum = ucl::Init<float4>(0.0f);
  for (int stream = 0; stream < {streams}; ++stream) {{
    int channel_slice = stream * args.output.Slices() + slice;
    float4 logits = args.projection.Read(x_coord, y, channel_slice, batch);
    float4 gates = ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + exp(-logits));
    float4 x = args.input.Read(x_coord, y, channel_slice, batch);
    float4 product = {multiply};
    sum += product;
  }}
  args.output.Write(sum * ucl::Reinterpret<uint, float>({multiplier}u),
                    x_coord, y, slice, batch);
}}
"#
    );
    // SAFETY: the checked shape matches one contiguous vector range per stream.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"projection", projection), (c"input", input)],
            &[(c"output", output)],
            None,
            None,
        )
    }?;
    Ok(result[0].clone())
}

pub(super) struct HalfTail {
    pub skipped: Vec<onnx_runtime_ir::NodeId>,
    pub x: ValueId,
    pub weights: ValueId,
    pub residual: ValueId,
    pub output: ValueId,
    depth: usize,
    streams: usize,
    dtype: DataType,
    gate_first: bool,
}

pub(super) fn half_tail(graph: &Graph, node: &Node) -> Option<HalfTail> {
    use onnx_runtime_ir::packed_matmul::{HALF_OP, half_metadata};
    let mut skipped = Vec::new();
    let replacement;
    let (node, consumer) = if node.domain == RUNTIME_DOMAIN
        && node.op_type == MIX_OP
        && node.version == Some(1)
    {
        (node, node.id)
    } else {
        let (matched, chain) = match_mix(graph, node)?;
        for (&id, next) in chain.iter().zip([chain[1], chain[2], node.id]) {
            let [output] = graph.node(id).outputs.as_slice() else {
                return None;
            };
            let output = (*output)?;
            if graph.outputs.contains(&output)
                || !matches!(graph.uses(output).as_slice(), [(consumer, _)] if *consumer == next)
            {
                return None;
            }
        }
        skipped.extend(chain);
        replacement = matched;
        (&replacement, chain[0])
    };
    let ([Some(projected), Some(residual)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    if graph.outputs.contains(projected) || graph.uses(*projected) != [(consumer, 0)] {
        return None;
    }
    let projection = graph.node(graph.value(*projected).producer?);
    if projection.domain != RUNTIME_DOMAIN
        || projection.op_type != HALF_OP
        || projection.version != Some(1)
        || projection.has_runtime_artifact()
        || !projection.overload.is_empty()
        || projection.outputs.as_slice() != [Some(*projected)]
    {
        return None;
    }
    let [Some(x), Some(weights)] = projection.inputs.as_slice() else {
        return None;
    };
    let ([flat, depth], dtype) = half_metadata(projection).ok()?;
    let output_shape = shape(graph, *output)?;
    let (&width, prefix) = output_shape.split_last()?;
    if prefix.iter().any(|&n| n != 1)
        || width == 0
        || !width.is_multiple_of(4)
        || !flat.is_multiple_of(width)
        || !(2..=8).contains(&(flat / width))
        || depth == 0
        || depth % 4 != 0
        || flat
            .checked_mul(depth / 2)
            .and_then(|words| i32::try_from(words).ok())
            .is_none()
        || depth.div_ceil(crate::packed_matmul::HALF_VALUES_PER_PARTIAL)
            > 128 / (4 * (flat / width))
    {
        return None;
    }
    let flat_shape: Vec<_> = prefix.iter().copied().chain([flat]).collect();
    let x_shape: Vec<_> = prefix.iter().copied().chain([depth]).collect();
    if shape(graph, *projected)? != flat_shape
        || shape(graph, *residual)? != flat_shape
        || shape(graph, *x)? != x_shape
        || graph.value(*weights).dtype != dtype
    {
        return None;
    }
    let gate_first = match node.attr("gate_first")?.as_int()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    skipped.push(projection.id);
    Some(HalfTail {
        skipped,
        x: *x,
        weights: *weights,
        residual: *residual,
        output: *output,
        depth,
        streams: flat / width,
        dtype,
        gate_first,
    })
}

impl HalfTail {
    fn partials(&self) -> usize {
        self.depth
            .div_ceil(crate::packed_matmul::HALF_VALUES_PER_PARTIAL)
    }

    pub fn threads(&self) -> u32 {
        (4 * self.streams * self.partials()) as u32
    }

    pub fn emit(
        &self,
        builder: &mut Builder,
        x: &Value,
        weights: &Value,
        residual: &Value,
        output: Tensor,
    ) -> Result<Value> {
        let vectors = self.depth / 4;
        let partials = self.partials();
        let chunk = vectors.div_ceil(partials);
        let streams = self.streams;
        let threads = self.threads();
        let width = output.shape()[3];
        let flat = width * streams as i32;
        let words = (flat as usize)
            .checked_mul(self.depth / 2)
            .and_then(|words| i32::try_from(words).ok())
            .ok_or_else(|| super::invalid("half stream projection weights exceed shader extent"))?;
        if x.shape() != [1, 1, 1, self.depth as i32]
            || weights.shape() != [1, 1, 1, words]
            || residual.shape() != [1, 1, 1, flat]
            || output.shape() != [1, 1, 1, width]
        {
            return Err(super::invalid(
                "half stream projection layout disagrees with its checked geometry",
            ));
        }
        let read_weight = crate::packed_matmul::read_half_weight_vector(
            self.dtype,
            &format!("column * {vectors} + index"),
            true,
        );
        let product = if self.gate_first {
            "gate * residual"
        } else {
            "residual * gate"
        };
        let multiplier = (1.0_f32 / streams as f32).to_bits();
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup float partial[{threads}];
  int local = ucl::GetLocalId<0>();
  int part = local % {partials};
  int stream = local / (4 * {partials});
  int channel = local / {partials} % 4;
  int slice = ucl::GetGlobalId<2>();
  int column = stream * {width} + slice * 4 + channel;
  float4 accum = float4(0.0f);
  for (int index = part * {chunk}; index < min((part + 1) * {chunk}, {vectors}); ++index) {{
    {read_weight}
    accum += args.x.Read(0, 0, index) * weight;
  }}
  partial[local] = accum.x + accum.y + accum.z + accum.w;
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {streams}; ++s) {{
      float4 logits = float4(0.0f);
      for (int j = 0; j < {partials}; ++j) {{
        int base = (s * 4) * {partials} + j;
        logits += float4(partial[base], partial[base + {partials}],
                         partial[base + 2 * {partials}], partial[base + 3 * {partials}]);
      }}
      float4 gate = 1.0f / (1.0f + exp(-logits));
      float4 residual = args.residual.Read(0, 0, s * args.output.Slices() + slice);
      float4 contribution = {product};
      sum += contribution;
    }}
    float4 result = sum * ucl::Reinterpret<uint, float>({multiplier}u);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
        );
        // SAFETY: one workgroup covers four channels of the checked stream row.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"x", x), (c"weights", weights), (c"residual", residual)],
                &[(c"output", output)],
                Some([threads, 1, width as u32 / 4]),
                Some([threads, 1, 1]),
            )
        }?;
        Ok(result[0].clone())
    }
}
