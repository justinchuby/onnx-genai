//! Lower the gated four-stream residual writeback without a broadcast product.

use std::collections::HashSet;
use std::sync::LazyLock;

use onnx_runtime_ir::graph_rewrite::{ClosedReplacement, OptimizationPass, PassContext};
use onnx_runtime_ir::pattern::{Match, MatchSession, Pattern};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, RUNTIME_DOMAIN, ValueId, WeightRef, as_static_shape,
};
use onnx_runtime_optimizer::RecognitionRule;
use onnx_runtime_optimizer::recognition::{capture_node, capture_value};

use super::builder::{Builder, Tensor, Value};
use super::graph::{constant_i64, logical_shape, tensor};
use super::rewrite::{
    apply_closed_replacements, closed_options, compile_pattern, compile_rule, drift_node,
    is_drift_op, no_artifacts_or_overload, structural_options,
};
use super::{DRIFT_DOMAIN, Result};

pub(super) const OP: &str = "StreamWriteback";

static STREAM_WRITEBACK: LazyLock<RecognitionRule> = LazyLock::new(|| {
    compile_rule(
        "Drift stream writeback",
        "(original, block, gates, block_axes, gate_axes, target_shape) => {
            block_u = Unsqueeze(block, block_axes)
            gate_u = Unsqueeze(gates, gate_axes)
            product = Mul(block_u, gate_u) | Mul(gate_u, block_u)
            reshaped = Reshape(product, target_shape)
            out = Add(original, reshaped) | Add(reshaped, original)
            return out
        }",
        "out",
    )
});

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
        let mut claimed = HashSet::new();
        let mut replacements = Vec::new();
        for (_, matched) in STREAM_WRITEBACK.candidates(&session)? {
            if matched.nodes().iter().any(|id| claimed.contains(id)) {
                continue;
            }
            let Some(proposal) = recognize(graph, &session, &matched, &claimed) else {
                continue;
            };
            claimed.extend(proposal.source_nodes.iter().copied());
            replacements.push(proposal);
        }
        Ok(replacements)
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let replacements = self.closed_replacements(graph)?;
        apply_closed_replacements(graph, replacements);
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
    if info.dtype() != DataType::Float32 {
        return None;
    }
    as_static_shape(info.tensor_shape()?)
}

fn recognize(
    graph: &Graph,
    session: &MatchSession<'_>,
    matched: &Match<'_>,
    claimed: &HashSet<onnx_runtime_ir::NodeId>,
) -> Option<ClosedReplacement> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let add = graph.node(capture_node(matched, "out").ok()?);
    let reshape = graph.node(capture_node(matched, "reshaped").ok()?);
    let mul = graph.node(capture_node(matched, "product").ok()?);
    let block_node = graph.node(capture_node(matched, "block_u").ok()?);
    let gate_node = graph.node(capture_node(matched, "gate_u").ok()?);
    if !standard(graph, add, "Add", 7)
        || !standard(graph, reshape, "Reshape", 5)
        || !standard(graph, mul, "Mul", 7)
        || !standard(graph, block_node, "Unsqueeze", 13)
        || !standard(graph, gate_node, "Unsqueeze", 13)
    {
        return None;
    }
    let output = capture_value(matched, "out").ok()?;
    let original = capture_value(matched, "original").ok()?;
    let block = capture_value(matched, "block").ok()?;
    let gates = capture_value(matched, "gates").ok()?;
    let block_u = capture_value(matched, "block_u").ok()?;
    let gate_u = capture_value(matched, "gate_u").ok()?;
    let product = capture_value(matched, "product").ok()?;
    let reshaped = capture_value(matched, "reshaped").ok()?;

    let output_shape = shape(graph, output)?;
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
    let block_u_shape: Vec<_> = prefix.iter().copied().chain([1, width]).collect();
    let gate_u_shape: Vec<_> = prefix.iter().copied().chain([4, 1]).collect();

    if constant_i64(graph, reshape, 1).ok()? != reshape_target
        || constant_i64(graph, block_node, 1).ok()?.as_slice() != [-2]
        || constant_i64(graph, gate_node, 1).ok()?.as_slice() != [-1]
        || shape(graph, original)? != output_shape
        || shape(graph, reshaped)? != output_shape
        || shape(graph, product)? != product_shape
        || shape(graph, block)? != block_shape
        || shape(graph, block_u)? != block_u_shape
        || shape(graph, gates)? != gates_shape
        || shape(graph, gate_u)? != gate_u_shape
    {
        return None;
    }

    let original_first = add.inputs[0] == Some(original);
    let block_first = mul.inputs[0] == Some(block_u);
    let mut inputs = vec![Some(original), Some(block), Some(gates)];
    let mut source_nodes = matched.nodes().to_vec();
    if !graph.outputs().contains(&block)
        && graph.uses(block).as_slice() == [(block_node.id, 0)]
        && let Some(combine) = graph.value(block).producer().map(|id| graph.node(id))
        && !claimed.contains(&combine.id)
        && standard(graph, combine, "Add", 7)
        && let [Some(lhs), Some(rhs)] = combine.inputs.as_slice()
        && combine.outputs.as_slice() == [Some(block)]
        && shape(graph, *lhs)? == block_shape
        && shape(graph, *rhs)? == block_shape
    {
        source_nodes.push(combine.id);
        if session
            .first_escaping_use(&source_nodes, &[output])
            .is_none()
        {
            inputs[1] = Some(*lhs);
            inputs.push(Some(*rhs));
        } else {
            source_nodes.pop();
        }
    }
    let mut replacement = drift_node(add.id, OP, inputs, vec![output]);
    replacement.attributes.insert(
        "order".into(),
        Attribute::Int(i64::from(original_first) | (i64::from(block_first) << 1)),
    );
    Some(ClosedReplacement {
        source_nodes,
        replacement,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit(
    builder: &mut Builder,
    original: &Value,
    block: &Value,
    gates: &Value,
    second_block: Option<&Value>,
    output: Tensor,
    order: i64,
    gate_slice_fusion: Option<(i32, u32, u32)>,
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
    let read_gate = if let Some((gate_slice, divisor_bits, multiplier_bits)) = gate_slice_fusion {
        format!(
            r#"
  float4 gate_vec;
  {{
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 divided = args.gates.Read(0, 0, {gate_slice}) / ucl::Reinterpret<uint, float>({divisor_bits}u);
    float4 sig = 1.0f / (1.0f + exp(-divided));
    gate_vec = sig * ucl::Reinterpret<uint, float>({multiplier_bits}u);
  }}
  float gate = gate_vec[s / slices];"#
        )
    } else {
        "float gate = args.gates.Read(x, y, 0, b)[s / slices];".to_owned()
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
  {read_gate}
  float4 block = args.block.Read(x, y, s % slices, b);
  {combine}
  float4 original = args.original.Read(x, y, s, b);
  float4 product = {multiply};
  args.output.Write({add}, x, y, s, b);
}}
"#
    );
    let mut ports = vec![
        (c"original", original),
        (c"block", block),
        (c"gates", gates),
    ];
    ports.extend(second_block.map(|value| (c"second_block", value)));
    // SAFETY: the matched geometry has four whole streams of equally wide
    // vectors. All operands share the same leading coordinates.
    let out = unsafe { builder.shader(&source, &ports, &[(c"output", output)], None, None)? };
    Ok(out.into_iter().next().expect("one stream writeback output"))
}

/// Fuse `DriftStreamWriteback` with its immediately following `flat_grouped_rms`
/// on the updated 4-stream residual (`[1, 1, tokens, streams * width]`, `width <= 2048`),
/// writing both `raw_out` and `norm_out` from one 128-thread-per-(token, stream) pass so
/// the updated stream stays in registers instead of round-tripping through DRAM.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_with_grouped_rms(
    builder: &mut Builder,
    original: &Value,
    block: &Value,
    gates: &Value,
    second_block: Option<&Value>,
    scale: &Value,
    output: Tensor,
    norm_output: Tensor,
    order: i64,
    gate_slice_fusion: Option<(i32, u32, u32)>,
    streams: i32,
    width: i32,
    epsilon: f32,
) -> Result<(Value, Value)> {
    let slices = width / 4;
    let tokens = output.shape()[2];
    if streams != 4 || width % 4 != 0 || slices > 512 || tokens < 1 {
        return Err(super::invalid(
            "fused stream writeback + grouped RMS requires 4 streams with width <= 2048",
        ));
    }
    let multiply = if order & 2 == 0 {
        "gate * blk"
    } else {
        "blk * gate"
    };
    let add = if order & 1 == 0 {
        "product + orig"
    } else {
        "orig + product"
    };
    let combine = if second_block.is_some() {
        "blk += args.second_block.Read(row, 0, s);"
    } else {
        ""
    };
    let read_gate = if let Some((gate_slice, divisor_bits, multiplier_bits)) = gate_slice_fusion {
        format!(
            r#"
  float4 gate_vec;
  {{
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 divided = args.gates.Read(row, 0, {gate_slice}) / ucl::Reinterpret<uint, float>({divisor_bits}u);
    float4 sig = 1.0f / (1.0f + exp(-divided));
    gate_vec = sig * ucl::Reinterpret<uint, float>({multiplier_bits}u);
  }}
  float gate = gate_vec[stream];"#
        )
    } else {
        "float gate = args.gates.Read(row, 0, 0)[stream];".to_owned()
    };
    let stored_scale = scale.storage_view()?;
    let flat_scale = streams
        .checked_mul(width)
        .is_some_and(|total| stored_scale.shape() == [1, 1, 1, total]);
    let scale_port = if flat_scale { &stored_scale } else { scale };
    let read_scale = |idx: &str| {
        if flat_scale {
            format!("args.scale.Read(0, 0, base + {idx})")
        } else {
            format!("args.scale.Read(stream, 0, {idx})")
        }
    };
    let rs0 = read_scale("local");
    let rs1 = read_scale("local + 128");
    let rs2 = read_scale("local + 256");
    let rs3 = read_scale("local + 384");
    let eps_bits = epsilon.to_bits();
    let compute_elem = |vname: &str, idx: &str| {
        format!(
            r#"if ({idx} < {slices}) {{
    int s = {idx};
    float4 blk = args.block.Read(row, 0, s);
    {combine}
    float4 orig = args.original.Read(row, 0, base + s);
    float4 product = {multiply};
    {vname} = {add};
    args.output.Write({vname}, row, 0, base + s);
    sum += {vname} * {vname};
  }}"#
        )
    };
    let c0 = compute_elem("v0", "local");
    let c1 = compute_elem("v1", "local + 128");
    let c2 = compute_elem("v2", "local + 256");
    let c3 = compute_elem("v3", "local + 384");
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float partials[4];
  int local = ucl::GetLocalId<0>();
  int lane = local % 32;
  int sg = local / 32;
  int row = ucl::GetGroupId<1>();
  int stream = ucl::GetGroupId<2>();
  int base = stream * {slices};
  {read_gate}
  float4 v0 = float4(0.0f), v1 = float4(0.0f), v2 = float4(0.0f), v3 = float4(0.0f);
  float4 sum = float4(0.0f);
  {c0}
  {c1}
  {c2}
  {c3}
  float sg_sum = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w);
  if (lane == 0) partials[sg] = sg_sum;
  ucl::SyncThreads<WorkGroup, Local>();
  float total = partials[0] + partials[1] + partials[2] + partials[3];
  float rms = sqrt(total / float({width}) + ucl::Reinterpret<uint, float>({eps_bits}u));
  float4 inv = ucl::Init<float4>(rms);
  if (local < {slices}) {{
    float4 sc = {rs0};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v0 / inv) * sc;
    }}
    args.norm_output.Write(result, row, 0, base + local);
  }}
  if (local + 128 < {slices}) {{
    float4 sc = {rs1};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v1 / inv) * sc;
    }}
    args.norm_output.Write(result, row, 0, base + local + 128);
  }}
  if (local + 256 < {slices}) {{
    float4 sc = {rs2};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v2 / inv) * sc;
    }}
    args.norm_output.Write(result, row, 0, base + local + 256);
  }}
  if (local + 384 < {slices}) {{
    float4 sc = {rs3};
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      result = (v3 / inv) * sc;
    }}
    args.norm_output.Write(result, row, 0, base + local + 384);
  }}
}}
"#
    );
    let mut ports = vec![
        (c"original", original),
        (c"block", block),
        (c"gates", gates),
        (c"scale", scale_port),
    ];
    ports.extend(second_block.map(|value| (c"second_block", value)));
    // SAFETY: `tokens * 4` workgroups x 128 threads cover all disjoint
    // `(row, stream, slice)` lanes across both raw and normalized outputs.
    let mut out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", output), (c"norm_output", norm_output)],
            Some([128, tokens as u32, streams as u32]),
            Some([128, 1, 1]),
        )?
    };
    let norm = out.pop().expect("norm output");
    let raw = out.pop().expect("raw output");
    Ok((raw, norm))
}

pub(super) const MIX_OP: &str = "StreamMix";

static STREAM_MIX: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(projected, input, shape_arg, axes) => {
            gate = Sigmoid(projected)
            product = Mul(gate, input) | Mul(input, gate)
            expanded = Reshape(product, shape_arg)
            out = ReduceMean(expanded, axes)
            return out
        }",
    )
});

static STREAM_MIX_SELF: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(projected, shape_arg, axes) => {
            gate = Sigmoid(projected)
            product = Mul(gate, gate)
            expanded = Reshape(product, shape_arg)
            out = ReduceMean(expanded, axes)
            return out
        }",
    )
});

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
        let session = MatchSession::new(graph)?;
        let mut replacements = Vec::new();
        let mut seen = HashSet::new();
        for (pattern, self_product) in [(&*STREAM_MIX, false), (&*STREAM_MIX_SELF, true)] {
            for matched in session.find_matches(pattern, structural_options())? {
                let Some((replacement, _)) = recognize_mix(graph, &matched, self_product) else {
                    continue;
                };
                if seen.insert(replacement.id) {
                    replacements.push(replacement);
                }
            }
        }
        if !replacements.is_empty() {
            graph.opset_imports.entry(DRIFT_DOMAIN.into()).or_insert(1);
        }
        for node in replacements {
            graph.replace_node(node.id, node);
        }
        Ok(())
    }
}

fn recognize_mix(
    graph: &Graph,
    matched: &Match<'_>,
    self_product: bool,
) -> Option<(Node, [onnx_runtime_ir::NodeId; 3])> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let mean = graph.node(capture_node(matched, "out").ok()?);
    let reshape = graph.node(capture_node(matched, "expanded").ok()?);
    let mul = graph.node(capture_node(matched, "product").ok()?);
    let sigmoid = graph.node(capture_node(matched, "gate").ok()?);
    if !mean.is_default_domain()
        || mean.attributes.len() != 1
        || mean.attr("keepdims").and_then(Attribute::as_int) != Some(0)
        || graph.effective_opset(mean)? < 18
        || !standard(graph, reshape, "Reshape", 5)
        || !standard(graph, mul, "Mul", 7)
        || !standard(graph, sigmoid, "Sigmoid", 6)
    {
        return None;
    }
    let projected = capture_value(matched, "projected").ok()?;
    let gate = capture_value(matched, "gate").ok()?;
    let input = if self_product {
        gate
    } else {
        capture_value(matched, "input").ok()?
    };
    let product = capture_value(matched, "product").ok()?;
    let expanded = capture_value(matched, "expanded").ok()?;
    let output = capture_value(matched, "out").ok()?;

    let output_shape = shape(graph, output)?;
    let (&width, leading) = output_shape.split_last()?;
    let full_shape = shape(graph, expanded)?;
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
    if shape(graph, product)? != flat_shape
        || shape(graph, projected)? != flat_shape
        || shape(graph, gate)? != flat_shape
        || shape(graph, input)? != flat_shape
    {
        return None;
    }
    let gate_first = mul.inputs[0] == Some(gate);
    let mut replacement = drift_node(
        mean.id,
        MIX_OP,
        vec![Some(projected), Some(input)],
        vec![output],
    );
    replacement
        .attributes
        .insert("gate_first".into(), Attribute::Int(i64::from(gate_first)));
    Some((replacement, [sigmoid.id, mul.id, reshape.id]))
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
  float4 result = sum * ucl::Reinterpret<uint, float>({multiplier}u);
  args.output.Write(result, x_coord, y, slice, batch);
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

pub(super) struct ProjectionTail {
    pub skipped: Vec<onnx_runtime_ir::NodeId>,
    pub x: ValueId,
    pub weights: ValueId,
    pub residual: ValueId,
    pub output: ValueId,
    pub input_epilogue: Option<(u32, bool)>,
    depth: usize,
    streams: usize,
    dtype: DataType,
    gate_first: bool,
}

pub(super) fn projection_tail(
    graph: &Graph,
    session: &MatchSession<'_>,
    node: &Node,
) -> Option<ProjectionTail> {
    use onnx_runtime_ir::dequantize_packed::{Format, Metadata};
    use onnx_runtime_ir::packed_matmul::{HALF_OP, half_metadata};
    let mut skipped = Vec::new();
    let replacement;
    let (node, consumer) = if is_drift_op(node, MIX_OP) {
        (node, node.id)
    } else {
        let mut found = None;
        let _ = session.visit_at(&STREAM_MIX, node.id, closed_options(), |matched| {
            if let Some(pair) = recognize_mix(graph, &matched, false) {
                found = Some(pair);
                return Ok(false);
            }
            Ok(true)
        });
        let (matched, chain) = found?;
        skipped.extend(chain);
        replacement = matched;
        (&replacement, chain[0])
    };
    let ([Some(projected), Some(residual)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    if graph.outputs().contains(projected) || graph.uses(*projected) != [(consumer, 0)] {
        return None;
    }
    let projection = graph.node(graph.value(*projected).producer()?);
    if projection.domain != RUNTIME_DOMAIN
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
    let ([flat, depth], dtype) = if projection.op_type == HALF_OP {
        half_metadata(projection).ok()?
    } else if projection.op_type == onnx_runtime_ir::packed_matmul::OP {
        let metadata = Metadata::from_node(projection).ok()?;
        let &[columns, depth] = metadata.shape() else {
            return None;
        };
        if metadata.format() != Format::Q8_0
            || metadata.dtype() != DataType::Float32
            || depth == 0
            || !depth.is_multiple_of(32)
            || depth / 32 > 8
        {
            return None;
        }
        ([columns, depth], DataType::Uint8)
    } else {
        return None;
    };
    let partials = projection_partials(dtype, depth);
    let weight_bytes = flat.checked_mul(projection_row_bytes(dtype, depth)?)?;
    let output_shape = shape(graph, *output)?;
    let (&width, prefix) = output_shape.split_last()?;
    if prefix.iter().any(|&n| n != 1)
        || width == 0
        || !width.is_multiple_of(4)
        || !flat.is_multiple_of(width)
        || !(2..=8).contains(&(flat / width))
        || depth == 0
        || depth % 4 != 0
        || i32::try_from(weight_bytes / 4).is_err()
        || partials > 128 / (4 * (flat / width))
        || !weight_bytes.is_multiple_of(4)
    {
        return None;
    }
    let flat_shape: Vec<_> = prefix.iter().copied().chain([flat]).collect();
    let x_shape: Vec<_> = prefix.iter().copied().chain([depth]).collect();
    if shape(graph, *projected)? != flat_shape
        || shape(graph, *residual)? != flat_shape
        || shape(graph, *x)? != x_shape
        || graph.value(*weights).dtype() != dtype
    {
        return None;
    }
    let gate_first = match node.attr("gate_first")?.as_int()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    skipped.push(projection.id);
    Some(ProjectionTail {
        skipped,
        x: *x,
        weights: *weights,
        residual: *residual,
        output: *output,
        input_epilogue: None,
        depth,
        streams: flat / width,
        dtype,
        gate_first,
    })
}

fn projection_partials(dtype: DataType, depth: usize) -> usize {
    if dtype == DataType::Uint8 {
        8
    } else {
        depth.div_ceil(crate::packed_matmul::HALF_VALUES_PER_PARTIAL)
    }
}

fn projection_row_bytes(dtype: DataType, depth: usize) -> Option<usize> {
    if dtype == DataType::Uint8 {
        let (block, bytes) = onnx_runtime_ir::dequantize_packed::Format::Q8_0.block();
        (depth / block).checked_mul(bytes)
    } else {
        depth.checked_mul(2)
    }
}

impl ProjectionTail {
    fn partials(&self) -> usize {
        projection_partials(self.dtype, self.depth)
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
        let words = projection_row_bytes(self.dtype, self.depth)
            .and_then(|row_bytes| (flat as usize).checked_mul(row_bytes))
            .and_then(|bytes| i32::try_from(bytes / 4).ok())
            .ok_or_else(|| super::invalid("stream projection weights exceed shader extent"))?;
        let expected_x_depth = if self.input_epilogue.is_some() {
            self.depth as i32 + 4
        } else {
            self.depth as i32
        };
        if x.shape() != [1, 1, 1, expected_x_depth]
            || weights.shape() != [1, 1, 1, words]
            || residual.shape() != [1, 1, 1, flat]
            || output.shape() != [1, 1, 1, width]
        {
            return Err(super::invalid(
                "stream projection layout disagrees with its checked geometry",
            ));
        }
        let read_x_expr = |idx: &str| match self.input_epilogue {
            None => format!("float4 x_val = args.x.Read(0, 0, {idx});"),
            Some((divisor_bits, false)) => format!(
                "float4 x_val = args.x.Read(0, 0, {idx}) / ucl::Reinterpret<uint, float>({divisor_bits}u);"
            ),
            Some((divisor_bits, true)) => format!(
                r#"float4 x_val;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      float4 divided = args.x.Read(0, 0, {idx}) / ucl::Reinterpret<uint, float>({divisor_bits}u);
      float4 sw_gate = 1.0f / (1.0f + exp(-divided));
      x_val = divided * sw_gate;
    }}"#
            ),
        };
        let product = if self.gate_first {
            "gate * residual"
        } else {
            "residual * gate"
        };
        let multiplier = (1.0_f32 / streams as f32).to_bits();
        // Coalesced 4-simdgroup (128-thread, 1 simdgroup per stream) half-precision
        // projection: all 32 lanes read contiguous 16-byte (8-element) weight
        // chunks along K for 4 consecutive columns while reusing x0/x1 4x.
        let half_coalesced = self.dtype != DataType::Uint8
            && streams == 4
            && self.depth.is_multiple_of(8)
            && vectors <= 64
            && builder.supports_x_workgroup(128)?;
        let (launch_threads, source) = if half_coalesced {
            let vec8 = self.depth / 8;
            let widen = |v: &str| {
                if self.dtype == DataType::BFloat16 {
                    format!("as_type<float4>(uint4({v}) << 16u)")
                } else {
                    format!("float4(as_type<half4>({v}))")
                }
            };
            let w_a0 = widen("ushort4(w0[idx2])");
            let w_b0 = widen("ushort4(w0[idx2 + 1])");
            let w_a1 = widen("ushort4(w1[idx2])");
            let w_b1 = widen("ushort4(w1[idx2 + 1])");
            let w_a2 = widen("ushort4(w2[idx2])");
            let w_b2 = widen("ushort4(w2[idx2 + 1])");
            let w_a3 = widen("ushort4(w3[idx2])");
            let w_b3 = widen("ushort4(w3[idx2 + 1])");
            let (epilogue_cache, read_x_pair) = if self.input_epilogue.is_some() {
                let compute_i = read_x_expr("i");
                (
                    format!(
                        r#"
  threadgroup float4 x_sh[{vectors}];
  if (local < {vectors}) {{
    int i = local;
    {compute_i}
    x_sh[i] = x_val;
  }}
  ucl::SyncThreads<WorkGroup, Local>();"#
                    ),
                    "float4 x0 = x_sh[idx2]; float4 x1 = x_sh[idx2 + 1];".to_owned(),
                )
            } else {
                (
                    String::new(),
                    "float4 x0 = args.x.Read(0, 0, idx2); float4 x1 = args.x.Read(0, 0, idx2 + 1);"
                        .to_owned(),
                )
            };
            let src = format!(
                r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 stream_sum[4];
  int local = ucl::GetLocalId<0>();
  {epilogue_cache}
  int lane = local & 31;
  int stream = local >> 5;
  int slice = ucl::GetGlobalId<2>();
  int base_col = stream * {width} + slice * 4;
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + base_col * {vectors};
  device const packed_ushort4* w1 = weights + (base_col + 1) * {vectors};
  device const packed_ushort4* w2 = weights + (base_col + 2) * {vectors};
  device const packed_ushort4* w3 = weights + (base_col + 3) * {vectors};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int i = lane; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    {read_x_pair}
    t0 += dot(x0, {w_a0}) + dot(x1, {w_b0});
    t1 += dot(x0, {w_a1}) + dot(x1, {w_b1});
    t2 += dot(x0, {w_a2}) + dot(x1, {w_b2});
    t3 += dot(x0, {w_a3}) + dot(x1, {w_b3});
  }}
  float l0 = ucl::SubGroupReduceAdd(t0);
  float l1 = ucl::SubGroupReduceAdd(t1);
  float l2 = ucl::SubGroupReduceAdd(t2);
  float l3 = ucl::SubGroupReduceAdd(t3);
  if (lane == 0) {{
    float4 logits = float4(l0, l1, l2, l3);
    float4 gate = 1.0f / (1.0f + exp(-logits));
    float4 residual = args.residual.Read(0, 0, stream * args.output.Slices() + slice);
    stream_sum[stream] = {product};
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = ((stream_sum[0] + stream_sum[1]) + stream_sum[2]) + stream_sum[3];
    float4 result = sum * ucl::Reinterpret<uint, float>({multiplier}u);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
            );
            (128u32, src)
        } else if self.dtype != DataType::Uint8 && threads == 32 && partials == 2 && streams == 4 {
            let read_weight = crate::packed_matmul::read_half_weight_vector(
                self.dtype,
                &format!("column * {vectors} + index"),
                true,
            );
            let (epilogue_cache, read_x) = if self.input_epilogue.is_some() && vectors <= 64 {
                let compute_i = read_x_expr("i");
                (
                    format!(
                        r#"
  threadgroup float4 x_sh[{vectors}];
  for (int i = local; i < {vectors}; i += 32) {{
    {compute_i}
    x_sh[i] = x_val;
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);"#
                    ),
                    "float4 x_val = x_sh[index];".to_owned(),
                )
            } else {
                (String::new(), read_x_expr("index"))
            };
            (
                threads,
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  {epilogue_cache}
  int part = local & 1;
  int stream = local >> 3;
  int channel = (local >> 1) & 3;
  int slice = ucl::GetGlobalId<2>();
  int column = stream * {width} + slice * 4 + channel;
  float4 accum = float4(0.0f);
  for (int index = part * {chunk}; index < min((part + 1) * {chunk}, {vectors}); ++index) {{
    {read_weight}
    {read_x}
    accum += x_val * weight;
  }}
  float total = accum.x + accum.y + accum.z + accum.w;
  total += ucl::SubGroupShuffleDown(total, 1u);
  float l0 = total;
  float l1 = ucl::SubGroupShuffleDown(total, 2u);
  float l2 = ucl::SubGroupShuffleDown(total, 4u);
  float l3 = ucl::SubGroupShuffleDown(total, 6u);
  float4 contribution = float4(0.0f);
  if ((local & 7) == 0) {{
    float4 logits = float4(l0, l1, l2, l3);
    float4 gate = 1.0f / (1.0f + exp(-logits));
    float4 residual = args.residual.Read(0, 0, stream * args.output.Slices() + slice);
    contribution = {product};
  }}
  float4 s1 = simd_shuffle(contribution, 8u);
  float4 s2 = simd_shuffle(contribution, 16u);
  float4 s3 = simd_shuffle(contribution, 24u);
  if (local == 0) {{
    float4 sum = ((contribution + s1) + s2) + s3;
    float4 result = sum * ucl::Reinterpret<uint, float>({multiplier}u);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
                ),
            )
        } else if self.dtype == DataType::Uint8
            && streams == 4
            && partials == 8
            && threads == 128
            && vectors <= 64
        {
            // 4 simdgroups (1 per stream): each simdgroup covers 4 channels x 8
            // Q8_0 blocks, caches epilogue-transformed x once in threadgroup SRAM
            // (16x fewer exp()s), gathers all 4 channel logits via intra-simdgroup
            // shuffles, and evaluates all 4 stream gates + residual reads in parallel.
            let blocks = self.depth / 32;
            let (x_cache, read_x_pair) = if self.input_epilogue.is_some() {
                let compute_i = read_x_expr("i");
                (
                    format!(
                        r#"
  threadgroup float4 x_sh[{vectors}];
  if (local < {vectors}) {{
    int i = local;
    {compute_i}
    x_sh[i] = x_val;
  }}
  ucl::SyncThreads<WorkGroup, Local>();"#
                    ),
                    "int s0 = block * 8 + w_lane * 2; float4 x0 = x_sh[s0]; float4 x1 = x_sh[s0 + 1];"
                        .to_owned(),
                )
            } else {
                (
                    String::new(),
                    "int s0 = block * 8 + w_lane * 2; float4 x0 = args.x.Read(0, 0, s0); float4 x1 = args.x.Read(0, 0, s0 + 1);"
                        .to_owned(),
                )
            };
            (
                threads,
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 stream_sum[4];
  int local = ucl::GetLocalId<0>();
  {x_cache}
  int lane = local & 31;
  int b_lane = lane >> 2;
  int w_lane = lane & 3;
  int stream = local >> 5;
  int slice = ucl::GetGlobalId<2>();
  int base_col = stream * {width} + slice * 4;
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += 8) {{
    {read_x_pair}
    device const Q8Block& b0 = w0[block];
    ushort4 u0 = ushort4(b0.values[w_lane]);
    t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
    device const Q8Block& b1 = w1[block];
    ushort4 u1 = ushort4(b1.values[w_lane]);
    t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
    device const Q8Block& b2 = w2[block];
    ushort4 u2 = ushort4(b2.values[w_lane]);
    t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
    device const Q8Block& b3 = w3[block];
    ushort4 u3 = ushort4(b3.values[w_lane]);
    t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
  }}
  float l0 = ucl::SubGroupReduceAdd(t0);
  float l1 = ucl::SubGroupReduceAdd(t1);
  float l2 = ucl::SubGroupReduceAdd(t2);
  float l3 = ucl::SubGroupReduceAdd(t3);
  if (lane == 0) {{
    float4 logits = float4(l0, l1, l2, l3);
    float4 gate = 1.0f / (1.0f + exp(-logits));
    float4 residual = args.residual.Read(0, 0, stream * args.output.Slices() + slice);
    stream_sum[stream] = {product};
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = ((stream_sum[0] + stream_sum[1]) + stream_sum[2]) + stream_sum[3];
    float4 result = sum * ucl::Reinterpret<uint, float>({multiplier}u);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
                ),
            )
        } else {
            let (project, reduction_width) = if self.dtype == DataType::Uint8 {
                let blocks = self.depth / 32;
                let dot = if self.input_epilogue.is_some() {
                    let read_x = read_x_expr("block * 8 + word");
                    format!(
                        r#"
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  device const Q8Block* blocks =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle()) + column * {blocks};
  for (int block = first_block; block < last_block; block += step) {{
    device const Q8Block& entry = blocks[block];
    float block_dot = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      {read_x}
      block_dot += dot(x_val, float4(entry.values[word]));
    }}
    total = fma(float(entry.scale), block_dot, total);
  }}
"#
                    )
                } else {
                    crate::packed_matmul::metal_q8_dot(blocks)
                };
                (
                    format!(
                        r#"
  int first_block = part;
  const int last_block = {blocks};
  const int step = 8;
  const int row = 0;
  float total = 0.0f;
  {dot}
  total += ucl::SubGroupShuffleDown(total, 4u);
  total += ucl::SubGroupShuffleDown(total, 2u);
  total += ucl::SubGroupShuffleDown(total, 1u);
  if (part == 0) partial[local / 8] = total;
"#
                    ),
                    1,
                )
            } else {
                let read_weight = crate::packed_matmul::read_half_weight_vector(
                    self.dtype,
                    &format!("column * {vectors} + index"),
                    true,
                );
                let read_x = read_x_expr("index");
                (
                    format!(
                        r#"
  float4 accum = float4(0.0f);
  for (int index = part * {chunk}; index < min((part + 1) * {chunk}, {vectors}); ++index) {{
    {read_weight}
    {read_x}
    accum += x_val * weight;
  }}
  partial[local] = accum.x + accum.y + accum.z + accum.w;
"#
                    ),
                    partials,
                )
            };
            let scratch = 4 * streams * reduction_width;
            (
                threads,
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  threadgroup float partial[{scratch}];
  int local = ucl::GetLocalId<0>();
  int part = local % {partials};
  int stream = local / (4 * {partials});
  int channel = local / {partials} % 4;
  int slice = ucl::GetGlobalId<2>();
  int column = stream * {width} + slice * 4 + channel;
  {project}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {streams}; ++s) {{
      float4 logits = float4(0.0f);
      for (int j = 0; j < {reduction_width}; ++j) {{
        int base = (s * 4) * {reduction_width} + j;
        logits += float4(partial[base], partial[base + {reduction_width}],
                         partial[base + 2 * {reduction_width}], partial[base + 3 * {reduction_width}]);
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
                ),
            )
        };
        // SAFETY: one workgroup covers four channels of the checked stream row.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"x", x), (c"weights", weights), (c"residual", residual)],
                &[(c"output", output)],
                Some([launch_threads, 1, width as u32 / 4]),
                Some([launch_threads, 1, 1]),
            )
        }?;
        Ok(result[0].clone())
    }
}

fn stream_f32_constant(graph: &Graph, id: ValueId) -> Option<f32> {
    if !graph.is_constant_initializer(id) {
        return None;
    }
    let WeightRef::Inline(data) = graph.initializers().get(&id)? else {
        return None;
    };
    if data.dtype != DataType::Float32 || !matches!(data.dims.as_slice(), [] | [1]) {
        return None;
    }
    let value = f32::from_le_bytes(data.data.as_ref().try_into().ok()?);
    value.is_finite().then_some(value)
}

fn stream_slice_bounds(
    graph: &Graph,
    slice: &Node,
    div: &Node,
    source: ValueId,
    sliced: ValueId,
    divisor: ValueId,
    output: ValueId,
) -> Option<(i32, i32, u32)> {
    if !standard(graph, div, "Div", 7) || !standard(graph, slice, "Slice", 10) {
        return None;
    }
    let divisor = stream_f32_constant(graph, divisor)?;
    if divisor <= 0.0 {
        return None;
    }
    let [1, 1, 1, channels] = tensor(graph, source).ok()?.shape() else {
        return None;
    };
    let [start] = *constant_i64(graph, slice, 1).ok()?.as_slice() else {
        return None;
    };
    let [end] = *constant_i64(graph, slice, 2).ok()?.as_slice() else {
        return None;
    };
    let [axis] = *constant_i64(graph, slice, 3).ok()?.as_slice() else {
        return None;
    };
    let rank = i64::try_from(logical_shape(graph, source).ok()?.len()).ok()?;
    if axis != -1 && axis != rank - 1 {
        return None;
    }
    if slice.inputs.get(4).is_some_and(Option::is_some)
        && constant_i64(graph, slice, 4).ok()?.as_slice() != [1]
    {
        return None;
    }
    let (start, end) = (i32::try_from(start).ok()?, i32::try_from(end).ok()?);
    if start < 0
        || end <= start
        || end > channels
        || start % 4 != 0
        || end % 4 != 0
        || tensor(graph, output).ok()?.shape() != [1, 1, 1, end - start]
        || [source, sliced, output]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    Some((start, end, divisor.to_bits()))
}

pub(super) const PROJECTION_SLICES_OP: &str = "StreamProjectionSlices";

static STREAM_PROJECTION_HEAD: LazyLock<RecognitionRule> = LazyLock::new(|| {
    compile_rule(
        "Drift stream projection head slice",
        "(source, args:slots[2:*], divisor) => {
            sliced = Slice(source, ...args)
            divided = Div(sliced, divisor)
            out = Swish(divided) | divided
            return out
        }",
        "divided",
    )
});

static STREAM_PROJECTION_TAIL: LazyLock<RecognitionRule> = LazyLock::new(|| {
    compile_rule(
        "Drift stream projection tail gate slice",
        "(source, args:slots[2:*], divisor, scale) => {
            sliced = Slice(source, ...args)
            divided = Div(sliced, divisor)
            sig = Sigmoid(divided)
            gate = Mul(sig, scale)
            return gate
        }",
        "gate",
    )
});

struct MatchedHeadSlice {
    head_div: onnx_runtime_ir::NodeId,
    divisor: u32,
    normalized: ValueId,
    swish: bool,
    nodes: Vec<onnx_runtime_ir::NodeId>,
}

pub(super) struct FuseProjectionSlices;

impl OptimizationPass for FuseProjectionSlices {
    fn name(&self) -> &str {
        PROJECTION_SLICES_OP
    }

    fn closed_replacements(
        &self,
        graph: &Graph,
    ) -> onnx_runtime_ir::graph_rewrite::Result<Vec<ClosedReplacement>> {
        let session = MatchSession::new(graph)?;
        let mut heads: std::collections::HashMap<(ValueId, i32, u32), Vec<MatchedHeadSlice>> =
            std::collections::HashMap::new();
        let mut seen_head_divs = HashSet::new();
        for (_, matched) in STREAM_PROJECTION_HEAD.candidates(&session)? {
            if !no_artifacts_or_overload(graph, &matched) {
                continue;
            }
            let (Ok(source), Ok(sliced_val), Ok(divisor_val), Ok(divided_val), Ok(normalized)) = (
                capture_value(&matched, "source"),
                capture_value(&matched, "sliced"),
                capture_value(&matched, "divisor"),
                capture_value(&matched, "divided"),
                capture_value(&matched, "out"),
            ) else {
                continue;
            };
            let (Ok(slice_id), Ok(div_id)) = (
                capture_node(&matched, "sliced"),
                capture_node(&matched, "divided"),
            ) else {
                continue;
            };
            if seen_head_divs.contains(&div_id) {
                continue;
            }
            let Some((0, end, divisor)) = stream_slice_bounds(
                graph,
                graph.node(slice_id),
                graph.node(div_id),
                source,
                sliced_val,
                divisor_val,
                divided_val,
            ) else {
                continue;
            };
            let swish = normalized != divided_val;
            if swish {
                let Ok(swish_id) = capture_node(&matched, "out") else {
                    continue;
                };
                let swish_node = graph.node(swish_id);
                if !swish_node.is_default_domain()
                    || crate::elementwise::swish_alpha(
                        swish_node,
                        graph.effective_opset(swish_node).unwrap_or(0),
                    ) != Some(1.0)
                    || graph.value(normalized).dtype() != DataType::Float32
                    || tensor(graph, normalized).ok().map(|t| t.shape())
                        != tensor(graph, divided_val).ok().map(|t| t.shape())
                {
                    continue;
                }
            }
            seen_head_divs.insert(div_id);
            heads
                .entry((source, end, divisor))
                .or_default()
                .push(MatchedHeadSlice {
                    head_div: div_id,
                    divisor,
                    normalized,
                    swish,
                    nodes: matched.nodes().to_vec(),
                });
        }

        let mut claimed = HashSet::new();
        let mut replacements = Vec::new();
        for (_, matched) in STREAM_PROJECTION_TAIL.candidates(&session)? {
            if !no_artifacts_or_overload(graph, &matched) {
                continue;
            }
            let (
                Ok(source),
                Ok(sliced_val),
                Ok(divisor_val),
                Ok(divided_val),
                Ok(sig_val),
                Ok(scale_val),
                Ok(gate),
            ) = (
                capture_value(&matched, "source"),
                capture_value(&matched, "sliced"),
                capture_value(&matched, "divisor"),
                capture_value(&matched, "divided"),
                capture_value(&matched, "sig"),
                capture_value(&matched, "scale"),
                capture_value(&matched, "gate"),
            )
            else {
                continue;
            };
            let (Ok(slice_id), Ok(div_id), Ok(sig_id), Ok(mul_id)) = (
                capture_node(&matched, "sliced"),
                capture_node(&matched, "divided"),
                capture_node(&matched, "sig"),
                capture_node(&matched, "gate"),
            ) else {
                continue;
            };
            if !standard(graph, graph.node(sig_id), "Sigmoid", 6)
                || !standard(graph, graph.node(mul_id), "Mul", 7)
            {
                continue;
            }
            let Some(multiplier) = stream_f32_constant(graph, scale_val) else {
                continue;
            };
            let Some((t_start, t_end, t_divisor)) = stream_slice_bounds(
                graph,
                graph.node(slice_id),
                graph.node(div_id),
                source,
                sliced_val,
                divisor_val,
                divided_val,
            ) else {
                continue;
            };
            if t_end - t_start != 4
                || tensor(graph, gate).ok().map(|t| t.shape()) != Some([1, 1, 1, 4])
                || graph.value(sig_val).dtype() != DataType::Float32
                || graph.value(gate).dtype() != DataType::Float32
            {
                continue;
            }
            let Some(candidates) = heads.get(&(source, t_start, t_divisor)) else {
                continue;
            };
            for head in candidates {
                let mut source_nodes = head.nodes.clone();
                source_nodes.extend(matched.nodes().iter().copied());
                let outputs = [head.normalized, gate];
                if source_nodes.iter().any(|id| claimed.contains(id))
                    || session
                        .first_escaping_use(&source_nodes, &outputs)
                        .is_some()
                {
                    continue;
                }
                claimed.extend(source_nodes.iter().copied());
                let mut replacement = drift_node(
                    head.head_div,
                    PROJECTION_SLICES_OP,
                    vec![Some(source)],
                    outputs.to_vec(),
                );
                replacement.attributes.insert(
                    "divisor_bits".into(),
                    Attribute::Int(i64::from(head.divisor)),
                );
                replacement.attributes.insert(
                    "multiplier_bits".into(),
                    Attribute::Int(i64::from(multiplier.to_bits())),
                );
                if head.swish {
                    replacement
                        .attributes
                        .insert("swish".into(), Attribute::Int(1));
                }
                replacements.push(ClosedReplacement {
                    source_nodes,
                    replacement,
                });
                break;
            }
        }
        Ok(replacements)
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let replacements = self.closed_replacements(graph)?;
        apply_closed_replacements(graph, replacements);
        Ok(())
    }
}

pub(super) fn emit_projection_slices(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    normalized: Tensor,
    gate: Tensor,
) -> Result<Vec<Value>> {
    let divisor = node
        .attr("divisor_bits")
        .and_then(|v| v.as_int())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| super::invalid("paired stream projection requires a divisor"))?;
    let multiplier = node
        .attr("multiplier_bits")
        .and_then(|v| v.as_int())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| super::invalid("paired stream projection requires a gate multiplier"))?;
    let slices = normalized.shape()[3] / 4;
    let low_rank_write = if node.attr("swish").and_then(|v| v.as_int()) == Some(1) {
        r#"
  float4 result;
  {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 divided = args.input.Read(0, 0, slice) / divisor;
    float4 gate = 1.0f / (1.0f + exp(-divided));
    result = divided * gate;
  }
  args.normalized.Write(result, 0, 0, slice);
"#
    } else {
        "float4 divided = args.input.Read(0, 0, slice) / divisor;\n  args.normalized.Write(divided, 0, 0, slice);"
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>();
  if (slice >= {slices}) return;
  float divisor = ucl::Reinterpret<uint, float>({divisor}u);
  {low_rank_write}
  if (slice == 0) {{
    float4 y = args.input.Read(0, 0, {slices});
    float4 result;
    {{
      #pragma clang fp reassociate(off)
      #pragma clang fp contract(off)
      float4 divided = y / divisor;
      float4 gate = 1.0f / (1.0f + exp(-divided));
      result = gate * ucl::Reinterpret<uint, float>({multiplier}u);
    }}
    args.gate.Write(result, 0, 0, 0);
  }}
}}
"#
    );
    // The rewrite validates the adjacent, float4-aligned slices and both
    // destinations. A single lane writes the four gate values.
    unsafe {
        builder.shader(
            &source,
            &[(c"input", input)],
            &[(c"normalized", normalized), (c"gate", gate)],
            Some([slices as u32, 1, 1]),
            Some([32, 1, 1]),
        )
    }
}
