//! Arithmetic-preserving FP32 packed-quantized operator fusions for CPU EP.
//!
//! Bias and epilogue folding operate strictly on `pkg.nxrt._private::BlockQuantizedMatMul`
//! nodes whose canonical [`ActivationArithmetic::from_node`] resolves to
//! [`ActivationArithmetic::Float32`] and refuse `q8_0` / `q8_k` integer nodes.
//! The ShortConv, SwiGLU, and sibling fusions are arithmetic-preserving: every
//! source projection keeps its own explicit arithmetic as one fused bank
//! (canonical node-level metadata when all banks agree, otherwise
//! `activation_arithmetic = "float32"` plus per-bank `bank_arithmetics`), and an
//! integer projection is only fused when the fused kernels implement its
//! arithmetic for its weight format.
//!
//! Precision-boundary contract: passes 1, 2, 3, and 5 eliminate intermediate
//! tensor values between operators and therefore require `DataType::Float32`
//! activations/outputs (failing closed on `Float16` / `BFloat16` so observable
//! half/BF16 intermediate rounding boundaries are never deleted). Pass 4
//! ([`CpuBlockQuantizedSiblingFusion`]) eliminates zero intermediate tensor
//! boundaries and preserves per-bank `Float16` / `BFloat16` input widening and
//! output narrowing bit-identically to standalone `BlockQuantizedMatMul`.
//!
//! Pass order inside `cpu_compute_optimization_passes()`:
//! 1. [`CpuBlockQuantizedBiasFusion`]: folds `Add(BlockQuantizedMatMul, [N]-init)`
//!    into `BlockQuantizedMatMul` input slot 2.
//! 2. [`CpuBlockQuantizedShortConvFusion`]: fuses `[B|C|X]` packed `in_proj`,
//!    3-way `Slice`/`Split`, pre-gate `Mul`, `Transpose([0,2,1])`,
//!    `CausalConvWithState` (peeling private `[H, K] -> [H, 1, K]` weight
//!    `Reshape`), inverse `Transpose([0,2,1])`, post-gate `Mul`, and optional
//!    packed `out_proj` into `BlockQuantizedShortConv`. When a projection
//!    must remain visible, fuse only the interior as `GatedCausalConvWithState`.
//! 3. [`CpuBlockQuantizedSwiGluFusion`]: fuses sibling packed `gate` + `up`,
//!    `Swish`/`Silu`, `Mul`, and optional packed `down` into
//!    `BlockQuantizedSwiGLU`.
//! 4. [`CpuBlockQuantizedSiblingFusion`]: fuses `2..=8` remaining sibling
//!    `BlockQuantizedMatMul` projections sharing `(x, K)` (including mixed
//!    `Q4_K`/`Q6_K`/`Q8_0` Q/K/V/+gate banks) into `BlockQuantizedMultiMatMul`.
//! 5. [`CpuBlockQuantizedEpilogueFusion`]: folds trailing `Gelu` (`erf`/`tanh`),
//!    `FastGelu`, `BiasGelu`, or `Swish`/`Silu` onto remaining standalone
//!    `BlockQuantizedMatMul` nodes via the `epilogue` attribute.

use std::collections::{HashMap, HashSet};

use nxrt_ir::causal_conv_with_state::Dilation;
use nxrt_ir::graph_rewrite::{
    OptimizationPass, OptimizerError, PassContext, Result as OptimizerResult,
};
use nxrt_ir::packed_arithmetic::{ATTRIBUTE as ACTIVATION_ARITHMETIC_ATTR, ActivationArithmetic};

use nxrt_ir::{
    Attribute, DataType, Dim, Graph, ModelFunctionKey, Node, NodeId, RUNTIME_DOMAIN, ValueId,
};

use crate::kernels::block_quantized_fused::{
    BANK_ARITHMETICS_ATTR, MAX_MULTI_BANKS, OP_GATED, OP_MULTI, OP_SHORTCONV, OP_SWIGLU,
    bank_arithmetic_supported,
};
use crate::kernels::block_quantized_matmul::BlockFormat;

const MICROSOFT_DOMAIN: &str = "com.microsoft";
const BLOCK_LAYOUT_VERSION_ATTR: &str = "block_layout_version";
const BLOCK_LAYOUT_VERSION: i64 = 1;
const STREAM_DECODED_ROWS_ATTR: &str = "_nxrt_stream_decoded_rows";

fn is_float_compute_dtype(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}

fn is_parameter_overlay_base_name(name: &str) -> bool {
    name.starts_with("__nxrt.parameter.") && name.ends_with(".base")
}

/// Values that must never be eliminated as internal intermediates (graph
/// outputs, outer values captured by subgraphs/functions, and LoRA parameter
/// overlay `StreamingBase` outputs).
fn collect_protected_values(graph: &Graph) -> HashSet<ValueId> {
    let mut protected: HashSet<ValueId> = graph.outputs().iter().copied().collect();
    for values in graph.captured_inputs_by_node().values() {
        protected.extend(values.iter().copied());
    }
    let captured_names: HashSet<String> = graph
        .subgraphs()
        .values()
        .flat_map(Graph::required_outer_names)
        .chain(
            graph
                .model_functions
                .values()
                .flat_map(|func| func.body.required_outer_names()),
        )
        .collect();
    for (vid, info) in graph.values().iter() {
        if let Some(name) = info.name.as_deref()
            && (is_parameter_overlay_base_name(name) || captured_names.contains(name))
        {
            protected.insert(vid);
        }
    }
    protected
}

/// Values excluded even from multi-output `BlockQuantizedMultiMatMul` sibling
/// grouping because LoRA `StreamingBase` inspection expects a standalone
/// `BlockQuantizedMatMul` producer.
fn collect_overlay_or_captured_values(graph: &Graph) -> HashSet<ValueId> {
    let mut excluded = HashSet::new();
    for values in graph.captured_inputs_by_node().values() {
        excluded.extend(values.iter().copied());
    }
    let captured_names: HashSet<String> = graph
        .subgraphs()
        .values()
        .flat_map(Graph::required_outer_names)
        .chain(
            graph
                .model_functions
                .values()
                .flat_map(|func| func.body.required_outer_names()),
        )
        .collect();
    for (vid, info) in graph.values().iter() {
        if let Some(name) = info.name.as_deref()
            && (is_parameter_overlay_base_name(name) || captured_names.contains(name))
        {
            excluded.insert(vid);
        }
    }
    excluded
}

fn is_private_single_consumer(
    graph: &Graph,
    value: ValueId,
    expected_consumer: NodeId,
    protected: &HashSet<ValueId>,
) -> bool {
    !protected.contains(&value) && graph.consumers(value) == [expected_consumer]
}

fn positive_usize_attr(node: &Node, name: &str) -> Option<usize> {
    usize::try_from(node.attr(name)?.as_int()?)
        .ok()
        .filter(|&v| v > 0)
}

fn stamp_canonical_fp32_attrs(attrs: &mut HashMap<String, Attribute>, stream_decoded_rows: bool) {
    attrs.insert(
        ACTIVATION_ARITHMETIC_ATTR.to_string(),
        Attribute::String(ActivationArithmetic::Float32.name().as_bytes().to_vec()),
    );
    attrs.insert(
        BLOCK_LAYOUT_VERSION_ATTR.to_string(),
        Attribute::Int(BLOCK_LAYOUT_VERSION),
    );
    if stream_decoded_rows {
        attrs.insert(STREAM_DECODED_ROWS_ATTR.to_string(), Attribute::Int(1));
    }
}

/// Stamp the arithmetic of each fused bank, in bank order. Uniform banks use
/// canonical node-level metadata; mixed banks keep a float32 node default and
/// spell out every bank explicitly so no source projection changes arithmetic.
fn stamp_fused_bank_arithmetics(
    attrs: &mut HashMap<String, Attribute>,
    banks: &[ActivationArithmetic],
    stream_decoded_rows: bool,
) {
    let all_float32 = banks.iter().all(|&a| a == ActivationArithmetic::Float32);
    stamp_canonical_fp32_attrs(attrs, stream_decoded_rows && all_float32);
    let Some(&first) = banks.first() else {
        return;
    };
    if banks.iter().all(|&a| a == first) {
        attrs.insert(
            ACTIVATION_ARITHMETIC_ATTR.to_string(),
            Attribute::String(first.name().as_bytes().to_vec()),
        );
        attrs.insert(
            BLOCK_LAYOUT_VERSION_ATTR.to_string(),
            Attribute::Int(first.layout_version()),
        );
    } else {
        attrs.insert(
            BANK_ARITHMETICS_ATTR.to_string(),
            Attribute::Strings(banks.iter().map(|a| a.name().as_bytes().to_vec()).collect()),
        );
    }
}

fn cleanup_orphan_initializer(graph: &mut Graph, value: ValueId, protected: &HashSet<ValueId>) {
    if graph.try_value(value).is_none() {
        return;
    }
    if !graph.has_uses(value) && !graph.inputs().contains(&value) && !protected.contains(&value) {
        graph.remove_initializer(value);
        graph.gc_value_if_orphan(value);
    }
}

#[derive(Clone, Debug)]
struct ParsedFp32Bqmm {
    node_id: NodeId,
    x: ValueId,
    w: ValueId,
    bias: Option<ValueId>,
    y: ValueId,
    x_dtype: DataType,
    k: usize,
    n: usize,
    format_bytes: Vec<u8>,
    stream_decoded_rows: bool,
    arithmetic: ActivationArithmetic,
}

impl ParsedFp32Bqmm {
    /// Float32-only projection (bias and epilogue folding).
    fn parse(graph: &Graph, node_id: NodeId) -> Option<Self> {
        Self::parse_bank(graph, node_id)
            .filter(|parsed| parsed.arithmetic == ActivationArithmetic::Float32)
    }

    /// Projection usable as a fused bank: float32, or an explicit integer
    /// arithmetic that the fused kernels implement for this weight format.
    fn parse_bank(graph: &Graph, node_id: NodeId) -> Option<Self> {
        let node = graph.try_node(node_id)?;
        if node.domain() != RUNTIME_DOMAIN
            || node.op_type != "BlockQuantizedMatMul"
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || graph
                .model_functions
                .contains_key(&ModelFunctionKey::from_node(node))
        {
            return None;
        }
        // Fail closed on invalid canonical arithmetic metadata.
        let arithmetic = ActivationArithmetic::from_node(node).ok()?;
        // Skip nodes that already carry an epilogue or unknown private attributes.
        for key in node.attributes.keys() {
            if !matches!(
                key.as_str(),
                "K" | "N"
                    | "format"
                    | ACTIVATION_ARITHMETIC_ATTR
                    | BLOCK_LAYOUT_VERSION_ATTR
                    | STREAM_DECODED_ROWS_ATTR
            ) {
                return None;
            }
        }
        if !(2..=3).contains(&node.inputs().len()) || node.outputs().len() != 1 {
            return None;
        }
        let x = node.inputs()[0]?;
        let w = node.inputs()[1]?;
        let bias = node.inputs().get(2).copied().flatten();
        let y = node.outputs()[0]?;

        let k = positive_usize_attr(node, "K")?;
        let n = positive_usize_attr(node, "N")?;
        let Attribute::String(format_bytes) = node.attr("format")? else {
            return None;
        };
        let fmt_str = std::str::from_utf8(format_bytes).ok()?;
        let fmt = BlockFormat::parse_projection(fmt_str).ok()?;
        if !bank_arithmetic_supported(arithmetic, fmt) {
            return None;
        }
        let (block_elems, block_bytes) = (fmt.qk(), fmt.block_bytes());
        if !k.is_multiple_of(block_elems) {
            return None;
        }
        let blocks_per_row = k / block_elems;

        let x_dtype = graph.value(x).dtype();
        if !is_float_compute_dtype(x_dtype) || graph.value(y).dtype() != x_dtype {
            return None;
        }
        // Integer banks quantize float32 activations; a narrower input keeps
        // its standalone projection rather than gaining a fused integer arm.
        if arithmetic != ActivationArithmetic::Float32 && x_dtype != DataType::Float32 {
            return None;
        }
        if !graph.is_constant_initializer(w) || graph.value(w).dtype() != DataType::Uint8 {
            return None;
        }
        if let Some(w_shape) = graph.value(w).tensor_shape()
            && w_shape.as_slice()
                != [
                    Dim::Static(n),
                    Dim::Static(blocks_per_row),
                    Dim::Static(block_bytes),
                ]
        {
            return None;
        }
        if let Some(b) = bias
            && !is_valid_const_bias(graph, b, x_dtype, n)
        {
            return None;
        }
        let stream_decoded_rows = node
            .attr(STREAM_DECODED_ROWS_ATTR)
            .and_then(Attribute::as_int)
            == Some(1);

        Some(Self {
            node_id,
            x,
            w,
            bias,
            y,
            x_dtype,
            k,
            n,
            format_bytes: format_bytes.clone(),
            stream_decoded_rows,
            arithmetic,
        })
    }
}

fn is_valid_const_bias(graph: &Graph, bias: ValueId, expected_dtype: DataType, n: usize) -> bool {
    if !graph.is_constant_initializer(bias) {
        return false;
    }
    let info = graph.value(bias);
    info.dtype() == expected_dtype
        && info
            .tensor_shape()
            .is_some_and(|s| s.as_slice() == [Dim::Static(n)])
}

fn is_silu_activation_node(node: &Node) -> bool {
    if !node.overload.is_empty() || node.inputs().len() != 1 || node.outputs().len() != 1 {
        return false;
    }
    if node.is_default_domain() && node.op_type == "Swish" {
        match node.attr("alpha") {
            None => true,
            Some(a) => a.as_float().is_some_and(|v| v == 1.0),
        }
    } else {
        node.domain() == MICROSOFT_DOMAIN && node.op_type == "Silu" && node.attributes.is_empty()
    }
}

fn read_const_ints(graph: &Graph, ctx: &PassContext, vid: ValueId) -> Option<Vec<i64>> {
    if !graph.is_constant_initializer(vid) {
        return None;
    }
    let weight = graph.initializers().get(&vid)?;
    let bytes = ctx.initializer_bytes(weight)?;
    let expected = nxrt_ir::checked_numel(weight.dims())?;
    match weight.dtype() {
        DataType::Int64 => {
            if bytes.len() != expected.checked_mul(8)? {
                return None;
            }
            Some(
                bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
            )
        }
        DataType::Int32 => {
            if bytes.len() != expected.checked_mul(4)? {
                return None;
            }
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                    .collect(),
            )
        }
        _ => None,
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Pass 1: CpuBlockQuantizedBiasFusion
// ═════════════════════════════════════════════════════════════════════════════

pub struct CpuBlockQuantizedBiasFusion;

impl OptimizationPass for CpuBlockQuantizedBiasFusion {
    fn name(&self) -> &str {
        "CpuBlockQuantizedBiasFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let protected = collect_protected_values(graph);
        let add_ids: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, n)| {
                (n.is_default_domain()
                    && n.op_type == "Add"
                    && n.overload.is_empty()
                    && n.attributes.is_empty()
                    && n.inputs().len() == 2
                    && n.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut changed = false;
        for add_id in add_ids {
            let Some(add_node) = graph.try_node(add_id) else {
                continue;
            };
            let (Some(in0), Some(in1), Some(add_out)) = (
                add_node.inputs()[0],
                add_node.inputs()[1],
                add_node.outputs()[0],
            ) else {
                continue;
            };
            if in0 == in1 {
                continue;
            }

            let mut matched = None;
            for (proj_out, bias_cand) in [(in0, in1), (in1, in0)] {
                if !is_private_single_consumer(graph, proj_out, add_id, &protected) {
                    continue;
                }
                let Some(bqmm_id) = graph.value(proj_out).producer() else {
                    continue;
                };
                let Some(bqmm) = ParsedFp32Bqmm::parse_bank(graph, bqmm_id) else {
                    continue;
                };
                // Folding Add into BlockQuantizedMatMul eliminates the intermediate
                // narrowing boundary on `proj_out` for Float16/BFloat16; fail closed on non-F32.
                if bqmm.x_dtype != DataType::Float32
                    || bqmm.bias.is_some()
                    || graph.value(add_out).dtype() != bqmm.x_dtype
                    || !is_valid_const_bias(graph, bias_cand, bqmm.x_dtype, bqmm.n)
                {
                    continue;
                }
                matched = Some((bqmm, bias_cand));
                break;
            }

            let Some((bqmm, bias_val)) = matched else {
                continue;
            };

            let mut updated = graph.node(bqmm.node_id).clone();
            updated.set_inputs(vec![Some(bqmm.x), Some(bqmm.w), Some(bias_val)]);
            updated.set_outputs(vec![Some(add_out)]);
            if bqmm.arithmetic == ActivationArithmetic::Float32 {
                stamp_canonical_fp32_attrs(&mut updated.attributes, bqmm.stream_decoded_rows);
            }
            graph.replace_node(bqmm.node_id, updated);
            graph.remove_node(add_id);
            graph.gc_value_if_orphan(bqmm.y);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Pass 2: CpuBlockQuantizedShortConvFusion
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Default)]
pub struct CpuBlockQuantizedShortConvFusion {
    boundary: Option<nxrt_ir::graph_rewrite::FusionBoundary>,
}

struct ShortConvSplitMatch {
    pieces: [ValueId; 3],
    split_nodes: Vec<NodeId>,
    init_operands: Vec<ValueId>,
}

fn is_transpose_021(node: &Node) -> bool {
    node.is_default_domain()
        && node.op_type == "Transpose"
        && node.overload.is_empty()
        && node.inputs().len() == 1
        && node.outputs().len() == 1
        && node
            .attr("perm")
            .and_then(Attribute::as_ints)
            .is_some_and(|p| p == [0, 2, 1])
}

/// Match `bcx_out` (`[B, S, 3*H]`) decomposed along axis `2` (`-1`) into three
/// contiguous `[B, S, H]` pieces via either 3 `Slice` nodes or 1 `Split` node.
fn match_bcx_three_way_split(
    graph: &Graph,
    ctx: &PassContext,
    bcx_out: ValueId,
    h: usize,
    protected: &HashSet<ValueId>,
) -> Option<ShortConvSplitMatch> {
    if protected.contains(&bcx_out) {
        return None;
    }
    let consumers = graph.consumers(bcx_out);
    let h_i64 = i64::try_from(h).ok()?;
    let three_h_i64 = h_i64.checked_mul(3)?;

    if consumers.len() == 1 {
        let split_id = consumers[0];
        let split = graph.try_node(split_id)?;
        if !split.is_default_domain()
            || split.op_type != "Split"
            || !split.overload.is_empty()
            || split.outputs().len() != 3
            || split.inputs().first().copied().flatten() != Some(bcx_out)
        {
            return None;
        }
        let axis = split.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
        if axis != 2 && axis != -1 {
            return None;
        }
        let mut init_operands = Vec::new();
        if let Some(Some(split_in)) = split.inputs().get(1) {
            let widths = read_const_ints(graph, ctx, *split_in)?;
            if widths.as_slice() != [h_i64, h_i64, h_i64] {
                return None;
            }
            init_operands.push(*split_in);
        } else if let Some(widths) = split.attr("split").and_then(Attribute::as_ints)
            && widths != [h_i64, h_i64, h_i64]
        {
            return None;
        }
        let p0 = split.outputs()[0]?;
        let p1 = split.outputs()[1]?;
        let p2 = split.outputs()[2]?;
        return Some(ShortConvSplitMatch {
            pieces: [p0, p1, p2],
            split_nodes: vec![split_id],
            init_operands,
        });
    }

    if consumers.len() == 3 {
        let mut ordered = [None; 3];
        let mut init_operands = Vec::new();
        for &slice_id in &consumers {
            let slice = graph.try_node(slice_id)?;
            if !slice.is_default_domain()
                || slice.op_type != "Slice"
                || !slice.overload.is_empty()
                || slice.outputs().len() != 1
                || slice.inputs().first().copied().flatten() != Some(bcx_out)
            {
                return None;
            }
            let out_val = slice.outputs()[0]?;
            let (start, end, axis, step) = if slice.inputs().len() >= 3 {
                let starts_id = slice.inputs()[1]?;
                let ends_id = slice.inputs()[2]?;
                let starts = read_const_ints(graph, ctx, starts_id)?;
                let ends = read_const_ints(graph, ctx, ends_id)?;
                if starts.len() != 1 || ends.len() != 1 {
                    return None;
                }
                init_operands.push(starts_id);
                init_operands.push(ends_id);
                let axis = if let Some(Some(axes_id)) = slice.inputs().get(3) {
                    let axes = read_const_ints(graph, ctx, *axes_id)?;
                    if axes.len() != 1 {
                        return None;
                    }
                    init_operands.push(*axes_id);
                    axes[0]
                } else {
                    0
                };
                let step = if let Some(Some(steps_id)) = slice.inputs().get(4) {
                    let steps = read_const_ints(graph, ctx, *steps_id)?;
                    if steps.len() != 1 {
                        return None;
                    }
                    init_operands.push(*steps_id);
                    steps[0]
                } else {
                    1
                };
                (starts[0], ends[0], axis, step)
            } else {
                let starts = slice.attr("starts")?.as_ints()?;
                let ends = slice.attr("ends")?.as_ints()?;
                let axes = slice
                    .attr("axes")
                    .and_then(Attribute::as_ints)
                    .unwrap_or(&[0]);
                if starts.len() != 1 || ends.len() != 1 || axes.len() != 1 {
                    return None;
                }
                (starts[0], ends[0], axes[0], 1)
            };

            if (axis != 2 && axis != -1) || step != 1 {
                return None;
            }
            let norm_start = if start < 0 {
                three_h_i64 + start
            } else {
                start
            };
            let norm_end = if end < 0 {
                three_h_i64 + end
            } else {
                end.min(three_h_i64)
            };
            let slot = if norm_start == 0 && norm_end == h_i64 {
                0
            } else if norm_start == h_i64 && norm_end == 2 * h_i64 {
                1
            } else if norm_start == 2 * h_i64 && norm_end == three_h_i64 {
                2
            } else {
                return None;
            };
            if ordered[slot].is_some() {
                return None;
            }
            ordered[slot] = Some(out_val);
        }
        return Some(ShortConvSplitMatch {
            pieces: [ordered[0]?, ordered[1]?, ordered[2]?],
            split_nodes: consumers,
            init_operands,
        });
    }

    None
}

impl OptimizationPass for CpuBlockQuantizedShortConvFusion {
    fn name(&self) -> &str {
        "CpuBlockQuantizedShortConvFusion"
    }

    fn set_fusion_boundary(&mut self, boundary: nxrt_ir::graph_rewrite::FusionBoundary) {
        self.boundary = Some(boundary);
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let protected = collect_protected_values(graph);
        let conv_ids: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, n)| {
                ((n.is_default_domain() || n.domain() == MICROSOFT_DOMAIN)
                    && n.op_type == "CausalConvWithState"
                    && n.overload.is_empty())
                .then_some(id)
            })
            .collect();

        let mut changed = false;
        for conv_id in conv_ids {
            let Some(conv_node) = graph.try_node(conv_id).cloned() else {
                continue;
            };
            if conv_node
                .attr("ndim")
                .and_then(Attribute::as_int)
                .unwrap_or(1)
                != 1
            {
                continue;
            }
            let Some(conv_opset) = graph.effective_opset(&conv_node) else {
                continue;
            };
            let Ok(dil) = Dilation::parse(&conv_node, conv_opset) else {
                continue;
            };
            let conv_act_bytes: Vec<u8> =
                match conv_node.attr("activation").and_then(Attribute::as_str) {
                    None | Some("none") => b"none".to_vec(),
                    Some("silu") => b"silu".to_vec(),
                    Some("swish") => b"swish".to_vec(),
                    Some(_) => continue,
                };
            if !(2..=4).contains(&conv_node.inputs().len())
                || !(1..=2).contains(&conv_node.outputs().len())
            {
                continue;
            }
            let (Some(bx_t), Some(conv_w_in), Some(conv_raw_out)) = (
                conv_node.inputs()[0],
                conv_node.inputs()[1],
                conv_node.outputs()[0],
            ) else {
                continue;
            };
            let b_conv = conv_node.inputs().get(2).copied().flatten();
            let past_state = conv_node.inputs().get(3).copied().flatten();
            let present_state = conv_node.outputs().get(1).copied().flatten();

            // Pre-transpose: bx_t = Transpose(bx, perm=[0, 2, 1])
            if !is_private_single_consumer(graph, bx_t, conv_id, &protected) {
                continue;
            }
            let Some(pre_tr_id) = graph.value(bx_t).producer() else {
                continue;
            };
            let Some(pre_tr) = graph.try_node(pre_tr_id) else {
                continue;
            };
            if !is_transpose_021(pre_tr) {
                continue;
            }
            let Some(bx) = pre_tr.inputs()[0] else {
                continue;
            };

            // Pre-gate Mul: bx = Mul(piece_a, piece_b)
            if !is_private_single_consumer(graph, bx, pre_tr_id, &protected) {
                continue;
            }
            let Some(pre_mul_id) = graph.value(bx).producer() else {
                continue;
            };
            let Some(pre_mul) = graph.try_node(pre_mul_id) else {
                continue;
            };
            if !pre_mul.is_default_domain()
                || pre_mul.op_type != "Mul"
                || !pre_mul.overload.is_empty()
                || !pre_mul.attributes.is_empty()
                || pre_mul.inputs().len() != 2
            {
                continue;
            }
            let (Some(mul_a), Some(mul_b)) = (pre_mul.inputs()[0], pre_mul.inputs()[1]) else {
                continue;
            };
            if mul_a == mul_b {
                continue;
            }

            // Post-transpose: conv_out = Transpose(conv_raw_out, perm=[0, 2, 1])
            let conv_raw_consumers = graph.consumers(conv_raw_out);
            if protected.contains(&conv_raw_out) || conv_raw_consumers.len() != 1 {
                continue;
            }
            let post_tr_id = conv_raw_consumers[0];
            let Some(post_tr) = graph.try_node(post_tr_id) else {
                continue;
            };
            if !is_transpose_021(post_tr) {
                continue;
            }
            let Some(conv_out) = post_tr.outputs()[0] else {
                continue;
            };

            // Post-gate Mul: gated = Mul(c_piece, conv_out) | Mul(conv_out, c_piece)
            let conv_out_consumers = graph.consumers(conv_out);
            if protected.contains(&conv_out) || conv_out_consumers.len() != 1 {
                continue;
            }
            let post_mul_id = conv_out_consumers[0];
            let Some(post_mul) = graph.try_node(post_mul_id) else {
                continue;
            };
            if !post_mul.is_default_domain()
                || post_mul.op_type != "Mul"
                || !post_mul.overload.is_empty()
                || !post_mul.attributes.is_empty()
                || post_mul.inputs().len() != 2
                || post_mul.outputs().len() != 1
            {
                continue;
            }
            let (Some(pm0), Some(pm1), Some(gated)) = (
                post_mul.inputs()[0],
                post_mul.inputs()[1],
                post_mul.outputs()[0],
            ) else {
                continue;
            };
            let c_cand = if pm0 == conv_out {
                pm1
            } else if pm1 == conv_out {
                pm0
            } else {
                continue;
            };

            // Identify bcx_out upstream of mul_a ("Slice" or "Split")
            let Some(slice_or_split_id) = graph.value(mul_a).producer() else {
                continue;
            };
            let Some(bcx_out) = graph
                .try_node(slice_or_split_id)
                .and_then(|n| n.inputs().first().copied().flatten())
            else {
                continue;
            };
            let Some(in_proj_id) = graph.value(bcx_out).producer() else {
                continue;
            };
            let Some(in_proj) = ParsedFp32Bqmm::parse_bank(graph, in_proj_id) else {
                continue;
            };
            // ShortConv eliminates intermediate rounding boundaries across `[B|C|X]`,
            // gating Muls, and CausalConvWithState; fail closed on Float16/BFloat16.
            if in_proj.x_dtype != DataType::Float32
                || in_proj.n % 3 != 0
                || graph.value(in_proj.x).rank() != Some(3)
            {
                continue;
            }
            let h = in_proj.n / 3;
            if h == 0 {
                continue;
            }

            let Some(split_match) = match_bcx_three_way_split(graph, ctx, bcx_out, h, &protected)
            else {
                continue;
            };
            let pieces = split_match.pieces;
            let Some(p0) = pieces.iter().position(|&p| p == mul_a) else {
                continue;
            };
            let Some(p1) = pieces.iter().position(|&p| p == mul_b) else {
                continue;
            };
            let Some(p2) = pieces.iter().position(|&p| p == c_cand) else {
                continue;
            };
            if p0 == p1 || p0 == p2 || p1 == p2 {
                continue;
            }
            if !is_private_single_consumer(graph, pieces[p0], pre_mul_id, &protected)
                || !is_private_single_consumer(graph, pieces[p1], pre_mul_id, &protected)
                || !is_private_single_consumer(graph, pieces[p2], post_mul_id, &protected)
            {
                continue;
            }

            // Inspect conv_w_in ([H, 1, K_conv]), optionally peeling a private
            // Reshape(raw_w [H, K_conv], shape_init) emitted by CausalDepthwiseConv.
            let Some(w_shape_3d) = graph.value(conv_w_in).tensor_shape() else {
                continue;
            };
            if graph.value(conv_w_in).dtype() != in_proj.x_dtype || w_shape_3d.len() != 3 {
                continue;
            }
            let (Some(w_c), Some(1), Some(conv_kernel)) = (
                w_shape_3d[0].as_static(),
                w_shape_3d[1].as_static(),
                w_shape_3d[2].as_static(),
            ) else {
                continue;
            };
            if w_c != h || conv_kernel == 0 || dil.history_usize(conv_kernel).is_err() {
                continue;
            }

            let mut actual_conv_w = conv_w_in;
            let mut peeled_reshape: Option<(NodeId, Option<ValueId>)> = None;
            if is_private_single_consumer(graph, conv_w_in, conv_id, &protected)
                && let Some(reshape_id) = graph.value(conv_w_in).producer()
                && let Some(reshape_node) = graph.try_node(reshape_id)
                && reshape_node.is_default_domain()
                && reshape_node.op_type == "Reshape"
                && reshape_node.overload.is_empty()
                && reshape_node.inputs().len() == 2
                && let Some(raw_w) = reshape_node.inputs()[0]
                && graph.value(raw_w).dtype() == in_proj.x_dtype
                && graph.value(raw_w).tensor_shape().is_some_and(|s| {
                    s.as_slice() == [Dim::Static(h), Dim::Static(conv_kernel)]
                        || s.as_slice()
                            == [Dim::Static(h), Dim::Static(1), Dim::Static(conv_kernel)]
                })
            {
                actual_conv_w = raw_w;
                peeled_reshape = Some((reshape_id, reshape_node.inputs()[1]));
            }

            if let Some(bc) = b_conv {
                let info = graph.value(bc);
                if info.dtype() != in_proj.x_dtype
                    || !info
                        .tensor_shape()
                        .is_some_and(|s| s.as_slice() == [Dim::Static(h)])
                {
                    continue;
                }
            }
            if let Some(ps) = past_state
                && graph.value(ps).dtype() != in_proj.x_dtype
            {
                continue;
            }

            // Optional downstream packed out_proj fold (`gated -> BlockQuantizedMatMul`)
            let mut folded_out_proj: Option<ParsedFp32Bqmm> = None;
            if !protected.contains(&gated) {
                let gated_consumers = graph.consumers(gated);
                if gated_consumers.len() == 1 {
                    let cand_id = gated_consumers[0];
                    if let Some(out_proj) = ParsedFp32Bqmm::parse_bank(graph, cand_id)
                        && out_proj.x == gated
                        && out_proj.k == h
                        && out_proj.x_dtype == in_proj.x_dtype
                    {
                        folded_out_proj = Some(out_proj);
                    }
                }
            }

            let (has_out_proj, n_out, final_out, formats, stream_rows, w_out, b_out) =
                if let Some(ref out_p) = folded_out_proj {
                    (
                        1i64,
                        out_p.n,
                        out_p.y,
                        vec![in_proj.format_bytes.clone(), out_p.format_bytes.clone()],
                        in_proj.stream_decoded_rows && out_p.stream_decoded_rows,
                        Some(out_p.w),
                        out_p.bias,
                    )
                } else {
                    (
                        0i64,
                        h,
                        gated,
                        vec![in_proj.format_bytes.clone()],
                        in_proj.stream_decoded_rows,
                        None,
                        None,
                    )
                };

            let mut outputs = vec![Some(final_out)];
            if let Some(pres) = present_state {
                outputs.push(Some(pres));
            }

            let mut fused = Node::new_with_output_slots(
                NodeId(0),
                OP_SHORTCONV,
                vec![
                    Some(in_proj.x),
                    Some(in_proj.w),
                    Some(actual_conv_w),
                    past_state,
                    w_out,
                    in_proj.bias,
                    b_conv,
                    b_out,
                ],
                outputs,
            );
            fused.set_domain(RUNTIME_DOMAIN);
            fused.version = Some(1);
            fused
                .attributes
                .insert("K".to_string(), Attribute::Int(in_proj.k as i64));
            fused
                .attributes
                .insert("H".to_string(), Attribute::Int(h as i64));
            fused
                .attributes
                .insert("N_out".to_string(), Attribute::Int(n_out as i64));
            fused.attributes.insert(
                "conv_kernel".to_string(),
                Attribute::Int(conv_kernel as i64),
            );
            fused
                .attributes
                .insert("has_out_proj".to_string(), Attribute::Int(has_out_proj));
            fused.attributes.insert(
                "piece_order".to_string(),
                Attribute::Ints(vec![p0 as i64, p1 as i64, p2 as i64]),
            );
            fused
                .attributes
                .insert("dilation".to_string(), Attribute::Int(dil.value()));
            fused.attributes.insert(
                "conv_activation".to_string(),
                Attribute::String(conv_act_bytes),
            );
            fused
                .attributes
                .insert("formats".to_string(), Attribute::Strings(formats));
            let mut banks = vec![in_proj.arithmetic];
            banks.extend(folded_out_proj.as_ref().map(|out_p| out_p.arithmetic));
            stamp_fused_bank_arithmetics(&mut fused.attributes, &banks, stream_rows);

            // An independently placed projection must stay visible, but
            // the private gates, layout changes and convolution still fuse.
            let separate = self.boundary.as_ref().is_some_and(|keep| {
                keep(graph, graph.node(in_proj_id), &fused)
                    || folded_out_proj
                        .as_ref()
                        .is_some_and(|out| keep(graph, graph.node(out.node_id), &fused))
            });
            if separate {
                fused.op_type = OP_GATED.into();
                fused.set_inputs(vec![Some(bcx_out), Some(actual_conv_w), b_conv, past_state]);
                fused.set_outputs(
                    std::iter::once(Some(gated))
                        .chain(present_state.map(Some))
                        .collect(),
                );
                fused.attributes.retain(|key, _| {
                    matches!(
                        key.as_str(),
                        "H" | "conv_kernel" | "piece_order" | "dilation" | "conv_activation"
                    )
                });
            }
            graph.insert_node(fused);
            if !separate && let Some(ref out_p) = folded_out_proj {
                graph.remove_node(out_p.node_id);
            }
            graph.remove_node(post_mul_id);
            graph.remove_node(post_tr_id);
            graph.remove_node(conv_id);
            if let Some((reshape_id, _)) = peeled_reshape {
                graph.remove_node(reshape_id);
            }
            graph.remove_node(pre_tr_id);
            graph.remove_node(pre_mul_id);
            for sid in &split_match.split_nodes {
                graph.remove_node(*sid);
            }
            if !separate {
                graph.remove_node(in_proj.node_id);
            }

            if !separate && folded_out_proj.is_some() {
                graph.gc_value_if_orphan(gated);
            }
            graph.gc_value_if_orphan(conv_out);
            graph.gc_value_if_orphan(conv_raw_out);
            if peeled_reshape.is_some() {
                graph.gc_value_if_orphan(conv_w_in);
            }
            graph.gc_value_if_orphan(bx_t);
            graph.gc_value_if_orphan(bx);
            for piece in pieces {
                graph.gc_value_if_orphan(piece);
            }
            graph.gc_value_if_orphan(bcx_out);
            for init_val in split_match.init_operands {
                cleanup_orphan_initializer(graph, init_val, &protected);
            }
            if let Some((_, Some(shape_init))) = peeled_reshape {
                cleanup_orphan_initializer(graph, shape_init, &protected);
            }
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Pass 3: CpuBlockQuantizedSwiGluFusion
// ═════════════════════════════════════════════════════════════════════════════

pub struct CpuBlockQuantizedSwiGluFusion;

impl OptimizationPass for CpuBlockQuantizedSwiGluFusion {
    fn name(&self) -> &str {
        "CpuBlockQuantizedSwiGluFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let protected = collect_protected_values(graph);
        let mul_ids: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, n)| {
                (n.is_default_domain()
                    && n.op_type == "Mul"
                    && n.overload.is_empty()
                    && n.attributes.is_empty()
                    && n.inputs().len() == 2
                    && n.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut changed = false;
        for mul_id in mul_ids {
            let Some(mul_node) = graph.try_node(mul_id) else {
                continue;
            };
            let (Some(in0), Some(in1), Some(mul_out)) = (
                mul_node.inputs()[0],
                mul_node.inputs()[1],
                mul_node.outputs()[0],
            ) else {
                continue;
            };
            if in0 == in1 {
                continue;
            }

            let mut matched = None;
            for (act_out, up_out) in [(in0, in1), (in1, in0)] {
                if !is_private_single_consumer(graph, act_out, mul_id, &protected)
                    || !is_private_single_consumer(graph, up_out, mul_id, &protected)
                {
                    continue;
                }
                let Some(act_id) = graph.value(act_out).producer() else {
                    continue;
                };
                let Some(act_node) = graph.try_node(act_id) else {
                    continue;
                };
                if !is_silu_activation_node(act_node) {
                    continue;
                }
                let Some(gate_out) = act_node.inputs()[0] else {
                    continue;
                };
                if !is_private_single_consumer(graph, gate_out, act_id, &protected) {
                    continue;
                }
                let (Some(gate_id), Some(up_id)) = (
                    graph.value(gate_out).producer(),
                    graph.value(up_out).producer(),
                ) else {
                    continue;
                };
                if gate_id == up_id {
                    continue;
                }
                let (Some(gate), Some(up)) = (
                    ParsedFp32Bqmm::parse_bank(graph, gate_id),
                    ParsedFp32Bqmm::parse_bank(graph, up_id),
                ) else {
                    continue;
                };
                // Fused SwiGLU computes gate/up + SiLU + product (+ optional down) in F32,
                // which would delete observable Float16/BFloat16 intermediate rounding boundaries.
                if gate.x_dtype == DataType::Float32
                    && gate.x == up.x
                    && gate.k == up.k
                    && gate.n == up.n
                    && gate.x_dtype == up.x_dtype
                    && graph.value(mul_out).dtype() == gate.x_dtype
                {
                    matched = Some((gate, up, act_id, act_out));
                    break;
                }
            }

            let Some((gate, up, act_id, act_out)) = matched else {
                continue;
            };

            let mut folded_down: Option<ParsedFp32Bqmm> = None;
            if !protected.contains(&mul_out) {
                let consumers = graph.consumers(mul_out);
                if consumers.len() == 1 {
                    let cand_id = consumers[0];
                    if let Some(down) = ParsedFp32Bqmm::parse_bank(graph, cand_id)
                        && down.x == mul_out
                        && down.k == gate.n
                        && down.x_dtype == gate.x_dtype
                    {
                        folded_down = Some(down);
                    }
                }
            }

            let (has_down, n_out, final_out, formats, stream_rows, w_down, b_down) =
                if let Some(ref down) = folded_down {
                    (
                        1i64,
                        down.n,
                        down.y,
                        vec![
                            gate.format_bytes.clone(),
                            up.format_bytes.clone(),
                            down.format_bytes.clone(),
                        ],
                        gate.stream_decoded_rows
                            && up.stream_decoded_rows
                            && down.stream_decoded_rows,
                        Some(down.w),
                        down.bias,
                    )
                } else {
                    (
                        0i64,
                        gate.n,
                        mul_out,
                        vec![gate.format_bytes.clone(), up.format_bytes.clone()],
                        gate.stream_decoded_rows && up.stream_decoded_rows,
                        None,
                        None,
                    )
                };

            let mut fused = Node::new_with_output_slots(
                NodeId(0),
                OP_SWIGLU,
                vec![
                    Some(gate.x),
                    Some(gate.w),
                    Some(up.w),
                    w_down,
                    gate.bias,
                    up.bias,
                    b_down,
                ],
                vec![Some(final_out)],
            );
            fused.set_domain(RUNTIME_DOMAIN);
            fused.version = Some(1);
            fused
                .attributes
                .insert("K".to_string(), Attribute::Int(gate.k as i64));
            fused
                .attributes
                .insert("N_ff".to_string(), Attribute::Int(gate.n as i64));
            fused
                .attributes
                .insert("N".to_string(), Attribute::Int(n_out as i64));
            fused
                .attributes
                .insert("has_down".to_string(), Attribute::Int(has_down));
            fused
                .attributes
                .insert("formats".to_string(), Attribute::Strings(formats));
            let mut banks = vec![gate.arithmetic, up.arithmetic];
            banks.extend(folded_down.as_ref().map(|down| down.arithmetic));
            stamp_fused_bank_arithmetics(&mut fused.attributes, &banks, stream_rows);

            graph.insert_node(fused);
            if let Some(ref down) = folded_down {
                graph.remove_node(down.node_id);
            }
            graph.remove_node(mul_id);
            graph.remove_node(act_id);
            graph.remove_node(gate.node_id);
            graph.remove_node(up.node_id);

            if folded_down.is_some() {
                graph.gc_value_if_orphan(mul_out);
            }
            graph.gc_value_if_orphan(act_out);
            graph.gc_value_if_orphan(gate.y);
            graph.gc_value_if_orphan(up.y);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Pass 4: CpuBlockQuantizedSiblingFusion
// ═════════════════════════════════════════════════════════════════════════════

pub struct CpuBlockQuantizedSiblingFusion;

fn balanced_bank_chunks(total: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < total {
        let rem = total - start;
        let len = if rem <= MAX_MULTI_BANKS {
            rem
        } else if rem == MAX_MULTI_BANKS + 1 {
            // Avoid leaving a trailing singleton bank (`8 + 1` -> `7 + 2`).
            MAX_MULTI_BANKS - 1
        } else {
            MAX_MULTI_BANKS
        };
        if len >= 2 {
            ranges.push((start, start + len));
        }
        start += len;
    }
    ranges
}

impl OptimizationPass for CpuBlockQuantizedSiblingFusion {
    fn name(&self) -> &str {
        "CpuBlockQuantizedSiblingFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let excluded = collect_overlay_or_captured_values(graph);
        let mut groups: Vec<((ValueId, usize, DataType), Vec<ParsedFp32Bqmm>)> = Vec::new();
        let mut group_idx: HashMap<(ValueId, usize, DataType), usize> = HashMap::new();

        for (node_id, _) in graph.nodes().iter() {
            let Some(bqmm) = ParsedFp32Bqmm::parse_bank(graph, node_id) else {
                continue;
            };
            // Non-streamed standalone `BlockQuantizedMatMul` expands into cached
            // dense `f32` (`WeightCache`) and runs `x86_sgemm` for `rows > 1`,
            // whose sequential K-reduction differs by 1 ULP on `Float16`/`BFloat16`
            // from streamed packed projection. Admit non-F32 siblings only when
            // streamed (`_nxrt_stream_decoded_rows == 1`), where standalone and
            // fused share the identical `fused_fp32` accumulator order.
            if bqmm.x_dtype != DataType::Float32 && !bqmm.stream_decoded_rows {
                continue;
            }
            if excluded.contains(&bqmm.y) {
                continue;
            }
            let key = (bqmm.x, bqmm.k, bqmm.x_dtype);
            if let Some(&idx) = group_idx.get(&key) {
                groups[idx].1.push(bqmm);
            } else {
                group_idx.insert(key, groups.len());
                groups.push((key, vec![bqmm]));
            }
        }

        let mut changed = false;
        for ((x, k, _), siblings) in groups {
            if siblings.len() < 2 {
                continue;
            }
            for (start, end) in balanced_bank_chunks(siblings.len()) {
                let slice = &siblings[start..end];
                let num_banks = slice.len();
                let mut inputs = Vec::with_capacity(1 + 2 * num_banks);
                inputs.push(Some(x));
                let mut outputs = Vec::with_capacity(num_banks);
                let mut ns = Vec::with_capacity(num_banks);
                let mut formats = Vec::with_capacity(num_banks);
                let mut arithmetics = Vec::with_capacity(num_banks);
                let mut all_stream = true;

                for bank in slice {
                    inputs.push(Some(bank.w));
                    inputs.push(bank.bias);
                    outputs.push(Some(bank.y));
                    ns.push(bank.n as i64);
                    formats.push(bank.format_bytes.clone());
                    arithmetics.push(bank.arithmetic);
                    all_stream &= bank.stream_decoded_rows;
                }

                let mut fused = Node::new_with_output_slots(NodeId(0), OP_MULTI, inputs, outputs);
                fused.set_domain(RUNTIME_DOMAIN);
                fused.version = Some(1);
                fused
                    .attributes
                    .insert("K".to_string(), Attribute::Int(k as i64));
                fused
                    .attributes
                    .insert("ns".to_string(), Attribute::Ints(ns));
                fused
                    .attributes
                    .insert("formats".to_string(), Attribute::Strings(formats));
                stamp_fused_bank_arithmetics(&mut fused.attributes, &arithmetics, all_stream);

                graph.insert_node(fused);
                for bank in slice {
                    graph.remove_node(bank.node_id);
                }
                changed = true;
            }
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Pass 5: CpuBlockQuantizedEpilogueFusion
// ═════════════════════════════════════════════════════════════════════════════

pub struct CpuBlockQuantizedEpilogueFusion;

fn match_activation_epilogue(
    graph: &Graph,
    act_node: &Node,
    bqmm: &ParsedFp32Bqmm,
) -> Option<(&'static [u8], Option<ValueId>)> {
    if !act_node.overload.is_empty() || act_node.outputs().len() != 1 {
        return None;
    }
    if act_node.inputs().first().copied().flatten() != Some(bqmm.y) {
        return None;
    }

    if is_silu_activation_node(act_node) {
        return Some((b"silu", None));
    }

    if act_node.is_default_domain() && act_node.op_type == "Gelu" && act_node.inputs().len() == 1 {
        for key in act_node.attributes.keys() {
            if key != "approximate" {
                return None;
            }
        }
        return match act_node.attr("approximate").and_then(Attribute::as_str) {
            None | Some("none") => Some((b"gelu_erf", None)),
            Some("tanh") => Some((b"gelu_tanh", None)),
            Some(_) => None,
        };
    }

    if act_node.domain() == MICROSOFT_DOMAIN && act_node.attributes.is_empty() {
        match act_node.op_type.as_str() {
            "Gelu" if act_node.inputs().len() == 1 => return Some((b"gelu_erf", None)),
            "FastGelu" if act_node.inputs().len() == 1 => return Some((b"gelu_tanh", None)),
            "FastGelu" if act_node.inputs().len() == 2 => match act_node.inputs()[1] {
                None => return Some((b"gelu_tanh", None)),
                Some(bias)
                    if bqmm.bias.is_none()
                        && is_valid_const_bias(graph, bias, bqmm.x_dtype, bqmm.n) =>
                {
                    return Some((b"gelu_tanh", Some(bias)));
                }
                Some(_) => return None,
            },
            "BiasGelu" if act_node.inputs().len() == 2 && bqmm.bias.is_none() => {
                let bias = act_node.inputs()[1]?;
                if is_valid_const_bias(graph, bias, bqmm.x_dtype, bqmm.n) {
                    return Some((b"gelu_erf", Some(bias)));
                }
            }
            _ => {}
        }
    }

    None
}

impl OptimizationPass for CpuBlockQuantizedEpilogueFusion {
    fn name(&self) -> &str {
        "CpuBlockQuantizedEpilogueFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let protected = collect_protected_values(graph);
        let bqmm_ids: Vec<NodeId> = graph.nodes().keys().collect();

        let mut changed = false;
        for bqmm_id in bqmm_ids {
            let Some(bqmm) = ParsedFp32Bqmm::parse(graph, bqmm_id) else {
                continue;
            };
            // Folding a trailing activation/BiasGelu epilogue deletes the intermediate
            // narrowing boundary on `bqmm.y` for Float16/BFloat16; fail closed on non-F32.
            if bqmm.x_dtype != DataType::Float32 || protected.contains(&bqmm.y) {
                continue;
            }
            let consumers = graph.consumers(bqmm.y);
            if consumers.len() != 1 {
                continue;
            }
            let act_id = consumers[0];
            let Some(act_node) = graph.try_node(act_id) else {
                continue;
            };
            let Some((epilogue, extra_bias)) = match_activation_epilogue(graph, act_node, &bqmm)
            else {
                continue;
            };
            let Some(act_out) = act_node.outputs()[0] else {
                continue;
            };
            if graph.value(act_out).dtype() != bqmm.x_dtype {
                continue;
            }

            let mut updated = graph.node(bqmm.node_id).clone();
            let final_bias = bqmm.bias.or(extra_bias);
            updated.set_inputs(if let Some(b) = final_bias {
                vec![Some(bqmm.x), Some(bqmm.w), Some(b)]
            } else {
                vec![Some(bqmm.x), Some(bqmm.w)]
            });
            updated.set_outputs(vec![Some(act_out)]);
            updated
                .attributes
                .insert("epilogue".to_string(), Attribute::String(epilogue.to_vec()));
            stamp_canonical_fp32_attrs(&mut updated.attributes, bqmm.stream_decoded_rows);

            graph.replace_node(bqmm.node_id, updated);
            graph.remove_node(act_id);
            graph.gc_value_if_orphan(bqmm.y);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{TensorData, WeightRef, static_shape};

    fn add_packed_init(graph: &mut Graph, n: usize, k: usize, fmt: &[u8]) -> ValueId {
        let parsed = BlockFormat::parse_projection(std::str::from_utf8(fmt).unwrap()).unwrap();
        let (block_elems, block_bytes) = (parsed.qk(), parsed.block_bytes());
        assert!(
            k > 0 && k.is_multiple_of(block_elems),
            "test packed init K={k} must be a positive multiple of block_elems={block_elems}"
        );
        let blocks = k / block_elems;
        let shape = [n, blocks, block_bytes];
        let vid = graph.create_value(DataType::Uint8, static_shape(shape));
        graph.set_initializer(
            vid,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Uint8,
                shape.to_vec(),
                vec![0u8; n * blocks * block_bytes],
            ))),
        );
        vid
    }

    fn add_f32_init(graph: &mut Graph, shape: &[usize]) -> ValueId {
        let elems: usize = shape.iter().product();
        let vid = graph.create_value(
            DataType::Float32,
            shape.iter().copied().map(Dim::Static).collect(),
        );
        graph.set_initializer(
            vid,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Float32,
                shape.to_vec(),
                vec![0u8; elems * 4],
            ))),
        );
        vid
    }

    fn add_i64_init(graph: &mut Graph, vals: &[i64]) -> ValueId {
        let vid = graph.create_value(DataType::Int64, static_shape([vals.len()]));
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        graph.set_initializer(
            vid,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![vals.len()],
                bytes,
            ))),
        );
        vid
    }

    fn emit_bqmm(
        graph: &mut Graph,
        x: ValueId,
        w: ValueId,
        k: usize,
        n: usize,
        fmt: &[u8],
        arith: Option<&[u8]>,
        out_shape: Vec<Dim>,
    ) -> ValueId {
        let y = graph.create_value(DataType::Float32, out_shape);
        let mut node = Node::new(
            NodeId(0),
            "BlockQuantizedMatMul",
            vec![Some(x), Some(w)],
            vec![y],
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes
            .insert("K".to_string(), Attribute::Int(k as i64));
        node.attributes
            .insert("N".to_string(), Attribute::Int(n as i64));
        node.attributes
            .insert("format".to_string(), Attribute::String(fmt.to_vec()));
        if let Some(a) = arith {
            node.attributes.insert(
                ACTIVATION_ARITHMETIC_ATTR.to_string(),
                Attribute::String(a.to_vec()),
            );
            let layout = ActivationArithmetic::parse(std::str::from_utf8(a).unwrap())
                .map_or(BLOCK_LAYOUT_VERSION, ActivationArithmetic::layout_version);
            node.attributes.insert(
                BLOCK_LAYOUT_VERSION_ATTR.to_string(),
                Attribute::Int(layout),
            );
        }
        graph.insert_node(node);
        y
    }

    #[test]
    fn bias_and_gelu_erf_fuse_for_connector_and_skip_graph_input_bias() {
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, static_shape([2, 32]));
        graph.add_input(x);
        let w = add_packed_init(&mut graph, 16, 32, b"gguf:q8_0");
        let const_bias = add_f32_init(&mut graph, &[16]);
        let y0 = emit_bqmm(
            &mut graph,
            x,
            w,
            32,
            16,
            b"gguf:q8_0",
            None,
            static_shape([2, 16]),
        );
        let y_bias = graph.create_value(DataType::Float32, static_shape([2, 16]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(y0), Some(const_bias)],
            vec![y_bias],
        ));
        let y_gelu = graph.create_value(DataType::Float32, static_shape([2, 16]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Gelu",
            vec![Some(y_bias)],
            vec![y_gelu],
        ));
        graph.add_output(y_gelu);

        let ctx = PassContext::new();
        CpuBlockQuantizedBiasFusion.run(&mut graph, &ctx).unwrap();
        CpuBlockQuantizedEpilogueFusion
            .run(&mut graph, &ctx)
            .unwrap();

        assert_eq!(graph.nodes().len(), 1);
        let (_, fused) = graph.nodes().iter().next().unwrap();
        assert_eq!(fused.op_type, "BlockQuantizedMatMul");
        assert_eq!(fused.inputs(), vec![Some(x), Some(w), Some(const_bias)]);
        assert_eq!(fused.outputs(), vec![Some(y_gelu)]);
        assert_eq!(
            fused.attr("epilogue").and_then(Attribute::as_str),
            Some("gelu_erf")
        );
        assert_eq!(
            ActivationArithmetic::from_node(fused).unwrap(),
            ActivationArithmetic::Float32
        );

        // Graph-input bias (not a constant initializer) must stay external.
        let mut dyn_graph = Graph::new();
        let dx = dyn_graph.create_value(DataType::Float32, static_shape([2, 32]));
        let dbias = dyn_graph.create_value(DataType::Float32, static_shape([16]));
        dyn_graph.add_input(dx);
        dyn_graph.add_input(dbias);
        let dw = add_packed_init(&mut dyn_graph, 16, 32, b"gguf:q8_0");
        let dy0 = emit_bqmm(
            &mut dyn_graph,
            dx,
            dw,
            32,
            16,
            b"gguf:q8_0",
            None,
            static_shape([2, 16]),
        );
        let dy1 = dyn_graph.create_value(DataType::Float32, static_shape([2, 16]));
        dyn_graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(dy0), Some(dbias)],
            vec![dy1],
        ));
        dyn_graph.add_output(dy1);
        CpuBlockQuantizedBiasFusion
            .run(&mut dyn_graph, &ctx)
            .unwrap();
        assert_eq!(dyn_graph.nodes().len(), 2);
    }

    /// LFM3 ShortConv chain (H=32, so every projection K is Q8_0
    /// block-aligned): `[B|C|X]` Q8_0 in_proj + 3x Slice + Mul +
    /// Transpose + Reshape + CausalConvWithState + Transpose + Mul + Q8_0
    /// out_proj) with optional per-projection arithmetic declarations.
    fn shortconv_graph(
        in_arith: Option<&[u8]>,
        out_arith: Option<&[u8]>,
    ) -> (Graph, ValueId, ValueId, ValueId) {
        let mut sc_graph = Graph::new();
        // `dilation` on CausalConvWithState requires default-domain opset 29.
        sc_graph.set_opset_import(String::new(), 29);
        let sx = sc_graph.create_value(DataType::Float32, static_shape([1, 5, 32]));
        let spast = sc_graph.create_value(DataType::Float32, static_shape([1, 32, 2]));
        sc_graph.add_input(sx);
        sc_graph.add_input(spast);
        let w_in = add_packed_init(&mut sc_graph, 96, 32, b"gguf:q8_0");
        let w_out = add_packed_init(&mut sc_graph, 32, 32, b"gguf:q8_0");
        let bcx = emit_bqmm(
            &mut sc_graph,
            sx,
            w_in,
            32,
            96,
            b"gguf:q8_0",
            in_arith,
            static_shape([1, 5, 96]),
        );

        let axis_m1 = add_i64_init(&mut sc_graph, &[-1]);
        let mut slice_outs = Vec::new();
        for (s, e) in [(0, 32), (32, 64), (64, 96)] {
            let st = add_i64_init(&mut sc_graph, &[s]);
            let en = add_i64_init(&mut sc_graph, &[e]);
            let piece = sc_graph.create_value(DataType::Float32, static_shape([1, 5, 32]));
            sc_graph.insert_node(Node::new(
                NodeId(0),
                "Slice",
                vec![Some(bcx), Some(st), Some(en), Some(axis_m1)],
                vec![piece],
            ));
            slice_outs.push(piece);
        }
        let bx = sc_graph.create_value(DataType::Float32, static_shape([1, 5, 32]));
        sc_graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(slice_outs[0]), Some(slice_outs[2])],
            vec![bx],
        ));
        let bx_t = sc_graph.create_value(DataType::Float32, static_shape([1, 32, 5]));
        let mut pre_tr = Node::new(NodeId(0), "Transpose", vec![Some(bx)], vec![bx_t]);
        pre_tr
            .attributes
            .insert("perm".to_string(), Attribute::Ints(vec![0, 2, 1]));
        sc_graph.insert_node(pre_tr);

        let raw_conv_w = add_f32_init(&mut sc_graph, &[32, 3]);
        let shape_3d = add_i64_init(&mut sc_graph, &[32, 1, 3]);
        let conv_w_3d = sc_graph.create_value(DataType::Float32, static_shape([32, 1, 3]));
        sc_graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(raw_conv_w), Some(shape_3d)],
            vec![conv_w_3d],
        ));

        let conv_raw = sc_graph.create_value(DataType::Float32, static_shape([1, 32, 5]));
        let spresent = sc_graph.create_value(DataType::Float32, static_shape([1, 32, 2]));
        let mut conv = Node::new(
            NodeId(0),
            "CausalConvWithState",
            vec![Some(bx_t), Some(conv_w_3d), None, Some(spast)],
            vec![conv_raw, spresent],
        );
        conv.attributes
            .insert("dilation".to_string(), Attribute::Int(1));
        conv.attributes.insert(
            "activation".to_string(),
            Attribute::String(b"none".to_vec()),
        );
        sc_graph.insert_node(conv);

        let conv_t = sc_graph.create_value(DataType::Float32, static_shape([1, 5, 32]));
        let mut post_tr = Node::new(NodeId(0), "Transpose", vec![Some(conv_raw)], vec![conv_t]);
        post_tr
            .attributes
            .insert("perm".to_string(), Attribute::Ints(vec![0, 2, 1]));
        sc_graph.insert_node(post_tr);

        let gated = sc_graph.create_value(DataType::Float32, static_shape([1, 5, 32]));
        sc_graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(slice_outs[1]), Some(conv_t)],
            vec![gated],
        ));
        let sy = emit_bqmm(
            &mut sc_graph,
            gated,
            w_out,
            32,
            32,
            b"gguf:q8_0",
            out_arith,
            static_shape([1, 5, 32]),
        );
        sc_graph.add_output(sy);
        sc_graph.add_output(spresent);
        (sc_graph, raw_conv_w, sy, spresent)
    }

    #[test]
    fn sibling_swiglu_and_shortconv_fusions_match_lfm3_patterns_and_refuse_integer_mode() {
        // 1. Mixed Q4_K + Q6_K QKV+gate sibling group -> 1 BlockQuantizedMultiMatMul
        let mut qkv_graph = Graph::new();
        let x = qkv_graph.create_value(DataType::Float32, static_shape([1, 4, 256]));
        qkv_graph.add_input(x);
        let wq = add_packed_init(&mut qkv_graph, 64, 256, b"gguf:q4_k");
        let wk = add_packed_init(&mut qkv_graph, 32, 256, b"gguf:q4_k");
        let wv = add_packed_init(&mut qkv_graph, 32, 256, b"gguf:q6_k");
        let wg = add_packed_init(&mut qkv_graph, 64, 256, b"gguf:q4_k");
        let w_int = add_packed_init(&mut qkv_graph, 32, 256, b"gguf:q4_k");

        let yq = emit_bqmm(
            &mut qkv_graph,
            x,
            wq,
            256,
            64,
            b"gguf:q4_k",
            None,
            static_shape([1, 4, 64]),
        );
        let yk = emit_bqmm(
            &mut qkv_graph,
            x,
            wk,
            256,
            32,
            b"gguf:q4_k",
            None,
            static_shape([1, 4, 32]),
        );
        let yv = emit_bqmm(
            &mut qkv_graph,
            x,
            wv,
            256,
            32,
            b"gguf:q6_k",
            None,
            static_shape([1, 4, 32]),
        );
        let yg = emit_bqmm(
            &mut qkv_graph,
            x,
            wg,
            256,
            64,
            b"gguf:q4_k",
            None,
            static_shape([1, 4, 64]),
        );
        // q8_0 does not implement Q4_K: this sibling must stay standalone so
        // the kernel factory refuses it instead of a fused bank changing it.
        let y_int = emit_bqmm(
            &mut qkv_graph,
            x,
            w_int,
            256,
            32,
            b"gguf:q4_k",
            Some(b"q8_0"),
            static_shape([1, 4, 32]),
        );
        // Parameter-overlay base must ALSO remain standalone!
        let w_lora = add_packed_init(&mut qkv_graph, 32, 256, b"gguf:q8_0");
        let y_lora = emit_bqmm(
            &mut qkv_graph,
            x,
            w_lora,
            256,
            32,
            b"gguf:q8_0",
            None,
            static_shape([1, 4, 32]),
        );
        qkv_graph
            .value_mut(y_lora)
            .set_name(Some("__nxrt.parameter.0.base".to_string()));
        for out in [yq, yk, yv, yg, y_int, y_lora] {
            qkv_graph.add_output(out);
        }

        let ctx = PassContext::new();
        CpuBlockQuantizedSiblingFusion
            .run(&mut qkv_graph, &ctx)
            .unwrap();
        assert_eq!(qkv_graph.nodes().len(), 3);
        let multi = qkv_graph
            .nodes()
            .values()
            .find(|n| n.op_type == OP_MULTI)
            .expect("4 FP32 siblings must fuse into BlockQuantizedMultiMatMul");
        assert_eq!(
            multi.attr("ns").and_then(Attribute::as_ints),
            Some(&[64, 32, 32, 64][..])
        );
        assert_eq!(
            ActivationArithmetic::from_node(multi).unwrap(),
            ActivationArithmetic::Float32
        );
        assert!(multi.attr(BANK_ARITHMETICS_ATTR).is_none());

        // 2. SwiGLU (gate + up + Swish + Mul + down) -> 1 BlockQuantizedSwiGLU
        let mut ffn_graph = Graph::new();
        let fx = ffn_graph.create_value(DataType::Float32, static_shape([2, 256]));
        ffn_graph.add_input(fx);
        let f_gate_w = add_packed_init(&mut ffn_graph, 128, 256, b"gguf:q4_k");
        let f_up_w = add_packed_init(&mut ffn_graph, 128, 256, b"gguf:q4_k");
        let f_down_w = add_packed_init(&mut ffn_graph, 256, 128, b"gguf:q8_0");
        let gate_y = emit_bqmm(
            &mut ffn_graph,
            fx,
            f_gate_w,
            256,
            128,
            b"gguf:q4_k",
            None,
            static_shape([2, 128]),
        );
        let up_y = emit_bqmm(
            &mut ffn_graph,
            fx,
            f_up_w,
            256,
            128,
            b"gguf:q4_k",
            None,
            static_shape([2, 128]),
        );
        let swish_y = ffn_graph.create_value(DataType::Float32, static_shape([2, 128]));
        ffn_graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(gate_y)],
            vec![swish_y],
        ));
        let prod_y = ffn_graph.create_value(DataType::Float32, static_shape([2, 128]));
        ffn_graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(swish_y), Some(up_y)],
            vec![prod_y],
        ));
        let down_y = emit_bqmm(
            &mut ffn_graph,
            prod_y,
            f_down_w,
            128,
            256,
            b"gguf:q8_0",
            None,
            static_shape([2, 256]),
        );
        ffn_graph.add_output(down_y);

        CpuBlockQuantizedSwiGluFusion
            .run(&mut ffn_graph, &ctx)
            .unwrap();
        assert_eq!(ffn_graph.nodes().len(), 1);
        let (_, swiglu) = ffn_graph.nodes().iter().next().unwrap();
        assert_eq!(swiglu.op_type, OP_SWIGLU);
        assert_eq!(swiglu.attr("has_down").and_then(Attribute::as_int), Some(1));

        // 3. LFM3 ShortConv ([B|C|X] + 3x Slice + Mul + Transpose + Reshape + CausalConvWithState + Transpose + Mul + out_proj)
        let (mut sc_graph, raw_conv_w, sy, spresent) = shortconv_graph(None, None);

        // Missing opset (empty opset_imports and `conv.version == None`) must fail closed.
        sc_graph.clear_opset_imports();
        let sc_nodes_unimported = sc_graph.nodes().len();
        CpuBlockQuantizedShortConvFusion::default()
            .run(&mut sc_graph, &ctx)
            .unwrap();
        assert_eq!(
            sc_graph.nodes().len(),
            sc_nodes_unimported,
            "ShortConv must fail closed when effective opset cannot be resolved"
        );

        // Once default-domain opset >= 29 is imported (`dilation` requires opset 29), ShortConv fuses.
        sc_graph.set_opset_import(String::new(), 29);
        CpuBlockQuantizedShortConvFusion::default()
            .run(&mut sc_graph, &ctx)
            .unwrap();
        assert_eq!(sc_graph.nodes().len(), 1);
        let (_, sc_node) = sc_graph.nodes().iter().next().unwrap();
        assert_eq!(sc_node.op_type, OP_SHORTCONV);
        assert_eq!(
            sc_node.attr("has_out_proj").and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(sc_node.inputs()[2], Some(raw_conv_w));
        assert_eq!(sc_node.outputs(), vec![Some(sy), Some(spresent)]);
        assert_eq!(
            sc_node.attr("piece_order").and_then(Attribute::as_ints),
            Some(&[0, 2, 1][..])
        );
    }

    #[test]
    fn shortconv_checks_each_bank_before_replacing_the_chain() {
        for width in [96, 32, 64] {
            let (mut graph, _, y, state) = shortconv_graph(None, None);
            let mut pass = CpuBlockQuantizedShortConvFusion::default();
            pass.set_fusion_boundary(std::sync::Arc::new(move |_, source, replacement| {
                assert_eq!(replacement.op_type, OP_SHORTCONV);
                assert_eq!(replacement.outputs(), vec![Some(y), Some(state)]);
                source.attr("N").and_then(Attribute::as_int) == Some(width)
            }));
            pass.run(&mut graph, &PassContext::new()).unwrap();
            assert_eq!(graph.nodes().len(), if width == 64 { 1 } else { 3 });
            if width != 64 {
                let gate = graph
                    .nodes()
                    .iter()
                    .find(|(_, n)| n.op_type == OP_GATED)
                    .unwrap()
                    .1;
                assert_eq!(gate.outputs()[1], Some(state));
                assert_eq!(
                    graph
                        .nodes()
                        .iter()
                        .filter(|(_, n)| n.op_type == "BlockQuantizedMatMul")
                        .count(),
                    2
                );
                assert_eq!(
                    graph.node(graph.value(y).producer().unwrap()).inputs()[0],
                    gate.outputs()[0]
                );
            }
            graph.validate().unwrap();
        }
    }

    fn bank_arithmetic_names(node: &Node) -> Option<Vec<String>> {
        match node.attr(BANK_ARITHMETICS_ATTR)? {
            Attribute::Strings(values) => Some(
                values
                    .iter()
                    .map(|v| String::from_utf8(v.clone()).unwrap())
                    .collect(),
            ),
            other => panic!("{BANK_ARITHMETICS_ATTR} must be Strings, got {other:?}"),
        }
    }

    #[test]
    fn shortconv_and_swiglu_fusions_preserve_declared_bank_arithmetics() {
        let ctx = PassContext::new();

        // Uniform integer banks: node-level arithmetic, no per-bank override.
        let (mut uniform, _, _, _) = shortconv_graph(Some(b"q8_0"), Some(b"q8_0"));
        CpuBlockQuantizedShortConvFusion::default()
            .run(&mut uniform, &ctx)
            .unwrap();
        assert_eq!(uniform.nodes().len(), 1);
        let (_, node) = uniform.nodes().iter().next().unwrap();
        assert_eq!(node.op_type, OP_SHORTCONV);
        assert_eq!(
            ActivationArithmetic::from_node(node).unwrap(),
            ActivationArithmetic::Q8_0
        );
        assert_eq!(
            node.attr(BLOCK_LAYOUT_VERSION_ATTR)
                .and_then(Attribute::as_int),
            Some(ActivationArithmetic::Q8_0.layout_version())
        );
        assert!(bank_arithmetic_names(node).is_none());
        assert!(node.attr("_nxrt_stream_decoded_rows").is_none());
        assert!(
            matches!(node.attr("formats"), Some(Attribute::Strings(f)) if f.len() == 2),
            "out_proj bank must be folded"
        );

        // Mixed banks: float32 base with explicit per-bank choices.
        let (mut mixed, _, _, _) = shortconv_graph(Some(b"q8_0"), None);
        CpuBlockQuantizedShortConvFusion::default()
            .run(&mut mixed, &ctx)
            .unwrap();
        assert_eq!(mixed.nodes().len(), 1);
        let (_, node) = mixed.nodes().iter().next().unwrap();
        assert_eq!(
            ActivationArithmetic::from_node(node).unwrap(),
            ActivationArithmetic::Float32
        );
        assert_eq!(bank_arithmetic_names(node).unwrap(), ["q8_0", "float32"]);

        // Unimplemented pairing (q8_k on Q8_0) must not fuse.
        let (mut refused, _, _, _) = shortconv_graph(Some(b"q8_k"), None);
        let before = refused.nodes().len();
        CpuBlockQuantizedShortConvFusion::default()
            .run(&mut refused, &ctx)
            .unwrap();
        assert_eq!(refused.nodes().len(), before);

        // SwiGLU: q8_k gate/up on Q4_K, q8_0 down on Q8_0.
        let mut ffn = Graph::new();
        let fx = ffn.create_value(DataType::Float32, static_shape([2, 256]));
        ffn.add_input(fx);
        let gate_w = add_packed_init(&mut ffn, 128, 256, b"gguf:q4_k");
        let up_w = add_packed_init(&mut ffn, 128, 256, b"gguf:q4_k");
        let down_w = add_packed_init(&mut ffn, 256, 128, b"gguf:q8_0");
        let gate_y = emit_bqmm(
            &mut ffn,
            fx,
            gate_w,
            256,
            128,
            b"gguf:q4_k",
            Some(b"q8_k"),
            static_shape([2, 128]),
        );
        let up_y = emit_bqmm(
            &mut ffn,
            fx,
            up_w,
            256,
            128,
            b"gguf:q4_k",
            Some(b"q8_k"),
            static_shape([2, 128]),
        );
        let swish_y = ffn.create_value(DataType::Float32, static_shape([2, 128]));
        ffn.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(gate_y)],
            vec![swish_y],
        ));
        let prod_y = ffn.create_value(DataType::Float32, static_shape([2, 128]));
        ffn.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(swish_y), Some(up_y)],
            vec![prod_y],
        ));
        let down_y = emit_bqmm(
            &mut ffn,
            prod_y,
            down_w,
            128,
            256,
            b"gguf:q8_0",
            Some(b"q8_0"),
            static_shape([2, 256]),
        );
        ffn.add_output(down_y);
        CpuBlockQuantizedSwiGluFusion.run(&mut ffn, &ctx).unwrap();
        assert_eq!(ffn.nodes().len(), 1);
        let (_, swiglu) = ffn.nodes().iter().next().unwrap();
        assert_eq!(swiglu.op_type, OP_SWIGLU);
        assert_eq!(swiglu.attr("has_down").and_then(Attribute::as_int), Some(1));
        assert_eq!(
            ActivationArithmetic::from_node(swiglu).unwrap(),
            ActivationArithmetic::Float32
        );
        assert_eq!(
            bank_arithmetic_names(swiglu).unwrap(),
            ["q8_k", "q8_k", "q8_0"]
        );

        // Integer banks quantize float32 activations only: narrow-input
        // integer siblings stay standalone while float32 narrow siblings fuse.
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut sib = Graph::new();
            let mx = sib.create_value(dtype, static_shape([2, 256]));
            sib.add_input(mx);
            let wq = add_packed_init(&mut sib, 64, 256, b"gguf:q4_k");
            let wk = add_packed_init(&mut sib, 32, 256, b"gguf:q6_k");
            let yq = emit_bqmm(
                &mut sib,
                mx,
                wq,
                256,
                64,
                b"gguf:q4_k",
                Some(b"q8_k"),
                static_shape([2, 64]),
            );
            let yk = emit_bqmm(
                &mut sib,
                mx,
                wk,
                256,
                32,
                b"gguf:q6_k",
                Some(b"q8_k"),
                static_shape([2, 32]),
            );
            for y in [yq, yk] {
                sib.value_mut(y).set_dtype(dtype);
                sib.add_output(y);
            }
            CpuBlockQuantizedSiblingFusion.run(&mut sib, &ctx).unwrap();
            assert_eq!(
                sib.nodes().len(),
                2,
                "{dtype:?}: integer banks must not fuse over narrow activations"
            );
        }
    }

    fn add_typed_float_init(graph: &mut Graph, dtype: DataType, shape: &[usize]) -> ValueId {
        let elems: usize = shape.iter().product();
        let elem_bytes = match dtype {
            DataType::Float32 => 4,
            DataType::Float16 | DataType::BFloat16 => 2,
            other => panic!("unsupported test float dtype {other:?}"),
        };
        let vid = graph.create_value(dtype, shape.iter().copied().map(Dim::Static).collect());
        graph.set_initializer(
            vid,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                dtype,
                shape.to_vec(),
                vec![0u8; elems * elem_bytes],
            ))),
        );
        vid
    }

    fn emit_typed_bqmm(
        graph: &mut Graph,
        dtype: DataType,
        x: ValueId,
        w: ValueId,
        k: usize,
        n: usize,
        fmt: &[u8],
        out_shape: Vec<Dim>,
    ) -> ValueId {
        let y = graph.create_value(dtype, out_shape);
        let mut node = Node::new(
            NodeId(0),
            "BlockQuantizedMatMul",
            vec![Some(x), Some(w)],
            vec![y],
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes
            .insert("K".to_string(), Attribute::Int(k as i64));
        node.attributes
            .insert("N".to_string(), Attribute::Int(n as i64));
        node.attributes
            .insert("format".to_string(), Attribute::String(fmt.to_vec()));
        graph.insert_node(node);
        y
    }

    #[test]
    fn non_f32_boundary_eliminating_fusions_fail_closed_while_sibling_admits_f16_bf16() {
        let ctx = PassContext::new();
        for dtype in [DataType::Float16, DataType::BFloat16] {
            // 1. Bias + Gelu epilogue must BOTH fail closed on F16/BF16 so narrowed
            // intermediate rounding boundaries are preserved.
            let mut ep_graph = Graph::new();
            let x = ep_graph.create_value(dtype, static_shape([2, 32]));
            ep_graph.add_input(x);
            let w = add_packed_init(&mut ep_graph, 16, 32, b"gguf:q8_0");
            let bias = add_typed_float_init(&mut ep_graph, dtype, &[16]);
            let y0 = emit_typed_bqmm(
                &mut ep_graph,
                dtype,
                x,
                w,
                32,
                16,
                b"gguf:q8_0",
                static_shape([2, 16]),
            );
            let y_bias = ep_graph.create_value(dtype, static_shape([2, 16]));
            ep_graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(y0), Some(bias)],
                vec![y_bias],
            ));
            let y_gelu = ep_graph.create_value(dtype, static_shape([2, 16]));
            ep_graph.insert_node(Node::new(
                NodeId(0),
                "Gelu",
                vec![Some(y_bias)],
                vec![y_gelu],
            ));
            ep_graph.add_output(y_gelu);

            CpuBlockQuantizedBiasFusion
                .run(&mut ep_graph, &ctx)
                .unwrap();
            CpuBlockQuantizedEpilogueFusion
                .run(&mut ep_graph, &ctx)
                .unwrap();
            assert_eq!(
                ep_graph.nodes().len(),
                3,
                "{dtype:?}: Bias and Gelu epilogue must fail closed to preserve narrowing boundaries"
            );

            // Standalone Gelu directly after BQMM must also fail closed on F16/BF16.
            let mut gelu_graph = Graph::new();
            let gx = gelu_graph.create_value(dtype, static_shape([2, 32]));
            gelu_graph.add_input(gx);
            let gw = add_packed_init(&mut gelu_graph, 16, 32, b"gguf:q8_0");
            let gy0 = emit_typed_bqmm(
                &mut gelu_graph,
                dtype,
                gx,
                gw,
                32,
                16,
                b"gguf:q8_0",
                static_shape([2, 16]),
            );
            let gy1 = gelu_graph.create_value(dtype, static_shape([2, 16]));
            gelu_graph.insert_node(Node::new(NodeId(0), "Gelu", vec![Some(gy0)], vec![gy1]));
            gelu_graph.add_output(gy1);
            CpuBlockQuantizedEpilogueFusion
                .run(&mut gelu_graph, &ctx)
                .unwrap();
            assert_eq!(
                gelu_graph.nodes().len(),
                2,
                "{dtype:?}: Epilogue must fail closed"
            );

            // 2. SwiGLU must fail closed on F16/BF16 (gate/up/Swish/Mul/down stay unfused).
            let mut ffn_graph = Graph::new();
            let fx = ffn_graph.create_value(dtype, static_shape([2, 256]));
            ffn_graph.add_input(fx);
            let fgw = add_packed_init(&mut ffn_graph, 128, 256, b"gguf:q4_k");
            let fuw = add_packed_init(&mut ffn_graph, 128, 256, b"gguf:q4_k");
            let fdw = add_packed_init(&mut ffn_graph, 256, 128, b"gguf:q8_0");
            let gate_y = emit_typed_bqmm(
                &mut ffn_graph,
                dtype,
                fx,
                fgw,
                256,
                128,
                b"gguf:q4_k",
                static_shape([2, 128]),
            );
            let up_y = emit_typed_bqmm(
                &mut ffn_graph,
                dtype,
                fx,
                fuw,
                256,
                128,
                b"gguf:q4_k",
                static_shape([2, 128]),
            );
            let swish_y = ffn_graph.create_value(dtype, static_shape([2, 128]));
            ffn_graph.insert_node(Node::new(
                NodeId(0),
                "Swish",
                vec![Some(gate_y)],
                vec![swish_y],
            ));
            let prod_y = ffn_graph.create_value(dtype, static_shape([2, 128]));
            ffn_graph.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(swish_y), Some(up_y)],
                vec![prod_y],
            ));
            let down_y = emit_typed_bqmm(
                &mut ffn_graph,
                dtype,
                prod_y,
                fdw,
                128,
                256,
                b"gguf:q8_0",
                static_shape([2, 256]),
            );
            ffn_graph.add_output(down_y);

            CpuBlockQuantizedSwiGluFusion
                .run(&mut ffn_graph, &ctx)
                .unwrap();
            assert_eq!(
                ffn_graph.nodes().len(),
                5,
                "{dtype:?}: SwiGLU must fail closed to preserve half/BF16 intermediate rounding"
            );

            // 3. ShortConv (with valid H=32 / K=32 Q8_0 out_proj) must fail closed on F16/BF16.
            let mut sc_graph = Graph::new();
            sc_graph.set_opset_import(String::new(), 29);
            let sx = sc_graph.create_value(dtype, static_shape([1, 5, 32]));
            let spast = sc_graph.create_value(dtype, static_shape([1, 32, 2]));
            sc_graph.add_input(sx);
            sc_graph.add_input(spast);
            let w_in = add_packed_init(&mut sc_graph, 96, 32, b"gguf:q8_0");
            let w_out = add_packed_init(&mut sc_graph, 32, 32, b"gguf:q8_0");
            let bcx = emit_typed_bqmm(
                &mut sc_graph,
                dtype,
                sx,
                w_in,
                32,
                96,
                b"gguf:q8_0",
                static_shape([1, 5, 96]),
            );
            let axis_m1 = add_i64_init(&mut sc_graph, &[-1]);
            let mut slice_outs = Vec::new();
            for (s, e) in [(0, 32), (32, 64), (64, 96)] {
                let st = add_i64_init(&mut sc_graph, &[s]);
                let en = add_i64_init(&mut sc_graph, &[e]);
                let piece = sc_graph.create_value(dtype, static_shape([1, 5, 32]));
                sc_graph.insert_node(Node::new(
                    NodeId(0),
                    "Slice",
                    vec![Some(bcx), Some(st), Some(en), Some(axis_m1)],
                    vec![piece],
                ));
                slice_outs.push(piece);
            }
            let bx = sc_graph.create_value(dtype, static_shape([1, 5, 32]));
            sc_graph.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(slice_outs[0]), Some(slice_outs[2])],
                vec![bx],
            ));
            let bx_t = sc_graph.create_value(dtype, static_shape([1, 32, 5]));
            let mut pre_tr = Node::new(NodeId(0), "Transpose", vec![Some(bx)], vec![bx_t]);
            pre_tr
                .attributes
                .insert("perm".to_string(), Attribute::Ints(vec![0, 2, 1]));
            sc_graph.insert_node(pre_tr);
            let conv_w_3d = add_typed_float_init(&mut sc_graph, dtype, &[32, 1, 3]);
            let conv_raw = sc_graph.create_value(dtype, static_shape([1, 32, 5]));
            let spresent = sc_graph.create_value(dtype, static_shape([1, 32, 2]));
            let mut conv = Node::new(
                NodeId(0),
                "CausalConvWithState",
                vec![Some(bx_t), Some(conv_w_3d), None, Some(spast)],
                vec![conv_raw, spresent],
            );
            conv.attributes
                .insert("dilation".to_string(), Attribute::Int(1));
            conv.attributes.insert(
                "activation".to_string(),
                Attribute::String(b"none".to_vec()),
            );
            sc_graph.insert_node(conv);
            let conv_t = sc_graph.create_value(dtype, static_shape([1, 5, 32]));
            let mut post_tr = Node::new(NodeId(0), "Transpose", vec![Some(conv_raw)], vec![conv_t]);
            post_tr
                .attributes
                .insert("perm".to_string(), Attribute::Ints(vec![0, 2, 1]));
            sc_graph.insert_node(post_tr);
            let gated = sc_graph.create_value(dtype, static_shape([1, 5, 32]));
            sc_graph.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(slice_outs[1]), Some(conv_t)],
                vec![gated],
            ));
            let sy = emit_typed_bqmm(
                &mut sc_graph,
                dtype,
                gated,
                w_out,
                32,
                32,
                b"gguf:q8_0",
                static_shape([1, 5, 32]),
            );
            sc_graph.add_output(sy);
            sc_graph.add_output(spresent);

            let sc_nodes_before = sc_graph.nodes().len();
            CpuBlockQuantizedShortConvFusion::default()
                .run(&mut sc_graph, &ctx)
                .unwrap();
            assert_eq!(
                sc_graph.nodes().len(),
                sc_nodes_before,
                "{dtype:?}: ShortConv must fail closed to preserve half/BF16 intermediate rounding"
            );

            // 4a. Non-streamed F16/BF16 Sibling MultiMatMul must fail closed so cached dense
            // `x86_sgemm` retention and sequential K-reduction rounding remain untouched.
            let mut sib_cached_graph = Graph::new();
            let cmx = sib_cached_graph.create_value(dtype, static_shape([2, 256]));
            sib_cached_graph.add_input(cmx);
            let cwq = add_packed_init(&mut sib_cached_graph, 64, 256, b"gguf:q4_k");
            let cwk = add_packed_init(&mut sib_cached_graph, 32, 256, b"gguf:q6_k");
            let cyq = emit_typed_bqmm(
                &mut sib_cached_graph,
                dtype,
                cmx,
                cwq,
                256,
                64,
                b"gguf:q4_k",
                static_shape([2, 64]),
            );
            let cyk = emit_typed_bqmm(
                &mut sib_cached_graph,
                dtype,
                cmx,
                cwk,
                256,
                32,
                b"gguf:q6_k",
                static_shape([2, 32]),
            );
            sib_cached_graph.add_output(cyq);
            sib_cached_graph.add_output(cyk);
            CpuBlockQuantizedSiblingFusion
                .run(&mut sib_cached_graph, &ctx)
                .unwrap();
            assert_eq!(
                sib_cached_graph.nodes().len(),
                2,
                "{dtype:?}: non-streamed Sibling MultiMatMul must fail closed"
            );

            // 4b. Streamed (`_nxrt_stream_decoded_rows == 1`) F16/BF16 Sibling MultiMatMul
            // shares exact `fused_fp32` accumulator order with standalone streamed BQMM and fuses.
            let mut sib_graph = Graph::new();
            let mx = sib_graph.create_value(dtype, static_shape([2, 256]));
            sib_graph.add_input(mx);
            let wq = add_packed_init(&mut sib_graph, 64, 256, b"gguf:q4_k");
            let wk = add_packed_init(&mut sib_graph, 32, 256, b"gguf:q6_k");
            let yq = emit_typed_bqmm(
                &mut sib_graph,
                dtype,
                mx,
                wq,
                256,
                64,
                b"gguf:q4_k",
                static_shape([2, 64]),
            );
            let yk = emit_typed_bqmm(
                &mut sib_graph,
                dtype,
                mx,
                wk,
                256,
                32,
                b"gguf:q6_k",
                static_shape([2, 32]),
            );
            let sib_node_ids: Vec<NodeId> = sib_graph.nodes().iter().map(|(id, _)| id).collect();
            for node_id in sib_node_ids {
                sib_graph
                    .try_node_mut(node_id)
                    .expect("live sibling node")
                    .attributes_mut()
                    .insert(STREAM_DECODED_ROWS_ATTR.to_string(), Attribute::Int(1));
            }
            sib_graph.add_output(yq);
            sib_graph.add_output(yk);
            CpuBlockQuantizedSiblingFusion
                .run(&mut sib_graph, &ctx)
                .unwrap();
            assert_eq!(
                sib_graph.nodes().len(),
                1,
                "{dtype:?}: streamed Sibling MultiMatMul should fuse"
            );
        }
    }

    #[test]
    fn bias_fusion_folds_const_f32_bias_into_q8_0_and_q8_k_preserving_arithmetic() {
        let ctx = PassContext::new();
        for (fmt, arith_bytes, expected_arith) in [
            (
                b"gguf:q5_0".as_slice(),
                b"q8_0".as_slice(),
                ActivationArithmetic::Q8_0,
            ),
            (
                b"gguf:q4_k".as_slice(),
                b"q8_k".as_slice(),
                ActivationArithmetic::Q8K,
            ),
        ] {
            let mut graph = Graph::new();
            let x = graph.create_value(DataType::Float32, static_shape([1, 256]));
            graph.add_input(x);
            let w = add_packed_init(&mut graph, 32, 256, fmt);
            let bias = add_f32_init(&mut graph, &[32]);
            let y0 = emit_bqmm(
                &mut graph,
                x,
                w,
                256,
                32,
                fmt,
                Some(arith_bytes),
                static_shape([1, 32]),
            );
            let y1 = graph.create_value(DataType::Float32, static_shape([1, 32]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(y0), Some(bias)],
                vec![y1],
            ));
            graph.add_output(y1);

            CpuBlockQuantizedBiasFusion.run(&mut graph, &ctx).unwrap();
            assert_eq!(graph.nodes().len(), 1);
            let (_, node) = graph.nodes().iter().next().unwrap();
            assert_eq!(node.op_type, "BlockQuantizedMatMul");
            assert_eq!(node.inputs(), vec![Some(x), Some(w), Some(bias)]);
            assert_eq!(node.outputs(), vec![Some(y1)]);
            assert_eq!(
                ActivationArithmetic::from_node(node).unwrap(),
                expected_arith
            );
        }
    }
}
