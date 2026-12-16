//! Portable standard-ONNX (opset 17–29) pattern recognition and operator fusion.
//!
//! Unlike [`crate::OpFusion`] (which emits private `com.microsoft::*` contrib
//! ops), [`StandardOpFusion`] recognizes decomposed standard-ONNX subgraphs
//! emitted by PyTorch (`torch.export` / `onnx-torch-importer`), HuggingFace
//! Optimum, and older ONNX exporters and rewrites them into portable standard
//! `ai.onnx` operators supported natively by both CPU and CUDA execution
//! providers:
//!
//! | Target op (`ai.onnx`) | Opset | Decomposed patterns recognized |
//! |-----------------------|-------|--------------------------------|
//! | `LinearAttention`     | 29    | Recurrent linear / gated / delta / gated-delta state updates (single-step and `Scan`) |
//! | `Attention`           | 24    | 4-D SDPA (`Softmax(MatMul(Q, Transpose(K)) * scale [+ mask]) @ V`) |
//! | `RotaryEmbedding`     | 23    | GPT-NeoX rotate-half (`interleaved=0`) and GPT-J interleaved (`interleaved=1`), full & partial |
//! | `RMSNormalization`    | 23    | `x / sqrt(mean(x^2) + eps) * weight` and `x * rsqrt(...) * weight` (incl. FP32 stash upcast) |
//! | `LayerNormalization`  | 17    | Shared/split-`Sub` LayerNorm (with or without bias, incl. FP32 stash upcast) |
//! | `Gelu`                | 20    | Exact `Erf` GELU (`approximate="none"`) and `Tanh` GELU (`approximate="tanh"`) |
//! | `Swish`               | 24    | `x * Sigmoid(x)` and `x * Sigmoid(alpha * x)` |
//!
//! Every rule uses compiled [`onnx_runtime_ir::pattern`] matchers with strict
//! numerical, dtype, shape, and closed-boundary predicates so no structural
//! guess can alter semantics.

mod linear_attention;
mod rotary;

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext, Result};
use onnx_runtime_ir::pattern::{
    BoundaryPolicy, Match, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, WeightRef};

use crate::recognition::{RecognitionRule, capture_node, capture_value};

pub(crate) const OPSET_LAYER_NORM: u64 = 17;
pub(crate) const OPSET_GELU: u64 = 20;
pub(crate) const OPSET_RMS_NORM: u64 = 23;
pub(crate) const OPSET_ROTARY_EMBEDDING: u64 = 23;
pub(crate) const OPSET_ATTENTION: u64 = 24;
pub(crate) const OPSET_SWISH: u64 = 24;
pub(crate) const OPSET_LINEAR_ATTENTION: u64 = 29;

const SQRT_2: f64 = std::f64::consts::SQRT_2;
const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// `sqrt(2 / pi)` used in the standard tanh GELU approximation.
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const TANH_GELU_CUBIC_COEFF: f64 = 0.044_715;

/// Configuration governing which standard ONNX opset versions
/// [`StandardOpFusion`] may emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardOpFusionConfig {
    /// Whether the pass may bump the graph's default-domain (`""`) opset import
    /// to the required opset of an emitted standard op.
    ///
    /// When `true` (default), emitting a higher-opset standard op upgrades
    /// `graph.opset_imports[""]` up to the highest emitted version (subject to
    /// [`Self::max_opset`]) and stamps pre-existing default-domain nodes with
    /// their original opset via `Node.version` when the graph's original opset
    /// was lower, so older operators preserve their exact revision semantics.
    ///
    /// When `false`, the pass only emits operators whose required opset is
    /// already `<=` the graph's current default-domain opset import.
    pub allow_opset_bump: bool,
    /// Optional upper ceiling on the default-domain opset version this pass may
    /// emit. Operators requiring a higher opset are skipped. Defaults to
    /// `Some(29)`. `None` removes the ceiling.
    pub max_opset: Option<u64>,
}

impl Default for StandardOpFusionConfig {
    fn default() -> Self {
        Self {
            allow_opset_bump: true,
            max_opset: Some(OPSET_LINEAR_ATTENTION),
        }
    }
}

impl StandardOpFusionConfig {
    /// Returns whether emitting a standard-domain op at `required_opset` is
    /// permitted for a graph currently declaring `graph_opset`.
    pub fn allows_opset(self, graph_opset: Option<u64>, required_opset: u64) -> bool {
        if let Some(ceiling) = self.max_opset
            && required_opset > ceiling
        {
            return false;
        }
        if self.allow_opset_bump {
            true
        } else {
            graph_opset.is_some_and(|current| current >= required_opset)
        }
    }
}

/// Fuses decomposed standard-ONNX subgraphs into portable standard `ai.onnx`
/// opset 17–29 operators.
#[derive(Clone, Copy, Debug, Default)]
pub struct StandardOpFusion {
    config: StandardOpFusionConfig,
}

impl StandardOpFusion {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: StandardOpFusionConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> StandardOpFusionConfig {
        self.config
    }
}

impl OptimizationPass for StandardOpFusion {
    fn name(&self) -> &str {
        "StandardOpFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        let initial_opset = graph.opset_imports().get("").copied();
        let mut highest_emitted: u64 = 0;

        let mut run_if_allowed = |required_opset: u64,
                                  graph: &mut Graph,
                                  f: fn(&mut Graph, &PassContext) -> Result<bool>|
         -> Result<()> {
            if !self.config.allows_opset(initial_opset, required_opset) {
                return Ok(());
            }
            if f(graph, ctx)? {
                highest_emitted = highest_emitted.max(required_opset);
            }
            Ok(())
        };

        // Run compound operators first so their inner ops are not prematurely
        // claimed by smaller elementwise rules.
        run_if_allowed(
            OPSET_LINEAR_ATTENTION,
            graph,
            linear_attention::fuse_linear_attention,
        )?;
        run_if_allowed(OPSET_ATTENTION, graph, fuse_attention)?;
        run_if_allowed(OPSET_ROTARY_EMBEDDING, graph, rotary::fuse_rotary_embedding)?;
        run_if_allowed(OPSET_LAYER_NORM, graph, fuse_layer_norm)?;
        run_if_allowed(OPSET_RMS_NORM, graph, fuse_rms_norm)?;
        run_if_allowed(OPSET_GELU, graph, fuse_gelu)?;
        run_if_allowed(OPSET_SWISH, graph, fuse_swish)?;

        if highest_emitted > 0 {
            apply_default_opset_bump(graph, initial_opset, highest_emitted);
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

/// Recursively pin default-domain nodes without an explicit `version` inside
/// any subgraph that inherits its default-domain opset import from an enclosing
/// graph whose opset is being bumped. Subgraphs that declare their own `""`
/// opset import have an independent scope and are left untouched.
fn pin_inheriting_subgraph_nodes(subgraph: &mut Graph, inherited_opset: u64) {
    if subgraph.opset_imports().contains_key("") {
        return;
    }
    let ids: Vec<NodeId> = subgraph.nodes().keys().collect();
    for id in ids {
        if subgraph.node(id).is_default_domain() && subgraph.node(id).version.is_none() {
            subgraph
                .node_mut(id)
                .set_version(Some(inherited_opset as i64));
        }
        for attr in subgraph.node_mut(id).attributes_mut().values_mut() {
            match attr {
                Attribute::Graph(body) => pin_inheriting_subgraph_nodes(body, inherited_opset),
                Attribute::Graphs(bodies) => {
                    for body in bodies {
                        pin_inheriting_subgraph_nodes(body, inherited_opset);
                    }
                }
                _ => {}
            }
        }
    }
    for child in subgraph.subgraph_values_mut() {
        pin_inheriting_subgraph_nodes(child, inherited_opset);
    }
}

/// Upgrade `graph.opset_imports[""]` to `max(initial_opset, highest_emitted)`.
///
/// When bumping above a declared lower `initial_opset`, stamp pre-existing
/// default-domain nodes (those without an explicit `version`) — both in the
/// root graph and recursively in every inheriting subgraph (`If`/`Loop`/`Scan`)
/// — with `Some(initial_opset)` so legacy ops like opset-11 `Softmax` or
/// opset-13 `ReduceMean` keep their exact original revision semantics. Newly
/// emitted fused nodes have `version` set to their required opset during
/// construction and are cleared back to `None` once the graph opset covers them.
fn apply_default_opset_bump(graph: &mut Graph, initial_opset: Option<u64>, highest_emitted: u64) {
    let target_opset = initial_opset.map_or(highest_emitted, |old| old.max(highest_emitted));
    let bumped = initial_opset.is_some_and(|old| target_opset > old);

    let ids: Vec<NodeId> = graph.nodes().keys().collect();
    for id in ids {
        let node = graph.node(id);
        let is_default = node.is_default_domain();
        let current_version = node.version;
        if is_default {
            if current_version.is_none() && bumped {
                if let Some(old) = initial_opset {
                    graph.node_mut(id).set_version(Some(old as i64));
                }
            } else if let Some(v) = current_version
                && v as u64 == target_opset
            {
                graph.node_mut(id).set_version(None);
            }
        }
        if bumped && let Some(old) = initial_opset {
            for attr in graph.node_mut(id).attributes_mut().values_mut() {
                match attr {
                    Attribute::Graph(body) => pin_inheriting_subgraph_nodes(body, old),
                    Attribute::Graphs(bodies) => {
                        for body in bodies {
                            pin_inheriting_subgraph_nodes(body, old);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if bumped && let Some(old) = initial_opset {
        for child in graph.subgraph_values_mut() {
            pin_inheriting_subgraph_nodes(child, old);
        }
    }

    if initial_opset.is_none_or(|old| target_opset > old) {
        graph.set_opset_import("", target_opset);
    }
}

// ─── Shared predicates and constant helpers ──────────────────────────────────

pub(crate) fn is_plain_default_node(node: &Node) -> bool {
    node.is_default_domain() && node.overload.is_empty() && !node.has_runtime_artifact()
}

pub(crate) fn all_plain_default(graph: &Graph, nodes: &[NodeId]) -> bool {
    nodes
        .iter()
        .all(|&id| is_plain_default_node(graph.node(id)))
}

pub(crate) fn is_supported_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    )
}

pub(crate) fn has_op(graph: &Graph, op: &str) -> bool {
    graph
        .nodes()
        .values()
        .any(|node| is_plain_default_node(node) && node.op_type == op)
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn decode_scalar_float(dtype: DataType, dims: &[usize], data: &[u8]) -> Option<(f64, DataType)> {
    if onnx_runtime_ir::checked_numel(dims) != Some(1) {
        return None;
    }
    let val = match dtype {
        DataType::Float32 => f64::from(f32::from_le_bytes(data.try_into().ok()?)),
        DataType::Float64 => f64::from_le_bytes(data.try_into().ok()?),
        DataType::Float16 => f64::from(f16_to_f32(u16::from_le_bytes(data.try_into().ok()?))),
        DataType::BFloat16 => f64::from(bf16_to_f32(u16::from_le_bytes(data.try_into().ok()?))),
        _ => return None,
    };
    Some((val, dtype))
}

/// Read an immutable scalar float constant (from either an initializer or a
/// default-domain `Constant` node) whose broadcast cannot expand `operand`'s
/// rank. Returns `(value_f64, constant_dtype)`.
pub(crate) fn read_scalar_const_float(
    graph: &Graph,
    value: ValueId,
    operand: ValueId,
    ctx: &PassContext,
) -> Option<(f64, DataType)> {
    if graph.inputs().contains(&value) {
        return None;
    }
    let operand_rank = graph.value(operand).tensor_shape().map(Vec::len);
    if let Some(weight) = graph.initializers().get(&value) {
        let dims = weight.dims();
        if !dims.is_empty() && operand_rank.is_none_or(|rank| dims.len() > rank) {
            return None;
        }
        let data = ctx.initializer_bytes(weight)?;
        return decode_scalar_float(weight.dtype(), dims, data);
    }
    let prod = graph.value(value).producer()?;
    let node = graph.node(prod);
    if !is_plain_default_node(node) || node.op_type != "Constant" {
        return None;
    }
    if let Some(Attribute::Tensor(tensor)) = node.attr("value") {
        if !tensor.dims.is_empty() && operand_rank.is_none_or(|rank| tensor.dims.len() > rank) {
            return None;
        }
        return decode_scalar_float(tensor.dtype, &tensor.dims, &tensor.data);
    }
    if let Some(Attribute::Float(f)) = node.attr("value_float") {
        return Some((f64::from(*f), DataType::Float32));
    }
    None
}

/// Exact comparison for integer exponents (`2`, `3`) and exact algebraic
/// constants (`0.5`, `1.0`, `2.0`). Never uses tolerant matching.
pub(crate) fn exact_const(actual: f64, expected: f64) -> bool {
    actual.is_finite() && actual == expected
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + half - 1 + lsb) >> shift;
        return sign | (rounded as u16);
    }
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + lsb;
    if (rounded & 0x0080_0000) != 0 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// Compare an irrational/decimal constant (`sqrt(2)`, `sqrt(2/pi)`, `0.044715`)
/// against `expected` rounded to the constant's own storage dtype (allowing at
/// most 1 ULP in that storage format).
pub(crate) fn rounded_const(actual: f64, dtype: DataType, expected: f64) -> bool {
    if !actual.is_finite() {
        return false;
    }
    match dtype {
        DataType::Float64 => {
            if actual.is_sign_negative() != expected.is_sign_negative() {
                return false;
            }
            actual.to_bits().abs_diff(expected.to_bits()) <= 1
        }
        DataType::Float32 => {
            let a = actual as f32;
            let e = expected as f32;
            if a.is_sign_negative() != e.is_sign_negative() {
                return false;
            }
            a.to_bits().abs_diff(e.to_bits()) <= 1
        }
        DataType::Float16 => {
            let a = f32_to_f16_bits(actual as f32);
            let e = f32_to_f16_bits(expected as f32);
            (a & 0x8000) == (e & 0x8000) && a.abs_diff(e) <= 1
        }
        DataType::BFloat16 => {
            let a = f32_to_bf16_bits(actual as f32);
            let e = f32_to_bf16_bits(expected as f32);
            (a & 0x8000) == (e & 0x8000) && a.abs_diff(e) <= 1
        }
        _ => false,
    }
}

/// Read an immutable 1-D integer vector (Int64 or Int32) from an initializer
/// or `Constant` node.
pub(crate) fn read_i64_vector(
    graph: &Graph,
    value: ValueId,
    ctx: &PassContext,
) -> Option<Vec<i64>> {
    if graph.inputs().contains(&value) {
        return None;
    }
    let decode = |dtype: DataType, dims: &[usize], data: &[u8]| -> Option<Vec<i64>> {
        if dims.len() > 1 {
            return None;
        }
        let expected_len = if dims.is_empty() { 1 } else { dims[0] };
        match dtype {
            DataType::Int64 => {
                if data.len() != expected_len.checked_mul(8)? {
                    return None;
                }
                data.chunks_exact(8)
                    .map(|c| Some(i64::from_le_bytes(c.try_into().ok()?)))
                    .collect()
            }
            DataType::Int32 => {
                if data.len() != expected_len.checked_mul(4)? {
                    return None;
                }
                data.chunks_exact(4)
                    .map(|c| Some(i64::from(i32::from_le_bytes(c.try_into().ok()?))))
                    .collect()
            }
            _ => None,
        }
    };
    if let Some(weight) = graph.initializers().get(&value) {
        return decode(
            weight.dtype(),
            weight.dims(),
            ctx.initializer_bytes(weight)?,
        );
    }
    let prod = graph.value(value).producer()?;
    let node = graph.node(prod);
    if !is_plain_default_node(node) || node.op_type != "Constant" {
        return None;
    }
    if let Some(Attribute::Tensor(tensor)) = node.attr("value") {
        return decode(tensor.dtype, &tensor.dims, &tensor.data);
    }
    if let Some(ints) = node.attr("value_ints").and_then(Attribute::as_ints) {
        return Some(ints.to_vec());
    }
    if let Some(i) = node.attr("value_int").and_then(Attribute::as_int) {
        return Some(vec![i]);
    }
    None
}

/// Normalize a signed ONNX axis into `0..rank`.
pub(crate) fn norm_axis(axis: i64, rank: usize) -> Option<usize> {
    let r = i64::try_from(rank).ok()?;
    let norm = if axis < 0 { axis.checked_add(r)? } else { axis };
    (0 <= norm && norm < r).then_some(norm as usize)
}

/// Extract the negative suffix axis (`-k`) of a `ReduceMean` node when it
/// has `keepdims=1` and reduces the exact contiguous suffix `rank-k..rank`.
pub(crate) fn reduce_suffix_axis(
    graph: &Graph,
    node: &Node,
    rank: usize,
    ctx: &PassContext,
) -> Option<i64> {
    if !is_plain_default_node(node) || node.op_type != "ReduceMean" {
        return None;
    }
    match node.attr("keepdims") {
        None | Some(Attribute::Int(1)) => {}
        _ => return None,
    }
    let mut axes = if let Some(attribute) = node.attr("axes") {
        attribute.as_ints()?.to_vec()
    } else {
        read_i64_vector(graph, node.inputs().get(1).copied().flatten()?, ctx)?
    };
    if axes.is_empty() {
        return None;
    }
    let rank_i64 = i64::try_from(rank).ok()?;
    for axis in &mut axes {
        if *axis < -rank_i64 || *axis >= rank_i64 {
            return None;
        }
        if *axis < 0 {
            *axis += rank_i64;
        }
    }
    axes.sort_unstable();
    axes.dedup();
    let count = i64::try_from(axes.len()).ok()?;
    let start = rank_i64.checked_sub(count)?;
    if !axes.iter().copied().eq(start..rank_i64) {
        return None;
    }
    Some(-count)
}

/// Verify that `dims` are all provably positive (`> 0`).
pub(crate) fn dims_provably_positive(graph: &Graph, dims: &[Dim]) -> bool {
    !dims.is_empty()
        && dims.iter().all(|dim| match dim {
            Dim::Static(n) => *n > 0,
            Dim::Symbolic(id) => graph
                .symbol_constraints
                .get(id)
                .and_then(|c| c.min)
                .is_some_and(|min| min > 0),
        })
}

/// Verify that `param` provably right-align broadcasts into `target_shape`
/// without expanding `target_shape`.
pub(crate) fn broadcasts_into_without_expanding(
    graph: &Graph,
    param: ValueId,
    target_shape: &[Dim],
) -> bool {
    graph.value(param).tensor_shape().is_some_and(|shape| {
        shape.len() <= target_shape.len()
            && shape
                .iter()
                .rev()
                .zip(target_shape.iter().rev())
                .all(|(src, dst)| src.as_static() == Some(1) || src == dst)
    })
}

/// Create a default-domain standard node tagged with its required opset version
/// (later normalized by [`apply_default_opset_bump`]).
pub(crate) fn make_standard_node(
    op_type: &str,
    required_opset: u64,
    inputs: Vec<Option<ValueId>>,
    outputs: Vec<Option<ValueId>>,
    attributes: HashMap<String, Attribute>,
) -> Node {
    let mut node = Node::new_with_output_slots(NodeId(0), op_type, inputs, outputs);
    node.set_domain("");
    node.version = Some(required_opset as i64);
    node.attributes = attributes;
    node
}

/// Helper: check if `node` is `Mul(x, c) | Mul(c, x)` matching `factor` or
/// `Div(x, c)` matching `divisor`, using `pred` to test the scalar constant.
fn scaled_matches_with(
    graph: &Graph,
    node: &Node,
    x: ValueId,
    divisor: f64,
    factor: f64,
    ctx: &PassContext,
    pred: fn(f64, DataType, f64) -> bool,
) -> bool {
    match node.inputs() {
        [Some(a), Some(b)] if node.op_type == "Div" && *a == x => {
            read_scalar_const_float(graph, *b, x, ctx).is_some_and(|(v, dt)| pred(v, dt, divisor))
        }
        [Some(a), Some(b)] if node.op_type == "Mul" => {
            (*a == x
                && read_scalar_const_float(graph, *b, x, ctx)
                    .is_some_and(|(v, dt)| pred(v, dt, factor)))
                || (*b == x
                    && read_scalar_const_float(graph, *a, x, ctx)
                        .is_some_and(|(v, dt)| pred(v, dt, factor)))
        }
        _ => false,
    }
}

fn scaled_matches_exact(
    graph: &Graph,
    node: &Node,
    x: ValueId,
    divisor: f64,
    factor: f64,
    ctx: &PassContext,
) -> bool {
    scaled_matches_with(graph, node, x, divisor, factor, ctx, |v, _, e| {
        exact_const(v, e)
    })
}

fn scaled_matches_rounded(
    graph: &Graph,
    node: &Node,
    x: ValueId,
    divisor: f64,
    factor: f64,
    ctx: &PassContext,
) -> bool {
    scaled_matches_with(graph, node, x, divisor, factor, ctx, rounded_const)
}

/// Check if `node` is `Cast` to `target_dtype`.
pub(crate) fn is_cast_to(node: &Node, target: DataType) -> bool {
    is_plain_default_node(node)
        && node.op_type == "Cast"
        && node.attr("to").and_then(Attribute::as_int) == Some(target as i64)
}

/// Check if `node` is a scalar `Mul(a, c) | Mul(c, a) | Div(a, c)` and return
/// the effective multiplicative scale `f32` (finite).
pub(crate) fn extract_scalar_scale(
    graph: &Graph,
    operand: ValueId,
    node: &Node,
    ctx: &PassContext,
) -> Option<f32> {
    if !is_plain_default_node(node) {
        return None;
    }
    let [Some(a), Some(b)] = node.inputs() else {
        return None;
    };
    let val = if node.op_type == "Div" {
        if *a != operand {
            return None;
        }
        let (divisor, _) = read_scalar_const_float(graph, *b, operand, ctx)?;
        if divisor == 0.0 || !divisor.is_finite() {
            return None;
        }
        1.0 / divisor
    } else if node.op_type == "Mul" {
        let constant = if *a == operand {
            *b
        } else if *b == operand {
            *a
        } else {
            return None;
        };
        let (factor, _) = read_scalar_const_float(graph, constant, operand, ctx)?;
        factor
    } else {
        return None;
    };
    let scale = val as f32;
    scale.is_finite().then_some(scale)
}

/// Verify that all intermediate values produced by `nodes` (other than
/// `external_outputs`) do not escape to graph outputs, external consumers, or
/// descendant subgraph lexical captures.
pub(crate) fn region_is_closed(
    session: &MatchSession<'_>,
    nodes: &[NodeId],
    external_outputs: &[ValueId],
) -> bool {
    session
        .first_escaping_use(nodes, external_outputs)
        .is_none()
}

/// Apply a list of disjoint `(old_nodes, new_nodes)` replacements while
/// pinning all retained outputs so `Graph::gc_value_if_orphan` cannot delete a
/// `ValueId` whose only consumer is a lexical capture in a descendant subgraph.
pub(crate) fn apply_group_replacements(
    graph: &mut Graph,
    groups: Vec<(Vec<NodeId>, Vec<Node>)>,
) -> bool {
    if groups.is_empty() {
        return false;
    }
    let saved_outputs = graph.outputs().to_vec();
    let mut pinned: HashSet<ValueId> = saved_outputs.iter().copied().collect();
    for (_, new_nodes) in &groups {
        for node in new_nodes {
            for out in node.output_values() {
                if pinned.insert(out) {
                    graph.add_output(out);
                }
            }
        }
    }
    for (old_nodes, new_nodes) in groups {
        for id in old_nodes {
            graph.remove_node(id);
        }
        for node in new_nodes {
            graph.insert_node(node);
        }
    }
    graph.set_outputs(saved_outputs);
    true
}

/// Apply a list of disjoint `(old_nodes, new_node)` replacements in one batch.
pub(crate) fn apply_batch_replacements(
    graph: &mut Graph,
    replacements: Vec<(Vec<NodeId>, Node)>,
) -> bool {
    let groups = replacements
        .into_iter()
        .map(|(old_nodes, new_node)| (old_nodes, vec![new_node]))
        .collect();
    apply_group_replacements(graph, groups)
}

/// Helper: check `node` has all inputs/outputs with matching dtype.
fn all_nodes_same_dtype(graph: &Graph, nodes: &[NodeId], dtype: DataType) -> bool {
    nodes.iter().all(|&id| {
        let node = graph.node(id);
        node.input_values()
            .chain(node.output_values())
            .all(|v| graph.value(v).dtype() == dtype)
    })
}

/// Helper: check `node` has all outputs with matching dtype.
pub(crate) fn all_outputs_dtype(graph: &Graph, nodes: &[NodeId], dtype: DataType) -> bool {
    nodes.iter().all(|&id| {
        graph
            .node(id)
            .output_values()
            .all(|v| graph.value(v).dtype() == dtype)
    })
}

/// Helper: check if `value` is a constant initializer whose data is all zeros.
pub(crate) fn is_all_zero_const(graph: &Graph, value: ValueId, ctx: &PassContext) -> bool {
    if graph.inputs().contains(&value) {
        return false;
    }
    if let Some(weight) = graph.initializers().get(&value) {
        return ctx
            .initializer_bytes(weight)
            .is_some_and(|bytes| bytes.iter().all(|&b| b == 0));
    }
    if let Some(prod) = graph.value(value).producer() {
        let node = graph.node(prod);
        if is_plain_default_node(node) && node.op_type == "ConstantOfShape" {
            return match node.attr("value") {
                None => true,
                Some(Attribute::Tensor(t)) => t.data.iter().all(|&b| b == 0),
                _ => false,
            };
        }
        if is_plain_default_node(node)
            && node.op_type == "Constant"
            && let Some(Attribute::Tensor(t)) = node.attr("value")
        {
            return t.data.iter().all(|&b| b == 0);
        }
    }
    false
}

/// Helper: check if `value` is an inline f32/f16/bf16 tensor where two halves
/// along the last axis are byte-identical (for constant duplicated cos/sin).
pub(crate) fn slice_duplicated_const_half(
    graph: &Graph,
    value: ValueId,
    half: usize,
    ctx: &PassContext,
) -> Option<(DataType, Vec<usize>, Vec<u8>)> {
    if graph.inputs().contains(&value) {
        return None;
    }
    let (dtype, dims, bytes): (DataType, Vec<usize>, &[u8]) =
        if let Some(weight) = graph.initializers().get(&value) {
            (
                weight.dtype(),
                weight.dims().to_vec(),
                ctx.initializer_bytes(weight)?,
            )
        } else {
            let prod = graph.value(value).producer()?;
            let node = graph.node(prod);
            if !is_plain_default_node(node) || node.op_type != "Constant" {
                return None;
            }
            let Attribute::Tensor(t) = node.attr("value")? else {
                return None;
            };
            (t.dtype, t.dims.clone(), t.data.as_slice())
        };
    let elem_bytes = dtype.byte_size();
    if elem_bytes == 0 {
        return None;
    }
    let &last = dims.last()?;
    if last != 2 * half || half == 0 {
        return None;
    }
    let rows = onnx_runtime_ir::checked_numel(&dims[..dims.len() - 1])?;
    let row_bytes = last.checked_mul(elem_bytes)?;
    let half_bytes = half.checked_mul(elem_bytes)?;
    if bytes.len() != rows.checked_mul(row_bytes)? {
        return None;
    }
    let mut out = Vec::with_capacity(rows.checked_mul(half_bytes)?);
    for r in 0..rows {
        let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
        let (first, second) = row.split_at(half_bytes);
        if first != second {
            return None;
        }
        out.extend_from_slice(first);
    }
    let mut new_dims = dims;
    *new_dims.last_mut()? = half;
    Some((dtype, new_dims, out))
}

/// Helper: insert an inline initializer tensor into `graph`.
pub(crate) fn insert_inline_initializer(
    graph: &mut Graph,
    name: String,
    dtype: DataType,
    dims: Vec<usize>,
    data: Vec<u8>,
) -> ValueId {
    let shape = onnx_runtime_ir::static_shape(dims.iter().copied());
    let vid = graph.create_named_value(name, dtype, shape);
    graph.set_initializer(
        vid,
        WeightRef::Inline(onnx_runtime_ir::TensorData::from_raw(dtype, dims, data).into()),
    );
    vid
}

// ─── 1. Swish (ai.onnx::Swish, opset 24) ────────────────────────────────────

static SWISH_ALPHA_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardSwishAlpha",
        "(x, alpha) => {
            scaled = Mul(x, alpha) | Mul(alpha, x)
            sig = Sigmoid(scaled)
            out = Mul(x, sig) | Mul(sig, x)
            return out
        }",
        "sig",
    )
    .expect("built-in Swish(alpha) rule must compile")
});

static SWISH_SILU_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardSwishSiLU",
        "(x) => {
            sig = Sigmoid(x)
            out = Mul(x, sig) | Mul(sig, x)
            return out
        }",
        "sig",
    )
    .expect("built-in Swish/SiLU rule must compile")
});

fn fuse_swish(graph: &mut Graph, ctx: &PassContext) -> Result<bool> {
    if !has_op(graph, "Sigmoid") {
        return Ok(false);
    }
    let mut changed = false;

    // Pass 1: Swish with explicit scalar alpha: x * Sigmoid(alpha * x).
    {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in SWISH_ALPHA_RULE.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) || !all_plain_default(graph, nodes) {
                    continue;
                }
                let x = capture_value(&matched, "x")?;
                let alpha_val = capture_value(&matched, "alpha")?;
                let out = capture_value(&matched, "out")?;
                let sig_node = graph.node(capture_node(&matched, "sig")?);
                let dtype = graph.value(x).dtype();
                if !is_supported_float(dtype)
                    || !sig_node.attributes.is_empty()
                    || !all_nodes_same_dtype(graph, nodes, dtype)
                {
                    continue;
                }
                let Some((alpha_f64, _)) = read_scalar_const_float(graph, alpha_val, x, ctx) else {
                    continue;
                };
                let alpha = alpha_f64 as f32;
                if !alpha.is_finite() {
                    continue;
                }
                let mut attrs = HashMap::new();
                if alpha != 1.0 {
                    attrs.insert("alpha".into(), Attribute::Float(alpha));
                }
                let fused =
                    make_standard_node("Swish", OPSET_SWISH, vec![Some(x)], vec![Some(out)], attrs);
                claimed.extend(nodes.iter().copied());
                plans.push((nodes.to_vec(), fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }

    // Pass 2: Plain SiLU: x * Sigmoid(x) -> Swish (default alpha=1.0).
    {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in SWISH_SILU_RULE.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) || !all_plain_default(graph, nodes) {
                    continue;
                }
                let x = capture_value(&matched, "x")?;
                let out = capture_value(&matched, "out")?;
                let sig_node = graph.node(capture_node(&matched, "sig")?);
                let dtype = graph.value(x).dtype();
                if !is_supported_float(dtype)
                    || !sig_node.attributes.is_empty()
                    || !all_nodes_same_dtype(graph, nodes, dtype)
                {
                    continue;
                }
                let fused = make_standard_node(
                    "Swish",
                    OPSET_SWISH,
                    vec![Some(x)],
                    vec![Some(out)],
                    HashMap::new(),
                );
                claimed.extend(nodes.iter().copied());
                plans.push((nodes.to_vec(), fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }

    Ok(changed)
}

// ─── 2. Gelu (ai.onnx::Gelu, opset 20) ──────────────────────────────────────

static GELU_ERF_HALF_FIRST: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardGeluErfHalfFirst",
        "(x, inner_c, half_c, one_c) => {
            inner = Div(x, inner_c) | Mul(x, inner_c) | Mul(inner_c, x)
            erf = Erf(inner)
            plus_one = Add(erf, one_c) | Add(one_c, erf)
            half = Mul(x, half_c) | Mul(half_c, x) | Div(x, half_c)
            out = Mul(half, plus_one) | Mul(plus_one, half)
            return out
        }",
        "erf",
    )
    .expect("built-in Gelu(erf, half-first) rule must compile")
});

static GELU_ERF_MUL_FIRST: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardGeluErfMulFirst",
        "(x, inner_c, half_c, one_c) => {
            inner = Div(x, inner_c) | Mul(x, inner_c) | Mul(inner_c, x)
            erf = Erf(inner)
            plus_one = Add(erf, one_c) | Add(one_c, erf)
            mid = Mul(x, plus_one) | Mul(plus_one, x)
            out = Mul(mid, half_c) | Mul(half_c, mid) | Div(mid, half_c)
            return out
        }",
        "erf",
    )
    .expect("built-in Gelu(erf, mul-first) rule must compile")
});

static GELU_ERF_HALF_PLUS_ONE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardGeluErfHalfPlusOne",
        "(x, inner_c, half_c, one_c) => {
            inner = Div(x, inner_c) | Mul(x, inner_c) | Mul(inner_c, x)
            erf = Erf(inner)
            plus_one = Add(erf, one_c) | Add(one_c, erf)
            mid = Mul(plus_one, half_c) | Mul(half_c, plus_one) | Div(plus_one, half_c)
            out = Mul(x, mid) | Mul(mid, x)
            return out
        }",
        "erf",
    )
    .expect("built-in Gelu(erf, half-plus-one) rule must compile")
});

static GELU_TANH_INNER_POW: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(x, three_c, coeff_c, k_c) => {
            x3 = Pow(x, three_c)
            cx3 = Mul(x3, coeff_c) | Mul(coeff_c, x3)
            poly = Add(x, cx3) | Add(cx3, x)
            arg = Mul(poly, k_c) | Mul(k_c, poly)
            t = Tanh(arg)
            return t
        }",
    )
    .expect("built-in Gelu(tanh inner pow) pattern must compile")
});

static GELU_TANH_INNER_MUL_CUBE: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(
        "(x, coeff_c, k_c) => {
            x2 = Mul(x, x)
            x3 = Mul(x2, x) | Mul(x, x2)
            cx3 = Mul(x3, coeff_c) | Mul(coeff_c, x3)
            poly = Add(x, cx3) | Add(cx3, x)
            arg = Mul(poly, k_c) | Mul(k_c, poly)
            t = Tanh(arg)
            return t
        }",
    )
    .expect("built-in Gelu(tanh inner mul-cube) pattern must compile")
});

static GELU_TANH_OUTER_HALF_FIRST: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardGeluTanhOuterHalfFirst",
        "(x, t, one_c, half_c) => {
            plus_one = Add(t, one_c) | Add(one_c, t)
            half = Mul(x, half_c) | Mul(half_c, x) | Div(x, half_c)
            out = Mul(half, plus_one) | Mul(plus_one, half)
            return out
        }",
        "out",
    )
    .expect("built-in Gelu(tanh outer half-first) rule must compile")
});

static GELU_TANH_OUTER_MUL_FIRST: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardGeluTanhOuterMulFirst",
        "(x, t, one_c, half_c) => {
            plus_one = Add(t, one_c) | Add(one_c, t)
            mid = Mul(x, plus_one) | Mul(plus_one, x)
            out = Mul(mid, half_c) | Mul(half_c, mid) | Div(mid, half_c)
            return out
        }",
        "out",
    )
    .expect("built-in Gelu(tanh outer mul-first) rule must compile")
});

static GELU_TANH_OUTER_HALF_PLUS_ONE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardGeluTanhOuterHalfPlusOne",
        "(x, t, one_c, half_c) => {
            plus_one = Add(t, one_c) | Add(one_c, t)
            mid = Mul(plus_one, half_c) | Mul(half_c, plus_one) | Div(plus_one, half_c)
            out = Mul(x, mid) | Mul(mid, x)
            return out
        }",
        "out",
    )
    .expect("built-in Gelu(tanh outer half-plus-one) rule must compile")
});

fn validate_erf_gelu_match(
    graph: &Graph,
    matched: &Match<'_>,
    half_node_name: &str,
    half_operand_name: &str,
    ctx: &PassContext,
) -> Result<Option<(ValueId, ValueId)>> {
    let nodes = matched.nodes();
    if !all_plain_default(graph, nodes) {
        return Ok(None);
    }
    let x = capture_value(matched, "x")?;
    let out = capture_value(matched, "out")?;
    let dtype = graph.value(x).dtype();
    if !is_supported_float(dtype) || !all_outputs_dtype(graph, nodes, dtype) {
        return Ok(None);
    }
    let inner_node = graph.node(capture_node(matched, "inner")?);
    let erf_out = capture_value(matched, "erf")?;
    let one_c = capture_value(matched, "one_c")?;
    let half_node = graph.node(capture_node(matched, half_node_name)?);
    let half_operand = capture_value(matched, half_operand_name)?;

    if !scaled_matches_rounded(graph, inner_node, x, SQRT_2, FRAC_1_SQRT_2, ctx)
        || !scaled_matches_exact(graph, half_node, half_operand, 2.0, 0.5, ctx)
    {
        return Ok(None);
    }
    let Some((one_val, _)) = read_scalar_const_float(graph, one_c, erf_out, ctx) else {
        return Ok(None);
    };
    if !exact_const(one_val, 1.0) {
        return Ok(None);
    }
    Ok(Some((x, out)))
}

fn validate_tanh_gelu_inner(
    graph: &Graph,
    matched: &Match<'_>,
    has_pow: bool,
    ctx: &PassContext,
) -> Result<Option<(ValueId, ValueId, Vec<NodeId>)>> {
    let nodes = matched.nodes();
    if !all_plain_default(graph, nodes) {
        return Ok(None);
    }
    let x = capture_value(matched, "x")?;
    let t_out = capture_value(matched, "t")?;
    let dtype = graph.value(x).dtype();
    if !is_supported_float(dtype) || !all_outputs_dtype(graph, nodes, dtype) {
        return Ok(None);
    }
    if has_pow {
        let three_c = capture_value(matched, "three_c")?;
        let Some((three_val, _)) = read_scalar_const_float(graph, three_c, x, ctx) else {
            return Ok(None);
        };
        if !exact_const(three_val, 3.0) {
            return Ok(None);
        }
    }
    let x3 = capture_value(matched, "x3")?;
    let coeff_c = capture_value(matched, "coeff_c")?;
    let poly = capture_value(matched, "poly")?;
    let k_c = capture_value(matched, "k_c")?;
    let Some((coeff_val, coeff_dt)) = read_scalar_const_float(graph, coeff_c, x3, ctx) else {
        return Ok(None);
    };
    let Some((k_val, k_dt)) = read_scalar_const_float(graph, k_c, poly, ctx) else {
        return Ok(None);
    };
    if !rounded_const(coeff_val, coeff_dt, TANH_GELU_CUBIC_COEFF)
        || !rounded_const(k_val, k_dt, SQRT_2_OVER_PI)
    {
        return Ok(None);
    }
    Ok(Some((x, t_out, nodes.to_vec())))
}

fn fuse_gelu(graph: &mut Graph, ctx: &PassContext) -> Result<bool> {
    let mut changed = false;

    if has_op(graph, "Erf") {
        let erf_rules: &[(&RecognitionRule, &str, &str)] = &[
            (&GELU_ERF_HALF_FIRST, "half", "x"),
            (&GELU_ERF_MUL_FIRST, "out", "mid"),
            (&GELU_ERF_HALF_PLUS_ONE, "mid", "plus_one"),
        ];
        for &(rule, half_node, half_operand) in erf_rules {
            let replacements = {
                let session = MatchSession::new(graph)?;
                let mut claimed = HashSet::new();
                let mut plans = Vec::new();
                for (_anchor, matched) in rule.candidates(&session)? {
                    let nodes = matched.nodes();
                    if nodes.iter().any(|n| claimed.contains(n)) {
                        continue;
                    }
                    let Some((x, out)) =
                        validate_erf_gelu_match(graph, &matched, half_node, half_operand, ctx)?
                    else {
                        continue;
                    };
                    let fused = make_standard_node(
                        "Gelu",
                        OPSET_GELU,
                        vec![Some(x)],
                        vec![Some(out)],
                        HashMap::new(),
                    );
                    claimed.extend(nodes.iter().copied());
                    plans.push((nodes.to_vec(), fused));
                }
                plans
            };
            if apply_batch_replacements(graph, replacements) {
                changed = true;
            }
        }
    }

    if has_op(graph, "Tanh") {
        let outer_rules: &[(&RecognitionRule, &str, &str)] = &[
            (&GELU_TANH_OUTER_HALF_FIRST, "half", "x"),
            (&GELU_TANH_OUTER_MUL_FIRST, "out", "mid"),
            (&GELU_TANH_OUTER_HALF_PLUS_ONE, "mid", "plus_one"),
        ];
        for &(outer_rule, half_node_name, half_operand_name) in outer_rules {
            let replacements = {
                let session = MatchSession::new(graph)?;
                let mut inner_by_t: HashMap<ValueId, (ValueId, Vec<NodeId>)> = HashMap::new();
                let opts = MatchOptions {
                    boundary: BoundaryPolicy::OrtBoundary,
                    budget_scope: MatchBudgetScope::Root,
                    ..Default::default()
                };
                for &(inner_pat, has_pow) in &[
                    (&*GELU_TANH_INNER_POW, true),
                    (&*GELU_TANH_INNER_MUL_CUBE, false),
                ] {
                    for m in session.find_matches(inner_pat, opts)? {
                        if let Some((x, t_out, nodes)) =
                            validate_tanh_gelu_inner(graph, &m, has_pow, ctx)?
                        {
                            inner_by_t.entry(t_out).or_insert((x, nodes));
                        }
                    }
                }
                let mut claimed = HashSet::new();
                let mut plans = Vec::new();
                for (_anchor, outer_m) in outer_rule.candidates(&session)? {
                    let outer_nodes = outer_m.nodes();
                    if outer_nodes.iter().any(|n| claimed.contains(n))
                        || !all_plain_default(graph, outer_nodes)
                    {
                        continue;
                    }
                    let x = capture_value(&outer_m, "x")?;
                    let t = capture_value(&outer_m, "t")?;
                    let out = capture_value(&outer_m, "out")?;
                    let Some((inner_x, inner_nodes)) = inner_by_t.get(&t) else {
                        continue;
                    };
                    if *inner_x != x || inner_nodes.iter().any(|n| claimed.contains(n)) {
                        continue;
                    }
                    let dtype = graph.value(x).dtype();
                    if !is_supported_float(dtype) || !all_outputs_dtype(graph, outer_nodes, dtype) {
                        continue;
                    }
                    let one_c = capture_value(&outer_m, "one_c")?;
                    let Some((one_val, _)) = read_scalar_const_float(graph, one_c, t, ctx) else {
                        continue;
                    };
                    let half_node = graph.node(capture_node(&outer_m, half_node_name)?);
                    let half_operand = capture_value(&outer_m, half_operand_name)?;
                    if !exact_const(one_val, 1.0)
                        || !scaled_matches_exact(graph, half_node, half_operand, 2.0, 0.5, ctx)
                    {
                        continue;
                    }
                    let mut combined = inner_nodes.clone();
                    combined.extend_from_slice(outer_nodes);
                    combined.sort_unstable();
                    combined.dedup();
                    if !region_is_closed(&session, &combined, &[out]) {
                        continue;
                    }
                    let attrs =
                        HashMap::from([("approximate".into(), Attribute::String("tanh".into()))]);
                    let fused = make_standard_node(
                        "Gelu",
                        OPSET_GELU,
                        vec![Some(x)],
                        vec![Some(out)],
                        attrs,
                    );
                    claimed.extend(combined.iter().copied());
                    plans.push((combined, fused));
                }
                plans
            };
            if apply_batch_replacements(graph, replacements) {
                changed = true;
            }
        }
    }

    Ok(changed)
}

// ─── 3. LayerNormalization (ai.onnx::LayerNormalization, opset 17) ──────────

static LAYERNORM_POW_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardLayerNormPowBias",
        "(x, power, eps, scale, bias, axes:slots[0:*], vaxes:slots[0:*]) => {
            mean = ReduceMean(x, ...axes)
            diff = Sub(x, mean)
            square = Pow(diff, power)
            variance = ReduceMean(square, ...vaxes)
            variance_eps = Add(variance, eps) | Add(eps, variance)
            std = Sqrt(variance_eps)
            numerator = diff | Sub(x, mean)
            norm = Div(numerator, std)
            scaled = Mul(norm, scale) | Mul(scale, norm)
            out = Add(scaled, bias) | Add(bias, scaled)
            return out
        }",
        "mean",
    )
    .expect("built-in LayerNorm(pow, bias) rule must compile")
});

static LAYERNORM_MUL_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardLayerNormMulBias",
        "(x, eps, scale, bias, axes:slots[0:*], vaxes:slots[0:*]) => {
            mean = ReduceMean(x, ...axes)
            diff = Sub(x, mean)
            square = Mul(diff, diff)
            variance = ReduceMean(square, ...vaxes)
            variance_eps = Add(variance, eps) | Add(eps, variance)
            std = Sqrt(variance_eps)
            numerator = diff | Sub(x, mean)
            norm = Div(numerator, std)
            scaled = Mul(norm, scale) | Mul(scale, norm)
            out = Add(scaled, bias) | Add(bias, scaled)
            return out
        }",
        "mean",
    )
    .expect("built-in LayerNorm(mul, bias) rule must compile")
});

static LAYERNORM_RSQRT_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardLayerNormRsqrtBias",
        "(x, power:value | None, eps, scale, bias, axes:slots[0:*], vaxes:slots[0:*]) => {
            mean = ReduceMean(x, ...axes)
            diff = Sub(x, mean)
            square = Pow(diff, power) | Mul(diff, diff)
            variance = ReduceMean(square, ...vaxes)
            variance_eps = Add(variance, eps) | Add(eps, variance)
            std = Sqrt(variance_eps)
            inv_std = Reciprocal(std)
            norm = Mul(diff, inv_std) | Mul(inv_std, diff)
            scaled = Mul(norm, scale) | Mul(scale, norm)
            out = Add(scaled, bias) | Add(bias, scaled)
            return out
        }",
        "mean",
    )
    .expect("built-in LayerNorm(rsqrt, bias) rule must compile")
});

static LAYERNORM_NO_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardLayerNormNoBias",
        "(x, power:value | None, eps, scale, axes:slots[0:*], vaxes:slots[0:*]) => {
            mean = ReduceMean(x, ...axes)
            diff = Sub(x, mean)
            square = Pow(diff, power) | Mul(diff, diff)
            variance = ReduceMean(square, ...vaxes)
            variance_eps = Add(variance, eps) | Add(eps, variance)
            std = Sqrt(variance_eps)
            numerator = diff | Sub(x, mean)
            norm = Div(numerator, std)
            out = Mul(norm, scale) | Mul(scale, norm)
            return out
        }",
        "mean",
    )
    .expect("built-in LayerNorm(no-bias) rule must compile")
});

static LAYERNORM_CAST_STASH_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardLayerNormCastStashBias",
        "(x, power:value | None, eps, scale, bias, axes:slots[0:*], vaxes:slots[0:*]) => {
            x_f32 = Cast(x)
            mean = ReduceMean(x_f32, ...axes)
            diff = Sub(x_f32, mean)
            square = Pow(diff, power) | Mul(diff, diff)
            variance = ReduceMean(square, ...vaxes)
            variance_eps = Add(variance, eps) | Add(eps, variance)
            std = Sqrt(variance_eps)
            numerator = diff | Sub(x_f32, mean)
            norm_f32 = Div(numerator, std)
            norm = Cast(norm_f32)
            scaled = Mul(norm, scale) | Mul(scale, norm)
            out = Add(scaled, bias) | Add(bias, scaled)
            return out
        }",
        "mean",
    )
    .expect("built-in LayerNorm(cast-stash, bias) rule must compile")
});

fn validate_layernorm_match(
    graph: &Graph,
    matched: &Match<'_>,
    has_bias: bool,
    has_cast_stash: bool,
    ctx: &PassContext,
) -> Result<Option<Node>> {
    let nodes = matched.nodes();
    if !all_plain_default(graph, nodes) {
        return Ok(None);
    }
    let x = capture_value(matched, "x")?;
    let scale = capture_value(matched, "scale")?;
    let out = capture_value(matched, "out")?;
    let eps_val = capture_value(matched, "eps")?;
    let var_val = capture_value(matched, "variance")?;
    let mean_node = graph.node(capture_node(matched, "mean")?);
    let var_node = graph.node(capture_node(matched, "variance")?);
    let square_node = graph.node(capture_node(matched, "square")?);

    let x_dtype = graph.value(x).dtype();
    if !is_supported_float(x_dtype) || graph.value(out).dtype() != x_dtype {
        return Ok(None);
    }
    if has_cast_stash {
        if x_dtype == DataType::Float32 {
            return Ok(None);
        }
        let upcast = graph.node(capture_node(matched, "x_f32")?);
        let downcast = graph.node(capture_node(matched, "norm")?);
        if !is_cast_to(upcast, DataType::Float32) || !is_cast_to(downcast, x_dtype) {
            return Ok(None);
        }
    } else if x_dtype != DataType::Float32 {
        // Without explicit FP32 upcast, variance/mean were computed in half
        // precision rather than stash_type=1 (FLOAT). Keep unfused to preserve
        // exact rounding precision.
        return Ok(None);
    }

    if graph.value(scale).dtype() != x_dtype {
        return Ok(None);
    }
    let bias = if has_bias {
        let b = capture_value(matched, "bias")?;
        if graph.value(b).dtype() != x_dtype {
            return Ok(None);
        }
        Some(b)
    } else {
        None
    };

    if square_node.op_type == "Pow" {
        let diff = capture_value(matched, "diff")?;
        let Some(power_val) = square_node.inputs().get(1).copied().flatten() else {
            return Ok(None);
        };
        let Some((p, _)) = read_scalar_const_float(graph, power_val, diff, ctx) else {
            return Ok(None);
        };
        if !exact_const(p, 2.0) {
            return Ok(None);
        }
    }

    let Some((eps_f64, _)) = read_scalar_const_float(graph, eps_val, var_val, ctx) else {
        return Ok(None);
    };
    let epsilon = eps_f64 as f32;
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Ok(None);
    }

    let Some(x_shape) = graph.value(x).tensor_shape() else {
        return Ok(None);
    };
    let Some(axis) = reduce_suffix_axis(graph, mean_node, x_shape.len(), ctx) else {
        return Ok(None);
    };
    if reduce_suffix_axis(graph, var_node, x_shape.len(), ctx) != Some(axis) {
        return Ok(None);
    }
    let Some(start) = norm_axis(axis, x_shape.len()) else {
        return Ok(None);
    };
    if !dims_provably_positive(graph, &x_shape[start..]) {
        return Ok(None);
    }
    if !broadcasts_into_without_expanding(graph, scale, x_shape) {
        return Ok(None);
    }
    if let Some(b) = bias
        && !broadcasts_into_without_expanding(graph, b, x_shape)
    {
        return Ok(None);
    }

    let mut inputs = vec![Some(x), Some(scale)];
    if let Some(b) = bias {
        inputs.push(Some(b));
    }
    let attrs = HashMap::from([
        ("axis".into(), Attribute::Int(axis)),
        ("epsilon".into(), Attribute::Float(epsilon)),
        ("stash_type".into(), Attribute::Int(1)),
    ]);
    Ok(Some(make_standard_node(
        "LayerNormalization",
        OPSET_LAYER_NORM,
        inputs,
        vec![Some(out)],
        attrs,
    )))
}

fn fuse_layer_norm(graph: &mut Graph, ctx: &PassContext) -> Result<bool> {
    if !has_op(graph, "ReduceMean") || !has_op(graph, "Sqrt") {
        return Ok(false);
    }
    let mut changed = false;
    let rules: &[(&RecognitionRule, bool, bool)] = &[
        (&LAYERNORM_CAST_STASH_BIAS, true, true),
        (&LAYERNORM_POW_BIAS, true, false),
        (&LAYERNORM_MUL_BIAS, true, false),
        (&LAYERNORM_RSQRT_BIAS, true, false),
        (&LAYERNORM_NO_BIAS, false, false),
    ];
    for &(rule, has_bias, has_cast_stash) in rules {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in rule.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let Some(fused) =
                    validate_layernorm_match(graph, &matched, has_bias, has_cast_stash, ctx)?
                else {
                    continue;
                };
                claimed.extend(nodes.iter().copied());
                plans.push((nodes.to_vec(), fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }
    Ok(changed)
}

// ─── 4. RMSNormalization (ai.onnx::RMSNormalization, opset 23) ──────────────

static RMSNORM_DIV: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormDiv",
        "(x, power:value | None, eps, scale, axes:slots[0:*]) => {
            sq = Pow(x, power) | Mul(x, x)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            norm = Div(x, rms)
            out = Mul(norm, scale) | Mul(scale, norm)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(div) rule must compile")
});

static RMSNORM_RSQRT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormRsqrt",
        "(x, power:value | None, eps, scale, axes:slots[0:*]) => {
            sq = Pow(x, power) | Mul(x, x)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            inv = Reciprocal(rms)
            norm = Mul(x, inv) | Mul(inv, x)
            out = Mul(norm, scale) | Mul(scale, norm)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(rsqrt) rule must compile")
});

static RMSNORM_ONE_DIV_SQRT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormOneDivSqrt",
        "(x, power:value | None, eps, one, scale, axes:slots[0:*]) => {
            sq = Pow(x, power) | Mul(x, x)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            inv = Div(one, rms)
            norm = Mul(x, inv) | Mul(inv, x)
            out = Mul(norm, scale) | Mul(scale, norm)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(1/sqrt) rule must compile")
});

static RMSNORM_CAST_DOWN_BEFORE_SCALE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormCastDownBeforeScale",
        "(x, power:value | None, eps, scale, axes:slots[0:*]) => {
            x_f32 = Cast(x)
            sq = Pow(x_f32, power) | Mul(x_f32, x_f32)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            norm_f32 = Div(x_f32, rms)
            norm = Cast(norm_f32)
            out = Mul(norm, scale) | Mul(scale, norm)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(cast-down-before-scale) rule must compile")
});

static RMSNORM_RSQRT_CAST_DOWN_BEFORE_SCALE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormRsqrtCastDownBeforeScale",
        "(x, power:value | None, eps, scale, axes:slots[0:*]) => {
            x_f32 = Cast(x)
            sq = Pow(x_f32, power) | Mul(x_f32, x_f32)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            inv = Reciprocal(rms)
            norm_f32 = Mul(x_f32, inv) | Mul(inv, x_f32)
            norm = Cast(norm_f32)
            out = Mul(norm, scale) | Mul(scale, norm)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(rsqrt-cast-down-before-scale) rule must compile")
});

static RMSNORM_CAST_DOWN_AFTER_SCALE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormCastDownAfterScale",
        "(x, power:value | None, eps, scale, axes:slots[0:*]) => {
            x_f32 = Cast(x)
            sq = Pow(x_f32, power) | Mul(x_f32, x_f32)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            norm_f32 = Div(x_f32, rms)
            scaled_f32 = Mul(norm_f32, scale) | Mul(scale, norm_f32)
            out = Cast(scaled_f32)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(cast-down-after-scale) rule must compile")
});

static RMSNORM_RSQRT_CAST_DOWN_AFTER_SCALE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRmsNormRsqrtCastDownAfterScale",
        "(x, power:value | None, eps, scale, axes:slots[0:*]) => {
            x_f32 = Cast(x)
            sq = Pow(x_f32, power) | Mul(x_f32, x_f32)
            mean = ReduceMean(sq, ...axes)
            var_eps = Add(mean, eps) | Add(eps, mean)
            rms = Sqrt(var_eps)
            inv = Reciprocal(rms)
            norm_f32 = Mul(x_f32, inv) | Mul(inv, x_f32)
            scaled_f32 = Mul(norm_f32, scale) | Mul(scale, norm_f32)
            out = Cast(scaled_f32)
            return out
        }",
        "mean",
    )
    .expect("built-in RMSNorm(rsqrt-cast-down-after-scale) rule must compile")
});

#[derive(Clone, Copy)]
enum RmsCastMode {
    None,
    DownBeforeScale,
    DownAfterScale,
}

fn validate_rmsnorm_match(
    graph: &Graph,
    matched: &Match<'_>,
    cast_mode: RmsCastMode,
    has_one_div: bool,
    ctx: &PassContext,
) -> Result<Option<(Vec<NodeId>, Node)>> {
    let nodes = matched.nodes();
    if !all_plain_default(graph, nodes) {
        return Ok(None);
    }
    let x = capture_value(matched, "x")?;
    let mut scale = capture_value(matched, "scale")?;
    let out = capture_value(matched, "out")?;
    let eps_val = capture_value(matched, "eps")?;
    let mean_val = capture_value(matched, "mean")?;
    let mean_node = graph.node(capture_node(matched, "mean")?);
    let sq_node = graph.node(capture_node(matched, "sq")?);

    let x_dtype = graph.value(x).dtype();
    if !is_supported_float(x_dtype) || graph.value(out).dtype() != x_dtype {
        return Ok(None);
    }

    let mut extra_nodes = Vec::new();
    match cast_mode {
        RmsCastMode::None => {
            // Require FP32 for no-cast path so stash_type=1 (FLOAT) is exact.
            if x_dtype != DataType::Float32 || graph.value(scale).dtype() != DataType::Float32 {
                return Ok(None);
            }
        }
        RmsCastMode::DownBeforeScale => {
            if x_dtype == DataType::Float32 {
                return Ok(None);
            }
            let upcast = graph.node(capture_node(matched, "x_f32")?);
            let downcast = graph.node(capture_node(matched, "norm")?);
            if !is_cast_to(upcast, DataType::Float32) || !is_cast_to(downcast, x_dtype) {
                return Ok(None);
            }
            if graph.value(scale).dtype() != x_dtype {
                return Ok(None);
            }
        }
        RmsCastMode::DownAfterScale => {
            if x_dtype == DataType::Float32 {
                return Ok(None);
            }
            let upcast = graph.node(capture_node(matched, "x_f32")?);
            let downcast = graph.node(capture_node(matched, "out")?);
            if !is_cast_to(upcast, DataType::Float32) || !is_cast_to(downcast, x_dtype) {
                return Ok(None);
            }
            // If `scale` was upcast from `x_dtype` to FP32 solely for this
            // multiply, unwrap the Cast so standard RMSNormalization takes the
            // native-dtype scale directly.
            if let Some(scale_prod) = graph.value(scale).producer() {
                let sn = graph.node(scale_prod);
                if is_cast_to(sn, DataType::Float32)
                    && let [Some(raw_scale)] = sn.inputs()
                    && graph.value(*raw_scale).dtype() == x_dtype
                {
                    scale = *raw_scale;
                    if graph.consumers(capture_value(matched, "scale")?)
                        == [capture_node(matched, "scaled_f32")?]
                        && !graph
                            .value(capture_value(matched, "scale")?)
                            .is_graph_output()
                    {
                        extra_nodes.push(scale_prod);
                    }
                }
            }
            // Standard `ai.onnx::RMSNormalization` derives output dtype from
            // `scale`, so only absorb the trailing downcast when `scale` also
            // has `x_dtype` (natively or after unwrapping `Cast(raw_scale -> f32)`).
            // When `scale` is natively Float32, decline here so the FP32 rules
            // fuse the inner FP32 subgraph while keeping the trailing downcast.
            if graph.value(scale).dtype() != x_dtype {
                return Ok(None);
            }
        }
    }

    if sq_node.op_type == "Pow" {
        let sq_in = sq_node.inputs().first().copied().flatten().unwrap();
        let Some(power_val) = sq_node.inputs().get(1).copied().flatten() else {
            return Ok(None);
        };
        let Some((p, _)) = read_scalar_const_float(graph, power_val, sq_in, ctx) else {
            return Ok(None);
        };
        if !exact_const(p, 2.0) {
            return Ok(None);
        }
    }

    if has_one_div {
        let one_val = capture_value(matched, "one")?;
        let rms_val = capture_value(matched, "rms")?;
        let Some((one, _)) = read_scalar_const_float(graph, one_val, rms_val, ctx) else {
            return Ok(None);
        };
        if !exact_const(one, 1.0) {
            return Ok(None);
        }
    }

    let Some((eps_f64, _)) = read_scalar_const_float(graph, eps_val, mean_val, ctx) else {
        return Ok(None);
    };
    let epsilon = eps_f64 as f32;
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Ok(None);
    }

    let Some(x_shape) = graph.value(x).tensor_shape() else {
        return Ok(None);
    };
    let Some(axis) = reduce_suffix_axis(graph, mean_node, x_shape.len(), ctx) else {
        return Ok(None);
    };
    let Some(start) = norm_axis(axis, x_shape.len()) else {
        return Ok(None);
    };
    if !dims_provably_positive(graph, &x_shape[start..]) {
        return Ok(None);
    }
    if !broadcasts_into_without_expanding(graph, scale, x_shape) {
        return Ok(None);
    }

    let attrs = HashMap::from([
        ("axis".into(), Attribute::Int(axis)),
        ("epsilon".into(), Attribute::Float(epsilon)),
        ("stash_type".into(), Attribute::Int(1)),
    ]);
    let mut all_nodes = nodes.to_vec();
    all_nodes.extend(extra_nodes);
    let fused = make_standard_node(
        "RMSNormalization",
        OPSET_RMS_NORM,
        vec![Some(x), Some(scale)],
        vec![Some(out)],
        attrs,
    );
    Ok(Some((all_nodes, fused)))
}

fn fuse_rms_norm(graph: &mut Graph, ctx: &PassContext) -> Result<bool> {
    if !has_op(graph, "ReduceMean") || !has_op(graph, "Sqrt") {
        return Ok(false);
    }
    let mut changed = false;
    let rules: &[(&RecognitionRule, RmsCastMode, bool)] = &[
        (
            &RMSNORM_CAST_DOWN_BEFORE_SCALE,
            RmsCastMode::DownBeforeScale,
            false,
        ),
        (
            &RMSNORM_RSQRT_CAST_DOWN_BEFORE_SCALE,
            RmsCastMode::DownBeforeScale,
            false,
        ),
        (
            &RMSNORM_CAST_DOWN_AFTER_SCALE,
            RmsCastMode::DownAfterScale,
            false,
        ),
        (
            &RMSNORM_RSQRT_CAST_DOWN_AFTER_SCALE,
            RmsCastMode::DownAfterScale,
            false,
        ),
        (&RMSNORM_DIV, RmsCastMode::None, false),
        (&RMSNORM_RSQRT, RmsCastMode::None, false),
        (&RMSNORM_ONE_DIV_SQRT, RmsCastMode::None, true),
    ];
    for &(rule, cast_mode, has_one_div) in rules {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in rule.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let Some((all_nodes, fused)) =
                    validate_rmsnorm_match(graph, &matched, cast_mode, has_one_div, ctx)?
                else {
                    continue;
                };
                if all_nodes.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                if all_nodes.len() > nodes.len()
                    && !region_is_closed(&session, &all_nodes, &[capture_value(&matched, "out")?])
                {
                    continue;
                }
                claimed.extend(all_nodes.iter().copied());
                plans.push((all_nodes, fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }
    Ok(changed)
}

// ─── 5. Attention (ai.onnx::Attention, opset 24) ────────────────────────────

static SDPA_POST_SCALE_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardAttentionPostScale",
        "(q, k, v, c, mask:value | None) => {
            key = Transpose(k)
            scores = MatMul(q, key)
            scaled = Mul(scores, c) | Mul(c, scores) | Div(scores, c)
            masked = Add(scaled, mask) | Add(mask, scaled) | scaled
            softmax = Softmax(masked)
            out = MatMul(softmax, v)
            return out
        }",
        "softmax",
    )
    .expect("built-in StandardAttention(post-scale) rule must compile")
});

static SDPA_PRE_SCALE_Q_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardAttentionPreScaleQ",
        "(q, k, v, c, mask:value | None) => {
            q_scaled = Mul(q, c) | Mul(c, q) | Div(q, c)
            key = Transpose(k)
            scores = MatMul(q_scaled, key)
            masked = Add(scores, mask) | Add(mask, scores) | scores
            softmax = Softmax(masked)
            out = MatMul(softmax, v)
            return out
        }",
        "softmax",
    )
    .expect("built-in StandardAttention(pre-scale-q) rule must compile")
});

static SDPA_UNSCALED_RULE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardAttentionUnscaled",
        "(q, k, v, mask:value | None) => {
            key = Transpose(k)
            scores = MatMul(q, key)
            masked = Add(scores, mask) | Add(mask, scores) | scores
            softmax = Softmax(masked)
            out = MatMul(softmax, v)
            return out
        }",
        "softmax",
    )
    .expect("built-in StandardAttention(unscaled) rule must compile")
});

fn is_4d_last2_transpose(node: &Node) -> bool {
    is_plain_default_node(node)
        && node.op_type == "Transpose"
        && node
            .attr("perm")
            .and_then(Attribute::as_ints)
            .is_some_and(|perm| perm == [0, 1, 3, 2])
}

/// Prove that an additive attention mask is a constant float tensor whose
/// rows along the last axis each contain at least one finite entry (and no
/// `NaN` or `+inf`). Required because standard `ai.onnx::Attention` returns `0`
/// for an all-`-inf` row whereas standalone `Softmax` returns `NaN`.
fn constant_mask_has_no_all_neg_inf_rows(
    graph: &Graph,
    mask: ValueId,
    expected_dtype: DataType,
    ctx: &PassContext,
) -> bool {
    if graph.inputs().contains(&mask) {
        return false;
    }
    let (dtype, dims, bytes): (DataType, Vec<usize>, &[u8]) =
        if let Some(weight) = graph.initializers().get(&mask) {
            let Some(data) = ctx.initializer_bytes(weight) else {
                return false;
            };
            (weight.dtype(), weight.dims().to_vec(), data)
        } else {
            let Some(prod) = graph.value(mask).producer() else {
                return false;
            };
            let node = graph.node(prod);
            if !is_plain_default_node(node) || node.op_type != "Constant" {
                return false;
            }
            let Some(Attribute::Tensor(t)) = node.attr("value") else {
                return false;
            };
            (t.dtype, t.dims.clone(), t.data.as_slice())
        };
    if dtype != expected_dtype {
        return false;
    }
    let Some(&row_len) = dims.last() else {
        return false;
    };
    if row_len == 0 {
        return false;
    }
    let Some(numel) = onnx_runtime_ir::checked_numel(&dims) else {
        return false;
    };
    let elem_bytes = dtype.byte_size();
    if elem_bytes == 0 || bytes.len() != numel.saturating_mul(elem_bytes) {
        return false;
    }
    let decode_f32 = |chunk: &[u8]| -> Option<f32> {
        match dtype {
            DataType::Float32 => Some(f32::from_le_bytes(chunk.try_into().ok()?)),
            DataType::Float16 => Some(f16_to_f32(u16::from_le_bytes(chunk.try_into().ok()?))),
            DataType::BFloat16 => Some(bf16_to_f32(u16::from_le_bytes(chunk.try_into().ok()?))),
            _ => None,
        }
    };
    let row_bytes = row_len * elem_bytes;
    for row in bytes.chunks_exact(row_bytes) {
        let mut has_finite = false;
        for elem in row.chunks_exact(elem_bytes) {
            let Some(v) = decode_f32(elem) else {
                return false;
            };
            if v.is_nan() || v == f32::INFINITY {
                return false;
            }
            if v.is_finite() {
                has_finite = true;
            }
        }
        if !has_finite {
            return false;
        }
    }
    true
}

/// Validate that an additive 4-D SDPA mask has semantics identical to
/// `ai.onnx::Attention`'s `attn_mask` input (note: `Attention` pads a mask
/// whose last dim is shorter than `total_seq` with `-inf` rather than
/// broadcasting size-1, and zeroes all-`-inf` rows instead of emitting `NaN`).
fn attention_mask_compatible(
    graph: &Graph,
    mask: ValueId,
    dtype: DataType,
    q_shape: &[Dim],
    k_shape: &[Dim],
    ctx: &PassContext,
) -> bool {
    let val = graph.value(mask);
    if val.dtype() != dtype {
        return false;
    }
    let Some(mask_shape) = val.tensor_shape() else {
        return false;
    };
    if !(1..=4).contains(&mask_shape.len()) {
        return false;
    }
    // Logical score shape is [B, H_q, S_q, S_k].
    let score_shape = [q_shape[0], q_shape[1], q_shape[2], k_shape[2]];
    let offset = 4 - mask_shape.len();
    for (idx, &m_dim) in mask_shape.iter().enumerate() {
        let target = score_shape[offset + idx];
        if idx == mask_shape.len() - 1 {
            // Trailing dim must equal S_k (do not rely on size-1 broadcast
            // because Attention treats last < total_seq as -inf padding).
            if m_dim != target {
                return false;
            }
        } else if m_dim != target && m_dim.as_static() != Some(1) {
            return false;
        }
    }
    constant_mask_has_no_all_neg_inf_rows(graph, mask, dtype, ctx)
}

fn validate_attention_match(
    graph: &Graph,
    matched: &Match<'_>,
    scale: f32,
    scores_name: &str,
    ctx: &PassContext,
) -> Result<Option<Node>> {
    let nodes = matched.nodes();
    if !all_plain_default(graph, nodes) || !scale.is_finite() || scale <= 0.0 {
        return Ok(None);
    }
    let q = capture_value(matched, "q")?;
    let k = capture_value(matched, "k")?;
    let v = capture_value(matched, "v")?;
    let out = capture_value(matched, "out")?;
    let key_node = graph.node(capture_node(matched, "key")?);
    let softmax_node = graph.node(capture_node(matched, "softmax")?);

    if !is_4d_last2_transpose(key_node) {
        return Ok(None);
    }
    // Softmax axis must be last dim (-1 or 3). Note: opset >= 13 defaults axis
    // to -1; require explicit -1 or 3, or omitted on opset >= 13.
    let softmax_axis_ok = match softmax_node.attr("axis").and_then(Attribute::as_int) {
        Some(-1 | 3) => true,
        Some(_) => false,
        None => graph
            .effective_opset(softmax_node)
            .is_some_and(|op| op >= 13),
    };
    if !softmax_axis_ok {
        return Ok(None);
    }

    let dtype = graph.value(q).dtype();
    if !is_supported_float(dtype)
        || graph.value(k).dtype() != dtype
        || graph.value(v).dtype() != dtype
        || graph.value(out).dtype() != dtype
        || !all_outputs_dtype(graph, nodes, dtype)
    {
        return Ok(None);
    }

    let (Some(q_shape), Some(k_shape), Some(v_shape)) = (
        graph.value(q).tensor_shape(),
        graph.value(k).tensor_shape(),
        graph.value(v).tensor_shape(),
    ) else {
        return Ok(None);
    };
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Ok(None);
    }
    // Q=[B, H_q, S_q, D_k], K=[B, H_kv, S_k, D_k], V=[B, H_kv, S_k, D_v].
    if q_shape[0] != k_shape[0]
        || k_shape[0] != v_shape[0]
        || k_shape[1] != v_shape[1]
        || k_shape[2] != v_shape[2]
        || q_shape[3] != k_shape[3]
    {
        return Ok(None);
    }
    // Head compatibility: standard MHA (H_q == H_kv) or MQA (H_kv == 1).
    let heads_compatible = q_shape[1] == k_shape[1] || k_shape[1].as_static() == Some(1);
    if !heads_compatible {
        return Ok(None);
    }

    let masked_val = capture_value(matched, "masked")?;
    let scores_val = capture_value(matched, scores_name)?;
    let mut inputs = vec![Some(q), Some(k), Some(v)];
    if masked_val != scores_val {
        let Some(mask_cap) = matched.value("mask")? else {
            return Ok(None);
        };
        let mask = mask_cap.id();
        if !attention_mask_compatible(graph, mask, dtype, q_shape, k_shape, ctx) {
            return Ok(None);
        }
        inputs.push(Some(mask));
    }

    let attrs = HashMap::from([("scale".into(), Attribute::Float(scale))]);
    Ok(Some(make_standard_node(
        "Attention",
        OPSET_ATTENTION,
        inputs,
        vec![Some(out)],
        attrs,
    )))
}

fn fuse_attention(graph: &mut Graph, ctx: &PassContext) -> Result<bool> {
    if !has_op(graph, "Softmax") || !has_op(graph, "MatMul") || !has_op(graph, "Transpose") {
        return Ok(false);
    }
    let mut changed = false;

    // 1. Post-MatMul scaled SDPA.
    {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in SDPA_POST_SCALE_RULE.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let scores = capture_value(&matched, "scores")?;
                let scaled_node = graph.node(capture_node(&matched, "scaled")?);
                let Some(scale) = extract_scalar_scale(graph, scores, scaled_node, ctx) else {
                    continue;
                };
                let Some(fused) = validate_attention_match(graph, &matched, scale, "scaled", ctx)?
                else {
                    continue;
                };
                claimed.extend(nodes.iter().copied());
                plans.push((nodes.to_vec(), fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }

    // 2. Pre-MatMul Q-scaled SDPA.
    {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in SDPA_PRE_SCALE_Q_RULE.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let q = capture_value(&matched, "q")?;
                let q_scaled_node = graph.node(capture_node(&matched, "q_scaled")?);
                let Some(scale) = extract_scalar_scale(graph, q, q_scaled_node, ctx) else {
                    continue;
                };
                let Some(fused) = validate_attention_match(graph, &matched, scale, "scores", ctx)?
                else {
                    continue;
                };
                claimed.extend(nodes.iter().copied());
                plans.push((nodes.to_vec(), fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }

    // 3. Unscaled 4-D SDPA (explicit scale = 1.0).
    {
        let replacements = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in SDPA_UNSCALED_RULE.candidates(&session)? {
                let nodes = matched.nodes();
                if nodes.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let Some(fused) = validate_attention_match(graph, &matched, 1.0, "scores", ctx)?
                else {
                    continue;
                };
                claimed.extend(nodes.iter().copied());
                plans.push((nodes.to_vec(), fused));
            }
            plans
        };
        if apply_batch_replacements(graph, replacements) {
            changed = true;
        }
    }

    Ok(changed)
}

#[cfg(test)]
mod tests;
