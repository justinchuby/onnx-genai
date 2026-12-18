//! Pre-EP lowering of legacy `com.microsoft` contrib operators to standard
//! `ai.onnx` (opset 13–29) or `pkg.torch.aten` (opset 1) equivalents.
//!
//! `com.microsoft` is an ingress-only legacy compatibility domain (aside from
//! `com.microsoft::EPContext` as the ONNX Runtime precompiled-context
//! interchange container). Running [`MicrosoftDomainLowering`] before
//! [`crate::StandardOpFusion`] and before Execution Provider claim/compile lets
//! every EP optimize and fuse standard ONNX subgraphs through its own
//! claim/compile passes without relying on `com.microsoft` ops for performance.
//!
//! Every rewrite preserves closed semantics, output value identities, exact
//! attributes, optional outputs, and legacy opset-version pinning via
//! [`crate::standard_fusion::apply_default_opset_bump`].

use std::collections::{HashMap, HashSet};

use nxrt_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext, Result};
use nxrt_ir::linalg_ops::{TORCH_ATEN_DOMAIN, is_supported_float as is_linalg_float};
use nxrt_ir::linear_attention::{Heads, gate_error};
use nxrt_ir::matmul::fused_operand_axes;
use nxrt_ir::matrix_ops::MatrixOp;
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, Shape, TensorData, ValueId, WeightRef,
};

use crate::standard_fusion::{
    OPSET_GELU, OPSET_LAYER_NORM, OPSET_LINEAR_ATTENTION, OPSET_RMS_NORM, OPSET_ROTARY_EMBEDDING,
    OPSET_SWISH, apply_default_opset_bump,
};

const MICROSOFT_DOMAIN: &str = "com.microsoft";
/// Opset 13 covers FP32/FP16/BF16/FP64 `Add`, `Mul`, `MatMul`, `Relu`,
/// `Transpose`, and `Cast` with modern multidirectional broadcasting.
const OPSET_BASIC: u64 = 13;

/// Configuration governing which standard ONNX opset versions
/// [`MicrosoftDomainLowering`] may emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MicrosoftDomainLoweringConfig {
    /// Whether the pass may bump the graph's default-domain (`""`) opset import
    /// to the required opset of an emitted standard op.
    ///
    /// When `true` (default), emitting a higher-opset standard op upgrades
    /// `graph.opset_imports[""]` up to the highest emitted version (subject to
    /// [`Self::max_opset`]) and pins pre-existing default-domain nodes (and
    /// descendant subgraphs) to their original opset so older operators
    /// preserve their exact revision semantics.
    ///
    /// When `false`, the pass only lowers into standard ops whose required
    /// opset is already `<=` the graph's current default-domain opset import.
    pub allow_opset_bump: bool,
    /// Optional upper ceiling on the default-domain opset version this pass may
    /// emit. Defaults to `Some(29)`. `None` removes the ceiling.
    pub max_opset: Option<u64>,
}

impl Default for MicrosoftDomainLoweringConfig {
    fn default() -> Self {
        Self {
            allow_opset_bump: true,
            max_opset: Some(OPSET_LINEAR_ATTENTION),
        }
    }
}

impl MicrosoftDomainLoweringConfig {
    /// Returns whether emitting a default-domain op at `required_opset` is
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

/// Lowers eligible ingress `com.microsoft` opset-1 nodes to exact standard
/// `ai.onnx` (opset 13–29) or `pkg.torch.aten` (opset 1) operators before EP
/// handoff.
#[derive(Clone, Copy, Debug, Default)]
pub struct MicrosoftDomainLowering {
    config: MicrosoftDomainLoweringConfig,
}

impl MicrosoftDomainLowering {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: MicrosoftDomainLoweringConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> MicrosoftDomainLoweringConfig {
        self.config
    }
}

impl OptimizationPass for MicrosoftDomainLowering {
    fn name(&self) -> &str {
        "MicrosoftDomainLowering"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let contrib_opset = graph.opset_imports().get(MICROSOFT_DOMAIN).copied();
        let initial_default_opset = graph.opset_imports().get("").copied();
        let captured = collect_captured_values(graph);
        let mut highest_emitted: u64 = 0;
        let mut emitted = HashSet::new();
        let mut changed = false;

        let node_ids: Vec<NodeId> = graph.nodes().keys().collect();
        for id in node_ids {
            if !graph.nodes().contains(id) {
                continue;
            }
            let eligible = {
                let node = graph.node(id);
                if node.domain() != MICROSOFT_DOMAIN
                    || !node.overload.is_empty()
                    || node.has_runtime_artifact()
                {
                    false
                } else {
                    let effective = node
                        .version
                        .and_then(|v| u64::try_from(v).ok())
                        .or(contrib_opset);
                    effective.is_none_or(|v| v == 1)
                }
            };
            if !eligible {
                continue;
            }

            let op_type = graph.node(id).op_type.clone();
            let lowered_opset = match op_type.as_str() {
                "Gelu" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_GELU,
                    &captured,
                    &mut emitted,
                    lower_gelu,
                ),
                "FastGelu" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_GELU,
                    &captured,
                    &mut emitted,
                    lower_fast_gelu,
                ),
                "BiasGelu" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_GELU,
                    &captured,
                    &mut emitted,
                    lower_bias_gelu,
                ),
                // `com.microsoft::QuickGelu` maps `X = -inf -> 0.0`, whereas
                // standard `ai.onnx::Swish` evaluates `-inf * 0 = NaN` (and
                // `-inf` for `alpha <= 0`); leave QuickGelu unlowered.
                "Silu" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_SWISH,
                    &captured,
                    &mut emitted,
                    lower_silu,
                ),
                "ScaledSiLU" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_SWISH,
                    &captured,
                    &mut emitted,
                    lower_scaled_silu,
                ),
                "BiasAdd" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_BASIC,
                    &captured,
                    &mut emitted,
                    lower_bias_add,
                ),
                "LayerNormalization" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_LAYER_NORM,
                    &captured,
                    &mut emitted,
                    lower_layer_norm,
                ),
                "SimplifiedLayerNormalization" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_RMS_NORM,
                    &captured,
                    &mut emitted,
                    lower_simplified_layer_norm,
                ),
                "SkipLayerNormalization" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_LAYER_NORM,
                    &captured,
                    &mut emitted,
                    lower_skip_layer_norm,
                ),
                "SkipSimplifiedLayerNormalization" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_RMS_NORM,
                    &captured,
                    &mut emitted,
                    lower_skip_simplified_layer_norm,
                ),
                "RotaryEmbedding" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_ROTARY_EMBEDDING,
                    &captured,
                    &mut emitted,
                    lower_rotary_embedding,
                ),
                "LinearAttention" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_LINEAR_ATTENTION,
                    &captured,
                    &mut emitted,
                    lower_linear_attention,
                ),
                "FusedMatMul" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_BASIC,
                    &captured,
                    &mut emitted,
                    lower_fused_matmul,
                ),
                "FusedMatMulBias" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_BASIC,
                    &captured,
                    &mut emitted,
                    lower_fused_matmul_bias,
                ),
                "FusedGemm" => self.try_lower(
                    graph,
                    id,
                    initial_default_opset,
                    OPSET_BASIC,
                    &captured,
                    &mut emitted,
                    lower_fused_gemm,
                ),
                // Do not introduce an uncovered `pkg.torch.aten::linalg_inv`
                // without a portable `FunctionProto` fallback during
                // single-opset / EPContext export (`allow_opset_bump = false`).
                "Inverse" if self.config.allow_opset_bump => {
                    if lower_inverse(graph, id) {
                        changed = true;
                    }
                    None
                }
                _ => None,
            };

            if let Some(required) = lowered_opset {
                highest_emitted = highest_emitted.max(required);
                changed = true;
            }
        }

        if highest_emitted > 0 {
            apply_default_opset_bump(graph, initial_default_opset, highest_emitted, &emitted);
        }
        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl MicrosoftDomainLowering {
    #[allow(clippy::too_many_arguments)]
    fn try_lower(
        &self,
        graph: &mut Graph,
        id: NodeId,
        initial_default_opset: Option<u64>,
        required_opset: u64,
        captured: &HashSet<ValueId>,
        emitted: &mut HashSet<NodeId>,
        lower: fn(&mut Graph, NodeId, &HashSet<ValueId>, &mut HashSet<NodeId>) -> bool,
    ) -> Option<u64> {
        if !self
            .config
            .allows_opset(initial_default_opset, required_opset)
        {
            return None;
        }
        lower(graph, id, captured, emitted).then_some(required_opset)
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// Recursively collect every outer-scope value name required by `graph` or any
/// descendant subgraph stored either in `Graph::subgraphs` or in inline
/// `Attribute::Graph` / `Attribute::Graphs` attributes at any nesting depth.
fn required_outer_names_recursive(graph: &Graph) -> HashSet<String> {
    let formal: HashSet<ValueId> = graph.inputs().iter().copied().collect();
    let local_names: HashSet<&str> = graph
        .values()
        .iter()
        .filter_map(|(_, v)| v.name.as_deref())
        .collect();

    let mut required = HashSet::new();
    for (id, value) in graph.values().iter() {
        if value.producer().is_none()
            && !formal.contains(&id)
            && !graph.initializers().contains_key(&id)
            && let Some(name) = value.name.as_deref()
        {
            required.insert(name.to_owned());
        }
    }

    let mut visit_child = |child: &Graph| {
        for name in required_outer_names_recursive(child) {
            if !local_names.contains(name.as_str()) {
                required.insert(name);
            }
        }
    };
    for child in graph.subgraphs().values() {
        visit_child(child);
    }
    for node in graph.nodes().values() {
        for attr in node.attributes.values() {
            match attr {
                Attribute::Graph(body) => visit_child(body),
                Attribute::Graphs(bodies) => {
                    for body in bodies {
                        visit_child(body);
                    }
                }
                _ => {}
            }
        }
    }
    required
}

/// Collect every outer-scope [`ValueId`] lexically captured by descendant
/// subgraphs stored either in `Graph::subgraphs` or in inline node
/// `Attribute::Graph` / `Attribute::Graphs` attributes at any nesting depth.
fn collect_captured_values(graph: &Graph) -> HashSet<ValueId> {
    let mut captured: HashSet<ValueId> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let names: HashMap<&str, ValueId> = graph
        .values()
        .iter()
        .filter_map(|(id, v)| v.name.as_deref().map(|name| (name, id)))
        .collect();
    let mut record_child = |body: &Graph| {
        for name in required_outer_names_recursive(body) {
            if let Some(&vid) = names.get(name.as_str()) {
                captured.insert(vid);
            }
        }
    };
    for body in graph.subgraphs().values() {
        record_child(body);
    }
    for node in graph.nodes().values() {
        for attr in node.attributes.values() {
            match attr {
                Attribute::Graph(body) => record_child(body),
                Attribute::Graphs(bodies) => {
                    for body in bodies {
                        record_child(body);
                    }
                }
                _ => {}
            }
        }
    }
    captured
}

fn is_value_used(graph: &Graph, captured: &HashSet<ValueId>, value: ValueId) -> bool {
    !graph.value(value).consumers().is_empty()
        || graph.outputs().contains(&value)
        || captured.contains(&value)
}

fn is_float_dtype(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
    )
}

fn is_full_precision_float(dtype: DataType) -> bool {
    matches!(dtype, DataType::Float32 | DataType::Float64)
}

fn is_standard_compute_float(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    )
}

fn dtypes_compatible(a: DataType, b: DataType) -> bool {
    a == b || a == DataType::Undefined || b == DataType::Undefined
}

fn make_default_node(
    op_type: &str,
    inputs: Vec<Option<ValueId>>,
    outputs: Vec<Option<ValueId>>,
    attributes: HashMap<String, Attribute>,
    name: String,
) -> Node {
    let mut node = Node::new_with_output_slots(NodeId(0), op_type, inputs, outputs);
    node.attributes = attributes;
    node.name = name;
    node
}

fn helper_name(base: &str, suffix: &str) -> String {
    if base.is_empty() {
        String::new()
    } else {
        format!("{base}_{suffix}")
    }
}

fn create_value_like(graph: &mut Graph, template: ValueId) -> ValueId {
    let v = graph.value(template);
    let dtype = v.dtype();
    let known = v.tensor_shape().cloned();
    match known {
        Some(shape) => graph.create_value(dtype, shape),
        None => {
            let id = graph.create_value(dtype, Shape::new());
            graph.mark_value_shape_unknown(id);
            id
        }
    }
}

/// Round `f32` to IEEE-754 binary16 using round-to-nearest-even.
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        let payload = ((frac >> 13) as u16).max(1);
        return sign | 0x7e00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        let mantissa = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half = 1u32 << (shift - 1);
        let remainder = mantissa & ((1u32 << shift) - 1);
        let mut rounded = mantissa >> shift;
        if remainder > half || (remainder == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        return sign | (rounded as u16);
    }

    let biased = (unbiased + 15) as u32;
    let remainder = frac & 0x1fff;
    let mut mantissa = frac >> 13;
    if remainder > 0x1000 || (remainder == 0x1000 && (mantissa & 1) != 0) {
        mantissa += 1;
        if mantissa == 0x400 {
            let next_exp = biased + 1;
            if next_exp >= 0x1f {
                return sign | 0x7c00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((biased as u16) << 10) | (mantissa as u16)
}

/// Round `f32` to IEEE-754 bfloat16 using round-to-nearest-even.
fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn create_scalar_float_initializer(
    graph: &mut Graph,
    dtype: DataType,
    value: f32,
) -> Option<ValueId> {
    let bytes: Vec<u8> = match dtype {
        DataType::Float32 => value.to_le_bytes().to_vec(),
        DataType::Float64 => f64::from(value).to_le_bytes().to_vec(),
        DataType::Float16 => f32_to_f16_bits(value).to_le_bytes().to_vec(),
        DataType::BFloat16 => f32_to_bf16_bits(value).to_le_bytes().to_vec(),
        _ => return None,
    };
    let vid = graph.create_value(dtype, Shape::new());
    graph.set_initializer(
        vid,
        WeightRef::Inline(TensorData::from_raw(dtype, Vec::new(), bytes).into()),
    );
    Some(vid)
}

fn trim_trailing_none(mut values: Vec<Option<ValueId>>) -> Vec<Option<ValueId>> {
    while values.last() == Some(&None) {
        values.pop();
    }
    values
}

// ─── Activations ─────────────────────────────────────────────────────────────

fn lower_gelu_bias_add(
    graph: &mut Graph,
    x: ValueId,
    bias: ValueId,
    name: &str,
    emitted: &mut HashSet<NodeId>,
) -> Option<ValueId> {
    let dtype = graph.value(x).dtype();
    if !is_full_precision_float(dtype) || graph.value(bias).dtype() != dtype {
        return None;
    }
    let &width = graph.value(x).tensor_shape()?.last()?;
    let &[bias_width] = graph.value(bias).tensor_shape()?.as_slice() else {
        return None;
    };
    let bias = if width == bias_width {
        bias
    } else {
        if width.is_static() && bias_width.is_static() {
            return None;
        }
        // A contrib bias must match the last axis exactly. Reshaping the
        // known vector to that width checks element count before Add can
        // silently broadcast a different runtime width (especially a 1).
        let last_axis = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
        emitted.insert(graph.insert_node(make_default_node(
            "Shape",
            vec![Some(x)],
            vec![Some(last_axis)],
            HashMap::from([("start".into(), Attribute::Int(-1))]),
            helper_name(name, "bias_target_shape"),
        )));
        let validated = graph.create_value(dtype, vec![width]);
        emitted.insert(graph.insert_node(make_default_node(
            "Reshape",
            vec![Some(bias), Some(last_axis)],
            vec![Some(validated)],
            HashMap::from([("allowzero".into(), Attribute::Int(1))]),
            helper_name(name, "bias_validate_width"),
        )));
        validated
    };
    let sum = create_value_like(graph, x);
    emitted.insert(graph.insert_node(make_default_node(
        "Add",
        vec![Some(x), Some(bias)],
        vec![Some(sum)],
        HashMap::new(),
        helper_name(name, "bias_add"),
    )));
    Some(sum)
}

fn lower_gelu(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(x)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (x, y) = (*x, *y);
    let name = node.name.clone();
    let replacement = make_default_node("Gelu", vec![Some(x)], vec![Some(y)], HashMap::new(), name);
    let new_id = graph.replace_node(id, replacement);
    emitted.insert(new_id);
    true
}

fn lower_fast_gelu(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let y = *y;
    let name = node.name.clone();
    let (x, bias) = match node.inputs() {
        [Some(x)] | [Some(x), None] => (*x, None),
        [Some(x), Some(b)] => (*x, Some(*b)),
        _ => return false,
    };

    let gelu_input = if let Some(b) = bias {
        // A narrow Add would store a rounded intermediate that biased FastGelu
        // keeps in FP32. Only a full-precision bias add can lower here.
        let Some(sum) = lower_gelu_bias_add(graph, x, b, &name, emitted) else {
            return false;
        };
        sum
    } else {
        x
    };

    let mut attrs = HashMap::new();
    attrs.insert("approximate".into(), Attribute::String("tanh".into()));
    let gelu = make_default_node("Gelu", vec![Some(gelu_input)], vec![Some(y)], attrs, name);
    let gelu_id = graph.replace_node(id, gelu);
    emitted.insert(gelu_id);
    true
}

fn lower_bias_gelu(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(x), Some(bias)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (x, bias, y) = (*x, *bias, *y);
    // Legacy BiasGelu accumulates `X + bias` in FP32 before GELU; only lower
    // full-precision float tensors so FP16/BF16 intermediate precision is preserved.
    let name = node.name.clone();
    let Some(sum) = lower_gelu_bias_add(graph, x, bias, &name, emitted) else {
        return false;
    };

    let gelu = make_default_node("Gelu", vec![Some(sum)], vec![Some(y)], HashMap::new(), name);
    let gelu_id = graph.replace_node(id, gelu);
    emitted.insert(gelu_id);
    true
}

fn lower_silu(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(x)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (x, y) = (*x, *y);
    let name = node.name.clone();
    let swish = make_default_node("Swish", vec![Some(x)], vec![Some(y)], HashMap::new(), name);
    let swish_id = graph.replace_node(id, swish);
    emitted.insert(swish_id);
    true
}

fn cast_node(src: ValueId, out: ValueId, to: DataType, name: String) -> Node {
    make_default_node(
        "Cast",
        vec![Some(src)],
        vec![Some(out)],
        HashMap::from([("to".into(), Attribute::Int(i64::from(to.to_onnx())))]),
        name,
    )
}

fn emit_cast(
    graph: &mut Graph,
    src: ValueId,
    to: DataType,
    name: String,
    emitted: &mut HashSet<NodeId>,
) -> ValueId {
    let out = match graph.value(src).tensor_shape().cloned() {
        Some(shape) => graph.create_value(to, shape),
        None => {
            let v = graph.create_value(to, Shape::new());
            graph.mark_value_shape_unknown(v);
            v
        }
    };
    let cast_id = graph.insert_node(cast_node(src, out, to, name));
    emitted.insert(cast_id);
    out
}

/// `com.microsoft::ScaledSiLU(X[, scale], alpha=1.0)` computes
/// `z = round_to_x_dtype(f32(X) * f32(factor)); Y = Swish(z, alpha=1.0)`, where
/// `factor` is the runtime scalar `scale` input if provided, otherwise `alpha`.
///
/// For narrow (`Float16`/`BFloat16`) activations multiplied by a higher-precision
/// `Float32` scale or `f32` `alpha` attribute, the multiply runs in `Float32`
/// before rounding `z` back to `X`'s dtype so the result is bit-exact.
fn lower_scaled_silu(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if node.attributes.keys().any(|k| k != "alpha") {
        return false;
    }
    let alpha = match node.attr("alpha") {
        None => 1.0f32,
        Some(Attribute::Float(v)) if v.is_finite() => *v,
        _ => return false,
    };
    let (x, scale) = match node.inputs() {
        [Some(x)] | [Some(x), None] => (*x, None),
        [Some(x), Some(s)] => (*x, Some(*s)),
        _ => return false,
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let y = *y;
    let x_dtype = graph.value(x).dtype();
    let name = node.name.clone();

    if let Some(scale_val) = scale {
        if graph
            .value(scale_val)
            .tensor_shape()
            .is_some_and(|shape| !shape.is_empty())
        {
            return false;
        }
        let scale_dtype = graph.value(scale_val).dtype();
        if !is_float_dtype(x_dtype) || !is_float_dtype(scale_dtype) {
            return false;
        }

        let z = if scale_dtype == x_dtype {
            let z = create_value_like(graph, x);
            let mul = make_default_node(
                "Mul",
                vec![Some(x), Some(scale_val)],
                vec![Some(z)],
                HashMap::new(),
                helper_name(&name, "scale_mul"),
            );
            let mul_id = graph.insert_node(mul);
            emitted.insert(mul_id);
            z
        } else if is_full_precision_float(x_dtype) {
            let factor = emit_cast(
                graph,
                scale_val,
                x_dtype,
                helper_name(&name, "scale_cast"),
                emitted,
            );
            let z = create_value_like(graph, x);
            let mul = make_default_node(
                "Mul",
                vec![Some(x), Some(factor)],
                vec![Some(z)],
                HashMap::new(),
                helper_name(&name, "scale_mul"),
            );
            let mul_id = graph.insert_node(mul);
            emitted.insert(mul_id);
            z
        } else {
            // Narrow X (FP16/BF16) with higher-precision or distinct scale dtype:
            // multiply in FP32 and round `z` back to X's dtype before Swish.
            let x_f32 = emit_cast(
                graph,
                x,
                DataType::Float32,
                helper_name(&name, "x_f32"),
                emitted,
            );
            let factor_f32 = if scale_dtype == DataType::Float32 {
                scale_val
            } else {
                emit_cast(
                    graph,
                    scale_val,
                    DataType::Float32,
                    helper_name(&name, "scale_f32"),
                    emitted,
                )
            };
            let z_f32 = create_value_like(graph, x_f32);
            let mul = make_default_node(
                "Mul",
                vec![Some(x_f32), Some(factor_f32)],
                vec![Some(z_f32)],
                HashMap::new(),
                helper_name(&name, "scale_mul"),
            );
            let mul_id = graph.insert_node(mul);
            emitted.insert(mul_id);
            emit_cast(
                graph,
                z_f32,
                x_dtype,
                helper_name(&name, "z_narrow"),
                emitted,
            )
        };

        let swish = make_default_node("Swish", vec![Some(z)], vec![Some(y)], HashMap::new(), name);
        let swish_id = graph.replace_node(id, swish);
        emitted.insert(swish_id);
        return true;
    }

    let swish_input = if alpha != 1.0 {
        if !is_float_dtype(x_dtype) {
            return false;
        }
        if is_full_precision_float(x_dtype) {
            let Some(alpha_val) = create_scalar_float_initializer(graph, x_dtype, alpha) else {
                return false;
            };
            let z = create_value_like(graph, x);
            let mul = make_default_node(
                "Mul",
                vec![Some(x), Some(alpha_val)],
                vec![Some(z)],
                HashMap::new(),
                helper_name(&name, "alpha_mul"),
            );
            let mul_id = graph.insert_node(mul);
            emitted.insert(mul_id);
            z
        } else {
            // Preserve exact f32 alpha multiply precision on FP16/BF16 X.
            let Some(alpha_f32) = create_scalar_float_initializer(graph, DataType::Float32, alpha)
            else {
                return false;
            };
            let x_f32 = emit_cast(
                graph,
                x,
                DataType::Float32,
                helper_name(&name, "x_f32"),
                emitted,
            );
            let z_f32 = create_value_like(graph, x_f32);
            let mul = make_default_node(
                "Mul",
                vec![Some(x_f32), Some(alpha_f32)],
                vec![Some(z_f32)],
                HashMap::new(),
                helper_name(&name, "alpha_mul"),
            );
            let mul_id = graph.insert_node(mul);
            emitted.insert(mul_id);
            emit_cast(
                graph,
                z_f32,
                x_dtype,
                helper_name(&name, "z_narrow"),
                emitted,
            )
        }
    } else {
        x
    };

    let swish = make_default_node(
        "Swish",
        vec![Some(swish_input)],
        vec![Some(y)],
        HashMap::new(),
        name,
    );
    let swish_id = graph.replace_node(id, swish);
    emitted.insert(swish_id);
    true
}

fn lower_bias_add(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(x), Some(bias), Some(skip)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (x, bias, skip, y) = (*x, *bias, *skip, *y);
    let x_dtype = graph.value(x).dtype();
    if !dtypes_compatible(x_dtype, graph.value(bias).dtype())
        || !dtypes_compatible(x_dtype, graph.value(skip).dtype())
    {
        return false;
    }
    // `com.microsoft::BiasAdd` requires exact `[N, S, C]` / `[C]` / `[N, S, C]`
    // geometry (no general broadcasting). Validate ranks and dimensions so
    // malformed broadcasting inputs are not silently accepted by `Add`.
    let (Some(x_shape), Some(bias_shape), Some(skip_shape)) = (
        graph.value(x).tensor_shape(),
        graph.value(bias).tensor_shape(),
        graph.value(skip).tensor_shape(),
    ) else {
        return false;
    };
    if x_shape.len() != 3
        || bias_shape.len() != 1
        || skip_shape.len() != 3
        || bias_shape[0] != x_shape[2]
        || skip_shape != x_shape
    {
        return false;
    }
    let name = node.name.clone();
    let biased = create_value_like(graph, x);
    let add_bias = make_default_node(
        "Add",
        vec![Some(x), Some(bias)],
        vec![Some(biased)],
        HashMap::new(),
        helper_name(&name, "bias_add"),
    );
    let add_bias_id = graph.insert_node(add_bias);
    emitted.insert(add_bias_id);

    let add_skip = make_default_node(
        "Add",
        vec![Some(biased), Some(skip)],
        vec![Some(y)],
        HashMap::new(),
        name,
    );
    let add_skip_id = graph.replace_node(id, add_skip);
    emitted.insert(add_skip_id);
    true
}

// ─── Normalization ───────────────────────────────────────────────────────────

fn lower_layer_norm(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if node
        .attributes
        .keys()
        .any(|k| !matches!(k.as_str(), "axis" | "epsilon" | "stash_type"))
    {
        return false;
    }
    if !(2..=3).contains(&node.inputs().len())
        || node.inputs()[0].is_none()
        || node.inputs()[1].is_none()
    {
        return false;
    }
    if !(1..=3).contains(&node.outputs().len()) || node.outputs()[0].is_none() {
        return false;
    }

    // Require absent or FLOAT (1) stash_type so provider-specific accumulation
    // precision is never silently altered.
    if let Some(attr) = node.attr("stash_type")
        && attr.as_int() != Some(1)
    {
        return false;
    }
    if let Some(attr) = node.attr("axis")
        && attr.as_int().is_none()
    {
        return false;
    }
    if let Some(attr) = node.attr("epsilon")
        && attr.as_float().is_none()
    {
        return false;
    }

    // Standard opset-17 LayerNormalization types optional Mean/InvStdDev
    // outputs with `stash_type` (Float32); skip lowering if an explicit stats
    // output carries a different concrete dtype.
    for stats_out in node.outputs().iter().skip(1).flatten() {
        let dtype = graph.value(*stats_out).dtype();
        if dtype != DataType::Undefined && dtype != DataType::Float32 {
            return false;
        }
    }

    let inputs = node.inputs().to_vec();
    let outputs = node.outputs().to_vec();
    let attrs = node.attributes.clone();
    let name = node.name.clone();
    let replacement = make_default_node("LayerNormalization", inputs, outputs, attrs, name);
    let new_id = graph.replace_node(id, replacement);
    emitted.insert(new_id);
    true
}

fn lower_simplified_layer_norm(
    graph: &mut Graph,
    id: NodeId,
    captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if node
        .attributes
        .keys()
        .any(|k| !matches!(k.as_str(), "axis" | "epsilon" | "stash_type"))
    {
        return false;
    }
    let [Some(x), Some(scale)] = node.inputs() else {
        return false;
    };
    let (x, scale) = (*x, *scale);
    let (y, dropped_inv) = match node.outputs() {
        [Some(y)] | [Some(y), None] => (*y, None),
        [Some(y), Some(inv)] => {
            if is_value_used(graph, captured, *inv) {
                return false;
            }
            (*y, Some(*inv))
        }
        _ => return false,
    };

    if let Some(attr) = node.attr("axis")
        && attr.as_int().is_none()
    {
        return false;
    }
    if let Some(attr) = node.attr("epsilon")
        && attr.as_float().is_none()
    {
        return false;
    }
    // Legacy CPU SimplifiedLayerNormalization ignores non-FLOAT stash_type,
    // whereas standard RMSNormalization honors `stash_type=10` (FP16) and can
    // overflow on FP32 inputs. Only lower absent or FLOAT (1) stash_type.
    if let Some(attr) = node.attr("stash_type")
        && attr.as_int() != Some(1)
    {
        return false;
    }
    let scale_dtype = graph.value(scale).dtype();
    let y_dtype = graph.value(y).dtype();
    if scale_dtype != DataType::Undefined
        && y_dtype != DataType::Undefined
        && scale_dtype != y_dtype
    {
        return false;
    }

    let attrs = node.attributes.clone();
    let name = node.name.clone();
    let replacement = make_default_node(
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![Some(y)],
        attrs,
        name,
    );
    let new_id = graph.replace_node(id, replacement);
    emitted.insert(new_id);
    if let Some(inv) = dropped_inv {
        graph.gc_value_if_orphan(inv);
    }
    true
}

fn lower_skip_layer_norm(
    graph: &mut Graph,
    id: NodeId,
    captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if node.attributes.keys().any(|k| k != "epsilon") {
        return false;
    }
    // CPU defaulted SkipLayerNormalization `epsilon` to 1e-12 while CUDA
    // defaulted to 1e-5; require an explicit `epsilon` so lowering never
    // changes provider-specific defaults.
    let Some(Attribute::Float(epsilon)) = node.attr("epsilon") else {
        return false;
    };
    let epsilon = *epsilon;
    if !(3..=5).contains(&node.inputs().len()) {
        return false;
    }
    let (Some(input), Some(skip), Some(gamma)) =
        (node.inputs()[0], node.inputs()[1], node.inputs()[2])
    else {
        return false;
    };
    let beta = node.inputs().get(3).copied().flatten();
    let bias = node.inputs().get(4).copied().flatten();

    if !(1..=4).contains(&node.outputs().len()) || node.outputs()[0].is_none() {
        return false;
    }
    let output = node.outputs()[0].unwrap();
    let mean_out = node.outputs().get(1).copied().flatten();
    let inv_std_out = node.outputs().get(2).copied().flatten();
    let sum_out = node.outputs().get(3).copied().flatten();

    // Legacy SkipLayerNormalization accumulates `input + skip + bias` in FP32
    // before normalizing and narrowing `sum`. Keep narrow FP16/BF16 intact so
    // intermediate residual precision is not lost.
    let dtype = graph.value(input).dtype();
    if !is_full_precision_float(dtype) {
        return false;
    }
    for v in [skip, gamma].into_iter().chain(beta).chain(bias) {
        if graph.value(v).dtype() != dtype {
            return false;
        }
    }
    for stats_out in [mean_out, inv_std_out].into_iter().flatten() {
        if is_value_used(graph, captured, stats_out) {
            let sd = graph.value(stats_out).dtype();
            if sd != DataType::Undefined && sd != DataType::Float32 {
                return false;
            }
        }
    }

    let name = node.name.clone();
    let keep_mean = mean_out.filter(|&v| is_value_used(graph, captured, v));
    let keep_inv = inv_std_out.filter(|&v| is_value_used(graph, captured, v));
    let keep_sum = sum_out.filter(|&v| is_value_used(graph, captured, v));

    let dropped: Vec<ValueId> = [mean_out, inv_std_out, sum_out]
        .into_iter()
        .flatten()
        .filter(|&v| !is_value_used(graph, captured, v))
        .collect();

    let sum_val = keep_sum.unwrap_or_else(|| create_value_like(graph, input));

    let mut ln_inputs = vec![Some(sum_val), Some(gamma)];
    if let Some(b) = beta {
        ln_inputs.push(Some(b));
    }
    let ln_outputs = trim_trailing_none(vec![Some(output), keep_mean, keep_inv]);
    let mut ln_attrs = HashMap::new();
    ln_attrs.insert("axis".into(), Attribute::Int(-1));
    ln_attrs.insert("epsilon".into(), Attribute::Float(epsilon));

    // Replace the skip node first so `keep_sum` (if present as output 3) has
    // its old producer cleared without GC before the Add node claims it.
    let ln = make_default_node(
        "LayerNormalization",
        ln_inputs,
        ln_outputs,
        ln_attrs,
        name.clone(),
    );
    let ln_id = graph.replace_node(id, ln);
    emitted.insert(ln_id);

    if let Some(b) = bias {
        let partial = create_value_like(graph, input);
        let add1 = make_default_node(
            "Add",
            vec![Some(input), Some(skip)],
            vec![Some(partial)],
            HashMap::new(),
            helper_name(&name, "skip_add"),
        );
        let add1_id = graph.insert_node(add1);
        emitted.insert(add1_id);

        let add2 = make_default_node(
            "Add",
            vec![Some(partial), Some(b)],
            vec![Some(sum_val)],
            HashMap::new(),
            helper_name(&name, "bias_add"),
        );
        let add2_id = graph.insert_node(add2);
        emitted.insert(add2_id);
    } else {
        let add = make_default_node(
            "Add",
            vec![Some(input), Some(skip)],
            vec![Some(sum_val)],
            HashMap::new(),
            helper_name(&name, "skip_add"),
        );
        let add_id = graph.insert_node(add);
        emitted.insert(add_id);
    }

    for v in dropped {
        graph.gc_value_if_orphan(v);
    }
    true
}

fn lower_skip_simplified_layer_norm(
    graph: &mut Graph,
    id: NodeId,
    captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if node.attributes.keys().any(|k| k != "epsilon") {
        return false;
    }
    let epsilon = match node.attr("epsilon") {
        None => 1e-5f32,
        Some(Attribute::Float(v)) => *v,
        _ => return false,
    };
    if !(3..=4).contains(&node.inputs().len()) {
        return false;
    }
    let (Some(input), Some(skip), Some(gamma)) =
        (node.inputs()[0], node.inputs()[1], node.inputs()[2])
    else {
        return false;
    };
    let bias = node.inputs().get(3).copied().flatten();

    if !(1..=4).contains(&node.outputs().len()) || node.outputs()[0].is_none() {
        return false;
    }
    let output = node.outputs()[0].unwrap();
    let mean_out = node.outputs().get(1).copied().flatten();
    let inv_std_out = node.outputs().get(2).copied().flatten();
    let sum_out = node.outputs().get(3).copied().flatten();

    // `ai.onnx::RMSNormalization` does not emit `mean` or `inv_std_var`.
    if mean_out.is_some_and(|v| is_value_used(graph, captured, v))
        || inv_std_out.is_some_and(|v| is_value_used(graph, captured, v))
    {
        return false;
    }

    // Legacy SkipSimplifiedLayerNormalization accumulates `input + skip + bias`
    // in FP32 on CPU (and on CUDA's bias path) and feeds CUDA's FP16
    // `SkipSimplifiedLayerNormalization -> MatMulNBits` prologue fusion. Only
    // lower full-precision float tensors here so narrow precision is preserved.
    let dtype = graph.value(input).dtype();
    if !is_full_precision_float(dtype) {
        return false;
    }
    for v in [skip, gamma].into_iter().chain(bias) {
        if graph.value(v).dtype() != dtype {
            return false;
        }
    }
    let gamma_dtype = graph.value(gamma).dtype();
    let out_dtype = graph.value(output).dtype();
    if gamma_dtype != DataType::Undefined
        && out_dtype != DataType::Undefined
        && gamma_dtype != out_dtype
    {
        return false;
    }

    let name = node.name.clone();
    let keep_sum = sum_out.filter(|&v| is_value_used(graph, captured, v));
    let dropped: Vec<ValueId> = [mean_out, inv_std_out, sum_out]
        .into_iter()
        .flatten()
        .filter(|&v| !is_value_used(graph, captured, v))
        .collect();

    let sum_val = keep_sum.unwrap_or_else(|| create_value_like(graph, input));

    let mut rms_attrs = HashMap::new();
    rms_attrs.insert("axis".into(), Attribute::Int(-1));
    rms_attrs.insert("epsilon".into(), Attribute::Float(epsilon));

    let rms = make_default_node(
        "RMSNormalization",
        vec![Some(sum_val), Some(gamma)],
        vec![Some(output)],
        rms_attrs,
        name.clone(),
    );
    let rms_id = graph.replace_node(id, rms);
    emitted.insert(rms_id);

    if let Some(b) = bias {
        let partial = create_value_like(graph, input);
        let add1 = make_default_node(
            "Add",
            vec![Some(input), Some(skip)],
            vec![Some(partial)],
            HashMap::new(),
            helper_name(&name, "skip_add"),
        );
        let add1_id = graph.insert_node(add1);
        emitted.insert(add1_id);

        let add2 = make_default_node(
            "Add",
            vec![Some(partial), Some(b)],
            vec![Some(sum_val)],
            HashMap::new(),
            helper_name(&name, "bias_add"),
        );
        let add2_id = graph.insert_node(add2);
        emitted.insert(add2_id);
    } else {
        let add = make_default_node(
            "Add",
            vec![Some(input), Some(skip)],
            vec![Some(sum_val)],
            HashMap::new(),
            helper_name(&name, "skip_add"),
        );
        let add_id = graph.insert_node(add);
        emitted.insert(add_id);
    }

    for v in dropped {
        graph.gc_value_if_orphan(v);
    }
    true
}

// ─── Attention / Positional ──────────────────────────────────────────────────

fn dims_compatible(a: Dim, b: Dim) -> bool {
    match (a, b) {
        (Dim::Static(x), Dim::Static(y)) => x == y,
        _ => true,
    }
}

fn lower_rotary_embedding(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    // com.microsoft::RotaryEmbedding: (input, position_ids, cos_cache, sin_cache)
    let [Some(x), pos_ids, Some(cos_cache), Some(sin_cache)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (x, pos_ids, cos_cache, sin_cache, y) = (*x, *pos_ids, *cos_cache, *sin_cache, *y);

    // Reject any contrib-only attribute with non-default semantics or unknown attr.
    let mut new_attrs = HashMap::new();
    let mut num_heads = 0i64;
    for (k, v) in &node.attributes {
        match k.as_str() {
            "interleaved" => match v.as_int() {
                Some(0 | 1) => {
                    new_attrs.insert(k.clone(), v.clone());
                }
                _ => return false,
            },
            "num_heads" => match v.as_int() {
                Some(n) if n >= 0 => {
                    num_heads = n;
                    new_attrs.insert(k.clone(), v.clone());
                }
                _ => return false,
            },
            "rotary_embedding_dim" => match v.as_int() {
                Some(n) if n >= 0 => {
                    new_attrs.insert(k.clone(), v.clone());
                }
                _ => return false,
            },
            "scale" => match v.as_float() {
                Some(1.0) => {}
                _ => return false,
            },
            "is_packed_batching" => match v.as_int() {
                Some(0) => {}
                _ => return false,
            },
            _ => return false,
        }
    }

    // Prove strict opset-23 geometry before lowering:
    // - `X` must be rank 3 (with positive `num_heads`) or rank 4.
    // - Present `position_ids` must be rank 2 `[B, S]` with rank-2 caches
    //   (declines 1-D scalar-start `position_ids = [start]` which opset 23 rejects).
    // - Absent `position_ids` requires rank-3 caches `[B, S, rotary_dim/2]`.
    let (Some(x_shape), Some(cos_shape), Some(sin_shape)) = (
        graph.value(x).tensor_shape(),
        graph.value(cos_cache).tensor_shape(),
        graph.value(sin_cache).tensor_shape(),
    ) else {
        return false;
    };
    let (x_batch, x_seq) = match x_shape.as_slice() {
        [b, _, s, _] => (*b, *s),
        [b, s, _] if num_heads > 0 => (*b, *s),
        _ => return false,
    };
    if let Some(pos) = pos_ids {
        let Some(pos_shape) = graph.value(pos).tensor_shape() else {
            return false;
        };
        if !matches!(graph.value(pos).dtype(), DataType::Int32 | DataType::Int64)
            || pos_shape.len() != 2
            || cos_shape.len() != 2
            || sin_shape.len() != 2
            || !dims_compatible(pos_shape[0], x_batch)
            || !dims_compatible(pos_shape[1], x_seq)
        {
            return false;
        }
    } else if cos_shape.len() != 3 || sin_shape.len() != 3 {
        return false;
    }

    // ai.onnx::RotaryEmbedding (opset 23): (X, cos_cache, sin_cache[, position_ids])
    let name = node.name.clone();
    let mut new_inputs = vec![Some(x), Some(cos_cache), Some(sin_cache)];
    if let Some(pos) = pos_ids {
        let pos = if graph.value(pos).dtype() == DataType::Int32 {
            emit_cast(
                graph,
                pos,
                DataType::Int64,
                helper_name(&name, "positions_i64"),
                emitted,
            )
        } else {
            pos
        };
        new_inputs.push(Some(pos));
    }
    let replacement = make_default_node(
        "RotaryEmbedding",
        new_inputs,
        vec![Some(y)],
        new_attrs,
        name,
    );
    let new_id = graph.replace_node(id, replacement);
    emitted.insert(new_id);
    true
}

fn lower_linear_attention(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    // Reject contrib-only attributes (e.g. `state_window`) or unknown attrs.
    if node.attributes.keys().any(|k| {
        !matches!(
            k.as_str(),
            "q_num_heads" | "kv_num_heads" | "v_num_heads" | "update_rule" | "scale"
        )
    }) {
        return false;
    }

    // Legacy `com.microsoft::LinearAttention` ignores `v_num_heads` (state head
    // count is always `kv_num_heads`), whereas opset-29 `ai.onnx::LinearAttention`
    // uses positive `v_num_heads` to change the recurrent state head count.
    // Decline lowering if a positive `v_num_heads != kv_num_heads` is present,
    // and strip redundant `v_num_heads` (0 or equal to `kv_num_heads`) so opset
    // 29 matches legacy geometry.
    let kv_heads = node.attr("kv_num_heads").and_then(Attribute::as_int);
    if let Some(attr) = node.attr("v_num_heads") {
        match attr.as_int() {
            Some(0) => {}
            Some(v) if v > 0 && Some(v) == kv_heads => {}
            _ => return false,
        }
    }

    let mut cleaned_attrs = node.attributes.clone();
    cleaned_attrs.remove("v_num_heads");
    let mut probe = Node::new_with_output_slots(
        NodeId(0),
        "LinearAttention",
        node.inputs().to_vec(),
        node.outputs().to_vec(),
    );
    probe.attributes = cleaned_attrs.clone();
    // Must satisfy standard opset-29 head geometry (rejects inverse GQA etc.).
    let Ok(heads) = Heads::from_node(&probe, Some(OPSET_LINEAR_ATTENTION)) else {
        return false;
    };

    if !(3..=6).contains(&node.inputs().len())
        || node.inputs()[0].is_none()
        || node.inputs()[1].is_none()
        || node.inputs()[2].is_none()
    {
        return false;
    }
    // Standard opset-29 LinearAttention requires output 0 and present_state output 1
    // (plus optional states trajectory output 2).
    if !(2..=3).contains(&node.outputs().len())
        || node.outputs()[0].is_none()
        || node.outputs()[1].is_none()
    {
        return false;
    }

    let mode = match node.attr("update_rule") {
        None => "gated_delta",
        Some(attr) => match attr.as_str() {
            Some(s) => s,
            None => return false,
        },
    };
    let has_decay = node.inputs().get(4).copied().flatten().is_some();
    let has_beta = node.inputs().get(5).copied().flatten().is_some();
    if gate_error(mode, has_decay, has_beta).is_some() {
        return false;
    }
    if let Some(attr) = node.attr("scale")
        && attr.as_float().is_none()
    {
        return false;
    }

    // Validate dtypes match standard opset-29 requirements.
    let q = node.inputs()[0].unwrap();
    let k = node.inputs()[1].unwrap();
    let v = node.inputs()[2].unwrap();
    let past_state = node.inputs().get(3).copied().flatten();
    let decay = node.inputs().get(4).copied().flatten();
    let beta = node.inputs().get(5).copied().flatten();
    let out0 = node.outputs()[0].unwrap();
    let out1 = node.outputs()[1].unwrap();
    let out2 = node.outputs().get(2).copied().flatten();

    let act_dtype = graph.value(q).dtype();
    if !is_standard_compute_float(act_dtype) {
        return false;
    }
    for val in [k, v, out0].into_iter().chain(decay).chain(beta) {
        let dt = graph.value(val).dtype();
        if dt != DataType::Undefined && dt != act_dtype {
            return false;
        }
    }
    let state_dtype = past_state
        .map(|s| graph.value(s).dtype())
        .filter(|&d| d != DataType::Undefined)
        .unwrap_or(act_dtype);
    if !is_standard_compute_float(state_dtype) {
        return false;
    }
    for val in [Some(out1), out2].into_iter().flatten() {
        let dt = graph.value(val).dtype();
        if dt != DataType::Undefined && dt != state_dtype {
            return false;
        }
    }

    // Verify packed key heads and value hidden dim match standard opset-29
    // layout (contrib LinearAttention allows packed key heads < kv_num_heads).
    let (Some(q_shape), Some(k_shape), Some(v_shape)) = (
        graph.value(q).tensor_shape(),
        graph.value(k).tensor_shape(),
        graph.value(v).tensor_shape(),
    ) else {
        return false;
    };
    if q_shape.len() != 3 || k_shape.len() != 3 || v_shape.len() != 3 {
        return false;
    }
    match (&q_shape[2], &k_shape[2]) {
        (Dim::Static(q_h), Dim::Static(k_h)) => {
            if *q_h == 0 || !q_h.is_multiple_of(heads.query) {
                return false;
            }
            let d_k = *q_h / heads.query;
            if heads.packed_key_heads(*k_h, d_k, true).is_err() {
                return false;
            }
        }
        (Dim::Symbolic(qs), Dim::Symbolic(ks)) if qs == ks && heads.query == heads.key => {}
        _ => return false,
    }
    if let Dim::Static(v_h) = v_shape[2]
        && (v_h == 0 || !v_h.is_multiple_of(heads.state))
    {
        return false;
    }

    let inputs = node.inputs().to_vec();
    let outputs = node.outputs().to_vec();
    let name = node.name.clone();
    let replacement = make_default_node("LinearAttention", inputs, outputs, cleaned_attrs, name);
    let new_id = graph.replace_node(id, replacement);
    emitted.insert(new_id);
    true
}

// ─── Matrix / GEMM ───────────────────────────────────────────────────────────

fn lower_fused_matmul(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if node.attributes.keys().any(|k| {
        !matches!(
            k.as_str(),
            "transA" | "transB" | "transBatchA" | "transBatchB" | "alpha"
        )
    }) {
        return false;
    }
    let [Some(a), Some(b)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (a, b, y) = (*a, *b, *y);

    let flag = |name: &str| match node.attr(name) {
        None => Some(false),
        Some(Attribute::Int(v)) => Some(*v != 0),
        _ => None,
    };
    let (Some(trans_a), Some(trans_b), Some(trans_batch_a), Some(trans_batch_b)) = (
        flag("transA"),
        flag("transB"),
        flag("transBatchA"),
        flag("transBatchB"),
    ) else {
        return false;
    };
    let alpha = match node.attr("alpha") {
        None => 1.0f32,
        Some(Attribute::Float(v)) if v.is_finite() => *v,
        _ => return false,
    };

    let a_shape = graph.value(a).tensor_shape().cloned();
    let b_shape = graph.value(b).tensor_shape().cloned();
    if trans_batch_a || trans_batch_b {
        let (Some(as_), Some(bs_)) = (&a_shape, &b_shape) else {
            return false;
        };
        if as_.len() < 3 || as_.len() != bs_.len() {
            return false;
        }
    }
    let perm_a = if trans_a || trans_batch_a {
        let Some(ref as_) = a_shape else {
            return false;
        };
        if as_.len() < 2 {
            return false;
        }
        let axes = fused_operand_axes(as_.len(), trans_a, trans_batch_a);
        let identity = axes.iter().enumerate().all(|(i, &ax)| i == ax);
        if identity {
            None
        } else {
            Some((axes, as_.clone()))
        }
    } else {
        None
    };
    let perm_b = if trans_b || trans_batch_b {
        let Some(ref bs_) = b_shape else {
            return false;
        };
        if bs_.len() < 2 {
            return false;
        }
        let axes = fused_operand_axes(bs_.len(), trans_b, trans_batch_b);
        let identity = axes.iter().enumerate().all(|(i, &ax)| i == ax);
        if identity {
            None
        } else {
            Some((axes, bs_.clone()))
        }
    } else {
        None
    };

    let y_dtype = {
        let yd = graph.value(y).dtype();
        if yd != DataType::Undefined {
            yd
        } else {
            graph.value(a).dtype()
        }
    };
    let widen = alpha != 1.0 && matches!(y_dtype, DataType::Float16 | DataType::BFloat16);
    if alpha != 1.0 && !is_float_dtype(y_dtype)
        || widen
            && [a, b]
                .iter()
                .any(|&operand| !dtypes_compatible(graph.value(operand).dtype(), y_dtype))
    {
        return false;
    }

    let name = node.name.clone();

    // Widen before layout changes: a transpose of FP32 values can use the
    // canonical matrix lane without permuting a packed half-word buffer.
    let [a, b] = if widen {
        [(a, "a_f32"), (b, "b_f32")].map(|(operand, suffix)| {
            emit_cast(
                graph,
                operand,
                DataType::Float32,
                helper_name(&name, suffix),
                emitted,
            )
        })
    } else {
        [a, b]
    };
    let a_eff = if let Some((axes, raw_shape)) = perm_a {
        let permuted: Shape = axes.iter().map(|&ax| raw_shape[ax]).collect();
        let a_t = graph.create_value(graph.value(a).dtype(), permuted);
        let mut attrs = HashMap::new();
        attrs.insert(
            "perm".into(),
            Attribute::Ints(axes.into_iter().map(|ax| ax as i64).collect()),
        );
        let t_node = make_default_node(
            "Transpose",
            vec![Some(a)],
            vec![Some(a_t)],
            attrs,
            helper_name(&name, "transA"),
        );
        let tid = graph.insert_node(t_node);
        emitted.insert(tid);
        a_t
    } else {
        a
    };

    let b_eff = if let Some((axes, raw_shape)) = perm_b {
        let permuted: Shape = axes.iter().map(|&ax| raw_shape[ax]).collect();
        let b_t = graph.create_value(graph.value(b).dtype(), permuted);
        let mut attrs = HashMap::new();
        attrs.insert(
            "perm".into(),
            Attribute::Ints(axes.into_iter().map(|ax| ax as i64).collect()),
        );
        let t_node = make_default_node(
            "Transpose",
            vec![Some(b)],
            vec![Some(b_t)],
            attrs,
            helper_name(&name, "transB"),
        );
        let tid = graph.insert_node(t_node);
        emitted.insert(tid);
        b_t
    } else {
        b
    };

    if alpha == 1.0 {
        let mm = make_default_node(
            "MatMul",
            vec![Some(a_eff), Some(b_eff)],
            vec![Some(y)],
            HashMap::new(),
            name,
        );
        let mm_id = graph.replace_node(id, mm);
        emitted.insert(mm_id);
    } else {
        // Scale the accumulator before narrowing the result: the unscaled
        // product may overflow FP16. Keep the original storage-typed alpha.
        let compute_dtype = if widen { DataType::Float32 } else { y_dtype };
        let alpha = match y_dtype {
            DataType::Float16 => crate::standard_fusion::f16_to_f32(f32_to_f16_bits(alpha)),
            DataType::BFloat16 => crate::standard_fusion::bf16_to_f32(f32_to_bf16_bits(alpha)),
            _ => alpha,
        };
        let Some(alpha_val) = create_scalar_float_initializer(graph, compute_dtype, alpha) else {
            return false;
        };
        let mm_out = create_value_like(graph, y);
        graph.value_mut(mm_out).set_dtype(compute_dtype);
        let mm = make_default_node(
            "MatMul",
            vec![Some(a_eff), Some(b_eff)],
            vec![Some(mm_out)],
            HashMap::new(),
            helper_name(&name, "matmul"),
        );
        let mm_id = graph.insert_node(mm);
        emitted.insert(mm_id);

        let scaled = if widen {
            create_value_like(graph, mm_out)
        } else {
            y
        };
        let scale = make_default_node(
            "Mul",
            vec![Some(mm_out), Some(alpha_val)],
            vec![Some(scaled)],
            HashMap::new(),
            if widen {
                helper_name(&name, "scale")
            } else {
                name.clone()
            },
        );
        let replacement = if widen {
            emitted.insert(graph.insert_node(scale));
            cast_node(scaled, y, y_dtype, name)
        } else {
            scale
        };
        emitted.insert(graph.replace_node(id, replacement));
    }
    true
}

fn lower_fused_matmul_bias(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(a), Some(b), Some(bias)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (a, b, bias, y) = (*a, *b, *bias, *y);
    let a_dtype = graph.value(a).dtype();
    if !dtypes_compatible(a_dtype, graph.value(b).dtype())
        || !dtypes_compatible(a_dtype, graph.value(bias).dtype())
    {
        return false;
    }
    let name = node.name.clone();
    let mm_out = create_value_like(graph, y);
    let mm = make_default_node(
        "MatMul",
        vec![Some(a), Some(b)],
        vec![Some(mm_out)],
        HashMap::new(),
        helper_name(&name, "matmul"),
    );
    let mm_id = graph.insert_node(mm);
    emitted.insert(mm_id);

    let add = make_default_node(
        "Add",
        vec![Some(mm_out), Some(bias)],
        vec![Some(y)],
        HashMap::new(),
        name,
    );
    let add_id = graph.replace_node(id, add);
    emitted.insert(add_id);
    true
}

fn lower_fused_gemm(
    graph: &mut Graph,
    id: NodeId,
    _captured: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let node = graph.node(id);
    if !node.attributes.is_empty() {
        return false;
    }
    let [Some(a), Some(b), Some(bias)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (a, b, bias, y) = (*a, *b, *bias, *y);
    let a_dtype = graph.value(a).dtype();
    if !dtypes_compatible(a_dtype, graph.value(b).dtype())
        || !dtypes_compatible(a_dtype, graph.value(bias).dtype())
    {
        return false;
    }
    let name = node.name.clone();
    let mm_out = create_value_like(graph, y);
    let mm = make_default_node(
        "MatMul",
        vec![Some(a), Some(b)],
        vec![Some(mm_out)],
        HashMap::new(),
        helper_name(&name, "matmul"),
    );
    let mm_id = graph.insert_node(mm);
    emitted.insert(mm_id);

    let biased = create_value_like(graph, y);
    let add = make_default_node(
        "Add",
        vec![Some(mm_out), Some(bias)],
        vec![Some(biased)],
        HashMap::new(),
        helper_name(&name, "bias_add"),
    );
    let add_id = graph.insert_node(add);
    emitted.insert(add_id);

    let relu = make_default_node(
        "Relu",
        vec![Some(biased)],
        vec![Some(y)],
        HashMap::new(),
        name,
    );
    let relu_id = graph.replace_node(id, relu);
    emitted.insert(relu_id);
    true
}

// ─── Linear Algebra (`pkg.torch.aten`) ───────────────────────────────────────

fn lower_inverse(graph: &mut Graph, id: NodeId) -> bool {
    if let Some(&ver) = graph.opset_imports().get(TORCH_ATEN_DOMAIN)
        && ver != 1
    {
        return false;
    }
    let node = graph.node(id);
    if !matches!(MatrixOp::from_node(node), Ok(MatrixOp::Inverse)) {
        return false;
    }
    let [Some(x)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let (x, y) = (*x, *y);
    let x_dtype = graph.value(x).dtype();
    if x_dtype != DataType::Undefined && !is_linalg_float(x_dtype) {
        return false;
    }
    let name = node.name.clone();
    let mut replacement = Node::new(NodeId(0), "linalg_inv", vec![Some(x)], vec![y]);
    replacement.set_domain(TORCH_ATEN_DOMAIN);
    replacement.name = name;
    graph.replace_node(id, replacement);
    graph.ensure_opset_import(TORCH_ATEN_DOMAIN, 1);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::static_shape;

    fn contrib_node(
        op_type: &str,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
        attrs: HashMap<String, Attribute>,
    ) -> Node {
        let mut node = Node::new_with_output_slots(NodeId(0), op_type, inputs, outputs);
        node.set_domain(MICROSOFT_DOMAIN);
        node.attributes = attrs;
        node
    }

    fn run(graph: &mut Graph) {
        MicrosoftDomainLowering::new()
            .run(graph, &PassContext::new())
            .expect("MicrosoftDomainLowering must succeed");
    }

    fn count_domain(graph: &Graph, domain: &str) -> usize {
        graph
            .nodes()
            .values()
            .filter(|n| n.domain() == domain)
            .count()
    }

    #[test]
    fn lowers_direct_activations_and_bumps_opset_with_legacy_pinning() {
        let mut g = Graph::new();
        g.set_opset_import("", 14);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        // Pre-existing legacy default-domain node that must get pinned to 14.
        let legacy = g.create_value(DataType::Float32, static_shape([2, 4]));
        let legacy_id = g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![legacy]));

        let g1 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "Gelu",
            vec![Some(legacy)],
            vec![Some(g1)],
            HashMap::new(),
        ));
        let g2 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "FastGelu",
            vec![Some(g1)],
            vec![Some(g2)],
            HashMap::new(),
        ));
        let g3 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "Silu",
            vec![Some(g2)],
            vec![Some(g3)],
            HashMap::new(),
        ));
        g.add_output(g3);

        run(&mut g);

        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 0);
        assert_eq!(g.opset_imports().get("").copied(), Some(OPSET_SWISH));
        assert_eq!(g.node(legacy_id).version, Some(14));

        let ops: Vec<(&str, Option<&str>, Option<f32>)> = g
            .topological_order()
            .unwrap()
            .into_iter()
            .map(|id| {
                let n = g.node(id);
                (
                    n.op_type.as_str(),
                    n.attr("approximate").and_then(Attribute::as_str),
                    n.attr("alpha").and_then(Attribute::as_float),
                )
            })
            .collect();
        assert_eq!(
            ops,
            vec![
                ("Relu", None, None),
                ("Gelu", None, None),
                ("Gelu", Some("tanh"), None),
                ("Swish", None, None),
            ]
        );
    }

    #[test]
    fn lowers_scaled_silu_variants_and_bias_activations() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 2, 4]));
        let bias = g.create_named_value("bias", DataType::Float16, static_shape([4]));
        let skip = g.create_named_value("skip", DataType::Float16, static_shape([1, 2, 4]));
        let scale = g.create_named_value("scale", DataType::Float32, Shape::new());
        let x32 = g.create_named_value("x32", DataType::Float32, static_shape([1, 2, 4]));
        let b32 = g.create_named_value("b32", DataType::Float32, static_shape([4]));
        for v in [x, bias, skip, scale, x32, b32] {
            g.add_input(v);
        }
        // BiasAdd lowers cleanly for exact [N,S,C]/[C]/[N,S,C] FP16 shapes.
        let y1 = g.create_value(DataType::Float16, static_shape([1, 2, 4]));
        g.insert_node(contrib_node(
            "BiasAdd",
            vec![Some(x), Some(bias), Some(skip)],
            vec![Some(y1)],
            HashMap::new(),
        ));
        // Narrow FP16 BiasGelu and biased FastGelu stay unlowered to preserve
        // FP32 intermediate accumulation precision.
        let y2 = g.create_value(DataType::Float16, static_shape([1, 2, 4]));
        g.insert_node(contrib_node(
            "BiasGelu",
            vec![Some(y1), Some(bias)],
            vec![Some(y2)],
            HashMap::new(),
        ));
        let y3 = g.create_value(DataType::Float16, static_shape([1, 2, 4]));
        g.insert_node(contrib_node(
            "FastGelu",
            vec![Some(y2), Some(bias)],
            vec![Some(y3)],
            HashMap::new(),
        ));
        // FP32 BiasGelu and biased FastGelu lower cleanly.
        let y32_1 = g.create_value(DataType::Float32, static_shape([1, 2, 4]));
        g.insert_node(contrib_node(
            "BiasGelu",
            vec![Some(x32), Some(b32)],
            vec![Some(y32_1)],
            HashMap::new(),
        ));
        let y32_2 = g.create_value(DataType::Float32, static_shape([1, 2, 4]));
        g.insert_node(contrib_node(
            "FastGelu",
            vec![Some(y32_1), Some(b32)],
            vec![Some(y32_2)],
            HashMap::new(),
        ));
        // FP16 ScaledSiLU with FP32 scale / f32 alpha lowers via FP32 multiply
        // + narrow Cast so exact FP32 product precision is preserved.
        let y4 = g.create_value(DataType::Float16, static_shape([1, 2, 4]));
        g.insert_node(contrib_node(
            "ScaledSiLU",
            vec![Some(y3), Some(scale)],
            vec![Some(y4)],
            HashMap::new(),
        ));
        let y5 = g.create_value(DataType::Float16, static_shape([1, 2, 4]));
        let mut alpha_attr = HashMap::new();
        alpha_attr.insert("alpha".into(), Attribute::Float(1.5));
        g.insert_node(contrib_node(
            "ScaledSiLU",
            vec![Some(y4)],
            vec![Some(y5)],
            alpha_attr,
        ));
        g.add_output(y5);
        g.add_output(y32_2);

        run(&mut g);

        assert_eq!(
            count_domain(&g, MICROSOFT_DOMAIN),
            2,
            "narrow FP16 BiasGelu and biased FastGelu must stay unlowered"
        );
        assert_eq!(g.opset_imports().get("").copied(), Some(OPSET_SWISH));
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Cast").count(),
            4,
            "FP16 ScaledSiLU with FP32 scale/alpha wraps Mul in Cast(f32)+Cast(f16)"
        );
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Swish").count(),
            2
        );
    }

    #[test]
    fn skips_simplified_norm_when_inv_std_var_is_used() {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let s = g.create_named_value("s", DataType::Float32, static_shape([4]));
        g.add_input(x);
        g.add_input(s);
        let y = g.create_value(DataType::Float32, static_shape([2, 4]));
        let inv = g.create_value(DataType::Float32, static_shape([2, 1]));
        g.insert_node(contrib_node(
            "SimplifiedLayerNormalization",
            vec![Some(x), Some(s)],
            vec![Some(y), Some(inv)],
            HashMap::new(),
        ));
        g.add_output(y);
        g.add_output(inv);

        run(&mut g);
        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
    }

    #[test]
    fn lowers_skip_norms_and_wires_residual_sum_output() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let skip = g.create_named_value("skip", DataType::Float32, static_shape([2, 4]));
        let gamma = g.create_named_value("gamma", DataType::Float32, static_shape([4]));
        let beta = g.create_named_value("beta", DataType::Float32, static_shape([4]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([4]));
        for v in [x, skip, gamma, beta, bias] {
            g.add_input(v);
        }
        let y1 = g.create_value(DataType::Float32, static_shape([2, 4]));
        let mean = g.create_value(DataType::Float32, static_shape([2, 1]));
        let inv = g.create_value(DataType::Float32, static_shape([2, 1]));
        let sum1 = g.create_value(DataType::Float32, static_shape([2, 4]));
        let mut skip_ln_attrs = HashMap::new();
        skip_ln_attrs.insert("epsilon".into(), Attribute::Float(1e-12));
        g.insert_node(contrib_node(
            "SkipLayerNormalization",
            vec![Some(x), Some(skip), Some(gamma), Some(beta), Some(bias)],
            vec![Some(y1), Some(mean), Some(inv), Some(sum1)],
            skip_ln_attrs,
        ));

        let y2 = g.create_value(DataType::Float32, static_shape([2, 4]));
        let dead_mean = g.create_value(DataType::Float32, static_shape([2, 1]));
        let dead_inv = g.create_value(DataType::Float32, static_shape([2, 1]));
        let sum2 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "SkipSimplifiedLayerNormalization",
            vec![Some(y1), Some(sum1), Some(gamma)],
            vec![Some(y2), Some(dead_mean), Some(dead_inv), Some(sum2)],
            HashMap::new(),
        ));
        for out in [mean, inv, y2, sum2] {
            g.add_output(out);
        }

        run(&mut g);

        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 0);
        let ln = g
            .nodes()
            .values()
            .find(|n| n.op_type == "LayerNormalization")
            .unwrap();
        assert_eq!(
            ln.attr("epsilon").and_then(Attribute::as_float),
            Some(1e-12)
        );
        assert!(g.nodes().values().any(|n| n.op_type == "RMSNormalization"));
        assert!(!g.values().contains(dead_mean));
        assert!(!g.values().contains(dead_inv));
    }

    #[test]
    fn rotary_embedding_reorders_inputs_and_respects_non_standard_attrs() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 4, 8]));
        let pos = g.create_named_value("pos", DataType::Int64, static_shape([1, 4]));
        let cos = g.create_named_value("cos", DataType::Float32, static_shape([16, 4]));
        let sin = g.create_named_value("sin", DataType::Float32, static_shape([16, 4]));
        for v in [x, pos, cos, sin] {
            g.add_input(v);
        }

        // Standard-compatible (scale == 1.0 is stripped cleanly).
        let y_ok = g.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
        let mut ok_attrs = HashMap::new();
        ok_attrs.insert("interleaved".into(), Attribute::Int(1));
        ok_attrs.insert("scale".into(), Attribute::Float(1.0));
        g.insert_node(contrib_node(
            "RotaryEmbedding",
            vec![Some(x), Some(pos), Some(cos), Some(sin)],
            vec![Some(y_ok)],
            ok_attrs,
        ));

        // Non-standard scale != 1.0 must NOT be lowered.
        let y_skip = g.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
        let mut bad_attrs = HashMap::new();
        bad_attrs.insert("scale".into(), Attribute::Float(0.5));
        g.insert_node(contrib_node(
            "RotaryEmbedding",
            vec![Some(x), Some(pos), Some(cos), Some(sin)],
            vec![Some(y_skip)],
            bad_attrs,
        ));
        g.add_output(y_ok);
        g.add_output(y_skip);

        run(&mut g);

        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
        let std_rot = g
            .nodes()
            .values()
            .find(|n| n.is_default_domain() && n.op_type == "RotaryEmbedding")
            .unwrap();
        assert_eq!(
            std_rot.inputs(),
            &[Some(x), Some(cos), Some(sin), Some(pos)]
        );
        assert_eq!(
            std_rot.attr("interleaved").and_then(Attribute::as_int),
            Some(1)
        );
        assert!(std_rot.attr("scale").is_none());
    }

    #[test]
    fn rotary_embedding_widens_int32_positions_for_the_standard_schema() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 23);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = graph.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
        let pos = graph.create_value(DataType::Int32, static_shape([1, 4]));
        let cos = graph.create_value(DataType::Float32, static_shape([16, 4]));
        let sin = graph.create_value(DataType::Float32, static_shape([16, 4]));
        let y = graph.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
        graph.set_inputs(vec![x, pos, cos, sin]);
        graph.set_outputs(vec![y]);
        graph.insert_node(contrib_node(
            "RotaryEmbedding",
            vec![Some(x), Some(pos), Some(cos), Some(sin)],
            vec![Some(y)],
            HashMap::new(),
        ));
        run(&mut graph);
        let rotary = graph.node(graph.value(y).producer().unwrap());
        assert!(rotary.is_default_domain());
        let widened = rotary.inputs()[3].unwrap();
        assert_eq!(&rotary.inputs()[..3], &[Some(x), Some(cos), Some(sin)]);
        assert_eq!(graph.value(widened).dtype(), DataType::Int64);
        let cast = graph.node(graph.value(widened).producer().unwrap());
        assert_eq!(cast.op_type, "Cast");
        assert_eq!(cast.inputs(), &[Some(pos)]);
        assert_eq!(graph.value(pos).dtype(), DataType::Int32);
    }

    #[test]
    fn linear_attention_lowers_standard_and_skips_inverse_gqa() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 8]));
        let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 4]));
        let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 4]));
        let q_inv = g.create_named_value("q_inv", DataType::Float32, static_shape([1, 2, 4]));
        let k_inv = g.create_named_value("k_inv", DataType::Float32, static_shape([1, 2, 8]));
        let v_inv = g.create_named_value("v_inv", DataType::Float32, static_shape([1, 2, 8]));
        for val in [q, k, v, q_inv, k_inv, v_inv] {
            g.add_input(val);
        }

        // Standard GQA: q_num_heads=4, kv_num_heads=2, update_rule="linear"
        let y_ok = g.create_value(DataType::Float32, static_shape([1, 2, 8]));
        let s_ok = g.create_value(DataType::Float32, static_shape([1, 2, 2, 2]));
        let mut attrs_ok = HashMap::new();
        attrs_ok.insert("q_num_heads".into(), Attribute::Int(4));
        attrs_ok.insert("kv_num_heads".into(), Attribute::Int(2));
        attrs_ok.insert("update_rule".into(), Attribute::String("linear".into()));
        g.insert_node(contrib_node(
            "LinearAttention",
            vec![Some(q), Some(k), Some(v)],
            vec![Some(y_ok), Some(s_ok)],
            attrs_ok,
        ));

        // Inverse GQA: q_num_heads=2 < kv_num_heads=4 -> must NOT lower.
        let y_inv = g.create_value(DataType::Float32, static_shape([1, 2, 8]));
        let s_inv = g.create_value(DataType::Float32, static_shape([1, 2, 4, 2]));
        let mut attrs_inv = HashMap::new();
        attrs_inv.insert("q_num_heads".into(), Attribute::Int(2));
        attrs_inv.insert("kv_num_heads".into(), Attribute::Int(4));
        attrs_inv.insert("update_rule".into(), Attribute::String("linear".into()));
        g.insert_node(contrib_node(
            "LinearAttention",
            vec![Some(q_inv), Some(k_inv), Some(v_inv)],
            vec![Some(y_inv), Some(s_inv)],
            attrs_inv,
        ));
        for out in [y_ok, s_ok, y_inv, s_inv] {
            g.add_output(out);
        }

        run(&mut g);

        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
        assert_eq!(
            g.nodes()
                .values()
                .filter(|n| n.is_default_domain() && n.op_type == "LinearAttention")
                .count(),
            1
        );
        assert_eq!(
            g.opset_imports().get("").copied(),
            Some(OPSET_LINEAR_ATTENTION)
        );
    }

    #[test]
    fn lowers_fused_matmuls_and_inverse() {
        let mut g = Graph::new();
        g.set_opset_import("", 14);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2, 3]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([4, 3]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([4]));
        let sq = g.create_named_value("sq", DataType::Float64, static_shape([2, 2]));
        for v in [a, b, bias, sq] {
            g.add_input(v);
        }

        let y1 = g.create_value(DataType::Float32, static_shape([2, 4]));
        let mut fm_attrs = HashMap::new();
        fm_attrs.insert("transB".into(), Attribute::Int(1));
        fm_attrs.insert("alpha".into(), Attribute::Float(0.5));
        g.insert_node(contrib_node(
            "FusedMatMul",
            vec![Some(a), Some(b)],
            vec![Some(y1)],
            fm_attrs,
        ));

        let b_plain = g.create_named_value("b_plain", DataType::Float32, static_shape([3, 4]));
        g.add_input(b_plain);
        let y2 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "FusedMatMulBias",
            vec![Some(a), Some(b_plain), Some(bias)],
            vec![Some(y2)],
            HashMap::new(),
        ));
        let y3 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "FusedGemm",
            vec![Some(a), Some(b_plain), Some(bias)],
            vec![Some(y3)],
            HashMap::new(),
        ));
        let y4 = g.create_value(DataType::Float64, static_shape([2, 2]));
        g.insert_node(contrib_node(
            "Inverse",
            vec![Some(sq)],
            vec![Some(y4)],
            HashMap::new(),
        ));
        for out in [y1, y2, y3, y4] {
            g.add_output(out);
        }

        run(&mut g);

        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 0);
        assert_eq!(count_domain(&g, TORCH_ATEN_DOMAIN), 1);
        assert_eq!(g.opset_imports().get(TORCH_ATEN_DOMAIN).copied(), Some(1));
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "MatMul").count(),
            3
        );
        assert_eq!(
            g.nodes()
                .values()
                .filter(|n| n.op_type == "Transpose")
                .count(),
            1
        );
        assert_eq!(g.nodes().values().filter(|n| n.op_type == "Mul").count(), 1);
        assert_eq!(g.nodes().values().filter(|n| n.op_type == "Add").count(), 2);
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Relu").count(),
            1
        );
        assert_eq!(
            g.nodes()
                .values()
                .filter(|n| n.op_type == "linalg_inv")
                .count(),
            1
        );
    }

    #[test]
    fn narrow_fused_matmul_scales_before_narrowing() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut graph = Graph::new();
            graph.set_opset_import("", 13);
            graph.set_opset_import(MICROSOFT_DOMAIN, 1);
            let [a, b, y, unscaled] =
                [(); 4].map(|()| graph.create_value(dtype, static_shape([1, 1])));
            graph.set_inputs(vec![a, b]);
            graph.set_outputs(vec![y, unscaled]);
            for (output, alpha) in [(y, 0.50024), (unscaled, 1.0)] {
                graph.insert_node(contrib_node(
                    "FusedMatMul",
                    vec![Some(a), Some(b)],
                    vec![Some(output)],
                    HashMap::from([("alpha".into(), Attribute::Float(alpha))]),
                ));
            }
            run(&mut graph);
            graph.validate().unwrap();
            let producer = |value| graph.node(graph.value(value).producer().unwrap());
            let result = producer(y);
            assert_eq!(result.op_type, "Cast");
            assert_eq!(
                result.attr("to").and_then(Attribute::as_int),
                Some(i64::from(dtype.to_onnx()))
            );
            let scale = producer(result.inputs()[0].unwrap());
            assert_eq!(scale.op_type, "Mul");
            let alpha = &graph.initializers()[&scale.inputs()[1].unwrap()];
            let WeightRef::Inline(alpha) = alpha else {
                panic!("scaled MatMul must bind an FP32 scalar initializer");
            };
            assert_eq!(alpha.dtype, DataType::Float32);
            assert_eq!(nxrt_ir::read_scalar_le::<f32>(&alpha.data).unwrap(), 0.5);
            let product = producer(scale.inputs()[0].unwrap());
            assert_eq!(product.op_type, "MatMul");
            for (operand, source) in product.input_values().zip([a, b]) {
                assert_eq!(graph.value(operand).dtype(), DataType::Float32);
                assert_eq!(producer(operand).op_type, "Cast");
                assert_eq!(producer(operand).inputs(), &[Some(source)]);
            }
            assert_eq!(producer(unscaled).op_type, "MatMul");
            assert_eq!(producer(unscaled).inputs(), &[Some(a), Some(b)]);
        }
    }

    #[test]
    fn biased_gelu_lowering_requires_a_proven_last_axis_vector() {
        for op in ["BiasGelu", "FastGelu"] {
            for (bias_shape, lowers) in [
                (static_shape([4]), true),
                (static_shape([1]), false),
                (static_shape([2, 1]), false),
            ] {
                let mut graph = Graph::new();
                graph.set_opset_import("", 20);
                graph.set_opset_import(MICROSOFT_DOMAIN, 1);
                let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
                let bias = graph.create_named_value("bias", DataType::Float32, bias_shape);
                let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 4]));
                graph.add_input(x);
                graph.add_input(bias);
                graph.add_output(y);
                graph.insert_node(contrib_node(
                    op,
                    vec![Some(x), Some(bias)],
                    vec![Some(y)],
                    HashMap::new(),
                ));
                run(&mut graph);
                assert_eq!(
                    count_domain(&graph, MICROSOFT_DOMAIN),
                    usize::from(!lowers),
                    "{op} with bias {:?}",
                    graph.value(bias).tensor_shape()
                );
                graph.validate().unwrap();
            }
        }
    }

    #[test]
    fn allow_opset_bump_false_respects_current_opset() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let s = g.create_named_value("s", DataType::Float32, static_shape([4]));
        g.add_input(x);
        g.add_input(s);
        let y1 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "LayerNormalization",
            vec![Some(x), Some(s)],
            vec![Some(y1)],
            HashMap::new(),
        ));
        let y2 = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "Gelu",
            vec![Some(y1)],
            vec![Some(y2)],
            HashMap::new(),
        ));
        g.add_output(y2);

        MicrosoftDomainLowering::with_config(MicrosoftDomainLoweringConfig {
            allow_opset_bump: false,
            max_opset: Some(29),
        })
        .run(&mut g, &PassContext::new())
        .unwrap();

        // LayerNormalization (opset 17) lowers; Gelu (opset 20) stays unlowered.
        assert_eq!(g.opset_imports().get("").copied(), Some(17));
        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
        assert!(
            g.nodes()
                .values()
                .any(|n| n.is_default_domain() && n.op_type == "LayerNormalization")
        );
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain() == MICROSOFT_DOMAIN && n.op_type == "Gelu")
        );
    }

    #[test]
    fn f16_and_bf16_scalar_encoding_matches_ieee754() {
        assert_eq!(f32_to_f16_bits(1.5), 0x3e00);
        assert_eq!(f32_to_f16_bits(-0.5), 0xb800);
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(1.5), 0x3fc0);
        assert_eq!(f32_to_bf16_bits(-0.5), 0xbf00);
    }

    #[test]
    fn lexical_captures_preserve_skip_sum_and_block_simplified_norm_lowering() {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let cond = g.create_named_value("cond", DataType::Bool, Shape::new());
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let skip = g.create_named_value("skip", DataType::Float32, static_shape([2, 4]));
        let gamma = g.create_named_value("gamma", DataType::Float32, static_shape([4]));
        for v in [cond, x, skip, gamma] {
            g.add_input(v);
        }

        // SkipSimplifiedLayerNormalization whose residual sum is ONLY consumed
        // via lexical capture inside an If branch (not a direct root consumer
        // or root output).
        let y_skip = g.create_named_value("y_skip", DataType::Float32, static_shape([2, 4]));
        let captured_sum =
            g.create_named_value("captured_sum", DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "SkipSimplifiedLayerNormalization",
            vec![Some(x), Some(skip), Some(gamma)],
            vec![Some(y_skip), None, None, Some(captured_sum)],
            HashMap::new(),
        ));

        // SimplifiedLayerNormalization whose inv_std_var is ONLY consumed via
        // lexical capture inside an If branch — must NOT lower to RMSNormalization.
        let y_rms = g.create_named_value("y_rms", DataType::Float32, static_shape([2, 4]));
        let captured_inv =
            g.create_named_value("captured_inv", DataType::Float32, static_shape([2, 1]));
        g.insert_node(contrib_node(
            "SimplifiedLayerNormalization",
            vec![Some(y_skip), Some(gamma)],
            vec![Some(y_rms), Some(captured_inv)],
            HashMap::new(),
        ));

        // Build If branches capturing both `captured_sum` and `captured_inv`.
        let make_branch = |outer_name: &str, shape: [usize; 2]| {
            let mut b = Graph::new();
            b.set_opset_import("", 23);
            let cap = b.create_named_value(outer_name, DataType::Float32, static_shape(shape));
            let out = b.create_named_value("branch_out", DataType::Float32, static_shape(shape));
            b.insert_node(Node::new(NodeId(0), "Identity", vec![Some(cap)], vec![out]));
            b.add_output(out);
            b
        };
        let if_sum_out = g.create_named_value("if_sum", DataType::Float32, static_shape([2, 4]));
        let if_sum_id = g.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(cond)],
            vec![if_sum_out],
        ));
        g.set_subgraph(
            if_sum_id,
            "then_branch",
            make_branch("captured_sum", [2, 4]),
        );
        g.set_subgraph(
            if_sum_id,
            "else_branch",
            make_branch("captured_sum", [2, 4]),
        );

        let if_inv_out = g.create_named_value("if_inv", DataType::Float32, static_shape([2, 1]));
        let if_inv_id = g.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(cond)],
            vec![if_inv_out],
        ));
        g.set_subgraph(
            if_inv_id,
            "then_branch",
            make_branch("captured_inv", [2, 1]),
        );
        g.set_subgraph(
            if_inv_id,
            "else_branch",
            make_branch("captured_inv", [2, 1]),
        );

        g.add_output(y_rms);
        g.add_output(if_sum_out);
        g.add_output(if_inv_out);

        run(&mut g);

        // SkipSimplifiedLayerNormalization lowered AND preserved `captured_sum`!
        assert!(
            g.values().contains(captured_sum),
            "lexically captured residual sum must be preserved"
        );
        assert!(
            g.value(captured_sum).producer().is_some(),
            "lexically captured residual sum must still have its Add producer"
        );
        // SimplifiedLayerNormalization stayed unlowered because `captured_inv` is captured!
        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain() == MICROSOFT_DOMAIN
                    && n.op_type == "SimplifiedLayerNormalization")
        );
    }

    #[test]
    fn guards_reject_ambiguous_defaults_invalid_shapes_and_unsafe_variants() {
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);

        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 4]));
        let skip_bad = g.create_named_value("skip_bad", DataType::Float32, static_shape([3, 2, 4]));
        let bias = g.create_named_value("bias", DataType::Float32, static_shape([4]));
        let x2d = g.create_named_value("x2d", DataType::Float32, static_shape([2, 4]));
        let skip2d = g.create_named_value("skip2d", DataType::Float32, static_shape([2, 4]));
        let gamma = g.create_named_value("gamma", DataType::Float32, static_shape([4]));
        let pos1d = g.create_named_value("pos1d", DataType::Int64, static_shape([1]));
        let cos2d = g.create_named_value("cos2d", DataType::Float32, static_shape([16, 2]));
        let sin2d = g.create_named_value("sin2d", DataType::Float32, static_shape([16, 2]));
        let x4d = g.create_named_value("x4d", DataType::Float32, static_shape([1, 2, 3, 4]));
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 4]));
        let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 4]));
        let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 4]));
        for val in [
            x, skip_bad, bias, x2d, skip2d, gamma, pos1d, cos2d, sin2d, x4d, q, k, v,
        ] {
            g.add_input(val);
        }

        // 1. BiasAdd with mismatched broadcasting skip shape -> declined.
        let y_ba = g.create_value(DataType::Float32, static_shape([3, 2, 4]));
        g.insert_node(contrib_node(
            "BiasAdd",
            vec![Some(x), Some(bias), Some(skip_bad)],
            vec![Some(y_ba)],
            HashMap::new(),
        ));

        // 2. SkipLayerNormalization without explicit epsilon -> declined.
        let y_sln = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "SkipLayerNormalization",
            vec![Some(x2d), Some(skip2d), Some(gamma)],
            vec![Some(y_sln)],
            HashMap::new(),
        ));

        // 3. SimplifiedLayerNormalization with non-FLOAT stash_type=10 -> declined.
        let y_simp = g.create_value(DataType::Float32, static_shape([2, 4]));
        let mut simp_attrs = HashMap::new();
        simp_attrs.insert("stash_type".into(), Attribute::Int(10));
        g.insert_node(contrib_node(
            "SimplifiedLayerNormalization",
            vec![Some(x2d), Some(gamma)],
            vec![Some(y_simp)],
            simp_attrs,
        ));

        // 4. RotaryEmbedding with 1-D scalar-start position_ids=[7] -> declined.
        let y_rot = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
        g.insert_node(contrib_node(
            "RotaryEmbedding",
            vec![Some(x4d), Some(pos1d), Some(cos2d), Some(sin2d)],
            vec![Some(y_rot)],
            HashMap::new(),
        ));

        // 5. LinearAttention with positive v_num_heads != kv_num_heads -> declined.
        let y_la = g.create_value(DataType::Float32, static_shape([1, 2, 8]));
        let s_la = g.create_value(DataType::Float32, static_shape([1, 4, 2, 2]));
        let mut la_attrs = HashMap::new();
        la_attrs.insert("q_num_heads".into(), Attribute::Int(2));
        la_attrs.insert("kv_num_heads".into(), Attribute::Int(2));
        la_attrs.insert("v_num_heads".into(), Attribute::Int(4));
        la_attrs.insert("update_rule".into(), Attribute::String("linear".into()));
        g.insert_node(contrib_node(
            "LinearAttention",
            vec![Some(q), Some(k), Some(v)],
            vec![Some(y_la), Some(s_la)],
            la_attrs,
        ));

        // 6. QuickGelu (default alpha=1.702, alpha=0, alpha=-1) stays unlowered
        // because legacy QuickGelu maps `-inf -> 0.0` while standard Swish
        // evaluates `-inf * 0 = NaN` / `-inf`.
        let y_qg_def = g.create_value(DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "QuickGelu",
            vec![Some(x2d)],
            vec![Some(y_qg_def)],
            HashMap::new(),
        ));
        let y_qg0 = g.create_value(DataType::Float32, static_shape([2, 4]));
        let mut qg0_attrs = HashMap::new();
        qg0_attrs.insert("alpha".into(), Attribute::Float(0.0));
        g.insert_node(contrib_node(
            "QuickGelu",
            vec![Some(x2d)],
            vec![Some(y_qg0)],
            qg0_attrs,
        ));
        let y_qgn = g.create_value(DataType::Float32, static_shape([2, 4]));
        let mut qgn_attrs = HashMap::new();
        qgn_attrs.insert("alpha".into(), Attribute::Float(-1.0));
        g.insert_node(contrib_node(
            "QuickGelu",
            vec![Some(x2d)],
            vec![Some(y_qgn)],
            qgn_attrs,
        ));

        for out in [
            y_ba, y_sln, y_simp, y_rot, y_la, s_la, y_qg_def, y_qg0, y_qgn,
        ] {
            g.add_output(out);
        }

        run(&mut g);

        assert_eq!(
            count_domain(&g, MICROSOFT_DOMAIN),
            8,
            "all 8 guarded non-standard / unsafe contrib nodes must remain unlowered"
        );
    }

    #[test]
    fn nested_inline_graph_attribute_captures_preserve_sum_and_block_norm_lowering() {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let cond = g.create_named_value("cond", DataType::Bool, Shape::new());
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let skip = g.create_named_value("skip", DataType::Float32, static_shape([2, 4]));
        let gamma = g.create_named_value("gamma", DataType::Float32, static_shape([4]));
        for v in [cond, x, skip, gamma] {
            g.add_input(v);
        }

        let y_skip = g.create_named_value("y_skip", DataType::Float32, static_shape([2, 4]));
        let gc_sum = g.create_named_value("gc_sum", DataType::Float32, static_shape([2, 4]));
        g.insert_node(contrib_node(
            "SkipSimplifiedLayerNormalization",
            vec![Some(x), Some(skip), Some(gamma)],
            vec![Some(y_skip), None, None, Some(gc_sum)],
            HashMap::new(),
        ));

        let y_rms = g.create_named_value("y_rms", DataType::Float32, static_shape([2, 4]));
        let gc_inv = g.create_named_value("gc_inv", DataType::Float32, static_shape([2, 1]));
        g.insert_node(contrib_node(
            "SimplifiedLayerNormalization",
            vec![Some(y_skip), Some(gamma)],
            vec![Some(y_rms), Some(gc_inv)],
            HashMap::new(),
        ));

        // Build grandchild inline Attribute::Graph inside a child inline
        // Attribute::Graph (two levels deep, NOT in Graph::subgraphs).
        let make_nested_if = |outer_name: &str, shape: [usize; 2]| {
            let mut grandchild = Graph::new();
            grandchild.set_opset_import("", 23);
            let cap =
                grandchild.create_named_value(outer_name, DataType::Float32, static_shape(shape));
            let gc_out =
                grandchild.create_named_value("gc_out", DataType::Float32, static_shape(shape));
            grandchild.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(cap)],
                vec![gc_out],
            ));
            grandchild.add_output(gc_out);

            let mut child = Graph::new();
            child.set_opset_import("", 23);
            let child_cond = child.create_named_value("cond", DataType::Bool, Shape::new());
            let child_out =
                child.create_named_value("child_out", DataType::Float32, static_shape(shape));
            let mut inner_if = Node::new(NodeId(0), "If", vec![Some(child_cond)], vec![child_out]);
            inner_if.attributes.insert(
                "then_branch".into(),
                Attribute::Graph(Box::new(grandchild.clone())),
            );
            inner_if
                .attributes
                .insert("else_branch".into(), Attribute::Graph(Box::new(grandchild)));
            child.insert_node(inner_if);
            child.add_output(child_out);
            child
        };

        let out_sum = g.create_named_value("out_sum", DataType::Float32, static_shape([2, 4]));
        let mut outer_if_sum = Node::new(NodeId(0), "If", vec![Some(cond)], vec![out_sum]);
        let child_sum = make_nested_if("gc_sum", [2, 4]);
        outer_if_sum.attributes.insert(
            "then_branch".into(),
            Attribute::Graph(Box::new(child_sum.clone())),
        );
        outer_if_sum
            .attributes
            .insert("else_branch".into(), Attribute::Graph(Box::new(child_sum)));
        g.insert_node(outer_if_sum);

        let out_inv = g.create_named_value("out_inv", DataType::Float32, static_shape([2, 1]));
        let mut outer_if_inv = Node::new(NodeId(0), "If", vec![Some(cond)], vec![out_inv]);
        let child_inv = make_nested_if("gc_inv", [2, 1]);
        outer_if_inv.attributes.insert(
            "then_branch".into(),
            Attribute::Graph(Box::new(child_inv.clone())),
        );
        outer_if_inv
            .attributes
            .insert("else_branch".into(), Attribute::Graph(Box::new(child_inv)));
        g.insert_node(outer_if_inv);

        g.add_output(y_rms);
        g.add_output(out_sum);
        g.add_output(out_inv);

        run(&mut g);

        assert!(
            g.values().contains(gc_sum) && g.value(gc_sum).producer().is_some(),
            "grandchild inline-graph capture must preserve residual sum ValueId and producer"
        );
        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain() == MICROSOFT_DOMAIN
                    && n.op_type == "SimplifiedLayerNormalization")
        );
    }

    #[test]
    fn allow_opset_bump_false_skips_inverse_for_ep_context_portability() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        g.set_opset_import(MICROSOFT_DOMAIN, 1);
        let sq = g.create_named_value("sq", DataType::Float64, static_shape([2, 2]));
        let out = g.create_named_value("out", DataType::Float64, static_shape([2, 2]));
        g.add_input(sq);
        g.add_output(out);
        g.insert_node(contrib_node(
            "Inverse",
            vec![Some(sq)],
            vec![Some(out)],
            HashMap::new(),
        ));

        MicrosoftDomainLowering::with_config(MicrosoftDomainLoweringConfig {
            allow_opset_bump: false,
            max_opset: Some(29),
        })
        .run(&mut g, &PassContext::new())
        .unwrap();

        assert_eq!(count_domain(&g, MICROSOFT_DOMAIN), 1);
        assert_eq!(count_domain(&g, TORCH_ATEN_DOMAIN), 0);
        assert!(!g.opset_imports().contains_key(TORCH_ATEN_DOMAIN));
    }
}
