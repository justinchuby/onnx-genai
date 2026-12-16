use onnx_runtime_ir::graph_rewrite::Result as OptimizerResult;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext};
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use onnx_runtime_optimizer::OpFusion;
use onnx_runtime_optimizer::RecognitionRule;
use onnx_runtime_optimizer::recognition::{
    MATMUL_NBITS_BIAS, SILU_DECOMPOSITION, capture_node, capture_value,
};
use std::sync::LazyLock;

static GATE_UP: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU gate/up",
        "(x, gs:slots[0:*], us:slots[0:*]) => {
            gate = com.microsoft.MatMulNBits(x, ...gs)
            up = com.microsoft.MatMulNBits(x, ...us)
            activation = Swish(gate) | com.microsoft.Silu(gate)
            out = Mul(activation, up) | Mul(up, activation)
            return out
        }",
        "activation",
    )
    .expect("built-in CPU gate/up pattern must compile; fix its textual definition")
});

static CONV_BN: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU Conv/BatchNormalization",
        "(args:slots[0:*], scale, bias, mean, var) => {
            conv = Conv(...args)
            bn = BatchNormalization(conv, scale, bias, mean, var)
            out = Relu(bn) | bn
            return out
        }",
        "bn",
    )
    .expect("built-in Conv/BatchNormalization pattern must compile; fix its textual definition")
});

static SIBLING_PROJECTION: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU sibling projection",
        "(activation, args:slots[1:*]) => {
            out = MatMul(activation, ...args) | com.microsoft.FusedMatMulBias(activation, ...args)
            return out
        }",
        "out",
    )
    .expect("built-in sibling projection pattern must compile; fix its textual definition")
});

const PROJECTION_FUSION_ENV: &str = "ONNX_GENAI_PROJECTION_FUSION";
const MICROSOFT_DOMAIN: &str = "com.microsoft";
/// Explicit opt-in packed activation arithmetic for lowered GGUF projections.
/// Unset or float32 keeps the default float32 arithmetic. The value may be one
/// arithmetic or an ordered comma-separated composite such as `q8_k,q8_0`:
/// each projection gets the first listed arithmetic the CPU implements for its
/// weight format, and formats none implement keep float32. q8_k lowers
/// Q4_K/Q6_K to ggml Q8_K integer activation dots; q8_0 lowers Q4_0/Q8_0 to
/// per-32 f16-scale Q8_0 activation dots. Both can change outputs.
pub const PACKED_ACTIVATION_ARITHMETIC_ENV: &str = "ONNX_GENAI_CPU_PACKED_ACTIVATION_ARITHMETIC";

fn packed_arithmetic_policy(
    value: Option<std::ffi::OsString>,
) -> Result<Option<onnx_runtime_optimizer::quantized_matmul::PackedArithmeticPolicy>, String> {
    use onnx_runtime_ir::packed_arithmetic::ActivationArithmetic;
    let Some(value) = value else {
        return Ok(None);
    };
    let remedy = "set 'float32' (default), 'q8_k', 'q8_0', or an ordered comma-separated list of distinct integer arithmetics such as 'q8_k,q8_0', or unset it";
    let text = value.to_str().ok_or_else(|| {
        format!("{PACKED_ACTIVATION_ARITHMETIC_ENV}={value:?} is not UTF-8; {remedy}")
    })?;
    if text == "float32" {
        return Ok(None);
    }
    let mut arithmetics = Vec::new();
    for item in text.split(',') {
        let arithmetic = ActivationArithmetic::parse(item)
            .filter(|arithmetic| *arithmetic != ActivationArithmetic::Float32)
            .ok_or_else(|| {
                format!(
                    "{PACKED_ACTIVATION_ARITHMETIC_ENV}={text:?}: {item:?} is not an integer packed activation arithmetic (float32 is only valid alone); {remedy}"
                )
            })?;
        if arithmetics.contains(&arithmetic) {
            return Err(format!(
                "{PACKED_ACTIVATION_ARITHMETIC_ENV}={text:?} lists '{}' more than once; {remedy}",
                arithmetic.name()
            ));
        }
        arithmetics.push(arithmetic);
    }
    Ok(Some(
        onnx_runtime_optimizer::quantized_matmul::PackedArithmeticPolicy {
            arithmetics,
            implements: crate::kernels::block_quantized_matmul::implements_packed_arithmetic,
        },
    ))
}

/// Fails optimization when a CPU policy environment value is invalid, so a
/// misspelled opt-in cannot silently run the default arithmetic.
struct InvalidCpuPolicy(String);

impl OptimizationPass for InvalidCpuPolicy {
    fn name(&self) -> &str {
        "InvalidCpuPolicy"
    }

    fn run(&self, _graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        Err(OptimizerError::Fusion(self.0.clone()))
    }
}

/// CPU-only gate/up `MatMulNBits` fusion.
///
/// The environment gate is captured once when the pass is constructed, so a
/// session's optimization policy cannot change midway through graph rewriting.
pub struct ProjectionFusion {
    enabled: bool,
}

impl ProjectionFusion {
    pub fn new() -> Self {
        Self {
            enabled: std::env::var_os(PROJECTION_FUSION_ENV).is_some_and(|value| value == "1"),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }
}

impl Default for ProjectionFusion {
    fn default() -> Self {
        Self::new()
    }
}

/// The ordered CPU EP optimization registry.
pub fn cpu_optimization_passes() -> Vec<Box<dyn OptimizationPass>> {
    let mut passes = cpu_routed_preparation_passes();
    passes.extend(cpu_sparse_preparation_passes());
    passes.extend(cpu_compute_optimization_passes());
    passes
}

/// Preserve sparse reads and routed projection boundaries before an enclosing
/// device provider claims the remaining standard compute. In particular, a
/// rejected device decode must not materialize an entire sparse table on CPU.
pub(crate) fn cpu_routed_preparation_passes() -> Vec<Box<dyn OptimizationPass>> {
    vec![
        Box::new(onnx_runtime_optimizer::grouped_matmul::GroupedMatMulTransposeFusion),
        Box::new(onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion),
    ]
}

/// Fusing a unique decoded-table consumer preserves sparse reads without
/// claiming any independent grouped matrix-multiply boundary.
pub(crate) fn cpu_sparse_preparation_passes() -> Vec<Box<dyn OptimizationPass>> {
    vec![
        Box::new(onnx_runtime_optimizer::affine_gather::AffineGatherFusion),
        Box::new(onnx_runtime_optimizer::dequantize_packed_gather::DequantizePackedGatherFusion),
    ]
}

pub(crate) fn cpu_compute_optimization_passes() -> Vec<Box<dyn OptimizationPass>> {
    let mut passes: Vec<Box<dyn OptimizationPass>> = vec![
        Box::new(CpuSiluFusion),
        Box::new(crate::storage_attention_fusion::StorageAttentionFusion::new()),
    ];
    let projection_fusion = ProjectionFusion::new();
    if projection_fusion.enabled() {
        passes.push(Box::new(projection_fusion));
    }
    // Preserve immutable quantized RHS topology before generic MatMul+Add
    // becomes FusedMatMulBias. Packed bases keep two inputs and the original
    // Add, including its broadcasting and overlay/base-output identity.
    let packed_arithmetic =
        match packed_arithmetic_policy(std::env::var_os(PACKED_ACTIVATION_ARITHMETIC_ENV)) {
            Ok(policy) => policy,
            Err(message) => {
                passes.push(Box::new(InvalidCpuPolicy(message)));
                None
            }
        };
    if let Some(policy) = packed_arithmetic.clone() {
        passes.push(Box::new(
            onnx_runtime_optimizer::quantized_matmul::PackedGroupedArithmeticStamp { policy },
        ));
    }
    passes.push(Box::new(
        onnx_runtime_optimizer::quantized_matmul::AffineMatMulFusion {
            single_row_only: false,
            max_columns: usize::MAX,
            gguf_layout: crate::kernels::block_quantized_matmul::packed_matmul_layout,
            packed_arithmetic,
        },
    ));
    // Fuse Cast(F16/BF16 [N,K] weight -> F32) -> Gemm(transB=1)/Transpose+MatMul
    // so decode reads half-precision weights directly without widening them to
    // temporary F32 buffers on every forward pass.
    passes.push(Box::new(
        onnx_runtime_optimizer::packed_matmul::PackedMatMulFusion::selecting(|node| {
            node.op_type == onnx_runtime_ir::packed_matmul::HALF_OP
                && onnx_runtime_ir::packed_matmul::half_metadata(node).is_ok()
        }),
    ));
    // The generic fusion machinery emits contrib/private fused ops that the CPU
    // EP registers kernels for. Keeping it EP-scoped prevents those rewrites from
    // shrinking another provider's chance to claim the original standard ops.
    passes.push(Box::new(OpFusion::new()));
    // Q/K/V sibling-projection merge: when 3 (or 2) FusedMatMulBias nodes share
    // the same activation input, merge them into a single wider GEMM + Split.
    //
    // Gated behind ONNX_RT_SIBLING_MERGE=1 — measurement on Apple M1 Max shows
    // BNNS prefers individual smaller GEMMs over one wide merged GEMM:
    //   TTFT +68% regression (91→153 ms at load 6-8, both arms same conditions).
    // Root cause: BNNS internal AMX tiling handles [40,896]×[896,896] more
    // efficiently than [40,896]×[896,1152]. The 24 fewer dispatches do not
    // compensate for the kernel-level efficiency loss.
    //
    // Expected to HELP on the `half_gemm.rs` path (x86_64, non-Apple aarch64)
    // where rayon thread-pool dispatch overhead per call is significant and
    // 1 call with more N-tiles load-balances better than 3 separate calls.
    // Re-evaluate when targeting those platforms.
    let sibling_merge = SiblingProjectionMerge::new();
    if sibling_merge.enabled() {
        passes.push(Box::new(sibling_merge));
    }
    // Always-on, byte-identical bias fold: `Add(MatMulNBits, [N]-bias)` becomes
    // the `MatMulNBits` optional bias input, which the kernel adds inside the
    // native GEMV epilogue instead of paying for a standalone element-wise `Add`.
    passes.push(Box::new(MatMulNBitsBiasFusion::new()));
    // Always-on Conv+BatchNormalization(+Relu) fold: pushes the inference-time BN
    // affine transform back into the Conv weight/bias and folds a trailing Relu
    // into the Conv activation epilogue, eliminating standalone BN/Relu kernels.
    passes.push(Box::new(ConvBatchNormActivationFusion::new()));
    // Always-on, canonical-arithmetic-aware FP32 packed-quantized fusions:
    // 1. Fold constant [N] biases into BlockQuantizedMatMul slot 2
    // 2. Fuse [B|C|X] ShortConv chains into BlockQuantizedShortConv
    // 3. Fuse gate + up + Swish/Silu + Mul (+ down) into BlockQuantizedSwiGLU
    // 4. Fuse remaining sibling projections sharing (x, K) into BlockQuantizedMultiMatMul
    // 5. Fold trailing Gelu / FastGelu / BiasGelu / Silu epilogues onto standalone BlockQuantizedMatMul
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedBiasFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedShortConvFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedSwiGluFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedSiblingFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedEpilogueFusion,
    ));
    passes
}

struct CpuSiluFusion;

impl OptimizationPass for CpuSiluFusion {
    fn name(&self) -> &str {
        "CpuSiluFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let changed = SILU_DECOMPOSITION.rewrite(
            graph,
            |graph, matched| {
                let sigmoid_id = capture_node(matched, "sigmoid")?;
                let sigmoid_output = capture_value(matched, "sigmoid")?;
                let mul_id = capture_node(matched, "out")?;
                let x = capture_value(matched, "x")?;
                Ok((!graph.outputs().contains(&sigmoid_output)
                    && graph.consumers(sigmoid_output) == [mul_id])
                .then_some((sigmoid_id, mul_id, x)))
            },
            |graph, (sigmoid_id, mul_id, x)| {
                let mul = graph.node(mul_id);
                let mut fused = mul.clone();
                fused.op_type = "Swish".to_string();
                fused.set_domain("");
                fused.version = Some(24);
                fused.set_inputs(vec![Some(x)]);
                fused.attributes.clear();
                graph.replace_node(mul_id, fused);
                graph.remove_node(sigmoid_id);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl OptimizationPass for ProjectionFusion {
    fn name(&self) -> &str {
        "CpuProjectionFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if !self.enabled {
            return Ok(());
        }

        let changed = GATE_UP.rewrite(
            graph,
            |graph, matched| {
                let activation_id = capture_node(matched, "activation")?;
                let gate_output = capture_value(matched, "gate")?;
                let up_output = capture_value(matched, "up")?;
                let mul_id = capture_node(matched, "out")?;
                Ok(GateUpCandidate::prepare(
                    graph,
                    activation_id,
                    gate_output,
                    up_output,
                    mul_id,
                    ctx,
                ))
            },
            |graph, candidate| candidate.apply(graph),
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

fn is_silu_like_activation(node: &Node) -> bool {
    if node.op_type == "Silu" && node.domain() == MICROSOFT_DOMAIN {
        return true;
    }
    if node.op_type != "Swish" || !node.is_default_domain() {
        return false;
    }
    match node.attr("alpha") {
        None => true,
        Some(Attribute::Float(alpha)) => *alpha == 1.0,
        Some(_) => false,
    }
}

/// Folds a standalone bias `Add` into the preceding `MatMulNBits`.
///
/// Recognizes the generic pattern `Add(MatMulNBits(A, ...), bias)` where `bias`
/// is a rank-1 `[N]` tensor broadcast over the `MatMulNBits` output's last (`N`)
/// dimension, and rewrites it to `MatMulNBits(A, ..., bias)` using the op's
/// optional bias input (ONNX contrib input index 5). The kernel adds the bias
/// inside the native GEMV epilogue, so the result is byte-identical to running the
/// `MatMul` and `Add` separately while eliminating a full-tensor read/write and a
/// separate kernel launch per decode step (`docs/architecture/ORT2.md` §15.1, RULE 2.1).
///
/// The match is purely structural — it never inspects model identity, and it
/// falls back cleanly (no rewrite) whenever the shapes, dtypes, or fan-out do
/// not fit the pattern.
pub struct MatMulNBitsBiasFusion;

impl MatMulNBitsBiasFusion {
    pub fn new() -> Self {
        Self
    }
}

impl Default for MatMulNBitsBiasFusion {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for MatMulNBitsBiasFusion {
    fn name(&self) -> &str {
        "CpuMatMulNBitsBiasFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let changed = MATMUL_NBITS_BIAS.rewrite(
            graph,
            |graph, matched| {
                let add_id = capture_node(matched, "out")?;
                let matmul_output = capture_value(matched, "projection")?;
                let matmul_id = capture_node(matched, "projection")?;
                let bias = capture_value(matched, "bias")?;
                let add_output = capture_value(matched, "out")?;
                Ok(
                    MatMulNBitsBias::eligible(graph, add_id, matmul_id, matmul_output, bias)
                        .then_some(MatMulNBitsBias {
                            matmul_id,
                            add_id,
                            matmul_output,
                            add_output,
                            bias,
                        }),
                )
            },
            |graph, fusion| fusion.apply(graph),
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

struct MatMulNBitsBias {
    matmul_id: NodeId,
    add_id: NodeId,
    matmul_output: ValueId,
    add_output: ValueId,
    bias: ValueId,
}

impl MatMulNBitsBias {
    fn eligible(
        graph: &Graph,
        add_id: NodeId,
        matmul_id: NodeId,
        matmul_output: ValueId,
        bias: ValueId,
    ) -> bool {
        let matmul = graph.node(matmul_id);
        if matmul_output == bias {
            return false;
        }
        // A bias input (contrib index 5) already present means nothing to fold.
        if matmul.inputs().get(5).copied().flatten().is_some() {
            return false;
        }
        // The intermediate MatMulNBits result must be private to this Add so it
        // can be dropped once the bias is folded in.
        !graph.outputs().contains(&matmul_output)
            && graph.consumers(matmul_output) == [add_id]
            && match graph.value(matmul_output).shape().last() {
                Some(&Dim::Static(n)) => Self::bias_is_row_vector(graph, bias, n),
                _ => false,
            }
    }

    /// The bias must be a rank-1 `[N]` float tensor so it broadcasts over the
    /// `MatMulNBits` output's last dimension exactly as the kernel's bias add.
    fn bias_is_row_vector(graph: &Graph, bias: ValueId, n: usize) -> bool {
        let value = graph.value(bias);
        matches!(
            value.dtype(),
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) && value.shape() == [Dim::Static(n)]
    }

    fn apply(self, graph: &mut Graph) {
        let mut fused = graph.node(self.matmul_id).clone();
        // Grow the input list to the contrib bias slot, leaving the optional
        // zero_points / g_idx slots disconnected when the source op omitted them.
        if fused.inputs().len() < 6 {
            fused.resize_inputs(6, None);
        }
        fused.set_input(5, Some(self.bias));
        graph.replace_node(self.matmul_id, fused);

        // Route the Add's consumers (and any graph-output slot) onto the fused
        // MatMulNBits output, then drop the now-dead Add and its output value.
        graph.replace_all_uses(self.add_output, self.matmul_output);
        graph.remove_node(self.add_id);
    }
}

struct Projection {
    node_id: NodeId,
    activation: ValueId,
    output: ValueId,
    weight: ValueId,
    scales: ValueId,
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
    weight_bytes: Vec<u8>,
    scale_bytes: Vec<u8>,
}

impl Projection {
    fn parse(graph: &Graph, node_id: NodeId, ctx: &PassContext) -> Option<Self> {
        let node = graph.try_node(node_id)?;
        if node.op_type != "MatMulNBits"
            || node.domain() != MICROSOFT_DOMAIN
            || node.outputs().len() != 1
            || !(3..=6).contains(&node.inputs().len())
            || node.inputs().iter().skip(3).any(Option::is_some)
        {
            return None;
        }
        const ALLOWED_ATTRIBUTES: &[&str] = &[
            "K",
            "N",
            "bits",
            "block_size",
            "accuracy_level",
            "weight_prepacked",
        ];
        if node
            .attributes
            .keys()
            .any(|attribute| !ALLOWED_ATTRIBUTES.contains(&attribute.as_str()))
        {
            return None;
        }

        let activation = node.inputs()[0]?;
        let weight = node.inputs()[1]?;
        let scales = node.inputs()[2]?;
        let output = node.outputs()[0]?;
        let k = positive_attr(node, "K")?;
        let n = positive_attr(node, "N")?;
        let bits = optional_nonnegative_attr(node, "bits", 4)?;
        let block_size = positive_attr(node, "block_size")?;
        let accuracy_level = node
            .attr("accuracy_level")
            .and_then(Attribute::as_int)
            .unwrap_or(0);
        let weight_prepacked = optional_nonnegative_attr(node, "weight_prepacked", 0)?;
        if bits != 4
            || weight_prepacked != 0
            || block_size < 16
            || !block_size.is_power_of_two()
            || graph.value(activation).dtype() != DataType::Float32
            || graph.value(activation).shape().last() != Some(&Dim::Static(k))
            || graph.value(output).dtype() != DataType::Float32
        {
            return None;
        }

        let output_shape = &graph.value(output).shape();
        if output_shape.last() != Some(&Dim::Static(n)) {
            return None;
        }

        let k_blocks = k.div_ceil(block_size);
        let packed_block_bytes = block_size.checked_mul(bits)?.checked_div(8)?;
        let expected_weight_bytes = n.checked_mul(k_blocks)?.checked_mul(packed_block_bytes)?;
        let expected_scale_values = n.checked_mul(k_blocks)?;
        let expected_scale_bytes =
            expected_scale_values.checked_mul(DataType::Float32.byte_size())?;

        let weight_ref = graph.initializers().get(&weight)?;
        if weight_ref.dtype() != DataType::Uint8
            || weight_ref.dims() != [n, k_blocks, packed_block_bytes]
        {
            return None;
        }
        let scale_ref = graph.initializers().get(&scales)?;
        if scale_ref.dtype() != DataType::Float32
            || !(scale_ref.dims() == [n, k_blocks] || scale_ref.dims() == [expected_scale_values])
        {
            return None;
        }

        let weight_bytes = ctx.initializer_bytes(weight_ref)?;
        let scale_bytes = ctx.initializer_bytes(scale_ref)?;
        if weight_bytes.len() != expected_weight_bytes || scale_bytes.len() != expected_scale_bytes
        {
            return None;
        }

        Some(Self {
            node_id,
            activation,
            output,
            weight,
            scales,
            k,
            n,
            bits,
            block_size,
            accuracy_level,
            weight_bytes: weight_bytes.to_vec(),
            scale_bytes: scale_bytes.to_vec(),
        })
    }

    fn compatible_with(&self, other: &Self, graph: &Graph) -> bool {
        self.activation == other.activation
            && self.k == other.k
            && self.bits == other.bits
            && self.block_size == other.block_size
            && self.accuracy_level == other.accuracy_level
            && graph.value(self.output).shape()[..graph.value(self.output).shape().len() - 1]
                == graph.value(other.output).shape()[..graph.value(other.output).shape().len() - 1]
    }
}

struct GateUpCandidate {
    gate: Projection,
    up: Projection,
    total_n: usize,
    fused_weight: Vec<u8>,
    fused_scales: Vec<u8>,
}

impl GateUpCandidate {
    fn prepare(
        graph: &Graph,
        activation_id: NodeId,
        gate_output: ValueId,
        up_output: ValueId,
        mul_id: NodeId,
        ctx: &PassContext,
    ) -> Option<Self> {
        let activation = graph.try_node(activation_id)?;
        if !is_silu_like_activation(activation) {
            return None;
        }
        let activation_output = activation.outputs()[0]?;
        if graph.outputs().contains(&gate_output)
            || graph.outputs().contains(&activation_output)
            || graph.consumers(gate_output) != [activation_id]
        {
            return None;
        }

        if graph.consumers(activation_output) != [mul_id] {
            return None;
        }
        if up_output == gate_output
            || graph.outputs().contains(&up_output)
            || graph.consumers(up_output) != [mul_id]
        {
            return None;
        }

        let gate_id = graph.value(gate_output).producer()?;
        let up_id = graph.value(up_output).producer()?;
        if gate_id == up_id {
            return None;
        }
        let mut gate = Projection::parse(graph, gate_id, ctx)?;
        let mut up = Projection::parse(graph, up_id, ctx)?;
        if gate.output != gate_output || up.output != up_output || !gate.compatible_with(&up, graph)
        {
            return None;
        }
        let total_n = gate.n.checked_add(up.n)?;
        i64::try_from(total_n).ok()?;
        let fused_weight_len =
            checked_combined_initializer_len(gate.weight_bytes.len(), up.weight_bytes.len())?;
        let fused_scale_len =
            checked_combined_initializer_len(gate.scale_bytes.len(), up.scale_bytes.len())?;
        let fused_weight = concatenate_initializer_bytes(
            std::mem::take(&mut gate.weight_bytes),
            std::mem::take(&mut up.weight_bytes),
            fused_weight_len,
        )?;
        let fused_scales = concatenate_initializer_bytes(
            std::mem::take(&mut gate.scale_bytes),
            std::mem::take(&mut up.scale_bytes),
            fused_scale_len,
        )?;

        Some(Self {
            gate,
            up,
            total_n,
            fused_weight,
            fused_scales,
        })
    }

    fn apply(self, graph: &mut Graph) {
        let first_id = self.gate.node_id.0;
        let k_blocks = self.gate.k.div_ceil(self.gate.block_size);
        let packed_block_bytes = self.gate.block_size * self.gate.bits / 8;
        let total_n = self.total_n;

        let fused_weight = self.fused_weight;
        let fused_scales = self.fused_scales;

        let weight_name = format!("__nxrt_fused_projection_{first_id}_weight");
        let fused_weight_value = graph.create_named_value(
            weight_name,
            DataType::Uint8,
            static_shape([total_n, k_blocks, packed_block_bytes]),
        );
        graph.set_initializer(
            fused_weight_value,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![total_n, k_blocks, packed_block_bytes],
                    fused_weight,
                )
                .into(),
            ),
        );

        let scales_name = format!("__nxrt_fused_projection_{first_id}_scales");
        let fused_scale_value = graph.create_named_value(
            scales_name,
            DataType::Float32,
            static_shape([total_n, k_blocks]),
        );
        graph.set_initializer(
            fused_scale_value,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![total_n, k_blocks], fused_scales)
                    .into(),
            ),
        );

        let split_name = format!("__nxrt_fused_projection_{first_id}_split");
        let split_value = graph.create_named_value(split_name, DataType::Int64, static_shape([2]));
        let mut split_bytes = Vec::with_capacity(2 * std::mem::size_of::<i64>());
        split_bytes.extend_from_slice(&(self.gate.n as i64).to_le_bytes());
        split_bytes.extend_from_slice(&(self.up.n as i64).to_le_bytes());
        graph.set_initializer(
            split_value,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![2], split_bytes).into()),
        );

        let mut fused_shape = graph.value(self.gate.output).shape().to_vec();
        *fused_shape
            .last_mut()
            .expect("MatMulNBits output has a last dimension") = Dim::Static(total_n);
        let fused_output = graph.create_named_value(
            format!("__nxrt_fused_projection_{first_id}_output"),
            DataType::Float32,
            fused_shape,
        );

        let mut fused_node = graph.node(self.gate.node_id).clone();
        fused_node.name = format!("fused_projection_gate_up_{first_id}");
        fused_node.set_inputs(vec![
            Some(self.gate.activation),
            Some(fused_weight_value),
            Some(fused_scale_value),
        ]);
        fused_node.set_outputs(vec![Some(fused_output)]);
        fused_node
            .attributes
            .insert("N".to_string(), Attribute::Int(total_n as i64));

        graph.remove_node(self.gate.node_id);
        graph.remove_node(self.up.node_id);
        graph.insert_node(fused_node);

        let mut split = Node::new(
            NodeId(0),
            "Split",
            vec![Some(fused_output), Some(split_value)],
            vec![self.gate.output, self.up.output],
        );
        split.name = format!("fused_projection_split_{first_id}");
        split
            .attributes
            .insert("axis".to_string(), Attribute::Int(-1));
        graph.insert_node(split);

        remove_orphan_initializer(graph, self.gate.weight);
        remove_orphan_initializer(graph, self.gate.scales);
        remove_orphan_initializer(graph, self.up.weight);
        remove_orphan_initializer(graph, self.up.scales);
    }
}

/// Folds `Conv -> BatchNormalization` (and an optional trailing `Relu`) into a
/// single `Conv` with adjusted weight/bias initializers and a fused activation.
///
/// Batch normalization at inference is an affine per-output-channel transform
/// `y = a[c]*x + b[c]` with `a[c] = scale[c]/sqrt(var[c]+eps)` and
/// `b[c] = beta[c] - a[c]*mean[c]`. Because a convolution is linear in its
/// weights and bias, that transform can be pushed back into the Conv:
/// `W'[c] = a[c]*W[c]` and `B'[c] = a[c]*(B[c]-mean[c]) + beta[c]`. ORT folds BN
/// this way in its `nchwc_transformer`, eliminating a full-tensor BN kernel per
/// convolution (which profiling showed dominates ResNet/MobileNet inference on
/// the native EP). A trailing `Relu` is folded into the Conv's `activation`
/// attribute, which the native Conv epilogue applies for
/// free.
///
/// The match is purely structural and only fires when BN's scale/B/mean/var (and
/// the Conv weight/bias) are constant `Float32` initializers, so it is a general
/// graph rewrite with no model-specific knowledge.
pub struct ConvBatchNormActivationFusion;

impl ConvBatchNormActivationFusion {
    pub fn new() -> Self {
        Self
    }
}

impl Default for ConvBatchNormActivationFusion {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for ConvBatchNormActivationFusion {
    fn name(&self) -> &str {
        "CpuConvBatchNormActivationFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let changed = CONV_BN.rewrite(
            graph,
            |graph, matched| {
                let bn_id = capture_node(matched, "bn")?;
                let conv_id = capture_node(matched, "conv")?;
                let bn_output = capture_value(matched, "bn")?;
                let output = capture_value(matched, "out")?;
                let relu = if output != bn_output {
                    let relu_id = capture_node(matched, "out")?;
                    (!graph.outputs().contains(&bn_output)
                        && graph.consumers(bn_output) == [relu_id])
                    .then_some((relu_id, output))
                } else {
                    None
                };
                let mut region = vec![conv_id, bn_id];
                let boundary = if let Some((relu_id, output)) = relu {
                    region.push(relu_id);
                    output
                } else {
                    bn_output
                };
                if onnx_runtime_ir::pattern::MatchSession::new(graph)?
                    .first_escaping_use(&region, &[boundary])
                    .is_some()
                {
                    return Ok(None);
                }
                Ok(ConvBnFusion::prepare(graph, bn_id, conv_id, relu, ctx))
            },
            |graph, fusion| fusion.apply(graph),
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

struct ConvBnFusion {
    conv_id: NodeId,
    bn_id: NodeId,
    /// The shared value produced by Conv and consumed by BN.
    conv_output: ValueId,
    bn_output: ValueId,
    old_weight: ValueId,
    old_bias: Option<ValueId>,
    bn_params: Vec<ValueId>,
    weight_dims: Vec<usize>,
    new_weight: Vec<f32>,
    new_bias: Vec<f32>,
    /// `(relu_node, relu_output)` when a trailing `Relu` is folded in.
    relu: Option<(NodeId, ValueId)>,
}

impl ConvBnFusion {
    fn prepare(
        graph: &Graph,
        bn_id: NodeId,
        conv_id: NodeId,
        relu: Option<(NodeId, ValueId)>,
        ctx: &PassContext,
    ) -> Option<Self> {
        let bn = graph.try_node(bn_id)?;
        let conv_output = bn.inputs()[0]?;
        let bn_output = bn.outputs()[0]?;

        let conv = graph.try_node(conv_id)?;
        if conv.attr("activation").is_some() {
            return None;
        }
        // The Conv result must be private to this BN so it can be rewritten away.
        if graph.outputs().contains(&conv_output) || graph.consumers(conv_output) != [bn_id] {
            return None;
        }

        let weight = conv.inputs().get(1).copied().flatten()?;
        let weight_ref = graph.initializers().get(&weight)?;
        if weight_ref.dtype() != DataType::Float32 || weight_ref.dims().len() != 4 {
            return None;
        }
        let weight_dims = weight_ref.dims().to_vec();
        let out_ch = weight_dims[0];
        if out_ch == 0 {
            return None;
        }
        let weight_vals = bytes_to_f32(ctx.initializer_bytes(weight_ref)?)?;
        if !weight_vals.len().is_multiple_of(out_ch) {
            return None;
        }

        let old_bias = conv.inputs().get(2).copied().flatten();
        let bias_vals = match old_bias {
            Some(bias) => {
                let bias_ref = graph.initializers().get(&bias)?;
                if bias_ref.dtype() != DataType::Float32 || bias_ref.dims() != [out_ch] {
                    return None;
                }
                bytes_to_f32(ctx.initializer_bytes(bias_ref)?)?
            }
            None => vec![0.0f32; out_ch],
        };

        // scale, B (beta), mean, var — all per-output-channel constants.
        let mut bn_params: Vec<ValueId> = Vec::with_capacity(4);
        let mut params: Vec<Vec<f32>> = Vec::with_capacity(4);
        for slot in 0..4 {
            let value = bn.inputs()[slot + 1]?;
            let param_ref = graph.initializers().get(&value)?;
            if param_ref.dtype() != DataType::Float32 || param_ref.dims() != [out_ch] {
                return None;
            }
            bn_params.push(value);
            params.push(bytes_to_f32(ctx.initializer_bytes(param_ref)?)?);
        }
        let (scale, beta, mean, var) = (&params[0], &params[1], &params[2], &params[3]);
        let epsilon = bn
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .unwrap_or(1e-5);

        let mut a = vec![0.0f32; out_ch];
        for c in 0..out_ch {
            let denom = (var[c] + epsilon).sqrt();
            if !denom.is_finite() || denom <= 0.0 {
                return None;
            }
            a[c] = scale[c] / denom;
        }

        let per_filter = weight_vals.len() / out_ch;
        let mut new_weight = weight_vals;
        for c in 0..out_ch {
            let factor = a[c];
            for value in &mut new_weight[c * per_filter..(c + 1) * per_filter] {
                *value *= factor;
            }
        }
        let mut new_bias = vec![0.0f32; out_ch];
        for c in 0..out_ch {
            new_bias[c] = (bias_vals[c] - mean[c]) * a[c] + beta[c];
        }

        Some(Self {
            conv_id,
            bn_id,
            conv_output,
            bn_output,
            old_weight: weight,
            old_bias,
            bn_params,
            weight_dims,
            new_weight,
            new_bias,
            relu,
        })
    }

    fn apply(self, graph: &mut Graph) {
        let conv_index = self.conv_id.0;
        let out_ch = self.weight_dims[0];

        let weight_value = graph.create_named_value(
            format!("__nxrt_convbn_{conv_index}_weight"),
            DataType::Float32,
            static_shape(self.weight_dims.iter().copied()),
        );
        graph.set_initializer(
            weight_value,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    self.weight_dims.clone(),
                    f32_to_bytes(&self.new_weight),
                )
                .into(),
            ),
        );

        let bias_value = graph.create_named_value(
            format!("__nxrt_convbn_{conv_index}_bias"),
            DataType::Float32,
            static_shape([out_ch]),
        );
        graph.set_initializer(
            bias_value,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![out_ch],
                    f32_to_bytes(&self.new_bias),
                )
                .into(),
            ),
        );

        let mut conv = graph.node(self.conv_id).clone();
        if conv.inputs().len() < 3 {
            conv.resize_inputs(3, None);
        }
        conv.set_input(1, Some(weight_value));
        conv.set_input(2, Some(bias_value));
        if self.relu.is_some() {
            conv.attributes
                .insert("activation".into(), Attribute::String(b"Relu".to_vec()));
        }
        // Keep the final value ID, name and declared metadata: it may be an
        // ORT output or a lexical capture, not just a positional consumer.
        let output = self.relu.map_or(self.bn_output, |(_, output)| output);
        conv.set_outputs(vec![Some(output)]);
        graph.replace_node(self.conv_id, conv);
        graph.remove_node(self.bn_id);
        if let Some((relu_id, _)) = self.relu {
            graph.remove_node(relu_id);
        }
        graph.gc_value_if_orphan(self.conv_output);
        graph.gc_value_if_orphan(self.bn_output);

        // Drop initializers left orphaned by the rewrite.
        remove_orphan_initializer(graph, self.old_weight);
        if let Some(bias) = self.old_bias {
            remove_orphan_initializer(graph, bias);
        }
        for param in self.bn_params {
            remove_orphan_initializer(graph, param);
        }
    }
}

/// Reinterpret a little-endian `Float32` initializer blob as `f32` values.
fn bytes_to_f32(bytes: &[u8]) -> Option<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
    )
}

/// Serialize `f32` values into a little-endian byte blob for an initializer.
fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn positive_attr(node: &Node, name: &str) -> Option<usize> {
    usize::try_from(node.attr(name)?.as_int()?)
        .ok()
        .filter(|&v| v > 0)
}

fn optional_nonnegative_attr(node: &Node, name: &str, default: usize) -> Option<usize> {
    match node.attr(name) {
        Some(value) => usize::try_from(value.as_int()?).ok(),
        None => Some(default),
    }
}

fn checked_combined_initializer_len(first: usize, second: usize) -> Option<usize> {
    first
        .checked_add(second)
        .filter(|&combined| combined <= isize::MAX as usize)
}

fn concatenate_initializer_bytes(
    mut first: Vec<u8>,
    second: Vec<u8>,
    combined_len: usize,
) -> Option<Vec<u8>> {
    first.try_reserve_exact(second.len()).ok()?;
    first.extend_from_slice(&second);
    debug_assert_eq!(first.len(), combined_len);
    Some(first)
}

fn remove_orphan_initializer(graph: &mut Graph, value: ValueId) {
    if !graph.has_uses(value)
        && !graph.inputs().contains(&value)
        && !graph.outputs().contains(&value)
        && !graph
            .captured_inputs_by_node()
            .values()
            .flatten()
            .any(|&capture| capture == value)
    {
        graph.remove_initializer(value);
    }
}

// ---------------------------------------------------------------------------
// SiblingProjectionMerge: merge sibling FusedMatMulBias (or plain MatMul)
// nodes that share the same activation input into a single wider GEMM + Split.
// ---------------------------------------------------------------------------

/// Merges 2 or 3 sibling `FusedMatMulBias` (or plain `MatMul`) nodes sharing the
/// same first input into a single wider GEMM + `Split`, cutting dispatch overhead.
///
/// The merge is only attempted when:
/// - All siblings have identical K dimension (same activation width)
/// - All siblings have static N dimension (known at optimization time)
/// - Weight and bias data are accessible as initializers
/// - No intermediate value escapes the merged region (consumed only by the Split outputs)
///
/// The rewrite physically concatenates weight matrices along the N axis and
/// concatenates biases, producing a single `FusedMatMulBias` (or `MatMul`) whose
/// output is then split. Since GEMM columns are independent, the output is
/// bit-for-bit identical to running the projections separately.
pub struct SiblingProjectionMerge;

impl SiblingProjectionMerge {
    pub fn new() -> Self {
        Self
    }

    /// Enabled when `ONNX_RT_SIBLING_MERGE=1`. Disabled by default because
    /// measurement shows BNNS prefers smaller individual GEMMs on Apple Silicon
    /// (TTFT +68% regression). May help on `half_gemm.rs` path (x86_64,
    /// non-Apple aarch64) where per-call rayon overhead is more significant.
    pub fn enabled(&self) -> bool {
        std::env::var("ONNX_RT_SIBLING_MERGE")
            .map(|v| v == "1")
            .unwrap_or(false)
    }
}

impl Default for SiblingProjectionMerge {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for SiblingProjectionMerge {
    fn name(&self) -> &str {
        "CpuSiblingProjectionMerge"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let mut changed = false;

        // Find groups of 2+ sibling FusedMatMulBias or plain MatMul sharing the
        // same activation input.
        loop {
            let group = find_mergeable_sibling_group(graph, ctx)?;
            if group.is_none() {
                break;
            }
            let group = group.unwrap();
            apply_sibling_merge(graph, &group, ctx);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

/// A group of sibling projection nodes eligible for merging.
struct SiblingGroup {
    /// Node IDs of the siblings, sorted by their output N dimension (largest first
    /// by convention — Q is typically widest).
    node_ids: Vec<NodeId>,
    /// The shared activation input.
    activation: ValueId,
    /// Whether these are FusedMatMulBias (true) or plain MatMul (false).
    has_bias: bool,
    /// Per-sibling: (weight_value_id, bias_value_id_or_none, N_dim)
    projections: Vec<SiblingProjection>,
}

struct SiblingProjection {
    node_id: NodeId,
    weight: ValueId,
    bias: Option<ValueId>,
    output: ValueId,
    n: usize,
    k: usize,
}

fn find_mergeable_sibling_group(
    graph: &Graph,
    ctx: &PassContext,
) -> OptimizerResult<Option<SiblingGroup>> {
    // Build a map: activation value → list of FusedMatMulBias/MatMul consuming it.
    let mut activation_to_projs = std::collections::BTreeMap::<ValueId, Vec<NodeId>>::new();
    let session = onnx_runtime_ir::pattern::MatchSession::new(graph)?;
    for (id, matched) in SIBLING_PROJECTION.candidates(&session)? {
        let activation = capture_value(&matched, "activation")?;
        activation_to_projs.entry(activation).or_default().push(id);
    }
    Ok(select_sibling_group(graph, ctx, activation_to_projs))
}

fn select_sibling_group(
    graph: &Graph,
    ctx: &PassContext,
    activation_to_projs: std::collections::BTreeMap<ValueId, Vec<NodeId>>,
) -> Option<SiblingGroup> {
    // Look for groups of 2+ siblings of the SAME op type.
    for (activation, mut candidates) in activation_to_projs {
        if candidates.len() < 2 {
            continue;
        }

        // Group by op type (don't mix FusedMatMulBias with plain MatMul).
        let first_op = graph.node(candidates[0]).op_type.clone();
        candidates.retain(|&id| graph.node(id).op_type == first_op);
        if candidates.len() < 2 {
            continue;
        }

        let has_bias = first_op == "FusedMatMulBias";

        // Validate each candidate: weight must be an initializer with known shape.
        let mut projections = Vec::new();
        let mut valid = true;
        for &nid in &candidates {
            let node = graph.node(nid);
            let output = node.outputs()[0]?;

            // The output must not be a graph output.
            if graph.outputs().contains(&output) {
                valid = false;
                break;
            }

            // Extract weight and bias.
            let weight = if has_bias {
                // FusedMatMulBias inputs: [A, B, bias]
                if node.inputs().len() != 3 {
                    valid = false;
                    break;
                }
                node.inputs()[1]?
            } else {
                // MatMul inputs: [A, B]
                if node.inputs().len() != 2 {
                    valid = false;
                    break;
                }
                node.inputs()[1]?
            };

            let bias = if has_bias {
                Some(node.inputs()[2]?)
            } else {
                None
            };

            // Weight must be an initializer with rank 2 and known static dims.
            if !graph.initializers().contains_key(&weight) {
                valid = false;
                break;
            }
            let weight_shape = &graph.value(weight).shape();
            if weight_shape.len() != 2 {
                valid = false;
                break;
            }
            let k = match weight_shape[0] {
                Dim::Static(k) => k,
                _ => {
                    valid = false;
                    break;
                }
            };
            let n = match weight_shape[1] {
                Dim::Static(n) => n,
                _ => {
                    valid = false;
                    break;
                }
            };

            // If bias exists, it must be an initializer with shape [N].
            if let Some(b) = bias {
                if !graph.initializers().contains_key(&b) {
                    valid = false;
                    break;
                }
                let bias_shape = &graph.value(b).shape();
                if bias_shape.len() != 1 || bias_shape[0] != Dim::Static(n) {
                    valid = false;
                    break;
                }
            }

            // Verify weight bytes are accessible.
            let weight_ref = graph.initializers().get(&weight)?;
            if ctx.initializer_bytes(weight_ref).is_none() {
                valid = false;
                break;
            }
            if let Some(b) = bias {
                let bias_ref = graph.initializers().get(&b)?;
                if ctx.initializer_bytes(bias_ref).is_none() {
                    valid = false;
                    break;
                }
            }

            projections.push(SiblingProjection {
                node_id: nid,
                weight,
                bias,
                output,
                n,
                k,
            });
        }

        if !valid || projections.len() < 2 {
            continue;
        }

        // All siblings must share the same K dimension.
        let k0 = projections[0].k;
        if projections.iter().any(|p| p.k != k0) {
            continue;
        }

        // All siblings must share the same weight dtype.
        let dtype0 = graph.value(projections[0].weight).dtype();
        if projections
            .iter()
            .any(|p| graph.value(p.weight).dtype() != dtype0)
        {
            continue;
        }

        // Sort by N (largest first) for deterministic output order.
        projections.sort_by(|a, b| b.n.cmp(&a.n).then(a.node_id.0.cmp(&b.node_id.0)));
        let node_ids: Vec<NodeId> = projections.iter().map(|p| p.node_id).collect();

        return Some(SiblingGroup {
            node_ids,
            activation,
            has_bias,
            projections,
        });
    }
    None
}

fn apply_sibling_merge(graph: &mut Graph, group: &SiblingGroup, ctx: &PassContext) {
    let k = group.projections[0].k;
    let weight_dtype = graph.value(group.projections[0].weight).dtype();
    let total_n: usize = group.projections.iter().map(|p| p.n).sum();
    let byte_size = weight_dtype.byte_size();

    // Concatenate weights along N axis: each weight is [K, N_i], concatenated to [K, total_N].
    let mut merged_weight_bytes = Vec::with_capacity(k * total_n * byte_size);
    for row in 0..k {
        for proj in &group.projections {
            let weight_ref = graph.initializers().get(&proj.weight).unwrap();
            let bytes = ctx.initializer_bytes(weight_ref).unwrap();
            let row_start = row * proj.n * byte_size;
            let row_end = row_start + proj.n * byte_size;
            merged_weight_bytes.extend_from_slice(&bytes[row_start..row_end]);
        }
    }

    // Create merged weight initializer.
    let merged_weight_name = format!("__nxrt_sibling_merged_{}_weight", group.node_ids[0].0);
    let merged_weight_vid = graph.create_named_value(
        &merged_weight_name,
        weight_dtype,
        static_shape([k, total_n]),
    );
    graph.set_initializer(
        merged_weight_vid,
        WeightRef::Inline(
            TensorData::from_raw(weight_dtype, vec![k, total_n], merged_weight_bytes).into(),
        ),
    );

    // Concatenate biases if present: each bias is [N_i], merged to [total_N].
    let merged_bias_vid = if group.has_bias {
        let bias_dtype = graph.value(group.projections[0].bias.unwrap()).dtype();
        let bias_byte_size = bias_dtype.byte_size();
        let mut merged_bias_bytes = Vec::with_capacity(total_n * bias_byte_size);
        for proj in &group.projections {
            let bias_ref = graph.initializers().get(&proj.bias.unwrap()).unwrap();
            let bytes = ctx.initializer_bytes(bias_ref).unwrap();
            merged_bias_bytes.extend_from_slice(bytes);
        }

        let merged_bias_name = format!("__nxrt_sibling_merged_{}_bias", group.node_ids[0].0);
        let vid = graph.create_named_value(&merged_bias_name, bias_dtype, static_shape([total_n]));
        graph.set_initializer(
            vid,
            WeightRef::Inline(
                TensorData::from_raw(bias_dtype, vec![total_n], merged_bias_bytes).into(),
            ),
        );
        Some(vid)
    } else {
        None
    };

    // Create the merged GEMM output value. Copy the shape of the first projection's
    // output but replace the last dimension with total_N.
    let first_output_shape = graph.value(group.projections[0].output).shape().to_vec();
    let output_dtype = graph.value(group.projections[0].output).dtype();
    let mut merged_shape: Vec<Dim> = first_output_shape;
    if let Some(last) = merged_shape.last_mut() {
        *last = Dim::Static(total_n);
    }
    let merged_output_vid = graph.create_value(output_dtype, merged_shape.clone());

    // Create the merged GEMM node (FusedMatMulBias or MatMul).
    let merged_inputs = if group.has_bias {
        vec![
            Some(group.activation),
            Some(merged_weight_vid),
            Some(merged_bias_vid.unwrap()),
        ]
    } else {
        vec![Some(group.activation), Some(merged_weight_vid)]
    };

    let merged_node = Node::new(
        NodeId(0),
        if group.has_bias {
            "FusedMatMulBias".to_string()
        } else {
            "MatMul".to_string()
        },
        merged_inputs,
        vec![merged_output_vid],
    );
    let mut merged_node = merged_node;
    if group.has_bias {
        merged_node.set_domain(MICROSOFT_DOMAIN);
    }
    graph.insert_node(merged_node);

    // Create Split node: splits the merged output along the last axis.
    let split_sizes: Vec<i64> = group.projections.iter().map(|p| p.n as i64).collect();
    let split_sizes_name = format!("__nxrt_sibling_merged_{}_split_sizes", group.node_ids[0].0);
    let split_sizes_vid = graph.create_named_value(
        &split_sizes_name,
        DataType::Int64,
        static_shape([split_sizes.len()]),
    );
    let split_sizes_bytes: Vec<u8> = split_sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        split_sizes_vid,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![split_sizes.len()], split_sizes_bytes)
                .into(),
        ),
    );

    // The Split outputs reuse the ORIGINAL output ValueIds so downstream wiring
    // is preserved automatically (same technique as OpFusion's apply_fusion).
    let split_outputs: Vec<ValueId> = group.projections.iter().map(|p| p.output).collect();

    let mut split_node = Node::new(
        NodeId(0),
        "Split".to_string(),
        vec![Some(merged_output_vid), Some(split_sizes_vid)],
        split_outputs,
    );
    // axis = -1 (last dimension) — encode as the resolved positive index.
    let rank = graph.value(group.projections[0].output).shape().len();
    split_node
        .attributes
        .insert("axis".to_string(), Attribute::Int(rank as i64 - 1));
    graph.insert_node(split_node);

    // Remove the original projection nodes and clean up orphaned initializers.
    for proj in &group.projections {
        graph.remove_node(proj.node_id);
        remove_orphan_initializer(graph, proj.weight);
        if let Some(b) = proj.bias {
            remove_orphan_initializer(graph, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::checked_combined_initializer_len;
    use super::{CpuSiluFusion, MICROSOFT_DOMAIN, MatMulNBitsBiasFusion};
    use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, static_shape};

    use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};

    #[test]
    fn packed_arithmetic_policy_is_explicit_and_format_scoped() {
        use onnx_runtime_ir::packed_arithmetic::ActivationArithmetic;
        let policy = |value: &str| super::packed_arithmetic_policy(Some(value.into()));
        assert!(super::packed_arithmetic_policy(None).unwrap().is_none());
        assert!(policy("float32").unwrap().is_none());
        let q8_k = policy("q8_k").unwrap().unwrap();
        assert_eq!(q8_k.arithmetics, [ActivationArithmetic::Q8K]);
        for (format, implemented) in [
            ("gguf:q4_k", true),
            ("gguf:q5_k", true),
            ("gguf:q6_k", true),
            ("gguf:q4_0", false),
            ("gguf:q3_k", false),
        ] {
            assert_eq!(q8_k.select(format).is_some(), implemented, "{format}");
        }
        let composite = policy("q8_k,q8_0").unwrap().unwrap();
        for (format, expected) in [
            ("gguf:q4_k", Some(ActivationArithmetic::Q8K)),
            ("gguf:q5_k", Some(ActivationArithmetic::Q8K)),
            ("gguf:q6_k", Some(ActivationArithmetic::Q8K)),
            ("gguf:q8_0", Some(ActivationArithmetic::Q8_0)),
            ("gguf:q4_0", Some(ActivationArithmetic::Q8_0)),
            ("gguf:q3_k", None),
        ] {
            assert_eq!(composite.select(format), expected, "{format}");
        }
        assert_eq!(
            policy("q8_0").unwrap().unwrap().select("gguf:q4_k"),
            None,
            "q8_0 alone must not claim K-quant weights"
        );
        for invalid in ["Q8_K", "fast", "q8_k,float32", "q8_k,q8_k", "q8_k,", ""] {
            let error = policy(invalid).unwrap_err();
            assert!(
                error.contains(super::PACKED_ACTIVATION_ARITHMETIC_ENV)
                    && error.contains("q8_k,q8_0"),
                "{error}"
            );
        }
    }
    #[test]
    fn fused_initializer_capacity_rejects_overflow_and_isize_excess() {
        assert_eq!(checked_combined_initializer_len(usize::MAX, 1), None);
        assert_eq!(
            checked_combined_initializer_len(isize::MAX as usize, 1),
            None
        );
        assert_eq!(
            checked_combined_initializer_len(0, isize::MAX as usize),
            Some(isize::MAX as usize)
        );
    }

    const K: usize = 8;
    const N: usize = 4;

    fn silu_decomposition_graph(opset: u64, extra_sigmoid_consumer: bool) -> (Graph, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let shape = static_shape([2]);
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let sigmoid_out = graph.create_named_value("sigmoid", DataType::Float32, shape.clone());
        let silu_out = graph.create_named_value("silu", DataType::Float32, shape.clone());
        graph.add_input(x);
        graph.add_output(silu_out);
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(x)],
            vec![sigmoid_out],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(sigmoid_out), Some(x)],
            vec![silu_out],
        ));
        if extra_sigmoid_consumer {
            let identity_out = graph.create_named_value("identity", DataType::Float32, shape);
            graph.add_output(identity_out);
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(sigmoid_out)],
                vec![identity_out],
            ));
        }
        (graph, x)
    }

    #[test]
    fn cpu_silu_fusion_prefers_standard_swish_when_opset_allows() {
        let (mut graph, x) = silu_decomposition_graph(24, false);

        CpuSiluFusion.run(&mut graph, &PassContext::new()).unwrap();

        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "Swish");
        assert!(fused.domain().is_empty());
        assert_eq!(fused.version, Some(24));
        assert_eq!(fused.inputs(), vec![Some(x)]);
        assert!(!graph.opset_imports().contains_key(MICROSOFT_DOMAIN));
    }

    #[test]
    fn cpu_silu_fusion_records_swish_opset_without_raising_graph_import() {
        let (mut graph, x) = silu_decomposition_graph(21, false);

        CpuSiluFusion.run(&mut graph, &PassContext::new()).unwrap();

        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "Swish");
        assert!(fused.domain().is_empty());
        assert_eq!(fused.version, Some(24));
        assert_eq!(fused.inputs(), vec![Some(x)]);
        assert_eq!(graph.opset_imports()[""], 21);
    }

    #[test]
    fn cpu_silu_rule_rejects_near_miss_identity_domain_and_output_slots() {
        for case in 0..3 {
            let (mut graph, _) = silu_decomposition_graph(24, false);
            let (sigmoid_id, mut sigmoid) = graph
                .nodes()
                .iter()
                .find(|(_, node)| node.op_type == "Sigmoid")
                .map(|(id, node)| (id, node.clone()))
                .unwrap();
            match case {
                0 => {
                    let other =
                        graph.create_named_value("other", DataType::Float32, static_shape([2]));
                    graph.add_input(other);
                    sigmoid.set_input(0, Some(other));
                }
                1 => {
                    sigmoid.set_domain("custom");
                    graph.set_opset_import("custom", 1);
                }
                _ => {
                    let second = graph.create_value(DataType::Float32, static_shape([2]));
                    sigmoid.push_output(Some(second));
                }
            }
            graph.replace_node(sigmoid_id, sigmoid);
            CpuSiluFusion.run(&mut graph, &PassContext::new()).unwrap();
            assert_eq!(count(&graph, "Sigmoid"), 1, "case {case}");
            assert_eq!(count(&graph, "Mul"), 1, "case {case}");
        }
    }

    #[test]
    fn cpu_silu_fusion_requires_private_sigmoid_output() {
        let (mut graph, _) = silu_decomposition_graph(24, true);

        CpuSiluFusion.run(&mut graph, &PassContext::new()).unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Sigmoid")
                .count(),
            1
        );
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Mul")
                .count(),
            1
        );
    }

    /// Builds `add = Add(MatMulNBits(a, w, s), bias)` and returns the graph plus
    /// the MatMulNBits node id and the bias value id. `bias_shape` lets tests
    /// exercise the row-vector requirement; `swap_add_inputs` puts the bias on
    /// the first Add operand to check operand-order independence.
    fn matmul_bias_graph(bias_shape: &[Dim], swap_add_inputs: bool) -> (Graph, NodeId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let a = graph.create_named_value("a", DataType::Float32, static_shape([1, K]));
        let weight = graph.create_named_value("w", DataType::Uint8, static_shape([N, 1, 4]));
        let scales = graph.create_named_value("s", DataType::Float32, static_shape([N, 1]));
        let bias = graph.create_named_value("bias", DataType::Float32, bias_shape.to_vec());
        for value in [a, weight, scales, bias] {
            graph.add_input(value);
        }

        let mm_out = graph.create_named_value("mm", DataType::Float32, static_shape([1, N]));
        let mut mm = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(a), Some(weight), Some(scales)],
            vec![mm_out],
        );
        mm.set_domain(MICROSOFT_DOMAIN);
        mm.attributes.insert("K".into(), Attribute::Int(K as i64));
        mm.attributes.insert("N".into(), Attribute::Int(N as i64));
        mm.attributes.insert("bits".into(), Attribute::Int(4));
        mm.attributes
            .insert("block_size".into(), Attribute::Int(K as i64));
        let mm_id = graph.insert_node(mm);

        let add_out = graph.create_named_value("y", DataType::Float32, static_shape([1, N]));
        let add_inputs = if swap_add_inputs {
            vec![Some(bias), Some(mm_out)]
        } else {
            vec![Some(mm_out), Some(bias)]
        };
        let add = Node::new(NodeId(0), "Add", add_inputs, vec![add_out]);
        graph.insert_node(add);
        graph.add_output(add_out);

        (graph, mm_id, bias)
    }

    fn count(graph: &Graph, op_type: &str) -> usize {
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == op_type)
            .count()
    }

    fn run_pass(graph: &mut Graph) {
        MatMulNBitsBiasFusion::new()
            .run(graph, &PassContext::new())
            .expect("bias fusion pass");
    }

    #[test]
    fn folds_bias_add_into_matmul_nbits() {
        let (mut graph, mm_id, bias) = matmul_bias_graph(&static_shape([N]), false);
        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 0, "standalone Add should be folded");
        assert_eq!(count(&graph, "MatMulNBits"), 1);
        let mm = graph.node(mm_id);
        assert_eq!(mm.inputs().len(), 6, "bias occupies contrib input slot 5");
        assert_eq!(mm.inputs()[3], None);
        assert_eq!(mm.inputs()[4], None);
        assert_eq!(mm.inputs()[5], Some(bias));
        // The fused MatMulNBits output now feeds the graph output directly.
        assert_eq!(
            graph.outputs(),
            vec![mm.outputs()[0].expect("MatMul output must be present")]
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_bias_add_regardless_of_operand_order() {
        let (mut graph, mm_id, bias) = matmul_bias_graph(&static_shape([N]), true);
        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 0);
        assert_eq!(graph.node(mm_id).inputs()[5], Some(bias));
    }

    #[test]
    fn keeps_add_when_matmul_nbits_already_has_bias() {
        let (mut graph, mm_id, add_bias) = matmul_bias_graph(&static_shape([N]), false);
        let existing_bias =
            graph.create_named_value("existing_bias", DataType::Float32, static_shape([N]));
        graph.add_input(existing_bias);
        graph.resize_inputs(mm_id, 6);
        graph.replace_input(mm_id, 5, Some(existing_bias));

        run_pass(&mut graph);

        assert_eq!(
            count(&graph, "Add"),
            1,
            "already-biased MatMulNBits must not fold"
        );
        assert_eq!(graph.node(mm_id).inputs()[5], Some(existing_bias));
        assert_ne!(graph.node(mm_id).inputs()[5], Some(add_bias));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn keeps_add_when_bias_is_not_a_row_vector() {
        // A rank-2 [1, N] bias is not the `[N]` shape the kernel accepts.
        let (mut graph, mm_id, _) = matmul_bias_graph(&static_shape([1, N]), false);
        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 1, "non-row bias must not be folded");
        assert_eq!(graph.node(mm_id).inputs().len(), 3);
    }

    #[test]
    fn keeps_add_when_matmul_output_has_another_consumer() {
        let (mut graph, mm_id, _) = matmul_bias_graph(&static_shape([N]), false);
        // Add a second consumer of the MatMulNBits output so it is no longer
        // private to the Add and cannot be dropped.
        let mm_out = graph.node(mm_id).outputs()[0].expect("MatMul output must be present");
        let other = graph.create_named_value("other", DataType::Float32, static_shape([1, N]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(mm_out)],
            vec![other],
        ));
        graph.add_output(other);

        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 1, "shared output blocks the fold");
        assert_eq!(graph.node(mm_id).inputs().len(), 3);
    }

    #[test]
    fn keeps_add_when_matmul_output_is_a_graph_output() {
        let (mut graph, mm_id, _) = matmul_bias_graph(&static_shape([N]), false);
        // Expose the intermediate MatMulNBits result as a graph output; folding
        // would remove an observable value.
        let mm_out = graph.node(mm_id).outputs()[0].expect("MatMul output must be present");
        let mut outputs = graph.outputs().to_vec();
        outputs.push(mm_out);
        graph.set_outputs(outputs);

        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 1);
        assert_eq!(graph.node(mm_id).inputs().len(), 3);
    }

    use super::{ConvBatchNormActivationFusion, f32_to_bytes};
    use onnx_runtime_ir::{TensorData, WeightRef};

    fn set_f32_initializer(graph: &mut Graph, name: &str, dims: &[usize], data: &[f32]) -> ValueId {
        let value = graph.create_named_value(name, DataType::Float32, static_shape(dims.to_vec()));
        graph.set_initializer(
            value,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, dims.to_vec(), f32_to_bytes(data)).into(),
            ),
        );
        value
    }

    fn read_f32_initializer(graph: &Graph, value: ValueId) -> Vec<f32> {
        let weight = graph
            .initializers()
            .get(&value)
            .expect("initializer present");
        let WeightRef::Inline(tensor) = weight else {
            panic!("expected inline initializer");
        };
        tensor
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Builds `Conv(x, w[, b]) -> BatchNormalization -> [Relu]` with constant BN
    /// parameters and returns the graph plus the Conv node id.
    #[allow(clippy::too_many_arguments)]
    fn conv_bn_graph(
        weight: &[f32],
        weight_dims: &[usize],
        bias: Option<&[f32]>,
        scale: &[f32],
        beta: &[f32],
        mean: &[f32],
        var: &[f32],
        epsilon: f32,
        with_relu: bool,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let out_ch = weight_dims[0];

        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 3, 8, 8]));
        graph.add_input(x);
        let w = set_f32_initializer(&mut graph, "w", weight_dims, weight);
        let mut conv_inputs = vec![Some(x), Some(w)];
        if let Some(bias) = bias {
            conv_inputs.push(Some(set_f32_initializer(&mut graph, "b", &[out_ch], bias)));
        }

        let conv_out = graph.create_named_value(
            "conv_out",
            DataType::Float32,
            static_shape([1, out_ch, 6, 6]),
        );
        let conv = Node::new(NodeId(0), "Conv", conv_inputs, vec![conv_out]);
        let conv_id = graph.insert_node(conv);

        let scale_v = set_f32_initializer(&mut graph, "scale", &[out_ch], scale);
        let beta_v = set_f32_initializer(&mut graph, "beta", &[out_ch], beta);
        let mean_v = set_f32_initializer(&mut graph, "mean", &[out_ch], mean);
        let var_v = set_f32_initializer(&mut graph, "var", &[out_ch], var);
        let bn_out =
            graph.create_named_value("bn_out", DataType::Float32, static_shape([1, out_ch, 6, 6]));
        let mut bn = Node::new(
            NodeId(0),
            "BatchNormalization",
            vec![
                Some(conv_out),
                Some(scale_v),
                Some(beta_v),
                Some(mean_v),
                Some(var_v),
            ],
            vec![bn_out],
        );
        bn.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        graph.insert_node(bn);

        let final_out = if with_relu {
            let relu_out = graph.create_named_value(
                "relu_out",
                DataType::Float32,
                static_shape([1, out_ch, 6, 6]),
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(bn_out)],
                vec![relu_out],
            ));
            relu_out
        } else {
            bn_out
        };
        graph.add_output(final_out);
        (graph, conv_id)
    }

    fn run_conv_bn_pass(graph: &mut Graph) {
        ConvBatchNormActivationFusion::new()
            .run(graph, &PassContext::new())
            .expect("conv-bn fusion pass");
    }

    #[test]
    fn conv_bn_fusion_preserves_lexical_observers_and_captured_weights() {
        for target in ["conv_out", "bn_out", "w"] {
            let (mut graph, _) = conv_bn_graph(
                &[1.; 27],
                &[1, 3, 3, 3],
                None,
                &[2.],
                &[1.],
                &[0.],
                &[1.],
                0.,
                true,
            );
            let value = graph
                .values()
                .iter()
                .find(|(_, value)| value.name.as_deref() == Some(target))
                .unwrap()
                .0;
            let shape = graph.value(value).shape().to_vec();
            let condition = graph.create_value(DataType::Bool, static_shape([]));
            graph.add_input(condition);
            let observed = graph.create_value(DataType::Float32, shape.clone());
            let owner = graph.insert_node(Node::new(
                NodeId(0),
                "If",
                vec![Some(condition)],
                vec![observed],
            ));
            graph.add_output(observed);
            let mut body = Graph::new();
            body.set_opset_import(String::new(), 17);
            let capture = body.create_named_value(target, DataType::Float32, shape.clone());
            let output = body.create_value(DataType::Float32, shape);
            body.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(capture)],
                vec![output],
            ));
            body.add_output(output);
            graph.set_subgraph(owner, "then_branch", body.clone());
            graph.set_subgraph(owner, "else_branch", body);
            let boundary = graph.outputs().to_vec();
            run_conv_bn_pass(&mut graph);
            assert_eq!(graph.outputs(), boundary);
            assert!(
                graph.captured_inputs_by_node()[&owner].contains(&value),
                "{target}: lexical dependency disappeared"
            );
            if target == "conv_out" {
                assert_eq!(count(&graph, "BatchNormalization"), 1);
            } else if target == "bn_out" {
                assert_eq!(
                    count(&graph, "Relu"),
                    1,
                    "captured BN output must precede Relu"
                );
                assert!(graph.value(value).producer().is_some());
            } else {
                assert_eq!(count(&graph, "BatchNormalization"), 0);
                assert!(
                    graph.initializers().contains_key(&value),
                    "captured original weights must remain bound"
                );
            }
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn folds_conv_bn_relu_into_conv() {
        // Two output channels, 3 input channels, 3x3 kernel.
        let out_ch = 2usize;
        let per_filter = 3 * 3 * 3;
        let weight: Vec<f32> = (0..out_ch * per_filter)
            .map(|i| (i as f32) * 0.01)
            .collect();
        let bias = [0.5f32, -0.25];
        let scale = [1.5f32, 0.75];
        let beta = [0.1f32, -0.2];
        let mean = [0.3f32, 0.6];
        let var = [4.0f32, 9.0];
        let epsilon = 1e-5f32;

        let (mut graph, conv_id) = conv_bn_graph(
            &weight,
            &[out_ch, 3, 3, 3],
            Some(&bias),
            &scale,
            &beta,
            &mean,
            &var,
            epsilon,
            true,
        );
        let boundary = graph.outputs().to_vec();
        let output_name = graph.value(boundary[0]).name.clone();
        run_conv_bn_pass(&mut graph);
        assert_eq!(
            graph.outputs(),
            boundary,
            "fusion must preserve boundary value IDs"
        );
        assert_eq!(graph.value(boundary[0]).name, output_name);

        assert_eq!(count(&graph, "BatchNormalization"), 0, "BN folded away");
        assert_eq!(count(&graph, "Relu"), 0, "Relu folded into activation");
        assert_eq!(count(&graph, "Conv"), 1);

        let conv = graph.node(conv_id);
        assert_eq!(
            conv.attr("activation").and_then(Attribute::as_str),
            Some("Relu")
        );
        let folded_w = read_f32_initializer(&graph, conv.inputs()[1].unwrap());
        let folded_b = read_f32_initializer(&graph, conv.inputs()[2].unwrap());

        for c in 0..out_ch {
            let a = scale[c] / (var[c] + epsilon).sqrt();
            for j in 0..per_filter {
                let expected = weight[c * per_filter + j] * a;
                assert!((folded_w[c * per_filter + j] - expected).abs() < 1e-6);
            }
            let expected_b = (bias[c] - mean[c]) * a + beta[c];
            assert!((folded_b[c] - expected_b).abs() < 1e-6);
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_conv_bn_without_bias_or_relu() {
        let out_ch = 2usize;
        let per_filter = 3 * 3 * 3;
        let weight: Vec<f32> = (0..out_ch * per_filter)
            .map(|i| (i as f32) * 0.02)
            .collect();
        let scale = [2.0f32, 0.5];
        let beta = [0.0f32, 1.0];
        let mean = [1.0f32, -1.0];
        let var = [1.0f32, 4.0];
        let epsilon = 1e-5f32;

        let (mut graph, conv_id) = conv_bn_graph(
            &weight,
            &[out_ch, 3, 3, 3],
            None,
            &scale,
            &beta,
            &mean,
            &var,
            epsilon,
            false,
        );
        run_conv_bn_pass(&mut graph);

        assert_eq!(count(&graph, "BatchNormalization"), 0);
        let conv = graph.node(conv_id);
        assert!(conv.attr("activation").is_none(), "no Relu to fold");
        let folded_b = read_f32_initializer(&graph, conv.inputs()[2].unwrap());
        for c in 0..out_ch {
            let a = scale[c] / (var[c] + epsilon).sqrt();
            let expected_b = (0.0 - mean[c]) * a + beta[c];
            assert!((folded_b[c] - expected_b).abs() < 1e-6);
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn skips_fusion_when_conv_output_is_shared() {
        let out_ch = 2usize;
        let per_filter = 3 * 3 * 3;
        let weight = vec![0.01f32; out_ch * per_filter];
        let (mut graph, conv_id) = conv_bn_graph(
            &weight,
            &[out_ch, 3, 3, 3],
            None,
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            1e-5,
            false,
        );
        // Expose the Conv output as a graph output so folding would drop an
        // observable value.
        let conv_out = graph.node(conv_id).outputs()[0].expect("Conv output must be present");
        let mut outputs = graph.outputs().to_vec();
        outputs.push(conv_out);
        graph.set_outputs(outputs);

        run_conv_bn_pass(&mut graph);
        assert_eq!(
            count(&graph, "BatchNormalization"),
            1,
            "shared Conv output blocks the fold"
        );
    }
}
