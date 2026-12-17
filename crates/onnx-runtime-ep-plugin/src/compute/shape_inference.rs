use onnx_runtime_ep_api::tensor::TensorView;
use onnx_runtime_ir::{DataType, Node};

use crate::shared_shapes::{
    SharedNativeShapeRule, SharedShapeResult, infer_native_node, infer_shared_node,
    native_shape_operands,
};

use super::*;

// ──────────────────────────────────────────────────────────────────────────────
// Per-axis parameters for Conv
// ──────────────────────────────────────────────────────────────────────────────

/// Per-spatial-axis convolution parameters (kernel size, padding, stride, dilation).
#[derive(Clone, Debug)]
pub struct ConvSpatialAxis {
    pub kernel: usize,
    pub pad_before: usize,
    pub pad_after: usize,
    pub stride: usize,
    pub dilation: usize,
}

// ──────────────────────────────────────────────────────────────────────────────
// ShapeInference
// ──────────────────────────────────────────────────────────────────────────────

/// How to infer output shapes at runtime from the concrete input shapes.
#[derive(Clone, Debug)]
pub enum ShapeInference {
    /// A graph compiler's fixed, declared output geometry.
    StaticOutputs(Vec<Vec<usize>>),
    /// Resolve partition output shapes from kernel input metadata.
    PartitionMetadata,
    /// Single graph-kernel metadata-only shape resolution validated against the
    /// node's declared IR output shapes (rank, static dims, and shared symbols).
    GraphMetadata {
        declared_outputs: Vec<Option<Vec<onnx_runtime_ir::Dim>>>,
    },
    /// The kernel computes data-dependent extents and owned host bytes in one
    /// pass; Compute validates them before allocating final ORT outputs.
    KernelSizedOutputs,
    /// Ask the native symbolic registry first, then preserve the existing
    /// plugin rule as a fallback when values remain unavailable or the native
    /// rule is stricter than the historical plugin contract.
    SharedNative {
        node: Box<Node>,
        fallback: Box<ShapeInference>,
    },
    /// Resolve through the native registry without a second shape rule.
    NativeRegistry {
        node: Box<Node>,
        shape_operands: &'static [usize],
    },
    /// numpy-style broadcast of all inputs → one output.
    ElementwiseBroadcast,
    /// Output shape == input[idx].shape.
    SameAsInput(usize),
    /// `count` outputs, each with shape == input[idx].shape.
    SameAsInputMultiOutput { idx: usize, count: usize },
    /// MatMul / MatMulNBits semantics (handles 1-D, 2-D, batched-ND).
    MatMul,
    /// MatMulInteger uses concrete vector promotion and broadcast batch dimensions.
    MatMulInteger,
    /// `com.microsoft::MatMulNBits`: `A[.., K] x dequant(B)[K, N]`.
    ///
    /// Not [`Self::MatMul`]. `B` is the *packed* quantized weight, shaped
    /// `[N, ceil(K / block_size), block_size * bits / 8]` — three dims that
    /// have nothing to do with the GEMM's, so plain matmul broadcasting reads
    /// `N` as a batch dim and `blob_size` as the output column count. The real
    /// output is the activation's shape with its last dim replaced by the `N`
    /// attribute, which is also what `onnx-runtime-shape-inference`'s
    /// `quantized_matmul` rule computes for the native path.
    MatMulNBits {
        /// The `N` attribute: the dequantized weight's column count.
        n: usize,
    },
    /// `pkg.nxrt._private::DsaIndexSelect` v1: `[B,S,H,D]` query plus indexer inputs
    /// produces fixed-width indices `[B,1,S,top_k]`.
    DsaIndexSelect {
        /// Required positive `top_k` attribute, which fixes the output width.
        top_k: usize,
    },
    /// `QLinearMatMul`: `MatMul` semantics between input 0 and input **3**.
    ///
    /// The quantization parameters sit between the two operands
    /// (`a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale,
    /// y_zero_point`), so [`Self::MatMul`]'s "inputs 0 and 1" reads `a_scale`
    /// as the right-hand operand. Absent from this table the op resolves to
    /// [`Self::Declined`], and the fail-closed shape filter in `GetCapability`
    /// then drops the claim — which is what kept this EP from ever receiving a
    /// `QLinearMatMul` node from a plugin host.
    QLinearMatMul,
    /// Gemm: (trans_a, trans_b) flags.
    Gemm {
        trans_a: bool,
        trans_b: bool,
        nd: bool,
    },
    /// Concat along `axis`.
    Concat { axis: i64 },
    /// Transpose with optional explicit permutation.
    Transpose { perm: Option<Vec<usize>> },
    /// Gather: replace axis `axis` of data with the shape of indices.
    Gather { axis: i64 },
    /// GatherND: `batch_dims` leading dims are shared.
    GatherND { batch_dims: usize },
    /// GatherBlockQuantized — treat as GatherND(0) for shape purposes.
    GatherBlockQuantized,
    /// Shape op — emits [len(dims[start:end])] as a 1-D int64 tensor.
    ShapeOp { start: i64, end: Option<i64> },
    /// NCHW space/depth permutation.
    SpaceDepth(onnx_runtime_ir::space_depth::SpaceDepth),
    /// Flatten the dimensions before and after a split axis.
    Flatten { axis: i64 },
    /// Squeeze: remove dimensions listed in an explicitly provided axes list.
    Squeeze { axes: Vec<i64> },
    /// Squeeze with absent axes: remove every unit dimension.
    SqueezeAllUnitDims,
    /// Opset-13+ Squeeze with present axes read from input[1].
    SqueezeFromInput,
    /// Unsqueeze: insert unit dims at `axes`.
    Unsqueeze { axes: Vec<i64> },
    /// Reshape — output shape read from input[1] at Compute time.
    ReshapeData { allowzero: bool },
    /// Pad — output shape from signed pads and optional axes.
    Pad(onnx_runtime_ir::pad::Parameters),
    /// Split — output shapes from the axis and static or runtime sizes.
    Split(onnx_runtime_ir::split::Split),
    /// Slice — output shape derived from inputs[1..=4] at Compute time.
    SliceData,
    /// Two-dimensional pooling with explicit padding.
    WindowPool(onnx_runtime_ir::pooling::Window2d),
    /// Global pooling preserves N and C and reduces every spatial axis.
    GlobalPool,
    /// DynamicQuantizeLinear returns codes and two scalar parameters.
    DynamicQuantizeLinear,
    /// TopK returns two tensors whose selected axis is the legacy K
    /// attribute or the value of the runtime K input.
    TopK { axis: i64, legacy_k: Option<i64> },
    /// Reduction ops with keepdims / axes.
    Reduction {
        keepdims: bool,
        /// None = reduce all axes.
        axes: Option<Vec<i64>>,
        noop_with_empty_axes: bool,
    },
    /// Reduction whose schema carries axes in optional input[1].
    ///
    /// This starts at opset 13 for ReduceSum and opset 18 for the other
    /// reduction-family operators.
    ReductionFromInput {
        keepdims: bool,
        noop_with_empty_axes: bool,
    },
    /// 1D/2D/3D transposed convolution with explicit spatial parameters.
    ConvTranspose(onnx_runtime_ir::conv::TransposeNd),
    /// Conv with explicit spatial axis rules.
    Conv {
        out_channels: usize,
        per_axis: Vec<ConvSpatialAxis>,
    },
    /// GroupQueryAttention.
    GroupQueryAttention {
        num_heads: usize,
        kv_num_heads: usize,
    },
    /// RotaryEmbedding — output same shape as input[0].
    RotaryEmbedding,
    /// `com.microsoft::Attention`: packed-QKV attention.
    ///
    /// A different signature from [`Self::AttentionStd`], which is why the
    /// opset-23 `ai.onnx::Attention` arm cannot cover it. Here input(0) is the
    /// *unprojected* activation `(batch, seq, input_hidden)` and input(1) is
    /// the fused projection weight `(input_hidden, q_hidden + k_hidden +
    /// v_hidden)`, so the output width is `v_hidden` — not the input's last
    /// dim, and not `weights.dim1`.
    MsftAttention {
        /// `qkv_hidden_sizes[2]` when the attribute is present, else
        /// `weights.dim1 / 3` resolved from the input shape at Compute time.
        v_hidden: Option<usize>,
        num_heads: usize,
        num_outputs: usize,
    },
    /// Standard `ai.onnx::Attention` (opset 23+): scaled dot-product attention.
    ///
    /// Q/K/V are rank-3 `(batch, seq, hidden)` or rank-4
    /// `(batch, heads, seq, head_size)`. `Y` follows Q's layout with the value
    /// head size (which may differ from the Q/K head size), and the optional
    /// `present_key`/`present_value`/`qk_matmul_output` slots are shaped from
    /// the K/V geometry and the (optional) `past_key` length. `q_num_heads`/
    /// `kv_num_heads` are required only for the rank-3 layout, where they split
    /// the hidden dimension into heads.
    AttentionStd {
        q_num_heads: usize,
        kv_num_heads: usize,
        num_outputs: usize,
    },
    /// LayerNormalization family: output 0 = input[0] shape,
    /// outputs 1+ (Mean, InvStdDev) = input[0] shape with dims from `axis`
    /// onward replaced by 1 (keepdims reduction).
    ///
    /// `raw_axis` is stored as-is from the ONNX attribute (may be negative)
    /// and resolved against the **runtime** input rank in `infer_shapes`.
    /// This avoids pre-resolving against a truncated static shape that has
    /// symbolic dimensions stripped.
    ///
    /// For SkipLayerNormalization the last output (input_skip_bias_sum) is
    /// full-shaped — `full_shape_outputs` lists the output indices that
    /// should keep input[0]'s shape verbatim.
    LayerNorm {
        /// Raw axis from the ONNX attribute; resolved at runtime.
        raw_axis: i64,
        num_outputs: usize,
        /// Output indices (besides 0) that keep the full input shape,
        /// e.g. the `input_skip_bias_sum` output of SkipLayerNormalization.
        full_shape_outputs: Vec<usize>,
    },
    /// Legacy unit-dilation `CausalConvWithState`. Output 0 keeps the input
    /// shape `[B, C, L]`. When requested, output 1 is the carry state
    /// `[B, C, K-1]`, whose width comes from the depthwise weight `[C, 1, K]`.
    CausalConvWithState { present: bool },
    /// `ai.onnx::ConstantOfShape`: output dims come from input 0's *values*, a
    /// 1-D int64 tensor. Rank equals that tensor's length; an empty one yields a
    /// scalar.
    ConstantOfShape,
    /// `ai.onnx::Expand`: **bidirectional** (numpy) broadcast between the input's
    /// shape and the target shape carried in input 1's values — not simply the
    /// target, which is the easy mistake.
    Expand,
    /// `ai.onnx::Tile`: each dim multiplied by the matching entry of input 1's
    /// values.
    Tile,
    /// `ai.onnx::HannWindow` / `HammingWindow` / `BlackmanWindow`: a 1-D window
    /// whose length is input 0's scalar *value*.
    Window,
    /// `ai.onnx::DFT`: discrete Fourier transform along a signal axis.
    ///
    /// The signal axis follows `dft_length`. Full/RFFT output has two complex
    /// components; IRFFT expands the half-spectrum to a full real signal with
    /// one component.
    ///
    /// Both `dft_length` (input 1) and, from opset 20, `axis` (input 2) arrive
    /// as *inputs*, so like [`Self::Compress`] this resolves at Compute time by
    /// reading values. `axis_attr` carries the pre-opset-20 spelling.
    Dft {
        inverse: bool,
        onesided: bool,
        axis_attr: Option<i64>,
        default_axis: i64,
    },
    /// `ai.onnx::Compress`: select along `axis` (or over the flattened input
    /// when absent) using a 1-D Bool `condition`.
    ///
    /// The selected extent is **data-dependent** — it is the number of true
    /// entries in `condition`, which no amount of shape reasoning can supply.
    /// That is expressible here because `infer_shapes` runs at Compute time and
    /// receives `TensorView`s, so it reads the condition's *values*. Capability
    /// only needs the rule to exist, not to produce an extent.
    Compress { axis: Option<i64> },
    /// Op the shape table cannot resolve. `reason` separates the two cases,
    /// which look identical at the decline site and are not the same defect.
    Declined {
        op_type: String,
        domain: String,
        reason: DeclineReason,
    },
}

/// Why [`ShapeInference::for_node`] could not produce a rule.
///
/// `GetCapability` drops any claim containing a declined node either way, so
/// the distinction changes no routing. It changes what the situation *means*:
/// [`Self::NodeNotShapeable`] is the table working as designed, while
/// [`Self::Unmodelled`] on an operator that has a registered kernel is wiring
/// nobody finished — the kernel exists and is never dispatched to, and the only
/// symptom is that the op quietly runs somewhere else.
///
/// `registered_ops_are_claimable` in `onnx-runtime-ep-cpu-plugin` turns that
/// second case into a test failure instead of a silent slowdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclineReason {
    /// No arm in the table names this operator. If a kernel is registered for
    /// it, the registration is incomplete.
    Unmodelled,
    /// An arm exists, but this node cannot be shaped from what it carries —
    /// a missing attribute, or an extent that only an input's *values* fix.
    /// Declining is the correct outcome and the claim is dropped on purpose.
    NodeNotShapeable(&'static str),
}

const KERNEL_SIZED_OUTPUT_STRATEGIES: &[(&str, &str)] =
    &[("", "NonMaxSuppression"), ("", "Unique")];

type ShapeSchemaBuilder =
    fn(&Node, &[Vec<Option<usize>>], usize) -> Result<ShapeInference, &'static str>;

const DSA_INDEX_SELECT_SCHEMAS: &[(i64, ShapeSchemaBuilder)] = &[(1, build_dsa_index_select)];

pub(super) fn resolve_shape_schema<T>(opset: i64, schemas: &[(i64, T)]) -> Option<&T> {
    schemas
        .iter()
        .filter(|(since_version, _)| *since_version <= opset)
        .max_by_key(|(since_version, _)| *since_version)
        .map(|(_, schema)| schema)
}

pub(super) fn kernel_sized_output_strategy(domain: &str, op_type: &str) -> bool {
    let domain = if domain == "ai.onnx" { "" } else { domain };
    KERNEL_SIZED_OUTPUT_STRATEGIES
        .iter()
        .any(|&(expected_domain, expected_op)| domain == expected_domain && op_type == expected_op)
}

/// Exact production census for the dynamic-output anti-vacuity test.
#[cfg(feature = "testutil")]
#[doc(hidden)]
pub const fn kernel_sized_output_strategy_census() -> &'static [(&'static str, &'static str)] {
    KERNEL_SIZED_OUTPUT_STRATEGIES
}

impl ShapeInference {
    /// Specialize immutable axes for planning without adding non-schema
    /// attributes to the owning IR graph (which structural rewrites inspect).
    pub(crate) fn for_graph_node(
        node: &Node,
        graph: &onnx_runtime_ir::Graph,
        metadata: Option<
            &std::collections::HashMap<String, std::sync::Arc<onnx_runtime_ir::TensorData>>,
        >,
        shapes: &[Vec<Option<usize>>],
        outputs: usize,
    ) -> Self {
        if node.is_default_domain()
            && matches!(node.op_type.as_str(), "Squeeze" | "Unsqueeze")
            && node.local_opset().is_some_and(|version| version >= 13)
            && node.attr("axes").is_none()
            && let Some(Some(value)) = node.inputs().get(1)
        {
            let initializer = if graph.is_constant_initializer(*value) {
                match graph.initializers().get(value) {
                    Some(onnx_runtime_ir::WeightRef::Inline(tensor)) => Some(tensor),
                    _ => None,
                }
            } else {
                None
            };
            let tensor = initializer.or_else(|| {
                metadata.and_then(|metadata| {
                    graph
                        .value(*value)
                        .name
                        .as_ref()
                        .and_then(|name| metadata.get(name))
                })
            });
            if let Some(tensor) = tensor
                && tensor.dtype == DataType::Int64
                && tensor.dims.len() == 1
                && tensor.checked_expected_bytes() == Some(tensor.data.len())
            {
                let axes = tensor
                    .data
                    .chunks_exact(8)
                    .map(|bytes| {
                        i64::from_le_bytes(bytes.try_into().expect("validated int64 metadata"))
                    })
                    .collect();
                let mut planned = node.clone();
                planned
                    .attributes
                    .insert("axes".into(), onnx_runtime_ir::Attribute::Ints(axes));
                return Self::for_node(&planned, shapes, outputs);
            }
        }
        Self::for_node(node, shapes, outputs)
    }

    /// Full shape inference from a compiled IR `Node` plus the shapes
    /// of its inputs (may be empty slices for absent optional inputs).
    /// Each dimension is `Some(n)` for a statically known extent or `None`
    /// for a symbolic/dynamic dimension — preserving rank.
    ///
    /// `num_outputs` is how many output slots the node has in the graph.
    pub fn for_node(node: &Node, input_shapes: &[Vec<Option<usize>>], num_outputs: usize) -> Self {
        // Plugin callers can construct nodes before the loader's canonical
        // IR boundary. Normalize once here so registry and shared rules use
        // the same domain identity, including the node retained for inference.
        let domain = onnx_runtime_ir::normalize_domain(node.domain());
        if domain != node.domain() {
            let mut canonical = node.clone();
            canonical.set_domain(domain);
            return Self::for_node(&canonical, input_shapes, num_outputs);
        }
        let op = node.op_type.as_str();
        let domain = node.domain();
        if crate::ep::excludes_schema_revision(crate::ep::STANDALONE_CAUSAL_CONV, node) {
            return Self::Declined {
                op_type: op.into(),
                domain: domain.into(),
                reason: DeclineReason::NodeNotShapeable(
                    "the ORT plugin needs the opset-27 CausalConvWithState schema; use standalone nxrt for opset-29 dilation",
                ),
            };
        }
        let opset = node.version.unwrap_or(0);

        if kernel_sized_output_strategy(domain, op) {
            return Self::KernelSizedOutputs;
        }

        if op == "DequantizePacked" && node.is_default_domain() && opset >= 29 {
            return match onnx_runtime_ir::dequantize_packed::Metadata::from_node(node) {
                Ok(metadata) => Self::StaticOutputs(vec![metadata.shape().to_vec()]),
                Err(_) => Self::Declined {
                    op_type: op.into(),
                    domain: domain.into(),
                    reason: DeclineReason::NodeNotShapeable(
                        "DequantizePacked requires a valid format, logical shape, and output_dtype",
                    ),
                },
            };
        }

        if domain == "pkg.nxrt._private.drift" && op == "HalfConv" {
            return build_conv(node, input_shapes).unwrap_or_else(|| Self::Declined {
                op_type: op.to_string(),
                domain: domain.to_string(),
                reason: DeclineReason::NodeNotShapeable(
                    "HalfConv attributes/input shapes do not determine the output",
                ),
            });
        }

        if let Some(shape_operands) = native_shape_operands(node) {
            return Self::NativeRegistry {
                node: Box::new(node.clone()),
                shape_operands,
            };
        }

        if let Some(rule) = SharedNativeShapeRule::for_node(node) {
            let fallback = match rule {
                SharedNativeShapeRule::ConstantOfShape => Self::ConstantOfShape,
                SharedNativeShapeRule::Dft => Self::Dft {
                    inverse: node
                        .attr("inverse")
                        .and_then(onnx_runtime_ir::Attribute::as_int)
                        .unwrap_or(0)
                        != 0,
                    onesided: node
                        .attr("onesided")
                        .and_then(onnx_runtime_ir::Attribute::as_int)
                        .unwrap_or(0)
                        != 0,
                    axis_attr: node
                        .attr("axis")
                        .and_then(onnx_runtime_ir::Attribute::as_int),
                    default_axis: if opset >= 20 { -2 } else { 1 },
                },
                SharedNativeShapeRule::Einsum => Self::Declined {
                    op_type: "Einsum".into(),
                    domain: node.domain().to_owned(),
                    reason: DeclineReason::NodeNotShapeable(
                        "the shared native Einsum rule did not resolve concrete extents",
                    ),
                },
                SharedNativeShapeRule::Expand => Self::Expand,
                SharedNativeShapeRule::Tile => Self::Tile,
            };
            return Self::SharedNative {
                node: Box::new(node.clone()),
                fallback: Box::new(fallback),
            };
        }

        let int_attr = |name: &str| -> Option<i64> { node.attr(name)?.as_int() };
        let ints_attr =
            |name: &str| -> Option<Vec<i64>> { Some(node.attr(name)?.as_ints()?.to_vec()) };

        match op {
            // ── Elementwise ───────────────────────────────────────────────
            "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "And" | "Or" | "Xor" | "Equal"
            | "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual" | "BitShift" | "BitwiseAnd"
            | "BitwiseOr" | "BitwiseXor" | "Max" | "Min" | "Mean" | "Sum" | "Where"
            // `PRelu`'s slope is unidirectionally broadcastable to the
            // input, so its result follows the same rule as the binary
            // ops above.
            | "PRelu" => {
                Self::ElementwiseBroadcast
            }

            // ── Unary / shape-preserving ──────────────────────────────────
            "Relu"
            | "Sigmoid"
            | "Tanh"
            | "Exp"
            | "Log"
            | "Sqrt"
            | "Abs"
            | "Neg"
            | "Ceil"
            | "Floor"
            | "Round"
            | "Reciprocal"
            | "Not"
            | "Sign"
            | "Erf"
            | "Gelu"
            | "HardSigmoid"
            | "HardSwish"
            | "LeakyRelu"
            | "Elu"
            | "Celu"
            | "Selu"
            | "Mish"
            | "Softplus"
            | "Softsign"
            | "Shrink"
            // Trigonometric and hyperbolic unaries, plus the remaining
            // shape-preserving activations. Every one is registered by the
            // CPU EP (`onnx-runtime-ep-cpu`'s `kernels/mod.rs`) and every one
            // was missing here, so the fail-closed shape filter in
            // `GetCapability` dropped the claim and ORT ran them instead --
            // silently, whatever `supports_op` answered.
            | "Sin"
            | "Cos"
            | "Tan"
            | "Asin"
            | "Acos"
            | "Atan"
            | "Sinh"
            | "Cosh"
            | "Asinh"
            | "Acosh"
            | "Atanh"
            | "ThresholdedRelu"
            | "Swish"
            // `com.microsoft` shape-preserving activations, same mechanism.
            // `Silu` is listed even though ORT 1.28 does not register it:
            // this EP does, and an op the host cannot run is precisely one it
            // must never be handed.
            | "FastGelu"
            | "QuickGelu"
            | "BiasGelu"
            | "Silu"
            | "Cast"
            | "Identity"
            | "Dropout"
            | "IsNaN"
            | "IsInf"
            | "BitCount"
            | "Bernoulli"
            | "Softmax"
            | "LogSoftmax"
            | "Hardmax"
            | "BatchNormalization"
            | "InstanceNormalization"
            | "MeanVarianceNormalization"
            | "GroupNormalization"
            | "LpNormalization"
            | "LRN"
            // Shape-preserving attention / MoE / KV-cache ops. Absent from this
            // table they resolve to `Declined` and `GetCapability` hands them
            // to ORT's CPU EP.
            | "MoE"
            | "QMoE"
            | "Scatter"
            | "ScatterND"
            | "ScatterElements"
            | "TensorScatter"
            | "Trilu"
            | "Clip" => Self::SameAsInput(0),

            // Two outputs of differing shape, so neither `SameAsInput` nor
            // `SameAsInputMultiOutput` fits. Covers both the `com.microsoft`
            // contrib spelling and the standard ai.onnx opset-27 one, which
            // share a contract. Declining handed it to ORT, which has no
            // kernel for it at all — a load failure, not a slower run.
            "CausalConvWithState" => Self::CausalConvWithState { present: num_outputs == 2 },

            // ── LayerNorm / SkipLayerNorm family ──────────────────────────
            "LayerNormalization" | "RMSNormalization" | "SimplifiedLayerNormalization" => {
                // ONNX spec: axis defaults to -1; Mean/InvStdDev shapes are
                // [d[0]..d[axis-1], 1, .., 1].
                // Store raw axis — resolve at runtime against actual rank.
                let raw_axis = int_attr("axis").unwrap_or(-1);
                Self::LayerNorm {
                    raw_axis,
                    num_outputs,
                    full_shape_outputs: vec![],
                }
            }
            "SkipLayerNormalization" | "SkipSimplifiedLayerNormalization" => {
                // Contrib op; normalises the last axis (no axis attr).
                // Outputs: [output, mean, inv_std_dev, input_skip_bias_sum]
                // output and input_skip_bias_sum are full-shaped; mean and
                // inv_std_dev are reduced.
                // raw_axis = -1 (last axis); resolved at runtime.
                let full_shape_outputs = if num_outputs > 3 { vec![3] } else { vec![] };
                Self::LayerNorm {
                    raw_axis: -1,
                    num_outputs,
                    full_shape_outputs,
                }
            }

            // ── MatMul ────────────────────────────────────────────────────
            "MatMul" => Self::MatMul,
            "MatMulInteger" => Self::MatMulInteger,
            "QLinearMatMul" => Self::QLinearMatMul,
            "MatMulNBits" => match int_attr("N").and_then(|n| usize::try_from(n).ok()) {
                Some(n) if n > 0 => Self::MatMulNBits { n },
                // A `MatMulNBits` without a usable `N` is malformed; the kernel
                // factory rejects it at Compile time. Declining here keeps the
                // claim from reaching that point at all.
                _ => Self::Declined {
                    op_type: op.to_string(),
                    domain: domain.to_string(),
                    reason: DeclineReason::NodeNotShapeable("MatMulNBits without a usable N attribute"),
                },
            },
            "DsaIndexSelect" if domain == "pkg.nxrt._private" => {
                let Some(build) = resolve_shape_schema(opset, DSA_INDEX_SELECT_SCHEMAS) else {
                    return Self::Declined {
                        op_type: op.to_string(),
                        domain: domain.to_string(),
                        reason: DeclineReason::NodeNotShapeable(
                            "DsaIndexSelect has no schema at the imported opset",
                        ),
                    };
                };
                match build(node, input_shapes, num_outputs) {
                    Ok(rule) => rule,
                    Err(reason) => Self::Declined {
                        op_type: op.to_string(),
                        domain: domain.to_string(),
                        reason: DeclineReason::NodeNotShapeable(reason),
                    },
                }
            }

            // ── Gemm ──────────────────────────────────────────────────────
            "Gemm" => {
                let trans_a = int_attr("transA").unwrap_or(0) != 0;
                let trans_b = int_attr("transB").unwrap_or(0) != 0;
                let nd = node.local_opset().is_some_and(|version| version >= onnx_runtime_ir::gemm::ND_GEMM_OPSET);
                Self::Gemm { trans_a, trans_b, nd }
            }

            // ── Concat ────────────────────────────────────────────────────
            "Concat" => {
                let axis = int_attr("axis").unwrap_or(0);
                Self::Concat { axis }
            }

            // ── Transpose ────────────────────────────────────────────────
            "Transpose" => {
                let perm = ints_attr("perm").map(|v| v.iter().map(|&x| x as usize).collect());
                Self::Transpose { perm }
            }

            // ── Gather / GatherND ─────────────────────────────────────────
            "Gather" => {
                let axis = int_attr("axis").unwrap_or(0);
                Self::Gather { axis }
            }
            "GatherND" => {
                let batch_dims = int_attr("batch_dims").unwrap_or(0) as usize;
                Self::GatherND { batch_dims }
            }
            "GatherElements" => Self::SameAsInput(1),
            "GatherBlockQuantized" => Self::GatherBlockQuantized,

            // ── Shape ─────────────────────────────────────────────────────
            "Shape" => {
                let start = int_attr("start").unwrap_or(0);
                let end = int_attr("end");
                Self::ShapeOp { start, end }
            }

            "SpaceToDepth" | "DepthToSpace" => {
                match onnx_runtime_ir::space_depth::SpaceDepth::parse(node, u64::try_from(opset).unwrap_or(0)) {
                    Ok(spec) => Self::SpaceDepth(spec),
                    Err(_) => Self::Declined {
                        op_type: op.into(), domain: domain.into(),
                        reason: DeclineReason::NodeNotShapeable("space/depth permutation needs valid blocksize and mode attributes"),
                    },
                }
            }
            "Flatten" => Self::Flatten { axis: int_attr("axis").unwrap_or(1) },

            // ── Squeeze ───────────────────────────────────────────────────
            "Squeeze" => {
                // The graph reader injects constant opset-13 axes as an
                // attribute. Otherwise a present input must be read at Compute;
                // an absent input retains the schema default (all unit dims).
                if let Some(axes) = ints_attr("axes") {
                    Self::Squeeze { axes }
                } else if opset >= 13 && node.inputs().get(1).is_some_and(Option::is_some) {
                    Self::SqueezeFromInput
                } else {
                    Self::SqueezeAllUnitDims
                }
            }

            // ── Unsqueeze ─────────────────────────────────────────────────
            "Unsqueeze" => {
                if let Some(axes) = ints_attr("axes") {
                    Self::Unsqueeze { axes }
                } else {
                    // opset-13: axes come from input[1] — data-dependent.
                    Self::Declined {
                        op_type: op.to_string(),
                        domain: domain.to_string(),
                        reason: DeclineReason::NodeNotShapeable("Unsqueeze opset-13 takes axes from input[1]"),
                    }
                }
            }

            // ── Reshape ───────────────────────────────────────────────────
            "Reshape" => {
                let allowzero = int_attr("allowzero").unwrap_or(0) != 0;
                Self::ReshapeData { allowzero }
            }

            // ── Slice ─────────────────────────────────────────────────────
            "Slice" => Self::SliceData,
            "Pad" => {
                match onnx_runtime_ir::pad::Parameters::parse(node, u64::try_from(opset).unwrap_or(0)) {
                    Ok(spec) => Self::Pad(spec),
                    Err(reason) => Self::Declined {
                        op_type: op.into(), domain: domain.into(),
                        reason: DeclineReason::NodeNotShapeable(reason),
                    },
                }
            }
            "Split" => {
                match onnx_runtime_ir::split::Split::parse(node, u64::try_from(opset).unwrap_or(0)) {
                    Ok(spec) => Self::Split(spec),
                    Err(reason) => Self::Declined {
                        op_type: op.into(), domain: domain.into(),
                        reason: DeclineReason::NodeNotShapeable(reason),
                    },
                }
            }


            "AveragePool" | "MaxPool" | "LpPool" if num_outputs == 1 => {
                match onnx_runtime_ir::pooling::Window2d::parse(node) {
                    Ok(spec) => Self::WindowPool(spec),
                    Err(reason) => Self::Declined {
                        op_type: op.into(), domain: domain.into(),
                        reason: DeclineReason::NodeNotShapeable(reason),
                    },
                }
            }
            "GlobalAveragePool" | "GlobalMaxPool" | "GlobalLpPool" => Self::GlobalPool,

            // ── Reductions ────────────────────────────────────────────────
            "DynamicQuantizeLinear" => Self::DynamicQuantizeLinear,
            "TopK" if opset >= 10 => Self::TopK {
                axis: int_attr("axis").unwrap_or(-1),
                legacy_k: None,
            },
            "TopK" if int_attr("k").is_some() => Self::TopK {
                axis: int_attr("axis").unwrap_or(-1),
                legacy_k: int_attr("k"),
            },
            "ArgMax" | "ArgMin" => Self::Reduction {
                keepdims: int_attr("keepdims").unwrap_or(1) != 0,
                axes: Some(vec![int_attr("axis").unwrap_or(0)]),
                noop_with_empty_axes: false,
            },
            op_name if reduction_axes_input_since(op_name).is_some() => {
                let keepdims = int_attr("keepdims").unwrap_or(1) != 0;
                let noop_with_empty_axes = int_attr("noop_with_empty_axes").unwrap_or(0) != 0;
                if reduction_axes_are_input(op_name, opset) {
                    Self::ReductionFromInput {
                        keepdims,
                        noop_with_empty_axes,
                    }
                } else {
                    let axes = ints_attr("axes");
                    Self::Reduction {
                        keepdims,
                        axes,
                        noop_with_empty_axes,
                    }
                }
            }

            // ── Conv ──────────────────────────────────────────────────────
            "ConvTranspose" => {
                let spatial_rank = input_shapes
                    .first()
                    .and_then(|s| s.len().checked_sub(2))
                    .unwrap_or(2);
                match onnx_runtime_ir::conv::TransposeNd::parse(node, spatial_rank) {
                    Ok(spec) => Self::ConvTranspose(spec),
                    Err(reason) => Self::Declined {
                        op_type: op.into(), domain: domain.into(),
                        reason: DeclineReason::NodeNotShapeable(reason),
                    },
                }
            }
            "Conv" | "ConvInteger" => {
                if let Some(conv) = build_conv(node, input_shapes) {
                    conv
                } else {
                    Self::Declined {
                        op_type: op.to_string(),
                        domain: domain.to_string(),
                        reason: DeclineReason::NodeNotShapeable("Conv attributes/input shapes do not determine the output"),
                    }
                }
            }

            // ── Attention family (com.microsoft) ──────────────────────────
            "GroupQueryAttention" => {
                let num_heads = int_attr("num_heads").unwrap_or(0) as usize;
                let kv_num_heads = int_attr("kv_num_heads").unwrap_or(num_heads as i64) as usize;
                Self::GroupQueryAttention {
                    num_heads,
                    kv_num_heads,
                }
            }
            "RotaryEmbedding" => Self::RotaryEmbedding,

            // `com.microsoft::Attention` — packed QKV, guarded on domain so the
            // opset-23 `ai.onnx::Attention` arm below still owns its own
            // signature. The output width is `v_hidden`, which the attribute
            // gives directly when present; otherwise it is `weights.dim1 / 3`,
            // resolved from the input shapes at Compute time because this
            // entry point does not see them.
            "Attention" if domain == "com.microsoft" => {
                let num_heads = int_attr("num_heads").unwrap_or(0).max(0) as usize;
                let v_hidden = ints_attr("qkv_hidden_sizes").and_then(|sizes| {
                    // Malformed unless all three are present and positive; fall
                    // back to the weight-derived split rather than trusting a
                    // partial attribute.
                    (sizes.len() == 3 && sizes.iter().all(|s| *s > 0)).then(|| sizes[2] as usize)
                });
                Self::MsftAttention {
                    v_hidden,
                    num_heads,
                    num_outputs,
                }
            }

            // ── Standard attention (ai.onnx::Attention, opset 23+) ─────────
            "Attention" if domain.is_empty() || domain == "ai.onnx" => {
                let q_num_heads = int_attr("q_num_heads").unwrap_or(0).max(0) as usize;
                let kv_num_heads = int_attr("kv_num_heads")
                    .unwrap_or(q_num_heads as i64)
                    .max(0) as usize;
                Self::AttentionStd {
                    q_num_heads,
                    kv_num_heads,
                    num_outputs,
                }
            }

            // ── Shape-preserving, one line each ───────────────────────────
            // Output shape == input[0].shape. Listed explicitly rather than
            // folded into the elementwise arm above because none of them is
            // elementwise-broadcasting: they take one input whose shape they
            // carry through, and a broadcast rule would quietly accept a
            // second input it should not.
            //
            // `CastLike` and `EyeLike` take a second input for *dtype* only.
            // `Quantize`/`DequantizeLinear` take scale and zero-point, which
            // change how values map, not the extent — including under blocked
            // quantization. `CumSum` accumulates along an axis.
            "BitwiseNot" | "CastLike" | "CumProd" | "CumSum" | "DequantizeLinear" | "EyeLike"
            | "QuantizeLinear" => Self::SameAsInput(0),

            // ── Shapes carried in input values ────────────────────────────
            // The shared native adapter owns ConstantOfShape/Expand/Tile above;
            // their local variants remain as compatibility fallbacks. Window
            // sizing is the next cheap value-carried rule still local here.
            "HannWindow" | "HammingWindow" | "BlackmanWindow" => Self::Window,

            // ── DFT ───────────────────────────────────────────────────────
            // Pre-opset-20 the axis is an attribute defaulting to -2; from
            // opset 20 it is input 2. Both are modelled, so neither reaches
            // `Unmodelled`.
            "DFT" => Self::Dft {
                inverse: int_attr("inverse").unwrap_or(0) != 0,
                onesided: int_attr("onesided").unwrap_or(0) != 0,
                axis_attr: int_attr("axis"),
                default_axis: if opset >= 20 { -2 } else { 1 },
            },

            // ── Compress ──────────────────────────────────────────────────
            // `axis` is optional: absent means the input is flattened first.
            // Both spellings are modelled, so neither reaches `Unmodelled`.
            "Compress" => Self::Compress {
                axis: int_attr("axis"),
            },

            _ => Self::Declined {
                op_type: op.to_string(),
                domain: domain.to_string(),
                reason: DeclineReason::Unmodelled,
            },
        }
    }
}

pub(super) fn reduction_axes_input_since(op: &str) -> Option<i64> {
    // ONNX moved ReduceSum.axes to optional input[1] in schema 13. The rest of
    // this reduction family retained the attribute through schema 17 and moved
    // at schema 18. This is also the reduction-family census: a newly supported
    // operator must choose its own boundary rather than inherit a blanket one.
    match op {
        "ReduceSum" => Some(13),
        "ReduceMean" | "ReduceProd" | "ReduceMax" | "ReduceMin" | "ReduceL1" | "ReduceL2"
        | "ReduceLogSum" | "ReduceLogSumExp" | "ReduceSumSquare" => Some(18),
        _ => None,
    }
}

pub(super) fn reduction_axes_are_input(op: &str, opset: i64) -> bool {
    reduction_axes_input_since(op).is_some_and(|since| opset >= since)
}

pub(super) fn build_dsa_index_select(
    node: &Node,
    input_shapes: &[Vec<Option<usize>>],
    num_outputs: usize,
) -> Result<ShapeInference, &'static str> {
    if node
        .attributes
        .keys()
        .any(|name| !matches!(name.as_str(), "top_k" | "scale" | "weights_scale"))
    {
        return Err("DsaIndexSelect has an attribute outside the frozen v1 ABI");
    }
    if node.inputs().len() != 4 || input_shapes.len() != 4 {
        return Err("DsaIndexSelect requires four input shapes");
    }
    if node.inputs().iter().any(Option::is_none) {
        return Err("DsaIndexSelect inputs are all required");
    }
    if num_outputs != 1 {
        return Err("DsaIndexSelect requires exactly one output");
    }
    let top_k = node
        .attr("top_k")
        .and_then(|attribute| attribute.as_int())
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or("DsaIndexSelect requires a positive integer top_k attribute")?;
    if !node
        .attr("scale")
        .and_then(|attribute| attribute.as_float())
        .is_some_and(|value| value.is_finite() && value > 0.0)
    {
        return Err("DsaIndexSelect requires a finite positive float scale attribute");
    }
    if node.attr("weights_scale").is_some_and(|attribute| {
        attribute
            .as_float()
            .is_none_or(|value| !value.is_finite() || value <= 0.0)
    }) {
        return Err("DsaIndexSelect weights_scale must be a finite positive float");
    }

    let expected_ranks = [4usize, 3, 3, 4];
    if input_shapes
        .iter()
        .zip(expected_ranks)
        .any(|(shape, rank)| shape.len() != rank)
    {
        return Err("DsaIndexSelect input ranks must be query=4, key=3, weights=3, bias=4");
    }

    let same_static = |left: (usize, usize), right: (usize, usize)| match (
        input_shapes[left.0][left.1],
        input_shapes[right.0][right.1],
    ) {
        (Some(left), Some(right)) => left == right,
        _ => true,
    };
    if !same_static((0, 0), (1, 0))
        || !same_static((0, 0), (2, 0))
        || !same_static((0, 0), (3, 0))
        || !same_static((0, 1), (2, 1))
        || !same_static((0, 2), (2, 2))
        || !same_static((0, 3), (1, 2))
        || !same_static((0, 1), (3, 2))
        || !same_static((1, 1), (3, 3))
    {
        return Err("DsaIndexSelect static input dimensions are inconsistent");
    }
    if input_shapes[3][1].is_some_and(|heads| heads != 1) {
        return Err("DsaIndexSelect attention_bias head-broadcast dimension must be 1");
    }

    Ok(ShapeInference::DsaIndexSelect { top_k })
}

pub(super) fn build_conv(
    node: &Node,
    input_shapes: &[Vec<Option<usize>>],
) -> Option<ShapeInference> {
    let auto_pad = node
        .attr("auto_pad")
        .and_then(|a| a.as_str())
        .unwrap_or("NOTSET");
    if auto_pad != "NOTSET" {
        // SAME_UPPER / SAME_LOWER require runtime spatial size — defer to runtime.
        return None;
    }
    // input[0]: [N, C_in, d0, d1, ...]
    let in_shape = input_shapes.first()?;
    if in_shape.len() < 3 {
        return None;
    }
    let spatial_dims = in_shape.len() - 2;

    // weight[0] first dim is out_channels — fail closed if dynamic.
    let out_channels = input_shapes
        .get(1)
        .and_then(|w| w.first().copied())
        .flatten()?;

    let kernel_shape: Vec<usize> = node
        .attr("kernel_shape")
        .and_then(|a| a.as_ints())
        .map(|v| v.iter().map(|&x| x as usize).collect())
        .or_else(|| {
            // derive from weight shape: weight=[out_ch, in_ch/group, k0, k1, ...]
            let w = input_shapes.get(1)?;
            if w.len() == 2 + spatial_dims {
                // Fail closed: all kernel dims must be static.
                w[2..].iter().copied().collect::<Option<Vec<usize>>>()
            } else {
                None
            }
        })?;

    let strides: Vec<usize> = node
        .attr("strides")
        .and_then(|a| a.as_ints())
        .map(|v| v.iter().map(|&x| x as usize).collect())
        .unwrap_or_else(|| vec![1; spatial_dims]);

    let dilations: Vec<usize> = node
        .attr("dilations")
        .and_then(|a| a.as_ints())
        .map(|v| v.iter().map(|&x| x as usize).collect())
        .unwrap_or_else(|| vec![1; spatial_dims]);

    let pads: Vec<usize> = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .map(|v| v.iter().map(|&x| x as usize).collect())
        .unwrap_or_else(|| vec![0; 2 * spatial_dims]);

    if kernel_shape.len() != spatial_dims
        || strides.len() != spatial_dims
        || dilations.len() != spatial_dims
        || pads.len() != 2 * spatial_dims
    {
        return None;
    }

    let per_axis = (0..spatial_dims)
        .map(|i| ConvSpatialAxis {
            kernel: kernel_shape[i],
            pad_before: pads[i],
            pad_after: pads[i + spatial_dims],
            stride: strides[i],
            dilation: dilations[i],
        })
        .collect();

    Some(ShapeInference::Conv {
        out_channels,
        per_axis,
    })
}

// ──────────────────────────────────────────────────────────────────────────────
// Shape inference implementations
// ──────────────────────────────────────────────────────────────────────────────

/// Read a 1-D `i64` (or `i32`) tensor's values out of a host-accessible view.
///
/// Same device refusal as [`read_scalar_i64`], and honours the stride rather
/// than assuming a packed buffer.
pub(super) fn read_i64_vec(t: &TensorView<'_>, what: &str) -> Result<Vec<i64>, String> {
    if !t.device.is_host_accessible() {
        return Err(format!(
            "{what} is on {:?}, which the host cannot read during shape \
             inference. An EP with device-resident inputs must copy it to the \
             host before Compute.",
            t.device
        ));
    }
    let len: usize = t.shape.iter().product();
    if len == 0 {
        return Ok(Vec::new());
    }
    let base = t.data.as_ptr::<u8>();
    if base.is_null() {
        return Err(format!("{what} has a null data pointer"));
    }
    let elem = match t.dtype {
        DataType::Int64 => 8usize,
        DataType::Int32 => 4,
        other => return Err(format!("{what} must be Int32 or Int64, got {other:?}")),
    };
    let stride = t.strides.first().copied().unwrap_or(1);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let off = t.byte_offset as isize + (i as isize) * (stride as isize) * (elem as isize);
        // SAFETY: host-accessible view of `len` elements of the stated dtype;
        // the offset is inside it by the view's contract.
        let p = unsafe { base.offset(off) };
        out.push(match t.dtype {
            DataType::Int64 => unsafe { p.cast::<i64>().read_unaligned() },
            _ => i64::from(unsafe { p.cast::<i32>().read_unaligned() }),
        });
    }
    Ok(out)
}

/// Read a scalar `i64` (or `i32`) out of a host-accessible view.
///
/// Same device restriction, and for the same reason, as [`count_true`]: this
/// runs on the host, so a device-resident value is refused with an explanation
/// rather than dereferenced.
pub(super) fn read_scalar_i64(t: &TensorView<'_>, what: &str) -> Result<i64, String> {
    if !t.device.is_host_accessible() {
        return Err(format!(
            "{what} is on {:?}, which the host cannot read during shape \
             inference. An EP with device-resident inputs must copy it to the \
             host before Compute.",
            t.device
        ));
    }
    let numel = t.numel();
    if numel != 1 {
        return Err(format!(
            "{what} must contain exactly 1 element, got shape {:?} ({numel} elements)",
            t.shape
        ));
    }
    let base = t.data.as_ptr::<u8>();
    if base.is_null() {
        return Err(format!("{what} has a null data pointer"));
    }
    // SAFETY: host-accessible view verified above to hold exactly one element
    // of the stated dtype; `byte_offset` is inside it by the view's contract.
    let p = unsafe { base.add(t.byte_offset) };
    match t.dtype {
        DataType::Int64 => Ok(unsafe { p.cast::<i64>().read_unaligned() }),
        DataType::Int32 => Ok(i64::from(unsafe { p.cast::<i32>().read_unaligned() })),
        other => Err(format!("{what} must be Int32 or Int64, got {other:?}")),
    }
}

/// Resolve a possibly-negative axis against `rank`.
pub(super) fn normalize_axis(axis: i64, rank: usize, what: &str) -> Result<usize, String> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(format!("{what} {axis} out of range for rank {rank}"));
    }
    Ok(a as usize)
}

/// Indices of the true entries in a 1-D Bool `condition`.
///
/// This is the only place the shape table reads a tensor's *values*, so the two
/// ways it can be wrong are worth naming.
///
/// **Device memory.** `TensorView::data` may point at device memory, and this
/// runs on the host. A device-resident condition is refused rather than read
/// through a pointer the host cannot dereference. That is a hard error, not a
/// silent decline, because by Compute time the claim has already been accepted —
/// the honest outcome is to say why. Making the CUDA plugin claim `Compress`
/// needs a D2H copy of the condition (a 1-D Bool tensor, so cheap) plus a stream
/// sync, which belongs with that EP rather than here.
///
/// **Strides.** ORT may hand back a non-contiguous view, so the stride is
/// honoured instead of assuming packed bytes.
pub(super) fn count_true(condition: &TensorView<'_>) -> Result<Vec<usize>, String> {
    if condition.dtype != DataType::Bool {
        return Err(format!(
            "Compress: condition must be Bool, got {:?}",
            condition.dtype
        ));
    }
    if !condition.device.is_host_accessible() {
        return Err(format!(
            "Compress: condition is on {:?}, which the host cannot read during \
             shape inference. Compress needs the condition's values to size its \
             output; an EP with device-resident inputs must copy it to the host \
             before Compute.",
            condition.device
        ));
    }

    let len = condition.shape.first().copied().unwrap_or(0);
    let stride = condition.strides.first().copied().unwrap_or(1);
    let base = condition.data.as_ptr::<u8>();
    if base.is_null() {
        return Err("Compress: condition has a null data pointer".into());
    }

    let mut out = Vec::new();
    for i in 0..len {
        let offset = condition.byte_offset as isize + (i as isize) * (stride as isize);
        // SAFETY: `condition` is a host-accessible Bool view of `len` elements;
        // the offset is inside it by the view's own contract, and Bool is one
        // byte so the element stride is the byte stride.
        let byte = unsafe { *base.offset(offset) };
        if byte != 0 {
            out.push(i);
        }
    }
    Ok(out)
}

/// Test-only entry point to [`infer_shapes`].
///
/// Exposed so `shape_tables_agree` in `onnx-runtime-ep-cpu-plugin` can compare
/// the compatibility fallback with the native registry and exercise the
/// production shared route. The `testutil` feature is enabled only by that
/// crate's dev-dependency, so shipped plugin artifacts expose no test-only API.
#[cfg(feature = "testutil")]
#[doc(hidden)]
pub fn infer_shapes_for_test(
    strategy: &ShapeInference,
    inputs: &[TensorView<'_>],
) -> Result<Vec<Vec<usize>>, String> {
    infer_shapes(strategy, inputs)
}

/// Exact production census used by the cross-crate anti-vacuity test.
#[cfg(feature = "testutil")]
#[doc(hidden)]
pub fn shared_native_rule_names_for_test() -> Vec<&'static str> {
    SharedNativeShapeRule::all()
        .iter()
        .map(|rule| rule.op_type())
        .collect()
}

/// Infer output shapes into reusable storage, allocating nothing on the
/// elementwise paths the dispatch grid actually measures.
///
/// Not on *every* path: the shared-native arm still receives an owned
/// `Vec<Vec<usize>>` from `infer_shared_node` and copies it in, which is
/// strictly more work than returning it would have been. That arm is here to
/// route a *declining* rule's fallback through the fast arms, not to save an
/// allocation on resolve, and it is off the measured path.
///
/// [`infer_shapes`] hands back a fresh `Vec<Vec<usize>>` for every node of
/// every `Run`. Callers only ever read it as a slice and drop it a few hundred
/// instructions later, so the container is pure overhead: measured at depth
/// 100, 277.2 Ir/node across the two allocations and their frees, plus a share
/// of the `_int_free` line that dominates the allocator profile.
///
/// Only the strategies confirmed hot in that profile are reimplemented here;
/// everything else delegates to [`infer_shapes`] verbatim and merely copies the
/// result in. Two reasons for keeping the split that narrow. The inference
/// rules are the correctness-critical part and there are forty of them, so
/// duplicating them wholesale to save an allocation on a cold path would be a
/// bad trade. And the arms that *are* duplicated are each a bounds check plus a
/// copy, small enough to audit by eye — with
/// `infer_shapes_into_matches_infer_shapes` standing behind them as a
/// differential oracle so the two paths cannot drift apart silently.
pub(super) fn infer_entry_shapes(
    entry: &CompiledKernelEntry,
    inputs: &[TensorView<'_>],
    out: &mut Vec<crate::dim_vec::DimVec<usize>>,
) -> Result<(), String> {
    use crate::dim_vec::DimVec;
    let declared_outputs = match &entry.shape_inference {
        ShapeInference::PartitionMetadata => None,
        ShapeInference::GraphMetadata { declared_outputs } => Some(declared_outputs.as_slice()),
        _ => return infer_shapes_into(&entry.shape_inference, inputs, out),
    };
    let metadata: Vec<_> = inputs
        .iter()
        .map(|input| {
            onnx_runtime_ep_api::TensorMetadata::new(input.dtype, input.shape, !input.is_absent())
        })
        .collect();
    let shapes = entry
        .kernel
        .resolve_output_shapes(&metadata)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "claimed partition kernel did not resolve output shapes".to_owned())?;
    if shapes.len() != entry.num_outputs {
        return Err(format!(
            "claimed partition resolved {} outputs, expected {}",
            shapes.len(),
            entry.num_outputs
        ));
    }
    if let Some(declared_outputs) = declared_outputs {
        validate_graph_metadata_shapes(&shapes, declared_outputs)?;
    }
    out.clear();
    out.extend(shapes.iter().map(|shape| DimVec::from_slice(shape)));
    Ok(())
}

pub(super) fn validate_graph_metadata_shapes(
    resolved: &[Vec<usize>],
    declared: &[Option<Vec<onnx_runtime_ir::Dim>>],
) -> Result<(), String> {
    let mut symbols: Vec<(onnx_runtime_ir::SymbolId, usize)> = Vec::new();
    for (slot, (shape, expected)) in resolved.iter().zip(declared).enumerate() {
        let Some(expected) = expected else {
            continue;
        };
        if shape.len() != expected.len() {
            return Err(format!(
                "graph kernel output {slot} resolved rank {} ({shape:?}), expected rank {} ({expected:?})",
                shape.len(),
                expected.len()
            ));
        }
        for (axis, (&actual, dim)) in shape.iter().zip(expected).enumerate() {
            match *dim {
                onnx_runtime_ir::Dim::Static(fixed) if actual != fixed => {
                    return Err(format!(
                        "graph kernel output {slot} axis {axis} resolved to {actual}, expected declared static extent {fixed}"
                    ));
                }
                onnx_runtime_ir::Dim::Static(_) => {}
                onnx_runtime_ir::Dim::Symbolic(sym) => {
                    if let Some((_, prior)) = symbols.iter().find(|(id, _)| *id == sym) {
                        if *prior != actual {
                            return Err(format!(
                                "graph kernel output {slot} axis {axis} resolved symbolic dim {sym:?} to {actual}, conflicting with prior extent {prior}"
                            ));
                        }
                    } else {
                        symbols.push((sym, actual));
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) fn infer_shapes_into(
    strategy: &ShapeInference,
    inputs: &[TensorView<'_>],
    out: &mut Vec<crate::dim_vec::DimVec<usize>>,
) -> Result<(), String> {
    use crate::dim_vec::DimVec;
    match strategy {
        // `Ok(vec![inputs[idx].shape.to_vec()])`, without the two allocations.
        ShapeInference::SameAsInput(idx) => {
            let idx = *idx;
            if idx >= inputs.len() {
                return Err(format!(
                    "SameAsInput({idx}): only {} inputs present",
                    inputs.len()
                ));
            }
            out.clear();
            out.push(DimVec::from_slice(inputs[idx].shape));
            Ok(())
        }

        // A single operand broadcasts against nothing, so the fold in
        // `infer_shapes` runs zero times and the answer is that operand's own
        // shape. Two or more still have to go through `broadcast_shapes`, which
        // allocates a fresh shape per step regardless of who calls it.
        ShapeInference::ElementwiseBroadcast if inputs.len() == 1 => {
            out.clear();
            out.push(DimVec::from_slice(inputs[0].shape));
            Ok(())
        }

        // Recurse rather than delegate, so a shared-native rule that declines
        // still reaches the fast arms through its own fallback.
        ShapeInference::SharedNative { node, fallback } => match infer_shared_node(node, inputs) {
            SharedShapeResult::Resolved(shapes) => {
                out.clear();
                out.extend(shapes.iter().map(|s| DimVec::from_slice(s)));
                Ok(())
            }
            SharedShapeResult::SymbolicOrUnknown | SharedShapeResult::Rejected(_) => {
                infer_shapes_into(fallback, inputs, out)
            }
        },

        other => {
            let shapes = infer_shapes(other, inputs)?;
            out.clear();
            out.extend(shapes.iter().map(|s| DimVec::from_slice(s)));
            Ok(())
        }
    }
}

/// Infer output shapes from the shape inference strategy and input views.
pub(super) fn infer_shapes(
    strategy: &ShapeInference,
    inputs: &[TensorView<'_>],
) -> Result<Vec<Vec<usize>>, String> {
    match strategy {
        ShapeInference::StaticOutputs(shapes) => Ok(shapes.clone()),
        ShapeInference::PartitionMetadata | ShapeInference::GraphMetadata { .. } => {
            Err("partition output metadata requires its kernel".into())
        }
        ShapeInference::KernelSizedOutputs => Err(
            "kernel-sized outputs must execute before allocation; infer_shapes is not applicable"
                .into(),
        ),
        ShapeInference::NativeRegistry {
            node,
            shape_operands,
        } => match infer_native_node(node, inputs, |i| shape_operands.contains(&i)) {
            SharedShapeResult::Resolved(shapes) => Ok(shapes),
            SharedShapeResult::Rejected(reason) => Err(reason),
            SharedShapeResult::SymbolicOrUnknown => Err(format!(
                "{}: output shape is unresolved; provide concrete input shapes and host-accessible shape operands",
                node.op_type
            )),
        },
        ShapeInference::SharedNative { node, fallback } => match infer_shared_node(node, inputs) {
            SharedShapeResult::Resolved(shapes) => Ok(shapes),
            // Preserve the plugin's established permissiveness. In particular,
            // native validation can reject malformed companion operands that a
            // shape-only plugin rule historically ignored.
            SharedShapeResult::SymbolicOrUnknown | SharedShapeResult::Rejected(_) => {
                infer_shapes(fallback, inputs)
            }
        },
        ShapeInference::ElementwiseBroadcast => {
            if inputs.is_empty() {
                return Err("ElementwiseBroadcast: no inputs".into());
            }
            let mut shape = inputs[0].shape.to_vec();
            for inp in &inputs[1..] {
                shape = onnx_runtime_ir::broadcast_shapes(&shape, inp.shape)
                    .map_err(|e| format!("broadcast failed: {e}"))?;
            }
            Ok(vec![shape])
        }

        ShapeInference::SameAsInput(idx) => {
            let idx = *idx;
            if idx >= inputs.len() {
                return Err(format!(
                    "SameAsInput({idx}): only {} inputs present",
                    inputs.len()
                ));
            }
            Ok(vec![inputs[idx].shape.to_vec()])
        }

        ShapeInference::DsaIndexSelect { top_k } => {
            if inputs.len() != 4 {
                return Err(format!(
                    "DsaIndexSelect: expected 4 inputs, got {}",
                    inputs.len()
                ));
            }
            for (index, input) in inputs.iter().take(3).enumerate() {
                if !matches!(
                    input.dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ) {
                    return Err(format!(
                        "DsaIndexSelect: input {index} must be Float32, Float16, or BFloat16"
                    ));
                }
            }
            if inputs[1].dtype != inputs[0].dtype || inputs[2].dtype != inputs[0].dtype {
                return Err("DsaIndexSelect: query, key, and weights dtypes must match".into());
            }
            if inputs[3].dtype != DataType::Float32 {
                return Err("DsaIndexSelect: attention_bias must be Float32".into());
            }

            let query = inputs[0].shape;
            let key = inputs[1].shape;
            let weights = inputs[2].shape;
            let bias = inputs[3].shape;
            if query.len() != 4 || key.len() != 3 || weights.len() != 3 || bias.len() != 4 {
                return Err(
                    "DsaIndexSelect: input ranks must be query=4, key=3, weights=3, bias=4".into(),
                );
            }
            if query[0] != key[0]
                || query[0] != weights[0]
                || query[0] != bias[0]
                || query[1] != weights[1]
                || query[2] != weights[2]
                || query[3] != key[2]
                || query[1] != bias[2]
                || key[1] != bias[3]
            {
                return Err("DsaIndexSelect: input dimensions are inconsistent".into());
            }
            if bias[1] != 1 {
                return Err(
                    "DsaIndexSelect: attention_bias head-broadcast dimension must be 1".into(),
                );
            }
            Ok(vec![vec![query[0], 1, query[1], *top_k]])
        }

        ShapeInference::CausalConvWithState { present } => {
            if inputs.len() < 2 {
                return Err(format!(
                    "CausalConvWithState: needs input and weight, got {} inputs",
                    inputs.len()
                ));
            }
            let input = inputs[0].shape;
            let weight = inputs[1].shape;
            if input.len() != 3 {
                return Err(format!(
                    "CausalConvWithState: input must be rank 3 (batch, channels, length), got {input:?}"
                ));
            }
            if weight.len() != 3 {
                return Err(format!(
                    "CausalConvWithState: weight must be rank 3 (channels, 1, k), got {weight:?}"
                ));
            }
            // The carry holds the last k-1 positions, so a degenerate k == 0
            // would underflow rather than merely producing an odd shape.
            let carry = weight[2]
                .checked_sub(1)
                .ok_or_else(|| "CausalConvWithState: kernel width must be non-zero".to_string())?;
            let mut outputs = vec![input.to_vec()];
            if *present {
                outputs.push(vec![input[0], input[1], carry]);
            }
            Ok(outputs)
        }

        ShapeInference::SameAsInputMultiOutput { idx, count } => {
            let idx = *idx;
            if idx >= inputs.len() {
                return Err(format!(
                    "SameAsInputMultiOutput({idx}): only {} inputs present",
                    inputs.len()
                ));
            }
            let shape = inputs[idx].shape.to_vec();
            Ok(vec![shape; *count])
        }

        ShapeInference::LayerNorm {
            raw_axis,
            num_outputs,
            full_shape_outputs,
        } => {
            if inputs.is_empty() {
                return Err("LayerNorm: no inputs".into());
            }
            let full_shape = inputs[0].shape.to_vec();
            let rank = full_shape.len() as i64;
            // Resolve raw axis against runtime rank.
            let resolved = if *raw_axis < 0 {
                *raw_axis + rank
            } else {
                *raw_axis
            };
            if resolved < 0 || resolved >= rank {
                return Err(format!(
                    "LayerNorm: axis {raw_axis} out of range for rank {rank}",
                ));
            }
            let axis = resolved as usize;
            // Reduced shape: dims before `axis` are kept, dims from `axis`
            // onward become 1 (keepdims reduction over the normalised axes).
            let mut reduced_shape = full_shape.clone();
            for d in reduced_shape[axis..].iter_mut() {
                *d = 1;
            }
            let mut out = Vec::with_capacity(*num_outputs);
            for i in 0..*num_outputs {
                if i == 0 || full_shape_outputs.contains(&i) {
                    out.push(full_shape.clone());
                } else {
                    out.push(reduced_shape.clone());
                }
            }
            Ok(out)
        }

        ShapeInference::MatMulInteger => {
            let [left, right, ..] = inputs else {
                return Err("MatMulInteger: requires two matrix operands".into());
            };
            let geometry = onnx_runtime_ir::matmul::Geometry::new(left.shape, right.shape)?;
            Ok(vec![geometry.output_shape()])
        }

        ShapeInference::MatMul => {
            if inputs.len() < 2 {
                return Err(format!("MatMul: expected ≥2 inputs, got {}", inputs.len()));
            }
            let a = inputs[0].shape;
            let b = inputs[1].shape;
            let shape = matmul_output_shape(a, b)?;
            Ok(vec![shape])
        }

        ShapeInference::MatMulNBits { n } => {
            let a = inputs
                .first()
                .ok_or_else(|| "MatMulNBits: expected >=1 input, got 0".to_string())?
                .shape;
            if a.is_empty() {
                return Err("MatMulNBits: activation must have rank >= 1".to_string());
            }
            let mut shape = a.to_vec();
            *shape.last_mut().expect("rank checked above") = *n;
            Ok(vec![shape])
        }

        ShapeInference::QLinearMatMul => {
            if inputs.len() < 4 {
                return Err(format!(
                    "QLinearMatMul: expected >=4 inputs (a, a_scale, a_zero_point, b), got {}",
                    inputs.len()
                ));
            }
            let geometry =
                onnx_runtime_ir::matmul::Geometry::new(inputs[0].shape, inputs[3].shape)?;
            Ok(vec![geometry.output_shape()])
        }

        ShapeInference::Gemm {
            trans_a,
            trans_b,
            nd,
        } => {
            if inputs.len() < 2 {
                return Err(format!("Gemm: expected ≥2 inputs, got {}", inputs.len()));
            }
            let a = inputs[0].shape;
            let b = inputs[1].shape;
            use onnx_runtime_ir::gemm::{GemmGeometry, validate_bias};
            let g = GemmGeometry::new(a, b, *trans_a, *trans_b, *nd)?;
            let y: Vec<_> = g.axes.output_dims(a, b).copied().collect();
            if let Some(c) = inputs.get(2).filter(|v| !v.is_absent()) {
                validate_bias(c.shape, &y)?;
            }
            Ok(vec![y])
        }

        ShapeInference::Concat { axis } => {
            if inputs.is_empty() {
                return Err("Concat: no inputs".into());
            }
            let rank = inputs[0].shape.len();
            let ax = normalise_axis(*axis, rank)?;
            let mut out = inputs[0].shape.to_vec();
            for inp in &inputs[1..] {
                out[ax] += inp.shape[ax];
            }
            Ok(vec![out])
        }

        ShapeInference::Transpose { perm } => {
            if inputs.is_empty() {
                return Err("Transpose: no inputs".into());
            }
            let rank = inputs[0].shape.len();
            let out: Vec<usize> = if let Some(p) = perm {
                if p.len() != rank {
                    return Err(format!(
                        "Transpose: perm length {} != rank {}",
                        p.len(),
                        rank
                    ));
                }
                p.iter().map(|&i| inputs[0].shape[i]).collect()
            } else {
                inputs[0].shape.iter().rev().copied().collect()
            };
            Ok(vec![out])
        }

        ShapeInference::Gather { axis } => {
            if inputs.len() < 2 {
                return Err(format!("Gather: expected ≥2 inputs, got {}", inputs.len()));
            }
            let data = inputs[0].shape;
            let indices = inputs[1].shape;
            let rank = data.len();
            let ax = normalise_axis(*axis, rank)?;
            let mut out: Vec<usize> = data[..ax].to_vec();
            out.extend_from_slice(indices);
            out.extend_from_slice(&data[ax + 1..]);
            Ok(vec![out])
        }

        ShapeInference::GatherND { batch_dims } => {
            if inputs.len() < 2 {
                return Err(format!(
                    "GatherND: expected ≥2 inputs, got {}",
                    inputs.len()
                ));
            }
            let data = inputs[0].shape;
            let indices = inputs[1].shape;
            let b = *batch_dims;
            if indices.is_empty() {
                return Err("GatherND: indices must have rank ≥1".into());
            }
            let (&k, index_prefix) = indices.split_last().unwrap();
            let end = b
                .checked_add(k)
                .ok_or("GatherND: batch_dims and tuple width overflow")?;
            if b > index_prefix.len() || end > data.len() {
                return Err(format!(
                    "GatherND: batch_dims {b} and tuple width {k} are incompatible with data shape {data:?} and indices shape {indices:?}"
                ));
            }
            if data[..b] != index_prefix[..b] {
                return Err(
                    "GatherND: data and indices leading batch dimensions must match".into(),
                );
            }
            let mut out = index_prefix.to_vec();
            out.extend_from_slice(&data[end..]);
            Ok(vec![out])
        }

        ShapeInference::GatherBlockQuantized => {
            // Treat as GatherND(batch_dims=0) for shape purposes.
            if inputs.len() < 2 {
                return Err(format!(
                    "GatherBlockQuantized: expected ≥2 inputs, got {}",
                    inputs.len()
                ));
            }
            let data = inputs[0].shape;
            let indices = inputs[1].shape;
            if indices.is_empty() {
                return Err("GatherBlockQuantized: indices must have rank ≥1".into());
            }
            let k = *indices.last().unwrap();
            if k > data.len() {
                return Err(format!(
                    "GatherBlockQuantized: k ({k}) > data rank ({})",
                    data.len()
                ));
            }
            let mut out: Vec<usize> = indices[..indices.len() - 1].to_vec();
            out.extend_from_slice(&data[k..]);
            Ok(vec![out])
        }

        ShapeInference::ShapeOp { start, end } => {
            if inputs.is_empty() {
                return Err("Shape: no inputs".into());
            }
            let rank = inputs[0].shape.len() as i64;
            let s = normalise_axis(*start, inputs[0].shape.len()).unwrap_or(0);
            let e = if let Some(end_val) = end {
                if *end_val < 0 {
                    (rank + end_val).max(0) as usize
                } else {
                    (*end_val as usize).min(inputs[0].shape.len())
                }
            } else {
                inputs[0].shape.len()
            };
            let len = e.saturating_sub(s);
            Ok(vec![vec![len]])
        }

        ShapeInference::SpaceDepth(spec) => {
            let [input] = inputs else {
                return Err("space/depth permutation requires one input".into());
            };
            Ok(vec![spec.output_shape(input.shape)?.to_vec()])
        }

        ShapeInference::Flatten { axis } => {
            let [input] = inputs else {
                return Err("Flatten: expected one input".into());
            };
            let rank =
                i64::try_from(input.shape.len()).map_err(|_| "Flatten: input rank is too large")?;
            let axis = if *axis < 0 { axis + rank } else { *axis };
            let split = usize::try_from(axis).ok();
            let (before, after) = split
                .and_then(|axis| input.shape.split_at_checked(axis))
                .ok_or_else(|| format!("Flatten: axis must be within [-{rank}, {rank}]"))?;
            let product = |dims: &[usize]| {
                dims.iter()
                    .try_fold(1usize, |total, &dim| total.checked_mul(dim))
                    .ok_or("Flatten: output extent overflows usize")
            };
            Ok(vec![vec![product(before)?, product(after)?]])
        }

        ShapeInference::Squeeze { axes } => {
            if inputs.is_empty() {
                return Err("Squeeze: no inputs".into());
            }
            Ok(vec![squeeze_axes_shape(inputs[0].shape, axes)?])
        }

        ShapeInference::SqueezeAllUnitDims => {
            if inputs.is_empty() {
                return Err("Squeeze: no inputs".into());
            }
            Ok(vec![
                inputs[0]
                    .shape
                    .iter()
                    .filter(|&&dim| dim != 1)
                    .copied()
                    .collect(),
            ])
        }

        ShapeInference::SqueezeFromInput => {
            if inputs.len() < 2 || inputs[1].is_absent() {
                return Err(
                    "Squeeze: axes input is present in the graph but absent at Compute".into(),
                );
            }
            let axes = unsafe { read_i64_tensor(&inputs[1]) }?;
            Ok(vec![squeeze_axes_shape(inputs[0].shape, &axes)?])
        }

        ShapeInference::Unsqueeze { axes } => {
            if inputs.is_empty() {
                return Err("Unsqueeze: no inputs".into());
            }
            let in_rank = inputs[0].shape.len();
            let out_rank = in_rank + axes.len();
            // Normalise axes with respect to output rank.
            let mut norm_axes: Vec<usize> = axes
                .iter()
                .map(|&a| {
                    let ax = if a < 0 {
                        (out_rank as i64 + a) as usize
                    } else {
                        a as usize
                    };
                    if ax >= out_rank {
                        Err(format!(
                            "Unsqueeze: axis {a} out of range for output rank {out_rank}"
                        ))
                    } else {
                        Ok(ax)
                    }
                })
                .collect::<Result<_, _>>()?;
            norm_axes.sort_unstable();

            let mut out = vec![1usize; out_rank];
            let mut src = 0;
            let mut ax_iter = norm_axes.iter().peekable();
            for (i, slot) in out.iter_mut().enumerate() {
                if ax_iter.peek() == Some(&&i) {
                    ax_iter.next();
                    // slot stays 1
                } else {
                    *slot = inputs[0].shape[src];
                    src += 1;
                }
            }
            Ok(vec![out])
        }

        ShapeInference::ReshapeData { allowzero } => {
            if inputs.len() < 2 {
                return Err(format!("Reshape: expected 2 inputs, got {}", inputs.len()));
            }
            let data_shape = inputs[0].shape;
            // Read the shape tensor from input[1].
            let shape_vals = unsafe { read_i64_tensor(&inputs[1]) }?;
            let in_numel: usize = data_shape.iter().product();

            let mut out: Vec<usize> = Vec::with_capacity(shape_vals.len());
            let mut infer_idx: Option<usize> = None;
            let mut known_prod: usize = 1;

            for (i, &v) in shape_vals.iter().enumerate() {
                match v {
                    0 if !allowzero => {
                        // Copy from input shape at same index.
                        let d = data_shape.get(i).copied().ok_or_else(|| {
                            format!(
                                "Reshape: dim 0 at index {i} but input rank is {}",
                                data_shape.len()
                            )
                        })?;
                        out.push(d);
                        known_prod *= d;
                    }
                    0 => {
                        // allowzero == true: preserve literal 0 dimension.
                        out.push(0);
                        known_prod = 0;
                    }
                    -1 => {
                        if infer_idx.is_some() {
                            return Err("Reshape: only one -1 dimension allowed".into());
                        }
                        infer_idx = Some(i);
                        out.push(0); // placeholder
                    }
                    d if d > 0 => {
                        let d = d as usize;
                        out.push(d);
                        known_prod *= d;
                    }
                    _ => {
                        return Err(format!("Reshape: invalid shape value {v}"));
                    }
                }
            }

            if let Some(idx) = infer_idx {
                if known_prod == 0 {
                    return Err("Reshape: cannot infer -1 dimension when known product is 0".into());
                }
                if !in_numel.is_multiple_of(known_prod) {
                    return Err(format!(
                        "Reshape: cannot infer -1: {in_numel} elements not divisible by {known_prod}"
                    ));
                }
                out[idx] = in_numel / known_prod;
            }
            Ok(vec![out])
        }

        ShapeInference::Pad(spec) => {
            let input = inputs.first().ok_or("Pad requires data")?;
            let pads = if spec.pads.is_none() {
                Some(read_i64_vec(
                    inputs.get(1).ok_or("Pad pads input is missing")?,
                    "Pad pads",
                )?)
            } else {
                None
            };
            let axes = if spec.axes_input {
                Some(read_i64_vec(
                    inputs.get(3).ok_or("Pad axes input is missing")?,
                    "Pad axes",
                )?)
            } else {
                None
            };
            Ok(vec![
                spec.plan(input.shape, pads.as_deref(), axes.as_deref())?
                    .into_iter()
                    .map(|axis| axis.output)
                    .collect(),
            ])
        }

        ShapeInference::Split(spec) => {
            use onnx_runtime_ir::split::Parts;
            let input = inputs.first().ok_or("Split requires data")?;
            let runtime = if matches!(spec.parts, Parts::Input) {
                let sizes = inputs.get(1).ok_or("Split sizes input is missing")?;
                Some(read_i64_vec(sizes, "Split sizes")?)
            } else {
                None
            };
            let (axis, sizes) = spec.plan(input.shape, runtime.as_deref())?;
            Ok(sizes
                .into_iter()
                .map(|size| {
                    let mut shape = input.shape.to_vec();
                    shape[axis] = size;
                    shape
                })
                .collect())
        }

        ShapeInference::SliceData => {
            let [data, starts, ends, optional @ ..] = inputs else {
                return Err("Slice: expected data, starts, and ends".into());
            };
            let starts = unsafe { read_i64_tensor(starts) }?;
            let ends = unsafe { read_i64_tensor(ends) }?;
            let read_optional = |index: usize| {
                optional
                    .get(index)
                    .filter(|value| !value.is_absent() && !value.data.is_null())
                    .map(|value| unsafe { read_i64_tensor(value) })
                    .transpose()
            };
            let axes = read_optional(0)?;
            let steps = read_optional(1)?;
            let (axes, steps) = onnx_runtime_ep_api::slice::slice_axes_steps(
                starts.len(),
                axes.as_deref(),
                steps.as_deref(),
            );
            let plan =
                onnx_runtime_ep_api::slice::slice_plan(data.shape, &starts, &ends, &axes, &steps)
                    .map_err(|error| error.to_string())?;
            Ok(vec![plan.into_iter().map(|axis| axis.count).collect()])
        }

        ShapeInference::WindowPool(spec) => {
            let [input] = inputs else {
                return Err("Pool requires one input".into());
            };
            Ok(vec![spec.output_shape(input.shape)?.to_vec()])
        }

        ShapeInference::GlobalPool => {
            let [input] = inputs else {
                return Err("Global pooling requires one input".into());
            };
            if input.shape.len() < 3 {
                return Err(format!(
                    "Global pooling requires [N, C, spatial...] input, got {:?}",
                    input.shape
                ));
            }
            let mut output = input.shape.to_vec();
            output[2..].fill(1);
            Ok(vec![output])
        }

        ShapeInference::DynamicQuantizeLinear => {
            let [input] = inputs else {
                return Err("DynamicQuantizeLinear: expected one input".into());
            };
            Ok(vec![input.shape.to_vec(), vec![], vec![]])
        }

        ShapeInference::TopK { axis, legacy_k } => {
            let (data, requested) = match (legacy_k, inputs) {
                (Some(k), [data]) => (data, *k),
                (None, [data, k]) => {
                    if k.dtype != DataType::Int64 || k.shape != [1] {
                        return Err("TopK: K must be a one-element INT64 vector".into());
                    }
                    (data, read_scalar_i64(k, "TopK K")?)
                }
                _ => {
                    return Err(
                        "TopK: provide data and K input, or data with a legacy K attribute".into(),
                    );
                }
            };
            let axis = normalize_axis(*axis, data.shape.len(), "TopK axis")?;
            let extent = data.shape[axis];
            let k = usize::try_from(requested)
                .ok()
                .filter(|&k| (0..=extent).contains(&k))
                .ok_or_else(|| format!("TopK: K must be in 0..={extent}, got {requested}"))?;
            let mut shape = data.shape.to_vec();
            shape[axis] = k;
            Ok(vec![shape.clone(), shape])
        }

        ShapeInference::Reduction {
            keepdims,
            axes,
            noop_with_empty_axes,
        } => {
            if inputs.is_empty() {
                return Err("Reduction: no inputs".into());
            }
            let shape = inputs[0].shape;
            Ok(vec![reduce_shape(
                shape,
                axes.as_deref(),
                *keepdims,
                *noop_with_empty_axes,
            )?])
        }

        ShapeInference::ReductionFromInput {
            keepdims,
            noop_with_empty_axes,
        } => {
            if inputs.is_empty() {
                return Err("ReductionFromInput: no inputs".into());
            }
            let shape = inputs[0].shape;
            let axes_opt: Option<Vec<i64>> = if inputs.len() > 1 && !inputs[1].data.is_null() {
                Some(unsafe { read_i64_tensor(&inputs[1]) }?)
            } else {
                None
            };
            Ok(vec![reduce_shape(
                shape,
                axes_opt.as_deref(),
                *keepdims,
                *noop_with_empty_axes,
            )?])
        }

        ShapeInference::ConvTranspose(spec) => {
            let [data, weights, ..] = inputs else {
                return Err("ConvTranspose requires data and weights".into());
            };
            Ok(vec![spec.output_shape(data.shape, weights.shape)?.to_vec()])
        }

        ShapeInference::Conv {
            out_channels,
            per_axis,
        } => {
            if inputs.is_empty() {
                return Err("Conv: no inputs".into());
            }
            let in_shape = inputs[0].shape;
            if in_shape.len() < 2 {
                return Err("Conv: input must have rank ≥2".into());
            }
            let n = in_shape[0];
            let spatial: Vec<usize> = in_shape[2..]
                .iter()
                .zip(per_axis)
                .map(|(&dim, ax)| {
                    let eff = ax.dilation * (ax.kernel - 1) + 1;
                    let padded = dim + ax.pad_before + ax.pad_after;
                    if padded < eff {
                        0
                    } else {
                        (padded - eff) / ax.stride + 1
                    }
                })
                .collect();
            let mut out = vec![n, *out_channels];
            out.extend(spatial);
            Ok(vec![out])
        }

        ShapeInference::GroupQueryAttention {
            num_heads,
            kv_num_heads,
        } => {
            let [query, key, _, past, _, _, total, ..] = inputs else {
                return Err("GroupQueryAttention: expected Q, K, V, past K/V, sequence lengths and total length".into());
            };
            let [batch, sequence, hidden] = query.shape else {
                return Err("GroupQueryAttention: query must be rank three".into());
            };
            let packed = key.is_absent();
            let packed_heads = if packed {
                kv_num_heads
                    .checked_mul(2)
                    .and_then(|heads| heads.checked_add(*num_heads))
                    .ok_or("GroupQueryAttention: packed head count exceeds index capacity")?
            } else {
                *num_heads
            };
            if packed_heads == 0 || !hidden.is_multiple_of(packed_heads) {
                return Err(format!(
                    "GroupQueryAttention: hidden width {hidden} is incompatible with head count {packed_heads}"
                ));
            }
            let depth = hidden / packed_heads;
            let output_width = num_heads
                .checked_mul(depth)
                .ok_or("GroupQueryAttention: output width exceeds index capacity")?;
            if !matches!(total.shape, [] | [1]) {
                return Err("GroupQueryAttention: total_sequence_length must be a scalar".into());
            }
            let value = read_scalar_i64(total, "GroupQueryAttention total_sequence_length")?;
            let total = usize::try_from(value).map_err(|_| {
                format!(
                    "GroupQueryAttention: total_sequence_length must be nonnegative, got {value}"
                )
            })?;
            let past_capacity = past.shape.get(2).copied().unwrap_or(0);
            let present = vec![*batch, *kv_num_heads, past_capacity.max(total), depth];
            Ok(vec![
                vec![*batch, *sequence, output_width],
                present.clone(),
                present,
            ])
        }

        ShapeInference::RotaryEmbedding => {
            if inputs.is_empty() {
                return Err("RotaryEmbedding: no inputs".into());
            }
            Ok(vec![inputs[0].shape.to_vec()])
        }

        ShapeInference::MsftAttention {
            v_hidden,
            num_heads,
            num_outputs,
        } => {
            // input(0):   [B, S, input_hidden]   (unprojected activation)
            // input(1):   [input_hidden, q_hidden + k_hidden + v_hidden]
            // output(0):  [B, S, v_hidden]
            // output(1):  present [2, B, num_heads, P + S, head_size]
            if inputs.len() < 2 {
                return Err("Attention: expected at least input and weights".into());
            }
            let x = inputs[0].shape;
            if x.len() != 3 {
                return Err(format!("Attention: input rank must be 3, got {}", x.len()));
            }
            let weights = inputs[1].shape;
            if weights.len() != 2 {
                return Err(format!(
                    "Attention: weights rank must be 2, got {}",
                    weights.len()
                ));
            }
            // Without `qkv_hidden_sizes` the projection is split three ways, so
            // an indivisible width is a malformed node rather than something to
            // round.
            let v = match v_hidden {
                Some(v) => *v,
                None => {
                    if !weights[1].is_multiple_of(3) {
                        return Err(format!(
                            "Attention: weights dim1 {} is not divisible by 3 and \
                             qkv_hidden_sizes is absent",
                            weights[1]
                        ));
                    }
                    weights[1] / 3
                }
            };
            let mut outputs = vec![vec![x[0], x[1], v]];

            if *num_outputs > 1 {
                if *num_heads == 0 {
                    return Err(
                        "Attention: num_heads is required to shape the present output".into(),
                    );
                }
                if !v.is_multiple_of(*num_heads) {
                    return Err(format!(
                        "Attention: v_hidden {v} is not divisible by num_heads {num_heads}"
                    ));
                }
                let head_size = v / num_heads;
                // `past` is input(4): [2, B, num_heads, past_seq, head_size].
                let past_seq = inputs
                    .get(4)
                    .map(|p| if p.shape.len() >= 5 { p.shape[3] } else { 0 })
                    .unwrap_or(0);
                let present = vec![2, x[0], *num_heads, past_seq + x[1], head_size];
                for _ in 1..*num_outputs {
                    outputs.push(present.clone());
                }
            }
            Ok(outputs)
        }

        ShapeInference::AttentionStd {
            q_num_heads,
            kv_num_heads,
            num_outputs,
        } => {
            // Inputs: Q(0), K(1), V(2), attn_mask(3), past_key(4),
            // past_value(5), nonpad_kv_seqlen(6). Q/K/V are rank-3
            // (batch, seq, hidden) or rank-4 (batch, heads, seq, head_size).
            if inputs.len() < 3 {
                return Err("Attention: expected at least Q, K, V inputs".into());
            }
            let q = inputs[0].shape;
            let v = inputs[2].shape;
            if q.len() < 2 {
                return Err("Attention: query rank must be ≥3 or 4".into());
            }

            // Resolve (batch, q_heads, q_seq, qk_head_size) from Q and
            // (kv_heads, kv_seq, v_head_size) from V, for both layouts.
            let (batch, q_heads, q_seq, qk_head_size, is_3d) = match q.len() {
                4 => (q[0], q[1], q[2], q[3], false),
                3 => {
                    if *q_num_heads == 0 {
                        return Err("Attention: rank-3 query requires q_num_heads".into());
                    }
                    let hidden = q[2];
                    (
                        q[0],
                        *q_num_heads,
                        q[1],
                        hidden / (*q_num_heads).max(1),
                        true,
                    )
                }
                other => {
                    return Err(format!("Attention: query must be rank 3 or 4, got {other}"));
                }
            };
            let (kv_heads, kv_seq, v_head_size) = match v.len() {
                4 => (v[1], v[2], v[3]),
                3 => {
                    let kvh = if *kv_num_heads > 0 {
                        *kv_num_heads
                    } else {
                        *q_num_heads
                    };
                    if kvh == 0 {
                        return Err("Attention: rank-3 value requires kv_num_heads".into());
                    }
                    (kvh, v[1], v[2] / kvh.max(1))
                }
                other => {
                    return Err(format!("Attention: value must be rank 3 or 4, got {other}"));
                }
            };

            // Y follows Q's layout, carrying the value head size.
            let y = if is_3d {
                vec![batch, q_seq, q_heads.saturating_mul(v_head_size)]
            } else {
                vec![batch, q_heads, q_seq, v_head_size]
            };

            let mut outputs = vec![y];
            if *num_outputs > 1 {
                // present_key/present_value are always rank-4
                // (batch, kv_heads, total_seq, head_size). total_seq folds in
                // any past_key length (input 4).
                let past_seq = inputs
                    .get(4)
                    .map(|p| if p.shape.len() >= 3 { p.shape[2] } else { 0 })
                    .unwrap_or(0);
                let total_seq = past_seq.saturating_add(kv_seq);
                let present_key = vec![batch, kv_heads, total_seq, qk_head_size];
                let present_value = vec![batch, kv_heads, total_seq, v_head_size];
                // Slot order: Y, present_key, present_value, qk_matmul_output.
                if *num_outputs > 1 {
                    outputs.push(present_key);
                }
                if *num_outputs > 2 {
                    outputs.push(present_value);
                }
                if *num_outputs > 3 {
                    // qk_matmul_output: (batch, q_heads, q_seq, total_seq).
                    outputs.push(vec![batch, q_heads, q_seq, total_seq]);
                }
            }
            Ok(outputs)
        }

        ShapeInference::ConstantOfShape => {
            if inputs.is_empty() {
                return Err("ConstantOfShape: expected 1 input".into());
            }
            let dims = read_i64_vec(&inputs[0], "ConstantOfShape shape")?;
            let mut shape = Vec::with_capacity(dims.len());
            for d in dims {
                shape.push(usize::try_from(d).map_err(|_| {
                    format!("ConstantOfShape: dimension must be non-negative, got {d}")
                })?);
            }
            Ok(vec![shape])
        }

        ShapeInference::Expand => {
            if inputs.len() < 2 {
                return Err(format!(
                    "Expand: expected 2 inputs (data, shape), got {}",
                    inputs.len()
                ));
            }
            let target = read_i64_vec(&inputs[1], "Expand shape")?;
            let mut want = Vec::with_capacity(target.len());
            for d in target {
                want.push(usize::try_from(d).map_err(|_| {
                    format!("Expand: target dimension must be non-negative, got {d}")
                })?);
            }
            // Bidirectional, not "take the target": ONNX broadcasts the input's
            // shape against `shape`, so a target of [1] against data [3] yields
            // [3], and a target longer than the input extends the rank.
            let shape = onnx_runtime_ir::broadcast_shapes(inputs[0].shape, &want)
                .map_err(|e| format!("Expand: broadcast failed: {e}"))?;
            Ok(vec![shape])
        }

        ShapeInference::Tile => {
            if inputs.len() < 2 {
                return Err(format!(
                    "Tile: expected 2 inputs (data, repeats), got {}",
                    inputs.len()
                ));
            }
            let repeats = read_i64_vec(&inputs[1], "Tile repeats")?;
            if repeats.len() != inputs[0].shape.len() {
                return Err(format!(
                    "Tile: repeats has {} entries but the input has rank {}",
                    repeats.len(),
                    inputs[0].shape.len()
                ));
            }
            let mut shape = Vec::with_capacity(repeats.len());
            for (d, r) in inputs[0].shape.iter().zip(repeats) {
                let r = usize::try_from(r)
                    .map_err(|_| format!("Tile: repeats must be non-negative, got {r}"))?;
                shape.push(d * r);
            }
            Ok(vec![shape])
        }

        ShapeInference::Window => {
            if inputs.is_empty() {
                return Err("Window: expected 1 input (size)".into());
            }
            if !inputs[0].shape.is_empty() {
                return Err(format!(
                    "Window: size input must be a 0-D scalar, got shape {:?}",
                    inputs[0].shape
                ));
            }
            let n = read_scalar_i64(&inputs[0], "Window size")?;
            let n = usize::try_from(n)
                .map_err(|_| format!("Window: size must be non-negative, got {n}"))?;
            Ok(vec![vec![n]])
        }

        ShapeInference::Dft {
            inverse,
            onesided,
            axis_attr,
            default_axis,
        } => {
            if inputs.is_empty() {
                return Err("DFT: expected at least 1 input".into());
            }
            let input = &inputs[0];
            let rank = input.shape.len();
            if rank < 2 {
                return Err(format!(
                    "DFT: input must have rank >= 2 (signal axis plus complex \
                     component dim), got {rank}"
                ));
            }
            let last = rank - 1;
            let complex_dim = input.shape[last];
            if complex_dim != 1 && complex_dim != 2 {
                return Err(format!(
                    "DFT: last dimension must be 1 (real) or 2 (complex), got {complex_dim}"
                ));
            }

            let mode = onnx_runtime_ir::dft::DftMode::from_flags(*inverse, *onesided);
            mode.validate_components(complex_dim)?;
            // opset 20 moves `axis` into input 2; before that it is an
            // attribute defaulting to -2.
            let axis_raw = match inputs.get(2) {
                Some(t) if !t.is_absent() && t.shape.iter().product::<usize>() > 0 => {
                    read_scalar_i64(t, "DFT axis")?
                }
                _ => axis_attr.unwrap_or(*default_axis),
            };
            let axis = normalize_axis(axis_raw, rank, "DFT axis")?;
            if axis == last {
                return Err(
                    "DFT: the signal axis cannot be the complex component dimension".into(),
                );
            }

            let signal_len = match inputs.get(1) {
                Some(t) if !t.is_absent() => {
                    let n = read_scalar_i64(t, "DFT dft_length")?;
                    let n = usize::try_from(n)
                        .map_err(|_| format!("DFT: dft_length must be positive, got {n}"))?;
                    onnx_runtime_ir::dft::DftMode::validate_length(n)?;
                    n
                }
                _ => mode.default_length(input.shape[axis])?,
            };
            let mut shape = input.shape.to_vec();
            shape[axis] = mode.output_length(signal_len);
            shape[last] = mode.output_components();
            Ok(vec![shape])
        }

        ShapeInference::Compress { axis } => {
            // The only rule here that reads input *values* rather than shapes.
            // `Compress` selects the entries where `condition` is true, so the
            // output extent is a popcount and is unknowable until Compute —
            // which is precisely when this runs.
            if inputs.len() < 2 {
                return Err(format!(
                    "Compress: expected 2 inputs (data, condition), got {}",
                    inputs.len()
                ));
            }
            let data = &inputs[0];
            let condition = &inputs[1];
            if condition.shape.len() != 1 {
                return Err(format!(
                    "Compress: condition must be 1-D, got rank {}",
                    condition.shape.len()
                ));
            }

            // Mirror the kernel: with no axis the input is flattened first.
            let (mut shape, axis_idx) = match axis {
                Some(a) => {
                    let rank = data.shape.len() as i64;
                    let a = if *a < 0 { a + rank } else { *a };
                    if a < 0 || a >= rank {
                        return Err(format!("Compress: axis {a} out of range for rank {rank}"));
                    }
                    (data.shape.to_vec(), a as usize)
                }
                None => (vec![data.shape.iter().product::<usize>()], 0),
            };

            // `condition` may be shorter or longer than the axis; the spec
            // selects over the overlap, which is what the kernel does too.
            let axis_len = shape[axis_idx];
            let selected = count_true(condition)?
                .into_iter()
                .filter(|&i| i < axis_len)
                .count();
            shape[axis_idx] = selected;
            Ok(vec![shape])
        }

        ShapeInference::Declined {
            op_type,
            domain,
            reason,
        } => Err(match reason {
            DeclineReason::Unmodelled => format!(
                "Op '{op_type}' (domain '{domain}') has no shape-inference rule at all. \
                 If a kernel is registered for it, that registration is incomplete and the \
                 kernel is never dispatched to. Add a variant to ShapeInference, resolve it \
                 in ShapeInference::for_node, and handle it in infer_shapes. A data-dependent \
                 extent is expressed as `None` for that dimension."
            ),
            DeclineReason::NodeNotShapeable(why) => format!(
                "Op '{op_type}' (domain '{domain}') is modelled, but this node cannot be \
                 shaped: {why}. The claim was dropped deliberately; this is the shape table \
                 working as intended, not a missing rule."
            ),
        }),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Shape-inference helpers
// ──────────────────────────────────────────────────────────────────────────────

/// Normalise a possibly-negative axis index relative to `rank`.
pub(super) fn normalise_axis(axis: i64, rank: usize) -> Result<usize, String> {
    let rank_i = rank as i64;
    let a = if axis < 0 { rank_i + axis } else { axis };
    if a < 0 || a >= rank_i {
        Err(format!("axis {axis} out of range for rank {rank}"))
    } else {
        Ok(a as usize)
    }
}

/// Output shape for a MatMul-family op.
pub(super) fn matmul_output_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    match (a.len(), b.len()) {
        (0, _) | (_, 0) => Err("MatMul: 0-D inputs are not supported".into()),
        (1, 1) => {
            // dot product → scalar
            Ok(vec![])
        }
        (1, 2) => {
            // [K] × [K, N] → [N]
            Ok(vec![b[1]])
        }
        (2, 1) => {
            // [M, K] × [K] → [M]
            Ok(vec![a[0]])
        }
        (ra, rb) => {
            // Batch MatMul: broadcast all but last two dims.
            let batch_a = &a[..ra - 2];
            let batch_b = &b[..rb - 2];
            let m = a[ra - 2];
            let n = b[rb - 1];
            // Broadcast batch dims.
            let max_batch = batch_a.len().max(batch_b.len());
            let a_padded = std::iter::repeat_n(1usize, max_batch - batch_a.len())
                .chain(batch_a.iter().copied());
            let b_padded = std::iter::repeat_n(1usize, max_batch - batch_b.len())
                .chain(batch_b.iter().copied());
            let mut batch_out: Vec<usize> = Vec::with_capacity(max_batch);
            for (x, y) in a_padded.zip(b_padded) {
                if x != y && x != 1 && y != 1 {
                    return Err(format!("MatMul: incompatible batch dims: {a:?} vs {b:?}"));
                }
                batch_out.push(x.max(y));
            }
            batch_out.push(m);
            batch_out.push(n);
            Ok(batch_out)
        }
    }
}

/// Output shape for Squeeze with an explicit attribute- or input-carried axes list.
pub(super) fn squeeze_axes_shape(shape: &[usize], axes: &[i64]) -> Result<Vec<usize>, String> {
    let rank = shape.len();
    let norm_axes: Vec<usize> = axes
        .iter()
        .map(|&axis| normalise_axis(axis, rank))
        .collect::<Result<_, _>>()?;
    for &axis in &norm_axes {
        if shape[axis] != 1 {
            return Err(format!(
                "Squeeze: axis {axis} has extent {}, expected 1",
                shape[axis]
            ));
        }
    }
    Ok(shape
        .iter()
        .enumerate()
        .filter(|(index, _)| !norm_axes.contains(index))
        .map(|(_, &dim)| dim)
        .collect())
}

/// Output shape for a reduction op.
pub(super) fn reduce_shape(
    shape: &[usize],
    axes: Option<&[i64]>,
    keepdims: bool,
    noop_with_empty_axes: bool,
) -> Result<Vec<usize>, String> {
    match axes {
        Some(ax) if ax.is_empty() && noop_with_empty_axes => {
            // No-op when empty axes and the flag is set.
            Ok(shape.to_vec())
        }
        // Empty axes (without noop) or None → reduce all dimensions.
        None | Some([]) => {
            if keepdims {
                Ok(vec![1; shape.len()])
            } else {
                Ok(vec![])
            }
        }
        Some(ax) => {
            let rank = shape.len();
            let norm_axes: Vec<usize> = ax
                .iter()
                .map(|&a| normalise_axis(a, rank))
                .collect::<Result<_, _>>()?;
            let out: Vec<usize> = shape
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| {
                    if norm_axes.contains(&i) {
                        if keepdims { Some(1) } else { None }
                    } else {
                        Some(d)
                    }
                })
                .collect();
            Ok(out)
        }
    }
}

/// Read all values of a contiguous i64 tensor as a Vec<i64>.
///
/// # Safety
/// `view.data` must point to a valid, readable region of `view.shape.iter().product()`
/// `i64` elements.
unsafe fn read_i64_tensor(view: &TensorView<'_>) -> Result<Vec<i64>, String> {
    if !view.device.is_host_accessible() {
        return Err(format!(
            "shape operand is on {:?}, which the plugin host cannot dereference; \
             the device EP must decline this value-driven shape rule or provide \
             an explicit bounded metadata transfer",
            view.device
        ));
    }
    if view.dtype != DataType::Int64 {
        return Err(format!("expected Int64 tensor, got {:?}", view.dtype));
    }
    if view.data.is_null() {
        return Err("tensor data pointer is null".into());
    }
    let numel: usize = view.shape.iter().product();
    let ptr = view.data.0.cast::<i64>();
    let vals = unsafe { std::slice::from_raw_parts(ptr, numel) }.to_vec();
    Ok(vals)
}
