use nxrt_ir::pattern::{MatchBudgetScope, MatchOptions, MatchSession, Pattern};
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, ModelFunctionKey, Node, NodeId, TensorData, ValueId,
    WeightRef, static_shape,
};
use nxrt_optimizer::RecognitionRule;
use nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy;
use nxrt_optimizer::recognition::{
    MATMUL_NBITS_BIAS, SILU_DECOMPOSITION, capture_node, capture_value,
};

use nxrt_ir::graph_rewrite::Result as OptimizerResult;
use nxrt_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext};
use std::sync::{Arc, LazyLock};

use crate::CUDA_DOMAIN;
use crate::kernels::elementwise::{DECOMPOSED_SILU_DTYPES, DECOMPOSED_SILU_OP};

static QUANTIZED_PROJECTION: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native("(args:slots[0:*]) => return com.microsoft.MatMulNBits(...args)")
        .expect("built-in quantized projection pattern must compile; fix its textual definition")
});

static CAST: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("(x) => { out = Cast(x); return out }")
        .expect("built-in Cast pattern must compile; fix its textual definition")
});

static PACKED_PROJECTION_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "Packed projection bias",
        "(x, w, bias) => {
            projection = pkg.gguf::MulMat(x, w)
            out = Add(projection, bias) | Add(bias, projection)
            return out
        }",
        "out",
    )
    .expect("built-in packed projection bias pattern must compile")
});

pub(crate) const PACKED_PROJECTION_BIAS_OP: &str = "PackedProjectionBias";

pub(crate) struct PackedProjectionBiasRewrite {
    id: NodeId,
    inputs: [ValueId; 3],
    outputs: [ValueId; 2],
    k: i64,
    n: i64,
    format: String,
    activation_source: PackedBiasActivationSource,
    weight: WeightRef,
    bias: WeightRef,
    bias_first: bool,
}

impl PackedProjectionBiasRewrite {
    pub(crate) fn matches_identity(node: &Node) -> bool {
        node.domain() == CUDA_DOMAIN && node.op_type == PACKED_PROJECTION_BIAS_OP
    }

    fn for_node(node: &Node) -> Option<&Self> {
        let proof = node.runtime_artifact::<Self>()?;
        (Self::matches_identity(node)
            && node.id() == proof.id
            && node.version == Some(1)
            && node.overload.is_empty()
            && node.inputs() == proof.inputs.map(Some)
            && node.outputs() == proof.outputs.map(Some)
            && node.attributes.len() == 3
            && node.attr("K").and_then(Attribute::as_int) == Some(proof.k)
            && node.attr("N").and_then(Attribute::as_int) == Some(proof.n)
            && node.attr("format").and_then(Attribute::as_str) == Some(proof.format.as_str()))
        .then_some(proof)
    }

    pub(crate) fn validate_graph(graph: &Graph, node: &Node) -> nxrt_ep_api::Result<bool> {
        let invalid = || {
            nxrt_ep_api::EpError::KernelFailed(
            "cuda_ep PackedProjectionBias: no proof for this graph's exact projection, immutable weight/bias and ordered bindings; rebuild from the original ONNX projection and Add".into()
        )
        };
        let proof = Self::for_node(node).ok_or_else(invalid)?;
        if !graph.owns_required_runtime_artifact(node) {
            return Err(invalid());
        }
        let [a, w, b] = proof.inputs;
        let activation = graph.try_value(a).ok_or_else(invalid)?;
        let [intermediate, output] = proof.outputs;
        let scratch = graph.try_value(intermediate).ok_or_else(invalid)?;
        let output = graph.try_value(output).ok_or_else(invalid)?;
        let initializers_match = |id, source: &WeightRef| {
            graph.is_constant_initializer(id)
                && graph
                    .initializer(id)
                    .is_some_and(|actual| match (source, actual) {
                        (WeightRef::Inline(a), WeightRef::Inline(b)) => Arc::ptr_eq(a, b),
                        _ => source == actual,
                    })
        };
        let producer_matches = PackedBiasActivationSource::recognize(graph, activation)
            == Some(proof.activation_source);
        let k = node
            .attr("K")
            .and_then(Attribute::as_int)
            .and_then(|n| usize::try_from(n).ok());
        let n = node
            .attr("N")
            .and_then(Attribute::as_int)
            .and_then(|n| usize::try_from(n).ok());
        if !initializers_match(w, &proof.weight)
            || !initializers_match(b, &proof.bias)
            || !producer_matches
            || scratch.tensor_dtype() != Some(DataType::Float32)
            || scratch.shape() != output.shape()
            || scratch.is_graph_output()
            || graph.has_uses(intermediate)
            || (!graph.subgraphs().is_empty()
                && graph
                    .captured_inputs_by_node()
                    .values()
                    .any(|ids| ids.contains(&intermediate)))
            || !packed_bias_geometry(
                activation,
                output,
                k.ok_or_else(invalid)?,
                n.ok_or_else(invalid)?,
            )
            || graph.value(w).tensor_dtype() != Some(DataType::Uint8)
            || graph.value(w).shape() != nxrt_ir::static_shape(proof.weight.dims().iter().copied())
            || graph.value(b).tensor_dtype() != Some(DataType::Float32)
            || graph.value(b).shape() != nxrt_ir::static_shape(proof.bias.dims().iter().copied())
        {
            return Err(invalid());
        }
        Ok(proof.bias_first)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackedBiasActivationSource {
    Input,
    RmsNorm {
        id: NodeId,
        opset: u64,
        version: Option<i64>,
        inputs: [ValueId; 2],
        axis: Option<i64>,
        epsilon_bits: Option<u32>,
        stash_type: Option<i64>,
    },
}

impl PackedBiasActivationSource {
    fn recognize(graph: &Graph, activation: &nxrt_ir::Value) -> Option<Self> {
        // The native executor can still legalize functions and lower
        // state updates after the EP pass. Seal only boundary inputs and
        // direct standard RMS outputs, not arbitrary producer topology.
        let Some(id) = activation.producer() else {
            return (activation.is_graph_input() && graph.initializer(activation.id()).is_none())
                .then_some(Self::Input);
        };
        let node = graph.try_node(id)?;
        let [Some(x), Some(scale)] = node.inputs() else {
            return None;
        };
        let opset = graph.effective_opset(node)?;
        if !node.is_default_domain()
            || node.op_type != "RMSNormalization"
            || opset < 23
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.outputs() != [Some(activation.id())]
            || graph
                .model_functions
                .contains_key(&ModelFunctionKey::from_node(node))
        {
            return None;
        }
        let (mut axis, mut epsilon_bits, mut stash_type) = (None, None, None);
        for (name, attr) in &node.attributes {
            match (name.as_str(), attr) {
                ("axis", Attribute::Int(v)) => axis = Some(*v),
                ("epsilon", Attribute::Float(v)) => epsilon_bits = Some(v.to_bits()),
                ("stash_type", Attribute::Int(v)) => stash_type = Some(*v),
                _ => return None,
            }
        }
        Some(Self::RmsNorm {
            id,
            opset,
            version: node.version,
            inputs: [*x, *scale],
            axis,
            epsilon_bits,
            stash_type,
        })
    }
}

fn packed_bias_geometry(
    activation: &nxrt_ir::Value,
    output: &nxrt_ir::Value,
    k: usize,
    n: usize,
) -> bool {
    if activation.tensor_dtype() != Some(DataType::Float32)
        || output.tensor_dtype() != Some(DataType::Float32)
    {
        return false;
    }
    matches!(
        (activation.shape().split_last(), output.shape().split_last()),
        (Some((Dim::Static(depth), leading)), Some((Dim::Static(width), out_leading)))
            if *depth == k && *width == n && leading == out_leading
    )
}

pub(crate) fn set_cuda_packed_projection(
    node: &mut Node,
    format: &str,
    n: i64,
    k: i64,
    arithmetic: Option<&PackedArithmeticPolicy>,
) {
    node.overload.clear();
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.op_type = "BlockQuantizedMatMul".into();
    node.version = Some(1);
    node.attributes.extend([
        ("format".into(), Attribute::String(format.into())),
        ("N".into(), Attribute::Int(n)),
        ("K".into(), Attribute::Int(k)),
    ]);
    if let Some(policy) = arithmetic {
        policy.stamp_attributes(&mut node.attributes, format);
    }
}

struct CudaPackedProjectionBiasFusion {
    arithmetic: Option<PackedArithmeticPolicy>,
}

impl OptimizationPass for CudaPackedProjectionBiasFusion {
    fn name(&self) -> &str {
        "CudaPackedProjectionBiasFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        let changed = PACKED_PROJECTION_BIAS.rewrite(
            graph,
            |graph, matched| {
                let add_id = capture_node(matched, "out")?;
                let projection_id = capture_node(matched, "projection")?;
                let add = graph.node(add_id);
                let projection = graph.node(projection_id);
                if graph.effective_opset(add).is_none_or(|version| version < 7)
                    || !add.attributes.is_empty()
                    || !add.overload.is_empty()
                    || add.has_runtime_artifact()
                    || graph
                        .model_functions
                        .contains_key(&ModelFunctionKey::from_node(add))
                    || projection.has_runtime_artifact()
                {
                    return Ok(None);
                }
                let Ok(packed) = nxrt_ir::packed_matmul::PackedMatMul::recognize_verified_gguf(
                    graph,
                    projection,
                    crate::kernels::block_quantized_matmul::packed_matmul_layout,
                ) else {
                    return Ok(None);
                };
                let bias = capture_value(matched, "bias")?;
                let output = capture_value(matched, "out")?;
                let activation = graph.value(packed.activation);
                if !graph.is_constant_initializer(bias)
                    || graph.value(bias).tensor_dtype() != Some(DataType::Float32)
                    || graph.value(bias).shape() != [Dim::Static(packed.n)]
                    || !packed_bias_geometry(activation, graph.value(output), packed.k, packed.n)
                    || !packed_bias_geometry(
                        activation,
                        graph.value(packed.output),
                        packed.k,
                        packed.n,
                    )
                    || !crate::kernels::block_quantized_matmul::routed_projection_supported(
                        &packed.format,
                        packed.k,
                        packed.n,
                    )
                    || self
                        .arithmetic
                        .as_ref()
                        .and_then(|p| p.select(&packed.format))
                        .is_some()
                {
                    return Ok(None);
                }
                let (Ok(n), Ok(k)) = (i32::try_from(packed.n), i32::try_from(packed.k)) else {
                    return Ok(None);
                };
                let mut fused = add.clone();
                let inputs = [packed.activation, packed.weight, bias];
                let Some(activation_source) =
                    PackedBiasActivationSource::recognize(graph, activation)
                else {
                    return Ok(None);
                };
                let (Some(weight_ref), Some(bias_ref)) =
                    (graph.initializer(packed.weight), graph.initializer(bias))
                else {
                    return Ok(None);
                };
                fused.set_inputs(inputs.map(Some).to_vec());
                set_cuda_packed_projection(
                    &mut fused,
                    &packed.format,
                    i64::from(n),
                    i64::from(k),
                    None,
                );
                fused.op_type = PACKED_PROJECTION_BIAS_OP.into();
                fused.set_domain(CUDA_DOMAIN);
                let proof = PackedProjectionBiasRewrite {
                    id: add_id,
                    inputs,
                    outputs: [packed.output, output],
                    k: i64::from(k),
                    n: i64::from(n),
                    format: packed.format,
                    activation_source,
                    weight: weight_ref.clone(),
                    bias: bias_ref.clone(),
                    bias_first: add.inputs()[0] == Some(bias),
                };
                Ok(Some((projection_id, fused, proof)))
            },
            |graph, (projection_id, mut fused, proof)| {
                let add_id = proof.id;
                // Retain the original value ID as an ordinary output allocation
                // for the unfused projection. Keep its shape facts so the
                // executor can size it without a private runtime-only extent.
                let mut projection = graph.node(projection_id).clone();
                projection.set_outputs(Vec::new());
                graph.replace_node(projection_id, projection);
                fused.set_outputs(proof.outputs.map(Some).to_vec());
                fused.set_required_runtime_artifact(Arc::new(proof));
                graph.ensure_opset_import(CUDA_DOMAIN, 1);
                graph.replace_node(add_id, fused);
                graph.remove_node(projection_id);
            },
        )?;
        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

struct CudaStorageAttentionFusion;

impl OptimizationPass for CudaStorageAttentionFusion {
    fn name(&self) -> &str {
        "CudaStorageAttentionFusion"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        use nxrt_ir::storage_attention::{KvComputePrecision, Recognition, recognize};

        let session = MatchSession::new(graph)?;
        let mut regions = Vec::new();
        for (id, node) in graph.nodes().iter() {
            if !node.is_default_domain() || node.op_type != "Attention" {
                continue;
            }
            let Recognition::Matched(region) =
                recognize(graph, &session, id, KvComputePrecision::Storage)?
            else {
                continue;
            };
            if region.has_present_observers(graph, &session) {
                continue;
            }
            let node = region.replacement();
            let dtypes = node
                .inputs()
                .iter()
                .map(|value| value.map_or(DataType::Undefined, |value| graph.value(value).dtype()))
                .collect::<Vec<_>>();
            let q_rank = node.inputs()[0].map(|value| graph.value(value).shape().len());
            if crate::kernels::standard_attention::validate_logical_storage_attention(
                node, q_rank, &dtypes,
            )
            .is_ok()
            {
                regions.push(region);
            }
        }
        drop(session);
        for region in regions {
            region.apply(graph)?;
        }
        Ok(())
    }
}

static CONSTANT: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("() => { out = Constant(); return out }")
        .expect("built-in Constant pattern must compile; fix its textual definition")
});

static THRESHOLD: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        "(x, threshold) => {
            out = Greater(x, threshold) | GreaterOrEqual(x, threshold)
            return out
        }",
    )
    .expect("built-in threshold pattern must compile; fix its textual definition")
});

static BETA_GATE: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("(raw) => { out = Sigmoid(raw); return out }")
        .expect("built-in beta gate pattern must compile; fix its textual definition")
});

static DECAY_GATES: LazyLock<[Pattern; 2]> = LazyLock::new(|| {
    ["coefficient = c", "exp = Exp(c); coefficient = Neg(exp)"].map(|coefficient| {
        Pattern::parse_ort(&format!(
            "(a, bias, c) => {{
                {coefficient}
                sum = Add(a, bias) | Add(bias, a)
                soft = Softplus(sum)
                product = Mul(coefficient, soft) | Mul(soft, coefficient)
                out = Cast(product) | product
                return out
            }}"
        ))
        .expect("built-in decay gate pattern must compile; fix its textual definition")
    })
});

type CastIndex = std::collections::HashMap<NodeId, (ValueId, ValueId)>;

fn cast_index(session: &MatchSession<'_>) -> OptimizerResult<CastIndex> {
    session
        .find_matches(
            &CAST,
            MatchOptions {
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )?
        .into_iter()
        .map(|matched| {
            Ok((
                capture_node(&matched, "out")?,
                (
                    capture_value(&matched, "x")?,
                    capture_value(&matched, "out")?,
                ),
            ))
        })
        .collect()
}

static RSQRT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA rsqrt",
        "(x) => {
            sqrt = Sqrt(x)
            out = Reciprocal(sqrt)
            return out
        }",
        "sqrt",
    )
    .expect("built-in rsqrt pattern must compile; fix its textual definition")
});

static L2_NORMALIZE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA L2 normalization",
        "(x, axes:slots[0:*]) => {
            sq = ReduceSumSquare(x, ...axes)
            nrm = Sqrt(sq)
            out = Div(x, nrm)
            return out
        }",
        "out",
    )
    .expect("built-in L2 normalization pattern must compile; fix its textual definition")
});

/// The same normalization with the square stored by `Mul(x, x)` and summed by
/// `ReduceSum` (mobius Gated-DeltaNet).
static L2_NORMALIZE_SQUARE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA L2 normalization (Mul square)",
        "(x, axes:slots[0:*]) => {
            sq = Mul(x, x)
            sum = ReduceSum(sq, ...axes)
            nrm = Sqrt(sum)
            out = Div(x, nrm)
            return out
        }",
        "out",
    )
    .expect("built-in L2 normalization pattern must compile; fix its textual definition")
});

/// `L2_NORMALIZE_SQUARE` with an epsilon added to the sum before `Sqrt`.
static L2_NORMALIZE_SQUARE_EPS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA L2 normalization (Mul square, epsilon)",
        "(x, eps, axes:slots[0:*]) => {
            sq = Mul(x, x)
            sum = ReduceSum(sq, ...axes)
            biased = Add(sum, eps) | Add(eps, sum)
            nrm = Sqrt(biased)
            out = Div(x, nrm)
            return out
        }",
        "out",
    )
    .expect("built-in L2 normalization pattern must compile; fix its textual definition")
});

static SWIGLU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA SwiGLU",
        &format!("(gate, up) => {{
            silu = {CUDA_DOMAIN}::{DECOMPOSED_SILU_OP}(gate) | com.microsoft.Silu(gate) | Swish(gate)
            out = Mul(silu, up) | Mul(up, silu)
            return out
        }}"),
        "silu",
    )
    .expect("built-in SwiGLU pattern must compile; fix its textual definition")
});

static GATE_UP_SWIGLU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA gate/up SwiGLU",
        "(x, gs:slots[0:*], us:slots[0:*]) => {
            gate = com.microsoft.MatMulNBits(x, ...gs)
            up = com.microsoft.MatMulNBits(x, ...us)
            out = Mul(gate, up)
            return out
        }",
        "out",
    )
    .expect("built-in gate/up SwiGLU pattern must compile; fix its textual definition")
});

static SKIP_RMSNORM: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA residual RMS normalization",
        "(a, b, gamma, rest:slots[0:*]) => {
            sum = Add(a, b)
            out = SimplifiedLayerNormalization(sum, gamma, ...rest) | RMSNormalization(sum, gamma, ...rest)
            return out, sum
        }",
        "out",
    )
    .expect("built-in residual norm pattern must compile; fix its textual definition")
});

static FUSED_GEMM_RELU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA dense MatMul+Add+Relu",
        "(a, b, bias) => {
            mm = MatMul(a, b)
            sum = Add(mm, bias) | Add(bias, mm)
            out = Relu(sum)
            return out
        }",
        "out",
    )
    .expect("built-in CUDA FusedGemm pattern must compile; fix its textual definition")
});

static FUSED_MATMUL_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA dense MatMul+Add",
        "(a, b, bias) => {
            mm = MatMul(a, b)
            out = Add(mm, bias) | Add(bias, mm)
            return out
        }",
        "out",
    )
    .expect("built-in CUDA FusedMatMulBias pattern must compile; fix its textual definition")
});

static BIAS_GELU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA FP32 Bias+Gelu",
        "(x, bias) => {
            sum = Add(x, bias) | Add(bias, x)
            out = Gelu(sum)
            return out
        }",
        "out",
    )
    .expect("built-in CUDA BiasGelu pattern must compile; fix its textual definition")
});

use crate::kernels::linear_attention::{
    FUSE_BETA_SIGMOID_ATTR, FUSE_DECAY_SOFTPLUS_ATTR, FUSE_NEG_EXP_ATTR,
};
use crate::runtime::CudaDeviceCapabilities;

pub(crate) const SILU_MUL_FUSION_ATTR: &str = "_cuda_silu_mul";
pub(crate) const DECOMPOSED_SILU_ATTR: &str = "_cuda_decomposed_silu";

/// Private marker set by [`CudaRsqrtFusion`] on a `Reciprocal` node whose input
/// was a single-consumer `Sqrt`. The fusion rewires the `Reciprocal` to read the
/// pre-`Sqrt` value and deletes the `Sqrt`; the CUDA unary-math factory
/// ([`crate::kernels::pointwise::UnaryMathFactory`]) sees this marker and
/// dispatches the single-kernel `rsqrt_{dtype}` (byte-identical double-round)
/// instead of the plain `reciprocal_{dtype}`. The node keeps op_type
/// `Reciprocal` in the default domain so standard unary shape inference and
/// registry dispatch are unchanged, and the session restores the pre-pass graph
/// before any non-CUDA fallback so no other EP observes the rewired node.
pub(crate) const CUDA_RSQRT_ATTR: &str = "_cuda_rsqrt";

/// Private marker set on a `MatMulNBits` node whose trailing bias input came
/// from folding a *separate* elementwise `Add(MatMulNBits(x), bias)`.
///
/// The distinction matters for fp16 numerics: the two-op path rounds the GEMV
/// accumulator to fp16 first and then adds the fp16 bias (a second fp16 round),
/// whereas a *native* MatMulNBits bias is an epilogue add rounded only once. The
/// CUDA GEMV consumes this marker to reproduce the fp16-after-round form so the
/// fused decode keeps byte-identical greedy tokens.
pub(crate) const MATMUL_NBITS_FOLDED_BIAS_ATTR: &str = "_cuda_matmul_nbits_folded_bias";

/// Private marker set on a synthetic `MatMulNBits` node that fuses the paired
/// gate/up projections *and* the trailing `Silu(gate) * up` (SwiGLU) into a
/// single kernel. Its five inputs are `[x, W_gate, scales_gate, W_up,
/// scales_up]` (not the standard `[x, B, scales, zero_points, g_idx]`); the CUDA
/// factory recognizes the marker and dispatches the paired kernel instead of the
/// ordinary GEMV. Standard `MatMulNBits` shape inference derives the output from
/// input 0 and the `N` attribute only, so the extra weight inputs are ignored and
/// the inferred `[.., N]` shape stays correct. The session restores the pre-pass
/// graph before any non-CUDA fallback, so no other EP ever sees this node.
pub(crate) const GATE_UP_SWIGLU_FUSION_ATTR: &str = "_cuda_gate_up_swiglu";

/// Private marker set on a general fp16 `MatMulNBits` GEMV whose input
/// activation must be RMS-normalized in-kernel before the int4 dot, produced by
/// [`CudaSkipRmsNormMatMulFusion`]. It folds a `SkipSimplifiedLayerNormalization`
/// (the 24%-of-decode `skip_rmsnorm` kernel) into its two neighbours: the
/// preceding GEMV's bias-slot epilogue absorbs the residual add (producing the
/// byte-identical residual sum), and this following GEMV's prologue absorbs the
/// normalization. The normalization weight (`gamma`) is bound at input slot 6.
pub(crate) const MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR: &str = "_cuda_matmul_nbits_rmsnorm_prologue";

/// Companion of [`MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR`]: the `epsilon` copied
/// from the folded `SkipSimplifiedLayerNormalization` node so the fused prologue
/// reproduces its `1/sqrt(mean_sq + epsilon)`.
pub(crate) const MATMUL_NBITS_RMSNORM_EPSILON_ATTR: &str = "_cuda_matmul_nbits_rmsnorm_epsilon";

const MICROSOFT_DOMAIN: &str = "com.microsoft";

/// Capability constraints of the paired gate/up SwiGLU kernel
/// (`matmul_nbits_gemv_f16_gate_up_swiglu`), derived from the kernel itself —
/// **not** from any model's dimensions. The kernel takes `K`, `N`, `k_blocks`
/// and `blob_size` as runtime arguments and guards `column < n`, so it is
/// generic over `K`/`N`. Its real limits are:
///
/// * `block_size == 32`: the scale index is computed as `column*k_blocks +
///   (lane>>2)`, i.e. one scale per four lanes = per 32 activation elements, so
///   only block-32 quantization maps scales correctly.
/// * `bits == 4`: weights are unpacked as `>> (i*4) & 15` with a subtract-8
///   zero point.
/// * fp16 activation, scales and output: the epilogue rounds each projection to
///   fp16 and evaluates `silu(gate)*up` in the exact term order of the two-op
///   path, so the fused decode stays byte-identical.
///
/// `K` and `N` are unconstrained beyond block alignment: the kernel's 256-wide
/// main loop plus `min(8, k - tail_depth)` tail handles any `K`, and the grid
/// is `ceil(N / columns_per_block)` with a `column < n` guard, so any `N` is
/// safe. This lets the fusion fire on every model that exhibits the paired
/// gate/up → `Silu(gate)*up` structure, not just one architecture.
const GATE_UP_SWIGLU_SUPPORTED_BLOCK_SIZE: usize = 32;
const GATE_UP_SWIGLU_SUPPORTED_BITS: i64 = 4;

/// Fuse `Mul(Silu(gate), up)` into CUDA's tagged two-input `Mul` variant.
///
/// Keeping the node as standard `Mul` preserves ordinary binary shape
/// inference. The private marker is consumed only by the CUDA kernel factory;
/// the session restores the pre-pass graph before falling back to another EP.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaSwiGluFusion;

#[derive(Clone, Copy, Debug)]
pub(crate) enum CudaRewriteTarget {
    Standalone,
    OrtPlugin,
}

impl CudaRewriteTarget {
    fn domain(self) -> &'static str {
        match self {
            Self::Standalone => CUDA_DOMAIN,
            // ORT compile admission requires an advertised schema and shape plan.
            Self::OrtPlugin => MICROSOFT_DOMAIN,
        }
    }

    fn stamp(self, node: &mut Node, op: &'static str) {
        match self {
            Self::Standalone => StandaloneCudaRewrite::stamp(node, op),
            Self::OrtPlugin => {
                node.op_type = op.into();
                node.set_domain(MICROSOFT_DOMAIN);
            }
        }
    }
}

/// Lower a closed `x * Sigmoid(x)` pair while preserving both narrow stores.
struct CudaSiluFusion(CudaRewriteTarget);

/// In-memory marker only for ORT's internal rewrite checkpoint: it requires
/// an advertised schema and shape plan, so it still uses the contrib spelling.
pub(crate) struct OrtDecomposedSilu;

pub(crate) struct OrtDecomposedBiasGelu;

/// A CUDA-private node is executable only as the product of a native rewrite.
pub(crate) struct StandaloneCudaRewrite {
    op: &'static str,
    inputs: Box<[Option<ValueId>]>,
    outputs: Box<[Option<ValueId>]>,
}

/// CUDA executes the derived node using its internal attributes, not ONNX semantics.
struct StandaloneDecomposedSwiGlu;

impl StandaloneCudaRewrite {
    fn stamp(node: &mut Node, op: &'static str) {
        node.op_type = op.into();
        node.set_domain(CUDA_DOMAIN);
        node.set_required_runtime_artifact(Arc::new(Self {
            op,
            inputs: node.inputs().into(),
            outputs: node.outputs().into(),
        }));
    }

    pub(crate) fn matches(node: &Node) -> bool {
        if PackedProjectionBiasRewrite::matches_identity(node) {
            return PackedProjectionBiasRewrite::for_node(node).is_some();
        }
        node.domain() == CUDA_DOMAIN
            && node.attributes.is_empty()
            && node.overload.is_empty()
            && node.version.is_none_or(|version| version == 1)
            && node.runtime_artifact::<Self>().is_some_and(|rewrite| {
                rewrite.op == node.op_type
                    && rewrite.inputs.as_ref() == node.inputs()
                    && rewrite.outputs.as_ref() == node.outputs()
            })
    }

    fn protects_uses_of(graph: &Graph, value: ValueId) -> bool {
        graph
            .consumers(value)
            .iter()
            .any(|&consumer| Self::matches(graph.node(consumer)))
    }

    pub(crate) fn validate(node: &Node) -> nxrt_ep_api::Result<()> {
        if (node.domain() == CUDA_DOMAIN
            || node
                .runtime_artifact::<PackedProjectionBiasRewrite>()
                .is_some())
            && !Self::matches(node)
        {
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "cuda_ep: {}::{} lacks a CUDA rewrite artifact for its exact configuration and bindings; export the equivalent standard ONNX operators instead",
                node.domain(),
                node.op_type,
            )));
        }
        Ok(())
    }
}

pub(crate) fn cuda_optimization_passes(
    device: Option<CudaDeviceCapabilities>,
    packed_arithmetic: Option<nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy>,
    target: CudaRewriteTarget,
) -> Vec<Box<dyn OptimizationPass>> {
    let mut passes: Vec<Box<dyn OptimizationPass>> = vec![
        Box::new(nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion),
        Box::new(nxrt_optimizer::affine_gather::AffineGatherFusion),
        Box::new(nxrt_optimizer::dequantize_packed_gather::DequantizePackedGatherFusion),
        // Collapse the SSM/linear-attention `Reciprocal(Sqrt(x))` normalize-scale
        // glue into a single byte-identical `rsqrt` kernel (drops the standalone
        // reciprocal kernel + its fp16 intermediate round-trip, ~1.2% of decode
        // GPU-kernel time on qwen3.5-0.8b-hybrid; see the profiling drop).
        Box::new(CudaRsqrtFusion),
        // Collapse the Gated-DeltaNet Q/K L2-normalize glue
        // `Div(x, Sqrt(ReduceSumSquare(x, axis)))` into a single fused
        // `LpNormalization` (p=2) kernel — one pass over HBM instead of three
        // launches (ReduceSumSquare + Sqrt + Div) per site, 96 sites/token on
        // Qwen3.8-27B. The fused node runs a byte-faithful kernel that replays the
        // chain's intermediate rounding, so greedy decode stays token-identical.
        Box::new(CudaL2NormalizeFusion),
        // Fold the gated-delta `LinearAttention` beta-`Sigmoid` and decay
        // `Softplus` gate chains into the kernel while they are still in their
        // pristine exported form (before the cast-dropping passes run). Drops a
        // handful of tiny per-layer elementwise nodes from the captured decode
        // graph; byte-identical (the kernel reproduces each op's rounding).
        Box::new(CudaLinearAttentionGatingFusion),
        Box::new(CudaFoldConstantTranspose),
        Box::new(CudaFoldConstantCast),
        // Fuse the per-layer Q/K/V projections into one wider MatMulNBits while
        // the projections are still pristine three/four-input GEMVs (before the
        // norm-into-matmul fusion could add a gamma slot). Reuses the existing
        // MatMulNBits + Split kernels; no new kernel required.
        Box::new(CudaQkvProjectionFusion),
        // Runs before the fusions so they see the fp16-native normalization
        // form (no `Cast` wrappers) that the rest of the pipeline expects.
        Box::new(CudaDropNormalizationCasts),
        // Collapse the now-clean bf16 residual `Add → SimplifiedLayerNormalization`
        // seam into a single byte-exact `SkipSimplifiedLayerNormalization`. Placed
        // before the MatMulNBits fusions so it does not race the residual `Add`
        // (which is an activation+activation add, never a bias add).
        Box::new(CudaSkipRmsNormFusion),
        Box::new(CudaMatMulNBitsBiasFusion),
        // Seal the SiLU operand only after producer folds have finished
        // redirecting values such as MatMulNBits' fused bias output.
        Box::new(CudaSiluFusion(target)),
        Box::new(CudaSwiGluFusion),
        Box::new(CudaGateUpSwiGluFusion),
        Box::new(CudaSkipRmsNormMatMulFusion::for_device(device)),
        // Lower a capture-unsafe LongRoPE-style `If(Greater, const, const)` cos/sin
        // cache selector into an on-device `Where`, collapsing the per-token host
        // cond readback / graph split so decode captures as a single graph.
        Box::new(CudaOnDeviceConstantSelect),
        // Runs last so it also sweeps up any identity `Cast` left behind by the
        // fusions above (and the ~90 fp32→fp32 export casts per forward), rewiring
        // consumers onto the pre-cast value. Byte-identical, shape/dtype-driven.
        Box::new(CudaDropIdentityCast),
        // Recover single-launch cuBLASLt `FusedMatMulBias` / `FusedGemm` and
        // FP32 `BiasGelu` / `FastGelu` kernels from standard-ONNX subgraphs
        // (including graphs lowered by pre-EP `MicrosoftDomainLowering`).
        Box::new(CudaFusedGemmFusion(target)),
        Box::new(CudaBiasGeluFusion(target)),
    ];
    if let Some(policy) = packed_arithmetic.clone() {
        passes.push(Box::new(
            nxrt_optimizer::quantized_matmul::PackedGroupedArithmeticStamp { policy },
        ));
    }
    passes.push(Box::new(
        nxrt_optimizer::quantized_matmul::AffineMatMulFusion {
            single_row_only: true,
            max_columns: device
                .filter(|caps| {
                    caps.max_threads_per_block() >= crate::kernels::matmul_nbits::BLOCK_THREADS
                })
                .map_or(0, |caps| caps.max_grid_dim_x() as usize),
            gguf_layout: crate::kernels::block_quantized_matmul::packed_matmul_layout,
            packed_arithmetic: packed_arithmetic.clone(),
        },
    ));
    if matches!(target, CudaRewriteTarget::Standalone) {
        passes.push(Box::new(CudaStorageAttentionFusion));
        // Affine lowering may keep an activation ValueId but replace its
        // producer. Issue the seal only after those transformations.
        passes.push(Box::new(CudaPackedProjectionBiasFusion {
            arithmetic: packed_arithmetic.clone(),
        }));
    }
    passes
}

impl OptimizationPass for CudaSiluFusion {
    fn name(&self) -> &str {
        "CudaSiluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        let changed = SILU_DECOMPOSITION.rewrite(
            graph,
            |graph, matched| {
                let sigmoid_id = capture_node(matched, "sigmoid")?;
                let mul_id = capture_node(matched, "out")?;
                let x = capture_value(matched, "x")?;
                if !DECOMPOSED_SILU_DTYPES.contains(&graph.value(x).dtype())
                    || [sigmoid_id, mul_id].into_iter().any(|id| {
                        let node = graph.node(id);
                        !node.attributes.is_empty()
                            || !node.overload.is_empty()
                            || node.has_runtime_artifact()
                    })
                {
                    return Ok(None);
                }
                Ok(Some((sigmoid_id, mul_id, x)))
            },
            |graph, (sigmoid_id, mul_id, x)| {
                let mul = graph.node(mul_id);
                let mut silu = mul.clone();
                silu.version = None;
                silu.set_inputs(vec![Some(x)]);
                let domain = self.0.domain();
                match self.0 {
                    CudaRewriteTarget::Standalone => {
                        StandaloneCudaRewrite::stamp(&mut silu, DECOMPOSED_SILU_OP);
                    }
                    CudaRewriteTarget::OrtPlugin => {
                        silu.op_type = "Silu".into();
                        silu.set_domain(MICROSOFT_DOMAIN);
                        silu.set_runtime_artifact(Arc::new(OrtDecomposedSilu));
                    }
                }
                graph.replace_node(mul_id, silu);
                graph.remove_node(sigmoid_id);
                graph.ensure_opset_import(domain, 1);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

/// Collapse an ONNX `Reciprocal(Sqrt(x))` pair into a single fused `rsqrt`
/// kernel.
///
/// ## The pattern
///
/// SSM / linear-attention decoders (e.g. qwen3.5-*-hybrid) normalize the SSM
/// query/key by a sum-of-squares scale, which exporters emit as the primitive
/// chain `... Add(sumsq, eps) → Sqrt → Reciprocal → Mul(x, scale)`. The `Sqrt`
/// and `Reciprocal` land as two standalone per-layer kernels
/// (`sqrt_{dtype}` + `reciprocal_{dtype}`); a captured-graph node trace of
/// qwen3.5-0.8b-hybrid decode measured the standalone `reciprocal_f16` at ~1.2%
/// of decode GPU-kernel time (fires 2× per SSM layer), each reading and writing
/// the full scale tensor.
///
/// ## The rewrite
///
/// For every `Sqrt` whose single output is consumed *only* by one `Reciprocal`
/// (and is not a graph output), this pass rewires the `Reciprocal` to read the
/// `Sqrt`'s input directly, tags it with [`CUDA_RSQRT_ATTR`], and deletes the
/// `Sqrt`. The node keeps op_type `Reciprocal` in the default domain, so
/// standard unary shape inference and kernel-registry dispatch are unchanged;
/// the CUDA unary-math factory reads the marker and launches the fused
/// `rsqrt_{dtype}` kernel, which reproduces the exact two-kernel rounding
/// (`Sqrt` rounds `sqrtf(x)` to the storage dtype, then `Reciprocal` reads that
/// back) so greedy tokens stay byte-identical while the intermediate tensor's
/// global round-trip and one kernel launch are eliminated.
///
/// This is model-agnostic: it matches the structural `Sqrt → Reciprocal` glue
/// on any shape/dtype the unary kernels support (f32/f16/bf16), not a single
/// architecture. The single-consumer / no-escape guard guarantees the fusion
/// never removes a `Sqrt` value another node still observes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaRsqrtFusion;

impl OptimizationPass for CudaRsqrtFusion {
    fn name(&self) -> &str {
        "CudaRsqrtFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let changed = RSQRT.rewrite(
            graph,
            |graph, matched| {
                let sqrt_id = capture_node(matched, "sqrt")?;
                let sqrt_output = capture_value(matched, "sqrt")?;
                let recip_id = capture_node(matched, "out")?;
                let x = capture_value(matched, "x")?;
                // The fused `rsqrt` kernel exists for f32/f16/bf16 and reproduces the
                // two-op rounding exactly, so restrict the fusion to those dtypes.
                if !matches!(
                    graph.value(x).dtype(),
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ) {
                    return Ok(None);
                }
                let recip = graph.node(recip_id);
                Ok((!graph.outputs().contains(&sqrt_output)
                    && graph.consumers(sqrt_output) == [recip_id]
                    && recip.attr(CUDA_RSQRT_ATTR).is_none())
                .then_some((sqrt_id, recip_id, x)))
            },
            |graph, (sqrt_id, recip_id, x)| {
                let recip = graph.node(recip_id);
                let mut rsqrt = recip.clone();
                rsqrt.set_inputs(vec![Some(x)]);
                rsqrt
                    .attributes
                    .insert(CUDA_RSQRT_ATTR.into(), Attribute::Int(1));
                graph.replace_node(recip_id, rsqrt);
                graph.remove_node(sqrt_id);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

/// Environment opt-out for [`CudaL2NormalizeFusion`]. Setting
/// `ONNX_GENAI_CUDA_L2NORM_FUSION=0` keeps the exported unfused
/// `ReduceSumSquare → Sqrt → Div` chain — for A/B measurement or rollback.
fn l2_normalize_fusion_disabled() -> bool {
    crate::bench_tuning::var_os("ONNX_GENAI_CUDA_L2NORM_FUSION").is_some_and(|v| v == "0")
}

/// Collapse the Gated-DeltaNet query/key **L2 normalization** glue
/// `Div(x, Sqrt(ReduceSumSquare(x, axis)))` into a single fused
/// `LpNormalization` (`p = 2`) node.
///
/// ## The pattern (Qwen3.8 / Qwen3-Next Gated-DeltaNet, exported by mobius)
///
/// Each linear-attention sublayer L2-normalizes its query and key head vectors
/// along the last (`head_dim`) axis:
///
/// ```text
///   sq  = ReduceSumSquare(x, axes=[axis], keepdims=1)   // Σ x²
///   nrm = Sqrt(sq)                                        // ‖x‖₂
///   y   = Div(x, nrm)                                     // x / ‖x‖₂
/// ```
///
/// That is exactly `LpNormalization(x, p=2, axis)`, for which the CUDA EP
/// already has a single fused NVRTC kernel (`global_reduction::lp_normalization`)
/// that does the sum-of-squares reduction, the `sqrt`, and the divide in **one**
/// pass over a single HBM read — replacing three separate kernel launches (and
/// two intermediate tensor round-trips) per site. On Qwen3.8-27B there are 96
/// such sites per decode step (48 linear-attention layers × {query, key}), so the
/// fold removes ~192 tiny launches from the captured decode graph.
///
/// ## Numerics
///
/// The fused node is tagged so the CUDA EP runs a **byte-faithful** L2-normalize
/// kernel (`global_reduction::l2_normalize_faithful`) that reproduces the exported
/// chain's arithmetic *exactly*: it accumulates `Σ x²` in fp32 with the same
/// 256-way shared-memory tree reduce the EP already uses to lower
/// `ReduceSumSquare`, then rounds the sum to the activation dtype, takes the fp32
/// `sqrt` and rounds again, and finally divides in fp32 and rounds the result —
/// matching the intermediate rounds of the separate `ReduceSumSquare`, `Sqrt`,
/// and `Div` ops. The output is therefore **bit-identical** to the unfused graph
/// (greedy decode stays token-identical on the validated 27B models), while
/// collapsing three launches into one. The fold is refused unless the activation
/// dtype is one the kernel serves (f32/f16/bf16) and the reduce is a single-axis
/// `keepdims=1` reduction.
pub(crate) struct CudaL2NormalizeFusion;

impl CudaL2NormalizeFusion {
    /// The single reduced axis of a `ReduceSumSquare`, if it reduces exactly one
    /// axis with `keepdims=1` (so the following `Div` broadcasts cleanly). Reads
    /// the `axes` attribute (opset < 18) or the `axes` initializer input (opset
    /// ≥ 18); falls back to deriving it from the input/output static shapes. The
    /// returned axis may be negative — [`LpNormalizationKernel`] normalizes it
    /// against the input rank at launch.
    fn reduce_axis(graph: &Graph, rss: &Node) -> Option<i64> {
        if rss
            .attr("keepdims")
            .and_then(Attribute::as_int)
            .unwrap_or(1)
            != 1
        {
            return None;
        }
        // With `noop_with_empty_axes`, omitted or empty axes make the reduce an
        // identity, while static shapes may still record reduce-all.
        let noop_with_empty_axes =
            rss.attr("noop_with_empty_axes").and_then(Attribute::as_int) == Some(1);
        // opset < 18: axes attribute.
        if let Some(axes) = rss.attr("axes").and_then(Attribute::as_ints) {
            return (axes.len() == 1).then(|| axes[0]);
        }
        // opset >= 18: axes is the second (optional) input, an int64 initializer.
        if let Some(Some(axes_val)) = rss.inputs().get(1) {
            if let Some(WeightRef::Inline(t)) = graph.initializers().get(axes_val)
                && t.dtype == DataType::Int64
                && t.numel() == 1
                && t.data.len() >= 8
            {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&t.data[..8]);
                return Some(i64::from_le_bytes(bytes));
            }
            // An axes input we cannot statically read (dynamic or external) —
            // refuse rather than guess the reduced axis.
            return None;
        }
        // No axes given: derive from the static shapes (the one dim reduced to 1).
        if noop_with_empty_axes {
            return None;
        }
        let x = rss.inputs().first().copied().flatten()?;
        let in_shape = &graph.value(x).shape();
        let out_shape = &graph.value(rss.outputs()[0]?).shape();
        if in_shape.len() != out_shape.len() {
            return None;
        }
        let mut axis = None;
        for (index, (a, b)) in in_shape.iter().zip(out_shape.iter()).enumerate() {
            let (Some(a), Some(b)) = (a.as_static(), b.as_static()) else {
                return None;
            };
            if a != b {
                if b != 1 || axis.is_some() {
                    return None;
                }
                axis = Some(index as i64);
            }
        }
        axis
    }
}

impl OptimizationPass for CudaL2NormalizeFusion {
    fn name(&self) -> &str {
        "CudaL2NormalizeFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        if l2_normalize_fusion_disabled() {
            return Ok(());
        }
        let changed = L2_NORMALIZE.rewrite(
            graph,
            |graph, matched| {
                let div_id = capture_node(matched, "out")?;
                let sqrt_id = capture_node(matched, "nrm")?;
                let rss_id = capture_node(matched, "sq")?;
                let x = capture_value(matched, "x")?;
                let nrm = capture_value(matched, "nrm")?;
                let sq = capture_value(matched, "sq")?;
                // The activation dtype must be one the LpNormalization kernel serves.
                if !matches!(
                    graph.value(x).dtype(),
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ) {
                    return Ok(None);
                }
                if graph.value(nrm).is_graph_output() || graph.consumers(nrm).len() != 1 {
                    return Ok(None);
                }
                let rss = graph.node(rss_id);
                if graph.value(sq).is_graph_output() || graph.consumers(sq).len() != 1 {
                    return Ok(None);
                }
                let Some(axis) = Self::reduce_axis(graph, rss) else {
                    return Ok(None);
                };
                Ok(Some((div_id, sqrt_id, rss_id, x, axis)))
            },
            |graph, (div_id, sqrt_id, rss_id, x, axis)| {
                let div = graph.node(div_id);
                // Rewrite the Div into a single fused LpNormalization(p=2) that reads
                // `x` directly and keeps the Div's output value (downstream untouched);
                // then drop the now-dead Sqrt and ReduceSumSquare.
                let mut lpnorm = div.clone();
                lpnorm.op_type = "LpNormalization".to_string();
                lpnorm.set_domain(String::new());
                lpnorm.version = None;
                lpnorm.set_inputs(vec![Some(x)]);
                lpnorm.attributes.clear();
                lpnorm.attributes.insert("p".into(), Attribute::Int(2));
                lpnorm
                    .attributes
                    .insert("axis".into(), Attribute::Int(axis));
                // Private marker: route to the byte-faithful L2-normalize kernel that
                // reproduces the exported chain's intermediate rounding, so greedy
                // decode stays token-identical to the unfused graph.
                lpnorm
                    .attributes
                    .insert("fused_reduce_chain".into(), Attribute::Int(1));
                graph.replace_node(div_id, lpnorm);
                graph.remove_node(sqrt_id);
                graph.remove_node(rss_id);
            },
        )?;
        let squared = Self::fuse_square_form(graph, &L2_NORMALIZE_SQUARE, false)?;
        let squared_eps = Self::fuse_square_form(graph, &L2_NORMALIZE_SQUARE_EPS, true)?;

        if changed || squared || squared_eps {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaL2NormalizeFusion {
    /// Fold `Div(x, Sqrt([Add(]ReduceSum(Mul(x, x))[, eps)]))` into the
    /// byte-faithful kernel. The unfused `ReduceSum` is faithful to the
    /// kernel's 256-lane tree only on its NVRTC block route, which every group
    /// of at most 256 elements takes, so the reduced axis must be static and
    /// at most that long.
    fn fuse_square_form(
        graph: &mut Graph,
        rule: &RecognitionRule,
        with_epsilon: bool,
    ) -> OptimizerResult<bool> {
        rule.rewrite(
            graph,
            |graph, matched| {
                let x = capture_value(matched, "x")?;
                let dtype = graph.value(x).dtype();
                if !matches!(
                    dtype,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16
                ) {
                    return Ok(None);
                }
                let mut removed = vec![
                    capture_node(matched, "nrm")?,
                    capture_node(matched, "sum")?,
                    capture_node(matched, "sq")?,
                ];
                let mut private = vec![
                    capture_value(matched, "nrm")?,
                    capture_value(matched, "sum")?,
                    capture_value(matched, "sq")?,
                ];
                let epsilon = if with_epsilon {
                    removed.push(capture_node(matched, "biased")?);
                    private.push(capture_value(matched, "biased")?);
                    let Some(epsilon) = scalar_float(graph, capture_value(matched, "eps")?, dtype)
                    else {
                        return Ok(None);
                    };
                    // A one-element epsilon of higher rank broadcasts the
                    // output to more dimensions than `x` has.
                    let eps = capture_value(matched, "eps")?;
                    let eps_rank = match graph.initializers().get(&eps) {
                        Some(WeightRef::Inline(tensor)) => tensor.dims.len(),
                        _ => return Ok(None),
                    }
                    .max(graph.value(eps).shape().len());
                    if eps_rank > graph.value(x).shape().len() {
                        return Ok(None);
                    }
                    Some(epsilon)
                } else {
                    None
                };
                if private.iter().any(|&value| {
                    graph.value(value).is_graph_output() || graph.consumers(value).len() != 1
                }) {
                    return Ok(None);
                }
                let Some(axis) = Self::reduce_axis(graph, graph.node(removed[1])) else {
                    return Ok(None);
                };
                let shape = graph.value(x).shape();
                let rank = shape.len() as i64;
                let length = (-rank..rank)
                    .contains(&axis)
                    .then(|| shape[axis.rem_euclid(rank.max(1)) as usize].as_static())
                    .flatten();
                if !length.is_some_and(|length| (1..=256).contains(&length)) {
                    return Ok(None);
                }
                Ok(Some((
                    capture_node(matched, "out")?,
                    removed,
                    x,
                    axis,
                    epsilon,
                )))
            },
            |graph, (div_id, removed, x, axis, epsilon)| {
                let mut lpnorm = graph.node(div_id).clone();
                lpnorm.op_type = "LpNormalization".to_string();
                lpnorm.set_domain(String::new());
                lpnorm.version = None;
                lpnorm.set_inputs(vec![Some(x)]);
                lpnorm.attributes.clear();
                lpnorm.attributes.insert("p".into(), Attribute::Int(2));
                lpnorm
                    .attributes
                    .insert("axis".into(), Attribute::Int(axis));
                lpnorm
                    .attributes
                    .insert("fused_reduce_chain".into(), Attribute::Int(1));
                lpnorm
                    .attributes
                    .insert("fused_square_rounded".into(), Attribute::Int(1));
                if let Some(epsilon) = epsilon {
                    lpnorm
                        .attributes
                        .insert("fused_epsilon".into(), Attribute::Float(epsilon));
                }
                graph.replace_node(div_id, lpnorm);
                for node in removed {
                    graph.remove_node(node);
                }
            },
        )
    }
}

/// The finite value of a one-element inline initializer of `dtype`.
fn scalar_float(graph: &Graph, value: ValueId, dtype: DataType) -> Option<f32> {
    let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&value) else {
        return None;
    };
    if tensor.dtype != dtype || tensor.numel() != 1 {
        return None;
    }
    let bytes = &tensor.data;
    let value = match dtype {
        DataType::Float32 => f32::from_le_bytes(bytes.get(..4)?.try_into().ok()?),
        DataType::Float16 => {
            half::f16::from_bits(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?)).to_f32()
        }
        DataType::BFloat16 => {
            half::bf16::from_bits(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?)).to_f32()
        }
        _ => return None,
    };
    value.is_finite().then_some(value)
}

/// Fold the standalone gate chains that feed a gated-delta `LinearAttention`
/// (Gated DeltaNet, Qwen3.5 / Qwen3-Next hybrid family) into the CUDA
/// `LinearAttention` kernel itself, so the per-layer decode graph loses a handful
/// of tiny elementwise nodes per layer:
///
/// * **`beta = Sigmoid(x)`** — the delta-rule mixing gate. The kernel already
///   consumes `beta`; the fold rewires it onto the pre-`Sigmoid` value and marks
///   [`FUSE_BETA_SIGMOID_ATTR`], so the kernel applies the sigmoid inline.
/// * **`g = exp(neg_exp_A · Softplus(a + dt_bias))`** — the per-head decay gate.
///   The exported chain is `Add(a, dt_bias) → Softplus → Mul(neg_exp_A, ·) →
///   [Cast]`, feeding the kernel's `exp`. The fold rewires the decay slot onto
///   `a`, appends `dt_bias` and `neg_exp_A` as trailing inputs, and marks
///   [`FUSE_DECAY_SOFTPLUS_ATTR`]; the kernel recomputes the whole chain.
///
/// ## Byte-identity
///
/// The kernel reproduces each folded op's device function bit-for-bit
/// (`la_sigmoid`/`la_softplus` mirror `op_sigmoid`/`op_softplus`) **and** rounds
/// every intermediate through the storage dtype (`round_store<T>`) exactly where
/// the standalone `Add`/`Softplus`/`Mul`/`Sigmoid` kernels round. So on the fp32
/// text export (chain runs in f32, rounding is a no-op) and the fp16-I/O hybrid
/// (chain rounds to f16 at every op boundary) greedy tokens stay identical. The
/// fold is refused unless every folded operand shares the kernel's I/O dtype, so
/// a dtype-changing `Cast` is never silently skipped.
///
/// ## Generality and safety
///
/// The match is purely structural — driven by op type, single-consumer /
/// no-escape topology, and which `Mul`/`Add` operand is a graph initializer — so
/// it fires for any head count and layer count and never bakes in a Qwen3.5
/// shape. Each rewritten gate requires its whole chain to be single-consumer and
/// not a graph output, so no value another node still observes is removed. When
/// any condition fails the gate is left exactly as exported.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaLinearAttentionGatingFusion;

/// Environment opt-out for [`CudaLinearAttentionGatingFusion`], mirroring the
/// other CUDA-fusion switches. Any value other than unset/empty/`0` restores the
/// exact exported (unfused) gate chains — for A/B measurement or rollback.
const LINEAR_ATTENTION_GATING_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_LINATTN_GATING_FUSION";

fn linear_attention_gating_disabled() -> bool {
    crate::bench_tuning::var_os(LINEAR_ATTENTION_GATING_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// A `Sigmoid` gate folded into the kernel: `sigmoid_id` is removed and the
/// beta slot is rewired onto `raw` (its pre-`Sigmoid` source).
struct BetaSigmoidFold {
    sigmoid_id: NodeId,
    raw: ValueId,
}

/// A decay `Softplus` chain folded into the kernel.
struct DecaySoftplusFold {
    /// Pre-chain activation `a` (the `Add`'s non-initializer operand).
    a: ValueId,
    dt_bias: ValueId,
    /// The decay coefficient operand passed in the kernel's `neg_exp_A` slot.
    /// When `fuse_neg_exp` is false this is the precomputed `neg_exp_A`
    /// initializer; when true it is the raw `A_log` initializer and the kernel
    /// folds the `Neg(Exp(A_log))` constant chain inline.
    neg_exp_a: ValueId,
    /// Whether the exported `neg_exp_A = Neg(Exp(A_log))` constant chain was also
    /// absorbed (so `neg_exp_a` above is `A_log`).
    fuse_neg_exp: bool,
    /// Chain nodes to delete, consumer-first so each is orphaned before removal.
    dead: Vec<NodeId>,
}

impl CudaLinearAttentionGatingFusion {
    /// A `LinearAttention` node (standard or `com.microsoft` domain) with at
    /// least the `q, k, v, past, decay, beta` slots and no trajectory output.
    fn is_gated_delta_la(node: &Node) -> bool {
        node.op_type == "LinearAttention"
            && matches!(node.domain(), MICROSOFT_DOMAIN | "" | "ai.onnx")
            && node.inputs().len() >= 6
            && node.outputs().len() == 2
    }

    /// Match `beta = Sigmoid(raw)` where `raw` shares `io_dtype`.
    fn match_beta_sigmoid(
        graph: &Graph,
        session: &MatchSession<'_>,
        beta: ValueId,
        la_id: NodeId,
        io_dtype: DataType,
    ) -> OptimizerResult<Option<BetaSigmoidFold>> {
        if graph.outputs().contains(&beta) || graph.consumers(beta) != [la_id] {
            return Ok(None);
        }
        let Some(sigmoid_id) = graph.value(beta).producer() else {
            return Ok(None);
        };
        let Some(matched) = session.match_at(
            &BETA_GATE,
            sigmoid_id,
            MatchOptions {
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )?
        else {
            return Ok(None);
        };
        let raw = capture_value(&matched, "raw")?;
        Ok((graph.value(raw).dtype() == io_dtype).then_some(BetaSigmoidFold { sigmoid_id, raw }))
    }

    /// Match `decay = [Cast](Mul(neg_exp_A, Softplus(Add(a, dt_bias))))` with an
    /// optional identity `Cast` tail, every intermediate single-consumer and of
    /// `io_dtype`, `dt_bias` a graph initializer, and `neg_exp_A` either a graph
    /// initializer or the foldable `Neg(Exp(A_log))` constant chain.
    fn match_decay_softplus(
        graph: &Graph,
        session: &MatchSession<'_>,
        decay: ValueId,
        la_id: NodeId,
        io_dtype: DataType,
    ) -> OptimizerResult<Option<DecaySoftplusFold>> {
        let Some(root) = graph.value(decay).producer() else {
            return Ok(None);
        };
        for (index, pattern) in DECAY_GATES.iter().enumerate() {
            let matched = session.match_at_where(
                pattern,
                root,
                MatchOptions {
                    budget_scope: MatchBudgetScope::Root,
                    ..Default::default()
                },
                |matched| {
                    for &node in matched.nodes() {
                        for output in graph.node(node).output_values() {
                            let consumers = graph.consumers(output);
                            if graph.outputs().contains(&output)
                                || consumers.len() != 1
                                || (consumers[0] != la_id
                                    && !matched.nodes().contains(&consumers[0]))
                            {
                                return Ok(false);
                            }
                        }
                    }
                    for name in ["bias", "c"] {
                        let value = capture_value(matched, name)?;
                        if !graph.initializers().contains_key(&value)
                            || graph.value(value).dtype() != io_dtype
                        {
                            return Ok(false);
                        }
                    }
                    let a = capture_value(matched, "a")?;
                    let product = capture_value(matched, "product")?;
                    // The kernel indexes both constants by the decay's last
                    // axis, so fold only when the chain keeps `a`'s shape and
                    // each constant is one value per element of that axis.
                    let a_shape = graph.value(a).tensor_shape();
                    let Some(last) = a_shape.and_then(|shape| shape.last().cloned()) else {
                        return Ok(false);
                    };
                    if graph.value(decay).tensor_shape() != a_shape {
                        return Ok(false);
                    }
                    for name in ["bias", "c"] {
                        let value = capture_value(matched, name)?;
                        match graph.value(value).tensor_shape().map(Vec::as_slice) {
                            Some([dim]) if *dim == last => {}
                            _ => return Ok(false),
                        }
                    }
                    Ok(graph.value(a).dtype() == io_dtype
                        && (graph.node(root).op_type != "Cast"
                            || graph.value(product).dtype() == io_dtype))
                },
            )?;
            if let Some(matched) = matched {
                return Ok(Some(DecaySoftplusFold {
                    a: capture_value(&matched, "a")?,
                    dt_bias: capture_value(&matched, "bias")?,
                    neg_exp_a: capture_value(&matched, "c")?,
                    fuse_neg_exp: index == 1,
                    dead: matched.nodes().iter().rev().copied().collect(),
                }));
            }
        }
        Ok(None)
    }
}

impl OptimizationPass for CudaLinearAttentionGatingFusion {
    fn name(&self) -> &str {
        "CudaLinearAttentionGatingFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        // The fold adds kernel-private inputs and attributes that a serialized
        // graph (EP context export) cannot express on the standard op.
        if linear_attention_gating_disabled() || ctx.requires_serializable_graph() {
            return Ok(());
        }
        let la_ids: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| Self::is_gated_delta_la(node).then_some(id))
            .collect();
        let session = MatchSession::new(graph)?;
        let mut plans = Vec::new();
        for la_id in la_ids {
            let Some(la) = graph.try_node(la_id) else {
                continue;
            };
            // The kernel widens every input to f32 and rounds folded gates back
            // through this storage dtype, so all folded operands must match it.
            let Some(io_dtype) = la.inputs()[0].map(|v| graph.value(v).dtype()) else {
                continue;
            };
            let beta_slot = la.inputs().get(5).copied().flatten();
            let decay_slot = la.inputs().get(4).copied().flatten();
            // A rewired gate must feed exactly the slot being rewritten; a
            // value shared with another slot keeps its producer.
            let single_use = |value: ValueId| {
                la.inputs()
                    .iter()
                    .filter(|&&input| input == Some(value))
                    .count()
                    == 1
            };
            let beta_slot = beta_slot.filter(|&value| single_use(value));
            let decay_slot = decay_slot.filter(|&value| single_use(value));
            // Only fold decay when no trailing operands are present yet, so the
            // rewrite owns input slots 6/7.
            let decay_foldable = la.inputs().len() == 6;

            let beta_fold = match beta_slot {
                Some(beta) => Self::match_beta_sigmoid(graph, &session, beta, la_id, io_dtype)?,
                None => None,
            };
            let decay_fold = if decay_foldable {
                match decay_slot {
                    Some(decay) => {
                        Self::match_decay_softplus(graph, &session, decay, la_id, io_dtype)?
                    }
                    None => None,
                }
            } else {
                None
            };
            if beta_fold.is_none() && decay_fold.is_none() {
                continue;
            }
            plans.push((la_id, beta_fold, decay_fold));
        }
        let changed = !plans.is_empty();
        for (la_id, beta_fold, decay_fold) in plans {
            let la = graph.node(la_id);
            let mut new_la = la.clone();
            let mut dead = Vec::new();
            if let Some(fold) = beta_fold {
                new_la.set_input(5, Some(fold.raw));
                new_la
                    .attributes
                    .insert(FUSE_BETA_SIGMOID_ATTR.into(), Attribute::Int(1));
                dead.push(fold.sigmoid_id);
            }
            if let Some(fold) = decay_fold {
                new_la.set_input(4, Some(fold.a));
                new_la.push_input(Some(fold.dt_bias));
                new_la.push_input(Some(fold.neg_exp_a));
                new_la
                    .attributes
                    .insert(FUSE_DECAY_SOFTPLUS_ATTR.into(), Attribute::Int(1));
                if fold.fuse_neg_exp {
                    new_la
                        .attributes
                        .insert(FUSE_NEG_EXP_ATTR.into(), Attribute::Int(1));
                }
                dead.extend(fold.dead);
            }
            graph.replace_node(la_id, new_la);
            graph.remove_nodes(&dead);
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

/// Drop the redundant `Cast` pairs that some exporters (e.g. Phi-4-mini,
/// Muse-Glimmer) wrap around every simplified-layer-norm / RMS-norm, running the
/// norm directly on its narrow (fp16 or bf16) activations instead.
///
/// ## The pattern
///
/// Certain decoders export each `SimplifiedLayerNormalization` /
/// `SkipSimplifiedLayerNormalization` / `RMSNormalization` in fp32: each narrow
/// (fp16 or bf16) activation input is preceded by a `Cast(narrow → fp32)`, and
/// each fp32 result is followed by a `Cast(fp32 → narrow)` back to the residual
/// stream. A 32-layer fp16 decoder emits ~256 of these tiny `Cast` kernels per
/// token; a 52-layer bf16 decoder such as Muse-Glimmer emits ~624 (a `Cast`
/// pair around every one of its 312 RMS-norms) — a per-token launch/round-trip
/// cost that is pure overhead. Models like Qwen2.5 instead run the same norm in
/// their native storage dtype with **no** surrounding casts.
///
/// ## Where the win lands
///
/// Removing the casts shrinks the graph and drops hundreds of kernels per
/// token. On the **eager** decode path each removed kernel is a saved launch
/// (measured on Phi-4-mini/H200: ~25 %). On a **CUDA-graph captured** decode
/// step, replay amortizes per-kernel launch overhead, so for a norm count that
/// is a small slice of the graph (Phi's fp16 path) captured throughput is flat
/// within noise. But when the cast kernels themselves dominate captured GPU
/// time — Muse-Glimmer's 626 casts/token are ~40 % of decode, each reading and
/// writing the full hidden state — removing them removes real memory traffic
/// from every replay, which is a direct captured-path speedup.
///
/// ## The rewrite
///
/// For a matching norm this pass rewires each activation input to the narrow
/// value feeding its `Cast`, retypes the consumed norm outputs to that same
/// narrow dtype, and bypasses/deletes the surrounding `Cast` nodes. The CUDA
/// norm kernels already accept fp16/bf16 activations with fp32 accumulation (and
/// either a narrow or fp32 `gamma`/`scale`), so the fp32 scale weight is left
/// untouched — the arithmetic is the same fp32-accumulate / narrow-rounded
/// scheme those kernels use for natively fp16/bf16 models. (Muse-Glimmer's RMS
/// scale is a constant `Cast(weight_bf16 → fp32) + 1` expression on input 1,
/// which is not an activation index and so is left exactly as exported.)
///
/// ## Generality and safety
///
/// The rewrite is driven purely by topology + tensor dtypes, never by model
/// identity:
/// * the node is a simplified-layer-norm / RMS-norm in its expected domain;
/// * every activation data input is produced by a `Cast(→ fp32)` whose source
///   is the **same** narrow float dtype (fp16 or bf16), and weights are
///   producer-less initializers or non-activation inputs, so they never match
///   and are left alone;
/// * every consumed norm output feeds only `Cast(→ narrow)` nodes (matching the
///   activation dtype) and is not a graph output;
/// * an optional norm bias is required absent (kept conservative).
///
/// When any condition fails the norm is left exactly as exported. Input `Cast`
/// nodes are deleted only once they are provably orphaned, so a `Cast` shared
/// with another consumer stays intact.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaDropNormalizationCasts;

/// Environment opt-out for [`CudaDropNormalizationCasts`], mirroring the other
/// CUDA-fusion switches. Any value other than unset/empty/`0` restores the
/// exact exported cast-wrapped normalization form (for A/B measurement or
/// rollback).
const NORM_CAST_FOLD_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_NORM_CAST_FOLD";

pub(crate) fn norm_cast_fold_disabled() -> bool {
    crate::bench_tuning::var_os(NORM_CAST_FOLD_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// A planned rewrite of one cast-wrapped normalization node.
struct NormCastFoldPlan {
    node_id: NodeId,
    /// The narrow activation storage dtype (fp16 or bf16) the norm is rewired to
    /// run on directly. Every un-cast activation input and every retyped output
    /// share this dtype.
    narrow_dtype: DataType,
    /// Full input vector with each cast activation input rewired to the pre-cast
    /// narrow (fp16/bf16) source value.
    new_inputs: Vec<Option<ValueId>>,
    /// Norm outputs to retype from fp32 to the narrow activation dtype (the
    /// consumed float results).
    retyped_outputs: Vec<ValueId>,
    /// `(cast_output, norm_output, cast_node)` triples: downstream uses of
    /// `cast_output` are moved onto `norm_output` and the `Cast` is deleted.
    output_cast_bypass: Vec<(ValueId, ValueId, NodeId)>,
    /// Input `Cast` nodes to delete once they are left with no consumers.
    dead_input_casts: Vec<NodeId>,
}

impl OptimizationPass for CudaDropNormalizationCasts {
    fn name(&self) -> &str {
        "CudaDropNormalizationCasts"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        if norm_cast_fold_disabled() {
            return Ok(());
        }
        // Fold one norm at a time, re-planning against the live graph. Adjacent
        // layers share a residual `Cast`, so folding one layer moves the value
        // its neighbour's plan referenced; re-planning after every rewrite keeps
        // every source value current. Each fold deletes at least one `Cast`, so
        // the loop strictly shrinks the graph and always terminates.
        let mut changed = false;
        loop {
            let session = MatchSession::new(graph)?;
            let casts = cast_index(&session)?;
            let candidates: Vec<NodeId> = graph
                .nodes()
                .iter()
                .filter_map(|(id, node)| Self::activation_input_indices(node).map(|_| id))
                .collect();
            let Some(plan) = candidates
                .into_iter()
                .find_map(|id| self.plan_fold(graph, id, &casts))
            else {
                break;
            };
            self.apply_fold(graph, plan);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaDropNormalizationCasts {
    fn apply_fold(&self, graph: &mut Graph, plan: NormCastFoldPlan) {
        // 1. Rewire the norm onto its pre-cast fp16 activation inputs.
        let mut node = graph.node(plan.node_id).clone();
        node.set_inputs(plan.new_inputs);
        // `RMSNormalization` (ai.onnx opset 23) is the one supported norm whose
        // output element type follows the *scale* (`V`), not the activation `X`
        // (`T`) — see the ONNX schema and `rms_norm` in the shape-inference
        // crate. Muse-Glimmer keeps an f32 scale (`Add(Cast(weight_bf16→f32), 1)`)
        // even for its bf16 activations, so re-running shape inference after this
        // pass would clobber the narrow output we just retyped back to f32 (the
        // scale dtype), leaving a bf16-in / f32-out norm the kernel rejects.
        // `SimplifiedLayerNormalization` is the identical operation (RMS scaling,
        // no mean subtraction) whose output follows `X`; both ops map to the same
        // fused `RmsNormKernel` on the CUDA and CPU EPs (see
        // `kernels/mod.rs`). Converting the folded node preserves the exact
        // arithmetic (fp32 accumulation, f32 scale, single round-to-nearest-even
        // on the narrow output — byte-identical to the removed `Cast`) while
        // letting inference keep the narrow output dtype.
        if node.op_type == "RMSNormalization" && matches!(node.domain(), "" | "ai.onnx") {
            node.op_type = "SimplifiedLayerNormalization".into();
        }
        graph.replace_node(plan.node_id, node);

        // 2. Retype the consumed float outputs to the narrow activation dtype to
        //    match the inputs.
        for output in plan.retyped_outputs {
            graph.value_mut(output).set_dtype(plan.narrow_dtype);
        }

        // 3. Bypass and delete the output `Cast` nodes.
        for (cast_output, norm_output, cast_id) in plan.output_cast_bypass {
            graph.replace_all_uses(cast_output, norm_output);
            graph.remove_node(cast_id);
        }

        // 4. Delete the input `Cast` nodes that are now orphaned.
        for cast_id in plan.dead_input_casts {
            if let Some(cast) = graph.try_node(cast_id) {
                let cast_output = cast
                    .outputs()
                    .first()
                    .copied()
                    .flatten()
                    .expect("Cast has one present output");
                if graph.consumers(cast_output).is_empty()
                    && !graph.value(cast_output).is_graph_output()
                {
                    graph.remove_node(cast_id);
                }
            }
        }
    }
}

impl CudaDropNormalizationCasts {
    /// The activation (non-weight) input indices for a supported simplified
    /// layer-norm, or `None` if the node is not one. `SkipSimplified*` takes
    /// `(input, skip, gamma[, bias])`; the plain `Simplified*` / `RMSNormalization`
    /// take `(X, scale)`. Only the data inputs are candidates for un-casting; the
    /// weight (`gamma` / `scale`) and any bias are left untouched (they may be
    /// producer-less initializers or a constant `weight + 1` scale expression).
    fn activation_input_indices(node: &nxrt_ir::Node) -> Option<&'static [usize]> {
        match (node.op_type.as_str(), node.domain()) {
            ("SkipSimplifiedLayerNormalization", MICROSOFT_DOMAIN) => Some(&[0, 1]),
            ("SimplifiedLayerNormalization", "" | "ai.onnx") => Some(&[0]),
            ("RMSNormalization", "" | "ai.onnx")
                if node
                    .attr("stash_type")
                    .is_none_or(|attribute| attribute.as_int() == Some(1)) =>
            {
                Some(&[0])
            }
            _ => None,
        }
    }

    /// If `value` is produced by a `Cast(narrow → fp32)` where `narrow` is a
    /// narrow float storage dtype (fp16 or bf16), return the `Cast` node, its
    /// narrow source value, and that narrow dtype.
    fn fp32_cast_from_narrow(
        &self,
        graph: &Graph,
        value: ValueId,
        casts: &CastIndex,
    ) -> Option<(NodeId, ValueId, DataType)> {
        let producer = graph.try_value(value)?.producer()?;
        let &(source, output) = casts.get(&producer)?;
        if output != value {
            return None;
        }
        let node = graph.try_node(producer)?;
        if cast_target(node)? != DataType::Float32 {
            return None;
        }
        let source_dtype = graph.try_value(source)?.dtype();
        if source_dtype != DataType::Float16 && source_dtype != DataType::BFloat16 {
            return None;
        }
        Some((producer, source, source_dtype))
    }

    fn plan_fold(
        &self,
        graph: &Graph,
        node_id: NodeId,
        casts: &CastIndex,
    ) -> Option<NormCastFoldPlan> {
        let node = graph.try_node(node_id)?;
        let activation_indices = Self::activation_input_indices(node)?;

        // A norm bias (index 3 for the skip form) is left conservatively alone.
        if node.op_type == "SkipSimplifiedLayerNormalization"
            && node.inputs().get(3).copied().flatten().is_some()
        {
            return None;
        }

        // A narrowed `RMSNormalization` is rewritten to `SimplifiedLayerNormalization`
        // (identical arithmetic, output follows `X`) so shape inference keeps the
        // narrow output dtype. That synonym only carries the single normalized
        // output, so decline any `RMSNormalization` that also emits the optional
        // `InvStdDev` stat (whose f32 dtype the synonym's inference would not
        // preserve). Muse-Glimmer's decode norms emit only `Y`.
        if node.op_type == "RMSNormalization" && node.outputs().len() != 1 {
            return None;
        }

        // Every activation input must be a narrow (fp16/bf16) → fp32 `Cast`;
        // rewire it to the narrow source. All activation inputs must share the
        // same narrow dtype.
        let mut new_inputs = node.inputs().to_vec();
        let mut dead_input_casts = Vec::new();
        let mut narrow_dtype: Option<DataType> = None;
        for &index in activation_indices {
            let value = node.inputs().get(index).copied().flatten()?;
            let (cast_id, source, source_dtype) =
                self.fp32_cast_from_narrow(graph, value, casts)?;
            if *narrow_dtype.get_or_insert(source_dtype) != source_dtype {
                return None;
            }
            new_inputs[index] = Some(source);
            dead_input_casts.push(cast_id);
        }
        let narrow_dtype = narrow_dtype?;

        // Every consumed float output must feed only `Cast(→ narrow)` nodes,
        // where `narrow` matches the activation dtype.
        let mut retyped_outputs = Vec::new();
        let mut output_cast_bypass = Vec::new();
        for output in node.output_values() {
            if graph.value(output).is_graph_output() {
                return None;
            }
            let consumers = graph.consumers(output);
            if consumers.is_empty() {
                continue;
            }
            for consumer in &consumers {
                let cast = graph.try_node(*consumer)?;
                let &(source, cast_output) = casts.get(consumer)?;
                debug_assert_eq!(source, output);
                if cast_target(cast)? != narrow_dtype
                    || StandaloneCudaRewrite::protects_uses_of(graph, cast_output)
                {
                    return None;
                }
                output_cast_bypass.push((cast_output, output, *consumer));
            }
            retyped_outputs.push(output);
        }

        // The primary (normalized) output must actually be one we retyped; the
        // kernel requires the output dtype to match the narrow input dtype.
        let primary = node.outputs().first().copied().flatten()?;
        if !retyped_outputs.contains(&primary) {
            return None;
        }

        Some(NormCastFoldPlan {
            node_id,
            narrow_dtype,
            new_inputs,
            retyped_outputs,
            output_cast_bypass,
            dead_input_casts,
        })
    }
}

/// Opt-in switch for [`CudaSkipRmsNormFusion`]. The fold is **off by default**:
/// it is byte-exact but, on a launch-amortized CUDA-graph decode (the production
/// path), collapsing the residual `Add` + norm into one `SkipSimplifiedLayerNorm`
/// launch measured a small *regression* on H200 (~-1.7%, 47.9 -> 47.1 tok/s),
/// matching the established finding (#898/#899) that M=1 decode sits at its
/// launch-amortized latency floor, so node-collapse recovers ~0 and the single
/// heavier skip kernel is net-negative. The kernel itself is proven byte-exact
/// and kept for future bf16 GEMV-prologue fusion work; the fold is retained,
/// gated off, purely for A/B measurement. Set to a non-empty, non-`0` value to
/// enable it (e.g. on a bandwidth-bound device where the trade may flip).
const SKIP_RMSNORM_FUSION_ENABLE_ENV: &str = "ONNX_GENAI_CUDA_ENABLE_SKIP_RMSNORM_FUSION";

fn skip_rmsnorm_fusion_enabled() -> bool {
    crate::bench_tuning::var_os(SKIP_RMSNORM_FUSION_ENABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Collapse a residual `Add(a, b) → SimplifiedLayerNormalization(sum, gamma)`
/// seam into a single `com.microsoft::SkipSimplifiedLayerNormalization`, deleting
/// the standalone `Add` and norm launches.
///
/// ## Why this is byte-exact (and only for bf16)
///
/// The native bf16 `SkipSimplifiedLayerNormalization` kernel
/// (`skip_rmsnorm_bf16`) rounds the residual sum to bf16 **before** the RMS
/// reduction — bit-for-bit what a standalone bf16 `Add` writes
/// (`__float2bfloat16_rn(f32(a) + f32(b))`) — and reuses the identical
/// `rmsnorm_bf16` block-tree reduction. So the fused node produces exactly the
/// same `y` (normalized output) and `sum` (residual reused by the next layer) as
/// running the two ops separately; greedy tokens are unchanged. The residual
/// `sum` value is reused in place, so the next block's residual `Add` transparently
/// consumes the fused node's output.
///
/// This holds **only for bf16**: the fp16 skip kernels use a warp reduction whose
/// order differs from `Add(f16)` + `rmsnorm_f16`, so folding fp16 here would not
/// be byte-exact (that path is instead handled, into the neighbouring GEMVs, by
/// [`CudaSkipRmsNormMatMulFusion`], which explicitly requires fp16). f32 has no
/// fused Skip kernel gain worth the risk. The pass therefore fires only when the
/// residual and gamma are bf16/f32 over bf16 activations, and defers to the f32
/// staging fallback for anything exotic (bias, broadcast skip). Off by default;
/// enable for A/B with `ONNX_GENAI_CUDA_ENABLE_SKIP_RMSNORM_FUSION` (see that env
/// const for the H200 regression rationale).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaSkipRmsNormFusion;

struct SkipRmsNormFoldPlan {
    add_id: NodeId,
    norm_id: NodeId,
    a: ValueId,
    b: ValueId,
    gamma: ValueId,
    normalized_out: ValueId,
    residual_sum: ValueId,
    epsilon: f32,
    stat_shape: nxrt_ir::Shape,
}

impl OptimizationPass for CudaSkipRmsNormFusion {
    fn name(&self) -> &str {
        "CudaSkipRmsNormFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        if !skip_rmsnorm_fusion_enabled() {
            return Ok(());
        }
        let changed = SKIP_RMSNORM.rewrite(
            graph,
            |graph, matched| {
                Ok(self.plan_fold(
                    graph,
                    capture_node(matched, "out")?,
                    capture_node(matched, "sum")?,
                ))
            },
            |graph, plan| {
                // Delete the `Add` first, leaving its output value alive (its other
                // consumer — the next block's residual add — keeps it referenced) but
                // producer-less, so the skip node can reclaim it as `sum` output[3].
                graph.remove_node(plan.add_id);

                let mean_v = graph.create_value(DataType::Float32, plan.stat_shape.clone());
                let invstd_v = graph.create_value(DataType::Float32, plan.stat_shape.clone());

                let mut skip = Node::new(
                    NodeId(0),
                    "SkipSimplifiedLayerNormalization",
                    vec![Some(plan.a), Some(plan.b), Some(plan.gamma)],
                    vec![plan.normalized_out, mean_v, invstd_v, plan.residual_sum],
                );
                skip.set_domain(MICROSOFT_DOMAIN);
                skip.attributes
                    .insert("epsilon".into(), Attribute::Float(plan.epsilon));
                // Reuse the norm's NodeId (and reclaim `normalized_out`/`residual_sum`
                // producers) by replacing the norm node in place.
                graph.replace_node(plan.norm_id, skip);
                graph.ensure_opset_import(MICROSOFT_DOMAIN, 1);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaSkipRmsNormFusion {
    fn plan_fold(
        &self,
        graph: &Graph,
        norm_id: NodeId,
        add_id: NodeId,
    ) -> Option<SkipRmsNormFoldPlan> {
        let norm = graph.try_node(norm_id)?;
        if !norm.is_default_domain() || !norm.overload.is_empty() || norm.has_runtime_artifact() {
            return None;
        }
        if let Some(attr) = norm.attr("stash_type")
            && attr.as_int() != Some(1)
        {
            return None;
        }
        // Only the single normalized output; a norm that also emits stats is left
        // alone (the folded kernel's stats are unused placeholders).
        if norm.outputs().len() != 1 || norm.inputs().len() < 2 {
            return None;
        }
        let norm_input = norm.inputs()[0]?;
        let gamma = norm.inputs()[1]?;
        if norm.inputs().get(2).copied().flatten().is_some() {
            return None; // no bias slot support in the byte-exact fused path
        }
        let normalized_out = norm.outputs().first().copied().flatten()?;
        if graph.value(normalized_out).is_graph_output() {
            return None;
        }
        // The fused kernel is byte-exact only for bf16 activations and outputs
        // (standalone `RMSNormalization` with fp32 scale can emit an fp32 output,
        // whereas `SkipSimplifiedLayerNormalization` always matches `X`'s dtype).
        if graph.value(norm_input).dtype() != DataType::BFloat16
            || graph.value(normalized_out).dtype() != DataType::BFloat16
        {
            return None;
        }
        // gamma must be bf16 or f32 (a final multiplicand only; both are read at
        // full precision by the kernel).
        let gamma_dtype = graph.value(gamma).dtype();
        if gamma_dtype != DataType::BFloat16 && gamma_dtype != DataType::Float32 {
            return None;
        }

        let add = graph.try_node(add_id)?;
        if !add.is_default_domain() || !add.overload.is_empty() || add.has_runtime_artifact() {
            return None;
        }
        let a = add.inputs()[0]?;
        let b = add.inputs()[1]?;
        let residual_sum = add.outputs().first().copied().flatten()?;
        if residual_sum != norm_input || graph.value(residual_sum).is_graph_output() {
            return None;
        }
        // Both residual operands must be dense bf16 with identical shapes (no
        // broadcast), so the fused kernel's per-element bf16-rounded add matches
        // the standalone `Add(bf16)` bit-for-bit.
        let a_meta = graph.value(a);
        let b_meta = graph.value(b);
        let sum_meta = graph.value(residual_sum);
        if a_meta.dtype() != DataType::BFloat16 || b_meta.dtype() != DataType::BFloat16 {
            return None;
        }
        if a_meta.shape() != sum_meta.shape() || b_meta.shape() != sum_meta.shape() {
            return None;
        }
        // The hidden (last) dim must be known; per-group stat outputs then span
        // the leading dims. `SkipSimplifiedLayerNormalization` requires a 1-D
        // `[hidden]` scale vector (standalone `RMSNormalization` accepts `[1, hidden]`).
        let hidden_dim = *sum_meta.shape().last()?;
        if graph.value(gamma).tensor_shape().map(Vec::as_slice) != Some(&[hidden_dim]) {
            return None;
        }
        let last_axis = (sum_meta.shape().len() - 1) as i64;
        if let Some(attr) = norm.attr("axis") {
            let axis = attr.as_int()?;
            if axis != -1 && axis != last_axis {
                return None;
            }
        }
        let stat_shape: nxrt_ir::Shape = sum_meta.shape()[..sum_meta.shape().len() - 1].to_vec();

        let epsilon = norm
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .unwrap_or(1e-5);

        Some(SkipRmsNormFoldPlan {
            add_id,
            norm_id,
            a,
            b,
            gamma,
            normalized_out,
            residual_sum,
            epsilon,
            stat_shape,
        })
    }
}

/// Read a `Cast` node's `to` attribute as a [`DataType`].
fn cast_target(node: &nxrt_ir::Node) -> Option<DataType> {
    let raw = node.attr("to").and_then(Attribute::as_int)?;
    DataType::from_onnx(raw as i32)
}

/// Fold a `Transpose` whose sole input is a constant initializer (weight) into
/// a pre-transposed constant initializer, deleting the per-step `Transpose`.
///
/// This is a classic generic rewrite driven purely by **topology + tensor
/// roles**, never by model identity: any `Transpose(const)` — a `Transpose`
/// node in the default/`ai.onnx` domain whose single input is a producer-less
/// graph initializer — is materialized once at EP claim/compile time into a new
/// inline initializer holding the permuted bytes, and its consumers are rewired
/// to that constant. The permutation is applied element-wise over the raw
/// little-endian bytes, so it is correct for every whole-byte element type and
/// any rank/`perm`.
///
/// The motivating case is a tied embedding / output head: an fp16 embedding
/// weight `[vocab, hidden]` is both `Gather`-ed for input embeddings and, for
/// the language-model head, `Transpose`-d to `[hidden, vocab]` and fed to a
/// dense `MatMul` every decode step. Re-transposing a multi-hundred-MB weight on
/// every token dominates native decode. Folding hoists that transpose out of the
/// step entirely. The original initializer is left intact for its other
/// consumers (e.g. the `Gather`), so tied weights stay correct.
///
/// Correctness guards (all shape/dtype-driven, no magic dimensions):
/// * single input, single output, default (`""`/`ai.onnx`) domain;
/// * input is a producer-less graph initializer with a fully static shape;
/// * element type is whole-byte (`byte_size > 0`, not sub-byte packed) so a
///   byte-wise permutation is exact — sub-byte packed weights are left untouched;
/// * `perm` (when present) is a valid permutation of the input axes; otherwise
///   the ONNX default (reversed axes) is used.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaFoldConstantTranspose;

struct TransposeFoldPlan {
    node: NodeId,
    output: ValueId,
    dtype: DataType,
    out_dims: Vec<usize>,
    bytes: Vec<u8>,
}

impl OptimizationPass for CudaFoldConstantTranspose {
    fn name(&self) -> &str {
        "CudaFoldConstantTranspose"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "Transpose"
                    && matches!(node.domain(), "" | "ai.onnx")
                    && node.inputs().len() == 1
                    && node.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut plans: Vec<TransposeFoldPlan> = Vec::new();
        for node_id in candidates {
            if let Some(plan) = self.plan_fold(graph, ctx, node_id) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            // Delete the Transpose; its output value survives because a consumer
            // (or graph-output slot) still references it, mirroring the generic
            // ConstantFolding rewrite. Then retype the surviving value to the
            // transposed shape and back it with the materialized constant.
            graph.remove_node(plan.node);
            if graph.try_value(plan.output).is_none() {
                continue;
            }
            let mut value = graph.value_mut(plan.output);
            value.set_dtype(plan.dtype);
            value.set_shape(static_shape(plan.out_dims.clone()));
            let tensor = TensorData::from_raw(plan.dtype, plan.out_dims, plan.bytes);
            graph.set_initializer(plan.output, WeightRef::Inline(tensor.into()));
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaFoldConstantTranspose {
    fn plan_fold(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        node_id: NodeId,
    ) -> Option<TransposeFoldPlan> {
        let node = graph.try_node(node_id)?;
        let input = node.inputs()[0]?;
        let output = node.outputs()[0]?;

        // The input must be an immutable, producer-less constant initializer.
        if graph.try_value(input)?.producer().is_some() {
            return None;
        }
        let weight = graph.initializers().get(&input)?;
        let dtype = weight.dtype();

        // Byte-wise permutation is only exact for whole-byte element types.
        // Sub-byte packed weights (int4/uint4/…) and string/undefined tensors
        // are left for a dtype-aware path rather than risk a wrong constant.
        let elem = dtype.byte_size();
        if elem == 0 || dtype.is_sub_byte() {
            return None;
        }

        let dims = weight.dims().to_vec();
        let rank = dims.len();
        let perm = transpose_perm(node, rank)?;

        let src = ctx.initializer_bytes(weight)?;
        let expected = dims.iter().product::<usize>().checked_mul(elem)?;
        if src.len() != expected {
            return None;
        }

        let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
        let bytes = permute_bytes(src, &dims, &perm, elem);

        Some(TransposeFoldPlan {
            node: node_id,
            output,
            dtype,
            out_dims,
            bytes,
        })
    }
}

/// Resolve a `Transpose` node's permutation, defaulting to the ONNX reversed
/// axes when `perm` is absent. Returns `None` if `perm` is present but not a
/// valid permutation of `0..rank`.
fn transpose_perm(node: &nxrt_ir::Node, rank: usize) -> Option<Vec<usize>> {
    match node.attr("perm").and_then(Attribute::as_ints) {
        None => Some((0..rank).rev().collect()),
        Some(perm) => {
            if perm.len() != rank {
                return None;
            }
            let mut axes: Vec<usize> = Vec::with_capacity(rank);
            let mut seen = vec![false; rank];
            for &p in perm {
                let p = usize::try_from(p).ok()?;
                if p >= rank || seen[p] {
                    return None;
                }
                seen[p] = true;
                axes.push(p);
            }
            Some(axes)
        }
    }
}

/// Materialize the transposed bytes for a row-major dense tensor.
///
/// Output axis `i` maps to input axis `perm[i]`; the element bytes are copied
/// verbatim, so this is correct for any whole-byte element type. An odometer
/// over the output coordinates advances the input offset incrementally, keeping
/// the cost a single linear pass with no per-element division.
fn permute_bytes(src: &[u8], dims: &[usize], perm: &[usize], elem: usize) -> Vec<u8> {
    let rank = dims.len();
    let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let total: usize = out_dims.iter().product();
    let mut dst = vec![0u8; total * elem];
    if total == 0 {
        return dst;
    }

    // Row-major input strides (in elements), then the stride each *output* axis
    // walks through the input.
    let mut in_strides = vec![0usize; rank];
    let mut stride = 1usize;
    for axis in (0..rank).rev() {
        in_strides[axis] = stride;
        stride *= dims[axis];
    }
    let out_in_stride: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();

    let mut coord = vec![0usize; rank];
    let mut in_off = 0usize;
    for out_index in 0..total {
        let dst_off = out_index * elem;
        let src_off = in_off * elem;
        dst[dst_off..dst_off + elem].copy_from_slice(&src[src_off..src_off + elem]);

        // Advance the odometer (last output axis fastest).
        for axis in (0..rank).rev() {
            coord[axis] += 1;
            in_off += out_in_stride[axis];
            if coord[axis] == out_dims[axis] {
                coord[axis] = 0;
                in_off -= out_in_stride[axis] * out_dims[axis];
            } else {
                break;
            }
        }
    }
    dst
}

/// Fold a `Cast` whose input is a producer-less constant initializer into a
/// pre-converted constant, removing the per-decode-step cast launch.
///
/// WHY: bf16 decoders that compute their RMS/layer norms in fp32 export, around
/// every norm, a `Cast(bf16→f32)` of the *constant* norm weight (`gamma`). That
/// cast recomputes the identical fp32 weight on every single token — pure launch
/// overhead in the decode step, which at M=1 is dominated by per-op dispatch
/// (kernel launch), not GPU math. Muse-Glimmer-30B has 208 such constant-weight
/// casts per step (four norms × 52 layers); hoisting them out of the step
/// removes 208 launches per token. The generic [`ConstantFolding`] pass caps at
/// 1024 elements (shape math only) and has no `Cast` evaluator, so weight-sized
/// casts reach it unfolded; this CUDA-scoped pass materializes them exactly.
///
/// Correctness: the fold is byte-identical to the runtime `Cast` kernel.
/// Widening (e.g. bf16→f32) is exact; narrowing to f16/bf16 uses `half`'s
/// round-to-nearest-even, matching the kernel's `__float2half_rn` /
/// `__float2bfloat16`. Only producer-less, statically-shaped, whole-byte float
/// initializers among {f16, bf16, f32, f64} are folded; every other case is
/// skipped (a safe no-op), never risking a wrong constant. The original
/// initializer is left intact for any other consumers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaFoldConstantCast;

/// Environment opt-out for [`CudaFoldConstantCast`], mirroring the other
/// CUDA-pass switches. Any value other than unset/empty/`0` restores the
/// exported per-step constant `Cast` launches (for A/B measurement or rollback).
const CONST_CAST_FOLD_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_CONST_CAST_FOLD";

fn const_cast_fold_disabled() -> bool {
    crate::bench_tuning::var_os(CONST_CAST_FOLD_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

struct CastFoldPlan {
    node: NodeId,
    output: ValueId,
    dtype: DataType,
    dims: Vec<usize>,
    bytes: Vec<u8>,
}

impl OptimizationPass for CudaFoldConstantCast {
    fn name(&self) -> &str {
        "CudaFoldConstantCast"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if const_cast_fold_disabled() {
            return Ok(());
        }
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "Cast"
                    && matches!(node.domain(), "" | "ai.onnx")
                    && node.inputs().len() == 1
                    && node.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut plans: Vec<CastFoldPlan> = Vec::new();
        for node_id in candidates {
            if let Some(plan) = self.plan_fold(graph, ctx, node_id) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            // Delete the Cast; its output value survives because a consumer (or
            // graph-output slot) still references it, mirroring the transpose
            // fold. Then retype the surviving value and back it with the
            // materialized constant.
            graph.remove_node(plan.node);
            if graph.try_value(plan.output).is_none() {
                continue;
            }
            let mut value = graph.value_mut(plan.output);
            value.set_dtype(plan.dtype);
            value.set_shape(static_shape(plan.dims.clone()));
            let tensor = TensorData::from_raw(plan.dtype, plan.dims, plan.bytes);
            graph.set_initializer(plan.output, WeightRef::Inline(tensor.into()));
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaFoldConstantCast {
    fn plan_fold(&self, graph: &Graph, ctx: &PassContext, node_id: NodeId) -> Option<CastFoldPlan> {
        let node = graph.try_node(node_id)?;
        let input = node.inputs()[0]?;
        let output = node.outputs()[0]?;

        // The input must be an immutable, producer-less constant initializer.
        if graph.try_value(input)?.producer().is_some() {
            return None;
        }
        let weight = graph.initializers().get(&input)?;
        let src_dtype = weight.dtype();
        let dst_dtype = DataType::from_onnx(node.attr("to").and_then(Attribute::as_int)? as i32)?;

        // Only whole-byte float element types are converted here; sub-byte and
        // non-float casts are left untouched rather than risk a wrong constant.
        if src_dtype.byte_size() == 0 || src_dtype.is_sub_byte() {
            return None;
        }
        let dims = weight.dims().to_vec();
        let src = ctx.initializer_bytes(weight)?;
        let expected = dims
            .iter()
            .product::<usize>()
            .checked_mul(src_dtype.byte_size())?;
        if src.len() != expected {
            return None;
        }
        // No-op cast (same dtype): let dead-node elimination handle it.
        if src_dtype == dst_dtype {
            return None;
        }
        let bytes = convert_float_bytes(src, src_dtype, dst_dtype)?;

        Some(CastFoldPlan {
            node: node_id,
            output,
            dtype: dst_dtype,
            dims,
            bytes,
        })
    }
}

/// Convert raw tensor bytes between float element types, matching the runtime
/// `Cast` kernel's rounding (round-to-nearest-even for narrowing, exact for
/// widening). Returns `None` for any element type outside {f16, bf16, f32, f64},
/// so an unsupported cast is skipped rather than mis-folded.
fn convert_float_bytes(src: &[u8], from: DataType, to: DataType) -> Option<Vec<u8>> {
    // Decode source into an f32 working value per element. f64 is decoded via
    // f32 to keep the kernel's `double` intermediate exactness for the float
    // set we support (f16/bf16/f32 all fit exactly in f32 and f64).
    let values: Vec<f64> = match from {
        DataType::Float32 => src
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        DataType::Float64 => src
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
        DataType::Float16 => src
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32() as f64)
            .collect(),
        DataType::BFloat16 => src
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_ne_bytes([c[0], c[1]])).to_f32() as f64)
            .collect(),
        _ => return None,
    };

    let mut out = Vec::with_capacity(values.len() * to.byte_size().max(1));
    match to {
        DataType::Float32 => {
            for v in values {
                out.extend_from_slice(&(v as f32).to_ne_bytes());
            }
        }
        DataType::Float64 => {
            for v in values {
                out.extend_from_slice(&v.to_ne_bytes());
            }
        }
        DataType::Float16 => {
            for v in values {
                out.extend_from_slice(&half::f16::from_f32(v as f32).to_bits().to_ne_bytes());
            }
        }
        DataType::BFloat16 => {
            for v in values {
                out.extend_from_slice(&half::bf16::from_f32(v as f32).to_bits().to_ne_bytes());
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Removes **identity** `Cast`/`CastLike` nodes whose output element type equals
/// their input element type (e.g. the ~90 `Float32 → Float32` casts per forward
/// this qwen3.5-hybrid export emits — pure launch overhead in an all-fp32
/// activation path).
///
/// Correctness: a same-dtype cast is a bitwise no-op (the runtime `cast_core`
/// kernel loads the source element and stores it back unchanged), so rewiring
/// every consumer of the cast output onto the pre-cast input and deleting the
/// node is **byte-identical**. The rewrite is shape/dtype-driven (no operator
/// pattern or model-specific constant): any `Cast` whose input and output share
/// a known element type qualifies, so it generalizes to every export.
///
/// Conservative guards:
/// * both the input and output element types must be *known* (never guess);
/// * the input slot must be present (a `CastLike`'s 2nd "like" input is ignored,
///   only slot 0 carries data);
/// * a cast whose output is a **graph output** is left intact, so the runtime's
///   output binding (by value id / name) is never disturbed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaDropIdentityCast;

/// Environment opt-out for [`CudaDropIdentityCast`], mirroring the other
/// CUDA-pass switches. Any value other than unset/empty/`0` restores the
/// exported identity `Cast` launches (for A/B measurement or rollback).
const IDENTITY_CAST_FOLD_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_IDENTITY_CAST_FOLD";

fn identity_cast_fold_disabled() -> bool {
    crate::bench_tuning::var_os(IDENTITY_CAST_FOLD_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

impl OptimizationPass for CudaDropIdentityCast {
    fn name(&self) -> &str {
        "CudaDropIdentityCast"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        if identity_cast_fold_disabled() {
            return Ok(());
        }
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                ((node.op_type == "Cast" || node.op_type == "CastLike")
                    && matches!(node.domain(), "" | "ai.onnx")
                    && !node.inputs().is_empty()
                    && node.outputs().len() == 1)
                    .then_some(id)
            })
            .collect();

        let mut changed = false;
        for node_id in candidates {
            // Re-read against the live graph so chained identity casts (cast of a
            // cast) collapse correctly as earlier rewrites land.
            let Some(node) = graph.try_node(node_id) else {
                continue;
            };
            let Some(input) = node.inputs()[0] else {
                continue;
            };
            let Some(output) = node.outputs()[0] else {
                continue;
            };
            if input == output {
                continue;
            }
            // Both element types must be known and equal for a bitwise no-op.
            if !graph.value_type_is_known(input) || !graph.value_type_is_known(output) {
                continue;
            }
            if graph.value(input).dtype() != graph.value(output).dtype() {
                continue;
            }
            // Do not change a public output or a sealed private input binding.
            if graph.outputs().contains(&output)
                || StandaloneCudaRewrite::protects_uses_of(graph, output)
            {
                continue;
            }

            graph.replace_all_uses(output, input);
            graph.remove_node(node_id);
            graph.gc_value_if_orphan(output);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

///
/// Only the exact QKV-style decode pattern is fused: a `MatMulNBits` with no
/// zero-points / group-index / existing bias, whose sole consumer is a plain
/// two-input `Add` against a 1-D initializer bias of shape `[N]` and matching
/// element type. The fused node keeps its standard `MatMulNBits` op type (so
/// ordinary shape inference and non-CUDA fallback are unaffected) and gains the
/// private [`MATMUL_NBITS_FOLDED_BIAS_ATTR`] marker so the CUDA GEMV reproduces
/// the two-op fp16 rounding exactly.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaMatMulNBitsBiasFusion;

impl OptimizationPass for CudaMatMulNBitsBiasFusion {
    fn name(&self) -> &str {
        "CudaMatMulNBitsBiasFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let changed = MATMUL_NBITS_BIAS.rewrite(
            graph,
            |graph, matched| {
                let add_id = capture_node(matched, "out")?;
                if !graph.node(add_id).attributes.is_empty() {
                    return Ok(None);
                }
                Ok(self.plan_fold(
                    graph,
                    add_id,
                    capture_node(matched, "projection")?,
                    capture_value(matched, "projection")?,
                    capture_value(matched, "bias")?,
                ))
            },
            |graph, plan| {
                // Rewire `add_out`'s consumers (and any graph-output slot) onto the
                // MatMulNBits output, drop the now-dead Add, then rebuild the
                // MatMulNBits node with the bias slot populated. Ordering keeps the
                // arena free of dangling values at every step. The surviving value
                // inherits the Add output's name so downstream/output binding by
                // name is unaffected.
                let downstream_name = graph.value(plan.add_out).name.clone();
                graph.replace_all_uses(plan.add_out, plan.matmul_out);
                graph.remove_node(plan.add_id);
                if downstream_name.is_some() {
                    graph.value_mut(plan.matmul_out).set_name(downstream_name);
                }

                let mut fused = graph.node(plan.matmul_id).clone();
                fused.set_inputs(vec![
                    plan.matmul_inputs[0],
                    plan.matmul_inputs[1],
                    plan.matmul_inputs[2],
                    // Zero-points, when the source node had them. The folded bias is
                    // an output-side epilogue and does not interact with dequant, so
                    // this input passes straight through.
                    plan.matmul_inputs[3],
                    // Group index: the fold declines any node that has one, so this
                    // slot is always empty here.
                    None,
                    Some(plan.bias),
                ]);
                fused
                    .attributes
                    .insert(MATMUL_NBITS_FOLDED_BIAS_ATTR.into(), Attribute::Int(1));
                graph.replace_node(plan.matmul_id, fused);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

struct BiasFoldPlan {
    add_id: NodeId,
    matmul_id: NodeId,
    matmul_inputs: [Option<ValueId>; 4],
    matmul_out: ValueId,
    add_out: ValueId,
    bias: ValueId,
}

impl CudaMatMulNBitsBiasFusion {
    fn plan_fold(
        &self,
        graph: &Graph,
        add_id: NodeId,
        matmul_id: NodeId,
        matmul_out: ValueId,
        bias: ValueId,
    ) -> Option<BiasFoldPlan> {
        let add = graph.try_node(add_id)?;
        let add_out = add.outputs()[0]?;
        if StandaloneCudaRewrite::protects_uses_of(graph, add_out) {
            return None;
        }

        // The GEMV output must feed only this Add and must not escape as a
        // graph output (folding would otherwise drop an observable value).
        if graph.consumers(matmul_out).len() != 1 || graph.value(matmul_out).is_graph_output() {
            return None;
        }

        let matmul = graph.node(matmul_id);
        // The folded bias is an output-side epilogue — the kernel reproduces
        // `fp16(fp16(acc) + bias)` after the GEMV completes (see
        // `fold_bias_post_round`) — so it is orthogonal to how the weights were
        // dequantized. Zero-points are therefore fine; what must be absent is a
        // group index (input 4, which the fused entry does not thread through)
        // and a pre-existing bias (input 5, which this fold would double-apply).
        //
        // This gate used to require exactly the A/B/scales form, which silently
        // excluded every asymmetrically-quantized model. On qwen2.5-0.5B that
        // left 72 QKV bias `Add`s running as separate kernels at ~24% of decode
        // time, each costing about as much as the int4 GEMV it followed.
        const MATMUL_NBITS_ZERO_POINTS_INPUT: usize = 3;
        const MATMUL_NBITS_GROUP_INDEX_INPUT: usize = 4;
        if matmul.inputs().len() > MATMUL_NBITS_GROUP_INDEX_INPUT
            && matmul
                .inputs()
                .iter()
                .skip(MATMUL_NBITS_GROUP_INDEX_INPUT)
                .any(Option::is_some)
        {
            return None;
        }
        if matmul.inputs().first().copied().flatten().is_none()
            || matmul.inputs().get(1).copied().flatten().is_none()
            || matmul.inputs().get(2).copied().flatten().is_none()
        {
            return None;
        }
        let zero_points = matmul
            .inputs()
            .get(MATMUL_NBITS_ZERO_POINTS_INPUT)
            .copied()
            .flatten();
        let n = matmul.attr("N").and_then(Attribute::as_int)? as usize;

        // Bias must be a persistent 1-D `[N]` initializer whose element type
        // matches the GEMV output, so the fused node is capture-safe and the
        // epilogue add is well-typed.
        if !graph.initializers().contains_key(&bias) {
            return None;
        }
        let bias_value = graph.value(bias);
        let out_value = graph.value(matmul_out);
        if bias_value.dtype() != out_value.dtype()
            || !matches!(
                bias_value.dtype(),
                DataType::Float16 | DataType::Float32 | DataType::BFloat16
            )
        {
            return None;
        }
        let bias_dims = nxrt_ir::as_static_shape(bias_value.shape())?;
        if bias_dims != [n] {
            return None;
        }

        Some(BiasFoldPlan {
            add_id,
            matmul_id,
            matmul_inputs: [
                matmul.inputs()[0],
                matmul.inputs()[1],
                matmul.inputs()[2],
                zero_points,
            ],
            matmul_out,
            add_out,
            bias,
        })
    }
}

/// Block-quantization the fused RMS-norm GEMV kernels assume. The fused decode
/// GEMVs (and their prefill GEMM) implement both the packed int4 layout and the
/// one-byte-per-weight int8 layout, so either bit width fuses.
const RMSNORM_FUSION_SUPPORTED_BITS: [i64; 2] = [4, 8];
/// Block-quantization block sizes for which a fused RMS-norm-prologue GEMV kernel
/// actually exists. This is a **kernel capability set**, not a model constant:
/// the fused-prologue dot (`matmul_nbits_gemv_f16_scales_f16_rmsnorm*`) and the
/// fused gate/up SwiGLU-RMSNorm kernel bake in the tuned four-lane/eight-block
/// warp walk that only covers `block_size == 32` (the block index is a hard
/// `depth >> 5`; the gate/up kernel explicitly rejects any other width). A larger
/// block size (e.g. GLM-4-9B's block-128, whose standalone GEMVs run the
/// `general_bs` `>> 7` layout) folds automatically here the moment a matching
/// fused-prologue kernel variant for that layout is added — extend this set in
/// lockstep with a kernel that reproduces the standalone norm bit-exactly (or
/// under an f64-parity opt-in when the reduction order differs). Gating on the
/// implemented set — never a magic scalar — keeps the fold capability-driven and
/// subsumes the "gate too narrowly hardcoded" concern (issue #1421) on this axis.
const RMSNORM_FUSION_SUPPORTED_BLOCK_SIZES: [i64; 1] = [32];

/// Whether a fused RMS-norm-prologue GEMV kernel exists for `block_size`.
fn rmsnorm_fusion_supports_block_size(block_size: i64) -> bool {
    RMSNORM_FUSION_SUPPORTED_BLOCK_SIZES.contains(&block_size)
}
/// The fused prologue/epilogue reproduce `skip_rmsnorm_f16_warp_half4`, which
/// covers the hidden size in 128-wide (`32 lanes * 4 halves`) chunks, so the
/// fusion only fires when the hidden size is a whole multiple of 128.
const RMSNORM_FUSION_WARP_HALF4_MULTIPLE: usize = 128;
/// Setting this environment variable to a non-empty, non-`0` value disables the
/// `SkipSimplifiedLayerNormalization` fusion, leaving the standalone norm launch
/// in place. It exists purely for A/B benchmarking of the fused decode path.
const RMSNORM_FUSION_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_RMSNORM_FUSION";

fn rmsnorm_fusion_disabled() -> bool {
    crate::bench_tuning::var_os(RMSNORM_FUSION_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// The **single calibrated anchor point** for the fold's M=1 hidden-size floor,
/// and the fallback used when the device is unknown. See
/// [`fusion_benefit_is_positive`] for how the live per-device floor is derived
/// from this one measurement rather than applied globally (#1421).
///
/// Expressed as ten [`RMSNORM_FUSION_WARP_HALF4_MULTIPLE`]-wide reduction chunks
/// (`10 * 128 == 1280`): on the calibration device the measured M=1 throughput
/// crossover sits between a hidden of seven chunks (896, which regressed) and
/// twelve chunks (1536, which won), so the anchor is the granularity-aligned
/// midpoint. It is a property of the kernel's 128-lane reduction, never of any
/// model.
///
/// **Regime this anchor was measured in** (per §40.3 of
/// `docs/benchmarks/2026-08-15-cpu-ep-vs-ort-attention-moe.md`, "a tuning
/// constant should carry the regime it was calibrated in"):
/// * **What was varied:** hidden width (896 vs 1536).
/// * **What was held fixed:** **M=1 single-stream** decode, greedy, one following
///   GEMV, on an **H200** (`sm_90`, 132 SMs), commit `05e1fd10`.
/// * **Workload shape:** resident (not streaming) decode, M=1.
///
/// Two facts make a *global* 1280 the wrong default outside that regime, and both
/// are handled by [`fusion_benefit_is_positive`] instead of here:
/// * **Batch.** At **M>=2** the fold makes the gate/up node capture-safe and
///   collapses the batch-decode CUDA-graph segmentation (25 -> 1 segments),
///   saving ~20 ms/step — dwarfing the M=1 prologue cost. This is a *structural*
///   win independent of hidden width. It changes the fp16 reduction order (not
///   bit-identical — see [`CudaSkipRmsNormMatMulFusion`]) but preserves greedy
///   tokens except at rare argmax near-ties. The optimizer cannot see M
///   (the decode graph is shared across all batch sizes; batch dims are
///   symbolic), so M cannot gate the fold per-step — see the note in
///   [`fusion_benefit_is_positive`].
/// * **Device.** The M=1 cost is hardware-dependent: on an RTX 4060 (`sm_89`,
///   24 SMs) the same hidden-896 fold measured neutral-to-faster, not a
///   regression, because a small GPU has far less parallel slack to make the
///   standalone norm "almost free". The live floor is therefore *derived from SM
///   count*, anchored on this H200 point.
///
/// See the operator-knob section of
/// `docs/benchmarks/2026-08-19-batch-decode-mge2-capture-segmentation.md`.
const RMSNORM_FUSION_MIN_HIDDEN: usize = 10 * RMSNORM_FUSION_WARP_HALF4_MULTIPLE;

/// SM count of the device the [`RMSNORM_FUSION_MIN_HIDDEN`] anchor was calibrated
/// on (H200, `sm_90`, 132 streaming multiprocessors). The derived per-device
/// floor scales linearly from this `(sm_count, floor)` anchor.
const RMSNORM_FUSION_ANCHOR_SM_COUNT: u32 = 132;

/// Derive the M=1 fold hidden-size floor for a device from its SM count, anchored
/// on the one calibrated point ([`RMSNORM_FUSION_MIN_HIDDEN`] on
/// [`RMSNORM_FUSION_ANCHOR_SM_COUNT`] SMs).
///
/// **Physics (from [`fusion_benefit_is_positive`]'s cost model):** the fold's
/// only M=1 downside is the added serialized single-warp prologue latency; its
/// upside is eliminating the standalone norm launch, which is "almost free"
/// exactly to the extent the device has parallel slack to absorb it. That slack
/// scales with the number of SMs, so the hidden width at which the upside
/// overtakes the fixed downside — the crossover floor — scales with SM count:
/// more SMs make the standalone norm cheaper to keep, pushing the floor up.
///
/// This is a **one-point anchor plus a proportionality**, not a two-point fit:
/// the slope is fixed by the single H200 calibration, and the RTX 4060 point only
/// *corroborates* it (24 SMs → `round(10 * 24 / 132) = 2` chunks = 256, so
/// hidden 896 folds — consistent with the measured neutral-to-faster there). The
/// result is rounded to whole 128-wide chunks (the fold only fires on 128
/// multiples anyway) and clamped to at least one chunk (a device with very few
/// SMs folds essentially always). An unseen device gets a floor from its own SM
/// count — a big datacenter part inherits the protective H200-class floor, a
/// small edge part folds aggressively — with no per-device table.
fn derived_min_hidden(sm_count: u32) -> usize {
    let sm_count = sm_count.max(1);
    let anchor_chunks = (RMSNORM_FUSION_MIN_HIDDEN / RMSNORM_FUSION_WARP_HALF4_MULTIPLE) as u64;
    let anchor_sm = u64::from(RMSNORM_FUSION_ANCHOR_SM_COUNT);
    // Round-nearest so the anchor reproduces itself exactly (132 SM -> 10 chunks).
    let chunks = (anchor_chunks * u64::from(sm_count) + anchor_sm / 2) / anchor_sm;
    (chunks.max(1) as usize) * RMSNORM_FUSION_WARP_HALF4_MULTIPLE
}

/// Optional environment override for the derived fold floor. It short-circuits
/// the whole [`fusion_benefit_is_positive`] decision with an explicit hidden-size
/// floor, so an operator can still force or suppress the byte-identical fold for
/// A/B measurement or to cover the one case the derivation cannot reach on its
/// own: **batched decode of a small model on a large GPU**, where the SM-derived
/// floor stays high (protecting M=1) but M>=2 would benefit from folding, and the
/// optimizer cannot see M to decide automatically. Lower it (e.g. to the model's
/// hidden size) when serving such a workload. The fold changes the fp16 reduction
/// order (not bit-identical; see [`CudaSkipRmsNormMatMulFusion`]), so greedy
/// tokens are unchanged except at rare argmax near-ties.
const RMSNORM_FUSION_MIN_HIDDEN_ENV: &str = "ONNX_GENAI_RMSNORM_MIN_HIDDEN";

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

/// Decide whether folding a `SkipSimplifiedLayerNormalization` into its following
/// GEMV(s) is projected to be a net win, purely from the kernel's own cost model
/// (no model identity, no per-model constants).
///
/// The fused prologue reproduces `skip_rmsnorm_f16_warp_half4`: a **single warp**
/// reduces the whole hidden vector (`norm_size / 128` half4 chunks) while the
/// block's other warps idle at a `__syncthreads`, and then the standard int4 dot
/// runs. Folding therefore trades one fully parallel, CUDA-graph-captured (so
/// ~free-to-launch) standalone reduction for a serialized single-warp reduction
/// that is **re-executed once per following GEMV** — the normalized activation is
/// never materialized to be shared, so a fan-out re-runs the reduction in every
/// branch.
///
/// The benefit (the eliminated standalone kernel) grows with the hidden width and
/// with how memory bound the model is, while on a tiny decoder the standalone
/// norm is already almost free under decode graph capture and the added serial
/// prologue latency dominates. Measured throughput bears this out: the fusion
/// regresses at a hidden of 896 but wins from 1536 upward *on the H200 anchor*,
/// so the gate keeps the standalone norm whenever `norm_size` is below the
/// floor derived for `device` by [`derived_min_hidden`].
///
/// **The floor is now per-device, derived from SM count** ([`derived_min_hidden`]),
/// rather than the historical global 1280. Rationale, and what each axis buys:
/// * **Device-aware (derived).** The M=1 downside is a fixed serialized-prologue
///   latency; the upside — eliminating the standalone norm — is only "almost
///   free" in proportion to the device's parallel slack (∝ SM count). So the
///   crossover floor scales with SM count, anchored on the one H200 calibration.
///   A small GPU (few SMs) gets a low floor and folds aggressively; a large GPU
///   keeps the protective H200-class floor at M=1. This also *captures the M>=2
///   structural win by default on small/edge GPUs*, which is where batching small
///   models is most common.
/// * **Batch-aware — as far as the optimizer can be.** At M>=2 the fold is a
///   large, *structural* win (segmentation 25 -> 1; a reduction-order change,
///   not bit-identical), independent of hidden width. Ideally M>=2 would fold
///   unconditionally. **But the
///   optimizer does not know M**: this pass runs once at model-load on a decode
///   graph whose batch dimension is symbolic and shared across every batch size,
///   so there is no per-step M to test here. Plumbing M would require a
///   deployment-wide "batched decode expected" hint threaded from session config
///   → EP → [`cuda_optimization_passes`] into this pass, and even then it would
///   be a build-time hint, not a per-step value. Until such a hint exists, the
///   SM-derived floor covers the common (small-GPU) batch case automatically, and
///   the `ONNX_GENAI_RMSNORM_MIN_HIDDEN` override covers the residual case of a
///   small model batched on a large GPU.
///
/// The `fanout`/`following_min_n` signals are accepted for completeness but the
/// hidden floor is the decisive term. `device == None` (device unknown, e.g. in
/// unit tests) falls back to [`RMSNORM_FUSION_MIN_HIDDEN`], reproducing the
/// historical global behavior. The `ONNX_GENAI_RMSNORM_MIN_HIDDEN` override, when
/// set, wins over both.
fn fusion_benefit_is_positive(
    norm_size: usize,
    _fanout: usize,
    _following_min_n: usize,
    device: Option<CudaDeviceCapabilities>,
) -> bool {
    let derived = device
        .map(|caps| derived_min_hidden(caps.multiprocessor_count()))
        .unwrap_or(RMSNORM_FUSION_MIN_HIDDEN);
    let floor = env_usize(RMSNORM_FUSION_MIN_HIDDEN_ENV, derived);
    norm_size >= floor
}

/// Fold a `SkipSimplifiedLayerNormalization` (the standalone `skip_rmsnorm`
/// kernel — the single largest consumer of decode GPU time) into its two
/// neighbouring `MatMulNBits` GEMVs, deleting the separate normalization launch.
///
/// This is a purely topological rewrite driven by tensor roles, never by model
/// identity. It matches a `SkipSimplifiedLayerNormalization` whose:
/// * residual output (`input + skip`) is produced entirely by folding into the
///   **preceding** GEMV's bias-slot epilogue — the preceding GEMV must be a
///   plain int4/fp16 `MatMulNBits` whose only consumer is this norm, so it can
///   emit the byte-identical residual sum (`fp16(fp16(acc) + residual)` ==
///   `skip_rmsnorm`'s `__hadd2(input, skip)`); and
/// * normalized output feeds only prologue-capable **following** GEMVs (general
///   int4/fp16 `MatMulNBits`, `K <= N` so the general — not down — variant is
///   selected), which absorb the RMS normalization into an in-kernel prologue.
///
/// The fusion is gated on exactly the conditions under which the standalone norm
/// uses `skip_rmsnorm_f16_warp_half4` (dense skip, fp16 input/gamma, no norm
/// bias, hidden % 128 == 0). The residual epilogue is bit-identical
/// (`fp16(fp16(acc) + residual)` == `skip_rmsnorm`'s `__hadd2`), but folding the
/// RMS normalization into the following GEMV's prologue **changes the fp16
/// reduction order, so the fused result is not bit-for-bit identical** to the
/// standalone norm — at a greedy-argmax near-tie it can flip a token. This was
/// long claimed to be byte-identical; it is not, and that claim had never been
/// checked. Measured on qwen0.5B (hidden 896): 1 of 6 sampled prompts flipped one
/// token (at index 49, a 0.0156-nats gap between the top-2 logits). A CPU-EP
/// full-prefill oracle over the 60-token prefix put the *folded* token (`448`)
/// closer to the high-precision reference than the unfused one (`304`) — i.e. the
/// reorder rounded toward the more accurate result, not away from it, so this is
/// a reduction-order effect, not a fusion bug. Any other shape safely keeps the
/// standalone norm.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaSkipRmsNormMatMulFusion {
    /// Device capabilities used to derive the batch-agnostic hidden-size floor
    /// (see [`fusion_benefit_is_positive`]). `None` means "device unknown" — the
    /// pass then falls back to the H200-calibrated [`RMSNORM_FUSION_MIN_HIDDEN`],
    /// reproducing the historical global behavior (used by the unit tests and any
    /// non-provider construction path).
    device: Option<CudaDeviceCapabilities>,
}

impl CudaSkipRmsNormMatMulFusion {
    /// Construct the pass for a specific device (or `None` when the device is
    /// unknown). The provider passes `Some(runtime.capabilities())` so the fold
    /// floor is derived from this GPU's SM count rather than a global constant.
    pub(crate) fn for_device(device: Option<CudaDeviceCapabilities>) -> Self {
        Self { device }
    }
}

struct SkipRmsNormPlan {
    skip_id: NodeId,
    /// Present when folding a standard-ONNX `Add(a, b) → RMSNormalization` /
    /// `SimplifiedLayerNormalization` seam; `None` for legacy
    /// `com.microsoft::SkipSimplifiedLayerNormalization`.
    add_id: Option<NodeId>,
    preceding_id: NodeId,
    preceding_inputs: [ValueId; 3],
    preceding_zero_points: Option<ValueId>,
    preceding_out: ValueId,
    residual: ValueId,
    gamma: ValueId,
    epsilon: f32,
    normalized_out: ValueId,
    sum_out: Option<ValueId>,
    following_ids: Vec<NodeId>,
}

impl OptimizationPass for CudaSkipRmsNormMatMulFusion {
    fn name(&self) -> &str {
        "CudaSkipRmsNormMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        if rmsnorm_fusion_disabled() {
            return Ok(());
        }
        let projections: std::collections::HashSet<NodeId> = {
            let session = MatchSession::new(graph)?;
            session
                .find_matches(
                    &QUANTIZED_PROJECTION,
                    MatchOptions {
                        budget_scope: MatchBudgetScope::Root,
                        ..Default::default()
                    },
                )?
                .into_iter()
                .map(|matched| matched.nodes()[0])
                .collect()
        };
        let norm_nodes: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                let is_skip = node.op_type == "SkipSimplifiedLayerNormalization"
                    && node.domain() == MICROSOFT_DOMAIN;
                let is_std_rms = node.is_default_domain()
                    && matches!(
                        node.op_type.as_str(),
                        "RMSNormalization" | "SimplifiedLayerNormalization"
                    );
                (is_skip || is_std_rms).then_some(id)
            })
            .collect();

        let captured = collect_captured_values(graph);
        let mut plans: Vec<SkipRmsNormPlan> = Vec::new();
        let mut used_nodes: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
        for norm_id in norm_nodes {
            if let Some(plan) = self.plan_fusion(graph, norm_id, &projections, &captured) {
                // Keep plans node-disjoint so overlapping rewrites cannot race.
                if std::iter::once(plan.preceding_id)
                    .chain(std::iter::once(plan.skip_id))
                    .chain(plan.add_id)
                    .chain(plan.following_ids.iter().copied())
                    .any(|id| used_nodes.contains(&id))
                {
                    continue;
                }
                used_nodes.insert(plan.preceding_id);
                used_nodes.insert(plan.skip_id);
                if let Some(add_id) = plan.add_id {
                    used_nodes.insert(add_id);
                }
                used_nodes.extend(plan.following_ids.iter().copied());
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        // Chained decoder blocks share values across plans: one block's norm
        // residual sum (`sum_out`) is the *next* block's norm residual (`skip`)
        // input. Applying a plan rewires and garbage-collects that `sum_out`, so
        // a later plan that captured it as its `residual` would reference a
        // deleted value. Track every rewiring here and resolve each plan's
        // residual through it at apply time, following redirect chains.
        let mut value_redirects: std::collections::HashMap<ValueId, ValueId> =
            std::collections::HashMap::new();
        let resolve = |redirects: &std::collections::HashMap<ValueId, ValueId>,
                       mut value: ValueId| {
            while let Some(&next) = redirects.get(&value) {
                if next == value {
                    break;
                }
                value = next;
            }
            value
        };
        for plan in plans {
            let residual = resolve(&value_redirects, plan.residual);

            // 1. Rewire the norm's outputs onto the preceding GEMV output, which
            //    the residual epilogue now makes hold the byte-identical residual
            //    sum. The following GEMVs then normalize it in their prologue.
            graph.replace_all_uses(plan.normalized_out, plan.preceding_out);
            value_redirects.insert(plan.normalized_out, plan.preceding_out);
            if let Some(sum_out) = plan.sum_out {
                graph.replace_all_uses(sum_out, plan.preceding_out);
                value_redirects.insert(sum_out, plan.preceding_out);
            }

            // 2. Rebuild each following GEMV: its activation input is now the
            //    residual sum; attach gamma and the prologue markers. A paired
            //    gate/up SwiGLU node has exactly five inputs, so gamma lands at
            //    slot 5; a plain MatMulNBits reserves slot 5 for an optional
            //    bias, so its gamma lands at slot 6.
            for following_id in &plan.following_ids {
                let mut fused = graph.node(*following_id).clone();
                let gamma_slot = if fused.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_some() {
                    5
                } else {
                    6
                };
                while fused.inputs().len() <= gamma_slot {
                    fused.push_input(None);
                }
                fused.set_input(gamma_slot, Some(plan.gamma));
                fused
                    .attributes
                    .insert(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR.into(), Attribute::Int(1));
                fused.attributes.insert(
                    MATMUL_NBITS_RMSNORM_EPSILON_ATTR.into(),
                    Attribute::Float(plan.epsilon),
                );
                graph.replace_node(*following_id, fused);
            }

            // 3. Rebuild the preceding GEMV with the residual folded into its
            //    bias slot (post-round semantics), preserving any asymmetric
            //    zero point at slot 3, then drop the norm node.
            let mut preceding = graph.node(plan.preceding_id).clone();
            preceding.set_inputs(vec![
                Some(plan.preceding_inputs[0]),
                Some(plan.preceding_inputs[1]),
                Some(plan.preceding_inputs[2]),
                plan.preceding_zero_points,
                None,
                Some(residual),
            ]);
            preceding
                .attributes
                .insert(MATMUL_NBITS_FOLDED_BIAS_ATTR.into(), Attribute::Int(1));
            graph.replace_node(plan.preceding_id, preceding);

            graph.remove_node(plan.skip_id);
            if let Some(add_id) = plan.add_id {
                graph.remove_node(add_id);
            }
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaSkipRmsNormMatMulFusion {
    fn plan_fusion(
        &self,
        graph: &Graph,
        skip_id: NodeId,
        projections: &std::collections::HashSet<NodeId>,
        captured: &std::collections::HashSet<ValueId>,
    ) -> Option<SkipRmsNormPlan> {
        let skip = graph.try_node(skip_id)?;
        let (add_id, input_value, skip_value, gamma, normalized_out, sum_out) = if skip.op_type
            == "SkipSimplifiedLayerNormalization"
            && skip.domain() == MICROSOFT_DOMAIN
        {
            // Inputs: [input, skip, gamma, (bias)]. A norm bias would break the
            // warp_half4 byte-identity contract, so require it absent.
            if skip.inputs().len() < 3 {
                return None;
            }
            let input_value = skip.inputs()[0]?;
            let skip_value = skip.inputs()[1]?;
            let gamma = skip.inputs()[2]?;
            if skip.inputs().get(3).copied().flatten().is_some() {
                return None;
            }
            // Outputs: [normalized, mean, inv_std, residual_sum]. mean/inv_std must
            // be unused (the fused path does not compute stats).
            let normalized_out = skip.outputs().first().copied().flatten()?;
            for stat in skip.outputs().iter().skip(1).take(2) {
                let Some(stat) = *stat else { continue };
                if !graph.consumers(stat).is_empty()
                    || graph.value(stat).is_graph_output()
                    || captured.contains(&stat)
                {
                    return None;
                }
            }
            let sum_out = skip.outputs().get(3).copied().flatten();
            (
                None,
                input_value,
                skip_value,
                gamma,
                normalized_out,
                sum_out,
            )
        } else {
            // Standard-ONNX `Add(input, skip) → RMSNormalization` /
            // `SimplifiedLayerNormalization` seam.
            if !skip.is_default_domain()
                || !skip.overload.is_empty()
                || skip.has_runtime_artifact()
                || skip.outputs().len() != 1
                || skip.inputs().len() != 2
            {
                return None;
            }
            if let Some(attr) = skip.attr("stash_type")
                && attr.as_int() != Some(1)
            {
                return None;
            }
            let sum_val = skip.inputs()[0]?;
            let gamma = skip.inputs()[1]?;
            let normalized_out = skip.outputs()[0]?;
            let add_node_id = graph.value(sum_val).producer()?;
            let add = graph.try_node(add_node_id)?;
            if !add.is_default_domain()
                || add.op_type != "Add"
                || !add.overload.is_empty()
                || add.has_runtime_artifact()
                || !add.attributes.is_empty()
            {
                return None;
            }
            let [Some(a), Some(b)] = add.inputs() else {
                return None;
            };
            if add.outputs() != [Some(sum_val)] {
                return None;
            }
            let rank = graph.value(sum_val).shape().len();
            if rank == 0 {
                return None;
            }
            if let Some(attr) = skip.attr("axis") {
                let axis = attr.as_int()?;
                if axis != -1 && axis != (rank - 1) as i64 {
                    return None;
                }
            }
            (
                Some(add_node_id),
                *a,
                *b,
                gamma,
                normalized_out,
                Some(sum_val),
            )
        };

        if graph.value(normalized_out).is_graph_output()
            || captured.contains(&normalized_out)
            || StandaloneCudaRewrite::protects_uses_of(graph, normalized_out)
        {
            return None;
        }
        if let Some(sum_out) = sum_out
            && (graph.value(sum_out).is_graph_output()
                || captured.contains(&sum_out)
                || StandaloneCudaRewrite::protects_uses_of(graph, sum_out))
        {
            return None;
        }

        // Gate on the standalone warp_half4 conditions for byte-identity:
        // fp16 input/skip, dense skip (identical shapes), hidden % 128 == 0.
        // Gamma may be fp16 OR fp32 — it is only a final multiplicand (never in
        // the fp32 variance accumulation), so an fp32 gamma (e.g. Phi-4-mini)
        // is numerically safe and the fused kernel reads it at full precision.
        let input_meta = graph.value(input_value);
        let skip_meta = graph.value(skip_value);
        let gamma_meta = graph.value(gamma);
        if input_meta.dtype() != DataType::Float16
            || skip_meta.dtype() != DataType::Float16
            || (gamma_meta.dtype() != DataType::Float16 && gamma_meta.dtype() != DataType::Float32)
        {
            return None;
        }
        if input_meta.shape() != skip_meta.shape() {
            return None;
        }
        // Only the hidden (last) dimension must be static; batch/sequence dims
        // stay symbolic in the shared decode/prefill graph, so requiring the
        // whole shape static would (wrongly) never fire.
        let norm_size = input_meta.shape().last()?.as_static()?;
        if norm_size == 0 || !norm_size.is_multiple_of(RMSNORM_FUSION_WARP_HALF4_MULTIPLE) {
            return None;
        }
        let gamma_dims = nxrt_ir::as_static_shape(gamma_meta.shape())?;
        if gamma_dims != [norm_size] {
            return None;
        }

        // Identify which data input is produced by a fusable preceding GEMV; the
        // other is the residual.
        let input_probe =
            self.preceding_gemv_attributed(graph, input_value, norm_size, projections);
        let skip_probe = self.preceding_gemv_attributed(graph, skip_value, norm_size, projections);
        tracing::debug!(
            norm = graph.try_node(skip_id).map_or("<unnamed>", |n| n.name.as_str()),
            input = ?input_probe,
            skip = ?skip_probe,
            "CUDA RMSNorm projection fusion eligibility"
        );
        let (preceding_id, preceding_out, residual) = match (input_probe, skip_probe) {
            (Ok(preceding), Err(_)) => (preceding, input_value, skip_value),
            (Err(_), Ok(preceding)) => (preceding, skip_value, input_value),
            _ => return None,
        };
        if graph.value(residual).dtype() != DataType::Float16 || captured.contains(&preceding_out) {
            return None;
        }

        let preceding = graph.node(preceding_id);
        let preceding_inputs = [
            preceding.inputs()[0]?,
            preceding.inputs()[1]?,
            preceding.inputs()[2]?,
        ];
        // Preserve an optional asymmetric zero point (slot 3) so the residual
        // fold below does not silently drop it (Phi-4-mini's o_proj is int4 with
        // an explicit zero point).
        let preceding_zero_points = preceding.inputs().get(3).copied().flatten();

        // The normalized output must feed at least one, and only, prologue-capable
        // following GEMV(s), strictly and exclusively in activation input slot 0
        // (never as bias or any other slot).
        let following_ids = graph.consumers(normalized_out);
        if following_ids.is_empty() {
            return None;
        }
        for following_id in &following_ids {
            let following = graph.node(*following_id);
            if following.inputs().first().copied().flatten() != Some(normalized_out)
                || following.inputs()[1..].contains(&Some(normalized_out))
            {
                return None;
            }
            if !self.following_gemv_is_fusable(graph, *following_id, projections) {
                let n = graph.node(*following_id);
                tracing::debug!(
                    op = n.op_type.as_str(),
                    node = n.name.as_str(),
                    inputs = n.input_values().count(),
                    k = ?n.attr("K").and_then(Attribute::as_int),
                    n = ?n.attr("N").and_then(Attribute::as_int),
                    "CUDA RMSNorm projection fusion declined: consuming GEMV cannot fuse the prologue"
                );
                return None;
            }
        }
        // A following GEMV must not also be the preceding GEMV (no self-fusion).
        if following_ids.contains(&preceding_id) {
            return None;
        }

        // Size-floor gate: skip the fusion (keep the standalone norm) when the
        // projected benefit is negative — see [`fusion_benefit_is_positive`].
        let following_min_n = following_ids
            .iter()
            .filter_map(|id| graph.node(*id).attr("N").and_then(Attribute::as_int))
            .min()
            .unwrap_or(0)
            .max(0) as usize;
        if !fusion_benefit_is_positive(norm_size, following_ids.len(), following_min_n, self.device)
        {
            return None;
        }

        let epsilon = skip
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .unwrap_or(1e-5);

        Some(SkipRmsNormPlan {
            skip_id,
            add_id,
            preceding_id,
            preceding_inputs,
            preceding_zero_points,
            preceding_out,
            residual,
            gamma,
            epsilon,
            normalized_out,
            sum_out,
            following_ids,
        })
    }

    /// A preceding GEMV is fusable when it is an int4/fp16 `MatMulNBits` with an
    /// optional asymmetric zero point (no group index or existing bias), its
    /// only consumer is the norm, it is not a graph output, and its output width
    /// equals the hidden size (so the residual add is well-shaped).
    /// Retain the decline reason for diagnostics.
    ///
    /// The reasons are what turns "half the norms do not fold" into an
    /// actionable finding: inferring them from the pre-optimization graph is
    /// guesswork, because several of these predicates depend on what earlier
    /// passes already did to the producer.
    fn preceding_gemv_attributed(
        &self,
        graph: &Graph,
        value: ValueId,
        norm_size: usize,
        projections: &std::collections::HashSet<NodeId>,
    ) -> Result<NodeId, &'static str> {
        let producer = graph
            .try_value(value)
            .and_then(|v| v.producer())
            .ok_or("no producer")?;
        let node = graph.try_node(producer).ok_or("producer missing")?;
        if !projections.contains(&producer) {
            return Err("producer is not a com.microsoft MatMulNBits");
        }
        if node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_some() {
            return Err("producer already carries the gate/up SwiGLU fusion");
        }
        if node.attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR).is_some() {
            return Err("producer already carries an RMSNorm prologue");
        }
        // A/B/scales with an optional asymmetric zero point (slot 3); no group
        // index (slot 4) or pre-existing bias (slot 5), which the residual fold
        // reuses.
        let value_count = node.input_values().count();
        if !(value_count == 3 || value_count == 4) {
            return Err("producer is not the A/B/scales(+zero-points) form");
        }
        if node.inputs().iter().skip(4).any(Option::is_some) {
            return Err("producer has a group index or pre-existing bias");
        }
        // A present zero point (slot 3) must be uint8.
        if let Some(zero_points) = node.inputs().get(3).copied().flatten()
            && graph.try_value(zero_points).map(|value| value.dtype()) != Some(DataType::Uint8)
        {
            return Err("producer zero-points are not uint8");
        }
        if !self.is_fusable_bits_fp16_matmul(graph, node) {
            return Err("producer is not a fusable int4/int8 fp16 GEMV");
        }
        if node.attr("N").and_then(Attribute::as_int).ok_or("no N")? as usize != norm_size {
            return Err("producer N does not equal the hidden size");
        }
        if graph.consumers(value).len() != 1 {
            return Err("producer output has more than one consumer");
        }
        if graph.value(value).is_graph_output() {
            return Err("producer output is a graph output");
        }
        Ok(producer)
    }

    /// A following GEMV is prologue-capable when it is a general int4/int8 fp16
    /// `MatMulNBits` (an optional asymmetric zero point and/or bias allowed, no
    /// group index), with `K <= N` so the general — not the tall-skinny down —
    /// variant runs.
    fn following_gemv_is_fusable(
        &self,
        graph: &Graph,
        id: NodeId,
        projections: &std::collections::HashSet<NodeId>,
    ) -> bool {
        let Some(node) = graph.try_node(id) else {
            return false;
        };
        if !projections.contains(&id) {
            return false;
        }
        // A node that already carries the RMS prologue cannot take a second one.
        if node.attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR).is_some() {
            return false;
        }
        if !self.is_fusable_bits_fp16_matmul(graph, node) {
            return false;
        }
        let (Some(k), Some(n)) = (
            node.attr("K").and_then(Attribute::as_int),
            node.attr("N").and_then(Attribute::as_int),
        ) else {
            return false;
        };
        // A paired gate/up SwiGLU node (from CudaGateUpSwiGluFusion) folds the
        // fan-out-2 post-attention norm into a single kernel that reduces once
        // for both projections. Its inputs are [x, W_gate, scales_gate, W_up,
        // scales_up] for symmetric weights, or those five plus a reserved gamma
        // slot and both projections' zero points for asymmetric weights; the up
        // scales at slot 4 are legitimate, so the plain zero-point/group-index
        // slot checks below do not apply.
        if node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_some() {
            let value_count = node.input_values().count();
            return (value_count == 5 || value_count == 7) && k <= n;
        }
        // An optional asymmetric zero point (slot 3, uint8) is allowed — the
        // fused GEMVs dequant it exactly as the non-fused path. No group index
        // (slot 4), no pre-existing gamma (slot 6); an optional bias (slot 5) is
        // allowed.
        if let Some(zero_points) = node.inputs().get(3).copied().flatten()
            && graph.try_value(zero_points).map(|value| value.dtype()) != Some(DataType::Uint8)
        {
            return false;
        }
        if node.inputs().get(4).copied().flatten().is_some()
            || node.inputs().get(6).copied().flatten().is_some()
        {
            return false;
        }
        // Keep the general scales_f16 entry: the down variant is chosen when
        // K > N, and it has no normalization prologue.
        k <= n
    }

    /// Shared block-quantization + fp16-scales checks for the fused GEMVs. Admits
    /// both int4 (packed nibble) and int8 (one byte per weight) MatMulNBits: the
    /// fused decode GEMVs and prefill GEMM implement both layouts, keyed off the
    /// `bits` attribute — never a model name.
    fn is_fusable_bits_fp16_matmul(&self, graph: &Graph, node: &nxrt_ir::Node) -> bool {
        if !RMSNORM_FUSION_SUPPORTED_BITS
            .contains(&node.attr("bits").and_then(Attribute::as_int).unwrap_or(4))
        {
            return false;
        }
        if !node
            .attr("block_size")
            .and_then(Attribute::as_int)
            .is_some_and(rmsnorm_fusion_supports_block_size)
        {
            return false;
        }
        // Scales (input 2) must be fp16 so the general scales_f16 kernel runs.
        let Some(scales) = node.inputs().get(2).copied().flatten() else {
            return false;
        };
        graph
            .try_value(scales)
            .is_some_and(|value| value.dtype() == DataType::Float16)
    }
}

impl CudaSwiGluFusion {
    /// Contrib SiLU and alpha=1 Swish have single-op rounding, unlike the
    /// CUDA-private activation recovered from a narrow Sigmoid/Mul pair.
    ///
    /// `com.microsoft.Silu` is the contrib spelling. Standard-domain `Swish` is
    /// the same function whenever its `alpha` is 1 (`Swish(x) = x *
    /// sigmoid(alpha * x)`, and `alpha` defaults to 1), which is how current
    /// exporters emit SwiGLU — Muse-Glimmer's decoder carries 52 of them, one
    /// per layer. Matching only the contrib spelling is what left those models
    /// on the unfused `swish` + `mul` path and, transitively, blocked
    /// `CudaGateUpSwiGluFusion` too, since that pass keys off the marker this
    /// one writes (#1528).
    fn is_silu(node: &Node) -> bool {
        if node.inputs().len() != 1 || node.outputs().len() != 1 {
            return false;
        }
        match node.op_type.as_str() {
            DECOMPOSED_SILU_OP => StandaloneCudaRewrite::matches(node),
            "Silu" => node.domain() == MICROSOFT_DOMAIN,
            "Swish" => {
                matches!(node.domain(), "" | "ai.onnx")
                    && node.attributes.keys().all(|name| name.as_str() == "alpha")
                    && node
                        .attr("alpha")
                        .and_then(Attribute::as_float)
                        .unwrap_or(1.0)
                        == 1.0
            }
            _ => false,
        }
    }
}

impl OptimizationPass for CudaSwiGluFusion {
    fn name(&self) -> &str {
        "CudaSwiGluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        let changed = SWIGLU.rewrite(
            graph,
            |graph, matched| {
                let silu_id = capture_node(matched, "silu")?;
                let silu_output = capture_value(matched, "silu")?;
                let gate = capture_value(matched, "gate")?;
                let up = capture_value(matched, "up")?;
                let mul_id = capture_node(matched, "out")?;
                let silu = graph.node(silu_id);
                let mul = graph.node(mul_id);
                if !Self::is_silu(silu)
                    || graph.outputs().contains(&silu_output)
                    || graph.consumers(silu_output) != [mul_id]
                    || !mul.attributes.is_empty()
                {
                    return Ok(None);
                }

                let gate_value = graph.value(gate);
                let up_value = graph.value(up);
                if gate_value.dtype() != up_value.dtype()
                    || gate_value.shape() != up_value.shape()
                    || !matches!(
                        gate_value.dtype(),
                        DataType::Float16 | DataType::Float32 | DataType::BFloat16
                    )
                {
                    return Ok(None);
                }
                let decomposed = silu.domain() == CUDA_DOMAIN
                    || silu.runtime_artifact::<OrtDecomposedSilu>().is_some();
                if decomposed && !DECOMPOSED_SILU_DTYPES.contains(&gate_value.dtype()) {
                    return Ok(None);
                }
                Ok(Some((silu_id, mul_id, gate, up, decomposed)))
            },
            |graph, (silu_id, mul_id, gate, up, decomposed)| {
                let mul = graph.node(mul_id);
                let mut fused = mul.clone();
                fused.set_inputs(vec![Some(gate), Some(up)]);
                fused
                    .attributes
                    .insert(SILU_MUL_FUSION_ATTR.into(), Attribute::Int(1));
                if decomposed {
                    fused
                        .attributes
                        .insert(DECOMPOSED_SILU_ATTR.into(), Attribute::Int(1));
                    if graph.node(silu_id).requires_runtime_artifact() {
                        fused.set_required_runtime_artifact(Arc::new(StandaloneDecomposedSwiGlu));
                    }
                }
                graph.replace_node(mul_id, fused);
                graph.remove_node(silu_id);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

/// Fuse the paired gate/up projections plus their `Silu(gate) * up` (SwiGLU)
/// into one synthetic `MatMulNBits` node consumed by a dedicated CUDA kernel.
///
/// Runs *after* [`CudaSwiGluFusion`], so the trailing multiply is already the
/// tagged two-input `Mul[_cuda_silu_mul](gate, up)`. When `gate` and `up` are
/// each produced by a three- or four-input `MatMulNBits` sharing the *same*
/// activation, structurally paired (`gate.N == up.N`, `gate.K == up.K`), and
/// compatible with the paired kernel (block-32, 4-bit, fp16 activation/scales/
/// output, persistent weights), the three ops collapse into a single node
/// marked [`GATE_UP_SWIGLU_FUSION_ATTR`] whose inputs are
/// `[x, W_gate, scales_gate, W_up, scales_up]` for symmetric weights, or those
/// five plus a reserved gamma slot and both projections' asymmetric zero points
/// (`[.., None, zp_gate, zp_up]`) for asymmetric weights. The paired kernel
/// reads the activation once, runs both GEMVs (dequantizing `(code - zp) *
/// scale`), and writes `silu(gate)*up` directly — reproducing the two-op fp16
/// rounding so greedy tokens stay byte-identical.
///
/// The gate is purely structural + capability: it detects the op/topology
/// pattern and checks dtype/shape *compatibility*, never a specific model's
/// `K`/`N`. Any shape/dtype/structure mismatch leaves the separate GEMVs +
/// tagged `silu_mul` in place (the existing fallback path), so the pass never
/// misfires.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaGateUpSwiGluFusion;

struct GateUpSwiGluPlan {
    mul_id: NodeId,
    gate_matmul_id: NodeId,
    up_matmul_id: NodeId,
    activation: ValueId,
    gate_weight: ValueId,
    gate_scales: ValueId,
    gate_zero_points: Option<ValueId>,
    up_weight: ValueId,
    up_scales: ValueId,
    up_zero_points: Option<ValueId>,
    gate_out: ValueId,
    up_out: ValueId,
    decomposed_silu: bool,
}

impl OptimizationPass for CudaGateUpSwiGluFusion {
    fn name(&self) -> &str {
        "CudaGateUpSwiGluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        let changed = GATE_UP_SWIGLU.rewrite(
            graph,
            |graph, matched| {
                let mul_id = capture_node(matched, "out")?;
                if graph
                    .node(mul_id)
                    .attr(SILU_MUL_FUSION_ATTR)
                    .and_then(Attribute::as_int)
                    != Some(1)
                {
                    return Ok(None);
                }
                Ok(self.plan_fuse(
                    graph,
                    mul_id,
                    capture_node(matched, "gate")?,
                    capture_node(matched, "up")?,
                ))
            },
            |graph, plan| {
                // Reuse the `Mul` node's slot (and its already-inferred `[.., N]`
                // output value) as the fused node so downstream/output binding is
                // untouched, then drop the two now-dead projection GEMVs. Their
                // outputs lose their only consumer and are GC'd by `remove_node`,
                // leaving no dangling values.
                let mut fused = graph.node(plan.gate_matmul_id).clone();
                fused.set_id(plan.mul_id);
                fused.set_inputs(vec![
                    Some(plan.activation),
                    Some(plan.gate_weight),
                    Some(plan.gate_scales),
                    Some(plan.up_weight),
                    Some(plan.up_scales),
                ]);
                // Asymmetric weights carry per-projection zero points at slots 6/7.
                // Slot 5 is reserved for the RMS-norm gamma that
                // `CudaSkipRmsNormMatMulFusion` folds in later, so leave it empty
                // (None) here; symmetric weights add no trailing slots at all and
                // stay byte-identical to the pre-zero-point contract.
                if let (Some(gate_zp), Some(up_zp)) = (plan.gate_zero_points, plan.up_zero_points) {
                    fused.push_input(None);
                    fused.push_input(Some(gate_zp));
                    fused.push_input(Some(up_zp));
                }
                fused.set_outputs(graph.node(plan.mul_id).outputs().to_vec());
                fused
                    .attributes
                    .insert(GATE_UP_SWIGLU_FUSION_ATTR.into(), Attribute::Int(1));
                if plan.decomposed_silu {
                    fused
                        .attributes
                        .insert(DECOMPOSED_SILU_ATTR.into(), Attribute::Int(1));
                    if graph.node(plan.mul_id).requires_runtime_artifact() {
                        fused.set_required_runtime_artifact(Arc::new(StandaloneDecomposedSwiGlu));
                    }
                }
                graph.replace_node(plan.mul_id, fused);
                debug_assert_eq!(graph.consumers(plan.gate_out).len(), 0);
                debug_assert_eq!(graph.consumers(plan.up_out).len(), 0);
                graph.remove_node(plan.gate_matmul_id);
                graph.remove_node(plan.up_matmul_id);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaGateUpSwiGluFusion {
    fn plan_fuse(
        &self,
        graph: &Graph,
        mul_id: NodeId,
        gate_matmul_id: NodeId,
        up_matmul_id: NodeId,
    ) -> Option<GateUpSwiGluPlan> {
        let mul = graph.try_node(mul_id)?;
        // `CudaSwiGluFusion` always emits `[gate, up]` in this order.
        let gate_out = mul.inputs()[0]?;
        let up_out = mul.inputs()[1]?;
        if gate_out == up_out {
            return None;
        }

        // Each projection output must feed only this multiply and must not
        // escape as a graph output.
        for out in [gate_out, up_out] {
            if graph.consumers(out).len() != 1 || graph.value(out).is_graph_output() {
                return None;
            }
        }

        let gate = self.eligible_projection(graph, gate_matmul_id)?;
        let up = self.eligible_projection(graph, up_matmul_id)?;

        // Structural pairing: both projections must consume the *same*
        // activation and share output width (`N`) and contraction depth (`K`).
        // Paired gate/up projections are structurally required to have equal
        // `N` (they feed the same elementwise `Mul`) and equal `K` (same
        // activation), independent of any specific model's dimensions.
        if gate.activation != up.activation || gate.n != up.n || gate.k != up.k {
            return None;
        }
        // Either both projections carry an asymmetric zero point or neither
        // does: the fused kernel takes both zero-point tensors together.
        if gate.zero_points.is_some() != up.zero_points.is_some() {
            return None;
        }

        Some(GateUpSwiGluPlan {
            mul_id,
            gate_matmul_id,
            up_matmul_id,
            activation: gate.activation,
            gate_weight: gate.weight,
            gate_scales: gate.scales,
            gate_zero_points: gate.zero_points,
            up_weight: up.weight,
            up_scales: up.scales,
            up_zero_points: up.zero_points,
            gate_out,
            up_out,
            decomposed_silu: mul.attr(DECOMPOSED_SILU_ATTR).and_then(Attribute::as_int) == Some(1),
        })
    }

    /// Validate one projection `MatMulNBits` against the paired kernel's
    /// **capability** contract (not any model's dimensions) and return its
    /// `[x, W, scales, (zero_points?)]` value ids plus its `N`/`K` for
    /// structural pairing.
    fn eligible_projection(&self, graph: &Graph, matmul_id: NodeId) -> Option<Projection> {
        let matmul = graph.try_node(matmul_id)?;
        // A/B/scales with an optional asymmetric zero-point (slot 3). The paired
        // kernel dequantizes `(code - zp) * scale` per block, so a 4-input
        // MatMulNBits (Phi-4-mini) fuses just like the 3-input symmetric form
        // (Qwen); a symmetric weight simply omits the zero point. Reject group
        // index (slot 4) and bias (slot 5), which the kernel does not model.
        let present: Vec<ValueId> = matmul.input_values().collect();
        if !(present.len() == 3 || present.len() == 4)
            || matmul.inputs().iter().skip(4).any(Option::is_some)
        {
            return None;
        }
        let zero_points = matmul.inputs().get(3).copied().flatten();

        let n = matmul.attr("N").and_then(Attribute::as_int)? as usize;
        let k = matmul.attr("K").and_then(Attribute::as_int)? as usize;
        let block_size = matmul.attr("block_size").and_then(Attribute::as_int)? as usize;
        let bits = matmul.attr("bits").and_then(Attribute::as_int).unwrap_or(4);
        // Capability compatibility, derived from the paired kernel: block-32
        // scale indexing and 4-bit weight unpacking. `K`/`N` are intentionally
        // unconstrained (the kernel handles any block-aligned `K` via its tail
        // and any `N` via a `column < n` guard), so the fusion generalizes
        // across every model exhibiting the pattern.
        if block_size != GATE_UP_SWIGLU_SUPPORTED_BLOCK_SIZE
            || bits != GATE_UP_SWIGLU_SUPPORTED_BITS
        {
            return None;
        }

        let activation = matmul.inputs()[0]?;
        let weight = matmul.inputs()[1]?;
        let scales = matmul.inputs()[2]?;

        // A single half-precision dtype shared by activation, output and scales,
        // plus persistent (initializer) weights/scales: the exact form the paired
        // kernel reproduces bit-for-bit and the only form that is capture-safe
        // with a fixed device signature.
        //
        // BFloat16 qualifies because `MatMulNBits::run_bf16` stages every dynamic
        // BFloat16 operand into an fp16 arena and caches the two constant scale
        // slots (2 and 4 — the gate/up pair's slots, reserved for exactly this
        // fusion) before dispatching the same fp16 paired kernel. Restricting the
        // gate to Float16 was what kept every BFloat16 decode model on the
        // unfused two-GEMV + `swish` + `mul` path (#1528).
        let activation_dtype = graph.value(activation).dtype();
        if !matches!(activation_dtype, DataType::Float16 | DataType::BFloat16)
            || graph.value(matmul.outputs()[0]?).dtype() != activation_dtype
            || graph.value(scales).dtype() != activation_dtype
        {
            return None;
        }
        if !graph.initializers().contains_key(&weight)
            || !graph.initializers().contains_key(&scales)
        {
            return None;
        }
        // A persistent zero point (uint8 initializer) is required when present so
        // the fused kernel's fixed device signature stays capture-safe.
        if let Some(zero_points) = zero_points
            && (graph.value(zero_points).dtype() != DataType::Uint8
                || !graph.initializers().contains_key(&zero_points))
        {
            return None;
        }

        Some(Projection {
            activation,
            weight,
            scales,
            zero_points,
            n,
            k,
        })
    }
}

struct Projection {
    activation: ValueId,
    weight: ValueId,
    scales: ValueId,
    zero_points: Option<ValueId>,
    n: usize,
    k: usize,
}

/// Environment opt-in: set to `1` to enable [`CudaQkvProjectionFusion`].
///
/// The pass is **disabled by default**. An end-to-end A/B on Muse-Glimmer-30B
/// int4 (#872 follow-up) showed the fusion is byte-exact and cuts the captured
/// `MatMulNBits` launch count 417 → 313 (−104 GEMV launches/token), yet decode
/// throughput is flat-to-marginally-worse (47.33 → 47.26 tok/s median). Decode
/// is weight-bandwidth/compute-floor bound, not expensive-dispatch bound, so
/// enabling the fusion by default would ship a (small) regression for no gain.
/// The correct, tested implementation is retained behind this flag for future
/// architectures where the projections are dispatch-bound (e.g. fp16 activations
/// or shapes with a higher launch-latency-to-bandwidth ratio).
const QKV_FUSION_ENABLE_ENV: &str = "ONNX_GENAI_CUDA_ENABLE_QKV_FUSION";

fn qkv_fusion_enabled() -> bool {
    crate::bench_tuning::var_os(QKV_FUSION_ENABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Fuse the three per-decoder-layer attention projections (`q_proj`, `k_proj`,
/// `v_proj`) — separate `MatMulNBits` GEMVs that all read the *same*
/// input-normalization activation — into a single wider `MatMulNBits` whose
/// output is demultiplexed by one `Split` back to the original Q/K/V consumers.
///
/// ## Why (the lever this tests)
///
/// Under CUDA-graph capture, decode is dominated by serially issued grid
/// launches. Prior work (#870, #872) showed reducing *cheap* elementwise node
/// count does not help. This pass tests the remaining hypothesis by cutting the
/// count of *expensive* GEMV launches: 3 projection launches/layer become 1
/// (+ one `Split` copy), i.e. −2 `MatMulNBits` launches × 52 layers = −104
/// GEMV launches/token. If tok/s improves, decode is dispatch-bound on the
/// expensive path; if flat/worse, it is weight-bandwidth/compute-floor bound
/// (the three projections read disjoint weights, so fusing cannot reduce bytes).
///
/// ## Result (measured, Muse-Glimmer-30B int4, #872 follow-up)
///
/// The fusion is byte-exact and cuts the captured `MatMulNBits` launch count
/// 417 → 313 (−104 GEMV launches/token, capture stays 1 segment / 0 seams), yet
/// decode throughput is **flat-to-marginally-worse** (47.33 → 47.26 tok/s median
/// over 3 interleaved trials). The three projections read disjoint weights, so
/// fusing cannot cut bytes moved — this is the definitive evidence that decode
/// is weight-bandwidth/compute-floor bound, not expensive-dispatch bound. The
/// pass is therefore **disabled by default** (opt-in via
/// [`QKV_FUSION_ENABLE_ENV`]) and retained for future dispatch-bound shapes.
///
/// ## Byte-exactness
///
/// `MatMulNBits` computes each output column independently from its own weight
/// row / scale / zero-point block, reducing over the shared contraction `K`.
/// Column-concatenating the Q, K, V weight/scale/zero-point initializers along
/// their output (`N`) axis therefore leaves every column's dequant + reduction
/// bit-for-bit identical; the trailing `Split` is a pure copy. Greedy tokens
/// stay byte-identical (verified end-to-end).
///
/// ## Gate (structural + capability, never a specific model's dimensions)
///
/// Fires on a `GroupQueryAttention` whose query/key/value trace back to three
/// distinct `MatMulNBits` GEMVs that (a) share one activation input, (b) share
/// `K`, `block_size` (32) and `bits` (4), (c) hold persistent initializer
/// weights/scales (and either all or none carry an asymmetric zero point), and
/// (d) each feed exactly one consumer and no graph output. Any mismatch leaves
/// the three separate GEMVs untouched.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaQkvProjectionFusion;

struct QkvProj {
    matmul: NodeId,
    out: ValueId,
    weight: ValueId,
    scales: ValueId,
    zero_points: Option<ValueId>,
    activation: ValueId,
    n: usize,
    k: usize,
    block_size: i64,
    bits: i64,
}

struct QkvFusionPlan {
    activation: ValueId,
    q: QkvProj,
    k: QkvProj,
    v: QkvProj,
}

impl OptimizationPass for CudaQkvProjectionFusion {
    fn name(&self) -> &str {
        "CudaQkvProjectionFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if !qkv_fusion_enabled() {
            return Ok(());
        }
        self.fuse_all(graph, ctx)
    }
}

impl CudaQkvProjectionFusion {
    /// Perform the fusion regardless of the [`QKV_FUSION_ENABLE_ENV`] gate.
    /// `run` applies the opt-in gate and then delegates here; tests exercise the
    /// fusion logic directly without mutating process-global environment state.
    fn fuse_all(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let gqa_nodes: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "GroupQueryAttention" && node.domain() == MICROSOFT_DOMAIN)
                    .then_some(id)
            })
            .collect();

        let session = MatchSession::new(graph)?;
        let mut plans: Vec<QkvFusionPlan> = Vec::new();
        for gqa_id in gqa_nodes {
            let gqa = graph.node(gqa_id);
            let mut projections = Vec::new();
            for input in gqa.inputs().iter().take(3) {
                let Some(input) = input else { break };
                let Some(matched) = session.match_upstream(
                    &QUANTIZED_PROJECTION,
                    *input,
                    0,
                    12,
                    MatchOptions {
                        budget_scope: MatchBudgetScope::Root,
                        ..Default::default()
                    },
                )?
                else {
                    break;
                };
                projections.push(matched.nodes()[0]);
            }
            let [q_mm, k_mm, v_mm] = projections.as_slice() else {
                continue;
            };
            if let Some(plan) = self.plan_fuse(graph, *q_mm, *k_mm, *v_mm) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            self.apply_fuse(graph, ctx, plan)?;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }

    fn plan_fuse(
        &self,
        graph: &Graph,
        q_mm: NodeId,
        k_mm: NodeId,
        v_mm: NodeId,
    ) -> Option<QkvFusionPlan> {
        if q_mm == k_mm || q_mm == v_mm || k_mm == v_mm {
            return None;
        }

        let q = self.eligible_projection(graph, q_mm)?;
        let k = self.eligible_projection(graph, k_mm)?;
        let v = self.eligible_projection(graph, v_mm)?;

        // All three projections must read the same activation and be mutually
        // compatible (shared contraction depth, quantization geometry, and
        // zero-point presence) so their weights concatenate byte-exactly.
        if q.activation != k.activation || q.activation != v.activation {
            return None;
        }
        if q.k != k.k || q.k != v.k {
            return None;
        }
        if q.block_size != k.block_size || q.block_size != v.block_size {
            return None;
        }
        if q.bits != k.bits || q.bits != v.bits {
            return None;
        }
        if q.zero_points.is_some() != k.zero_points.is_some()
            || q.zero_points.is_some() != v.zero_points.is_some()
        {
            return None;
        }
        // Weight/scale (and zero-point) element types must match across the
        // three so the concatenated initializer stays homogeneous.
        if graph.value(q.out).dtype() != graph.value(k.out).dtype()
            || graph.value(q.out).dtype() != graph.value(v.out).dtype()
        {
            return None;
        }
        if graph.initializers().get(&q.scales)?.dtype()
            != graph.initializers().get(&k.scales)?.dtype()
            || graph.initializers().get(&q.scales)?.dtype()
                != graph.initializers().get(&v.scales)?.dtype()
        {
            return None;
        }

        Some(QkvFusionPlan {
            activation: q.activation,
            q,
            k,
            v,
        })
    }

    /// Validate one projection `MatMulNBits` against the capability contract and
    /// return its value ids + geometry, or `None` if it cannot be fused.
    fn eligible_projection(&self, graph: &Graph, matmul_id: NodeId) -> Option<QkvProj> {
        let node = graph.try_node(matmul_id)?;
        // `[activation, weight, scales]` plus an optional asymmetric zero point
        // (slot 3). Reject a group index (slot 4) or bias (slot 5).
        let present: Vec<ValueId> = node.input_values().collect();
        if !(present.len() == 3 || present.len() == 4)
            || node.inputs().iter().skip(4).any(Option::is_some)
        {
            return None;
        }
        let zero_points = node.inputs().get(3).copied().flatten();

        let n = node.attr("N").and_then(Attribute::as_int)? as usize;
        let k = node.attr("K").and_then(Attribute::as_int)? as usize;
        let block_size = node.attr("block_size").and_then(Attribute::as_int)?;
        let bits = node.attr("bits").and_then(Attribute::as_int).unwrap_or(4);
        // Match the block-32 / 4-bit form the concatenation reasons about; the
        // byte layout of any other geometry is not assumed here.
        if block_size != GATE_UP_SWIGLU_SUPPORTED_BLOCK_SIZE as i64
            || bits != GATE_UP_SWIGLU_SUPPORTED_BITS
        {
            return None;
        }

        let activation = node.inputs()[0]?;
        let weight = node.inputs()[1]?;
        let scales = node.inputs()[2]?;
        if !graph.initializers().contains_key(&weight)
            || !graph.initializers().contains_key(&scales)
        {
            return None;
        }
        if let Some(zp) = zero_points
            && !graph.initializers().contains_key(&zp)
        {
            return None;
        }

        // The projection output must feed exactly one consumer and not escape as
        // a graph output, so reusing it as a `Split` output is safe.
        let out = node.outputs()[0]?;
        if graph.consumers(out).len() != 1 || graph.value(out).is_graph_output() {
            return None;
        }

        Some(QkvProj {
            matmul: matmul_id,
            out,
            weight,
            scales,
            zero_points,
            activation,
            n,
            k,
            block_size,
            bits,
        })
    }

    fn apply_fuse(
        &self,
        graph: &mut Graph,
        ctx: &PassContext,
        plan: QkvFusionPlan,
    ) -> OptimizerResult<()> {
        let QkvFusionPlan {
            activation,
            q,
            k,
            v,
        } = plan;
        let n_total = q.n + k.n + v.n;

        // Concatenate the int4 weight / scale / (zero-point) initializers along
        // their output (`N`) axis. Axis 0 is the outermost, row-major dimension,
        // so an N-axis concatenation is a byte concatenation; each sub-tensor is
        // byte-aligned (`N * n_blocks` even for the zero points), keeping it exact.
        let weight_bytes = self.concat_initializers(graph, ctx, &[q.weight, k.weight, v.weight])?;
        let scale_bytes = self.concat_initializers(graph, ctx, &[q.scales, k.scales, v.scales])?;
        let zero_bytes = match (q.zero_points, k.zero_points, v.zero_points) {
            (Some(qz), Some(kz), Some(vz)) => {
                Some(self.concat_initializers(graph, ctx, &[qz, kz, vz])?)
            }
            _ => None,
        };

        // Fused weight dims: [N_total, n_blocks, blob] cloned from Q (the three
        // share n_blocks/blob because they share K, block_size and bits).
        let q_weight = graph.initializers().get(&q.weight).ok_or_else(|| {
            OptimizerError::Fusion("qkv fusion: missing q weight initializer".into())
        })?;
        let mut weight_dims = q_weight.dims().to_vec();
        let weight_dtype = q_weight.dtype();
        if weight_dims.is_empty() {
            return Err(OptimizerError::Fusion(
                "qkv fusion: scalar weight initializer".into(),
            ));
        }
        weight_dims[0] = n_total;

        let scale_dtype = graph
            .initializers()
            .get(&q.scales)
            .ok_or_else(|| OptimizerError::Fusion("qkv fusion: missing q scales".into()))?
            .dtype();

        let fused_weight = graph.create_value(weight_dtype, static_shape(weight_dims.clone()));
        graph.set_initializer(
            fused_weight,
            WeightRef::Inline(TensorData::from_raw(weight_dtype, weight_dims, weight_bytes).into()),
        );

        let scale_len = scale_bytes.len() / scale_dtype.byte_size().max(1);
        let fused_scales = graph.create_value(scale_dtype, static_shape(vec![scale_len]));
        graph.set_initializer(
            fused_scales,
            WeightRef::Inline(
                TensorData::from_raw(scale_dtype, vec![scale_len], scale_bytes).into(),
            ),
        );

        let fused_zero = zero_bytes.map(|bytes| {
            let value = graph.create_value(DataType::Uint8, static_shape(vec![bytes.len()]));
            graph.set_initializer(
                value,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![bytes.len()], bytes).into(),
                ),
            );
            value
        });

        // Fused MatMulNBits output: Q's output shape with the trailing (`N`) axis
        // widened to N_total.
        let out_dtype = graph.value(q.out).dtype();
        let mut fused_shape = graph.value(q.out).shape().to_vec();
        match fused_shape.last_mut() {
            Some(dim) => *dim = Dim::Static(n_total),
            None => {
                return Err(OptimizerError::Fusion(
                    "qkv fusion: scalar projection output".into(),
                ));
            }
        }
        let fused_out = graph.create_value(out_dtype, fused_shape);

        // Clone Q's attributes (preserving block_size/bits/accuracy_level/etc.)
        // and widen N.
        let mut attributes = graph.node(q.matmul).attributes.clone();
        attributes.insert("N".into(), Attribute::Int(n_total as i64));
        let version = graph.node(q.matmul).version;

        let mut fused_inputs = vec![Some(activation), Some(fused_weight), Some(fused_scales)];
        if let Some(zero) = fused_zero {
            fused_inputs.push(Some(zero));
        }
        let mut fused_matmul = Node::new(NodeId(0), "MatMulNBits", fused_inputs, vec![fused_out]);
        fused_matmul.set_domain(MICROSOFT_DOMAIN);
        fused_matmul.version = version;
        fused_matmul.attributes = attributes;
        graph.insert_node(fused_matmul);

        // Drop the three now-redundant projection GEMVs. Their outputs survive
        // (each still has its downstream consumer) with a cleared producer, so
        // they can be re-attached as the Split outputs below.
        let axis = graph.value(q.out).shape().len() as i64 - 1;
        for proj in [&q, &k, &v] {
            graph.remove_node(proj.matmul);
        }
        // Retire the original per-projection weight/scale/zero-point initializers
        // so they are neither uploaded nor left dangling.
        for proj in [&q, &k, &v] {
            for value in [Some(proj.weight), Some(proj.scales), proj.zero_points]
                .into_iter()
                .flatten()
            {
                graph.remove_initializer(value);
                graph.gc_value_if_orphan(value);
            }
        }

        // One Split demuxes [Q|K|V] back to the original consumer edges.
        let mut split = Node::new(
            NodeId(0),
            "Split",
            vec![Some(fused_out)],
            vec![q.out, k.out, v.out],
        );
        split.attributes.insert("axis".into(), Attribute::Int(axis));
        split.attributes.insert(
            "split".into(),
            Attribute::Ints(vec![q.n as i64, k.n as i64, v.n as i64]),
        );
        graph.insert_node(split);

        Ok(())
    }

    /// Read and byte-concatenate the raw little-endian bytes of several
    /// initializers in order.
    fn concat_initializers(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        values: &[ValueId],
    ) -> OptimizerResult<Vec<u8>> {
        let mut out = Vec::new();
        for &value in values {
            let weight = graph.initializers().get(&value).ok_or_else(|| {
                OptimizerError::Fusion("qkv fusion: missing initializer for concat".into())
            })?;
            let bytes = ctx.initializer_bytes(weight).ok_or_else(|| {
                OptimizerError::Fusion("qkv fusion: could not resolve initializer bytes".into())
            })?;
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }
}

/// Lower a capture-unsafe `If` whose branches are pure, side-effect-free
/// constant selections into an on-device `Where`, so its loop-invariant scalar
/// predicate is evaluated on the device every step and the decode collapses from
/// two captured CUDA graphs into one — with **no** per-step host `cond` readback
/// / graph split.
///
/// ## The seam this removes
///
/// A decoder's rotary-embedding cache selector exports as
/// `Greater(seq_len, T) → If → (cos_cache, sin_cache)`, where each `If` branch is
/// just `Constant`s emitting a full cos/sin table (a short-context table sized to
/// `T`, and a long-context table sized to the model's max positions). Executing
/// the `If` reads the predicate to the **host** every decode step to pick a
/// branch, which splits the captured graph in two around the read. During steady
/// decode the predicate is loop-invariant, yet the host round-trip and the
/// mid-step graph boundary cost real wall-clock time.
///
/// ## The rewrite (topology + shape driven, never model identity)
///
/// The pass fires on any `If` whose two branches contain **only** `Constant`
/// nodes (so each output depends on nothing but its own constant — pure, no outer
/// captures, guaranteed loop-invariant) and whose per-output branch tensors are
/// selectable on-device. For output `i` it emits
/// `Where(cond, then_const_i, else_const_i)`, keeping both branch tables resident
/// as constants and evaluating the *device* predicate (`Greater`'s bool output)
/// every step. The `If` and its subgraphs are deleted; `cond` is rewired to the
/// `Where`s. `Where`'s capture-safe path (see `kernels::where_op`) then folds
/// into the single captured graph.
///
/// ## Correctness (why the selection stays exact, including at the boundary)
///
/// `Where` recomputes the selection from the live predicate every step, so a
/// genuine branch flip is never missed — unlike a host memo, there is no stale
/// branch. Two shape cases:
///
/// * **Equal-shaped branches** — `then` and `else` tensors have identical shape.
///   The `Where` is a byte-exact select for either predicate value,
///   unconditionally correct for any consumer.
/// * **Differing leading dimension** (the LongRoPE case: `else` short table
///   `[T, ..]`, `then` long table `[maxpos, ..]`, `maxpos > T`, trailing dims
///   equal). The predicate must be `Greater`/`GreaterOrEqual(_, T)` and the
///   short table's leading dim must equal `T`. The short (`else`) table is padded
///   with zeros up to the long leading dim so both operands share the long
///   shape. When the predicate is false the short branch is selected: its
///   original `[0, T)` rows are preserved byte-for-byte, and the appended rows at
///   indices `>= T` are ones the *original* short table never had — so no
///   execution that was in-bounds against the original model can ever read them.
///   When the predicate is true the long branch is selected unchanged. The
///   selection therefore matches the original `If` for every predicate value and
///   crosses the `T` boundary exactly.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaOnDeviceConstantSelect;

/// One rewritten `If` output: the surviving `If`-output value (reused as the
/// `Where` output) plus the materialized constant operands for `Where`.
struct SelectOutput {
    value: ValueId,
    dtype: DataType,
    out_dims: Vec<usize>,
    /// `then` (predicate-true) constant, already sized to `out_dims`.
    x_bytes: Vec<u8>,
    /// `else` (predicate-false) constant, padded to `out_dims`.
    y_bytes: Vec<u8>,
}

struct SelectPlan {
    if_node: NodeId,
    then_key: (NodeId, nxrt_ir::GraphAttribute),
    else_key: (NodeId, nxrt_ir::GraphAttribute),
    cond: ValueId,
    name: String,
    outputs: Vec<SelectOutput>,
}

impl OptimizationPass for CudaOnDeviceConstantSelect {
    fn name(&self) -> &str {
        "CudaOnDeviceConstantSelect"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                (node.op_type == "If" && matches!(node.domain(), "" | "ai.onnx")).then_some(id)
            })
            .collect();

        let session = MatchSession::new(graph)?;
        let mut thresholds = std::collections::HashMap::new();
        for matched in session.find_matches(
            &THRESHOLD,
            MatchOptions {
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )? {
            thresholds.insert(
                capture_value(&matched, "out")?,
                capture_value(&matched, "threshold")?,
            );
        }
        let mut plans: Vec<SelectPlan> = Vec::new();
        for if_node in candidates {
            let Some(then_branch) = graph.subgraphs().get(&(if_node, "then_branch".into())) else {
                continue;
            };
            let Some(else_branch) = graph.subgraphs().get(&(if_node, "else_branch".into())) else {
                continue;
            };
            if !branch_is_pure_constants(then_branch)? || !branch_is_pure_constants(else_branch)? {
                continue;
            }
            if let Some(plan) = self.plan_select(graph, ctx, if_node, &thresholds) {
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        for plan in plans {
            // Delete the host `If` first: its output values survive because
            // downstream consumers still reference them, so they can be reused
            // as the `Where` outputs (SSA: one producer, now the `Where`).
            graph.remove_node(plan.if_node);
            graph.remove_subgraph(plan.then_key.0, &plan.then_key.1);
            graph.remove_subgraph(plan.else_key.0, &plan.else_key.1);
            for (index, out) in plan.outputs.into_iter().enumerate() {
                if graph.try_value(out.value).is_none() {
                    continue;
                }
                let shape = static_shape(out.out_dims.clone());
                let x = graph.create_value(out.dtype, shape.clone());
                graph.set_initializer(
                    x,
                    WeightRef::Inline(
                        TensorData::from_raw(out.dtype, out.out_dims.clone(), out.x_bytes).into(),
                    ),
                );
                let y = graph.create_value(out.dtype, shape.clone());
                graph.set_initializer(
                    y,
                    WeightRef::Inline(
                        TensorData::from_raw(out.dtype, out.out_dims.clone(), out.y_bytes).into(),
                    ),
                );

                let mut value = graph.value_mut(out.value);
                value.set_dtype(out.dtype);
                value.set_shape(shape);

                let mut node = nxrt_ir::Node::new(
                    NodeId(0),
                    "Where",
                    vec![Some(plan.cond), Some(x), Some(y)],
                    vec![out.value],
                );
                node.name = format!("{}/on_device_select_{index}", plan.name);
                graph.insert_node(node);
            }
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaOnDeviceConstantSelect {
    fn plan_select(
        &self,
        graph: &Graph,
        ctx: &PassContext,
        if_node: NodeId,
        thresholds: &std::collections::HashMap<ValueId, ValueId>,
    ) -> Option<SelectPlan> {
        let node = graph.try_node(if_node)?;
        let cond = node.inputs().first().copied().flatten()?;
        let then_key = (if_node, "then_branch".into());
        let else_key = (if_node, "else_branch".into());
        let then_branch = graph.subgraphs().get(&then_key)?;
        let else_branch = graph.subgraphs().get(&else_key)?;

        let output_count = node.outputs().len();
        if output_count == 0
            || then_branch.outputs().len() != output_count
            || else_branch.outputs().len() != output_count
        {
            return None;
        }

        // The predicate-false / -true index tie (only needed when a branch is
        // padded): `cond = Greater/GreaterOrEqual(_, T)` with a scalar-int `T`.
        let threshold = thresholds
            .get(&cond)
            .and_then(|&value| scalar_int(graph, ctx, value));

        let mut outputs = Vec::with_capacity(output_count);
        for (i, &out_slot) in node.outputs().iter().enumerate().take(output_count) {
            let then_tensor = branch_constant(then_branch, then_branch.outputs()[i])?;
            let else_tensor = branch_constant(else_branch, else_branch.outputs()[i])?;
            if then_tensor.dtype != else_tensor.dtype {
                return None;
            }
            let dtype = then_tensor.dtype;
            let elem = dtype.byte_size();
            if elem == 0 || dtype.is_sub_byte() {
                return None;
            }
            let then_dims = then_tensor.dims.clone();
            let else_dims = else_tensor.dims.clone();
            let then_bytes: &[u8] = &then_tensor.data;
            let else_bytes: &[u8] = &else_tensor.data;
            // Guard against malformed constants before trusting the byte lengths.
            if then_bytes.len() != dims_bytes(&then_dims, elem)?
                || else_bytes.len() != dims_bytes(&else_dims, elem)?
            {
                return None;
            }

            let plan = if then_dims == else_dims {
                // Equal-shaped select: byte-exact for either predicate value.
                SelectOutput {
                    value: out_slot?,
                    dtype,
                    out_dims: then_dims,
                    x_bytes: then_bytes.to_vec(),
                    y_bytes: else_bytes.to_vec(),
                }
            } else {
                // Differing leading dim: the predicate-true (`then`) branch must
                // be the larger table; the predicate-false (`else`) branch is
                // padded, and its original leading dim must equal the `Greater`
                // threshold so the appended rows are provably never indexed.
                let (then_lead, then_trail) = split_leading(&then_dims)?;
                let (else_lead, else_trail) = split_leading(&else_dims)?;
                if then_trail != else_trail || then_lead <= else_lead {
                    return None;
                }
                let threshold = threshold?;
                // This tie is a RoPE-cache-pattern topological proxy, not a
                // general proof for arbitrary Ifs: the consumer only indexes
                // rows below `threshold` while the predicate is false.
                if i64::try_from(else_lead).ok()? != threshold {
                    return None;
                }
                let row_bytes = else_trail.iter().product::<usize>().checked_mul(elem)?;
                let mut y_bytes = else_bytes.to_vec();
                let pad_rows = then_lead.checked_sub(else_lead)?;
                y_bytes.resize(else_bytes.len() + pad_rows.checked_mul(row_bytes)?, 0);
                SelectOutput {
                    value: out_slot?,
                    dtype,
                    out_dims: then_dims,
                    x_bytes: then_bytes.to_vec(),
                    y_bytes,
                }
            };
            outputs.push(plan);
        }

        Some(SelectPlan {
            if_node,
            then_key,
            else_key,
            cond,
            name: node.name.clone(),
            outputs,
        })
    }
}

/// Whether every node in `branch` is a producer-less `Constant` with no formal
/// inputs — a pure, side-effect-free constant selection with no outer captures.
fn branch_is_pure_constants(branch: &Graph) -> OptimizerResult<bool> {
    if !branch.inputs().is_empty() {
        return Ok(false);
    }
    let session = MatchSession::new(branch)?;
    let matched = session.find_matches(
        &CONSTANT,
        MatchOptions {
            budget_scope: MatchBudgetScope::Root,
            ..Default::default()
        },
    )?;
    Ok(matched.len() == branch.num_nodes()
        && matched.iter().all(|m| {
            matches!(
                branch.node(m.nodes()[0]).attr("value"),
                Some(Attribute::Tensor(_))
            )
        }))
}

/// Read the `Constant` tensor backing branch output `out`, or `None` if `out` is
/// not produced by a default-domain `Constant` with a `value` tensor attribute.
fn branch_constant(branch: &Graph, out: ValueId) -> Option<&TensorData> {
    let producer = branch.try_value(out)?.producer()?;
    let node = branch.try_node(producer)?;
    match node.attr("value") {
        Some(Attribute::Tensor(tensor)) => Some(tensor),
        _ => None,
    }
}

/// Read a single-element integer value, whether backed by an initializer or a
/// `Constant` node. Returns `None` for non-integer or multi-element tensors.
fn scalar_int(graph: &Graph, ctx: &PassContext, value: ValueId) -> Option<i64> {
    let tensor_owned;
    let tensor: &TensorData = if let Some(weight) = graph.initializers().get(&value) {
        match weight {
            WeightRef::Inline(tensor) => tensor,
            WeightRef::Unresolved { .. } => return None,
            WeightRef::External { .. } => {
                tensor_owned = TensorData::from_raw(
                    weight.dtype(),
                    weight.dims().to_vec(),
                    ctx.initializer_bytes(weight)?.to_vec(),
                );
                &tensor_owned
            }
        }
    } else {
        let producer = graph.try_value(value)?.producer()?;
        match graph.try_node(producer)?.attr("value") {
            Some(Attribute::Tensor(tensor)) => tensor,
            _ => return None,
        }
    };
    if tensor.dims.iter().product::<usize>() != 1 {
        return None;
    }
    match tensor.dtype {
        DataType::Int64 => Some(i64::from_le_bytes(tensor.data.get(..8)?.try_into().ok()?)),
        DataType::Int32 => Some(i64::from(i32::from_le_bytes(
            tensor.data.get(..4)?.try_into().ok()?,
        ))),
        _ => None,
    }
}

/// Split a shape into `(leading, trailing)` where `trailing` is `dims[1..]`.
fn split_leading(dims: &[usize]) -> Option<(usize, Vec<usize>)> {
    let (&lead, trail) = dims.split_first()?;
    Some((lead, trail.to_vec()))
}

/// Byte length of a dense tensor of `dims` with `elem`-byte elements.
fn dims_bytes(dims: &[usize], elem: usize) -> Option<usize> {
    dims.iter().product::<usize>().checked_mul(elem)
}

/// Recursively collect outer-scope value names captured by `graph` or any
/// descendant subgraph (both `Graph::subgraphs` and inline `Attribute::Graph` /
/// `Attribute::Graphs` attributes).
fn required_outer_names_recursive(graph: &Graph) -> std::collections::HashSet<String> {
    let formal: std::collections::HashSet<ValueId> = graph.inputs().iter().copied().collect();
    let local_names: std::collections::HashSet<&str> = graph
        .values()
        .iter()
        .filter_map(|(_, v)| v.name.as_deref())
        .collect();
    let mut required = std::collections::HashSet::new();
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

/// Collect every outer-scope [`ValueId`] lexically captured by any descendant
/// subgraph of `graph`.
fn collect_captured_values(graph: &Graph) -> std::collections::HashSet<ValueId> {
    let mut captured: std::collections::HashSet<ValueId> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let names: std::collections::HashMap<&str, ValueId> = graph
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

const FUSED_GEMM_FUSION_ENABLE_ENV: &str = "ONNX_GENAI_CUDA_ENABLE_FUSED_GEMM_FUSION";

fn fused_gemm_fusion_enabled() -> bool {
    crate::bench_tuning::var_os(FUSED_GEMM_FUSION_ENABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Opt-in recovery of CUDA cuBLASLt FP32 `FusedGemm` (`MatMul + Add + Relu`)
/// and `FusedMatMulBias` (`MatMul + Add`) from standard ONNX subgraphs.
///
/// Off by default (`ONNX_GENAI_CUDA_ENABLE_FUSED_GEMM_FUSION=1` to enable) so
/// capturable dense 2-D `MatMul` chains retain CUDA graph capture (cuBLASLt
/// `FusedMatMulBias`/`FusedGemm` decline capture). Restricted strictly to
/// `Float32` so narrow FP16/BF16 graphs keep unfused ONNX intermediate rounding
/// between `MatMul` and `Add`. Eligibility is gated directly by
/// [`crate::kernels::fused_gemm::unsupported_reason`].
struct CudaFusedGemmFusion(CudaRewriteTarget);

struct CudaFusedGemmPlan {
    remove_nodes: Vec<NodeId>,
    replace_node: NodeId,
    replacement: Node,
}

impl OptimizationPass for CudaFusedGemmFusion {
    fn name(&self) -> &str {
        "CudaFusedGemmFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() || !fused_gemm_fusion_enabled() {
            return Ok(());
        }
        let domain = self.0.domain();
        let mut changed = false;

        // Fuse the longer `MatMul + Add + Relu → FusedGemm` pattern first so
        // `MatMul + Add` does not pre-empt it.
        changed |= FUSED_GEMM_RELU.rewrite(
            graph,
            |graph, matched| {
                let mm_id = capture_node(matched, "mm")?;
                let sum_id = capture_node(matched, "sum")?;
                let relu_id = capture_node(matched, "out")?;
                let a = capture_value(matched, "a")?;
                let b = capture_value(matched, "b")?;
                let bias = capture_value(matched, "bias")?;
                let out = capture_value(matched, "out")?;
                Ok(plan_cuda_fused_gemm(
                    graph,
                    "FusedGemm",
                    vec![mm_id, sum_id],
                    relu_id,
                    [a, b, bias],
                    out,
                ))
            },
            |graph, plan| {
                let name = graph.node(plan.replace_node).name.clone();
                let mut replacement = plan.replacement;
                replacement.name = name;
                self.0.stamp(&mut replacement, "FusedGemm");
                graph.replace_node(plan.replace_node, replacement);
                for id in plan.remove_nodes {
                    graph.remove_node(id);
                }
                graph.ensure_opset_import(domain, 1);
            },
        )?;

        changed |= FUSED_MATMUL_BIAS.rewrite(
            graph,
            |graph, matched| {
                let mm_id = capture_node(matched, "mm")?;
                let add_id = capture_node(matched, "out")?;
                let a = capture_value(matched, "a")?;
                let b = capture_value(matched, "b")?;
                let bias = capture_value(matched, "bias")?;
                let out = capture_value(matched, "out")?;
                Ok(plan_cuda_fused_gemm(
                    graph,
                    "FusedMatMulBias",
                    vec![mm_id],
                    add_id,
                    [a, b, bias],
                    out,
                ))
            },
            |graph, plan| {
                let name = graph.node(plan.replace_node).name.clone();
                let mut replacement = plan.replacement;
                replacement.name = name;
                self.0.stamp(&mut replacement, "FusedMatMulBias");
                graph.replace_node(plan.replace_node, replacement);
                for id in plan.remove_nodes {
                    graph.remove_node(id);
                }
                graph.ensure_opset_import(domain, 1);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

fn plan_cuda_fused_gemm(
    graph: &Graph,
    fused_op: &str,
    remove_nodes: Vec<NodeId>,
    replace_node: NodeId,
    [a, b, bias]: [ValueId; 3],
    out: ValueId,
) -> Option<CudaFusedGemmPlan> {
    for &id in remove_nodes.iter().chain(std::iter::once(&replace_node)) {
        let node = graph.try_node(id)?;
        if !node.is_default_domain()
            || !node.attributes.is_empty()
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            return None;
        }
    }
    // Restrict to Float32 so narrow Float16/BFloat16 intermediate rounding
    // between MatMul and Add is never silently altered by cuBLASLt FP32 epilogue.
    if graph.value(a).dtype() != DataType::Float32
        || [b, bias, out]
            .into_iter()
            .any(|v| graph.value(v).dtype() != DataType::Float32)
    {
        return None;
    }
    let a_shape = graph.value(a).tensor_shape()?.clone();
    let b_shape = graph.value(b).tensor_shape()?.clone();
    let bias_shape = graph.value(bias).tensor_shape()?.clone();
    let replacement = Node::new(
        NodeId(0),
        fused_op,
        vec![Some(a), Some(b), Some(bias)],
        vec![out],
    );
    if crate::kernels::fused_gemm::unsupported_reason(&replacement, &[a_shape, b_shape, bias_shape])
        .is_some()
    {
        return None;
    }
    Some(CudaFusedGemmPlan {
        remove_nodes,
        replace_node,
        replacement,
    })
}

/// Recover single-launch CUDA FP32 `BiasGelu` (`approximate="none"`) and
/// `FastGelu` (`approximate="tanh"`) from standard `Add(X, bias) → Gelu`.
///
/// Restricted to `Float32` where `Add + Gelu` is bit-identical to the fused
/// kernel (narrow `Float16`/`BFloat16` `BiasGelu` / biased `FastGelu` stay
/// unlowered pre-EP to preserve FP32 intermediate accumulation).
struct CudaBiasGeluFusion(CudaRewriteTarget);

struct CudaBiasGeluPlan {
    add_id: NodeId,
    gelu_id: NodeId,
    x: ValueId,
    bias: ValueId,
    out: ValueId,
    fused_op: &'static str,
}

impl OptimizationPass for CudaBiasGeluFusion {
    fn name(&self) -> &str {
        "CudaBiasGeluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        let domain = self.0.domain();
        let changed = BIAS_GELU.rewrite(
            graph,
            |graph, matched| {
                let add_id = capture_node(matched, "sum")?;
                let gelu_id = capture_node(matched, "out")?;
                let x = capture_value(matched, "x")?;
                let bias = capture_value(matched, "bias")?;
                let out = capture_value(matched, "out")?;
                Ok(plan_cuda_bias_gelu(graph, add_id, gelu_id, x, bias, out))
            },
            |graph, plan| {
                let name = graph.node(plan.gelu_id).name.clone();
                let mut fused = Node::new(
                    NodeId(0),
                    plan.fused_op,
                    vec![Some(plan.x), Some(plan.bias)],
                    vec![plan.out],
                );
                self.0.stamp(&mut fused, plan.fused_op);
                if matches!(self.0, CudaRewriteTarget::OrtPlugin) {
                    fused.set_runtime_artifact(Arc::new(OrtDecomposedBiasGelu));
                }
                fused.name = name;
                graph.replace_node(plan.gelu_id, fused);
                graph.remove_node(plan.add_id);
                graph.ensure_opset_import(domain, 1);
            },
        )?;
        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

fn plan_cuda_bias_gelu(
    graph: &Graph,
    add_id: NodeId,
    gelu_id: NodeId,
    x: ValueId,
    bias: ValueId,
    out: ValueId,
) -> Option<CudaBiasGeluPlan> {
    let add = graph.try_node(add_id)?;
    let gelu = graph.try_node(gelu_id)?;
    if !add.is_default_domain()
        || !add.attributes.is_empty()
        || !add.overload.is_empty()
        || add.has_runtime_artifact()
        || !gelu.is_default_domain()
        || !gelu.overload.is_empty()
        || gelu.has_runtime_artifact()
        || gelu.attributes.keys().any(|k| k != "approximate")
    {
        return None;
    }
    let fused_op = match gelu.attr("approximate").and_then(Attribute::as_str) {
        None | Some("none") => "BiasGelu",
        Some("tanh") => "FastGelu",
        Some(_) => return None,
    };
    if graph.value(x).dtype() != DataType::Float32
        || graph.value(bias).dtype() != DataType::Float32
        || graph.value(out).dtype() != DataType::Float32
    {
        return None;
    }
    let x_shape = graph.value(x).tensor_shape()?;
    let bias_shape = graph.value(bias).tensor_shape()?;
    if x_shape.len() < 2 {
        return None;
    }
    let last_dim = crate::kernels::fused_gelu::last_axis_bias_width(x_shape, bias_shape)?;
    if matches!(last_dim, Dim::Static(0)) {
        return None;
    }
    Some(CudaBiasGeluPlan {
        add_id,
        gelu_id,
        x,
        bias,
        out,
        fused_op,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::EnvVarGuard;
    use nxrt_ir::{Dim, Node, NodeId, ValueId};

    #[test]
    fn packed_projection_bias_fuses_only_verified_closed_float32_regions() {
        use nxrt_ir::dequantize_packed::Format;

        const N: usize = 37;
        for format in [Format::Q4K, Format::Q5_0, Format::Q6K, Format::Q8_0] {
            let (block, bytes) = format.block();
            let k = 2 * block;
            let mut graph = Graph::new();
            graph.set_opset_import("", 29);
            graph.set_opset_import(nxrt_ir::gguf_functions::DOMAIN, 1);
            let seq = graph.intern_symbol("seq");
            let a = graph.create_named_value(
                "x",
                DataType::Float32,
                vec![Dim::from(seq), Dim::Static(k)],
            );
            graph.add_input(a);
            let x = graph.create_value(DataType::Float32, vec![seq.into(), Dim::Static(k)]);
            let scale = graph.create_named_value("scale", DataType::Float32, static_shape([k]));
            graph.add_input(scale);
            let producer = graph.insert_node(Node::new(
                NodeId(0),
                "RMSNormalization",
                vec![Some(a), Some(scale)],
                vec![x],
            ));
            let raw_bytes = N * 2 * bytes;
            let w = graph.create_named_value("w", DataType::Uint8, static_shape([raw_bytes]));
            graph.set_initializer(
                w,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![raw_bytes], vec![0; raw_bytes])
                        .into(),
                ),
            );
            let bias = graph.create_named_value("bias", DataType::Float32, static_shape([N]));
            graph.set_initializer(
                bias,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![N], vec![0; 4 * N]).into(),
                ),
            );
            let shape = vec![Dim::from(seq), Dim::Static(N)];
            let projection = graph.create_value(DataType::Float32, shape.clone());
            let output = graph.create_named_value("out", DataType::Float32, shape);
            let function =
                nxrt_ir::gguf_functions::packed_mul_mat(format, N as i64, k as i64).unwrap();
            let mut call = Node::new(
                NodeId(0),
                &function.name,
                vec![Some(x), Some(w)],
                vec![projection],
            );
            call.set_domain(&function.domain);
            call.overload = function.overload.clone();
            let call_id = graph.insert_node(call);
            let key = ModelFunctionKey::from_function(&function);
            graph.model_functions.insert(
                key.clone(),
                nxrt_loader::build_model_function(&function, Some(10), Arc::from([])).unwrap(),
            );
            let add = graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(bias), Some(projection)],
                vec![output],
            ));
            graph.add_output(output);

            let pass = CudaPackedProjectionBiasFusion { arithmetic: None };
            let mut observed = graph.clone();
            observed.add_output(projection);
            pass.run(&mut observed, &PassContext::default()).unwrap();
            assert_eq!(observed.node(add).op_type, "Add");

            let mut tampered = graph.clone();
            tampered.model_functions.get_mut(&key).unwrap().body = Graph::new();
            pass.run(&mut tampered, &PassContext::default()).unwrap();
            assert_eq!(tampered.node(add).op_type, "Add");

            let mut legacy_add = graph.clone();
            legacy_add.set_opset_import("", 6);
            pass.run(&mut legacy_add, &PassContext::default()).unwrap();
            assert_eq!(legacy_add.node(add).op_type, "Add");

            let mut unrelated_shape = graph.clone();
            let foreign_seq = unrelated_shape.intern_symbol("unrelated");
            unrelated_shape
                .value_mut(output)
                .set_shape(vec![foreign_seq.into(), Dim::Static(N)]);
            pass.run(&mut unrelated_shape, &PassContext::default())
                .unwrap();
            assert_eq!(unrelated_shape.node(add).op_type, "Add");

            let mut portable = graph.clone();
            pass.run(
                &mut portable,
                &PassContext::default().with_serializable_graph(),
            )
            .unwrap();
            assert_eq!(portable.node(add).op_type, "Add");

            pass.run(&mut graph, &PassContext::default()).unwrap();
            assert_eq!(graph.node(add).op_type, PACKED_PROJECTION_BIAS_OP);
            assert_eq!(graph.node(add).domain(), CUDA_DOMAIN);
            assert!(graph.node(add).requires_runtime_artifact());
            assert_eq!(graph.node(add).inputs(), &[Some(x), Some(w), Some(bias)]);
            assert_eq!(graph.outputs(), &[output]);
            assert!(graph.try_node(call_id).is_none());
            assert!(PackedProjectionBiasRewrite::validate_graph(&graph, graph.node(add)).unwrap());
            graph.validate().unwrap();

            let saved = graph.node(add).clone();
            let mut sibling = graph.clone();
            let sibling_out =
                sibling.create_value(DataType::Float32, vec![seq.into(), Dim::Static(N)]);
            sibling.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(output)],
                vec![sibling_out],
            ));
            let sibling_node = sibling.node(add);
            assert!(PackedProjectionBiasRewrite::validate_graph(&sibling, sibling_node).is_ok());
            assert!(
                PackedProjectionBiasRewrite::validate_graph(&sibling, graph.node(add)).is_err()
            );
            let encode = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap_err();
            assert!(
                encode
                    .to_string()
                    .contains("requires a runtime-only artifact")
            );

            let mut exposed = graph.clone();
            exposed.add_output(projection);
            assert!(
                PackedProjectionBiasRewrite::validate_graph(&exposed, exposed.node(add)).is_err()
            );

            let mut edited = graph.clone();
            let mut changed = saved.clone();
            changed
                .attributes
                .insert("N".into(), Attribute::Int(N as i64 + 1));
            edited.replace_node(add, changed);
            assert!(
                PackedProjectionBiasRewrite::validate_graph(&edited, edited.node(add)).is_err()
            );

            let mut rewired = graph.clone();
            rewired.replace_all_uses(x, a);
            assert!(
                PackedProjectionBiasRewrite::validate_graph(&rewired, rewired.node(add)).is_err()
            );
            let mut rewired_producer = graph.clone();
            let other =
                rewired_producer.create_value(DataType::Float32, vec![seq.into(), Dim::Static(k)]);
            rewired_producer.add_input(other);
            let mut replacement = rewired_producer.node(producer).clone();
            replacement.set_inputs(vec![Some(other), Some(scale)]);
            rewired_producer.replace_node(producer, replacement);
            assert!(
                PackedProjectionBiasRewrite::validate_graph(
                    &rewired_producer,
                    rewired_producer.node(add)
                )
                .is_err()
            );

            let mut changed_bias = graph.clone();
            changed_bias.set_initializer(
                bias,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![N], vec![1; 4 * N]).into(),
                ),
            );
            assert!(
                PackedProjectionBiasRewrite::validate_graph(&changed_bias, changed_bias.node(add))
                    .is_err()
            );
            let mut redirected_bias = graph.clone();
            let other_bias = redirected_bias.create_value(DataType::Float32, static_shape([N]));
            redirected_bias.set_initializer(other_bias, graph.initializer(bias).unwrap().clone());
            redirected_bias.replace_all_uses(bias, other_bias);
            assert!(
                PackedProjectionBiasRewrite::validate_graph(
                    &redirected_bias,
                    redirected_bias.node(add)
                )
                .is_err()
            );

            let mut foreign = Graph::new();
            let foreign_values: Vec<_> = (0..=output.0)
                .map(|_| foreign.create_value(DataType::Float32, vec![]))
                .collect();
            for &value in &foreign_values[..output.0 as usize] {
                foreign.add_input(value);
            }
            let foreign_out = foreign.create_value(DataType::Float32, vec![]);
            foreign.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(a)],
                vec![foreign_out],
            ));
            let transplant = foreign.insert_node(saved);
            assert!(
                PackedProjectionBiasRewrite::validate_graph(&foreign, foreign.node(transplant))
                    .is_err()
            );
        }
    }

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires a CUDA device; enable gpu-tests"
    )]
    fn packed_projection_bias_full_pass_stabilizes_affine_producers() {
        use nxrt_ep_api::ExecutionProvider;
        use nxrt_ir::dequantize_packed::Format;

        let ep = crate::CudaExecutionProvider::new_default().unwrap();
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        graph.set_opset_import(nxrt_ir::gguf_functions::DOMAIN, 1);
        let func = nxrt_ir::gguf_functions::packed_mul_mat(Format::Q8_0, 32, 32).unwrap();
        graph.model_functions.insert(
            ModelFunctionKey::from_function(&func),
            nxrt_loader::build_model_function(&func, Some(10), Arc::from([])).unwrap(),
        );
        let mut activation = graph.create_value(DataType::Float32, static_shape([1, 32]));
        graph.add_input(activation);
        let mut nodes = Vec::new();
        for _ in 0..2 {
            let weight = graph.create_value(DataType::Uint8, static_shape([32 * 34]));
            graph.set_initializer(
                weight,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Uint8, vec![32 * 34], vec![0; 32 * 34]).into(),
                ),
            );
            let next = graph.create_value(DataType::Float32, static_shape([1, 32]));
            let mut call = Node::new(
                NodeId(0),
                &func.name,
                vec![Some(activation), Some(weight)],
                vec![next],
            );
            call.set_domain(&func.domain);
            call.overload = func.overload.clone();
            nodes.push(graph.insert_node(call));
            activation = next;
        }
        let bias = graph.create_value(DataType::Float32, static_shape([32]));
        graph.set_initializer(
            bias,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![32], vec![0; 128]).into(),
            ),
        );
        let y = graph.create_value(DataType::Float32, static_shape([1, 32]));
        let add = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(activation), Some(bias)],
            vec![y],
        ));
        graph.add_output(y);
        nxrt_optimizer::run_passes(&mut graph, &ep.custom_passes(), &PassContext::default())
            .unwrap();

        assert_eq!(graph.node(nodes[0]).op_type, "BlockQuantizedMatMul");
        assert_eq!(graph.node(nodes[1]).op_type, "BlockQuantizedMatMul");
        assert_eq!(
            graph.node(add).op_type,
            "Add",
            "leave a separate Add when affine lowering has already consumed the verified call"
        );
        ep.claim_graph(&graph).unwrap();
        graph.validate().unwrap();
    }

    #[test]
    fn reversed_masked_affine_moe_is_not_admitted_by_cuda_optimizer() {
        let passes = cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone);
        assert!(
            passes
                .iter()
                .any(|pass| pass.name() == "QuantizedGroupedFusion")
        );
        // The current CUDA QMoE would pick different ties, normalize over a
        // different set of logits, and multiply inactive contributions.
        assert!(!passes.iter().any(|pass| pass.name() == "RoutedMoeFusion"));
        assert!(
            !passes
                .iter()
                .any(|pass| pass.name() == "SoftmaxFirstMoeFusion")
        );
    }

    /// Falsifiable guard against re-introducing the parallel-test env race this
    /// module was fixed for: every environment mutation in `optimizer.rs` must go
    /// through [`EnvVarGuard`] (which serialises on a process-global lock and
    /// restores on drop), never a bare `std::env` setter. If a future edit adds a
    /// direct `set_var`/`remove_var` here, this test fails at once instead of the
    /// flake resurfacing under the parallel harness.
    ///
    /// The needles are assembled from fragments so this assertion never matches
    /// itself. Production code in this file only *reads* the environment
    /// (`env::var`/`env::var_os`), which is race-free, so a zero-mutation source
    /// is the correct invariant.
    #[test]
    fn optimizer_source_routes_all_env_mutation_through_guard() {
        let src = include_str!("optimizer.rs");
        let set_needle = format!("env::{}", ["set", "_var"].concat());
        let remove_needle = format!("env::{}", ["remove", "_var"].concat());
        assert!(
            !src.contains(&set_needle),
            "found a direct `env::{}` in optimizer.rs; route it through \
             EnvVarGuard (test_support) so it cannot race parallel tests",
            ["set", "_var"].concat()
        );
        assert!(
            !src.contains(&remove_needle),
            "found a direct `env::{}` in optimizer.rs; route it through \
             EnvVarGuard (test_support) so it cannot race parallel tests",
            ["remove", "_var"].concat()
        );
    }

    fn value(graph: &mut Graph, name: &str, dtype: DataType, width: usize) -> ValueId {
        graph.create_named_value(name, dtype, vec![Dim::Static(1), Dim::Static(width)])
    }

    /// Build the bf16 residual seam `CudaSkipRmsNormFusion` targets:
    /// `Add(a, b) → SimplifiedLayerNormalization(sum, gamma) → Identity → out`,
    /// with the residual sum also feeding a second consumer (the next block's
    /// residual add) so its rewiring onto the fused node's `sum` output is
    /// observable.
    fn bf16_skip_seam_graph(hidden: usize, gamma_dtype: DataType) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);

        let a = value(&mut graph, "a", DataType::BFloat16, hidden);
        let b = value(&mut graph, "b", DataType::BFloat16, hidden);
        graph.add_input(a);
        graph.add_input(b);
        let sum = value(&mut graph, "sum", DataType::BFloat16, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![sum],
        ));

        let gamma = vec1d(&mut graph, "gamma", gamma_dtype, hidden);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(
                    gamma_dtype,
                    vec![hidden],
                    vec![0u8; hidden * gamma_dtype.byte_size()],
                )
                .into(),
            ),
        );
        let normalized = value(&mut graph, "normalized", DataType::BFloat16, hidden);
        let mut norm = Node::new(
            NodeId(0),
            "SimplifiedLayerNormalization",
            vec![Some(sum), Some(gamma)],
            vec![normalized],
        );
        norm.attributes
            .insert("epsilon".into(), Attribute::Float(9.999_999e-7));
        graph.insert_node(norm);

        // Norm output sink.
        let out = value(&mut graph, "out", DataType::BFloat16, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(normalized)],
            vec![out],
        ));
        graph.add_output(out);

        // Second consumer of the residual sum (the next block's residual add).
        let next_res = value(&mut graph, "next_res", DataType::BFloat16, hidden);
        let next_sum = value(&mut graph, "next_sum", DataType::BFloat16, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(sum), Some(next_res)],
            vec![next_sum],
        ));
        graph.add_input(next_res);
        graph.add_output(next_sum);

        graph
    }

    #[test]
    fn folds_bf16_residual_add_norm_into_skip_node() {
        // The fold is opt-in, and this test asserts BOTH the default (flag unset)
        // and the enabled path. It holds the env lock for its whole body and
        // toggles the flag through the guard, which restores the prior value on
        // drop, so it never races a concurrent reader of the default.
        let mut env = EnvVarGuard::acquire();
        env.unset(SKIP_RMSNORM_FUSION_ENABLE_ENV);
        for gamma_dtype in [DataType::BFloat16, DataType::Float32] {
            let mut graph = bf16_skip_seam_graph(6656, gamma_dtype);
            let a = value_id_by_name(&graph, "a");
            let b = value_id_by_name(&graph, "b");
            let gamma = value_id_by_name(&graph, "gamma");
            let sum = value_id_by_name(&graph, "sum");
            let normalized = value_id_by_name(&graph, "normalized");

            CudaSkipRmsNormFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();

            // The fold is opt-in; without the flag the seam is left intact.
            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "SimplifiedLayerNormalization"),
                "default (flag unset) leaves the standalone norm (gamma={gamma_dtype:?})"
            );

            env.set(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
            let result = CudaSkipRmsNormFusion.run(&mut graph, &PassContext::new());
            env.unset(SKIP_RMSNORM_FUSION_ENABLE_ENV);
            result.unwrap();
            assert!(
                graph
                    .nodes()
                    .values()
                    .all(|n| n.op_type != "SimplifiedLayerNormalization"),
                "the standalone norm must be deleted (gamma={gamma_dtype:?})"
            );
            let skip_nodes: Vec<&Node> = graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "SkipSimplifiedLayerNormalization")
                .collect();
            assert_eq!(
                skip_nodes.len(),
                1,
                "exactly one skip node (gamma={gamma_dtype:?})"
            );
            let skip = skip_nodes[0];
            assert_eq!(skip.domain(), MICROSOFT_DOMAIN);
            assert_eq!(
                skip.inputs(),
                vec![Some(a), Some(b), Some(gamma)],
                "skip inputs = [a, b, gamma] (gamma={gamma_dtype:?})"
            );
            // Output[0] = normalized (reused), output[3] = residual sum (reused).
            assert_eq!(skip.outputs()[0], Some(normalized));
            assert_eq!(skip.outputs()[3], Some(sum));
            assert_eq!(skip.outputs().len(), 4);

            // The residual sum is now produced by the skip node and still feeds
            // the next block's residual add.
            assert_eq!(graph.value(sum).producer(), Some(skip.id()));
            let sum_consumers = graph.consumers(sum);
            assert_eq!(sum_consumers.len(), 1);
            assert_eq!(graph.node(sum_consumers[0]).op_type, "Add");

            // No standalone residual Add feeding the (now gone) norm remains for
            // that seam: only the *next* block's Add survives.
            assert_eq!(
                graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "Add")
                    .count(),
                1,
                "only the next-block residual Add remains (gamma={gamma_dtype:?})"
            );
        }
    }

    #[test]
    fn skip_rmsnorm_fusion_skips_fp16_seam() {
        // fp16 activations are NOT byte-exact under the bf16 fused kernel, so the
        // pass must leave the fp16 seam untouched.
        let mut graph = bf16_skip_seam_graph(6656, DataType::Float16);
        // Retype the activations to fp16.
        for name in ["a", "b", "sum", "normalized", "out", "next_res", "next_sum"] {
            let id = value_id_by_name(&graph, name);
            graph.value_mut(id).set_dtype(DataType::Float16);
        }
        // Enabled via the guard, which holds the env lock for the set→run→restore
        // window and returns the flag to its prior value on drop.
        let _env = EnvVarGuard::with_var(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
        let result = CudaSkipRmsNormFusion.run(&mut graph, &PassContext::new());
        result.unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "SimplifiedLayerNormalization"),
            "fp16 seam must be left for CudaSkipRmsNormMatMulFusion, not folded here"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "SkipSimplifiedLayerNormalization"),
        );
    }

    fn swiglu_graph(dtype: DataType, gate_width: usize, up_width: usize) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let gate = value(&mut graph, "gate", dtype, gate_width);
        let up = value(&mut graph, "up", dtype, up_width);
        let silu_output = value(&mut graph, "silu", dtype, gate_width);
        let output = value(&mut graph, "output", dtype, gate_width);
        graph.add_input(gate);
        graph.add_input(up);
        let mut silu = Node::new(NodeId(0), "Silu", vec![Some(gate)], vec![silu_output]);
        silu.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(silu);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(silu_output), Some(up)],
            vec![output],
        ));
        graph.add_output(output);
        graph
    }

    /// `swiglu_graph`, but with the gate spelled as the standard-domain `Swish`
    /// that current exporters emit (Muse-Glimmer's decoder carries one per
    /// layer) instead of the `com.microsoft.Silu` contrib op.
    fn swish_swiglu_graph(alpha: Option<f32>) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let gate = value(&mut graph, "gate", DataType::BFloat16, 7);
        let up = value(&mut graph, "up", DataType::BFloat16, 7);
        let swish_output = value(&mut graph, "swish", DataType::BFloat16, 7);
        let output = value(&mut graph, "output", DataType::BFloat16, 7);
        graph.add_input(gate);
        graph.add_input(up);
        let mut swish = Node::new(NodeId(0), "Swish", vec![Some(gate)], vec![swish_output]);
        if let Some(alpha) = alpha {
            swish
                .attributes
                .insert("alpha".into(), Attribute::Float(alpha));
        }
        graph.insert_node(swish);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(swish_output), Some(up)],
            vec![output],
        ));
        graph.add_output(output);
        graph
    }

    #[test]
    fn fuses_standard_domain_swish_as_the_swiglu_gate() {
        // #1528: `Swish` with a default (or explicit unit) alpha is exactly
        // SiLU, so it must fuse like the contrib spelling. Matching only
        // `com.microsoft.Silu` left these models running a standalone `swish`
        // kernel per layer and, because `CudaGateUpSwiGluFusion` keys off the
        // marker this pass writes, also blocked the paired gate/up GEMV.
        for alpha in [None, Some(1.0)] {
            let mut graph = swish_swiglu_graph(alpha);
            CudaSwiGluFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert_eq!(graph.num_nodes(), 1, "alpha={alpha:?}");
            let fused = graph.nodes().values().next().unwrap();
            assert_eq!(fused.op_type, "Mul");
            assert_eq!(
                fused.attr(SILU_MUL_FUSION_ATTR).and_then(Attribute::as_int),
                Some(1),
                "alpha={alpha:?}"
            );
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn leaves_non_unit_alpha_swish_unfused() {
        // `Swish(x) = x * sigmoid(alpha * x)`; only alpha == 1 is SiLU, and the
        // fused kernel hard-codes that. Anything else must stay separate rather
        // than silently computing a different activation.
        let mut graph = swish_swiglu_graph(Some(1.702));
        CudaSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 2);
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(SILU_MUL_FUSION_ATTR).is_none())
        );
    }

    #[test]
    fn fuses_equal_shape_silu_mul() {
        let mut graph = swiglu_graph(DataType::Float16, 7, 7);
        CudaSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "Mul");
        assert_eq!(
            fused.attr(SILU_MUL_FUSION_ATTR).and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(fused.inputs().len(), 2);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn leaves_broadcast_silu_mul_separate() {
        let mut graph = swiglu_graph(DataType::Float16, 7, 1);
        CudaSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 2);
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(SILU_MUL_FUSION_ATTR).is_none())
        );
    }

    /// `Sigmoid(x)` + `Mul(x, sigmoid)` + `Mul(silu, up)` in a narrow stream
    /// collapses through `CudaSiluFusion` -> `CudaSwiGluFusion` into a single
    /// tagged decomposed `Mul[_cuda_silu_mul]`, deleting the standalone
    /// `Sigmoid` and the intermediate `Mul`. The plain (non-projection) `up`
    /// value means `CudaGateUpSwiGluFusion` cannot fold the GEMVs, so the glue
    /// collapse is observed in isolation.
    fn decomposed_swiglu_glue_graph(dtype: DataType) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = value(&mut graph, "x", dtype, 7);
        let up = value(&mut graph, "up", dtype, 7);
        let sigmoid_out = value(&mut graph, "sigmoid", dtype, 7);
        let silu_out = value(&mut graph, "silu", dtype, 7);
        let output = value(&mut graph, "output", dtype, 7);
        graph.add_input(x);
        graph.add_input(up);
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(x)],
            vec![sigmoid_out],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(x), Some(sigmoid_out)],
            vec![silu_out],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(silu_out), Some(up)],
            vec![output],
        ));
        graph.add_output(output);
        graph
    }

    #[test]
    fn decomposed_silu_recovers_swiglu_in_both_execution_surfaces() {
        for dtype in DECOMPOSED_SILU_DTYPES {
            for target in [CudaRewriteTarget::Standalone, CudaRewriteTarget::OrtPlugin] {
                let mut graph = decomposed_swiglu_glue_graph(dtype);
                CudaSiluFusion(target)
                    .run(&mut graph, &PassContext::new())
                    .unwrap();
                if matches!(target, CudaRewriteTarget::OrtPlugin) {
                    let silu = graph
                        .nodes()
                        .values()
                        .find(|n| n.op_type == "Silu")
                        .unwrap();
                    assert_eq!(silu.domain(), MICROSOFT_DOMAIN);
                    assert!(silu.attributes.is_empty());
                    assert!(silu.runtime_artifact::<OrtDecomposedSilu>().is_some());
                    assert!(!graph.opset_imports().contains_key(CUDA_DOMAIN));
                }
                CudaSwiGluFusion
                    .run(&mut graph, &PassContext::new())
                    .unwrap();

                assert_eq!(graph.num_nodes(), 1, "Sigmoid + inner Mul must be removed");
                let fused = graph.nodes().values().next().unwrap();
                assert_eq!(fused.op_type, "Mul");
                assert_eq!(
                    fused.inputs(),
                    graph.inputs().iter().copied().map(Some).collect::<Vec<_>>()
                );
                for marker in [SILU_MUL_FUSION_ATTR, DECOMPOSED_SILU_ATTR] {
                    assert_eq!(fused.attr(marker).and_then(Attribute::as_int), Some(1));
                }
                graph.validate().unwrap();
            }
        }
    }

    #[test]
    fn decomposed_silu_stays_private_when_exposed_as_output() {
        for (index, dtype) in DECOMPOSED_SILU_DTYPES.into_iter().enumerate() {
            let mut graph = decomposed_swiglu_glue_graph(dtype);
            let outer = graph.value(graph.outputs()[0]).producer().unwrap();
            let silu = graph.node(outer).inputs()[0].unwrap();
            let inner = graph.value(silu).producer().unwrap();
            if index == 1 {
                let mut node = graph.node(inner).clone();
                node.set_inputs(node.inputs().iter().copied().rev().collect());
                graph.replace_node(inner, node);
            }
            graph.add_output(silu);
            CudaSiluFusion(CudaRewriteTarget::Standalone)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            CudaSwiGluFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert_eq!(graph.num_nodes(), 2);
            assert!(!graph.opset_imports().contains_key(MICROSOFT_DOMAIN));
            let node = graph.node(inner);
            assert_eq!(
                (node.domain(), node.op_type.as_str()),
                (CUDA_DOMAIN, DECOMPOSED_SILU_OP)
            );
            assert_eq!(graph.effective_opset(node), Some(1));
            assert_eq!(node.inputs(), [Some(graph.inputs()[0])]);
            assert_eq!(node.outputs(), [Some(silu)]);
            assert!(node.attributes.is_empty());
            assert!(StandaloneCudaRewrite::matches(node));
            let mut retagged = node.clone();
            retagged.op_type = "OtherOp".into();
            assert!(StandaloneCudaRewrite::validate(&retagged).is_err());
            assert_eq!(graph.value(silu).dtype(), dtype);
            graph.validate().unwrap();
        }
    }

    #[test]
    fn decomposed_silu_keeps_narrow_stores_in_portable_graphs() {
        let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
        CudaSiluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new().with_serializable_graph())
            .unwrap();
        assert_eq!(graph.num_nodes(), 3);
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| { node.is_default_domain() && !node.has_runtime_artifact() })
        );
        graph.validate().unwrap();
    }

    #[test]
    fn decomposed_swiglu_cannot_hide_a_runtime_only_activation_from_export() {
        let export = PassContext::new().with_serializable_graph();
        let normal = PassContext::new();
        let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
        CudaSiluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &normal)
            .unwrap();
        CudaSwiGluFusion.run(&mut graph, &export).unwrap();
        assert_eq!(graph.num_nodes(), 2);
        let encode_error = |graph: &Graph| {
            nxrt_loader::encode_model(&nxrt_loader::Model::new(graph))
                .unwrap_err()
                .to_string()
        };
        assert!(encode_error(&graph).contains("DecomposedSilu"));

        CudaSwiGluFusion.run(&mut graph, &normal).unwrap();
        assert_eq!(graph.num_nodes(), 1);
        let node = graph.nodes().values().next().unwrap();
        assert_eq!(
            node.attr(DECOMPOSED_SILU_ATTR).and_then(Attribute::as_int),
            Some(1)
        );
        assert!(node.requires_runtime_artifact());
        assert!(encode_error(&graph).contains("requires a runtime-only artifact"));
    }

    #[test]
    fn identity_cast_folding_retains_a_sealed_decomposed_silu_binding() {
        let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
        let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
        let x = graph.inputs()[0];
        let shape = graph.value(x).shape().to_vec();
        let cast = graph.create_value(DataType::Float16, shape);
        graph.replace_all_uses(x, cast);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![cast]);
        node.attributes
            .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
        graph.insert_node(node);
        CudaSiluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        CudaDropIdentityCast
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let silu = graph
            .nodes()
            .values()
            .find(|node| node.domain() == CUDA_DOMAIN)
            .unwrap();
        assert_eq!(silu.inputs(), [Some(cast)]);
        assert!(StandaloneCudaRewrite::matches(silu));
        graph.validate().unwrap();
    }

    #[test]
    fn decomposed_silu_keeps_an_escaping_sigmoid_unfused() {
        for expose_output in [false, true] {
            let mut graph = decomposed_swiglu_glue_graph(DataType::Float16);
            let sigmoid = graph
                .nodes()
                .values()
                .find(|n| n.op_type == "Sigmoid")
                .unwrap()
                .outputs()[0]
                .unwrap();
            if expose_output {
                graph.add_output(sigmoid);
            } else {
                let outer = graph.value(graph.outputs()[0]).producer().unwrap();
                let mut mul = graph.node(outer).clone();
                mul.set_inputs(vec![mul.inputs()[0], Some(sigmoid)]);
                graph.replace_node(outer, mul);
            }
            CudaSiluFusion(CudaRewriteTarget::Standalone)
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(graph.num_nodes(), 3);
            assert!(!graph.opset_imports().contains_key(CUDA_DOMAIN));
            graph.validate().unwrap();
        }
    }

    #[test]
    fn leaves_fp32_decomposed_swiglu_glue_separate() {
        let mut graph = decomposed_swiglu_glue_graph(DataType::Float32);
        CudaSiluFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // No fp32 decomposed-SiLU kernel: the Sigmoid must not lower to Silu.
        assert_eq!(graph.num_nodes(), 3);
        assert!(
            !graph.opset_imports().contains_key(CUDA_DOMAIN),
            "fp32 has no byte-exact decomposed SiLU kernel; must stay unfused"
        );
    }

    // === Rsqrt fusion (Reciprocal(Sqrt(x)) -> tagged Reciprocal) ===

    /// `Add(sumsq, eps) → Sqrt → Reciprocal → Mul(x, scale)`, the SSM
    /// normalize-scale glue `CudaRsqrtFusion` targets. The `Add` and trailing
    /// `Mul` bracket the pair so the single-consumer rewrite is observable.
    /// Returns the graph plus the `denom` (pre-Sqrt) and `root` (Sqrt output)
    /// value ids for assertions.
    fn rsqrt_glue_graph(dtype: DataType) -> (Graph, ValueId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let sumsq = value(&mut graph, "sumsq", dtype, 5);
        let eps = value(&mut graph, "eps", dtype, 5);
        let x = value(&mut graph, "x", dtype, 5);
        let denom = value(&mut graph, "denom", dtype, 5);
        let root = value(&mut graph, "root", dtype, 5);
        let scale = value(&mut graph, "scale", dtype, 5);
        let output = value(&mut graph, "output", dtype, 5);
        graph.add_input(sumsq);
        graph.add_input(eps);
        graph.add_input(x);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(sumsq), Some(eps)],
            vec![denom],
        ));
        graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(denom)], vec![root]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reciprocal",
            vec![Some(root)],
            vec![scale],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(x), Some(scale)],
            vec![output],
        ));
        graph.add_output(output);
        (graph, denom, root)
    }

    #[test]
    fn fuses_fp16_reciprocal_of_sqrt() {
        let (mut graph, denom, _root) = rsqrt_glue_graph(DataType::Float16);
        CudaRsqrtFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Sqrt removed; Reciprocal retagged and rewired to the pre-sqrt value.
        assert_eq!(graph.num_nodes(), 3, "Sqrt must be removed");
        assert!(
            graph.nodes().values().all(|n| n.op_type != "Sqrt"),
            "Sqrt node must be gone"
        );
        let recip = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Reciprocal")
            .expect("Reciprocal must remain");
        assert!(
            recip.is_default_domain(),
            "node stays a standard Reciprocal"
        );
        assert_eq!(
            recip.attr(CUDA_RSQRT_ATTR).and_then(Attribute::as_int),
            Some(1),
            "fused Reciprocal must carry the rsqrt marker"
        );
        // Reciprocal now reads the pre-Sqrt value ("denom"), not the Sqrt output.
        assert_eq!(recip.inputs()[0], Some(denom));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn does_not_fuse_sqrt_with_extra_consumer() {
        // Sqrt output feeds both the Reciprocal *and* a second consumer, so the
        // Sqrt value escapes the pair and must not be removed.
        let (mut graph, _denom, root) = rsqrt_glue_graph(DataType::Float16);
        let sink = value(&mut graph, "sink", DataType::Float16, 5);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(root)], vec![sink]));
        graph.add_output(sink);

        CudaRsqrtFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph.nodes().values().any(|n| n.op_type == "Sqrt"),
            "Sqrt with a second consumer must be preserved"
        );
        assert!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Reciprocal")
                .all(|n| n.attr(CUDA_RSQRT_ATTR).is_none()),
            "Reciprocal must not be retagged when Sqrt escapes"
        );
    }

    // === L2 normalize fold (Gated-DeltaNet Q/K norm) ===

    /// Build the Gated-DeltaNet Q/K L2-normalize glue the
    /// [`CudaL2NormalizeFusion`] targets: `ReduceSumSquare(x, axes=[-1],
    /// keepdims=1) → Sqrt → Div(x, ·) → output`. Returns the graph plus the
    /// intermediate `sq`/`nrm` values so escape tests can add a second consumer.
    fn l2_norm_glue_graph(dtype: DataType, width: usize) -> (Graph, ValueId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = value(&mut graph, "x", dtype, width);
        let sq = graph.create_named_value("sq", dtype, vec![Dim::Static(1), Dim::Static(1)]);
        let nrm = graph.create_named_value("nrm", dtype, vec![Dim::Static(1), Dim::Static(1)]);
        let output = value(&mut graph, "output", dtype, width);
        graph.add_input(x);
        let mut rss = Node::new(NodeId(0), "ReduceSumSquare", vec![Some(x)], vec![sq]);
        rss.attributes
            .insert("axes".into(), Attribute::Ints(vec![-1]));
        rss.attributes.insert("keepdims".into(), Attribute::Int(1));
        graph.insert_node(rss);
        graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(sq)], vec![nrm]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Div",
            vec![Some(x), Some(nrm)],
            vec![output],
        ));
        graph.add_output(output);
        (graph, sq, nrm)
    }

    #[test]
    fn fuses_l2_normalize_into_lpnormalization() {
        let (mut graph, _sq, _nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
        let x = value_id_by_name(&graph, "x");
        let output = value_id_by_name(&graph, "output");
        CudaL2NormalizeFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // ReduceSumSquare and Sqrt are gone; a single LpNormalization remains.
        assert_eq!(
            graph.num_nodes(),
            1,
            "only the fused LpNormalization remains"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "ReduceSumSquare" && n.op_type != "Sqrt"),
            "ReduceSumSquare and Sqrt must be removed"
        );
        let lp = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "LpNormalization")
            .expect("Div must be rewritten to LpNormalization");
        assert!(
            lp.is_default_domain(),
            "LpNormalization stays default domain"
        );
        assert_eq!(
            lp.version, None,
            "optimizer-created LpNormalization inherits the graph opset"
        );
        assert_eq!(
            lp.inputs(),
            vec![Some(x)],
            "reads the pre-norm activation x"
        );
        assert_eq!(
            lp.outputs(),
            vec![Some(output)],
            "keeps the Div output value"
        );
        assert_eq!(
            lp.attr("p").and_then(Attribute::as_int),
            Some(2),
            "L2 norm ⇒ p = 2"
        );
        assert_eq!(
            lp.attr("axis").and_then(Attribute::as_int),
            Some(-1),
            "axis carried over from the ReduceSumSquare axes"
        );
        assert_eq!(
            lp.attr("fused_reduce_chain").and_then(Attribute::as_int),
            Some(1),
            "fused node is marked to run the byte-faithful L2-normalize kernel"
        );
        assert!(graph.validate().is_ok());
    }

    /// The mobius Gated-DeltaNet form: `Mul(x, x) -> ReduceSum(axes=[-1],
    /// keepdims=1) -> [Add(sum, eps) | Add(eps, sum)] -> Sqrt -> Div(x, ·)`.
    /// Returns the graph and the `ReduceSum` output for escape tests.
    fn l2_square_glue_graph(width: usize, epsilon: Option<(Vec<u8>, bool)>) -> (Graph, ValueId) {
        let dtype = DataType::Float32;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = value(&mut graph, "x", dtype, width);
        let sq = value(&mut graph, "sq", dtype, width);
        let sum = graph.create_named_value("sum", dtype, vec![Dim::Static(1), Dim::Static(1)]);
        let axes = graph.create_named_value("axes", DataType::Int64, vec![Dim::Static(1)]);
        graph.set_initializer(
            axes,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec())
                    .into(),
            ),
        );
        let output = value(&mut graph, "output", dtype, width);
        graph.add_input(x);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(x), Some(x)],
            vec![sq],
        ));
        let mut reduce = Node::new(
            NodeId(0),
            "ReduceSum",
            vec![Some(sq), Some(axes)],
            vec![sum],
        );
        reduce
            .attributes
            .insert("keepdims".into(), Attribute::Int(1));
        graph.insert_node(reduce);
        let mut norm_input = sum;
        if let Some((bytes, eps_first)) = epsilon {
            let eps = graph.create_named_value("eps", dtype, vec![]);
            let numel = bytes.len() / 4;
            graph.set_initializer(
                eps,
                WeightRef::Inline(
                    TensorData::from_raw(
                        dtype,
                        if numel == 1 { vec![] } else { vec![numel] },
                        bytes,
                    )
                    .into(),
                ),
            );
            let biased =
                graph.create_named_value("biased", dtype, vec![Dim::Static(1), Dim::Static(1)]);
            let inputs = if eps_first {
                vec![Some(eps), Some(sum)]
            } else {
                vec![Some(sum), Some(eps)]
            };
            graph.insert_node(Node::new(NodeId(0), "Add", inputs, vec![biased]));
            norm_input = biased;
        }
        let nrm = graph.create_named_value("nrm", dtype, vec![Dim::Static(1), Dim::Static(1)]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Sqrt",
            vec![Some(norm_input)],
            vec![nrm],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Div",
            vec![Some(x), Some(nrm)],
            vec![output],
        ));
        graph.add_output(output);
        (graph, sum)
    }

    #[test]
    fn fuses_mul_square_l2_normalize_with_and_without_epsilon() {
        let eps = 1.0e-6f32.to_le_bytes().to_vec();
        for epsilon in [None, Some((eps.clone(), false)), Some((eps.clone(), true))] {
            let with_eps = epsilon.is_some();
            let (mut graph, _) = l2_square_glue_graph(128, epsilon);
            let x = value_id_by_name(&graph, "x");
            CudaL2NormalizeFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(
                graph.num_nodes(),
                1,
                "only the fused LpNormalization remains"
            );
            let lp = graph.nodes().values().next().unwrap();
            assert_eq!(lp.op_type, "LpNormalization");
            assert_eq!(lp.inputs(), vec![Some(x)]);
            assert_eq!(lp.attr("axis").and_then(Attribute::as_int), Some(-1));
            assert_eq!(
                lp.attr("fused_reduce_chain").and_then(Attribute::as_int),
                Some(1)
            );
            assert_eq!(
                lp.attr("fused_square_rounded").and_then(Attribute::as_int),
                Some(1)
            );
            assert_eq!(
                lp.attr("fused_epsilon").and_then(Attribute::as_float),
                with_eps.then_some(1.0e-6)
            );
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn mul_square_l2_normalize_is_left_unfused_when_not_provably_faithful() {
        // An escaping sum, a non-scalar epsilon, and a reduced axis longer than
        // the 256-lane tree (whose unfused f32 route may use cuDNN).
        let eps = 1.0e-6f32.to_le_bytes().to_vec();
        let (mut escaping, sum) = l2_square_glue_graph(128, Some((eps.clone(), false)));
        let sink = value(&mut escaping, "sink", DataType::Float32, 1);
        escaping.insert_node(Node::new(NodeId(0), "Neg", vec![Some(sum)], vec![sink]));
        escaping.add_output(sink);
        let pair: Vec<u8> = [1.0e-6f32, 2.0e-6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (non_scalar, _) = l2_square_glue_graph(128, Some((pair, false)));
        let (long_axis, _) = l2_square_glue_graph(512, Some((eps.clone(), false)));
        // A one-element epsilon of rank 3 would broadcast the rank-2 output.
        let (mut high_rank, _) = l2_square_glue_graph(128, Some((eps.clone(), false)));
        let eps_value = value_id_by_name(&high_rank, "eps");
        high_rank.set_initializer(
            eps_value,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![1, 1, 1], eps).into()),
        );
        // Omitted axes with noop_with_empty_axes=1 make ReduceSum an identity.
        let (mut identity, _) = l2_square_glue_graph(128, None);
        let reduce_id = identity
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "ReduceSum")
            .map(|(id, _)| id)
            .unwrap();
        let mut reduce = identity.node(reduce_id).clone();
        reduce.set_inputs(vec![reduce.inputs()[0]]);
        reduce
            .attributes
            .insert("noop_with_empty_axes".into(), Attribute::Int(1));
        identity.replace_node(reduce_id, reduce);
        for (label, mut graph) in [
            ("escaping sum", escaping),
            ("non-scalar epsilon", non_scalar),
            ("axis > 256", long_axis),
            ("higher-rank epsilon", high_rank),
            ("identity reduce", identity),
        ] {
            let before = graph.num_nodes();
            CudaL2NormalizeFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(graph.num_nodes(), before, "{label} must stay unfused");
            assert!(
                graph
                    .nodes()
                    .values()
                    .all(|n| n.op_type != "LpNormalization"),
                "{label} must stay unfused"
            );
        }
    }

    #[test]
    fn l2_normalize_derives_axis_from_shapes_without_axes_attr() {
        // No `axes` attribute or input: the pass must derive the single reduced
        // axis from the input/output static shapes (the dim reduced to 1).
        let (mut graph, _sq, _nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
        let rss_id = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "ReduceSumSquare")
            .map(|(id, _)| id)
            .unwrap();
        // Strip the axes attribute, forcing the shape-difference fallback.
        let mut rss = graph.node(rss_id).clone();
        rss.attributes.remove("axes");
        graph.replace_node(rss_id, rss);

        CudaL2NormalizeFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let lp = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "LpNormalization")
            .expect("shape-derived axis must still fuse");
        assert_eq!(
            lp.attr("axis").and_then(Attribute::as_int),
            Some(1),
            "reduced axis (dim 1 → 1) derived from shapes"
        );
    }

    #[test]
    fn does_not_fuse_l2_when_norm_escapes() {
        // The Sqrt output (‖x‖₂) also feeds a second consumer, so it escapes the
        // L2-normalize shape and the chain must be left intact.
        let (mut graph, _sq, nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
        let sink = value(&mut graph, "sink", DataType::BFloat16, 1);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(nrm)], vec![sink]));
        graph.add_output(sink);

        CudaL2NormalizeFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.op_type == "ReduceSumSquare")
                && graph.nodes().values().any(|n| n.op_type == "Sqrt")
                && graph.nodes().values().any(|n| n.op_type == "Div"),
            "an escaping norm must leave the ReduceSumSquare/Sqrt/Div chain intact"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "LpNormalization"),
            "no fusion when the norm escapes"
        );
    }

    #[test]
    fn does_not_fuse_l2_with_mismatched_div_numerator() {
        // Div's numerator differs from the ReduceSumSquare input: this is a plain
        // division, not an L2 normalize, and must not be rewritten.
        let (mut graph, _sq, _nrm) = l2_norm_glue_graph(DataType::BFloat16, 8);
        let other = value(&mut graph, "other", DataType::BFloat16, 8);
        graph.add_input(other);
        let div_id = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "Div")
            .map(|(id, _)| id)
            .unwrap();
        let mut div = graph.node(div_id).clone();
        div.set_input(0, Some(other)); // divide a *different* tensor by ‖x‖₂
        graph.replace_node(div_id, div);

        CudaL2NormalizeFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "LpNormalization"),
            "Div numerator ≠ ReduceSumSquare input ⇒ not an L2 normalize"
        );
    }

    // === QKV bias fold ===

    use nxrt_ir::{TensorData, WeightRef};

    // === Constant Transpose fold ===

    /// Build a graph: `Transpose(const [rows, cols], perm) -> Identity consumer`,
    /// with the constant provided as an inline fp16 initializer whose element
    /// `(r, c)` holds `r * cols + c`. Model-agnostic: nothing is named after any
    /// architecture.
    fn const_transpose_graph(rows: usize, cols: usize, perm: Option<Vec<i64>>) -> (Graph, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);

        let weight = graph.create_named_value(
            "weight",
            DataType::Float16,
            vec![Dim::Static(rows), Dim::Static(cols)],
        );
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = half::f16::from_f32((r * cols + c) as f32);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![rows, cols], bytes).into(),
            ),
        );

        let transposed = graph.create_named_value(
            "transposed",
            DataType::Float16,
            vec![Dim::Static(cols), Dim::Static(rows)],
        );
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![transposed]);
        if let Some(perm) = perm {
            node.attributes.insert("perm".into(), Attribute::Ints(perm));
        }
        graph.insert_node(node);

        // A consumer keeps the transposed value live (so it survives folding).
        let out = graph.create_named_value(
            "out",
            DataType::Float16,
            vec![Dim::Static(cols), Dim::Static(rows)],
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(transposed)],
            vec![out],
        ));
        graph.add_output(out);
        (graph, transposed)
    }

    fn f16_at(bytes: &[u8], index: usize) -> f32 {
        half::f16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]).to_f32()
    }

    fn static_shape_of(graph: &Graph, value: ValueId) -> Vec<usize> {
        nxrt_ir::as_static_shape(graph.value(value).shape()).unwrap()
    }

    #[test]
    fn folds_constant_transpose_into_initializer() {
        let (mut graph, transposed) = const_transpose_graph(3, 4, Some(vec![1, 0]));
        assert!(graph.value(transposed).producer().is_some());

        CudaFoldConstantTranspose
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "Transpose")
        );
        let value = graph.value(transposed);
        assert!(value.producer().is_none());
        assert_eq!(static_shape_of(&graph, transposed), vec![4, 3]);
        let WeightRef::Inline(tensor) = graph.initializers().get(&transposed).unwrap() else {
            panic!("expected inline initializer");
        };
        assert_eq!(tensor.dims, vec![4, 3]);
        // Original element (r, c) held r*4 + c; after transpose the [4, 3] tensor
        // at flat index c*3 + r must equal r*4 + c.
        for r in 0..3usize {
            for c in 0..4usize {
                assert_eq!(f16_at(&tensor.data, c * 3 + r), (r * 4 + c) as f32);
            }
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_constant_transpose_default_perm() {
        // No perm attribute → ONNX default (reverse axes), i.e. [1, 0] for 2-D.
        let (mut graph, transposed) = const_transpose_graph(2, 5, None);
        CudaFoldConstantTranspose
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "Transpose")
        );
        assert_eq!(static_shape_of(&graph, transposed), vec![5, 2]);
    }

    // === Constant Cast fold ===

    /// Build a graph `Cast(const [n], to=dst) -> Identity consumer`, with the
    /// constant provided as an inline initializer of `src_dtype` holding the
    /// bytes `src_bytes`.
    fn const_cast_graph(
        n: usize,
        src_dtype: DataType,
        src_bytes: Vec<u8>,
        dst_dtype: DataType,
    ) -> (Graph, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);

        let weight = graph.create_named_value("weight", src_dtype, vec![Dim::Static(n)]);
        graph.set_initializer(
            weight,
            WeightRef::Inline(TensorData::from_raw(src_dtype, vec![n], src_bytes).into()),
        );

        let cast_out = graph.create_named_value("cast_out", dst_dtype, vec![Dim::Static(n)]);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(weight)], vec![cast_out]);
        node.attributes
            .insert("to".into(), Attribute::Int(dst_dtype.to_onnx() as i64));
        graph.insert_node(node);

        let out = graph.create_named_value("out", dst_dtype, vec![Dim::Static(n)]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(cast_out)],
            vec![out],
        ));
        graph.add_output(out);
        (graph, cast_out)
    }

    #[test]
    fn folds_constant_cast_bf16_to_f32_byte_identical() {
        // Asserts the fold fires by default; serialise against the disable-env test.
        let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
        // bf16 → f32 widening is exact. Element i holds bf16(i * 1.5).
        let n = 6usize;
        let mut bytes = Vec::with_capacity(n * 2);
        let mut expected = Vec::with_capacity(n);
        for i in 0..n {
            let v = half::bf16::from_f32(i as f32 * 1.5);
            bytes.extend_from_slice(&v.to_le_bytes());
            expected.push(v.to_f32());
        }
        let (mut graph, cast_out) =
            const_cast_graph(n, DataType::BFloat16, bytes, DataType::Float32);
        assert!(graph.value(cast_out).producer().is_some());

        CudaFoldConstantCast
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Cast node gone; the value is now a producer-less f32 initializer.
        assert!(graph.nodes().values().all(|node| node.op_type != "Cast"));
        assert!(graph.value(cast_out).producer().is_none());
        assert_eq!(graph.value(cast_out).dtype(), DataType::Float32);
        let WeightRef::Inline(tensor) = graph.initializers().get(&cast_out).unwrap() else {
            panic!("expected inline initializer");
        };
        assert_eq!(tensor.dims, vec![n]);
        for (i, want) in expected.iter().enumerate() {
            let got = f32::from_le_bytes([
                tensor.data[i * 4],
                tensor.data[i * 4 + 1],
                tensor.data[i * 4 + 2],
                tensor.data[i * 4 + 3],
            ]);
            assert_eq!(got, *want, "element {i}");
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_constant_cast_f32_to_bf16_round_to_nearest_even() {
        // Asserts the fold fires by default; serialise against the disable-env test.
        let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
        // f32 → bf16 narrowing must match the kernel's round-to-nearest-even
        // (`half::bf16::from_f32`).
        let values = [0.0f32, 1.0, 1.5, -2.75, std::f32::consts::PI, 65_504.0];
        let mut bytes = Vec::new();
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let (mut graph, cast_out) =
            const_cast_graph(values.len(), DataType::Float32, bytes, DataType::BFloat16);

        CudaFoldConstantCast
            .run(&mut graph, &PassContext::new())
            .unwrap();

        let WeightRef::Inline(tensor) = graph.initializers().get(&cast_out).unwrap() else {
            panic!("expected inline initializer");
        };
        for (i, v) in values.iter().enumerate() {
            let got = half::bf16::from_le_bytes([tensor.data[i * 2], tensor.data[i * 2 + 1]]);
            assert_eq!(got, half::bf16::from_f32(*v), "element {i}");
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn leaves_cast_of_non_constant() {
        let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
        // A Cast whose input is a graph input (not an initializer) is left alone.
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", DataType::BFloat16, vec![Dim::Static(4)]);
        graph.add_input(x);
        let cast_out =
            graph.create_named_value("cast_out", DataType::Float32, vec![Dim::Static(4)]);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![cast_out]);
        node.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx() as i64),
        );
        graph.insert_node(node);
        graph.add_output(cast_out);

        CudaFoldConstantCast
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Cast")
                .count(),
            1
        );
    }

    #[test]
    fn leaves_sub_byte_constant_cast() {
        let _env = EnvVarGuard::without_var(CONST_CAST_FOLD_DISABLE_ENV);
        // An int4-packed constant must not be folded by the byte-wise path.
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let weight = graph.create_named_value("weight", DataType::Int4, vec![Dim::Static(4)]);
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int4, vec![4], vec![0x21, 0x43]).into(),
            ),
        );
        let cast_out =
            graph.create_named_value("cast_out", DataType::Float32, vec![Dim::Static(4)]);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(weight)], vec![cast_out]);
        node.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx() as i64),
        );
        graph.insert_node(node);
        graph.add_output(cast_out);

        CudaFoldConstantCast
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Cast")
                .count(),
            1
        );
    }

    #[test]
    fn const_cast_fold_respects_disable_env() {
        let n = 4usize;
        let mut bytes = Vec::new();
        for i in 0..n {
            bytes.extend_from_slice(&half::bf16::from_f32(i as f32).to_le_bytes());
        }
        let (mut graph, _cast_out) =
            const_cast_graph(n, DataType::BFloat16, bytes, DataType::Float32);
        let _env = EnvVarGuard::with_var(CONST_CAST_FOLD_DISABLE_ENV, "1");
        let result = CudaFoldConstantCast.run(&mut graph, &PassContext::new());
        result.unwrap();
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Cast")
                .count(),
            1
        );
    }

    #[test]
    fn leaves_transpose_of_non_constant() {
        // A Transpose whose input is a graph input (not an initializer) must not
        // be folded — its bytes are only known at run time.
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input =
            graph.create_named_value("x", DataType::Float16, vec![Dim::Static(3), Dim::Static(4)]);
        graph.add_input(input);
        let out =
            graph.create_named_value("y", DataType::Float16, vec![Dim::Static(4), Dim::Static(3)]);
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(input)], vec![out]);
        node.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(node);
        graph.add_output(out);

        CudaFoldConstantTranspose
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Transpose")
                .count(),
            1
        );
        assert!(!graph.initializers().contains_key(&out));
    }

    #[test]
    fn leaves_sub_byte_constant_transpose() {
        // Sub-byte packed weights cannot be byte-permuted; the pass must skip
        // them rather than emit a wrong constant.
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let weight =
            graph.create_named_value("w", DataType::Int4, vec![Dim::Static(4), Dim::Static(4)]);
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int4, vec![4, 4], vec![0u8; 8]).into(),
            ),
        );
        let out =
            graph.create_named_value("wt", DataType::Int4, vec![Dim::Static(4), Dim::Static(4)]);
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![out]);
        node.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(node);
        let consumer_out =
            graph.create_named_value("o", DataType::Int4, vec![Dim::Static(4), Dim::Static(4)]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(out)],
            vec![consumer_out],
        ));
        graph.add_output(consumer_out);

        CudaFoldConstantTranspose
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Transpose")
                .count(),
            1,
            "sub-byte Transpose must be left intact"
        );
    }

    #[test]
    fn folds_rank3_constant_transpose() {
        // Generic over rank: permute a [2, 3, 4] fp16 constant with perm [2, 0, 1].
        let (rows, mid, cols) = (2usize, 3usize, 4usize);
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let weight = graph.create_named_value(
            "w",
            DataType::Float16,
            vec![Dim::Static(rows), Dim::Static(mid), Dim::Static(cols)],
        );
        let mut bytes = Vec::new();
        for i in 0..rows * mid * cols {
            bytes.extend_from_slice(&half::f16::from_f32(i as f32).to_le_bytes());
        }
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![rows, mid, cols], bytes).into(),
            ),
        );
        let out = graph.create_named_value(
            "wt",
            DataType::Float16,
            vec![Dim::Static(cols), Dim::Static(rows), Dim::Static(mid)],
        );
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(weight)], vec![out]);
        node.attributes
            .insert("perm".into(), Attribute::Ints(vec![2, 0, 1]));
        graph.insert_node(node);
        let consumer_out = graph.create_named_value(
            "o",
            DataType::Float16,
            vec![Dim::Static(cols), Dim::Static(rows), Dim::Static(mid)],
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(out)],
            vec![consumer_out],
        ));

        CudaFoldConstantTranspose
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let WeightRef::Inline(tensor) = graph.initializers().get(&out).unwrap() else {
            panic!("expected inline initializer");
        };
        assert_eq!(tensor.dims, vec![cols, rows, mid]);
        // out[c, r, m] == in[r, m, c] == r*(mid*cols) + m*cols + c
        for c in 0..cols {
            for r in 0..rows {
                for m in 0..mid {
                    let out_flat = (c * rows + r) * mid + m;
                    let expected = (r * mid + m) * cols + c;
                    assert_eq!(f16_at(&tensor.data, out_flat), expected as f32);
                }
            }
        }
    }

    fn vec1d(graph: &mut Graph, name: &str, dtype: DataType, width: usize) -> ValueId {
        graph.create_named_value(name, dtype, vec![Dim::Static(width)])
    }

    fn matmul_nbits(inputs: Vec<Option<ValueId>>, output: ValueId, k: usize, n: usize) -> Node {
        let mut node = Node::new(NodeId(0), "MatMulNBits", inputs, vec![output]);
        node.set_domain(MICROSOFT_DOMAIN);
        node.attributes.insert("K".into(), Attribute::Int(k as i64));
        node.attributes.insert("N".into(), Attribute::Int(n as i64));
        node.attributes
            .insert("block_size".into(), Attribute::Int(32));
        node.attributes.insert("bits".into(), Attribute::Int(4));
        node
    }

    /// `Add(MatMulNBits(x), bias)` with a 1-D `[N]` initializer bias. When
    /// `bias_is_initializer` is false the bias is a graph input instead.
    fn qkv_bias_graph(dtype: DataType, n: usize, bias_is_initializer: bool) -> Graph {
        let k = 896usize;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = value(&mut graph, "x", dtype, k);
        let packed = vec1d(&mut graph, "packed", DataType::Uint8, n * (k / 32) * 16);
        let scales = vec1d(&mut graph, "scales", dtype, n * (k / 32));
        let mm_out = value(&mut graph, "mm_out", dtype, n);
        let bias = vec1d(&mut graph, "bias", dtype, n);
        let out = value(&mut graph, "out", dtype, n);
        graph.add_input(x);
        graph.set_initializer(
            packed,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![n * (k / 32) * 16],
                    vec![0u8; n * (k / 32) * 16],
                )
                .into(),
            ),
        );
        graph.set_initializer(
            scales,
            WeightRef::Inline(
                TensorData::from_raw(dtype, vec![n * (k / 32)], vec![0u8; n * (k / 32) * 2]).into(),
            ),
        );
        if bias_is_initializer {
            graph.set_initializer(
                bias,
                WeightRef::Inline(TensorData::from_raw(dtype, vec![n], vec![0u8; n * 2]).into()),
            );
        } else {
            graph.add_input(bias);
        }
        graph.insert_node(matmul_nbits(
            vec![Some(x), Some(packed), Some(scales)],
            mm_out,
            k,
            n,
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm_out), Some(bias)],
            vec![out],
        ));
        graph.add_output(out);
        graph
    }

    /// `qkv_bias_graph` with one extra optional `MatMulNBits` input wired at
    /// `slot` (3 = zero-points, 4 = group index), built as part of the node so
    /// the graph's input edges stay consistent. Returns the graph and the id of
    /// the extra input.
    fn qkv_bias_graph_with_extra_input(dtype: DataType, n: usize, slot: usize) -> (Graph, ValueId) {
        let k = 896usize;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = value(&mut graph, "x", dtype, k);
        let packed = vec1d(&mut graph, "packed", DataType::Uint8, n * (k / 32) * 16);
        let scales = vec1d(&mut graph, "scales", dtype, n * (k / 32));
        let is_group_index = slot == 4;
        let extra_dtype = if is_group_index {
            DataType::Int32
        } else {
            DataType::Uint8
        };
        let extra_elems = if is_group_index { k } else { n * (k / 32) };
        let extra_bytes = extra_elems * if is_group_index { 4 } else { 1 };
        let extra = vec1d(&mut graph, "extra", extra_dtype, extra_elems);
        let mm_out = value(&mut graph, "mm_out", dtype, n);
        let bias = vec1d(&mut graph, "bias", dtype, n);
        let out = value(&mut graph, "out", dtype, n);
        graph.add_input(x);
        graph.set_initializer(
            packed,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![n * (k / 32) * 16],
                    vec![0u8; n * (k / 32) * 16],
                )
                .into(),
            ),
        );
        graph.set_initializer(
            scales,
            WeightRef::Inline(
                TensorData::from_raw(dtype, vec![n * (k / 32)], vec![0u8; n * (k / 32) * 2]).into(),
            ),
        );
        graph.set_initializer(
            extra,
            WeightRef::Inline(
                TensorData::from_raw(extra_dtype, vec![extra_elems], vec![0u8; extra_bytes]).into(),
            ),
        );
        graph.set_initializer(
            bias,
            WeightRef::Inline(TensorData::from_raw(dtype, vec![n], vec![0u8; n * 2]).into()),
        );
        let mut inputs = vec![Some(x), Some(packed), Some(scales)];
        while inputs.len() < slot {
            inputs.push(None);
        }
        inputs.push(Some(extra));
        graph.insert_node(matmul_nbits(inputs, mm_out, k, n));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm_out), Some(bias)],
            vec![out],
        ));
        graph.add_output(out);
        (graph, extra)
    }

    #[test]
    fn folds_qkv_bias_into_matmul_nbits() {
        let mut graph = qkv_bias_graph(DataType::Float16, 1152, true);
        CudaMatMulNBitsBiasFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 1, "the Add must be folded away");
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "MatMulNBits");
        assert_eq!(
            fused
                .attr(MATMUL_NBITS_FOLDED_BIAS_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(fused.inputs().len(), 6, "bias occupies input slot 5");
        assert!(fused.inputs()[3].is_none() && fused.inputs()[4].is_none());
        assert!(fused.inputs()[5].is_some(), "bias must be wired at index 5");
        // The fused node's single output is still the (sole) graph output and
        // inherits the folded Add output's name so output binding is stable.
        let out = fused.outputs()[0].unwrap();
        assert_eq!(graph.outputs(), vec![out]);
        assert_eq!(graph.value(out).name.as_deref(), Some("out"));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn does_not_fold_non_initializer_bias() {
        let mut graph = qkv_bias_graph(DataType::Float16, 1152, false);
        CudaMatMulNBitsBiasFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 2, "a runtime bias must not be folded");
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(MATMUL_NBITS_FOLDED_BIAS_ATTR).is_none())
        );
    }

    #[test]
    fn does_not_fold_wrong_shape_bias() {
        let mut graph = qkv_bias_graph(DataType::Float16, 1152, true);
        // Retype the bias initializer value to a 2-D shape so it no longer
        // matches the `[N]` epilogue contract.
        let bias = graph
            .values()
            .iter()
            .find_map(|(id, v)| (v.name.as_deref() == Some("bias")).then_some(id))
            .unwrap();
        graph
            .value_mut(bias)
            .set_shape(vec![Dim::Static(2), Dim::Static(1152)]);
        CudaMatMulNBitsBiasFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 2, "a non-[N] bias must not be folded");
    }

    #[test]
    fn does_not_fold_when_matmul_output_is_shared() {
        let mut graph = qkv_bias_graph(DataType::Float16, 1152, true);
        // Add a second consumer of the MatMulNBits output so the GEMV result
        // escapes beyond the Add; folding would drop that observable value.
        let mm_out = graph
            .values()
            .iter()
            .find_map(|(id, v)| (v.name.as_deref() == Some("mm_out")).then_some(id))
            .unwrap();
        let sink = value(&mut graph, "sink", DataType::Float16, 1152);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(mm_out)], vec![sink]));
        graph.add_output(sink);
        CudaMatMulNBitsBiasFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(MATMUL_NBITS_FOLDED_BIAS_ATTR).is_none()),
            "a shared GEMV output must not be folded"
        );
    }

    // === Paired gate/up + SwiGLU fusion ===

    // Representative gate/up (K=hidden, N=intermediate) shapes. These are test
    // fixtures only — the pass itself gates on structure + capability, never on
    // these dimensions. `QWEN_*` is the 762 tok/s non-regression shape; the
    // others exercise unrelated architectures to prove genericity.
    const QWEN_GATE_UP_K: usize = 896;
    const QWEN_GATE_UP_N: usize = 4864;
    // (K, N) pairs from non-Qwen architectures, all block-32/4-bit/fp16.
    const NON_QWEN_GATE_UP_SHAPES: [(usize, usize); 2] = [
        (2048, 5632),  // Llama-ish: hidden 2048, intermediate 5632
        (2048, 16384), // Gemma-ish: hidden 2048, intermediate 16384
    ];

    fn projection(graph: &mut Graph, tag: &str, x: ValueId, k: usize, n: usize) -> ValueId {
        projection_dtype(graph, tag, x, k, n, DataType::Float16)
    }

    fn projection_dtype(
        graph: &mut Graph,
        tag: &str,
        x: ValueId,
        k: usize,
        n: usize,
        dtype: DataType,
    ) -> ValueId {
        let scale_bytes = if dtype == DataType::Float16 { 2 } else { 4 };
        let packed = vec1d(
            graph,
            &format!("{tag}_packed"),
            DataType::Uint8,
            n * (k / 32) * 16,
        );
        let scales = vec1d(graph, &format!("{tag}_scales"), dtype, n * (k / 32));
        let out = value(graph, &format!("{tag}_out"), dtype, n);
        graph.set_initializer(
            packed,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![n * (k / 32) * 16],
                    vec![0u8; n * (k / 32) * 16],
                )
                .into(),
            ),
        );
        graph.set_initializer(
            scales,
            WeightRef::Inline(
                TensorData::from_raw(
                    dtype,
                    vec![n * (k / 32)],
                    vec![0u8; n * (k / 32) * scale_bytes],
                )
                .into(),
            ),
        );
        graph.insert_node(matmul_nbits(
            vec![Some(x), Some(packed), Some(scales)],
            out,
            k,
            n,
        ));
        out
    }

    /// A post-`CudaSwiGluFusion` graph: two `MatMulNBits` projections (gate, up)
    /// feeding the tagged `Mul[_cuda_silu_mul](gate, up)`. When `shared` is false
    /// the up projection consumes a *different* activation.
    fn gate_up_graph(k: usize, n: usize, shared: bool) -> Graph {
        gate_up_graph_dtype_impl(k, n, shared, DataType::Float16)
    }

    fn gate_up_graph_dtype(k: usize, n: usize, dtype: DataType) -> Graph {
        gate_up_graph_dtype_impl(k, n, true, dtype)
    }

    fn gate_up_graph_dtype_impl(k: usize, n: usize, shared: bool, dtype: DataType) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = value(&mut graph, "x", dtype, k);
        graph.add_input(x);
        let up_x = if shared {
            x
        } else {
            let x2 = value(&mut graph, "x2", dtype, k);
            graph.add_input(x2);
            x2
        };
        let gate_out = projection_dtype(&mut graph, "gate", x, k, n, dtype);
        let up_out = projection_dtype(&mut graph, "up", up_x, k, n, dtype);
        let out = value(&mut graph, "output", dtype, n);
        let mut mul = Node::new(
            NodeId(0),
            "Mul",
            vec![Some(gate_out), Some(up_out)],
            vec![out],
        );
        mul.attributes
            .insert(SILU_MUL_FUSION_ATTR.into(), Attribute::Int(1));
        graph.insert_node(mul);
        graph.add_output(out);
        graph
    }

    /// A gate/up graph where the two projections have *different* output widths
    /// (`gate.N = n_gate`, `up.N = n_up`). Such a pair cannot feed one
    /// elementwise `Mul`, so it must never fuse.
    fn gate_up_graph_asymmetric(k: usize, n_gate: usize, n_up: usize) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let x = value(&mut graph, "x", DataType::Float16, k);
        graph.add_input(x);
        let gate_out = projection(&mut graph, "gate", x, k, n_gate);
        let up_out = projection(&mut graph, "up", x, k, n_up);
        let out = value(&mut graph, "output", DataType::Float16, n_gate);
        let mut mul = Node::new(
            NodeId(0),
            "Mul",
            vec![Some(gate_out), Some(up_out)],
            vec![out],
        );
        mul.attributes
            .insert(SILU_MUL_FUSION_ATTR.into(), Attribute::Int(1));
        graph.insert_node(mul);
        graph.add_output(out);
        graph
    }

    #[test]
    fn fuses_paired_gate_up_swiglu_for_bfloat16_projections() {
        // #1528: every BFloat16 decode model was held on the unfused two-GEMV +
        // `swish` + `mul` path because the gate demanded Float16. `run_bf16`
        // stages the dynamic operands into an fp16 arena and caches slots 2/4 —
        // which exist only for this fusion — so BFloat16 reaches the very same
        // paired kernel and must fuse exactly like Float16 does.
        let mut graph = gate_up_graph_dtype(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::BFloat16);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph.num_nodes(),
            1,
            "a BFloat16 gate/up pair must collapse into one node just like fp16"
        );
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "MatMulNBits");
        assert_eq!(
            fused
                .attr(GATE_UP_SWIGLU_FUSION_ATTR)
                .and_then(Attribute::as_int),
            Some(1),
            "the BFloat16 pair must carry the paired-kernel marker"
        );
    }

    #[test]
    fn does_not_fuse_gate_up_with_mismatched_activation_and_scale_dtypes() {
        // Widening the gate to accept BFloat16 must not widen it to accept a
        // *mixed* pair: the paired kernel has one fixed device signature, and
        // `run_bf16` stages on the strength of a single uniform dtype.
        let mut graph = gate_up_graph_dtype(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::BFloat16);
        let scales = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "MatMulNBits")
            .and_then(|node| node.inputs()[2])
            .expect("the projection carries a scales input");
        graph.value_mut(scales).set_dtype(DataType::Float16);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        asserts_not_fused(&graph);
    }

    #[test]
    fn fuses_paired_gate_up_swiglu() {
        let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph.num_nodes(),
            1,
            "both projections and the Mul collapse into one node"
        );
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "MatMulNBits");
        assert_eq!(fused.domain(), MICROSOFT_DOMAIN);
        assert_eq!(
            fused
                .attr(GATE_UP_SWIGLU_FUSION_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert!(
            fused.attr(SILU_MUL_FUSION_ATTR).is_none(),
            "the silu_mul marker must not leak onto the fused MatMulNBits"
        );
        assert_eq!(
            fused.inputs().len(),
            5,
            "inputs are [x, W_gate, scales_gate, W_up, scales_up]"
        );
        assert!(fused.inputs().iter().all(Option::is_some));
        assert_eq!(
            fused.attr("N").and_then(Attribute::as_int),
            Some(QWEN_GATE_UP_N as i64)
        );
        // The fused node keeps the Mul's output value, so downstream binding is
        // stable.
        let out = fused.outputs()[0].unwrap();
        assert_eq!(graph.outputs(), vec![out]);
        assert_eq!(graph.value(out).name.as_deref(), Some("output"));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn fuses_paired_gate_up_swiglu_for_non_qwen_shapes() {
        // Genericity proof: the identical structural + capability gate must fire
        // on architectures with dimensions unrelated to Qwen, because it never
        // looks at K/N magnitudes — only block-32/4-bit/fp16 compatibility and
        // the paired op/topology.
        for (k, n) in NON_QWEN_GATE_UP_SHAPES {
            let mut graph = gate_up_graph(k, n, true);
            CudaGateUpSwiGluFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(
                graph.num_nodes(),
                1,
                "gate/up SwiGLU must fuse for non-Qwen shape K={k}, N={n}"
            );
            let fused = graph.nodes().values().next().unwrap();
            assert_eq!(
                fused
                    .attr(GATE_UP_SWIGLU_FUSION_ATTR)
                    .and_then(Attribute::as_int),
                Some(1),
                "fused marker missing for K={k}, N={n}"
            );
            assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(n as i64));
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn does_not_fuse_when_activation_differs() {
        let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, false);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            graph.num_nodes(),
            3,
            "projections on different activations must not be paired"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_none())
        );
    }

    /// Set an integer attribute on every `MatMulNBits` in the graph.
    fn set_matmul_attr(graph: &mut Graph, name: &str, value: i64) {
        let ids: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| (node.op_type == "MatMulNBits").then_some(id))
            .collect();
        for id in ids {
            graph
                .node_mut(id)
                .attributes_mut()
                .insert(name.into(), Attribute::Int(value));
        }
    }

    fn asserts_not_fused(graph: &Graph) {
        assert_eq!(
            graph.num_nodes(),
            3,
            "incompatible projections must stay separate"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_none())
        );
    }

    #[test]
    fn does_not_fuse_incompatible_block_size() {
        // Correct structure but block_size != 32: the paired kernel's `lane>>2`
        // scale indexing only maps for block-32 quantization.
        let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
        set_matmul_attr(&mut graph, "block_size", 64);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        asserts_not_fused(&graph);
    }

    #[test]
    fn does_not_fuse_incompatible_bits() {
        // Correct structure but bits != 4: the paired kernel unpacks 4-bit
        // nibbles only.
        let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
        set_matmul_attr(&mut graph, "bits", 8);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        asserts_not_fused(&graph);
    }

    #[test]
    fn does_not_fuse_non_fp16_projection() {
        // fp32 activation/scales/output: the paired kernel is fp16-only.
        let mut graph = gate_up_graph_dtype(QWEN_GATE_UP_K, QWEN_GATE_UP_N, DataType::Float32);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        asserts_not_fused(&graph);
    }

    #[test]
    fn does_not_fuse_mismatched_output_width() {
        // Structurally impossible pairing: gate.N != up.N. Paired projections
        // feeding one elementwise Mul must share output width.
        let mut graph =
            gate_up_graph_asymmetric(QWEN_GATE_UP_K, QWEN_GATE_UP_N, QWEN_GATE_UP_N / 2);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        // The mismatched-width Mul is not even a valid SwiGLU pairing, so the
        // three nodes are untouched.
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_none())
        );
    }

    #[test]
    fn does_not_fuse_untagged_mul() {
        let mut graph = gate_up_graph(QWEN_GATE_UP_K, QWEN_GATE_UP_N, true);
        // Strip the silu_mul marker: without it the multiply is an ordinary
        // elementwise op, not a SwiGLU, and must be left alone.
        let mul_id = graph
            .nodes()
            .iter()
            .find_map(|(id, node)| (node.op_type == "Mul").then_some(id))
            .unwrap();
        graph
            .node_mut(mul_id)
            .attributes_mut()
            .remove(SILU_MUL_FUSION_ATTR);
        CudaGateUpSwiGluFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 3, "an untagged Mul must not be fused");
    }

    #[test]
    fn gate_up_pass_chains_after_swiglu_fusion() {
        // End-to-end through the real CUDA pass list: the exported
        // x*Sigmoid(x) decomposition becomes Silu, then the SwiGLU passes
        // collapse both projections and the trailing activation/multiply.
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = value(&mut graph, "x", DataType::Float16, QWEN_GATE_UP_K);
        graph.add_input(x);
        let gate_out = projection(&mut graph, "gate", x, QWEN_GATE_UP_K, QWEN_GATE_UP_N);
        let up_out = projection(&mut graph, "up", x, QWEN_GATE_UP_K, QWEN_GATE_UP_N);
        let sigmoid_out = value(&mut graph, "sigmoid", DataType::Float16, QWEN_GATE_UP_N);
        let silu_out = value(&mut graph, "silu", DataType::Float16, QWEN_GATE_UP_N);
        let out = value(&mut graph, "output", DataType::Float16, QWEN_GATE_UP_N);
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(gate_out)],
            vec![sigmoid_out],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(gate_out), Some(sigmoid_out)],
            vec![silu_out],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(silu_out), Some(up_out)],
            vec![out],
        ));
        graph.add_output(out);

        for pass in cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone) {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }

        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "MatMulNBits");
        assert_eq!(
            fused
                .attr(GATE_UP_SWIGLU_FUSION_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(
            fused.attr(DECOMPOSED_SILU_ATTR).and_then(Attribute::as_int),
            Some(1)
        );
        assert!(fused.requires_runtime_artifact());
        assert!(graph.validate().is_ok());
    }

    // === SkipSimplifiedLayerNormalization <-> MatMulNBits fold ===

    /// Build the decode hot chain the fusion targets:
    ///
    /// ```text
    ///   preceding MatMulNBits (down, N == norm_size) ─┐
    ///                                                 ├─► SkipSimplifiedLayerNormalization
    ///   residual (fp16 activation) ────────────────────┘        │ normalized │ sum
    ///                                                            ▼            ▼
    ///                                       following MatMulNBits (K==norm_size)   Identity → out
    /// ```
    ///
    /// `norm_size` is the hidden width, and the following GEMV runs `K==norm_size
    /// → N==following_n`. Nothing is named after any architecture. The middle
    /// `mean`/`inv_std` outputs are anonymous (unused), matching how the loader
    /// materializes omitted optional outputs.
    fn skip_rms_graph(norm_size: usize, following_n: usize) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        // Preceding GEMV: any activation width → the hidden width.
        let pre_x = value(&mut graph, "pre_x", DataType::Float16, norm_size + 128);
        graph.add_input(pre_x);
        let pre_out = projection(&mut graph, "pre", pre_x, norm_size + 128, norm_size);

        // The residual (skip) term is a plain fp16 activation of the hidden width.
        let residual = value(&mut graph, "residual", DataType::Float16, norm_size);
        graph.add_input(residual);

        // Gamma scale initializer `[norm_size]`.
        let gamma = vec1d(&mut graph, "gamma", DataType::Float16, norm_size);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![norm_size], vec![0u8; norm_size * 2])
                    .into(),
            ),
        );

        let normalized = value(&mut graph, "normalized", DataType::Float16, norm_size);
        let stat_mean = graph.create_value(DataType::Float32, Vec::new());
        let stat_inv_std = graph.create_value(DataType::Float32, Vec::new());
        let sum = value(&mut graph, "sum", DataType::Float16, norm_size);
        let mut skip = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(pre_out), Some(residual), Some(gamma)],
            vec![normalized, stat_mean, stat_inv_std, sum],
        );
        skip.set_domain(MICROSOFT_DOMAIN);
        skip.attributes
            .insert("epsilon".into(), Attribute::Float(9.999_999e-7));
        graph.insert_node(skip);

        // Following GEMV normalizes and projects; K == norm_size, N == following_n.
        let post_out = projection(&mut graph, "post", normalized, norm_size, following_n);
        graph.add_output(post_out);

        // Keep the residual sum live so its rewiring onto the preceding GEMV
        // output is observable.
        let sum_sink = value(&mut graph, "sum_sink", DataType::Float16, norm_size);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(sum)],
            vec![sum_sink],
        ));
        graph.add_output(sum_sink);

        graph
    }

    fn value_id_by_name(graph: &Graph, name: &str) -> ValueId {
        graph
            .values()
            .iter()
            .find_map(|(id, v)| (v.name.as_deref() == Some(name)).then_some(id))
            .unwrap()
    }

    fn node_producing(graph: &Graph, output: ValueId) -> &Node {
        let producer = graph.value(output).producer().unwrap();
        graph.node(producer)
    }

    #[test]
    fn skip_rmsnorm_requires_single_output_contrib_projections() {
        for (output, extra_output) in [
            ("pre_out", false),
            ("post_out", false),
            ("pre_out", true),
            ("post_out", true),
        ] {
            let mut graph =
                skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
            let value = value_id_by_name(&graph, output);
            let producer = graph.value(value).producer().unwrap();
            let mut node = graph.node(producer).clone();
            if extra_output {
                let extra = graph.create_value(DataType::Float16, vec![]);
                node.push_output(Some(extra));
            } else {
                node.set_domain("other");
            }
            graph.replace_node(producer, node);

            CudaSkipRmsNormMatMulFusion::default()
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|node| { node.op_type == "SkipSimplifiedLayerNormalization" })
            );
            assert!(graph.nodes().values().all(|node| {
                node.attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR).is_none()
                    && node.attr(MATMUL_NBITS_FOLDED_BIAS_ATTR).is_none()
            }));
            graph.validate().unwrap();
        }
    }

    #[test]
    fn folds_skip_rmsnorm_into_neighbouring_gemvs() {
        // Hidden at the size floor, following K(1280) <= N(1536): general variant.
        let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
        let pre_out = value_id_by_name(&graph, "pre_out");
        let residual = value_id_by_name(&graph, "residual");
        let gamma = value_id_by_name(&graph, "gamma");

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // The standalone norm launch is gone.
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "the SkipSimplifiedLayerNormalization must be deleted"
        );

        // Preceding GEMV now folds the residual into its bias slot (post-round).
        let preceding = node_producing(&graph, pre_out);
        assert_eq!(preceding.op_type, "MatMulNBits");
        assert_eq!(
            preceding
                .attr(MATMUL_NBITS_FOLDED_BIAS_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(preceding.inputs().len(), 6);
        assert_eq!(preceding.inputs()[5], Some(residual), "residual at slot 5");
        assert!(preceding.inputs()[3].is_none() && preceding.inputs()[4].is_none());

        // Following GEMV carries the norm prologue: gamma at slot 6, markers set,
        // and its activation input is now the preceding residual sum.
        let post_out = value_id_by_name(&graph, "post_out");
        let following = node_producing(&graph, post_out);
        assert_eq!(
            following.inputs()[0],
            Some(pre_out),
            "activation is residual sum"
        );
        assert_eq!(following.inputs().get(6).copied().flatten(), Some(gamma));
        assert_eq!(
            following
                .attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(
            following
                .attr(MATMUL_NBITS_RMSNORM_EPSILON_ATTR)
                .and_then(Attribute::as_float),
            Some(9.999_999e-7)
        );

        // The residual-sum consumer (Identity) is rewired onto the preceding GEMV.
        let identity = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Identity")
            .unwrap();
        assert_eq!(identity.inputs()[0], Some(pre_out));

        assert!(graph.validate().is_ok());
    }

    #[test]
    fn cuda_passes_leave_sealed_silu_residual_fanout_bound_to_its_producer() {
        let _env = EnvVarGuard::without_var(RMSNORM_FUSION_DISABLE_ENV);
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let mut graph = skip_rms_graph(hidden, hidden + 256);
        let sum = value_id_by_name(&graph, "sum");
        let sigmoid = value(&mut graph, "sigmoid", DataType::Float16, hidden);
        let y = value(&mut graph, "silu", DataType::Float16, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(sum)],
            vec![sigmoid],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(sum), Some(sigmoid)],
            vec![y],
        ));
        graph.add_output(y);
        let ctx = PassContext::new();

        let mut primitive = graph.clone();
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut primitive, &ctx)
            .unwrap();
        assert!(
            primitive
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "fixture must be eligible to fold before SiLU is sealed"
        );

        for pass in cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone) {
            pass.run(&mut graph, &ctx).unwrap();
        }
        let silu = node_producing(&graph, y);
        assert_eq!(silu.inputs(), [Some(sum)]);
        assert!(StandaloneCudaRewrite::matches(silu));
        assert_eq!(
            node_producing(&graph, sum).op_type,
            "SkipSimplifiedLayerNormalization"
        );
        graph.validate().unwrap();
    }

    #[test]
    fn folds_skip_rmsnorm_into_int8_neighbouring_gemvs() {
        // Phi's qkv/down are int8 (bits == 8), block-32, fp16 scales. The fused
        // GEMV family implements the one-byte-per-weight int8 dequant, so the
        // skip-rmsnorm fold must fire on int8 exactly as on int4 — keyed off the
        // `bits` attribute, never a model name.
        let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
        set_matmul_attr(&mut graph, "bits", 8);
        let pre_out = value_id_by_name(&graph, "pre_out");
        let gamma = value_id_by_name(&graph, "gamma");

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "int8 skip-rmsnorm must fuse just like int4"
        );
        let preceding = node_producing(&graph, pre_out);
        assert_eq!(
            preceding
                .attr(MATMUL_NBITS_FOLDED_BIAS_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        let post_out = value_id_by_name(&graph, "post_out");
        let following = node_producing(&graph, post_out);
        assert_eq!(following.inputs().get(6).copied().flatten(), Some(gamma));
        assert_eq!(
            following
                .attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn leaves_skip_rmsnorm_when_hidden_not_multiple_of_128() {
        // 1288 % 128 != 0 → warp_half4 byte-identity does not hold, so no fusion.
        // Kept above the size floor so the `% 128` check is the sole reason.
        let mut graph = skip_rms_graph(1288, RMSNORM_FUSION_MIN_HIDDEN + 256);
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "an unaligned hidden size must keep the standalone norm"
        );
    }

    #[test]
    fn leaves_skip_rmsnorm_when_following_is_down_variant() {
        // Following K(1280) > N(1152): the tall-skinny down variant has no
        // prologue. Hidden is at the floor so the down variant is the sole reason.
        let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN - 128);
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "a down-variant following GEMV must block the fusion"
        );
    }

    #[test]
    fn leaves_skip_rmsnorm_with_norm_bias() {
        // A norm bias (4th input) breaks the no-bias warp_half4 contract. Hidden
        // is at the floor so the bias is the sole reason the fusion declines.
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let mut graph = skip_rms_graph(hidden, hidden + 256);
        let bias = vec1d(&mut graph, "norm_bias", DataType::Float16, hidden);
        graph.set_initializer(
            bias,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
            ),
        );
        let skip_id = graph
            .nodes()
            .iter()
            .find_map(|(id, n)| (n.op_type == "SkipSimplifiedLayerNormalization").then_some(id))
            .unwrap();
        let mut skip = graph.node(skip_id).clone();
        skip.push_input(Some(bias));
        graph.replace_node(skip_id, skip);

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "a norm bias must block the fusion"
        );
    }

    #[test]
    fn leaves_skip_rmsnorm_when_preceding_gemv_shared() {
        // A second consumer of the preceding GEMV output means the residual
        // epilogue would drop an observable value; the fusion must decline.
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let mut graph = skip_rms_graph(hidden, hidden + 256);
        let pre_out = value_id_by_name(&graph, "pre_out");
        let sink = value(&mut graph, "pre_sink", DataType::Float16, hidden);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(pre_out)], vec![sink]));
        graph.add_output(sink);

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "a shared preceding GEMV must block the fusion"
        );
    }

    #[test]
    fn leaves_skip_rmsnorm_when_broadcast_skip() {
        // A broadcast (non-dense) skip term is not covered by warp_half4.
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let mut graph = skip_rms_graph(hidden, hidden + 256);
        let residual = value_id_by_name(&graph, "residual");
        graph
            .value_mut(residual)
            .set_shape(vec![Dim::Static(1), Dim::Static(1)]);

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "a broadcast skip must block the fusion"
        );
    }

    #[test]
    fn folds_skip_rmsnorm_with_symbolic_batch_and_sequence_dims() {
        // Regression: the real decode graph carries symbolic batch/sequence dims
        // ([batch, sequence, hidden]); only the hidden dim is static. The fusion
        // must still fire — an earlier version required the whole shape static
        // and silently never matched in production.
        let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
        let batch = graph.create_symbol(Some("batch".into()));
        let sequence = graph.create_symbol(Some("sequence".into()));
        let symbolic = vec![
            Dim::Symbolic(batch),
            Dim::Symbolic(sequence),
            Dim::Static(RMSNORM_FUSION_MIN_HIDDEN),
        ];
        // Retype every hidden-width activation edge to the symbolic 3-D shape.
        for name in ["pre_out", "residual", "normalized", "sum"] {
            let id = value_id_by_name(&graph, name);
            graph.value_mut(id).set_shape(symbolic.clone());
        }

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "symbolic batch/sequence dims must not block the fusion"
        );
        let post_out = value_id_by_name(&graph, "post_out");
        let following = node_producing(&graph, post_out);
        assert_eq!(
            following
                .attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn skip_rmsnorm_fires_through_full_cuda_pass_list() {
        // End-to-end through the registered CUDA passes: the fusion is the last
        // pass and must fire on the eligible chain.
        let mut graph = skip_rms_graph(RMSNORM_FUSION_MIN_HIDDEN, RMSNORM_FUSION_MIN_HIDDEN + 256);
        for pass in cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone) {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "the fusion must fire through the full pass list"
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn gate_leaves_skip_rmsnorm_below_hidden_floor() {
        // One reduction chunk (128) below the size floor: an otherwise fully
        // fusable chain, blocked solely because the projected benefit is negative
        // for such a small hidden (the serial prologue recompute dominates the
        // ~free graph-captured standalone launch it would remove).
        let hidden = RMSNORM_FUSION_MIN_HIDDEN - RMSNORM_FUSION_WARP_HALF4_MULTIPLE;
        let mut graph = skip_rms_graph(hidden, hidden + 256);
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "a hidden below the size floor must keep the standalone norm"
        );
    }

    #[test]
    fn gate_folds_skip_rmsnorm_at_hidden_floor() {
        // Exactly at the floor the same chain fuses, proving the boundary is the
        // only thing the smaller case tripped (not any structural mismatch).
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let mut graph = skip_rms_graph(hidden, hidden + 256);
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "a hidden at the size floor must fuse"
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn derived_min_hidden_reproduces_h200_anchor_and_scales_with_sm_count() {
        // The one calibrated point reproduces itself exactly (round-nearest).
        assert_eq!(
            derived_min_hidden(RMSNORM_FUSION_ANCHOR_SM_COUNT),
            RMSNORM_FUSION_MIN_HIDDEN,
            "the H200 anchor (132 SM) must map back to its calibrated 1280 floor"
        );
        // RTX 4060 laptop: 24 SM -> round(10 * 24 / 132) = 2 chunks = 256. This is
        // a *corroboration*, not a fit: the slope came only from the H200 anchor,
        // and 256 <= 896 predicts the measured neutral-to-faster hidden-896 fold.
        assert_eq!(derived_min_hidden(24), 256);
        // Monotonic in SM count, and never below one 128-wide chunk.
        assert!(derived_min_hidden(1) >= RMSNORM_FUSION_WARP_HALF4_MULTIPLE);
        assert_eq!(derived_min_hidden(0), RMSNORM_FUSION_WARP_HALF4_MULTIPLE);
        assert!(derived_min_hidden(264) > derived_min_hidden(132));
        // Every derived floor is a whole 128 chunk (the fold only fires on those).
        for sm in [1u32, 8, 24, 60, 132, 200, 264] {
            assert_eq!(
                derived_min_hidden(sm) % RMSNORM_FUSION_WARP_HALF4_MULTIPLE,
                0
            );
        }
    }

    #[test]
    fn fusion_benefit_gate_is_device_derived() {
        // Serialise against the parallel harness: this reads the real
        // `ONNX_GENAI_RMSNORM_MIN_HIDDEN` default through `fusion_benefit_is_positive`.
        let _env = EnvVarGuard::without_var(RMSNORM_FUSION_MIN_HIDDEN_ENV);
        let h200 = CudaDeviceCapabilities::for_test((9, 0), 132, 0);
        let rtx4060 = CudaDeviceCapabilities::for_test((8, 9), 24, 0);
        // Hidden 896 (== qwen 0.5B, granite-1B MoE is 1024): below the H200 floor
        // (1280) but above the RTX 4060 floor (256), so the two devices disagree —
        // exactly the batch/device split #1421 is about.
        assert!(!fusion_benefit_is_positive(896, 1, 896, Some(h200)));
        assert!(fusion_benefit_is_positive(896, 1, 896, Some(rtx4060)));
        // Device unknown falls back to the H200-calibrated global constant, so the
        // historical behavior (and every existing unit test) is preserved.
        assert!(!fusion_benefit_is_positive(896, 1, 896, None));
        assert!(fusion_benefit_is_positive(
            RMSNORM_FUSION_MIN_HIDDEN,
            1,
            0,
            None
        ));
    }

    #[test]
    fn device_aware_gate_folds_small_hidden_on_consumer_gpu() {
        // Serialise against the parallel harness: the pass reads the real
        // `ONNX_GENAI_RMSNORM_MIN_HIDDEN` default through `fusion_benefit_is_positive`.
        let _env = EnvVarGuard::without_var(RMSNORM_FUSION_MIN_HIDDEN_ENV);
        // A fully fusable hidden-896 chain that the H200 floor (and the None
        // fallback) keep unfused, but a 24-SM consumer GPU folds — capturing the
        // M>=2 structural win on the exact small models (#1421). The fold changes
        // the fp16 reduction order (not bit-identical; see the struct docs).
        let hidden = 896;
        let rtx4060 = CudaDeviceCapabilities::for_test((8, 9), 24, 0);

        let mut folded = skip_rms_graph(hidden, hidden + 256);
        CudaSkipRmsNormMatMulFusion::for_device(Some(rtx4060))
            .run(&mut folded, &PassContext::new())
            .unwrap();
        assert!(
            folded
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "a 24-SM device must fold hidden 896 (floor 256)"
        );
        assert!(folded.validate().is_ok());

        let mut kept = skip_rms_graph(hidden, hidden + 256);
        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut kept, &PassContext::new())
            .unwrap();
        assert!(
            kept.nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "device-unknown (H200 fallback) must keep the standalone norm at 896"
        );
    }

    #[test]
    fn rmsnorm_min_hidden_env_override_wins_over_device_derivation() {
        // `fusion_benefit_is_positive` resolves its floor as
        // `env_usize(RMSNORM_FUSION_MIN_HIDDEN_ENV, derived_min_hidden(sm))`, so the
        // override precedence is exactly `env_usize`'s: a set value replaces the
        // derived default. Exercise that mechanism through a dedicated throwaway
        // var so this test cannot perturb the real floor other tests read. The
        // EnvVarGuard serialises on the process-global env lock and restores the
        // probe var on drop, so it cannot race the parallel harness.
        const PROBE: &str = "ONNX_GENAI_TEST_RMSNORM_OVERRIDE_PROBE";
        let mut env = EnvVarGuard::without_var(PROBE);
        let derived = derived_min_hidden(24); // 256, the RTX 4060 default
        assert_eq!(
            env_usize(PROBE, derived),
            derived,
            "unset -> derived default"
        );
        env.set(PROBE, "4096");
        assert_eq!(env_usize(PROBE, derived), 4096, "set -> override wins");
        env.unset(PROBE);
        assert_eq!(
            env_usize(PROBE, derived),
            derived,
            "removed -> back to derived"
        );
    }
    /// `o_proj MatMulNBits (N == hidden)` → `SkipSimplifiedLayerNormalization`
    /// → gate + up `MatMulNBits` → `Silu(gate)` → `Mul(silu, up)`. Running the
    /// full CUDA pass list first collapses gate+up into one SwiGLU node, then the
    /// skip-rmsnorm fold must route its RMS prologue through that single node.
    fn post_attention_swiglu_graph(hidden: usize, intermediate: usize) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let pre_x = value(&mut graph, "pre_x", DataType::Float16, hidden + 128);
        graph.add_input(pre_x);
        let pre_out = projection(&mut graph, "pre", pre_x, hidden + 128, hidden);

        let residual = value(&mut graph, "residual", DataType::Float16, hidden);
        graph.add_input(residual);

        let gamma = vec1d(&mut graph, "gamma", DataType::Float16, hidden);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
            ),
        );

        let normalized = value(&mut graph, "normalized", DataType::Float16, hidden);
        let stat_mean = graph.create_value(DataType::Float32, Vec::new());
        let stat_inv_std = graph.create_value(DataType::Float32, Vec::new());
        let sum = value(&mut graph, "sum", DataType::Float16, hidden);
        let mut skip = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(pre_out), Some(residual), Some(gamma)],
            vec![normalized, stat_mean, stat_inv_std, sum],
        );
        skip.set_domain(MICROSOFT_DOMAIN);
        skip.attributes
            .insert("epsilon".into(), Attribute::Float(9.999_999e-7));
        graph.insert_node(skip);

        // Fan-out 2: the normalized output feeds both the gate and up projection.
        let gate_out = projection(&mut graph, "gate", normalized, hidden, intermediate);
        let up_out = projection(&mut graph, "up", normalized, hidden, intermediate);
        let silu_out = value(&mut graph, "silu", DataType::Float16, intermediate);
        let out = value(&mut graph, "output", DataType::Float16, intermediate);
        let mut silu = Node::new(NodeId(0), "Silu", vec![Some(gate_out)], vec![silu_out]);
        silu.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(silu);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(silu_out), Some(up_out)],
            vec![out],
        ));
        graph.add_output(out);

        let sum_sink = value(&mut graph, "sum_sink", DataType::Float16, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(sum)],
            vec![sum_sink],
        ));
        graph.add_output(sum_sink);

        graph
    }

    #[test]
    fn folds_skip_rmsnorm_into_gate_up_swiglu_node() {
        // Hidden at the size floor, intermediate > hidden so the paired gate/up
        // node keeps the general scales_f16 entry (K <= N).
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let intermediate = hidden * 2;
        let mut graph = post_attention_swiglu_graph(hidden, intermediate);

        for pass in cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone) {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }

        // Norm is gone and gate/up are collapsed into one SwiGLU node.
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "the standalone norm must be folded away"
        );
        let swiglu = graph
            .nodes()
            .values()
            .find(|node| node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_some())
            .expect("a fused gate/up SwiGLU node must exist");

        let pre_out = value_id_by_name(&graph, "pre_out");
        let gamma = value_id_by_name(&graph, "gamma");
        // The SwiGLU node now carries the RMS prologue: activation is the
        // residual sum, gamma lands at slot 5 (after [x, W_gate, Sg, W_up, Su]),
        // and the prologue markers are set. A single reduction now serves both
        // projections.
        assert_eq!(
            swiglu.inputs()[0],
            Some(pre_out),
            "activation is the preceding residual sum"
        );
        assert_eq!(swiglu.inputs().len(), 6, "gamma appended at slot 5");
        assert_eq!(swiglu.inputs().get(5).copied().flatten(), Some(gamma));
        assert_eq!(
            swiglu
                .attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(
            swiglu
                .attr(MATMUL_NBITS_RMSNORM_EPSILON_ATTR)
                .and_then(Attribute::as_float),
            Some(9.999_999e-7)
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn gate_up_swiglu_node_stays_unfused_below_hidden_floor() {
        // The same fan-out-2 chain, one reduction chunk below the floor: the
        // SwiGLU node must keep the standalone norm (benefit is negative for a
        // tiny hidden even though a single fused reduction would serve both).
        let hidden = RMSNORM_FUSION_MIN_HIDDEN - RMSNORM_FUSION_WARP_HALF4_MULTIPLE;
        let intermediate = hidden * 2;
        let mut graph = post_attention_swiglu_graph(hidden, intermediate);

        for pass in cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone) {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }

        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "SkipSimplifiedLayerNormalization"),
            "below the floor the standalone norm must survive"
        );
        let swiglu = graph
            .nodes()
            .values()
            .find(|node| node.attr(GATE_UP_SWIGLU_FUSION_ATTR).is_some())
            .expect("the gate/up pair still fuses on its own");
        assert!(
            swiglu.attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR).is_none(),
            "the SwiGLU node must not carry an RMS prologue below the floor"
        );
    }

    #[test]
    fn folds_chained_blocks_sharing_residual_sum() {
        // Two chained decoder blocks: block 0's norm residual sum feeds block 1's
        // norm as its skip/residual. Both norms are independently fusable, and
        // applying block 0's fold rewires+GCs the shared sum value — so block 1's
        // fold must resolve its (now-redirected) residual instead of referencing
        // the deleted value. This is the graph shape that dangled before the
        // redirect map. Every value stays live and both norms fold.
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let following_n = hidden + 256;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        // The residual stream entering block 0.
        let res_in = value(&mut graph, "res_in", DataType::Float16, hidden);
        graph.add_input(res_in);

        let gamma0 = vec1d(&mut graph, "gamma0", DataType::Float16, hidden);
        let gamma1 = vec1d(&mut graph, "gamma1", DataType::Float16, hidden);
        for g in [gamma0, gamma1] {
            graph.set_initializer(
                g,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2])
                        .into(),
                ),
            );
        }

        // Block 0: preceding GEMV → SkipSLN(input, skip=res_in) → following GEMV.
        let x0 = value(&mut graph, "x0", DataType::Float16, hidden + 128);
        graph.add_input(x0);
        let pre0 = projection(&mut graph, "pre0", x0, hidden + 128, hidden);
        let norm0 = value(&mut graph, "norm0", DataType::Float16, hidden);
        let mean0 = graph.create_value(DataType::Float32, Vec::new());
        let inv0 = graph.create_value(DataType::Float32, Vec::new());
        let sum0 = value(&mut graph, "sum0", DataType::Float16, hidden);
        let mut skip0 = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(pre0), Some(res_in), Some(gamma0)],
            vec![norm0, mean0, inv0, sum0],
        );
        skip0.set_domain(MICROSOFT_DOMAIN);
        skip0
            .attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        graph.insert_node(skip0);
        let post0 = projection(&mut graph, "post0", norm0, hidden, following_n);
        graph.add_output(post0);

        // Block 1: preceding GEMV → SkipSLN(input, skip=sum0) → following GEMV.
        // Block 1's preceding consumes its own activation so block 0's normalized
        // output keeps fan-out 1; only the residual sum (sum0) is shared.
        let x1 = value(&mut graph, "x1", DataType::Float16, hidden + 128);
        graph.add_input(x1);
        let pre1 = projection(&mut graph, "pre1", x1, hidden + 128, hidden);
        let norm1 = value(&mut graph, "norm1", DataType::Float16, hidden);
        let mean1 = graph.create_value(DataType::Float32, Vec::new());
        let inv1 = graph.create_value(DataType::Float32, Vec::new());
        let sum1 = value(&mut graph, "sum1", DataType::Float16, hidden);
        let mut skip1 = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(pre1), Some(sum0), Some(gamma1)],
            vec![norm1, mean1, inv1, sum1],
        );
        skip1.set_domain(MICROSOFT_DOMAIN);
        skip1
            .attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        graph.insert_node(skip1);
        let post1 = projection(&mut graph, "post1", norm1, hidden, following_n);
        graph.add_output(post1);
        // Keep block 1's residual sum live via an Identity sink (not a graph
        // output, which the fusion intentionally refuses to fold).
        let sum1_sink = value(&mut graph, "sum1_sink", DataType::Float16, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(sum1)],
            vec![sum1_sink],
        ));
        graph.add_output(sum1_sink);

        CudaSkipRmsNormMatMulFusion::default()
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Both norms fold and the graph stays structurally valid.
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| node.op_type != "SkipSimplifiedLayerNormalization"),
            "both chained norms must fold"
        );
        assert!(
            graph.validate().is_ok(),
            "no dangling shared residual value"
        );

        // Block 1's preceding GEMV folds the *redirected* residual: sum0 became
        // block 0's preceding output (pre0_out), so pre1 must fold pre0_out.
        let pre0_out = value_id_by_name(&graph, "pre0_out");
        let pre1_out = value_id_by_name(&graph, "pre1_out");
        let pre1_node = node_producing(&graph, pre1_out);
        assert_eq!(
            pre1_node.inputs().get(5).copied().flatten(),
            Some(pre0_out),
            "block 1 folds the redirected residual (block 0's preceding output)"
        );
    }

    /// Build a `Cast(input) -> output` node and return the fresh output value.
    fn cast_node(
        graph: &mut Graph,
        name: &str,
        input: ValueId,
        to: DataType,
        width: usize,
    ) -> ValueId {
        let out = value(graph, name, to, width);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![out]);
        node.attributes
            .insert("to".into(), Attribute::Int(to as i64));
        graph.insert_node(node);
        out
    }

    /// A `SkipSimplifiedLayerNormalization` exported in fp32 with a `Cast` on
    /// every fp16 activation input and every fp32 result (the Phi-4-mini shape).
    /// The `gamma` weight stays fp32. Returns the graph plus the pre-cast fp16
    /// activation values and the fp32 gamma so tests can assert the rewiring.
    fn cast_wrapped_skip_norm_graph(hidden: usize) -> (Graph, ValueId, ValueId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let residual = value(&mut graph, "residual", DataType::Float16, hidden);
        let mm = value(&mut graph, "mm", DataType::Float16, hidden);
        graph.add_input(residual);
        graph.add_input(mm);
        let gamma = vec1d(&mut graph, "gamma", DataType::Float32, hidden);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
            ),
        );

        let in0 = cast_node(&mut graph, "in0", residual, DataType::Float32, hidden);
        let in1 = cast_node(&mut graph, "in1", mm, DataType::Float32, hidden);
        let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
        let sum_out = value(&mut graph, "sum_out", DataType::Float32, hidden);
        let mut skip = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(in0), Some(in1), Some(gamma)],
            vec![norm_out, sum_out],
        );
        skip.set_domain(MICROSOFT_DOMAIN);
        skip.attributes
            .insert("epsilon".into(), Attribute::Float(1e-5));
        graph.insert_node(skip);

        let normalized = cast_node(
            &mut graph,
            "normalized",
            norm_out,
            DataType::Float16,
            hidden,
        );
        let residual_out = cast_node(
            &mut graph,
            "residual_out",
            sum_out,
            DataType::Float16,
            hidden,
        );
        graph.add_output(normalized);
        graph.add_output(residual_out);
        (graph, residual, mm, gamma)
    }

    #[test]
    fn drops_casts_around_fp32_wrapped_skip_norm() {
        let hidden = 128;
        let (mut graph, residual, mm, gamma) = cast_wrapped_skip_norm_graph(hidden);

        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Every wrapping Cast is gone.
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            0,
            "all cast wrappers must be removed"
        );

        // The norm now reads its fp16 activations directly and keeps fp32 gamma.
        let skip = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
            .expect("norm node retained");
        assert_eq!(
            skip.inputs(),
            vec![Some(residual), Some(mm), Some(gamma)],
            "activation inputs rewired to fp16 sources; gamma untouched"
        );
        // Its consumed float outputs are retyped to fp16, matching the inputs.
        for out in skip.output_values() {
            assert_eq!(graph.value(out).dtype(), DataType::Float16);
        }
        // The fp32 gamma weight is preserved (kernel upcasts it internally).
        assert_eq!(graph.value(gamma).dtype(), DataType::Float32);
        // Graph outputs are now the norm's fp16 outputs.
        assert_eq!(graph.outputs().len(), 2);
        for &out in graph.outputs() {
            assert_eq!(graph.value(out).dtype(), DataType::Float16);
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn leaves_native_fp16_skip_norm_untouched() {
        // A norm already exported in fp16 (no cast wrappers, like Qwen2.5) must
        // be left byte-for-byte unchanged.
        let hidden = 128;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);
        let residual = value(&mut graph, "residual", DataType::Float16, hidden);
        let mm = value(&mut graph, "mm", DataType::Float16, hidden);
        graph.add_input(residual);
        graph.add_input(mm);
        let gamma = vec1d(&mut graph, "gamma", DataType::Float16, hidden);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![hidden], vec![0u8; hidden * 2]).into(),
            ),
        );
        let norm_out = value(&mut graph, "norm_out", DataType::Float16, hidden);
        let mut skip = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(residual), Some(mm), Some(gamma)],
            vec![norm_out],
        );
        skip.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(skip);
        graph.add_output(norm_out);

        let before = graph.nodes().len();
        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.nodes().len(), before, "no nodes added or removed");
        let skip = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
            .expect("norm retained");
        assert_eq!(skip.inputs(), vec![Some(residual), Some(mm), Some(gamma)]);
        assert_eq!(graph.value(norm_out).dtype(), DataType::Float16);
    }

    #[test]
    fn norm_cast_fold_fires_through_full_cuda_pass_list() {
        // End-to-end through the registered CUDA passes: the cast-drop pass runs
        // and removes every wrapper, leaving the norm in fp16-native form.
        let (mut graph, ..) = cast_wrapped_skip_norm_graph(128);
        for pass in cuda_optimization_passes(None, None, CudaRewriteTarget::Standalone) {
            pass.run(&mut graph, &PassContext::new()).unwrap();
        }
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            0,
            "cast wrappers must be gone after the full pass list"
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn leaves_cast_wrapped_norm_with_fp32_consumer_intact() {
        // A cast-wrapped norm whose fp32 result also feeds a genuine fp32
        // consumer (not a `Cast(-> fp16)`) is a real fp32 boundary: retyping the
        // output to fp16 would silently change that consumer's input dtype, so
        // the pass must leave the whole norm — casts and all — as exported.
        let hidden = 128;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let residual = value(&mut graph, "residual", DataType::Float16, hidden);
        let mm = value(&mut graph, "mm", DataType::Float16, hidden);
        graph.add_input(residual);
        graph.add_input(mm);
        let gamma = vec1d(&mut graph, "gamma", DataType::Float32, hidden);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
            ),
        );

        let in0 = cast_node(&mut graph, "in0", residual, DataType::Float32, hidden);
        let in1 = cast_node(&mut graph, "in1", mm, DataType::Float32, hidden);
        let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
        let mut skip = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(in0), Some(in1), Some(gamma)],
            vec![norm_out],
        );
        skip.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(skip);

        // Consumer A: the usual `Cast(-> fp16)` back to the residual stream.
        let normalized = cast_node(
            &mut graph,
            "normalized",
            norm_out,
            DataType::Float16,
            hidden,
        );
        graph.add_output(normalized);
        // Consumer B: a genuine fp32 sink — the boundary that blocks folding.
        let fp32_kept = value(&mut graph, "fp32_kept", DataType::Float32, hidden);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(norm_out)],
            vec![fp32_kept],
        ));
        graph.add_output(fp32_kept);

        let casts_before = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count();
        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Nothing folded: both input casts survive, the norm still reads them,
        // and its output stays fp32 for the fp32 consumer.
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            casts_before,
            "a fp32 boundary consumer must block the fold"
        );
        let skip = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "SkipSimplifiedLayerNormalization")
            .expect("norm retained");
        assert_eq!(skip.inputs(), vec![Some(in0), Some(in1), Some(gamma)]);
        assert_eq!(graph.value(norm_out).dtype(), DataType::Float32);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_norms_sharing_an_input_cast() {
        // Two norms consume the *same* fp16 -> fp32 input `Cast`. Folding the
        // first rewires it off the shared cast but must not delete that cast
        // while the second norm still consumes it; folding the second then
        // orphans and removes it. Both norms end up reading the pre-cast fp16
        // source and no `Cast` survives, with the graph structurally valid.
        let hidden = 128;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let x = value(&mut graph, "x", DataType::Float16, hidden);
        let res_a = value(&mut graph, "res_a", DataType::Float16, hidden);
        let res_b = value(&mut graph, "res_b", DataType::Float16, hidden);
        graph.add_input(x);
        graph.add_input(res_a);
        graph.add_input(res_b);

        let gamma_a = vec1d(&mut graph, "gamma_a", DataType::Float32, hidden);
        let gamma_b = vec1d(&mut graph, "gamma_b", DataType::Float32, hidden);
        for g in [gamma_a, gamma_b] {
            graph.set_initializer(
                g,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4])
                        .into(),
                ),
            );
        }

        // The single shared input cast, consumed by both norms' input slot 0.
        let shared = cast_node(&mut graph, "shared", x, DataType::Float32, hidden);
        let skip_a_in = cast_node(&mut graph, "skip_a_in", res_a, DataType::Float32, hidden);
        let skip_b_in = cast_node(&mut graph, "skip_b_in", res_b, DataType::Float32, hidden);

        let norm_a = value(&mut graph, "norm_a", DataType::Float32, hidden);
        let mut skip_a = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(shared), Some(skip_a_in), Some(gamma_a)],
            vec![norm_a],
        );
        skip_a.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(skip_a);

        let norm_b = value(&mut graph, "norm_b", DataType::Float32, hidden);
        let mut skip_b = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(shared), Some(skip_b_in), Some(gamma_b)],
            vec![norm_b],
        );
        skip_b.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(skip_b);

        let out_a = cast_node(&mut graph, "out_a", norm_a, DataType::Float16, hidden);
        let out_b = cast_node(&mut graph, "out_b", norm_b, DataType::Float16, hidden);
        graph.add_output(out_a);
        graph.add_output(out_b);

        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Both norms fold: every Cast (shared input, per-norm inputs, outputs)
        // is gone and each norm now reads the pre-cast fp16 sources directly.
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            0,
            "the shared input cast and all wrappers must be removed once unused"
        );
        let norms: Vec<_> = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "SkipSimplifiedLayerNormalization")
            .collect();
        assert_eq!(norms.len(), 2, "both norms retained");
        for norm in norms {
            assert_eq!(
                norm.inputs()[0],
                Some(x),
                "both norms read the shared pre-cast fp16 source"
            );
        }
        assert_eq!(graph.value(norm_a).dtype(), DataType::Float16);
        assert_eq!(graph.value(norm_b).dtype(), DataType::Float16);
        assert!(graph.validate().is_ok());
    }

    /// A bf16 `RMSNormalization` exported in fp32 with a `Cast(bf16 -> f32)` on
    /// its activation input and a `Cast(f32 -> bf16)` on its result — the
    /// Muse-Glimmer shape. The `scale` weight stays fp32 (in the real model it is
    /// a constant `Cast(weight_bf16 -> f32) + 1` expression; here we model it as a
    /// plain fp32 initializer, since the pass only touches activation index 0).
    fn cast_wrapped_rms_norm_graph_bf16(hidden: usize) -> (Graph, ValueId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);

        let x_bf16 = value(&mut graph, "x_bf16", DataType::BFloat16, hidden);
        graph.add_input(x_bf16);
        let scale = vec1d(&mut graph, "scale", DataType::Float32, hidden);
        graph.set_initializer(
            scale,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
            ),
        );

        let x_f32 = cast_node(&mut graph, "x_f32", x_bf16, DataType::Float32, hidden);
        let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x_f32), Some(scale)],
            vec![norm_out],
        );
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        graph.insert_node(rms);

        let normalized = cast_node(
            &mut graph,
            "normalized",
            norm_out,
            DataType::BFloat16,
            hidden,
        );
        graph.add_output(normalized);
        (graph, x_bf16, scale)
    }

    #[test]
    fn drops_casts_around_fp32_wrapped_bf16_rms_norm() {
        let hidden = 128;
        let (mut graph, x_bf16, scale) = cast_wrapped_rms_norm_graph_bf16(hidden);

        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        // Every wrapping Cast is gone.
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            0,
            "all bf16 cast wrappers must be removed"
        );

        // The narrowed `RMSNormalization` is rewritten to the identical-arithmetic
        // `SimplifiedLayerNormalization` (whose output follows `X`, not the scale),
        // so re-running shape inference keeps the bf16 output instead of clobbering
        // it back to the f32 scale dtype.
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "RMSNormalization"),
            "narrowed RMSNormalization must be converted to SimplifiedLayerNormalization"
        );
        let rms = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "SimplifiedLayerNormalization")
            .expect("converted norm node retained");
        assert_eq!(
            rms.domain(),
            "",
            "converted norm stays in the ai.onnx domain"
        );
        assert_eq!(
            rms.inputs(),
            vec![Some(x_bf16), Some(scale)],
            "activation input rewired to bf16 source; scale untouched"
        );
        // Its consumed float output is retyped to bf16, matching the input.
        assert_eq!(
            graph.value(rms.outputs()[0].unwrap()).dtype(),
            DataType::BFloat16
        );
        // The fp32 scale weight is preserved (kernel upcasts activation, applies
        // fp32 scale).
        assert_eq!(graph.value(scale).dtype(), DataType::Float32);
        // Graph output is now the norm's bf16 output.
        assert_eq!(graph.outputs().len(), 1);
        assert_eq!(graph.value(graph.outputs()[0]).dtype(), DataType::BFloat16);
        assert!(graph.validate().is_ok());

        // Re-running shape inference (as the session does after optimization) must
        // preserve the bf16 output — the whole point of the op conversion.
        let registry = nxrt_shape_inference::InferenceRegistry::default_registry();
        let opsets = graph.opset_imports().clone();
        registry
            .infer_graph(
                &mut graph,
                &opsets,
                nxrt_shape_inference::MergePolicy::Permissive,
            )
            .unwrap();
        let rms_out = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "SimplifiedLayerNormalization")
            .expect("converted norm retained after inference")
            .outputs()[0]
            .unwrap();
        assert_eq!(
            graph.value(rms_out).dtype(),
            DataType::BFloat16,
            "re-inference must keep the narrow (bf16) output, not the f32 scale dtype"
        );
    }

    #[test]
    fn preserves_casts_around_alternate_stash_rms_norm() {
        let hidden = 128;
        let (mut graph, _, _) = cast_wrapped_rms_norm_graph_bf16(hidden);
        let mut rms = graph
            .nodes_mut()
            .find(|node| node.op_type == "RMSNormalization")
            .expect("RMSNormalization node exists");
        rms.attributes_mut()
            .insert("stash_type".into(), Attribute::Int(16));

        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Cast")
                .count(),
            2,
            "removing casts would change BFLOAT16 stage-one arithmetic"
        );
        assert!(
            graph
                .nodes()
                .values()
                .any(|node| node.op_type == "RMSNormalization"),
            "alternate-stash RMSNormalization must not be rewritten to the default-stash synonym"
        );
    }

    #[test]
    fn leaves_native_bf16_rms_norm_untouched() {
        // A bf16 `RMSNormalization` already exported without cast wrappers must
        // be left byte-for-byte unchanged.
        let hidden = 128;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = value(&mut graph, "x", DataType::BFloat16, hidden);
        graph.add_input(x);
        let scale = vec1d(&mut graph, "scale", DataType::BFloat16, hidden);
        graph.set_initializer(
            scale,
            WeightRef::Inline(
                TensorData::from_raw(DataType::BFloat16, vec![hidden], vec![0u8; hidden * 2])
                    .into(),
            ),
        );
        let norm_out = value(&mut graph, "norm_out", DataType::BFloat16, hidden);
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![norm_out],
        );
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        graph.insert_node(rms);
        graph.add_output(norm_out);

        let before = graph.nodes().len();
        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.nodes().len(), before, "no nodes added or removed");
        let rms = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "RMSNormalization")
            .expect("norm retained");
        assert_eq!(rms.inputs(), vec![Some(x), Some(scale)]);
        assert_eq!(graph.value(norm_out).dtype(), DataType::BFloat16);
    }

    #[test]
    fn leaves_mixed_narrow_dtype_norm_untouched() {
        // A norm whose two activation inputs are cast from *different* narrow
        // dtypes (one fp16, one bf16) is malformed for a single-dtype fold and
        // must be left exactly as exported.
        let hidden = 128;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let a = value(&mut graph, "a", DataType::Float16, hidden);
        let b = value(&mut graph, "b", DataType::BFloat16, hidden);
        graph.add_input(a);
        graph.add_input(b);
        let gamma = vec1d(&mut graph, "gamma", DataType::Float32, hidden);
        graph.set_initializer(
            gamma,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![hidden], vec![0u8; hidden * 4]).into(),
            ),
        );

        let in0 = cast_node(&mut graph, "in0", a, DataType::Float32, hidden);
        let in1 = cast_node(&mut graph, "in1", b, DataType::Float32, hidden);
        let norm_out = value(&mut graph, "norm_out", DataType::Float32, hidden);
        let mut skip = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            vec![Some(in0), Some(in1), Some(gamma)],
            vec![norm_out],
        );
        skip.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(skip);
        let normalized = cast_node(
            &mut graph,
            "normalized",
            norm_out,
            DataType::Float16,
            hidden,
        );
        graph.add_output(normalized);

        let casts_before = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cast")
            .count();
        CudaDropNormalizationCasts
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Cast")
                .count(),
            casts_before,
            "a mixed fp16/bf16 activation norm must not be folded"
        );
        assert_eq!(graph.value(norm_out).dtype(), DataType::Float32);
        assert!(graph.validate().is_ok());
    }

    // ---- CudaOnDeviceConstantSelect ----------------------------------------

    fn fp16_bytes(rows: usize, cols: usize, fill: u16) -> Vec<u8> {
        (0..rows * cols).flat_map(|_| fill.to_le_bytes()).collect()
    }

    const THEN_COS_SENTINEL: u16 = 0x3C00; // 1.0
    const THEN_SIN_SENTINEL: u16 = 0x4000; // 2.0
    const ELSE_COS_SENTINEL: u16 = 0x4200; // 3.0
    const ELSE_SIN_SENTINEL: u16 = 0x4400; // 4.0

    fn constant_branch(outputs: &[(&str, DataType, Vec<usize>, Vec<u8>)]) -> Graph {
        let mut branch = Graph::new();
        for (name, dtype, dims, bytes) in outputs {
            let out = branch.create_named_value(
                *name,
                *dtype,
                dims.iter().map(|&d| Dim::Static(d)).collect::<Vec<_>>(),
            );
            branch.add_output(out);
            let mut node = Node::new(NodeId(0), "Constant", vec![], vec![out]);
            node.attributes.insert(
                "value".into(),
                Attribute::Tensor(TensorData::from_raw(*dtype, dims.clone(), bytes.clone())),
            );
            branch.insert_node(node);
        }
        branch
    }

    /// Build `Greater(seq_len, threshold) → If → (cos, sin)` with pure-constant
    /// branches. `cond_from_greater` toggles whether the predicate is produced by
    /// a `Greater` (with a scalar-int threshold initializer) or is a plain bool
    /// graph input (exercising the equal-shape path that needs no threshold tie).
    fn longrope_if_graph(
        then_dims: Vec<usize>,
        else_dims: Vec<usize>,
        threshold: i64,
        cond_from_greater: bool,
    ) -> (Graph, ValueId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);

        let cond = if cond_from_greater {
            let seq = graph.create_named_value("seq_len", DataType::Int64, Vec::new());
            graph.add_input(seq);
            let thr = graph.create_named_value("threshold", DataType::Int64, Vec::new());
            graph.set_initializer(
                thr,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Int64,
                        Vec::new(),
                        threshold.to_le_bytes().to_vec(),
                    )
                    .into(),
                ),
            );
            let cond = graph.create_named_value("cond", DataType::Bool, Vec::new());
            graph.insert_node(Node::new(
                NodeId(0),
                "Greater",
                vec![Some(seq), Some(thr)],
                vec![cond],
            ));
            cond
        } else {
            let cond = graph.create_named_value("cond", DataType::Bool, Vec::new());
            graph.add_input(cond);
            cond
        };

        let cos = graph.create_named_value(
            "cos_cache",
            DataType::Float16,
            then_dims
                .iter()
                .map(|&d| Dim::Static(d))
                .collect::<Vec<_>>(),
        );
        let sin = graph.create_named_value(
            "sin_cache",
            DataType::Float16,
            then_dims
                .iter()
                .map(|&d| Dim::Static(d))
                .collect::<Vec<_>>(),
        );
        let if_node =
            graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![cos, sin]));
        graph.add_output(cos);
        graph.add_output(sin);

        let then_cos = fp16_bytes(then_dims[0], then_dims[1], THEN_COS_SENTINEL);
        let then_sin = fp16_bytes(then_dims[0], then_dims[1], THEN_SIN_SENTINEL);
        let else_cos = fp16_bytes(else_dims[0], else_dims[1], ELSE_COS_SENTINEL);
        let else_sin = fp16_bytes(else_dims[0], else_dims[1], ELSE_SIN_SENTINEL);
        graph.set_subgraph(
            if_node,
            "then_branch",
            constant_branch(&[
                ("cos_large", DataType::Float16, then_dims.clone(), then_cos),
                ("sin_large", DataType::Float16, then_dims.clone(), then_sin),
            ]),
        );
        graph.set_subgraph(
            if_node,
            "else_branch",
            constant_branch(&[
                ("cos_small", DataType::Float16, else_dims.clone(), else_cos),
                ("sin_small", DataType::Float16, else_dims.clone(), else_sin),
            ]),
        );
        (graph, cos, sin)
    }

    fn where_nodes(graph: &Graph) -> Vec<NodeId> {
        graph
            .nodes()
            .iter()
            .filter_map(|(id, n)| (n.op_type == "Where").then_some(id))
            .collect()
    }

    #[test]
    fn lowers_differing_shape_longrope_if_to_padded_where() {
        // then (predicate-true / long) = [4,2], else (false / short) = [2,2],
        // threshold = 2 == short leading dim.
        let (mut graph, cos, sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 2, true);
        CudaOnDeviceConstantSelect
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph.nodes().values().all(|n| n.op_type != "If"),
            "the host If must be gone"
        );
        assert!(graph.subgraphs().is_empty(), "If subgraphs must be removed");
        let wheres = where_nodes(&graph);
        assert_eq!(wheres.len(), 2, "one Where per If output");

        // Both cache outputs now have the long shape and are Where-produced.
        assert_eq!(graph.value(cos).shape(), static_shape([4, 2]));
        assert_eq!(graph.value(sin).shape(), static_shape([4, 2]));

        for &w in &wheres {
            let node = graph.node(w);
            // cond wired to input 0; x/y are constant initializers.
            let x = node.inputs()[1].unwrap();
            let y = node.inputs()[2].unwrap();
            let x_bytes = match graph.initializers().get(&x).unwrap() {
                WeightRef::Inline(t) => &t.data,
                _ => panic!("x must be inline"),
            };
            let y_bytes = match graph.initializers().get(&y).unwrap() {
                WeightRef::Inline(t) => &t.data,
                _ => panic!("y must be inline"),
            };
            let (then_sentinel, else_sentinel) = match node.outputs()[0] {
                Some(output) if output == cos => (THEN_COS_SENTINEL, ELSE_COS_SENTINEL),
                Some(output) if output == sin => (THEN_SIN_SENTINEL, ELSE_SIN_SENTINEL),
                output => panic!("unexpected Where output {output:?}"),
            };
            assert_eq!(
                x_bytes.len(),
                4 * 2 * 2,
                "then const is the full long table"
            );
            assert_eq!(
                y_bytes.len(),
                4 * 2 * 2,
                "else const padded to the long shape"
            );
            assert_eq!(
                x_bytes.as_slice(),
                fp16_bytes(4, 2, then_sentinel).as_slice(),
                "x must carry the predicate-true branch values"
            );
            // First 2 rows preserved from the short table; the appended 2 rows are
            // zeros (provably never indexed when the predicate is false).
            assert_eq!(
                &y_bytes[..2 * 2 * 2],
                fp16_bytes(2, 2, else_sentinel),
                "y must carry the predicate-false branch values"
            );
            assert!(
                y_bytes[2 * 2 * 2..].iter().all(|&b| b == 0),
                "appended rows are zero padding"
            );
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn lowers_equal_shape_if_without_threshold() {
        // Equal-shaped branches: no Greater / threshold tie required.
        let (mut graph, _cos, _sin) = longrope_if_graph(vec![3, 2], vec![3, 2], 0, false);
        CudaOnDeviceConstantSelect
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.nodes().values().all(|n| n.op_type != "If"));
        let wheres = where_nodes(&graph);
        assert_eq!(wheres.len(), 2);
        for &w in &wheres {
            let node = graph.node(w);
            let y = node.inputs()[2].unwrap();
            let y_bytes = match graph.initializers().get(&y).unwrap() {
                WeightRef::Inline(t) => &t.data,
                _ => panic!(),
            };
            assert_eq!(y_bytes.len(), 3 * 2 * 2, "no padding for equal shapes");
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn skips_if_with_non_constant_branch() {
        let (mut graph, _cos, _sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 2, true);
        // Corrupt the then branch: replace one Constant with an Add so the branch
        // is no longer a pure constant selection.
        let key = (
            graph
                .nodes()
                .iter()
                .find_map(|(id, n)| (n.op_type == "If").then_some(id))
                .unwrap(),
            "then_branch".into(),
        );
        let branch = graph.subgraph_mut(key.0, &key.1).unwrap();
        let victim = branch
            .nodes()
            .iter()
            .find_map(|(id, n)| (n.op_type == "Constant").then_some(id))
            .unwrap();
        branch.node_mut(victim).set_op_type("Add");

        CudaOnDeviceConstantSelect
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(
            graph.nodes().values().any(|n| n.op_type == "If"),
            "a non-constant branch must not be rewritten"
        );
        assert!(where_nodes(&graph).is_empty());
    }

    #[test]
    fn skips_padded_if_when_threshold_mismatches_short_table() {
        // else leading dim (2) != threshold (3): padded rows are not provably
        // unread, so the rewrite must not fire.
        let (mut graph, _cos, _sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 3, true);
        CudaOnDeviceConstantSelect
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.nodes().values().any(|n| n.op_type == "If"));
        assert!(where_nodes(&graph).is_empty());
    }

    #[test]
    fn skips_padded_if_without_greater_predicate() {
        // Differing shapes but the predicate is a plain bool input (no threshold
        // tie available): must not rewrite.
        let (mut graph, _cos, _sin) = longrope_if_graph(vec![4, 2], vec![2, 2], 2, false);
        CudaOnDeviceConstantSelect
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.nodes().values().any(|n| n.op_type == "If"));
        assert!(where_nodes(&graph).is_empty());
    }

    #[test]
    fn skips_if_when_true_branch_is_smaller() {
        // then (predicate-true) smaller than else: selecting the padded true
        // branch on a long sequence could read appended rows — must not rewrite.
        let (mut graph, _cos, _sin) = longrope_if_graph(vec![2, 2], vec![4, 2], 2, true);
        CudaOnDeviceConstantSelect
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.nodes().values().any(|n| n.op_type == "If"));
        assert!(where_nodes(&graph).is_empty());
    }

    // === QKV projection fusion ===

    struct QkvGraph {
        graph: Graph,
        q_weight: ValueId,
        k_weight: ValueId,
        v_weight: ValueId,
        q_out: ValueId,
        k_out: ValueId,
        v_out: ValueId,
    }

    /// Build one `q_proj`/`k_proj`/`v_proj` → (Reshape, Reshape, direct) → GQA
    /// block over a shared activation, with block-32 4-bit weights. Each
    /// projection's weight/scale/zero-point bytes are filled with a distinct
    /// constant so concatenation order is checkable.
    fn qkv_graph(k: usize, nq: usize, nk: usize, nv: usize, with_zp: bool) -> QkvGraph {
        assert!(k.is_multiple_of(32));
        let n_blocks = k / 32;
        let blob = 16; // 32 * 4 / 8
        let dt = DataType::BFloat16;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let x = graph.create_named_value("x", dt, vec![Dim::Static(1), Dim::Static(k)]);
        graph.add_input(x);

        let make_proj = |graph: &mut Graph, tag: &str, n: usize, fill: u8| -> (ValueId, ValueId) {
            let w = graph.create_named_value(
                format!("{tag}.weight"),
                DataType::Uint8,
                vec![Dim::Static(n), Dim::Static(n_blocks), Dim::Static(blob)],
            );
            graph.set_initializer(
                w,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Uint8,
                        vec![n, n_blocks, blob],
                        vec![fill; n * n_blocks * blob],
                    )
                    .into(),
                ),
            );
            let s = graph.create_named_value(
                format!("{tag}.scales"),
                dt,
                vec![Dim::Static(n * n_blocks)],
            );
            graph.set_initializer(
                s,
                WeightRef::Inline(
                    TensorData::from_raw(
                        dt,
                        vec![n * n_blocks],
                        vec![fill.wrapping_add(1); n * n_blocks * 2],
                    )
                    .into(),
                ),
            );
            let mut inputs = vec![Some(x), Some(w), Some(s)];
            if with_zp {
                let zp_bytes = n * n_blocks / 2;
                let z = graph.create_named_value(
                    format!("{tag}.zp"),
                    DataType::Uint8,
                    vec![Dim::Static(zp_bytes)],
                );
                graph.set_initializer(
                    z,
                    WeightRef::Inline(
                        TensorData::from_raw(
                            DataType::Uint8,
                            vec![zp_bytes],
                            vec![fill.wrapping_add(2); zp_bytes],
                        )
                        .into(),
                    ),
                );
                inputs.push(Some(z));
            }
            let out = graph.create_named_value(
                format!("{tag}.out"),
                dt,
                vec![Dim::Static(1), Dim::Static(n)],
            );
            let mut mm = Node::new(NodeId(0), "MatMulNBits", inputs, vec![out]);
            mm.set_domain(MICROSOFT_DOMAIN);
            mm.attributes.insert("K".into(), Attribute::Int(k as i64));
            mm.attributes.insert("N".into(), Attribute::Int(n as i64));
            mm.attributes
                .insert("block_size".into(), Attribute::Int(32));
            mm.attributes.insert("bits".into(), Attribute::Int(4));
            graph.insert_node(mm);
            (w, out)
        };

        let (q_weight, q_out) = make_proj(&mut graph, "q", nq, 0x11);
        let (k_weight, k_out) = make_proj(&mut graph, "k", nk, 0x22);
        let (v_weight, v_out) = make_proj(&mut graph, "v", nv, 0x33);

        // Q and K flow through a Reshape before attention; V feeds it directly.
        let q_res = graph.create_named_value("q_res", dt, vec![Dim::Static(1), Dim::Static(nq)]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(q_out)],
            vec![q_res],
        ));
        let k_res = graph.create_named_value("k_res", dt, vec![Dim::Static(1), Dim::Static(nk)]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(k_out)],
            vec![k_res],
        ));

        let attn = graph.create_named_value("attn", dt, vec![Dim::Static(1), Dim::Static(nq)]);
        graph.add_output(attn);
        let mut gqa = Node::new(
            NodeId(0),
            "GroupQueryAttention",
            vec![Some(q_res), Some(k_res), Some(v_out)],
            vec![attn],
        );
        gqa.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(gqa);

        QkvGraph {
            graph,
            q_weight,
            k_weight,
            v_weight,
            q_out,
            k_out,
            v_out,
        }
    }

    fn inline_bytes(graph: &Graph, value: ValueId) -> &[u8] {
        match graph.initializers().get(&value).unwrap() {
            WeightRef::Inline(t) => &t.data,
            WeightRef::External { .. } | WeightRef::Unresolved { .. } => panic!("expected inline"),
        }
    }

    #[test]
    fn fuses_qkv_projections_into_one_matmul_and_split() {
        let mut g = qkv_graph(64, 8, 4, 4, true);
        let (q_out, k_out, v_out) = (g.q_out, g.k_out, g.v_out);
        CudaQkvProjectionFusion
            .fuse_all(&mut g.graph, &PassContext::new())
            .unwrap();

        let matmuls: Vec<_> = g
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "MatMulNBits")
            .collect();
        assert_eq!(matmuls.len(), 1, "three projections collapse to one GEMV");
        let fused = matmuls[0];
        assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(16));
        assert_eq!(fused.attr("K").and_then(Attribute::as_int), Some(64));
        assert_eq!(
            fused.input_values().count(),
            4,
            "activation+weight+scales+zp"
        );

        let splits: Vec<_> = g
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Split")
            .collect();
        assert_eq!(splits.len(), 1);
        let split = splits[0];
        assert_eq!(
            split.attr("split").and_then(Attribute::as_ints),
            Some([8i64, 4, 4].as_slice())
        );
        assert_eq!(split.attr("axis").and_then(Attribute::as_int), Some(1));
        // Split re-attaches the original consumer edges.
        assert_eq!(split.outputs(), vec![Some(q_out), Some(k_out), Some(v_out)]);

        // Fused weight bytes are the byte concatenation of Q||K||V weights.
        let fused_weight = fused.inputs()[1].unwrap();
        let bytes = inline_bytes(&g.graph, fused_weight);
        let n_blocks = 2usize;
        let blob = 16usize;
        assert_eq!(bytes.len(), 16 * n_blocks * blob);
        assert!(bytes[..8 * n_blocks * blob].iter().all(|&b| b == 0x11));
        assert!(
            bytes[8 * n_blocks * blob..12 * n_blocks * blob]
                .iter()
                .all(|&b| b == 0x22)
        );
        assert!(bytes[12 * n_blocks * blob..].iter().all(|&b| b == 0x33));

        // The original per-projection weight initializers are retired.
        for old in [g.q_weight, g.k_weight, g.v_weight] {
            assert!(!g.graph.initializers().contains_key(&old));
        }

        g.graph.validate().unwrap();
    }

    #[test]
    fn fuses_symmetric_qkv_without_zero_points() {
        let mut g = qkv_graph(32, 6, 2, 2, false);
        CudaQkvProjectionFusion
            .fuse_all(&mut g.graph, &PassContext::new())
            .unwrap();
        let fused = g
            .graph
            .nodes()
            .values()
            .find(|n| n.op_type == "MatMulNBits")
            .unwrap();
        assert_eq!(fused.attr("N").and_then(Attribute::as_int), Some(10));
        assert_eq!(fused.input_values().count(), 3, "no zero-point slot");
        g.graph.validate().unwrap();
    }

    #[test]
    fn does_not_fuse_when_activations_differ() {
        let mut g = qkv_graph(64, 8, 4, 4, true);
        // Repoint K's projection at a different activation.
        let other = g.graph.create_named_value(
            "other",
            DataType::BFloat16,
            vec![Dim::Static(1), Dim::Static(64)],
        );
        g.graph.add_input(other);
        let k_mm = g.graph.value(g.k_out).producer().unwrap();
        g.graph.replace_input(k_mm, 0, Some(other));

        CudaQkvProjectionFusion
            .fuse_all(&mut g.graph, &PassContext::new())
            .unwrap();
        let matmuls = g
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "MatMulNBits")
            .count();
        assert_eq!(matmuls, 3, "mismatched activation leaves projections split");
    }

    #[test]
    fn qkv_fusion_is_opt_in_and_disabled_by_default() {
        // The pass must not fire unless the opt-in env flag is set, so the
        // default release binary keeps the three separate GEMVs (no regression).
        // Holds the env lock for the whole body and toggles the flag through the
        // guard, which restores the prior value on drop.
        let mut env = EnvVarGuard::acquire();
        let mut g = qkv_graph(64, 8, 4, 4, true);
        env.unset(QKV_FUSION_ENABLE_ENV);
        CudaQkvProjectionFusion
            .run(&mut g.graph, &PassContext::new())
            .unwrap();
        let unfused = g
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "MatMulNBits")
            .count();
        assert_eq!(
            unfused, 3,
            "default (flag unset) leaves projections unfused"
        );

        // With the flag set, `run` performs the fusion.
        env.set(QKV_FUSION_ENABLE_ENV, "1");
        let result = CudaQkvProjectionFusion.run(&mut g.graph, &PassContext::new());
        result.unwrap();
        let fused = g
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "MatMulNBits")
            .count();
        assert_eq!(fused, 1, "opt-in flag enables the fusion");
    }

    /// `x -> Cast(f32->f32) -> y -> Relu -> out`: the identity cast is removed
    /// and `Relu` is rewired directly onto `x`, leaving a byte-identical graph.
    #[test]
    fn drops_identity_cast_and_rewires_consumer() {
        // Default-reader of the identity-cast disable flag; serialise against the
        // opt-out test that sets it.
        let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let x = value(&mut g, "x", DataType::Float32, 4);
        g.add_input(x);
        let y = cast_node(&mut g, "y", x, DataType::Float32, 4);
        let out = value(&mut g, "out", DataType::Float32, 4);
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![out]));
        g.add_output(out);

        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Cast").count(),
            1
        );
        CudaDropIdentityCast
            .run(&mut g, &PassContext::new())
            .unwrap();

        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Cast").count(),
            0,
            "identity cast removed"
        );
        let relu = g.nodes().values().find(|n| n.op_type == "Relu").unwrap();
        assert!(
            relu.input_values().any(|v| v == x),
            "consumer rewired onto the pre-cast value"
        );
        assert!(g.validate().is_ok());
    }

    /// A genuine dtype change (`f32 -> f16`) is a real conversion, not an
    /// identity, so the pass must leave it untouched.
    #[test]
    fn keeps_narrowing_cast() {
        // Default-reader of the identity-cast disable flag; serialise against the
        // opt-out test that sets it.
        let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let x = value(&mut g, "x", DataType::Float32, 4);
        g.add_input(x);
        let y = cast_node(&mut g, "y", x, DataType::Float16, 4);
        g.add_output(y);

        CudaDropIdentityCast
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Cast").count(),
            1,
            "narrowing cast preserved"
        );
    }

    /// An identity cast that feeds a graph output slot is preserved so the
    /// runtime's output binding (by value id) is never disturbed.
    #[test]
    fn keeps_identity_cast_feeding_graph_output() {
        // Default-reader of the identity-cast disable flag; serialise against the
        // opt-out test that sets it.
        let _env = EnvVarGuard::without_var(IDENTITY_CAST_FOLD_DISABLE_ENV);
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let x = value(&mut g, "x", DataType::Float32, 4);
        g.add_input(x);
        let y = cast_node(&mut g, "y", x, DataType::Float32, 4);
        g.add_output(y);

        CudaDropIdentityCast
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Cast").count(),
            1,
            "graph-output cast preserved"
        );
    }

    /// The opt-out env restores the exported identity casts for A/B / rollback.
    #[test]
    fn opt_out_env_preserves_identity_cast() {
        let _env = EnvVarGuard::with_var(IDENTITY_CAST_FOLD_DISABLE_ENV, "1");
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let x = value(&mut g, "x", DataType::Float32, 4);
        g.add_input(x);
        let y = cast_node(&mut g, "y", x, DataType::Float32, 4);
        let out = value(&mut g, "out", DataType::Float32, 4);
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![out]));
        g.add_output(out);

        let result = CudaDropIdentityCast.run(&mut g, &PassContext::new());
        result.unwrap();
        assert_eq!(
            g.nodes().values().filter(|n| n.op_type == "Cast").count(),
            1,
            "opt-out preserves the identity cast"
        );
    }

    /// Build a single gated-delta `LinearAttention` (`com.microsoft`) fed by its
    /// exported standalone gate chains:
    /// * beta: `Sigmoid(raw) → LA.input[5]`
    /// * decay: `Add(a, dt_bias) → Softplus → Mul(neg_exp_A, ·) → [Cast] → LA.input[4]`
    ///
    /// `trailing_cast` toggles the optional identity `Cast` between the decay
    /// `Mul` and the kernel (present on the fp32 text export).
    fn gated_delta_la_graph(heads: usize, trailing_cast: bool) -> Graph {
        gated_delta_la_graph_ext(heads, trailing_cast, false)
    }

    /// `neg_exp_from_a_log`: when true the decay coefficient is the exported
    /// `Neg(Exp(A_log))` constant chain (A_log the initializer) instead of a
    /// ready `neg_exp_A` initializer, exercising the inline constant-chain fold.
    fn gated_delta_la_graph_ext(
        heads: usize,
        trailing_cast: bool,
        neg_exp_from_a_log: bool,
    ) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let q = value(&mut graph, "q", DataType::Float32, heads);
        let k = value(&mut graph, "k", DataType::Float32, heads);
        let v = value(&mut graph, "v", DataType::Float32, heads);
        let past = value(&mut graph, "past", DataType::Float32, heads);
        let a = value(&mut graph, "a", DataType::Float32, heads);
        let raw = value(&mut graph, "raw", DataType::Float32, heads);
        for input in [q, k, v, past, a, raw] {
            graph.add_input(input);
        }

        // dt_bias is always a graph initializer. The decay coefficient is either
        // a ready `neg_exp_A` initializer, or `A_log` (initializer) feeding an
        // `Exp → Neg` chain that produces the `neg_exp_A` value.
        let dt_bias = vec1d(&mut graph, "dt_bias", DataType::Float32, heads);
        let coeff_init_name = if neg_exp_from_a_log {
            "A_log"
        } else {
            "neg_exp_A"
        };
        let coeff_init = vec1d(&mut graph, coeff_init_name, DataType::Float32, heads);
        for init in [dt_bias, coeff_init] {
            graph.set_initializer(
                init,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float32,
                        vec![heads],
                        vec![0u8; heads * DataType::Float32.byte_size()],
                    )
                    .into(),
                ),
            );
        }
        let neg_exp_a = if neg_exp_from_a_log {
            let exp_out = value(&mut graph, "exp_out", DataType::Float32, heads);
            graph.insert_node(Node::new(
                NodeId(0),
                "Exp",
                vec![Some(coeff_init)],
                vec![exp_out],
            ));
            let neg_out = value(&mut graph, "neg_exp_A", DataType::Float32, heads);
            graph.insert_node(Node::new(
                NodeId(0),
                "Neg",
                vec![Some(exp_out)],
                vec![neg_out],
            ));
            neg_out
        } else {
            coeff_init
        };

        // decay chain.
        let add_out = value(&mut graph, "add_out", DataType::Float32, heads);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(dt_bias)],
            vec![add_out],
        ));
        let sp_out = value(&mut graph, "sp_out", DataType::Float32, heads);
        graph.insert_node(Node::new(
            NodeId(0),
            "Softplus",
            vec![Some(add_out)],
            vec![sp_out],
        ));
        let mul_out = value(&mut graph, "mul_out", DataType::Float32, heads);
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(neg_exp_a), Some(sp_out)],
            vec![mul_out],
        ));
        let decay = if trailing_cast {
            let cast_out = value(&mut graph, "decay", DataType::Float32, heads);
            let mut cast = Node::new(NodeId(0), "Cast", vec![Some(mul_out)], vec![cast_out]);
            cast.attributes.insert(
                "to".into(),
                Attribute::Int(DataType::Float32.to_onnx() as i64),
            );
            graph.insert_node(cast);
            cast_out
        } else {
            mul_out
        };

        // beta chain.
        let beta = value(&mut graph, "beta", DataType::Float32, heads);
        graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(raw)], vec![beta]));

        let out = value(&mut graph, "out", DataType::Float32, heads);
        let present = value(&mut graph, "present", DataType::Float32, heads);
        let mut la = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![
                Some(q),
                Some(k),
                Some(v),
                Some(past),
                Some(decay),
                Some(beta),
            ],
            vec![out, present],
        );
        la.set_domain(MICROSOFT_DOMAIN);
        graph.insert_node(la);
        graph.add_output(out);
        graph.add_output(present);
        graph
    }

    #[test]
    fn folds_beta_sigmoid_and_decay_softplus_into_linear_attention() {
        // Depends on the gating fusion being enabled by default, so serialise
        // against `opt_out_env_preserves_exported_gate_chains`, which disables it.
        let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
        for trailing_cast in [false, true] {
            let mut graph = gated_delta_la_graph(4, trailing_cast);
            let a = value_id_by_name(&graph, "a");
            let raw = value_id_by_name(&graph, "raw");
            let dt_bias = value_id_by_name(&graph, "dt_bias");
            let neg_exp_a = value_id_by_name(&graph, "neg_exp_A");

            CudaLinearAttentionGatingFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();

            // Every folded elementwise node is gone.
            for op in ["Sigmoid", "Softplus", "Add", "Mul", "Cast"] {
                assert!(
                    graph.nodes().values().all(|n| n.op_type != op),
                    "{op} must be folded away (trailing_cast={trailing_cast})"
                );
            }

            let la = graph
                .nodes()
                .values()
                .find(|n| n.op_type == "LinearAttention")
                .unwrap();
            assert_eq!(
                la.attr(FUSE_BETA_SIGMOID_ATTR).and_then(Attribute::as_int),
                Some(1)
            );
            assert_eq!(
                la.attr(FUSE_DECAY_SOFTPLUS_ATTR)
                    .and_then(Attribute::as_int),
                Some(1)
            );
            // beta slot rewired onto the pre-Sigmoid value; decay slot onto `a`;
            // dt_bias / neg_exp_A appended as trailing operands.
            assert_eq!(la.inputs()[5], Some(raw));
            assert_eq!(la.inputs()[4], Some(a));
            assert_eq!(la.inputs().len(), 8);
            assert_eq!(la.inputs()[6], Some(dt_bias));
            assert_eq!(la.inputs()[7], Some(neg_exp_a));
        }
    }

    #[test]
    fn folds_gates_into_standard_domain_linear_attention() {
        // GGUF imports and opset-29 exports emit the standard-domain op.
        let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
        let mut graph = gated_delta_la_graph(4, false);
        let (la_id, la) = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "LinearAttention")
            .map(|(id, n)| (id, n.clone()))
            .unwrap();
        let mut standard = la;
        standard.set_domain("");
        standard.version = Some(29);
        graph.replace_node(la_id, standard);

        CudaLinearAttentionGatingFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        for op in ["Sigmoid", "Softplus", "Add", "Mul"] {
            assert!(graph.nodes().values().all(|n| n.op_type != op), "{op}");
        }
        let la = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "LinearAttention")
            .unwrap();
        assert_eq!(la.domain(), "");
        assert_eq!(la.inputs().len(), 8);
        assert_eq!(
            la.attr(FUSE_BETA_SIGMOID_ATTR).and_then(Attribute::as_int),
            Some(1)
        );
    }

    #[test]
    fn gate_fold_keeps_shared_gate_values_and_serializable_graphs() {
        let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
        let count =
            |graph: &Graph, op: &str| graph.nodes().values().filter(|n| n.op_type == op).count();
        // EP context export keeps the exported gate chains.
        let mut graph = gated_delta_la_graph(4, false);
        CudaLinearAttentionGatingFusion
            .run(&mut graph, &PassContext::new().with_serializable_graph())
            .unwrap();
        assert_eq!(
            (count(&graph, "Sigmoid"), count(&graph, "Softplus")),
            (1, 1)
        );

        // A Sigmoid that also feeds the decay slot must keep its producer.
        let mut graph = gated_delta_la_graph(4, false);
        let (la_id, mut la) = graph
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == "LinearAttention")
            .map(|(id, n)| (id, n.clone()))
            .unwrap();
        let beta = la.inputs()[5];
        la.set_input(4, beta);
        graph.replace_node(la_id, la);
        CudaLinearAttentionGatingFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(count(&graph, "Sigmoid"), 1);
        graph.validate().unwrap();
    }

    #[test]
    fn folds_neg_exp_a_log_chain_into_linear_attention() {
        // Depends on the gating fusion default; serialise against the opt-out test.
        let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
        for trailing_cast in [false, true] {
            let mut graph = gated_delta_la_graph_ext(4, trailing_cast, true);
            let a = value_id_by_name(&graph, "a");
            let dt_bias = value_id_by_name(&graph, "dt_bias");
            let a_log = value_id_by_name(&graph, "A_log");

            CudaLinearAttentionGatingFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();

            // The whole decay chain, including the `Exp`/`Neg` constant ops, is
            // folded into the kernel.
            for op in ["Sigmoid", "Softplus", "Add", "Mul", "Cast", "Exp", "Neg"] {
                assert!(
                    graph.nodes().values().all(|n| n.op_type != op),
                    "{op} must be folded away (trailing_cast={trailing_cast})"
                );
            }

            let la = graph
                .nodes()
                .values()
                .find(|n| n.op_type == "LinearAttention")
                .unwrap();
            assert_eq!(
                la.attr(FUSE_DECAY_SOFTPLUS_ATTR)
                    .and_then(Attribute::as_int),
                Some(1)
            );
            // The new marker signals the kernel to compute `-exp(A_log)` inline.
            assert_eq!(
                la.attr(FUSE_NEG_EXP_ATTR).and_then(Attribute::as_int),
                Some(1)
            );
            // The neg_exp_A slot now carries the raw `A_log` initializer.
            assert_eq!(la.inputs()[4], Some(a));
            assert_eq!(la.inputs().len(), 8);
            assert_eq!(la.inputs()[6], Some(dt_bias));
            assert_eq!(la.inputs()[7], Some(a_log));
        }
    }

    #[test]
    fn precomputed_neg_exp_a_initializer_does_not_set_neg_exp_marker() {
        // When the exporter already provides `neg_exp_A` as an initializer, the
        // decay fold fires but the inline `Neg(Exp)` marker must stay absent.
        // This asserts the gating fusion's *default* (enabled) behaviour, so it
        // must hold the env lock to serialise against the opt-out test that
        // disables the fusion process-wide.
        let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
        let mut graph = gated_delta_la_graph(4, false);
        CudaLinearAttentionGatingFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let la = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "LinearAttention")
            .unwrap();
        assert_eq!(
            la.attr(FUSE_DECAY_SOFTPLUS_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert!(la.attr(FUSE_NEG_EXP_ATTR).is_none());
    }

    #[test]
    fn leaves_beta_gate_when_it_escapes_to_a_second_consumer() {
        // Depends on the gating fusion default; serialise against the opt-out test.
        let _env = EnvVarGuard::without_var(LINEAR_ATTENTION_GATING_DISABLE_ENV);
        let mut graph = gated_delta_la_graph(4, false);
        // A second consumer of `beta` means the Sigmoid output escapes, so the
        // beta gate must be left exactly as exported; decay still folds.
        let beta = value_id_by_name(&graph, "beta");
        let sink = value(&mut graph, "beta_sink", DataType::Float32, 4);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(beta)], vec![sink]));
        graph.add_output(sink);

        CudaLinearAttentionGatingFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert!(
            graph.nodes().values().any(|n| n.op_type == "Sigmoid"),
            "the escaping beta Sigmoid is preserved"
        );
        let la = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "LinearAttention")
            .unwrap();
        assert!(la.attr(FUSE_BETA_SIGMOID_ATTR).is_none());
        // Decay still folds independently.
        assert_eq!(
            la.attr(FUSE_DECAY_SOFTPLUS_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(la.inputs().len(), 8);
    }

    #[test]
    fn opt_out_env_preserves_exported_gate_chains() {
        let mut graph = gated_delta_la_graph(4, true);
        // Holds the process-global env lock for the whole set→run→restore window,
        // so no concurrent test observes the disable flag; the guard restores the
        // prior value on drop.
        let _env = EnvVarGuard::with_var(LINEAR_ATTENTION_GATING_DISABLE_ENV, "1");
        let result = CudaLinearAttentionGatingFusion.run(&mut graph, &PassContext::new());
        result.unwrap();
        for op in ["Sigmoid", "Softplus", "Add", "Mul", "Cast"] {
            assert!(
                graph.nodes().values().any(|n| n.op_type == op),
                "opt-out preserves the standalone {op}"
            );
        }
        let la = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "LinearAttention")
            .unwrap();
        assert!(la.attr(FUSE_BETA_SIGMOID_ATTR).is_none());
        assert!(la.attr(FUSE_DECAY_SOFTPLUS_ATTR).is_none());
        assert_eq!(la.inputs().len(), 6);
    }
    #[test]
    fn folds_bias_for_asymmetrically_quantized_weights() {
        // The folded bias is an output-side epilogue, so it is orthogonal to how
        // the weights were dequantized: a zero-points input must not block it.
        // Requiring exactly the A/B/scales form silently excluded every
        // asymmetrically-quantized model — on qwen2.5-0.5B that left 72 QKV bias
        // `Add`s as separate kernels at ~24% of decode time.
        let (mut graph, zp) = qkv_bias_graph_with_extra_input(DataType::Float16, 1152, 3);

        CudaMatMulNBitsBiasFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 1, "the Add must be folded away");
        let fused = graph.nodes().values().next().expect("fused node");
        assert_eq!(
            fused
                .attr(MATMUL_NBITS_FOLDED_BIAS_ATTR)
                .and_then(Attribute::as_int),
            Some(1)
        );
        assert_eq!(
            fused.inputs()[3],
            Some(zp),
            "zero-points must survive the fold"
        );
        assert!(fused.inputs()[5].is_some(), "bias must be wired at index 5");
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn does_not_fold_bias_when_a_group_index_is_present() {
        // The fused entry does not thread a group index through, so that form
        // must still decline — the widened gate must not have become "anything
        // goes".
        let (mut graph, _gidx) = qkv_bias_graph_with_extra_input(DataType::Float16, 1152, 4);

        CudaMatMulNBitsBiasFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 2, "a group index must block the fold");
    }

    #[test]
    fn cuda_skip_rmsnorm_fuses_standard_add_and_rms_normalization() {
        let _guard = EnvVarGuard::with_var(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let a = graph.create_named_value("a", DataType::BFloat16, static_shape([1, 4, 16]));
        let b = graph.create_named_value("b", DataType::BFloat16, static_shape([1, 4, 16]));
        let gamma = graph.create_named_value("gamma", DataType::BFloat16, static_shape([16]));
        let sum = graph.create_named_value("sum", DataType::BFloat16, static_shape([1, 4, 16]));
        let norm = graph.create_named_value("norm", DataType::BFloat16, static_shape([1, 4, 16]));
        let out = graph.create_named_value("out", DataType::BFloat16, static_shape([1, 4, 16]));
        for v in [a, b, gamma] {
            graph.add_input(v);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![sum],
        ));
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(sum), Some(gamma)],
            vec![norm],
        );
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(1e-6));
        graph.insert_node(rms);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(norm), Some(sum)],
            vec![out],
        ));
        graph.add_output(out);

        CudaSkipRmsNormFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|n| n.domain() == MICROSOFT_DOMAIN
                    && n.op_type == "SkipSimplifiedLayerNormalization")
                .count(),
            1,
            "standard Add -> RMSNormalization must fuse into SkipSimplifiedLayerNormalization"
        );
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.op_type != "RMSNormalization"),
            "standalone RMSNormalization must be deleted"
        );
        assert_eq!(graph.num_nodes(), 2, "fused skip norm + trailing Add");
    }

    #[test]
    fn cuda_skip_rmsnorm_matmul_fusion_recovers_standard_add_rms_normalization() {
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let n_blocks = hidden / 32;
        let blob = 16usize;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        graph.set_opset_import(MICROSOFT_DOMAIN, 1);

        let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 1, hidden]));
        let residual =
            graph.create_named_value("residual", DataType::Float16, static_shape([1, 1, hidden]));
        let gamma = graph.create_named_value("gamma", DataType::Float16, static_shape([hidden]));
        for v in [x, residual, gamma] {
            graph.add_input(v);
        }

        let make_weights = |g: &mut Graph, tag: &str| {
            let b = g.create_named_value(
                format!("{tag}_b"),
                DataType::Uint8,
                static_shape([hidden, n_blocks, blob]),
            );
            let s = g.create_named_value(
                format!("{tag}_s"),
                DataType::Float16,
                static_shape([hidden, n_blocks]),
            );
            g.set_initializer(
                b,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Uint8,
                        vec![hidden, n_blocks, blob],
                        vec![0u8; hidden * n_blocks * blob],
                    )
                    .into(),
                ),
            );
            g.set_initializer(
                s,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float16,
                        vec![hidden, n_blocks],
                        vec![0u8; hidden * n_blocks * 2],
                    )
                    .into(),
                ),
            );
            (b, s)
        };

        let (b1, s1) = make_weights(&mut graph, "pre");
        let (b2, s2) = make_weights(&mut graph, "post");
        let pre_out =
            graph.create_named_value("pre_out", DataType::Float16, static_shape([1, 1, hidden]));
        let mut pre = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(x), Some(b1), Some(s1)],
            vec![pre_out],
        );
        pre.set_domain(MICROSOFT_DOMAIN);
        pre.attributes
            .insert("K".into(), Attribute::Int(hidden as i64));
        pre.attributes
            .insert("N".into(), Attribute::Int(hidden as i64));
        pre.attributes.insert("bits".into(), Attribute::Int(4));
        pre.attributes
            .insert("block_size".into(), Attribute::Int(32));
        graph.insert_node(pre);

        let sum = graph.create_named_value("sum", DataType::Float16, static_shape([1, 1, hidden]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(pre_out), Some(residual)],
            vec![sum],
        ));

        let norm =
            graph.create_named_value("norm", DataType::Float16, static_shape([1, 1, hidden]));
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(sum), Some(gamma)],
            vec![norm],
        );
        rms.attributes
            .insert("epsilon".into(), Attribute::Float(1e-5));
        graph.insert_node(rms);

        let post_out =
            graph.create_named_value("post_out", DataType::Float16, static_shape([1, 1, hidden]));
        let mut post = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(norm), Some(b2), Some(s2)],
            vec![post_out],
        );
        post.set_domain(MICROSOFT_DOMAIN);
        post.attributes
            .insert("K".into(), Attribute::Int(hidden as i64));
        post.attributes
            .insert("N".into(), Attribute::Int(hidden as i64));
        post.attributes.insert("bits".into(), Attribute::Int(4));
        post.attributes
            .insert("block_size".into(), Attribute::Int(32));
        graph.insert_node(post);
        graph.add_output(post_out);

        CudaSkipRmsNormMatMulFusion::for_device(None)
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph.num_nodes(),
            2,
            "both Add and RMSNormalization must fold into preceding/following MatMulNBits"
        );
        assert!(graph.nodes().values().all(|n| n.op_type == "MatMulNBits"));
        assert!(
            graph
                .nodes()
                .values()
                .any(|n| n.attr(MATMUL_NBITS_RMSNORM_PROLOGUE_ATTR).is_some())
        );
    }

    #[test]
    fn cuda_epilogues_recover_standard_subgraphs_in_both_execution_surfaces() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 20);
        let a = graph.create_named_value("a", DataType::Float32, static_shape([2, 3]));
        let b1 = graph.create_named_value("b1", DataType::Float32, static_shape([3, 4]));
        let bias1 = graph.create_named_value("bias1", DataType::Float32, static_shape([4]));
        let b2 = graph.create_named_value("b2", DataType::Float32, static_shape([4, 4]));
        let bias2 = graph.create_named_value("bias2", DataType::Float32, static_shape([4]));
        let bias3 = graph.create_named_value("bias3", DataType::Float32, static_shape([4]));
        for v in [a, b1, bias1, b2, bias2, bias3] {
            graph.add_input(v);
        }

        // MatMul + Add + Relu -> FusedGemm
        let mm1 = graph.create_value(DataType::Float32, static_shape([2, 4]));
        let s1 = graph.create_value(DataType::Float32, static_shape([2, 4]));
        let r1 = graph.create_value(DataType::Float32, static_shape([2, 4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(b1)],
            vec![mm1],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm1), Some(bias1)],
            vec![s1],
        ));
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(s1)], vec![r1]));

        // MatMul + Add -> FusedMatMulBias
        let mm2 = graph.create_value(DataType::Float32, static_shape([2, 4]));
        let s2 = graph.create_value(DataType::Float32, static_shape([2, 4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(r1), Some(b2)],
            vec![mm2],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm2), Some(bias2)],
            vec![s2],
        ));

        let mut gelu_outputs = Vec::new();
        for approximation in ["none", "tanh"] {
            let sum = graph.create_value(DataType::Float32, static_shape([2, 4]));
            let y = graph.create_value(DataType::Float32, static_shape([2, 4]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(bias3), Some(s2)],
                vec![sum],
            ));
            let mut gelu = Node::new(NodeId(0), "Gelu", vec![Some(sum)], vec![y]);
            gelu.attributes.insert(
                "approximate".into(),
                Attribute::String(approximation.into()),
            );
            graph.insert_node(gelu);
            graph.add_output(y);
            gelu_outputs.push(y);
        }

        // Off by default so capturable 2-D MatMul chains keep CUDA graph capture.
        // Hold the process-global env lock while checking the default-off path so
        // concurrent tests enabling `FUSED_GEMM_FUSION_ENABLE_ENV` cannot race.
        let mut guard = EnvVarGuard::without_var(FUSED_GEMM_FUSION_ENABLE_ENV);
        CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 9, "CudaFusedGemmFusion must be opt-in");
        assert!(!graph.opset_imports().contains_key(CUDA_DOMAIN));

        guard.set(FUSED_GEMM_FUSION_ENABLE_ENV, "1");
        let mut portable = graph.clone();
        let export_context = PassContext::new().with_serializable_graph();
        CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
            .run(&mut portable, &export_context)
            .unwrap();
        CudaBiasGeluFusion(CudaRewriteTarget::Standalone)
            .run(&mut portable, &export_context)
            .unwrap();
        assert_eq!(portable.num_nodes(), 9);
        assert!(!portable.opset_imports().contains_key(CUDA_DOMAIN));
        for (target, domain, excluded_domain) in [
            (CudaRewriteTarget::Standalone, CUDA_DOMAIN, MICROSOFT_DOMAIN),
            (CudaRewriteTarget::OrtPlugin, MICROSOFT_DOMAIN, CUDA_DOMAIN),
        ] {
            let mut graph = graph.clone();
            for pass in cuda_optimization_passes(None, None, target)
                .into_iter()
                .filter(|pass| matches!(pass.name(), "CudaFusedGemmFusion" | "CudaBiasGeluFusion"))
            {
                pass.run(&mut graph, &PassContext::new()).unwrap();
            }
            assert_eq!(graph.num_nodes(), 4);
            assert!(!graph.opset_imports().contains_key(excluded_domain));
            for (output, op, inputs) in [
                (r1, "FusedGemm", vec![a, b1, bias1]),
                (s2, "FusedMatMulBias", vec![r1, b2, bias2]),
                (gelu_outputs[0], "BiasGelu", vec![s2, bias3]),
                (gelu_outputs[1], "FastGelu", vec![s2, bias3]),
            ] {
                let node = graph.node(graph.value(output).producer().unwrap());
                assert_eq!((node.domain(), node.op_type.as_str()), (domain, op));
                assert_eq!(graph.effective_opset(node), Some(1));
                assert!(node.input_values().eq(inputs));
                assert!(node.attributes.is_empty());
                assert_eq!(
                    StandaloneCudaRewrite::matches(node),
                    matches!(target, CudaRewriteTarget::Standalone)
                );
            }
            graph.validate().unwrap();
        }
    }

    #[test]
    fn cuda_fused_gemm_declines_narrow_fp16_and_bf16() {
        let _guard = EnvVarGuard::with_var(FUSED_GEMM_FUSION_ENABLE_ENV, "1");
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 17);
            let a = graph.create_named_value("a", dtype, static_shape([2, 3]));
            let b = graph.create_named_value("b", dtype, static_shape([3, 4]));
            let bias = graph.create_named_value("bias", dtype, static_shape([4]));
            let mm = graph.create_value(dtype, static_shape([2, 4]));
            let y = graph.create_named_value("y", dtype, static_shape([2, 4]));
            for v in [a, b, bias] {
                graph.add_input(v);
            }
            graph.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(a), Some(b)],
                vec![mm],
            ));
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(mm), Some(bias)],
                vec![y],
            ));
            graph.add_output(y);

            CudaFusedGemmFusion(CudaRewriteTarget::Standalone)
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert_eq!(
                graph.num_nodes(),
                2,
                "{dtype:?} MatMul+Add must stay unfused to preserve intermediate rounding"
            );
        }
    }

    #[test]
    fn cuda_skip_rmsnorm_declines_2d_scale_and_fp32_output() {
        let _guard = EnvVarGuard::with_var(SKIP_RMSNORM_FUSION_ENABLE_ENV, "1");
        for (gamma_shape, out_dtype, label) in [
            (
                vec![Dim::Static(1), Dim::Static(16)],
                DataType::BFloat16,
                "2D [1,16] scale",
            ),
            (vec![Dim::Static(16)], DataType::Float32, "FP32 norm output"),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 23);
            let a = graph.create_named_value("a", DataType::BFloat16, static_shape([1, 4, 16]));
            let b = graph.create_named_value("b", DataType::BFloat16, static_shape([1, 4, 16]));
            let gamma = graph.create_named_value("gamma", out_dtype, gamma_shape);
            let sum = graph.create_named_value("sum", DataType::BFloat16, static_shape([1, 4, 16]));
            let norm = graph.create_named_value("norm", out_dtype, static_shape([1, 4, 16]));
            let out = graph.create_named_value("out", out_dtype, static_shape([1, 4, 16]));
            for v in [a, b, gamma] {
                graph.add_input(v);
            }
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(a), Some(b)],
                vec![sum],
            ));
            graph.insert_node(Node::new(
                NodeId(0),
                "RMSNormalization",
                vec![Some(sum), Some(gamma)],
                vec![norm],
            ));
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(norm)],
                vec![out],
            ));
            graph.add_output(out);

            CudaSkipRmsNormFusion
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "RMSNormalization"),
                "{label} must NOT fuse into SkipSimplifiedLayerNormalization"
            );
        }
    }

    #[test]
    fn cuda_skip_rmsnorm_matmul_fusion_declines_captured_value_and_non_slot0_consumer() {
        let hidden = RMSNORM_FUSION_MIN_HIDDEN;
        let n_blocks = hidden / 32;
        let blob = 16usize;

        let build_base = || {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 23);
            graph.set_opset_import(MICROSOFT_DOMAIN, 1);
            let cond = graph.create_named_value("cond", DataType::Bool, Vec::new());
            let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 1, hidden]));
            let residual = graph.create_named_value(
                "residual",
                DataType::Float16,
                static_shape([1, 1, hidden]),
            );
            let gamma =
                graph.create_named_value("gamma", DataType::Float16, static_shape([hidden]));
            for v in [cond, x, residual, gamma] {
                graph.add_input(v);
            }
            let mk_w = |g: &mut Graph, tag: &str| {
                let b = g.create_named_value(
                    format!("{tag}_b"),
                    DataType::Uint8,
                    static_shape([hidden, n_blocks, blob]),
                );
                let s = g.create_named_value(
                    format!("{tag}_s"),
                    DataType::Float16,
                    static_shape([hidden, n_blocks]),
                );
                g.set_initializer(
                    b,
                    WeightRef::Inline(
                        TensorData::from_raw(
                            DataType::Uint8,
                            vec![hidden, n_blocks, blob],
                            vec![0u8; hidden * n_blocks * blob],
                        )
                        .into(),
                    ),
                );
                g.set_initializer(
                    s,
                    WeightRef::Inline(
                        TensorData::from_raw(
                            DataType::Float16,
                            vec![hidden, n_blocks],
                            vec![0u8; hidden * n_blocks * 2],
                        )
                        .into(),
                    ),
                );
                (b, s)
            };
            let (b1, s1) = mk_w(&mut graph, "pre");
            let (b2, s2) = mk_w(&mut graph, "post");
            let pre_out = graph.create_named_value(
                "pre_out",
                DataType::Float16,
                static_shape([1, 1, hidden]),
            );
            let mut pre = Node::new(
                NodeId(0),
                "MatMulNBits",
                vec![Some(x), Some(b1), Some(s1)],
                vec![pre_out],
            );
            pre.set_domain(MICROSOFT_DOMAIN);
            pre.attributes
                .insert("K".into(), Attribute::Int(hidden as i64));
            pre.attributes
                .insert("N".into(), Attribute::Int(hidden as i64));
            pre.attributes.insert("bits".into(), Attribute::Int(4));
            pre.attributes
                .insert("block_size".into(), Attribute::Int(32));
            graph.insert_node(pre);

            let sum =
                graph.create_named_value("sum", DataType::Float16, static_shape([1, 1, hidden]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(pre_out), Some(residual)],
                vec![sum],
            ));
            let norm =
                graph.create_named_value("norm", DataType::Float16, static_shape([1, 1, hidden]));
            graph.insert_node(Node::new(
                NodeId(0),
                "RMSNormalization",
                vec![Some(sum), Some(gamma)],
                vec![norm],
            ));
            (graph, cond, x, norm, b2, s2)
        };

        // Case 1: `sum` is lexically captured by an `If` branch -> decline fusion.
        {
            let (mut graph, cond, _x, norm, b2, s2) = build_base();
            let post_out = graph.create_named_value(
                "post_out",
                DataType::Float16,
                static_shape([1, 1, hidden]),
            );
            let mut post = Node::new(
                NodeId(0),
                "MatMulNBits",
                vec![Some(norm), Some(b2), Some(s2)],
                vec![post_out],
            );
            post.set_domain(MICROSOFT_DOMAIN);
            post.attributes
                .insert("K".into(), Attribute::Int(hidden as i64));
            post.attributes
                .insert("N".into(), Attribute::Int(hidden as i64));
            post.attributes.insert("bits".into(), Attribute::Int(4));
            post.attributes
                .insert("block_size".into(), Attribute::Int(32));
            graph.insert_node(post);

            let mut branch = Graph::new();
            branch.set_opset_import(String::new(), 23);
            let cap =
                branch.create_named_value("sum", DataType::Float16, static_shape([1, 1, hidden]));
            let bout =
                branch.create_named_value("bout", DataType::Float16, static_shape([1, 1, hidden]));
            branch.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(cap)],
                vec![bout],
            ));
            branch.add_output(bout);
            let if_out =
                graph.create_named_value("if_out", DataType::Float16, static_shape([1, 1, hidden]));
            let if_id =
                graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![if_out]));
            graph.set_subgraph(if_id, "then_branch", branch.clone());
            graph.set_subgraph(if_id, "else_branch", branch);
            graph.add_output(post_out);
            graph.add_output(if_out);

            CudaSkipRmsNormMatMulFusion::for_device(None)
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "RMSNormalization"),
                "captured residual sum must block FP16 RMS-to-MatMulNBits fusion"
            );
        }

        // Case 2: `norm` feeds MatMulNBits in slot 5 (bias) instead of slot 0 -> decline fusion.
        {
            let (mut graph, _cond, x, norm, b2, s2) = build_base();
            let post_out = graph.create_named_value(
                "post_out",
                DataType::Float16,
                static_shape([1, 1, hidden]),
            );
            let mut post = Node::new(
                NodeId(0),
                "MatMulNBits",
                vec![Some(x), Some(b2), Some(s2), None, None, Some(norm)],
                vec![post_out],
            );
            post.set_domain(MICROSOFT_DOMAIN);
            post.attributes
                .insert("K".into(), Attribute::Int(hidden as i64));
            post.attributes
                .insert("N".into(), Attribute::Int(hidden as i64));
            post.attributes.insert("bits".into(), Attribute::Int(4));
            post.attributes
                .insert("block_size".into(), Attribute::Int(32));
            graph.insert_node(post);
            graph.add_output(post_out);

            CudaSkipRmsNormMatMulFusion::for_device(None)
                .run(&mut graph, &PassContext::new())
                .unwrap();

            assert!(
                graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "RMSNormalization"),
                "MatMulNBits consuming norm in bias slot 5 (not slot 0) must block fusion"
            );
        }
    }
}
