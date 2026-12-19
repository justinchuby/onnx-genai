// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Shared typed dense causal topology, independent of input container/name scheme.
//! Causal sequential topology with explicit normalization, feed-forward and local-window
//! structure; original-parameter modules and declared-pairing RoPE are shared.
use super::decoder::{BuiltModel, head_major_decoder_abi};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{
        self, Activation, ChunkedAttentionMask, ExpertActivation, ExpertGateUp, ExpertGroupRouting,
        ExpertLinear, ExpertWeightPlacement, GatedMlp, LayerNorm, Linear, Mlp, Projection3,
        RmsNorm, RoutedMlp, RoutedWithShared, RouterScore, Routing, SlidingWindowMask, Softcap,
        WindowInputs, XIeluAlpha, XIeluMlp,
    },
};
use nxrt_ir::{Attribute, DataType, TensorData};
use std::collections::{BTreeMap, BTreeSet};

fn invalid(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("dense model role {field:?}: {detail}"))
}
fn require(field: &str, condition: bool, detail: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(field, detail))
    }
}
/// Uniform hidden-state normalization; per-head Q/K normalization is separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalizationKind {
    Rms,
    Layer,
}
#[derive(Clone)]
enum NormalizationModule {
    Rms(RmsNorm),
    WeightlessRms(f32),
    Layer(LayerNorm),
    HeadLayer(nn::HeadLayerNorm),
}
impl Module for NormalizationModule {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Rms(norm) => norm.forward(op, input),
            Self::WeightlessRms(eps) => {
                let sq = op.mul(&input, &input)?;
                let mean = op.onnx(
                    "ReduceMean",
                    &[Input::Value(&sq), Input::Ints(&[-1])],
                    &[("keepdims", Attribute::Int(1))],
                )?;
                let var_eps = op.onnx("Add", &[Input::Value(&mean), Input::F32(*eps)], &[])?;
                let denom = op.unary("Sqrt", &var_eps)?;
                op.div(&input, &denom)
            }
            Self::Layer(norm) => norm.forward(op, input),
            Self::HeadLayer(norm) => norm.forward(op, input),
        }
    }
}
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub embedding: String,
    pub output_norm: NormalizationWeights,
    pub output: LinearWeights,
}
/// Original three-way affine source layout, independent of model/container names.
#[derive(Clone, Debug)]
pub enum QkvWeights {
    Separate {
        query: LinearWeights,
        key: LinearWeights,
        value: LinearWeights,
    },
    Fused {
        projection: LinearWeights,
        widths: [usize; 3],
        output_biases: Option<[String; 3]>,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualKind {
    Sequential,
    ParallelSharedNorm,
    ParallelDualNorm,
}
/// Explicit whole-projection or per-head query/key preprocessing before RoPE.
/// Scales refer to original source tensors, never transformed or inferred names.
#[derive(Clone, Debug)]
pub enum QueryKeyNorm {
    None,
    PerHeadRms {
        query: String,
        key: String,
        epsilon: f32,
    },
    /// Head-specific [heads,width] scales, centered feature normalization.
    PerHeadLayer {
        query: String,
        key: String,
        epsilon: f32,
    },
    /// Normalize each complete projection before splitting its heads.
    FullRms {
        query: String,
        key: String,
        epsilon: f32,
    },
}
#[derive(Clone, Debug)]
pub(crate) enum SingleHeadLayerNorm {
    Query { scale: String, epsilon: f32 },
    Key { scale: String, epsilon: f32 },
}
fn per_head_layer_scales<'a>(
    paired: &'a QueryKeyNorm,
    single: Option<&'a SingleHeadLayerNorm>,
) -> Option<([Option<&'a str>; 2], f32)> {
    match (paired, single) {
        (
            QueryKeyNorm::PerHeadLayer {
                query,
                key,
                epsilon,
            },
            _,
        ) => Some(([Some(query), Some(key)], *epsilon)),
        (_, Some(SingleHeadLayerNorm::Query { scale, epsilon })) => {
            Some(([Some(scale), None], *epsilon))
        }
        (_, Some(SingleHeadLayerNorm::Key { scale, epsilon })) => {
            Some(([None, Some(scale)], *epsilon))
        }
        _ => None,
    }
}
/// Semantic FFN roles; no graph-owned handles or container-specific names.
#[derive(Clone, Debug)]
pub struct RoutedWeights {
    pub router: LinearWeights,
    pub gate: String,
    pub up: String,
    pub down: String,
    pub experts: usize,
    pub routing: Routing,
}
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct DenseSharedWeights {
    pub gate: Option<LinearWeights>,
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub scalar_gate: Option<String>,
    pub activation: Activation,
    pub sum_scale: f32,
    pub swiglu_clamp: Option<(f32, bool)>,
}
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct RoutedCustomWeights {
    pub router: LinearWeights,
    pub gate: Option<String>,
    pub gate_bias: Option<String>,
    pub gate_up_fused: bool,
    pub up: String,
    pub up_bias: Option<String>,
    pub down: String,
    pub down_bias: Option<String>,
    pub experts: usize,
    pub routing: Routing,
    pub score: RouterScore,
    pub selection_bias: Option<String>,
    pub group_routing: Option<ExpertGroupRouting>,
    pub weight_placement: ExpertWeightPlacement,
    pub activation: ExpertActivation,
    pub shared: Option<DenseSharedWeights>,
    pub latent_down: Option<LinearWeights>,
    pub latent_up: Option<LinearWeights>,
}
/// Source for xIELU `alpha_p` / `alpha_n`: either an explicit tensor name or a scalar metadata value.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub enum XIeluAlphaSource {
    Tensor(String),
    Scalar(f32),
}
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum LayerRotary {
    #[default]
    Default,
    /// Disable RoPE on this layer (NoPE layers: Cohere2, SmolLM3, Llama4, Exaone4).
    None,
    /// Override base frequency and scale on this layer (Gemma3 SWA, OLMo3, Mistral3).
    Custom {
        base: f64,
        scale: f32,
        use_model_factors: bool,
    },
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionTempTuning {
    pub scale: f32,
    pub floor_scale: f32,
}
#[derive(Clone, Debug, Default)]
pub(crate) struct LayerAttentionExtensions {
    pub rotary: LayerRotary,
    pub temp_tuning: Option<AttentionTempTuning>,
    pub post_rotary_qk_norm_epsilon: Option<f32>,
    pub post_rotary_qk_norm: Option<QueryKeyNorm>,
    pub weightless_q_weighted_k_rms: Option<(String, f32)>,
    pub attention_sub_norm: Option<NormalizationWeights>,
    pub attention_value_scale: Option<f32>,
    pub loop_post_norm: Option<NormalizationWeights>,
    pub router_from_block_input: bool,
    pub sinks: Option<String>,
    pub attn_gate: Option<LinearWeights>,
}
#[derive(Clone, Debug, Default)]
pub(crate) struct DenseModelExtensions {
    pub embedding_norm: Option<NormalizationWeights>,
}
#[derive(Clone, Debug)]
pub enum GateUpWeights {
    Separate {
        gate: LinearWeights,
        up: LinearWeights,
    },
    Concatenated {
        projection: LinearWeights,
    },
}
#[derive(Clone, Debug)]
pub enum FeedForwardWeights {
    Plain {
        up: LinearWeights,
        down: LinearWeights,
    },
    Gated {
        gate_up: GateUpWeights,
        down: LinearWeights,
    },
    #[doc(hidden)]
    GatedSubNorm {
        gate_up: GateUpWeights,
        sub_norm: String,
        sub_norm_epsilon: f32,
        down: LinearWeights,
    },
    Routed(RoutedWeights),
    #[doc(hidden)]
    RoutedCustom(Box<RoutedCustomWeights>),
    #[doc(hidden)]
    XIelu {
        up: LinearWeights,
        down: LinearWeights,
        alpha_p: XIeluAlphaSource,
        alpha_n: XIeluAlphaSource,
        beta: f32,
        eps: f32,
    },
}
#[derive(Clone)]
pub(crate) enum FeedForwardModule {
    Plain(Mlp),
    Gated(Box<GatedMlp>),
    Routed(Box<RoutedMlp>),
    RoutedShared(Box<RoutedWithShared>),
    XIelu(XIeluMlp),
}
impl std::fmt::Debug for FeedForwardModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Plain(_) => "Mlp",
            Self::Gated(_) => "GatedMlp",
            Self::Routed(_) => "RoutedMlp",
            Self::RoutedShared(_) => "RoutedWithShared",
            Self::XIelu(_) => "XIeluMlp",
        })
    }
}
impl Module for FeedForwardModule {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Plain(module) => module.forward(op, input),
            Self::Gated(module) => module.forward(op, input),
            Self::Routed(module) => module.forward(op, input),
            Self::RoutedShared(module) => module.forward(op, input),
            Self::XIelu(module) => module.forward(op, input),
        }
    }
}
/// Original normalization source roles for an explicit pre- or post-branch slot.
#[derive(Clone, Debug)]
pub enum NormalizationWeights {
    /// Original affine source roles, never synthetic coefficients.
    Affine { scale: String, bias: Option<String> },
    /// Execute centered LayerNorm without original affine parameters.
    NonAffine,
}
/// Actual attention stage; absent stages own no affine, norm or cache fields.
#[derive(Clone, Debug)]
pub enum AttentionDefinition {
    Causal(Box<CausalAttentionDefinition>),
    Projection {
        norm: Option<NormalizationWeights>,
        projection: LinearWeights,
        post_norm: Option<NormalizationWeights>,
    },
    Absent,
}
/// Explicit causality/mask semantics, independent of positional transforms.
#[derive(Clone, Debug)]
pub enum CausalMaskPolicy {
    AppendOrder {
        window: Option<usize>,
    },
    PositionOrder {
        slopes: Option<Vec<f32>>,
        window: Option<usize>,
    },
    /// Keep absolute positions below `prefix` in addition to the causal window.
    /// The dense export requires coordinate history aligned with the K/V rows.
    PrefixWindow {
        prefix: usize,
        window: usize,
    },
    /// Chunked causal attention (Llama 4): query `q` attends to key `k` iff
    /// `k <= q` and `floor(k / chunk_size) == floor(q / chunk_size)`.
    Chunked {
        chunk_size: usize,
    },
}
#[derive(Clone, Debug)]
pub struct CausalAttentionDefinition {
    /// Complete Q/K/V affine results are clipped to [-limit, limit] before
    /// query/key normalization and RoPE. None emits no clipping; Some(0) clips.
    pub qkv_clip: Option<f32>,
    pub norm: Option<NormalizationWeights>,
    pub post_norm: Option<NormalizationWeights>,
    pub query_key_norm: QueryKeyNorm,
    pub qkv: QkvWeights,
    pub output: LinearWeights,
    pub mask: CausalMaskPolicy,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub rotary_width: Option<usize>,
    pub declared_key_width: Option<usize>,
    pub declared_value_width: Option<usize>,
}
/// A preserved hidden value cannot accidentally own an unexecuted FFN.
#[derive(Clone, Debug)]
pub enum FinishDefinition {
    FeedForward {
        weights: Box<FeedForwardWeights>,
        norm: Option<NormalizationWeights>,
        post_norm: Option<NormalizationWeights>,
        declared_width: Option<usize>,
    },
    PreserveInput,
}
/// Mathematical pairing of features inside each rotary head. Input frontends
/// choose this from their actual source contract; model builders/kernels do not
/// infer it from architecture names or tensor-name spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryLayout {
    AdjacentPairs,
    SplitHalves,
}
impl RotaryLayout {
    fn interleaved(self) -> i64 {
        match self {
            Self::AdjacentPairs => 1,
            Self::SplitHalves => 0,
        }
    }
}
/// Explicit positional policy. Learned indices are independent of the append
/// clock; rotary prefix None continues to mean full-width rotation only here.
#[derive(Clone, Debug)]
pub enum RotaryFactors {
    None,
    Static {
        source: String,
    },
    ContextSelected {
        short: String,
        long: String,
        original_context: std::num::NonZeroUsize,
    },
    /// YaRN per-frequency interpolation/extrapolation ramp (`llama.cpp` `ggml_rope_yarn`).
    #[doc(hidden)]
    Yarn {
        orig_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
    },
}
impl RotaryFactors {
    pub fn source_keys(&self) -> Vec<&str> {
        match self {
            Self::None | Self::Yarn { .. } => vec![],
            Self::Static { source } => vec![source],
            Self::ContextSelected { short, long, .. } => vec![short, long],
        }
    }
}
#[derive(Clone, Debug)]
pub enum PositionEncoding {
    None,
    Rotary {
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: RotaryFactors,
        cos_sin_scale: f32,
    },
    LearnedAbsolute {
        embedding: String,
    },
}
/// Input to the validated constructor, not an executable capability.
#[derive(Clone, Debug)]
pub struct DenseLayerDefinition {
    pub residual: ResidualKind,
    pub attention: AttentionDefinition,
    pub finish: FinishDefinition,
}
#[derive(Clone, Debug)]
pub struct DenseDefinition {
    pub attention_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub normalization: NormalizationKind,
    /// InputsEmbeds supplies raw embedding vectors. The declared embedding
    /// gain is applied inside this graph exactly once, as for token lookups.
    pub embedding_gain: f32,
    /// Finite multiplier on each complete sequential residual branch.
    pub residual_gain: f32,
    /// Finite multiplier after the complete output head and before final softcap.
    pub logits_gain: f32,
    pub activation: Activation,
    pub hidden: usize,
    pub max_sequence_length: usize,
    pub declared_input_vocab: Option<usize>,
    pub epsilon: f32,
    pub position: PositionEncoding,
    pub attention_scale: Option<f32>,
    pub cache_dtype: DataType,
    pub weights: DenseWeights,
    pub layers: Vec<DenseLayerDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}
#[derive(Clone, Debug)]
struct ResolvedCausalAttention {
    definition: CausalAttentionDefinition,
    single_head_layer_norm: Option<SingleHeadLayerNorm>,
    extensions: LayerAttentionExtensions,
    projection: Projection3,
    rotary_width: Option<usize>,
    head_width: usize,
    value_width: usize,
}
#[derive(Clone, Debug)]
enum ResolvedAttention {
    Causal(Box<ResolvedCausalAttention>),
    Projection {
        norm: Option<NormalizationWeights>,
        projection: LinearWeights,
        post_norm: Option<NormalizationWeights>,
    },
    Absent,
}
#[derive(Clone, Debug)]
enum ResolvedFinish {
    FeedForward {
        norm: Option<NormalizationWeights>,
        post_norm: Option<NormalizationWeights>,
        mlp: Box<FeedForwardModule>,
    },
    PreserveInput,
}
#[derive(Clone, Debug)]
struct DenseLayer {
    residual: ResidualKind,
    attention: ResolvedAttention,
    finish: ResolvedFinish,
}
/// Only resolve() constructs this private validated structural capability.
#[derive(Clone, Debug)]
pub struct ResolvedDenseModel {
    normalization: NormalizationKind,
    embedding_norm: Option<NormalizationWeights>,
    embedding_gain: f32,
    residual_gain: f32,
    logits_gain: f32,
    hidden: usize,
    max_sequence_length: usize,
    input_vocab: usize,
    output_vocab: usize,
    layers: Vec<DenseLayer>,
    epsilon: f32,
    position: PositionEncoding,
    attention_scale: Option<f32>,
    attention_softcap: Option<f32>,
    final_softcap: Option<f32>,
    cache_dtype: DataType,
    weights: DenseWeights,
    tensors: BTreeMap<String, TensorBinding>,
}
fn shape<'a>(tensors: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    tensors
        .get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| invalid(key, "required semantic tensor role has no source binding"))
}
fn linear_shape(
    tensors: &BTreeMap<String, TensorBinding>,
    linear: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<(usize, usize)> {
    let dims = shape(tensors, &linear.weight)?;
    require(
        &linear.weight,
        dims.len() == 2,
        "projection must be a rank-two matrix",
    )?;
    used.insert(linear.weight.clone());
    if let Some(bias) = &linear.bias {
        require(
            bias,
            shape(tensors, bias)? == [dims[0]],
            "bias must have one value for each projection output feature",
        )?;
        used.insert(bias.clone());
    }
    Ok((dims[0], dims[1]))
}
pub(crate) fn source_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
) -> Result<Parameter> {
    tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| {
            invalid(
                name,
                "required semantic parameter has no original source binding",
            )
        })
}
pub(crate) fn source_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<Linear> {
    let linear = Linear::new(
        source_parameter(tensors, &role.weight)?,
        role.bias
            .as_ref()
            .map(|name| source_parameter(tensors, name))
            .transpose()?,
        DataType::Float32,
    )?;
    used.insert(role.weight.clone());
    if let Some(bias) = &role.bias {
        used.insert(bias.clone());
    }
    Ok(linear)
}
fn validate_norm_bias(
    tensors: &BTreeMap<String, TensorBinding>,
    kind: NormalizationKind,
    bias: Option<&str>,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    if let Some(name) = bias {
        require(
            name,
            kind == NormalizationKind::Layer,
            "RMS normalization cannot consume an additive normalization bias",
        )?;
        require(
            name,
            shape(tensors, name)? == [hidden],
            "normalization bias must have one value per hidden feature",
        )?;
        used.insert(name.into());
    }
    Ok(())
}
pub(crate) fn source_projection(
    tensors: &BTreeMap<String, TensorBinding>,
    weights: &QkvWeights,
    used: &mut BTreeSet<String>,
) -> Result<Projection3> {
    match weights {
        QkvWeights::Separate { query, key, value } => Projection3::separate(
            source_affine(tensors, query, used)?,
            source_affine(tensors, key, used)?,
            source_affine(tensors, value, used)?,
        ),
        QkvWeights::Fused {
            projection,
            widths,
            output_biases,
        } => {
            let projection = source_affine(tensors, projection, used)?;
            let biases = match output_biases {
                None => None,
                Some([query, key, value]) => {
                    let actual = [
                        source_parameter(tensors, query)?,
                        source_parameter(tensors, key)?,
                        source_parameter(tensors, value)?,
                    ];
                    used.extend([query.clone(), key.clone(), value.clone()]);
                    Some(actual)
                }
            };
            Projection3::fused(projection, *widths, biases)
        }
    }
}
pub(crate) fn feed_forward(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &FeedForwardWeights,
    activation: Activation,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<(FeedForwardModule, usize)> {
    match role {
        FeedForwardWeights::Plain { up, down } => {
            let up = source_affine(tensors, up, used)?;
            let down = source_affine(tensors, down, used)?;
            require(
                "plain MLP residual",
                up.input_width() == hidden && down.output_width() == hidden,
                "plain MLP input/output must match the residual hidden width",
            )?;
            let width = up.output_width();
            Ok((
                FeedForwardModule::Plain(Mlp::new(up, down, activation)?),
                width,
            ))
        }
        FeedForwardWeights::Gated { gate_up, down } => {
            let down = source_affine(tensors, down, used)?;
            let width = down.input_width();
            let pair = match gate_up {
                GateUpWeights::Separate { gate, up } => crate::nn::ProjectionPair::separate(
                    source_affine(tensors, gate, used)?,
                    source_affine(tensors, up, used)?,
                )?,
                GateUpWeights::Concatenated { projection } => {
                    crate::nn::ProjectionPair::concatenated(
                        source_affine(tensors, projection, used)?,
                        [width, width],
                    )?
                }
            };
            require(
                "feed forward residual",
                pair.input_width() == hidden && down.output_width() == hidden,
                "gated MLP input/output widths must match the residual hidden width",
            )?;
            Ok((
                FeedForwardModule::Gated(Box::new(GatedMlp::new(pair, down, activation)?)),
                width,
            ))
        }
        FeedForwardWeights::GatedSubNorm {
            gate_up,
            sub_norm,
            sub_norm_epsilon,
            down,
        } => {
            let down = source_affine(tensors, down, used)?;
            let width = down.input_width();
            let pair = match gate_up {
                GateUpWeights::Separate { gate, up } => crate::nn::ProjectionPair::separate(
                    source_affine(tensors, gate, used)?,
                    source_affine(tensors, up, used)?,
                )?,
                GateUpWeights::Concatenated { projection } => {
                    crate::nn::ProjectionPair::concatenated(
                        source_affine(tensors, projection, used)?,
                        [width, width],
                    )?
                }
            };
            require(
                "feed forward residual",
                pair.input_width() == hidden && down.output_width() == hidden,
                "gated MLP input/output widths must match the residual hidden width",
            )?;
            let sub_norm_param = source_parameter(tensors, sub_norm)?;
            used.insert(sub_norm.clone());
            let sub_norm = RmsNorm::new(sub_norm_param, *sub_norm_epsilon, DataType::Float32)?;
            Ok((
                FeedForwardModule::Gated(Box::new(GatedMlp::with_sub_norm(
                    pair,
                    down,
                    activation,
                    Some(sub_norm),
                )?)),
                width,
            ))
        }
        FeedForwardWeights::Routed(weights) => {
            let router = source_affine(tensors, &weights.router, used)?;
            let gate = ExpertLinear::new(source_parameter(tensors, &weights.gate)?)?;
            let up = ExpertLinear::new(source_parameter(tensors, &weights.up)?)?;
            let down = ExpertLinear::new(source_parameter(tensors, &weights.down)?)?;
            require(
                "expert count",
                weights.experts == gate.experts(),
                "declared expert count differs from actual original bank geometry",
            )?;
            require(
                "routed residual",
                router.input_width() == hidden,
                "router input width must match the actual residual hidden width",
            )?;
            let width = gate.output_width();
            let module = RoutedMlp::new(
                router,
                ExpertGateUp::separate(gate, up)?,
                down,
                activation,
                weights.routing,
            )?;
            for name in [&weights.gate, &weights.up, &weights.down] {
                used.insert(name.clone());
            }
            Ok((FeedForwardModule::Routed(Box::new(module)), width))
        }
        FeedForwardWeights::RoutedCustom(weights) => {
            let router = source_affine(tensors, &weights.router, used)?;
            let up_bias = weights
                .up_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            let up = ExpertLinear::with_bias(source_parameter(tensors, &weights.up)?, up_bias)?;
            used.insert(weights.up.clone());
            let down_bias = weights
                .down_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            let down =
                ExpertLinear::with_bias(source_parameter(tensors, &weights.down)?, down_bias)?;
            used.insert(weights.down.clone());
            let gate_up = if weights.gate_up_fused {
                ExpertGateUp::concatenated(up, down.input_width())?
            } else if let Some(gate_name) = &weights.gate {
                let gate_bias = weights
                    .gate_bias
                    .as_deref()
                    .map(|n| {
                        used.insert(n.into());
                        source_parameter(tensors, n)
                    })
                    .transpose()?;
                let gate =
                    ExpertLinear::with_bias(source_parameter(tensors, gate_name)?, gate_bias)?;
                used.insert(gate_name.clone());
                ExpertGateUp::separate(gate, up)?
            } else {
                ExpertGateUp::plain(up)
            };
            let selection_bias = weights
                .selection_bias
                .as_deref()
                .map(|n| {
                    used.insert(n.into());
                    source_parameter(tensors, n)
                })
                .transpose()?;
            require(
                "expert count",
                weights.experts == gate_up.experts(),
                "declared expert count differs from actual original bank geometry",
            )?;
            require(
                "routed residual",
                router.input_width() == hidden,
                "router input width must match the actual residual hidden width",
            )?;
            let width = gate_up.intermediate_width();
            let latent_down = weights
                .latent_down
                .as_ref()
                .map(|w| source_affine(tensors, w, used))
                .transpose()?;
            let latent_up = weights
                .latent_up
                .as_ref()
                .map(|w| source_affine(tensors, w, used))
                .transpose()?;
            let routed = RoutedMlp::with_full_options(
                router,
                gate_up,
                down,
                weights.activation,
                weights.routing,
                weights.score,
                selection_bias,
                weights.group_routing,
                weights.weight_placement,
                latent_down,
                latent_up,
            )?;
            if let Some(shared) = &weights.shared {
                let shared_up = source_affine(tensors, &shared.up, used)?;
                let shared_down = source_affine(tensors, &shared.down, used)?;
                let shared_gated = if let Some(shared_gate) = &shared.gate {
                    let shared_gate = source_affine(tensors, shared_gate, used)?;
                    let pair = crate::nn::ProjectionPair::separate(shared_gate, shared_up)?;
                    Some(GatedMlp::with_options(
                        pair,
                        shared_down,
                        shared.activation,
                        None,
                        shared.swiglu_clamp,
                    )?)
                } else if shared_up.output_width() == shared_down.input_width().saturating_mul(2) {
                    let w = shared_down.input_width();
                    let pair = crate::nn::ProjectionPair::concatenated(shared_up, [w, w])?;
                    Some(GatedMlp::with_options(
                        pair,
                        shared_down,
                        shared.activation,
                        None,
                        shared.swiglu_clamp,
                    )?)
                } else {
                    None
                };
                let module = if let Some(gated) = shared_gated {
                    if let Some(scalar_gate_name) = &shared.scalar_gate {
                        let p = source_parameter(tensors, scalar_gate_name)?;
                        used.insert(scalar_gate_name.clone());
                        if p.binding().logical_shape == [1, hidden] {
                            let lin = Linear::new(p, None, DataType::Float32)?;
                            RoutedWithShared::new(routed, gated, lin, DataType::Float32)?
                        } else {
                            RoutedWithShared::from_vector_gate(routed, gated, p, DataType::Float32)?
                        }
                    } else {
                        RoutedWithShared::ungated(routed, gated, DataType::Float32)?
                    }
                } else {
                    let shared_up = source_affine(tensors, &shared.up, used)?;
                    let shared_down = source_affine(tensors, &shared.down, used)?;
                    let plain = Mlp::new(shared_up, shared_down, shared.activation)?;
                    RoutedWithShared::ungated_plain(routed, plain, DataType::Float32)?
                };
                let module = module.with_sum_scale(shared.sum_scale)?;
                Ok((FeedForwardModule::RoutedShared(Box::new(module)), width))
            } else {
                Ok((FeedForwardModule::Routed(Box::new(routed)), width))
            }
        }
        FeedForwardWeights::XIelu {
            up,
            down,
            alpha_p,
            alpha_n,
            beta,
            eps,
        } => {
            let up = source_affine(tensors, up, used)?;
            let down = source_affine(tensors, down, used)?;
            require(
                "xIELU MLP residual",
                up.input_width() == hidden && down.output_width() == hidden,
                "xIELU MLP input/output must match the residual hidden width",
            )?;
            let resolve_alpha =
                |src: &XIeluAlphaSource, used: &mut BTreeSet<String>| -> Result<XIeluAlpha> {
                    match src {
                        XIeluAlphaSource::Tensor(name) => {
                            let p = source_parameter(tensors, name)?;
                            used.insert(name.clone());
                            Ok(XIeluAlpha::Parameter(p))
                        }
                        XIeluAlphaSource::Scalar(v) => Ok(XIeluAlpha::Scalar(*v)),
                    }
                };
            let ap = resolve_alpha(alpha_p, used)?;
            let an = resolve_alpha(alpha_n, used)?;
            let width = up.output_width();
            Ok((
                FeedForwardModule::XIelu(XIeluMlp::new(
                    up,
                    down,
                    ap,
                    an,
                    *beta,
                    *eps,
                    DataType::Float32,
                )?),
                width,
            ))
        }
    }
}
/// The one geometry validator shared by all input frontends. Wire field typing,
/// semantic-field closure and container source ranges are frontend obligations.
fn validate_normalization_slot(
    tensors: &BTreeMap<String, TensorBinding>,
    kind: NormalizationKind,
    slot: &NormalizationWeights,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    match slot {
        NormalizationWeights::Affine { scale, bias } => {
            require(
                scale,
                shape(tensors, scale)? == [hidden],
                &format!(
                    "actual normalization shape {:?} must have one scale per hidden width {hidden}",
                    shape(tensors, scale)?
                ),
            )?;
            used.insert(scale.clone());
            validate_norm_bias(tensors, kind, bias.as_deref(), hidden, used)
        }
        NormalizationWeights::NonAffine => require(
            "non-affine normalization",
            kind == NormalizationKind::Layer,
            &format!(
                "actual normalization kind {kind:?} has no admitted non-affine contract; use centered LayerNorm or provide the original RMS scale"
            ),
        ),
    }
}
pub fn resolve(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedDenseModel> {
    resolve_with_extensions(
        def,
        max_layers,
        max_tensors,
        BTreeMap::new(),
        BTreeMap::new(),
    )
}
pub(crate) fn resolve_with_single_head_layer_norms(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
) -> Result<ResolvedDenseModel> {
    resolve_with_extensions(
        def,
        max_layers,
        max_tensors,
        single_head_layer_norms,
        BTreeMap::new(),
    )
}
pub(crate) fn resolve_with_extensions(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
    attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
) -> Result<ResolvedDenseModel> {
    resolve_with_model_extensions(
        def,
        max_layers,
        max_tensors,
        single_head_layer_norms,
        attention_extensions,
        DenseModelExtensions::default(),
    )
}
pub(crate) fn resolve_with_model_extensions(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    mut single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
    mut attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
    model_extensions: DenseModelExtensions,
) -> Result<ResolvedDenseModel> {
    require(
        "layers",
        !def.layers.is_empty() && def.layers.len() <= max_layers,
        "layer count must be positive and within the configured construction bound",
    )?;
    require(
        "tensor inventory",
        def.tensors.len() <= max_tensors,
        "tensor inventory exceeds configured construction bound",
    )?;
    require(
        "hidden/context",
        def.hidden > 0 && def.max_sequence_length > 0,
        "hidden width and context length must be positive",
    )?;
    for (field, gain) in [
        ("embedding gain", def.embedding_gain),
        ("residual gain", def.residual_gain),
        ("logits gain", def.logits_gain),
    ] {
        if !gain.is_finite() {
            return Err(invalid(
                field,
                format!(
                    "actual gain {gain:?} must be finite; zero and signed finite gains are valid"
                ),
            ));
        }
    }
    for (layer, definition) in def.layers.iter().enumerate() {
        if def.residual_gain != 1. && definition.residual != ResidualKind::Sequential {
            return Err(invalid(
                "residual gain",
                format!(
                    "layer {layer} policy {:?} does not support actual gain {:?}; use identity gain or Sequential residuals",
                    definition.residual, def.residual_gain
                ),
            ));
        }
    }
    require(
        "norm epsilon",
        def.epsilon.is_finite() && def.epsilon > 0.,
        "normalization epsilon must be finite and positive",
    )?;
    if let PositionEncoding::Rotary {
        base,
        scale,
        cos_sin_scale,
        ..
    } = &def.position
        && !(base.is_finite()
            && *base > 0.
            && scale.is_finite()
            && *scale > 0.
            && cos_sin_scale.is_finite()
            && *cos_sin_scale > 0.)
    {
        return Err(invalid(
            "rotary parameters",
            format!(
                "base {base:?}, frequency scale {scale:?}, cos/sin amplitude {cos_sin_scale:?}: all must be finite and positive"
            ),
        ));
    }
    require(
        "attention scale",
        def.attention_scale.is_none_or(f32::is_finite),
        "attention scale must be finite",
    )?;
    for (field, cap) in [
        ("attention softcap", def.attention_softcap),
        ("final softcap", def.final_softcap),
    ] {
        if let Some(cap) = cap {
            Softcap::new(cap).map_err(|error| invalid(field, error))?;
        }
    }
    require(
        "cache dtype",
        matches!(
            def.cache_dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ),
        "cache must be float32/float16/bfloat16",
    )?;
    for (name, t) in &def.tensors {
        require(
            name,
            *name == t.name,
            "map key must identify its exact initializer binding",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "logical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.storage_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "physical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .is_some()
                && t.storage_shape
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .is_some(),
            "logical or physical weight element count overflows the host representation",
        )?;
        require(
            name,
            t.packed_format.is_some() || t.logical_shape == t.storage_shape,
            "unpacked logical and physical weight geometry must agree",
        )?;
    }
    let mut used = BTreeSet::new();
    let embedding = shape(&def.tensors, &def.weights.embedding)?;
    require(
        &def.weights.embedding,
        embedding.len() == 2 && embedding[1] == def.hidden,
        "embedding dimensions disagree with hidden width",
    )?;
    let input_vocab = embedding[0];
    used.insert(def.weights.embedding.clone());
    require(
        "input vocabulary",
        def.declared_input_vocab.is_none_or(|v| v == input_vocab),
        "declared vocabulary differs from actual embedding rows",
    )?;
    validate_normalization_slot(
        &def.tensors,
        def.normalization,
        &def.weights.output_norm,
        def.hidden,
        &mut used,
    )?;
    if let Some(slot) = &model_extensions.embedding_norm {
        validate_normalization_slot(&def.tensors, def.normalization, slot, def.hidden, &mut used)?;
    }
    let (output_vocab, output_width) = linear_shape(&def.tensors, &def.weights.output, &mut used)?;
    require(
        "output projection",
        output_width == def.hidden && output_vocab <= input_vocab,
        "output must project hidden width to actual admitted input IDs",
    )?;
    let mut layers = Vec::with_capacity(def.layers.len());
    for (ordinal, layer) in def.layers.into_iter().enumerate() {
        let finish = match layer.finish {
            FinishDefinition::FeedForward {
                weights,
                norm,
                post_norm,
                declared_width,
            } => {
                for slot in [&norm, &post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                let (mlp, width) = feed_forward(
                    &def.tensors,
                    &weights,
                    def.activation,
                    def.hidden,
                    &mut used,
                )?;
                require(
                    "declared feed forward",
                    declared_width.is_none_or(|declared| declared == width),
                    &format!(
                        "layer {ordinal}: declared feed-forward width {declared_width:?} differs from actual FFN width {width}"
                    ),
                )?;
                ResolvedFinish::FeedForward {
                    norm,
                    post_norm,
                    mlp: Box::new(mlp),
                }
            }
            FinishDefinition::PreserveInput => {
                require(
                    "preserved hidden residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: PreserveInput requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                ResolvedFinish::PreserveInput
            }
        };
        let attention = match layer.attention {
            AttentionDefinition::Causal(attention) => {
                let w = &attention;
                if let Some(limit) = w.qkv_clip {
                    require(
                        "QKV clip",
                        limit.is_finite() && limit >= 0.,
                        &format!(
                            "layer {ordinal}: actual symmetric QKV clip limit {limit:?} must be finite and nonnegative; use None to disable clipping"
                        ),
                    )?;
                }
                let qh = attention.query_heads;
                let kh = attention.kv_heads;
                require(
                    "attention heads",
                    qh > 0 && kh > 0 && qh % kh == 0,
                    "query/KV heads must be positive and integrally grouped",
                )?;
                let projection = source_projection(&def.tensors, &w.qkv, &mut used)?;
                let [q, k, v] = projection.output_widths();
                let qi = projection.input_width();
                require(
                    "query/key/value",
                    qi == def.hidden && q % qh == 0 && k % kh == 0 && v % kh == 0,
                    "projection inputs or output/head grouping disagree",
                )?;
                let width = q / qh;
                let value_width = v / kh;
                let q_val = qh * value_width;
                require(
                    "head width",
                    width > 0 && k / kh == width && value_width > 0,
                    "complete Q/K head widths must match and Q/K/V head widths must be positive",
                )?;
                if let QueryKeyNorm::PerHeadRms {
                    query,
                    key,
                    epsilon,
                } = &w.query_key_norm
                {
                    require(
                        "query/key norm epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "per-head RMS epsilon must be finite and positive",
                    )?;
                    for role in [query, key] {
                        require(
                            role,
                            shape(&def.tensors, role)? == [width],
                            "per-head query/key RMS scale must have exactly one value per head feature",
                        )?;
                        used.insert(role.clone());
                    }
                }
                let single_head_layer_norm = single_head_layer_norms.remove(&ordinal);
                require(
                    "query/key LayerNorm",
                    single_head_layer_norm.is_none()
                        || matches!(&w.query_key_norm, QueryKeyNorm::None),
                    &format!(
                        "layer {ordinal}: declare either a single-side scale or paired query/key normalization, not both"
                    ),
                )?;
                if let Some((scales, epsilon)) =
                    per_head_layer_scales(&w.query_key_norm, single_head_layer_norm.as_ref())
                {
                    require(
                        "query/key LayerNorm epsilon",
                        epsilon.is_finite() && epsilon > 0.,
                        "centered per-head normalization requires finite positive epsilon",
                    )?;
                    for (role, heads) in scales.into_iter().zip([qh, kh]) {
                        let Some(role) = role else { continue };
                        require(
                            role,
                            shape(&def.tensors, role)? == [heads, width],
                            "original head-specific LayerNorm scale must be [actual heads,head width]",
                        )?;
                        used.insert(role.to_owned());
                    }
                }
                if let QueryKeyNorm::FullRms {
                    query,
                    key,
                    epsilon,
                } = &w.query_key_norm
                {
                    require(
                        "full query/key RMS epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "full-width RMS normalization requires finite positive source epsilon",
                    )?;
                    for (role, extent) in [(query, q), (key, k)] {
                        require(
                            role,
                            shape(&def.tensors, role)? == [extent],
                            "full query/key RMS scales must match the entire actual projection width before head reshape",
                        )?;
                        used.insert(role.clone());
                    }
                }
                let ext = attention_extensions.remove(&ordinal).unwrap_or_default();
                let rotary_width = match (&def.position, ext.rotary) {
                    (_, LayerRotary::None) => None,
                    (PositionEncoding::Rotary { .. }, _) => {
                        if let LayerRotary::Custom { base, scale, .. } = ext.rotary {
                            require(
                                "custom layer rotary",
                                base.is_finite() && base > 0. && scale.is_finite() && scale > 0.,
                                "custom per-layer rotary requires finite positive base and scale",
                            )?;
                        }
                        let prefix = attention.rotary_width.unwrap_or(width);
                        require(
                            "rotary width",
                            prefix > 0 && prefix <= width && prefix.is_multiple_of(2),
                            "rotary prefix must be positive, even and no wider than the actual head",
                        )?;
                        Some(prefix)
                    }
                    (PositionEncoding::None, _) => {
                        require(
                            "position encoding",
                            attention.rotary_width.is_none(),
                            &format!(
                                "layer {ordinal}: no positional transform cannot consume rotary width {:?}; remove the incompatible rotary fact",
                                attention.rotary_width
                            ),
                        )?;
                        None
                    }
                    (PositionEncoding::LearnedAbsolute { .. }, _) => {
                        require(
                            "learned position policy",
                            attention.rotary_width.is_none(),
                            "learned absolute positions cannot declare a rotary prefix; remove the incompatible rotary fact",
                        )?;
                        None
                    }
                };
                if let Some(sinks) = &ext.sinks {
                    require(
                        sinks,
                        shape(&def.tensors, sinks)? == [qh],
                        "attention sinks must have one scalar logit per query head",
                    )?;
                    used.insert(sinks.clone());
                }
                if let Some(gate) = &ext.attn_gate {
                    let (go, gi) = linear_shape(&def.tensors, gate, &mut used)?;
                    require(
                        "attention gate",
                        gi == def.hidden && (go == q_val || go == qh),
                        "attention output gate must project residual hidden width to attention value width or query head count",
                    )?;
                }
                if let Some(sub_norm) = &ext.attention_sub_norm {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        sub_norm,
                        q_val,
                        &mut used,
                    )?;
                }
                if let Some(v_scale) = ext.attention_value_scale {
                    require(
                        "attention value scale",
                        v_scale.is_finite(),
                        "attention value scale must be finite",
                    )?;
                }
                if let Some(loop_norm) = &ext.loop_post_norm {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        loop_norm,
                        def.hidden,
                        &mut used,
                    )?;
                }
                if let Some((key, epsilon)) = &ext.weightless_q_weighted_k_rms {
                    require(
                        "query/key norm epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "per-head RMS epsilon must be finite and positive",
                    )?;
                    require(
                        key,
                        shape(&def.tensors, key)? == [width],
                        "per-head key RMS scale must have exactly one value per head feature",
                    )?;
                    used.insert(key.clone());
                }
                if let Some(post_qk) = &ext.post_rotary_qk_norm {
                    match post_qk {
                        QueryKeyNorm::PerHeadRms {
                            query,
                            key,
                            epsilon,
                        } => {
                            require(
                                "post-rotary query/key norm epsilon",
                                epsilon.is_finite() && *epsilon > 0.,
                                "post-rotary per-head RMS epsilon must be finite and positive",
                            )?;
                            for role in [query, key] {
                                require(
                                    role,
                                    shape(&def.tensors, role)? == [width],
                                    "post-rotary per-head RMS scales must match head width",
                                )?;
                                used.insert(role.clone());
                            }
                        }
                        QueryKeyNorm::FullRms {
                            query,
                            key,
                            epsilon,
                        } => {
                            require(
                                "post-rotary full query/key RMS epsilon",
                                epsilon.is_finite() && *epsilon > 0.,
                                "post-rotary full-width RMS epsilon must be finite and positive",
                            )?;
                            for (role, extent) in [(query, q), (key, k)] {
                                require(
                                    role,
                                    shape(&def.tensors, role)? == [extent],
                                    "post-rotary full query/key RMS scales must match projection width",
                                )?;
                                used.insert(role.clone());
                            }
                        }
                        QueryKeyNorm::PerHeadLayer { .. } | QueryKeyNorm::None => {}
                    }
                }
                if let Some(tuning) = ext.temp_tuning {
                    require(
                        "attention temperature tuning",
                        tuning.scale.is_finite()
                            && tuning.floor_scale.is_finite()
                            && tuning.floor_scale > 0.,
                        "attention temperature tuning requires finite scale and positive floor_scale",
                    )?;
                }
                require(
                    "declared head width",
                    attention.declared_key_width.is_none_or(|n| n == width)
                        && attention
                            .declared_value_width
                            .is_none_or(|n| n == value_width),
                    "declared head geometry differs from source projections",
                )?;
                let (o, oi) = linear_shape(&def.tensors, &attention.output, &mut used)?;
                require(
                    "attention output",
                    o == def.hidden && oi == q_val,
                    "attention projection does not match concatenated value heads/residual width",
                )?;

                require(
                    "residual normalization",
                    match layer.residual {
                        ResidualKind::Sequential => true,
                        ResidualKind::ParallelSharedNorm => {
                            w.norm.is_some()
                                && matches!(&finish, ResolvedFinish::FeedForward { norm: None, .. })
                        }
                        ResidualKind::ParallelDualNorm => {
                            w.norm.is_some()
                                && matches!(
                                    &finish,
                                    ResolvedFinish::FeedForward { norm: Some(_), .. }
                                )
                        }
                    },
                    &format!(
                        "layer {ordinal}: actual {:?} requires its declared complete causal/FFN normalization sources",
                        layer.residual
                    ),
                )?;
                for slot in [&w.norm, &w.post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                let (window, slopes) = match &attention.mask {
                    CausalMaskPolicy::AppendOrder { window } => (*window, None),
                    CausalMaskPolicy::PositionOrder { window, slopes } => {
                        (*window, slopes.as_ref())
                    }
                    CausalMaskPolicy::PrefixWindow { prefix, window } => {
                        nn::PrefixWindowMask::new(*prefix, *window)?;
                        (Some(*window), None)
                    }
                    CausalMaskPolicy::Chunked { chunk_size } => {
                        ChunkedAttentionMask::new(*chunk_size)?;
                        (Some(*chunk_size), None)
                    }
                };
                require(
                    "local attention window",
                    window.is_none_or(|n| n > 0 && i64::try_from(n).is_ok()),
                    &format!(
                        "layer {ordinal}: window {window:?} must be absent or positive and fit int64"
                    ),
                )?;
                if let Some(slopes) = slopes {
                    require(
                        "position bias head slopes",
                        slopes.len() == qh,
                        &format!(
                            "layer {ordinal}: {} slopes differ from actual {qh} query heads",
                            slopes.len()
                        ),
                    )?;
                    if let Some((index, value)) =
                        slopes.iter().enumerate().find(|(_, v)| !v.is_finite())
                    {
                        return Err(invalid(
                            "position bias head slopes",
                            format!(
                                "layer {ordinal}: slope {index} of {} is {value}; supply finite actual coefficients",
                                slopes.len()
                            ),
                        ));
                    }
                }
                let use_factors = !matches!(
                    ext.rotary,
                    LayerRotary::None
                        | LayerRotary::Custom {
                            use_model_factors: false,
                            ..
                        }
                );
                if use_factors
                    && let (PositionEncoding::Rotary { factors, .. }, Some(rotary_width)) =
                        (&def.position, rotary_width)
                {
                    for factor in factors.source_keys() {
                        require(
                            factor,
                            shape(&def.tensors, factor)? == [rotary_width / 2],
                            "rotary factors must have one value per consuming pair",
                        )?;
                        used.insert(factor.into());
                    }
                }

                ResolvedAttention::Causal(Box::new(ResolvedCausalAttention {
                    definition: *attention,
                    single_head_layer_norm,
                    extensions: ext,
                    projection,
                    rotary_width,
                    head_width: width,
                    value_width,
                }))
            }
            AttentionDefinition::Projection {
                norm,
                projection,
                post_norm,
            } => {
                require(
                    "projection residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: Projection requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                let (rows, columns) = linear_shape(&def.tensors, &projection, &mut used)?;
                require(
                    &projection.weight,
                    rows == def.hidden && columns == def.hidden,
                    &format!(
                        "layer {ordinal}: actual projection [{rows},{columns}] must map hidden width {} to itself",
                        def.hidden
                    ),
                )?;
                for slot in [&norm, &post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                ResolvedAttention::Projection {
                    norm,
                    projection,
                    post_norm,
                }
            }
            AttentionDefinition::Absent => {
                require(
                    "absent attention residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: Absent attention requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                ResolvedAttention::Absent
            }
        };
        layers.push(DenseLayer {
            residual: layer.residual,
            attention,
            finish,
        });
    }
    if let Some((&layer, _)) = single_head_layer_norms.first_key_value() {
        return Err(invalid(
            "query/key LayerNorm",
            format!(
                "layer {layer} has a single-side scale but is not a declared causal layer; attach it only to its original causal projection"
            ),
        ));
    }
    if let Some((&layer, _)) = attention_extensions.first_key_value() {
        return Err(invalid(
            "attention extensions",
            format!("layer {layer} has attention extensions but is not a declared causal layer"),
        ));
    }
    if let PositionEncoding::LearnedAbsolute { embedding } = &def.position {
        require(
            embedding,
            shape(&def.tensors, embedding)? == [def.max_sequence_length, def.hidden],
            "learned position table must preserve the full original [source_context,hidden] geometry; do not truncate it to the task context cap",
        )?;
        used.insert(embedding.clone());
    }
    for key in def.tensors.keys() {
        require(
            key,
            used.contains(key),
            "initializer has no semantic role in the selected dense topology",
        )?;
    }
    Ok(ResolvedDenseModel {
        normalization: def.normalization,
        embedding_norm: model_extensions.embedding_norm,
        embedding_gain: def.embedding_gain,
        residual_gain: def.residual_gain,
        logits_gain: def.logits_gain,
        hidden: def.hidden,
        max_sequence_length: def.max_sequence_length,
        input_vocab,
        output_vocab,
        layers,
        epsilon: def.epsilon,
        position: def.position,
        attention_scale: def.attention_scale,
        attention_softcap: def.attention_softcap,
        final_softcap: def.final_softcap,
        cache_dtype: def.cache_dtype,
        weights: def.weights,
        tensors: def.tensors,
    })
}

fn parameter(c: &ResolvedDenseModel, name: &str) -> Result<Parameter> {
    c.tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| invalid(name, "validated parameter is absent"))
}
fn normalization(
    c: &ResolvedDenseModel,
    slot: &NormalizationWeights,
) -> Result<NormalizationModule> {
    let (scale, bias) = match slot {
        NormalizationWeights::NonAffine => {
            require(
                "non-affine normalization",
                c.normalization == NormalizationKind::Layer,
                "resolved non-affine slot requires centered LayerNorm; rebuild a valid typed definition",
            )?;
            return Ok(NormalizationModule::Layer(LayerNorm::without_affine(
                c.epsilon,
                DataType::Float32,
            )?));
        }
        NormalizationWeights::Affine { scale, bias } => (parameter(c, scale)?, bias.as_deref()),
    };
    match c.normalization {
        NormalizationKind::Rms => Ok(NormalizationModule::Rms(RmsNorm::new(
            scale,
            c.epsilon,
            DataType::Float32,
        )?)),
        NormalizationKind::Layer => Ok(NormalizationModule::Layer(LayerNorm::new(
            scale,
            bias.map(|n| parameter(c, n)).transpose()?,
            c.epsilon,
            DataType::Float32,
        )?)),
    }
}
fn affine(c: &ResolvedDenseModel, binding: &LinearWeights) -> Result<Linear> {
    Linear::new(
        parameter(c, &binding.weight)?,
        binding.bias.as_ref().map(|n| parameter(c, n)).transpose()?,
        DataType::Float32,
    )
}
#[derive(Clone)]
pub(crate) struct Rotary {
    frequencies: TensorData,
    factors: Option<Parameter>,
    cos_sin_scale: f32,
    scale: f32,
    width: i64,
    layout: RotaryLayout,
    sections: Option<[usize; 3]>,
}
impl Rotary {
    pub(crate) fn new(
        width: usize,
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        factors: Option<Parameter>,
        cos_sin_scale: f32,
    ) -> Result<Self> {
        if !(width > 0
            && width.is_multiple_of(2)
            && i64::try_from(width).is_ok()
            && base.is_finite()
            && base > 0.
            && scale.is_finite()
            && scale > 0.
            && cos_sin_scale.is_finite()
            && cos_sin_scale > 0.)
        {
            return Err(invalid(
                "rotary geometry",
                format!(
                    "width {width}, base {base:?}, frequency scale {scale:?}, cos/sin amplitude {cos_sin_scale:?}: require a positive even int64 width and finite positive base/scale/amplitude"
                ),
            ));
        }
        if let Some(p) = &factors {
            p.validate_geometry()?;
            require(
                "rotary factors",
                p.binding().logical_shape == [width / 2],
                "original rotary factor count must match the consuming prefix",
            )?;
        }
        let mut frequencies = Vec::new();
        frequencies
            .try_reserve_exact((width / 2).checked_mul(4).ok_or_else(|| {
                invalid(
                    "rotary constants",
                    "frequency byte extent overflows the platform",
                )
            })?)
            .map_err(|e| {
                invalid(
                    "rotary constants",
                    format!("allocate bounded numeric scratch: {e}"),
                )
            })?;
        frequencies.extend(
            (0..width / 2)
                .flat_map(|f| (base.powf(-2. * f as f64 / width as f64) as f32).to_le_bytes()),
        );
        Ok(Self {
            frequencies: TensorData::from_raw(DataType::Float32, vec![width / 2], frequencies),
            factors,
            cos_sin_scale,
            scale,
            width: width as i64,
            layout,
            sections: None,
        })
    }
    pub(crate) fn new_yarn(
        width: usize,
        base: f64,
        factor: f32,
        yarn: (usize, f32, f32, f32),
        layout: RotaryLayout,
    ) -> Result<Self> {
        let (orig_ctx, beta_fast, beta_slow, cos_sin_scale) = yarn;
        if !(width > 0
            && width.is_multiple_of(2)
            && i64::try_from(width).is_ok()
            && base.is_finite()
            && base > 1.
            && factor.is_finite()
            && factor > 0.
            && orig_ctx > 0
            && beta_fast.is_finite()
            && beta_slow.is_finite()
            && cos_sin_scale.is_finite()
            && cos_sin_scale > 0.)
        {
            return Err(invalid(
                "rotary yarn geometry",
                format!(
                    "width {width}, base {base:?}, factor {factor:?}, orig_ctx {orig_ctx}, beta_fast {beta_fast:?}, beta_slow {beta_slow:?}, cos_sin_scale {cos_sin_scale:?}"
                ),
            ));
        }
        let half = width / 2;
        let corr_dim = |n_rot: f64| -> f64 {
            (width as f64) * ((orig_ctx as f64) / (n_rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corr_dim(f64::from(beta_fast)).floor().max(0.0);
        let high = corr_dim(f64::from(beta_slow))
            .ceil()
            .min(half.saturating_sub(1) as f64);
        let denom = if (high - low).abs() < 0.001 {
            0.001
        } else {
            high - low
        };
        let mut frequencies = Vec::with_capacity(half * 4);
        let factor_f64 = f64::from(factor);
        for i in 0..half {
            let freq_base = base.powf(-2.0 * (i as f64) / (width as f64));
            let ramp = (((i as f64) - low) / denom).clamp(0.0, 1.0);
            let freq = (freq_base / factor_f64) * ramp + freq_base * (1.0 - ramp);
            frequencies.extend_from_slice(&(freq as f32).to_le_bytes());
        }
        Ok(Self {
            frequencies: TensorData::from_raw(DataType::Float32, vec![half], frequencies),
            factors: None,
            cos_sin_scale,
            // Factor is already baked into the per-dimension YaRN frequencies.
            scale: 1.0,
            width: width as i64,
            layout,
            sections: None,
        })
    }
    pub(crate) fn phases(
        &self,
        op: &mut OpBuilder<'_>,
        positions: &Value,
    ) -> Result<(Value, Value)> {
        let mut key = Vec::with_capacity(64 + self.frequencies.data.len());
        key.extend_from_slice(b"rotary_phases\0");
        key.extend_from_slice(&self.scale.to_bits().to_le_bytes());
        key.extend_from_slice(&self.cos_sin_scale.to_bits().to_le_bytes());
        key.extend_from_slice(&(self.frequencies.data.len() as u64).to_le_bytes());
        key.extend_from_slice(&self.frequencies.data);
        if let Some(factors) = &self.factors {
            let b = factors.binding();
            key.push(1);
            key.extend_from_slice(&(b.name.len() as u64).to_le_bytes());
            key.extend_from_slice(b.name.as_bytes());
            key.extend_from_slice(&(b.storage_dtype as u32).to_le_bytes());
            key.extend_from_slice(&(b.storage_shape.len() as u64).to_le_bytes());
            for &dim in &b.storage_shape {
                key.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            key.extend_from_slice(&(b.logical_shape.len() as u64).to_le_bytes());
            for &dim in &b.logical_shape {
                key.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            match &b.packed_format {
                Some(fmt) => {
                    key.push(1);
                    key.extend_from_slice(&(fmt.len() as u64).to_le_bytes());
                    key.extend_from_slice(fmt.as_bytes());
                }
                None => key.push(0),
            }
        } else {
            key.push(0);
        }
        if let Some(sections) = self.sections {
            key.push(1);
            for section in sections {
                key.extend_from_slice(&section.to_le_bytes());
            }
        }

        op.memo_pair(positions, key, |op| {
            let positions = op.cast(positions, DataType::Float32)?;
            let scaled = if self.scale == 1.0 {
                positions
            } else {
                op.onnx(
                    "Div",
                    &[Input::Value(&positions), Input::F32(self.scale)],
                    &[],
                )?
            };
            let column = op.onnx(
                "Unsqueeze",
                &[Input::Value(&scaled), Input::Ints(&[-1])],
                &[],
            )?;
            let mut frequencies = op.constant(&self.frequencies)?;
            if let Some(factors) = &self.factors {
                let factors = nn::read_parameter(op, factors, DataType::Float32)?;
                frequencies = op.div(&frequencies, &factors)?;
            }
            let angles = if let Some(sections) = self.sections {
                let mut start = 0i64;
                let mut bands = Vec::new();
                for (axis, pairs) in sections.into_iter().enumerate() {
                    if pairs == 0 {
                        continue;
                    }
                    let position = op.onnx(
                        "Gather",
                        &[(&column).into(), Input::I64(axis as i64)],
                        &[("axis", Attribute::Int(0))],
                    )?;
                    let end = start + pairs as i64;
                    let frequency = op.onnx(
                        "Slice",
                        &[
                            (&frequencies).into(),
                            Input::Ints(&[start]),
                            Input::Ints(&[end]),
                        ],
                        &[],
                    )?;
                    bands.push(op.mul(&position, &frequency)?);
                    start = end;
                }
                let inputs = bands.iter().map(Input::Value).collect::<Vec<_>>();
                op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?
            } else {
                op.mul(&column, &frequencies)?
            };
            let mut cos = op.unary("Cos", &angles)?;
            let mut sin = op.unary("Sin", &angles)?;
            if self.cos_sin_scale != 1. {
                cos = op.onnx(
                    "Mul",
                    &[Input::Value(&cos), Input::F32(self.cos_sin_scale)],
                    &[],
                )?;
                sin = op.onnx(
                    "Mul",
                    &[Input::Value(&sin), Input::F32(self.cos_sin_scale)],
                    &[],
                )?;
            }
            Ok((cos, sin))
        })
    }
    pub(crate) fn rotate(
        &self,
        op: &mut OpBuilder<'_>,
        value: &Value,
        cos: &Value,
        sin: &Value,
        heads: usize,
    ) -> Result<Value> {
        op.onnx(
            "RotaryEmbedding",
            &[Input::Value(value), Input::Value(cos), Input::Value(sin)],
            &[
                ("num_heads", Attribute::Int(heads as i64)),
                ("rotary_embedding_dim", Attribute::Int(self.width)),
                ("interleaved", Attribute::Int(self.layout.interleaved())),
            ],
        )
    }
}
/// Explicit geometry, storage and attention semantics for the shared operation.
#[derive(Clone, Copy)]
pub(crate) struct CausalAttentionOptions<'a> {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub cache_dtype: DataType,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
    pub sinks: Option<&'a Parameter>,
    pub mask: CausalAttentionMask<'a>,
}
#[derive(Clone, Copy)]
pub(crate) enum CausalAttentionMask<'a> {
    AppendOrder {
        window: Option<&'a SlidingWindowMask>,
    },
    AppendOrderMasked {
        mask: &'a Value,
        window: Option<&'a SlidingWindowMask>,
    },
    PositionOrder {
        window: Option<&'a SlidingWindowMask>,
        mask: &'a nn::PositionCausalMask,
        positions: &'a Value,
        history: &'a Value,
    },
    PrefixWindow {
        mask: &'a nn::PrefixWindowMask,
        positions: &'a Value,
        history: &'a Value,
    },
    Chunked {
        mask: &'a ChunkedAttentionMask,
    },
}
/// Format-independent causal Attention and cache storage boundary.
pub(crate) fn causal_attention(
    op: &mut OpBuilder<'_>,
    query: Value,
    mut key: Value,
    mut value: Value,
    cache: KvValues,
    options: CausalAttentionOptions<'_>,
) -> Result<(Value, KvValues)> {
    let CausalAttentionOptions {
        query_heads,
        kv_heads,
        cache_dtype,
        scale,
        softcap,
        sinks,
        mask,
    } = options;
    let (mut past_key, mut past_value) = (cache.key, cache.value);
    if cache_dtype != DataType::Float32 {
        let stored = op.cast(&key, cache_dtype)?;
        key = op.cast(&stored, DataType::Float32)?;
        let stored = op.cast(&value, cache_dtype)?;
        value = op.cast(&stored, DataType::Float32)?;
        past_key = op.cast(&past_key, DataType::Float32)?;
        past_value = op.cast(&past_value, DataType::Float32)?;
    }
    // Attention distributes sqrt(scale) over Q and K. Retain a signed
    // source coefficient by moving only its exact sign onto Q; an explicit
    // zero must not be confused with an operator's default-scale sentinel.
    // Positive and absent scales keep their original graph unchanged.
    let (query, scale) = match scale {
        Some(0.) => (
            op.onnx("Mul", &[Input::Value(&query), Input::F32(0.)], &[])?,
            Some(1.),
        ),
        Some(scale) if scale < 0. => (op.unary("Neg", &query)?, Some(-scale)),
        scale => (query, scale),
    };
    let (window, left_window_size, is_causal) = match mask {
        CausalAttentionMask::AppendOrder { window } => (
            window
                .map(|mask| {
                    mask.forward(
                        op,
                        WindowInputs {
                            query: query.clone(),
                            past_key: past_key.clone(),
                        },
                    )
                })
                .transpose()?,
            None,
            1,
        ),
        CausalAttentionMask::AppendOrderMasked { mask, window } => (
            Some(mask.clone()),
            window.map(|w| (w.width() - 1) as i64),
            1,
        ),
        CausalAttentionMask::PositionOrder {
            window,
            mask,
            positions,
            history,
        } => {
            let position = mask.forward(
                op,
                nn::PositionBiasInputs {
                    query_positions: positions.clone(),
                    key_positions: history.clone(),
                },
            )?;
            let position = match window {
                Some(window) => {
                    let keep = window.forward(
                        op,
                        WindowInputs {
                            query: query.clone(),
                            past_key: past_key.clone(),
                        },
                    )?;
                    position.intersect(op, keep)?
                }
                None => position,
            };
            (Some(position.into_value()), None, 0)
        }
        CausalAttentionMask::PrefixWindow {
            mask,
            positions,
            history,
        } => (
            Some(mask.batched(
                op,
                nn::PositionBiasInputs {
                    query_positions: positions.clone(),
                    key_positions: history.clone(),
                },
            )?),
            None,
            0,
        ),
        CausalAttentionMask::Chunked { mask } => (
            Some(mask.forward(
                op,
                WindowInputs {
                    query: query.clone(),
                    past_key: past_key.clone(),
                },
            )?),
            None,
            1,
        ),
    };
    let mut attributes = vec![
        ("is_causal", Attribute::Int(is_causal)),
        ("q_num_heads", Attribute::Int(query_heads as i64)),
        ("kv_num_heads", Attribute::Int(kv_heads as i64)),
    ];
    if let Some(left) = left_window_size {
        attributes.push(("left_window_size", Attribute::Int(left)));
    }
    if let Some(scale) = scale {
        attributes.push(("scale", Attribute::Float(scale)));
    }
    if let Some(cap) = softcap {
        attributes.push(("softcap", Attribute::Float(cap)));
    }
    let output_count = if sinks.is_some() {
        // qk_matmul_output_mode = 2 yields post-mask, post-softcap logits [B, H_q, T_q, T_kv]
        // so attention sinks apply the exact identity:
        //   O_sink = sigmoid(logsumexp(scores, -1) - sink_h) * O_no_sink
        attributes.push(("qk_matmul_output_mode", Attribute::Int(2)));
        4
    } else {
        3
    };
    let mut attended = op
        .onnx_multi(
            "Attention",
            output_count,
            &[
                Input::Value(&query),
                Input::Value(&key),
                Input::Value(&value),
                window.as_ref().map_or(Input::Missing, Input::Value),
                Input::Value(&past_key),
                Input::Value(&past_value),
            ],
            &attributes,
        )?
        .into_iter();
    let mut context = attended
        .next()
        .ok_or_else(|| invalid("attention", "canonical operator omitted context"))?;
    let mut key = attended
        .next()
        .ok_or_else(|| invalid("attention", "canonical operator omitted present key"))?;
    let mut value = attended
        .next()
        .ok_or_else(|| invalid("attention", "canonical operator omitted present value"))?;
    if let Some(sinks) = sinks {
        let scores = attended.next().ok_or_else(|| {
            invalid(
                "attention",
                "canonical operator omitted qk scores for sinks",
            )
        })?;
        let lse = op.onnx(
            "ReduceLogSumExp",
            &[Input::Value(&scores), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let sink_logits = nn::read_parameter(op, sinks, DataType::Float32)?;
        let sink_logits = op.reshape_to(&sink_logits, &[1, query_heads as i64, 1, 1])?;
        let diff = op.sub(&lse, &sink_logits)?;
        let gate = op.unary("Sigmoid", &diff)?;
        let gate = op.transpose(&gate, &[0, 2, 1, 3])?;
        let ctx_4d = op.reshape_to(&context, &[0, 0, query_heads as i64, -1])?;
        let gated = op.mul(&ctx_4d, &gate)?;
        context = op.reshape_to(&gated, &[0, 0, -1])?;
    }
    if cache_dtype != DataType::Float32 {
        key = op.cast(&key, cache_dtype)?;
        value = op.cast(&value, cache_dtype)?;
    }
    Ok((context, KvValues { key, value }))
}
fn apply_gain(op: &mut OpBuilder<'_>, value: Value, gain: f32) -> Result<Value> {
    if gain == 1. {
        Ok(value)
    } else {
        op.onnx("Mul", &[Input::Value(&value), Input::F32(gain)], &[])
    }
}
/// Borrowed execution policy for the one sequential residual/FFN envelope.
pub(crate) enum SequentialFinish<'a, N, F> {
    FeedForward {
        norm: Option<&'a N>,
        mlp: &'a F,
        post: Option<&'a N>,
    },
    PreserveInput,
}
pub(crate) fn sequential_finish<N, F>(
    op: &mut OpBuilder<'_>,
    residual: Value,
    branch: Option<Value>,
    finish: SequentialFinish<'_, N, F>,
    gain: f32,
) -> Result<Value>
where
    N: Module<Inputs = Value, Outputs = Value>,
    F: Module<Inputs = Value, Outputs = Value>,
{
    match finish {
        SequentialFinish::PreserveInput => Ok(residual),
        SequentialFinish::FeedForward { norm, mlp, post } => {
            let residual = match branch {
                Some(branch) => {
                    let branch = apply_gain(op, branch, gain)?;
                    op.add(&residual, &branch)?
                }
                None => residual,
            };
            let unit = match norm {
                Some(norm) => op.with_scope("post_attention_layernorm", |op| {
                    norm.forward(op, residual.clone())
                })?,
                None => residual.clone(),
            };
            let branch = op.with_scope("mlp", |op| mlp.forward(op, unit))?;
            let branch = match post {
                Some(norm) => {
                    op.with_scope("post_feedforward_layernorm", |op| norm.forward(op, branch))?
                }
                None => branch,
            };
            let branch = apply_gain(op, branch, gain)?;
            op.add(&residual, &branch)
        }
    }
}
#[derive(Clone, Copy)]
enum NormalizationExtent {
    HeadFeatures,
    FullProjection,
}
#[derive(Clone)]
struct QueryKeyNormalizer {
    extent: NormalizationExtent,
    query: Option<NormalizationModule>,
    key: Option<NormalizationModule>,
}
impl QueryKeyNormalizer {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        query: Value,
        key: Value,
        qh: usize,
        kh: usize,
        width: usize,
    ) -> Result<(Value, Value)> {
        if matches!(self.extent, NormalizationExtent::FullProjection) {
            let query = match &self.query {
                Some(norm) => norm.forward(op, query)?,
                None => query,
            };
            let key = match &self.key {
                Some(norm) => norm.forward(op, key)?,
                None => key,
            };
            return Ok((query, key));
        }
        let mut normalize = |value: Value, norm: &Option<NormalizationModule>, heads| {
            if let Some(norm) = norm {
                let value = op.reshape_to(&value, &[0, 0, heads as i64, width as i64])?;
                let value = norm.forward(op, value)?;
                op.reshape_to(&value, &[0, 0, -1])
            } else {
                Ok(value)
            }
        };
        let query = normalize(query, &self.query, qh)?;
        let key = normalize(key, &self.key, kh)?;
        Ok((query, key))
    }
}
#[derive(Clone)]
pub struct KvValues {
    pub key: Value,
    pub value: Value,
}
/// One real graph-owned position-history tensor, never reconstructed from length.
#[derive(Clone)]
pub struct PositionHistory {
    value: Value,
}
impl PositionHistory {
    pub fn new(op: &OpBuilder<'_>, value: Value) -> Result<Self> {
        let info = op.type_info(&value)?;
        if !info.is_some_and(|t| t.dtype == DataType::Int32 && t.rank() == 2) {
            return Err(invalid(
                "position history",
                format!(
                    "actual type {info:?}; require Int32 [batch,past_tokens] owned by this graph"
                ),
            ));
        }
        Ok(Self { value })
    }
    pub fn value(&self) -> &Value {
        &self.value
    }
    fn validate(&self, op: &OpBuilder<'_>, positions: &Value, caches: &[KvValues]) -> Result<()> {
        let history = op
            .type_info(&self.value)?
            .ok_or_else(|| invalid("position history", "missing declared type"))?;
        let current = op
            .type_info(positions)?
            .ok_or_else(|| invalid("position coordinates", "missing declared type"))?;
        if current.dtype != DataType::Int32
            || current.rank() != 2
            || history.dtype != DataType::Int32
            || history.rank() != 2
            || current.shape[0] != history.shape[0]
        {
            return Err(invalid(
                "position history",
                format!(
                    "current {:?} {:?}, history {:?} {:?}; require same actual Int32 batch extent/symbol and rank2",
                    current.dtype, current.shape, history.dtype, history.shape
                ),
            ));
        }
        for (index, cache) in caches.iter().enumerate() {
            for (role, value) in [("key", &cache.key), ("value", &cache.value)] {
                let info = op.type_info(value)?.ok_or_else(|| {
                    invalid(
                        "position history",
                        format!("cache {index} {role} has no declared type"),
                    )
                })?;
                if info.rank() != 4
                    || info.shape[0] != history.shape[0]
                    || info.shape[2] != history.shape[1]
                {
                    return Err(invalid(
                        "position history",
                        format!(
                            "actual cache {index} {role} {:?} and history {:?} must share exact batch/past extent or symbol; do not mask a mismatched history",
                            info.shape, history.shape
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}
pub struct DenseInputs {
    pub embeddings: Value,
    pub positions: Value,
    pub caches: Vec<KvValues>,
    pub position_history: Option<PositionHistory>,
}
pub struct DenseOutputs {
    pub logits: Value,
    pub hidden: Value,
    pub caches: Vec<KvValues>,
    pub position_history: Option<PositionHistory>,
}
struct BlockInputs {
    hidden: Value,
    positions: Value,
    cache: Option<KvValues>,
    position_history: Option<Value>,
    attention_mask: Option<Value>,
    fixed_write: Option<Value>,
}
struct BlockOutputs {
    hidden: Value,
    cache: Option<KvValues>,
}
#[derive(Clone)]
struct RotarySpec {
    width: usize,
    base: f64,
    scale: f32,
    layout: RotaryLayout,
    cos_sin_scale: f32,
    factors: RotaryFactorParameters,
}
#[derive(Clone)]
enum RotaryFactorParameters {
    None,
    Static(Parameter),
    ContextSelected {
        short: Parameter,
        long: Parameter,
        original_context: std::num::NonZeroUsize,
    },
    Yarn {
        orig_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
    },
}
impl RotarySpec {
    fn lower(&self, capacity: std::num::NonZeroUsize) -> Result<Rotary> {
        if let RotaryFactorParameters::Yarn {
            orig_ctx,
            beta_fast,
            beta_slow,
        } = self.factors
        {
            return Rotary::new_yarn(
                self.width,
                self.base,
                self.scale,
                (orig_ctx, beta_fast, beta_slow, self.cos_sin_scale),
                self.layout,
            );
        }
        let selected = match &self.factors {
            RotaryFactorParameters::None => None,
            RotaryFactorParameters::Static(source) => Some(source.clone()),
            RotaryFactorParameters::ContextSelected {
                short,
                long,
                original_context,
            } => Some(
                if capacity.get() > original_context.get() {
                    long
                } else {
                    short
                }
                .clone(),
            ),
            RotaryFactorParameters::Yarn { .. } => unreachable!(),
        };
        Rotary::new(
            self.width,
            self.base,
            self.scale,
            self.layout,
            selected,
            self.cos_sin_scale,
        )
    }
}
#[derive(Clone)]
enum ResolvedCausalMask {
    AppendOrder {
        window: Option<SlidingWindowMask>,
    },
    PositionOrder {
        window: Option<SlidingWindowMask>,
        mask: nn::PositionCausalMask,
    },
    PrefixWindow(nn::PrefixWindowMask),
    Chunked(ChunkedAttentionMask),
}
#[derive(Clone)]
struct CausalBlock {
    qkv_clip: Option<f32>,
    mask: ResolvedCausalMask,
    attention_norm: Option<NormalizationModule>,
    attention_sub_norm: Option<NormalizationModule>,
    attention_post_norm: Option<NormalizationModule>,
    attention_softcap: Option<f32>,
    qkv: Projection3,
    output: Linear,
    query_key_normalizer: Option<QueryKeyNormalizer>,
    post_rotary_qk_normalizer: Option<QueryKeyNormalizer>,
    rotary: Option<RotarySpec>,
    temp_tuning: Option<AttentionTempTuning>,
    post_rotary_qk_norm_epsilon: Option<f32>,
    sinks: Option<Parameter>,
    attn_gate: Option<Linear>,
    query_heads: usize,
    kv_heads: usize,
    width: usize,
    value_width: usize,
    cache_dtype: DataType,
    attention_scale: Option<f32>,
    attention_value_scale: Option<f32>,
}
impl CausalBlock {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs,
        rotary: Option<&Rotary>,
        need_branch: bool,
    ) -> Result<(Option<Value>, Value, KvValues)> {
        let normalized = match &self.attention_norm {
            Some(norm) => op.with_scope("input_layernorm", |op| {
                norm.forward(op, input.hidden.clone())
            })?,
            None => input.hidden.clone(),
        };
        let (projected, cache) = op.with_scope("self_attn", |op| {
            let projected = op.with_scope("qkv_proj", |op| {
                self.qkv.forward(op, normalized.clone())
            })?;
            let (mut query, mut key, mut value) =
                (projected.query, projected.key, projected.value);
            if let Some(limit) = self.qkv_clip {
                for tensor in [&mut query, &mut key, &mut value] {
                    *tensor = op.onnx(
                        "Clip",
                        &[Input::Value(tensor), Input::F32(-limit), Input::F32(limit)],
                        &[],
                    )?;
                }
            }
            if let Some(norm) = &self.query_key_normalizer {
                (query, key) = op.with_scope("qk_norm", |op| {
                    norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)
                })?;
            }
            if let Some(rotary) = rotary {
                (query, key) = op.with_scope("rotary_emb", |op| {
                    let (cos, sin) = rotary.phases(op, &input.positions)?;
                    let query = rotary.rotate(op, &query, &cos, &sin, self.query_heads)?;
                    let key = rotary.rotate(op, &key, &cos, &sin, self.kv_heads)?;
                    Ok((query, key))
                })?;
            }
            if let Some(norm) = &self.post_rotary_qk_normalizer {
                (query, key) = op.with_scope("post_rotary_qk_norm", |op| {
                    norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)
                })?;
            }
            if let Some(eps) = self.post_rotary_qk_norm_epsilon {
                (query, key) = op.with_scope("post_rotary_qk_norm", |op| {
                    let rms_per_head =
                        |op: &mut OpBuilder<'_>, val: Value, heads: usize| -> Result<Value> {
                            let reshaped = op.reshape_to(
                                &val,
                                &[0, 0, heads as i64, self.width as i64],
                            )?;
                            let sq = op.mul(&reshaped, &reshaped)?;
                            let mean_sq = op.onnx(
                                "ReduceMean",
                                &[Input::Value(&sq), Input::Ints(&[-1])],
                                &[("keepdims", Attribute::Int(1))],
                            )?;
                            let var_eps = op.onnx(
                                "Add",
                                &[Input::Value(&mean_sq), Input::F32(eps)],
                                &[],
                            )?;
                            let denom = op.unary("Sqrt", &var_eps)?;
                            let normed = op.onnx(
                                "Div",
                                &[Input::Value(&reshaped), Input::Value(&denom)],
                                &[],
                            )?;
                            op.reshape_to(&normed, &[0, 0, -1])
                        };
                    let q = rms_per_head(op, query, self.query_heads)?;
                    let k = rms_per_head(op, key, self.kv_heads)?;
                    Ok((q, k))
                })?;
            }
            if let Some(tuning) = self.temp_tuning {
                query = op.with_scope("temp_tuning", |op| {
                    // Llama 4 temperature tuning:
                    //   scale(pos) = log(floor((pos + 1) / floor_scale) + 1) * attn_scale + 1
                    let pos_f32 = op.cast(&input.positions, DataType::Float32)?;
                    let pos_p1 = op.onnx("Add", &[Input::Value(&pos_f32), Input::F32(1.)], &[])?;
                    let bucket = op.onnx(
                        "Div",
                        &[Input::Value(&pos_p1), Input::F32(tuning.floor_scale)],
                        &[],
                    )?;
                    let bucket = op.unary("Floor", &bucket)?;
                    let bucket_p1 = op.onnx("Add", &[Input::Value(&bucket), Input::F32(1.)], &[])?;
                    let log_term = op.unary("Log", &bucket_p1)?;
                    let scaled = op.onnx(
                        "Mul",
                        &[Input::Value(&log_term), Input::F32(tuning.scale)],
                        &[],
                    )?;
                    let factor = op.onnx("Add", &[Input::Value(&scaled), Input::F32(1.)], &[])?;
                    let factor = op.onnx("Unsqueeze", &[Input::Value(&factor), Input::Ints(&[-1])], &[])?;
                    op.mul(&query, &factor)
                })?;
            }
            let cache = input.cache.ok_or_else(|| {
                invalid("cache participant", "causal stage requires its actual ordered key/value pair")
            })?;
            let (mut context, cache) = if let Some(write) = input.fixed_write.as_ref() {
                let geometry = super::fixed_attention::Geometry {
                    heads: self.query_heads,
                    kv_heads: self.kv_heads,
                    head_width: self.width,
                    cache_dtype: self.cache_dtype,
                };
                let mask = input.attention_mask.as_ref()
                    .ok_or_else(|| invalid("fixed KV", "missing causal mask"))?;
                geometry.forward(op, crate::nn::ProjectionValues { query, key, value }, write, mask, cache)?
            } else {
                causal_attention(
                    op,
                    query,
                    key,
                    value,
                    cache,
                    CausalAttentionOptions {
                        query_heads: self.query_heads,
                        kv_heads: self.kv_heads,
                        cache_dtype: self.cache_dtype,
                        scale: self.attention_scale,
                        softcap: self.attention_softcap,
                        sinks: self.sinks.as_ref(),
                        mask: match &self.mask {
                            ResolvedCausalMask::AppendOrder { window } => {
                                if let Some(mask) = input.attention_mask.as_ref() {
                                    CausalAttentionMask::AppendOrderMasked {
                                        mask,
                                        window: window.as_ref(),
                                    }
                                } else {
                                    CausalAttentionMask::AppendOrder {
                                        window: window.as_ref(),
                                    }
                                }
                            }
                            ResolvedCausalMask::PositionOrder { window, mask } => {
                                CausalAttentionMask::PositionOrder {
                                    window: window.as_ref(),
                                    mask,
                                    positions: &input.positions,
                                    history: input.position_history.as_ref().ok_or_else(|| {
                                        invalid(
                                            "position history",
                                            "validated position-ordered block lost its actual history",
                                        )
                                    })?,
                                }
                            }
                            ResolvedCausalMask::PrefixWindow(mask) => {
                                CausalAttentionMask::PrefixWindow {
                                    mask,
                                    positions: &input.positions,
                                    history: input.position_history.as_ref().ok_or_else(|| {
                                        invalid(
                                            "position history",
                                            "prefix-window attention requires K/V-aligned absolute coordinates",
                                        )
                                    })?,
                                }
                            }
                            ResolvedCausalMask::Chunked(mask) => {
                                CausalAttentionMask::Chunked { mask }
                            }
                        },
                    },
                )?
            };
            let projected = if need_branch {
                if let Some(attn_gate) = &self.attn_gate {
                    let gate = op.with_scope("attn_gate", |op| {
                        let g = attn_gate.forward(op, normalized.clone())?;
                        op.unary("Sigmoid", &g)
                    })?;
                    if attn_gate.output_width() == self.query_heads && self.value_width > 1 {
                        let ctx_4d = op.reshape_to(
                            &context,
                            &[0, 0, self.query_heads as i64, self.value_width as i64],
                        )?;
                        let gate_4d =
                            op.reshape_to(&gate, &[0, 0, self.query_heads as i64, 1])?;
                        let gated = op.mul(&ctx_4d, &gate_4d)?;
                        context = op.reshape_to(&gated, &[0, 0, -1])?;
                    } else {
                        context = op.mul(&context, &gate)?;
                    }
                }
                if let Some(sub_norm) = &self.attention_sub_norm {
                    context = op.with_scope("attn_sub_norm", |op| sub_norm.forward(op, context))?;
                }
                let mut projected = op.with_scope("o_proj", |op| self.output.forward(op, context))?;
                if let Some(norm) = &self.attention_post_norm {
                    projected = op.with_scope("post_norm", |op| norm.forward(op, projected))?;
                }
                if let Some(v_scale) = self.attention_value_scale
                    && v_scale != 1.0
                {
                    projected = op.onnx(
                        "Mul",
                        &[Input::Value(&projected), Input::F32(v_scale)],
                        &[],
                    )?;
                }
                Some(projected)
            } else {
                None
            };
            Ok((projected, cache))
        })?;

        Ok((projected, normalized, cache))
    }
}
#[derive(Clone)]
enum AttentionModule {
    Causal(Box<CausalBlock>),
    Projection {
        norm: Option<NormalizationModule>,
        projection: Linear,
        post_norm: Option<NormalizationModule>,
    },
    Absent,
}
#[derive(Clone)]
enum FinishModule {
    FeedForward {
        norm: Option<NormalizationModule>,
        post_norm: Option<NormalizationModule>,
        mlp: FeedForwardModule,
    },
    PreserveInput,
}
impl FinishModule {
    fn borrowed(&self) -> SequentialFinish<'_, NormalizationModule, FeedForwardModule> {
        match self {
            Self::FeedForward {
                norm,
                post_norm,
                mlp,
            } => SequentialFinish::FeedForward {
                norm: norm.as_ref(),
                post: post_norm.as_ref(),
                mlp,
            },
            Self::PreserveInput => SequentialFinish::PreserveInput,
        }
    }
}
#[derive(Clone)]
struct DenseBlock {
    residual_gain: f32,
    residual: ResidualKind,
    attention: AttentionModule,
    finish: FinishModule,
    loop_post_norm: Option<NormalizationModule>,
    router_from_block_input: bool,
}
impl DenseBlock {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs,
        rotary: Option<&Rotary>,
    ) -> Result<BlockOutputs> {
        let original = input.hidden.clone();
        let need_branch = matches!(self.finish, FinishModule::FeedForward { .. });
        let (branch, normalized, cache) = match &self.attention {
            AttentionModule::Causal(causal) => {
                let (branch, normalized, cache) = causal.forward(op, input, rotary, need_branch)?;
                (branch, Some(normalized), Some(cache))
            }
            AttentionModule::Projection {
                norm,
                projection,
                post_norm,
            } => {
                if need_branch {
                    let normalized = match norm {
                        Some(norm) => norm.forward(op, input.hidden)?,
                        None => input.hidden,
                    };
                    let projected = projection.forward(op, normalized.clone())?;
                    let projected = match post_norm {
                        Some(norm) => norm.forward(op, projected)?,
                        None => projected,
                    };
                    (Some(projected), Some(normalized), None)
                } else {
                    (None, None, None)
                }
            }
            AttentionModule::Absent => (None, None, None),
        };
        let hidden = match self.residual {
            ResidualKind::Sequential => {
                if self.router_from_block_input
                    && let FinishModule::FeedForward {
                        norm,
                        post_norm,
                        mlp: FeedForwardModule::Routed(routed),
                    } = &self.finish
                {
                    let residual = match branch {
                        Some(branch) => {
                            let branch = apply_gain(op, branch, self.residual_gain)?;
                            op.add(&original, &branch)?
                        }
                        None => original.clone(),
                    };
                    let unit = match norm {
                        Some(norm) => op.with_scope("post_attention_layernorm", |op| {
                            norm.forward(op, residual.clone())
                        })?,
                        None => residual.clone(),
                    };
                    let ffn_branch = op.with_scope("mlp", |op| {
                        routed.forward_with_router_input(op, unit, original)
                    })?;
                    let ffn_branch = match post_norm {
                        Some(norm) => op.with_scope("post_feedforward_layernorm", |op| {
                            norm.forward(op, ffn_branch)
                        })?,
                        None => ffn_branch,
                    };
                    let ffn_branch = apply_gain(op, ffn_branch, self.residual_gain)?;
                    op.add(&residual, &ffn_branch)?
                } else {
                    sequential_finish(
                        op,
                        original,
                        branch,
                        self.finish.borrowed(),
                        self.residual_gain,
                    )?
                }
            }
            ResidualKind::ParallelSharedNorm | ResidualKind::ParallelDualNorm => {
                let FinishModule::FeedForward {
                    norm,
                    post_norm,
                    mlp,
                } = &self.finish
                else {
                    return Err(invalid(
                        "parallel finish",
                        "validated parallel block lost its actual FFN",
                    ));
                };
                let ffn_input = match self.residual {
                    ResidualKind::ParallelSharedNorm => normalized.ok_or_else(|| {
                        invalid(
                            "parallel source",
                            "validated shared attention normalization is absent",
                        )
                    })?,
                    ResidualKind::ParallelDualNorm => norm
                        .as_ref()
                        .ok_or_else(|| {
                            invalid(
                                "parallel source",
                                "validated independent FFN normalization is absent",
                            )
                        })?
                        .forward(op, original.clone())?,
                    ResidualKind::Sequential => {
                        return Err(invalid(
                            "parallel source",
                            "sequential block entered a parallel envelope",
                        ));
                    }
                };
                let ffn = mlp.forward(op, ffn_input)?;
                let ffn = match post_norm {
                    Some(norm) => norm.forward(op, ffn)?,
                    None => ffn,
                };
                let branch = branch.ok_or_else(|| {
                    invalid(
                        "parallel source",
                        "validated causal output branch is absent",
                    )
                })?;
                let branches = op.add(&branch, &ffn)?;
                op.add(&original, &branches)?
            }
        };
        let hidden = if let Some(loop_norm) = &self.loop_post_norm {
            op.with_scope("loop_norm", |op| loop_norm.forward(op, hidden))?
        } else {
            hidden
        };
        Ok(BlockOutputs { hidden, cache })
    }
}
/// Mathematical decoder over raw embedding values. Token lookup, public names
/// and representation selection belong to CausalLMTask.
#[derive(Clone)]
pub struct DenseDecoder {
    logits_gain: f32,
    pub input_embedding: Parameter,
    embedding_norm: Option<NormalizationModule>,
    learned_position: Option<nn::LearnedAbsolutePosition>,
    blocks: Vec<DenseBlock>,
    cache_layers: Vec<usize>,
    position_history: bool,
    rotary_sections: Option<[usize; 3]>,
    output_norm: NormalizationModule,
    output: Linear,
    final_softcap: Option<Softcap>,
    gain: f32,
    hidden: usize,
    input_vocab: usize,
    output_vocab: usize,
    max_sequence_length: usize,
    cache_dtype: DataType,
    source_bindings: Vec<TensorBinding>,
}
impl DenseDecoder {
    pub fn source_context(&self) -> usize {
        self.max_sequence_length
    }

    pub(crate) fn set_rotary_sections(&mut self, sections: [usize; 3]) -> Result<()> {
        require(
            "MRoPE position contract",
            self.learned_position.is_none() && !self.position_history && !self.blocks.is_empty(),
            "multi-axis coordinates need rotary-only inputs without one-dimensional history",
        )?;
        let pairs = sections.iter().try_fold(0usize, |n, &s| n.checked_add(s));
        for (index, block) in self.blocks.iter().enumerate() {
            let AttentionModule::Causal(block) = &block.attention else {
                return Err(invalid(
                    "MRoPE position contract",
                    format!("layer {index} is not a causal KV owner"),
                ));
            };
            let Some(rotary) = &block.rotary else {
                return Err(invalid(
                    "MRoPE position contract",
                    format!("layer {index} has no rotary frequencies"),
                ));
            };
            require(
                "MRoPE position contract",
                matches!(block.mask, ResolvedCausalMask::AppendOrder { .. })
                    && block.temp_tuning.is_none()
                    && rotary.layout == RotaryLayout::SplitHalves,
                &format!(
                    "layer {index} requires split-half rotary with physical append-order attention and no scalar position tuning"
                ),
            )?;
            require(
                "rope.dimension_sections",
                pairs == Some(rotary.width / 2),
                &format!(
                    "sections {sections:?} must cover the {} frequency pairs in layer {index}; correct the exported sections or rotary width",
                    rotary.width / 2,
                ),
            )?;
        }
        self.rotary_sections = Some(sections);
        Ok(())
    }
    /// Declared original factor roles; executable GGUF admission scans these
    /// against its canonical complete source group before graph publication.
    pub(crate) fn rotary_factor_bindings(&self) -> Vec<&TensorBinding> {
        let mut bindings = Vec::new();
        for block in &self.blocks {
            if let AttentionModule::Causal(causal) = &block.attention
                && let Some(rotary) = &causal.rotary
            {
                match &rotary.factors {
                    RotaryFactorParameters::None | RotaryFactorParameters::Yarn { .. } => {}
                    RotaryFactorParameters::Static(source) => bindings.push(source.binding()),
                    RotaryFactorParameters::ContextSelected { short, long, .. } => {
                        bindings.push(short.binding());
                        bindings.push(long.binding());
                    }
                }
            }
        }
        bindings
    }

    pub fn new(c: ResolvedDenseModel, max_rotary_bytes: usize) -> Result<Self> {
        let bytes = c
            .layers
            .iter()
            .try_fold(0usize, |sum, layer| {
                let width = match &layer.attention {
                    ResolvedAttention::Causal(causal) => causal.rotary_width.unwrap_or(0),
                    _ => 0,
                };
                (width / 2).checked_mul(4).and_then(|n| sum.checked_add(n))
            })
            .ok_or_else(|| {
                invalid(
                    "rotary constants",
                    "numeric frequency scratch size overflows",
                )
            })?;
        require(
            "rotary constants",
            bytes <= max_rotary_bytes,
            "numeric frequency constants exceed the coarse construction byte limit",
        )?;
        let slot = |slot: &Option<NormalizationWeights>| {
            slot.as_ref()
                .map(|norm| normalization(&c, norm))
                .transpose()
        };
        let mut blocks = Vec::new();
        let mut cache_layers = Vec::new();
        let mut position_history = false;
        for (ordinal, layer) in c.layers.iter().enumerate() {
            let attention = match &layer.attention {
                ResolvedAttention::Causal(causal) => {
                    let rotary = match (&c.position, causal.rotary_width, causal.extensions.rotary)
                    {
                        (_, None, LayerRotary::None) => None,
                        (
                            PositionEncoding::Rotary {
                                base,
                                scale,
                                layout,
                                factors,
                                cos_sin_scale,
                            },
                            Some(width),
                            layer_rotary,
                        ) => {
                            let (base, scale, use_factors) = match layer_rotary {
                                LayerRotary::Default => (*base, *scale, true),
                                LayerRotary::Custom {
                                    base,
                                    scale,
                                    use_model_factors,
                                } => (base, scale, use_model_factors),
                                LayerRotary::None => unreachable!(),
                            };
                            let (factors, layer_cos_sin_scale) = if !use_factors {
                                (RotaryFactorParameters::None, 1.0)
                            } else {
                                let f = match factors {
                                    RotaryFactors::None => RotaryFactorParameters::None,
                                    RotaryFactors::Static { source } => {
                                        RotaryFactorParameters::Static(parameter(&c, source)?)
                                    }
                                    RotaryFactors::ContextSelected {
                                        short,
                                        long,
                                        original_context,
                                    } => RotaryFactorParameters::ContextSelected {
                                        short: parameter(&c, short)?,
                                        long: parameter(&c, long)?,
                                        original_context: *original_context,
                                    },
                                    RotaryFactors::Yarn {
                                        orig_ctx,
                                        beta_fast,
                                        beta_slow,
                                    } => RotaryFactorParameters::Yarn {
                                        orig_ctx: *orig_ctx,
                                        beta_fast: *beta_fast,
                                        beta_slow: *beta_slow,
                                    },
                                };
                                (f, *cos_sin_scale)
                            };
                            Some(RotarySpec {
                                width,
                                base,
                                scale,
                                layout: *layout,
                                cos_sin_scale: layer_cos_sin_scale,
                                factors,
                            })
                        }
                        (
                            PositionEncoding::LearnedAbsolute { .. } | PositionEncoding::None,
                            None,
                            _,
                        ) => None,
                        _ => {
                            return Err(invalid(
                                "position encoding",
                                "validated positional policy and layer prefix disagree; rebuild the typed definition",
                            ));
                        }
                    };

                    let weights = &causal.definition;
                    let query_key_normalizer = match &weights.query_key_norm {
                        QueryKeyNorm::PerHeadRms {
                            query,
                            key,
                            epsilon,
                        } => Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::HeadFeatures,
                            query: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, query)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        }),
                        QueryKeyNorm::None | QueryKeyNorm::PerHeadLayer { .. } => {
                            per_head_layer_scales(
                                &weights.query_key_norm,
                                causal.single_head_layer_norm.as_ref(),
                            )
                            .map(|([query, key], epsilon)| -> Result<QueryKeyNormalizer> {
                                let normalize = |name: Option<&str>| {
                                    name.map(|name| -> Result<NormalizationModule> {
                                        Ok(NormalizationModule::HeadLayer(nn::HeadLayerNorm::new(
                                            parameter(&c, name)?,
                                            epsilon,
                                        )?))
                                    })
                                    .transpose()
                                };
                                Ok(QueryKeyNormalizer {
                                    extent: NormalizationExtent::HeadFeatures,
                                    query: normalize(query)?,
                                    key: normalize(key)?,
                                })
                            })
                            .transpose()?
                        }
                        QueryKeyNorm::FullRms {
                            query,
                            key,
                            epsilon,
                        } => Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::FullProjection,
                            query: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, query)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        }),
                    };
                    let query_key_normalizer = if let Some((key, epsilon)) =
                        &causal.extensions.weightless_q_weighted_k_rms
                    {
                        Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::HeadFeatures,
                            query: Some(NormalizationModule::WeightlessRms(*epsilon)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        })
                    } else {
                        query_key_normalizer
                    };

                    cache_layers.push(ordinal);
                    AttentionModule::Causal(Box::new(CausalBlock {
                        qkv_clip: weights.qkv_clip,
                        mask: match &weights.mask {
                            CausalMaskPolicy::AppendOrder { window } => {
                                ResolvedCausalMask::AppendOrder {
                                    window: window.map(SlidingWindowMask::new).transpose()?,
                                }
                            }
                            CausalMaskPolicy::PositionOrder { window, slopes } => {
                                position_history = true;
                                ResolvedCausalMask::PositionOrder {
                                    window: window.map(SlidingWindowMask::new).transpose()?,
                                    mask: nn::PositionCausalMask::new(slopes.clone())?,
                                }
                            }
                            CausalMaskPolicy::PrefixWindow { prefix, window } => {
                                position_history = true;
                                ResolvedCausalMask::PrefixWindow(nn::PrefixWindowMask::new(
                                    *prefix, *window,
                                )?)
                            }
                            CausalMaskPolicy::Chunked { chunk_size } => {
                                ResolvedCausalMask::Chunked(ChunkedAttentionMask::new(*chunk_size)?)
                            }
                        },
                        attention_norm: slot(&weights.norm)?,
                        attention_sub_norm: slot(&causal.extensions.attention_sub_norm)?,
                        attention_post_norm: slot(&weights.post_norm)?,
                        attention_softcap: c.attention_softcap,
                        qkv: causal.projection.clone(),
                        output: affine(&c, &weights.output)?,
                        query_key_normalizer,
                        post_rotary_qk_normalizer: match &causal.extensions.post_rotary_qk_norm {
                            Some(QueryKeyNorm::PerHeadRms {
                                query,
                                key,
                                epsilon,
                            }) => Some(QueryKeyNormalizer {
                                extent: NormalizationExtent::HeadFeatures,
                                query: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, query)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                                key: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, key)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                            }),
                            Some(QueryKeyNorm::FullRms {
                                query,
                                key,
                                epsilon,
                            }) => Some(QueryKeyNormalizer {
                                extent: NormalizationExtent::FullProjection,
                                query: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, query)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                                key: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, key)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                            }),
                            _ => None,
                        },
                        rotary,
                        temp_tuning: causal.extensions.temp_tuning,
                        post_rotary_qk_norm_epsilon: causal.extensions.post_rotary_qk_norm_epsilon,
                        sinks: causal
                            .extensions
                            .sinks
                            .as_deref()
                            .map(|name| parameter(&c, name))
                            .transpose()?,
                        attn_gate: causal
                            .extensions
                            .attn_gate
                            .as_ref()
                            .map(|binding| affine(&c, binding))
                            .transpose()?,
                        query_heads: weights.query_heads,
                        kv_heads: weights.kv_heads,
                        width: causal.head_width,
                        value_width: causal.value_width,
                        cache_dtype: c.cache_dtype,
                        attention_scale: c.attention_scale,
                        attention_value_scale: causal.extensions.attention_value_scale,
                    }))
                }
                ResolvedAttention::Projection {
                    norm,
                    projection,
                    post_norm,
                } => AttentionModule::Projection {
                    norm: slot(norm)?,
                    projection: affine(&c, projection)?,
                    post_norm: slot(post_norm)?,
                },
                ResolvedAttention::Absent => AttentionModule::Absent,
            };
            let (loop_post_norm, router_from_block_input) = match &layer.attention {
                ResolvedAttention::Causal(causal) => (
                    slot(&causal.extensions.loop_post_norm)?,
                    causal.extensions.router_from_block_input,
                ),
                _ => (None, false),
            };
            let finish = match &layer.finish {
                ResolvedFinish::FeedForward {
                    norm,
                    post_norm,
                    mlp,
                } => FinishModule::FeedForward {
                    norm: slot(norm)?,
                    post_norm: slot(post_norm)?,
                    mlp: mlp.as_ref().clone(),
                },
                ResolvedFinish::PreserveInput => FinishModule::PreserveInput,
            };
            blocks.push(DenseBlock {
                residual_gain: c.residual_gain,
                residual: layer.residual,
                attention,
                finish,
                loop_post_norm,
                router_from_block_input,
            });
        }
        Ok(Self {
            logits_gain: c.logits_gain,
            input_embedding: parameter(&c, &c.weights.embedding)?,
            embedding_norm: slot(&c.embedding_norm)?,
            learned_position: match &c.position {
                PositionEncoding::LearnedAbsolute { embedding } => {
                    Some(nn::LearnedAbsolutePosition::new(parameter(&c, embedding)?)?)
                }
                PositionEncoding::Rotary { .. } | PositionEncoding::None => None,
            },
            output_norm: normalization(&c, &c.weights.output_norm)?,
            output: affine(&c, &c.weights.output)?,
            final_softcap: c.final_softcap.map(Softcap::new).transpose()?,
            gain: c.embedding_gain,
            hidden: c.hidden,
            input_vocab: c.input_vocab,
            output_vocab: c.output_vocab,
            max_sequence_length: c.max_sequence_length,
            cache_dtype: c.cache_dtype,
            source_bindings: c.tensors.values().cloned().collect(),
            blocks,
            cache_layers,
            position_history,
            rotary_sections: None,
        })
    }
}
pub struct DenseForward<'a> {
    decoder: &'a DenseDecoder,
    rotaries: Vec<Option<Rotary>>,
}
impl DenseDecoder {
    /// Freeze context-dependent positional choices once before graph construction.
    pub fn lower(&self, effective_context: std::num::NonZeroUsize) -> Result<DenseForward<'_>> {
        if effective_context.get() > self.max_sequence_length {
            return Err(invalid(
                "task context",
                format!(
                    "effective capacity {} exceeds original source_context {}; lower the task cap or use the complete source declaration",
                    effective_context.get(),
                    self.max_sequence_length
                ),
            ));
        }
        let rotaries = self
            .blocks
            .iter()
            .map(|b| match &b.attention {
                AttentionModule::Causal(causal) => causal
                    .rotary
                    .as_ref()
                    .map(|r| {
                        let mut rotary = r.lower(effective_context)?;
                        rotary.sections = self.rotary_sections;
                        Ok(rotary)
                    })
                    .transpose(),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DenseForward {
            decoder: self,
            rotaries,
        })
    }
}
impl Module for DenseForward<'_> {
    type Inputs = DenseInputs;
    type Outputs = DenseOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: DenseInputs) -> Result<DenseOutputs> {
        self.forward_with_logits_indices(op, input, None)
    }
}

impl DenseDecoder {
    /// True when every causal attention layer uses append-order attention
    /// (full or sliding-window) without position history, so an optional
    /// standard ONNX `attention_mask` (`Int64 [batch, total_tokens]`) can be
    /// broadcast to `Bool [batch, 1, 1, total_tokens]` and passed to
    /// `Attention(input 3)` alongside `is_causal = 1` (and opset-25
    /// `left_window_size` for sliding-window layers).
    pub fn supports_attention_mask(&self) -> bool {
        !self.position_history
            && !self.cache_layers.is_empty()
            && self.cache_layers.iter().all(|&i| {
                matches!(
                    &self.blocks[i].attention,
                    AttentionModule::Causal(layer)
                        if matches!(layer.mask, ResolvedCausalMask::AppendOrder { .. })
                            && layer.sinks.is_none()
                )
            })
    }
}

impl DenseForward<'_> {
    fn forward_with_logits_indices(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        logits_indices: Option<&Value>,
    ) -> Result<DenseOutputs> {
        self.forward_with_inputs(op, input, logits_indices, None, None, &mut Vec::new())
    }

    fn forward_with_inputs(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        logits_indices: Option<&Value>,
        attention_mask: Option<&Value>,
        fixed_capacity: Option<usize>,
        residuals: &mut Vec<Value>,
    ) -> Result<DenseOutputs> {
        let decoder = self.decoder;
        let embedding_dtype=op.type_info(&input.embeddings)?.ok_or_else(||invalid("embedding dtype","dense computation requires declared Float32 embeddings before graph construction"))?.dtype;
        if embedding_dtype != DataType::Float32 {
            return Err(invalid(
                "embedding dtype",
                format!(
                    "dense computation is Float32, got {embedding_dtype:?}; explicitly cast actual embeddings before invoking the module"
                ),
            ));
        }
        let positions = op.type_info(&input.positions)?;
        if decoder.rotary_sections.is_some() {
            let embeddings = op
                .type_info(&input.embeddings)?
                .expect("checked embedding type");
            require(
                "MRoPE position_ids",
                embeddings.rank() == 3
                    && positions.is_some_and(|p| {
                        p.dtype == DataType::Int64
                            && p.rank() == 3
                            && p.shape[0].as_const() == Some(3)
                            && p.shape[1..] == embeddings.shape[..2]
                    }),
                "supply INT64 [3, batch, tokens] in temporal, height, width order with the same batch and tokens as the embeddings",
            )?;
        }
        if let Some(position) = &decoder.learned_position
            && !decoder.position_history
        {
            position.validate_ids(op, &input.positions)?;
        }
        for cache in &input.caches {
            op.type_info(&cache.key)?;
            op.type_info(&cache.value)?;
        }
        require(
            "cache participants",
            input.caches.len() == decoder.cache_layers.len(),
            &format!(
                "actual {} cache pairs differ from ordered causal source participants {:?}; do not fabricate cache ports for absent or projection stages",
                input.caches.len(),
                decoder.cache_layers
            ),
        )?;
        match (decoder.position_history, &input.position_history) {
            (true, Some(history)) => {
                history.validate(op, &input.positions, &input.caches)?;
                let embedding = op
                    .type_info(&input.embeddings)?
                    .expect("embedding type already checked");
                let positions = op
                    .type_info(&input.positions)?
                    .expect("position type checked above");
                if embedding.rank() != 3
                    || embedding.shape[0] != positions.shape[0]
                    || embedding.shape[1] != positions.shape[1]
                {
                    return Err(invalid(
                        "position coordinates",
                        format!(
                            "embedding {:?} and positions {:?} must share actual batch/tokens extents or symbols",
                            embedding.shape, positions.shape
                        ),
                    ));
                }
            }
            (false, None) => {}
            (required, actual) => {
                return Err(invalid(
                    "position history",
                    format!(
                        "resolved mask requires_history={required}, actual history present={}; supply exactly the declared history state, never auto-fill it",
                        actual.is_some()
                    ),
                ));
            }
        }
        let position_history = input
            .position_history
            .as_ref()
            .map(|history| {
                let value = op.onnx(
                    "Concat",
                    &[history.value().into(), (&input.positions).into()],
                    &[("axis", Attribute::Int(1))],
                )?;
                PositionHistory::new(op, value)
            })
            .transpose()?;
        let mut hidden = if decoder.gain == 1. {
            input.embeddings
        } else {
            op.onnx(
                "Mul",
                &[Input::Value(&input.embeddings), Input::F32(decoder.gain)],
                &[],
            )?
        };
        if let Some(emb_norm) = &decoder.embedding_norm {
            hidden = op.with_scope("embedding_norm", |op| emb_norm.forward(op, hidden))?;
        }
        if let Some(position) = &decoder.learned_position {
            let ids = if decoder.position_history {
                op.cast(&input.positions, DataType::Int64)?
            } else {
                input.positions.clone()
            };
            let positional = position.forward(op, ids)?;
            hidden = op.add(&hidden, &positional)?;
        }
        let fixed = fixed_capacity
            .map(|n| super::fixed_attention::Positions::new(op, &input.positions, n))
            .transpose()?;
        let attn_mask_4d = if let Some(fixed) = &fixed {
            Some(fixed.causal_mask.clone())
        } else if let Some(mask) = attention_mask {
            let bool_mask = op.cast(mask, DataType::Bool)?;
            Some(op.onnx(
                "Unsqueeze",
                &[Input::Value(&bool_mask), Input::Ints(&[1, 2])],
                &[],
            )?)
        } else {
            None
        };
        let mut caches = Vec::new();
        let mut supplied = input.caches.into_iter();
        let hidden = op.with_scope("model", |op| {
            for (layer_idx, (block, rotary)) in
                decoder.blocks.iter().zip(&self.rotaries).enumerate()
            {
                let cache = if matches!(block.attention, AttentionModule::Causal(_)) {
                    supplied.next()
                } else {
                    None
                };
                let result = op.with_scope(format!("layers.{layer_idx}"), |op| {
                    block.forward(
                        op,
                        BlockInputs {
                            hidden: hidden.clone(),
                            positions: input.positions.clone(),
                            cache,
                            position_history: position_history.as_ref().map(|h| h.value.clone()),
                            attention_mask: attn_mask_4d.clone(),
                            fixed_write: fixed.as_ref().map(|f| f.write_start.clone()),
                        },
                        rotary.as_ref(),
                    )
                })?;
                hidden = result.hidden;
                if fixed_capacity.is_some() {
                    residuals.push(hidden.clone());
                }
                if let Some(cache) = result.cache {
                    caches.push(cache);
                }
            }
            op.with_scope("norm", |op| decoder.output_norm.forward(op, hidden))
        })?;
        let logits = op.with_scope("lm_head", |op| {
            let logits_hidden = if let Some(indices) = logits_indices {
                op.onnx(
                    "Gather",
                    &[(&hidden).into(), indices.into()],
                    &[("axis", Attribute::Int(1))],
                )?
            } else {
                hidden.clone()
            };
            let logits = decoder.output.forward(op, logits_hidden)?;
            let logits = apply_gain(op, logits, decoder.logits_gain)?;
            match &decoder.final_softcap {
                Some(cap) => cap.forward(op, logits),
                None => Ok(logits),
            }
        })?;
        Ok(DenseOutputs {
            logits,
            hidden,
            caches,
            position_history,
        })
    }
}
#[derive(Clone, Copy, Default)]
pub struct CausalLMTask {
    pub options: crate::models::decoder::TaskOptions,
}
impl CausalLMTask {
    pub fn build(self, module: &DenseDecoder, limits: Limits) -> Result<BuiltModel> {
        self.build_with_logits_indices(module, limits, None)
    }

    pub fn build_with_logits_indices(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_with_inputs(module, limits, logits_indices_input, None)
    }

    pub fn build_with_inputs(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_profile(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            false,
        )
        .map(|(model, _)| model)
    }
    pub(crate) fn build_profile(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        if fixed {
            let supported = module.supports_attention_mask()
                && module.cache_layers.iter().all(|&i| {
                    let AttentionModule::Causal(layer) = &module.blocks[i].attention else {
                        return false;
                    };
                    matches!(layer.mask, ResolvedCausalMask::AppendOrder { window: None })
                        && layer.width == layer.value_width
                        && layer.attention_scale.is_none()
                        && layer.attention_softcap.is_none()
                });
            require(
                "fixed KV",
                supported && attention_mask_input.is_none(),
                "requires contiguous unpadded full attention with default scale and equal key/value width. Use the dynamic cache for this graph",
            )?;
        }
        if attention_mask_input.is_some() && !module.supports_attention_mask() {
            return Err(invalid(
                "attention_mask",
                "this dense decoder uses position-history or attention-sink attention and does not accept an external attention_mask input",
            ));
        }
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = if fixed {
            1.into()
        } else {
            graph.symbol("batch")?
        };
        let tokens = graph.symbol("tokens")?;
        let past = graph.symbol("past_tokens")?;
        let input = match self.options.sequence_source {
            nxrt_metadata::SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
                let mut op = graph.ops();
                op.with_scope("model/embed_tokens", |op| {
                    crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                        .forward(op, ids)
                })?
            }
            nxrt_metadata::SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![batch, tokens, module.hidden.into()],
            )?,
        };
        let positions = graph.input(
            "position_ids",
            if module.position_history {
                DataType::Int32
            } else {
                DataType::Int64
            },
            if module.rotary_sections.is_some() {
                vec![3.into(), batch, tokens]
            } else {
                vec![batch, tokens]
            },
        )?;
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };
        let attention_mask = if let Some(name) = attention_mask_input {
            let total = graph.symbol("total_tokens")?;
            Some(graph.input(name, DataType::Int64, vec![batch, total])?)
        } else {
            None
        };
        let (position_history, history_group) = if module.position_history {
            let (value, group) =
                super::state_ports::position_history(&mut graph, batch, past, capacity.get())?;
            (
                Some(PositionHistory::new(&graph.ops(), value)?),
                Some(group),
            )
        } else {
            (None, None)
        };
        let mut caches = Vec::new();
        let mut cache_bindings = Vec::new();
        for &i in &module.cache_layers {
            let AttentionModule::Causal(layer) = &module.blocks[i].attention else {
                return Err(invalid(
                    "cache participants",
                    format!("original source layer {i} is not its validated causal cache owner"),
                ));
            };
            if fixed {
                use super::state_ports::{PortMode, port};
                let shape = [
                    1,
                    layer.kv_heads as i64,
                    capacity.get() as i64,
                    layer.width as i64,
                ];
                let (key, mut k) = port(
                    &mut graph,
                    i,
                    "key",
                    &shape,
                    module.cache_dtype,
                    PortMode::Fixed(0),
                )?;
                let (value, mut v) = port(
                    &mut graph,
                    i,
                    "value",
                    &shape,
                    module.cache_dtype,
                    PortMode::Fixed(0),
                )?;
                k.role = Some(nxrt_metadata::StatePortRole::Key);
                v.role = Some(nxrt_metadata::StatePortRole::Value);
                cache_bindings.extend([k, v]);
                caches.push(KvValues { key, value });
                continue;
            }
            let key_name = format!("past_key_values.{i}.key");
            let value_name = format!("past_key_values.{i}.value");
            let key_shape = vec![batch, layer.kv_heads.into(), past, layer.width.into()];
            let value_shape = vec![batch, layer.kv_heads.into(), past, layer.value_width.into()];
            let key = graph.input(&key_name, module.cache_dtype, key_shape)?;
            let value = graph.input(&value_name, module.cache_dtype, value_shape)?;
            caches.push(KvValues { key, value });
            let dtype = match module.cache_dtype {
                DataType::Float32 => "float32",
                DataType::Float16 => "float16",
                DataType::BFloat16 => "bfloat16",
                other => {
                    return Err(invalid(
                        "cache dtype",
                        format!("actual {other:?} has no validated dense cache contract"),
                    ));
                }
            };
            for (input, output, role, width) in [
                (
                    key_name,
                    format!("present.{i}.key"),
                    nxrt_metadata::StatePortRole::Key,
                    layer.width,
                ),
                (
                    value_name,
                    format!("present.{i}.value"),
                    nxrt_metadata::StatePortRole::Value,
                    layer.value_width,
                ),
            ] {
                cache_bindings.push(nxrt_metadata::DecoderStatePort {
                    input,
                    output,
                    role: Some(role),
                    layer: Some(i),
                    batch_axis: Some(0),
                    contract: nxrt_metadata::TensorContract {
                        dtype: dtype.into(),
                        shape: vec![
                            nxrt_metadata::TensorDimension::Symbol("batch".into()),
                            nxrt_metadata::TensorDimension::Fixed(layer.kv_heads as i64),
                            nxrt_metadata::TensorDimension::Symbol("past_tokens".into()),
                            nxrt_metadata::TensorDimension::Fixed(width as i64),
                        ],
                        optional: false,
                        batch_layout: nxrt_metadata::BatchLayout::RequestAligned { axis: 0 },
                        padding: Vec::new(),
                    },
                    // Preserve the canonical workflow's existing typed seed source
                    // and recurrence; only original participant identity is explicit.
                    initializer: None,
                    recurrence: nxrt_metadata::ShapeRecurrence::Invariant,
                    maximum_extent: None,
                });
            }
        }
        let mut residuals = Vec::new();
        let result = lowered.forward_with_inputs(
            &mut graph.ops(),
            DenseInputs {
                embeddings: input,
                positions,
                caches,
                position_history,
            },
            logits_indices.as_ref(),
            attention_mask.as_ref(),
            fixed.then_some(capacity.get()),
            &mut residuals,
        )?;
        let residuals = residuals
            .iter()
            .map(|value| graph.check(value))
            .collect::<Result<Vec<_>>>()?;
        graph.output("logits", &result.logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        for (ports, cache) in cache_bindings.chunks_exact(2).zip(result.caches) {
            graph.output(&ports[0].output, &cache.key)?;
            graph.output(&ports[1].output, &cache.value)?;
        }
        let mut decoder = head_major_decoder_abi(self.options.sequence_source, &cache_bindings);
        if fixed {
            let mut group = super::state_ports::group("decoder_kv".into(), cache_bindings, false);
            group.kind = nxrt_metadata::StateKind::FullAttention;
            group.layout = "head_major_bnsh".into();
            group.aliasing = nxrt_metadata::StateAliasing::Permitted;
            decoder.state_groups = vec![group];
        }
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.attention_mask_input = attention_mask_input.map(str::to_owned);
        if let [layer] = module.cache_layers.as_slice()
            && let AttentionModule::Causal(attention) = &module.blocks[*layer].attention
            && matches!(attention.mask, ResolvedCausalMask::PrefixWindow(_))
        {
            decoder.kv_ownership = Some(nxrt_metadata::KvOwnership::Owned);
            let group = &mut decoder.state_groups[0];
            group.kind = nxrt_metadata::StateKind::SlidingAttention;
            group.update = Some(nxrt_metadata::StateUpdate::Append);
        }
        if let Some(group) = history_group {
            let history = result.position_history.ok_or_else(||invalid("position history","position-ordered task lost its actual output; retain the same declared history participant"))?;
            graph.output("present_position_history", history.value())?;
            decoder.state_pairs = Some(vec![nxrt_metadata::LoopStatePair {
                input: "past_position_history".into(),
                output: "present_position_history".into(),
            }]);
            // A coordinate replacement must roll back/fork with the full state;
            // KV-only prefix reuse cannot reconstruct its actual values.
            for kv in &mut decoder.state_groups {
                kv.reuse.prefix_reusable = false;
                kv.reuse.evictable_prefix = false;
                kv.capabilities.rollback_positions = None;
            }
            decoder.state_groups.push(group);
        }
        Ok((
            BuiltModel {
                input_embedding: module.input_embedding.binding().clone(),
                decoder,
                graph: graph.finish()?,
                source_bindings: module.source_bindings.clone(),
                input_vocab: module.input_vocab,
                output_vocab: module.output_vocab,
                max_sequence_length: capacity.get(),
            },
            residuals,
        ))
    }

    /// Build a prefill-only non-generative decision graph emitting calibrated
    /// `probabilities: float32 [options]` with zero KV state ports.
    pub fn build_decision(
        self,
        module: &DenseDecoder,
        head: &super::decision::DecisionHeadSpec,
        limits: Limits,
    ) -> Result<super::decision::BuiltDecisionModel> {
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let input_ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
        let option_count = if head.needs_option_count() {
            Some(graph.input("option_count", DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        let mut op = graph.ops();
        let pos_dtype = if module.position_history {
            DataType::Int32
        } else {
            DataType::Int64
        };
        let (_seq_len, last_idx, positions) =
            super::decision::build_prefill_positions(&mut op, &input_ids, pos_dtype)?;
        let position_history = if module.position_history {
            let empty = super::decision::zero_tensor(&mut op, &[1, 0], DataType::Int32)?;
            Some(PositionHistory::new(&op, empty)?)
        } else {
            None
        };
        let mut caches = Vec::with_capacity(module.cache_layers.len());
        for &i in &module.cache_layers {
            let AttentionModule::Causal(layer) = &module.blocks[i].attention else {
                return Err(invalid(
                    "cache participants",
                    format!("original source layer {i} is not its validated causal cache owner"),
                ));
            };
            let key = super::decision::zero_tensor(
                &mut op,
                &[1, layer.kv_heads as i64, 0, layer.width as i64],
                module.cache_dtype,
            )?;
            let value = super::decision::zero_tensor(
                &mut op,
                &[1, layer.kv_heads as i64, 0, layer.value_width as i64],
                module.cache_dtype,
            )?;
            caches.push(KvValues { key, value });
        }
        let embeddings = op.with_scope("model/embed_tokens", |op| {
            crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                .forward(op, input_ids.clone())
        })?;
        let logits_indices = match head {
            super::decision::DecisionHeadSpec::KevPointer { .. } => None,
            super::decision::DecisionHeadSpec::LogitLabels { .. } => Some(&last_idx),
        };
        let result = lowered.forward_with_logits_indices(
            &mut op,
            DenseInputs {
                embeddings,
                positions,
                caches,
                position_history,
            },
            logits_indices,
        )?;
        let probabilities = super::decision::apply_decision_head(
            &mut op,
            &input_ids,
            &last_idx,
            &result.logits,
            option_count.as_ref(),
            head,
        )?;
        graph.output("probabilities", &probabilities)?;
        Ok(super::decision::BuiltDecisionModel {
            graph: graph.finish()?,
            source_bindings: module.source_bindings.clone(),
            input_vocab: module.input_vocab,
            max_sequence_length: capacity.get(),
            needs_option_count: head.needs_option_count(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn causal(layer: &mut DenseLayerDefinition) -> &mut CausalAttentionDefinition {
        let AttentionDefinition::Causal(causal) = &mut layer.attention else {
            panic!("fixture requires an actual causal payload")
        };
        causal
    }
    fn tensor(tensors: &mut BTreeMap<String, TensorBinding>, key: &str, dims: &[usize]) -> String {
        tensors.insert(
            key.into(),
            TensorBinding {
                name: key.into(),
                storage_dtype: DataType::Float32,
                storage_shape: dims.into(),
                logical_shape: dims.into(),
                packed_format: None,
            },
        );
        key.into()
    }
    fn projection(
        tensors: &mut BTreeMap<String, TensorBinding>,
        key: &str,
        rows: usize,
        cols: usize,
    ) -> LinearWeights {
        LinearWeights {
            weight: tensor(tensors, key, &[rows, cols]),
            bias: None,
        }
    }
    fn definition() -> DenseDefinition {
        let mut tensors = BTreeMap::new();
        let embedding = tensor(&mut tensors, "checkpoint token table", &[13, 16]);
        let output_norm = tensor(&mut tensors, "final scale", &[16]);
        let output = projection(&mut tensors, "language projection", 7, 16);

        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: crate::models::dense::NormalizationKind::Rms,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::Silu,
            hidden: 16,
            max_sequence_length: 64,
            declared_input_vocab: Some(13),
            epsilon: 1e-5,
            position: PositionEncoding::Rotary {
                base: 10000.,
                scale: 1.,
                layout: RotaryLayout::AdjacentPairs,
                factors: RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: DataType::Float32,
            weights: DenseWeights {
                embedding,
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: output_norm,
                    bias: None,
                },
                output,
            },
            layers: vec![DenseLayerDefinition {
                residual: crate::models::dense::ResidualKind::Sequential,
                attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: tensor(&mut tensors, "attention scale", &[16]),
                        bias: None,
                    }),
                    post_norm: None,
                    qkv: crate::models::dense::QkvWeights::Separate {
                        query: projection(&mut tensors, "query matrix", 16, 16),
                        key: projection(&mut tensors, "key matrix", 8, 16),
                        value: projection(&mut tensors, "value matrix", 8, 16),
                    },
                    output: projection(&mut tensors, "mix heads", 16, 16),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: 4,
                    kv_heads: 2,
                    rotary_width: None,
                    declared_key_width: None,
                    declared_value_width: None,
                })),
                finish: FinishDefinition::FeedForward {
                    weights: Box::new(FeedForwardWeights::Gated {
                        gate_up: GateUpWeights::Separate {
                            gate: projection(&mut tensors, "gate matrix", 24, 16),
                            up: projection(&mut tensors, "expand matrix", 24, 16),
                        },
                        down: projection(&mut tensors, "contract matrix", 16, 24),
                    }),
                    norm: Some(NormalizationWeights::Affine {
                        scale: tensor(&mut tensors, "ff scale", &[16]),
                        bias: None,
                    }),
                    post_norm: None,
                    declared_width: Some(24),
                },
            }],
            tensors,
        }
    }
    fn lower(
        config: &ResolvedDenseModel,
        max_nodes: usize,
        max_inline_bytes: usize,
    ) -> Result<BuiltModel> {
        let module = DenseDecoder::new(config.clone(), max_inline_bytes)?;
        CausalLMTask::default().build(
            &module,
            Limits {
                max_nodes,
                max_inline_bytes,
            },
        )
    }
    #[test]
    fn dense_actual_gains_reject_nonfinite_and_nonunit_parallel_policies() {
        for (field, bad) in [
            ("embedding", f32::NAN),
            ("residual", f32::INFINITY),
            ("logits", f32::NEG_INFINITY),
        ] {
            let mut def = definition();
            match field {
                "embedding" => def.embedding_gain = bad,
                "residual" => def.residual_gain = bad,
                _ => def.logits_gain = bad,
            }
            let error = resolve(def, 4, 64).unwrap_err().to_string();
            assert!(
                error.contains(field) && error.contains("must be finite"),
                "{error}"
            );
        }
        for policy in [
            ResidualKind::ParallelSharedNorm,
            ResidualKind::ParallelDualNorm,
        ] {
            let mut def = definition();
            def.residual_gain = -0.75;
            def.layers[0].residual = policy;
            let error = resolve(def, 4, 64).unwrap_err().to_string();
            assert!(
                error.contains("-0.75") && error.contains(&format!("{policy:?}")),
                "{error}"
            );
        }
    }
    #[test]
    fn fixed_attention_declares_replacement_state_and_rejects_external_masks() -> Result<()> {
        use nxrt_metadata::{StateAliasing, StateUpdate, TensorDimension::Fixed};
        let module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
        let build = |fixed, mask| {
            CausalLMTask::default().build_profile(
                &module,
                Limits {
                    max_nodes: 1024,
                    max_inline_bytes: 4096,
                },
                Some("indices"),
                mask,
                fixed,
            )
        };
        let (built, edges) = build(true, None)?;
        assert_eq!(edges.len(), module.blocks.len());
        assert!(
            edges
                .iter()
                .all(|id| built.graph.value(*id).producer().is_some())
        );
        let count = |op| {
            built
                .graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == op)
                .count()
        };
        assert_eq!(count("TensorScatter"), 2);
        assert_eq!(count("LessOrEqual"), 1);
        let group = &built.decoder.state_groups[0];
        assert_eq!(group.update, Some(StateUpdate::Replace));
        assert_eq!(group.aliasing, StateAliasing::Permitted);
        assert_eq!(group.ports.len(), 2);
        for port in &group.ports {
            assert_eq!(
                port.contract.shape,
                [Fixed(1), Fixed(2), Fixed(64), Fixed(4)]
            );
        }
        assert!(build(true, Some("mask")).is_err());
        assert!(
            !build(false, None)?
                .0
                .graph
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "TensorScatter")
        );
        Ok(())
    }
    #[test]
    fn shared_dense_semantic_roles_build_without_container_naming() -> Result<()> {
        let model = resolve(definition(), 4, 64)?;
        let built = lower(&model, 1024, 4096)?;
        assert_eq!((built.input_vocab, built.output_vocab), (13, 7));
        assert!(
            built
                .source_bindings
                .iter()
                .any(|t| t.name == "checkpoint token table")
        );
        assert_eq!(
            built
                .source_bindings
                .iter()
                .map(|t| t.name.clone())
                .collect::<Vec<_>>(),
            model.tensors.keys().cloned().collect::<Vec<_>>()
        );
        assert_eq!(built.decoder.kv_inputs.as_ref().unwrap().len(), 2);
        assert!(
            built
                .graph
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == "Attention")
        );
        Ok(())
    }
    #[test]
    fn learned_position_policy_preserves_source_table_and_rejects_rotary_prefix() -> Result<()> {
        let mut def = definition();
        let embedding = tensor(&mut def.tensors, "original absolute table", &[64, 16]);
        def.position = PositionEncoding::LearnedAbsolute { embedding };
        def.embedding_gain = 2.;
        let resolved = resolve(def.clone(), 4, 64)?;
        // No frequency constants and no RotaryEmbedding for absolute positions.
        let module = DenseDecoder::new(resolved, 0)?;
        let mut probe = GraphBuilder::new(Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        });
        let embeddings = probe.input(
            "embeddings",
            DataType::Float32,
            vec![1.into(), 1.into(), 16.into()],
        )?;
        let positions = probe.input(
            "wrong positions",
            DataType::Float32,
            vec![1.into(), 1.into()],
        )?;
        assert!(
            module
                .lower(std::num::NonZeroUsize::new(module.source_context()).unwrap())?
                .forward(
                    &mut probe.ops(),
                    DenseInputs {
                        embeddings: embeddings.clone(),
                        positions,
                        caches: vec![],
                        position_history: None,
                    }
                )
                .is_err()
        );
        probe.output("probe", &embeddings)?;
        let rejected = probe.finish()?;
        assert_eq!(
            rejected.num_nodes(),
            1,
            "learned ID dtype must be checked before non-unit gain nodes"
        );
        assert!(rejected.initializers().is_empty());
        let built = CausalLMTask {
            options: crate::models::decoder::TaskOptions {
                context_limit: std::num::NonZeroUsize::new(4),
                ..Default::default()
            },
        }
        .build(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
        )?;
        assert!(
            !built
                .graph
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "RotaryEmbedding")
        );
        assert_eq!(
            built
                .source_bindings
                .iter()
                .find(|t| t.name == "original absolute table")
                .unwrap()
                .logical_shape,
            [64, 16]
        );
        let mut wrong = def.clone();
        causal(&mut wrong.layers[0]).rotary_width = Some(4);
        assert!(
            resolve(wrong, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("cannot declare a rotary prefix")
        );
        let table = def.tensors.get_mut("original absolute table").unwrap();
        table.logical_shape[0] = 4;
        table.storage_shape[0] = 4;
        assert!(
            resolve(def, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("full original")
        );
        Ok(())
    }
    #[test]
    fn optional_pre_norm_slots_are_explicit_identity_and_parallel_contracts_stay_strict()
    -> Result<()> {
        let mut def = definition();
        let attention = causal(&mut def.layers[0]);
        attention.post_norm = attention.norm.take();
        let FinishDefinition::FeedForward {
            norm, post_norm, ..
        } = &mut def.layers[0].finish
        else {
            panic!("fixture requires the actual FFN finish")
        };
        *post_norm = norm.take();
        let count = def.tensors.len();
        let resolved = resolve(def.clone(), 4, 64)?;
        let module = DenseDecoder::new(resolved.clone(), 4096)?;
        let mut probe = GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes: 64,
        });
        let embeddings = probe.input(
            "wrong embeddings",
            DataType::Float16,
            vec![1.into(), 1.into(), 16.into()],
        )?;
        let positions = probe.input("positions", DataType::Int64, vec![1.into(), 1.into()])?;
        let error = module
            .lower(std::num::NonZeroUsize::new(module.source_context()).unwrap())?
            .forward(
                &mut probe.ops(),
                DenseInputs {
                    embeddings: embeddings.clone(),
                    positions,
                    caches: vec![],
                    position_history: None,
                },
            )
            .err()
            .expect("incompatible embedding dtype must fail before cache or operator construction");
        assert!(error.to_string().contains("dense computation is Float32"));
        probe.output("probe", &embeddings)?;
        let rejected = probe.finish()?;
        assert_eq!(rejected.num_nodes(), 1);
        assert!(rejected.initializers().is_empty());
        let built = lower(&resolved, 2048, 4096)?;
        assert_eq!(built.source_bindings.len(), count);
        assert_eq!(
            built
                .graph
                .initializers()
                .values()
                .filter(|w| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .count(),
            count,
            "identity normalization must not invent source parameters"
        );
        for residual in [
            ResidualKind::ParallelSharedNorm,
            ResidualKind::ParallelDualNorm,
        ] {
            let mut wrong = def.clone();
            wrong.layers[0].residual = residual;
            assert!(
                resolve(wrong, 4, 64)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("residual normalization")
            );
        }
        Ok(())
    }
    #[test]
    fn full_projection_query_key_norm_uses_distinct_q_and_k_widths() -> Result<()> {
        let mut def = definition();
        let query = tensor(&mut def.tensors, "original whole Q scale", &[16]);
        let key = tensor(&mut def.tensors, "original whole K scale", &[8]);
        causal(&mut def.layers[0]).query_key_norm = QueryKeyNorm::FullRms {
            query: query.clone(),
            key,
            epsilon: 1e-5,
        };
        let resolved = resolve(def.clone(), 4, 64)?;
        lower(&resolved, 2048, 4096)?;
        let scale = def.tensors.get_mut(&query).unwrap();
        scale.logical_shape = vec![4];
        scale.storage_shape = vec![4];
        assert!(
            resolve(def, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("entire actual projection width")
        );
        Ok(())
    }
    #[test]
    fn single_head_layer_normalization_requires_a_valid_epsilon() {
        let norms = BTreeMap::from([(
            0,
            SingleHeadLayerNorm::Key {
                scale: "key norm".into(),
                epsilon: 0.,
            },
        )]);
        let error = resolve_with_single_head_layer_norms(definition(), 4, 64, norms)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("centered per-head normalization requires finite positive epsilon"),
            "{error}"
        );
    }
    #[test]
    fn shared_dense_geometry_is_validated_before_build_and_retries() -> Result<()> {
        let mut wrong = definition();
        wrong.tensors.get_mut("query matrix").unwrap().logical_shape[0] = 15;
        wrong.tensors.get_mut("query matrix").unwrap().storage_shape[0] = 15;
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        if let QkvWeights::Separate { key, .. } = &mut causal(&mut wrong.layers[0]).qkv {
            key.bias = Some("missing scale".into());
        } else {
            panic!("fixture uses separate projections");
        }
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        tensor(&mut wrong.tensors, "unclaimed semantic branch", &[16]);
        assert!(resolve(wrong, 4, 64).is_err());
        let model = resolve(definition(), 4, 64)?;
        assert!(lower(&model, 1024, 1).is_err());
        assert!(lower(&model, 1, 4096).is_err());
        assert!(lower(&model, 1024, 4096).is_ok());
        Ok(())
    }
    #[test]
    fn context_selected_rotary_is_cold_lowered_from_effective_capacity_and_keeps_original_roles()
    -> Result<()> {
        let mut def = definition();
        causal(&mut def.layers[0]).rotary_width = Some(2);
        let short = tensor(&mut def.tensors, "original short factors", &[1]);
        let long = tensor(&mut def.tensors, "original long factors", &[1]);
        def.position = PositionEncoding::Rotary {
            base: 10000.,
            scale: 1.,
            layout: RotaryLayout::SplitHalves,
            factors: RotaryFactors::ContextSelected {
                short: short.clone(),
                long: long.clone(),
                original_context: std::num::NonZeroUsize::new(8).unwrap(),
            },
            cos_sin_scale: 1.7,
        };
        let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        assert_eq!(
            module
                .rotary_factor_bindings()
                .iter()
                .map(|b| b.name.as_str())
                .collect::<Vec<_>>(),
            [short.as_str(), long.as_str()]
        );
        for (cap, expected, unused) in [(6, &short, &long), (8, &short, &long), (12, &long, &short)]
        {
            let lowered = module.lower(std::num::NonZeroUsize::new(cap).unwrap())?;
            let rotary = lowered.rotaries[0].as_ref().unwrap();
            assert_eq!(rotary.factors.as_ref().unwrap().binding().name, *expected);
            assert_eq!(rotary.cos_sin_scale, 1.7);
            let product = CausalLMTask {
                options: crate::models::decoder::TaskOptions {
                    context_limit: std::num::NonZeroUsize::new(cap),
                    ..Default::default()
                },
            }
            .build(
                &module,
                Limits {
                    max_nodes: 1024,
                    max_inline_bytes: 4096,
                },
            )?;
            assert_eq!(product.max_sequence_length, cap);
            assert!(product.source_bindings.iter().any(|b| b.name == *unused));
            let emitted = product
                .graph
                .initializers()
                .iter()
                .filter(|(_, w)| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .map(|(id, _)| product.graph.value(*id).name.as_deref().unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            assert!(emitted.contains(expected.as_str()) && !emitted.contains(unused.as_str()));
        }
        let error = module
            .lower(std::num::NonZeroUsize::new(65).unwrap())
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("effective capacity 65") && error.contains("source_context 64"),
            "{error}"
        );
        Ok(())
    }
    include!("dense/position_history_tests.rs");
}
