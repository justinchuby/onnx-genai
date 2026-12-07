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
        self, Activation, ExpertGateUp, ExpertLinear, GatedMlp, LayerNorm, Linear, Mlp,
        Projection3, RmsNorm, RoutedMlp, Routing, SlidingWindowMask, Softcap, WindowInputs,
    },
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};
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
    Layer(LayerNorm),
    HeadLayer(nn::HeadLayerNorm),
}
impl Module for NormalizationModule {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value) -> Result<Value> {
        match self {
            Self::Rms(norm) => norm.forward(op, input),
            Self::Layer(norm) => norm.forward(op, input),
            Self::HeadLayer(norm) => norm.forward(op, input),
        }
    }
}
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub embedding: String,
    pub output_norm: String,
    pub output_norm_bias: Option<String>,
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
    Routed(RoutedWeights),
}
#[derive(Clone)]
pub(crate) enum FeedForwardModule {
    Plain(Mlp),
    Gated(GatedMlp),
    Routed(RoutedMlp),
}
impl std::fmt::Debug for FeedForwardModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Plain(_) => "Mlp",
            Self::Gated(_) => "GatedMlp",
            Self::Routed(_) => "RoutedMlp",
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
        }
    }
}
/// Original normalization source roles for an explicit pre- or post-branch slot.
#[derive(Clone, Debug)]
pub struct NormalizationWeights {
    pub scale: String,
    pub bias: Option<String>,
}
#[derive(Clone, Debug)]
pub struct DenseLayerWeights {
    pub attention_post_norm: Option<NormalizationWeights>,
    pub feed_forward_post_norm: Option<NormalizationWeights>,
    pub query_key_norm: QueryKeyNorm,
    /// None explicitly preserves the raw residual input; no parameter is synthesized.
    pub attention_norm: Option<NormalizationWeights>,
    pub qkv: QkvWeights,
    pub attention_output: LinearWeights,
    /// None explicitly leaves the FFN input unnormalized in sequential topology.
    pub feed_forward_norm: Option<NormalizationWeights>,
    pub feed_forward: FeedForwardWeights,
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
}
impl RotaryFactors {
    pub fn source_keys(&self) -> Vec<&str> {
        match self {
            Self::None => vec![],
            Self::Static { source } => vec![source],
            Self::ContextSelected { short, long, .. } => vec![short, long],
        }
    }
}
#[derive(Clone, Debug)]
pub enum PositionEncoding {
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
    /// Positive width includes the current token; None means full attention.
    /// Local masks retain complete KV and use actual cache append indices.
    pub attention_window: Option<usize>,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub rotary_width: Option<usize>,
    pub declared_key_width: Option<usize>,
    pub declared_value_width: Option<usize>,
    pub declared_feed_forward: Option<usize>,
    pub weights: DenseLayerWeights,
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
struct DenseLayer {
    residual: ResidualKind,
    projection: Projection3,
    rotary_width: Option<usize>,
    attention_window: Option<usize>,
    query_heads: usize,
    kv_heads: usize,
    head_width: usize,
    weights: DenseLayerWeights,
    mlp: FeedForwardModule,
}
/// Only resolve() constructs this private validated structural capability.
#[derive(Clone, Debug)]
pub struct ResolvedDenseModel {
    normalization: NormalizationKind,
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
                FeedForwardModule::Gated(GatedMlp::new(pair, down, activation)?),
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
            Ok((FeedForwardModule::Routed(module), width))
        }
    }
}
/// The one geometry validator shared by all input frontends. Wire field typing,
/// semantic-field closure and container source ranges are frontend obligations.
pub fn resolve(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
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
    require(
        &def.weights.output_norm,
        shape(&def.tensors, &def.weights.output_norm)? == [def.hidden],
        "output normalization must have one scale per hidden feature",
    )?;
    used.insert(def.weights.output_norm.clone());
    validate_norm_bias(
        &def.tensors,
        def.normalization,
        def.weights.output_norm_bias.as_deref(),
        def.hidden,
        &mut used,
    )?;
    let (output_vocab, output_width) = linear_shape(&def.tensors, &def.weights.output, &mut used)?;
    require(
        "output projection",
        output_width == def.hidden && output_vocab <= input_vocab,
        "output must project hidden width to actual admitted input IDs",
    )?;
    let mut layers = Vec::with_capacity(def.layers.len());
    for layer in def.layers {
        let w = &layer.weights;
        let qh = layer.query_heads;
        let kh = layer.kv_heads;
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
        require(
            "head width",
            width > 0 && k / kh == width && v / kh == width,
            "complete Q/K/V head widths must match and be positive",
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
        if let QueryKeyNorm::PerHeadLayer {
            query,
            key,
            epsilon,
        } = &w.query_key_norm
        {
            require(
                "query/key LayerNorm epsilon",
                epsilon.is_finite() && *epsilon > 0.,
                "centered per-head normalization requires finite positive epsilon",
            )?;
            for (role, heads) in [(query, qh), (key, kh)] {
                require(
                    role,
                    shape(&def.tensors, role)? == [heads, width],
                    "original head-specific LayerNorm scale must be [actual heads,head width]",
                )?;
                used.insert(role.clone());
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
        let rotary_width = match &def.position {
            PositionEncoding::Rotary { .. } => {
                let prefix = layer.rotary_width.unwrap_or(width);
                require(
                    "rotary width",
                    prefix > 0 && prefix <= width && prefix.is_multiple_of(2),
                    "rotary prefix must be positive, even and no wider than the actual head",
                )?;
                Some(prefix)
            }
            PositionEncoding::LearnedAbsolute { .. } => {
                require(
                    "learned position policy",
                    layer.rotary_width.is_none(),
                    "learned absolute positions cannot declare a rotary prefix; remove the incompatible rotary fact",
                )?;
                None
            }
        };
        require(
            "declared head width",
            layer.declared_key_width.is_none_or(|n| n == width)
                && layer.declared_value_width.is_none_or(|n| n == width),
            "declared head geometry differs from source projections",
        )?;
        let (o, oi) = linear_shape(&def.tensors, &w.attention_output, &mut used)?;
        require(
            "attention output",
            o == def.hidden && oi == q,
            "attention projection does not match concatenated query heads/residual width",
        )?;
        require(
            "residual normalization",
            match layer.residual {
                ResidualKind::Sequential => true,
                ResidualKind::ParallelSharedNorm => {
                    w.attention_norm.is_some() && w.feed_forward_norm.is_none()
                }
                ResidualKind::ParallelDualNorm => {
                    w.attention_norm.is_some() && w.feed_forward_norm.is_some()
                }
            },
            "shared parallel residual requires an actual attention pre-norm and no second pre-norm; dual parallel residual requires both independent source norms; select explicit sequential identity slots for a post-norm-only topology",
        )?;
        for norm in [
            &w.attention_norm,
            &w.feed_forward_norm,
            &w.attention_post_norm,
            &w.feed_forward_post_norm,
        ]
        .into_iter()
        .flatten()
        {
            require(
                &norm.scale,
                shape(&def.tensors, &norm.scale)? == [def.hidden],
                "normalization scale must have one value per actual residual feature",
            )?;
            used.insert(norm.scale.clone());
            validate_norm_bias(
                &def.tensors,
                def.normalization,
                norm.bias.as_deref(),
                def.hidden,
                &mut used,
            )?;
        }
        require(
            "attention window",
            layer
                .attention_window
                .is_none_or(|n| n > 0 && i64::try_from(n).is_ok()),
            "a declared local window must be positive and fit int64; use None for explicit full attention",
        )?;
        let (mlp, ff) = feed_forward(
            &def.tensors,
            &w.feed_forward,
            def.activation,
            def.hidden,
            &mut used,
        )?;
        require(
            "declared feed forward",
            layer.declared_feed_forward.is_none_or(|n| n == ff),
            "declared feed-forward width differs from source projections",
        )?;
        if let (PositionEncoding::Rotary { factors, .. }, Some(rotary_width)) =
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
        layers.push(DenseLayer {
            residual: layer.residual,
            projection,
            rotary_width,
            attention_window: layer.attention_window,
            query_heads: qh,
            kv_heads: kh,
            head_width: width,
            weights: layer.weights,
            mlp,
        });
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
    scale: &str,
    bias: Option<&str>,
) -> Result<NormalizationModule> {
    let scale = parameter(c, scale)?;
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
        })
    }
    pub(crate) fn phases(
        &self,
        op: &mut OpBuilder<'_>,
        positions: &Value,
    ) -> Result<(Value, Value)> {
        let positions = op.cast(positions, DataType::Float32)?;
        let scaled = op.onnx(
            "Div",
            &[Input::Value(&positions), Input::F32(self.scale)],
            &[],
        )?;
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
        let angles = op.mul(&column, &frequencies)?;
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
    pub window: Option<&'a SlidingWindowMask>,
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
        window,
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
    let mut attributes = vec![
        ("is_causal", Attribute::Int(1)),
        ("q_num_heads", Attribute::Int(query_heads as i64)),
        ("kv_num_heads", Attribute::Int(kv_heads as i64)),
    ];
    if let Some(scale) = scale {
        attributes.push(("scale", Attribute::Float(scale)));
    }
    if let Some(cap) = softcap {
        attributes.push(("softcap", Attribute::Float(cap)));
    }
    let window = window
        .map(|mask| {
            mask.forward(
                op,
                WindowInputs {
                    query: query.clone(),
                    past_key: past_key.clone(),
                },
            )
        })
        .transpose()?;
    let mut attended = op
        .onnx_multi(
            "Attention",
            3,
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
    let context = attended
        .next()
        .ok_or_else(|| invalid("attention", "canonical operator omitted context"))?;
    let mut key = attended
        .next()
        .ok_or_else(|| invalid("attention", "canonical operator omitted present key"))?;
    let mut value = attended
        .next()
        .ok_or_else(|| invalid("attention", "canonical operator omitted present value"))?;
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
/// One sequential residual/FFN envelope shared by dense and mixed-state decoders.
pub(crate) fn sequential_finish<N, F>(
    op: &mut OpBuilder<'_>,
    residual: Value,
    branch: Value,
    norm: Option<&N>,
    mlp: &F,
    post: Option<&N>,
    gain: f32,
) -> Result<Value>
where
    N: Module<Inputs = Value, Outputs = Value>,
    F: Module<Inputs = Value, Outputs = Value>,
{
    let branch = apply_gain(op, branch, gain)?;
    let residual = op.add(&residual, &branch)?;
    let unit = match norm {
        Some(norm) => norm.forward(op, residual.clone())?,
        None => residual.clone(),
    };
    let branch = mlp.forward(op, unit)?;
    let branch = match post {
        Some(norm) => norm.forward(op, branch)?,
        None => branch,
    };
    let branch = apply_gain(op, branch, gain)?;
    op.add(&residual, &branch)
}
#[derive(Clone, Copy)]
enum NormalizationExtent {
    HeadFeatures,
    FullProjection,
}
#[derive(Clone)]
struct QueryKeyNormalizer {
    extent: NormalizationExtent,
    query: NormalizationModule,
    key: NormalizationModule,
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
            return Ok((self.query.forward(op, query)?, self.key.forward(op, key)?));
        }
        let query = op.reshape_to(&query, &[0, 0, qh as i64, width as i64])?;
        let query = self.query.forward(op, query)?;
        let query = op.reshape_to(&query, &[0, 0, -1])?;
        let key = op.reshape_to(&key, &[0, 0, kh as i64, width as i64])?;
        let key = self.key.forward(op, key)?;
        let key = op.reshape_to(&key, &[0, 0, -1])?;
        Ok((query, key))
    }
}
#[derive(Clone)]
pub struct KvValues {
    pub key: Value,
    pub value: Value,
}
pub struct DenseInputs {
    pub embeddings: Value,
    pub positions: Value,
    pub caches: Vec<KvValues>,
}
pub struct DenseOutputs {
    pub logits: Value,
    pub hidden: Value,
    pub caches: Vec<KvValues>,
}
struct BlockInputs {
    hidden: Value,
    positions: Value,
    cache: KvValues,
}
struct BlockOutputs {
    hidden: Value,
    cache: KvValues,
}
#[derive(Clone)]
enum ResidualModule {
    Sequential {
        pre: Option<NormalizationModule>,
        post: Option<NormalizationModule>,
    },
    Parallel {
        input: ParallelInput,
        post: Option<NormalizationModule>,
    },
}
#[derive(Clone)]
enum ParallelInput {
    SharedAttentionNormalized,
    Independent(NormalizationModule),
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
}
impl RotarySpec {
    fn lower(&self, capacity: std::num::NonZeroUsize) -> Result<Rotary> {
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
struct DenseBlock {
    residual_gain: f32,
    window: Option<SlidingWindowMask>,
    attention_norm: Option<NormalizationModule>,
    attention_post_norm: Option<NormalizationModule>,
    attention_softcap: Option<f32>,
    qkv: Projection3,
    output: Linear,
    query_key_normalizer: Option<QueryKeyNormalizer>,
    rotary: Option<RotarySpec>,
    residual: ResidualModule,
    mlp: FeedForwardModule,
    query_heads: usize,
    kv_heads: usize,
    width: usize,
    cache_dtype: DataType,
    attention_scale: Option<f32>,
}
impl DenseBlock {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs,
        rotary: Option<&Rotary>,
    ) -> Result<BlockOutputs> {
        let normalized = match &self.attention_norm {
            Some(norm) => norm.forward(op, input.hidden.clone())?,
            None => input.hidden.clone(),
        };
        let projected = self.qkv.forward(op, normalized.clone())?;
        let (mut query, mut key, value) = (projected.query, projected.key, projected.value);
        if let Some(norm) = &self.query_key_normalizer {
            (query, key) =
                norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)?;
        }
        if let Some(rotary) = rotary {
            let (cos, sin) = rotary.phases(op, &input.positions)?;
            query = rotary.rotate(op, &query, &cos, &sin, self.query_heads)?;
            key = rotary.rotate(op, &key, &cos, &sin, self.kv_heads)?;
        }
        let (context, cache) = causal_attention(
            op,
            query,
            key,
            value,
            input.cache,
            CausalAttentionOptions {
                query_heads: self.query_heads,
                kv_heads: self.kv_heads,
                cache_dtype: self.cache_dtype,
                scale: self.attention_scale,
                softcap: self.attention_softcap,
                window: self.window.as_ref(),
            },
        )?;
        let (key, value) = (cache.key, cache.value);
        let projected = self.output.forward(op, context)?;
        let projected = match &self.attention_post_norm {
            Some(norm) => norm.forward(op, projected)?,
            None => projected,
        };
        let hidden = match &self.residual {
            ResidualModule::Sequential { pre, post } => sequential_finish(
                op,
                input.hidden,
                projected,
                pre.as_ref(),
                &self.mlp,
                post.as_ref(),
                self.residual_gain,
            )?,
            ResidualModule::Parallel {
                input: source,
                post,
            } => {
                let ffn_input = match source {
                    ParallelInput::SharedAttentionNormalized => normalized,
                    ParallelInput::Independent(norm) => norm.forward(op, input.hidden.clone())?,
                };
                let ffn = self.mlp.forward(op, ffn_input)?;
                let ffn = match post {
                    Some(norm) => norm.forward(op, ffn)?,
                    None => ffn,
                };
                let branches = op.add(&projected, &ffn)?;
                op.add(&input.hidden, &branches)?
            }
        };
        Ok(BlockOutputs {
            hidden,
            cache: KvValues { key, value },
        })
    }
}
/// Mathematical decoder over raw embedding values. Token lookup, public names
/// and representation selection belong to CausalLMTask.
#[derive(Clone)]
pub struct DenseDecoder {
    logits_gain: f32,
    pub input_embedding: Parameter,
    learned_position: Option<nn::LearnedAbsolutePosition>,
    blocks: Vec<DenseBlock>,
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
    /// Declared original factor roles; executable GGUF admission scans these
    /// against its canonical complete source group before graph publication.
    pub(crate) fn rotary_factor_bindings(&self) -> Vec<&TensorBinding> {
        let mut bindings = Vec::new();
        for block in &self.blocks {
            if let Some(rotary) = &block.rotary {
                match &rotary.factors {
                    RotaryFactorParameters::None => {}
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
            .try_fold(0usize, |sum, l| {
                (l.rotary_width.unwrap_or(0) / 2)
                    .checked_mul(4)
                    .and_then(|n| sum.checked_add(n))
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
        let mut blocks = Vec::new();
        for layer in &c.layers {
            let rotary = match (&c.position, layer.rotary_width) {
                (
                    PositionEncoding::Rotary {
                        base,
                        scale,
                        layout,
                        factors,
                        cos_sin_scale,
                    },
                    Some(width),
                ) => {
                    let factors = match factors {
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
                    };
                    Some(RotarySpec {
                        width,
                        base: *base,
                        scale: *scale,
                        layout: *layout,
                        cos_sin_scale: *cos_sin_scale,
                        factors,
                    })
                }
                (PositionEncoding::LearnedAbsolute { .. }, None) => None,
                _ => {
                    return Err(invalid(
                        "position encoding",
                        "validated positional policy and layer prefix disagree; rebuild the typed definition",
                    ));
                }
            };
            let weights = &layer.weights;
            let query_key_normalizer = match &weights.query_key_norm {
                QueryKeyNorm::None => None,
                QueryKeyNorm::PerHeadRms {
                    query,
                    key,
                    epsilon,
                } => Some(QueryKeyNormalizer {
                    extent: NormalizationExtent::HeadFeatures,
                    query: NormalizationModule::Rms(RmsNorm::new(
                        parameter(&c, query)?,
                        *epsilon,
                        DataType::Float32,
                    )?),
                    key: NormalizationModule::Rms(RmsNorm::new(
                        parameter(&c, key)?,
                        *epsilon,
                        DataType::Float32,
                    )?),
                }),
                QueryKeyNorm::PerHeadLayer {
                    query,
                    key,
                    epsilon,
                } => Some(QueryKeyNormalizer {
                    extent: NormalizationExtent::HeadFeatures,
                    query: NormalizationModule::HeadLayer(nn::HeadLayerNorm::new(
                        parameter(&c, query)?,
                        *epsilon,
                    )?),
                    key: NormalizationModule::HeadLayer(nn::HeadLayerNorm::new(
                        parameter(&c, key)?,
                        *epsilon,
                    )?),
                }),
                QueryKeyNorm::FullRms {
                    query,
                    key,
                    epsilon,
                } => Some(QueryKeyNormalizer {
                    extent: NormalizationExtent::FullProjection,
                    query: NormalizationModule::Rms(RmsNorm::new(
                        parameter(&c, query)?,
                        *epsilon,
                        DataType::Float32,
                    )?),
                    key: NormalizationModule::Rms(RmsNorm::new(
                        parameter(&c, key)?,
                        *epsilon,
                        DataType::Float32,
                    )?),
                }),
            };
            blocks.push(DenseBlock {
                residual_gain: c.residual_gain,
                window: layer
                    .attention_window
                    .map(SlidingWindowMask::new)
                    .transpose()?,
                attention_norm: weights.attention_norm.as_ref().map(|norm|normalization(&c,&norm.scale,norm.bias.as_deref())).transpose()?,
                attention_post_norm: weights
                    .attention_post_norm
                    .as_ref()
                    .map(|norm| normalization(&c, &norm.scale, norm.bias.as_deref()))
                    .transpose()?,
                attention_softcap: c.attention_softcap,
                qkv: layer.projection.clone(),
                output: affine(&c, &weights.attention_output)?,
                query_key_normalizer,
                rotary,
                residual: match layer.residual {
                    ResidualKind::ParallelSharedNorm | ResidualKind::ParallelDualNorm => ResidualModule::Parallel {
                        input: match layer.residual {
                            ResidualKind::ParallelSharedNorm => ParallelInput::SharedAttentionNormalized,
                            ResidualKind::ParallelDualNorm => {let norm=weights.feed_forward_norm.as_ref().ok_or_else(||invalid("residual norm","validated independent parallel FFN norm is absent"))?;ParallelInput::Independent(normalization(&c,&norm.scale,norm.bias.as_deref())?)},
                            ResidualKind::Sequential => return Err(invalid("residual norm","sequential layer entered a parallel constructor; preserve validated residual capability")),
                        },
                        post: weights
                            .feed_forward_post_norm
                            .as_ref()
                            .map(|norm| normalization(&c, &norm.scale, norm.bias.as_deref()))
                            .transpose()?,
                    },
                    ResidualKind::Sequential => ResidualModule::Sequential {
                        pre: weights.feed_forward_norm.as_ref().map(|norm|normalization(&c,&norm.scale,norm.bias.as_deref())).transpose()?,
                        post: weights
                            .feed_forward_post_norm
                            .as_ref()
                            .map(|norm| normalization(&c, &norm.scale, norm.bias.as_deref()))
                            .transpose()?,
                    },
                },
                mlp: layer.mlp.clone(),
                query_heads: layer.query_heads,
                kv_heads: layer.kv_heads,
                width: layer.head_width,
                cache_dtype: c.cache_dtype,
                attention_scale: c.attention_scale,
            });
        }
        Ok(Self {
            logits_gain: c.logits_gain,
            input_embedding: parameter(&c, &c.weights.embedding)?,
            learned_position: match &c.position {
                PositionEncoding::LearnedAbsolute { embedding } => {
                    Some(nn::LearnedAbsolutePosition::new(parameter(&c, embedding)?)?)
                }
                PositionEncoding::Rotary { .. } => None,
            },
            output_norm: normalization(
                &c,
                &c.weights.output_norm,
                c.weights.output_norm_bias.as_deref(),
            )?,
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
            .map(|b| {
                b.rotary
                    .as_ref()
                    .map(|r| r.lower(effective_context))
                    .transpose()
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
        op.type_info(&input.positions)?;
        if let Some(position) = &decoder.learned_position {
            position.validate_ids(op, &input.positions)?;
        }
        for cache in &input.caches {
            op.type_info(&cache.key)?;
            op.type_info(&cache.value)?;
        }
        require(
            "cache participants",
            input.caches.len() == decoder.blocks.len(),
            "every decoder layer requires its actual key/value pair",
        )?;
        let mut hidden = if decoder.gain == 1. {
            input.embeddings
        } else {
            op.onnx(
                "Mul",
                &[Input::Value(&input.embeddings), Input::F32(decoder.gain)],
                &[],
            )?
        };
        if let Some(position) = &decoder.learned_position {
            let positional = position.forward(op, input.positions.clone())?;
            hidden = op.add(&hidden, &positional)?;
        }
        let mut caches = Vec::new();
        for ((block, cache), rotary) in decoder.blocks.iter().zip(input.caches).zip(&self.rotaries)
        {
            let result = block.forward(
                op,
                BlockInputs {
                    hidden,
                    positions: input.positions.clone(),
                    cache,
                },
                rotary.as_ref(),
            )?;
            hidden = result.hidden;
            caches.push(result.cache);
        }
        let hidden = decoder.output_norm.forward(op, hidden)?;
        let logits = decoder.output.forward(op, hidden.clone())?;
        let logits = apply_gain(op, logits, decoder.logits_gain)?;
        let logits = match &decoder.final_softcap {
            Some(cap) => cap.forward(op, logits)?,
            None => logits,
        };
        Ok(DenseOutputs {
            logits,
            hidden,
            caches,
        })
    }
}
#[derive(Clone, Copy, Default)]
pub struct CausalLMTask {
    pub options: crate::models::decoder::TaskOptions,
}
impl CausalLMTask {
    pub fn build(self, module: &DenseDecoder, limits: Limits) -> Result<BuiltModel> {
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let past = graph.symbol("past_tokens")?;
        let input = match self.options.sequence_source {
            onnx_genai_metadata::SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
                crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                    .forward(&mut graph.ops(), ids)?
            }
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![batch, tokens, module.hidden.into()],
            )?,
        };
        let positions = graph.input("position_ids", DataType::Int64, vec![batch, tokens])?;
        let mut caches = Vec::new();
        let mut cache_bindings = Vec::new();
        for (i, layer) in module.blocks.iter().enumerate() {
            let key_name = format!("past_key_values.{i}.key");
            let value_name = format!("past_key_values.{i}.value");
            let shape = vec![batch, layer.kv_heads.into(), past, layer.width.into()];
            let key = graph.input(&key_name, module.cache_dtype, shape.clone())?;
            let value = graph.input(&value_name, module.cache_dtype, shape)?;
            caches.push(KvValues { key, value });
            cache_bindings.push((key_name, format!("present.{i}.key")));
            cache_bindings.push((value_name, format!("present.{i}.value")));
        }
        let result = lowered.forward(
            &mut graph.ops(),
            DenseInputs {
                embeddings: input,
                positions,
                caches,
            },
        )?;
        graph.output("logits", &result.logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        for (i, cache) in result.caches.into_iter().enumerate() {
            graph.output(&format!("present.{i}.key"), &cache.key)?;
            graph.output(&format!("present.{i}.value"), &cache.value)?;
        }
        Ok(BuiltModel {
            input_embedding: module.input_embedding.binding().clone(),
            decoder: head_major_decoder_abi(self.options.sequence_source, &cache_bindings),
            graph: graph.finish()?,
            source_bindings: module.source_bindings.clone(),
            input_vocab: module.input_vocab,
            output_vocab: module.output_vocab,
            max_sequence_length: capacity.get(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let w = DenseLayerWeights {
            attention_post_norm: None,
            feed_forward_post_norm: None,
            query_key_norm: QueryKeyNorm::None,
            attention_norm: Some(NormalizationWeights {
                scale: tensor(&mut tensors, "attention scale", &[16]),
                bias: None,
            }),
            qkv: crate::models::dense::QkvWeights::Separate {
                query: projection(&mut tensors, "query matrix", 16, 16),
                key: projection(&mut tensors, "key matrix", 8, 16),
                value: projection(&mut tensors, "value matrix", 8, 16),
            },
            attention_output: projection(&mut tensors, "mix heads", 16, 16),
            feed_forward_norm: Some(NormalizationWeights {
                scale: tensor(&mut tensors, "ff scale", &[16]),
                bias: None,
            }),
            feed_forward: FeedForwardWeights::Gated {
                gate_up: GateUpWeights::Separate {
                    gate: projection(&mut tensors, "gate matrix", 24, 16),
                    up: projection(&mut tensors, "expand matrix", 24, 16),
                },
                down: projection(&mut tensors, "contract matrix", 16, 24),
            },
        };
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
                output_norm,
                output_norm_bias: None,
                output,
            },
            layers: vec![DenseLayerDefinition {
                residual: crate::models::dense::ResidualKind::Sequential,
                attention_window: None,
                query_heads: 4,
                kv_heads: 2,
                rotary_width: None,
                declared_key_width: None,
                declared_value_width: None,
                declared_feed_forward: Some(24),
                weights: w,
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
                .nodes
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
                        caches: vec![]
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
        assert!(rejected.initializers.is_empty());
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
                .nodes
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
        wrong.layers[0].rotary_width = Some(4);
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
        let weights = &mut def.layers[0].weights;
        weights.attention_post_norm = weights.attention_norm.take();
        weights.feed_forward_post_norm = weights.feed_forward_norm.take();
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
                },
            )
            .err()
            .expect("incompatible embedding dtype must fail before cache or operator construction");
        assert!(error.to_string().contains("dense computation is Float32"));
        probe.output("probe", &embeddings)?;
        let rejected = probe.finish()?;
        assert_eq!(rejected.num_nodes(), 1);
        assert!(rejected.initializers.is_empty());
        let built = lower(&resolved, 2048, 4096)?;
        assert_eq!(built.source_bindings.len(), count);
        assert_eq!(
            built
                .graph
                .initializers
                .values()
                .filter(|w| matches!(w, onnx_runtime_ir::WeightRef::Unresolved { .. }))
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
        def.layers[0].weights.query_key_norm = QueryKeyNorm::FullRms {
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
    fn shared_dense_geometry_is_validated_before_build_and_retries() -> Result<()> {
        let mut wrong = definition();
        wrong.tensors.get_mut("query matrix").unwrap().logical_shape[0] = 15;
        wrong.tensors.get_mut("query matrix").unwrap().storage_shape[0] = 15;
        assert!(resolve(wrong, 4, 64).is_err());
        let mut wrong = definition();
        if let QkvWeights::Separate { key, .. } = &mut wrong.layers[0].weights.qkv {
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
        def.layers[0].rotary_width = Some(2);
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
                .initializers
                .iter()
                .filter(|(_, w)| matches!(w, onnx_runtime_ir::WeightRef::Unresolved { .. }))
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
}
