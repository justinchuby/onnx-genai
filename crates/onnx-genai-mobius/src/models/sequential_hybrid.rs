//! Standard pre-norm sequential decoder with typed attention/recurrent carries.
//! No family names, lexical hash inputs, stream mixers or invented parameters.
use super::{
    decoder::{BuiltModel, TaskOptions},
    dense::{
        self, FeedForwardModule, FeedForwardWeights, GateUpWeights, KvValues, QkvWeights, Rotary,
        RotaryLayout,
    },
    state_ports::{PortMode, group, port},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{
        Activation, ExpertGateUp, ExpertLinear, GatedDeltaMixer, GatedDeltaMixerConfig,
        GatedDeltaMixerInputs, GatedDeltaMixerWeights, HeadwiseGateProjection, Linear, Projection3,
        ProjectionPairWeights, RmsNorm, RoutedMlp, RoutedWithShared, RouterScore, Routing,
    },
};
use onnx_genai_metadata::{
    DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing, StatePortRole,
    StateUpdate,
};
use onnx_runtime_ir::DataType;
use std::collections::{BTreeMap, BTreeSet};
fn bad(why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("sequential hybrid decoder: {why}"))
}
#[derive(Clone, Debug)]
pub enum SourcePair {
    Separate {
        first: String,
        second: String,
    },
    Concatenated(String),
    GroupedFields {
        projection: String,
        groups: usize,
        first: Vec<usize>,
        second: Vec<usize>,
    },
}
#[derive(Clone, Debug)]
pub struct DeltaWeights {
    pub qkv_gate: SourcePair,
    pub beta_alpha: SourcePair,
    pub convolution: String,
    pub decay: String,
    pub dt_bias: String,
    pub norm: String,
    pub output: String,
}
#[derive(Clone, Debug)]
pub enum AttentionProjection {
    Qkv(QkvWeights),
    HeadwiseGate {
        query: LinearWeights,
        key: LinearWeights,
        value: LinearWeights,
    },
}
#[derive(Clone, Debug)]
pub enum HeadNormalization {
    None,
    Rms { query: String, key: String },
}
#[derive(Clone, Debug)]
pub struct AttentionDefinition {
    pub projection: AttentionProjection,
    pub head_norm: HeadNormalization,
    pub output: LinearWeights,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub rotary_width: usize,
    pub rotary_base: f64,
    pub rotary_scale: f32,
    pub rotary_layout: RotaryLayout,
}
#[derive(Clone, Debug)]
pub enum MixerDefinition {
    Attention(AttentionDefinition),
    GatedDelta {
        config: GatedDeltaMixerConfig,
        weights: DeltaWeights,
    },
}
#[derive(Clone, Debug)]
pub enum ExpertProjection {
    Separate { gate: String, up: String },
    Concatenated { source: String, intermediate: usize },
}
#[derive(Clone, Debug)]
pub struct RoutedDefinition {
    pub router: LinearWeights,
    pub gate_up: ExpertProjection,
    pub down: String,
    pub experts: usize,
    pub routing: Routing,
}
#[derive(Clone, Debug)]
pub enum FfnDefinition {
    Dense(FeedForwardWeights),
    RoutedShared {
        routed: RoutedDefinition,
        shared_gate: LinearWeights,
        shared_up: LinearWeights,
        shared_down: LinearWeights,
        gate: String,
    },
}
#[derive(Clone, Debug)]
pub struct LayerDefinition {
    pub mixer_norm: String,
    pub ffn_norm: String,
    pub mixer: MixerDefinition,
    pub ffn: FfnDefinition,
    pub declared_ffn: Option<usize>,
}
#[derive(Clone, Debug)]
pub struct Definition {
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: Option<usize>,
    pub epsilon: f32,
    pub activation: Activation,
    pub embedding: String,
    pub output_norm: String,
    pub output: LinearWeights,
    pub layers: Vec<LayerDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

// Normalize public definitions and frontend-specific sources before binding weights.
pub(crate) struct DecoderSources {
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: Option<usize>,
    pub epsilon: f32,
    pub activation: Activation,
    pub embedding: String,
    pub output_norm: String,
    pub output: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub(crate) struct LayerSources {
    pub mixer_norm: String,
    pub ffn_norm: String,
    pub mixer: MixerSources,
    pub ffn: FfnSources,
    pub declared_ffn: Option<usize>,
}

pub(crate) enum MixerSources {
    Attention {
        definition: AttentionDefinition,
        output_gate: Option<LinearWeights>,
    },
    GatedDelta {
        config: GatedDeltaMixerConfig,
        weights: DeltaWeights,
    },
}

pub(crate) struct SharedSources {
    pub up: LinearWeights,
    pub down: LinearWeights,
    pub gate: LinearWeights,
    pub scalar_gate: Option<String>,
    pub declared_width: Option<usize>,
}

pub(crate) enum FfnSources {
    Dense(FeedForwardWeights),
    Routed {
        routed: RoutedDefinition,
        score: RouterScore,
        selection_bias: Option<String>,
        shared: Option<Box<SharedSources>>,
    },
}

impl From<LayerDefinition> for LayerSources {
    fn from(layer: LayerDefinition) -> Self {
        Self {
            mixer_norm: layer.mixer_norm,
            ffn_norm: layer.ffn_norm,
            mixer: match layer.mixer {
                MixerDefinition::Attention(definition) => MixerSources::Attention {
                    definition,
                    output_gate: None,
                },
                MixerDefinition::GatedDelta { config, weights } => {
                    MixerSources::GatedDelta { config, weights }
                }
            },
            ffn: match layer.ffn {
                FfnDefinition::Dense(weights) => FfnSources::Dense(weights),
                FfnDefinition::RoutedShared {
                    routed,
                    shared_gate,
                    shared_up,
                    shared_down,
                    gate,
                } => FfnSources::Routed {
                    routed,
                    score: RouterScore::Softmax,
                    selection_bias: None,
                    shared: Some(Box::new(SharedSources {
                        gate: shared_gate,
                        up: shared_up,
                        down: shared_down,
                        scalar_gate: Some(gate),
                        declared_width: None,
                    })),
                },
            },
            declared_ffn: layer.declared_ffn,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum CarryKind {
    Kv {
        heads: usize,
        width: usize,
    },
    Delta {
        channels: usize,
        history: usize,
        heads: usize,
        key_width: usize,
        value_width: usize,
    },
}
#[derive(Clone)]
pub enum Carry {
    Kv(KvValues),
    Delta {
        convolution: Value,
        recurrent: Value,
    },
}
pub struct Inputs {
    pub embeddings: Value,
    pub positions: Value,
    pub carries: Vec<Carry>,
}
pub struct Outputs {
    pub hidden: Value,
    pub logits: Value,
    pub carries: Vec<Carry>,
}
#[derive(Clone)]
enum Projection {
    Qkv {
        weights: Projection3,
        output_gate: Option<Linear>,
    },
    HeadwiseGate {
        query: HeadwiseGateProjection,
        key: Linear,
        value: Linear,
    },
}
#[derive(Clone)]
enum HeadNorm {
    None,
    Rms { query: RmsNorm, key: RmsNorm },
}
#[derive(Clone)]
struct Attention {
    projection: Projection,
    head_norm: HeadNorm,
    rotary: Rotary,
    output: Linear,
    heads: usize,
    kv_heads: usize,
}
impl Attention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        positions: &Value,
        cache: KvValues,
    ) -> Result<(Value, KvValues)> {
        let (mut query, mut key, value, gate) = match &self.projection {
            Projection::Qkv {
                weights,
                output_gate,
            } => {
                let gate = output_gate
                    .as_ref()
                    .map(|gate| gate.forward(op, hidden.clone()))
                    .transpose()?;
                let projected = weights.forward(op, hidden)?;
                (projected.query, projected.key, projected.value, gate)
            }
            Projection::HeadwiseGate { query, key, value } => {
                let projected = query.forward(op, hidden.clone())?;
                let q = op.reshape_to(&projected.query, &[0, 0, -1])?;
                (
                    q,
                    key.forward(op, hidden.clone())?,
                    value.forward(op, hidden)?,
                    Some(projected.gate),
                )
            }
        };
        if let HeadNorm::Rms { query: qn, key: kn } = &self.head_norm {
            query = op.reshape_to(&query, &[0, 0, self.heads as i64, -1])?;
            query = qn.forward(op, query)?;
            query = op.reshape_to(&query, &[0, 0, -1])?;
            key = op.reshape_to(&key, &[0, 0, self.kv_heads as i64, -1])?;
            key = kn.forward(op, key)?;
            key = op.reshape_to(&key, &[0, 0, -1])?;
        }
        let (cos, sin) = self.rotary.phases(op, positions)?;
        query = self.rotary.rotate(op, &query, &cos, &sin, self.heads)?;
        key = self.rotary.rotate(op, &key, &cos, &sin, self.kv_heads)?;
        let (mut context, cache) = dense::causal_attention(
            op,
            query,
            key,
            value,
            cache,
            dense::CausalAttentionOptions {
                query_heads: self.heads,
                kv_heads: self.kv_heads,
                cache_dtype: DataType::Float32,
                scale: None,
                softcap: None,
                mask: dense::CausalAttentionMask::AppendOrder { window: None },
            },
        )?;
        if let Some(gate) = gate {
            let gate = op.unary("Sigmoid", &gate)?;
            let gate = op.reshape_to(&gate, &[0, 0, -1])?;
            context = op.mul(&context, &gate)?;
        }
        Ok((self.output.forward(op, context)?, cache))
    }
}
#[derive(Clone)]
enum Mixer {
    Mha(Attention),
    Delta(GatedDeltaMixer),
}
#[derive(Clone)]
enum Ffn {
    Dense(FeedForwardModule),
    Shared(RoutedWithShared),
}
impl Module for Ffn {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        match self {
            Self::Dense(m) => m.forward(op, x),
            Self::Shared(m) => m.forward(op, x),
        }
    }
}
#[derive(Clone)]
struct Layer {
    pre: RmsNorm,
    post: RmsNorm,
    mixer: Mixer,
    ffn: Ffn,
    carry: CarryKind,
}
#[derive(Clone)]
pub struct SequentialHybrid {
    hidden: usize,
    context: usize,
    input_vocab: usize,
    output_vocab: usize,
    embedding: Parameter,
    final_norm: RmsNorm,
    output: Linear,
    layers: Vec<Layer>,
    sources: Vec<TensorBinding>,
}
impl SequentialHybrid {
    pub fn source_context(&self) -> usize {
        self.context
    }
    pub fn resolve(
        def: Definition,
        max_layers: usize,
        max_tensors: usize,
        max_rotary_bytes: usize,
    ) -> Result<Self> {
        Self::resolve_sources(
            DecoderSources {
                hidden: def.hidden,
                context: def.context,
                input_vocab: def.input_vocab,
                epsilon: def.epsilon,
                activation: def.activation,
                embedding: def.embedding,
                output_norm: def.output_norm,
                output: def.output,
                tensors: def.tensors,
            },
            def.layers,
            max_layers,
            max_tensors,
            max_rotary_bytes,
        )
    }

    pub(crate) fn resolve_sources(
        def: DecoderSources,
        source_layers: Vec<impl Into<LayerSources>>,
        max_layers: usize,
        max_tensors: usize,
        max_rotary_bytes: usize,
    ) -> Result<Self> {
        if def.hidden == 0
            || def.context == 0
            || i64::try_from(def.hidden).is_err()
            || i64::try_from(def.context).is_err()
            || source_layers.is_empty()
            || source_layers.len() > max_layers
            || def.tensors.len() > max_tensors
            || !def.epsilon.is_finite()
            || def.epsilon <= 0.
        {
            return Err(bad(
                "positive representable hidden/context, finite positive normalization epsilon and bounded nonempty layers/tensors are required; check source metadata or raise the coarse construction limit",
            ));
        }
        let source_layers = source_layers
            .into_iter()
            .map(Into::into)
            .collect::<Vec<_>>();
        let mut used = BTreeSet::new();
        let parameter = |name: &str, used: &mut BTreeSet<String>| -> Result<Parameter> {
            let p = dense::source_parameter(&def.tensors, name)?;
            p.validate_geometry()?;
            used.insert(name.into());
            Ok(p)
        };
        let norm = |name: &str, width: usize, used: &mut BTreeSet<String>| -> Result<RmsNorm> {
            let p = parameter(name, used)?;
            if p.binding().logical_shape != [width] {
                return Err(bad(format!(
                    "normalization {name:?} requires original [{width}] effective scale, not an offset gamma"
                )));
            }
            RmsNorm::new(p, def.epsilon, DataType::Float32)
        };
        let pair = |p: &SourcePair, used: &mut BTreeSet<String>| -> Result<ProjectionPairWeights> {
            Ok(match p {
                SourcePair::Separate { first, second } => ProjectionPairWeights::Separate {
                    first: parameter(first, used)?,
                    second: parameter(second, used)?,
                },
                SourcePair::Concatenated(name) => {
                    ProjectionPairWeights::Concatenated(parameter(name, used)?)
                }
                SourcePair::GroupedFields {
                    projection,
                    groups,
                    first,
                    second,
                } => ProjectionPairWeights::GroupedFields {
                    projection: parameter(projection, used)?,
                    groups: *groups,
                    first: first.clone(),
                    second: second.clone(),
                },
            })
        };
        let embedding = parameter(&def.embedding, &mut used)?;
        let e = &embedding.binding().logical_shape;
        if e.len() != 2
            || e.contains(&0)
            || e[1] != def.hidden
            || def.input_vocab.is_some_and(|v| v != e[0])
        {
            return Err(bad(
                "original embedding must match declared positive [input_vocabulary,hidden] geometry; do not pad/rewrite the source",
            ));
        }
        let input_vocab = e[0];
        let final_norm = norm(&def.output_norm, def.hidden, &mut used)?;
        let output = dense::source_affine(&def.tensors, &def.output, &mut used)?;
        if output.input_width() != def.hidden {
            return Err(bad(
                "original output projection columns must match residual hidden width",
            ));
        }
        let output_vocab = output.output_width();
        let mut total_rotary = 0usize;
        for layer in &source_layers {
            if let MixerSources::Attention { definition: a, .. } = &layer.mixer {
                total_rotary = total_rotary
                    .checked_add(
                        (a.rotary_width / 2)
                            .checked_mul(4)
                            .ok_or_else(|| bad("rotary scratch extent overflow"))?,
                    )
                    .ok_or_else(|| {
                        bad("rotary scratch extent overflow; reduce the declared geometry")
                    })?;
            }
        }
        if total_rotary > max_rotary_bytes {
            return Err(bad(
                "rotary frequencies exceed coarse construction bytes; raise max_inline_bytes or reduce declared geometry",
            ));
        }
        let mut layers = Vec::with_capacity(source_layers.len());
        for l in &source_layers {
            let pre = norm(&l.mixer_norm, def.hidden, &mut used)?;
            let post = norm(&l.ffn_norm, def.hidden, &mut used)?;
            let (mixer, carry) = match &l.mixer {
                MixerSources::Attention {
                    definition: a,
                    output_gate,
                } => {
                    let q = a
                        .query_heads
                        .checked_mul(a.head_width)
                        .filter(|&v| v > 0 && i64::try_from(v).is_ok())
                        .ok_or_else(|| bad("query extent must be positive and fit int64"))?;
                    let k = a
                        .kv_heads
                        .checked_mul(a.head_width)
                        .filter(|&v| v > 0 && i64::try_from(v).is_ok())
                        .ok_or_else(|| bad("key extent must be positive and fit int64"))?;
                    if a.kv_heads == 0
                        || !a.query_heads.is_multiple_of(a.kv_heads)
                        || a.rotary_width > a.head_width
                    {
                        return Err(bad(
                            "attention query heads must group over positive KV heads and rotary prefix fit actual head width",
                        ));
                    }
                    let projection = match &a.projection {
                        AttentionProjection::Qkv(weights) => {
                            let projection =
                                dense::source_projection(&def.tensors, weights, &mut used)?;
                            if projection.input_width() != def.hidden
                                || projection.output_widths() != [q, k, k]
                            {
                                return Err(bad(
                                    "original QKV projections must match actual residual/query/KV geometry",
                                ));
                            }
                            let output_gate = output_gate
                                .as_ref()
                                .map(|gate| dense::source_affine(&def.tensors, gate, &mut used))
                                .transpose()?;
                            if let Some(gate) = &output_gate
                                && (gate.input_width() != def.hidden || gate.output_width() != q)
                            {
                                return Err(bad(format!(
                                    "attention output gate must project the residual width {} to query width {q}; restore the matching original gate weight",
                                    def.hidden
                                )));
                            }
                            Projection::Qkv {
                                weights: projection,
                                output_gate,
                            }
                        }
                        AttentionProjection::HeadwiseGate { query, key, value } => {
                            if output_gate.is_some() {
                                return Err(bad(
                                    "an attention mixer cannot combine a headwise query gate with a separate output gate; select the source's actual gating layout",
                                ));
                            }
                            let query = dense::source_affine(&def.tensors, query, &mut used)?;
                            let key = dense::source_affine(&def.tensors, key, &mut used)?;
                            let value = dense::source_affine(&def.tensors, value, &mut used)?;
                            if query.input_width() != def.hidden
                                || key.input_width() != def.hidden
                                || value.input_width() != def.hidden
                                || key.output_width() != k
                                || value.output_width() != k
                            {
                                return Err(bad(
                                    "original headwise-gated projections must match actual residual/query/KV geometry",
                                ));
                            }
                            Projection::HeadwiseGate {
                                query: HeadwiseGateProjection::new(
                                    query,
                                    a.query_heads,
                                    a.head_width,
                                )?,
                                key,
                                value,
                            }
                        }
                    };
                    let output = dense::source_affine(&def.tensors, &a.output, &mut used)?;
                    if output.input_width() != q || output.output_width() != def.hidden {
                        return Err(bad(
                            "original attention output matrix must match query/residual geometry",
                        ));
                    }
                    let head_norm = match &a.head_norm {
                        HeadNormalization::None => HeadNorm::None,
                        HeadNormalization::Rms { query, key } => HeadNorm::Rms {
                            query: norm(query, a.head_width, &mut used)?,
                            key: norm(key, a.head_width, &mut used)?,
                        },
                    };
                    let m = Attention {
                        projection,
                        head_norm,
                        output,
                        rotary: Rotary::new(
                            a.rotary_width,
                            a.rotary_base,
                            a.rotary_scale,
                            a.rotary_layout,
                            None,
                            1.,
                        )?,
                        heads: a.query_heads,
                        kv_heads: a.kv_heads,
                    };
                    (
                        Mixer::Mha(m),
                        CarryKind::Kv {
                            heads: a.kv_heads,
                            width: a.head_width,
                        },
                    )
                }
                MixerSources::GatedDelta { config, weights: w } => {
                    if config.hidden != def.hidden || config.dtype != DataType::Float32 {
                        return Err(bad(
                            "GDN mixer must declare the actual residual width and explicit F32 computation/state",
                        ));
                    }
                    let convolution = parameter(&w.convolution, &mut used)?;
                    let shape = &convolution.binding().logical_shape;
                    if !matches!(shape.as_slice(),[_,k] if *k>0)
                        && !matches!(shape.as_slice(),[_,1,k] if *k>0)
                    {
                        return Err(bad(
                            "GDN original convolution requires positive [channels,kernel] or depthwise [channels,1,kernel] geometry; retain the original depthwise kernel",
                        ));
                    }
                    let carry = CarryKind::Delta {
                        channels: shape[0],
                        history: *shape
                            .last()
                            .ok_or_else(|| bad("validated convolution kernel absent"))?
                            - 1,
                        heads: config.core.value_heads,
                        key_width: config.core.key_width,
                        value_width: config.core.value_width,
                    };
                    let m = GatedDeltaMixer::new(
                        *config,
                        GatedDeltaMixerWeights {
                            qkv_gate: pair(&w.qkv_gate, &mut used)?,
                            beta_alpha: pair(&w.beta_alpha, &mut used)?,
                            convolution,
                            decay: parameter(&w.decay, &mut used)?,
                            dt_bias: parameter(&w.dt_bias, &mut used)?,
                            norm: parameter(&w.norm, &mut used)?,
                            output: parameter(&w.output, &mut used)?,
                        },
                    )?;
                    (Mixer::Delta(m), carry)
                }
            };
            let (ffn, width) = match &l.ffn {
                FfnSources::Dense(w) => {
                    let (m, width) = dense::feed_forward(
                        &def.tensors,
                        w,
                        def.activation,
                        def.hidden,
                        &mut used,
                    )?;
                    (Ffn::Dense(m), width)
                }
                FfnSources::Routed {
                    routed,
                    score,
                    selection_bias,
                    shared,
                } => {
                    let used = &mut used;
                    let router = dense::source_affine(&def.tensors, &routed.router, used)?;
                    let gate_up = match &routed.gate_up {
                        ExpertProjection::Separate { gate, up } => ExpertGateUp::separate(
                            ExpertLinear::new(parameter(gate, used)?)?,
                            ExpertLinear::new(parameter(up, used)?)?,
                        )?,
                        ExpertProjection::Concatenated {
                            source,
                            intermediate,
                        } => ExpertGateUp::concatenated(
                            ExpertLinear::new(parameter(source, used)?)?,
                            *intermediate,
                        )?,
                    };
                    let width = gate_up.intermediate_width();
                    if router.input_width() != def.hidden || gate_up.experts() != routed.experts {
                        return Err(bad(
                            "routed source expert count/residual width differs from its declared original geometry",
                        ));
                    }
                    let selection_bias = selection_bias
                        .as_deref()
                        .map(|name| parameter(name, used))
                        .transpose()?;
                    let route = RoutedMlp::with_selection(
                        router,
                        gate_up,
                        ExpertLinear::new(parameter(&routed.down, used)?)?,
                        def.activation,
                        routed.routing,
                        *score,
                        selection_bias,
                    )?;
                    let ffn = if let Some(shared) = shared {
                        let (module, actual) = dense::feed_forward(
                            &def.tensors,
                            &FeedForwardWeights::Gated {
                                gate_up: GateUpWeights::Separate {
                                    gate: shared.gate.clone(),
                                    up: shared.up.clone(),
                                },
                                down: shared.down.clone(),
                            },
                            def.activation,
                            def.hidden,
                            used,
                        )?;
                        if let Some(declared) = shared.declared_width
                            && actual != declared
                        {
                            return Err(bad(format!(
                                "shared FFN {:?} intermediate width {actual} differs from declared width {declared}; re-export matching original shared projections",
                                shared.gate.weight
                            )));
                        }
                        let FeedForwardModule::Gated(module) = module else {
                            return Err(bad("validated shared FFN must produce a gated module"));
                        };
                        let with_shared = if let Some(gate) = &shared.scalar_gate {
                            RoutedWithShared::from_vector_gate(
                                route,
                                module,
                                parameter(gate, used)?,
                                DataType::Float32,
                            )?
                        } else {
                            RoutedWithShared::ungated(route, module, DataType::Float32)?
                        };
                        Ffn::Shared(with_shared)
                    } else {
                        Ffn::Dense(FeedForwardModule::Routed(route))
                    };
                    (ffn, width)
                }
            };
            if l.declared_ffn.is_some_and(|n| n != width) {
                return Err(bad(
                    "declared routed/dense FFN width differs from actual original expert or affine extent",
                ));
            }
            layers.push(Layer {
                pre,
                post,
                mixer,
                ffn,
                carry,
            });
        }
        for name in def.tensors.keys() {
            if !used.contains(name) {
                return Err(bad(format!(
                    "source tensor {name:?} has no semantic role in this complete selected topology; select its actual task/profile instead of dropping it"
                )));
            }
        }
        Ok(Self {
            hidden: def.hidden,
            context: def.context,
            input_vocab,
            output_vocab,
            embedding,
            final_norm,
            output,
            layers,
            sources: def.tensors.values().cloned().collect(),
        })
    }
}
impl Module for SequentialHybrid {
    type Inputs = Inputs;
    type Outputs = Outputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Inputs) -> Result<Outputs> {
        if input.carries.len() != self.layers.len() {
            return Err(bad(
                "every layer requires exactly its declared KV or convolution/recurrent carry",
            ));
        }
        let ty = op
            .type_info(&input.embeddings)?
            .ok_or_else(|| bad("embeddings require known F32 [1,tokens,hidden] facts"))?;
        if ty.dtype != DataType::Float32
            || ty.rank() != 3
            || ty.shape[0].as_const() != Some(1)
            || ty.shape[2].as_const() != Some(self.hidden as i64)
        {
            return Err(bad(
                "embeddings require dense-valid batch-one F32 [1,tokens,actual hidden] geometry",
            ));
        }
        if !op.type_info(&input.positions)?.is_some_and(|t| {
            t.dtype == DataType::Int64 && t.rank() == 2 && t.shape[0].as_const() == Some(1)
        }) {
            return Err(bad(
                "positions require explicit Int64 [1,tokens] text coordinates independent of fixed recurrent-state shape",
            ));
        }
        for (layer, carry) in self.layers.iter().zip(&input.carries) {
            let check = |v: &Value, expected: &[Option<usize>], role: &str| -> Result<()> {
                let t = op.type_info(v)?.ok_or_else(|| {
                    bad(format!("{role} requires known original F32 state geometry"))
                })?;
                if t.dtype != DataType::Float32
                    || t.rank() != expected.len()
                    || expected
                        .iter()
                        .zip(&t.shape)
                        .any(|(n, d)| n.is_some_and(|n| d.as_const() != Some(n as i64)))
                {
                    return Err(bad(format!(
                        "{role} requires F32 {expected:?}; bind the exact state contract for this layer"
                    )));
                }
                Ok(())
            };
            match (layer.carry, carry) {
                (CarryKind::Kv { heads, width }, Carry::Kv(kv)) => {
                    check(
                        &kv.key,
                        &[Some(1), Some(heads), None, Some(width)],
                        "past key",
                    )?;
                    check(
                        &kv.value,
                        &[Some(1), Some(heads), None, Some(width)],
                        "past value",
                    )?;
                }
                (
                    CarryKind::Delta {
                        channels,
                        history,
                        heads,
                        key_width,
                        value_width,
                    },
                    Carry::Delta {
                        convolution,
                        recurrent,
                    },
                ) => {
                    check(
                        convolution,
                        &[Some(1), Some(channels), Some(history)],
                        "convolution history",
                    )?;
                    check(
                        recurrent,
                        &[Some(1), Some(heads), Some(key_width), Some(value_width)],
                        "recurrent carry",
                    )?;
                }
                _ => {
                    return Err(bad(
                        "state variant differs from typed layer mixer; bind actual per-layer state ports",
                    ));
                }
            }
        }
        let mut hidden = input.embeddings;
        let mut carries = Vec::with_capacity(self.layers.len());
        for (layer, carry) in self.layers.iter().zip(input.carries) {
            let normalized = layer.pre.forward(op, hidden.clone())?;
            let (branch, carry) = match (&layer.mixer, carry) {
                (Mixer::Mha(m), Carry::Kv(kv)) => {
                    let (branch, kv) = m.forward(op, normalized, &input.positions, kv)?;
                    (branch, Carry::Kv(kv))
                }
                (
                    Mixer::Delta(m),
                    Carry::Delta {
                        convolution,
                        recurrent,
                    },
                ) => {
                    let y = m.forward(
                        op,
                        GatedDeltaMixerInputs {
                            hidden: normalized,
                            convolution_history: Some(convolution),
                            recurrent_state: Some(recurrent),
                        },
                    )?;
                    (
                        y.output,
                        Carry::Delta {
                            convolution: y.convolution_history,
                            recurrent: y.recurrent_state,
                        },
                    )
                }
                _ => {
                    return Err(bad(
                        "preflighted carry changed variant while building graph",
                    ));
                }
            };
            hidden = dense::sequential_finish(
                op,
                hidden,
                Some(branch),
                dense::SequentialFinish::FeedForward {
                    norm: Some(&layer.post),
                    mlp: &layer.ffn,
                    post: None,
                },
                1.,
            )?;
            carries.push(carry);
        }
        let hidden = self.final_norm.forward(op, hidden)?;
        let logits = self.output.forward(op, hidden.clone())?;
        Ok(Outputs {
            hidden,
            logits,
            carries,
        })
    }
}
impl SequentialHybrid {
    pub fn build(&self, task: TaskOptions, limits: Limits) -> Result<BuiltModel> {
        let context = task.effective_context(self.context);
        let mut graph = GraphBuilder::new(limits);
        let s = graph.symbol("tokens")?;
        let input = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                graph.input("input_ids", DataType::Int64, vec![1.into(), s])?
            }
            SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![1.into(), s, self.hidden.into()],
            )?,
        };
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), s])?;
        let mut carries = Vec::new();
        let mut groups = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            match layer.carry {
                CarryKind::Kv { heads, width } => {
                    let (key, k) = port(
                        &mut graph,
                        i,
                        "key",
                        &[1, heads as i64, 0, width as i64],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Key,
                        },
                    )?;
                    let (value, v) = port(
                        &mut graph,
                        i,
                        "value",
                        &[1, heads as i64, 0, width as i64],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Value,
                        },
                    )?;
                    groups.push(group(format!("sequential.{i}.kv"), vec![k, v], true));
                    carries.push(Carry::Kv(KvValues { key, value }));
                }
                CarryKind::Delta {
                    channels,
                    history,
                    heads,
                    key_width,
                    value_width,
                } => {
                    let (convolution, c) = port(
                        &mut graph,
                        i,
                        "gdn_conv",
                        &[1, channels as i64, history as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (recurrent, r) = port(
                        &mut graph,
                        i,
                        "gdn_recurrent",
                        &[1, heads as i64, key_width as i64, value_width as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    groups.push(group(format!("sequential.{i}.gdn"), vec![c, r], false));
                    carries.push(Carry::Delta {
                        convolution,
                        recurrent,
                    });
                }
            }
        }
        let embeddings = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                super::embedding::TokenEmbedding::new(self.embedding.clone())?
                    .forward(&mut graph.ops(), input)?
            }
            SequenceInputKind::InputsEmbeds => input,
        };
        let result = self.forward(
            &mut graph.ops(),
            Inputs {
                embeddings,
                positions,
                carries,
            },
        )?;
        graph.output("logits", &result.logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        for (i, carry) in result.carries.into_iter().enumerate() {
            match carry {
                Carry::Kv(kv) => {
                    graph.output(&format!("present.{i}.key"), &kv.key)?;
                    graph.output(&format!("present.{i}.value"), &kv.value)?;
                }
                Carry::Delta {
                    convolution,
                    recurrent,
                } => {
                    graph.output(&format!("present_state.{i}.gdn_conv"), &convolution)?;
                    graph.output(&format!("present_state.{i}.gdn_recurrent"), &recurrent)?;
                }
            }
        }
        let names = groups
            .iter()
            .map(|g| g.name.clone())
            .collect::<BTreeSet<_>>();
        for g in &mut groups {
            g.capabilities.cascade = names
                .iter()
                .filter(|n| n.as_str() != g.name.as_str())
                .cloned()
                .collect();
        }
        let mut kv_inputs = Vec::new();
        let mut kv_outputs = Vec::new();
        let mut pairs = Vec::new();
        for g in &groups {
            for p in &g.ports {
                if g.update == Some(StateUpdate::Append) {
                    kv_inputs.push(p.input.clone());
                    kv_outputs.push(p.output.clone());
                } else {
                    pairs.push(onnx_genai_metadata::LoopStatePair {
                        input: p.input.clone(),
                        output: p.output.clone(),
                    });
                }
            }
        }
        let decoder = DecoderAbi {
            sequence_source: Some(task.sequence_source),
            token_input: (task.sequence_source == SequenceInputKind::TokenIds)
                .then(|| "input_ids".into()),
            inputs_embeds_input: (task.sequence_source == SequenceInputKind::InputsEmbeds)
                .then(|| "inputs_embeds".into()),
            position_ids_input: Some("position_ids".into()),
            logits_output: Some("logits".into()),
            hidden_output: Some("last_hidden_state".into()),
            kv_layout: Some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: Some(kv_inputs),
            kv_outputs: Some(kv_outputs),
            state_pairs: Some(pairs),
            state_groups: groups,
            aliasing: Some(StateAliasing::Forbidden),
            ..DecoderAbi::default()
        };
        Ok(BuiltModel {
            graph: graph.finish()?,
            decoder,
            source_bindings: self.sources.clone(),
            input_embedding: self.embedding.binding().clone(),
            input_vocab: self.input_vocab,
            output_vocab: self.output_vocab,
            max_sequence_length: context,
        })
    }
}
