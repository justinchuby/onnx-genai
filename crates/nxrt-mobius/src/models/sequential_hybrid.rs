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
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{
        Activation, CausalDepthwiseConv, ExpertGateUp, ExpertLinear, GatedDeltaMixer,
        GatedDeltaMixerConfig, GatedDeltaMixerInputs, GatedDeltaMixerWeights,
        HeadwiseGateProjection, Linear, Mamba1Mixer, Mamba1MixerConfig, Mamba1MixerInputs,
        Mamba1MixerWeights, Mamba2Mixer, Mamba2MixerConfig, Mamba2MixerInputs, Mamba2MixerWeights,
        Projection3, ProjectionPairWeights, RmsNorm, RoutedMlp, RoutedWithShared, RouterScore,
        Routing, ShortConvActivation, ShortConvInputs, SlidingWindowMask, Softcap, read_parameter,
    },
};
use nxrt_ir::{Attribute, DataType};
use nxrt_metadata::{
    DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing, StatePortRole,
    StateUpdate,
};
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
    pub embedding_gain: f32,
    pub residual_gain: f32,
    pub logits_gain: f32,
    pub final_softcap: Option<f32>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct AttentionExtras {
    pub window: Option<usize>,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
    pub sinks: Option<String>,
}

pub(crate) enum MlaQuerySources {
    Direct(LinearWeights),
    LowRank {
        a: LinearWeights,
        a_norm: String,
        b: LinearWeights,
    },
}

pub(crate) enum MlaKvBSources {
    Fused(LinearWeights),
    Split { k_b: String, v_b: String },
}

pub(crate) struct MlaSources {
    pub query: MlaQuerySources,
    pub kv_a_mqa: LinearWeights,
    pub kv_a_norm: String,
    pub kv_b: MlaKvBSources,
    pub output: LinearWeights,
    pub heads: usize,
    pub kv_lora_rank: usize,
    pub nope_width: usize,
    pub rope_width: usize,
    pub value_width: usize,
    pub rotary_base: f64,
    pub rotary_scale: f32,
    pub rotary_layout: RotaryLayout,
    pub rotary_factors: Option<String>,
    pub yarn: Option<(usize, f32, f32, f32)>,
    pub attention_scale: Option<f32>,
}

pub(crate) struct ShortConvSources {
    pub in_proj: LinearWeights,
    pub conv: String,
    pub conv_bias: Option<String>,
    pub out_proj: LinearWeights,
}

pub(crate) struct Mamba1Sources {
    pub config: Mamba1MixerConfig,
    pub in_proj: LinearWeights,
    pub conv: String,
    pub conv_bias: Option<String>,
    pub x_proj: LinearWeights,
    pub dt_norm: Option<String>,
    pub b_norm: Option<String>,
    pub c_norm: Option<String>,
    pub dt_proj: LinearWeights,
    pub ssm_a: String,
    pub ssm_d: String,
    pub out_proj: LinearWeights,
}

pub(crate) struct Mamba2Sources {
    pub config: Mamba2MixerConfig,
    pub in_proj: LinearWeights,
    pub conv: String,
    pub conv_bias: Option<String>,
    pub dt_bias: String,
    pub ssm_a: String,
    pub ssm_d: Option<String>,
    pub ssm_norm: Option<String>,
    pub out_proj: LinearWeights,
}

pub(crate) struct LayerSources {
    pub mixer_norm: Option<String>,
    pub mixer_post_norm: Option<String>,
    pub ffn_norm: Option<String>,
    pub ffn_post_norm: Option<String>,
    pub mixer: Option<MixerSources>,
    pub ffn: Option<FfnSources>,
    pub declared_ffn: Option<usize>,
}

pub(crate) enum MixerSources {
    Attention {
        definition: AttentionDefinition,
        output_gate: Option<LinearWeights>,
        extras: AttentionExtras,
    },
    GatedDelta {
        config: GatedDeltaMixerConfig,
        weights: DeltaWeights,
    },
    Mla(Box<MlaSources>),
    ShortConv(ShortConvSources),
    Mamba1(Box<Mamba1Sources>),
    Mamba2(Box<Mamba2Sources>),
    ParallelAttnMamba2 {
        attention: Box<AttentionDefinition>,
        attention_output_gate: Option<LinearWeights>,
        attention_extras: AttentionExtras,
        attention_scale_out: f32,
        mamba2: Box<Mamba2Sources>,
        mamba2_scale_out: f32,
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
            mixer_norm: Some(layer.mixer_norm),
            mixer_post_norm: None,
            ffn_norm: Some(layer.ffn_norm),
            ffn_post_norm: None,
            mixer: Some(match layer.mixer {
                MixerDefinition::Attention(definition) => MixerSources::Attention {
                    definition,
                    output_gate: None,
                    extras: AttentionExtras::default(),
                },
                MixerDefinition::GatedDelta { config, weights } => {
                    MixerSources::GatedDelta { config, weights }
                }
            }),
            ffn: Some(match layer.ffn {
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
            }),
            declared_ffn: layer.declared_ffn,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum CarryKind {
    None,
    Kv {
        heads: usize,
        key_width: usize,
        value_width: usize,
    },
    ShortConv {
        channels: usize,
        history: usize,
    },
    Delta {
        channels: usize,
        history: usize,
        heads: usize,
        key_width: usize,
        value_width: usize,
    },
    ParallelKvDelta {
        kv_heads: usize,
        kv_width: usize,
        channels: usize,
        history: usize,
        heads: usize,
        key_width: usize,
        value_width: usize,
    },
}
#[derive(Clone)]
pub enum Carry {
    None,
    Kv(KvValues),
    ShortConv(Value),
    Delta {
        convolution: Value,
        recurrent: Value,
    },
    ParallelKvDelta {
        kv: KvValues,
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
    rotary: Option<Rotary>,
    output: Linear,
    heads: usize,
    kv_heads: usize,
    window: Option<SlidingWindowMask>,
    scale: Option<f32>,
    softcap: Option<f32>,
    sinks: Option<Parameter>,
}
impl Attention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        positions: &Value,
        cache: KvValues,
        attention_mask: Option<&Value>,
        cache_dtype: DataType,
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
        if let Some(rotary) = &self.rotary {
            let (cos, sin) = rotary.phases(op, positions)?;
            query = rotary.rotate(op, &query, &cos, &sin, self.heads)?;
            key = rotary.rotate(op, &key, &cos, &sin, self.kv_heads)?;
        }
        let (mut context, cache) = dense::causal_attention(
            op,
            query,
            key,
            value,
            cache,
            dense::CausalAttentionOptions {
                query_heads: self.heads,
                kv_heads: self.kv_heads,
                cache_dtype,
                scale: self.scale,
                softcap: self.softcap,
                sinks: self.sinks.as_ref(),
                mask: match attention_mask {
                    Some(mask) => dense::CausalAttentionMask::AppendOrderMasked {
                        mask,
                        window: self.window.as_ref(),
                    },
                    None => dense::CausalAttentionMask::AppendOrder {
                        window: self.window.as_ref(),
                    },
                },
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
enum MlaQuery {
    Direct(Linear),
    LowRank {
        a: Linear,
        a_norm: RmsNorm,
        b: Linear,
    },
}
#[derive(Clone)]
enum MlaKvB {
    Fused(Linear),
    Split {
        k_b: Parameter,
        k_b_transposed: bool,
        v_b: Parameter,
    },
}
#[derive(Clone)]
struct Mla {
    query: MlaQuery,
    kv_a_mqa: Linear,
    kv_a_norm: RmsNorm,
    kv_b: MlaKvB,
    output: Linear,
    rotary: Rotary,
    heads: usize,
    kv_lora_rank: usize,
    nope_width: usize,
    rope_width: usize,
    value_width: usize,
    attention_scale: Option<f32>,
}
impl Mla {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        positions: &Value,
        cache: KvValues,
        attention_mask: Option<&Value>,
        cache_dtype: DataType,
    ) -> Result<(Value, KvValues)> {
        let q_raw = match &self.query {
            MlaQuery::Direct(proj) => proj.forward(op, hidden.clone())?,
            MlaQuery::LowRank { a, a_norm, b } => {
                let q_a = a.forward(op, hidden.clone())?;
                let q_a = a_norm.forward(op, q_a)?;
                b.forward(op, q_a)?
            }
        };
        let qk_head = (self.nope_width + self.rope_width) as i64;
        let heads = self.heads as i64;
        let nope = self.nope_width as i64;
        let rope = self.rope_width as i64;
        let q_4d = op.reshape_to(&q_raw, &[0, 0, heads, qk_head])?;
        let q_nope = op.onnx(
            "Slice",
            &[
                Input::Value(&q_4d),
                Input::Ints(&[0]),
                Input::Ints(&[nope]),
                Input::Ints(&[-1]),
            ],
            &[],
        )?;
        let q_pe = op.onnx(
            "Slice",
            &[
                Input::Value(&q_4d),
                Input::Ints(&[nope]),
                Input::Ints(&[qk_head]),
                Input::Ints(&[-1]),
            ],
            &[],
        )?;
        let (cos, sin) = self.rotary.phases(op, positions)?;
        let q_pe_flat = op.reshape_to(&q_pe, &[0, 0, heads * rope])?;
        let q_pe_rot = self.rotary.rotate(op, &q_pe_flat, &cos, &sin, self.heads)?;
        let q_pe_rot = op.reshape_to(&q_pe_rot, &[0, 0, heads, rope])?;

        let kv_a = self.kv_a_mqa.forward(op, hidden)?;
        let kv_lora = self.kv_lora_rank as i64;
        let c_kv = op.onnx(
            "Slice",
            &[
                Input::Value(&kv_a),
                Input::Ints(&[0]),
                Input::Ints(&[kv_lora]),
                Input::Ints(&[-1]),
            ],
            &[],
        )?;
        let k_pe = op.onnx(
            "Slice",
            &[
                Input::Value(&kv_a),
                Input::Ints(&[kv_lora]),
                Input::Ints(&[kv_lora + rope]),
                Input::Ints(&[-1]),
            ],
            &[],
        )?;
        let k_pe = self.rotary.rotate(op, &k_pe, &cos, &sin, 1)?;
        let c_kv = self.kv_a_norm.forward(op, c_kv)?;

        match &self.kv_b {
            MlaKvB::Split {
                k_b,
                k_b_transposed,
                v_b,
            } => {
                // Compressed latent KV cache (`llama.cpp` MLA absorption):
                // Absorb W_uk (`attn_k_b`) into q_nope so attention runs MQA (kv_heads=1)
                // directly over cached `[c_kv, k_pe]` (key) and `c_kv` (value), then project
                // the attended latent output through W_uv (`attn_v_b`).
                let q_nope_bh = op.transpose(&q_nope, &[0, 2, 1, 3])?;
                let k_b_f32 = read_parameter(op, k_b, DataType::Float32)?;
                let k_b_mat = if *k_b_transposed {
                    // [H, kv_lora, d_nope] -> [H, d_nope, kv_lora]
                    op.transpose(&k_b_f32, &[0, 2, 1])?
                } else {
                    // Already [H, d_nope, kv_lora]
                    k_b_f32
                };
                let q_absorbed_bh = op.matmul(&q_nope_bh, &k_b_mat)?;
                let q_absorbed = op.transpose(&q_absorbed_bh, &[0, 2, 1, 3])?;
                let q_full = op.onnx(
                    "Concat",
                    &[Input::Value(&q_absorbed), Input::Value(&q_pe_rot)],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let q_full = op.reshape_to(&q_full, &[0, 0, heads * (kv_lora + rope)])?;
                let k_latent = op.onnx(
                    "Concat",
                    &[Input::Value(&c_kv), Input::Value(&k_pe)],
                    &[("axis", Attribute::Int(-1))],
                )?;
                // Preserve exact 1 / sqrt(d_nope + d_rope) scale since latent Q/K width is kv_lora + rope.
                let scale = self
                    .attention_scale
                    .unwrap_or_else(|| 1.0 / ((self.nope_width + self.rope_width) as f32).sqrt());
                let (context_latent, cache) = dense::causal_attention(
                    op,
                    q_full,
                    k_latent,
                    c_kv,
                    cache,
                    dense::CausalAttentionOptions {
                        query_heads: self.heads,
                        kv_heads: 1,
                        cache_dtype,
                        scale: Some(scale),
                        softcap: None,
                        sinks: None,
                        mask: match attention_mask {
                            Some(mask) => {
                                dense::CausalAttentionMask::AppendOrderMasked { mask, window: None }
                            }
                            None => dense::CausalAttentionMask::AppendOrder { window: None },
                        },
                    },
                )?;
                let v_w = self.value_width as i64;
                let ctx_4d = op.reshape_to(&context_latent, &[0, 0, heads, kv_lora])?;
                let ctx_bh = op.transpose(&ctx_4d, &[0, 2, 1, 3])?;
                let v_b_f32 = read_parameter(op, v_b, DataType::Float32)?;
                // [H, v_w, kv_lora] -> [H, kv_lora, v_w]
                let v_b_t = op.transpose(&v_b_f32, &[0, 2, 1])?;
                let ctx_v_bh = op.matmul(&ctx_bh, &v_b_t)?;
                let ctx_v = op.transpose(&ctx_v_bh, &[0, 2, 1, 3])?;
                let context = op.reshape_to(&ctx_v, &[0, 0, heads * v_w])?;
                Ok((self.output.forward(op, context)?, cache))
            }
            MlaKvB::Fused(proj) => {
                let q_full = op.onnx(
                    "Concat",
                    &[Input::Value(&q_nope), Input::Value(&q_pe_rot)],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let q_full = op.reshape_to(&q_full, &[0, 0, heads * qk_head])?;
                let k_pe_4d =
                    op.onnx("Unsqueeze", &[Input::Value(&k_pe), Input::Ints(&[2])], &[])?;
                let k_pe_heads = op.onnx(
                    "Tile",
                    &[Input::Value(&k_pe_4d), Input::Ints(&[1, 1, heads, 1])],
                    &[],
                )?;
                let kv = proj.forward(op, c_kv)?;
                let v_w = self.value_width as i64;
                let kv_4d = op.reshape_to(&kv, &[0, 0, heads, nope + v_w])?;
                let k_nope = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&kv_4d),
                        Input::Ints(&[0]),
                        Input::Ints(&[nope]),
                        Input::Ints(&[-1]),
                    ],
                    &[],
                )?;
                let v_4d = op.onnx(
                    "Slice",
                    &[
                        Input::Value(&kv_4d),
                        Input::Ints(&[nope]),
                        Input::Ints(&[nope + v_w]),
                        Input::Ints(&[-1]),
                    ],
                    &[],
                )?;
                let v = op.reshape_to(&v_4d, &[0, 0, heads * v_w])?;
                let k_full = op.onnx(
                    "Concat",
                    &[Input::Value(&k_nope), Input::Value(&k_pe_heads)],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let k_full = op.reshape_to(&k_full, &[0, 0, heads * qk_head])?;
                let (context, cache) = dense::causal_attention(
                    op,
                    q_full,
                    k_full,
                    v,
                    cache,
                    dense::CausalAttentionOptions {
                        query_heads: self.heads,
                        kv_heads: self.heads,
                        cache_dtype,
                        scale: self.attention_scale,
                        softcap: None,
                        sinks: None,
                        mask: match attention_mask {
                            Some(mask) => {
                                dense::CausalAttentionMask::AppendOrderMasked { mask, window: None }
                            }
                            None => dense::CausalAttentionMask::AppendOrder { window: None },
                        },
                    },
                )?;
                Ok((self.output.forward(op, context)?, cache))
            }
        }
    }
}
#[derive(Clone)]
struct ShortConv {
    in_proj: Linear,
    conv: CausalDepthwiseConv,
    out_proj: Linear,
    channels: usize,
}
impl ShortConv {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        state: Value,
    ) -> Result<(Value, Value)> {
        let proj = self.in_proj.forward(op, hidden)?;
        let c = self.channels as i64;
        let parts = op.onnx_multi(
            "Split",
            3,
            &[Input::Value(&proj), Input::Ints(&[c, c, c])],
            &[("axis", Attribute::Int(-1))],
        )?;
        let [b_gate, c_gate, x_in]: [Value; 3] = parts
            .try_into()
            .map_err(|_| bad("ShortConv Split must produce 3 chunks"))?;
        let bx = op.mul(&b_gate, &x_in)?;
        let bx_ct = op.transpose(&bx, &[0, 2, 1])?;
        let conv = self.conv.forward(
            op,
            ShortConvInputs {
                input: bx_ct,
                past: Some(state),
            },
        )?;
        let conv_tc = op.transpose(&conv.output, &[0, 2, 1])?;
        let y = op.mul(&c_gate, &conv_tc)?;
        Ok((self.out_proj.forward(op, y)?, conv.present))
    }
}
#[derive(Clone)]
enum Mixer {
    Mha(Box<Attention>),
    Delta(Box<GatedDeltaMixer>),
    Mla(Box<Mla>),
    ShortConv(Box<ShortConv>),
    Mamba1(Box<Mamba1Mixer>),
    Mamba2(Box<Mamba2Mixer>),
    ParallelAttnMamba2 {
        attention: Box<Attention>,
        attention_scale_out: f32,
        mamba2: Box<Mamba2Mixer>,
        mamba2_scale_out: f32,
    },
}
#[derive(Clone)]
enum Ffn {
    Dense(FeedForwardModule),
    Shared(Box<RoutedWithShared>),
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
    pre: Option<RmsNorm>,
    mixer_post: Option<RmsNorm>,
    post: Option<RmsNorm>,
    ffn_post: Option<RmsNorm>,
    mixer: Option<Mixer>,
    ffn: Option<Ffn>,
    carry: CarryKind,
}
#[derive(Clone)]
pub struct SequentialHybrid {
    hidden: usize,
    context: usize,
    input_vocab: usize,
    output_vocab: usize,
    embedding_gain: f32,
    residual_gain: f32,
    logits_gain: f32,
    final_softcap: Option<Softcap>,
    embedding: Parameter,
    final_norm: RmsNorm,
    output: Linear,
    layers: Vec<Layer>,
    sources: Vec<TensorBinding>,
    kv_dtype: DataType,
}
impl SequentialHybrid {
    pub fn source_context(&self) -> usize {
        self.context
    }

    /// Store attention K/V in `dtype` (Float32, Float16 or BFloat16).
    /// Convolution and recurrent state remain Float32; attention arithmetic
    /// widens the stored K/V to Float32.
    pub fn with_kv_dtype(mut self, dtype: DataType) -> Result<Self> {
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(bad(format!(
                "attention KV storage {dtype:?} is not implemented by the sequential decoder; select Float32, Float16 or BFloat16 (convolution and recurrent state stay Float32)"
            )));
        }
        self.kv_dtype = dtype;
        Ok(self)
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
                embedding_gain: 1.,
                residual_gain: 1.,
                logits_gain: 1.,
                final_softcap: None,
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
            || !def.embedding_gain.is_finite()
            || !def.residual_gain.is_finite()
            || !def.logits_gain.is_finite()
        {
            return Err(bad(
                "positive representable hidden/context, finite gains, finite positive normalization epsilon and bounded nonempty layers/tensors are required; check source metadata or raise the coarse construction limit",
            ));
        }
        let final_softcap = def.final_softcap.map(Softcap::new).transpose()?;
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
        let resolve_attention = |a: &AttentionDefinition,
                                 output_gate: &Option<LinearWeights>,
                                 extras: &AttentionExtras,
                                 used: &mut BTreeSet<String>|
         -> Result<Attention> {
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
                    let projection = dense::source_projection(&def.tensors, weights, used)?;
                    if projection.input_width() != def.hidden
                        || projection.output_widths() != [q, k, k]
                    {
                        return Err(bad(
                            "original QKV projections must match actual residual/query/KV geometry",
                        ));
                    }
                    let output_gate = output_gate
                        .as_ref()
                        .map(|gate| dense::source_affine(&def.tensors, gate, used))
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
                    let query = dense::source_affine(&def.tensors, query, used)?;
                    let key = dense::source_affine(&def.tensors, key, used)?;
                    let value = dense::source_affine(&def.tensors, value, used)?;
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
                        query: HeadwiseGateProjection::new(query, a.query_heads, a.head_width)?,
                        key,
                        value,
                    }
                }
            };
            let output = dense::source_affine(&def.tensors, &a.output, used)?;
            if output.input_width() != q || output.output_width() != def.hidden {
                return Err(bad(
                    "original attention output matrix must match query/residual geometry",
                ));
            }
            let head_norm = match &a.head_norm {
                HeadNormalization::None => HeadNorm::None,
                HeadNormalization::Rms { query, key } => HeadNorm::Rms {
                    query: norm(query, a.head_width, used)?,
                    key: norm(key, a.head_width, used)?,
                },
            };
            let rotary = if a.rotary_width > 0 {
                Some(Rotary::new(
                    a.rotary_width,
                    a.rotary_base,
                    a.rotary_scale,
                    a.rotary_layout,
                    None,
                    1.,
                )?)
            } else {
                None
            };
            let sinks = extras
                .sinks
                .as_deref()
                .map(|name| {
                    let p = parameter(name, used)?;
                    if p.binding().logical_shape != [a.query_heads] {
                        return Err(bad("attention sinks must match query_heads"));
                    }
                    Ok(p)
                })
                .transpose()?;
            Ok(Attention {
                projection,
                head_norm,
                output,
                rotary,
                heads: a.query_heads,
                kv_heads: a.kv_heads,
                window: extras.window.map(SlidingWindowMask::new).transpose()?,
                scale: extras.scale,
                softcap: extras.softcap,
                sinks,
            })
        };
        let resolve_mamba2 = |m: &Mamba2Sources,
                              used: &mut BTreeSet<String>|
         -> Result<(Mamba2Mixer, usize, usize)> {
            let conv = parameter(&m.conv, used)?;
            let shape = &conv.binding().logical_shape;
            if !matches!(shape.as_slice(), [_, k] if *k > 0)
                && !matches!(shape.as_slice(), [_, 1, k] if *k > 0)
            {
                return Err(bad(
                    "Mamba2 convolution requires positive [channels,kernel] or [channels,1,kernel]",
                ));
            }
            let channels = shape[0];
            let history = *shape.last().ok_or_else(|| bad("conv kernel missing"))? - 1;
            let in_proj = dense::source_affine(&def.tensors, &m.in_proj, used)?;
            let out_proj = dense::source_affine(&def.tensors, &m.out_proj, used)?;
            let conv_bias = m
                .conv_bias
                .as_deref()
                .map(|n| parameter(n, used))
                .transpose()?;
            let dt_bias = parameter(&m.dt_bias, used)?;
            let ssm_a = parameter(&m.ssm_a, used)?;
            let ssm_d = m.ssm_d.as_deref().map(|n| parameter(n, used)).transpose()?;
            let ssm_norm = m
                .ssm_norm
                .as_deref()
                .map(|n| parameter(n, used))
                .transpose()?;
            let mixer = Mamba2Mixer::new(
                m.config,
                Mamba2MixerWeights {
                    in_proj,
                    conv_weight: conv,
                    conv_bias,
                    dt_bias,
                    a_neg: ssm_a,
                    d_skip: ssm_d,
                    norm: ssm_norm,
                    out_proj,
                },
            )?;
            Ok((mixer, channels, history))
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
            let rotary_width = match &layer.mixer {
                Some(MixerSources::Attention { definition: a, .. }) => a.rotary_width,
                Some(MixerSources::Mla(m)) => m.rope_width,
                Some(MixerSources::ParallelAttnMamba2 { attention: a, .. }) => a.rotary_width,
                _ => 0,
            };
            total_rotary = total_rotary
                .checked_add(
                    (rotary_width / 2)
                        .checked_mul(4)
                        .ok_or_else(|| bad("rotary scratch extent overflow"))?,
                )
                .ok_or_else(|| {
                    bad("rotary scratch extent overflow; reduce the declared geometry")
                })?;
        }
        if total_rotary > max_rotary_bytes {
            return Err(bad(
                "rotary frequencies exceed coarse construction bytes; raise max_inline_bytes or reduce declared geometry",
            ));
        }
        let mut layers = Vec::with_capacity(source_layers.len());
        for l in &source_layers {
            let pre = l
                .mixer_norm
                .as_deref()
                .map(|n| norm(n, def.hidden, &mut used))
                .transpose()?;
            let mixer_post = l
                .mixer_post_norm
                .as_deref()
                .map(|n| norm(n, def.hidden, &mut used))
                .transpose()?;
            let post = l
                .ffn_norm
                .as_deref()
                .map(|n| norm(n, def.hidden, &mut used))
                .transpose()?;
            let ffn_post = l
                .ffn_post_norm
                .as_deref()
                .map(|n| norm(n, def.hidden, &mut used))
                .transpose()?;
            let (mixer, carry) = match &l.mixer {
                None => (None, CarryKind::None),
                Some(MixerSources::Attention {
                    definition: a,
                    output_gate,
                    extras,
                }) => {
                    let m = resolve_attention(a, output_gate, extras, &mut used)?;
                    (
                        Some(Mixer::Mha(Box::new(m))),
                        CarryKind::Kv {
                            heads: a.kv_heads,
                            key_width: a.head_width,
                            value_width: a.head_width,
                        },
                    )
                }
                Some(MixerSources::GatedDelta { config, weights: w }) => {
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
                    (Some(Mixer::Delta(Box::new(m))), carry)
                }
                Some(MixerSources::Mla(m)) => {
                    if m.heads == 0
                        || m.kv_lora_rank == 0
                        || m.nope_width == 0
                        || m.rope_width == 0
                        || m.value_width == 0
                    {
                        return Err(bad("MLA dimensions must all be positive"));
                    }
                    let qk_head = m.nope_width + m.rope_width;
                    let query = match &m.query {
                        MlaQuerySources::Direct(w) => {
                            let proj = dense::source_affine(&def.tensors, w, &mut used)?;
                            if proj.input_width() != def.hidden
                                || proj.output_width() != m.heads * qk_head
                            {
                                return Err(bad("MLA direct query projection shape mismatch"));
                            }
                            MlaQuery::Direct(proj)
                        }
                        MlaQuerySources::LowRank { a, a_norm, b } => {
                            let a_lin = dense::source_affine(&def.tensors, a, &mut used)?;
                            let q_lora = a_lin.output_width();
                            let a_norm = norm(a_norm, q_lora, &mut used)?;
                            let b_lin = dense::source_affine(&def.tensors, b, &mut used)?;
                            if a_lin.input_width() != def.hidden
                                || b_lin.input_width() != q_lora
                                || b_lin.output_width() != m.heads * qk_head
                            {
                                return Err(bad("MLA low-rank query projection shape mismatch"));
                            }
                            MlaQuery::LowRank {
                                a: a_lin,
                                a_norm,
                                b: b_lin,
                            }
                        }
                    };
                    let kv_a_mqa = dense::source_affine(&def.tensors, &m.kv_a_mqa, &mut used)?;
                    if kv_a_mqa.input_width() != def.hidden
                        || kv_a_mqa.output_width() != m.kv_lora_rank + m.rope_width
                    {
                        return Err(bad("MLA kv_a_mqa projection shape mismatch"));
                    }
                    let kv_a_norm = norm(&m.kv_a_norm, m.kv_lora_rank, &mut used)?;
                    let kv_b = match &m.kv_b {
                        MlaKvBSources::Fused(w) => {
                            let lin = dense::source_affine(&def.tensors, w, &mut used)?;
                            if lin.input_width() != m.kv_lora_rank
                                || lin.output_width() != m.heads * (m.nope_width + m.value_width)
                            {
                                return Err(bad("MLA fused kv_b projection shape mismatch"));
                            }
                            MlaKvB::Fused(lin)
                        }
                        MlaKvBSources::Split { k_b, v_b } => {
                            let k_p = parameter(k_b, &mut used)?;
                            let v_p = parameter(v_b, &mut used)?;
                            let k_s = k_p.binding().logical_shape.as_slice();
                            let k_b_transposed = if k_s == [m.heads, m.kv_lora_rank, m.nope_width] {
                                true
                            } else if k_s == [m.heads, m.nope_width, m.kv_lora_rank] {
                                false
                            } else {
                                return Err(bad(format!(
                                    "MLA attn_k_b shape {k_s:?} does not match [H={}, kv_lora={}, nope={}]",
                                    m.heads, m.kv_lora_rank, m.nope_width
                                )));
                            };
                            if v_p.binding().logical_shape
                                != [m.heads, m.value_width, m.kv_lora_rank]
                            {
                                return Err(bad(format!(
                                    "MLA attn_v_b shape {:?} does not match [H={}, v={}, kv_lora={}]",
                                    v_p.binding().logical_shape,
                                    m.heads,
                                    m.value_width,
                                    m.kv_lora_rank
                                )));
                            }
                            MlaKvB::Split {
                                k_b: k_p,
                                k_b_transposed,
                                v_b: v_p,
                            }
                        }
                    };
                    let output = dense::source_affine(&def.tensors, &m.output, &mut used)?;
                    if output.input_width() != m.heads * m.value_width
                        || output.output_width() != def.hidden
                    {
                        return Err(bad("MLA output projection shape mismatch"));
                    }
                    let factors_param = if let Some(ref name) = m.rotary_factors {
                        let p = dense::source_parameter(&def.tensors, name)?;
                        used.insert(name.clone());
                        Some(p)
                    } else {
                        None
                    };
                    let rotary = if let Some(yarn) = m.yarn {
                        Rotary::new_yarn(
                            m.rope_width,
                            m.rotary_base,
                            m.rotary_scale,
                            yarn,
                            m.rotary_layout,
                        )?
                    } else {
                        Rotary::new(
                            m.rope_width,
                            m.rotary_base,
                            m.rotary_scale,
                            m.rotary_layout,
                            factors_param,
                            1.,
                        )?
                    };
                    let carry = match &kv_b {
                        MlaKvB::Split { .. } => CarryKind::Kv {
                            heads: 1,
                            key_width: m.kv_lora_rank + m.rope_width,
                            value_width: m.kv_lora_rank,
                        },
                        MlaKvB::Fused(_) => CarryKind::Kv {
                            heads: m.heads,
                            key_width: qk_head,
                            value_width: m.value_width,
                        },
                    };
                    (
                        Some(Mixer::Mla(Box::new(Mla {
                            query,
                            kv_a_mqa,
                            kv_a_norm,
                            kv_b,
                            output,
                            rotary,
                            heads: m.heads,
                            kv_lora_rank: m.kv_lora_rank,
                            nope_width: m.nope_width,
                            rope_width: m.rope_width,
                            value_width: m.value_width,
                            attention_scale: m.attention_scale,
                        }))),
                        carry,
                    )
                }
                Some(MixerSources::ShortConv(s)) => {
                    let in_proj = dense::source_affine(&def.tensors, &s.in_proj, &mut used)?;
                    let out_proj = dense::source_affine(&def.tensors, &s.out_proj, &mut used)?;
                    if in_proj.input_width() != def.hidden
                        || in_proj.output_width() != 3 * def.hidden
                        || out_proj.input_width() != def.hidden
                        || out_proj.output_width() != def.hidden
                    {
                        return Err(bad("ShortConv in_proj/out_proj shape mismatch"));
                    }
                    let conv_w = parameter(&s.conv, &mut used)?;
                    let conv_b = s
                        .conv_bias
                        .as_deref()
                        .map(|n| parameter(n, &mut used))
                        .transpose()?;
                    let conv = CausalDepthwiseConv::new(
                        conv_w,
                        conv_b,
                        DataType::Float32,
                        ShortConvActivation::None,
                        1,
                    )?;
                    let history = conv.history_width();
                    (
                        Some(Mixer::ShortConv(Box::new(ShortConv {
                            in_proj,
                            conv,
                            out_proj,
                            channels: def.hidden,
                        }))),
                        CarryKind::ShortConv {
                            channels: def.hidden,
                            history,
                        },
                    )
                }
                Some(MixerSources::Mamba1(m)) => {
                    let conv = parameter(&m.conv, &mut used)?;
                    let shape = &conv.binding().logical_shape;
                    if !matches!(shape.as_slice(), [_, k] if *k > 0)
                        && !matches!(shape.as_slice(), [_, 1, k] if *k > 0)
                    {
                        return Err(bad(
                            "Mamba1 convolution requires positive [channels,kernel] or [channels,1,kernel]",
                        ));
                    }
                    let channels = shape[0];
                    let history = shape.last().copied().unwrap_or(1).saturating_sub(1);
                    let conv_bias = m
                        .conv_bias
                        .as_deref()
                        .map(|n| parameter(n, &mut used))
                        .transpose()?;
                    let in_proj = dense::source_affine(&def.tensors, &m.in_proj, &mut used)?;
                    let x_proj = dense::source_affine(&def.tensors, &m.x_proj, &mut used)?;
                    let dt_norm = m
                        .dt_norm
                        .as_deref()
                        .map(|n| parameter(n, &mut used))
                        .transpose()?;
                    let b_norm = m
                        .b_norm
                        .as_deref()
                        .map(|n| parameter(n, &mut used))
                        .transpose()?;
                    let c_norm = m
                        .c_norm
                        .as_deref()
                        .map(|n| parameter(n, &mut used))
                        .transpose()?;
                    let dt_proj = dense::source_affine(&def.tensors, &m.dt_proj, &mut used)?;
                    let a_neg = parameter(&m.ssm_a, &mut used)?;
                    let d_skip = parameter(&m.ssm_d, &mut used)?;
                    let out_proj = dense::source_affine(&def.tensors, &m.out_proj, &mut used)?;
                    let mixer = Mamba1Mixer::new(
                        m.config,
                        Mamba1MixerWeights {
                            in_proj,
                            conv_weight: conv,
                            conv_bias,
                            x_proj,
                            dt_norm,
                            b_norm,
                            c_norm,
                            dt_proj,
                            a_neg,
                            d_skip,
                            out_proj,
                        },
                    )?;
                    let carry = CarryKind::Delta {
                        channels,
                        history,
                        heads: m.config.d_inner,
                        key_width: m.config.d_state,
                        value_width: 1,
                    };
                    (Some(Mixer::Mamba1(Box::new(mixer))), carry)
                }
                Some(MixerSources::Mamba2(m)) => {
                    let (mixer, channels, history) = resolve_mamba2(m, &mut used)?;
                    let carry = CarryKind::Delta {
                        channels,
                        history,
                        heads: m.config.n_heads,
                        key_width: m.config.d_state,
                        value_width: m.config.d_head,
                    };
                    (Some(Mixer::Mamba2(Box::new(mixer))), carry)
                }
                Some(MixerSources::ParallelAttnMamba2 {
                    attention,
                    attention_output_gate,
                    attention_extras,
                    attention_scale_out,
                    mamba2,
                    mamba2_scale_out,
                }) => {
                    let attn = resolve_attention(
                        attention,
                        attention_output_gate,
                        attention_extras,
                        &mut used,
                    )?;
                    let (ssm, channels, history) = resolve_mamba2(mamba2, &mut used)?;
                    let carry = CarryKind::ParallelKvDelta {
                        kv_heads: attention.kv_heads,
                        kv_width: attention.head_width,
                        channels,
                        history,
                        heads: mamba2.config.n_heads,
                        key_width: mamba2.config.d_state,
                        value_width: mamba2.config.d_head,
                    };
                    (
                        Some(Mixer::ParallelAttnMamba2 {
                            attention: Box::new(attn),
                            attention_scale_out: *attention_scale_out,
                            mamba2: Box::new(ssm),
                            mamba2_scale_out: *mamba2_scale_out,
                        }),
                        carry,
                    )
                }
            };
            let (ffn, width) = match &l.ffn {
                None => (None, None),
                Some(FfnSources::Dense(w)) => {
                    let (m, width) = dense::feed_forward(
                        &def.tensors,
                        w,
                        def.activation,
                        def.hidden,
                        &mut used,
                    )?;
                    (Some(Ffn::Dense(m)), Some(width))
                }
                Some(FfnSources::Routed {
                    routed,
                    score,
                    selection_bias,
                    shared,
                }) => {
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
                                *module,
                                parameter(gate, used)?,
                                DataType::Float32,
                            )?
                        } else {
                            RoutedWithShared::ungated(route, *module, DataType::Float32)?
                        };
                        Ffn::Shared(Box::new(with_shared))
                    } else {
                        Ffn::Dense(FeedForwardModule::Routed(Box::new(route)))
                    };
                    (Some(ffn), Some(width))
                }
            };
            if let (Some(declared), Some(actual)) = (l.declared_ffn, width)
                && declared != actual
            {
                return Err(bad(
                    "declared routed/dense FFN width differs from actual original expert or affine extent",
                ));
            }
            layers.push(Layer {
                pre,
                mixer_post,
                post,
                ffn_post,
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
            embedding_gain: def.embedding_gain,
            residual_gain: def.residual_gain,
            logits_gain: def.logits_gain,
            final_softcap,
            embedding,
            final_norm,
            output,
            layers,
            sources: def.tensors.values().cloned().collect(),
            kv_dtype: DataType::Float32,
        })
    }
}
impl Module for SequentialHybrid {
    type Inputs = Inputs;
    type Outputs = Outputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: Inputs) -> Result<Outputs> {
        self.forward_with_logits_indices(op, input, None)
    }
}

impl SequentialHybrid {
    /// True when at least one layer carries a KV cache that consumes an
    /// optional standard ONNX `attention_mask` (`Int64 [1, total_tokens]`)
    /// broadcast to `Bool [1, 1, 1, total_tokens]` alongside `is_causal = 1`
    /// (and opset-25 `left_window_size` for windowed layers).
    pub fn supports_attention_mask(&self) -> bool {
        self.layers.iter().any(|layer| {
            matches!(
                layer.carry,
                CarryKind::Kv { .. } | CarryKind::ParallelKvDelta { .. }
            )
        })
    }

    fn forward_with_logits_indices(
        &self,
        op: &mut OpBuilder<'_>,
        input: Inputs,
        logits_indices: Option<&Value>,
    ) -> Result<Outputs> {
        self.forward_with_inputs(op, input, logits_indices, None)
    }

    fn forward_with_inputs(
        &self,
        op: &mut OpBuilder<'_>,
        input: Inputs,
        logits_indices: Option<&Value>,
        attention_mask: Option<&Value>,
    ) -> Result<Outputs> {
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
                (CarryKind::None, Carry::None) => {}
                (
                    CarryKind::Kv {
                        heads,
                        key_width,
                        value_width,
                    },
                    Carry::Kv(kv),
                ) => {
                    check(
                        &kv.key,
                        &[Some(1), Some(heads), None, Some(key_width)],
                        "past key",
                    )?;
                    check(
                        &kv.value,
                        &[Some(1), Some(heads), None, Some(value_width)],
                        "past value",
                    )?;
                }
                (CarryKind::ShortConv { channels, history }, Carry::ShortConv(conv)) => {
                    check(
                        conv,
                        &[Some(1), Some(channels), Some(history)],
                        "shortconv history",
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
                (
                    CarryKind::ParallelKvDelta {
                        kv_heads,
                        kv_width,
                        channels,
                        history,
                        heads,
                        key_width,
                        value_width,
                    },
                    Carry::ParallelKvDelta {
                        kv,
                        convolution,
                        recurrent,
                    },
                ) => {
                    check(
                        &kv.key,
                        &[Some(1), Some(kv_heads), None, Some(kv_width)],
                        "parallel past key",
                    )?;
                    check(
                        &kv.value,
                        &[Some(1), Some(kv_heads), None, Some(kv_width)],
                        "parallel past value",
                    )?;
                    check(
                        convolution,
                        &[Some(1), Some(channels), Some(history)],
                        "parallel convolution history",
                    )?;
                    check(
                        recurrent,
                        &[Some(1), Some(heads), Some(key_width), Some(value_width)],
                        "parallel recurrent carry",
                    )?;
                }
                _ => {
                    return Err(bad(
                        "state variant differs from typed layer mixer; bind actual per-layer state ports",
                    ));
                }
            }
        }
        let attn_mask_4d = if let Some(mask) = attention_mask {
            let bool_mask = op.cast(mask, DataType::Bool)?;
            Some(op.onnx(
                "Unsqueeze",
                &[Input::Value(&bool_mask), Input::Ints(&[1, 2])],
                &[],
            )?)
        } else {
            None
        };
        let mut hidden = if self.embedding_gain == 1. {
            input.embeddings
        } else {
            op.onnx(
                "Mul",
                &[
                    Input::Value(&input.embeddings),
                    Input::F32(self.embedding_gain),
                ],
                &[],
            )?
        };
        let mut carries = Vec::with_capacity(self.layers.len());
        let hidden = op.with_scope("model", |op| {
            for (layer_idx, (layer, carry)) in self.layers.iter().zip(input.carries).enumerate() {
                let (next_hidden, next_carry) =
                    op.with_scope(format!("layers.{layer_idx}"), |op| {
                        let (branch, carry) = match (&layer.mixer, carry) {
                            (None, Carry::None) => (None, Carry::None),
                            (Some(mixer), carry) => {
                                let normalized = match &layer.pre {
                                    Some(norm) => op.with_scope("input_layernorm", |op| {
                                        norm.forward(op, hidden.clone())
                                    })?,
                                    None => hidden.clone(),
                                };
                                let (branch, next_carry) = match (mixer, carry) {
                                    (Mixer::Mha(m), Carry::Kv(kv)) => {
                                        let (b, kv) = op.with_scope("self_attn", |op| {
                                            m.forward(
                                                op,
                                                normalized,
                                                &input.positions,
                                                kv,
                                                attn_mask_4d.as_ref(),
                                                self.kv_dtype,
                                            )
                                        })?;
                                        (b, Carry::Kv(kv))
                                    }
                                    (Mixer::Mla(m), Carry::Kv(kv)) => {
                                        let (b, kv) = op.with_scope("self_attn", |op| {
                                            m.forward(
                                                op,
                                                normalized,
                                                &input.positions,
                                                kv,
                                                attn_mask_4d.as_ref(),
                                                self.kv_dtype,
                                            )
                                        })?;
                                        (b, Carry::Kv(kv))
                                    }
                                    (Mixer::ShortConv(m), Carry::ShortConv(state)) => {
                                        let (b, st) = op.with_scope("shortconv", |op| {
                                            m.forward(op, normalized, state)
                                        })?;
                                        (b, Carry::ShortConv(st))
                                    }
                                    (
                                        Mixer::Delta(m),
                                        Carry::Delta {
                                            convolution,
                                            recurrent,
                                        },
                                    ) => {
                                        let y = op.with_scope("linear_attn", |op| {
                                            m.forward(
                                                op,
                                                GatedDeltaMixerInputs {
                                                    hidden: normalized,
                                                    convolution_history: Some(convolution),
                                                    recurrent_state: Some(recurrent),
                                                },
                                            )
                                        })?;
                                        (
                                            y.output,
                                            Carry::Delta {
                                                convolution: y.convolution_history,
                                                recurrent: y.recurrent_state,
                                            },
                                        )
                                    }
                                    (
                                        Mixer::Mamba1(m),
                                        Carry::Delta {
                                            convolution,
                                            recurrent,
                                        },
                                    ) => {
                                        let y = op.with_scope("mamba1", |op| {
                                            m.forward(
                                                op,
                                                Mamba1MixerInputs {
                                                    hidden: normalized,
                                                    convolution_history: Some(convolution),
                                                    recurrent_state: Some(recurrent),
                                                },
                                            )
                                        })?;
                                        (
                                            y.output,
                                            Carry::Delta {
                                                convolution: y.convolution_history,
                                                recurrent: y.recurrent_state,
                                            },
                                        )
                                    }
                                    (
                                        Mixer::Mamba2(m),
                                        Carry::Delta {
                                            convolution,
                                            recurrent,
                                        },
                                    ) => {
                                        let y = op.with_scope("mamba2", |op| {
                                            m.forward(
                                                op,
                                                Mamba2MixerInputs {
                                                    hidden: normalized,
                                                    convolution_history: Some(convolution),
                                                    recurrent_state: Some(recurrent),
                                                },
                                            )
                                        })?;
                                        (
                                            y.output,
                                            Carry::Delta {
                                                convolution: y.convolution_history,
                                                recurrent: y.recurrent_state,
                                            },
                                        )
                                    }
                                    (
                                        Mixer::ParallelAttnMamba2 {
                                            attention,
                                            attention_scale_out,
                                            mamba2,
                                            mamba2_scale_out,
                                        },
                                        Carry::ParallelKvDelta {
                                            kv,
                                            convolution,
                                            recurrent,
                                        },
                                    ) => {
                                        let (mut attn_b, next_kv) =
                                            op.with_scope("self_attn", |op| {
                                                attention.forward(
                                                    op,
                                                    normalized.clone(),
                                                    &input.positions,
                                                    kv,
                                                    attn_mask_4d.as_ref(),
                                                    self.kv_dtype,
                                                )
                                            })?;
                                        if *attention_scale_out != 1. {
                                            attn_b = op.onnx(
                                                "Mul",
                                                &[
                                                    Input::Value(&attn_b),
                                                    Input::F32(*attention_scale_out),
                                                ],
                                                &[],
                                            )?;
                                        }
                                        let y = op.with_scope("mamba2", |op| {
                                            mamba2.forward(
                                                op,
                                                Mamba2MixerInputs {
                                                    hidden: normalized,
                                                    convolution_history: Some(convolution),
                                                    recurrent_state: Some(recurrent),
                                                },
                                            )
                                        })?;
                                        let mut ssm_b = y.output;
                                        if *mamba2_scale_out != 1. {
                                            ssm_b = op.onnx(
                                                "Mul",
                                                &[
                                                    Input::Value(&ssm_b),
                                                    Input::F32(*mamba2_scale_out),
                                                ],
                                                &[],
                                            )?;
                                        }
                                        let b = op.add(&attn_b, &ssm_b)?;
                                        (
                                            b,
                                            Carry::ParallelKvDelta {
                                                kv: next_kv,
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
                                let branch = match &layer.mixer_post {
                                    Some(norm) => op.with_scope("post_mixer_layernorm", |op| {
                                        norm.forward(op, branch)
                                    })?,
                                    None => branch,
                                };
                                (Some(branch), next_carry)
                            }
                            _ => {
                                return Err(bad(
                                    "preflighted carry changed variant while building graph",
                                ));
                            }
                        };
                        let next_hidden = match &layer.ffn {
                            Some(ffn) => dense::sequential_finish(
                                op,
                                hidden.clone(),
                                branch,
                                dense::SequentialFinish::FeedForward {
                                    norm: layer.post.as_ref(),
                                    mlp: ffn,
                                    post: layer.ffn_post.as_ref(),
                                },
                                self.residual_gain,
                            )?,
                            None => match branch {
                                Some(mut b) => {
                                    if self.residual_gain != 1. {
                                        b = op.onnx(
                                            "Mul",
                                            &[Input::Value(&b), Input::F32(self.residual_gain)],
                                            &[],
                                        )?;
                                    }
                                    op.add(&hidden, &b)?
                                }
                                None => hidden.clone(),
                            },
                        };
                        Ok((next_hidden, carry))
                    })?;
                hidden = next_hidden;
                carries.push(next_carry);
            }
            op.with_scope("norm", |op| self.final_norm.forward(op, hidden))
        })?;
        let mut logits = op.with_scope("lm_head", |op| {
            let logits_hidden = if let Some(indices) = logits_indices {
                op.onnx(
                    "Gather",
                    &[(&hidden).into(), indices.into()],
                    &[("axis", Attribute::Int(1))],
                )?
            } else {
                hidden.clone()
            };
            self.output.forward(op, logits_hidden)
        })?;
        if self.logits_gain != 1. {
            logits = op.onnx(
                "Mul",
                &[Input::Value(&logits), Input::F32(self.logits_gain)],
                &[],
            )?;
        }
        if let Some(cap) = &self.final_softcap {
            logits = cap.forward(op, logits)?;
        }
        Ok(Outputs {
            hidden,
            logits,
            carries,
        })
    }
}
impl SequentialHybrid {
    pub fn build(&self, task: TaskOptions, limits: Limits) -> Result<BuiltModel> {
        self.build_with_logits_indices(task, limits, None)
    }

    pub fn build_with_logits_indices(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_with_inputs(task, limits, logits_indices_input, None)
    }

    pub fn build_with_inputs(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
    ) -> Result<BuiltModel> {
        if attention_mask_input.is_some() && !self.supports_attention_mask() {
            return Err(bad(
                "attention_mask requires at least one KV-cached attention layer",
            ));
        }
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
        let attention_mask = if let Some(name) = attention_mask_input {
            let total = graph.symbol("total_tokens")?;
            Some(graph.input(name, DataType::Int64, vec![1.into(), total])?)
        } else {
            None
        };
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };
        let mut carries = Vec::new();
        let mut groups = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            match layer.carry {
                CarryKind::None => {
                    carries.push(Carry::None);
                }
                CarryKind::Kv {
                    heads,
                    key_width,
                    value_width,
                } => {
                    let (key, k) = port(
                        &mut graph,
                        i,
                        "key",
                        &[1, heads as i64, 0, key_width as i64],
                        self.kv_dtype,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Key,
                        },
                    )?;
                    let (value, v) = port(
                        &mut graph,
                        i,
                        "value",
                        &[1, heads as i64, 0, value_width as i64],
                        self.kv_dtype,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Value,
                        },
                    )?;
                    groups.push(group(format!("sequential.{i}.kv"), vec![k, v], true));
                    carries.push(Carry::Kv(KvValues { key, value }));
                }
                CarryKind::ShortConv { channels, history } => {
                    let (conv, c) = port(
                        &mut graph,
                        i,
                        "shortconv",
                        &[1, channels as i64, history as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    groups.push(group(format!("sequential.{i}.shortconv"), vec![c], false));
                    carries.push(Carry::ShortConv(conv));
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
                CarryKind::ParallelKvDelta {
                    kv_heads,
                    kv_width,
                    channels,
                    history,
                    heads,
                    key_width,
                    value_width,
                } => {
                    let (key, k) = port(
                        &mut graph,
                        i,
                        "key",
                        &[1, kv_heads as i64, 0, kv_width as i64],
                        self.kv_dtype,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Key,
                        },
                    )?;
                    let (value, v) = port(
                        &mut graph,
                        i,
                        "value",
                        &[1, kv_heads as i64, 0, kv_width as i64],
                        self.kv_dtype,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Value,
                        },
                    )?;
                    groups.push(group(format!("sequential.{i}.kv"), vec![k, v], true));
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
                    carries.push(Carry::ParallelKvDelta {
                        kv: KvValues { key, value },
                        convolution,
                        recurrent,
                    });
                }
            }
        }
        let embeddings = match task.sequence_source {
            SequenceInputKind::TokenIds => graph.ops().with_scope("model/embed_tokens", |op| {
                super::embedding::TokenEmbedding::new(self.embedding.clone())?.forward(op, input)
            })?,
            SequenceInputKind::InputsEmbeds => input,
        };
        let result = self.forward_with_inputs(
            &mut graph.ops(),
            Inputs {
                embeddings,
                positions,
                carries,
            },
            logits_indices.as_ref(),
            attention_mask.as_ref(),
        )?;
        graph.output("logits", &result.logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        for (i, carry) in result.carries.into_iter().enumerate() {
            match carry {
                Carry::None => {}
                Carry::Kv(kv) => {
                    graph.output(&format!("present.{i}.key"), &kv.key)?;
                    graph.output(&format!("present.{i}.value"), &kv.value)?;
                }
                Carry::ShortConv(conv) => {
                    graph.output(&format!("present_state.{i}.shortconv"), &conv)?;
                }
                Carry::Delta {
                    convolution,
                    recurrent,
                } => {
                    graph.output(&format!("present_state.{i}.gdn_conv"), &convolution)?;
                    graph.output(&format!("present_state.{i}.gdn_recurrent"), &recurrent)?;
                }
                Carry::ParallelKvDelta {
                    kv,
                    convolution,
                    recurrent,
                } => {
                    graph.output(&format!("present.{i}.key"), &kv.key)?;
                    graph.output(&format!("present.{i}.value"), &kv.value)?;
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
                    pairs.push(nxrt_metadata::LoopStatePair {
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
            attention_mask_input: attention_mask_input.map(str::to_owned),
            logits_indices_input: logits_indices_input.map(str::to_owned),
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

    /// Build a prefill-only non-generative decision graph emitting calibrated
    /// `probabilities: float32 [options]` with zero KV/recurrent state ports.
    pub fn build_decision(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        head: &super::decision::DecisionHeadSpec,
        limits: Limits,
    ) -> Result<super::decision::BuiltDecisionModel> {
        let context = context_limit.map_or(self.context, |limit| self.context.min(limit.get()));
        let mut graph = GraphBuilder::new(limits);
        let s = graph.symbol("tokens")?;
        let input_ids = graph.input("input_ids", DataType::Int64, vec![1.into(), s])?;
        let option_count = if head.needs_option_count() {
            Some(graph.input("option_count", DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        let mut op = graph.ops();
        let (_seq_len, last_idx, positions) =
            super::decision::build_prefill_positions(&mut op, &input_ids, DataType::Int64)?;
        let mut carries = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match layer.carry {
                CarryKind::None => carries.push(Carry::None),
                CarryKind::Kv {
                    heads,
                    key_width,
                    value_width,
                } => {
                    let key = super::decision::zero_tensor(
                        &mut op,
                        &[1, heads as i64, 0, key_width as i64],
                        self.kv_dtype,
                    )?;
                    let value = super::decision::zero_tensor(
                        &mut op,
                        &[1, heads as i64, 0, value_width as i64],
                        self.kv_dtype,
                    )?;
                    carries.push(Carry::Kv(KvValues { key, value }));
                }
                CarryKind::ShortConv { channels, history } => {
                    let conv = super::decision::zero_tensor(
                        &mut op,
                        &[1, channels as i64, history as i64],
                        DataType::Float32,
                    )?;
                    carries.push(Carry::ShortConv(conv));
                }
                CarryKind::Delta {
                    channels,
                    history,
                    heads,
                    key_width,
                    value_width,
                } => {
                    let convolution = super::decision::zero_tensor(
                        &mut op,
                        &[1, channels as i64, history as i64],
                        DataType::Float32,
                    )?;
                    let recurrent = super::decision::zero_tensor(
                        &mut op,
                        &[1, heads as i64, key_width as i64, value_width as i64],
                        DataType::Float32,
                    )?;
                    carries.push(Carry::Delta {
                        convolution,
                        recurrent,
                    });
                }
                CarryKind::ParallelKvDelta {
                    kv_heads,
                    kv_width,
                    channels,
                    history,
                    heads,
                    key_width,
                    value_width,
                } => {
                    let key = super::decision::zero_tensor(
                        &mut op,
                        &[1, kv_heads as i64, 0, kv_width as i64],
                        self.kv_dtype,
                    )?;
                    let value = super::decision::zero_tensor(
                        &mut op,
                        &[1, kv_heads as i64, 0, kv_width as i64],
                        self.kv_dtype,
                    )?;
                    let convolution = super::decision::zero_tensor(
                        &mut op,
                        &[1, channels as i64, history as i64],
                        DataType::Float32,
                    )?;
                    let recurrent = super::decision::zero_tensor(
                        &mut op,
                        &[1, heads as i64, key_width as i64, value_width as i64],
                        DataType::Float32,
                    )?;
                    carries.push(Carry::ParallelKvDelta {
                        kv: KvValues { key, value },
                        convolution,
                        recurrent,
                    });
                }
            }
        }
        let embeddings = op.with_scope("model/embed_tokens", |op| {
            super::embedding::TokenEmbedding::new(self.embedding.clone())?
                .forward(op, input_ids.clone())
        })?;
        let logits_indices = match head {
            super::decision::DecisionHeadSpec::KevPointer { .. } => None,
            super::decision::DecisionHeadSpec::LogitLabels { .. } => Some(&last_idx),
        };
        let result = self.forward_with_logits_indices(
            &mut op,
            Inputs {
                embeddings,
                positions,
                carries,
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
            source_bindings: self.sources.clone(),
            input_vocab: self.input_vocab,
            max_sequence_length: context,
            needs_option_count: head.needs_option_count(),
        })
    }
}
