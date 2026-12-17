//! Shared RWKV-6 (`rwkv6`, `rwkv6qwen2`) and RWKV-7 (`rwkv7`, `arwkv7`)
//! recurrent decoder builder emitting `ai.ggml::RwkvWkv6`,
//! `ai.ggml::GatedLinearAttn`, and `ai.ggml::RwkvWkv7` with canonical fixed
//! recurrent state ports (`past_state.{i}.rwkv_shift`, `past_state.{i}.rwkv_wkv`).
use super::{
    decoder::{BuiltModel, TaskOptions},
    dense::NormalizationKind,
    state_ports::{PortMode, group, port},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Operator, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, RmsNorm, read_parameter, read_parameter_rows},
};
use onnx_genai_metadata::{DecoderAbi, SequenceInputKind};
use onnx_runtime_ir::{Attribute, DataType, TensorData, ai_ggml};
use std::collections::BTreeMap;

fn bad(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("rwkv decoder: {detail}"))
}

#[derive(Clone, Debug)]
pub struct RwkvNorm {
    pub kind: NormalizationKind,
    pub weight: String,
    pub bias: Option<String>,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub enum Rwkv6Lerp {
    Fused(String),
    Separate {
        w: String,
        k: String,
        v: String,
        r: String,
        g: String,
    },
}

#[derive(Clone, Debug)]
pub struct Rwkv6TimeMix {
    pub head_size: usize,
    pub kv_heads: usize,
    pub extra_dim: usize,
    pub lerp_x: String,
    pub lerp: Rwkv6Lerp,
    pub w1: LinearWeights,
    pub w2: String,
    pub decay: String,
    pub decay_w1: LinearWeights,
    pub decay_w2: LinearWeights,
    pub first: Option<String>,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub receptance: LinearWeights,
    pub gate: LinearWeights,
    pub ln: Option<(String, String)>,
    pub output: LinearWeights,
}

#[derive(Clone, Debug)]
pub struct Rwkv7TimeMix {
    pub head_size: usize,
    pub lerp_fused: String,
    pub w0: String,
    pub w1: LinearWeights,
    pub w2: LinearWeights,
    pub a0: String,
    pub a1: LinearWeights,
    pub a2: LinearWeights,
    pub v0: Option<String>,
    pub v1: Option<LinearWeights>,
    pub v2: Option<LinearWeights>,
    pub g1: Option<LinearWeights>,
    pub g2: Option<LinearWeights>,
    pub k_k: String,
    pub k_a: String,
    pub r_k: String,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub receptance: LinearWeights,
    pub ln: Option<(String, String)>,
    pub output: LinearWeights,
}

#[derive(Clone, Debug)]
pub enum RwkvTimeMix {
    V6(Rwkv6TimeMix),
    V7(Rwkv7TimeMix),
}

#[derive(Clone, Debug)]
pub enum RwkvChannelMix {
    /// RWKV-6 channel mix: `sigmoid(xr @ R^T) * (relu(xk @ K^T)^2 @ V^T)`.
    V6 {
        lerp_k: String,
        lerp_r: String,
        key: LinearWeights,
        value: LinearWeights,
        receptance: LinearWeights,
    },
    /// RWKV-7 channel mix: `relu(xk @ K^T)^2 @ V^T`.
    V7 {
        lerp_k: String,
        key: LinearWeights,
        value: LinearWeights,
    },
    /// Qwen2 / ARWKV7 SwiGLU FFN (no token shift for FFN).
    SwiGlu {
        gate: LinearWeights,
        up: LinearWeights,
        down: LinearWeights,
    },
}

impl RwkvChannelMix {
    fn uses_shift(&self) -> bool {
        !matches!(self, Self::SwiGlu { .. })
    }
}

#[derive(Clone, Debug)]
pub struct RwkvLayerDefinition {
    pub attn_norm: RwkvNorm,
    pub ffn_norm: RwkvNorm,
    pub time_mix: RwkvTimeMix,
    pub channel_mix: RwkvChannelMix,
    pub rescale_half: bool,
}

#[derive(Clone, Debug)]
pub struct RwkvDefinition {
    pub arch: String,
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub embedding: String,
    pub embedding_norm: Option<RwkvNorm>,
    pub layers: Vec<RwkvLayerDefinition>,
    pub output_norm: RwkvNorm,
    pub output: LinearWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct RwkvDecoder {
    def: RwkvDefinition,
}

impl RwkvDecoder {
    pub fn new(def: RwkvDefinition) -> Result<Self> {
        if def.hidden == 0 || def.context == 0 || def.layers.is_empty() {
            return Err(bad(
                "rwkv decoder requires positive hidden width, context, and at least one layer",
            ));
        }
        for (i, layer) in def.layers.iter().enumerate() {
            let head_size = match &layer.time_mix {
                RwkvTimeMix::V6(v) => v.head_size,
                RwkvTimeMix::V7(v) => v.head_size,
            };
            if head_size == 0 || !def.hidden.is_multiple_of(head_size) {
                return Err(bad(format!(
                    "layer {i} head_size={head_size} must be positive and divide hidden={}",
                    def.hidden
                )));
            }
            if let RwkvTimeMix::V6(v) = &layer.time_mix {
                let heads = def.hidden / head_size;
                if v.kv_heads == 0 || !heads.is_multiple_of(v.kv_heads) {
                    return Err(bad(format!(
                        "layer {i} kv_heads={} must be positive and divide heads={heads}",
                        v.kv_heads
                    )));
                }
            }
        }
        Ok(Self { def })
    }

    pub fn source_context(&self) -> usize {
        self.def.context
    }

    fn param(&self, name: &str) -> Result<Parameter> {
        let binding = self
            .def
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing required tensor {name:?}")))?
            .clone();
        Ok(Parameter::new(binding))
    }

    fn make_linear(&self, w: &LinearWeights) -> Result<Linear> {
        let weight = self.param(&w.weight)?;
        let bias = w.bias.as_deref().map(|b| self.param(b)).transpose()?;
        Linear::new(weight, bias, DataType::Float32)
    }

    fn apply_norm(&self, op: &mut OpBuilder<'_>, spec: &RwkvNorm, x: Value) -> Result<Value> {
        match spec.kind {
            NormalizationKind::Rms => {
                let normed =
                    RmsNorm::new(self.param(&spec.weight)?, spec.epsilon, DataType::Float32)?
                        .forward(op, x)?;
                if let Some(bias_key) = &spec.bias {
                    let b = self.read_1d(op, bias_key)?;
                    op.add(&normed, &b)
                } else {
                    Ok(normed)
                }
            }
            NormalizationKind::Layer => {
                let bias = spec.bias.as_deref().map(|b| self.param(b)).transpose()?;
                LayerNorm::new(
                    self.param(&spec.weight)?,
                    bias,
                    spec.epsilon,
                    DataType::Float32,
                )?
                .forward(op, x)
            }
        }
    }

    fn read_1d(&self, op: &mut OpBuilder<'_>, name: &str) -> Result<Value> {
        let raw = read_parameter(op, &self.param(name)?, DataType::Float32)?;
        op.reshape_to(&raw, &[-1])
    }

    /// Shift sequence right by 1 along axis 1 using `prev_slot [B, 1, C]`,
    /// returning `(x_prev [B, T, C], last_token [B, 1, C])`.
    fn token_shift(
        op: &mut OpBuilder<'_>,
        prev_slot: &Value,
        cur: &Value,
    ) -> Result<(Value, Value)> {
        let init_part = op.onnx(
            "Slice",
            &[
                cur.into(),
                Input::Ints(&[0]),
                Input::Ints(&[-1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let x_prev = op.onnx(
            "Concat",
            &[prev_slot.into(), (&init_part).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let last = op.onnx(
            "Slice",
            &[
                cur.into(),
                Input::Ints(&[-1]),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        Ok((x_prev, last))
    }

    fn apply_group_norm(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        heads: usize,
        head_size: usize,
        ln_w: &str,
        ln_b: &str,
    ) -> Result<Value> {
        let grouped = op.reshape_to(&x, &[0, 0, heads as i64, head_size as i64])?;
        let ones = TensorData::from_raw(
            DataType::Float32,
            vec![head_size],
            vec![1.0f32; head_size]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        let zeros = TensorData::from_raw(
            DataType::Float32,
            vec![head_size],
            vec![0.0f32; head_size]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        let ones_v = op.constant(&ones)?;
        let zeros_v = op.constant(&zeros)?;
        let normed = op.onnx(
            "LayerNormalization",
            &[(&grouped).into(), (&ones_v).into(), (&zeros_v).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(64e-5)),
            ],
        )?;
        let flat = op.reshape_to(&normed, &[0, 0, (heads * head_size) as i64])?;
        let w = self.read_1d(op, ln_w)?;
        let b = self.read_1d(op, ln_b)?;
        let scaled = op.mul(&flat, &w)?;
        op.add(&scaled, &b)
    }

    pub fn build(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        let context = task
            .context_limit
            .map_or(self.def.context, |limit| self.def.context.min(limit.get()));
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;

        let (raw_emb, input_name) = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![1usize.into(), tokens])?;
                let emb = graph.ops().with_scope("rwkv/embed", |s| {
                    read_parameter_rows(
                        s,
                        &self.param(&self.def.embedding)?,
                        &ids,
                        DataType::Float32,
                    )
                })?;
                (emb, "input_ids")
            }
            SequenceInputKind::InputsEmbeds => {
                let emb = graph.input(
                    "inputs_embeds",
                    DataType::Float32,
                    vec![1usize.into(), tokens, self.def.hidden.into()],
                )?;
                (emb, "inputs_embeds")
            }
        };
        let mut x = if let Some(norm) = &self.def.embedding_norm {
            graph
                .ops()
                .with_scope("rwkv/embed_norm", |s| self.apply_norm(s, norm, raw_emb))?
        } else {
            raw_emb
        };

        let logits_indices = logits_indices_input
            .map(|name| {
                let rows = graph.symbol("logits_rows")?;
                graph.input(name, DataType::Int64, vec![rows])
            })
            .transpose()?;

        // Allocate recurrent state ports for each layer.
        let mut state_ports = Vec::with_capacity(self.def.layers.len() * 2);
        let mut past_states = Vec::with_capacity(self.def.layers.len());
        for (i, layer) in self.def.layers.iter().enumerate() {
            let shift_slots: i64 = if layer.channel_mix.uses_shift() { 2 } else { 1 };
            let head_size = match &layer.time_mix {
                RwkvTimeMix::V6(v) => v.head_size,
                RwkvTimeMix::V7(v) => v.head_size,
            };
            let heads = self.def.hidden / head_size;
            let (shift_in, shift_port) = port(
                &mut graph,
                i,
                "rwkv_shift",
                &[1, shift_slots, self.def.hidden as i64],
                DataType::Float32,
                PortMode::Fixed(0),
            )?;
            let (wkv_in, wkv_port) = port(
                &mut graph,
                i,
                "rwkv_wkv",
                &[1, heads as i64, head_size as i64, head_size as i64],
                DataType::Float32,
                PortMode::Fixed(0),
            )?;
            state_ports.push(shift_port);
            state_ports.push(wkv_port);
            past_states.push((shift_in, wkv_in));
        }

        let mut present_states = Vec::with_capacity(self.def.layers.len());
        let mut v_first: Option<Value> = None;

        for (i, layer) in self.def.layers.iter().enumerate() {
            let (shift_in, wkv_in) = &past_states[i];
            let (next_x, shift_out, wkv_out, next_v_first) =
                graph
                    .ops()
                    .with_scope(format!("rwkv/layers/{i}"), |lscope| {
                        let att_shift = lscope.onnx(
                            "Slice",
                            &[
                                shift_in.into(),
                                Input::Ints(&[0]),
                                Input::Ints(&[1]),
                                Input::Ints(&[1]),
                            ],
                            &[],
                        )?;
                        let att_norm = self.apply_norm(lscope, &layer.attn_norm, x.clone())?;
                        let (x_prev_att, last_att) =
                            Self::token_shift(lscope, &att_shift, &att_norm)?;

                        // 1. Time-Mix (RWKV6 / GLA / RWKV7)
                        let (tm_out, wkv_out, next_v_first) =
                            lscope.with_scope("time_mix", |s| match &layer.time_mix {
                                RwkvTimeMix::V6(v6) => {
                                    let (out, state) = self.build_v6_time_mix(
                                        s,
                                        v6,
                                        &att_norm,
                                        &x_prev_att,
                                        wkv_in,
                                    )?;
                                    Ok((out, state, v_first.clone()))
                                }
                                RwkvTimeMix::V7(v7) => self.build_v7_time_mix(
                                    s,
                                    v7,
                                    &att_norm,
                                    &x_prev_att,
                                    wkv_in,
                                    v_first.as_ref(),
                                ),
                            })?;

                        let ffn_inp = lscope.add(&x, &tm_out)?;
                        let ffn_norm = self.apply_norm(lscope, &layer.ffn_norm, ffn_inp.clone())?;

                        // 2. Channel-Mix / FFN
                        let (cm_out, shift_out) = if layer.channel_mix.uses_shift() {
                            let ffn_shift = lscope.onnx(
                                "Slice",
                                &[
                                    shift_in.into(),
                                    Input::Ints(&[1]),
                                    Input::Ints(&[2]),
                                    Input::Ints(&[1]),
                                ],
                                &[],
                            )?;
                            let (x_prev_ffn, last_ffn) =
                                Self::token_shift(lscope, &ffn_shift, &ffn_norm)?;
                            let shift_next = lscope.onnx(
                                "Concat",
                                &[(&last_att).into(), (&last_ffn).into()],
                                &[("axis", Attribute::Int(1))],
                            )?;
                            let out = lscope.with_scope("channel_mix", |s| {
                                self.build_channel_mix(
                                    s,
                                    &layer.channel_mix,
                                    &ffn_norm,
                                    Some(&x_prev_ffn),
                                )
                            })?;
                            (out, shift_next)
                        } else {
                            let out = lscope.with_scope("ffn", |s| {
                                self.build_channel_mix(s, &layer.channel_mix, &ffn_norm, None)
                            })?;
                            (out, last_att)
                        };

                        let mut out = lscope.add(&ffn_inp, &cm_out)?;
                        if layer.rescale_half {
                            out = lscope.onnx("Mul", &[(&out).into(), Input::F32(0.5)], &[])?;
                        }
                        Ok((out, shift_out, wkv_out, next_v_first))
                    })?;
            x = next_x;
            v_first = next_v_first;
            present_states.push((shift_out, wkv_out));
        }

        // Final norm + optional logits_indices gather + lm_head
        let logits = graph.ops().with_scope("rwkv/head", |s| {
            let selected = match &logits_indices {
                Some(indices) => s.onnx(
                    "Gather",
                    &[(&x).into(), indices.into()],
                    &[("axis", Attribute::Int(1))],
                )?,
                None => x,
            };
            let normed = self.apply_norm(s, &self.def.output_norm, selected)?;
            self.make_linear(&self.def.output)?.forward(s, normed)
        })?;

        graph.output("logits", &logits)?;
        for (i, (shift_out, wkv_out)) in present_states.iter().enumerate() {
            graph.output(&format!("present_state.{i}.rwkv_shift"), shift_out)?;
            graph.output(&format!("present_state.{i}.rwkv_wkv"), wkv_out)?;
        }

        let built_graph = graph.finish()?;
        let pairs: Vec<onnx_genai_metadata::LoopStatePair> = state_ports
            .iter()
            .map(|p| onnx_genai_metadata::LoopStatePair {
                input: p.input.clone(),
                output: p.output.clone(),
            })
            .collect();
        let state_group = group("recurrent".into(), state_ports, false);
        let decoder = DecoderAbi {
            sequence_source: Some(task.sequence_source),
            token_input: (input_name == "input_ids").then(|| input_name.into()),
            inputs_embeds_input: (input_name == "inputs_embeds").then(|| input_name.into()),
            logits_indices_input: logits_indices_input.map(str::to_owned),
            logits_output: Some("logits".into()),
            state_pairs: Some(pairs),
            state_groups: vec![state_group],
            aliasing: Some(onnx_genai_metadata::StateAliasing::Forbidden),
            ..DecoderAbi::default()
        };
        let input_embedding = self
            .def
            .tensors
            .get(&self.def.embedding)
            .cloned()
            .ok_or_else(|| bad("missing embedding binding"))?;
        Ok(BuiltModel {
            graph: built_graph,
            decoder,
            source_bindings: self.def.tensors.values().cloned().collect(),
            input_embedding,
            input_vocab: self.def.input_vocab,
            output_vocab: self.def.output_vocab,
            max_sequence_length: context,
        })
    }

    fn build_v6_time_mix(
        &self,
        op: &mut OpBuilder<'_>,
        v6: &Rwkv6TimeMix,
        cur: &Value,
        x_prev: &Value,
        wkv_in: &Value,
    ) -> Result<(Value, Value)> {
        let h = self.def.hidden;
        let heads = h / v6.head_size;
        let sx = op.sub(x_prev, cur)?;
        let lerp_x = self.read_1d(op, &v6.lerp_x)?;
        let sx_lerp = op.mul(&sx, &lerp_x)?;
        let xxx = op.add(&sx_lerp, cur)?;

        // LoRA delta for [w, k, v, r, g]: tanh(xxx @ w1^T) -> [B, T, 5, extra_dim]
        let dd_lin = self.make_linear(&v6.w1)?.forward(op, xxx)?;
        let dd_tanh = op.unary("Tanh", &dd_lin)?;
        let dd_4d = op.reshape_to(&dd_tanh, &[0, 0, 5, v6.extra_dim as i64])?;
        // w2 in ONNX row-major is [5, hidden, extra_dim] (from GGML {extra_dim, hidden, 5})
        let w2_raw = read_parameter(op, &self.param(&v6.w2)?, DataType::Float32)?;
        let w2_t = op.onnx(
            "Transpose",
            &[(&w2_raw).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1]))],
        )?; // [5, extra_dim, hidden]
        let dd_p = op.onnx(
            "Transpose",
            &[(&dd_4d).into()],
            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
        )?;
        let w2_4d = op.onnx("Unsqueeze", &[(&w2_t).into(), Input::Ints(&[0])], &[])?;
        let deltas = op.onnx("MatMul", &[(&dd_p).into(), (&w2_4d).into()], &[])?; // [B, 5, T, hidden]

        let lerp_5 = match &v6.lerp {
            Rwkv6Lerp::Fused(key) => {
                let raw = read_parameter(op, &self.param(key)?, DataType::Float32)?;
                op.reshape_to(&raw, &[1, 5, 1, h as i64])?
            }
            Rwkv6Lerp::Separate { w, k, v, r, g } => {
                let mut slots = Vec::with_capacity(5);
                for key in [w, k, v, r, g] {
                    let v1 = self.read_1d(op, key)?;
                    slots.push(op.reshape_to(&v1, &[1, 1, 1, h as i64])?);
                }
                let refs: Vec<Input<'_>> = slots.iter().map(Input::Value).collect();
                op.onnx("Concat", &refs, &[("axis", Attribute::Int(1))])?
            }
        };
        let sx_4d = op.onnx("Unsqueeze", &[(&sx).into(), Input::Ints(&[1])], &[])?;
        let cur_4d = op.onnx("Unsqueeze", &[cur.into(), Input::Ints(&[1])], &[])?;
        let delta_lerp = op.add(&deltas, &lerp_5)?;
        let delta_sx = op.mul(&delta_lerp, &sx_4d)?;
        let mixed = op.add(&delta_sx, &cur_4d)?; // [B, 5, T, hidden]
        let mut parts = op.onnx_multi(
            "Split",
            5,
            &[(&mixed).into(), Input::Ints(&[1, 1, 1, 1, 1])],
            &[("axis", Attribute::Int(1))],
        )?;
        let squeeze1 = |op: &mut OpBuilder<'_>, v: Value| {
            op.onnx("Squeeze", &[(&v).into(), Input::Ints(&[1])], &[])
        };
        let xg = squeeze1(op, parts.pop().unwrap())?;
        let xr = squeeze1(op, parts.pop().unwrap())?;
        let xv = squeeze1(op, parts.pop().unwrap())?;
        let xk = squeeze1(op, parts.pop().unwrap())?;
        let xw = squeeze1(op, parts.pop().unwrap())?;

        let is_qrwkv = v6.first.is_none();
        let r = self.make_linear(&v6.receptance)?.forward(op, xr)?;
        let k = self.make_linear(&v6.key)?.forward(op, xk)?;
        let v = self.make_linear(&v6.value)?.forward(op, xv)?;
        let g_lin = self.make_linear(&v6.gate)?.forward(op, xg)?;
        let g = if is_qrwkv {
            op.unary("Sigmoid", &g_lin)?
        } else {
            Activation::Silu.forward(op, g_lin)?
        };

        // Optional GQA repeat for rwkv6qwen2 when kv_heads < heads
        let repeat_kv = |op: &mut OpBuilder<'_>, t: Value| -> Result<Value> {
            if v6.kv_heads == heads {
                return op.reshape_to(&t, &[0, 0, heads as i64, v6.head_size as i64]);
            }
            let mult = (heads / v6.kv_heads) as i64;
            let r5 = op.reshape_to(&t, &[0, 0, v6.kv_heads as i64, 1, v6.head_size as i64])?;
            let tiled = op.onnx(
                "Tile",
                &[(&r5).into(), Input::Ints(&[1, 1, 1, mult, 1])],
                &[],
            )?;
            op.reshape_to(&tiled, &[0, 0, heads as i64, v6.head_size as i64])
        };
        let mut k4 = repeat_kv(op, k)?;
        let v4 = repeat_kv(op, v)?;
        let r4 = op.reshape_to(&r, &[0, 0, heads as i64, v6.head_size as i64])?;

        // w = exp(-exp(decay + tanh(xw @ decay_w1^T) @ decay_w2^T))
        let dw1_lin = self.make_linear(&v6.decay_w1)?.forward(op, xw)?;
        let dw1 = op.unary("Tanh", &dw1_lin)?;
        let dw2 = self.make_linear(&v6.decay_w2)?.forward(op, dw1)?;
        let decay_bias = self.read_1d(op, &v6.decay)?;
        let w_pre = op.add(&dw2, &decay_bias)?;
        let w_exp1 = op.unary("Exp", &w_pre)?;
        let w_neg = op.unary("Neg", &w_exp1)?;
        let w = op.unary("Exp", &w_neg)?;
        let w4 = op.reshape_to(&w, &[0, 0, heads as i64, v6.head_size as i64])?;

        let (y4, wkv_out) = if let Some(first_key) = &v6.first {
            let bonus_raw = read_parameter(op, &self.param(first_key)?, DataType::Float32)?;
            let bonus = op.reshape_to(&bonus_raw, &[heads as i64, v6.head_size as i64])?;
            let mut outs = op.op_multi(
                Operator {
                    domain: ai_ggml::DOMAIN,
                    name: ai_ggml::RWKV_WKV6,
                    version: ai_ggml::VERSION,
                    outputs: 2,
                },
                &[
                    (&k4).into(),
                    (&v4).into(),
                    (&r4).into(),
                    (&bonus).into(),
                    (&w4).into(),
                    wkv_in.into(),
                ],
                &[],
            )?;
            let state = outs.pop().unwrap();
            let y = outs.pop().unwrap();
            (y, state)
        } else {
            // qrwkv: k = k * (1 - w), GatedLinearAttn(k, v, r, w, state, scale = head_size^-0.5)
            let kw = op.mul(&k4, &w4)?;
            k4 = op.sub(&k4, &kw)?;
            let scale = (v6.head_size as f32).powf(-0.5);
            let mut outs = op.op_multi(
                Operator {
                    domain: ai_ggml::DOMAIN,
                    name: ai_ggml::GATED_LINEAR_ATTN,
                    version: ai_ggml::VERSION,
                    outputs: 2,
                },
                &[
                    (&k4).into(),
                    (&v4).into(),
                    (&r4).into(),
                    (&w4).into(),
                    wkv_in.into(),
                ],
                &[("scale", Attribute::Float(scale))],
            )?;
            let state = outs.pop().unwrap();
            let y = outs.pop().unwrap();
            (y, state)
        };

        let mut y = op.reshape_to(&y4, &[0, 0, h as i64])?;
        if let Some((ln_w, ln_b)) = &v6.ln {
            y = self.apply_group_norm(op, y, heads, v6.head_size, ln_w, ln_b)?;
        }
        let gated = op.mul(&y, &g)?;
        let out = self.make_linear(&v6.output)?.forward(op, gated)?;
        Ok((out, wkv_out))
    }

    fn build_v7_time_mix(
        &self,
        op: &mut OpBuilder<'_>,
        v7: &Rwkv7TimeMix,
        cur: &Value,
        x_prev: &Value,
        wkv_in: &Value,
        v_first: Option<&Value>,
    ) -> Result<(Value, Value, Option<Value>)> {
        let h = self.def.hidden;
        let heads = h / v7.head_size;
        let has_gating = v7.g1.is_some() && v7.g2.is_some();
        let slots = if has_gating { 6i64 } else { 5i64 };

        let sx = op.sub(x_prev, cur)?;
        let lerp_raw = read_parameter(op, &self.param(&v7.lerp_fused)?, DataType::Float32)?;
        let lerp = op.reshape_to(&lerp_raw, &[1, slots, 1, h as i64])?;
        let sx_4d = op.onnx("Unsqueeze", &[(&sx).into(), Input::Ints(&[1])], &[])?;
        let cur_4d = op.onnx("Unsqueeze", &[cur.into(), Input::Ints(&[1])], &[])?;
        let sx_lerp = op.mul(&sx_4d, &lerp)?;
        let mixed = op.add(&sx_lerp, &cur_4d)?;
        let split_sizes: Vec<i64> = vec![1; slots as usize];
        let mut parts = op.onnx_multi(
            "Split",
            slots as usize,
            &[(&mixed).into(), Input::Ints(&split_sizes)],
            &[("axis", Attribute::Int(1))],
        )?;
        let squeeze1 = |op: &mut OpBuilder<'_>, v: Value| {
            op.onnx("Squeeze", &[(&v).into(), Input::Ints(&[1])], &[])
        };
        let xg = if has_gating {
            Some(squeeze1(op, parts.pop().unwrap())?)
        } else {
            None
        };
        let xa = squeeze1(op, parts.pop().unwrap())?;
        let xv = squeeze1(op, parts.pop().unwrap())?;
        let xk = squeeze1(op, parts.pop().unwrap())?;
        let xw = squeeze1(op, parts.pop().unwrap())?;
        let xr = squeeze1(op, parts.pop().unwrap())?;

        let r = self.make_linear(&v7.receptance)?.forward(op, xr)?;
        let w1_out = self.make_linear(&v7.w1)?.forward(op, xw)?;
        let w1_tanh = op.unary("Tanh", &w1_out)?;
        let w_lora = self.make_linear(&v7.w2)?.forward(op, w1_tanh)?;
        let w0 = self.read_1d(op, &v7.w0)?;
        let w_sum = op.add(&w_lora, &w0)?;
        let w_sig = op.unary("Sigmoid", &w_sum)?;
        let w_scaled = op.onnx("Mul", &[(&w_sig).into(), Input::F32(-0.606_531)], &[])?;
        let w = op.unary("Exp", &w_scaled)?;

        let mut k = self.make_linear(&v7.key)?.forward(op, xk)?;
        let mut v = self.make_linear(&v7.value)?.forward(op, xv.clone())?;
        let next_v_first = if let Some(vf) = v_first {
            if let (Some(v0_key), Some(v1_w), Some(v2_w)) = (&v7.v0, &v7.v1, &v7.v2) {
                let v1_out = self.make_linear(v1_w)?.forward(op, xv)?;
                let v_lora = self.make_linear(v2_w)?.forward(op, v1_out)?;
                let v0 = self.read_1d(op, v0_key)?;
                let v_sum = op.add(&v_lora, &v0)?;
                let gate = op.unary("Sigmoid", &v_sum)?;
                let v_diff = op.sub(vf, &v)?;
                let v_delta = op.mul(&v_diff, &gate)?;
                v = op.add(&v, &v_delta)?;
            }
            Some(vf.clone())
        } else {
            Some(v.clone())
        };

        let g = if let (Some(g1_w), Some(g2_w), Some(xg_val)) = (&v7.g1, &v7.g2, xg) {
            let g1_lin = self.make_linear(g1_w)?.forward(op, xg_val)?;
            let g1 = op.unary("Sigmoid", &g1_lin)?;
            Some(self.make_linear(g2_w)?.forward(op, g1)?)
        } else {
            None
        };

        let a1_out = self.make_linear(&v7.a1)?.forward(op, xa)?;
        let a_lora = self.make_linear(&v7.a2)?.forward(op, a1_out)?;
        let a0 = self.read_1d(op, &v7.a0)?;
        let a_sum = op.add(&a_lora, &a0)?;
        let a = op.unary("Sigmoid", &a_sum)?;

        // kk = l2_norm_per_head(k * k_k, eps = 1e-12): clamp norm with Max(sqrt(sum), eps) per ggml_l2_norm.
        let k_k = self.read_1d(op, &v7.k_k)?;
        let k_kk = op.mul(&k, &k_k)?;
        let kk_raw = op.reshape_to(&k_kk, &[0, 0, heads as i64, v7.head_size as i64])?;
        let kk_sq = op.mul(&kk_raw, &kk_raw)?;
        let kk_sum = op.onnx(
            "ReduceSum",
            &[(&kk_sq).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let kk_sqrt = op.unary("Sqrt", &kk_sum)?;
        let kk_norm = op.onnx("Max", &[(&kk_sqrt).into(), Input::F32(1e-12)], &[])?;
        let kk4 = op.div(&kk_raw, &kk_norm)?;

        // k = k + (a * k * k_a - k * k_a)
        let k_a = self.read_1d(op, &v7.k_a)?;
        let ka = op.mul(&k, &k_a)?;
        let a_ka = op.mul(&a, &ka)?;
        let k_delta = op.sub(&a_ka, &ka)?;
        k = op.add(&k, &k_delta)?;

        let r4 = op.reshape_to(&r, &[0, 0, heads as i64, v7.head_size as i64])?;
        let w4 = op.reshape_to(&w, &[0, 0, heads as i64, v7.head_size as i64])?;
        let k4 = op.reshape_to(&k, &[0, 0, heads as i64, v7.head_size as i64])?;
        let v4 = op.reshape_to(&v, &[0, 0, heads as i64, v7.head_size as i64])?;
        let a4 = op.reshape_to(&a, &[0, 0, heads as i64, v7.head_size as i64])?;

        let neg_kk4 = op.unary("Neg", &kk4)?;
        let kka4 = op.mul(&kk4, &a4)?;

        let mut outs = op.op_multi(
            Operator {
                domain: ai_ggml::DOMAIN,
                name: ai_ggml::RWKV_WKV7,
                version: ai_ggml::VERSION,
                outputs: 2,
            },
            &[
                (&r4).into(),
                (&w4).into(),
                (&k4).into(),
                (&v4).into(),
                (&neg_kk4).into(),
                (&kka4).into(),
                wkv_in.into(),
            ],
            &[],
        )?;
        let wkv_out = outs.pop().unwrap();
        let y4 = outs.pop().unwrap();

        let mut y = op.reshape_to(&y4, &[0, 0, h as i64])?;
        if let Some((ln_w, ln_b)) = &v7.ln {
            y = self.apply_group_norm(op, y, heads, v7.head_size, ln_w, ln_b)?;
        }

        // rk residual: v * sum_d(k * r * r_k)
        let r_k_raw = read_parameter(op, &self.param(&v7.r_k)?, DataType::Float32)?;
        let r_k = op.reshape_to(&r_k_raw, &[1, 1, heads as i64, v7.head_size as i64])?;
        let kr0 = op.mul(&k4, &r4)?;
        let kr = op.mul(&kr0, &r_k)?;
        let rk = op.onnx(
            "ReduceSum",
            &[(&kr).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let v_rk = op.mul(&v4, &rk)?;
        let rk_v = op.reshape_to(&v_rk, &[0, 0, h as i64])?;
        y = op.add(&y, &rk_v)?;

        if let Some(g_val) = g {
            y = op.mul(&y, &g_val)?;
        }
        let out = self.make_linear(&v7.output)?.forward(op, y)?;
        Ok((out, wkv_out, next_v_first))
    }

    fn build_channel_mix(
        &self,
        op: &mut OpBuilder<'_>,
        cm: &RwkvChannelMix,
        cur: &Value,
        x_prev: Option<&Value>,
    ) -> Result<Value> {
        match cm {
            RwkvChannelMix::V6 {
                lerp_k,
                lerp_r,
                key,
                value,
                receptance,
            } => {
                let prev = x_prev.ok_or_else(|| bad("rwkv6 channel_mix requires x_prev"))?;
                let sx = op.sub(prev, cur)?;
                let lk = self.read_1d(op, lerp_k)?;
                let lr = self.read_1d(op, lerp_r)?;
                let sx_lk = op.mul(&sx, &lk)?;
                let xk = op.add(&sx_lk, cur)?;
                let sx_lr = op.mul(&sx, &lr)?;
                let xr = op.add(&sx_lr, cur)?;
                let r_lin = self.make_linear(receptance)?.forward(op, xr)?;
                let r = op.unary("Sigmoid", &r_lin)?;
                let k_lin = self.make_linear(key)?.forward(op, xk)?;
                let k = Activation::ReluSquared.forward(op, k_lin)?;
                let v = self.make_linear(value)?.forward(op, k)?;
                op.mul(&r, &v)
            }
            RwkvChannelMix::V7 { lerp_k, key, value } => {
                let prev = x_prev.ok_or_else(|| bad("rwkv7 channel_mix requires x_prev"))?;
                let sx = op.sub(prev, cur)?;
                let lk = self.read_1d(op, lerp_k)?;
                let sx_lk = op.mul(&sx, &lk)?;
                let xk = op.add(&sx_lk, cur)?;
                let k_lin = self.make_linear(key)?.forward(op, xk)?;
                let k = Activation::ReluSquared.forward(op, k_lin)?;
                self.make_linear(value)?.forward(op, k)
            }
            RwkvChannelMix::SwiGlu { gate, up, down } => {
                let g_lin = self.make_linear(gate)?.forward(op, cur.clone())?;
                let g = Activation::Silu.forward(op, g_lin)?;
                let u = self.make_linear(up)?.forward(op, cur.clone())?;
                let gu = op.mul(&g, &u)?;
                self.make_linear(down)?.forward(op, gu)
            }
        }
    }
}
