//! NemoChonk hybrid causal graph: fixed wide residual streams, grouped delta
//! products, sparse MQA and separate routed/shared expert paths.
use super::{
    decoder::{BuiltModel, TaskOptions},
    state_ports::{PortMode, group, port},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Operator, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{
        self, ExpertActivation, ExpertGateUp, ExpertLinear, ExpertWeightPlacement, LayerNorm,
        Linear, RmsNorm, RoutedMlp, RouterScore, Routing, SelectedNormalization,
    },
};
use nxrt_ir::{Attribute, DataType, TensorData, ai_ggml};
use nxrt_metadata::{
    DecoderAbi, DecoderStatePort, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing,
    StatePortRole, StateUpdate,
};
use std::collections::BTreeMap;

fn bad(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("NemoChonk: {detail}"))
}
const RELU_TANH_LIMIT: f32 = 16.0;

#[derive(Clone, Debug)]
pub(crate) struct Norm {
    pub scale: String,
    pub bias: Option<String>,
}
#[derive(Clone, Debug)]
pub(crate) struct Stream {
    pub read: String,
    pub write: String,
    pub mix: String,
}
#[derive(Clone, Debug)]
pub(crate) struct Gdp {
    pub q: LinearWeights,
    pub k: LinearWeights,
    pub v: LinearWeights,
    pub gate: LinearWeights,
    pub output: LinearWeights,
    pub conv: String,
    pub alpha: LinearWeights,
    pub beta: LinearWeights,
    pub dt: String,
    pub a: String,
    pub norm: String,
}
#[derive(Clone, Debug)]
pub(crate) struct Mqa {
    pub q: LinearWeights,
    pub k: LinearWeights,
    pub v: LinearWeights,
    pub output: LinearWeights,
    pub idx_q: LinearWeights,
    pub idx_k: LinearWeights,
    pub idx_w: LinearWeights,
    pub q_norm: Norm,
    pub k_norm: Norm,
}
#[derive(Clone, Debug)]
pub(crate) enum Mixer {
    Gdp(Gdp),
    Mqa(Mqa),
}
#[derive(Clone, Debug)]
pub(crate) enum FfnKind {
    Dense {
        up: LinearWeights,
        down: LinearWeights,
    },
    Moe {
        block: Box<MoeFfn>,
        shortcut: String,
    },
}
#[derive(Clone, Debug)]
pub(crate) struct MoeFfn {
    pub pre: Norm,
    pub routed: Norm,
    pub router: LinearWeights,
    pub selection_bias: String,
    pub latent_down: LinearWeights,
    pub latent_up: LinearWeights,
    pub up: String,
    pub down: String,
    pub shared_up: LinearWeights,
    pub shared_down: LinearWeights,
}
#[derive(Clone, Debug)]
pub(crate) struct Ffn {
    pub norm: Norm,
    pub stream: Stream,
    pub kind: FfnKind,
}
#[derive(Clone, Debug)]
pub(crate) struct Layer {
    pub attn_norm: Norm,
    pub attn_stream: Stream,
    pub mixer: Mixer,
    pub ffn: Option<Ffn>,
}
#[derive(Clone, Debug)]
pub(crate) struct MtpBlock {
    pub embed_norm: Norm,
    pub hidden_norm: Norm,
    pub projection: LinearWeights,
    pub attn_norm: Norm,
    pub mixer: Mqa,
    pub ffn_norm: Norm,
    pub moe: MoeFfn,
    pub output_norm: Norm,
}

#[derive(Clone, Debug)]
pub(crate) enum Topology {
    Trunk {
        output_norm: Norm,
        head: String,
        layers: Vec<Layer>,
    },
    Draft(Box<MtpBlock>),
}

#[derive(Clone, Debug)]
pub(crate) struct Definition {
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub epsilon: f32,
    pub idx_epsilon: f32,
    pub lanes: usize,
    pub groups: usize,
    pub state: usize,
    pub inner: usize,
    pub conv: usize,
    pub steps: usize,
    pub decay_min: Option<f32>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    pub attn_heads: usize,
    pub attn_dim: usize,
    pub selected: usize,
    pub moe_scale: f32,
    pub moe_norm: bool,
    pub bias_logit: bool,
    pub embedding: String,
    pub output: String,
    pub topology: Topology,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub(crate) struct NemoChonk {
    def: Definition,
}

enum LayerPast {
    Gdp {
        conv: Value,
        delta: Value,
    },
    Mqa {
        key: Value,
        value: Value,
        indexer: Option<Value>,
    },
}

impl NemoChonk {
    pub(crate) fn new(def: Definition) -> Result<Self> {
        if def.hidden == 0
            || def.context == 0
            || matches!(&def.topology, Topology::Trunk { layers, .. } if layers.is_empty())
        {
            return Err(bad(
                "requires positive hidden/context and at least one original layer",
            ));
        }
        Ok(Self { def })
    }

    pub(crate) fn source_context(&self) -> usize {
        self.def.context
    }

    fn param(&self, key: &str) -> Result<Parameter> {
        self.def
            .tensors
            .get(key)
            .cloned()
            .map(Parameter::new)
            .ok_or_else(|| bad(format!("missing required source tensor {key:?}")))
    }

    fn linear(&self, w: &LinearWeights) -> Result<Linear> {
        Linear::new(
            self.param(&w.weight)?,
            w.bias.as_deref().map(|k| self.param(k)).transpose()?,
            DataType::Float32,
        )
    }

    fn norm(&self, op: &mut OpBuilder<'_>, n: &Norm, x: Value, epsilon: f32) -> Result<Value> {
        if n.bias.is_some() {
            LayerNorm::new(
                self.param(&n.scale)?,
                n.bias.as_deref().map(|k| self.param(k)).transpose()?,
                epsilon,
                DataType::Float32,
            )?
            .forward(op, x)
        } else {
            RmsNorm::new(self.param(&n.scale)?, epsilon, DataType::Float32)?.forward(op, x)
        }
    }

    fn read(&self, op: &mut OpBuilder<'_>, streams: &Value, weight: &str) -> Result<Value> {
        let raw = nn::read_parameter(op, &self.param(weight)?, DataType::Float32)?;
        let w = op.reshape_to(&raw, &[self.def.lanes as i64, 1])?;
        let flat = op.reshape_to(streams, &[-1, self.def.lanes as i64])?;
        let dot = op.matmul(&flat, &w)?;
        op.reshape_to(&dot, &[1, -1, self.def.hidden as i64])
    }

    fn write(
        &self,
        op: &mut OpBuilder<'_>,
        streams: &Value,
        spec: &Stream,
        x: &Value,
    ) -> Result<Value> {
        let mix = nn::read_parameter(op, &self.param(&spec.mix)?, DataType::Float32)?;
        let mix = op.reshape_to(&mix, &[self.def.lanes as i64, self.def.lanes as i64])?;
        let mt = op.transpose(&mix, &[1, 0])?;
        let flat = op.reshape_to(streams, &[-1, self.def.lanes as i64])?;
        let mixed = op.matmul(&flat, &mt)?;
        let w = nn::read_parameter(op, &self.param(&spec.write)?, DataType::Float32)?;
        let w = op.reshape_to(&w, &[1, self.def.lanes as i64])?;
        let flat_x = op.reshape_to(x, &[-1, 1])?;
        let update = op.matmul(&flat_x, &w)?;
        let sum = op.add(&mixed, &update)?;
        op.reshape_to(&sum, &[-1, self.def.hidden as i64, self.def.lanes as i64])
    }

    fn causal(&self, op: &mut OpBuilder<'_>, past: &Value, present: &Value) -> Result<Value> {
        let p = op.shape(past)?;
        let k = op.shape(present)?;
        let slice = |op: &mut OpBuilder<'_>, s: &Value| -> Result<Value> {
            let v = op.onnx(
                "Slice",
                &[
                    Input::Value(s),
                    Input::Ints(&[2]),
                    Input::Ints(&[3]),
                    Input::Ints(&[0]),
                ],
                &[],
            )?;
            op.onnx("Squeeze", &[Input::Value(&v), Input::Ints(&[0])], &[])
        };
        let start = slice(op, &p)?;
        let end = slice(op, &k)?;
        let q = op.onnx(
            "Range",
            &[Input::Value(&start), Input::Value(&end), Input::I64(1)],
            &[],
        )?;
        let k = op.onnx(
            "Range",
            &[Input::I64(0), Input::Value(&end), Input::I64(1)],
            &[],
        )?;
        let q = op.onnx("Unsqueeze", &[Input::Value(&q), Input::Ints(&[0, 2])], &[])?;
        let k = op.onnx("Unsqueeze", &[Input::Value(&k), Input::Ints(&[0, 1])], &[])?;
        let keep = op.onnx("LessOrEqual", &[Input::Value(&k), Input::Value(&q)], &[])?;
        op.onnx(
            "Where",
            &[
                Input::Value(&keep),
                Input::F32(0.0),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )
    }

    fn sparse(
        &self,
        op: &mut OpBuilder<'_>,
        m: &Mqa,
        x: &Value,
        past: &Value,
        causal: &Value,
    ) -> Result<(Value, Value)> {
        let q = self.norm(op, &m.q_norm, x.clone(), self.def.idx_epsilon)?;
        let q = self.linear(&m.idx_q)?.forward(op, q)?;
        let q = op.reshape_to(
            &q,
            &[1, -1, self.def.idx_heads as i64, self.def.idx_dim as i64],
        )?;
        let k = self.linear(&m.idx_k)?.forward(op, x.clone())?;
        let k = self.norm(op, &m.k_norm, k, self.def.idx_epsilon)?;
        let k = op.reshape_to(&k, &[1, -1, self.def.idx_dim as i64])?;
        let present = op.onnx(
            "Concat",
            &[Input::Value(past), Input::Value(&k)],
            &[("axis", Attribute::Int(1))],
        )?;
        let w = self.linear(&m.idx_w)?.forward(op, x.clone())?;
        let w = op.onnx(
            "Mul",
            &[
                Input::Value(&w),
                Input::F32(1.0 / ((self.def.idx_dim * self.def.idx_heads) as f32).sqrt()),
            ],
            &[],
        )?;
        let scores = op.op(
            Operator {
                domain: ai_ggml::DOMAIN,
                name: ai_ggml::LIGHTNING_INDEXER,
                version: ai_ggml::VERSION,
                outputs: 1,
            },
            &[
                Input::Value(&q),
                Input::Value(&present),
                Input::Value(&w),
                Input::Value(causal),
            ],
            &[],
        )?;
        let s = op.shape(&scores)?;
        let kv = op.onnx(
            "Slice",
            &[
                Input::Value(&s),
                Input::Ints(&[2]),
                Input::Ints(&[3]),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let count = op.onnx(
            "Min",
            &[Input::Value(&kv), Input::Ints(&[self.def.top_k as i64])],
            &[],
        )?;
        let top = op.onnx_multi(
            "TopK",
            2,
            &[Input::Value(&scores), Input::Value(&count)],
            &[
                ("axis", Attribute::Int(-1)),
                ("largest", Attribute::Int(1)),
                ("sorted", Attribute::Int(1)),
            ],
        )?;
        let picks = &top[1];
        let zero = op.onnx(
            "ConstantOfShape",
            &[Input::Value(&s)],
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    0.0f32.to_le_bytes().to_vec(),
                )),
            )],
        )?;
        let ps = op.shape(picks)?;
        let one = op.onnx(
            "ConstantOfShape",
            &[Input::Value(&ps)],
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                )),
            )],
        )?;
        let scatter = op.onnx(
            "ScatterElements",
            &[Input::Value(&zero), Input::Value(picks), Input::Value(&one)],
            &[("axis", Attribute::Int(-1))],
        )?;
        let keep = op.onnx("Greater", &[Input::Value(&scatter), Input::F32(0.5)], &[])?;
        let mask = op.onnx(
            "Where",
            &[
                Input::Value(&keep),
                Input::Value(causal),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )?;
        let mask = op.onnx("Unsqueeze", &[Input::Value(&mask), Input::Ints(&[1])], &[])?;
        Ok((mask, present))
    }

    fn mqa(
        &self,
        op: &mut OpBuilder<'_>,
        m: &Mqa,
        x: &Value,
        past_k: &Value,
        past_v: &Value,
        past_idx: Option<&Value>,
    ) -> Result<(Value, Value, Value, Option<Value>)> {
        let h = self.def.attn_heads as i64;
        let d = self.def.attn_dim as i64;
        let split = |op: &mut OpBuilder<'_>, w: &LinearWeights, heads: i64| -> Result<Value> {
            let lin = self.linear(w)?.forward(op, x.clone())?;
            let v = op.reshape_to(&lin, &[1, -1, heads, d])?;
            op.transpose(&v, &[0, 2, 1, 3])
        };
        let q = split(op, &m.q, h)?;
        let k = split(op, &m.k, 1)?;
        let v = split(op, &m.v, 1)?;
        let present_k = op.onnx(
            "Concat",
            &[Input::Value(past_k), Input::Value(&k)],
            &[("axis", Attribute::Int(2))],
        )?;
        let present_v = op.onnx(
            "Concat",
            &[Input::Value(past_v), Input::Value(&v)],
            &[("axis", Attribute::Int(2))],
        )?;
        let causal = self.causal(op, past_k, &present_k)?;
        let (mask, idx) = if let Some(past_idx) = past_idx {
            let (mask, idx) = self.sparse(op, m, x, past_idx, &causal)?;
            (mask, Some(idx))
        } else {
            (
                op.onnx("Unsqueeze", &[(&causal).into(), Input::Ints(&[1])], &[])?,
                None,
            )
        };
        let ctx = op.onnx(
            "Attention",
            &[
                Input::Value(&q),
                Input::Value(&present_k),
                Input::Value(&present_v),
                Input::Value(&mask),
            ],
            &[
                ("is_causal", Attribute::Int(0)),
                ("scale", Attribute::Float(1.0 / (d as f32).sqrt())),
            ],
        )?;
        let ctx = op.transpose(&ctx, &[0, 2, 1, 3])?;
        let ctx = op.reshape_to(&ctx, &[1, -1, h * d])?;
        let out = self.linear(&m.output)?.forward(op, ctx)?;
        Ok((out, present_k, present_v, idx))
    }

    fn gdp(
        &self,
        op: &mut OpBuilder<'_>,
        m: &Gdp,
        x: &Value,
        past_conv: &Value,
        past_state: &Value,
    ) -> Result<(Value, Value, Value)> {
        let h = self.def.groups as i64;
        let d = self.def.state as i64;
        let v = (self.def.inner / self.def.groups) as i64;
        let r = self.def.steps as i64;
        let channels = h * (d + r * (d + v));
        let q = self.linear(&m.q)?.forward(op, x.clone())?;
        let k = self.linear(&m.k)?.forward(op, x.clone())?;
        let val = self.linear(&m.v)?.forward(op, x.clone())?;
        let qkv = op.onnx(
            "Concat",
            &[Input::Value(&q), Input::Value(&k), Input::Value(&val)],
            &[("axis", Attribute::Int(2))],
        )?;
        let qkv = op.transpose(&qkv, &[0, 2, 1])?;
        let conv = nn::read_parameter(op, &self.param(&m.conv)?, DataType::Float32)?;
        let conv = op.reshape_to(&conv, &[channels, 1, self.def.conv as i64])?;
        let conv_out = op.onnx_multi(
            "CausalConvWithState",
            2,
            &[
                Input::Value(&qkv),
                Input::Value(&conv),
                Input::Missing,
                Input::Value(past_conv),
            ],
            &[("activation", Attribute::String(b"silu".to_vec()))],
        )?;
        let mixed = op.transpose(&conv_out[0], &[0, 2, 1])?;
        let part = |op: &mut OpBuilder<'_>, start: i64, width: i64| -> Result<Value> {
            op.onnx(
                "Slice",
                &[
                    Input::Value(&mixed),
                    Input::Ints(&[start]),
                    Input::Ints(&[start + width]),
                    Input::Ints(&[2]),
                ],
                &[],
            )
        };
        let q = part(op, 0, h * d)?;
        let k = part(op, h * d, h * d * r)?;
        let val = part(op, h * d * (1 + r), h * v * r)?;
        let q = op.reshape_to(&q, &[1, -1, h, d])?;
        let k = op.reshape_to(&k, &[1, -1, r, h, d])?;
        let val = op.reshape_to(&val, &[1, -1, r, h, v])?;
        let b = self.linear(&m.beta)?.forward(op, x.clone())?;
        let b = op.unary("Sigmoid", &b)?;
        let b = op.reshape_to(&b, &[1, -1, r, h])?;
        let g = self.linear(&m.alpha)?.forward(op, x.clone())?;
        let dt = nn::read_parameter(op, &self.param(&m.dt)?, DataType::Float32)?;
        let dt = op.reshape_to(&dt, &[1, 1, h])?;
        let g = op.add(&g, &dt)?;
        let g = op.unary("Softplus", &g)?;
        let a = nn::read_parameter(op, &self.param(&m.a)?, DataType::Float32)?;
        let a = op.reshape_to(&a, &[1, 1, h])?;
        let mut g = op.mul(&g, &a)?;
        if let Some(min) = self.def.decay_min {
            g = op.onnx(
                "Clip",
                &[Input::Value(&g), Input::F32(min), Input::F32(0.0)],
                &[],
            )?;
        }
        // Decay precedes the first delta update, but only the last update
        // reads out the state. Fold the substeps into the ONNX sequence axis.
        let q = op.onnx("Unsqueeze", &[Input::Value(&q), Input::Ints(&[2])], &[])?;
        let q = op.onnx(
            "Pad",
            &[
                Input::Value(&q),
                Input::Ints(&[0, 0, r - 1, 0, 0, 0, 0, 0, 0, 0]),
            ],
            &[],
        )?;
        let q = op.reshape_to(&q, &[1, -1, h * d])?;
        let k = op.reshape_to(&k, &[1, -1, h * d])?;
        // GGML pads V for its square state kernel; the extra columns start
        // at zero and remain zero. ONNX can carry the actual rectangular state.
        let val = op.reshape_to(&val, &[1, -1, h * v])?;
        let b = op.reshape_to(&b, &[1, -1, h])?;
        let g = op.onnx("Unsqueeze", &[Input::Value(&g), Input::Ints(&[2])], &[])?;
        let g = op.onnx(
            "Pad",
            &[Input::Value(&g), Input::Ints(&[0, 0, 0, 0, 0, 0, r - 1, 0])],
            &[],
        )?;
        let g = op.reshape_to(&g, &[1, -1, h])?;
        let core = nn::GatedDeltaCore::new(nn::GatedDeltaConfig {
            key_heads: self.def.groups,
            value_heads: self.def.groups,
            key_width: self.def.state,
            value_width: self.def.inner / self.def.groups,
            l2_epsilon: 1e-6,
            query_scale: 1.0 / (d as f32).sqrt(),
            trajectory: false,
        })?;
        let out = core.forward(
            op,
            nn::GatedDeltaInputs {
                query: q,
                key: k,
                value: val,
                log_decay: g,
                beta: b,
                past: Some(past_state.clone()),
            },
        )?;
        let y = op.reshape_to(&out.output, &[1, -1, r, h, v])?;
        let y = op.onnx(
            "Gather",
            &[Input::Value(&y), Input::I64(r - 1)],
            &[("axis", Attribute::Int(2))],
        )?;
        let y = op.reshape_to(&y, &[1, -1, h * v])?;
        let gate = self.linear(&m.gate)?.forward(op, x.clone())?;
        let gate = op.unary("Swish", &gate)?;
        let y = op.mul(&y, &gate)?;
        let y = op.reshape_to(&y, &[1, -1, h, v])?;
        let ones = op.onnx(
            "ConstantOfShape",
            &[Input::Ints(&[v])],
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                )),
            )],
        )?;
        let y = op.onnx(
            "RMSNormalization",
            &[Input::Value(&y), Input::Value(&ones)],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(self.def.epsilon)),
            ],
        )?;
        let y = op.reshape_to(&y, &[1, -1, h * v])?;
        let scale = nn::read_parameter(op, &self.param(&m.norm)?, DataType::Float32)?;
        let scale = op.reshape_to(&scale, &[h * v])?;
        let y = op.mul(&y, &scale)?;
        let y = self.linear(&m.output)?.forward(op, y)?;
        Ok((y, conv_out[1].clone(), out.present))
    }

    fn ffn(
        &self,
        op: &mut OpBuilder<'_>,
        f: &Ffn,
        x: Value,
        shortcut: Option<Value>,
    ) -> Result<Value> {
        match &f.kind {
            FfnKind::Dense { up, down } => {
                let x = self.linear(up)?.forward(op, x)?;
                let x = nn::tanh_bounded_relu_squared(op, x, RELU_TANH_LIMIT)?;
                self.linear(down)?.forward(op, x)
            }
            FfnKind::Moe { block, .. } => self.moe(
                op,
                block,
                x,
                shortcut.ok_or_else(|| bad("MoE missing separate wide-residual shortcut"))?,
            ),
        }
    }

    fn moe(
        &self,
        op: &mut OpBuilder<'_>,
        block: &MoeFfn,
        x: Value,
        shortcut: Value,
    ) -> Result<Value> {
        let MoeFfn {
            pre,
            routed,
            router,
            selection_bias,
            latent_down,
            latent_up,
            up,
            down,
            shared_up,
            shared_down,
        } = block;
        let shortcut = self.norm(op, pre, shortcut, self.def.epsilon)?;
        let routed_module = RoutedMlp::with_full_options(
            self.linear(router)?,
            ExpertGateUp::plain(ExpertLinear::new(self.param(up)?)?),
            ExpertLinear::new(self.param(down)?)?,
            ExpertActivation::PlainReluSquaredTanh {
                limit: RELU_TANH_LIMIT,
            },
            Routing {
                selected: self.def.selected,
                normalization: if self.def.moe_norm {
                    SelectedNormalization::Sum {
                        floor: 6.103_515_6e-5,
                    }
                } else {
                    SelectedNormalization::None
                },
                output_scale: self.def.moe_scale,
            },
            if self.def.bias_logit {
                RouterScore::SigmoidLogitBias
            } else {
                RouterScore::Sigmoid
            },
            Some(self.param(selection_bias)?),
            None,
            ExpertWeightPlacement::Output,
            Some(self.linear(latent_down)?),
            Some(self.linear(latent_up)?),
        )?
        .with_latent_output_norm(self.param(&routed.scale)?, self.def.epsilon)?;
        let routed = routed_module.forward_with_router_input(op, shortcut.clone(), shortcut)?;
        let shared = self.linear(shared_up)?.forward(op, x)?;
        let shared = nn::tanh_bounded_relu_squared(op, shared, RELU_TANH_LIMIT)?;
        let shared = self.linear(shared_down)?.forward(op, shared)?;
        op.add(&shared, &routed)
    }

    fn mqa_ports(
        &self,
        graph: &mut GraphBuilder,
        layer: usize,
        context: usize,
        kv: &mut Vec<DecoderStatePort>,
        indexer: &mut Vec<DecoderStatePort>,
    ) -> Result<LayerPast> {
        let append = |graph: &mut GraphBuilder, name, role| {
            port(
                graph,
                layer,
                name,
                &[1, 1, 0, self.def.attn_dim as i64],
                DataType::Float32,
                PortMode::Append { max: context, role },
            )
        };
        let (key, kp) = append(graph, "key", StatePortRole::Key)?;
        let (value, vp) = append(graph, "value", StatePortRole::Value)?;
        kv.extend([kp, vp]);
        // All causal keys are selected when the context fits in TopK.
        let indexer = if context > self.def.top_k {
            let (pi, pip) = port(
                graph,
                layer,
                "idx_k",
                &[1, 0, self.def.idx_dim as i64],
                DataType::Float32,
                PortMode::Bounded {
                    axis: 1,
                    name: "past_tokens",
                    max: context,
                },
            )?;
            indexer.push(pip);
            Some(pi)
        } else {
            None
        };
        Ok(LayerPast::Mqa {
            key,
            value,
            indexer,
        })
    }

    pub(crate) fn build(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices: Option<&str>,
        export_hidden: bool,
    ) -> Result<BuiltModel> {
        let Topology::Trunk {
            output_norm,
            head,
            layers,
        } = &self.def.topology
        else {
            return Err(bad("use the draft task to bind an MTP head to a target"));
        };
        let context = task.effective_context(self.def.context);
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let (emb, input_name) = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
                let e = graph.ops().with_scope("nemochonk/embed", |op| {
                    nn::read_parameter_rows(
                        op,
                        &self.param(&self.def.embedding)?,
                        &ids,
                        DataType::Float32,
                    )
                })?;
                (e, "input_ids")
            }
            SequenceInputKind::InputsEmbeds => {
                let e = graph.input(
                    "inputs_embeds",
                    DataType::Float32,
                    vec![1.into(), tokens, self.def.hidden.into()],
                )?;
                (e, "inputs_embeds")
            }
        };
        // Keep the canonical decoder port; NoPE uses cache extents, not these IDs.
        graph.input("position_ids", DataType::Int64, vec![1.into(), tokens])?;
        let logits_name = logits_indices.map(str::to_owned);
        let logits_indices = logits_indices
            .map(|name| {
                let rows = graph.symbol("logits_rows")?;
                graph.input(name, DataType::Int64, vec![rows])
            })
            .transpose()?;
        let mut streams = graph.ops().with_scope("nemochonk/wide_embedding", |op| {
            let e = op.reshape_to(&emb, &[-1, self.def.hidden as i64, 1])?;
            op.onnx(
                "Tile",
                &[
                    Input::Value(&e),
                    Input::Ints(&[1, 1, self.def.lanes as i64]),
                ],
                &[],
            )
        })?;
        let mut outputs = Vec::new();
        let mut kv = Vec::new();
        let mut indexer = Vec::new();
        let mut recurrent = Vec::new();
        for (i, layer) in layers.iter().enumerate() {
            let state = match &layer.mixer {
                Mixer::Gdp(_) => {
                    let channels = self.def.groups
                        * (self.def.state
                            + self.def.steps * (self.def.state + self.def.inner / self.def.groups));
                    let (pc, pcp) = port(
                        &mut graph,
                        i,
                        "gdp_conv",
                        &[1, channels as i64, (self.def.conv - 1) as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (ps, psp) = port(
                        &mut graph,
                        i,
                        "gdp_ssm",
                        &[
                            1,
                            self.def.groups as i64,
                            self.def.state as i64,
                            (self.def.inner / self.def.groups) as i64,
                        ],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    recurrent.extend([pcp, psp]);
                    LayerPast::Gdp {
                        conv: pc,
                        delta: ps,
                    }
                }
                Mixer::Mqa(_) => self.mqa_ports(&mut graph, i, context, &mut kv, &mut indexer)?,
            };
            let attn = graph
                .ops()
                .with_scope(format!("nemochonk/layers/{i}/attn_read"), |op| {
                    let x = self.read(op, &streams, &layer.attn_stream.read)?;
                    self.norm(op, &layer.attn_norm, x, self.def.epsilon)
                })?;
            let shortcut = if let Some(ffn) = &layer.ffn {
                if let FfnKind::Moe { shortcut, .. } = &ffn.kind {
                    Some(
                        graph
                            .ops()
                            .with_scope(format!("nemochonk/layers/{i}/moe_shortcut"), |op| {
                                self.read(op, &streams, shortcut)
                            })?,
                    )
                } else {
                    None
                }
            } else {
                None
            };
            let y = graph
                .ops()
                .with_scope(format!("nemochonk/layers/{i}/mixer"), |op| {
                    match (&layer.mixer, &state) {
                        (Mixer::Gdp(m), LayerPast::Gdp { conv, delta }) => {
                            let (y, nc, ns) = self.gdp(op, m, &attn, conv, delta)?;
                            outputs.push((format!("present_state.{i}.gdp_conv"), nc));
                            outputs.push((format!("present_state.{i}.gdp_ssm"), ns));
                            Ok(y)
                        }
                        (
                            Mixer::Mqa(m),
                            LayerPast::Mqa {
                                key,
                                value,
                                indexer,
                            },
                        ) => {
                            let (y, nk, nv, ni) =
                                self.mqa(op, m, &attn, key, value, indexer.as_ref())?;
                            outputs.push((format!("present.{i}.key"), nk));
                            outputs.push((format!("present.{i}.value"), nv));
                            if let Some(ni) = ni {
                                outputs.push((format!("present_state.{i}.idx_k"), ni));
                            }
                            Ok(y)
                        }
                        _ => Err(bad(format!("layer {i} mixer and state ports disagree"))),
                    }
                })?;
            streams = graph
                .ops()
                .with_scope(format!("nemochonk/layers/{i}/attn_write"), |op| {
                    self.write(op, &streams, &layer.attn_stream, &y)
                })?;
            if let Some(ffn) = &layer.ffn {
                let x = graph
                    .ops()
                    .with_scope(format!("nemochonk/layers/{i}/ffn_read"), |op| {
                        let x = self.read(op, &streams, &ffn.stream.read)?;
                        self.norm(op, &ffn.norm, x, self.def.epsilon)
                    })?;
                let y = graph
                    .ops()
                    .with_scope(format!("nemochonk/layers/{i}/ffn"), |op| {
                        self.ffn(op, ffn, x, shortcut)
                    })?;
                streams = graph
                    .ops()
                    .with_scope(format!("nemochonk/layers/{i}/ffn_write"), |op| {
                        self.write(op, &streams, &ffn.stream, &y)
                    })?;
            }
        }
        let final_hidden = graph.ops().with_scope("nemochonk/head", |op| {
            let x = self.read(op, &streams, head)?;
            self.norm(op, output_norm, x, self.def.epsilon)
        })?;
        let logits = self.project_logits(&mut graph, &final_hidden, logits_indices.as_ref())?;
        graph.output("logits", &logits)?;
        if export_hidden {
            graph.output("mtp_hidden_state", &final_hidden)?;
        }
        for (name, value) in outputs {
            graph.output(&name, &value)?;
        }
        let decoder = DecoderAbi {
            sequence_source: Some(task.sequence_source),
            token_input: (input_name == "input_ids").then(|| input_name.into()),
            inputs_embeds_input: (input_name == "inputs_embeds").then(|| input_name.into()),
            position_ids_input: Some("position_ids".into()),
            logits_indices_input: logits_name,
            logits_output: Some("logits".into()),
            hidden_output: export_hidden.then(|| "mtp_hidden_state".into()),
            ..DecoderAbi::default()
        };
        self.finish(graph, decoder, context, kv, indexer, recurrent)
    }

    fn project_logits(
        &self,
        graph: &mut GraphBuilder,
        hidden: &Value,
        indices: Option<&Value>,
    ) -> Result<Value> {
        graph.ops().with_scope("nemochonk/logits", |op| {
            let x = if let Some(idx) = indices {
                op.onnx(
                    "Gather",
                    &[Input::Value(hidden), Input::Value(idx)],
                    &[("axis", Attribute::Int(1))],
                )?
            } else {
                hidden.clone()
            };
            self.linear(&LinearWeights {
                weight: self.def.output.clone(),
                bias: None,
            })?
            .forward(op, x)
        })
    }

    pub(crate) fn build_mtp(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices: Option<&str>,
    ) -> Result<BuiltModel> {
        let Topology::Draft(block) = &self.def.topology else {
            return Err(bad(
                "supply the standalone MTP sidecar, not the target decoder",
            ));
        };
        let context = task.effective_context(self.def.context);
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
        let hidden = graph.input(
            "hidden_states",
            DataType::Float32,
            vec![1.into(), tokens, self.def.hidden.into()],
        )?;
        graph.input("position_ids", DataType::Int64, vec![1.into(), tokens])?;
        let logits_rows = logits_indices
            .map(|name| {
                let rows = graph.symbol("logits_rows")?;
                graph.input(name, DataType::Int64, vec![rows])
            })
            .transpose()?;
        let mut kv = Vec::new();
        let mut indexer = Vec::new();
        let LayerPast::Mqa {
            key,
            value,
            indexer: past_idx,
        } = self.mqa_ports(&mut graph, 0, context, &mut kv, &mut indexer)?
        else {
            return Err(bad("MTP block requires MQA state"));
        };
        let (final_hidden, nk, nv, ni) = graph.ops().with_scope("nemochonk/mtp", |op| {
            let x = nn::read_parameter_rows(
                op,
                &self.param(&self.def.embedding)?,
                &ids,
                DataType::Float32,
            )?;
            let x = self.norm(op, &block.embed_norm, x, self.def.epsilon)?;
            let h = self.norm(op, &block.hidden_norm, hidden, self.def.epsilon)?;
            let xh = op.onnx(
                "Concat",
                &[Input::Value(&x), Input::Value(&h)],
                &[("axis", Attribute::Int(-1))],
            )?;
            let x = self.linear(&block.projection)?.forward(op, xh)?;
            let a = self.norm(op, &block.attn_norm, x.clone(), self.def.epsilon)?;
            let (a, nk, nv, ni) =
                self.mqa(op, &block.mixer, &a, &key, &value, past_idx.as_ref())?;
            let residual = op.add(&x, &a)?;
            let f = self.norm(op, &block.ffn_norm, residual.clone(), self.def.epsilon)?;
            let f = self.moe(op, &block.moe, f, x)?;
            let x = op.add(&residual, &f)?;
            Ok((
                self.norm(op, &block.output_norm, x, self.def.epsilon)?,
                nk,
                nv,
                ni,
            ))
        })?;
        let logits = self.project_logits(&mut graph, &final_hidden, logits_rows.as_ref())?;
        graph.output("logits", &logits)?;
        graph.output("mtp_hidden_state", &final_hidden)?;
        graph.output("present.0.key", &nk)?;
        graph.output("present.0.value", &nv)?;
        if let Some(ni) = ni {
            graph.output("present_state.0.idx_k", &ni)?;
        }
        let decoder = DecoderAbi {
            sequence_source: Some(SequenceInputKind::TokenIds),
            token_input: Some("input_ids".into()),
            inputs_embeds_input: Some("hidden_states".into()),
            position_ids_input: Some("position_ids".into()),
            logits_indices_input: logits_indices.map(str::to_owned),
            logits_output: Some("logits".into()),
            hidden_output: Some("mtp_hidden_state".into()),
            ..DecoderAbi::default()
        };
        self.finish(graph, decoder, context, kv, indexer, Vec::new())
    }

    fn finish(
        &self,
        graph: GraphBuilder,
        mut decoder: DecoderAbi,
        context: usize,
        kv: Vec<DecoderStatePort>,
        indexer: Vec<DecoderStatePort>,
        recurrent: Vec<DecoderStatePort>,
    ) -> Result<BuiltModel> {
        let mut groups = Vec::new();
        if !kv.is_empty() {
            groups.push(group("kv_cache".into(), kv, true));
        }
        if !indexer.is_empty() {
            groups.push(group("dsa_indexer".into(), indexer, false));
        }
        if !recurrent.is_empty() {
            groups.push(group("recurrent".into(), recurrent, false));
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
        decoder.kv_layout =
            (!kv_inputs.is_empty()).then_some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh));
        decoder.kv_inputs = (!kv_inputs.is_empty()).then_some(kv_inputs);
        decoder.kv_outputs = (!kv_outputs.is_empty()).then_some(kv_outputs);
        decoder.state_pairs = (!pairs.is_empty()).then_some(pairs);
        decoder.state_groups = groups;
        decoder.aliasing = Some(StateAliasing::Forbidden);
        Ok(BuiltModel {
            graph: graph.finish()?,
            decoder,
            source_bindings: self.def.tensors.values().cloned().collect(),
            input_embedding: self.def.tensors[&self.def.embedding].clone(),
            input_vocab: self.def.input_vocab,
            output_vocab: self.def.output_vocab,
            max_sequence_length: context,
        })
    }
}
