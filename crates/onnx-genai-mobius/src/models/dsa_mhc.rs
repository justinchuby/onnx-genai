//! Shared builder for DeepSeek Sparse Attention (DSA), Manifold-Constrained
//! Hyper-Connections (mHC), and Kimi Delta Attention (KDA) experimental GGUF
//! models (`deepseek32`, `deepseek4`, `deepseek41`, `glm-dsa`, `glm5-next`,
//! `kimi-k3`, `kimi-k31`, `kimi-linear`, `mistral-large4`, `hy_v4`,
//! `hy_v4_flash`, `dots3note`, `xing4_0`, `raon1`, `bailingmoe3`, `metis16`,
//! `clef2`), emitting `ai.ggml::LightningIndexer`, `ai.ggml::Dsv4HcComb`,
//! `ai.ggml::Dsv4HcPre`, and `ai.ggml::Dsv4HcPost`.
use super::{
    decoder::{BuiltModel, TaskOptions},
    dense::{Rotary, RotaryLayout},
    state_ports::{PortMode, group, port},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Operator, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{
        Activation, ExpertActivation, ExpertGateUp, ExpertLinear, ExpertWeightPlacement, LayerNorm,
        Linear, Mamba2Mixer, Mamba2MixerConfig, Mamba2MixerInputs, Mamba2MixerWeights, RmsNorm,
        RoutedMlp, RouterScore, Routing, SelectedNormalization, read_parameter,
        read_parameter_rows,
    },
};
use onnx_genai_metadata::{
    DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing, StatePortRole,
    StateUpdate,
};
use onnx_runtime_ir::{Attribute, DataType, TensorData, ai_ggml};
use std::collections::BTreeMap;

fn bad(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("dsa/mhc decoder: {detail}"))
}

#[derive(Clone, Debug)]
pub struct HcSublayerSpec {
    pub fn_proj: LinearWeights,
    pub base: String,
    pub scale: String,
    pub epsilon: f32,
    pub sinkhorn_iters: usize,
}

#[derive(Clone, Debug)]
pub struct HcHeadSpec {
    pub fn_proj: LinearWeights,
    pub base: String,
    pub scale: String,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub struct DsaIndexerSpec {
    pub heads: usize,
    pub head_width: usize,
    pub top_k: usize,
    pub rope_width: usize,
    pub rope_base: f64,
    pub rope_scale: f32,
    pub yarn: Option<(usize, f32, f32, f32)>,
    pub q_proj: LinearWeights,
    /// When `true`, `q_proj` consumes normalized low-rank `q_a_norm`; when `false`, `x_norm`.
    pub q_from_q_a: bool,
    pub k_proj: LinearWeights,
    pub k_norm_weight: String,
    pub k_norm_bias: Option<String>,
    pub k_norm_is_rms: bool,
    pub proj: LinearWeights,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub enum MlaQSpec {
    Direct(LinearWeights),
    LowRank {
        a: LinearWeights,
        a_norm: String,
        b: LinearWeights,
    },
}

#[derive(Clone, Debug)]
pub enum MlaKvBSpec {
    Fused(LinearWeights),
    Split { k_b: String, v_b: String },
}

#[derive(Clone, Debug)]
pub struct DsaMlaSpec {
    pub heads: usize,
    pub kv_lora_rank: usize,
    pub nope_width: usize,
    pub rope_width: usize,
    pub value_width: usize,
    pub use_rope: bool,
    pub rope_base: f64,
    pub rope_scale: f32,
    pub rope_layout: RotaryLayout,
    pub yarn: Option<(usize, f32, f32, f32)>,
    pub attention_scale: f32,
    pub query: MlaQSpec,
    pub kv_a_mqa: LinearWeights,
    pub kv_a_norm: String,
    pub kv_b: MlaKvBSpec,
    pub output: LinearWeights,
    pub output_gate: Option<LinearWeights>,
    pub indexer: Option<DsaIndexerSpec>,
}

#[derive(Clone, Debug)]
pub enum GqaKvSource {
    Separate {
        key: LinearWeights,
        value: LinearWeights,
    },
    /// Shared/fused KV projection (`attn_kv.weight` in DeepSeek-V4 / V4.1).
    Fused(LinearWeights),
}

#[derive(Clone, Debug)]
pub enum GqaOutputProj {
    Direct(LinearWeights),
    /// Low-rank split output projection (`attn_output_a` -> `attn_output_b` in DeepSeek-V4).
    LowRank {
        a: LinearWeights,
        b: LinearWeights,
    },
}

#[derive(Clone, Debug)]
pub struct DsaGqaSpec {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub use_rope: bool,
    pub rope_width: usize,
    pub rope_base: f64,
    pub rope_scale: f32,
    pub rope_layout: RotaryLayout,
    pub attention_scale: f32,
    pub query: MlaQSpec,
    pub kv: GqaKvSource,
    pub q_norm: Option<String>,
    pub k_norm: Option<String>,
    pub output: GqaOutputProj,
    pub output_gate: Option<LinearWeights>,
    pub indexer: Option<DsaIndexerSpec>,
}

#[derive(Clone, Debug)]
pub struct KdaSpec {
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub q_conv: String,
    pub k_conv: String,
    pub v_conv: String,
    pub f_a: LinearWeights,
    pub f_b: Option<LinearWeights>,
    pub dt_bias: Option<String>,
    pub ssm_a: String,
    pub beta_proj: LinearWeights,
    pub g_a: LinearWeights,
    pub g_b: Option<LinearWeights>,
    pub norm: String,
    pub output: LinearWeights,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub struct DsaMamba2Spec {
    pub config: Mamba2MixerConfig,
    pub conv_kernel: usize,
    pub in_proj: LinearWeights,
    pub conv_weight: String,
    pub conv_bias: Option<String>,
    pub dt_bias: String,
    pub ssm_a: String,
    pub ssm_d: String,
    pub norm: String,
    pub out_proj: LinearWeights,
}

#[derive(Clone, Debug)]
pub enum DsaLayerMixer {
    Mla(Box<DsaMlaSpec>),
    Gqa(Box<DsaGqaSpec>),
    Kda(Box<KdaSpec>),
    Mamba2(Box<DsaMamba2Spec>),
}

#[derive(Clone, Debug)]
pub struct DsaMoeSpec {
    pub router: LinearWeights,
    pub selection_bias: Option<String>,
    pub gate_up_fused: Option<String>,
    pub gate_exps: Option<String>,
    pub up_exps: Option<String>,
    pub down_exps: String,
    pub selected: usize,
    pub score: RouterScore,
    pub normalize: bool,
    pub output_scale: f32,
    pub latent_down: Option<LinearWeights>,
    pub latent_up: Option<LinearWeights>,
    pub shared: Option<(LinearWeights, LinearWeights, LinearWeights)>,
}

#[derive(Clone, Debug)]
pub enum DsaLayerFfn {
    Dense {
        gate: LinearWeights,
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    Moe(Box<DsaMoeSpec>),
}

#[derive(Clone, Debug)]
pub struct DsaLayerDefinition {
    pub attn_norm: String,
    pub ffn_norm: String,
    pub hc_attn: Option<HcSublayerSpec>,
    pub hc_ffn: Option<HcSublayerSpec>,
    pub mixer: DsaLayerMixer,
    pub ffn: DsaLayerFfn,
}

#[derive(Clone, Debug)]
pub struct DsaMhcDefinition {
    pub arch: String,
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub epsilon: f32,
    pub hc_lanes: usize,
    pub hc_head: Option<HcHeadSpec>,
    pub embedding: String,
    pub output_norm: String,
    pub output: LinearWeights,
    pub layers: Vec<DsaLayerDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct DsaMhcDecoder {
    def: DsaMhcDefinition,
}

impl DsaMhcDecoder {
    pub fn new(def: DsaMhcDefinition) -> Result<Self> {
        if def.hidden == 0 || def.context == 0 || def.layers.is_empty() || def.hc_lanes == 0 {
            return Err(bad(
                "dsa/mhc decoder requires positive hidden width, context, hc_lanes, and at least one layer",
            ));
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
            .ok_or_else(|| bad(format!("missing required weight tensor {name:?}")))?
            .clone();
        Ok(Parameter::new(binding))
    }

    fn make_linear(&self, w: &LinearWeights) -> Result<Linear> {
        let weight = self.param(&w.weight)?;
        let bias = w.bias.as_deref().map(|b| self.param(b)).transpose()?;
        Linear::new(weight, bias, DataType::Float32)
    }

    fn rms_norm(&self, op: &mut OpBuilder<'_>, weight: &str, x: Value) -> Result<Value> {
        RmsNorm::new(self.param(weight)?, self.def.epsilon, DataType::Float32)?.forward(op, x)
    }

    fn unit_rms_norm_flat(
        &self,
        op: &mut OpBuilder<'_>,
        streams: &Value,
        lanes: usize,
    ) -> Result<Value> {
        let flat_width = lanes
            .checked_mul(self.def.hidden)
            .and_then(|n| i64::try_from(n).ok())
            .ok_or_else(|| bad("hyper-connection flattened stream width overflows INT64"))?;
        let flat = op.reshape_to(streams, &[-1, flat_width])?;
        // Emit unit-scale vector via ConstantOfShape so no large host vector is allocated.
        let ones_v = op.onnx(
            "ConstantOfShape",
            &[Input::Ints(&[flat_width])],
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                )),
            )],
        )?;
        op.onnx(
            "RMSNormalization",
            &[(&flat).into(), (&ones_v).into()],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(self.def.epsilon)),
            ],
        )
    }

    /// Compute `(pre_w [T, L], post_w [T, L], comb [T, L, L])` via `ai.ggml::Dsv4HcComb`.
    fn hc_coefficients(
        &self,
        op: &mut OpBuilder<'_>,
        spec: &HcSublayerSpec,
        streams: &Value, // [T, L, H]
        lanes: usize,
    ) -> Result<(Value, Value, Value)> {
        let normed = self.unit_rms_norm_flat(op, streams, lanes)?;
        let mixes = self.make_linear(&spec.fn_proj)?.forward(op, normed)?; // [T, L*(L+2)]
        let scale = read_parameter(op, &self.param(&spec.scale)?, DataType::Float32)?;
        let scale_1d = op.reshape_to(&scale, &[-1])?;
        let base = read_parameter(op, &self.param(&spec.base)?, DataType::Float32)?;
        let base_1d = op.reshape_to(&base, &[-1])?;

        let l = lanes as i64;
        let pre_mix = op.onnx(
            "Slice",
            &[
                (&mixes).into(),
                Input::Ints(&[0]),
                Input::Ints(&[l]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let post_mix = op.onnx(
            "Slice",
            &[
                (&mixes).into(),
                Input::Ints(&[l]),
                Input::Ints(&[2 * l]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let pre_base = op.onnx(
            "Slice",
            &[
                (&base_1d).into(),
                Input::Ints(&[0]),
                Input::Ints(&[l]),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let post_base = op.onnx(
            "Slice",
            &[
                (&base_1d).into(),
                Input::Ints(&[l]),
                Input::Ints(&[2 * l]),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let s0 = op.onnx(
            "Gather",
            &[(&scale_1d).into(), Input::I64(0)],
            &[("axis", Attribute::Int(0))],
        )?;
        let s1 = op.onnx(
            "Gather",
            &[(&scale_1d).into(), Input::I64(1)],
            &[("axis", Attribute::Int(0))],
        )?;
        let pre_scaled = op.mul(&pre_mix, &s0)?;
        let pre_logits = op.add(&pre_scaled, &pre_base)?;
        let pre_sig = op.unary("Sigmoid", &pre_logits)?;
        let pre_w = op.onnx("Add", &[(&pre_sig).into(), Input::F32(spec.epsilon)], &[])?;
        let post_scaled = op.mul(&post_mix, &s1)?;
        let post_logits = op.add(&post_scaled, &post_base)?;
        let post_sig = op.unary("Sigmoid", &post_logits)?;
        let post_w = op.onnx("Mul", &[(&post_sig).into(), Input::F32(2.0)], &[])?;

        let mut comb_outs = op.op_multi(
            Operator {
                domain: ai_ggml::DOMAIN,
                name: ai_ggml::DSV4_HC_COMB,
                version: ai_ggml::VERSION,
                outputs: 1,
            },
            &[(&mixes).into(), (&scale_1d).into(), (&base_1d).into()],
            &[
                ("epsilon", Attribute::Float(spec.epsilon)),
                (
                    "iterations",
                    Attribute::Int(spec.sinkhorn_iters.max(1) as i64),
                ),
            ],
        )?;
        let comb = comb_outs.pop().unwrap();
        Ok((pre_w, post_w, comb))
    }

    /// Collapse mHC streams at the output head using `[L, L*H]` `output_hc_fn`,
    /// `[1]` `output_hc_scale`, and `[L]` `output_hc_base`.
    fn hc_head_collapse(
        &self,
        op: &mut OpBuilder<'_>,
        spec: &HcHeadSpec,
        streams: &Value,
        lanes: usize,
    ) -> Result<Value> {
        let normed = self.unit_rms_norm_flat(op, streams, lanes)?;
        let mix = self.make_linear(&spec.fn_proj)?.forward(op, normed)?; // [T, L]
        let scale = read_parameter(op, &self.param(&spec.scale)?, DataType::Float32)?;
        let scale_1d = op.reshape_to(&scale, &[-1])?;
        let s0 = op.onnx(
            "Gather",
            &[(&scale_1d).into(), Input::I64(0)],
            &[("axis", Attribute::Int(0))],
        )?;
        let base = read_parameter(op, &self.param(&spec.base)?, DataType::Float32)?;
        let base_1d = op.reshape_to(&base, &[-1])?;
        let scaled = op.mul(&mix, &s0)?;
        let logits = op.add(&scaled, &base_1d)?;
        let sig = op.unary("Sigmoid", &logits)?;
        let pre_w = op.onnx("Add", &[(&sig).into(), Input::F32(spec.epsilon)], &[])?;
        self.hc_pre(op, streams, &pre_w)
    }

    fn hc_pre(&self, op: &mut OpBuilder<'_>, streams: &Value, pre_w: &Value) -> Result<Value> {
        let mut outs = op.op_multi(
            Operator {
                domain: ai_ggml::DOMAIN,
                name: ai_ggml::DSV4_HC_PRE,
                version: ai_ggml::VERSION,
                outputs: 1,
            },
            &[streams.into(), pre_w.into()],
            &[],
        )?;
        let flat = outs.pop().unwrap(); // [T, H]
        op.onnx("Unsqueeze", &[(&flat).into(), Input::Ints(&[0])], &[]) // [1, T, H]
    }

    fn hc_post(
        &self,
        op: &mut OpBuilder<'_>,
        sub_out: &Value, // [1, T, H]
        streams: &Value, // [T, L, H]
        post_w: &Value,
        comb: &Value,
    ) -> Result<Value> {
        let flat = op.onnx("Squeeze", &[sub_out.into(), Input::Ints(&[0])], &[])?; // [T, H]
        let mut outs = op.op_multi(
            Operator {
                domain: ai_ggml::DOMAIN,
                name: ai_ggml::DSV4_HC_POST,
                version: ai_ggml::VERSION,
                outputs: 1,
            },
            &[(&flat).into(), streams.into(), post_w.into(), comb.into()],
            &[],
        )?;
        Ok(outs.pop().unwrap())
    }

    /// Run `ai.ggml::LightningIndexer` and construct the causal top-K sparse
    /// additive mask `[1, 1, q_len, kv_len]` for DSA Attention.
    #[allow(clippy::too_many_arguments)]
    fn build_dsa_sparse_mask(
        &self,
        op: &mut OpBuilder<'_>,
        spec: &DsaIndexerSpec,
        x_norm: &Value,
        q_a_norm: Option<&Value>,
        past_idx_k: &Value, // [1, past_len, idx_head_width]
        positions_2d: &Value,
        causal_mask_3d: &Value, // [1, q_len, kv_len] float32 (0 / -inf)
    ) -> Result<(Value, Value)> {
        let q_src = if spec.q_from_q_a {
            q_a_norm.unwrap_or(x_norm)
        } else {
            x_norm
        };
        let q_lin = self.make_linear(&spec.q_proj)?.forward(op, q_src.clone())?;
        let mut q_idx =
            op.reshape_to(&q_lin, &[1, -1, spec.heads as i64, spec.head_width as i64])?; // [1, T, H_idx, D_idx]

        let k_lin = self
            .make_linear(&spec.k_proj)?
            .forward(op, x_norm.clone())?;
        let k_normed = if spec.k_norm_is_rms {
            RmsNorm::new(
                self.param(&spec.k_norm_weight)?,
                spec.epsilon,
                DataType::Float32,
            )?
            .forward(op, k_lin)?
        } else {
            let bias = spec
                .k_norm_bias
                .as_deref()
                .map(|b| self.param(b))
                .transpose()?;
            LayerNorm::new(
                self.param(&spec.k_norm_weight)?,
                bias,
                spec.epsilon,
                DataType::Float32,
            )?
            .forward(op, k_lin)?
        };
        let mut k_idx_4d = op.reshape_to(&k_normed, &[1, -1, 1, spec.head_width as i64])?;

        // NeoX RoPE on first `rope_width` dimensions (matching llama_model::get_rope_params_indexer,
        // preserving YaRN frequency interpolation when declared).
        if spec.rope_width > 0 {
            let rotary = if let Some(y) = spec.yarn {
                Rotary::new_yarn(
                    spec.rope_width.min(spec.head_width),
                    spec.rope_base,
                    spec.rope_scale,
                    y,
                    RotaryLayout::SplitHalves,
                )?
            } else {
                Rotary::new(
                    spec.rope_width.min(spec.head_width),
                    spec.rope_base,
                    spec.rope_scale,
                    RotaryLayout::SplitHalves,
                    None,
                    1.0,
                )?
            };
            let (cos, sin) = rotary.phases(op, positions_2d)?;
            // Transpose [1, T, H, D] -> [1, H, T, D] for RotaryEmbedding, then back.
            let q_bhtd = op.onnx(
                "Transpose",
                &[(&q_idx).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
            )?;
            let q_rot = rotary.rotate(op, &q_bhtd, &cos, &sin, spec.heads)?;
            q_idx = op.onnx(
                "Transpose",
                &[(&q_rot).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
            )?;

            let k_bhtd = op.onnx(
                "Transpose",
                &[(&k_idx_4d).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
            )?;
            let k_rot = rotary.rotate(op, &k_bhtd, &cos, &sin, 1)?;
            k_idx_4d = op.onnx(
                "Transpose",
                &[(&k_rot).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
            )?;
        }

        let k_idx_3d = op.onnx("Squeeze", &[(&k_idx_4d).into(), Input::Ints(&[2])], &[])?; // [1, T, D_idx]
        let present_idx_k = op.onnx(
            "Concat",
            &[past_idx_k.into(), (&k_idx_3d).into()],
            &[("axis", Attribute::Int(1))],
        )?; // [1, kv_len, D_idx]

        let w_raw = self.make_linear(&spec.proj)?.forward(op, x_norm.clone())?; // [1, T, H_idx]
        let w_scale = 1.0f32 / ((spec.head_width * spec.heads) as f32).sqrt();
        let w_idx = op.onnx("Mul", &[(&w_raw).into(), Input::F32(w_scale)], &[])?;

        let mut score_outs = op.op_multi(
            Operator {
                domain: ai_ggml::DOMAIN,
                name: ai_ggml::LIGHTNING_INDEXER,
                version: ai_ggml::VERSION,
                outputs: 1,
            },
            &[
                (&q_idx).into(),
                (&present_idx_k).into(),
                (&w_idx).into(),
                causal_mask_3d.into(),
            ],
            &[],
        )?;
        let scores = score_outs.pop().unwrap(); // [1, T, kv_len]

        // Select min(top_k, kv_len) entries per query row and build sparse additive mask [1, 1, T, kv_len].
        let s_shape = op.shape(&scores)?;
        let kv_len_1d = op.onnx(
            "Slice",
            &[
                (&s_shape).into(),
                Input::Ints(&[2]),
                Input::Ints(&[3]),
                Input::Ints(&[0]),
            ],
            &[],
        )?;
        let topk_cap = op.onnx(
            "Min",
            &[(&kv_len_1d).into(), Input::Ints(&[spec.top_k as i64])],
            &[],
        )?;
        let mut topk_outs = op.onnx_multi(
            "TopK",
            2,
            &[(&scores).into(), (&topk_cap).into()],
            &[("axis", Attribute::Int(-1)), ("largest", Attribute::Int(1))],
        )?;
        let picks = topk_outs.pop().unwrap(); // [1, T, k_sel] INT64
        let _vals = topk_outs.pop().unwrap();

        // Build boolean keep mask via ScatterElements on zeros [1, T, kv_len] -> Where(keep, causal_mask_3d, -inf).
        let zero_init = op.onnx(
            "ConstantOfShape",
            &[(&s_shape).into()],
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    0.0f32.to_le_bytes().to_vec(),
                )),
            )],
        )?;
        let picks_shape = op.shape(&picks)?;
        let ones_src = op.onnx(
            "ConstantOfShape",
            &[(&picks_shape).into()],
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    1.0f32.to_le_bytes().to_vec(),
                )),
            )],
        )?;
        let scattered = op.onnx(
            "ScatterElements",
            &[(&zero_init).into(), (&picks).into(), (&ones_src).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let keep = op.onnx("Greater", &[(&scattered).into(), Input::F32(0.5)], &[])?;
        let sparse_3d = op.onnx(
            "Where",
            &[
                (&keep).into(),
                causal_mask_3d.into(),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )?;
        let sparse_4d = op.onnx("Unsqueeze", &[(&sparse_3d).into(), Input::Ints(&[1])], &[])?;
        Ok((sparse_4d, present_idx_k))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_kda(
        &self,
        op: &mut OpBuilder<'_>,
        spec: &KdaSpec,
        x_norm: &Value,
        past_q_conv: &Value,
        past_k_conv: &Value,
        past_v_conv: &Value,
        past_ssm: &Value,
    ) -> Result<(Value, Value, Value, Value, Value)> {
        let d_inner = (spec.heads * spec.head_dim) as i64;
        let run_conv = |op: &mut OpBuilder<'_>,
                        proj: &LinearWeights,
                        conv_key: &str,
                        past_conv: &Value|
         -> Result<(Value, Value)> {
            let lin = self.make_linear(proj)?.forward(op, x_norm.clone())?; // [1, T, d_inner]
            let x_bct = op.onnx(
                "Transpose",
                &[(&lin).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            )?;
            let w_raw = read_parameter(op, &self.param(conv_key)?, DataType::Float32)?;
            let w_ck = op.reshape_to(&w_raw, &[d_inner, 1, spec.conv_kernel as i64])?;
            let mut outs = op.onnx_multi(
                "CausalConvWithState",
                2,
                &[
                    (&x_bct).into(),
                    (&w_ck).into(),
                    Input::Missing,
                    past_conv.into(),
                ],
                &[("activation", Attribute::String(b"silu".to_vec()))],
            )?;
            let next_state = outs.pop().unwrap();
            let y_bct = outs.pop().unwrap();
            let y_btc = op.onnx(
                "Transpose",
                &[(&y_bct).into()],
                &[("perm", Attribute::Ints(vec![0, 2, 1]))],
            )?;
            Ok((y_btc, next_state))
        };

        let (q, next_q_conv) = run_conv(op, &spec.q_proj, &spec.q_conv, past_q_conv)?;
        let (k, next_k_conv) = run_conv(op, &spec.k_proj, &spec.k_conv, past_k_conv)?;
        let (v, next_v_conv) = run_conv(op, &spec.v_proj, &spec.v_conv, past_v_conv)?;

        // Per-head L2 norm on Q and K (`eps = spec.epsilon`).
        let l2_norm = |op: &mut OpBuilder<'_>, t: Value| -> Result<Value> {
            let r = op.reshape_to(&t, &[0, 0, spec.heads as i64, spec.head_dim as i64])?;
            let sq = op.mul(&r, &r)?;
            let sum = op.onnx(
                "ReduceSum",
                &[(&sq).into(), Input::Ints(&[-1])],
                &[("keepdims", Attribute::Int(1))],
            )?;
            let sum_eps = op.onnx("Add", &[(&sum).into(), Input::F32(spec.epsilon)], &[])?;
            let denom = op.unary("Sqrt", &sum_eps)?;
            let norm = op.div(&r, &denom)?;
            op.reshape_to(&norm, &[0, 0, d_inner])
        };
        let q = l2_norm(op, q)?;
        let k = l2_norm(op, k)?;

        // Per-channel log-decay: g1 = softplus(f_b(f_a(x)) + dt_bias) * ssm_a  [1, T, H*D]
        let fa = self.make_linear(&spec.f_a)?.forward(op, x_norm.clone())?;
        let mut g_pre = match &spec.f_b {
            Some(fb) => self.make_linear(fb)?.forward(op, fa)?,
            None => fa,
        };
        if let Some(dt_key) = &spec.dt_bias {
            let dt_raw = read_parameter(op, &self.param(dt_key)?, DataType::Float32)?;
            let dt = op.reshape_to(&dt_raw, &[-1])?;
            g_pre = op.add(&g_pre, &dt)?;
        }
        let g_sp = op.unary("Softplus", &g_pre)?;
        let g_sp_4d = op.reshape_to(&g_sp, &[0, 0, spec.heads as i64, spec.head_dim as i64])?;
        let a_raw = read_parameter(op, &self.param(&spec.ssm_a)?, DataType::Float32)?;
        let a_4d = op.reshape_to(&a_raw, &[1, 1, spec.heads as i64, 1])?;
        let g_4d = op.mul(&g_sp_4d, &a_4d)?;
        let log_decay = op.reshape_to(&g_4d, &[0, 0, d_inner])?; // [1, T, H*D]

        let beta_lin = self
            .make_linear(&spec.beta_proj)?
            .forward(op, x_norm.clone())?;
        let beta = op.unary("Sigmoid", &beta_lin)?; // [1, T, H]

        let scale = (spec.head_dim as f32).powf(-0.5);
        let mut la_outs = op.onnx_multi(
            "LinearAttention",
            2,
            &[
                (&q).into(),
                (&k).into(),
                (&v).into(),
                past_ssm.into(),
                (&log_decay).into(),
                (&beta).into(),
            ],
            &[
                ("q_num_heads", Attribute::Int(spec.heads as i64)),
                ("kv_num_heads", Attribute::Int(spec.heads as i64)),
                ("v_num_heads", Attribute::Int(spec.heads as i64)),
                ("scale", Attribute::Float(scale)),
                ("update_rule", Attribute::String(b"gated_delta".to_vec())),
            ],
        )?;
        let next_ssm = la_outs.pop().unwrap();
        let y = la_outs.pop().unwrap(); // [1, T, H*D]

        let y_4d = op.reshape_to(&y, &[0, 0, spec.heads as i64, spec.head_dim as i64])?;
        let normed_4d = RmsNorm::new(self.param(&spec.norm)?, spec.epsilon, DataType::Float32)?
            .forward(op, y_4d)?;
        let normed = op.reshape_to(&normed_4d, &[0, 0, d_inner])?;
        let ga = self.make_linear(&spec.g_a)?.forward(op, x_norm.clone())?;
        let g_lin = match &spec.g_b {
            Some(gb) => self.make_linear(gb)?.forward(op, ga)?,
            None => ga,
        };
        let gate = op.unary("Sigmoid", &g_lin)?;
        let gated = op.mul(&normed, &gate)?;
        let out = self.make_linear(&spec.output)?.forward(op, gated)?;
        Ok((out, next_q_conv, next_k_conv, next_v_conv, next_ssm))
    }

    fn build_ffn(&self, op: &mut OpBuilder<'_>, ffn: &DsaLayerFfn, x: Value) -> Result<Value> {
        match ffn {
            DsaLayerFfn::Dense {
                gate,
                up,
                down,
                activation,
            } => {
                let g_lin = self.make_linear(gate)?.forward(op, x.clone())?;
                let g = activation.forward(op, g_lin)?;
                let u = self.make_linear(up)?.forward(op, x)?;
                let gu = op.mul(&g, &u)?;
                self.make_linear(down)?.forward(op, gu)
            }
            DsaLayerFfn::Moe(spec) => {
                let DsaMoeSpec {
                    router,
                    selection_bias,
                    gate_up_fused,
                    gate_exps,
                    up_exps,
                    down_exps,
                    selected,
                    score,
                    normalize,
                    output_scale,
                    latent_down,
                    latent_up,
                    shared,
                } = spec.as_ref();
                let router_lin = self.make_linear(router)?;
                let down = ExpertLinear::new(self.param(down_exps)?)?;
                let gate_up = if let Some(fused) = gate_up_fused {
                    let bank = ExpertLinear::new(self.param(fused)?)?;
                    let inter = bank.output_width() / 2;
                    ExpertGateUp::concatenated(bank, inter)?
                } else {
                    let g = ExpertLinear::new(
                        self.param(
                            gate_exps
                                .as_deref()
                                .ok_or_else(|| bad("missing gate_exps"))?,
                        )?,
                    )?;
                    let u = ExpertLinear::new(
                        self.param(up_exps.as_deref().ok_or_else(|| bad("missing up_exps"))?)?,
                    )?;
                    ExpertGateUp::separate(g, u)?
                };
                let sel_bias = selection_bias
                    .as_deref()
                    .map(|k| self.param(k))
                    .transpose()?;
                let routing = Routing {
                    selected: *selected,
                    normalization: if *normalize && !matches!(score, RouterScore::TopKSoftmax) {
                        SelectedNormalization::Sum { floor: 1e-20 }
                    } else {
                        SelectedNormalization::None
                    },
                    output_scale: *output_scale,
                };
                let ld = latent_down
                    .as_ref()
                    .map(|w| self.make_linear(w))
                    .transpose()?;
                let lu = latent_up
                    .as_ref()
                    .map(|w| self.make_linear(w))
                    .transpose()?;
                let moe = RoutedMlp::with_full_options(
                    router_lin,
                    gate_up,
                    down,
                    ExpertActivation::Gated(Activation::Silu),
                    routing,
                    *score,
                    sel_bias,
                    None,
                    ExpertWeightPlacement::Output,
                    ld,
                    lu,
                )?;
                let mut out = moe.forward(op, x.clone())?;
                if let Some((sg, su, sd)) = shared {
                    let g_lin = self.make_linear(sg)?.forward(op, x.clone())?;
                    let g = Activation::Silu.forward(op, g_lin)?;
                    let u = self.make_linear(su)?.forward(op, x)?;
                    let gu = op.mul(&g, &u)?;
                    let sh = self.make_linear(sd)?.forward(op, gu)?;
                    out = op.add(&out, &sh)?;
                }
                Ok(out)
            }
        }
    }

    pub fn build(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        let context = task
            .context_limit
            .map_or(self.def.context, |l| self.def.context.min(l.get()));
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;

        let (mut emb, input_name) = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![1usize.into(), tokens])?;
                let e = graph.ops().with_scope("dsa/embed", |s| {
                    read_parameter_rows(
                        s,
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
                    vec![1usize.into(), tokens, self.def.hidden.into()],
                )?;
                (e, "inputs_embeds")
            }
        };
        let positions =
            graph.input("position_ids", DataType::Int64, vec![1usize.into(), tokens])?;
        let logits_indices = logits_indices_input
            .map(|name| {
                let rows = graph.symbol("logits_rows")?;
                graph.input(name, DataType::Int64, vec![rows])
            })
            .transpose()?;

        // Expand embedding into `[T, hc_lanes, H]` stream state when hyper-connections are active.
        let mut hc_streams = if self.def.hc_lanes > 1 {
            let s = graph.ops().with_scope("dsa/hc_expand", |op| {
                let flat = op.onnx("Squeeze", &[(&emb).into(), Input::Ints(&[0])], &[])?; // [T, H]
                let unsq = op.onnx("Unsqueeze", &[(&flat).into(), Input::Ints(&[1])], &[])?; // [T, 1, H]
                op.onnx(
                    "Tile",
                    &[
                        (&unsq).into(),
                        Input::Ints(&[1, self.def.hc_lanes as i64, 1]),
                    ],
                    &[],
                )
            })?;
            Some(s)
        } else {
            None
        };

        // Declare per-layer KV / DSA indexer / KDA / Mamba-2 state ports.
        enum LayerPast {
            Attn {
                past_k: Value,
                past_v: Value,
                past_idx_k: Option<Value>,
            },
            Kda {
                q_conv: Value,
                k_conv: Value,
                v_conv: Value,
                ssm: Value,
            },
            Mamba2 {
                conv: Value,
                ssm: Value,
            },
        }
        let mut kv_ports = Vec::new();
        let mut idx_ports = Vec::new();
        let mut rec_ports = Vec::new();
        let mut layer_pasts = Vec::with_capacity(self.def.layers.len());

        for (i, layer) in self.def.layers.iter().enumerate() {
            match &layer.mixer {
                DsaLayerMixer::Mla(m) => {
                    let k_w = (m.nope_width + m.rope_width) as i64;
                    let v_w = m.value_width as i64;
                    let (pk, kp) = port(
                        &mut graph,
                        i,
                        "key",
                        &[1, m.heads as i64, 0, k_w],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Key,
                        },
                    )?;
                    let (pv, vp) = port(
                        &mut graph,
                        i,
                        "value",
                        &[1, m.heads as i64, 0, v_w],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Value,
                        },
                    )?;
                    kv_ports.push(kp);
                    kv_ports.push(vp);
                    let past_idx_k = if let Some(idx) = &m.indexer {
                        let (ik, ikp) = port(
                            &mut graph,
                            i,
                            "idx_k",
                            &[1, 0, idx.head_width as i64],
                            DataType::Float32,
                            PortMode::Bounded {
                                axis: 1,
                                name: "past_tokens",
                                max: context,
                            },
                        )?;
                        idx_ports.push(ikp);
                        Some(ik)
                    } else {
                        None
                    };
                    layer_pasts.push(LayerPast::Attn {
                        past_k: pk,
                        past_v: pv,
                        past_idx_k,
                    });
                }
                DsaLayerMixer::Gqa(g) => {
                    let (pk, kp) = port(
                        &mut graph,
                        i,
                        "key",
                        &[1, g.kv_heads as i64, 0, g.head_width as i64],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Key,
                        },
                    )?;
                    let (pv, vp) = port(
                        &mut graph,
                        i,
                        "value",
                        &[1, g.kv_heads as i64, 0, g.head_width as i64],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Value,
                        },
                    )?;
                    kv_ports.push(kp);
                    kv_ports.push(vp);
                    let past_idx_k = if let Some(idx) = &g.indexer {
                        let (ik, ikp) = port(
                            &mut graph,
                            i,
                            "idx_k",
                            &[1, 0, idx.head_width as i64],
                            DataType::Float32,
                            PortMode::Bounded {
                                axis: 1,
                                name: "past_tokens",
                                max: context,
                            },
                        )?;
                        idx_ports.push(ikp);
                        Some(ik)
                    } else {
                        None
                    };
                    layer_pasts.push(LayerPast::Attn {
                        past_k: pk,
                        past_v: pv,
                        past_idx_k,
                    });
                }
                DsaLayerMixer::Kda(k) => {
                    let d_inner = (k.heads * k.head_dim) as i64;
                    let conv_len = (k.conv_kernel.saturating_sub(1)) as i64;
                    let (qc, qcp) = port(
                        &mut graph,
                        i,
                        "kda_q_conv",
                        &[1, d_inner, conv_len],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (kc, kcp) = port(
                        &mut graph,
                        i,
                        "kda_k_conv",
                        &[1, d_inner, conv_len],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (vc, vcp) = port(
                        &mut graph,
                        i,
                        "kda_v_conv",
                        &[1, d_inner, conv_len],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (ss, ssp) = port(
                        &mut graph,
                        i,
                        "kda_ssm",
                        &[1, k.heads as i64, k.head_dim as i64, k.head_dim as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    rec_ports.extend([qcp, kcp, vcp, ssp]);
                    layer_pasts.push(LayerPast::Kda {
                        q_conv: qc,
                        k_conv: kc,
                        v_conv: vc,
                        ssm: ss,
                    });
                }
                DsaLayerMixer::Mamba2(spec) => {
                    let config = &spec.config;
                    let conv_channels =
                        (config.d_inner + 2 * config.n_groups * config.d_state) as i64;
                    let (conv, cp) = port(
                        &mut graph,
                        i,
                        "mamba_conv",
                        &[
                            1,
                            conv_channels,
                            (spec.conv_kernel.saturating_sub(1)) as i64,
                        ],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (ssm, sp) = port(
                        &mut graph,
                        i,
                        "mamba_ssm",
                        &[
                            1,
                            config.n_heads as i64,
                            config.d_head as i64,
                            config.d_state as i64,
                        ],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    rec_ports.extend([cp, sp]);
                    layer_pasts.push(LayerPast::Mamba2 { conv, ssm });
                }
            }
        }

        let mut outputs_to_bind: Vec<(String, Value)> = Vec::new();

        for (i, layer) in self.def.layers.iter().enumerate() {
            // --- 1. Attention / KDA / Mamba-2 sublayer ---
            let (hc_attn_state, sub_in) =
                if let (Some(hc_spec), Some(streams)) = (&layer.hc_attn, &hc_streams) {
                    let (_pre_w, post_w, comb, inp) =
                        graph
                            .ops()
                            .with_scope(format!("dsa/layers/{i}/hc_attn"), |op| {
                                let (pre_w, post_w, comb) =
                                    self.hc_coefficients(op, hc_spec, streams, self.def.hc_lanes)?;
                                let inp = self.hc_pre(op, streams, &pre_w)?;
                                Ok((pre_w, post_w, comb, inp))
                            })?;
                    (Some((post_w, comb)), inp)
                } else {
                    (None, emb.clone())
                };

            let sub_out = graph
                .ops()
                .with_scope(format!("dsa/layers/{i}/mixer"), |op| {
                    let normed = self.rms_norm(op, &layer.attn_norm, sub_in.clone())?;
                    match (&layer.mixer, &layer_pasts[i]) {
                        (
                            DsaLayerMixer::Mla(m),
                            LayerPast::Attn {
                                past_k,
                                past_v,
                                past_idx_k,
                            },
                        ) => {
                            let (q_full, q_a_norm) = match &m.query {
                                MlaQSpec::Direct(w) => {
                                    (self.make_linear(w)?.forward(op, normed.clone())?, None)
                                }
                                MlaQSpec::LowRank { a, a_norm, b } => {
                                    let qa = self.make_linear(a)?.forward(op, normed.clone())?;
                                    let qan = self.rms_norm(op, a_norm, qa)?;
                                    let qb = self.make_linear(b)?.forward(op, qan.clone())?;
                                    (qb, Some(qan))
                                }
                            };
                            let q_4d = op.reshape_to(
                                &q_full,
                                &[1, -1, m.heads as i64, (m.nope_width + m.rope_width) as i64],
                            )?;
                            let q_bhtd = op.onnx(
                                "Transpose",
                                &[(&q_4d).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let (q_nope, mut q_pe) = if m.rope_width > 0 {
                                let mut q_parts = op.onnx_multi(
                                    "Split",
                                    2,
                                    &[
                                        (&q_bhtd).into(),
                                        Input::Ints(&[m.nope_width as i64, m.rope_width as i64]),
                                    ],
                                    &[("axis", Attribute::Int(-1))],
                                )?;
                                let qp = q_parts.pop().unwrap();
                                let qn = q_parts.pop().unwrap();
                                (qn, Some(qp))
                            } else {
                                (q_bhtd, None)
                            };

                            let kv_a =
                                self.make_linear(&m.kv_a_mqa)?.forward(op, normed.clone())?;
                            let (kv_c_raw, mut k_pe) = if m.rope_width > 0 {
                                let mut kv_parts = op.onnx_multi(
                                    "Split",
                                    2,
                                    &[
                                        (&kv_a).into(),
                                        Input::Ints(&[m.kv_lora_rank as i64, m.rope_width as i64]),
                                    ],
                                    &[("axis", Attribute::Int(-1))],
                                )?;
                                let kpr = kv_parts.pop().unwrap();
                                let kvc = kv_parts.pop().unwrap();
                                let kp = op.reshape_to(&kpr, &[1, 1, -1, m.rope_width as i64])?;
                                (kvc, Some(kp))
                            } else {
                                (kv_a, None)
                            };
                            let kv_c = self.rms_norm(op, &m.kv_a_norm, kv_c_raw)?;

                            if m.use_rope
                                && m.rope_width > 0
                                && let (Some(qp), Some(kp)) = (&mut q_pe, &mut k_pe)
                            {
                                let rotary = if let Some(y) = m.yarn {
                                    Rotary::new_yarn(
                                        m.rope_width,
                                        m.rope_base,
                                        m.rope_scale,
                                        y,
                                        m.rope_layout,
                                    )?
                                } else {
                                    Rotary::new(
                                        m.rope_width,
                                        m.rope_base,
                                        m.rope_scale,
                                        m.rope_layout,
                                        None,
                                        1.0,
                                    )?
                                };
                                let (cos, sin) = rotary.phases(op, &positions)?;
                                *qp = rotary.rotate(op, qp, &cos, &sin, m.heads)?;
                                *kp = rotary.rotate(op, kp, &cos, &sin, 1)?;
                            }

                            // Decompress K_nope and V per head.
                            let (k_nope, v_bhtd) = match &m.kv_b {
                                MlaKvBSpec::Fused(w) => {
                                    let kv_b = self.make_linear(w)?.forward(op, kv_c)?;
                                    let r = op.reshape_to(
                                        &kv_b,
                                        &[
                                            1,
                                            -1,
                                            m.heads as i64,
                                            (m.nope_width + m.value_width) as i64,
                                        ],
                                    )?;
                                    let t = op.onnx(
                                        "Transpose",
                                        &[(&r).into()],
                                        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                                    )?;
                                    let mut ps = op.onnx_multi(
                                        "Split",
                                        2,
                                        &[
                                            (&t).into(),
                                            Input::Ints(&[
                                                m.nope_width as i64,
                                                m.value_width as i64,
                                            ]),
                                        ],
                                        &[("axis", Attribute::Int(-1))],
                                    )?;
                                    let v = ps.pop().unwrap();
                                    let kn = ps.pop().unwrap();
                                    (kn, v)
                                }
                                MlaKvBSpec::Split { k_b, v_b } => {
                                    // Canonical GGUF row-major layouts:
                                    //   attn_k_b.weight: [heads, kv_lora_rank, nope_width]
                                    //   attn_v_b.weight: [heads, value_width, kv_lora_rank] -> transpose [0, 2, 1]
                                    let kb_w =
                                        read_parameter(op, &self.param(k_b)?, DataType::Float32)?;
                                    let vb_w =
                                        read_parameter(op, &self.param(v_b)?, DataType::Float32)?;
                                    let vb_t = op.onnx(
                                        "Transpose",
                                        &[(&vb_w).into()],
                                        &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                                    )?;
                                    let kv_c_4d = op.onnx(
                                        "Unsqueeze",
                                        &[(&kv_c).into(), Input::Ints(&[1])],
                                        &[],
                                    )?; // [1, 1, T, kv_lora]
                                    let kb_4d = op.onnx(
                                        "Unsqueeze",
                                        &[(&kb_w).into(), Input::Ints(&[0])],
                                        &[],
                                    )?;
                                    let vb_4d = op.onnx(
                                        "Unsqueeze",
                                        &[(&vb_t).into(), Input::Ints(&[0])],
                                        &[],
                                    )?;
                                    let kn = op.onnx(
                                        "MatMul",
                                        &[(&kv_c_4d).into(), (&kb_4d).into()],
                                        &[],
                                    )?;
                                    let v = op.onnx(
                                        "MatMul",
                                        &[(&kv_c_4d).into(), (&vb_4d).into()],
                                        &[],
                                    )?;
                                    (kn, v)
                                }
                            };
                            let (q_cat, k_cat) = if let (Some(qp), Some(kp)) = (q_pe, k_pe) {
                                let k_pe_exp = op.onnx(
                                    "Tile",
                                    &[(&kp).into(), Input::Ints(&[1, m.heads as i64, 1, 1])],
                                    &[],
                                )?;
                                let qc = op.onnx(
                                    "Concat",
                                    &[(&q_nope).into(), (&qp).into()],
                                    &[("axis", Attribute::Int(-1))],
                                )?;
                                let kc = op.onnx(
                                    "Concat",
                                    &[(&k_nope).into(), (&k_pe_exp).into()],
                                    &[("axis", Attribute::Int(-1))],
                                )?;
                                (qc, kc)
                            } else {
                                (q_nope, k_nope)
                            };
                            let pres_k = op.onnx(
                                "Concat",
                                &[past_k.into(), (&k_cat).into()],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            let pres_v = op.onnx(
                                "Concat",
                                &[past_v.into(), (&v_bhtd).into()],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            outputs_to_bind.push((format!("present.{i}.key"), pres_k.clone()));
                            outputs_to_bind.push((format!("present.{i}.value"), pres_v.clone()));

                            let causal_3d = build_causal_additive_mask_3d(op, past_k, &pres_k)?;
                            let attn_mask =
                                if let (Some(idx_spec), Some(p_idx_k)) = (&m.indexer, past_idx_k) {
                                    let (sparse_4d, pres_idx_k) = self.build_dsa_sparse_mask(
                                        op,
                                        idx_spec,
                                        &normed,
                                        q_a_norm.as_ref(),
                                        p_idx_k,
                                        &positions,
                                        &causal_3d,
                                    )?;
                                    outputs_to_bind
                                        .push((format!("present_state.{i}.idx_k"), pres_idx_k));
                                    sparse_4d
                                } else {
                                    op.onnx(
                                        "Unsqueeze",
                                        &[(&causal_3d).into(), Input::Ints(&[1])],
                                        &[],
                                    )?
                                };

                            let ctx = op.onnx(
                                "Attention",
                                &[
                                    (&q_cat).into(),
                                    (&pres_k).into(),
                                    (&pres_v).into(),
                                    (&attn_mask).into(),
                                ],
                                &[
                                    ("is_causal", Attribute::Int(0)),
                                    ("scale", Attribute::Float(m.attention_scale)),
                                ],
                            )?;
                            let ctx = op.onnx(
                                "Transpose",
                                &[(&ctx).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let mut ctx =
                                op.reshape_to(&ctx, &[1, -1, (m.heads * m.value_width) as i64])?;
                            if let Some(gate_w) = &m.output_gate {
                                let gl = self.make_linear(gate_w)?.forward(op, normed)?;
                                let g = op.unary("Sigmoid", &gl)?;
                                ctx = op.mul(&ctx, &g)?;
                            }
                            self.make_linear(&m.output)?.forward(op, ctx)
                        }
                        (
                            DsaLayerMixer::Gqa(g),
                            LayerPast::Attn {
                                past_k,
                                past_v,
                                past_idx_k,
                            },
                        ) => {
                            let (q_lin, q_a_norm) = match &g.query {
                                MlaQSpec::Direct(w) => {
                                    (self.make_linear(w)?.forward(op, normed.clone())?, None)
                                }
                                MlaQSpec::LowRank { a, a_norm, b } => {
                                    let qa = self.make_linear(a)?.forward(op, normed.clone())?;
                                    let qan = self.rms_norm(op, a_norm, qa)?;
                                    let qb = self.make_linear(b)?.forward(op, qan.clone())?;
                                    (qb, Some(qan))
                                }
                            };
                            let (k_lin, v_lin) = match &g.kv {
                                GqaKvSource::Separate { key, value } => (
                                    self.make_linear(key)?.forward(op, normed.clone())?,
                                    self.make_linear(value)?.forward(op, normed.clone())?,
                                ),
                                GqaKvSource::Fused(kv_w) => {
                                    let lin = self.make_linear(kv_w)?;
                                    let total_w = lin.output_width();
                                    let kv_lin = lin.forward(op, normed.clone())?;
                                    let kv_dim = g.kv_heads * g.head_width;
                                    if total_w == kv_dim {
                                        (kv_lin.clone(), kv_lin)
                                    } else {
                                        let mut parts = op.onnx_multi(
                                            "Split",
                                            2,
                                            &[
                                                (&kv_lin).into(),
                                                Input::Ints(&[kv_dim as i64, kv_dim as i64]),
                                            ],
                                            &[("axis", Attribute::Int(-1))],
                                        )?;
                                        let v = parts.pop().unwrap();
                                        let k = parts.pop().unwrap();
                                        (k, v)
                                    }
                                }
                            };
                            let split_h = |op: &mut OpBuilder<'_>, t: Value, nh: usize| {
                                let r =
                                    op.reshape_to(&t, &[1, -1, nh as i64, g.head_width as i64])?;
                                op.onnx(
                                    "Transpose",
                                    &[(&r).into()],
                                    &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                                )
                            };
                            let mut q = split_h(op, q_lin, g.heads)?;
                            let mut k = split_h(op, k_lin, g.kv_heads)?;
                            let v = split_h(op, v_lin, g.kv_heads)?;
                            if let Some(qn) = &g.q_norm {
                                q = self.rms_norm(op, qn, q)?;
                            }
                            if let Some(kn) = &g.k_norm {
                                k = self.rms_norm(op, kn, k)?;
                            }
                            if g.use_rope && g.rope_width > 0 {
                                let rotary = Rotary::new(
                                    g.rope_width.min(g.head_width),
                                    g.rope_base,
                                    g.rope_scale,
                                    g.rope_layout,
                                    None,
                                    1.0,
                                )?;
                                let (cos, sin) = rotary.phases(op, &positions)?;
                                q = rotary.rotate(op, &q, &cos, &sin, g.heads)?;
                                k = rotary.rotate(op, &k, &cos, &sin, g.kv_heads)?;
                            }
                            let pres_k = op.onnx(
                                "Concat",
                                &[past_k.into(), (&k).into()],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            let pres_v = op.onnx(
                                "Concat",
                                &[past_v.into(), (&v).into()],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            outputs_to_bind.push((format!("present.{i}.key"), pres_k.clone()));
                            outputs_to_bind.push((format!("present.{i}.value"), pres_v.clone()));

                            let causal_3d = build_causal_additive_mask_3d(op, past_k, &pres_k)?;
                            let attn_mask =
                                if let (Some(idx_spec), Some(p_idx_k)) = (&g.indexer, past_idx_k) {
                                    let (sparse_4d, pres_idx_k) = self.build_dsa_sparse_mask(
                                        op,
                                        idx_spec,
                                        &normed,
                                        q_a_norm.as_ref(),
                                        p_idx_k,
                                        &positions,
                                        &causal_3d,
                                    )?;
                                    outputs_to_bind
                                        .push((format!("present_state.{i}.idx_k"), pres_idx_k));
                                    sparse_4d
                                } else {
                                    op.onnx(
                                        "Unsqueeze",
                                        &[(&causal_3d).into(), Input::Ints(&[1])],
                                        &[],
                                    )?
                                };

                            let ctx = op.onnx(
                                "Attention",
                                &[
                                    (&q).into(),
                                    (&pres_k).into(),
                                    (&pres_v).into(),
                                    (&attn_mask).into(),
                                ],
                                &[
                                    ("is_causal", Attribute::Int(0)),
                                    ("scale", Attribute::Float(g.attention_scale)),
                                ],
                            )?;
                            let ctx = op.onnx(
                                "Transpose",
                                &[(&ctx).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let mut ctx =
                                op.reshape_to(&ctx, &[1, -1, (g.heads * g.head_width) as i64])?;
                            if let Some(gate_w) = &g.output_gate {
                                let gl = self.make_linear(gate_w)?.forward(op, normed)?;
                                let gm = op.unary("Sigmoid", &gl)?;
                                ctx = op.mul(&ctx, &gm)?;
                            }
                            match &g.output {
                                GqaOutputProj::Direct(w) => self.make_linear(w)?.forward(op, ctx),
                                GqaOutputProj::LowRank { a, b } => {
                                    let mid = self.make_linear(a)?.forward(op, ctx)?;
                                    self.make_linear(b)?.forward(op, mid)
                                }
                            }
                        }
                        (
                            DsaLayerMixer::Kda(k),
                            LayerPast::Kda {
                                q_conv,
                                k_conv,
                                v_conv,
                                ssm,
                            },
                        ) => {
                            let (out, nq, nk, nv, ns) =
                                self.build_kda(op, k, &normed, q_conv, k_conv, v_conv, ssm)?;
                            outputs_to_bind.push((format!("present_state.{i}.kda_q_conv"), nq));
                            outputs_to_bind.push((format!("present_state.{i}.kda_k_conv"), nk));
                            outputs_to_bind.push((format!("present_state.{i}.kda_v_conv"), nv));
                            outputs_to_bind.push((format!("present_state.{i}.kda_ssm"), ns));
                            Ok(out)
                        }
                        (DsaLayerMixer::Mamba2(spec), LayerPast::Mamba2 { conv, ssm }) => {
                            let mixer = Mamba2Mixer::new(
                                spec.config,
                                Mamba2MixerWeights {
                                    in_proj: self.make_linear(&spec.in_proj)?,
                                    conv_weight: self.param(&spec.conv_weight)?,
                                    conv_bias: spec
                                        .conv_bias
                                        .as_deref()
                                        .map(|k| self.param(k))
                                        .transpose()?,
                                    dt_bias: self.param(&spec.dt_bias)?,
                                    a_neg: self.param(&spec.ssm_a)?,
                                    d_skip: Some(self.param(&spec.ssm_d)?),
                                    norm: Some(self.param(&spec.norm)?),
                                    out_proj: self.make_linear(&spec.out_proj)?,
                                },
                            )?;
                            let res = mixer.forward(
                                op,
                                Mamba2MixerInputs {
                                    hidden: normed,
                                    convolution_history: Some(conv.clone()),
                                    recurrent_state: Some(ssm.clone()),
                                },
                            )?;
                            outputs_to_bind.push((
                                format!("present_state.{i}.mamba_conv"),
                                res.convolution_history,
                            ));
                            outputs_to_bind.push((
                                format!("present_state.{i}.mamba_ssm"),
                                res.recurrent_state,
                            ));
                            Ok(res.output)
                        }
                        _ => Err(bad("mismatched mixer and state port variant")),
                    }
                })?;

            if let (Some((post_w, comb)), Some(streams)) = (hc_attn_state, &hc_streams) {
                hc_streams = Some(
                    graph
                        .ops()
                        .with_scope(format!("dsa/layers/{i}/hc_attn_post"), |op| {
                            self.hc_post(op, &sub_out, streams, &post_w, &comb)
                        })?,
                );
            } else {
                emb = graph.ops().add(&emb, &sub_out)?;
            }

            // --- 2. FFN / MoE sublayer ---
            let (hc_ffn_state, ffn_sub_in) =
                if let (Some(hc_spec), Some(streams)) = (&layer.hc_ffn, &hc_streams) {
                    let (_pre_w, post_w, comb, inp) =
                        graph
                            .ops()
                            .with_scope(format!("dsa/layers/{i}/hc_ffn"), |op| {
                                let (pre_w, post_w, comb) =
                                    self.hc_coefficients(op, hc_spec, streams, self.def.hc_lanes)?;
                                let inp = self.hc_pre(op, streams, &pre_w)?;
                                Ok((pre_w, post_w, comb, inp))
                            })?;
                    (Some((post_w, comb)), inp)
                } else {
                    (None, emb.clone())
                };

            let ffn_out = graph
                .ops()
                .with_scope(format!("dsa/layers/{i}/ffn"), |op| {
                    let normed = self.rms_norm(op, &layer.ffn_norm, ffn_sub_in)?;
                    self.build_ffn(op, &layer.ffn, normed)
                })?;

            if let (Some((post_w, comb)), Some(streams)) = (hc_ffn_state, &hc_streams) {
                hc_streams = Some(
                    graph
                        .ops()
                        .with_scope(format!("dsa/layers/{i}/hc_ffn_post"), |op| {
                            self.hc_post(op, &ffn_out, streams, &post_w, &comb)
                        })?,
                );
            } else {
                emb = graph.ops().add(&emb, &ffn_out)?;
            }
        }

        // Collapse mHC streams back into `[1, T, H]` before final norm & LM head.
        let final_hidden = if let Some(streams) = hc_streams {
            graph.ops().with_scope("dsa/hc_collapse", |op| {
                if let Some(hc_head) = &self.def.hc_head {
                    self.hc_head_collapse(op, hc_head, &streams, self.def.hc_lanes)
                } else {
                    let mean = op.onnx(
                        "ReduceMean",
                        &[(&streams).into(), Input::Ints(&[1])],
                        &[("keepdims", Attribute::Int(0))],
                    )?;
                    op.onnx("Unsqueeze", &[(&mean).into(), Input::Ints(&[0])], &[])
                }
            })?
        } else {
            emb
        };

        let logits = graph.ops().with_scope("dsa/head", |op| {
            let selected = match &logits_indices {
                Some(idx) => op.onnx(
                    "Gather",
                    &[(&final_hidden).into(), idx.into()],
                    &[("axis", Attribute::Int(1))],
                )?,
                None => final_hidden,
            };
            let normed = self.rms_norm(op, &self.def.output_norm, selected)?;
            self.make_linear(&self.def.output)?.forward(op, normed)
        })?;

        graph.output("logits", &logits)?;
        for (name, val) in &outputs_to_bind {
            graph.output(name, val)?;
        }

        let mut groups = Vec::new();
        if !kv_ports.is_empty() {
            groups.push(group("kv_cache".into(), kv_ports, true));
        }
        if !idx_ports.is_empty() {
            // Bounded `[1, past_tokens, D_idx]` indexer key history grows on axis 1,
            // distinct from head-major KV cache pairs.
            groups.push(group("dsa_indexer".into(), idx_ports, false));
        }
        if !rec_ports.is_empty() {
            groups.push(group("recurrent".into(), rec_ports, false));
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
            token_input: (input_name == "input_ids").then(|| input_name.into()),
            inputs_embeds_input: (input_name == "inputs_embeds").then(|| input_name.into()),
            position_ids_input: Some("position_ids".into()),
            logits_indices_input: logits_indices_input.map(str::to_owned),
            logits_output: Some("logits".into()),
            kv_layout: (!kv_inputs.is_empty())
                .then_some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: (!kv_inputs.is_empty()).then_some(kv_inputs),
            kv_outputs: (!kv_outputs.is_empty()).then_some(kv_outputs),
            state_pairs: (!pairs.is_empty()).then_some(pairs),
            state_groups: groups,
            aliasing: Some(StateAliasing::Forbidden),
            ..DecoderAbi::default()
        };
        let input_embedding = self
            .def
            .tensors
            .get(&self.def.embedding)
            .cloned()
            .ok_or_else(|| bad("missing embedding binding"))?;
        Ok(BuiltModel {
            graph: graph.finish()?,
            decoder,
            source_bindings: self.def.tensors.values().cloned().collect(),
            input_embedding,
            input_vocab: self.def.input_vocab,
            output_vocab: self.def.output_vocab,
            max_sequence_length: context,
        })
    }
}

/// Build causal float32 additive mask `[1, q_len, kv_len]` using append-cache
/// extents (`past_len..kv_len` vs `0..kv_len`) so offset `position_ids` never
/// leak future tokens.
fn build_causal_additive_mask_3d(
    op: &mut OpBuilder<'_>,
    past_k: &Value,    // [1, H, past_len, D]
    present_k: &Value, // [1, H, kv_len, D]
) -> Result<Value> {
    let p_shape = op.shape(past_k)?;
    let past_len_1d = op.onnx(
        "Slice",
        &[
            (&p_shape).into(),
            Input::Ints(&[2]),
            Input::Ints(&[3]),
            Input::Ints(&[0]),
        ],
        &[],
    )?;
    let past_len = op.onnx("Squeeze", &[(&past_len_1d).into(), Input::Ints(&[0])], &[])?;
    let k_shape = op.shape(present_k)?;
    let kv_len_1d = op.onnx(
        "Slice",
        &[
            (&k_shape).into(),
            Input::Ints(&[2]),
            Input::Ints(&[3]),
            Input::Ints(&[0]),
        ],
        &[],
    )?;
    let kv_len = op.onnx("Squeeze", &[(&kv_len_1d).into(), Input::Ints(&[0])], &[])?;
    let q_pos = op.onnx(
        "Range",
        &[(&past_len).into(), (&kv_len).into(), Input::I64(1)],
        &[],
    )?;
    let k_pos = op.onnx(
        "Range",
        &[Input::I64(0), (&kv_len).into(), Input::I64(1)],
        &[],
    )?; // [kv_len]
    let k_pos_3d = op.onnx("Unsqueeze", &[(&k_pos).into(), Input::Ints(&[0, 1])], &[])?; // [1, 1, kv_len]
    let q_pos_3d = op.onnx("Unsqueeze", &[(&q_pos).into(), Input::Ints(&[0, 2])], &[])?; // [1, q_len, 1]
    let keep = op.onnx(
        "LessOrEqual",
        &[(&k_pos_3d).into(), (&q_pos_3d).into()],
        &[],
    )?;
    op.onnx(
        "Where",
        &[
            (&keep).into(),
            Input::F32(0.0),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )
}
