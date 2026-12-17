//! Shared non-causal bidirectional encoder, T5 encoder-decoder, and masked
//! diffusion Transformer builders. All weights and geometry arrive as explicit
//! typed definitions; container frontends live in `crate::gguf::encoder`.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    models::dense::{NormalizationKind, QkvWeights, Rotary, RotaryFactors, RotaryLayout},
    nn::{
        Activation, ExpertActivation, ExpertGateUp, ExpertLinear, LayerNorm, Linear, RmsNorm,
        RoutedMlp, RouterScore, Routing, SelectedNormalization, read_parameter,
        read_parameter_rows,
    },
};
use onnx_runtime_ir::{Attribute, DataType, Graph, TensorData};
use std::collections::BTreeMap;

fn bad(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("non-causal encoder: {detail}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderPooling {
    None,
    Mean,
    Cls,
    LastToken,
    Rank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderNormPlacement {
    /// Post-norm residual (`Norm(x + sublayer(x))`): BERT, Nomic-BERT, Jina-BERT.
    PostNorm,
    /// Pre-norm residual (`x + sublayer(Norm(x))`): ModernBERT, NeoBERT, EuroBERT,
    /// Llama-Embed, T5, Dream, LLaDA, RND1.
    PreNorm,
    /// Pre- and post-sublayer norm (`x + PostNorm(sublayer(PreNorm(x)))`):
    /// EmbeddingGemma, EmbeddingGemma2.
    PreAndPostNorm,
}

#[derive(Clone, Debug)]
pub struct NormSpec {
    pub kind: NormalizationKind,
    pub weight: String,
    pub bias: Option<String>,
    pub epsilon: f32,
}

#[derive(Clone, Debug)]
pub enum EncoderQkNorm {
    None,
    PerHeadRms {
        query: String,
        key: String,
        epsilon: f32,
        unit_v_rms: bool,
    },
    FullWidthLayer {
        query: Option<NormSpec>,
        key: Option<NormSpec>,
    },
}

#[derive(Clone, Debug)]
pub enum EncoderPosEncoding {
    None,
    Rotary {
        base: f64,
        scale: f32,
        layout: RotaryLayout,
        rotary_width: usize,
        factors: RotaryFactors,
        cos_sin_scale: f32,
        yarn: Option<(usize, f32, f32, f32)>,
    },
    SymmetricAlibi {
        max_bias: f32,
    },
    T5RelativeBias {
        table: String,
        num_buckets: usize,
        max_distance: usize,
    },
}

#[derive(Clone, Debug)]
pub enum EncoderFfn {
    Plain {
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    /// Fused `[2 * n_ff, hidden]` projection split into `[gate, up]` halves
    /// (`ggml_geglu_erf`, `ggml_geglu`, `ggml_swiglu`).
    SplitGated {
        gate_up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    Gated {
        gate: LinearWeights,
        up: LinearWeights,
        down: LinearWeights,
        activation: Activation,
    },
    MoE {
        router: LinearWeights,
        gate_exps: Option<String>,
        up_exps: String,
        down_exps: String,
        experts: usize,
        selected: usize,
        activation: Activation,
        normalize: bool,
        output_scale: f32,
    },
}

#[derive(Clone, Debug)]
pub struct PerLayerEmbedLayer {
    pub inp_gate: LinearWeights,
    pub proj: LinearWeights,
    pub post_norm: NormSpec,
    pub out_scale: String,
}

#[derive(Clone, Debug)]
pub struct EncoderLayerDefinition {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub attention_scale: f32,
    pub qkv: QkvWeights,
    pub qk_norm: EncoderQkNorm,
    pub attn_out: LinearWeights,
    pub positional: EncoderPosEncoding,
    /// Symmetric sliding-window total width (`|i - j| <= w / 2`) if local SWA.
    pub symmetric_window: Option<usize>,
    pub attn_norm: Option<NormSpec>,
    pub attn_post_norm: Option<NormSpec>,
    /// Jina-BERT-v2 optional double residual LayerNorm (`blk.i.attn_norm_2`).
    pub attn_norm_2: Option<NormSpec>,
    pub ffn_norm: Option<NormSpec>,
    pub ffn_post_norm: Option<NormSpec>,
    /// Optional depthwise 1D conv applied to normalized FFN input (`tiny-voca`).
    pub ffn_pre_dwconv: Option<(String, Option<String>)>,
    pub ffn: EncoderFfn,
    pub per_layer_embed: Option<PerLayerEmbedLayer>,
}

#[derive(Clone, Debug)]
pub struct PerLayerEmbedInput {
    pub model_proj: LinearWeights,
    pub proj_norm: NormSpec,
    pub per_layer_width: usize,
}

#[derive(Clone, Debug)]
pub enum EncoderHead {
    /// Emit `[1, seq, out_dim]` per-token hidden states after optional dense
    /// projection layers (`dense_2`, `dense_3`, or `output.weight` projection).
    HiddenStates {
        projections: Vec<LinearWeights>,
        output_dim: usize,
    },
    /// Emit `[1, seq, vocab]` logits for masked diffusion language models
    /// (`dream`, `llada`, `llada-moe`, `rnd1`).
    MaskedDiffusionLm {
        output: LinearWeights,
        output_vocab: usize,
    },
}

#[derive(Clone, Debug)]
pub struct T5CrossDecoderLayer {
    pub self_norm: NormSpec,
    pub self_qkv: QkvWeights,
    pub self_o: LinearWeights,
    pub self_q_norm: Option<String>,
    pub self_k_norm: Option<String>,
    pub self_rel_bias: Option<String>,
    pub cross_norm: NormSpec,
    pub cross_q: LinearWeights,
    pub cross_k: LinearWeights,
    pub cross_v: LinearWeights,
    pub cross_o: LinearWeights,
    pub cross_q_norm: Option<String>,
    pub cross_k_norm: Option<String>,
    pub ffn_norm: NormSpec,
    pub ffn: EncoderFfn,
}

#[derive(Clone, Debug)]
pub struct T5DecoderDefinition {
    pub heads: usize,
    pub kv_heads: usize,
    pub cross_kv_heads: usize,
    pub head_width: usize,
    pub attention_scale: f32,
    pub self_rope: Option<(usize, f64, f32, RotaryLayout)>,
    pub num_buckets: usize,
    pub max_distance: usize,
    pub epsilon: f32,
    pub layers: Vec<T5CrossDecoderLayer>,
    pub output_norm: NormSpec,
    pub output: LinearWeights,
    pub output_vocab: usize,
    pub decoder_start_token_id: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct EncoderDefinition {
    pub arch: String,
    pub hidden: usize,
    pub context: usize,
    pub input_vocab: usize,
    pub embedding: String,
    pub embedding_scale: f32,
    /// Optional small-width embedding slice + linear projection (`kokoro` ALBERT).
    pub token_embd_proj: Option<(usize, LinearWeights)>,
    pub token_types: Option<String>,
    pub position_embedding: Option<String>,
    pub embedding_norm: Option<NormSpec>,
    pub norm_placement: EncoderNormPlacement,
    pub per_layer_input: Option<PerLayerEmbedInput>,
    pub layers: Vec<EncoderLayerDefinition>,
    pub final_norm: Option<NormSpec>,
    pub head: EncoderHead,
    pub pooling: EncoderPooling,
    pub t5_decoder: Option<T5DecoderDefinition>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct BuiltEncoderModel {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_dim: usize,
    pub max_sequence_length: usize,
    pub pooling: EncoderPooling,
    pub output_name: String,
    pub is_diffusion: bool,
    pub output_vocab: Option<usize>,
}

pub struct BuiltT5DecoderModel {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub max_sequence_length: usize,
    pub decoder_start_token_id: Option<u32>,
}

pub struct NonCausalEncoder {
    def: EncoderDefinition,
    max_inline_bytes: usize,
}

impl NonCausalEncoder {
    pub fn new(def: EncoderDefinition, max_inline_bytes: usize) -> Result<Self> {
        if def.hidden == 0
            || def.context == 0
            || def.input_vocab == 0
            || (def.layers.is_empty() && def.t5_decoder.is_none())
        {
            return Err(bad(
                "encoder requires positive hidden width, context, vocab size, and at least one encoder or decoder layer",
            ));
        }
        if !def.tensors.contains_key(&def.embedding) {
            return Err(bad(format!(
                "missing required token embedding tensor {:?}",
                def.embedding
            )));
        }
        Ok(Self {
            def,
            max_inline_bytes,
        })
    }

    pub fn source_context(&self) -> usize {
        self.def.context
    }

    pub fn pooling(&self) -> EncoderPooling {
        self.def.pooling
    }

    pub fn is_diffusion(&self) -> bool {
        matches!(self.def.head, EncoderHead::MaskedDiffusionLm { .. })
    }

    pub fn has_t5_decoder(&self) -> bool {
        self.def.t5_decoder.is_some()
    }

    pub fn definition(&self) -> &EncoderDefinition {
        &self.def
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

    fn apply_norm(&self, op: &mut OpBuilder<'_>, spec: &NormSpec, x: Value) -> Result<Value> {
        match spec.kind {
            NormalizationKind::Rms => {
                RmsNorm::new(self.param(&spec.weight)?, spec.epsilon, DataType::Float32)?
                    .forward(op, x)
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

    fn apply_ffn(&self, op: &mut OpBuilder<'_>, ffn: &EncoderFfn, x: Value) -> Result<Value> {
        match ffn {
            EncoderFfn::Plain {
                up,
                down,
                activation,
            } => {
                let h = self.make_linear(up)?.forward(op, x)?;
                let h = activation.forward(op, h)?;
                self.make_linear(down)?.forward(op, h)
            }
            EncoderFfn::SplitGated {
                gate_up,
                down,
                activation,
            } => {
                let proj = self.make_linear(gate_up)?;
                let total = proj.output_width();
                if total % 2 != 0 || total == 0 {
                    return Err(bad(format!(
                        "split-gated FFN projection width {total} must be a positive even integer"
                    )));
                }
                let half = (total / 2) as i64;
                let joined = proj.forward(op, x)?;
                let mut parts = op.onnx_multi(
                    "Split",
                    2,
                    &[(&joined).into(), Input::Ints(&[half, half])],
                    &[("axis", Attribute::Int(-1))],
                )?;
                let up = parts.pop().unwrap();
                let gate = parts.pop().unwrap();
                let activated = activation.forward(op, gate)?;
                let gated = op.mul(&activated, &up)?;
                self.make_linear(down)?.forward(op, gated)
            }
            EncoderFfn::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let g = self.make_linear(gate)?.forward(op, x.clone())?;
                let g = activation.forward(op, g)?;
                let u = self.make_linear(up)?.forward(op, x)?;
                let gated = op.mul(&g, &u)?;
                self.make_linear(down)?.forward(op, gated)
            }
            EncoderFfn::MoE {
                router,
                gate_exps,
                up_exps,
                down_exps,
                experts: _,
                selected,
                activation,
                normalize,
                output_scale,
            } => {
                let router_lin = self.make_linear(router)?;
                let up = ExpertLinear::new(self.param(up_exps)?)?;
                let down = ExpertLinear::new(self.param(down_exps)?)?;
                let (gate_up, act) = match gate_exps {
                    Some(g) => (
                        ExpertGateUp::separate(ExpertLinear::new(self.param(g)?)?, up)?,
                        ExpertActivation::Gated(*activation),
                    ),
                    None => (
                        ExpertGateUp::plain(up),
                        ExpertActivation::Plain(*activation),
                    ),
                };
                let routing = Routing {
                    selected: *selected,
                    normalization: if *normalize {
                        SelectedNormalization::Sum { floor: 1e-20 }
                    } else {
                        SelectedNormalization::None
                    },
                    output_scale: *output_scale,
                };
                let moe = RoutedMlp::with_options(
                    router_lin,
                    gate_up,
                    down,
                    act,
                    routing,
                    RouterScore::Softmax,
                    None,
                )?;
                moe.forward(op, x)
            }
        }
    }

    pub fn build(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        self.build_with_source(
            onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit,
            limits,
        )
    }

    pub fn build_with_source(
        &self,
        sequence_source: onnx_genai_metadata::SequenceInputKind,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltEncoderModel> {
        let _ = self.max_inline_bytes;
        let max_seq = context_limit.map_or(self.def.context, |l| self.def.context.min(l.get()));
        let mut graph = GraphBuilder::new(limits);
        let seq_sym = graph.symbol("sequence")?;
        let (seq_port, raw_embeds) = match sequence_source {
            onnx_genai_metadata::SequenceInputKind::TokenIds => {
                let ids =
                    graph.input("input_ids", DataType::Int64, vec![1usize.into(), seq_sym])?;
                (ids, None)
            }
            onnx_genai_metadata::SequenceInputKind::InputsEmbeds => {
                let emb = graph.input(
                    "inputs_embeds",
                    DataType::Float32,
                    vec![1usize.into(), seq_sym, self.def.hidden.into()],
                )?;
                (emb.clone(), Some(emb))
            }
        };

        // Build position vector [0, 1, ..., seq - 1] dynamically from sequence port shape.
        let (positions_1d, positions_2d) = {
            let mut op = graph.ops();
            let id_shape = op.shape(&seq_port)?;
            let seq_len_1d = op.onnx(
                "Slice",
                &[
                    (&id_shape).into(),
                    Input::Ints(&[1]),
                    Input::Ints(&[2]),
                    Input::Ints(&[0]),
                ],
                &[],
            )?;
            let seq_len = op.onnx("Squeeze", &[(&seq_len_1d).into(), Input::Ints(&[0])], &[])?;
            let positions_1d = op.onnx(
                "Range",
                &[Input::I64(0), (&seq_len).into(), Input::I64(1)],
                &[],
            )?;
            let positions_2d = op.onnx(
                "Unsqueeze",
                &[(&positions_1d).into(), Input::Ints(&[0])],
                &[],
            )?;
            (positions_1d, positions_2d)
        };

        // Input embeddings (or pre-conditioned `inputs_embeds` for voice/stress TTS encoders)
        let mut x = if let Some(emb) = raw_embeds {
            emb
        } else {
            graph.ops().with_scope("encoder/embed", |scope| {
                let emb = read_parameter_rows(
                    scope,
                    &self.param(&self.def.embedding)?,
                    &seq_port,
                    DataType::Float32,
                )?;
                let mut emb = if (self.def.embedding_scale - 1.0).abs() > 1e-7 {
                    scope.onnx(
                        "Mul",
                        &[(&emb).into(), Input::F32(self.def.embedding_scale)],
                        &[],
                    )?
                } else {
                    emb
                };
                if let Some((tok_w, _)) = &self.def.token_embd_proj {
                    emb = scope.onnx(
                        "Slice",
                        &[
                            (&emb).into(),
                            Input::Ints(&[0]),
                            Input::Ints(&[*tok_w as i64]),
                            Input::Ints(&[2]),
                        ],
                        &[],
                    )?;
                }
                if let Some(tt_key) = &self.def.token_types {
                    let tt_param = self.param(tt_key)?;
                    let zero = scope.onnx(
                        "Constant",
                        &[],
                        &[(
                            "value",
                            Attribute::Tensor(TensorData::from_raw(
                                DataType::Int64,
                                vec![1],
                                0i64.to_le_bytes().to_vec(),
                            )),
                        )],
                    )?;
                    let row0 = read_parameter_rows(scope, &tt_param, &zero, DataType::Float32)?;
                    let row0 = scope.reshape_to(&row0, &[1, 1, self.def.hidden as i64])?;
                    emb = scope.add(&emb, &row0)?;
                }
                if let Some(pos_key) = &self.def.position_embedding {
                    let pos_param = self.param(pos_key)?;
                    let pos_emb =
                        read_parameter_rows(scope, &pos_param, &positions_2d, DataType::Float32)?;
                    emb = scope.add(&emb, &pos_emb)?;
                }
                if let Some(norm) = &self.def.embedding_norm {
                    emb = self.apply_norm(scope, norm, emb)?;
                }
                if let Some((_, proj_w)) = &self.def.token_embd_proj {
                    emb = self.make_linear(proj_w)?.forward(scope, emb)?;
                }
                Ok(emb)
            })?
        };

        // Optional EmbeddingGemma2 per-layer input projection: [1, seq, n_layer, n_embd_per_layer]
        let per_layer_all = if let Some(ple) = &self.def.per_layer_input {
            let val = graph.ops().with_scope("encoder/per_layer_input", |scope| {
                let proj = self
                    .make_linear(&ple.model_proj)?
                    .forward(scope, x.clone())?;
                let inv_sqrt = 1.0 / (self.def.hidden as f32).sqrt();
                let scaled = scope.onnx("Mul", &[(&proj).into(), Input::F32(inv_sqrt)], &[])?;
                let reshaped = scope.reshape_to(
                    &scaled,
                    &[
                        1,
                        -1,
                        self.def.layers.len() as i64,
                        ple.per_layer_width as i64,
                    ],
                )?;
                self.apply_norm(scope, &ple.proj_norm, reshaped)
            })?;
            Some(val)
        } else {
            None
        };

        // Cache RoPE cos/sin phases by unique (base, scale, rotary_width, factor_key, yarn)
        let mut rotary_cache: BTreeMap<String, (Rotary, Value, Value)> = BTreeMap::new();

        for (i, layer) in self.def.layers.iter().enumerate() {
            x = graph.ops().with_scope(format!("encoder/layers/{i}"), |lscope| {
                // 1. Attention sublayer
                let residual_attn = x.clone();
                let attn_in = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => x.clone(),
                    EncoderNormPlacement::PreNorm | EncoderNormPlacement::PreAndPostNorm => {
                        match &layer.attn_norm {
                            Some(norm) => self.apply_norm(lscope, norm, x.clone())?,
                            None => x.clone(),
                        }
                    }
                };

                let attn_out = lscope.with_scope("attn", |ascope| {
                    let (q_lin, k_lin, v_lin) = match &layer.qkv {
                        QkvWeights::Fused {
                            projection,
                            widths,
                            output_biases,
                        } => {
                            let qkv = self.make_linear(projection)?.forward(ascope, attn_in)?;
                            let mut parts = ascope.onnx_multi(
                                "Split",
                                3,
                                &[
                                    (&qkv).into(),
                                    Input::Ints(&[
                                        widths[0] as i64,
                                        widths[1] as i64,
                                        widths[2] as i64,
                                    ]),
                                ],
                                &[("axis", Attribute::Int(-1))],
                            )?;
                            let mut v = parts.pop().unwrap();
                            let mut k = parts.pop().unwrap();
                            let mut q = parts.pop().unwrap();
                            if let Some([qb, kb, vb]) = output_biases {
                                let qb_v = read_parameter(ascope, &self.param(qb)?, DataType::Float32)?;
                                let kb_v = read_parameter(ascope, &self.param(kb)?, DataType::Float32)?;
                                let vb_v = read_parameter(ascope, &self.param(vb)?, DataType::Float32)?;
                                q = ascope.add(&q, &qb_v)?;
                                k = ascope.add(&k, &kb_v)?;
                                v = ascope.add(&v, &vb_v)?;
                            }
                            (q, k, v)
                        }
                        QkvWeights::Separate { query, key, value } => {
                            let q = self.make_linear(query)?.forward(ascope, attn_in.clone())?;
                            let k = self.make_linear(key)?.forward(ascope, attn_in.clone())?;
                            let v = self.make_linear(value)?.forward(ascope, attn_in)?;
                            (q, k, v)
                        }
                    };
                    // Full-width Q/K LayerNorm (Jina-BERT-v2) operates independently before head split.
                    let (q_lin, k_lin) = match &layer.qk_norm {
                        EncoderQkNorm::FullWidthLayer { query, key } => {
                            let q_out = match query {
                                Some(spec) => self.apply_norm(ascope, spec, q_lin)?,
                                None => q_lin,
                            };
                            let k_out = match key {
                                Some(spec) => self.apply_norm(ascope, spec, k_lin)?,
                                None => k_lin,
                            };
                            (q_out, k_out)
                        }
                        _ => (q_lin, k_lin),
                    };
                    let split_heads = |s: &mut OpBuilder<'_>, t: Value, n_h: usize| -> Result<Value> {
                        let r = s.reshape_to(&t, &[1, -1, n_h as i64, layer.head_width as i64])?;
                        s.onnx(
                            "Transpose",
                            &[(&r).into()],
                            &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                        )
                    };
                    let mut q = split_heads(ascope, q_lin, layer.heads)?;
                    let mut k = split_heads(ascope, k_lin, layer.kv_heads)?;
                    let mut v = split_heads(ascope, v_lin, layer.kv_heads)?;
                    if let EncoderQkNorm::PerHeadRms {
                        query,
                        key,
                        epsilon,
                        unit_v_rms,
                    } = &layer.qk_norm
                    {
                        q = RmsNorm::new(self.param(query)?, *epsilon, DataType::Float32)?
                            .forward(ascope, q)?;
                        k = RmsNorm::new(self.param(key)?, *epsilon, DataType::Float32)?
                            .forward(ascope, k)?;
                        if *unit_v_rms {
                            let ones = vec![1.0f32; layer.head_width];
                            let ones_td = TensorData::from_raw(
                                DataType::Float32,
                                vec![layer.head_width],
                                ones.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            );
                            let ones_val = ascope.onnx(
                                "Constant",
                                &[],
                                &[("value", Attribute::Tensor(ones_td))],
                            )?;
                            v = ascope.onnx(
                                "RMSNormalization",
                                &[(&v).into(), (&ones_val).into()],
                                &[
                                    ("axis", Attribute::Int(-1)),
                                    ("epsilon", Attribute::Float(*epsilon)),
                                ],
                            )?;
                        }
                    }

                    let mut attn_bias: Option<Value> = None;
                    match &layer.positional {
                        EncoderPosEncoding::None => {}
                        EncoderPosEncoding::Rotary {
                            base,
                            scale,
                            layout,
                            rotary_width,
                            factors,
                            cos_sin_scale,
                            yarn,
                        } => {
                            let cache_key = format!(
                                "{base:?}|{scale:?}|{rotary_width}|{layout:?}|{factors:?}|{cos_sin_scale:?}|{yarn:?}"
                            );
                            let (rotary, cos, sin) = if let Some(entry) = rotary_cache.get(&cache_key)
                            {
                                (entry.0.clone(), entry.1.clone(), entry.2.clone())
                            } else {
                                let rotary = if let Some(y) = yarn {
                                    Rotary::new_yarn(*rotary_width, *base, *scale, *y, *layout)?
                                } else {
                                    let f_param = match factors {
                                        RotaryFactors::Static { source } => {
                                            Some(self.param(source)?)
                                        }
                                        _ => None,
                                    };
                                    Rotary::new(
                                        *rotary_width,
                                        *base,
                                        *scale,
                                        *layout,
                                        f_param,
                                        *cos_sin_scale,
                                    )?
                                };
                                let (cos, sin) = rotary.phases(ascope, &positions_2d)?;
                                rotary_cache.insert(
                                    cache_key,
                                    (rotary.clone(), cos.clone(), sin.clone()),
                                );
                                (rotary, cos, sin)
                            };
                            q = rotary.rotate(ascope, &q, &cos, &sin, layer.heads)?;
                            k = rotary.rotate(ascope, &k, &cos, &sin, layer.kv_heads)?;
                        }
                        EncoderPosEncoding::SymmetricAlibi { max_bias } => {
                            attn_bias = Some(build_symmetric_alibi_bias(
                                ascope,
                                &positions_1d,
                                layer.heads,
                                *max_bias,
                            )?);
                        }
                        EncoderPosEncoding::T5RelativeBias {
                            table,
                            num_buckets,
                            max_distance,
                        } => {
                            let table_param = self.param(table)?;
                            attn_bias = Some(build_t5_relative_bias(
                                ascope,
                                &positions_1d,
                                &positions_1d,
                                &table_param,
                                *num_buckets,
                                *max_distance,
                                true,
                            )?);
                        }
                    }

                    if let Some(window) = layer.symmetric_window {
                        let half = (window / 2) as i64;
                        let q_pos =
                            ascope.onnx("Unsqueeze", &[(&positions_1d).into(), Input::Ints(&[1])], &[])?;
                        let k_pos =
                            ascope.onnx("Unsqueeze", &[(&positions_1d).into(), Input::Ints(&[0])], &[])?;
                        let diff = ascope.onnx("Sub", &[(&q_pos).into(), (&k_pos).into()], &[])?;
                        let abs_diff = ascope.onnx("Abs", &[(&diff).into()], &[])?;
                        let keep =
                            ascope.onnx("LessOrEqual", &[(&abs_diff).into(), Input::I64(half)], &[])?;
                        let keep_4d =
                            ascope.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[0, 1])], &[])?;
                        attn_bias = Some(match attn_bias {
                            None => keep_4d,
                            Some(existing) => ascope.onnx(
                                "Where",
                                &[
                                    (&keep_4d).into(),
                                    (&existing).into(),
                                    Input::F32(f32::NEG_INFINITY),
                                ],
                                &[],
                            )?,
                        });
                    }

                    let mut inputs = vec![(&q).into(), (&k).into(), (&v).into()];
                    if let Some(mask) = &attn_bias {
                        inputs.push(mask.into());
                    }
                    let ctx = ascope.onnx(
                        "Attention",
                        &inputs,
                        &[
                            ("is_causal", Attribute::Int(0)),
                            ("scale", Attribute::Float(layer.attention_scale)),
                        ],
                    )?;
                    let ctx = ascope.onnx(
                        "Transpose",
                        &[(&ctx).into()],
                        &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                    )?;
                    let ctx = ascope
                        .reshape_to(&ctx, &[1, -1, (layer.heads * layer.head_width) as i64])?;
                    self.make_linear(&layer.attn_out)?.forward(ascope, ctx)
                })?;

                let post_attn = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => {
                        let sum = lscope.add(&attn_out, &residual_attn)?;
                        let normed = match &layer.attn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, sum)?,
                            None => sum,
                        };
                        if let Some(norm2) = &layer.attn_norm_2 {
                            let sum2 = lscope.add(&normed, &residual_attn)?;
                            self.apply_norm(lscope, norm2, sum2)?
                        } else {
                            normed
                        }
                    }
                    EncoderNormPlacement::PreNorm => lscope.add(&attn_out, &residual_attn)?,
                    EncoderNormPlacement::PreAndPostNorm => {
                        let normed = match &layer.attn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, attn_out)?,
                            None => attn_out,
                        };
                        lscope.add(&normed, &residual_attn)?
                    }
                };

                // 2. FFN sublayer
                let ffn_in = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => post_attn.clone(),
                    EncoderNormPlacement::PreNorm | EncoderNormPlacement::PreAndPostNorm => {
                        match &layer.ffn_norm {
                            Some(norm) => self.apply_norm(lscope, norm, post_attn.clone())?,
                            None => post_attn.clone(),
                        }
                    }
                };
                let ffn_out = lscope.with_scope("ffn", |fscope| {
                    let ffn_in = if let Some((dw_w, dw_b)) = &layer.ffn_pre_dwconv {
                        let p = self.param(dw_w)?;
                        let k = *p.binding().logical_shape.last().unwrap_or(&7) as i64;
                        let pad = k / 2;
                        let w_raw = read_parameter(fscope, &p, DataType::Float32)?;
                        let w_3d = fscope.reshape_to(&w_raw, &[self.def.hidden as i64, 1, k])?;
                        let x_bct = fscope.onnx(
                            "Transpose",
                            &[(&ffn_in).into()],
                            &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                        )?;
                        let conv_in = if let Some(bk) = dw_b {
                            let b = read_parameter(fscope, &self.param(bk)?, DataType::Float32)?;
                            fscope.onnx(
                                "Conv",
                                &[(&x_bct).into(), (&w_3d).into(), (&b).into()],
                                &[
                                    ("group", Attribute::Int(self.def.hidden as i64)),
                                    ("pads", Attribute::Ints(vec![pad, pad])),
                                ],
                            )?
                        } else {
                            fscope.onnx(
                                "Conv",
                                &[(&x_bct).into(), (&w_3d).into()],
                                &[
                                    ("group", Attribute::Int(self.def.hidden as i64)),
                                    ("pads", Attribute::Ints(vec![pad, pad])),
                                ],
                            )?
                        };
                        fscope.onnx(
                            "Transpose",
                            &[(&conv_in).into()],
                            &[("perm", Attribute::Ints(vec![0, 2, 1]))],
                        )?
                    } else {
                        ffn_in
                    };
                    self.apply_ffn(fscope, &layer.ffn, ffn_in)
                })?;
                let mut layer_out = match self.def.norm_placement {
                    EncoderNormPlacement::PostNorm => {
                        let sum = lscope.add(&ffn_out, &post_attn)?;
                        match &layer.ffn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, sum)?,
                            None => sum,
                        }
                    }
                    EncoderNormPlacement::PreNorm => lscope.add(&ffn_out, &post_attn)?,
                    EncoderNormPlacement::PreAndPostNorm => {
                        let normed = match &layer.ffn_post_norm {
                            Some(norm) => self.apply_norm(lscope, norm, ffn_out)?,
                            None => ffn_out,
                        };
                        lscope.add(&normed, &post_attn)?
                    }
                };

                // 3. Optional EmbeddingGemma2 per-layer gated input + layer_output_scale
                if let (Some(ple_layer), Some(ple_tensor)) =
                    (&layer.per_layer_embed, &per_layer_all)
                {
                    layer_out = lscope.with_scope("per_layer_embed", |pscope| {
                        let gate = self
                            .make_linear(&ple_layer.inp_gate)?
                            .forward(pscope, layer_out.clone())?;
                        let gate = Activation::GeluTanh.forward(pscope, gate)?;
                        let idx = pscope.onnx(
                            "Constant",
                            &[],
                            &[(
                                "value",
                                Attribute::Tensor(TensorData::from_raw(
                                    DataType::Int64,
                                    vec![],
                                    (i as i64).to_le_bytes().to_vec(),
                                )),
                            )],
                        )?;
                        let inp_i = pscope.onnx(
                            "Gather",
                            &[ple_tensor.into(), (&idx).into()],
                            &[("axis", Attribute::Int(2))],
                        )?;
                        let mul = pscope.mul(&gate, &inp_i)?;
                        let proj = self.make_linear(&ple_layer.proj)?.forward(pscope, mul)?;
                        let normed = self.apply_norm(pscope, &ple_layer.post_norm, proj)?;
                        let sum = pscope.add(&layer_out, &normed)?;
                        let scale = read_parameter(
                            pscope,
                            &self.param(&ple_layer.out_scale)?,
                            DataType::Float32,
                        )?;
                        pscope.mul(&sum, &scale)
                    })?;
                }

                Ok(layer_out)
            })?;
        }

        // Final normalization + output head
        let (final_out, output_name, output_dim, is_diffusion, output_vocab) =
            graph.ops().with_scope("encoder/head", |scope| {
                if let Some(norm) = &self.def.final_norm {
                    x = self.apply_norm(scope, norm, x)?;
                }
                match &self.def.head {
                    EncoderHead::HiddenStates {
                        projections,
                        output_dim,
                    } => {
                        for proj in projections {
                            x = self.make_linear(proj)?.forward(scope, x)?;
                        }
                        Ok((x, "hidden_states".to_string(), *output_dim, false, None))
                    }
                    EncoderHead::MaskedDiffusionLm {
                        output,
                        output_vocab,
                    } => {
                        let logits = self.make_linear(output)?.forward(scope, x)?;
                        Ok((
                            logits,
                            "logits".to_string(),
                            *output_vocab,
                            true,
                            Some(*output_vocab),
                        ))
                    }
                }
            })?;

        graph.output(&output_name, &final_out)?;
        let built_graph = graph.finish()?;
        let source_bindings: Vec<TensorBinding> = self.def.tensors.values().cloned().collect();
        Ok(BuiltEncoderModel {
            graph: built_graph,
            source_bindings,
            input_vocab: self.def.input_vocab,
            output_dim,
            max_sequence_length: max_seq,
            pooling: self.def.pooling,
            output_name,
            is_diffusion,
            output_vocab,
        })
    }

    /// Build the cross-attention causal T5 decoder graph for `t5` GGUFs.
    /// Inputs: `input_ids [1, dec_seq]`, `encoder_hidden_states [1, enc_seq, hidden]`,
    /// `past_key_values.{i}.{key,value} [1, kv_heads, past_len, head_width]`.
    /// Outputs: `logits [1, dec_seq, vocab]`, `present.{i}.{key,value}`.
    pub fn build_t5_decoder(
        &self,
        context_limit: Option<std::num::NonZeroUsize>,
        limits: Limits,
    ) -> Result<BuiltT5DecoderModel> {
        let dec = self
            .def
            .t5_decoder
            .as_ref()
            .ok_or_else(|| bad("model does not define a T5 cross-attention decoder"))?;
        if dec.layers.is_empty() {
            return Err(bad(
                "T5 cross-attention decoder requires at least one layer",
            ));
        }
        let max_seq = context_limit.map_or(self.def.context, |l| self.def.context.min(l.get()));
        let mut graph = GraphBuilder::new(limits);
        let dec_seq_sym = graph.symbol("dec_sequence")?;
        let enc_seq_sym = graph.symbol("enc_sequence")?;
        let past_seq_sym = graph.symbol("past_sequence")?;
        let input_ids = graph.input(
            "input_ids",
            DataType::Int64,
            vec![1usize.into(), dec_seq_sym],
        )?;
        let enc_hidden = graph.input(
            "encoder_hidden_states",
            DataType::Float32,
            vec![1usize.into(), enc_seq_sym, self.def.hidden.into()],
        )?;

        let mut past_kv = Vec::with_capacity(dec.layers.len());
        for i in 0..dec.layers.len() {
            let pk = graph.input(
                &format!("past_key_values.{i}.key"),
                DataType::Float32,
                vec![
                    1usize.into(),
                    dec.kv_heads.into(),
                    past_seq_sym,
                    dec.head_width.into(),
                ],
            )?;
            let pv = graph.input(
                &format!("past_key_values.{i}.value"),
                DataType::Float32,
                vec![
                    1usize.into(),
                    dec.kv_heads.into(),
                    past_seq_sym,
                    dec.head_width.into(),
                ],
            )?;
            past_kv.push((pk, pv));
        }

        // Dynamic past_len + dec_seq positions for causal T5 relative position bias.
        let (q_pos, k_pos) = {
            let mut op = graph.ops();
            let id_shape = op.shape(&input_ids)?;
            let dec_seq_1d = op.onnx(
                "Slice",
                &[
                    (&id_shape).into(),
                    Input::Ints(&[1]),
                    Input::Ints(&[2]),
                    Input::Ints(&[0]),
                ],
                &[],
            )?;
            let dec_seq = op.onnx("Squeeze", &[(&dec_seq_1d).into(), Input::Ints(&[0])], &[])?;
            let pk_shape = op.shape(&past_kv[0].0)?;
            let past_len_1d = op.onnx(
                "Slice",
                &[
                    (&pk_shape).into(),
                    Input::Ints(&[2]),
                    Input::Ints(&[3]),
                    Input::Ints(&[0]),
                ],
                &[],
            )?;
            let past_len = op.onnx("Squeeze", &[(&past_len_1d).into(), Input::Ints(&[0])], &[])?;
            let total_len = op.add(&past_len, &dec_seq)?;
            let q_pos = op.onnx(
                "Range",
                &[(&past_len).into(), (&total_len).into(), Input::I64(1)],
                &[],
            )?;
            let k_pos = op.onnx(
                "Range",
                &[Input::I64(0), (&total_len).into(), Input::I64(1)],
                &[],
            )?;
            (q_pos, k_pos)
        };

        let mut x = graph.ops().with_scope("decoder/embed", |scope| {
            read_parameter_rows(
                scope,
                &self.param(&self.def.embedding)?,
                &input_ids,
                DataType::Float32,
            )
        })?;

        let mut present_kv = Vec::with_capacity(dec.layers.len());
        let split_heads =
            |s: &mut OpBuilder<'_>, t: Value, n_h: usize, hw: usize| -> Result<Value> {
                let r = s.reshape_to(&t, &[1, -1, n_h as i64, hw as i64])?;
                s.onnx(
                    "Transpose",
                    &[(&r).into()],
                    &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                )
            };

        for (i, layer) in dec.layers.iter().enumerate() {
            let (next_x, pres_k, pres_v) =
                graph
                    .ops()
                    .with_scope(format!("decoder/layers/{i}"), |lscope| {
                        // 1. Causal self-attention with T5 relative bias + KV cache
                        let sa_in = self.apply_norm(lscope, &layer.self_norm, x.clone())?;
                        let (sa_out, pres_k, pres_v) = lscope.with_scope("self_attn", |s| {
                            let (q, k, v) = match &layer.self_qkv {
                                QkvWeights::Separate { query, key, value } => (
                                    self.make_linear(query)?.forward(s, sa_in.clone())?,
                                    self.make_linear(key)?.forward(s, sa_in.clone())?,
                                    self.make_linear(value)?.forward(s, sa_in)?,
                                ),
                                QkvWeights::Fused {
                                    projection,
                                    widths,
                                    output_biases,
                                } => {
                                    let qkv = self.make_linear(projection)?.forward(s, sa_in)?;
                                    let mut parts = s.onnx_multi(
                                        "Split",
                                        3,
                                        &[
                                            (&qkv).into(),
                                            Input::Ints(&[
                                                widths[0] as i64,
                                                widths[1] as i64,
                                                widths[2] as i64,
                                            ]),
                                        ],
                                        &[("axis", Attribute::Int(-1))],
                                    )?;
                                    let mut v = parts.pop().unwrap();
                                    let mut k = parts.pop().unwrap();
                                    let mut q = parts.pop().unwrap();
                                    if let Some([qb, kb, vb]) = output_biases {
                                        let qbv =
                                            read_parameter(s, &self.param(qb)?, DataType::Float32)?;
                                        let kbv =
                                            read_parameter(s, &self.param(kb)?, DataType::Float32)?;
                                        let vbv =
                                            read_parameter(s, &self.param(vb)?, DataType::Float32)?;
                                        q = s.add(&q, &qbv)?;
                                        k = s.add(&k, &kbv)?;
                                        v = s.add(&v, &vbv)?;
                                    }
                                    (q, k, v)
                                }
                            };
                            let mut q = split_heads(s, q, dec.heads, dec.head_width)?;
                            let mut k = split_heads(s, k, dec.kv_heads, dec.head_width)?;
                            let v = split_heads(s, v, dec.kv_heads, dec.head_width)?;
                            if let Some(qn) = &layer.self_q_norm {
                                q = RmsNorm::new(self.param(qn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, q)?;
                            }
                            if let Some(kn) = &layer.self_k_norm {
                                k = RmsNorm::new(self.param(kn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, k)?;
                            }
                            if let Some((rot_w, base, scale, layout)) = dec.self_rope {
                                let rotary = Rotary::new(
                                    rot_w.min(dec.head_width),
                                    base,
                                    scale,
                                    layout,
                                    None,
                                    1.0,
                                )?;
                                let q_pos_2d = s.onnx(
                                    "Unsqueeze",
                                    &[(&q_pos).into(), Input::Ints(&[0])],
                                    &[],
                                )?;
                                let (cos, sin) = rotary.phases(s, &q_pos_2d)?;
                                q = rotary.rotate(s, &q, &cos, &sin, dec.heads)?;
                                k = rotary.rotate(s, &k, &cos, &sin, dec.kv_heads)?;
                            }
                            let pres_k = s.onnx(
                                "Concat",
                                &[(&past_kv[i].0).into(), (&k).into()],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            let pres_v = s.onnx(
                                "Concat",
                                &[(&past_kv[i].1).into(), (&v).into()],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            let qp =
                                s.onnx("Unsqueeze", &[(&q_pos).into(), Input::Ints(&[1])], &[])?;
                            let kp =
                                s.onnx("Unsqueeze", &[(&k_pos).into(), Input::Ints(&[0])], &[])?;
                            let keep = s.onnx("LessOrEqual", &[(&kp).into(), (&qp).into()], &[])?;
                            let keep_4d =
                                s.onnx("Unsqueeze", &[(&keep).into(), Input::Ints(&[0, 1])], &[])?;
                            let mask = if let Some(rel_key) = &layer.self_rel_bias {
                                let rel_bias = build_t5_relative_bias(
                                    s,
                                    &q_pos,
                                    &k_pos,
                                    &self.param(rel_key)?,
                                    dec.num_buckets,
                                    dec.max_distance,
                                    false,
                                )?;
                                s.onnx(
                                    "Where",
                                    &[
                                        (&keep_4d).into(),
                                        (&rel_bias).into(),
                                        Input::F32(f32::NEG_INFINITY),
                                    ],
                                    &[],
                                )?
                            } else {
                                keep_4d
                            };
                            let ctx = s.onnx(
                                "Attention",
                                &[
                                    (&q).into(),
                                    (&pres_k).into(),
                                    (&pres_v).into(),
                                    (&mask).into(),
                                ],
                                &[
                                    ("is_causal", Attribute::Int(0)),
                                    ("scale", Attribute::Float(dec.attention_scale)),
                                ],
                            )?;
                            let ctx = s.onnx(
                                "Transpose",
                                &[(&ctx).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let ctx =
                                s.reshape_to(&ctx, &[1, -1, (dec.heads * dec.head_width) as i64])?;
                            let out = self.make_linear(&layer.self_o)?.forward(s, ctx)?;
                            Ok((out, pres_k, pres_v))
                        })?;
                        let x1 = lscope.add(&x, &sa_out)?;

                        // 2. Cross-attention over encoder_hidden_states
                        let ca_in = self.apply_norm(lscope, &layer.cross_norm, x1.clone())?;
                        let ca_out = lscope.with_scope("cross_attn", |s| {
                            let q = self.make_linear(&layer.cross_q)?.forward(s, ca_in)?;
                            let k = self
                                .make_linear(&layer.cross_k)?
                                .forward(s, enc_hidden.clone())?;
                            let v = self
                                .make_linear(&layer.cross_v)?
                                .forward(s, enc_hidden.clone())?;
                            let mut q = split_heads(s, q, dec.heads, dec.head_width)?;
                            let mut k = split_heads(s, k, dec.cross_kv_heads, dec.head_width)?;
                            let v = split_heads(s, v, dec.cross_kv_heads, dec.head_width)?;
                            if let Some(qn) = &layer.cross_q_norm {
                                q = RmsNorm::new(self.param(qn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, q)?;
                            }
                            if let Some(kn) = &layer.cross_k_norm {
                                k = RmsNorm::new(self.param(kn)?, dec.epsilon, DataType::Float32)?
                                    .forward(s, k)?;
                            }
                            let ctx = s.onnx(
                                "Attention",
                                &[(&q).into(), (&k).into(), (&v).into()],
                                &[
                                    ("is_causal", Attribute::Int(0)),
                                    ("scale", Attribute::Float(dec.attention_scale)),
                                ],
                            )?;
                            let ctx = s.onnx(
                                "Transpose",
                                &[(&ctx).into()],
                                &[("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
                            )?;
                            let ctx =
                                s.reshape_to(&ctx, &[1, -1, (dec.heads * dec.head_width) as i64])?;
                            self.make_linear(&layer.cross_o)?.forward(s, ctx)
                        })?;
                        let x2 = lscope.add(&x1, &ca_out)?;

                        // 3. FFN
                        let ffn_in = self.apply_norm(lscope, &layer.ffn_norm, x2.clone())?;
                        let ffn_out = lscope.with_scope("ffn", |fscope| {
                            self.apply_ffn(fscope, &layer.ffn, ffn_in)
                        })?;
                        let next_x = lscope.add(&x2, &ffn_out)?;
                        Ok((next_x, pres_k, pres_v))
                    })?;
            x = next_x;
            present_kv.push((pres_k, pres_v));
        }

        let logits = graph.ops().with_scope("decoder/head", |scope| {
            let normed = self.apply_norm(scope, &dec.output_norm, x)?;
            self.make_linear(&dec.output)?.forward(scope, normed)
        })?;
        graph.output("logits", &logits)?;
        for (i, (pk, pv)) in present_kv.iter().enumerate() {
            graph.output(&format!("present.{i}.key"), pk)?;
            graph.output(&format!("present.{i}.value"), pv)?;
        }
        let built_graph = graph.finish()?;
        let source_bindings: Vec<TensorBinding> = self.def.tensors.values().cloned().collect();
        Ok(BuiltT5DecoderModel {
            graph: built_graph,
            source_bindings,
            input_vocab: self.def.input_vocab,
            output_vocab: dec.output_vocab,
            max_sequence_length: max_seq,
            decoder_start_token_id: dec.decoder_start_token_id,
        })
    }
}

/// Compute symmetric bidirectional ALiBi bias `[1, heads, seq, seq]` = `-slope_h * |i - j|`.
fn build_symmetric_alibi_bias(
    op: &mut OpBuilder<'_>,
    positions_1d: &Value,
    heads: usize,
    max_bias: f32,
) -> Result<Value> {
    let n_log2_floor = (heads as f64).log2().floor() as u32;
    let n_pow2 = 1usize << n_log2_floor;
    let base_m0 = 2.0f64.powf(-(max_bias as f64) / (n_pow2 as f64));
    let base_m1 = 2.0f64.powf(-(max_bias as f64) / (2.0 * n_pow2 as f64));
    let mut slopes = Vec::with_capacity(heads);
    for h in 0..heads {
        let m = if h < n_pow2 {
            base_m0.powi((h + 1) as i32)
        } else {
            base_m1.powi((2 * (h - n_pow2) + 1) as i32)
        };
        slopes.push(-(m as f32));
    }
    let slope_td = TensorData::from_raw(
        DataType::Float32,
        vec![1, heads, 1, 1],
        slopes.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    let slope_val = op.onnx("Constant", &[], &[("value", Attribute::Tensor(slope_td))])?;
    let q_pos = op.onnx("Unsqueeze", &[positions_1d.into(), Input::Ints(&[1])], &[])?;
    let k_pos = op.onnx("Unsqueeze", &[positions_1d.into(), Input::Ints(&[0])], &[])?;
    let diff = op.onnx("Sub", &[(&q_pos).into(), (&k_pos).into()], &[])?;
    let abs_diff = op.onnx("Abs", &[(&diff).into()], &[])?;
    let dist = op.cast(&abs_diff, DataType::Float32)?;
    let dist_4d = op.onnx("Unsqueeze", &[(&dist).into(), Input::Ints(&[0, 1])], &[])?;
    op.mul(&slope_val, &dist_4d)
}

/// Exact T5 relative position bucket bias `[1, heads, q_len, k_len]`.
fn build_t5_relative_bias(
    op: &mut OpBuilder<'_>,
    q_pos_1d: &Value,
    k_pos_1d: &Value,
    table_param: &Parameter,
    num_buckets: usize,
    max_distance: usize,
    bidirectional: bool,
) -> Result<Value> {
    if num_buckets < 4 || max_distance < 2 {
        return Err(bad(format!(
            "T5 relative attention requires num_buckets >= 4 and max_distance >= 2, got ({num_buckets}, {max_distance})"
        )));
    }
    let qp = op.onnx("Unsqueeze", &[q_pos_1d.into(), Input::Ints(&[1])], &[])?;
    let kp = op.onnx("Unsqueeze", &[k_pos_1d.into(), Input::Ints(&[0])], &[])?;
    // relative_position = k_pos - q_pos
    let rel = op.onnx("Sub", &[(&kp).into(), (&qp).into()], &[])?;

    let (half, base_bucket, nonneg_rel) = if bidirectional {
        let half = (num_buckets / 2) as i64;
        let is_pos = op.onnx("Greater", &[(&rel).into(), Input::I64(0)], &[])?;
        let base = op.onnx(
            "Where",
            &[(&is_pos).into(), Input::I64(half), Input::I64(0)],
            &[],
        )?;
        let abs_rel = op.onnx("Abs", &[(&rel).into()], &[])?;
        (half, base, abs_rel)
    } else {
        let half = num_buckets as i64;
        let neg_rel = op.onnx("Neg", &[(&rel).into()], &[])?;
        let clamped = op.onnx("Max", &[(&neg_rel).into(), Input::I64(0)], &[])?;
        (
            half,
            op.onnx(
                "Constant",
                &[],
                &[(
                    "value",
                    Attribute::Tensor(TensorData::from_raw(
                        DataType::Int64,
                        vec![],
                        0i64.to_le_bytes().to_vec(),
                    )),
                )],
            )?,
            clamped,
        )
    };

    let max_exact = half / 2;
    let is_small = op.onnx("Less", &[(&nonneg_rel).into(), Input::I64(max_exact)], &[])?;
    // Safe log argument: max(nonneg_rel, 1)
    let safe_rel = op.onnx("Max", &[(&nonneg_rel).into(), Input::I64(1)], &[])?;
    let safe_f = op.cast(&safe_rel, DataType::Float32)?;
    let ratio = op.onnx(
        "Div",
        &[(&safe_f).into(), Input::F32(max_exact as f32)],
        &[],
    )?;
    let log_ratio = op.onnx("Log", &[(&ratio).into()], &[])?;
    let scale = (half - max_exact) as f32 / (max_distance as f32 / max_exact as f32).ln();
    let scaled = op.onnx("Mul", &[(&log_ratio).into(), Input::F32(scale)], &[])?;
    let floored = op.onnx("Floor", &[(&scaled).into()], &[])?;
    let shifted = op.onnx(
        "Add",
        &[(&floored).into(), Input::F32(max_exact as f32)],
        &[],
    )?;
    let log_bucket = op.cast(&shifted, DataType::Int64)?;
    let log_bucket = op.onnx("Min", &[(&log_bucket).into(), Input::I64(half - 1)], &[])?;
    let val_bucket = op.onnx(
        "Where",
        &[
            (&is_small).into(),
            (&nonneg_rel).into(),
            (&log_bucket).into(),
        ],
        &[],
    )?;
    let bucket_idx = op.add(&base_bucket, &val_bucket)?;

    // Gather from attn_rel_b [num_buckets, n_head] -> [q_len, k_len, n_head] -> [1, n_head, q_len, k_len]
    let table = read_parameter(op, table_param, DataType::Float32)?;
    let gathered = op.onnx(
        "Gather",
        &[(&table).into(), (&bucket_idx).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let transposed = op.onnx(
        "Transpose",
        &[(&gathered).into()],
        &[("perm", Attribute::Ints(vec![2, 0, 1]))],
    )?;
    op.onnx("Unsqueeze", &[(&transposed).into(), Input::Ints(&[0])], &[])
}
