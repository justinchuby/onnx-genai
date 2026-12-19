//! Dense, contiguous causal LFM3 text: gated short convolution and gated
//! full/local attention. Local KV retains only its declared attention window.
use super::{
    decoder::{BuiltModel, TaskOptions, head_major_decoder_abi},
    dense::{self, CausalAttentionMask, CausalAttentionOptions, KvValues, Rotary},
    embedding::TokenEmbedding,
    state_ports::{PortMode, group, port},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::{
        CausalDepthwiseConv, GatedMlp, Linear, Projection3, ProjectionValues, RmsNorm,
        ShortConvInputs, SlidingWindowMask, split_last,
    },
};
use nxrt_ir::DataType;
use nxrt_metadata::{LoopStatePair, SequenceInputKind, StatePortRole};
use std::collections::BTreeSet;

pub(crate) struct Attention {
    pub(crate) qkv: Projection3,
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_norm: RmsNorm,
    pub(crate) rotary: Rotary,
    pub(crate) gate: Option<Linear>,
    pub(crate) out: Linear,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_width: usize,
    pub(crate) cache_dtype: DataType,
    pub(crate) window: Option<SlidingWindowMask>,
}

impl Attention {
    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        positions: &Value,
    ) -> Result<ProjectionValues> {
        let p = self.qkv.forward(op, x.clone())?;
        let mut normalize = |v: Value, heads: usize, norm: &RmsNorm| {
            let v = op.reshape_to(&v, &[0, 0, heads as i64, self.head_width as i64])?;
            let v = norm.forward(op, v)?;
            op.reshape_to(&v, &[0, 0, -1])
        };
        let q = normalize(p.query, self.heads, &self.q_norm)?;
        let k = normalize(p.key, self.kv_heads, &self.k_norm)?;
        let (cos, sin) = self.rotary.phases(op, positions)?;
        let q = self.rotary.rotate(op, &q, &cos, &sin, self.heads)?;
        let k = self.rotary.rotate(op, &k, &cos, &sin, self.kv_heads)?;
        Ok(ProjectionValues {
            query: q,
            key: k,
            value: p.value,
        })
    }

    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: &Value,
        cache: KvValues,
    ) -> Result<(Value, KvValues)> {
        let p = self.project(op, &x, positions)?;
        let (context, mut cache) = dense::causal_attention(
            op,
            p.query,
            p.key,
            p.value,
            cache,
            CausalAttentionOptions {
                query_heads: self.heads,
                kv_heads: self.kv_heads,
                cache_dtype: self.cache_dtype,
                scale: None,
                softcap: None,
                sinks: None,
                mask: CausalAttentionMask::AppendOrder {
                    window: self.window.as_ref(),
                },
            },
        )?;
        if let Some(window) = &self.window {
            cache.key = window.retain_cache(op, &cache.key)?;
            cache.value = window.retain_cache(op, &cache.value)?;
        }
        Ok((self.finish(op, x, context)?, cache))
    }

    pub(crate) fn forward_fixed(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: &Value,
        write_start: &Value,
        fixed_mask: &Value,
        cache: KvValues,
    ) -> Result<(Value, KvValues)> {
        let p = self.project(op, &x, positions)?;
        let (ctx, cache) = super::fixed_attention::Geometry {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_width: self.head_width,
            cache_dtype: self.cache_dtype,
        }
        .forward(op, p, write_start, fixed_mask, cache)?;
        Ok((self.finish(op, x, ctx)?, cache))
    }

    pub(crate) fn forward_bidirectional(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        positions: &Value,
    ) -> Result<Value> {
        let p = self.project(op, &x, positions)?;
        let context = op.onnx(
            "Attention",
            &[(&p.query).into(), (&p.key).into(), (&p.value).into()],
            &[
                ("is_causal", nxrt_ir::Attribute::Int(0)),
                ("q_num_heads", nxrt_ir::Attribute::Int(self.heads as i64)),
                (
                    "kv_num_heads",
                    nxrt_ir::Attribute::Int(self.kv_heads as i64),
                ),
            ],
        )?;
        self.finish(op, x, context)
    }

    fn finish(&self, op: &mut OpBuilder<'_>, x: Value, context: Value) -> Result<Value> {
        let context = match &self.gate {
            Some(gate) => {
                let gate = gate.forward(op, x)?;
                let gate = op.unary("Sigmoid", &gate)?;
                let gate = op.onnx("Unsqueeze", &[(&gate).into(), Input::Ints(&[-1])], &[])?;
                let context =
                    op.reshape_to(&context, &[0, 0, self.heads as i64, self.head_width as i64])?;
                let gated = op.mul(&context, &gate)?;
                op.reshape_to(&gated, &[0, 0, -1])?
            }
            None => context,
        };
        self.out.forward(op, context)
    }
}

pub(crate) struct ShortConv {
    pub(crate) input: Linear,
    pub(crate) conv: CausalDepthwiseConv,
    pub(crate) out: Linear,
}

impl ShortConv {
    pub(crate) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        past: Value,
        hidden: usize,
    ) -> Result<(Value, Value)> {
        let bcx = self.input.forward(op, x)?;
        let pieces = split_last(op, &bcx, &[hidden; 3])?;
        let bx = op.mul(&pieces[0], &pieces[2])?;
        let bx = op.transpose(&bx, &[0, 2, 1])?;
        let y = self.conv.forward(
            op,
            ShortConvInputs {
                input: bx,
                past: Some(past),
            },
        )?;
        let conv = op.transpose(&y.output, &[0, 2, 1])?;
        let gated = op.mul(&pieces[1], &conv)?;
        Ok((self.out.forward(op, gated)?, y.present))
    }
}

pub(crate) enum Mixer {
    Attention(Box<Attention>),
    ShortConv(ShortConv),
}

pub(crate) struct Layer {
    pub(crate) pre_mixer: RmsNorm,
    pub(crate) pre_ffn: RmsNorm,
    pub(crate) sandwich: Option<(RmsNorm, RmsNorm)>,
    pub(crate) mixer: Mixer,
    pub(crate) ffn: GatedMlp,
}

pub(crate) struct Lfm3 {
    pub(crate) hidden: usize,
    pub(crate) context: usize,
    pub(crate) vocab: usize,
    pub(crate) embedding: Parameter,
    pub(crate) output: Linear,
    pub(crate) final_norm: RmsNorm,
    pub(crate) layers: Vec<Layer>,
    pub(crate) rotary_factors: TensorBinding,
    pub(crate) sources: Vec<TensorBinding>,
}

enum BoundMixer<'a> {
    Attention(&'a Attention, KvValues),
    ShortConv(&'a ShortConv, Value),
}

pub(crate) enum CacheProfile {
    Standard,
    PreferFixed,
    FixedWithResiduals,
}

impl Lfm3 {
    pub(crate) fn build_profile(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        profile: CacheProfile,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        let context = task.effective_context(self.context);
        let fixed_kv = !matches!(profile, CacheProfile::Standard)
            && (1..=131_072).contains(&context)
            && self
                .layers
                .iter()
                .any(|l| matches!(&l.mixer, Mixer::Attention(_)));
        if matches!(profile, CacheProfile::FixedWithResiduals) && !fixed_kv {
            return Err(crate::MobiusError::InvalidArgument(format!(
                "fixed KV requires an attention layer and context in 1..=131072, got context {context}. Reduce the context or use the standard cache profile"
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let input = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?
            }
            SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![1.into(), tokens, self.hidden.into()],
            )?,
        };
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), tokens])?;
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };
        let mut groups = Vec::new();
        let mut mixers = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let (mixer, state_group) = match &layer.mixer {
                Mixer::Attention(m) if fixed_kv => {
                    let shape = [1, m.kv_heads as i64, context as i64, m.head_width as i64];
                    let (key, mut k) = port(
                        &mut graph,
                        i,
                        "key",
                        &shape,
                        m.cache_dtype,
                        PortMode::Fixed(0),
                    )?;
                    let (value, mut v) = port(
                        &mut graph,
                        i,
                        "value",
                        &shape,
                        m.cache_dtype,
                        PortMode::Fixed(0),
                    )?;
                    k.role = Some(StatePortRole::Key);
                    v.role = Some(StatePortRole::Value);
                    let mut cache = group(format!("lfm3.{i}.kv"), vec![k, v], false);
                    cache.kind = nxrt_metadata::StateKind::FullAttention;
                    cache.layout = "head_major_bnsh".into();
                    cache.aliasing = nxrt_metadata::StateAliasing::Permitted;
                    (BoundMixer::Attention(m, KvValues { key, value }), cache)
                }
                Mixer::Attention(m) => {
                    let shape = [1, m.kv_heads as i64, 0, m.head_width as i64];
                    let mode = |role| match &m.window {
                        Some(window) => PortMode::Bounded {
                            axis: 2,
                            name: "local_past_tokens",
                            max: window.width().min(context),
                        },
                        None => PortMode::Append { max: context, role },
                    };
                    let (key, k) = port(
                        &mut graph,
                        i,
                        "key",
                        &shape,
                        m.cache_dtype,
                        mode(StatePortRole::Key),
                    )?;
                    let (value, v) = port(
                        &mut graph,
                        i,
                        "value",
                        &shape,
                        m.cache_dtype,
                        mode(StatePortRole::Value),
                    )?;
                    (
                        BoundMixer::Attention(m, KvValues { key, value }),
                        group(format!("lfm3.{i}.kv"), vec![k, v], m.window.is_none()),
                    )
                }
                Mixer::ShortConv(m) => {
                    let (past, p) = port(
                        &mut graph,
                        i,
                        "shortconv",
                        &[1, self.hidden as i64, m.conv.history_width() as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    (
                        BoundMixer::ShortConv(m, past),
                        group(format!("lfm3.{i}.shortconv"), vec![p], false),
                    )
                }
            };
            groups.push(state_group);
            mixers.push(mixer);
        }
        let mut op = graph.ops();
        let fixed_kv_ctx = if fixed_kv {
            let super::fixed_attention::Positions {
                write_start,
                cache_pos,
                q_pos,
                causal_mask,
            } = super::fixed_attention::Positions::new(&mut op, &positions, context)?;
            let mut window_masks = std::collections::BTreeMap::new();
            for layer in &self.layers {
                if let Mixer::Attention(m) = &layer.mixer
                    && let Some(window) = &m.window
                {
                    let w = window.width();
                    if let std::collections::btree_map::Entry::Vacant(e) = window_masks.entry(w) {
                        let lo = op.onnx("Sub", &[(&q_pos).into(), Input::I64(w as i64)], &[])?;
                        let in_win =
                            op.onnx("Greater", &[(&cache_pos).into(), (&lo).into()], &[])?;
                        let wmask =
                            op.onnx("And", &[(&causal_mask).into(), (&in_win).into()], &[])?;
                        e.insert(wmask);
                    }
                }
            }
            Some((write_start, causal_mask, window_masks))
        } else {
            None
        };
        let mut hidden = match task.sequence_source {
            SequenceInputKind::TokenIds => op.with_scope("model/embed_tokens", |op| {
                TokenEmbedding::new(self.embedding.clone())?.forward(op, input)
            })?,
            SequenceInputKind::InputsEmbeds => input,
        };
        let mut presents = Vec::new();
        let mut edges = Vec::new();
        let hidden = op.with_scope("model", |op| {
            for (layer_idx, ((layer, mixer), state_group)) in
                self.layers.iter().zip(mixers).zip(&groups).enumerate()
            {
                let (next_hidden, states) = op.with_scope(format!("layers.{layer_idx}"), |op| {
                    let x = op.with_scope("input_layernorm", |op| {
                        layer.pre_mixer.forward(op, hidden.clone())
                    })?;
                    let (mut y, states) = match mixer {
                        BoundMixer::Attention(m, past) => {
                            let (y, cache) = op.with_scope("self_attn", |op| {
                                if let Some((write_start, causal_mask, window_masks)) =
                                    fixed_kv_ctx.as_ref()
                                {
                                    let mask = match &m.window {
                                        Some(w) => &window_masks[&w.width()],
                                        None => causal_mask,
                                    };
                                    m.forward_fixed(op, x, &positions, write_start, mask, past)
                                } else {
                                    m.forward(op, x, &positions, past)
                                }
                            })?;
                            (y, vec![cache.key, cache.value])
                        }
                        BoundMixer::ShortConv(m, past) => {
                            let (y, history) = op.with_scope("short_conv", |op| {
                                m.forward(op, x, past, self.hidden)
                            })?;
                            (y, vec![history])
                        }
                    };
                    if let Some((post, _)) = &layer.sandwich {
                        y = op.with_scope("post_mixer_layernorm", |op| post.forward(op, y))?;
                    }
                    let mid = op.add(&hidden, &y)?;
                    let x = op.with_scope("post_attention_layernorm", |op| {
                        layer.pre_ffn.forward(op, mid.clone())
                    })?;
                    let mut y = op.with_scope("mlp", |op| layer.ffn.forward(op, x))?;
                    if let Some((_, post)) = &layer.sandwich {
                        y =
                            op.with_scope("post_feedforward_layernorm", |op| post.forward(op, y))?;
                    }
                    Ok((op.add(&mid, &y)?, states))
                })?;
                presents.extend(state_group.ports.iter().zip(states));
                hidden = next_hidden;
                if matches!(profile, CacheProfile::FixedWithResiduals) {
                    edges.push(hidden.clone());
                }
            }
            op.with_scope("norm", |op| self.final_norm.forward(op, hidden))
        })?;
        let logits = op.with_scope("lm_head", |op| {
            let logits_hidden = if let Some(indices) = &logits_indices {
                op.onnx(
                    "Gather",
                    &[(&hidden).into(), indices.into()],
                    &[("axis", nxrt_ir::Attribute::Int(1))],
                )?
            } else {
                hidden.clone()
            };
            self.output.forward(op, logits_hidden)
        })?;
        let residuals = edges
            .iter()
            .map(|edge| graph.check(edge))
            .collect::<Result<Vec<_>>>()?;
        graph.output("logits", &logits)?;
        graph.output("last_hidden_state", &hidden)?;
        for (p, present) in presents {
            graph.output(&p.output, &present)?;
        }
        let names: BTreeSet<_> = groups.iter().map(|g| g.name.clone()).collect();
        for group in &mut groups {
            group.capabilities.cascade = names
                .iter()
                .filter(|n| **n != group.name)
                .cloned()
                .collect();
        }
        let (kv, recurrent): (Vec<_>, Vec<_>) = groups
            .iter()
            .flat_map(|g| &g.ports)
            .cloned()
            .partition(|p| p.role.is_some());
        let mut decoder = head_major_decoder_abi(task.sequence_source, &kv);
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.state_groups = groups;
        decoder.state_pairs = Some(
            recurrent
                .into_iter()
                .map(|p| LoopStatePair {
                    input: p.input,
                    output: p.output,
                })
                .collect(),
        );
        Ok((
            BuiltModel {
                graph: graph.finish()?,
                decoder,
                source_bindings: self.sources.clone(),
                input_embedding: self.embedding.binding().clone(),
                input_vocab: self.vocab,
                output_vocab: self.vocab,
                max_sequence_length: context,
            },
            residuals,
        ))
    }
}
