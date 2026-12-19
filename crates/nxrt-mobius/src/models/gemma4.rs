// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Causal Gemma 4 text decoder supporting all upstream `llama.cpp` variants:
//! Dense (31B / 12B), MoE (26B-A4B parallel dense + routed experts with custom
//! scaled RMS router and per-expert `ffn_down_exps.scale`), and Edge (E2B / E4B
//! Per-Layer Embeddings + KV-cache sharing).
use super::{
    decoder::{BuiltModel, TaskOptions, head_major_decoder_abi},
    dense::{self, CausalAttentionMask, CausalAttentionOptions, KvValues, Rotary},
    embedding::TokenEmbedding,
    state_ports::{PortMode, group, port},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::TensorBinding,
    nn::{
        Activation, GatedMlp, Linear, Projection3, RmsNorm, RoutedMlp, SlidingWindowMask, Softcap,
        read_parameter,
    },
};
use nxrt_ir::{Attribute, DataType};
use nxrt_metadata::{SequenceInputKind, StatePortRole};
use std::collections::BTreeSet;

fn weightless_rms_norm(op: &mut OpBuilder<'_>, input: Value, epsilon: f32) -> Result<Value> {
    let sq = op.mul(&input, &input)?;
    let mean = op.onnx(
        "ReduceMean",
        &[Input::Value(&sq), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let var_eps = op.onnx("Add", &[Input::Value(&mean), Input::F32(epsilon)], &[])?;
    let denom = op.unary("Sqrt", &var_eps)?;
    op.div(&input, &denom)
}

/// Build an additive 2D attention mask `[T_q, T_kv]` for a KV-shared Gemma 4
/// layer attending to an earlier layer's already-updated `[B, H_kv, T_kv, D]`
/// `present_k` / `present_v` cache. Query row `i` sits at key position
/// `T_kv - T_q + i + shift`; `shift` is the [`OutputRowBlock::shift`] of a
/// pruned row block and zero otherwise.
fn shared_kv_causal_mask(
    op: &mut OpBuilder<'_>,
    q_4d: &Value,
    k_4d: &Value,
    window: Option<usize>,
    shift: Option<&Value>,
) -> Result<Value> {
    let q_shape = op.shape(q_4d)?;
    let k_shape = op.shape(k_4d)?;
    let t_q = op.onnx("Gather", &[(&q_shape).into(), Input::I64(2)], &[])?;
    let t_kv = op.onnx("Gather", &[(&k_shape).into(), Input::I64(2)], &[])?;
    let mut past_len = op.sub(&t_kv, &t_q)?;
    if let Some(shift) = shift {
        past_len = op.add(&past_len, shift)?;
    }
    let q_idx = op.onnx("Range", &[Input::I64(0), (&t_q).into(), Input::I64(1)], &[])?;
    let q_pos = op.add(&q_idx, &past_len)?;
    let k_pos = op.onnx(
        "Range",
        &[Input::I64(0), (&t_kv).into(), Input::I64(1)],
        &[],
    )?;
    let q_col = op.onnx("Unsqueeze", &[(&q_pos).into(), Input::Ints(&[1])], &[])?;
    let k_row = op.onnx("Unsqueeze", &[(&k_pos).into(), Input::Ints(&[0])], &[])?;
    // Visible iff k_pos <= q_pos (i.e. NOT (k_pos > q_pos))
    let future = op.onnx("Greater", &[(&k_row).into(), (&q_col).into()], &[])?;
    let mut visible = op.unary("Not", &future)?;
    if let Some(w) = window {
        let diff = op.sub(&q_col, &k_row)?;
        let within = op.onnx("Less", &[(&diff).into(), Input::I64(w as i64)], &[])?;
        visible = op.onnx("And", &[(&visible).into(), (&within).into()], &[])?;
    }
    op.onnx(
        "Where",
        &[
            (&visible).into(),
            Input::F32(0.0),
            Input::F32(f32::NEG_INFINITY),
        ],
        &[],
    )
}

/// The contiguous query rows that layers after the last KV-producing layer
/// still compute once `logits_indices` selects the output rows: those layers
/// feed no cache, so only rows that reach the vocabulary projection matter.
struct OutputRowBlock {
    /// `s + [0, R)` for the `R` requested rows, where `s` is the first requested
    /// row clamped so the block fits the chunk. Shaped like `logits_indices`.
    rows: Value,
    /// The requested rows relative to `s`. A row outside the block maps to an
    /// out-of-range index, which the vocabulary `Gather` rejects instead of
    /// returning another row's logits.
    logits_indices: Value,
    /// `s + R - T`: added to the shared layers' causal frontier so block row `i`
    /// attends exactly as chunk row `s + i` does.
    shift: Value,
}

/// A contiguous block keeps every shape static and the shared layers'
/// bottom-right causal alignment exact once shifted by [`OutputRowBlock::shift`].
fn output_row_block(
    op: &mut OpBuilder<'_>,
    hidden: &Value,
    indices: &Value,
) -> Result<OutputRowBlock> {
    let hidden_shape = op.shape(hidden)?;
    let tokens = op.onnx("Gather", &[(&hidden_shape).into(), Input::I64(1)], &[])?;
    let index_shape = op.shape(indices)?;
    let requested = op.onnx("Gather", &[(&index_shape).into(), Input::I64(0)], &[])?;
    let negative = op.onnx("Less", &[indices.into(), Input::I64(0)], &[])?;
    let wrapped = op.add(indices, &tokens)?;
    let absolute = op.onnx(
        "Where",
        &[(&negative).into(), (&wrapped).into(), indices.into()],
        &[],
    )?;
    let first = op.onnx(
        "ReduceMin",
        &[(&absolute).into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let last_start = op.sub(&tokens, &requested)?;
    let last_start = op.onnx("Max", &[(&last_start).into(), Input::I64(0)], &[])?;
    let start = op.onnx("Max", &[(&first).into(), Input::I64(0)], &[])?;
    let start = op.onnx("Min", &[(&start).into(), (&last_start).into()], &[])?;
    let zeros = op.onnx("Mul", &[indices.into(), Input::I64(0)], &[])?;
    let ones = op.onnx("Add", &[(&zeros).into(), Input::I64(1)], &[])?;
    let counts = op.onnx("CumSum", &[(&ones).into(), Input::I64(0)], &[])?;
    let offsets = op.onnx("Sub", &[(&counts).into(), Input::I64(1)], &[])?;
    let rows = op.add(&offsets, &start)?;
    let relative = op.sub(&absolute, &start)?;
    let before = op.onnx("Less", &[(&relative).into(), Input::I64(0)], &[])?;
    let logits_indices = op.onnx(
        "Where",
        &[(&before).into(), (&requested).into(), (&relative).into()],
        &[],
    )?;
    let end = op.add(&start, &requested)?;
    let shift = op.sub(&end, &tokens)?;
    Ok(OutputRowBlock {
        rows,
        logits_indices,
        shift,
    })
}

pub(crate) enum Gemma4KvSource {
    /// Own KV cache (`has_kv(il) == true`): fused or separate Q/K/V, where `v_proj`
    /// may be omitted (`use_alternative_attention`: reuse raw K before K-norm as V).
    Own { qkv: Gemma4Qkv, k_norm: RmsNorm },
    /// KV-shared layer (`has_kv(il) == false`): only projects Q and attends to
    /// `source_layer`'s updated `(present_k, present_v)`.
    Shared { q_proj: Linear, source_layer: usize },
}

pub(crate) enum Gemma4Qkv {
    Fused(Projection3),
    Separate {
        q: Linear,
        k: Linear,
        v: Option<Linear>,
    },
}

pub(crate) struct Gemma4Attention {
    pub(crate) kv: Gemma4KvSource,
    pub(crate) q_norm: RmsNorm,
    pub(crate) rotary: Rotary,
    pub(crate) out: Linear,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_width: usize,
    pub(crate) epsilon: f32,
    pub(crate) cache_dtype: DataType,
    pub(crate) window: Option<SlidingWindowMask>,
}

pub(crate) enum Gemma4Ffn {
    Dense {
        pre_norm: RmsNorm,
        mlp: GatedMlp,
    },
    ParallelDenseMoe {
        dense_pre_norm: RmsNorm,
        dense_mlp: GatedMlp,
        dense_post_norm: RmsNorm,
        moe_pre_norm: RmsNorm,
        router_scale: Parameter,
        moe: Box<RoutedMlp>,
        moe_post_norm: RmsNorm,
    },
}

pub(crate) struct Gemma4PleLayer {
    pub(crate) inp_gate: Linear,
    pub(crate) proj: Linear,
    pub(crate) post_norm: RmsNorm,
}

pub(crate) struct Gemma4PleModel {
    pub(crate) dim: usize,
    pub(crate) tok_embd: Parameter,
    pub(crate) model_proj: Linear,
    pub(crate) proj_norm: Parameter,
}

pub(crate) struct Gemma4Layer {
    pub(crate) attn_norm: RmsNorm,
    pub(crate) attn: Gemma4Attention,
    pub(crate) attn_post_norm: RmsNorm,
    pub(crate) ffn: Gemma4Ffn,
    pub(crate) ffn_post_norm: RmsNorm,
    pub(crate) ple: Option<Gemma4PleLayer>,
    pub(crate) out_scale: Option<Parameter>,
}

pub(crate) struct Gemma4 {
    pub(crate) hidden: usize,
    pub(crate) context: usize,
    pub(crate) vocab: usize,
    pub(crate) epsilon: f32,
    pub(crate) embedding: Parameter,
    pub(crate) ple: Option<Gemma4PleModel>,
    pub(crate) output_norm: RmsNorm,
    pub(crate) output: Linear,
    pub(crate) final_softcap: Option<Softcap>,
    pub(crate) layers: Vec<Gemma4Layer>,
    pub(crate) rotary_factors: Option<TensorBinding>,
    pub(crate) sources: Vec<TensorBinding>,
}

impl Gemma4 {
    /// True when every own-KV Gemma 4 layer stores Float32 caches so the
    /// standard ONNX `attention_mask` (`Int64 [1, total_tokens]`, binary
    /// right-padded prefix) can feed fixed-capacity opset-25 `Attention`
    /// directly without intervening past-cache casts: own layers via
    /// `Attention(..., attn_mask, past_k, past_v)` with `is_causal = 1` +
    /// optional `left_window_size`, and KV-shared layers via
    /// `Attention(q, k, v, None, None, None, nonpad_kv_seqlen)` driven by
    /// `ReduceSum(attention_mask, axes=[1], keepdims=0)`. Narrow-dtype caches
    /// keep `PortMode::Bounded` on sliding-window layers instead of expanding
    /// to full-context append storage.
    pub(crate) fn supports_attention_mask(&self) -> bool {
        self.layers.iter().all(|l| {
            !matches!(l.attn.kv, Gemma4KvSource::Own { .. })
                || l.attn.cache_dtype == DataType::Float32
        })
    }

    pub(crate) fn build_with_inputs(
        &self,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
    ) -> Result<BuiltModel> {
        let context = task.effective_context(self.context);
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        if self.ple.is_some() && task.sequence_source != SequenceInputKind::TokenIds {
            return Err(MobiusError::InvalidArgument(
                "Gemma 4 with Per-Layer Embeddings (n_embd_per_layer > 0) requires TokenIds input"
                    .into(),
            ));
        }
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

        let fixed_capacity_kv = attention_mask.is_some();
        let mut groups = Vec::new();
        let mut past_caches: Vec<Option<KvValues>> = Vec::with_capacity(self.layers.len());
        let mut group_idx_by_layer: Vec<Option<usize>> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            match &layer.attn.kv {
                Gemma4KvSource::Own { .. } => {
                    let shape = [
                        1,
                        layer.attn.kv_heads as i64,
                        0,
                        layer.attn.head_width as i64,
                    ];
                    let use_append = fixed_capacity_kv || layer.attn.window.is_none();
                    let mode = |role| match (&layer.attn.window, use_append) {
                        (Some(window), false) => PortMode::Bounded {
                            axis: 2,
                            name: "local_past_tokens",
                            max: window.width().min(context),
                        },
                        _ => PortMode::Append { max: context, role },
                    };
                    let (key, k_meta) = port(
                        &mut graph,
                        i,
                        "key",
                        &shape,
                        layer.attn.cache_dtype,
                        mode(StatePortRole::Key),
                    )?;
                    let (value, v_meta) = port(
                        &mut graph,
                        i,
                        "value",
                        &shape,
                        layer.attn.cache_dtype,
                        mode(StatePortRole::Value),
                    )?;
                    let g_idx = groups.len();
                    groups.push(group(
                        format!("gemma4.{i}.kv"),
                        vec![k_meta, v_meta],
                        use_append,
                    ));
                    group_idx_by_layer.push(Some(g_idx));
                    past_caches.push(Some(KvValues { key, value }));
                }
                Gemma4KvSource::Shared { .. } => {
                    group_idx_by_layer.push(None);
                    past_caches.push(None);
                }
            }
        }

        let mut op = graph.ops();
        let has_shared_kv = self
            .layers
            .iter()
            .any(|l| matches!(l.attn.kv, Gemma4KvSource::Shared { .. }));
        let attn_mask_4d = if let Some(mask) = &attention_mask {
            let bool_mask = op.cast(mask, DataType::Bool)?;
            Some(op.onnx(
                "Unsqueeze",
                &[Input::Value(&bool_mask), Input::Ints(&[1, 2])],
                &[],
            )?)
        } else {
            None
        };
        let valid_len_1d = if let (Some(mask), true) = (&attention_mask, has_shared_kv) {
            Some(op.onnx(
                "ReduceSum",
                &[Input::Value(mask), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )?)
        } else {
            None
        };
        let mut hidden = match task.sequence_source {
            SequenceInputKind::TokenIds => {
                let raw = op.with_scope("model/embed_tokens", |op| {
                    TokenEmbedding::new(self.embedding.clone())?.forward(op, input.clone())
                })?;
                let gain = (self.hidden as f32).sqrt();
                op.onnx("Mul", &[(&raw).into(), Input::F32(gain)], &[])?
            }
            SequenceInputKind::InputsEmbeds => input.clone(),
        };

        // Optional Per-Layer Embeddings (`gemma4.cpp:193-219,583-606`)
        let ple_all = if let Some(ple) = &self.ple {
            let n_layers = self.layers.len() as i64;
            let ple_dim = ple.dim as i64;
            let ple_tok = op.with_scope("model/ple_embed", |op| {
                let raw = TokenEmbedding::new(ple.tok_embd.clone())?.forward(op, input.clone())?;
                let scale = (ple.dim as f32).sqrt() / std::f32::consts::SQRT_2;
                let scaled = op.onnx("Mul", &[(&raw).into(), Input::F32(scale)], &[])?;
                op.reshape_to(&scaled, &[0, 0, n_layers, ple_dim])
            })?;
            let ple_proj = op.with_scope("model/ple_proj", |op| {
                let proj = ple.model_proj.forward(op, hidden.clone())?;
                let proj = op.reshape_to(&proj, &[0, 0, n_layers, ple_dim])?;
                let proj_eps = self.epsilon * (self.hidden as f32);
                let norm_w = read_parameter(op, &ple.proj_norm, DataType::Float32)?;
                let norm_w = op.onnx(
                    "Mul",
                    &[
                        (&norm_w).into(),
                        Input::F32(std::f32::consts::FRAC_1_SQRT_2),
                    ],
                    &[],
                )?;
                op.onnx(
                    "RMSNormalization",
                    &[(&proj).into(), (&norm_w).into()],
                    &[
                        ("axis", Attribute::Int(-1)),
                        ("epsilon", Attribute::Float(proj_eps)),
                    ],
                )
            })?;
            Some(op.add(&ple_proj, &ple_tok)?)
        } else {
            None
        };

        let mut presents = Vec::new();
        let mut shared_kv_bank: Vec<Option<KvValues>> = vec![None; self.layers.len()];
        // Layers after the last KV-producing layer only feed the selected
        // output rows (`gemma4.cpp` selects `inp_out_ids` at the same point),
        // so they run on the output-row suffix instead of the whole chunk.
        let prune_after = self
            .layers
            .iter()
            .rposition(|l| matches!(l.attn.kv, Gemma4KvSource::Own { .. }))
            .filter(|&il| il + 1 < self.layers.len() && logits_indices.is_some());
        let mut layer_positions = positions.clone();
        let mut layer_ple = ple_all.clone();
        let mut logits_rows = logits_indices.clone();
        let mut row_shift: Option<Value> = None;
        let hidden = op.with_scope("model", |op| {
            for (il, (layer, past_kv)) in self.layers.iter().zip(past_caches).enumerate() {
                let (next_hidden, out_kv) = op.with_scope(format!("layers.{il}"), |op| {
                    let residual = hidden.clone();
                    let normed = op.with_scope("input_layernorm", |op| {
                        layer.attn_norm.forward(op, hidden.clone())
                    })?;
                    let (attn_proj, present_kv) = op.with_scope("self_attn", |op| {
                        let a = &layer.attn;
                        let norm_head = |op: &mut OpBuilder<'_>,
                                         v: Value,
                                         heads: usize,
                                         norm: &RmsNorm|
                         -> Result<Value> {
                            let v = op.reshape_to(&v, &[0, 0, heads as i64, a.head_width as i64])?;
                            let v = norm.forward(op, v)?;
                            op.reshape_to(&v, &[0, 0, -1])
                        };
                        match (&a.kv, past_kv) {
                            (Gemma4KvSource::Own { qkv, k_norm }, Some(cache)) => {
                                let (q_raw, k_raw, v_raw) = match qkv {
                                    Gemma4Qkv::Fused(proj) => {
                                        let p = proj.forward(op, normed.clone())?;
                                        (p.query, p.key, p.value)
                                    }
                                    Gemma4Qkv::Separate { q, k, v } => {
                                        let q_out = q.forward(op, normed.clone())?;
                                        let k_out = k.forward(op, normed.clone())?;
                                        let v_out = match v {
                                            Some(vp) => vp.forward(op, normed.clone())?,
                                            None => k_out.clone(),
                                        };
                                        (q_out, k_out, v_out)
                                    }
                                };
                                let q = norm_head(op, q_raw, a.heads, &a.q_norm)?;
                                let k = norm_head(op, k_raw, a.kv_heads, k_norm)?;
                                // Gemma 4 applies weightless per-head RMSNorm to V (`gemma4.cpp:334`)
                                let v_4d = op.reshape_to(
                                    &v_raw,
                                    &[0, 0, a.kv_heads as i64, a.head_width as i64],
                                )?;
                                let v_norm = weightless_rms_norm(op, v_4d, a.epsilon)?;
                                let v = op.reshape_to(&v_norm, &[0, 0, -1])?;
                                let (cos, sin) = a.rotary.phases(op, &layer_positions)?;
                                let q = a.rotary.rotate(op, &q, &cos, &sin, a.heads)?;
                                let k = a.rotary.rotate(op, &k, &cos, &sin, a.kv_heads)?;
                                let (context, present) = dense::causal_attention(
                                    op,
                                    q,
                                    k,
                                    v,
                                    cache,
                                    CausalAttentionOptions {
                                        query_heads: a.heads,
                                        kv_heads: a.kv_heads,
                                        cache_dtype: a.cache_dtype,
                                        scale: Some(1.0),
                                        softcap: None,
                                        sinks: None,
                                        mask: match attn_mask_4d.as_ref() {
                                            Some(mask) => CausalAttentionMask::AppendOrderMasked {
                                                mask,
                                                window: a.window.as_ref(),
                                            },
                                            None => CausalAttentionMask::AppendOrder {
                                                window: a.window.as_ref(),
                                            },
                                        },
                                    },
                                )?;
                                let out = op.with_scope("o_proj", |op| a.out.forward(op, context))?;
                                Ok((out, Some(present)))
                            }
                            (
                                Gemma4KvSource::Shared {
                                    q_proj,
                                    source_layer,
                                },
                                None,
                            ) => {
                                let src = shared_kv_bank[*source_layer].as_ref().ok_or_else(|| {
                                    MobiusError::InvalidArgument(format!(
                                        "Gemma 4 layer {il} references KV source layer {source_layer} which has no KV output"
                                    ))
                                })?;
                                let q_raw = q_proj.forward(op, normed.clone())?;
                                let q = norm_head(op, q_raw, a.heads, &a.q_norm)?;
                                let (cos, sin) = a.rotary.phases(op, &layer_positions)?;
                                let q = a.rotary.rotate(op, &q, &cos, &sin, a.heads)?;
                                // Reshape Q to 4D [B, H_q, T_q, D] to attend directly over 4D shared K/V
                                let q_4d = op.reshape_to(
                                    &q,
                                    &[0, 0, a.heads as i64, a.head_width as i64],
                                )?;
                                let q_4d = op.transpose(&q_4d, &[0, 2, 1, 3])?;
                                let k_4d = if a.cache_dtype != DataType::Float32 {
                                    op.cast(&src.key, DataType::Float32)?
                                } else {
                                    src.key.clone()
                                };
                                let v_4d = if a.cache_dtype != DataType::Float32 {
                                    op.cast(&src.value, DataType::Float32)?
                                } else {
                                    src.value.clone()
                                };
                                let ctx_4d = if let Some(valid_len) = valid_len_1d.as_ref() {
                                    // A negative shifted length means every block row
                                    // already has an empty causal window.
                                    let valid_len = match &row_shift {
                                        Some(shift) => {
                                            let shifted = op.add(valid_len, shift)?;
                                            op.onnx(
                                                "Max",
                                                &[(&shifted).into(), Input::I64(0)],
                                                &[],
                                            )?
                                        }
                                        None => valid_len.clone(),
                                    };
                                    let mut attrs = vec![
                                        ("is_causal", Attribute::Int(1)),
                                        ("scale", Attribute::Float(1.0)),
                                    ];
                                    if let Some(window) = &a.window {
                                        attrs.push((
                                            "left_window_size",
                                            Attribute::Int((window.width() - 1) as i64),
                                        ));
                                    }
                                    op.onnx(
                                        "Attention",
                                        &[
                                            (&q_4d).into(),
                                            (&k_4d).into(),
                                            (&v_4d).into(),
                                            Input::Missing,
                                            Input::Missing,
                                            Input::Missing,
                                            (&valid_len).into(),
                                        ],
                                        &attrs,
                                    )?
                                } else {
                                    let mask = shared_kv_causal_mask(
                                        op,
                                        &q_4d,
                                        &k_4d,
                                        a.window.as_ref().map(SlidingWindowMask::width),
                                        row_shift.as_ref(),
                                    )?;
                                    op.onnx(
                                        "Attention",
                                        &[
                                            (&q_4d).into(),
                                            (&k_4d).into(),
                                            (&v_4d).into(),
                                            (&mask).into(),
                                        ],
                                        &[
                                            ("is_causal", Attribute::Int(0)),
                                            ("scale", Attribute::Float(1.0)),
                                        ],
                                    )?
                                };
                                let ctx_bthd = op.transpose(&ctx_4d, &[0, 2, 1, 3])?;
                                let context = op.reshape_to(&ctx_bthd, &[0, 0, -1])?;
                                let out = op.with_scope("o_proj", |op| a.out.forward(op, context))?;
                                Ok((out, None))
                            }
                            _ => Err(MobiusError::InvalidArgument(format!(
                                "Gemma 4 layer {il}: mismatched KV source vs cache slot"
                            ))),
                        }
                    })?;
                    let attn_normed = op.with_scope("post_attention_layernorm", |op| {
                        layer.attn_post_norm.forward(op, attn_proj)
                    })?;
                    let attn_out = op.add(&residual, &attn_normed)?;

                    let ffn_raw = op.with_scope("mlp", |op| match &layer.ffn {
                        Gemma4Ffn::Dense { pre_norm, mlp } => {
                            let x = pre_norm.forward(op, attn_out.clone())?;
                            mlp.forward(op, x)
                        }
                        Gemma4Ffn::ParallelDenseMoe {
                            dense_pre_norm,
                            dense_mlp,
                            dense_post_norm,
                            moe_pre_norm,
                            router_scale,
                            moe,
                            moe_post_norm,
                        } => {
                            let d_in = dense_pre_norm.forward(op, attn_out.clone())?;
                            let d_out = dense_mlp.forward(op, d_in)?;
                            let d_out = dense_post_norm.forward(op, d_out)?;

                            let m_in = moe_pre_norm.forward(op, attn_out.clone())?;
                            // Gemma 4 custom router input (`gemma4.cpp:393-396`):
                            //   tmp = weightless_rms(attn_out) * (1 / sqrt(hidden)) * ffn_gate_inp.scale
                            let r_rms = weightless_rms_norm(op, attn_out.clone(), self.epsilon)?;
                            let r_scaled = op.onnx(
                                "Mul",
                                &[(&r_rms).into(), Input::F32(1.0 / (self.hidden as f32).sqrt())],
                                &[],
                            )?;
                            let r_w = read_parameter(op, router_scale, DataType::Float32)?;
                            let r_in = op.mul(&r_scaled, &r_w)?;
                            let m_out = moe.forward_with_router_input(op, m_in, r_in)?;
                            let m_out = moe_post_norm.forward(op, m_out)?;
                            op.add(&d_out, &m_out)
                        }
                    })?;
                    let ffn_normed = op.with_scope("post_feedforward_layernorm", |op| {
                        layer.ffn_post_norm.forward(op, ffn_raw)
                    })?;
                    let mut cur = op.add(&attn_out, &ffn_normed)?;

                    // Optional per-layer embedding injection (`gemma4.cpp:441-463`)
                    if let (Some(ple_layer), Some(ple_tensor)) = (&layer.ple, &layer_ple) {
                        cur = op.with_scope("ple", |op| {
                            let pe_in = cur.clone();
                            let gate = ple_layer.inp_gate.forward(op, cur)?;
                            let gate = Activation::GeluTanh.forward(op, gate)?;
                            let slice = op.onnx(
                                "Gather",
                                &[ple_tensor.into(), Input::I64(il as i64)],
                                &[("axis", Attribute::Int(2))],
                            )?;
                            let gated = op.mul(&gate, &slice)?;
                            let proj = ple_layer.proj.forward(op, gated)?;
                            let normed = ple_layer.post_norm.forward(op, proj)?;
                            op.add(&pe_in, &normed)
                        })?;
                    }

                    // Optional layer output scalar (`gemma4.cpp:466-469`)
                    if let Some(scale_param) = &layer.out_scale {
                        let s = read_parameter(op, scale_param, DataType::Float32)?;
                        cur = op.mul(&cur, &s)?;
                    }
                    Ok((cur, present_kv))
                })?;

                if let (Some(kv), Some(g_idx)) = (out_kv, group_idx_by_layer[il]) {
                    // Preserve the untrimmed present K/V for downstream KV-shared layers in
                    // this forward pass, then bound SWA layers to their sliding window for
                    // persistent state output (e.g. 1024 tokens vs 32K context).
                    shared_kv_bank[il] = Some(kv.clone());
                    let (present_k, present_v) = match (&layer.attn.window, fixed_capacity_kv) {
                        (Some(window), false) => (
                            window.retain_cache(op, &kv.key)?,
                            window.retain_cache(op, &kv.value)?,
                        ),
                        _ => (kv.key, kv.value),
                    };
                    let state_group = &groups[g_idx];
                    presents.push((state_group.ports[0].clone(), present_k));
                    presents.push((state_group.ports[1].clone(), present_v));
                }
                hidden = next_hidden;
                if prune_after == Some(il)
                    && let Some(indices) = &logits_indices
                {
                    let block = output_row_block(op, &hidden, indices)?;
                    let rows = |op: &mut OpBuilder<'_>, value: &Value| {
                        op.onnx(
                            "Gather",
                            &[value.into(), (&block.rows).into()],
                            &[("axis", Attribute::Int(1))],
                        )
                    };
                    hidden = rows(op, &hidden)?;
                    layer_positions = rows(op, &layer_positions)?;
                    if let Some(ple) = &layer_ple {
                        layer_ple = Some(rows(op, ple)?);
                    }
                    logits_rows = Some(block.logits_indices);
                    row_shift = Some(block.shift);
                }
            }
            op.with_scope("norm", |op| self.output_norm.forward(op, hidden))
        })?;

        let logits_hidden = match &logits_rows {
            Some(indices) => op.with_scope("lm_head", |op| {
                op.onnx(
                    "Gather",
                    &[(&hidden).into(), indices.into()],
                    &[("axis", Attribute::Int(1))],
                )
            })?,
            None => hidden.clone(),
        };
        let logits = op.with_scope("lm_head", |op| {
            let raw = self.output.forward(op, logits_hidden.clone())?;
            match &self.final_softcap {
                Some(cap) => cap.forward(op, raw),
                None => Ok(raw),
            }
        })?;

        graph.output("logits", &logits)?;
        // Once layers after the last KV-producing layer run on the requested
        // row block, only the requested rows' final hidden states exist.
        let last_hidden = if row_shift.is_some() {
            &logits_hidden
        } else {
            &hidden
        };
        graph.output("last_hidden_state", last_hidden)?;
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
        let (kv, bounded): (Vec<_>, Vec<_>) = groups
            .iter()
            .flat_map(|g| &g.ports)
            .cloned()
            .partition(|p| p.role.is_some());
        let mut decoder = head_major_decoder_abi(task.sequence_source, &kv);
        decoder.attention_mask_input = attention_mask_input.map(str::to_owned);
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.state_groups = groups;
        if !bounded.is_empty() {
            decoder.state_pairs = Some(
                bounded
                    .into_iter()
                    .map(|p| nxrt_metadata::LoopStatePair {
                        input: p.input,
                        output: p.output,
                    })
                    .collect(),
            );
        }
        Ok(BuiltModel {
            graph: graph.finish()?,
            decoder,
            source_bindings: self.sources.clone(),
            input_embedding: self.embedding.binding().clone(),
            input_vocab: self.vocab,
            output_vocab: self.output.output_width(),
            max_sequence_length: context,
        })
    }
}
