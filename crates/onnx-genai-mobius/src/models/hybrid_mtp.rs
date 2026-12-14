//! Qwen4Exp Native Multi-Token Prediction (MTP) single-block QSA + MoE task.
//!
//! Matches `llama_model_qwen4exp::graph_mtp` (`qwen4exp.cpp:590-680`):
//! `e_norm = RMSNorm(tok_embd(input_ids), enorm)` tiled across `streams`,
//! `h_norm = GroupedRMSNorm(hidden_states, hnorm)` per stream,
//! `res_hc = eh_proj(Concat([e_norm, h_norm], axis=-1))`,
//! followed by the single non-recurrent QSA + MoE block (`blk.40`), exporting
//! `mtp_hidden_state` (`[1, S, streams * hidden]`) for chaining to the next
//! draft step and `logits` via `nextn.hc_head` + `output.weight`.

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter, Value},
    gguf::qwen4exp_facts::Qwen4ExpDefinition,
    models::{
        decoder::{BuiltModel, TaskOptions},
        hybrid::{HybridLayer, IndexedState},
        state_ports::{PortMode, group, port},
    },
    nn::{GroupedRmsNorm, Linear, StreamMixer, read_parameter_rows},
};
use onnx_genai_metadata::{
    DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing, StatePortRole,
    StateUpdate,
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};
use std::collections::BTreeSet;

fn invalid(s: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("hybrid MTP task: {s}"))
}

pub struct HybridMtpBlock {
    embedding: Parameter,
    embedding_norm: GroupedRmsNorm,
    stream_norm: GroupedRmsNorm,
    eh_proj: Linear,
    layer: HybridLayer,
    head: StreamMixer,
    output: Linear,
}

impl HybridMtpBlock {
    pub fn new(
        embedding: Parameter,
        embedding_norm: GroupedRmsNorm,
        stream_norm: GroupedRmsNorm,
        eh_proj: Linear,
        layer: HybridLayer,
        head: StreamMixer,
        output: Linear,
    ) -> Result<Self> {
        let g = layer.geometry();
        if eh_proj.input_width() != 2 * g.hidden() || eh_proj.output_width() != g.hidden() {
            return Err(invalid(
                "MTP eh_proj must map [2*hidden] -> [hidden] per stream",
            ));
        }
        if output.input_width() != g.hidden() {
            return Err(invalid(
                "MTP output projection input width must match hidden width",
            ));
        }
        Ok(Self {
            embedding,
            embedding_norm,
            stream_norm,
            eh_proj,
            layer,
            head,
            output,
        })
    }

    pub fn fixed_qsa_eligible(&self, ceiling: usize) -> bool {
        self.layer.fixed_qsa_eligible(ceiling)
    }
}

pub struct HybridMtpTask;

impl HybridMtpTask {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        self,
        facts: &Qwen4ExpDefinition,
        block: &HybridMtpBlock,
        task: TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
        cache_dtype: DataType,
    ) -> Result<BuiltModel> {
        let g = facts.geometry();
        let context = task.effective_context(g.context);
        let fixed_qsa = prefer_fixed_qsa
            && block.fixed_qsa_eligible(context)
            && context <= limits.max_inline_bytes / std::mem::size_of::<i64>();
        let fixed_sparse_qsa =
            prefer_fixed_sparse_qsa && !fixed_qsa && context > 0 && i64::try_from(context).is_ok();
        let fixed_kv = fixed_qsa || fixed_sparse_qsa;
        if matches!(cache_dtype, DataType::Float16 | DataType::Float8E4M3FN) && !fixed_kv {
            return Err(invalid(
                "F16/FP8 MTP QSA K/V requires a fixed-capacity cache profile",
            ));
        }
        let frequency_bytes = (g.rope_width / 2)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| invalid("rotary frequency byte extent overflows"))?;
        if frequency_bytes > limits.max_inline_bytes {
            return Err(invalid("rotary frequencies exceed max_inline_bytes"));
        }

        let mut graph = GraphBuilder::new(limits);
        let sequence = graph.symbol("tokens")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), sequence])?;
        let hidden_width = (g.streams * g.hidden) as i64;
        let hidden_in = graph.input(
            "hidden_states",
            DataType::Float32,
            vec![1.into(), sequence, (g.streams * g.hidden).into()],
        )?;
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), sequence])?;
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };

        let mut groups = Vec::new();
        let mut first_key = None;
        let state = if fixed_kv {
            let capacity =
                i64::try_from(context).map_err(|_| invalid("fixed KV capacity exceeds INT64"))?;
            let (key, mut k) = port(
                &mut graph,
                0,
                "fixed_key",
                &[1, g.kv_heads as i64, capacity, g.key_width as i64],
                cache_dtype,
                PortMode::Fixed(0),
            )?;
            let (value, mut v) = port(
                &mut graph,
                0,
                "fixed_value",
                &[1, g.kv_heads as i64, capacity, g.value_width as i64],
                cache_dtype,
                PortMode::Fixed(0),
            )?;
            k.role = Some(StatePortRole::Key);
            v.role = Some(StatePortRole::Value);
            let mut cache = group("mtp.0.fixed_kv".into(), vec![k, v], false);
            cache.kind = onnx_genai_metadata::StateKind::FullAttention;
            cache.layout = "head_major_bnsh".into();
            cache.aliasing = onnx_genai_metadata::StateAliasing::Permitted;
            groups.push(cache);
            if fixed_sparse_qsa {
                let pool_cap = i64::try_from(context.div_ceil(g.compression))
                    .map_err(|_| invalid("fixed pooled key capacity exceeds INT64"))?;
                let (pooled_keys, p) = port(
                    &mut graph,
                    0,
                    "pooled",
                    &[1, pool_cap, g.index_width as i64],
                    cache_dtype,
                    PortMode::Fixed(0),
                )?;
                groups.push(group("mtp.0.pooled".into(), vec![p], false));
                let (tail, t) = port(
                    &mut graph,
                    0,
                    "tail",
                    &[
                        1,
                        g.compression as i64,
                        (g.index_width + 2 * g.rope_width) as i64,
                    ],
                    DataType::Float32,
                    PortMode::Fixed(0),
                )?;
                groups.push(group("mtp.0.tail".into(), vec![t], false));
                IndexedState {
                    key,
                    value,
                    pooled_keys,
                    tail,
                }
            } else {
                // Dense all-groups-visible QSA (ctx <= top_k * compression = 8192):
                // pooled/tail are not needed; supply tiny zero dummies that are
                // dead-code-eliminated by IndexedMixer::forward's all_visible path.
                let mut op = graph.ops();
                let pooled_keys = op.onnx(
                    "ConstantOfShape",
                    &[Input::Ints(&[1, 1, g.index_width as i64])],
                    &[(
                        "value",
                        Attribute::Tensor(TensorData::from_raw(
                            cache_dtype,
                            vec![1],
                            vec![0u8; cache_dtype.byte_size()],
                        )),
                    )],
                )?;
                let tail = op.onnx(
                    "ConstantOfShape",
                    &[Input::Ints(&[
                        1,
                        g.compression as i64,
                        (g.index_width + 2 * g.rope_width) as i64,
                    ])],
                    &[(
                        "value",
                        Attribute::Tensor(TensorData::from_raw(
                            DataType::Float32,
                            vec![1],
                            0f32.to_le_bytes().to_vec(),
                        )),
                    )],
                )?;
                IndexedState {
                    key,
                    value,
                    pooled_keys,
                    tail,
                }
            }
        } else {
            let (key, k) = port(
                &mut graph,
                0,
                "key",
                &[1, g.kv_heads as i64, 0, g.key_width as i64],
                DataType::Float32,
                PortMode::Append {
                    max: context,
                    role: StatePortRole::Key,
                },
            )?;
            let (value, v) = port(
                &mut graph,
                0,
                "value",
                &[1, g.kv_heads as i64, 0, g.value_width as i64],
                DataType::Float32,
                PortMode::Append {
                    max: context,
                    role: StatePortRole::Value,
                },
            )?;
            first_key.get_or_insert_with(|| key.clone());
            groups.push(group("mtp.0.kv".into(), vec![k, v], true));
            let (pooled_keys, p) = port(
                &mut graph,
                0,
                "pooled",
                &[1, 0, g.index_width as i64],
                DataType::Float32,
                PortMode::Bounded {
                    axis: 1,
                    name: "pooled_groups",
                    max: context.div_ceil(g.compression),
                },
            )?;
            groups.push(group("mtp.0.pooled".into(), vec![p], false));
            let (tail, t) = port(
                &mut graph,
                0,
                "tail",
                &[
                    1,
                    g.compression as i64,
                    (g.index_width + 2 * g.rope_width) as i64,
                ],
                DataType::Float32,
                PortMode::Fixed(0),
            )?;
            groups.push(group("mtp.0.tail".into(), vec![t], false));
            IndexedState {
                key,
                value,
                pooled_keys,
                tail,
            }
        };

        let mut op = graph.ops();
        // RoPE cos/sin from position_ids
        let positions32 = op.cast(&positions, DataType::Float32)?;
        let positions32 = op.onnx(
            "Unsqueeze",
            &[(&positions32).into(), Input::Ints(&[-1])],
            &[],
        )?;
        let mut frequencies = Vec::with_capacity(frequency_bytes);
        for j in 0..g.rope_width / 2 {
            frequencies.extend_from_slice(
                &(g.rope_base.powf(-2. * j as f64 / g.rope_width as f64) as f32).to_le_bytes(),
            );
        }
        let frequency =
            TensorData::from_raw(DataType::Float32, vec![g.rope_width / 2], frequencies);
        let angle = op.onnx(
            "Mul",
            &[(&positions32).into(), Input::Tensor(&frequency)],
            &[],
        )?;
        let angle = op.onnx(
            "Concat",
            &[(&angle).into(), (&angle).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let cos = op.unary("Cos", &angle)?;
        let sin = op.unary("Sin", &angle)?;

        // Boundary counts for QSA compression / attention mask
        let shape = op.shape(&ids)?;
        let length = op.onnx(
            "Gather",
            &[(&shape).into(), Input::I64(1)],
            &[("axis", Attribute::Int(0))],
        )?;
        let start = if fixed_kv {
            let start = op.onnx(
                "Gather",
                &[(&positions).into(), Input::I64(0)],
                &[("axis", Attribute::Int(1))],
            )?;
            op.onnx("Squeeze", &[(&start).into(), Input::Ints(&[0])], &[])?
        } else if let Some(key) = first_key {
            let key_shape = op.shape(&key)?;
            op.onnx(
                "Gather",
                &[(&key_shape).into(), Input::I64(2)],
                &[("axis", Attribute::Int(0))],
            )?
        } else {
            op.onnx("Identity", &[Input::I64(0)], &[])?
        };
        let total = op.add(&start, &length)?;
        let counts = if fixed_kv {
            let extent = op.onnx("Add", &[(&length).into(), Input::I64(1)], &[])?;
            let local = op.onnx(
                "Range",
                &[Input::I64(0), (&extent).into(), Input::I64(1)],
                &[],
            )?;
            op.add(&local, &start)?
        } else {
            let end = op.onnx("Add", &[(&total).into(), Input::I64(1)], &[])?;
            op.onnx(
                "Range",
                &[(&start).into(), (&end).into(), Input::I64(1)],
                &[],
            )?
        };
        let counts = op.onnx("Unsqueeze", &[(&counts).into(), Input::Ints(&[0])], &[])?;

        // MTP input fusion: [enorm(tok_embd) ; hnorm(hidden_states)_s] -> eh_proj per stream
        let tok_embd = read_parameter_rows(&mut op, &block.embedding, &ids, DataType::Float32)?;
        let e_norm = block.embedding_norm.forward(&mut op, tok_embd)?;
        let e_norm = op.reshape_to(&e_norm, &[0, 0, 1, g.hidden as i64])?;
        let e_norm = op.onnx(
            "Tile",
            &[(&e_norm).into(), Input::Ints(&[1, 1, g.streams as i64, 1])],
            &[],
        )?;
        let h_norm = block.stream_norm.forward(&mut op, hidden_in)?;
        let h_norm = op.reshape_to(&h_norm, &[0, 0, g.streams as i64, g.hidden as i64])?;
        let eh = op.onnx(
            "Concat",
            &[(&e_norm).into(), (&h_norm).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let res_hc = block.eh_proj.forward(&mut op, eh)?;
        let res_hc = op.reshape_to(&res_hc, &[0, 0, hidden_width])?;

        // Single QSA + MoE layer (blk.40)
        let mut causal_mask = None;
        let (next_hc, next_state) = block.layer.forward_indexed(
            &mut op,
            res_hc,
            &cos,
            &sin,
            &counts,
            state,
            Some((context, &total)),
            fixed_kv.then_some(&positions),
            &mut causal_mask,
        )?;

        let head_hidden = block.head.forward(&mut op, next_hc.clone())?;
        let logits_hidden = if let Some(indices) = &logits_indices {
            op.onnx(
                "Gather",
                &[(&head_hidden).into(), indices.into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            head_hidden
        };
        let logits = block.output.forward(&mut op, logits_hidden)?;

        graph.output("logits", &logits)?;
        graph.output("mtp_hidden_state", &next_hc)?;
        let state_outputs: Vec<(String, Value)> = if fixed_sparse_qsa {
            vec![
                ("present_state.0.fixed_key".into(), next_state.key),
                ("present_state.0.fixed_value".into(), next_state.value),
                ("present_state.0.pooled".into(), next_state.pooled_keys),
                ("present_state.0.tail".into(), next_state.tail),
            ]
        } else if fixed_qsa {
            vec![
                ("present_state.0.fixed_key".into(), next_state.key),
                ("present_state.0.fixed_value".into(), next_state.value),
            ]
        } else {
            vec![
                ("present.0.key".into(), next_state.key),
                ("present.0.value".into(), next_state.value),
                ("present_state.0.pooled".into(), next_state.pooled_keys),
                ("present_state.0.tail".into(), next_state.tail),
            ]
        };
        for (name, val) in state_outputs {
            graph.output(&name, &val)?;
        }

        let names = groups
            .iter()
            .map(|g| g.name.clone())
            .collect::<BTreeSet<_>>();
        for group in &mut groups {
            group.capabilities.cascade = names
                .iter()
                .filter(|n| n.as_str() != group.name.as_str())
                .cloned()
                .collect();
        }
        let mut kv_inputs = Vec::new();
        let mut kv_outputs = Vec::new();
        let mut state_pairs = Vec::new();
        for group in &groups {
            for p in &group.ports {
                if group.update == Some(StateUpdate::Append) {
                    kv_inputs.push(p.input.clone());
                    kv_outputs.push(p.output.clone());
                } else {
                    state_pairs.push(onnx_genai_metadata::LoopStatePair {
                        input: p.input.clone(),
                        output: p.output.clone(),
                    });
                }
            }
        }
        let decoder = DecoderAbi {
            sequence_source: Some(SequenceInputKind::TokenIds),
            token_input: Some("input_ids".into()),
            inputs_embeds_input: Some("hidden_states".into()),
            position_ids_input: Some("position_ids".into()),
            logits_indices_input: logits_indices_input.map(str::to_owned),
            logits_output: Some("logits".into()),
            hidden_output: Some("mtp_hidden_state".into()),
            kv_layout: (!kv_inputs.is_empty())
                .then_some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: (!kv_inputs.is_empty()).then_some(kv_inputs),
            kv_outputs: (!kv_outputs.is_empty()).then_some(kv_outputs),
            state_pairs: Some(state_pairs),
            state_groups: groups,
            aliasing: Some(StateAliasing::Forbidden),
            ..DecoderAbi::default()
        };
        Ok(BuiltModel {
            input_embedding: facts.embedding().source().binding().clone(),
            decoder,
            graph: graph.finish()?,
            source_bindings: facts
                .sources()
                .values()
                .map(|s| s.binding().clone())
                .collect(),
            input_vocab: g.vocab,
            output_vocab: g.vocab,
            max_sequence_length: context,
        })
    }
}
