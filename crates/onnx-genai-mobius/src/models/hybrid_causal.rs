//! Dense-valid batch-one text task for a reusable hybrid backbone.
//! Ports and canonical state contracts are authored here, not in nn modules.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter},
    gguf::qwen4exp_facts::{MixerRoles, Qwen4ExpDefinition},
    models::{decoder::BuiltModel, hybrid::*},
    nn::Linear,
};
use onnx_genai_metadata::{
    DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing, StatePortRole,
    StateUpdate,
};
use onnx_runtime_ir::{Attribute, DataType, TensorData};
use std::collections::BTreeSet;
fn invalid(s: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("hybrid causal task: {s}"))
}
use super::state_ports::{PortMode, group, port};
pub struct HybridCausalLMTask;
impl HybridCausalLMTask {
    /// No padding/packed validity or embedding-only lexical-ID inference is
    /// implied. Rank2 text positions share the same coordinate on all mRoPE axes.
    pub(crate) fn build(
        self,
        facts: &Qwen4ExpDefinition,
        module: &HybridBackbone,
        task: crate::models::decoder::TaskOptions,
        limits: Limits,
    ) -> Result<BuiltModel> {
        if task.sequence_source != SequenceInputKind::TokenIds {
            return Err(invalid(
                "hybrid text task requires true token IDs; declare lexical IDs before selecting InputsEmbeds",
            ));
        }
        let g = facts.geometry();
        let context = task.effective_context(g.context);
        if g.context == 0 || i64::try_from(g.context).is_err() {
            return Err(invalid(
                "declared maximum context must be positive and fit INT64 state bounds",
            ));
        }
        let frequency_bytes = (g.rope_width / 2)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| invalid("rotary frequency byte extent overflows the platform"))?;
        if frequency_bytes > limits.max_inline_bytes {
            return Err(invalid(format!(
                "rotary frequencies require {frequency_bytes} inline bytes, exceeding max_inline_bytes={}; raise the construction limit or choose a smaller declared rotary geometry",
                limits.max_inline_bytes
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        let sequence = graph.symbol("tokens")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), sequence])?;
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), sequence])?;
        let mut states = Vec::new();
        let mut groups = Vec::new();
        let mut first_key = None;
        for (i, layer) in facts.layers().iter().filter(|l| !l.mtp).enumerate() {
            let mixer = match &layer.mixer {
                MixerRoles::GatedDelta { .. } => {
                    let channels = 2 * g.linear_key_heads * g.linear_key_width
                        + g.linear_value_heads * g.linear_value_width;
                    let (convolution, c) = port(
                        &mut graph,
                        i,
                        "gdn_conv",
                        &[1, channels as i64, (g.convolution_kernel - 1) as i64],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    let (recurrent, r) = port(
                        &mut graph,
                        i,
                        "gdn_recurrent",
                        &[
                            1,
                            g.linear_value_heads as i64,
                            g.linear_key_width as i64,
                            g.linear_value_width as i64,
                        ],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    groups.push(group(format!("hybrid.{i}.gdn"), vec![c, r], false));
                    MixerState::GatedDelta(GatedDeltaState {
                        convolution,
                        recurrent,
                    })
                }
                MixerRoles::Qsa { .. } => {
                    let (key, k) = port(
                        &mut graph,
                        i,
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
                        i,
                        "value",
                        &[1, g.kv_heads as i64, 0, g.value_width as i64],
                        DataType::Float32,
                        PortMode::Append {
                            max: context,
                            role: StatePortRole::Value,
                        },
                    )?;
                    first_key.get_or_insert_with(|| key.clone());
                    groups.push(group(format!("hybrid.{i}.kv"), vec![k, v], true));
                    let (pooled_keys, p) = port(
                        &mut graph,
                        i,
                        "pooled",
                        &[1, 0, g.index_width as i64],
                        DataType::Float32,
                        PortMode::Bounded {
                            axis: 1,
                            name: "pooled_groups",
                            max: context.div_ceil(g.compression),
                        },
                    )?;
                    groups.push(group(format!("hybrid.{i}.pooled"), vec![p], false));
                    let (tail, t) = port(
                        &mut graph,
                        i,
                        "tail",
                        &[
                            1,
                            g.compression as i64,
                            (g.index_width + 2 * g.rope_width) as i64,
                        ],
                        DataType::Float32,
                        PortMode::Fixed(0),
                    )?;
                    groups.push(group(format!("hybrid.{i}.tail"), vec![t], false));
                    MixerState::Indexed(IndexedState {
                        key,
                        value,
                        pooled_keys,
                        tail,
                    })
                }
            };
            let ple = if let Some(p) = &layer.ple {
                let (token_history, t) = port(
                    &mut graph,
                    i,
                    "ple_tokens",
                    &[1, (p.size - 1) as i64],
                    DataType::Int64,
                    PortMode::Fixed(p.eos),
                )?;
                let kernel = *p
                    .conv
                    .source()
                    .binding()
                    .logical_shape
                    .last()
                    .ok_or_else(|| invalid("PLE convolution requires original kernel geometry"))?;
                let history = (kernel - 1)
                    .checked_mul(p.size)
                    .ok_or_else(|| invalid("PLE dilated history overflow"))?;
                let (convolution, c) = port(
                    &mut graph,
                    i,
                    "ple_conv",
                    &[1, (g.streams * g.hidden) as i64, history as i64],
                    DataType::Float32,
                    PortMode::Fixed(0),
                )?;
                groups.push(group(format!("hybrid.{i}.ple"), vec![t, c], false));
                Some(PleState {
                    token_history,
                    convolution,
                })
            } else {
                None
            };
            states.push(HybridLayerState { mixer, ple });
        }
        let mut op = graph.ops();
        let positions32 = op.cast(&positions, DataType::Float32)?;
        let positions32 = op.onnx(
            "Unsqueeze",
            &[(&positions32).into(), Input::Ints(&[-1])],
            &[],
        )?;
        let mut frequencies = Vec::new();
        frequencies.try_reserve_exact(frequency_bytes).map_err(|e| invalid(format!("reserve {frequency_bytes} rotary frequency bytes: {e}; reduce geometry or free construction memory")))?;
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
        let shape = op.shape(&ids)?;
        let length = op.onnx(
            "Gather",
            &[(&shape).into(), Input::I64(1)],
            &[("axis", Attribute::Int(0))],
        )?;
        let total = if let Some(key) = first_key {
            let shape = op.shape(&key)?;
            let past = op.onnx(
                "Gather",
                &[(&shape).into(), Input::I64(2)],
                &[("axis", Attribute::Int(0))],
            )?;
            op.add(&past, &length)?
        } else {
            length
        };
        let end = op.onnx("Add", &[(&total).into(), Input::I64(1)], &[])?;
        let counts = op.onnx("Range", &[Input::I64(0), (&end).into(), Input::I64(1)], &[])?;
        let counts = op.onnx("Unsqueeze", &[(&counts).into(), Input::Ints(&[0])], &[])?;
        let result = module.forward(
            &mut op,
            HybridInputs {
                token_ids: ids,
                cos,
                sin,
                boundary_counts: counts,
                states,
            },
        )?;
        let output = Linear::new(
            Parameter::new(facts.output().source().binding().clone()),
            None,
            DataType::Float32,
        )?;
        let logits = output.forward(&mut op, result.hidden.clone())?;
        graph.output("logits", &logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        for (i, state) in result.states.into_iter().enumerate() {
            let mut outputs = Vec::new();
            match state.mixer {
                MixerState::GatedDelta(s) => outputs.extend([
                    (format!("present_state.{i}.gdn_conv"), s.convolution),
                    (format!("present_state.{i}.gdn_recurrent"), s.recurrent),
                ]),
                MixerState::Indexed(s) => outputs.extend([
                    (format!("present.{i}.key"), s.key),
                    (format!("present.{i}.value"), s.value),
                    (format!("present_state.{i}.pooled"), s.pooled_keys),
                    (format!("present_state.{i}.tail"), s.tail),
                ]),
            }
            if let Some(s) = state.ple {
                outputs.extend([
                    (format!("present_state.{i}.ple_tokens"), s.token_history),
                    (format!("present_state.{i}.ple_conv"), s.convolution),
                ]);
            }
            for (name, value) in outputs {
                graph.output(&name, &value)?;
            }
        }
        // Every state participant belongs to this single graph turn; declare
        // coupled snapshot/fork semantics rather than pretending pooled rows
        // are independently reusable token KV.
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
            position_ids_input: Some("position_ids".into()),
            logits_output: Some("logits".into()),
            hidden_output: Some("last_hidden_state".into()),
            kv_layout: Some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: Some(kv_inputs),
            kv_outputs: Some(kv_outputs),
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
