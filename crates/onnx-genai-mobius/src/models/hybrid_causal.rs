//! Dense-valid batch-one text task for a reusable hybrid backbone.
//! Ports and canonical state contracts are authored here, not in nn modules.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter, Value},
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

/// Maximum sequence length for which bounded speculative verify step-state
/// trajectories are materialized (`2 <= S <= MAX_VERIFY_TRAJECTORY_STEPS`).
/// Strictly below the smallest prefill bucket (`16`) so plain decode (`S == 1`)
/// and bucket prefill (`S >= 16`) collapse every verify output to a 4-byte
/// constant and elide `LinearAttention` trajectory writes completely.
pub const MAX_VERIFY_TRAJECTORY_STEPS: i64 = 12;

/// Optional speculative-decoding outputs exported by [`HybridCausalLMTask`].
/// Defaults to all disabled so plain hybrid graphs remain byte-identical.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HybridExportExtras<'a> {
    /// Export the pre-head multi-stream residual (`[1, S, streams * hidden]`)
    /// as `"mtp_hidden_state"` for Qwen4 Native MTP and DMTP.
    pub export_mtp_hidden: bool,
    /// Layer indices whose input stream-mean (`hc_stream_mean`, `[1, S, hidden]`)
    /// are concatenated along the last axis as `"hidden_tap_features"` for
    /// DFlash2 / DMTP / EAGLE-3.
    pub hidden_tap_layers: &'a [usize],
    /// Export bounded step-state trajectories (`verify_gdn_trajectory.*`,
    /// `verify_gdn_conv_in.*`, `verify_ple_conv_in.*`, `verify_qsa_tail_in.*`)
    /// for zero-replay speculative verify rollback on `2 <= S <= 12`.
    pub export_verify_trajectories: bool,
}

pub struct HybridCausalLMTask;
impl HybridCausalLMTask {
    /// No padding/packed validity or embedding-only lexical-ID inference is
    /// implied. Rank2 text positions share the same coordinate on all mRoPE axes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_extras(
        self,
        facts: &Qwen4ExpDefinition,
        module: &HybridBackbone,
        task: crate::models::decoder::TaskOptions,
        limits: Limits,
        logits_indices_input: Option<&str>,
        valid_tokens_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
        cache_dtype: DataType,
        extras: HybridExportExtras<'_>,
    ) -> Result<BuiltModel> {
        if task.sequence_source != SequenceInputKind::TokenIds {
            return Err(invalid(
                "hybrid text task requires true token IDs; declare lexical IDs before selecting InputsEmbeds",
            ));
        }
        let g = facts.geometry();
        let context = task.effective_context(g.context);
        let fixed_qsa = prefer_fixed_qsa
            && module.fixed_qsa_eligible(context)
            && context <= limits.max_inline_bytes / std::mem::size_of::<i64>();
        let fixed_sparse_qsa =
            prefer_fixed_sparse_qsa && !fixed_qsa && context > 0 && i64::try_from(context).is_ok();
        let fixed_kv = fixed_qsa || fixed_sparse_qsa;
        if valid_tokens_input.is_some() && !fixed_kv {
            return Err(invalid(
                "valid_tokens prefix masking requires fixed-capacity QSA",
            ));
        }
        if matches!(cache_dtype, DataType::Float16 | DataType::Float8E4M3FN) && !fixed_kv {
            return Err(invalid(
                "F16/FP8 QSA K/V requires a fixed-capacity cache profile",
            ));
        }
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
        let logits_indices = if let Some(name) = logits_indices_input {
            let rows = graph.symbol("logits_rows")?;
            Some(graph.input(name, DataType::Int64, vec![rows])?)
        } else {
            None
        };
        let valid_tokens = if let Some(name) = valid_tokens_input {
            Some(graph.input(name, DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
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
                MixerRoles::Qsa { .. } if fixed_kv => {
                    let capacity = i64::try_from(context)
                        .map_err(|_| invalid("fixed KV capacity exceeds INT64"))?;
                    let (key, mut k) = port(
                        &mut graph,
                        i,
                        "fixed_key",
                        &[1, g.kv_heads as i64, capacity, g.key_width as i64],
                        cache_dtype,
                        PortMode::Fixed(0),
                    )?;
                    let (value, mut v) = port(
                        &mut graph,
                        i,
                        "fixed_value",
                        &[1, g.kv_heads as i64, capacity, g.value_width as i64],
                        cache_dtype,
                        PortMode::Fixed(0),
                    )?;
                    k.role = Some(StatePortRole::Key);
                    v.role = Some(StatePortRole::Value);
                    let mut cache = group(format!("hybrid.{i}.fixed_kv"), vec![k, v], false);
                    cache.kind = onnx_genai_metadata::StateKind::FullAttention;
                    cache.layout = "head_major_bnsh".into();
                    // The fixed graph scatters at the supplied positions and
                    // attention consumes the updated tables. Runtimes may bind
                    // each pair together when they own the backing exclusively.
                    cache.aliasing = StateAliasing::Permitted;
                    groups.push(cache);
                    let (pooled_keys, tail) = if fixed_sparse_qsa {
                        let (pooled_keys, pooled_port) = port(
                            &mut graph,
                            i,
                            "pooled",
                            &[
                                1,
                                context.div_ceil(g.compression) as i64,
                                g.index_width as i64,
                            ],
                            cache_dtype,
                            PortMode::Fixed(0),
                        )?;
                        let (tail, tail_port) = port(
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
                        groups.push(group(
                            format!("hybrid.{i}.pooled"),
                            vec![pooled_port],
                            false,
                        ));
                        groups.push(group(format!("hybrid.{i}.tail"), vec![tail_port], false));
                        (pooled_keys, tail)
                    } else {
                        // The all-visible profile has no live indexer state.
                        // These shape witnesses are pruned from the executable.
                        let pooled_keys = graph.ops().constant(&TensorData::from_raw(
                            cache_dtype,
                            vec![1, 0, g.index_width],
                            vec![],
                        ))?;
                        let tail_width = g.index_width + 2 * g.rope_width;
                        let tail = graph.ops().constant(&TensorData::from_raw(
                            DataType::Float32,
                            vec![1, g.compression, tail_width],
                            vec![0; g.compression * tail_width * 4],
                        ))?;
                        (pooled_keys, tail)
                    };
                    MixerState::Indexed(IndexedState {
                        key,
                        value,
                        pooled_keys,
                        tail,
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
        let start = if fixed_sparse_qsa {
            let start = op.onnx(
                "Gather",
                &[(&positions).into(), Input::I64(0)],
                &[("axis", Attribute::Int(1))],
            )?;
            op.onnx("Squeeze", &[(&start).into(), Input::Ints(&[0])], &[])?
        } else if let Some(key) = first_key {
            let shape = op.shape(&key)?;
            op.onnx(
                "Gather",
                &[(&shape).into(), Input::I64(2)],
                &[("axis", Attribute::Int(0))],
            )?
        } else {
            op.onnx("Identity", &[Input::I64(0)], &[])?
        };
        let total = op.add(&start, &length)?;
        let end = op.onnx("Add", &[(&total).into(), Input::I64(1)], &[])?;
        let counts = if fixed_sparse_qsa {
            let extent = op.onnx("Add", &[(&length).into(), Input::I64(1)], &[])?;
            let local = op.onnx(
                "Range",
                &[Input::I64(0), (&extent).into(), Input::I64(1)],
                &[],
            )?;
            let local = if let Some(vt) = &valid_tokens {
                op.onnx("Min", &[(&local).into(), vt.into()], &[])?
            } else {
                local
            };
            op.add(&local, &start)?
        } else {
            op.onnx(
                "Range",
                &[(&start).into(), (&end).into(), Input::I64(1)],
                &[],
            )?
        };
        let counts = op.onnx("Unsqueeze", &[(&counts).into(), Input::Ints(&[0])], &[])?;
        let valid_prefix_values = if let Some(vt) = &valid_tokens {
            let indices = op.onnx(
                "Range",
                &[Input::I64(0), (&length).into(), Input::I64(1)],
                &[],
            )?;
            let valid_1d = op.onnx("Less", &[(&indices).into(), vt.into()], &[])?;
            let valid_3d = op.onnx(
                "Unsqueeze",
                &[(&valid_1d).into(), Input::Ints(&[0, 2])],
                &[],
            )?;
            let history_offsets: Vec<i64> = (0..(g.convolution_kernel - 1) as i64).collect();
            let conv_indices = op.onnx("Add", &[vt.into(), Input::Ints(&history_offsets)], &[])?;
            Some((valid_3d, conv_indices))
        } else {
            None
        };
        let valid_prefix = valid_prefix_values
            .as_ref()
            .map(|(mask, conv_indices)| crate::nn::GatedDeltaValidPrefix { mask, conv_indices });
        let trunk_layer_count = facts.layers().iter().filter(|l| !l.mtp).count();
        for &tap_idx in extras.hidden_tap_layers {
            if tap_idx >= trunk_layer_count {
                return Err(invalid(format!(
                    "hidden_tap_layers index {tap_idx} out of range for {trunk_layer_count} trunk layers"
                )));
            }
        }
        let result = module.forward_with_options(
            &mut op,
            HybridInputs {
                token_ids: ids,
                cos,
                sin,
                boundary_counts: counts,
                states,
            },
            Some((context, &total)),
            fixed_kv.then_some(&positions),
            valid_tokens.as_ref(),
            valid_prefix,
            extras.hidden_tap_layers,
            extras.export_verify_trajectories,
        )?;
        let output = Linear::new(
            Parameter::new(facts.output().source().binding().clone()),
            None,
            DataType::Float32,
        )?;
        let logits_hidden = if let Some(indices) = &logits_indices {
            op.onnx(
                "Gather",
                &[(&result.hidden).into(), indices.into()],
                &[("axis", Attribute::Int(1))],
            )?
        } else {
            result.hidden.clone()
        };
        let logits = output.forward(&mut op, logits_hidden)?;
        let tap_features = if !extras.hidden_tap_layers.is_empty() {
            let mut ordered = Vec::with_capacity(extras.hidden_tap_layers.len());
            for &tap_idx in extras.hidden_tap_layers {
                let (_, val) = result
                    .tap_hiddens
                    .iter()
                    .find(|(idx, _)| *idx == tap_idx)
                    .ok_or_else(|| {
                        invalid(format!("missing captured hidden tap for layer {tap_idx}"))
                    })?;
                ordered.push(val);
            }
            if ordered.len() == 1 {
                Some(ordered[0].clone())
            } else {
                let inputs: Vec<Input<'_>> = ordered.iter().map(|v| (*v).into()).collect();
                Some(op.onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?)
            }
        } else {
            None
        };
        let mut verify_outputs: Vec<(String, Value)> = Vec::new();
        if extras.export_verify_trajectories {
            let gt1 = op.onnx("Greater", &[(&length).into(), Input::I64(1)], &[])?;
            let lt_cap = op.onnx(
                "Less",
                &[
                    (&length).into(),
                    Input::I64(MAX_VERIFY_TRAJECTORY_STEPS + 1),
                ],
                &[],
            )?;
            let active = op.onnx("And", &[(&gt1).into(), (&lt_cap).into()], &[])?;
            let length_1d = op.onnx("Unsqueeze", &[(&length).into(), Input::Ints(&[0])], &[])?;
            let gdn_channels = (2 * g.linear_key_heads * g.linear_key_width
                + g.linear_value_heads * g.linear_value_width)
                as i64;
            let ple_channels = (g.streams * g.hidden) as i64;
            let qsa_tail_width = (g.index_width + 2 * g.rope_width) as i64;
            let guard_3d =
                |op: &mut crate::builder::OpBuilder<'_>, x: &Value, width: i64| -> Result<Value> {
                    let ends_active = op.onnx(
                        "Concat",
                        &[(&length_1d).into(), Input::Ints(&[width])],
                        &[("axis", Attribute::Int(0))],
                    )?;
                    let ends = op.onnx(
                        "Where",
                        &[
                            (&active).into(),
                            (&ends_active).into(),
                            Input::Ints(&[1, 1]),
                        ],
                        &[],
                    )?;
                    let sliced = op.onnx(
                        "Slice",
                        &[
                            x.into(),
                            Input::Ints(&[0, 0]),
                            (&ends).into(),
                            Input::Ints(&[1, 2]),
                        ],
                        &[],
                    )?;
                    op.onnx(
                        "Where",
                        &[(&active).into(), (&sliced).into(), Input::F32(0.0)],
                        &[],
                    )
                };
            let guard_5d = |op: &mut crate::builder::OpBuilder<'_>,
                            x: &Value,
                            h: i64,
                            k: i64,
                            v: i64|
             -> Result<Value> {
                let ends_active = op.onnx(
                    "Concat",
                    &[(&length_1d).into(), Input::Ints(&[h, k, v])],
                    &[("axis", Attribute::Int(0))],
                )?;
                let ends = op.onnx(
                    "Where",
                    &[
                        (&active).into(),
                        (&ends_active).into(),
                        Input::Ints(&[1, 1, 1, 1]),
                    ],
                    &[],
                )?;
                let sliced = op.onnx(
                    "Slice",
                    &[
                        x.into(),
                        Input::Ints(&[0, 0, 0, 0]),
                        (&ends).into(),
                        Input::Ints(&[1, 2, 3, 4]),
                    ],
                    &[],
                )?;
                op.onnx(
                    "Where",
                    &[(&active).into(), (&sliced).into(), Input::F32(0.0)],
                    &[],
                )
            };
            for (i, trace) in result.verify_traces.iter().enumerate() {
                if let Some(traj) = &trace.gdn_trajectory {
                    let guarded = guard_5d(
                        &mut op,
                        traj,
                        g.linear_value_heads as i64,
                        g.linear_key_width as i64,
                        g.linear_value_width as i64,
                    )?;
                    verify_outputs.push((format!("verify_gdn_trajectory.{i}"), guarded));
                }
                if let Some(conv_in) = &trace.gdn_conv_in {
                    let guarded = guard_3d(&mut op, conv_in, gdn_channels)?;
                    verify_outputs.push((format!("verify_gdn_conv_in.{i}"), guarded));
                }
                if let Some(ple_in) = &trace.ple_conv_in {
                    let guarded = guard_3d(&mut op, ple_in, ple_channels)?;
                    verify_outputs.push((format!("verify_ple_conv_in.{i}"), guarded));
                }
                if let Some(tail_in) = &trace.qsa_tail_in
                    && !fixed_qsa
                {
                    let guarded = guard_3d(&mut op, tail_in, qsa_tail_width)?;
                    verify_outputs.push((format!("verify_qsa_tail_in.{i}"), guarded));
                }
            }
        }
        graph.output("logits", &logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        let mut auxiliary_outputs = Vec::new();
        if extras.export_mtp_hidden {
            graph.output("mtp_hidden_state", &result.stream_hidden)?;
            auxiliary_outputs.push("mtp_hidden_state".into());
        }
        if let Some(taps) = &tap_features {
            graph.output("hidden_tap_features", taps)?;
            auxiliary_outputs.push("hidden_tap_features".into());
        }
        for (name, value) in verify_outputs {
            graph.output(&name, &value)?;
            auxiliary_outputs.push(name);
        }
        for (i, state) in result.states.into_iter().enumerate() {
            let mut outputs = Vec::new();
            match state.mixer {
                MixerState::GatedDelta(s) => outputs.extend([
                    (format!("present_state.{i}.gdn_conv"), s.convolution),
                    (format!("present_state.{i}.gdn_recurrent"), s.recurrent),
                ]),
                MixerState::Indexed(s) if fixed_sparse_qsa => outputs.extend([
                    (format!("present_state.{i}.fixed_key"), s.key),
                    (format!("present_state.{i}.fixed_value"), s.value),
                    (format!("present_state.{i}.pooled"), s.pooled_keys),
                    (format!("present_state.{i}.tail"), s.tail),
                ]),
                MixerState::Indexed(s) if fixed_qsa => outputs.extend([
                    (format!("present_state.{i}.fixed_key"), s.key),
                    (format!("present_state.{i}.fixed_value"), s.value),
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
            logits_indices_input: logits_indices_input.map(str::to_owned),
            valid_tokens_input: valid_tokens_input.map(str::to_owned),
            logits_output: Some("logits".into()),
            hidden_output: Some("last_hidden_state".into()),
            kv_layout: (!kv_inputs.is_empty())
                .then_some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
            kv_inputs: (!kv_inputs.is_empty()).then_some(kv_inputs),
            kv_outputs: (!kv_outputs.is_empty()).then_some(kv_outputs),
            state_pairs: Some(state_pairs),
            state_groups: groups,
            auxiliary_outputs,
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
