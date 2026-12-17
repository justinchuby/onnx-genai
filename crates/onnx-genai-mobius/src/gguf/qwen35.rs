//! Canonical sequential hybrid text GGUF source profiles.
//! Qwen3.5 tiled fields and Qwen3Next per-key grouped fields are distinct
//! declared source encodings; they share model math, never an architecture alias.
//! Original effective gammas/decay and declared V rows are consumed as exported.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::{
        dense::{FeedForwardWeights, RotaryLayout},
        sequential_hybrid::{
            self as model, AttentionDefinition, AttentionProjection, Definition, DeltaWeights,
            ExpertProjection, FfnDefinition, HeadNormalization, LayerDefinition, MixerDefinition,
            RoutedDefinition, SequentialHybrid, SourcePair,
        },
    },
    nn::{
        Activation, GatedDeltaConfig, GatedDeltaMixerConfig, GatedDeltaOutputGate, Routing,
        SelectedNormalization, ValueHeadLayout,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("sequential hybrid GGUF {field:?}: {why}"))
}
const FACTS: &[&str] = &[
    "block_count",
    "embedding_length",
    "context_length",
    "vocab_size",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.causal",
    "attention.recurrent_layers",
    "full_attention_interval",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "ssm.conv_kernel",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.time_step_rank",
    "ssm.group_count",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "expert_weights_scale",
    "nextn_predict_layers",
];
fn schedule(index: &GgufIndex<'_>, prefix: &str, count: usize) -> Result<Vec<bool>> {
    let field = format!("{prefix}.attention.recurrent_layers");
    let interval_key = format!("{prefix}.full_attention_interval");
    let interval = index
        .metadata
        .get(interval_key.as_str())
        .map(|v| integer(*v, &interval_key))
        .transpose()?;
    if interval == Some(0) {
        return Err(bad(
            &interval_key,
            "attention interval must be positive; provide the actual recurrent-layer array or an explicit positive interval",
        ));
    }
    match index.metadata.get(field.as_str()) {
        Some(M::Bool(value)) => Ok(vec![*value; count]),
        Some(M::Array(a)) if a.len() == count => a
            .iter()
            .enumerate()
            .map(|(i, v)| match v? {
                M::Bool(value) => Ok(value),
                _ => Err(bad(
                    &field,
                    format!("entry {i} must be a real boolean; re-export explicit layer types"),
                )),
            })
            .collect(),
        Some(_) => Err(bad(
            &field,
            "recurrent-layer declaration must be a boolean or boolean array exactly matching block_count",
        )),
        None => {
            let interval=interval.ok_or_else(||bad(&interval_key,"missing explicit recurrent-layer schedule; re-export attention.recurrent_layers or full_attention_interval instead of guessing a periodic model"))?;
            Ok((0..count)
                .map(|i| !(i + 1).is_multiple_of(interval))
                .collect())
        }
    }
}
fn pair(index: &GgufIndex<'_>, merged: &str, first: &str, second: &str) -> Result<SourcePair> {
    let has = |n: &str| index.tensors.contains_key(n);
    match (has(merged), has(first), has(second)) {
        (true, false, false) => Ok(SourcePair::Concatenated(merged.into())),
        (false, true, true) => Ok(SourcePair::Separate {
            first: first.into(),
            second: second.into(),
        }),
        _ => Err(bad(
            merged,
            "supply exactly one original contiguous merged matrix or both separate matrices; incomplete/duplicate projection precedence is not supported",
        )),
    }
}
/// The two actual GGUF projection encodings, not a runtime model switch.
#[derive(Clone, Copy)]
enum DeltaEncoding {
    TiledContiguousPairs,
    PerKeyGroupedFields,
}
fn next_projection_pairs(
    index: &GgufIndex<'_>,
    stem: &str,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
) -> Result<(SourcePair, SourcePair)> {
    let has = |suffix: &str| {
        index
            .tensors
            .contains_key(format!("{stem}.{suffix}.weight").as_str())
    };
    let repeat = hv.checked_div(hk).filter(|&r| r > 0).ok_or_else(|| {
        bad(
            "ssm geometry",
            "grouped fields require a positive integral value/key head ratio",
        )
    })?;
    let value = repeat.checked_mul(dv).ok_or_else(|| {
        bad(
            "ssm geometry",
            "per-key value field extent overflows host indices",
        )
    })?;
    let qkv = match (
        has("ssm_in"),
        has("attn_qkv"),
        has("attn_gate"),
        has("attn_qkv_gate"),
    ) {
        (true, false, false, false) => SourcePair::GroupedFields {
            projection: format!("{stem}.ssm_in.weight"),
            groups: hk,
            first: vec![dk, dk, value],
            second: vec![value],
        },
        (false, true, true, false) => SourcePair::Separate {
            first: format!("{stem}.attn_qkv.weight"),
            second: format!("{stem}.attn_gate.weight"),
        },
        _ => {
            return Err(bad(
                stem,
                "per-key source requires exactly original interleaved ssm_in or both optimized attn_qkv+attn_gate matrices; do not alias a globally concatenated or incomplete/duplicate layout",
            ));
        }
    };
    if !has("ssm_ba") || has("ssm_beta_alpha") || has("ssm_beta") || has("ssm_alpha") {
        return Err(bad(
            stem,
            "the per-key beta/alpha contract requires original ssm_ba [K,B_repeat,A_repeat] rows only; do not reinterpret globally contiguous beta/alpha as this layout",
        ));
    }
    let ba = SourcePair::GroupedFields {
        projection: format!("{stem}.ssm_ba.weight"),
        groups: hk,
        first: vec![repeat],
        second: vec![repeat],
    };
    Ok((qkv, ba))
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<SequentialHybrid> {
    let (prefix, moe, delta_encoding, mrope) = match index.metadata.get("general.architecture") {
        Some(M::String("qwen35")) => ("qwen35", false, DeltaEncoding::TiledContiguousPairs, true),
        Some(M::String("qwen35moe")) => {
            ("qwen35moe", true, DeltaEncoding::TiledContiguousPairs, true)
        }
        Some(M::String("qwen3next")) => {
            ("qwen3next", true, DeltaEncoding::PerKeyGroupedFields, false)
        }
        _ => {
            return Err(bad(
                "general.architecture",
                "select canonical qwen35, qwen35moe or qwen3next text source",
            ));
        }
    };
    let namespace = format!("{prefix}.");
    let decision_type = index
        .metadata
        .get(format!("{prefix}.decision.type").as_str())
        .and_then(|v| match v {
            M::String(s) => Some(*s),
            _ => None,
        });
    let has_decision = decision_type.is_some();
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix(namespace.as_str())
            && (!FACTS.contains(&suffix) || (!moe && suffix.starts_with("expert")))
            && !(has_decision
                && (suffix.starts_with("decision.") || suffix == "embedding_length_out"))
        {
            return Err(bad(
                key,
                "architectural fact has no complete semantic consumer in this conventional text-trunk profile; re-export a supported text trunk or implement the declared extension",
            ));
        }
    }
    let key = |s: &str| format!("{prefix}.{s}");
    if options.cache_dtype != DataType::Float32 {
        return Err(bad(
            "cache_dtype",
            "this mixed-state profile explicitly uses F32 KV/convolution/recurrent state; select Float32",
        ));
    }
    if !matches!(
        index.metadata.get(key("attention.causal").as_str()),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "attention.causal",
            "this profile requires causal text attention",
        ));
    }
    if index
        .metadata
        .get(key("nextn_predict_layers").as_str())
        .map(|v| integer(*v, &key("nextn_predict_layers")))
        .transpose()?
        .is_some_and(|n| n != 0)
    {
        return Err(bad(
            "nextn_predict_layers",
            "MTP/NextN requires its own task and source-role ownership; export the text trunk without MTP for this profile",
        ));
    }
    let count = scalar(index, &key("block_count"))?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "block_count",
            "source block count must be positive and within construction limit",
        ));
    }
    let hidden = scalar(index, &key("embedding_length"))?;
    let recurrent = schedule(index, prefix, count)?;
    // Validate every declared geometry slot, including GDN slots where the
    // attention operator is not emitted. Keep one resolved source of facts.
    let mut head_geometry = Vec::with_capacity(count);
    let mut ordinary_ffn = Vec::with_capacity(count);
    for i in 0..count {
        let heads = layer_integer(index, &key("attention.head_count"), i, count, None)?;
        let kv = layer_integer(index, &key("attention.head_count_kv"), i, count, None)?;
        if heads == 0 || kv == 0 || !heads.is_multiple_of(kv) {
            return Err(bad(
                "attention.head_count/head_count_kv",
                format!(
                    "layer {i} requires positive integral query/KV head grouping, including unused declared GDN slots"
                ),
            ));
        }
        let mut widths = [None, None];
        for (slot, field) in ["attention.key_length", "attention.value_length"]
            .iter()
            .enumerate()
        {
            if index.metadata.contains_key(key(field).as_str()) {
                let width = layer_integer(index, &key(field), i, count, None)?;
                if width == 0 {
                    return Err(bad(
                        field,
                        format!("layer {i} declared head width must be positive"),
                    ));
                }
                widths[slot] = Some(width);
            }
        }
        if widths[0].zip(widths[1]).is_some_and(|(a, b)| a != b) {
            return Err(bad(
                "attention.key_length/value_length",
                format!(
                    "layer {i} requires equal declared attention key/value head widths in this bounded profile"
                ),
            ));
        }
        head_geometry.push((heads, kv, widths));
        ordinary_ffn.push(
            if index
                .metadata
                .contains_key(key("feed_forward_length").as_str())
            {
                Some(layer_integer(
                    index,
                    &key("feed_forward_length"),
                    i,
                    count,
                    None,
                )?)
            } else {
                None
            },
        );
    }
    let tensors = bindings(index);
    if let Some(name) = tensors.keys().find(|name| {
        name.ends_with(".bias")
            && !name.ends_with(".ssm_dt.bias")
            && !(has_decision && name.as_str() == "cls.output.bias")
    }) {
        return Err(bad(
            name,
            "the conventional source topology is bias-free except original SSM dt bias; export the actual supported contract rather than silently extending its affine semantics",
        ));
    }
    let eps = number(index, &key("attention.layer_norm_rms_epsilon"), None)? as f32;
    // Primary HF uses fixed1e-6 L2; CPP uses source RMS epsilon. This bounded
    // profile admits their agreeing contract and never silently conflates them.
    if eps != 1e-6f32 {
        return Err(bad(
            "attention.layer_norm_rms_epsilon",
            "primary HF GDN uses L2 epsilon1e-6 while the GGUF reference passes this scalar to L2; this profile requires their agreeing1e-6 value. Re-export that conventional contract or add explicit distinct L2 semantics",
        ));
    }
    let hk = scalar(index, &key("ssm.group_count"))?;
    let hv = scalar(index, &key("ssm.time_step_rank"))?;
    let dk = scalar(index, &key("ssm.state_size"))?;
    let inner = scalar(index, &key("ssm.inner_size"))?;
    let kernel = scalar(index, &key("ssm.conv_kernel"))?;
    if hk == 0
        || hv == 0
        || dk == 0
        || kernel == 0
        || !hv.is_multiple_of(hk)
        || inner.checked_div(hv) != Some(dk)
        || !inner.is_multiple_of(hv)
    {
        return Err(bad(
            "ssm geometry",
            "source requires positive grouped key/value heads, integral inner/value-head width equal to state_size in the pinned GGUF contract; export matching actual projection/conv geometry",
        ));
    }
    let rotary = scalar(index, &key("rope.dimension_count"))?;
    if rotary == 0 || !rotary.is_multiple_of(2) {
        return Err(bad(
            "rope.dimension_count",
            "source rotary prefix must be positive and even",
        ));
    }
    if mrope {
        let sections_key = key("rope.dimension_sections");
        let sections = match index.metadata.get(sections_key.as_str()) {
            Some(M::Array(a)) if matches!(a.len(), 3 | 4) => a
                .iter()
                .map(|v| integer(v?, &sections_key))
                .collect::<Result<Vec<_>>>()?,
            _ => {
                return Err(bad(
                    &sections_key,
                    "text MRoPE requires actual3/4 integer sections; re-export rope sections",
                ));
            }
        };
        if sections.iter().try_fold(0usize, |a, &b| a.checked_add(b)) != Some(rotary / 2) {
            return Err(bad(
                &sections_key,
                "declared sections must cover exactly the positive even rotary prefix",
            ));
        }
    } else if index
        .metadata
        .contains_key(key("rope.dimension_sections").as_str())
    {
        return Err(bad(
            "rope.dimension_sections",
            "this one-dimensional text rotary profile does not consume MRoPE axes; export its actual 1D contract rather than silently dropping sections",
        ));
    }
    if !matches!(
        index.metadata.get(key("rope.scaling.type").as_str()),
        None | Some(M::String("none" | "linear"))
    ) {
        return Err(bad(
            "rope.scaling.type",
            "only declared unscaled/linear text RoPE is implemented; export this contract or implement the actual scaling topology",
        ));
    }
    let old_scale = index.metadata.get(key("rope.scale_linear").as_str());
    let new_scale = index.metadata.get(key("rope.scaling.factor").as_str());
    if old_scale.is_some() && new_scale.is_some() {
        return Err(bad(
            "rope scaling",
            "two overlapping scale declarations are ambiguous; export one actual scaling fact",
        ));
    }
    let scale = if old_scale.is_some() {
        number(index, &key("rope.scale_linear"), None)?
    } else {
        number(index, &key("rope.scaling.factor"), Some(1.))?
    } as f32;
    if matches!(
        index.metadata.get(key("rope.scaling.type").as_str()),
        Some(M::String("none"))
    ) && scale != 1.
    {
        return Err(bad(
            "rope scaling",
            "none type conflicts with non-unit scale",
        ));
    }
    let base = number(index, &key("rope.freq_base"), None)?;
    if base <= 0. || !scale.is_finite() || scale <= 0. {
        return Err(bad(
            "rope base/scale",
            "declared rotary base and F32 scale must be finite positive even when a layer schedule omits full attention",
        ));
    }
    if tensors.len() > options.max_tensors {
        return Err(bad(
            "tensor inventory",
            "source inventory exceeds coarse max_tensors; raise the construction limit or provide a smaller complete source",
        ));
    }
    let mut layers = Vec::with_capacity(count);
    for (i, &delta) in recurrent.iter().enumerate() {
        let stem = format!("blk.{i}");
        let mixer = if delta {
            let conv = format!("{stem}.ssm_conv1d.weight");
            if tensors
                .get(&conv)
                .is_none_or(|t| t.logical_shape.last() != Some(&kernel))
            {
                return Err(bad(
                    &conv,
                    "actual source convolution kernel differs from ssm.conv_kernel",
                ));
            }
            let (qkv_gate, beta_alpha) = match delta_encoding {
                DeltaEncoding::TiledContiguousPairs => (
                    pair(
                        index,
                        &format!("{stem}.attn_qkv_gate.weight"),
                        &format!("{stem}.attn_qkv.weight"),
                        &format!("{stem}.attn_gate.weight"),
                    )?,
                    pair(
                        index,
                        &format!("{stem}.ssm_beta_alpha.weight"),
                        &format!("{stem}.ssm_beta.weight"),
                        &format!("{stem}.ssm_alpha.weight"),
                    )?,
                ),
                DeltaEncoding::PerKeyGroupedFields => {
                    next_projection_pairs(index, &stem, hk, hv, dk, dk)?
                }
            };
            let layout = match delta_encoding {
                DeltaEncoding::TiledContiguousPairs => ValueHeadLayout::Tiled,
                DeltaEncoding::PerKeyGroupedFields => ValueHeadLayout::Grouped,
            };
            MixerDefinition::GatedDelta {
                config: GatedDeltaMixerConfig {
                    hidden,
                    core: GatedDeltaConfig {
                        key_heads: hk,
                        value_heads: hv,
                        key_width: dk,
                        value_width: dk,
                        l2_epsilon: 1e-6,
                        query_scale: 1. / (dk as f32).sqrt(),
                        trajectory: false,
                    },
                    dtype: DataType::Float32,
                    norm_epsilon: eps,
                    output_gate: GatedDeltaOutputGate::Silu,
                    stored_value_layout: layout,
                    output_value_layout: layout,
                },
                weights: DeltaWeights {
                    qkv_gate,
                    beta_alpha,
                    convolution: conv,
                    decay: format!("{stem}.ssm_a"),
                    dt_bias: format!("{stem}.ssm_dt.bias"),
                    norm: format!("{stem}.ssm_norm.weight"),
                    output: format!("{stem}.ssm_out.weight"),
                },
            }
        } else {
            let (heads, kv, declared_widths) = head_geometry[i];
            let qnorm = format!("{stem}.attn_q_norm.weight");
            let width=tensors.get(&qnorm).and_then(|t|if t.logical_shape.len()==1 {Some(t.logical_shape[0])}else{None}).ok_or_else(||bad(&qnorm,"actual per-head effective RMS scale is required to resolve head width without model-size guessing"))?;
            if declared_widths.into_iter().flatten().any(|n| n != width) {
                return Err(bad(
                    "attention head width",
                    format!(
                        "layer {i} declaration differs from its original per-head normalization and projection width"
                    ),
                ));
            }
            MixerDefinition::Attention(AttentionDefinition {
                projection: AttentionProjection::HeadwiseGate {
                    query: projection(&tensors, &format!("{stem}.attn_q")),
                    key: projection(&tensors, &format!("{stem}.attn_k")),
                    value: projection(&tensors, &format!("{stem}.attn_v")),
                },
                output: projection(&tensors, &format!("{stem}.attn_output")),
                head_norm: HeadNormalization::Rms {
                    query: qnorm,
                    key: format!("{stem}.attn_k_norm.weight"),
                },
                query_heads: heads,
                kv_heads: kv,
                head_width: width,
                rotary_width: rotary,
                rotary_base: base,
                rotary_scale: scale,
                rotary_layout: RotaryLayout::SplitHalves,
            })
        };
        let (ffn, declared_ffn) = if moe {
            let experts = scalar(index, &key("expert_count"))?;
            let selected = scalar(index, &key("expert_used_count"))?;
            if experts == 0 || selected == 0 || selected > experts {
                return Err(bad(
                    "expert_count/expert_used_count",
                    "require positive actual experts and selection in1..=expert_count",
                ));
            }
            let ordinary = ordinary_ffn[i].unwrap_or(0);
            let explicit = if index
                .metadata
                .contains_key(key("expert_feed_forward_length").as_str())
            {
                layer_integer(index, &key("expert_feed_forward_length"), i, count, None)?
            } else {
                0
            };
            let declared = if explicit > 0 {
                explicit
            } else {
                if ordinary == 0 || !ordinary.is_multiple_of(selected) {
                    return Err(bad(
                        "feed_forward_length",
                        format!(
                            "layer {i} missing/zero expert width requires a positive ordinary FFN width exactly divisible by selected experts; re-export explicit expert_feed_forward_length"
                        ),
                    ));
                }
                ordinary / selected
            };
            let shared_gate = projection(&tensors, &format!("{stem}.ffn_gate_shexp"));
            let explicit_shared = if index
                .metadata
                .contains_key(key("expert_shared_feed_forward_length").as_str())
            {
                layer_integer(
                    index,
                    &key("expert_shared_feed_forward_length"),
                    i,
                    count,
                    None,
                )?
            } else {
                0
            };
            let expected_shared = if explicit_shared > 0 {
                explicit_shared
            } else {
                ordinary
            };
            if expected_shared == 0
                || tensors
                    .get(&shared_gate.weight)
                    .is_none_or(|t| t.logical_shape.first() != Some(&expected_shared))
            {
                return Err(bad(
                    "expert_shared_feed_forward_length",
                    format!(
                        "layer {i} shared width must match its explicit positive value or the actual feed_forward_length fallback; re-export complete shared FFN geometry"
                    ),
                ));
            }
            (
                FfnDefinition::RoutedShared {
                    routed: RoutedDefinition {
                        router: projection(&tensors, &format!("{stem}.ffn_gate_inp")),
                        gate_up: {
                            let combined = format!("{stem}.ffn_gate_up_exps.weight");
                            let gate = format!("{stem}.ffn_gate_exps.weight");
                            let up = format!("{stem}.ffn_up_exps.weight");
                            match (
                                tensors.get(&combined),
                                tensors.contains_key(&gate),
                                tensors.contains_key(&up),
                            ) {
                                (Some(t), false, false)
                                    if t.logical_shape.len() == 3
                                        && t.logical_shape[1].is_multiple_of(2) =>
                                {
                                    ExpertProjection::Concatenated {
                                        source: combined,
                                        intermediate: t.logical_shape[1] / 2,
                                    }
                                }
                                (None, true, true) => ExpertProjection::Separate { gate, up },
                                _ => {
                                    return Err(bad(
                                        &combined,
                                        "expert gate/up requires exactly one original contiguous combined bank or both separate banks; reject incomplete/overlapping layouts",
                                    ));
                                }
                            }
                        },
                        down: format!("{stem}.ffn_down_exps.weight"),
                        experts,
                        routing: Routing {
                            selected,
                            normalization: SelectedNormalization::Sum {
                                floor: 2f32.powi(-14),
                            },
                            output_scale: number(index, &key("expert_weights_scale"), Some(1.))?
                                as f32,
                        },
                    },
                    shared_gate,
                    shared_up: projection(&tensors, &format!("{stem}.ffn_up_shexp")),
                    shared_down: projection(&tensors, &format!("{stem}.ffn_down_shexp")),
                    gate: format!("{stem}.ffn_gate_inp_shexp.weight"),
                },
                Some(declared),
            )
        } else {
            (
                FfnDefinition::Dense(FeedForwardWeights::Gated {
                    gate_up: crate::models::dense::GateUpWeights::Separate {
                        gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                        up: projection(&tensors, &format!("{stem}.ffn_up")),
                    },
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                }),
                Some(ordinary_ffn[i].filter(|&n| n > 0).ok_or_else(|| {
                    bad(
                        "feed_forward_length",
                        format!("layer {i} dense FFN requires a positive declared original width"),
                    )
                })?),
            )
        };
        layers.push(LayerDefinition {
            mixer_norm: format!("{stem}.attn_norm.weight"),
            ffn_norm: format!("{stem}.post_attention_norm.weight"),
            mixer,
            ffn,
            declared_ffn,
        });
    }
    let output = if decision_type == Some("kev") && tensors.contains_key("cls.output.weight") {
        let proj = projection(&tensors, "cls.output");
        if let Some(declared_out) = index
            .metadata
            .get(key("embedding_length_out").as_str())
            .map(|v| integer(*v, &key("embedding_length_out")))
            .transpose()?
        {
            let actual_rows = tensors
                .get("cls.output.weight")
                .and_then(|t| t.logical_shape.first().copied())
                .unwrap_or(0);
            if declared_out != actual_rows {
                return Err(bad(
                    "embedding_length_out",
                    format!(
                        "declared {declared_out} disagrees with cls.output.weight rows {actual_rows}"
                    ),
                ));
            }
        }
        proj
    } else if tensors.contains_key("output.weight") {
        projection(&tensors, "output")
    } else if has_decision && tensors.contains_key("cls.output.weight") {
        projection(&tensors, "cls.output")
    } else {
        crate::component::LinearWeights {
            weight: "token_embd.weight".into(),
            bias: tensors
                .contains_key("output.bias")
                .then(|| "output.bias".into()),
        }
    };
    let definition = Definition {
        hidden,
        context: scalar(index, &key("context_length"))?,
        input_vocab: index
            .metadata
            .get(key("vocab_size").as_str())
            .map(|v| integer(*v, &key("vocab_size")))
            .transpose()?,
        epsilon: eps,
        activation: Activation::Silu,
        embedding: "token_embd.weight".into(),
        output_norm: "output_norm.weight".into(),
        output,
        layers,
        tensors,
    };
    model::SequentialHybrid::resolve(
        definition,
        options.max_layers,
        options.max_tensors,
        options.max_inline_bytes,
    )
}
