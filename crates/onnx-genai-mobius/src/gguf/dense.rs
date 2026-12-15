// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! GGUF dense-profile fact resolution and source-key to semantic-role binding.
//! No graph operation construction lives in this input frontend.
use crate::component::{LinearWeights, TensorBinding};
use crate::models::dense::{
    self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
    NormalizationWeights, QueryKeyNorm, ResolvedDenseModel, RotaryLayout, RoutedWeights,
};
use crate::nn::{Routing, SelectedNormalization};
use crate::{MobiusError, Result};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;
fn invalid(field: &str, reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF dense field {field:?}: {reason}"))
}
fn require(field: &str, condition: bool, reason: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(field, reason))
    }
}
pub(super) fn integer(value: M<'_>, field: &str) -> Result<usize> {
    let value = match value {
        M::Uint8(v) => u64::from(v),
        M::Uint16(v) => u64::from(v),
        M::Uint32(v) => u64::from(v),
        M::Uint64(v) => v,
        M::Int8(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        M::Int16(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        M::Int32(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        M::Int64(v) => u64::try_from(v).map_err(|_| invalid(field, "negative geometry"))?,
        _ => {
            return Err(invalid(
                field,
                "expected integer geometry, not boolean or float",
            ));
        }
    };
    usize::try_from(value).map_err(|_| invalid(field, "geometry exceeds host address space"))
}
fn numeric(value: M<'_>, field: &str) -> Result<f64> {
    let n = match value {
        M::Float32(v) => f64::from(v),
        M::Float64(v) => v,
        M::Bool(_) | M::String(_) | M::Array(_) => {
            return Err(invalid(field, "expected finite number"));
        }
        other => integer(other, field)? as f64,
    };
    require(field, n.is_finite(), "number must be finite")?;
    Ok(n)
}
pub(super) fn scalar(index: &GgufIndex<'_>, key: &str) -> Result<usize> {
    integer(
        *index
            .metadata
            .get(key)
            .ok_or_else(|| invalid(key, "required metadata is missing"))?,
        key,
    )
}
pub(super) fn layer_integer(
    index: &GgufIndex<'_>,
    key: &str,
    layer: usize,
    count: usize,
    default: Option<usize>,
) -> Result<usize> {
    match index.metadata.get(key) {
        None => default.ok_or_else(|| invalid(key, "required metadata is missing")),
        Some(M::Array(array)) => {
            let mut selected = None;
            let mut actual = 0;
            for value in array.iter() {
                let value = integer(value?, key)?;
                if actual == layer {
                    selected = Some(value);
                }
                actual += 1;
            }
            require(
                key,
                actual == count,
                "per-layer inventory must equal block_count",
            )?;
            selected.ok_or_else(|| invalid(key, "layer index is outside declared inventory"))
        }
        Some(value) => integer(*value, key),
    }
}
pub(super) fn number(index: &GgufIndex<'_>, key: &str, default: Option<f64>) -> Result<f64> {
    index
        .metadata
        .get(key)
        .map(|v| numeric(*v, key))
        .unwrap_or_else(|| default.ok_or_else(|| invalid(key, "required metadata is missing")))
}

/// Some original formats use the legacy LayerNorm epsilon spelling for RMS.
/// This cold parser is opt-in per frontend; it does not broaden other profiles.
pub(super) fn rms_epsilon(index: &GgufIndex<'_>, prefix: &str) -> Result<f32> {
    let rms_key = format!("{prefix}.attention.layer_norm_rms_epsilon");
    let legacy_key = format!("{prefix}.attention.layer_norm_epsilon");
    let (epsilon, field) = match (
        index.metadata.get(rms_key.as_str()),
        index.metadata.get(legacy_key.as_str()),
    ) {
        (Some(_), Some(_)) => {
            let rms = number(index, &rms_key, None)?;
            let legacy = number(index, &legacy_key, None)?;
            if rms != legacy {
                return Err(invalid(
                    &rms_key,
                    format!(
                        "conflicting RMS epsilon {rms} and legacy epsilon {legacy} from {legacy_key}; supply matching original normalization facts"
                    ),
                ));
            }
            (rms, rms_key.as_str())
        }
        (Some(_), None) => (number(index, &rms_key, None)?, rms_key.as_str()),
        _ => (number(index, &legacy_key, None)?, legacy_key.as_str()),
    };
    let epsilon = epsilon as f32;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(invalid(
            field,
            format!(
                "resolved Float32 epsilon {epsilon:?}; supply finite positive representable RMS epsilon"
            ),
        ));
    }
    Ok(epsilon)
}

// This is the authored semantic fact contract for this one frontend profile.
// Every accepted key below is actually read/validated during resolution. Adding
// a new architecture fact requires implementing its graph behavior or an
// explicit supported-value check, not silently extending this list.
const DENSE_FACT_SUFFIXES: &[&str] = &[
    "block_count",
    "embedding_length",
    "context_length",
    "vocab_size",
    "feed_forward_length",
    "attention.causal",
    "attention.layer_norm_rms_epsilon",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.scale",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "expert_count",
    "rope.freq_base",
    "rope.dimension_count",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
fn validate_dense_fact_closure(index: &GgufIndex<'_>, profile: DenseProfile) -> Result<()> {
    let prefix = format!("{}.", profile.namespace());
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix(&prefix) {
            require(
                key,
                DENSE_FACT_SUFFIXES.contains(&suffix)
                    || (matches!(profile, DenseProfile::Qwen3Moe)
                        && matches!(suffix, "expert_used_count" | "expert_feed_forward_length")),
                "architecture metadata is not consumed by this dense topology; implement its declared semantics in the architecture frontend or select a matching builder, rather than dropping the field",
            )?;
        }
    }
    Ok(())
}
#[derive(Clone, Copy)]
pub(super) enum DenseProfile {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Gemma,
}
impl DenseProfile {
    fn namespace(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Gemma => "gemma",
        }
    }
    fn rotary_layout(self) -> RotaryLayout {
        match self {
            Self::Llama => RotaryLayout::AdjacentPairs,
            Self::Qwen2 | Self::Qwen3 | Self::Qwen3Moe | Self::Gemma => RotaryLayout::SplitHalves,
        }
    }
}

pub(super) fn optional_layer_integer(
    index: &GgufIndex<'_>,
    key: &str,
    layer: usize,
    count: usize,
) -> Result<Option<usize>> {
    if index.metadata.contains_key(key) {
        layer_integer(index, key, layer, count, None).map(Some)
    } else {
        Ok(None)
    }
}
pub(super) fn projection(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> LinearWeights {
    let weight = format!("{stem}.weight");
    let bias = format!("{stem}.bias");
    LinearWeights {
        weight,
        bias: tensors.contains_key(&bias).then_some(bias),
    }
}
pub(super) fn bindings(index: &GgufIndex<'_>) -> BTreeMap<String, TensorBinding> {
    let mut tensors = BTreeMap::new();
    for (name, tensor) in &index.tensors {
        tensors.insert(
            name.clone(),
            TensorBinding {
                name: name.clone(),
                storage_dtype: tensor.storage.dtype,
                storage_shape: tensor.storage.shape.clone(),
                logical_shape: tensor
                    .decoded_shape
                    .as_ref()
                    .unwrap_or(&tensor.storage.shape)
                    .clone(),
                packed_format: tensor.packed_format.map(str::to_owned),
            },
        );
    }
    tensors
}
pub(super) fn resolve_dense(
    index: &GgufIndex<'_>,
    profile: DenseProfile,
    cache_dtype: DataType,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedDenseModel> {
    let key = |suffix: &str| format!("{}.{}", profile.namespace(), suffix);
    require(
        "tensor inventory",
        index.tensors.len() <= max_tensors,
        "tensor inventory exceeds configured construction bound",
    )?;
    require(
        "general.architecture",
        matches!(
            index.metadata.get("general.architecture"),
            Some(M::String(actual)) if *actual == profile.namespace()
        ),
        "frontend selection must match the actual declared architecture",
    )?;
    require(
        "general.type",
        matches!(
            index.metadata.get("general.type"),
            None | Some(M::String("model"))
        ),
        "adapter containers are not base models",
    )?;
    require(
        &key("attention.causal"),
        matches!(
            index.metadata.get(key("attention.causal").as_str()),
            None | Some(M::Bool(true))
        ),
        "noncausal topology requires its actual structural builder",
    )?;
    validate_dense_fact_closure(index, profile)?;
    let count = scalar(index, &key("block_count"))?;
    require(
        &key("block_count"),
        count <= max_layers,
        "layer inventory exceeds configured construction bound",
    )?;
    for suffix in [
        "expert_count",
        "attention.sliding_window",
        "attention.sliding_window_pattern",
    ] {
        let field = key(suffix);
        if let Some(value) = index.metadata.get(field.as_str()) {
            if (suffix == "expert_count" && matches!(profile, DenseProfile::Qwen3Moe))
                || (suffix == "attention.sliding_window" && matches!(profile, DenseProfile::Llama))
            {
                continue;
            }
            require(
                &field,
                integer(*value, &field)? == 0,
                "routed experts/sliding-window topology is not implemented by this profile",
            )?;
        }
    }
    // This frontend interprets only an explicitly declared uniform scalar
    // window. Missing and zero retain full attention; no Mistral default or
    // alternating layer schedule is inferred from a model name.
    let attention_window = if matches!(profile, DenseProfile::Llama) {
        match index.metadata.get(key("attention.sliding_window").as_str()) {
            None => None,
            Some(value) => match integer(*value, &key("attention.sliding_window"))? {
                0 => None,
                width => Some(width),
            },
        }
    } else {
        None
    };
    require(
        &key("rope.scaling.type"),
        matches!(
            index.metadata.get(key("rope.scaling.type").as_str()),
            None | Some(M::String("none" | "linear"))
        ),
        "rotary-scaling topology needs its actual structural implementation",
    )?;
    let tensors = bindings(index);
    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, &key("attention.head_count"), i, count, None)?;
        let kh = layer_integer(index, &key("attention.head_count_kv"), i, count, Some(qh))?;
        let rotary_width = optional_layer_integer(index, &key("rope.dimension_count"), i, count)?;
        if let Some(rotary) = rotary_width {
            let rows = tensors
                .get(&format!("{stem}.attn_q.weight"))
                .and_then(|t| t.logical_shape.first())
                .copied();
            require(
                &key("rope.dimension_count"),
                rotary.checked_mul(qh) == rows,
                "this source frontend requires its declared full-width rotary basis; use a source frontend with a verified partial-prefix basis contract",
            )?;
        }
        layers.push(DenseLayerDefinition {
            residual: crate::models::dense::ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.attn_norm.weight"),
                        bias: None,
                    }),
                    post_norm: None,
                    qkv: crate::models::dense::QkvWeights::Separate {
                        query: projection(&tensors, &format!("{stem}.attn_q")),
                        key: projection(&tensors, &format!("{stem}.attn_k")),
                        value: projection(&tensors, &format!("{stem}.attn_v")),
                    },
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: match profile {
                        DenseProfile::Qwen3 | DenseProfile::Qwen3Moe => QueryKeyNorm::PerHeadRms {
                            query: format!("{stem}.attn_q_norm.weight"),
                            key: format!("{stem}.attn_k_norm.weight"),
                            epsilon: number(index, &key("attention.layer_norm_rms_epsilon"), None)?
                                as f32,
                        },
                        DenseProfile::Llama | DenseProfile::Qwen2 | DenseProfile::Gemma => {
                            QueryKeyNorm::None
                        }
                    },
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder {
                        window: attention_window,
                    },
                    query_heads: qh,
                    kv_heads: kh,
                    rotary_width,
                    declared_key_width: optional_layer_integer(
                        index,
                        &key("attention.key_length"),
                        i,
                        count,
                    )?,
                    declared_value_width: optional_layer_integer(
                        index,
                        &key("attention.value_length"),
                        i,
                        count,
                    )?,
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(if matches!(profile, DenseProfile::Qwen3Moe) {
                    FeedForwardWeights::Routed(RoutedWeights {
                        router: projection(&tensors, &format!("{stem}.ffn_gate_inp")),
                        gate: format!("{stem}.ffn_gate_exps.weight"),
                        up: format!("{stem}.ffn_up_exps.weight"),
                        down: format!("{stem}.ffn_down_exps.weight"),
                        experts: scalar(index, &key("expert_count"))?,
                        routing: Routing {
                            selected: scalar(index, &key("expert_used_count"))?,
                            normalization: SelectedNormalization::Sum {
                                floor: 6.103_515_6e-5,
                            },
                            output_scale: 1.,
                        },
                    })
                } else {
                    FeedForwardWeights::Gated {
                        gate_up: crate::models::dense::GateUpWeights::Separate {
                            gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                            up: projection(&tensors, &format!("{stem}.ffn_up")),
                        },
                        down: projection(&tensors, &format!("{stem}.ffn_down")),
                    }
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.ffn_norm.weight"),
                    bias: None,
                }),
                post_norm: None,
                declared_width: if matches!(profile, DenseProfile::Qwen3Moe) {
                    let selected = scalar(index, &key("expert_used_count"))?;
                    let explicit = optional_layer_integer(
                        index,
                        &key("expert_feed_forward_length"),
                        i,
                        count,
                    )?;
                    Some(match explicit.filter(|&n| n != 0) {
                        Some(n) => n,
                        None => layer_integer(index, &key("feed_forward_length"), i, count, None)?
                            .checked_div(selected)
                            .ok_or_else(|| {
                                invalid(
                                    &key("expert_used_count"),
                                    "selected expert count must be positive",
                                )
                            })?,
                    })
                } else {
                    optional_layer_integer(index, &key("feed_forward_length"), i, count)?
                },
            },
        });
    }
    let output_stem =
        if !matches!(profile, DenseProfile::Gemma) && tensors.contains_key("output.weight") {
            "output"
        } else {
            "token_embd"
        };
    let weights = DenseWeights {
        embedding: "token_embd.weight".into(),
        output_norm: crate::models::dense::NormalizationWeights::Affine {
            scale: "output_norm.weight".into(),
            bias: None,
        },
        output: if output_stem == "output" {
            projection(&tensors, output_stem)
        } else {
            LinearWeights {
                weight: "token_embd.weight".into(),
                bias: None,
            }
        },
    };
    if matches!(profile, DenseProfile::Gemma) {
        require(
            &key("attention.scale"),
            number(index, &key("attention.scale"), Some(0.))? == 0.,
            "this dense profile fixes attention to inverse square-root of actual head width; a custom scale needs its declared topology",
        )?;
    }
    let hidden = scalar(index, &key("embedding_length"))?;
    let def = DenseDefinition {
        attention_softcap: None,
        final_softcap: None,
        normalization: crate::models::dense::NormalizationKind::Rms,
        residual_gain: 1.,
        logits_gain: 1.,
        embedding_gain: if matches!(profile, DenseProfile::Gemma) {
            (hidden as f32).sqrt()
        } else {
            1.
        },
        activation: if matches!(profile, DenseProfile::Gemma) {
            crate::nn::Activation::GeluTanh
        } else {
            crate::nn::Activation::Silu
        },
        hidden,
        max_sequence_length: scalar(index, &key("context_length"))?,
        declared_input_vocab: index
            .metadata
            .get(key("vocab_size").as_str())
            .map(|v| integer(*v, &key("vocab_size")))
            .transpose()?,
        epsilon: number(index, &key("attention.layer_norm_rms_epsilon"), None)? as f32,
        position: dense::PositionEncoding::Rotary {
            base: number(index, &key("rope.freq_base"), Some(10000.))?,
            scale: number(
                index,
                &key("rope.scaling.factor"),
                Some(number(index, &key("rope.scale_linear"), Some(1.))?),
            )? as f32,
            layout: profile.rotary_layout(),
            factors: if tensors.contains_key("rope_freqs.weight") {
                dense::RotaryFactors::Static {
                    source: "rope_freqs.weight".into(),
                }
            } else {
                dense::RotaryFactors::None
            },
            cos_sin_scale: 1.,
        },
        attention_scale: index
            .metadata
            .get(key("attention.scale").as_str())
            .map(|v| numeric(*v, &key("attention.scale")).map(|n| n as f32))
            .transpose()?
            .filter(|v| *v != 0.),
        cache_dtype,
        weights,
        layers,
        tensors,
    };
    dense::resolve(def, max_layers, max_tensors)
}
#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, Dim, WeightRef};
    use onnx_runtime_loader::{GgufTensorMetadata, KeyedTensorMetadata};
    fn fixture(tied: bool, biases: bool) -> GgufIndex<'static> {
        let mut tensors = BTreeMap::new();
        let mut add = |name: &str, shape: &[usize]| {
            tensors.insert(
                name.into(),
                GgufTensorMetadata {
                    storage: KeyedTensorMetadata {
                        dtype: DataType::Float32,
                        shape: shape.into(),
                        offset: 0,
                        bytes: shape.iter().product::<usize>() * 4,
                    },
                    packed_format: None,
                    decoded_shape: None,
                },
            );
        };
        add("token_embd.weight", &[13, 16]);
        add("output_norm.weight", &[16]);
        if !tied {
            add("output.weight", &[7, 16]);
            if biases {
                add("output.bias", &[7]);
            }
        }
        for role in ["attn_norm", "ffn_norm"] {
            add(&format!("blk.0.{role}.weight"), &[16]);
        }
        for (role, rows, cols) in [
            ("attn_q", 16, 16),
            ("attn_k", 8, 16),
            ("attn_v", 8, 16),
            ("attn_output", 16, 16),
            ("ffn_gate", 24, 16),
            ("ffn_up", 24, 16),
            ("ffn_down", 16, 24),
        ] {
            add(&format!("blk.0.{role}.weight"), &[rows, cols]);
            if biases {
                add(&format!("blk.0.{role}.bias"), &[rows]);
            }
        }
        GgufIndex {
            tensors,
            metadata: BTreeMap::from([
                ("general.architecture", M::String("llama")),
                ("llama.block_count", M::Uint32(1)),
                ("llama.context_length", M::Uint32(64)),
                ("llama.embedding_length", M::Uint32(16)),
                ("llama.attention.head_count", M::Uint32(4)),
                ("llama.attention.head_count_kv", M::Uint32(2)),
                ("llama.attention.layer_norm_rms_epsilon", M::Float32(1e-5)),
            ]),
        }
    }
    fn lower(
        config: &dense::ResolvedDenseModel,
        max_nodes: usize,
        max_inline_bytes: usize,
    ) -> Result<crate::models::decoder::BuiltModel> {
        let module = dense::DenseDecoder::new(config.clone(), max_inline_bytes)?;
        dense::CausalLMTask::default().build(
            &module,
            crate::builder::Limits {
                max_nodes,
                max_inline_bytes,
            },
        )
    }
    #[test]
    fn direct_dense_builds_real_gqa_cache_bias_and_output_vocabulary_contracts() -> Result<()> {
        for cache in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let index = fixture(false, true);
            let config = resolve_dense(&index, DenseProfile::Llama, cache, 4, 64)?;
            let model = lower(&config, 1024, 4096)?;
            assert_eq!((model.input_vocab, model.output_vocab), (13, 7));
            assert_eq!(model.decoder.kv_inputs.as_ref().unwrap().len(), 2);
            assert!(
                model
                    .graph
                    .initializers()
                    .values()
                    .filter(|w| matches!(w, WeightRef::Unresolved { .. }))
                    .count()
                    == index.tensors.len()
            );
            let attention = model
                .graph
                .nodes()
                .iter()
                .map(|(_, n)| n)
                .find(|n| n.op_type == "Attention")
                .expect("actual attention node");
            assert!(matches!(
                attention.attributes["q_num_heads"],
                Attribute::Int(4)
            ));
            assert!(matches!(
                attention.attributes["kv_num_heads"],
                Attribute::Int(2)
            ));
            assert_eq!(attention.inputs()[3], None);
            for (past, present) in model
                .decoder
                .kv_inputs
                .unwrap()
                .into_iter()
                .zip(model.decoder.kv_outputs.unwrap())
            {
                for name in [past, present] {
                    let value = model
                        .graph
                        .values()
                        .iter()
                        .map(|(_, v)| v)
                        .find(|v| v.name.as_deref() == Some(name.as_str()))
                        .expect("actual cache port");
                    assert_eq!(value.dtype(), cache);
                    assert_eq!(value.shape()[1], Dim::Static(2));
                    assert_eq!(value.shape()[3], Dim::Static(4));
                }
            }
        }
        Ok(())
    }
    #[test]
    fn direct_dense_tied_output_keeps_single_original_embedding_source() -> Result<()> {
        let index = fixture(true, false);
        let config = resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64)?;
        let model = lower(&config, 1024, 4096)?;
        assert_eq!(model.output_vocab, 13);
        assert_eq!(
            model
                .source_bindings
                .iter()
                .filter(|t| t.name == "token_embd.weight")
                .count(),
            1
        );
        assert!(
            !model
                .source_bindings
                .iter()
                .any(|t| t.name == "output.weight")
        );
        Ok(())
    }
    #[test]
    fn direct_dense_rejects_false_geometry_and_unconsumed_tensor_semantics() {
        let mut index = fixture(false, false);
        index
            .metadata
            .insert("llama.attention.head_count", M::Bool(true));
        assert!(resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64).is_err());
        let mut index = fixture(false, false);
        index
            .metadata
            .insert("llama.rope.dimension_count", M::Uint32(2));
        assert!(resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64).is_err());
        index.metadata.remove("llama.rope.dimension_count");
        let extra = index.tensors.remove("output.weight").unwrap();
        index
            .tensors
            .insert("unmodeled.branch.weight".into(), extra);
        assert!(resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64).is_err());
    }
    #[test]
    fn llama_explicit_uniform_window_masks_only_when_declared_and_rejects_pattern() -> Result<()> {
        let mut index = fixture(false, false);
        for window in [None, Some(0), Some(2)] {
            index.metadata.remove("llama.attention.sliding_window");
            if let Some(window) = window {
                index
                    .metadata
                    .insert("llama.attention.sliding_window", M::Uint32(window));
            }
            let model = lower(
                &resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64)?,
                2048,
                8192,
            )?;
            let attention = model
                .graph
                .nodes()
                .iter()
                .find(|(_, node)| node.op_type == "Attention")
                .unwrap()
                .1;
            assert_eq!(attention.inputs()[3].is_some(), window == Some(2));
        }
        for (field, value) in [
            ("llama.attention.sliding_window_pattern", M::Uint32(2)),
            ("llama.attention.sliding_window", M::Int32(-1)),
            ("llama.attention.sliding_window", M::Float32(2.)),
            ("llama.attention.sliding_window", M::Bool(true)),
        ] {
            index.metadata.insert(field, value);
            let error = resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64)
                .unwrap_err()
                .to_string();
            assert!(error.contains(field), "{error}");
            index.metadata.remove(field);
            assert!(resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64).is_ok());
        }
        Ok(())
    }
    #[test]
    fn direct_dense_unknown_architecture_facts_refuse_then_same_index_retries() -> Result<()> {
        let mut index = fixture(false, false);
        for field in [
            "llama.attention.logit_softcap",
            "llama.rope.scaling.future_method",
            "llama.new_residual_semantics",
        ] {
            index.metadata.insert(field, M::Float32(30.));
            let error = match resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64) {
                Ok(_) => panic!("unimplemented architecture field {field} unexpectedly admitted"),
                Err(error) => error,
            };
            let message = error.to_string();
            assert!(
                message.contains(field) && message.contains("not consumed"),
                "{message}"
            );
            index.metadata.remove(field);
            let config = resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64)?;
            let model = lower(&config, 1024, 4096)?;
            assert!(
                model
                    .graph
                    .nodes()
                    .iter()
                    .any(|(_, node)| node.op_type == "Attention")
            );
        }
        Ok(())
    }
    #[test]
    fn direct_dense_expansion_is_bounded_before_graph_construction() {
        let index = fixture(false, false);
        let config = resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 64).unwrap();
        assert!(lower(&config, 1, 4096).is_err());
        assert!(lower(&config, 1024, 4).is_err());
        assert!(resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 0, 64).is_err());
        assert!(resolve_dense(&index, DenseProfile::Llama, DataType::Float32, 4, 1).is_err());
    }
    #[test]
    fn qwen2_frontend_resolves_actual_namespace_biases_and_split_half_then_retries() -> Result<()> {
        let mut index = fixture(false, true);
        index.metadata = BTreeMap::from([
            ("general.architecture", M::String("qwen2")),
            ("qwen2.block_count", M::Uint32(1)),
            ("qwen2.embedding_length", M::Uint32(16)),
            ("qwen2.context_length", M::Uint32(64)),
            ("qwen2.attention.head_count", M::Uint32(4)),
            ("qwen2.attention.head_count_kv", M::Uint32(2)),
            ("qwen2.attention.layer_norm_rms_epsilon", M::Float32(1e-5)),
        ]);
        let model = lower(
            &resolve_dense(&index, DenseProfile::Qwen2, DataType::Float32, 4, 64)?,
            1024,
            4096,
        )?;
        let rotary = model
            .graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .collect::<Vec<_>>();
        assert_eq!(rotary.len(), 2);
        assert!(
            rotary
                .iter()
                .all(|(_, n)| matches!(n.attributes["interleaved"], Attribute::Int(0)))
        );
        assert!(
            model
                .source_bindings
                .iter()
                .any(|t| t.name == "blk.0.attn_q.bias")
        );
        index
            .metadata
            .insert("qwen2.attention.logit_softcap", M::Float32(30.));
        let error =
            resolve_dense(&index, DenseProfile::Qwen2, DataType::Float32, 4, 64).unwrap_err();
        assert!(error.to_string().contains("qwen2.attention.logit_softcap"));
        index.metadata.remove("qwen2.attention.logit_softcap");
        assert!(resolve_dense(&index, DenseProfile::Qwen2, DataType::Float32, 4, 64).is_ok());
        // Declaring qwen2 must not search a reconstructed/aliased llama map.
        index.metadata.remove("qwen2.embedding_length");
        index
            .metadata
            .insert("llama.embedding_length", M::Uint32(16));
        assert!(resolve_dense(&index, DenseProfile::Qwen2, DataType::Float32, 4, 64).is_err());
        Ok(())
    }
    #[test]
    fn qwen3_requires_both_actual_per_head_scales_and_owns_its_namespace() -> Result<()> {
        let mut index = fixture(false, true);
        index.metadata = BTreeMap::from([
            ("general.architecture", M::String("qwen3")),
            ("qwen3.block_count", M::Uint32(1)),
            ("qwen3.embedding_length", M::Uint32(16)),
            ("qwen3.context_length", M::Uint32(64)),
            ("qwen3.attention.head_count", M::Uint32(4)),
            ("qwen3.attention.head_count_kv", M::Uint32(2)),
            ("qwen3.attention.layer_norm_rms_epsilon", M::Float32(1e-5)),
        ]);
        let scale = || GgufTensorMetadata {
            storage: KeyedTensorMetadata {
                dtype: DataType::Float32,
                shape: vec![4],
                offset: 0,
                bytes: 16,
            },
            packed_format: None,
            decoded_shape: None,
        };
        assert!(
            resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64)
                .unwrap_err()
                .to_string()
                .contains("attn_q_norm.weight")
        );
        index
            .tensors
            .insert("blk.0.attn_q_norm.weight".into(), scale());
        assert!(
            resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64)
                .unwrap_err()
                .to_string()
                .contains("attn_k_norm.weight")
        );
        index
            .tensors
            .insert("blk.0.attn_k_norm.weight".into(), scale());
        let model = lower(
            &resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64)?,
            1024,
            4096,
        )?;
        for role in ["blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"] {
            assert!(model.source_bindings.iter().any(|t| t.name == role));
        }
        for node in model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
        {
            let input = node.inputs()[0].unwrap();
            let reshape = model
                .graph
                .nodes()
                .values()
                .find(|producer| {
                    producer.op_type == "Reshape" && producer.outputs().contains(&Some(input))
                })
                .expect("RoPE receives flattened normalized heads");
            let normalized = reshape.inputs()[0].unwrap();
            let rms = model
                .graph
                .nodes()
                .values()
                .find(|producer| {
                    producer.op_type == "RMSNormalization"
                        && producer.outputs().contains(&Some(normalized))
                })
                .expect("head flatten follows actual per-head RMS");
            let scale = model
                .graph
                .value(rms.inputs()[1].unwrap())
                .name
                .as_deref()
                .unwrap();
            assert!(matches!(
                scale,
                "blk.0.attn_q_norm.weight" | "blk.0.attn_k_norm.weight"
            ));
            assert!(matches!(node.attributes["interleaved"], Attribute::Int(0)));
        }
        index
            .tensors
            .get_mut("blk.0.attn_k_norm.weight")
            .unwrap()
            .storage
            .shape = vec![8];
        let error =
            resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64).unwrap_err();
        assert!(error.to_string().contains("per-head query/key RMS"));
        index
            .tensors
            .insert("blk.0.attn_k_norm.weight".into(), scale());
        assert!(resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64).is_ok());
        assert!(resolve_dense(&index, DenseProfile::Qwen2, DataType::Float32, 4, 64).is_err());
        index
            .metadata
            .insert("qwen3.attention.logit_softcap", M::Float32(30.));
        assert!(
            resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64)
                .unwrap_err()
                .to_string()
                .contains("qwen3.attention.logit_softcap")
        );
        index.metadata.remove("qwen3.attention.logit_softcap");
        assert!(resolve_dense(&index, DenseProfile::Qwen3, DataType::Float32, 4, 64).is_ok());
        Ok(())
    }
    #[test]
    fn gemma_preserves_effective_norm_tied_raw_weights_and_explicit_gelu_gain() -> Result<()> {
        let mut index = fixture(true, false);
        index.metadata = BTreeMap::from([
            ("general.architecture", M::String("gemma")),
            ("gemma.block_count", M::Uint32(1)),
            ("gemma.embedding_length", M::Uint32(16)),
            ("gemma.context_length", M::Uint32(64)),
            ("gemma.attention.head_count", M::Uint32(4)),
            ("gemma.attention.head_count_kv", M::Uint32(2)),
            ("gemma.attention.layer_norm_rms_epsilon", M::Float32(1e-5)),
            ("gemma.rope.freq_base", M::Float32(10000.)),
        ]);
        let config = resolve_dense(&index, DenseProfile::Gemma, DataType::Float32, 4, 64)?;
        let model = lower(&config, 1024, 4096)?;
        assert_eq!(model.output_vocab, 13);
        assert!(model.graph.nodes().values().any(|n| n.op_type == "Gelu"
            && matches!(&n.attributes["approximate"], Attribute::String(v) if v == b"tanh")));
        assert!(!model.graph.nodes().values().any(|n| n.op_type == "Swish"));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "RotaryEmbedding")
                .all(|n| matches!(n.attributes["interleaved"], Attribute::Int(0)))
        );
        assert_eq!(
            model
                .source_bindings
                .iter()
                .filter(|t| t.name == "token_embd.weight")
                .count(),
            1
        );
        assert!(
            model
                .source_bindings
                .iter()
                .any(|t| t.name == "output_norm.weight")
        );
        // A separate output is not the primary Gemma tied-head contract; do not silently ignore it.
        let source = &index.tensors["token_embd.weight"];
        let extra = GgufTensorMetadata {
            storage: KeyedTensorMetadata {
                dtype: source.storage.dtype,
                shape: source.storage.shape.clone(),
                offset: source.storage.offset,
                bytes: source.storage.bytes,
            },
            packed_format: source.packed_format,
            decoded_shape: source.decoded_shape.clone(),
        };
        index.tensors.insert("output.weight".into(), extra);
        assert!(
            resolve_dense(&index, DenseProfile::Gemma, DataType::Float32, 4, 64)
                .unwrap_err()
                .to_string()
                .contains("output.weight")
        );
        index.tensors.remove("output.weight");
        index
            .metadata
            .insert("gemma.attention.scale", M::Float32(0.5));
        assert!(resolve_dense(&index, DenseProfile::Gemma, DataType::Float32, 4, 64).is_err());
        index.metadata.remove("gemma.attention.scale");
        index
            .metadata
            .insert("gemma.attention.sliding_window", M::Uint32(16));
        assert!(resolve_dense(&index, DenseProfile::Gemma, DataType::Float32, 4, 64).is_err());
        index.metadata.remove("gemma.attention.sliding_window");
        assert!(resolve_dense(&index, DenseProfile::Gemma, DataType::Float32, 4, 64).is_ok());
        index
            .metadata
            .insert("general.architecture", M::String("gemma2"));
        assert!(resolve_dense(&index, DenseProfile::Gemma, DataType::Float32, 4, 64).is_err());
        Ok(())
    }
}
