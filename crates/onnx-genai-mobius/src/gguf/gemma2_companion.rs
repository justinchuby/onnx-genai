//! Private, bounded interpretation of original Gemma2 HF configuration facts.
use super::{
    CompanionModelConfig,
    dense::{layer_integer, number, scalar},
};
use crate::{MobiusError, Result, component::TensorBinding};
use onnx_runtime_loader::GgufIndex;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
struct Facts {
    hidden: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_width: usize,
    ffn: usize,
    vocab: usize,
    context: usize,
    epsilon: f64,
    window: usize,
    attention_cap: Option<f32>,
    final_cap: Option<f32>,
    rotary_base: f64,
    query_scalar: f64,
    local: Vec<bool>,
}
fn bad(config: &CompanionModelConfig, field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "Gemma2 companion {:?} field {field:?}: {why}; supply the original config matching this GGUF, or re-export explicit attention.scale from that original configuration",
        config.origin()
    ))
}
fn positive_integer(
    config: &CompanionModelConfig,
    object: &Map<String, Value>,
    field: &str,
) -> Result<usize> {
    object.get(field).and_then(Value::as_u64).filter(|&n|n>0).and_then(|n|usize::try_from(n).ok())
        .ok_or_else(||bad(config,field,"requires an explicit positive integer fitting host indices; strings, booleans, fractions and defaults are not geometry facts"))
}
fn positive_number(
    config: &CompanionModelConfig,
    object: &Map<String, Value>,
    field: &str,
) -> Result<f64> {
    object
        .get(field)
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.)
        .ok_or_else(|| {
            bad(
                config,
                field,
                "requires an explicit finite positive JSON number",
            )
        })
}
fn cap(
    config: &CompanionModelConfig,
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<f32>> {
    match object.get(field) {
        Some(Value::Null) => Ok(None),
        Some(value) => {
            let n = value
                .as_f64()
                .filter(|n| n.is_finite() && *n >= 0.)
                .ok_or_else(|| {
                    bad(
                        config,
                        field,
                        "softcap must be explicit null or finite nonnegative number",
                    )
                })?;
            if n == 0. {
                return Ok(None);
            }
            let n = n as f32;
            if !n.is_finite() || n <= 0. {
                return Err(bad(
                    config,
                    field,
                    "positive softcap is not representable in F32",
                ));
            }
            Ok(Some(n))
        }
        None => Err(bad(
            config,
            field,
            "missing authoritative original softcap; the companion cannot supplement or guess topology beyond the missing attention scale",
        )),
    }
}
fn rotary_base(config: &CompanionModelConfig, object: &Map<String, Value>) -> Result<f64> {
    if object
        .get("rope_scaling")
        .is_some_and(|value| !value.is_null())
    {
        return Err(bad(
            config,
            "rope_scaling",
            "non-null scaling requires an implemented source policy; this companion cannot change the original unscaled rotary graph",
        ));
    }
    let flat = object
        .get("rope_theta")
        .map(|_| positive_number(config, object, "rope_theta"))
        .transpose()?;
    let nested = match object.get("rope_parameters") {
        None | Some(Value::Null) => None,
        Some(Value::Object(parameters)) => {
            if parameters
                .keys()
                .any(|key| !matches!(key.as_str(), "rope_type" | "rope_theta"))
                || !matches!(parameters.get("rope_type"),Some(Value::String(kind)) if kind=="default")
            {
                return Err(bad(
                    config,
                    "rope_parameters",
                    "only explicit default RoPE with its positive rope_theta is currently consumed; no unhandled scaling, partial or per-layer extension may be ignored",
                ));
            }
            Some(positive_number(config, parameters, "rope_theta")?)
        }
        Some(_) => {
            return Err(bad(
                config,
                "rope_parameters",
                "requires null or a typed default-RoPE object",
            ));
        }
    };
    if flat.zip(nested).is_some_and(|(a, b)| a != b) {
        return Err(bad(
            config,
            "rope_theta/rope_parameters",
            "overlapping original rotary base declarations conflict",
        ));
    }
    Ok(flat.or(nested).unwrap_or(10000.)) // The explicit HF/default-RoPE semantic default.
}
impl Facts {
    fn parse(config: &CompanionModelConfig, source_layers: usize) -> Result<Self> {
        let object = config.object();
        if !matches!(object.get("model_type"),Some(Value::String(kind)) if kind=="gemma2") {
            return Err(bad(
                config,
                "model_type",
                "this source frontend needs the actual gemma2 model configuration, not a renamed arbitrary JSON override",
            ));
        }
        if let Some(value) = object.get("architectures") {
            let valid = value.as_array().is_some_and(|values| {
                values.len() == 1 && values[0].as_str() == Some("Gemma2ForCausalLM")
            });
            if !valid {
                return Err(bad(
                    config,
                    "architectures",
                    "declared task must be the original Gemma2ForCausalLM decoder",
                ));
            }
        }
        for (field, expected) in [("attention_bias", false), ("tie_word_embeddings", true)] {
            if object
                .get(field)
                .is_some_and(|value| value.as_bool() != Some(expected))
            {
                return Err(bad(
                    config,
                    field,
                    format!(
                        "this original source graph requires {expected}; a companion never changes affine bias or weight tying"
                    ),
                ));
            }
        }
        for field in ["hidden_act", "hidden_activation"] {
            if object.get(field).is_some_and(|value| {
                !value.is_null() && value.as_str() != Some("gelu_pytorch_tanh")
            }) {
                return Err(bad(
                    config,
                    field,
                    "the original source graph uses tanh-approximated GELU; a different activation cannot be ignored",
                ));
            }
        }
        let layers = positive_integer(config, object, "num_hidden_layers")?;
        if layers != source_layers {
            return Err(bad(
                config,
                "num_hidden_layers",
                format!(
                    "value {layers} conflicts with original bounded block_count {source_layers}; no config-driven allocation or load-cap inference is permitted"
                ),
            ));
        }
        let window = positive_integer(config, object, "sliding_window")?;
        if object.get("sliding_window_size").is_some()
            && positive_integer(config, object, "sliding_window_size")? != window
        {
            return Err(bad(
                config,
                "sliding_window/sliding_window_size",
                "overlapping original window widths conflict",
            ));
        }
        let pattern = object
            .get("sliding_window_pattern")
            .map(|_| positive_integer(config, object, "sliding_window_pattern"))
            .transpose()?;
        let pattern_flags = |pattern: usize| {
            (0..layers)
                .map(|i| i % pattern < pattern - 1)
                .collect::<Vec<_>>()
        };
        let local = match object.get("layer_types") {
            None | Some(Value::Null) => pattern_flags(pattern.unwrap_or(2)),
            Some(Value::Array(values)) if values.len() == layers => {
                let flags = values
                    .iter()
                    .enumerate()
                    .map(|(i, value)| match value.as_str() {
                        Some("sliding_attention") => Ok(true),
                        Some("full_attention") => Ok(false),
                        _ => Err(bad(
                            config,
                            "layer_types",
                            format!("entry {i} must name sliding_attention or full_attention"),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                if pattern.is_some_and(|p| pattern_flags(p) != flags) {
                    return Err(bad(
                        config,
                        "layer_types/sliding_window_pattern",
                        "overlapping original attention schedules conflict",
                    ));
                }
                flags
            }
            Some(_) => {
                return Err(bad(
                    config,
                    "layer_types",
                    "explicit original attention schedule must match num_hidden_layers exactly",
                ));
            }
        };
        Ok(Self {
            hidden: positive_integer(config, object, "hidden_size")?,
            layers,
            heads: positive_integer(config, object, "num_attention_heads")?,
            kv_heads: positive_integer(config, object, "num_key_value_heads")?,
            head_width: positive_integer(config, object, "head_dim")?,
            ffn: positive_integer(config, object, "intermediate_size")?,
            vocab: positive_integer(config, object, "vocab_size")?,
            context: positive_integer(config, object, "max_position_embeddings")?,
            epsilon: positive_number(config, object, "rms_norm_eps")?,
            window,
            attention_cap: cap(config, object, "attn_logit_softcapping")?,
            final_cap: cap(config, object, "final_logit_softcapping")?,
            rotary_base: rotary_base(config, object)?,
            query_scalar: positive_number(config, object, "query_pre_attn_scalar")?,
            local,
        })
    }
}
/// Compare configuration facts to the original uncapped source, then return
/// ONLY the missing attention multiplier. No GGUF fact is overwritten.
pub(super) fn validate_and_scale(
    config: &CompanionModelConfig,
    index: &GgufIndex<'_>,
    tensors: &BTreeMap<String, TensorBinding>,
    local: &[bool],
    base: f64,
    attention_cap: Option<f32>,
    final_cap: Option<f32>,
) -> Result<f32> {
    let f = Facts::parse(config, scalar(index, "gemma2.block_count")?)?;
    for (config_field, gguf_field, expected) in [
        ("hidden_size", "gemma2.embedding_length", f.hidden),
        ("num_hidden_layers", "gemma2.block_count", f.layers),
        (
            "max_position_embeddings",
            "gemma2.context_length",
            f.context,
        ),
        (
            "sliding_window",
            "gemma2.attention.sliding_window",
            f.window,
        ),
    ] {
        let actual = scalar(index, gguf_field)?;
        if actual != expected {
            return Err(bad(
                config,
                config_field,
                format!(
                    "value {expected} conflicts with original {gguf_field}={actual}; compare original source geometry, not a requested load-time context cap"
                ),
            ));
        }
    }
    let actual_vocab = tensors
        .get("token_embd.weight")
        .and_then(|binding| binding.logical_shape.first())
        .copied();
    if actual_vocab != Some(f.vocab) {
        return Err(bad(
            config,
            "vocab_size",
            format!(
                "value {} conflicts with original token_embd.weight vocabulary extent {actual_vocab:?}",
                f.vocab
            ),
        ));
    }
    for layer in 0..f.layers {
        for (config_field, gguf_field, expected) in [
            (
                "num_attention_heads",
                "gemma2.attention.head_count",
                f.heads,
            ),
            (
                "num_key_value_heads",
                "gemma2.attention.head_count_kv",
                f.kv_heads,
            ),
            ("head_dim", "gemma2.attention.key_length", f.head_width),
            ("head_dim", "gemma2.attention.value_length", f.head_width),
            ("intermediate_size", "gemma2.feed_forward_length", f.ffn),
        ] {
            let actual = layer_integer(
                index,
                gguf_field,
                layer,
                f.layers,
                if gguf_field.ends_with("head_count_kv") {
                    Some(f.heads)
                } else {
                    None
                },
            )?;
            if actual != expected {
                return Err(bad(
                    config,
                    config_field,
                    format!(
                        "value {expected} conflicts with original layer {layer} {gguf_field}={actual}"
                    ),
                ));
            }
        }
    }
    let eps = number(index, "gemma2.attention.layer_norm_rms_epsilon", None)? as f32;
    if !(f.epsilon as f32).is_finite() || f.epsilon as f32 <= 0. || f.epsilon as f32 != eps {
        return Err(bad(
            config,
            "rms_norm_eps",
            "F32 normalization epsilon conflicts with the original GGUF graph",
        ));
    }
    if f.attention_cap != attention_cap || f.final_cap != final_cap {
        return Err(bad(
            config,
            "attn_logit_softcapping/final_logit_softcapping",
            "original softcap topology conflicts; a companion only supplements a missing attention multiplier",
        ));
    }
    if f.rotary_base != base || f.local != local {
        return Err(bad(
            config,
            "rope_theta/layer_types",
            "original rotary base or local/global layer schedule conflicts with the GGUF source",
        ));
    }
    let scale = (1. / f.query_scalar.sqrt()) as f32;
    if !scale.is_finite() || scale <= 0. {
        return Err(bad(
            config,
            "query_pre_attn_scalar",
            "inverse-square-root multiplier cannot be represented as finite positive F32",
        ));
    }
    Ok(scale)
}
