//! Cold common original dense facts; no model selection or graph loop lives here.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        GateUpWeights, NormalizationKind, NormalizationWeights, PositionEncoding, QueryKeyNorm,
        ResidualKind, ResolvedDenseModel, RotaryFactors, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
pub(super) struct Defaults {
    pub embedding: f32,
    pub residual: f32,
    pub logit_divisor: Option<f32>,
}
pub(super) struct Profile {
    pub prefix: &'static str,
    pub attention_scale: bool,
    pub rope_switch: bool,
    pub defaults: fn(usize, usize) -> Defaults,
}
fn bad(prefix: &str, field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "{prefix} original dense GGUF {field:?}: {why}; provide the matching original dense facts or implement the declared extension"
    ))
}
/// Scalar arithmetic is signed. Do not route it through an unsigned geometry parser.
fn scalar_f32(index: &GgufIndex<'_>, prefix: &str, key: &str, default: Option<f32>) -> Result<f32> {
    let Some(raw) = index.metadata.get(key) else {
        return default
            .ok_or_else(|| bad(prefix, key, "required original scalar metadata is missing"));
    };
    let value = match *raw {
        M::Float32(value) => value,
        M::Float64(value) => value as f32,
        M::Int8(value) => f32::from(value),
        M::Int16(value) => f32::from(value),
        M::Int32(value) => value as f32,
        M::Int64(value) => value as f32,
        M::Uint8(value) => f32::from(value),
        M::Uint16(value) => f32::from(value),
        M::Uint32(value) => value as f32,
        M::Uint64(value) => value as f32,
        _ => {
            return Err(bad(
                prefix,
                key,
                format!("actual value {raw:?}; require numeric scalar, not boolean/string/array"),
            ));
        }
    };
    if !value.is_finite() {
        return Err(bad(
            prefix,
            key,
            format!(
                "raw scalar {raw:?} becomes Float32 {value:?}; require finite representable scaling"
            ),
        ));
    }
    Ok(value)
}
const COMMON_FACTS: &[&str] = &[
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
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "embedding_scale",
    "residual_scale",
    "logit_scale",
];
pub(super) fn resolve(
    index: &GgufIndex<'_>,
    options: BuildOptions,
    profile: Profile,
) -> Result<ResolvedDenseModel> {
    let prefix = profile.prefix;
    let key = |suffix: &str| format!("{prefix}.{suffix}");
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            prefix,
            "general.type",
            format!(
                "actual {:?}; requires a decoder model, not adapter/projector",
                index.metadata.get("general.type")
            ),
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            prefix,
            "tensors",
            format!(
                "actual {} exceeds max_tensors {}; raise the intended coarse construction bound",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    let field_prefix = format!("{prefix}.");
    let has_decision = index
        .metadata
        .contains_key(format!("{prefix}.decision.type").as_str());
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix(field_prefix.as_str())
            && !COMMON_FACTS.contains(&suffix)
            && !(profile.attention_scale && suffix == "attention.scale")
            && !(profile.rope_switch && suffix == "rope.scaling.finetuned")
            && !(has_decision && suffix.starts_with("decision."))
        {
            return Err(bad(
                prefix,
                field,
                format!(
                    "actual value {:?} has no semantic consumer; deepstack, experts, alternate rotary and additional variants are not admitted",
                    index.metadata.get(*field)
                ),
            ));
        }
    }
    if !matches!(
        index.metadata.get(key("attention.causal").as_str()),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            prefix,
            &key("attention.causal"),
            format!(
                "actual {:?}; requires true causal attention",
                index.metadata.get(key("attention.causal").as_str())
            ),
        ));
    }
    if profile.rope_switch
        && !matches!(
            index.metadata.get(key("rope.scaling.finetuned").as_str()),
            None | Some(M::Bool(true))
        )
    {
        return Err(bad(
            prefix,
            &key("rope.scaling.finetuned"),
            format!(
                "actual {:?}; disabled rotary needs a distinct positional policy",
                index.metadata.get(key("rope.scaling.finetuned").as_str())
            ),
        ));
    }
    let count = scalar(index, &key("block_count"))?;
    let hidden = scalar(index, &key("embedding_length"))?;
    if count == 0 || count > options.max_layers || hidden == 0 {
        return Err(bad(
            prefix,
            "block_count/embedding_length",
            format!(
                "actual layers {count}, hidden {hidden}, max_layers {}; require positive source geometry within coarse bounds",
                options.max_layers
            ),
        ));
    }
    let defaults = (profile.defaults)(count, hidden);
    let embedding_raw = scalar_f32(
        index,
        prefix,
        &key("embedding_scale"),
        Some(defaults.embedding),
    )?;
    let residual_raw = scalar_f32(
        index,
        prefix,
        &key("residual_scale"),
        Some(defaults.residual),
    )?;
    let divisor = scalar_f32(index, prefix, &key("logit_scale"), defaults.logit_divisor)?;
    let logits_gain = 1.0_f32 / divisor;
    if divisor == 0. || !logits_gain.is_finite() {
        return Err(bad(
            prefix,
            &key("logit_scale"),
            format!(
                "Float32 divisor {divisor:?} yields multiplier {logits_gain:?}; require a nonzero divisor with finite reciprocal (negative is allowed)"
            ),
        ));
    }
    let embedding_gain = if embedding_raw == 0. {
        1.
    } else {
        embedding_raw
    };
    let residual_gain = if residual_raw == 0. { 1. } else { residual_raw };
    let attention_scale = if profile.attention_scale {
        let raw = scalar_f32(index, prefix, &key("attention.scale"), Some(0.))?;
        if raw == 0. { None } else { Some(raw) }
    } else {
        None
    };
    let epsilon = number(index, &key("attention.layer_norm_rms_epsilon"), None)? as f32;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(bad(
            prefix,
            &key("attention.layer_norm_rms_epsilon"),
            format!("actual Float32 epsilon {epsilon:?}; require finite positive RMS epsilon"),
        ));
    }
    let rotary_scale = super::linear_rope::scale(index, prefix)? as f32;
    if !rotary_scale.is_finite() || rotary_scale <= 0. {
        return Err(bad(
            prefix,
            "rope scaling",
            format!(
                "actual Float32 scale {rotary_scale:?}; require finite positive conventional scale"
            ),
        ));
    }
    let tensors = bindings(index);
    let embedding = tensors.get("token_embd.weight").ok_or_else(|| {
        bad(
            prefix,
            "token_embd.weight",
            "required original token table missing",
        )
    })?;
    let output_key = if tensors.contains_key("output.weight") {
        "output"
    } else {
        "token_embd"
    };
    let output = &tensors[&format!("{output_key}.weight")];
    if embedding.logical_shape.len() != 2
        || embedding.logical_shape[1] != hidden
        || output.logical_shape != embedding.logical_shape
    {
        return Err(bad(
            prefix,
            "token/head shapes",
            format!(
                "actual token {:?}, output {:?}, hidden {hidden}; require complete matching vocabulary and hidden axes; absent output ties original token table",
                embedding.logical_shape, output.logical_shape
            ),
        ));
    }
    for name in tensors.keys() {
        if name.contains("exps")
            || name.contains(".ffn_gate_inp.")
            || name.contains("shexp")
            || name.contains(".attn_q_norm.")
            || name.contains(".attn_k_norm.")
            || name.contains("rope")
        {
            return Err(bad(
                prefix,
                name,
                "experts/QKnorm/original rotary-factor tensors require an explicit separately reviewed profile",
            ));
        }
        if name.ends_with(".bias")
            && ![
                ".attn_q.bias",
                ".attn_k.bias",
                ".attn_v.bias",
                ".attn_qkv.bias",
                ".attn_output.bias",
                ".ffn_gate.bias",
                ".ffn_up.bias",
                ".ffn_down.bias",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
        {
            return Err(bad(
                prefix,
                name,
                "no original normalization/token/head affine bias role is declared",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let heads = layer_integer(index, &key("attention.head_count"), l, count, None)?;
        let kv = layer_integer(
            index,
            &key("attention.head_count_kv"),
            l,
            count,
            Some(heads),
        )?;
        if heads == 0 || kv == 0 || !heads.is_multiple_of(kv) {
            return Err(bad(
                prefix,
                "attention heads",
                format!(
                    "layer {l}: Q {heads}, KV {kv}, hidden {hidden}; require positive Q/KV and Q divisible by KV"
                ),
            ));
        }
        let width = layer_integer(
            index,
            &key("attention.key_length"),
            l,
            count,
            Some(hidden / heads),
        )?;
        let value = layer_integer(
            index,
            &key("attention.value_length"),
            l,
            count,
            Some(hidden / heads),
        )?;
        let rotary = layer_integer(index, &key("rope.dimension_count"), l, count, Some(width))?;
        if width == 0 || value != width || rotary != width || !width.is_multiple_of(2) {
            return Err(bad(
                prefix,
                "attention/rope widths",
                format!(
                    "layer {l}: K {width}, V {value}, R {rotary}; initial dense profile requires equal positive even full rotary widths"
                ),
            ));
        }
        let qw = heads.checked_mul(width).ok_or_else(|| {
            bad(
                prefix,
                "Q width",
                format!("heads {heads} * width {width} overflow"),
            )
        })?;
        let kw = kv.checked_mul(width).ok_or_else(|| {
            bad(
                prefix,
                "KV width",
                format!("heads {kv} * width {width} overflow"),
            )
        })?;
        let ff = layer_integer(index, &key("feed_forward_length"), l, count, None)?;
        if ff == 0 {
            return Err(bad(
                prefix,
                &key("feed_forward_length"),
                format!(
                    "layer {l}: actual width {ff}; require positive original gate/up/down width"
                ),
            ));
        }
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.attn_norm.weight"),
                        bias: None,
                    }),
                    post_norm: None,
                    qkv: super::projection::qkv(&tensors, &stem, [qw, kw, kw])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads: kv,
                    rotary_width: Some(rotary),
                    declared_key_width: Some(width),
                    declared_value_width: Some(value),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: GateUpWeights::Separate {
                        gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                        up: projection(&tensors, &format!("{stem}.ffn_up")),
                    },
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.ffn_norm.weight"),
                    bias: None,
                }),
                post_norm: None,
                declared_width: Some(ff),
            },
        });
    }
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Rms,
            embedding_gain,
            residual_gain,
            logits_gain,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: scalar(index, &key("context_length"))?,
            declared_input_vocab: index
                .metadata
                .get(key("vocab_size").as_str())
                .map(|v| integer(*v, &key("vocab_size")))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, &key("rope.freq_base"), Some(10000.))?,
                scale: rotary_scale,
                layout: RotaryLayout::AdjacentPairs,
                factors: RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: None,
                },
                output: projection(&tensors, output_key),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
