//! Original MPT facts: explicit position-order mask, source ALiBi and full QKV.
use super::{
    BuildOptions,
    dense::{bindings, integer, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::dense::{
        self, CausalMaskPolicy, DenseDefinition, DenseLayerDefinition, DenseWeights,
        FeedForwardWeights, NormalizationKind, NormalizationWeights, PositionEncoding,
        QueryKeyNorm, ResidualKind, ResolvedDenseModel,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "mpt GGUF {field:?}: {reason}; provide the complete matching original MPT source or implement the declared extension"
    ))
}
// Scalar values can be signed; the geometry parser intentionally cannot serve them.
fn numeric(index: &GgufIndex<'_>, field: &str, default: Option<f32>) -> Result<f32> {
    let Some(value) = index.metadata.get(field) else {
        return default.ok_or_else(|| bad(field, "required original numeric metadata is missing"));
    };
    let value64 = match value {
        M::Uint8(v) => *v as f64,
        M::Int8(v) => *v as f64,
        M::Uint16(v) => *v as f64,
        M::Int16(v) => *v as f64,
        M::Uint32(v) => *v as f64,
        M::Int32(v) => *v as f64,
        M::Uint64(v) => *v as f64,
        M::Int64(v) => *v as f64,
        M::Float32(v) => *v as f64,
        M::Float64(v) => *v,
        _ => {
            return Err(bad(
                field,
                format!("actual {value:?} must be finite numeric, not Bool/string/array"),
            ));
        }
    };
    let converted = value64 as f32;
    if !value64.is_finite() || !converted.is_finite() {
        return Err(bad(
            field,
            format!(
                "actual {value64:?} converts to nonfinite F32 {converted:?}; use finite representable source metadata"
            ),
        ));
    }
    Ok(converted)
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
    "attention.layer_norm_epsilon",
    "attention.causal",
    "attention.clamp_kqv",
    "attention.max_alibi_bias",
];
fn alibi_slopes(heads: usize, max_bias: f32, inline_limit: usize) -> Result<Option<Vec<f32>>> {
    if max_bias <= 0. {
        return Ok(None);
    }
    let bytes = heads
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            bad(
                "mpt.attention.head_count",
                format!("actual {heads} slope literals overflow host size"),
            )
        })?;
    if bytes > inline_limit {
        return Err(bad(
            "mpt.attention.max_alibi_bias",
            format!(
                "actual {heads} heads require {bytes} slope literal bytes, exceeding max_inline_bytes {inline_limit}; lower the source geometry or admit an appropriate inline limit"
            ),
        ));
    }
    let p = 1usize << heads.ilog2();
    let m0 = 2f32.powf(-max_bias / p as f32);
    let m1 = 2f32.powf(-max_bias / (2. * p as f32));
    Ok(Some(
        (0..heads)
            .map(|h| {
                if h < p {
                    m0.powf((h + 1) as f32)
                } else {
                    m1.powf((2 * (h - p) + 1) as f32)
                }
            })
            .collect(),
    ))
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            format!(
                "actual {:?} is not a decoder model",
                index.metadata.get("general.type")
            ),
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            format!(
                "actual count {} exceeds max_tensors {}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("mpt.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                "declared architectural fact has no consumer in the initial MPT profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("mpt.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "mpt.attention.causal",
            format!(
                "actual {:?} must declare causal attention",
                index.metadata.get("mpt.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "mpt.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "mpt.block_count",
            format!(
                "actual {count} must be positive and <= max_layers {}",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "mpt.embedding_length")?;
    let context = scalar(index, "mpt.context_length")?;
    let heads = scalar(index, "mpt.attention.head_count")?;
    let kv = index
        .metadata
        .get("mpt.attention.head_count_kv")
        .map(|v| integer(*v, "mpt.attention.head_count_kv"))
        .transpose()?
        .unwrap_or(heads);
    if hidden == 0
        || heads == 0
        || kv == 0
        || !hidden.is_multiple_of(heads)
        || !heads.is_multiple_of(kv)
    {
        return Err(bad(
            "mpt.attention.head_count/head_count_kv",
            format!(
                "actual hidden={hidden}, query={heads}, KV={kv} must be positive with divisible projection axes"
            ),
        ));
    }
    let width = hidden / heads;
    for field in ["mpt.attention.key_length", "mpt.attention.value_length"] {
        let value = index
            .metadata
            .get(field)
            .map(|v| integer(*v, field))
            .transpose()?
            .unwrap_or(width);
        if value != width {
            return Err(bad(
                field,
                format!("actual {value} must equal hidden/query={hidden}/{heads}={width}"),
            ));
        }
    }
    let kv_width = kv.checked_mul(width).ok_or_else(|| {
        bad(
            "mpt.attention.head_count_kv",
            format!("actual KV={kv} times head width={width} overflows"),
        )
    })?;
    let ff = scalar(index, "mpt.feed_forward_length")?;
    let epsilon = numeric(index, "mpt.attention.layer_norm_epsilon", None)?;
    if epsilon <= 0. {
        return Err(bad(
            "mpt.attention.layer_norm_epsilon",
            format!("actual converted F32 {epsilon:?} must be positive"),
        ));
    }
    let clamp = numeric(index, "mpt.attention.clamp_kqv", Some(0.))?;
    let slopes = alibi_slopes(
        heads,
        numeric(index, "mpt.attention.max_alibi_bias", Some(0.))?,
        options.max_inline_bytes,
    )?;
    let tensors = bindings(index);
    for (name, binding) in &tensors {
        if name.contains("attn_q_norm")
            || name.contains("attn_k_norm")
            || name.ends_with(".ffn_act.scales")
        {
            return Err(bad(
                name,
                format!(
                    "actual shape {:?} declares flattened Q/K affine normalization or AWQ activation scales, not implemented by the initial profile",
                    binding.logical_shape
                ),
            ));
        }
        if [
            ".attn_q.weight",
            ".attn_k.weight",
            ".attn_v.weight",
            ".attn_q.bias",
            ".attn_k.bias",
            ".attn_v.bias",
        ]
        .iter()
        .any(|s| name.ends_with(s))
        {
            return Err(bad(
                name,
                format!(
                    "actual shape {:?} is a separate Q/K/V role; original MPT requires the complete contiguous attn_qkv weight and optional bias",
                    binding.logical_shape
                ),
            ));
        }
    }
    let norm = |stem: &str| NormalizationWeights::Affine {
        scale: format!("{stem}.weight"),
        bias: tensors
            .contains_key(&format!("{stem}.bias"))
            .then(|| format!("{stem}.bias")),
    };
    let position = if let Some(table) = tensors.get("position_embd.weight") {
        if table.logical_shape != [context, hidden] {
            return Err(bad(
                "position_embd.weight",
                format!(
                    "actual logical shape {:?} must match original context/hidden [{context},{hidden}]",
                    table.logical_shape
                ),
            ));
        }
        PositionEncoding::LearnedAbsolute {
            embedding: "position_embd.weight".into(),
        }
    } else {
        PositionEncoding::None
    };
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("blk.{layer}");
        if !tensors.contains_key(&format!("{stem}.attn_qkv.weight")) {
            return Err(bad(
                &format!("{stem}.attn_qkv.weight"),
                format!("layer {layer} is missing its original complete fused QKV matrix"),
            ));
        }
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: (clamp > 0.).then_some(clamp),
                    norm: Some(norm(&format!("{stem}.attn_norm"))),
                    post_norm: None,
                    qkv: super::projection::qkv(&tensors, &stem, [hidden, kv_width, kv_width])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: CausalMaskPolicy::PositionOrder {
                        slopes: slopes.clone(),
                        window: None,
                    },
                    query_heads: heads,
                    kv_heads: kv,
                    rotary_width: None,
                    declared_key_width: Some(width),
                    declared_value_width: Some(width),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: projection(&tensors, &format!("{stem}.ffn_up")),
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                }),
                norm: Some(norm(&format!("{stem}.ffn_norm"))),
                post_norm: None,
                declared_width: Some(ff),
            },
        });
    }
    let output = if tensors.contains_key("output.weight") {
        "output"
    } else {
        "token_embd"
    };
    let head = projection(&tensors, output);
    // The original MPT output table has no output bias, including tied lookup.
    if head.bias.is_some() {
        return Err(bad(
            &format!("{output}.bias"),
            "an output bias is not declared by the original MPT factory",
        ));
    }
    let output_norm = norm("output_norm");
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::GeluTanh,
            hidden,
            max_sequence_length: context,
            declared_input_vocab: index
                .metadata
                .get("mpt.vocab_size")
                .map(|v| integer(*v, "mpt.vocab_size"))
                .transpose()?,
            epsilon,
            position,
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm,
                output: head,
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
