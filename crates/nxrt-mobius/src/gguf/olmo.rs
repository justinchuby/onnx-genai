//! Original OLMo: unweighted centered LayerNorm and optional pre-RoPE QKV clamp.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        NormalizationKind, NormalizationWeights, PositionEncoding, QueryKeyNorm, ResidualKind,
        ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "OLMo GGUF {field:?}: {why}; provide the complete matching original OLMo source or implement the declared extension"
    ))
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
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
fn clamp(index: &GgufIndex<'_>) -> Result<Option<f32>> {
    let key = "olmo.attention.clamp_kqv";
    let Some(value) = index.metadata.get(key) else {
        return Ok(None);
    };
    let v = match value {
        M::Uint8(x) => *x as f64,
        M::Int8(x) => *x as f64,
        M::Uint16(x) => *x as f64,
        M::Int16(x) => *x as f64,
        M::Uint32(x) => *x as f64,
        M::Int32(x) => *x as f64,
        M::Uint64(x) => *x as f64,
        M::Int64(x) => *x as f64,
        M::Float32(x) => *x as f64,
        M::Float64(x) => *x,
        _ => {
            return Err(bad(
                key,
                &format!("actual value {value:?} must be finite numeric, not Bool/string/array"),
            ));
        }
    };
    let converted = v as f32;
    if !v.is_finite() || !converted.is_finite() {
        return Err(bad(
            key,
            &format!(
                "actual numeric {v:?} converts to nonfinite Float32 {converted:?}; use a finite representable bound"
            ),
        ));
    }
    Ok((converted > 0.).then_some(converted))
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            &format!(
                "actual kind {:?} is not a decoder model",
                index.metadata.get("general.type")
            ),
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            &format!(
                "actual count {} exceeds max_tensors {}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for field in index.metadata.keys() {
        if let Some(s) = field.strip_prefix("olmo.")
            && !FACTS.contains(&s)
        {
            return Err(bad(
                field,
                "declared architectural fact has no consumer in the initial full-attention profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("olmo.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "olmo.attention.causal",
            &format!(
                "actual {:?} must declare causal attention",
                index.metadata.get("olmo.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "olmo.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "olmo.block_count",
            &format!(
                "actual {count} must be positive and <= max_layers {}",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "olmo.embedding_length")?;
    let context = scalar(index, "olmo.context_length")?;
    let eps = number(index, "olmo.attention.layer_norm_epsilon", None)? as f32;
    let tensors = bindings(index);
    let clip = clamp(index)?;
    for name in tensors.keys() {
        if name.contains("norm")
            || name.ends_with(".bias")
                && ![
                    ".attn_q.bias",
                    ".attn_k.bias",
                    ".attn_v.bias",
                    ".attn_qkv.bias",
                ]
                .iter()
                .any(|s| name.ends_with(s))
        {
            return Err(bad(
                name,
                "original OLMo has non-affine norms and weight-only output/FFN projections; this extra original role is unsupported",
            ));
        }
    }
    let embedding = tensors
        .get("token_embd.weight")
        .ok_or_else(|| bad("token_embd.weight", "missing original token table"))?;
    let shape = &embedding.logical_shape;
    if shape.len() != 2 || shape[1] != hidden {
        return Err(bad(
            "token_embd.weight",
            &format!("actual logical shape {shape:?} must be [vocabulary,{hidden}]"),
        ));
    }
    let output = if tensors.contains_key("output.weight") {
        "output"
    } else {
        "token_embd"
    };
    let head = &tensors[&format!("{output}.weight")].logical_shape;
    if head != shape {
        return Err(bad(
            "output.weight",
            &format!(
                "actual head {head:?} must match complete original vocabulary embedding {shape:?}"
            ),
        ));
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let q = layer_integer(index, "olmo.attention.head_count", l, count, None)?;
        let kv = layer_integer(index, "olmo.attention.head_count_kv", l, count, Some(q))?;
        if hidden == 0 || q == 0 || kv == 0 || !hidden.is_multiple_of(q) || !q.is_multiple_of(kv) {
            return Err(bad(
                "olmo.attention.head_count/head_count_kv",
                &format!(
                    "layer {l}: actual hidden={hidden}, query={q}, KV={kv} must be positive and divide projection axes"
                ),
            ));
        }
        let d = hidden / q;
        let key = layer_integer(index, "olmo.attention.key_length", l, count, Some(d))?;
        let value = layer_integer(index, "olmo.attention.value_length", l, count, Some(d))?;
        let r = layer_integer(index, "olmo.rope.dimension_count", l, count, Some(d))?;
        if d == 0 || !d.is_multiple_of(2) || key != d || value != d || r != d {
            return Err(bad(
                "olmo.attention/rope dimensions",
                &format!(
                    "layer {l}: actual key={key},value={value},rotary={r},head width={d} require equal positive full even rotary geometry"
                ),
            ));
        }
        let kw = kv
            .checked_mul(d)
            .ok_or_else(|| bad(&stem, "KV width overflow"))?;
        let ff = layer_integer(index, "olmo.feed_forward_length", l, count, None)?;
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: clip,
                    norm: Some(NormalizationWeights::NonAffine),
                    post_norm: None,
                    qkv: super::projection::qkv(&tensors, &stem, [hidden, kw, kw])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: q,
                    kv_heads: kv,
                    rotary_width: Some(r),
                    declared_key_width: Some(key),
                    declared_value_width: Some(value),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: dense::GateUpWeights::Separate {
                        gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                        up: projection(&tensors, &format!("{stem}.ffn_up")),
                    },
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                }),
                norm: Some(NormalizationWeights::NonAffine),
                post_norm: None,
                declared_width: Some(ff),
            },
        });
    }
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: context,
            declared_input_vocab: index
                .metadata
                .get("olmo.vocab_size")
                .map(|v| integer(*v, "olmo.vocab_size"))
                .transpose()?,
            epsilon: eps,
            position: PositionEncoding::Rotary {
                base: number(index, "olmo.rope.freq_base", Some(10000.))?,
                scale: super::linear_rope::scale(index, "olmo")? as f32,
                layout: RotaryLayout::AdjacentPairs,
                factors: dense::RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: NormalizationWeights::NonAffine,
                output: projection(&tensors, output),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
