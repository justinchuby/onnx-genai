//! Original OLMo2 post-norm and full-projection Q/K RMS facts, not OLMo3.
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
        "OLMo2 GGUF {field:?}: {why}; provide the matching original OLMo2 contract or implement the declared extension"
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
    "attention.layer_norm_rms_epsilon",
    "attention.causal",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            "only original decoder model containers are supported, not adapter/projector files",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            "complete original tensor inventory exceeds max_tensors; raise the coarse construction bound for the intended source",
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("olmo2.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                "architectural fact has no semantic consumer in this full-attention OLMo2 profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("olmo2.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "olmo2.attention.causal",
            "requires actual causal attention",
        ));
    }
    if index
        .metadata
        .contains_key("olmo2.attention.sliding_window_pattern")
    {
        return Err(bad(
            "olmo2.attention.sliding_window_pattern",
            "OLMo3 per-layer sliding/rotary schedules are outside this OLMo2 profile; do not silently reinterpret them as full attention",
        ));
    }
    if index
        .metadata
        .contains_key("olmo2.attention.sliding_window")
        && scalar(index, "olmo2.attention.sliding_window")? != 0
    {
        return Err(bad(
            "olmo2.attention.sliding_window",
            "positive OLMo3 sliding windows need their actual per-layer window and rotary policy",
        ));
    }
    let count = scalar(index, "olmo2.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "olmo2.block_count",
            "actual positive block count must fit max_layers before any layer allocation",
        ));
    }
    let hidden = scalar(index, "olmo2.embedding_length")?;
    let epsilon = number(index, "olmo2.attention.layer_norm_rms_epsilon", None)? as f32;
    let tensors = bindings(index);
    for name in tensors.keys() {
        if name.ends_with(".bias")
            && ![
                ".attn_q.bias",
                ".attn_k.bias",
                ".attn_v.bias",
                ".attn_qkv.bias",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
        {
            return Err(bad(
                name,
                "this original OLMo2 profile has no affine bias outside optional QKV projections; normalization scales are not Gemma offsets",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let heads = layer_integer(index, "olmo2.attention.head_count", l, count, None)?;
        let kh = layer_integer(
            index,
            "olmo2.attention.head_count_kv",
            l,
            count,
            Some(heads),
        )?;
        if hidden == 0
            || heads == 0
            || kh == 0
            || !hidden.is_multiple_of(heads)
            || !heads.is_multiple_of(kh)
        {
            return Err(bad(
                "olmo2.attention.head_count/head_count_kv",
                "actual hidden/query/KV geometry must be positive and divide its original projection axes",
            ));
        }
        let width = hidden / heads;
        let key = layer_integer(index, "olmo2.attention.key_length", l, count, Some(width))?;
        let value = layer_integer(index, "olmo2.attention.value_length", l, count, Some(width))?;
        // Pinned OLMo2 defaults n_rot to the actual head width and asserts
        // full rotation. Its converter need not serialize dimension_count.
        let rotary = layer_integer(index, "olmo2.rope.dimension_count", l, count, Some(width))?;
        if key != width || value != width || rotary != width || !width.is_multiple_of(2) {
            return Err(bad(
                "olmo2.attention/rope dimensions",
                "this source requires equal positive actual key/value head widths and an even full-head rotary extent; partial/unequal variants need their own declared policy",
            ));
        }
        let kw = kh.checked_mul(width).ok_or_else(|| {
            bad(
                "olmo2 KV projection",
                "actual KV width overflows host dimensions",
            )
        })?;
        let ff = layer_integer(index, "olmo2.feed_forward_length", l, count, None)?;
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: None,
                    post_norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.post_attention_norm.weight"),
                        bias: None,
                    }),
                    qkv: super::projection::qkv(&tensors, &stem, [hidden, kw, kw])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::FullRms {
                        query: format!("{stem}.attn_q_norm.weight"),
                        key: format!("{stem}.attn_k_norm.weight"),
                        epsilon,
                    },
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads: kh,
                    rotary_width: Some(rotary),
                    declared_key_width: Some(key),
                    declared_value_width: Some(value),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: crate::models::dense::GateUpWeights::Separate {
                        gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                        up: projection(&tensors, &format!("{stem}.ffn_up")),
                    },
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                }),
                norm: None,
                post_norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.post_ffw_norm.weight"),
                    bias: None,
                }),
                declared_width: Some(ff),
            },
        });
    }
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Rms,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: scalar(index, "olmo2.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("olmo2.vocab_size")
                .map(|v| integer(*v, "olmo2.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "olmo2.rope.freq_base", Some(10000.))?,
                scale: super::linear_rope::scale(index, "olmo2")? as f32,
                layout: RotaryLayout::SplitHalves,
                factors: crate::models::dense::RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: None,
                },
                output: projection(&tensors, "output"),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
