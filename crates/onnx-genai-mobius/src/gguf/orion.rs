//! Original Orion LayerNorm decoder coefficients; full split-half rotary without Q/K row permutation.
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
        "Orion GGUF {field:?}: {why}; provide the matching original Orion contract or implement the declared extension"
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
    "tensor_data_layout",
    "attention.causal",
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
            &format!(
                "actual tensor count {} exceeds max_tensors {}; raise the coarse construction bound for the intended source",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("orion.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                "architectural fact has no semantic consumer in this full-attention Orion profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("orion.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "orion.attention.causal",
            "requires actual causal attention",
        ));
    }
    let count = scalar(index, "orion.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "orion.block_count",
            &format!(
                "actual block_count {count} must be positive and at most max_layers {}; raise that bound only for the intended source",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "orion.embedding_length")?;
    let epsilon = number(index, "orion.attention.layer_norm_epsilon", None)? as f32;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(bad(
            "orion.attention.layer_norm_epsilon",
            &format!(
                "value becomes {epsilon:?} in Float32; provide a finite positive representable epsilon"
            ),
        ));
    }
    let rotary_scale = super::linear_rope::scale(index, "orion")? as f32;
    if !rotary_scale.is_finite() || rotary_scale <= 0. {
        return Err(bad(
            "orion.rope.scaling.factor",
            &format!(
                "resolved Float32 frequency scale is {rotary_scale:?}; provide a finite positive representable scaling factor"
            ),
        ));
    }
    let tensors = bindings(index);
    // The original Orion output is required over the complete token domain.
    // Other Dense profiles can deliberately use a trimmed head; this format cannot.
    let embedding = tensors.get("token_embd.weight").ok_or_else(|| {
        bad(
            "token_embd.weight",
            "required original token table is missing",
        )
    })?;
    let output = tensors.get("output.weight").ok_or_else(|| {
        bad(
            "output.weight",
            "required original full-vocabulary output is missing",
        )
    })?;
    if embedding.logical_shape.len() != 2
        || embedding.logical_shape[1] != hidden
        || output.logical_shape != embedding.logical_shape
    {
        return Err(bad(
            "output.weight/token_embd.weight",
            &format!(
                "token shape {:?}, output shape {:?}, hidden {hidden}: required original matrices must both have [complete vocabulary, hidden width] geometry; restore the matching full output head",
                embedding.logical_shape, output.logical_shape
            ),
        ));
    }
    for name in tensors.keys() {
        if name.ends_with(".bias")
            && ![
                ".attn_norm.bias",
                ".ffn_norm.bias",
                "output_norm.bias",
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
                "this original Orion profile permits required LayerNorm biases and optional QKV biases only; restore the original coefficient roles",
            ));
        }
    }
    if !matches!(
        index.metadata.get("orion.tensor_data_layout"),
        None | Some(M::String("Meta AI original pth"))
    ) {
        return Err(bad(
            "orion.tensor_data_layout",
            "expected original Meta AI original pth coefficients; do not permute Q/K rows",
        ));
    }
    for name in ["output_norm.weight", "output_norm.bias"] {
        if !tensors.contains_key(name) {
            return Err(bad(
                name,
                "required affine LayerNorm parameter is missing; restore the matching original scale and bias",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        for role in [
            "attn_norm.weight",
            "attn_norm.bias",
            "ffn_norm.weight",
            "ffn_norm.bias",
        ] {
            let name = format!("{stem}.{role}");
            if !tensors.contains_key(&name) {
                return Err(bad(
                    &name,
                    "required affine LayerNorm parameter is missing; restore the matching original scale and bias",
                ));
            }
        }
        if tensors.contains_key(&format!("{stem}.attn_qkv.weight"))
            && ["attn_q.bias", "attn_k.bias", "attn_v.bias"]
                .iter()
                .any(|role| tensors.contains_key(&format!("{stem}.{role}")))
        {
            return Err(bad(
                &stem,
                "fused QKV coefficients with separate biases are not admitted in this profile; provide matched fused bias or complete separate projections",
            ));
        }
        let heads = layer_integer(index, "orion.attention.head_count", l, count, None)?;
        let kh = layer_integer(
            index,
            "orion.attention.head_count_kv",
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
                "orion.attention.head_count/head_count_kv",
                &format!(
                    "layer {l}: hidden {hidden}, query heads {heads}, KV heads {kh} must be positive and divide the original projection axes; restore matching metadata and coefficients"
                ),
            ));
        }
        let width = hidden / heads;
        let key = layer_integer(index, "orion.attention.key_length", l, count, Some(width))?;
        let value = layer_integer(index, "orion.attention.value_length", l, count, Some(width))?;
        // Original Orion keeps Q/K coefficient rows unchanged and rotates
        // complete actual head vectors using split halves.
        let rotary = layer_integer(index, "orion.rope.dimension_count", l, count, Some(width))?;
        if key != width || value != width || rotary != width || !width.is_multiple_of(2) {
            return Err(bad(
                "orion.attention/rope dimensions",
                &format!(
                    "layer {l}: key {key}, value {value}, rotary {rotary}, actual head width {width}; requires equal positive widths and even full-head rotary extent; partial/unequal variants need their own declared policy"
                ),
            ));
        }
        let kw = kh.checked_mul(width).ok_or_else(|| {
            bad(
                "orion KV projection",
                "actual KV width overflows host dimensions",
            )
        })?;
        let ff = layer_integer(index, "orion.feed_forward_length", l, count, None)?;
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.attn_norm.weight"),
                        bias: Some(format!("{stem}.attn_norm.bias")),
                    }),
                    post_norm: None,
                    qkv: super::projection::qkv(&tensors, &stem, [hidden, kw, kw])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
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
                norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.ffn_norm.weight"),
                    bias: Some(format!("{stem}.ffn_norm.bias")),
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
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: scalar(index, "orion.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("orion.vocab_size")
                .map(|v| integer(*v, "orion.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "orion.rope.freq_base", Some(10000.))?,
                scale: rotary_scale,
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
                    bias: Some("output_norm.bias".into()),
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
