//! Canonical Qwen-v1: required biased fused QKV and aggregate FFN metadata.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseLayerWeights, DenseWeights,
        FeedForwardWeights, NormalizationKind, NormalizationWeights, PositionEncoding,
        QueryKeyNorm, ResidualKind, ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "Qwen-v1 GGUF {field:?}: {why}; provide the matching original Qwen-v1 contract or implement the declared extension"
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
    "attention.layer_norm_epsilon",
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
            &format!(
                "actual general.type {:?}; only original decoder model containers are supported, not adapter/projector files",
                index.metadata.get("general.type")
            ),
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            &format!(
                "actual tensors {}, max_tensors {}; raise the coarse construction bound for the intended source",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("qwen.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                &format!(
                    "actual value {:?} has no semantic consumer in this canonical causal Qwen-v1 profile; remove the unsupported extension or implement its declared semantics",
                    index.metadata.get(*field)
                ),
            ));
        }
    }
    if !matches!(
        index.metadata.get("qwen.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "qwen.attention.causal",
            &format!(
                "actual causal fact {:?}; requires true causal attention",
                index.metadata.get("qwen.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "qwen.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "qwen.block_count",
            &format!(
                "actual block_count {count}, max_layers {}; block count must be positive and fit the coarse bound before layer allocation",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "qwen.embedding_length")?;
    let rms_key = "qwen.attention.layer_norm_rms_epsilon";
    let legacy_key = "qwen.attention.layer_norm_epsilon";
    let epsilon = match (index.metadata.get(rms_key), index.metadata.get(legacy_key)) {
        (Some(_), Some(_)) => {
            let rms = number(index, rms_key, None)?;
            let legacy = number(index, legacy_key, None)?;
            if rms != legacy {
                return Err(bad(
                    "attention epsilon",
                    &format!(
                        "conflicting RMS epsilon {rms} and legacy epsilon {legacy}; supply matching original normalization facts"
                    ),
                ));
            }
            rms
        }
        (Some(_), None) => number(index, rms_key, None)?,
        _ => number(index, legacy_key, None)?,
    } as f32;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(bad(
            "attention epsilon",
            &format!(
                "resolved Float32 epsilon {epsilon:?}; supply finite positive representable RMS epsilon"
            ),
        ));
    }
    let rotary_scale = super::linear_rope::scale(index, "qwen")? as f32;
    if !rotary_scale.is_finite() || rotary_scale <= 0. {
        return Err(bad(
            "rope scaling",
            &format!(
                "resolved Float32 scale {rotary_scale:?}; supply finite positive representable conventional scaling"
            ),
        ));
    }
    let tensors = bindings(index);
    // The original Qwen-v1 output is required over the complete token domain.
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
                "actual token shape {:?}, output shape {:?}, hidden {hidden}; both matrices must have [complete vocabulary, hidden width] geometry; restore the full matching output head",
                embedding.logical_shape, output.logical_shape
            ),
        ));
    }
    for name in tensors.keys() {
        if name.ends_with(".bias") && !name.ends_with(".attn_qkv.bias") {
            return Err(bad(
                name,
                "only required original fused QKV bias has a source contract; norm, FFN and output biases are unsupported",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let heads = layer_integer(index, "qwen.attention.head_count", l, count, None)?;
        let kh = layer_integer(index, "qwen.attention.head_count_kv", l, count, Some(heads))?;
        if hidden == 0 || heads == 0 || kh == 0 || !hidden.is_multiple_of(heads) || kh != heads {
            return Err(bad(
                "qwen.attention.head_count/head_count_kv",
                &format!(
                    "layer {l}: hidden {hidden}, Q heads {heads}, KV heads {kh}; fixed original fused3H requires positive MHA with KV=Q and hidden divisible by Q; restore matching source geometry"
                ),
            ));
        }
        let width = hidden / heads;
        let key = layer_integer(index, "qwen.attention.key_length", l, count, Some(width))?;
        let value = layer_integer(index, "qwen.attention.value_length", l, count, Some(width))?;
        // Original Qwen-v1 keeps contiguous Q|K|V coefficient rows unchanged.
        // Explicit partial extent rotates only the split-half prefix.
        let rotary = layer_integer(index, "qwen.rope.dimension_count", l, count, Some(width))?;
        if key != width
            || value != width
            || rotary == 0
            || rotary > width
            || !rotary.is_multiple_of(2)
        {
            return Err(bad(
                "qwen.attention/rope dimensions",
                &format!(
                    "layer {l}: actual key {key}, value {value}, rotary {rotary}, head width {width}; require equal K/V/head widths and positive even rotary extent <=head width"
                ),
            ));
        }
        let kw = kh.checked_mul(width).ok_or_else(|| {
            bad(
                "qwen KV projection",
                "actual KV width overflows host dimensions",
            )
        })?;
        let aggregate = layer_integer(index, "qwen.feed_forward_length", l, count, None)?;
        if aggregate == 0 || !aggregate.is_multiple_of(2) {
            return Err(bad(
                "qwen.feed_forward_length",
                &format!(
                    "layer {l}: aggregate FFN width {aggregate} must be positive and even; original gate/up/down branch width is aggregate/2"
                ),
            ));
        }
        let ff = aggregate / 2;
        for role in ["attn_qkv.weight", "attn_qkv.bias"] {
            let name = format!("{stem}.{role}");
            if !tensors.contains_key(&name) {
                return Err(bad(
                    &name,
                    "required original fused3H QKV coefficient/bias is missing; separate projections or missing bias are not this canonical source contract",
                ));
            }
        }
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention_window: None,
            query_heads: heads,
            kv_heads: kh,
            rotary_width: Some(rotary),
            declared_key_width: Some(key),
            declared_value_width: Some(value),
            declared_feed_forward: Some(ff),
            weights: DenseLayerWeights {
                attention_norm: Some(NormalizationWeights {
                    scale: format!("{stem}.attn_norm.weight"),
                    bias: None,
                }),
                feed_forward_norm: Some(NormalizationWeights {
                    scale: format!("{stem}.ffn_norm.weight"),
                    bias: None,
                }),
                attention_post_norm: None,
                feed_forward_post_norm: None,
                query_key_norm: QueryKeyNorm::None,
                qkv: super::projection::qkv(&tensors, &stem, [hidden, kw, kw])?,
                attention_output: projection(&tensors, &format!("{stem}.attn_output")),
                feed_forward: FeedForwardWeights::Gated {
                    gate_up: crate::models::dense::GateUpWeights::Separate {
                        gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                        up: projection(&tensors, &format!("{stem}.ffn_up")),
                    },
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                },
            },
        });
    }
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Rms,
            embedding_gain: 1.,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: scalar(index, "qwen.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("qwen.vocab_size")
                .map(|v| integer(*v, "qwen.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "qwen.rope.freq_base", Some(10000.))?,
                scale: rotary_scale,
                layout: RotaryLayout::SplitHalves,
                factors: crate::models::dense::RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: "output_norm.weight".into(),
                output_norm_bias: None,
                output: projection(&tensors, "output"),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
