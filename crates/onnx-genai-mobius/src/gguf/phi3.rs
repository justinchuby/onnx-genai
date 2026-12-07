//! Original dense Phi3 canonical QKV/gate-up sources and explicit rotary policy.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::LinearWeights,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        GateUpWeights, NormalizationKind, NormalizationWeights, PositionEncoding, QueryKeyNorm,
        ResidualKind, ResolvedDenseModel, RotaryFactors, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::num::NonZeroUsize;
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "Phi3 GGUF {field:?}: {why}; restore the matching original dense source facts/roles or implement the explicitly declared extension"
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
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "rope.scaling.original_context_length",
    "rope.scaling.attn_factor",
];
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            &format!(
                "got {:?}; adapter/projector containers are not original decoder models",
                index.metadata.get("general.type")
            ),
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            &format!(
                "actual {} tensors exceeds max_tensors={} before construction",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix("phi3.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                &format!(
                    "actual value {:?} has no semantic consumer in this dense causal profile",
                    index.metadata.get(*key)
                ),
            ));
        }
    }
    if !matches!(
        index.metadata.get("phi3.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "phi3.attention.causal",
            &format!(
                "actual value {:?} requires actual causal attention",
                index.metadata.get("phi3.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "phi3.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "phi3.block_count",
            &format!(
                "actual block_count={count} must be positive and <=max_layers={} before allocating layers",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "phi3.embedding_length")?;
    let context = scalar(index, "phi3.context_length")?;
    if context == 0 {
        return Err(bad(
            "phi3.context_length",
            &format!("actual source_context={context}; source capacity must be positive"),
        ));
    }
    // A causal query can see at most the original source capacity. A window
    // at least that capacity excludes no legal key, irrespective of the load
    // cap or LongRoPE's original training-context threshold. Preserve full
    // causal modeling and the original declared fact; smaller windows require
    // actual local-attention semantics rather than silently disabling a mask.
    if let Some(value) = index.metadata.get("phi3.attention.sliding_window") {
        let window = integer(*value, "phi3.attention.sliding_window")?;
        if window != 0 && window < context {
            return Err(bad(
                "phi3.attention.sliding_window",
                &format!(
                    "actual window={window}, source_context={context}: only zero or a nonbinding window >= original source capacity is supported; smaller windows cannot be silently disabled and require local attention even when the load cap is smaller"
                ),
            ));
        }
    }
    let original_training_context=index.metadata.get("phi3.rope.scaling.original_context_length").map(|value| {
        let original=integer(*value,"phi3.rope.scaling.original_context_length")?;
        let original=NonZeroUsize::new(original).ok_or_else(||bad("phi3.rope.scaling.original_context_length",&format!("actual original_context=0, source_context={context}; original training context must be positive and cannot be replaced by the load cap")))?;
        if original.get()>context {return Err(bad("phi3.rope.scaling.original_context_length",&format!("actual original_context={} exceeds source_context={context}; original training context must fit the declared original source capacity",original.get())));}
        Ok(original)
    }).transpose()?;
    let tensors = bindings(index);
    let embedding = tensors.get("token_embd.weight").ok_or_else(|| {
        bad(
            "token_embd.weight",
            "required original token table is missing",
        )
    })?;
    if embedding.logical_shape.len() != 2 || embedding.logical_shape[1] != hidden {
        return Err(bad(
            "token_embd.weight",
            &format!(
                "actual logical shape {:?}, declared hidden={hidden}; original token table must be [complete vocabulary,hidden width]",
                embedding.logical_shape
            ),
        ));
    }
    if let Some(output) = tensors.get("output.weight")
        && output.logical_shape != embedding.logical_shape
    {
        return Err(bad(
            "output.weight",
            &format!(
                "actual output shape {:?}, token table shape {:?}, declared hidden={hidden}; present original head must cover the same complete vocabulary and hidden width",
                output.logical_shape, embedding.logical_shape
            ),
        ));
    }
    for key in tensors.keys() {
        if key.ends_with(".bias") {
            return Err(bad(
                key,
                "this initial canonical Phi3 profile is bias-free; affine-bias variants need an explicit original source contract and numerical cohort",
            ));
        }
    }
    let short = tensors.contains_key("rope_factors_short.weight");
    let long = tensors.contains_key("rope_factors_long.weight");
    if short != long {
        return Err(bad(
            "rope_factors_short.weight/rope_factors_long.weight",
            &format!(
                "actual short_present={short}, long_present={long}; context-selected rotation requires both original factor banks"
            ),
        ));
    }
    let kind = index.metadata.get("phi3.rope.scaling.type");
    let factors = if short {
        if !matches!(kind, None | Some(M::String("none" | "longrope"))) {
            return Err(bad(
                "phi3.rope.scaling.type",
                &format!(
                    "actual kind={kind:?}; paired original factors consume only omitted/none/longrope policy; SU is not a GGUF alias and YaRN/dynamic need their actual implementation"
                ),
            ));
        }
        if index.metadata.contains_key("phi3.rope.scaling.factor")
            && index.metadata.contains_key("phi3.rope.scale_linear")
        {
            return Err(bad(
                "phi3.rope.scaling.factor",
                &format!(
                    "overlapping current {:?} and legacy {:?} scale declarations are ambiguous",
                    index.metadata.get("phi3.rope.scaling.factor"),
                    index.metadata.get("phi3.rope.scale_linear")
                ),
            ));
        }
        for field in ["phi3.rope.scaling.factor", "phi3.rope.scale_linear"] {
            if index.metadata.contains_key(field) {
                let actual = number(index, field, None)?;
                if actual != 1. {
                    return Err(bad(
                        field,
                        &format!(
                            "actual frequency scale={actual:?}, kind={kind:?}; additional frequency scaling with paired factors is outside the initial declared source policy"
                        ),
                    ));
                }
            }
        }
        let original_context=original_training_context.ok_or_else(||bad("phi3.rope.scaling.original_context_length","required metadata is missing for the original paired-bank policy; supply the actual positive training context"))?;
        RotaryFactors::ContextSelected {
            short: "rope_factors_short.weight".into(),
            long: "rope_factors_long.weight".into(),
            original_context,
        }
    } else {
        if matches!(kind, Some(M::String("longrope"))) {
            return Err(bad(
                "phi3.rope.scaling.type",
                &format!(
                    "actual kind={kind:?}, short_present={short}, long_present={long}; longrope requires both original short and long factor sources"
                ),
            ));
        }
        RotaryFactors::None
    };
    let scale = if short {
        1.
    } else {
        super::linear_rope::scale(index, "phi3")? as f32
    };
    let raw_amplitude =
        number(index, "phi3.rope.scaling.attn_factor", Some(1.)).map_err(|cause| {
            bad(
                "phi3.rope.scaling.attn_factor",
                &format!(
                    "actual metadata {:?}: {cause}",
                    index.metadata.get("phi3.rope.scaling.attn_factor")
                ),
            )
        })?;
    let cos_sin_scale = raw_amplitude as f32;
    if !cos_sin_scale.is_finite() || cos_sin_scale <= 0. {
        return Err(bad(
            "phi3.rope.scaling.attn_factor",
            &format!(
                "actual source amplitude={raw_amplitude:?}, Float32 amplitude={cos_sin_scale:?}; original cosine/sine amplitude must remain finite and positive after Float32 conversion"
            ),
        ));
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let heads = layer_integer(index, "phi3.attention.head_count", l, count, None)?;
        let kv = layer_integer(index, "phi3.attention.head_count_kv", l, count, Some(heads))?;
        if hidden == 0
            || heads == 0
            || kv == 0
            || !hidden.is_multiple_of(heads)
            || !heads.is_multiple_of(kv)
        {
            return Err(bad(
                "phi3.attention.head_count/head_count_kv",
                &format!(
                    "layer={l}, hidden={hidden}, query_heads={heads}, kv_heads={kv}; positive hidden/query/KV axes must divide integrally"
                ),
            ));
        }
        let width = hidden / heads;
        let key = layer_integer(index, "phi3.attention.key_length", l, count, Some(width))?;
        let value = layer_integer(index, "phi3.attention.value_length", l, count, Some(width))?;
        let rotary = layer_integer(index, "phi3.rope.dimension_count", l, count, Some(width))?;
        if key != width
            || value != width
            || rotary == 0
            || rotary > width
            || !rotary.is_multiple_of(2)
        {
            return Err(bad(
                "phi3.attention/rope dimensions",
                &format!(
                    "layer={l}, hidden={hidden}, query_heads={heads}, kv_heads={kv}, key_width={key}, value_width={value}, rotary_width={rotary}, actual_head_width={width}; requires equal actual key/value head width and a positive even rotating prefix no wider than the head"
                ),
            ));
        }
        let kv_width = kv.checked_mul(width).ok_or_else(|| {
            bad(
                "phi3 KV projection",
                &format!("layer={l}, kv_heads={kv}, head_width={width}; declared row count exceeds host dimensions"),
            )
        })?;
        if !tensors.contains_key(&format!("{stem}.attn_qkv.weight")) {
            return Err(bad(
                &format!("{stem}.attn_qkv.weight"),
                "this admitted initial profile requires original contiguous fused Q|K|V; separate sources need their own numerical cohort",
            ));
        }
        let ff = layer_integer(index, "phi3.feed_forward_length", l, count, None)?;
        let ff_rows = ff.checked_mul(2).ok_or_else(|| {
            bad(
                "phi3.feed_forward_length",
                &format!("layer={l}, declared intermediate={ff}; complete gate|up row count exceeds host dimensions"),
            )
        })?;
        let ff_name = format!("{stem}.ffn_up.weight");
        if ff == 0
            || tensors
                .get(&ff_name)
                .is_none_or(|tensor| tensor.logical_shape != [ff_rows, hidden])
        {
            return Err(bad(
                &ff_name,
                &format!(
                    "actual shape {:?}, declared intermediate={ff}, hidden={hidden}; original complete gate|up must have exactly [{ff_rows},{hidden}] geometry",
                    tensors.get(&ff_name).map(|tensor| &tensor.logical_shape)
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
                    qkv: super::projection::qkv(&tensors, &stem, [hidden, kv_width, kv_width])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads: kv,
                    rotary_width: Some(rotary),
                    declared_key_width: Some(key),
                    declared_value_width: Some(value),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: GateUpWeights::Concatenated {
                        projection: projection(&tensors, &format!("{stem}.ffn_up")),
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
    let output = if tensors.contains_key("output.weight") {
        projection(&tensors, "output")
    } else {
        LinearWeights {
            weight: "token_embd.weight".into(),
            bias: None,
        }
    };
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
            max_sequence_length: context,
            declared_input_vocab: index
                .metadata
                .get("phi3.vocab_size")
                .map(|v| integer(*v, "phi3.vocab_size"))
                .transpose()?,
            epsilon: number(index, "phi3.attention.layer_norm_rms_epsilon", None)? as f32,
            position: PositionEncoding::Rotary {
                base: number(index, "phi3.rope.freq_base", Some(10000.))?,
                scale,
                layout: RotaryLayout::SplitHalves,
                factors,
                cos_sin_scale,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: None,
                },
                output,
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
