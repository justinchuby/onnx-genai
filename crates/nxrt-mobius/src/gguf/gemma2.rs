//! Gemma2 original folded norm/affine roles into reusable residual branches.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, optional_layer_integer, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::LinearWeights,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        NormalizationKind, NormalizationWeights, QkvWeights, QueryKeyNorm, ResidualKind,
        ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("Gemma2 GGUF {field:?}: {detail}"))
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
    "attention.scale",
    "attention.query_pre_attn_scalar",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.scaling.type",
    "hidden_activation",
];
// This is a typed semantic fact, not a name-indexed bag of runtime overrides.
enum DeclaredAttentionScale {
    Multiplier(f64),
    InverseSqrt(f64),
}
impl DeclaredAttentionScale {
    fn resolve(self) -> Result<f32> {
        let (field, source, value) = match self {
            Self::Multiplier(value) => ("gemma2.attention.scale", value, value),
            Self::InverseSqrt(value) => (
                "gemma2.attention.query_pre_attn_scalar",
                value,
                value.sqrt().recip(),
            ),
        };
        let value = value as f32;
        if !source.is_finite() || source <= 0.0 || !value.is_finite() || value <= 0.0 {
            return Err(bad(
                field,
                "the original attention multiplier/scalar must be finite, positive and representable by float32; re-export the actual scalar instead of guessing by model size",
            ));
        }
        Ok(value)
    }
}
fn attention_scale(index: &GgufIndex<'_>) -> Result<Option<f32>> {
    match (
        index.metadata.get("gemma2.attention.scale"),
        index.metadata.get("gemma2.attention.query_pre_attn_scalar"),
    ) {
        (Some(_), Some(_)) => Err(bad(
            "gemma2.attention.scale",
            "two overlapping attention scale facts are ambiguous; retain one authoritative multiplier or query_pre_attn_scalar",
        )),
        (Some(_), None) => {
            DeclaredAttentionScale::Multiplier(number(index, "gemma2.attention.scale", None)?)
                .resolve()
                .map(Some)
        }
        (None, Some(_)) => DeclaredAttentionScale::InverseSqrt(number(
            index,
            "gemma2.attention.query_pre_attn_scalar",
            None,
        )?)
        .resolve()
        .map(Some),
        (None, None) => Ok(None),
    }
}
fn softcap(index: &GgufIndex<'_>, field: &str) -> Result<Option<f32>> {
    let original = number(index, field, None)?;
    if original == 0.0 {
        return Ok(None);
    }
    let value = original as f32;
    crate::nn::Softcap::new(value).map_err(|error| bad(field, error))?;
    Ok(Some(value))
}
fn schedule(index: &GgufIndex<'_>, count: usize) -> Result<Vec<bool>> {
    let field = "gemma2.attention.sliding_window_pattern";
    match index.metadata.get(field) {
        Some(M::Array(array)) => {
            if array.len() != count {
                return Err(bad(
                    field,
                    format!("{} flags do not match {count} stored blocks", array.len()),
                ));
            }
            array
                .iter()
                .map(|value| match value.map_err(|error| bad(field, error))? {
                    M::Bool(value) => Ok(value),
                    other => match integer(other, field)? {
                        0 => Ok(false),
                        1 => Ok(true),
                        _ => Err(bad(
                            field,
                            "each explicit local flag must be bool or integer0/1",
                        )),
                    },
                })
                .collect()
        }
        value => {
            // Architecture-defined alternation is a semantic ordering, not a
            // guessed layer count or window geometry. Primary/HF start LOCAL.
            let pattern = value.map_or(Ok(2), |value| integer(*value, field))?;
            Ok((0..count)
                .map(|layer| pattern == 0 || layer % pattern < pattern - 1)
                .collect())
        }
    }
}
pub(super) fn resolve(
    index: &GgufIndex<'_>,
    options: BuildOptions,
    companion: Option<&super::CompanionModelConfig>,
) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("gemma2"))
    ) {
        return Err(bad(
            "general.architecture",
            "frontend requires actual gemma2 metadata",
        ));
    }
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            "this source profile is a decoder model, not an adapter/projector",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            "original inventory exceeds configured construction bound",
        ));
    }
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix("gemma2.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                "architectural fact has no semantic consumer in this bounded profile; select a fully implemented topology instead of silently ignoring it",
            ));
        }
    }
    if !matches!(
        index.metadata.get("gemma2.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad("gemma2.attention.causal", "this profile is causal"));
    }
    if !matches!(
        index.metadata.get("gemma2.hidden_activation"),
        None | Some(M::String("gelu_pytorch_tanh" | "gelu_new" | "gelu_tanh"))
    ) {
        return Err(bad(
            "gemma2.hidden_activation",
            "this original gated FFN uses tanh-GELU",
        ));
    }
    if !matches!(
        index.metadata.get("gemma2.rope.scaling.type"),
        None | Some(M::String("none"))
    ) {
        return Err(bad(
            "gemma2.rope.scaling.type",
            "scaled rotary variants require their actual source topology; this profile uses original split-half RoPE",
        ));
    }
    let count = scalar(index, "gemma2.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "gemma2.block_count",
            "stored blocks must be positive and within construction limits",
        ));
    }
    let hidden = scalar(index, "gemma2.embedding_length")?;
    let context = scalar(index, "gemma2.context_length")?;
    let window = scalar(index, "gemma2.attention.sliding_window").map_err(|error| {
        bad(
            "gemma2.attention.sliding_window",
            format!(
                "{error}; re-export the actual local window width, no guessed4096 default is used"
            ),
        )
    })?;
    if window == 0 {
        return Err(bad(
            "gemma2.attention.sliding_window",
            "local window width must be positive and includes the current token; use an explicit all-global pattern to disable local layers",
        ));
    }
    let local = schedule(index, count)?;
    let base = number(index, "gemma2.rope.freq_base", Some(10000.0))?;
    if index.metadata.contains_key("gemma2.rope.freq_base_swa")
        && number(index, "gemma2.rope.freq_base_swa", None)? != base
    {
        return Err(bad(
            "gemma2.rope.freq_base_swa",
            "distinct local/global rotary bases need an explicit per-layer rotary policy; this initial profile cannot replace the original local frequency with the global one",
        ));
    }
    let scale = attention_scale(index)?;
    let attention_softcap = softcap(index, "gemma2.attn_logit_softcapping")?;
    let final_softcap = softcap(index, "gemma2.final_logit_softcapping")?;
    let tensors = bindings(index);
    let scale = if let Some(config) = companion {
        let declared = super::gemma2_companion::validate_and_scale(
            config,
            index,
            &tensors,
            &local,
            base,
            attention_softcap,
            final_softcap,
        )?;
        if scale.is_some_and(|stored| stored.to_bits() != declared.to_bits()) {
            return Err(bad(
                "attention.scale/query_pre_attn_scalar",
                format!(
                    "original GGUF scale conflicts with companion {:?}; the companion can only supply a missing scalar, never override stored facts",
                    config.origin()
                ),
            ));
        }
        Some(scale.unwrap_or(declared))
    } else {
        scale
    };
    if tensors.contains_key("output.weight") {
        return Err(bad(
            "output.weight",
            "this tied Gemma2 source uses the original token_embd.weight for logits; an additional unconsumed output source is ambiguous",
        ));
    }
    let unbiased = |stem: &str| -> Result<LinearWeights> {
        let source = projection(&tensors, stem);
        if source.bias.is_some() {
            return Err(bad(
                stem,
                "this source topology declares a bias-free affine; a stored bias requires its actual profile instead of silently adding or dropping it",
            ));
        }
        Ok(source)
    };
    let mut layers = Vec::with_capacity(count);
    for (layer, &local) in local.iter().enumerate() {
        let stem = format!("blk.{layer}");
        let qh = layer_integer(index, "gemma2.attention.head_count", layer, count, None)?;
        let kh = layer_integer(
            index,
            "gemma2.attention.head_count_kv",
            layer,
            count,
            Some(qh),
        )?;
        let key_width = layer_integer(index, "gemma2.attention.key_length", layer, count, None)?;
        let value_width =
            layer_integer(index, "gemma2.attention.value_length", layer, count, None)?;
        if scale.is_none()
            && (qh == 0 || hidden.checked_div(qh) != Some(key_width) || !hidden.is_multiple_of(qh))
        {
            return Err(bad(
                "gemma2.attention.scale",
                "missing authoritative attention scale: residual-per-query width and actual key width differ, so primary Gemma2 variants have different possible scalars; re-export gemma2.attention.scale (or explicit query_pre_attn_scalar) from the real model config, never infer it from layer count/model size",
            ));
        }
        let rotary = optional_layer_integer(index, "gemma2.rope.dimension_count", layer, count)?
            .unwrap_or(key_width);
        if rotary != key_width {
            return Err(bad(
                "gemma2.rope.dimension_count",
                "this Gemma2 source profile requires its actual full split-half rotary head; partial rotary needs a separately verified profile",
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
                    post_norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.post_attention_norm.weight"),
                        bias: None,
                    }),
                    qkv: QkvWeights::Separate {
                        query: unbiased(&format!("{stem}.attn_q"))?,
                        key: unbiased(&format!("{stem}.attn_k"))?,
                        value: unbiased(&format!("{stem}.attn_v"))?,
                    },
                    output: unbiased(&format!("{stem}.attn_output"))?,
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder {
                        window: local.then_some(window),
                    },
                    query_heads: qh,
                    kv_heads: kh,
                    rotary_width: Some(rotary),
                    declared_key_width: Some(key_width),
                    declared_value_width: Some(value_width),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: crate::models::dense::GateUpWeights::Separate {
                        gate: unbiased(&format!("{stem}.ffn_gate"))?,
                        up: unbiased(&format!("{stem}.ffn_up"))?,
                    },
                    down: unbiased(&format!("{stem}.ffn_down"))?,
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.ffn_norm.weight"),
                    bias: None,
                }),
                post_norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.post_ffw_norm.weight"),
                    bias: None,
                }),
                declared_width: Some(layer_integer(
                    index,
                    "gemma2.feed_forward_length",
                    layer,
                    count,
                    None,
                )?),
            },
        });
    }
    dense::resolve(
        DenseDefinition {
            attention_softcap,
            final_softcap,
            normalization: NormalizationKind::Rms,
            embedding_gain: (hidden as f64).sqrt() as f32,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::GeluTanh,
            hidden,
            max_sequence_length: context,
            declared_input_vocab: index
                .metadata
                .get("gemma2.vocab_size")
                .map(|value| integer(*value, "gemma2.vocab_size"))
                .transpose()?,
            epsilon: number(index, "gemma2.attention.layer_norm_rms_epsilon", None)? as f32,
            position: crate::models::dense::PositionEncoding::Rotary {
                base,
                scale: 1.0,
                layout: RotaryLayout::SplitHalves,
                factors: crate::models::dense::RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: scale,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: None,
                },
                output: LinearWeights {
                    weight: "token_embd.weight".into(),
                    bias: None,
                },
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
