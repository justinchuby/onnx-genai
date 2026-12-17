//! Original GPT-NeoX GGUF rows into shared dual-norm/sequential dense modules.
//! GGUF uses Tanh GELU in the pinned C++ graph; default HF/Mobius ERF is distinct.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::{LinearWeights, TensorBinding},
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        NormalizationKind, NormalizationWeights, QkvWeights, QueryKeyNorm, ResidualKind,
        ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;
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
    "use_parallel_residual",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("GPT-NeoX GGUF {field:?}: {why}"))
}
fn tensor(tensors: &BTreeMap<String, TensorBinding>, name: String) -> Result<String> {
    if !tensors.contains_key(&name) {
        return Err(bad(
            &name,
            "required original affine/norm tensor is absent; export its actual stored value instead of synthesizing a parameter",
        ));
    }
    Ok(name)
}
fn biased(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    tensor(tensors, format!("{stem}.weight"))?;
    let p = projection(tensors, stem);
    if p.bias.is_none() {
        return Err(bad(
            stem,
            "this complete GGUF affine profile requires its actual original bias; do not drop or synthesize a zero parameter",
        ));
    }
    Ok(p)
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("gptneox"))
    ) {
        return Err(bad(
            "general.architecture",
            "select canonical gptneox metadata; Japanese HF models are a distinct unclaimed profile",
        ));
    }
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            "adapter/projector containers are not decoder models",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            "inventory exceeds configured construction bound",
        ));
    }
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix("gptneox.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                "this behavior is not represented by the complete causal NeoX profile; export an implemented typed source contract rather than silently ignoring metadata",
            ));
        }
    }
    if !matches!(
        index.metadata.get("gptneox.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "gptneox.attention.causal",
            "this source profile declares causal attention",
        ));
    }
    let residual = match index.metadata.get("gptneox.use_parallel_residual") {
        Some(M::Bool(true)) => ResidualKind::ParallelDualNorm,
        Some(M::Bool(false)) => ResidualKind::Sequential,
        _ => {
            return Err(bad(
                "gptneox.use_parallel_residual",
                "required explicit BOOL selects independent dual-norm parallel or sequential residuals; preserve the converter's original flag",
            ));
        }
    };
    let count = scalar(index, "gptneox.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "gptneox.block_count",
            "stored blocks must be positive and within construction limits",
        ));
    }
    let hidden = scalar(index, "gptneox.embedding_length")?;
    let tensors = bindings(index);
    let embedding = tensors
        .get("token_embd.weight")
        .ok_or_else(|| bad("token_embd.weight", "original token embedding is required"))?;
    let output=tensors.get("output.weight").ok_or_else(||bad("output.weight","original explicit output head is required; do not infer a tied replacement from absent source data"))?;
    if embedding.logical_shape.len() != 2 || output.logical_shape != embedding.logical_shape {
        return Err(bad(
            "output.weight",
            "canonical NeoX output/embedding must share the declared [vocabulary,hidden] geometry while retaining their distinct original tensors",
        ));
    }
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("blk.{layer}");
        let heads = layer_integer(index, "gptneox.attention.head_count", layer, count, None)?;
        let kv_heads = layer_integer(
            index,
            "gptneox.attention.head_count_kv",
            layer,
            count,
            Some(heads),
        )?;
        if heads == 0
            || hidden == 0
            || !hidden.is_multiple_of(heads)
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
        {
            return Err(bad(
                "gptneox.attention.head_count",
                "positive declared query/KV heads must span the actual hidden width with an integral grouping; preserve actual source projection geometry",
            ));
        }
        let width = hidden / heads;
        let kv_width = kv_heads.checked_mul(width).ok_or_else(|| {
            bad(
                "gptneox.attention.head_count_kv",
                "declared key/value projection extent overflows host indices",
            )
        })?;
        let qkv = biased(&tensors, &format!("{stem}.attn_qkv"))?;
        layers.push(DenseLayerDefinition {
            residual,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: tensor(&tensors, format!("{stem}.attn_norm.weight"))?,
                        bias: Some(tensor(&tensors, format!("{stem}.attn_norm.bias"))?),
                    }),
                    post_norm: None,
                    qkv: QkvWeights::Fused {
                        projection: qkv,
                        widths: [hidden, kv_width, kv_width],
                        output_biases: None,
                    },
                    output: biased(&tensors, &format!("{stem}.attn_output"))?,
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads,
                    rotary_width: Some(layer_integer(
                        index,
                        "gptneox.rope.dimension_count",
                        layer,
                        count,
                        Some(width),
                    )?),
                    declared_key_width: Some(layer_integer(
                        index,
                        "gptneox.attention.key_length",
                        layer,
                        count,
                        Some(width),
                    )?),
                    declared_value_width: Some(layer_integer(
                        index,
                        "gptneox.attention.value_length",
                        layer,
                        count,
                        Some(width),
                    )?),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: biased(&tensors, &format!("{stem}.ffn_up"))?,
                    down: biased(&tensors, &format!("{stem}.ffn_down"))?,
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: tensor(&tensors, format!("{stem}.ffn_norm.weight"))?,
                    bias: Some(tensor(&tensors, format!("{stem}.ffn_norm.bias"))?),
                }),
                post_norm: None,
                declared_width: Some(layer_integer(
                    index,
                    "gptneox.feed_forward_length",
                    layer,
                    count,
                    None,
                )?),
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
            activation: Activation::GeluTanh,
            hidden,
            max_sequence_length: scalar(index, "gptneox.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("gptneox.vocab_size")
                .map(|v| integer(*v, "gptneox.vocab_size"))
                .transpose()?,
            epsilon: number(index, "gptneox.attention.layer_norm_epsilon", None)? as f32,
            position: dense::PositionEncoding::Rotary {
                base: number(index, "gptneox.rope.freq_base", Some(10000.))?,
                scale: super::linear_rope::scale(index, "gptneox")? as f32,
                layout: RotaryLayout::SplitHalves,
                factors: crate::models::dense::RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: tensor(&tensors, "output_norm.weight".into())?,
                    bias: Some(tensor(&tensors, "output_norm.bias".into())?),
                },
                output: LinearWeights {
                    weight: "output.weight".into(),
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
