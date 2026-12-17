//! StarCoder original GGUF affine roles into shared learned-position topology.
//! Bind original canonical fused Q/K/V rows [H, KV*D, KV*D] directly.
//! Learned position indices remain independent of chronological cache append.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::{LinearWeights, TensorBinding},
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        NormalizationKind, NormalizationWeights, PositionEncoding, QkvWeights, QueryKeyNorm,
        ResidualKind, ResolvedDenseModel,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("StarCoder GGUF {field:?}: {why}"))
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
];
fn biased(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    let source = projection(tensors, stem);
    if source.bias.is_none() {
        return Err(bad(
            &format!("{stem}.bias"),
            "the conventional StarCoder affine requires its original bias; supply the complete source tensor rather than synthesizing zeros",
        ));
    }
    Ok(source)
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensor inventory",
            &format!(
                "{} entries exceed configured max_tensors={}; raise this coarse construction bound or select a valid smaller original inventory before building parameter bindings or layers",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            &format!(
                "actual general.type {:?} is not a decoder model; supply an original StarCoder model container",
                index.metadata.get("general.type")
            ),
        ));
    }
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix("starcoder.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                "architectural fact has no semantic consumer in this conventional StarCoder profile; export ordinary causal learned-position StarCoder or implement the declared extension",
            ));
        }
    }
    if !matches!(
        index.metadata.get("starcoder.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "starcoder.attention.causal",
            &format!(
                "actual causal declaration {:?} must be true; provide a causal original source",
                index.metadata.get("starcoder.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "starcoder.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "starcoder.block_count",
            &format!(
                "actual block count {count} must be positive and <= max_layers={}",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "starcoder.embedding_length")?;
    let tensors = bindings(index);
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("blk.{layer}");
        let heads = layer_integer(index, "starcoder.attention.head_count", layer, count, None)?;
        let kv_heads = layer_integer(
            index,
            "starcoder.attention.head_count_kv",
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
                "starcoder.attention.head_count",
                &format!(
                    "actual hidden={hidden}, query_heads={heads}, KV_heads={kv_heads} require positive integral head width and query heads divisible by KV heads"
                ),
            ));
        }
        let width = hidden / heads;
        let key = layer_integer(
            index,
            "starcoder.attention.key_length",
            layer,
            count,
            Some(width),
        )?;
        let value = layer_integer(
            index,
            "starcoder.attention.value_length",
            layer,
            count,
            Some(width),
        )?;
        if key != width || value != width {
            return Err(bad(
                "starcoder.attention.key_length/value_length",
                &format!(
                    "actual key={key}, value={value} must equal hidden={hidden}/query_heads={heads}={width}"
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
                        bias: Some(format!("{stem}.attn_norm.bias")),
                    }),
                    post_norm: None,
                    qkv: QkvWeights::Fused {
                        projection: biased(&tensors, &format!("{stem}.attn_qkv"))?,
                        widths: [hidden, kv_heads * width, kv_heads * width],
                        output_biases: None,
                    },
                    output: biased(&tensors, &format!("{stem}.attn_output"))?,
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads,
                    rotary_width: None,
                    declared_key_width: Some(key),
                    declared_value_width: Some(value),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: biased(&tensors, &format!("{stem}.ffn_up"))?,
                    down: biased(&tensors, &format!("{stem}.ffn_down"))?,
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: format!("{stem}.ffn_norm.weight"),
                    bias: Some(format!("{stem}.ffn_norm.bias")),
                }),
                post_norm: None,
                declared_width: Some(layer_integer(
                    index,
                    "starcoder.feed_forward_length",
                    layer,
                    count,
                    None,
                )?),
            },
        });
    }
    let output = LinearWeights {
        weight: if tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        }
        .into(),
        bias: None,
    };
    let token_shape = tensors
        .get("token_embd.weight")
        .map(|t| t.logical_shape.as_slice());
    let head_shape = tensors
        .get(&output.weight)
        .map(|t| t.logical_shape.as_slice());
    if token_shape.is_none_or(|s| s.len() != 2 || s[1] != hidden) || head_shape != token_shape {
        return Err(bad(
            "output.weight",
            &format!(
                "actual token shape {token_shape:?} and output shape {head_shape:?} must be complete matching vocabulary matrices [V, hidden={hidden}]"
            ),
        ));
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
            max_sequence_length: scalar(index, "starcoder.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("starcoder.vocab_size")
                .map(|v| integer(*v, "starcoder.vocab_size"))
                .transpose()?,
            epsilon: number(index, "starcoder.attention.layer_norm_epsilon", None)? as f32,
            position: PositionEncoding::LearnedAbsolute {
                embedding: "position_embd.weight".into(),
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: Some("output_norm.bias".into()),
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
