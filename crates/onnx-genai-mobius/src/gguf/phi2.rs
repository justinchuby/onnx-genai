//! Original Phi-2 GGUF roles into shared parallel/plain/partial-RoPE modules.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::{LinearWeights, TensorBinding},
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseLayerWeights, DenseWeights,
        FeedForwardWeights, NormalizationKind, QkvWeights, QueryKeyNorm, ResidualKind,
        ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("Phi-2 GGUF {field:?}: {why}"))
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
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
fn biased(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    let projection = projection(tensors, stem);
    if projection.bias.is_none() {
        return Err(bad(
            stem,
            "this complete Phi-2 profile requires the original affine bias; do not synthesize a zero parameter or drop a source bias",
        ));
    }
    Ok(projection)
}
fn qkv(tensors: &BTreeMap<String, TensorBinding>, stem: &str, hidden: usize) -> Result<QkvWeights> {
    let fused = format!("{stem}.attn_qkv");
    let separate = [
        format!("{stem}.attn_q"),
        format!("{stem}.attn_k"),
        format!("{stem}.attn_v"),
    ];
    if tensors.contains_key(&format!("{fused}.weight")) {
        if separate
            .iter()
            .any(|name| tensors.contains_key(&format!("{name}.weight")))
        {
            return Err(bad(
                stem,
                "fused and separate Q/K/V weight layouts coexist; select one original unambiguous projection layout",
            ));
        }
        let projection = projection(tensors, &fused);
        let biases = separate.each_ref().map(|name| format!("{name}.bias"));
        let count = biases
            .iter()
            .filter(|name| tensors.contains_key(*name))
            .count();
        let output_biases = match (projection.bias.is_some(), count) {
            (true, 0) => None,
            (false, 3) => Some(biases),
            (true, _) => {
                return Err(bad(
                    stem,
                    "fused and separate Q/K/V biases coexist; duplicate bias precedence is outside this unambiguous profile",
                ));
            }
            _ => {
                return Err(bad(
                    stem,
                    "fused projection requires its original fused bias or all three separately stored Q/K/V biases",
                ));
            }
        };
        Ok(QkvWeights::Fused {
            projection,
            widths: [hidden; 3],
            output_biases,
        })
    } else {
        Ok(QkvWeights::Separate {
            query: biased(tensors, &separate[0])?,
            key: biased(tensors, &separate[1])?,
            value: biased(tensors, &separate[2])?,
        })
    }
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("phi2"))
    ) {
        return Err(bad(
            "general.architecture",
            "frontend must match actual phi2 metadata",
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
        if let Some(suffix) = key.strip_prefix("phi2.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                "architectural fact has no semantic consumer in this complete conventional Phi-2 profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("phi2.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "phi2.attention.causal",
            "this decoder profile is causal",
        ));
    }
    let count = scalar(index, "phi2.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "phi2.block_count",
            "stored blocks must be positive and within construction limits",
        ));
    }
    let hidden = scalar(index, "phi2.embedding_length")?;
    let tensors = bindings(index);
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("blk.{layer}");
        let heads = layer_integer(index, "phi2.attention.head_count", layer, count, None)?;
        let kv_heads = layer_integer(
            index,
            "phi2.attention.head_count_kv",
            layer,
            count,
            Some(heads),
        )?;
        if heads == 0 || !hidden.is_multiple_of(heads) || kv_heads != heads {
            return Err(bad(
                "phi2.attention.head_count_kv",
                "the conventional Phi-2 profile is MHA with integral actual hidden/head width",
            ));
        }
        let feed_forward = layer_integer(index, "phi2.feed_forward_length", layer, count, None)?;
        let key_width = layer_integer(
            index,
            "phi2.attention.key_length",
            layer,
            count,
            Some(hidden / heads),
        )?;
        let value_width = layer_integer(
            index,
            "phi2.attention.value_length",
            layer,
            count,
            Some(hidden / heads),
        )?;
        let rotary = layer_integer(index, "phi2.rope.dimension_count", layer, count, None)?;
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::ParallelSharedNorm,
            attention_window: None,
            query_heads: heads,
            kv_heads,
            rotary_width: Some(rotary),
            declared_key_width: Some(key_width),
            declared_value_width: Some(value_width),
            declared_feed_forward: Some(feed_forward),
            weights: DenseLayerWeights {
                attention_post_norm: None,
                feed_forward_post_norm: None,
                query_key_norm: QueryKeyNorm::None,
                attention_norm: format!("{stem}.attn_norm.weight"),
                attention_norm_bias: Some(format!("{stem}.attn_norm.bias")),
                qkv: qkv(&tensors, &stem, hidden)?,
                attention_output: biased(&tensors, &format!("{stem}.attn_output"))?,
                feed_forward_norm: None,
                feed_forward_norm_bias: None,
                feed_forward: FeedForwardWeights::Plain {
                    up: biased(&tensors, &format!("{stem}.ffn_up"))?,
                    down: biased(&tensors, &format!("{stem}.ffn_down"))?,
                },
            },
        });
    }
    if !matches!(
        index.metadata.get("phi2.rope.scaling.type"),
        None | Some(M::String("none" | "linear"))
    ) {
        return Err(bad(
            "phi2.rope.scaling.type",
            "long/YaRN/other rotary scaling requires its actual structural implementation",
        ));
    }
    let scale = match (
        index.metadata.get("phi2.rope.scale_linear"),
        index.metadata.get("phi2.rope.scaling.factor"),
    ) {
        (Some(_), Some(_)) => {
            return Err(bad(
                "phi2.rope.scaling.factor",
                "two overlapping rotary scale declarations are ambiguous",
            ));
        }
        (Some(_), None) => number(index, "phi2.rope.scale_linear", None)?,
        _ => number(index, "phi2.rope.scaling.factor", Some(1.))?,
    };
    if matches!(
        index.metadata.get("phi2.rope.scaling.type"),
        Some(M::String("none"))
    ) && scale != 1.
    {
        return Err(bad(
            "phi2.rope.scaling.factor",
            "none scaling conflicts with a non-unit factor",
        ));
    }
    let declared_input_vocab = index
        .metadata
        .get("phi2.vocab_size")
        .map(|v| integer(*v, "phi2.vocab_size"))
        .transpose()?;
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            activation: Activation::GeluTanh,
            hidden,
            max_sequence_length: scalar(index, "phi2.context_length")?,
            declared_input_vocab,
            epsilon: number(index, "phi2.attention.layer_norm_epsilon", None)? as f32,
            position: crate::models::dense::PositionEncoding::Rotary {
                base: number(index, "phi2.rope.freq_base", Some(10000.))?,
                scale: scale as f32,
                layout: RotaryLayout::SplitHalves,
                factors: None,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: "output_norm.weight".into(),
                output_norm_bias: Some("output_norm.bias".into()),
                output: biased(&tensors, "output")?,
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
