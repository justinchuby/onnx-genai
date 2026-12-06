//! Original StableLM source facts into shared typed Dense modules.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::TensorBinding,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseLayerWeights, DenseWeights,
        FeedForwardWeights, NormalizationKind, PositionEncoding, QkvWeights, QueryKeyNorm,
        ResidualKind, ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("StableLM GGUF {field:?}: {why}"))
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
    "use_parallel_residual",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
fn qkv(t: &BTreeMap<String, TensorBinding>, s: &str, widths: [usize; 3]) -> Result<QkvWeights> {
    let fused = format!("{s}.attn_qkv");
    let separate = [
        format!("{s}.attn_q"),
        format!("{s}.attn_k"),
        format!("{s}.attn_v"),
    ];
    if t.contains_key(&format!("{fused}.weight")) {
        if separate
            .iter()
            .any(|v| t.contains_key(&format!("{v}.weight")))
        {
            return Err(bad(
                s,
                "fused and separate QKV weights coexist; select one complete original layout",
            ));
        }
        let projection = projection(t, &fused);
        let biases = separate.each_ref().map(|v| format!("{v}.bias"));
        let n = biases.iter().filter(|v| t.contains_key(*v)).count();
        let output_biases = match (projection.bias.is_some(), n) {
            (false, 0) | (true, 0) => None,
            (false, 3) => Some(biases),
            _ => {
                return Err(bad(
                    s,
                    "partial or overlapping fused/separate QKV biases; preserve one complete affine layout",
                ));
            }
        };
        Ok(QkvWeights::Fused {
            projection,
            widths,
            output_biases,
        })
    } else {
        Ok(QkvWeights::Separate {
            query: projection(t, &separate[0]),
            key: projection(t, &separate[1]),
            value: projection(t, &separate[2]),
        })
    }
}
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            "adapter/projector files are not decoder models",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            "inventory exceeds configured construction bound",
        ));
    }
    for key in index.metadata.keys() {
        if let Some(s) = key.strip_prefix("stablelm.")
            && !FACTS.contains(&s)
        {
            return Err(bad(
                key,
                "architectural fact has no semantic consumer in this StableLM profile; implement it explicitly",
            ));
        }
    }
    if !matches!(
        index.metadata.get("stablelm.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "stablelm.attention.causal",
            "the declared decoder must be causal",
        ));
    }
    let count = scalar(index, "stablelm.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "stablelm.block_count",
            "positive actual block count must fit construction limits",
        ));
    }
    let hidden = scalar(index, "stablelm.embedding_length")?;
    let epsilon = number(index, "stablelm.attention.layer_norm_epsilon", None)? as f32;
    let parallel = match index.metadata.get("stablelm.use_parallel_residual") {
        None => None,
        Some(M::Bool(v)) => Some(*v),
        _ => {
            return Err(bad(
                "stablelm.use_parallel_residual",
                "expected an actual boolean agreeing with original FFN normalization tensors",
            ));
        }
    };
    let tensors = bindings(index);
    for name in tensors.keys() {
        if name == "output.bias"
            || name.ends_with(".attn_output.bias")
            || name.ends_with(".ffn_gate.bias")
            || name.ends_with(".ffn_up.bias")
            || name.ends_with(".ffn_down.bias")
        {
            return Err(bad(
                name,
                "this original StableLM profile has affine biases only in QKV and LayerNorm; unsupported FFN/output biases must not be silently added",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let heads = layer_integer(index, "stablelm.attention.head_count", i, count, None)?;
        let kh = layer_integer(
            index,
            "stablelm.attention.head_count_kv",
            i,
            count,
            Some(heads),
        )?;
        if heads == 0
            || kh == 0
            || hidden == 0
            || !hidden.is_multiple_of(heads)
            || !heads.is_multiple_of(kh)
        {
            return Err(bad(
                "stablelm.attention.head_count",
                "positive hidden/query/KV grouping must divide actual original projection geometry",
            ));
        }
        let d = hidden / heads;
        let kw = layer_integer(index, "stablelm.attention.key_length", i, count, Some(d))?;
        let vw = layer_integer(index, "stablelm.attention.value_length", i, count, Some(d))?;
        let rotary = layer_integer(index, "stablelm.rope.dimension_count", i, count, None)?;
        let ffn = layer_integer(index, "stablelm.feed_forward_length", i, count, None)?;
        let fnorm = format!("{stem}.ffn_norm.weight");
        let fbias = format!("{stem}.ffn_norm.bias");
        let has_norm = tensors.contains_key(&fnorm);
        let has_bias = tensors.contains_key(&fbias);
        if has_bias && !has_norm {
            return Err(bad(
                &stem,
                "FFN LayerNorm bias has no original scale; preserve its actual scale, or omit both for shared-normalized parallel residual",
            ));
        }
        if parallel.is_some_and(|v| v == has_norm) {
            return Err(bad(
                "stablelm.use_parallel_residual",
                "boolean conflicts with original per-layer FFN norm topology; do not override or invent a normalization",
            ));
        }
        let qn = format!("{stem}.attn_q_norm.weight");
        let kn = format!("{stem}.attn_k_norm.weight");
        let query_key_norm = match (tensors.contains_key(&qn), tensors.contains_key(&kn)) {
            (false, false) => QueryKeyNorm::None,
            (true, true) => QueryKeyNorm::PerHeadLayer {
                query: qn,
                key: kn,
                epsilon,
            },
            _ => {
                return Err(bad(
                    &stem,
                    "this profile requires both original per-head Q/K LayerNorm scales or neither; asymmetric Q/K normalization needs an explicit independent contract",
                ));
            }
        };
        layers.push(DenseLayerDefinition {
            residual: if has_norm {
                ResidualKind::Sequential
            } else {
                ResidualKind::ParallelSharedNorm
            },
            attention_window: None,
            query_heads: heads,
            kv_heads: kh,
            rotary_width: Some(rotary),
            declared_key_width: Some(kw),
            declared_value_width: Some(vw),
            declared_feed_forward: Some(ffn),
            weights: DenseLayerWeights {
                attention_post_norm: None,
                feed_forward_post_norm: None,
                query_key_norm,
                attention_norm: format!("{stem}.attn_norm.weight"),
                attention_norm_bias: Some(format!("{stem}.attn_norm.bias")),
                qkv: qkv(&tensors, &stem, [hidden, kh * d, kh * d])?,
                attention_output: projection(&tensors, &format!("{stem}.attn_output")),
                feed_forward_norm: has_norm.then_some(fnorm),
                feed_forward_norm_bias: has_bias.then_some(fbias),
                feed_forward: FeedForwardWeights::Gated {
                    gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                    up: projection(&tensors, &format!("{stem}.ffn_up")),
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                },
            },
        });
    }
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: scalar(index, "stablelm.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("stablelm.vocab_size")
                .map(|v| integer(*v, "stablelm.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "stablelm.rope.freq_base", Some(10000.))?,
                scale: super::linear_rope::scale(index, "stablelm")? as f32,
                layout: RotaryLayout::SplitHalves,
                factors: None,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: "output_norm.weight".into(),
                output_norm_bias: Some("output_norm.bias".into()),
                output: projection(&tensors, "output"),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
