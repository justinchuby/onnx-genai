//! Original command-r: shared affine LayerNorm, source Q/K head norms and tied logits.
use super::{
    BuildOptions,
    dense::{bindings, integer, number, projection, scalar},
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
        "command-r GGUF {field:?}: {why}; provide the complete matching original command-r source or implement the declared extension"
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
    "logit_scale",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
];
fn logit_gain(index: &GgufIndex<'_>) -> Result<f32> {
    let key = "command-r.logit_scale";
    let Some(value) = index.metadata.get(key) else {
        return Ok(1.);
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
                "actual numeric {v:?} converts to nonfinite Float32 {converted:?}; use a finite representable logit multiplier"
            ),
        ));
    }
    Ok(if converted == 0. { 1. } else { converted })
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
        if let Some(s) = field.strip_prefix("command-r.")
            && !FACTS.contains(&s)
        {
            return Err(bad(
                field,
                "declared architectural fact has no consumer in the initial full-attention profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("command-r.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "command-r.attention.causal",
            &format!(
                "actual {:?} must declare causal attention",
                index.metadata.get("command-r.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "command-r.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "command-r.block_count",
            &format!(
                "actual {count} must be positive and <= max_layers {}",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "command-r.embedding_length")?;
    let context = scalar(index, "command-r.context_length")?;
    let eps = number(index, "command-r.attention.layer_norm_epsilon", None)? as f32;
    let tensors = bindings(index);
    let gain = logit_gain(index)?;
    for name in tensors.keys() {
        let allowed_bias = [
            ".attn_q.bias",
            ".attn_k.bias",
            ".attn_v.bias",
            ".attn_qkv.bias",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix));
        if name == "output.weight"
            || name.ends_with(".bias") && !allowed_bias
            || name.contains("ffn_norm")
            || name.contains("post_attention_norm")
            || name.contains("post_ffw_norm")
        {
            return Err(bad(
                name,
                "original shared-normalized command-r ties its head and has no normalization/output/FFN beta or separate FFN/post norm; remove unsupported roles only by re-exporting the matching original source",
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
    let output = "token_embd";
    let q = scalar(index, "command-r.attention.head_count")?;
    let kv = index
        .metadata
        .get("command-r.attention.head_count_kv")
        .map(|v| integer(*v, "command-r.attention.head_count_kv"))
        .transpose()?
        .unwrap_or(q);
    if hidden == 0 || q == 0 || kv == 0 || !hidden.is_multiple_of(q) || !q.is_multiple_of(kv) {
        return Err(bad(
            "command-r.attention.head_count/head_count_kv",
            &format!(
                "actual hidden={hidden}, query={q}, KV={kv} must be positive and divide projection axes"
            ),
        ));
    }
    let d = hidden / q;
    let key = index
        .metadata
        .get("command-r.attention.key_length")
        .map(|v| integer(*v, "command-r.attention.key_length"))
        .transpose()?
        .unwrap_or(d);
    let value = index
        .metadata
        .get("command-r.attention.value_length")
        .map(|v| integer(*v, "command-r.attention.value_length"))
        .transpose()?
        .unwrap_or(d);
    let r = index
        .metadata
        .get("command-r.rope.dimension_count")
        .map(|v| integer(*v, "command-r.rope.dimension_count"))
        .transpose()?
        .unwrap_or(d);
    if d == 0 || key != d || value != d || r == 0 || r > d || !r.is_multiple_of(2) {
        return Err(bad(
            "command-r.attention/rope dimensions",
            &format!(
                "actual key={key},value={value},rotary={r},head width={d} require equal positive key/value widths and a positive even rotary prefix <= head width"
            ),
        ));
    }
    let kw=kv.checked_mul(d).ok_or_else(||bad("command-r.attention.head_count_kv/key_length",&format!("actual KV={kv} times head width={d} overflows; correct the original projection dimensions")))?;
    let ff = scalar(index, "command-r.feed_forward_length")?;
    let mut pair_policy = None;
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let qname = format!("{stem}.attn_q_norm.weight");
        let kname = format!("{stem}.attn_k_norm.weight");
        let present = (tensors.contains_key(&qname), tensors.contains_key(&kname));
        if present.0 != present.1 {
            return Err(bad(
                &stem,
                &format!(
                    "layer {l}: incomplete Q/K norm pair: {qname} present={}, {kname} present={}; provide both original two-dimensional scales or neither",
                    present.0, present.1
                ),
            ));
        }
        let paired = present.0;
        if let Some(old) = pair_policy
            && old != paired
        {
            return Err(bad(
                &stem,
                &format!(
                    "layer {l}: mixed Q/K pair presence {paired}, prior layers {old}; all original layers must consistently provide complete pairs or omit both"
                ),
            ));
        }
        pair_policy = Some(paired);
        if paired {
            for (name, expected) in [(&qname, vec![q, d]), (&kname, vec![kv, d])] {
                let actual = &tensors[name].logical_shape;
                if actual != &expected {
                    return Err(bad(
                        name,
                        &format!(
                            "layer {l}: actual Q/K norm shape {actual:?} must be original per-head axes {expected:?}"
                        ),
                    ));
                }
            }
        }
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::ParallelSharedNorm,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.attn_norm.weight"),
                        bias: None,
                    }),
                    post_norm: None,
                    qkv: super::projection::qkv(&tensors, &stem, [hidden, kw, kw])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: if paired {
                        QueryKeyNorm::PerHeadLayer {
                            query: Some(qname),
                            key: Some(kname),
                            epsilon: eps,
                        }
                    } else {
                        QueryKeyNorm::None
                    },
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
                norm: None,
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
            logits_gain: gain,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: context,
            declared_input_vocab: index
                .metadata
                .get("command-r.vocab_size")
                .map(|v| integer(*v, "command-r.vocab_size"))
                .transpose()?,
            epsilon: eps,
            position: PositionEncoding::Rotary {
                base: number(index, "command-r.rope.freq_base", Some(10000.))?,
                scale: super::linear_rope::scale(index, "command-r")? as f32,
                layout: RotaryLayout::AdjacentPairs,
                factors: dense::RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: None,
                },
                output: projection(&tensors, output),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
