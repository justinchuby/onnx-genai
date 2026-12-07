//! Original JAIS-2: affine pre-LayerNorm, plain ReLU-squared FFN and canonical full split-half rotary.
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
        "JAIS-2 GGUF {field:?}: {why}; provide the matching original JAIS-2 contract or implement the declared extension"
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
                "actual tensors {}, max_tensors {}; raise the coarse construction bound for the intended original source",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("jais2.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                &format!(
                    "actual value {:?} has no semantic consumer in this original JAIS-2 profile; implement the extension instead of assuming other model semantics",
                    index.metadata.get(*field)
                ),
            ));
        }
    }
    if !matches!(
        index.metadata.get("jais2.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "jais2.attention.causal",
            &format!(
                "actual causal fact {:?}; requires true causal attention",
                index.metadata.get("jais2.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "jais2.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "jais2.block_count",
            &format!(
                "actual block_count {count}, max_layers {}; require positive count within coarse bound before allocation",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "jais2.embedding_length")?;
    for field in [
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
        "feed_forward_length",
    ] {
        let key = format!("jais2.{field}");
        if let Some(value) = index.metadata.get(key.as_str()) {
            integer(*value, &key)?;
        }
    }
    let epsilon = number(index, "jais2.attention.layer_norm_epsilon", None)? as f32;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(bad(
            "jais2.attention.layer_norm_epsilon",
            &format!(
                "actual Float32 epsilon {epsilon:?}; require finite positive LayerNorm epsilon"
            ),
        ));
    }
    let rotary_scale = super::linear_rope::scale(index, "jais2")? as f32;
    if !rotary_scale.is_finite() || rotary_scale <= 0. {
        return Err(bad(
            "rope scaling",
            &format!(
                "resolved Float32 scale {rotary_scale:?}; supply finite positive representable conventional scaling"
            ),
        ));
    }
    let tensors = bindings(index);
    // An explicit head preserves the complete original token domain.
    // An absent head intentionally reads the same original token table.
    let embedding = tensors.get("token_embd.weight").ok_or_else(|| {
        bad(
            "token_embd.weight",
            "required original token table is missing",
        )
    })?;
    let output_key = if tensors.contains_key("output.weight") {
        "output"
    } else {
        "token_embd"
    };
    let output = &tensors[&format!("{output_key}.weight")];
    if embedding.logical_shape.len() != 2
        || embedding.logical_shape[1] != hidden
        || output.logical_shape != embedding.logical_shape
    {
        return Err(bad(
            "output/token table",
            &format!(
                "actual token shape {:?}, output shape {:?}, hidden {hidden}; require complete matching vocabulary/hidden axes; absent output explicitly ties the original token table",
                embedding.logical_shape, output.logical_shape
            ),
        ));
    }
    for name in tensors.keys() {
        if name.contains(".ffn_gate")
            || name.contains("exps")
            || name.contains(".attn_q_norm.")
            || name.contains(".attn_k_norm.")
        {
            return Err(bad(
                name,
                "this source declares no gated/expert FFN or query/key normalization; preserve the original plain up/down JAIS-2 roles",
            ));
        }
        if name.ends_with(".bias")
            && ![
                ".attn_q.bias",
                ".attn_k.bias",
                ".attn_v.bias",
                ".attn_qkv.bias",
                ".attn_norm.bias",
                ".ffn_norm.bias",
                "output_norm.bias",
                ".attn_output.bias",
                ".ffn_up.bias",
                ".ffn_down.bias",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
        {
            return Err(bad(
                name,
                "this original JAIS-2 profile permits required affine norms/output/FFN biases and optional QKV biases; an output-head bias has no original source contract",
            ));
        }
    }
    for role in ["output_norm.weight", "output_norm.bias"] {
        if !tensors.contains_key(role) {
            return Err(bad(
                role,
                "required original affine output LayerNorm parameter is missing",
            ));
        }
    }
    if tensors.contains_key("rope_freqs.weight") {
        return Err(bad(
            "rope_freqs.weight",
            "the pinned JAIS-2 source loads no original static factor tensor; implement its declared extension separately",
        ));
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        for role in [
            "attn_norm.weight",
            "attn_norm.bias",
            "ffn_norm.weight",
            "ffn_norm.bias",
            "attn_output.bias",
            "ffn_up.bias",
            "ffn_down.bias",
        ] {
            let name = format!("{stem}.{role}");
            if !tensors.contains_key(&name) {
                return Err(bad(
                    &name,
                    "required original affine parameter is missing; restore its scale/bias source",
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
                "fused QKV weights with separate biases are outside this validated source scope; use a matched fused bias or complete separate projections",
            ));
        }
        let heads = layer_integer(index, "jais2.attention.head_count", l, count, None)?;
        let kh = layer_integer(
            index,
            "jais2.attention.head_count_kv",
            l,
            count,
            Some(heads),
        )?;
        if hidden == 0 || heads == 0 || kh == 0 || !heads.is_multiple_of(kh) {
            return Err(bad(
                "jais2.attention.head_count/head_count_kv",
                &format!(
                    "layer {l}: hidden {hidden}, query heads {heads}, KV heads {kh}; require positive original axes and Q divisible by KV"
                ),
            ));
        }
        let default_width = hidden / heads;
        let key = layer_integer(
            index,
            "jais2.attention.key_length",
            l,
            count,
            Some(default_width),
        )?;
        let value = layer_integer(
            index,
            "jais2.attention.value_length",
            l,
            count,
            Some(default_width),
        )?;
        // The pinned JAIS-2 graph requires complete head rotation and keeps
        // canonical GGUF Q/K rows unchanged (split halves).
        let rotary = layer_integer(index, "jais2.rope.dimension_count", l, count, Some(key))?;
        let width = key;
        if width == 0 || value != width || rotary != width || !width.is_multiple_of(2) {
            return Err(bad(
                "jais2.attention/rope dimensions",
                &format!(
                    "layer {l}: key {key}, value {value}, rotary {rotary}, head width {width}; pinned original JAIS-2 requires equal widths and full even rotary extent; partial/unequal variants need a separate policy"
                ),
            ));
        }
        let qw = heads.checked_mul(width).ok_or_else(|| {
            bad(
                "jais2 Q projection",
                &format!("query heads {heads} times head width {width} overflows host dimensions"),
            )
        })?;
        let kw = kh.checked_mul(width).ok_or_else(|| {
            bad(
                "jais2 KV projection",
                &format!("KV heads {kh} times head width {width} overflows host dimensions"),
            )
        })?;
        let ff = layer_integer(index, "jais2.feed_forward_length", l, count, None)?;
        if ff == 0 {
            return Err(bad(
                "jais2.feed_forward_length",
                &format!(
                    "layer {l}: actual intermediate width {ff}; require positive original up/down extent"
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
                    qkv: super::projection::qkv(&tensors, &stem, [qw, kw, kw])?,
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
                weights: Box::new(FeedForwardWeights::Plain {
                    up: projection(&tensors, &format!("{stem}.ffn_up")),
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
            activation: Activation::ReluSquared,
            hidden,
            max_sequence_length: scalar(index, "jais2.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("jais2.vocab_size")
                .map(|v| integer(*v, "jais2.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "jais2.rope.freq_base", Some(10000.))?,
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
                output: projection(&tensors, output_key),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
