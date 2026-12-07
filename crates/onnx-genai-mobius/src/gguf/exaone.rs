//! Canonical EXAONE pre-RMS decoder with full split-half rotary and original optional static factors.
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
        "EXAONE GGUF {field:?}: {why}; provide the matching original EXAONE contract or implement the declared extension"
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
                "actual tensors {}, max_tensors {}; raise the coarse construction bound for the intended original source",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("exaone.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                &format!(
                    "actual value {:?} has no semantic consumer in this original EXAONE profile; implement the extension instead of assuming EXAONE4/MoE semantics",
                    index.metadata.get(*field)
                ),
            ));
        }
    }
    if !matches!(
        index.metadata.get("exaone.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "exaone.attention.causal",
            &format!(
                "actual causal fact {:?}; requires true causal attention",
                index.metadata.get("exaone.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "exaone.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "exaone.block_count",
            &format!(
                "actual block_count {count}, max_layers {}; require positive count within coarse bound before allocation",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "exaone.embedding_length")?;
    let epsilon = super::dense::rms_epsilon(index, "exaone")?;
    let rotary_scale = super::linear_rope::scale(index, "exaone")? as f32;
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
        if name.ends_with(".bias")
            && ![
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
                "this original EXAONE profile has no affine bias outside optional QKV projections; normalization, FFN and output-head biases have no original source contract",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        if tensors.contains_key(&format!("{stem}.attn_qkv.weight"))
            && ["q", "k", "v"]
                .iter()
                .any(|kind| tensors.contains_key(&format!("{stem}.attn_{kind}.bias")))
        {
            return Err(bad(
                &stem,
                "fused QKV coefficients with separate biases are outside this covered source profile; provide matching full fused bias or complete separate coefficients",
            ));
        }
        let heads = layer_integer(index, "exaone.attention.head_count", l, count, None)?;
        let kh = layer_integer(
            index,
            "exaone.attention.head_count_kv",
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
                "exaone.attention.head_count/head_count_kv",
                &format!(
                    "layer {l}: hidden {hidden}, query heads {heads}, KV heads {kh}; require positive original axes with hidden divisible by Q and Q divisible by KV"
                ),
            ));
        }
        let width = hidden / heads;
        let key = layer_integer(index, "exaone.attention.key_length", l, count, Some(width))?;
        let value = layer_integer(
            index,
            "exaone.attention.value_length",
            l,
            count,
            Some(width),
        )?;
        // The pinned EXAONE graph requires complete head rotation and keeps
        // canonical source Q/K rows unchanged (NeoX split halves).
        let rotary = layer_integer(index, "exaone.rope.dimension_count", l, count, Some(width))?;
        if key != width || value != width || rotary != width || !width.is_multiple_of(2) {
            return Err(bad(
                "exaone.attention/rope dimensions",
                &format!(
                    "layer {l}: key {key}, value {value}, rotary {rotary}, head width {width}; pinned original EXAONE requires equal widths and full even rotary extent; partial/unequal variants need a separate policy"
                ),
            ));
        }
        let kw = kh.checked_mul(width).ok_or_else(|| {
            bad(
                "exaone KV projection",
                "actual KV width overflows host dimensions",
            )
        })?;
        let ff = layer_integer(index, "exaone.feed_forward_length", l, count, None)?;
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
                    bias: None,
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
            normalization: NormalizationKind::Rms,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: Activation::Silu,
            hidden,
            max_sequence_length: scalar(index, "exaone.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("exaone.vocab_size")
                .map(|v| integer(*v, "exaone.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "exaone.rope.freq_base", Some(10000.))?,
                scale: rotary_scale,
                layout: RotaryLayout::SplitHalves,
                factors: if tensors.contains_key("rope_freqs.weight") {
                    crate::models::dense::RotaryFactors::Static {
                        source: "rope_freqs.weight".into(),
                    }
                } else {
                    crate::models::dense::RotaryFactors::None
                },
                cos_sin_scale: 1.,
            },
            attention_scale: None,
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
                    scale: "output_norm.weight".into(),
                    bias: None,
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
