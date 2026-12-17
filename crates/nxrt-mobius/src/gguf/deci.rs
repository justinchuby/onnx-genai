//! Original DECI schedules lowered once into shared typed optional Dense stages.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    component::LinearWeights,
    models::dense::{
        self, AttentionDefinition, CausalAttentionDefinition, DenseDefinition,
        DenseLayerDefinition, DenseWeights, FeedForwardWeights, FinishDefinition, GateUpWeights,
        NormalizationKind, NormalizationWeights, PositionEncoding, QueryKeyNorm, ResidualKind,
        ResolvedDenseModel, RotaryFactors, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeSet;
fn bad(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "DECI original GGUF {field:?}: {detail}; provide the matching original stage contract or implement the declared extension"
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
    "attention.scale",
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
            format!(
                "actual {:?}; require original decoder model",
                index.metadata.get("general.type")
            ),
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensor inventory",
            format!(
                "actual {}, max_tensors {}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for (key, value) in &index.metadata {
        if let Some(suffix) = key.strip_prefix("deci.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                format!(
                    "actual {value:?} has no initial profile consumer (static/context-selected factors and other extensions are not admitted)"
                ),
            ));
        }
    }
    if !matches!(
        index.metadata.get("deci.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "deci.attention.causal",
            format!(
                "actual {:?}; require causal=true",
                index.metadata.get("deci.attention.causal")
            ),
        ));
    }
    let count = scalar(index, "deci.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "deci.block_count",
            format!(
                "actual {count}, max_layers {}; require positive bounded original count",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, "deci.embedding_length")?;
    let first_heads = layer_integer(index, "deci.attention.head_count", 0, count, None)?;
    if hidden == 0 || first_heads == 0 {
        return Err(bad(
            "deci.embedding_length/attention.head_count[0]",
            format!(
                "hidden {hidden}, first query heads {first_heads}; pinned original global K/V/rotary width admission requires positive first head count; do not infer by scanning later layers"
            ),
        ));
    }
    let default_width = hidden / first_heads;
    let width = index
        .metadata
        .get("deci.attention.key_length")
        .map(|v| integer(*v, "deci.attention.key_length"))
        .transpose()?
        .unwrap_or(default_width);
    let value = index
        .metadata
        .get("deci.attention.value_length")
        .map(|v| integer(*v, "deci.attention.value_length"))
        .transpose()?
        .unwrap_or(default_width);
    let rotary = index
        .metadata
        .get("deci.rope.dimension_count")
        .map(|v| integer(*v, "deci.rope.dimension_count"))
        .transpose()?
        .unwrap_or(width);
    if width == 0 || width != value || rotary != width || !width.is_multiple_of(2) {
        return Err(bad(
            "global attention/rotary geometry",
            format!(
                "key {width}, value {value}, rotary {rotary}, hidden {hidden}, first heads {first_heads}; require equal positive full even K/V/rotary widths"
            ),
        ));
    }
    let epsilon = number(index, "deci.attention.layer_norm_rms_epsilon", None)? as f32;
    let base = number(index, "deci.rope.freq_base", Some(10000.))?;
    let scale = super::linear_rope::scale(index, "deci")? as f32;
    if !epsilon.is_finite()
        || epsilon <= 0.
        || !base.is_finite()
        || base <= 0.
        || !scale.is_finite()
        || scale <= 0.
    {
        return Err(bad(
            "RMS/rotary scalars",
            format!(
                "epsilon {epsilon:?}, base {base:?}, frequency divisor {scale:?}; require finite positive values"
            ),
        ));
    }
    let raw_attention = number(index, "deci.attention.scale", Some(0.))? as f32;
    if !raw_attention.is_finite() {
        return Err(bad(
            "deci.attention.scale",
            format!("actual Float32 {raw_attention:?}; require finite score coefficient"),
        ));
    }
    let tensors = bindings(index);
    let mut expected = BTreeSet::new();
    let mut require_shape = |name: String, shape: Vec<usize>| -> Result<()> {
        let actual = tensors.get(&name).ok_or_else(|| {
            bad(
                &name,
                format!("required original shape {shape:?} is missing"),
            )
        })?;
        if actual.logical_shape != shape {
            return Err(bad(
                &name,
                format!(
                    "actual logical shape {:?}, expected {shape:?}",
                    actual.logical_shape
                ),
            ));
        }
        expected.insert(name);
        Ok(())
    };
    let embedding = tensors
        .get("token_embd.weight")
        .ok_or_else(|| bad("token_embd.weight", "required original token table missing"))?;
    if embedding.logical_shape.len() != 2
        || embedding.logical_shape[0] == 0
        || embedding.logical_shape[1] != hidden
    {
        return Err(bad(
            "token_embd.weight",
            format!(
                "actual {:?}, require [positive vocab,{hidden}]",
                embedding.logical_shape
            ),
        ));
    }
    let vocab = embedding.logical_shape[0];
    if let Some(value) = index.metadata.get("deci.vocab_size") {
        let declared = integer(*value, "deci.vocab_size")?;
        if declared != vocab {
            return Err(bad(
                "deci.vocab_size",
                format!(
                    "declared {declared}, actual original token/head rows {vocab}; require complete same vocabulary"
                ),
            ));
        }
    }

    require_shape("token_embd.weight".into(), vec![vocab, hidden])?;
    require_shape("output_norm.weight".into(), vec![hidden])?;
    let output = if tensors.contains_key("output.weight") {
        require_shape("output.weight".into(), vec![vocab, hidden])?;
        "output"
    } else {
        "token_embd"
    };
    let norm = |name: String| {
        Some(NormalizationWeights::Affine {
            scale: name,
            bias: None,
        })
    };
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("blk.{layer}");
        let heads = layer_integer(index, "deci.attention.head_count", layer, count, None)?;
        let kv = layer_integer(
            index,
            "deci.attention.head_count_kv",
            layer,
            count,
            Some(heads),
        )?;
        let ff = layer_integer(index, "deci.feed_forward_length", layer, count, None)?;
        if heads == 0 && kv > 0 || kv > 0 && !heads.is_multiple_of(kv) {
            return Err(bad(
                &stem,
                format!(
                    "query heads {heads}, KV heads {kv}, FF width {ff}; require Q=KV=0 for absent stage or positive Q divisible by positive KV"
                ),
            ));
        }
        let attention = if heads == 0 {
            AttentionDefinition::Absent
        } else {
            require_shape(format!("{stem}.attn_norm.weight"), vec![hidden])?;
            let norm = norm(format!("{stem}.attn_norm.weight"));
            if kv == 0 {
                if let Some(bias) = tensors.get(&format!("{stem}.attn_output.bias")) {
                    return Err(bad(
                        &format!("{stem}.attn_output.bias"),
                        format!(
                            "actual shape {:?}, layer Q={heads}/KV={kv}/FF={ff}; primary matrix-only branch never consumes this loaded optional bias; this initial profile explicitly refuses inactive bias sources",
                            bias.logical_shape
                        ),
                    ));
                }
                require_shape(format!("{stem}.attn_output.weight"), vec![hidden, hidden])?;
                AttentionDefinition::Projection {
                    norm,
                    projection: LinearWeights {
                        weight: format!("{stem}.attn_output.weight"),
                        bias: None,
                    },
                    post_norm: None,
                }
            } else {
                let qw = heads.checked_mul(width).ok_or_else(|| {
                    bad(&stem, format!("Q={heads} times width {width} overflows"))
                })?;
                let kw = kv
                    .checked_mul(width)
                    .ok_or_else(|| bad(&stem, format!("KV={kv} times width {width} overflows")))?;
                if tensors.contains_key(&format!("{stem}.attn_qkv.weight")) {
                    let total = qw
                        .checked_add(
                            kw.checked_mul(2)
                                .ok_or_else(|| bad(&stem, "twice KV projection overflows"))?,
                        )
                        .ok_or_else(|| bad(&stem, "fused QKV width overflows"))?;
                    require_shape(format!("{stem}.attn_qkv.weight"), vec![total, hidden])?;
                    if tensors.contains_key(&format!("{stem}.attn_qkv.bias")) {
                        require_shape(format!("{stem}.attn_qkv.bias"), vec![total])?;
                    }
                    for (kind, n) in [("q", qw), ("k", kw), ("v", kw)] {
                        if tensors.contains_key(&format!("{stem}.attn_{kind}.bias")) {
                            require_shape(format!("{stem}.attn_{kind}.bias"), vec![n])?;
                        }
                    }
                } else {
                    for (kind, n) in [("q", qw), ("k", kw), ("v", kw)] {
                        require_shape(format!("{stem}.attn_{kind}.weight"), vec![n, hidden])?;
                        if tensors.contains_key(&format!("{stem}.attn_{kind}.bias")) {
                            require_shape(format!("{stem}.attn_{kind}.bias"), vec![n])?;
                        }
                    }
                }
                require_shape(format!("{stem}.attn_output.weight"), vec![hidden, qw])?;
                if tensors.contains_key(&format!("{stem}.attn_output.bias")) {
                    require_shape(format!("{stem}.attn_output.bias"), vec![hidden])?;
                }
                AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                    qkv_clip: None,
                    norm,
                    post_norm: None,
                    qkv: super::projection::qkv(&tensors, &stem, [qw, kw, kw])?,
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads: kv,
                    rotary_width: Some(width),
                    declared_key_width: Some(width),
                    declared_value_width: Some(width),
                }))
            }
        };
        let finish = if ff == 0 {
            FinishDefinition::PreserveInput
        } else {
            require_shape(format!("{stem}.ffn_norm.weight"), vec![hidden])?;
            for (kind, shape) in [
                ("gate", vec![ff, hidden]),
                ("up", vec![ff, hidden]),
                ("down", vec![hidden, ff]),
            ] {
                require_shape(format!("{stem}.ffn_{kind}.weight"), shape.clone())?;
                if tensors.contains_key(&format!("{stem}.ffn_{kind}.bias")) {
                    require_shape(format!("{stem}.ffn_{kind}.bias"), vec![shape[0]])?;
                }
            }
            FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: GateUpWeights::Separate {
                        gate: projection(&tensors, &format!("{stem}.ffn_gate")),
                        up: projection(&tensors, &format!("{stem}.ffn_up")),
                    },
                    down: projection(&tensors, &format!("{stem}.ffn_down")),
                }),
                norm: norm(format!("{stem}.ffn_norm.weight")),
                post_norm: None,
                declared_width: Some(ff),
            }
        };
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention,
            finish,
        });
    }
    for (name, binding) in &tensors {
        if !expected.contains(name) {
            return Err(bad(
                name,
                format!(
                    "actual logical shape {:?} has no consumed role in selected schedule; inactive optional biases and static/LongRoPE factors are outside this initial scope",
                    binding.logical_shape
                ),
            ));
        }
    }
    dense::resolve(
        DenseDefinition {
            normalization: NormalizationKind::Rms,
            activation: Activation::Silu,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            attention_softcap: None,
            final_softcap: None,
            hidden,
            max_sequence_length: scalar(index, "deci.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("deci.vocab_size")
                .map(|v| integer(*v, "deci.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base,
                scale,
                layout: RotaryLayout::AdjacentPairs,
                factors: RotaryFactors::None,
                cos_sin_scale: 1.,
            },
            attention_scale: (raw_attention != 0.).then_some(raw_attention),
            cache_dtype: options.cache_dtype,
            weights: DenseWeights {
                embedding: "token_embd.weight".into(),
                output_norm: crate::models::dense::NormalizationWeights::Affine {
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
