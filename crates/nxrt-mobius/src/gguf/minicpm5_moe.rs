//! MiniCPM5 MoE text GGUF: gated causal attention, dense prefix and routed SwiGLU.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, scalar},
};
use crate::{
    MobiusError, Result,
    component::LinearWeights,
    models::{
        dense::{FeedForwardWeights, GateUpWeights, RotaryLayout},
        sequential_hybrid::{
            AttentionDefinition, AttentionProjection, DecoderSources, ExpertProjection, FfnSources,
            HeadNormalization, LayerSources, MixerSources, RoutedDefinition, SequentialHybrid,
            SharedSources,
        },
    },
    nn::{Activation, RouterScore, Routing, SelectedNormalization},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};

const ARCH: &str = "minicpm5_moe";
const FACTS: &[&str] = &[
    "block_count",
    "embedding_length",
    "context_length",
    "vocab_size",
    "feed_forward_length",
    "leading_dense_block_count",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.causal",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_count",
    "expert_weights_norm",
    "expert_weights_scale",
    "expert_gating_func",
];

fn bad(field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "MiniCPM5 MoE GGUF {field:?}: {why}; provide a matching original MiniCPM5 MoE text checkpoint"
    ))
}

fn weight(stem: &str) -> LinearWeights {
    LinearWeights {
        weight: format!("{stem}.weight"),
        bias: None,
    }
}

pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<SequentialHybrid> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            "expected a decoder, not an adapter or projector",
        ));
    }
    if options.cache_dtype != DataType::Float32 {
        return Err(bad(
            "cache_dtype",
            "select Float32 for the sequential decoder's KV state",
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("minicpm5_moe.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                "no semantic consumer in this causal text profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("minicpm5_moe.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad("attention.causal", "expected causal attention"));
    }
    let count = scalar(index, "minicpm5_moe.block_count")?;
    if count == 0 || count > options.max_layers || index.tensors.len() > options.max_tensors {
        return Err(bad(
            "construction bounds",
            "positive block count and tensor inventory must fit max_layers/max_tensors; raise the bound for the intended checkpoint",
        ));
    }
    let hidden = scalar(index, "minicpm5_moe.embedding_length")?;
    let dense_count = scalar(index, "minicpm5_moe.leading_dense_block_count")?;
    if dense_count >= count {
        return Err(bad(
            "leading_dense_block_count",
            "dense prefix must leave at least one routed layer",
        ));
    }
    let experts = scalar(index, "minicpm5_moe.expert_count")?;
    let selected = scalar(index, "minicpm5_moe.expert_used_count")?;
    if selected == 0 || selected > experts {
        return Err(bad(
            "expert_used_count",
            format!("expected 1..={experts}, got {selected}"),
        ));
    }
    let shared_count = scalar(index, "minicpm5_moe.expert_shared_count")?;
    let score = match index
        .metadata
        .get("minicpm5_moe.expert_gating_func")
        .map(|v| integer(*v, "minicpm5_moe.expert_gating_func"))
        .transpose()?
    {
        None | Some(0 | 2) => RouterScore::Sigmoid,
        Some(1) => RouterScore::Softmax,
        Some(n) => {
            return Err(bad(
                "expert_gating_func",
                format!(
                    "unsupported score mode {n}; expected sigmoid (2 or source default 0) or full softmax (1)"
                ),
            ));
        }
    };
    let normalization = match index.metadata.get("minicpm5_moe.expert_weights_norm") {
        Some(M::Bool(false)) => SelectedNormalization::None,
        Some(M::Bool(true)) => SelectedNormalization::Sum {
            floor: 6.103_515_6e-5,
        },
        _ => {
            return Err(bad(
                "expert_weights_norm",
                "expected an explicit GGUF boolean",
            ));
        }
    };
    let declared_scale = number(index, "minicpm5_moe.expert_weights_scale", None)?;
    let output_scale = if declared_scale == 0. {
        1.
    } else {
        declared_scale as f32
    };
    if !output_scale.is_finite() || output_scale <= 0. {
        return Err(bad(
            "expert_weights_scale",
            "expected a finite positive F32 scale or the source's zero sentinel for unit scaling",
        ));
    }
    let base = number(index, "minicpm5_moe.rope.freq_base", Some(10000.))?;
    let scale = super::linear_rope::scale(index, ARCH)? as f32;
    let tensors = bindings(index);
    let output = if let Some(output) = tensors.get("output.weight") {
        if let Some(embedding) = tensors.get("token_embd.weight")
            && output.logical_shape != embedding.logical_shape
        {
            return Err(bad(
                "output.weight",
                format!(
                    "expected the original embedding's [vocabulary, hidden] axes {:?}, got {:?}",
                    embedding.logical_shape, output.logical_shape
                ),
            ));
        }
        weight("output")
    } else {
        weight("token_embd")
    };
    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let layer_fact = |key, default| layer_integer(index, key, i, count, default);
        let heads = layer_fact("minicpm5_moe.attention.head_count", None)?;
        let kv_heads = layer_fact("minicpm5_moe.attention.head_count_kv", Some(heads))?;
        if hidden == 0 || heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(bad(
                &stem,
                "expected positive embedding/query/KV dimensions and query heads divisible by KV heads",
            ));
        }
        let default_width = hidden.is_multiple_of(heads).then_some(hidden / heads);
        let head_width = layer_fact("minicpm5_moe.attention.key_length", default_width)?;
        let value_width = layer_fact("minicpm5_moe.attention.value_length", default_width)?;
        let rotary_width = layer_fact("minicpm5_moe.rope.dimension_count", Some(head_width))?;
        if head_width != value_width || rotary_width != head_width {
            return Err(bad(
                &stem,
                "expected equal key/value head widths and full-head RoPE",
            ));
        }
        let projection_width = |heads: usize| {
            heads
                .checked_mul(head_width)
                .filter(|&w| w > 0 && i64::try_from(w).is_ok())
                .ok_or_else(|| {
                    bad(
                        &stem,
                        "projected attention rows must be positive and fit INT64",
                    )
                })
        };
        let q = projection_width(heads)?;
        let k = projection_width(kv_heads)?;
        let mixer = MixerSources::Attention {
            definition: AttentionDefinition {
                projection: AttentionProjection::Qkv(super::projection::qkv(
                    &tensors,
                    &stem,
                    [q, k, k],
                )?),
                head_norm: HeadNormalization::None,
                output: weight(&format!("{stem}.attn_output")),
                query_heads: heads,
                kv_heads,
                head_width,
                rotary_width,
                rotary_base: base,
                rotary_scale: scale,
                rotary_layout: RotaryLayout::SplitHalves,
            },
            output_gate: Some(weight(&format!("{stem}.attn_gate"))),
            extras: crate::models::sequential_hybrid::AttentionExtras::default(),
        };
        let (ffn, width) = if i < dense_count {
            let width = layer_fact("minicpm5_moe.feed_forward_length", None)?;
            (
                FfnSources::Dense(FeedForwardWeights::Gated {
                    gate_up: GateUpWeights::Separate {
                        gate: weight(&format!("{stem}.ffn_gate")),
                        up: weight(&format!("{stem}.ffn_up")),
                    },
                    down: weight(&format!("{stem}.ffn_down")),
                }),
                width,
            )
        } else {
            let width = layer_fact("minicpm5_moe.expert_feed_forward_length", None)?;
            let shared = if shared_count == 0 {
                None
            } else {
                let declared_width = width.checked_mul(shared_count).ok_or_else(|| {
                    bad(
                        "expert_shared_count",
                        format!("{stem} shared FFN width overflows"),
                    )
                })?;
                Some(Box::new(SharedSources {
                    gate: weight(&format!("{stem}.ffn_gate_shexp")),
                    up: weight(&format!("{stem}.ffn_up_shexp")),
                    down: weight(&format!("{stem}.ffn_down_shexp")),
                    scalar_gate: None,
                    declared_width: Some(declared_width),
                }))
            };
            (
                FfnSources::Routed {
                    routed: RoutedDefinition {
                        router: weight(&format!("{stem}.ffn_gate_inp")),
                        gate_up: ExpertProjection::Separate {
                            gate: format!("{stem}.ffn_gate_exps.weight"),
                            up: format!("{stem}.ffn_up_exps.weight"),
                        },
                        down: format!("{stem}.ffn_down_exps.weight"),
                        experts,
                        routing: Routing {
                            selected,
                            normalization,
                            output_scale,
                        },
                    },
                    score,
                    selection_bias: Some(format!("{stem}.exp_probs_b.bias")),
                    shared,
                },
                width,
            )
        };
        layers.push(LayerSources {
            mixer_norm: Some(format!("{stem}.attn_norm.weight")),
            mixer_post_norm: None,
            ffn_norm: Some(format!("{stem}.ffn_norm.weight")),
            ffn_post_norm: None,
            mixer: Some(mixer),
            ffn: Some(ffn),
            declared_ffn: Some(width),
        });
    }
    SequentialHybrid::resolve_sources(
        DecoderSources {
            hidden,
            context: scalar(index, "minicpm5_moe.context_length")?,
            input_vocab: index
                .metadata
                .get("minicpm5_moe.vocab_size")
                .map(|v| integer(*v, "minicpm5_moe.vocab_size"))
                .transpose()?,
            epsilon: number(index, "minicpm5_moe.attention.layer_norm_rms_epsilon", None)? as f32,
            activation: Activation::Silu,
            embedding: "token_embd.weight".into(),
            output_norm: "output_norm.weight".into(),
            output,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            final_softcap: None,
            tensors,
        },
        layers,
        options.max_layers,
        options.max_tensors,
        options.max_inline_bytes,
    )
}
