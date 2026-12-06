//! Canonical Qwen2MoE GGUF source: plain attention and unrenormalized shared MoE.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::{
        dense::{QkvWeights, RotaryLayout},
        sequential_hybrid::{
            AttentionDefinition, AttentionProjection, Definition, ExpertProjection, FfnDefinition,
            HeadNormalization, LayerDefinition, MixerDefinition, RoutedDefinition,
            SequentialHybrid,
        },
    },
    nn::{Activation, Routing, SelectedNormalization},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "Qwen2MoE GGUF {field:?}: {why}; re-export the matching original source contract or implement the declared extension"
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
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "expert_weights_scale",
];
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<SequentialHybrid> {
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("qwen2moe"))
    ) {
        return Err(bad(
            "general.architecture",
            "requires canonical qwen2moe, not a model-type alias",
        ));
    }
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(bad(
            "general.type",
            "only original decoder model containers are admitted, not adapters/projectors",
        ));
    }
    for key in index.metadata.keys() {
        if let Some(suffix) = key.strip_prefix("qwen2moe.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                "architectural fact has no semantic consumer in this all-full-attention profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("qwen2moe.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "attention.causal",
            "the original decoder must be causal",
        ));
    }
    if options.cache_dtype != DataType::Float32 {
        return Err(bad(
            "cache_dtype",
            "the current sequential envelope declares F32 KV state; select Float32 instead of silently changing state arithmetic",
        ));
    }
    let count = scalar(index, "qwen2moe.block_count")?;
    if count == 0 || count > options.max_layers || index.tensors.len() > options.max_tensors {
        return Err(bad(
            "construction bounds",
            "positive source block count and complete tensor inventory must fit max_layers/max_tensors",
        ));
    }
    let hidden = scalar(index, "qwen2moe.embedding_length")?;
    let experts = scalar(index, "qwen2moe.expert_count")?;
    let selected = scalar(index, "qwen2moe.expert_used_count")?;
    if experts == 0 || selected == 0 || selected > experts {
        return Err(bad(
            "expert_count/expert_used_count",
            "requires actual positive expert banks and selected in1..=expert_count",
        ));
    }
    let base = number(index, "qwen2moe.rope.freq_base", Some(10000.))?;
    let scale = super::linear_rope::scale(index, "qwen2moe")? as f32;
    let declared_output_scale = number(index, "qwen2moe.expert_weights_scale", Some(1.))?;
    // Pinned build_moe_ffn treats0 as the explicit no-scaling sentinel.
    let output_scale = if declared_output_scale == 0. {
        1.
    } else {
        declared_output_scale as f32
    };
    if !output_scale.is_finite() || output_scale <= 0. {
        return Err(bad(
            "expert_weights_scale",
            "the shared routed module supports finite positive scaling (and source0 means unit scaling), not negative/nonrepresentable weights",
        ));
    }
    let tensors = bindings(index);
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
                "this original profile has affine bias only in QKV; no FFN/output bias may be silently consumed",
            ));
        }
        if name.ends_with(".attn_q_norm.weight") || name.ends_with(".attn_k_norm.weight") {
            return Err(bad(
                name,
                "this source uses no Q/K normalization; it is not the Qwen3 topology",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for layer in 0..count {
        let stem = format!("blk.{layer}");
        let heads = layer_integer(index, "qwen2moe.attention.head_count", layer, count, None)?;
        let kv = layer_integer(
            index,
            "qwen2moe.attention.head_count_kv",
            layer,
            count,
            Some(heads),
        )?;
        if heads == 0 || kv == 0 || hidden == 0 || !heads.is_multiple_of(kv) {
            return Err(bad(
                "attention.head_count/head_count_kv",
                "positive actual query/KV grouping is required",
            ));
        }
        let default_width = if hidden.is_multiple_of(heads) {
            Some(hidden / heads)
        } else {
            None
        };
        let width = layer_integer(
            index,
            "qwen2moe.attention.key_length",
            layer,
            count,
            default_width,
        )?;
        let value_width = layer_integer(
            index,
            "qwen2moe.attention.value_length",
            layer,
            count,
            Some(width),
        )?;
        let rotary = layer_integer(
            index,
            "qwen2moe.rope.dimension_count",
            layer,
            count,
            Some(width),
        )?;
        if width == 0 || value_width != width || rotary != width {
            return Err(bad(
                "attention/rope geometry",
                "this pinned full-RoPE profile requires equal actual positive key/value head widths and full rotary extent; partial/unequal variants need their declared policy",
            ));
        }
        let q = heads
            .checked_mul(width)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| bad("query geometry", "query rows overflow INT64"))?;
        let k = kv
            .checked_mul(width)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| bad("KV geometry", "KV rows overflow INT64"))?;
        let fused = format!("{stem}.attn_qkv");
        let separate = [
            format!("{stem}.attn_q"),
            format!("{stem}.attn_k"),
            format!("{stem}.attn_v"),
        ];
        let qkv = if tensors.contains_key(&format!("{fused}.weight")) {
            if separate
                .iter()
                .any(|name| tensors.contains_key(&format!("{name}.weight")))
            {
                return Err(bad(
                    &stem,
                    "fused/separate original QKV overlap is ambiguous",
                ));
            }
            let projection = projection(&tensors, &fused);
            let names = separate.each_ref().map(|name| format!("{name}.bias"));
            let present = names
                .iter()
                .filter(|name| tensors.contains_key(*name))
                .count();
            let output_biases = match (projection.bias.is_some(), present) {
                (false, 0) | (true, 0) => None,
                (false, 3) => Some(names),
                _ => {
                    return Err(bad(
                        &stem,
                        "partial or overlapping original fused/separate QKV biases are not one complete affine layout",
                    ));
                }
            };
            QkvWeights::Fused {
                projection,
                widths: [q, k, k],
                output_biases,
            }
        } else {
            let present = separate
                .iter()
                .filter(|name| tensors.contains_key(&format!("{name}.bias")))
                .count();
            if !matches!(present, 0 | 3) {
                return Err(bad(
                    &stem,
                    "the declared HF/CPP cohort uses uniform QKV bias presence; partial bias layouts need an explicit independent profile",
                ));
            }
            QkvWeights::Separate {
                query: projection(&tensors, &separate[0]),
                key: projection(&tensors, &separate[1]),
                value: projection(&tensors, &separate[2]),
            }
        };
        let ordinary = if index.metadata.contains_key("qwen2moe.feed_forward_length") {
            layer_integer(index, "qwen2moe.feed_forward_length", layer, count, None)?
        } else {
            0
        };
        let explicit = if index
            .metadata
            .contains_key("qwen2moe.expert_feed_forward_length")
        {
            layer_integer(
                index,
                "qwen2moe.expert_feed_forward_length",
                layer,
                count,
                None,
            )?
        } else {
            0
        };
        let intermediate = if explicit > 0 {
            explicit
        } else {
            if ordinary == 0 || !ordinary.is_multiple_of(selected) {
                return Err(bad(
                    "feed_forward_length/expert_feed_forward_length",
                    "expert width requires an explicit positive value or exactly divisible original ordinary/selected fallback",
                ));
            }
            ordinary / selected
        };
        let explicit_shared = if index
            .metadata
            .contains_key("qwen2moe.expert_shared_feed_forward_length")
        {
            layer_integer(
                index,
                "qwen2moe.expert_shared_feed_forward_length",
                layer,
                count,
                None,
            )?
        } else {
            0
        };
        let shared = if explicit_shared > 0 {
            explicit_shared
        } else {
            ordinary
        };
        if shared == 0 {
            return Err(bad(
                "expert_shared_feed_forward_length",
                "shared width needs an explicit positive value or actual ordinary FFN fallback",
            ));
        }
        let combined = format!("{stem}.ffn_gate_up_exps.weight");
        let gate = format!("{stem}.ffn_gate_exps.weight");
        let up = format!("{stem}.ffn_up_exps.weight");
        let gate_up = match (
            tensors.get(&combined),
            tensors.contains_key(&gate),
            tensors.contains_key(&up),
        ) {
            (None, true, true) => {
                if [&gate, &up]
                    .into_iter()
                    .any(|name| tensors[name].logical_shape != [experts, intermediate, hidden])
                {
                    return Err(bad(
                        &stem,
                        "original gate/up expert banks must match declared [E,I,H] geometry",
                    ));
                }
                ExpertProjection::Separate { gate, up }
            }
            (Some(bank), false, false)
                if intermediate
                    .checked_mul(2)
                    .is_some_and(|rows| bank.logical_shape == [experts, rows, hidden]) =>
            {
                ExpertProjection::Concatenated {
                    source: combined,
                    intermediate,
                }
            }
            _ => {
                return Err(bad(
                    &stem,
                    "expert gate/up requires exactly both separate original banks or one declared contiguous per-expert fused bank; incomplete/duplicate geometry is refused",
                ));
            }
        };
        let shared_gate = projection(&tensors, &format!("{stem}.ffn_gate_shexp"));
        if tensors
            .get(&shared_gate.weight)
            .is_none_or(|weight| weight.logical_shape != [shared, hidden])
        {
            return Err(bad(
                "expert_shared_feed_forward_length",
                "actual original shared gate matrix differs from explicit/fallback shared width",
            ));
        }
        layers.push(LayerDefinition {
            mixer_norm: format!("{stem}.attn_norm.weight"),
            ffn_norm: format!("{stem}.ffn_norm.weight"),
            mixer: MixerDefinition::Attention(AttentionDefinition {
                projection: AttentionProjection::Qkv(qkv),
                head_norm: HeadNormalization::None,
                output: projection(&tensors, &format!("{stem}.attn_output")),
                query_heads: heads,
                kv_heads: kv,
                head_width: width,
                rotary_width: rotary,
                rotary_base: base,
                rotary_scale: scale,
                rotary_layout: RotaryLayout::SplitHalves,
            }),
            ffn: FfnDefinition::RoutedShared {
                routed: RoutedDefinition {
                    router: projection(&tensors, &format!("{stem}.ffn_gate_inp")),
                    gate_up,
                    down: format!("{stem}.ffn_down_exps.weight"),
                    experts,
                    routing: Routing {
                        selected,
                        normalization: SelectedNormalization::None,
                        output_scale,
                    },
                },
                shared_gate,
                shared_up: projection(&tensors, &format!("{stem}.ffn_up_shexp")),
                shared_down: projection(&tensors, &format!("{stem}.ffn_down_shexp")),
                gate: format!("{stem}.ffn_gate_inp_shexp.weight"),
            },
            declared_ffn: None,
        });
    }
    SequentialHybrid::resolve(
        Definition {
            hidden,
            context: scalar(index, "qwen2moe.context_length")?,
            input_vocab: index
                .metadata
                .get("qwen2moe.vocab_size")
                .map(|value| integer(*value, "qwen2moe.vocab_size"))
                .transpose()?,
            epsilon: number(index, "qwen2moe.attention.layer_norm_rms_epsilon", None)? as f32,
            activation: Activation::Silu,
            embedding: "token_embd.weight".into(),
            output_norm: "output_norm.weight".into(),
            output: projection(&tensors, "output"),
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
        options.max_inline_bytes,
    )
}
