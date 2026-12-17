//! Original OLMoE pre-norm, full-projection Q/K RMS and unnormalized top-k facts.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        NormalizationKind, NormalizationWeights, PositionEncoding, QueryKeyNorm, ResidualKind,
        ResolvedDenseModel, RotaryLayout, RoutedWeights,
    },
    nn::{Activation, Routing, SelectedNormalization},
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, why: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "OLMoE GGUF {field:?}: {why}; provide the matching original OLMoE contract or implement the declared extension"
    ))
}
const FACTS: &[&str] = &[
    "block_count",
    "embedding_length",
    "context_length",
    "vocab_size",
    "feed_forward_length",
    "expert_count",
    "expert_used_count",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.causal",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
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
            "only original decoder model containers are supported, not adapter/projector files",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "tensors",
            "complete original tensor inventory exceeds max_tensors; raise the coarse construction bound for the intended source",
        ));
    }
    for field in index.metadata.keys() {
        if let Some(suffix) = field.strip_prefix("olmoe.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                field,
                "architectural fact has no semantic consumer in this full-attention OLMoE profile",
            ));
        }
    }
    if !matches!(
        index.metadata.get("olmoe.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "olmoe.attention.causal",
            "requires actual causal attention",
        ));
    }
    if index
        .metadata
        .contains_key("olmoe.attention.sliding_window_pattern")
    {
        return Err(bad(
            "olmoe.attention.sliding_window_pattern",
            "OLMo3 per-layer sliding/rotary schedules are outside this OLMoE profile; do not silently reinterpret them as full attention",
        ));
    }
    if index
        .metadata
        .contains_key("olmoe.attention.sliding_window")
        && scalar(index, "olmoe.attention.sliding_window")? != 0
    {
        return Err(bad(
            "olmoe.attention.sliding_window",
            "positive OLMo3 sliding windows need their actual per-layer window and rotary policy",
        ));
    }
    let count = scalar(index, "olmoe.block_count")?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "olmoe.block_count",
            "actual positive block count must fit max_layers before any layer allocation",
        ));
    }
    let hidden = scalar(index, "olmoe.embedding_length")?;
    let epsilon = number(index, "olmoe.attention.layer_norm_rms_epsilon", None)? as f32;
    let experts = scalar(index, "olmoe.expert_count")?;
    let selected = scalar(index, "olmoe.expert_used_count")?;
    if experts == 0 || selected == 0 || selected > experts {
        return Err(bad(
            "expert_count/expert_used_count",
            "require positive original expert count and selected count no greater than it",
        ));
    }
    let tensors = bindings(index);
    let embedding = tensors.get("token_embd.weight").ok_or_else(|| {
        bad(
            "token_embd.weight",
            "required original embedding source is missing",
        )
    })?;
    let output = tensors.get("output.weight").ok_or_else(|| bad("output.weight", "required original output source is missing; this profile does not synthesize tied weights"))?;
    if embedding.logical_shape.len() != 2 || output.logical_shape != embedding.logical_shape {
        return Err(bad(
            "token_embd.weight/output.weight",
            &format!(
                "this original GGUF contract uses the same vocabulary and hidden axes for embedding and output, got {:?} and {:?}; supply the matching original output instead of a trimmed head",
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
                "this original OLMoE profile has no affine bias outside optional QKV projections; normalization scales are not Gemma offsets",
            ));
        }
    }
    let mut layers = Vec::with_capacity(count);
    for l in 0..count {
        let stem = format!("blk.{l}");
        let heads = layer_integer(index, "olmoe.attention.head_count", l, count, None)?;
        let kh = layer_integer(
            index,
            "olmoe.attention.head_count_kv",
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
                "olmoe.attention.head_count/head_count_kv",
                "actual hidden/query/KV geometry must be positive and divide its original projection axes",
            ));
        }
        // The pinned original GGUF loader declares both full Q/K norm
        // vectors with hidden width. Its K projection must match that width.
        // HF-only GQA contracts require a separately declared source profile.
        let width = hidden / heads;
        if kh.checked_mul(width) != Some(hidden) {
            return Err(bad(
                "olmoe.attention.head_count_kv",
                "this original GGUF contract requires its full K projection/norm width to equal hidden width; GQA needs an explicitly supported original K-normalization contract",
            ));
        }
        let key = layer_integer(index, "olmoe.attention.key_length", l, count, Some(width))?;
        let value = layer_integer(index, "olmoe.attention.value_length", l, count, Some(width))?;
        // Pinned OLMoE defaults n_rot to the actual head width and asserts
        // full rotation. Its converter need not serialize dimension_count.
        let rotary = layer_integer(index, "olmoe.rope.dimension_count", l, count, Some(width))?;
        if key != width || value != width || rotary != width || !width.is_multiple_of(2) {
            return Err(bad(
                "olmoe.attention/rope dimensions",
                "this source requires equal positive actual key/value head widths and an even full-head rotary extent; partial/unequal variants need their own declared policy",
            ));
        }
        let kw = kh.checked_mul(width).ok_or_else(|| {
            bad(
                "olmoe KV projection",
                "actual KV width overflows host dimensions",
            )
        })?;
        let ff = layer_integer(index, "olmoe.feed_forward_length", l, count, None)?;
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
                    query_key_norm: QueryKeyNorm::FullRms {
                        query: format!("{stem}.attn_q_norm.weight"),
                        key: format!("{stem}.attn_k_norm.weight"),
                        epsilon,
                    },
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                    query_heads: heads,
                    kv_heads: kh,
                    rotary_width: Some(rotary),
                    declared_key_width: Some(key),
                    declared_value_width: Some(value),
                },
            )),
            finish: dense::FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Routed(RoutedWeights {
                    router: projection(&tensors, &format!("{stem}.ffn_gate_inp")),
                    gate: format!("{stem}.ffn_gate_exps.weight"),
                    up: format!("{stem}.ffn_up_exps.weight"),
                    down: format!("{stem}.ffn_down_exps.weight"),
                    experts,
                    routing: Routing {
                        selected,
                        normalization: SelectedNormalization::None,
                        output_scale: 1.,
                    },
                })),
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
            max_sequence_length: scalar(index, "olmoe.context_length")?,
            declared_input_vocab: index
                .metadata
                .get("olmoe.vocab_size")
                .map(|v| integer(*v, "olmoe.vocab_size"))
                .transpose()?,
            epsilon,
            position: PositionEncoding::Rotary {
                base: number(index, "olmoe.rope.freq_base", Some(10000.))?,
                scale: super::linear_rope::scale(index, "olmoe")? as f32,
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
                    bias: None,
                },
                output: projection(&tensors, "output"),
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
