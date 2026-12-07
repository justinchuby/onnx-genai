//! StarCoder2 wire facts mapped to shared sequential LayerNorm/plain-MLP modules.
use super::{
    BuildOptions,
    dense::{bindings, integer, layer_integer, number, optional_layer_integer, projection, scalar},
};
use crate::{
    MobiusError, Result,
    models::dense::{
        self, DenseDefinition, DenseLayerDefinition, DenseWeights, FeedForwardWeights,
        NormalizationKind, NormalizationWeights, QueryKeyNorm, ResolvedDenseModel, RotaryLayout,
    },
    nn::Activation,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
fn bad(field: &str, detail: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("StarCoder2 GGUF {field:?}: {detail}"))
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
    "attention.sliding_window",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "hidden_activation",
];
pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedDenseModel> {
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("starcoder2"))
    ) {
        return Err(bad(
            "general.architecture",
            "frontend must match the actual declared architecture",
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
        if let Some(suffix) = key.strip_prefix("starcoder2.")
            && !FACTS.contains(&suffix)
        {
            return Err(bad(
                key,
                "architectural fact has no implemented semantic consumer; select a matching complete profile",
            ));
        }
    }
    let key = |suffix: &str| format!("starcoder2.{suffix}");
    let count = scalar(index, &key("block_count"))?;
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "starcoder2.block_count",
            "stored blocks must be positive and within the configured bound",
        ));
    }
    if !matches!(
        index.metadata.get("starcoder2.attention.causal"),
        None | Some(M::Bool(true))
    ) {
        return Err(bad(
            "starcoder2.attention.causal",
            "this complete decoder profile is causal",
        ));
    }
    // Neither the pinned C++ importer nor generic GGUF establishes a universal
    // missing-window default. Preserve explicit source semantics, not a guessed
    // Python/HF 4096 fallback or silently-full C++ behavior.
    let window=scalar(index,&key("attention.sliding_window")).map_err(|error| MobiusError::InvalidArgument(format!("{error}; export explicit starcoder2.attention.sliding_window from the actual model config (0 full, positive width including current token); no implicit 4096/full fallback")))?;
    let activation = match index.metadata.get("starcoder2.hidden_activation") {
        None | Some(M::String("gelu_pytorch_tanh" | "gelu_new" | "gelu_tanh")) => {
            Activation::GeluTanh
        }
        Some(M::String("gelu")) => Activation::GeluErf,
        _ => {
            return Err(bad(
                "starcoder2.hidden_activation",
                "only explicit GELU or tanh-GELU is implemented",
            ));
        }
    };
    if !matches!(
        index.metadata.get("starcoder2.rope.scaling.type"),
        None | Some(M::String("none" | "linear"))
    ) {
        return Err(bad(
            "starcoder2.rope.scaling.type",
            "only original or linear full-width RoPE is implemented",
        ));
    }
    let scale = match (
        index.metadata.get("starcoder2.rope.scale_linear"),
        index.metadata.get("starcoder2.rope.scaling.factor"),
    ) {
        (Some(_), Some(_)) => {
            return Err(bad(
                "starcoder2.rope.scaling.factor",
                "two overlapping rotary scale declarations are ambiguous",
            ));
        }
        (Some(_), None) => number(index, "starcoder2.rope.scale_linear", None)?,
        _ => number(index, "starcoder2.rope.scaling.factor", Some(1.))?,
    };
    let tensors = bindings(index);
    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, &key("attention.head_count"), i, count, None)?;
        let kh = layer_integer(index, &key("attention.head_count_kv"), i, count, Some(qh))?;
        let rotary_width = optional_layer_integer(index, &key("rope.dimension_count"), i, count)?;
        if let Some(rotary) = rotary_width {
            let rows = tensors
                .get(&format!("{stem}.attn_q.weight"))
                .and_then(|t| t.logical_shape.first())
                .copied();
            if rotary.checked_mul(qh) != rows {
                return Err(bad(
                    "starcoder2.rope.dimension_count",
                    "the pinned source profile is full-width split-half; partial rotation needs a verified source basis contract",
                ));
            }
        }
        layers.push(DenseLayerDefinition {
            residual: crate::models::dense::ResidualKind::Sequential,
            attention: dense::AttentionDefinition::Causal(Box::new(
                dense::CausalAttentionDefinition {
                    qkv_clip: None,
                    norm: Some(NormalizationWeights::Affine {
                        scale: format!("{stem}.attn_norm.weight"),
                        bias: Some(format!("{stem}.attn_norm.bias")),
                    }),
                    post_norm: None,
                    qkv: crate::models::dense::QkvWeights::Separate {
                        query: projection(&tensors, &format!("{stem}.attn_q")),
                        key: projection(&tensors, &format!("{stem}.attn_k")),
                        value: projection(&tensors, &format!("{stem}.attn_v")),
                    },
                    output: projection(&tensors, &format!("{stem}.attn_output")),
                    query_key_norm: QueryKeyNorm::None,
                    mask: crate::models::dense::CausalMaskPolicy::AppendOrder {
                        window: (window != 0).then_some(window),
                    },
                    query_heads: qh,
                    kv_heads: kh,
                    rotary_width,
                    declared_key_width: optional_layer_integer(
                        index,
                        &key("attention.key_length"),
                        i,
                        count,
                    )?,
                    declared_value_width: optional_layer_integer(
                        index,
                        &key("attention.value_length"),
                        i,
                        count,
                    )?,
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
                declared_width: Some(layer_integer(
                    index,
                    &key("feed_forward_length"),
                    i,
                    count,
                    None,
                )?),
            },
        });
    }
    // The source tensor inventory decides an actual tied output, not a cloned
    // or gain-adjusted embedding. Its source identity remains unchanged.
    let output = if tensors.contains_key("output.weight") {
        projection(&tensors, "output")
    } else {
        crate::component::LinearWeights {
            weight: "token_embd.weight".into(),
            bias: None,
        }
    };
    let declared_input_vocab = index
        .metadata
        .get("starcoder2.vocab_size")
        .map(|v| integer(*v, "starcoder2.vocab_size"))
        .transpose()?;
    dense::resolve(
        DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation,
            hidden: scalar(index, &key("embedding_length"))?,
            max_sequence_length: scalar(index, &key("context_length"))?,
            declared_input_vocab,
            epsilon: number(index, &key("attention.layer_norm_epsilon"), None)? as f32,
            position: crate::models::dense::PositionEncoding::Rotary {
                base: number(index, &key("rope.freq_base"), Some(10000.))?,
                scale: scale as f32,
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
                output,
            },
            layers,
            tensors,
        },
        options.max_layers,
        options.max_tensors,
    )
}
