//! Original GGUF source roles for the causal LFM3 text profile.
use super::{
    BuildOptions,
    dense::{bindings, integer, number, scalar},
    projection,
};
use crate::{
    MobiusError, Result,
    builder::Parameter,
    component::TensorBinding,
    models::{
        dense::{Rotary, RotaryLayout, source_projection},
        lfm3::{Attention, Layer, Lfm3, Mixer, ShortConv},
    },
    nn::{
        Activation, CausalDepthwiseConv, GatedMlp, Linear, ProjectionPair, RmsNorm,
        ShortConvActivation, SlidingWindowMask,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::{BTreeMap, BTreeSet};

const F32: DataType = DataType::Float32;
const ROTARY_FACTORS: &str = "rope_freqs.weight";

fn bad(field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("LFM3 GGUF {field:?}: {why}"))
}

struct Sources {
    all: BTreeMap<String, TensorBinding>,
    used: BTreeSet<String>,
}

impl Sources {
    fn parameter(&mut self, key: &str, expected: &[usize]) -> Result<Parameter> {
        let binding = self.all.get(key).ok_or_else(|| {
            bad(
                key,
                format!("missing original tensor; supply shape {expected:?}"),
            )
        })?;
        if binding.logical_shape != expected {
            return Err(bad(
                key,
                format!(
                    "logical shape {:?}; expected {expected:?} from declared LFM3 geometry",
                    binding.logical_shape
                ),
            ));
        }
        self.used.insert(key.into());
        Ok(Parameter::new(binding.clone()))
    }

    fn linear(&mut self, key: &str, output: usize, input: usize) -> Result<Linear> {
        Linear::new(self.parameter(key, &[output, input])?, None, F32)
    }

    fn norm(&mut self, key: &str, width: usize, epsilon: f32) -> Result<RmsNorm> {
        RmsNorm::new(self.parameter(key, &[width])?, epsilon, F32)
    }
}

fn dim(n: usize, field: &str) -> Result<usize> {
    if n == 0 || i64::try_from(n).is_err() {
        Err(bad(
            field,
            format!("{n}; supply a positive INT64 dimension"),
        ))
    } else {
        Ok(n)
    }
}

fn layer_values(index: &GgufIndex<'_>, key: &str, layers: usize) -> Result<Vec<usize>> {
    match index.metadata.get(key) {
        Some(M::Array(a)) if a.len() == layers => a.iter().map(|v| integer(v?, key)).collect(),
        Some(M::Array(a)) => Err(bad(
            key,
            format!(
                "{} entries; supply exactly {layers}, one per declared block",
                a.len()
            ),
        )),
        Some(&value) => Ok(vec![integer(value, key)?; layers]),
        None => Err(bad(
            key,
            "required geometry is missing; provide a scalar or one value per block",
        )),
    }
}

pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<Lfm3> {
    const FIELDS: &[&str] = &[
        "block_count",
        "context_length",
        "embedding_length",
        "vocab_size",
        "feed_forward_length",
        "attention.causal",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "attention.key_length_swa",
        "attention.value_length_swa",
        "attention.layer_norm_rms_epsilon",
        "attention.sliding_window",
        "attention.sliding_window_pattern",
        "rope.dimension_count",
        "rope.dimension_count_swa",
        "rope.freq_base",
        "rope.freq_base_swa",
        "shortconv.l_cache",
    ];
    for key in index.metadata.keys() {
        if let Some(field) = key.strip_prefix("lfm3.")
            && !FIELDS.contains(&field)
        {
            return Err(bad(
                key,
                "not implemented by the causal text profile; use a source with the supported metadata contract",
            ));
        }
    }
    match index.metadata.get("lfm3.attention.causal") {
        None | Some(M::Bool(true)) => {}
        _ => {
            return Err(bad(
                "lfm3.attention.causal",
                "only causal text is supported; use a causal LFM3 checkpoint, not a decision model",
            ));
        }
    }
    if !matches!(
        options.cache_dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Err(bad(
            "state dtype",
            format!(
                "{:?}; select Float32, Float16 or BFloat16 attention KV storage; short-convolution history remains Float32",
                options.cache_dtype
            ),
        ));
    }
    let layers = dim(scalar(index, "lfm3.block_count")?, "lfm3.block_count")?;
    if layers > options.max_layers || index.tensors.len() > options.max_tensors {
        return Err(bad(
            "inventory",
            format!(
                "{layers} layers and {} tensors exceed construction limits ({} layers, {} tensors); increase the limits for this source",
                index.tensors.len(),
                options.max_layers,
                options.max_tensors
            ),
        ));
    }
    let positive = |key| dim(scalar(index, key)?, key);
    let optional = |key, default| {
        if index.metadata.contains_key(key) {
            positive(key)
        } else {
            Ok(default)
        }
    };
    let hidden = positive("lfm3.embedding_length")?;
    let context = positive("lfm3.context_length")?;
    let kernel = positive("lfm3.shortconv.l_cache")?;
    if kernel < 2 {
        return Err(bad(
            "lfm3.shortconv.l_cache",
            "supply the original kernel width of at least two samples",
        ));
    }
    let triple_hidden = hidden
        .checked_mul(3)
        .ok_or_else(|| bad("lfm3.embedding_length", "BCX projection width overflows"))?;
    let triple_hidden = dim(triple_hidden, "BCX projection")?;
    let eps_key = "lfm3.attention.layer_norm_rms_epsilon";
    let epsilon = number(index, eps_key, None)? as f32;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(bad(
            eps_key,
            format!("{epsilon}; supply finite positive Float32 epsilon"),
        ));
    }
    let heads = layer_values(index, "lfm3.attention.head_count", layers)?;
    let kv_heads = layer_values(index, "lfm3.attention.head_count_kv", layers)?;
    let ffn_widths = layer_values(index, "lfm3.feed_forward_length", layers)?;
    let window_key = "lfm3.attention.sliding_window_pattern";
    let window = match index.metadata.get(window_key) {
        Some(M::Array(a)) if a.len() == layers => a
            .iter()
            .enumerate()
            .map(|(i, entry)| match entry? {
                M::Bool(local) => Ok(local),
                _ => Err(bad(
                    window_key,
                    format!("layer {i} must be an actual boolean"),
                )),
            })
            .collect::<Result<Vec<_>>>()?,
        _ => return Err(bad(window_key, "supply one boolean per declared block")),
    };
    let window_mask = SlidingWindowMask::new(positive("lfm3.attention.sliding_window")?)?;
    let key_width = positive("lfm3.attention.key_length")?;
    let value_width = positive("lfm3.attention.value_length")?;
    let rotary_width = positive("lfm3.rope.dimension_count")?;
    let rotary_base = number(index, "lfm3.rope.freq_base", None)?;
    let local_key = optional("lfm3.attention.key_length_swa", key_width)?;
    let local_value = optional("lfm3.attention.value_length_swa", value_width)?;
    let local_rotary = optional("lfm3.rope.dimension_count_swa", rotary_width)?;
    let local_base = number(index, "lfm3.rope.freq_base_swa", None)?;
    for (key, value, rotary, base) in [
        (key_width, value_width, rotary_width, rotary_base),
        (local_key, local_value, local_rotary, local_base),
    ] {
        if key != value || rotary > key || !rotary.is_multiple_of(2) || base <= 0. {
            return Err(bad(
                "attention/RoPE geometry",
                format!(
                    "key width {key}, value width {value}, rotary width {rotary}, base {base}: supply equal K/V widths, an even rotary prefix not exceeding head width, and a positive base"
                ),
            ));
        }
        if rotary / 2 > options.max_inline_bytes / size_of::<f32>() {
            return Err(bad(
                "rope.dimension_count",
                format!(
                    "{rotary} channels exceed the {}-byte inline frequency budget; increase max_inline_bytes for the original geometry",
                    options.max_inline_bytes
                ),
            ));
        }
    }
    let mut sources = Sources {
        all: bindings(index),
        used: BTreeSet::new(),
    };
    let embedding_key = "token_embd.weight";
    let vocab = match sources
        .all
        .get(embedding_key)
        .map(|t| t.logical_shape.as_slice())
    {
        Some(&[vocab, h]) if h == hidden => dim(vocab, embedding_key)?,
        _ => {
            return Err(bad(
                embedding_key,
                format!("supply an original [vocab, {hidden}] token table"),
            ));
        }
    };
    let declared_vocab = optional("lfm3.vocab_size", vocab)?;
    if declared_vocab != vocab {
        return Err(bad(
            "lfm3.vocab_size",
            format!(
                "{declared_vocab} disagrees with {embedding_key} rows {vocab}; correct the exported vocabulary"
            ),
        ));
    }
    let embedding = sources.parameter(embedding_key, &[vocab, hidden])?;
    let output_key = if sources.all.contains_key("output.weight") {
        "output.weight"
    } else {
        embedding_key
    };
    let output = sources.linear(output_key, vocab, hidden)?;
    let final_norm = sources.norm("output_norm.weight", hidden, epsilon)?;
    let factors = sources.parameter(ROTARY_FACTORS, &[rotary_width / 2])?;
    let mut model_layers = Vec::with_capacity(layers);
    let mut has_full = false;
    let mut has_local = false;
    for (i, local) in window.into_iter().enumerate() {
        let stem = format!("blk.{i}");
        let weight = |role| format!("{stem}.{role}.weight");
        let kv_heads = kv_heads[i];
        let mixer = if kv_heads == 0 {
            if local {
                return Err(bad(
                    window_key,
                    format!(
                        "layer {i} is short convolution (zero KV heads); clear its attention window flag"
                    ),
                ));
            }
            Mixer::ShortConv(ShortConv {
                input: sources.linear(&weight("shortconv.in_proj"), triple_hidden, hidden)?,
                conv: CausalDepthwiseConv::new(
                    sources.parameter(&weight("shortconv.conv"), &[hidden, kernel])?,
                    None,
                    F32,
                    ShortConvActivation::None,
                    1,
                )?,
                out: sources.linear(&weight("shortconv.out_proj"), hidden, hidden)?,
            })
        } else {
            let heads = dim(heads[i], &stem)?;
            if !heads.is_multiple_of(kv_heads) {
                return Err(bad(
                    &stem,
                    format!(
                        "{heads} query heads must be a positive multiple of {kv_heads} KV heads"
                    ),
                ));
            }
            let (head_width, rotary, base, factor) = if local {
                has_local = true;
                (local_key, local_rotary, local_base, None)
            } else {
                has_full = true;
                (key_width, rotary_width, rotary_base, Some(factors.clone()))
            };
            let projection_width = |heads: usize| {
                dim(
                    heads
                        .checked_mul(head_width)
                        .ok_or_else(|| bad(&stem, "head projection width overflows"))?,
                    &stem,
                )
            };
            let q = projection_width(heads)?;
            let kv = projection_width(kv_heads)?;
            let widths = [q, kv, kv];
            let qkv = projection::qkv(&sources.all, &stem, widths)?;
            let qkv = source_projection(&sources.all, &qkv, &mut sources.used)?;
            if qkv.input_width() != hidden || qkv.output_widths() != widths {
                return Err(bad(
                    &stem,
                    format!(
                        "QKV projection requires input {hidden} and output widths {widths:?}; got input {} and widths {:?}",
                        qkv.input_width(),
                        qkv.output_widths()
                    ),
                ));
            }
            Mixer::Attention(Box::new(Attention {
                qkv,
                q_norm: sources.norm(&weight("attn_q_norm"), head_width, epsilon)?,
                k_norm: sources.norm(&weight("attn_k_norm"), head_width, epsilon)?,
                rotary: Rotary::new(rotary, base, 1., RotaryLayout::SplitHalves, factor, 1.)?,
                gate: Some(sources.linear(&weight("attn_gate"), heads, hidden)?),
                out: sources.linear(&weight("attn_output"), hidden, q)?,
                heads,
                kv_heads,
                head_width,
                cache_dtype: options.cache_dtype,
                window: local.then(|| window_mask.clone()),
            }))
        };
        let pre_mixer = sources.norm(&weight("attn_norm"), hidden, epsilon)?;
        let pre_ffn = sources.norm(&weight("ffn_norm"), hidden, epsilon)?;
        let post_mixer = weight("post_attention_norm");
        let post_ffn = weight("post_ffw_norm");
        let sandwich = match (
            sources.all.contains_key(&post_mixer),
            sources.all.contains_key(&post_ffn),
        ) {
            (false, false) => None,
            (true, true) => Some((
                sources.norm(&post_mixer, hidden, epsilon)?,
                sources.norm(&post_ffn, hidden, epsilon)?,
            )),
            _ => {
                return Err(bad(
                    &stem,
                    format!("supply both {post_mixer} and {post_ffn}, or neither"),
                ));
            }
        };
        let ff = dim(ffn_widths[i], &stem)?;
        let ffn = GatedMlp::new(
            ProjectionPair::separate(
                sources.linear(&weight("ffn_gate"), ff, hidden)?,
                sources.linear(&weight("ffn_up"), ff, hidden)?,
            )?,
            sources.linear(&weight("ffn_down"), hidden, ff)?,
            Activation::Silu,
        )?;
        model_layers.push(Layer {
            pre_mixer,
            pre_ffn,
            sandwich,
            mixer,
            ffn,
        });
    }
    if !has_full || !has_local {
        return Err(bad(
            window_key,
            "causal LFM3 requires both full and local attention layers",
        ));
    }
    if let Some(key) = sources.all.keys().find(|key| !sources.used.contains(*key)) {
        return Err(bad(
            key,
            "tensor is not consumed by the causal text profile; use a source without unsupported tensor roles",
        ));
    }
    Ok(Lfm3 {
        hidden,
        context,
        vocab,
        embedding,
        output,
        final_norm,
        layers: model_layers,
        rotary_factors: factors.binding().clone(),
        sources: sources.all.into_values().collect(),
    })
}
