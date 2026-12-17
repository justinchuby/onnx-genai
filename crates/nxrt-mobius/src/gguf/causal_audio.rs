//! Original LFM causal-audio encoder roles. Incomplete GGUF semantic facts are
//! supplied explicitly, never guessed from a repository or model name.
use super::dense::{bindings, number, scalar};
use crate::{
    MobiusError, Result,
    builder::{Limits, Parameter},
    component::TensorBinding,
    models::{
        causal_audio::{BuiltCausalAudio, CausalAudio, Downsample, SpatialConv},
        dense::{Rotary, RotaryLayout},
        lfm3::{Attention, Layer, Mixer, ShortConv},
    },
    nn::{
        Activation, CausalDepthwiseConv, GatedMlp, LayerNorm, Linear, Mlp, Projection3,
        ProjectionPair, RmsNorm, ShortConvActivation, SlidingWindowMask,
    },
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{AdmittedGgufGroup, GgufMetadataValue as M};
use std::collections::{BTreeMap, BTreeSet};

/// Semantic source facts not stored by the original GGUF audio exporter.
/// Read these from the original encoder/connector configuration.
#[derive(Clone)]
pub struct EncoderSemantics {
    pub rope_base: f64,
    pub connector_epsilon: f32,
    pub downsample_strides: Vec<usize>,
}

#[derive(Clone, Copy)]
pub struct BuildOptions {
    pub max_layers: usize,
    pub max_tensors: usize,
    pub limits: Limits,
}

pub(super) fn bad(field: &str, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "GGUF causal audio {field:?}: {detail}; supply the original complete encoder tensors and explicit semantic configuration"
    ))
}

pub(super) struct Sources {
    pub(super) all: BTreeMap<String, TensorBinding>,
    pub(super) used: BTreeSet<String>,
}

pub(super) struct LayerGeometry {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub epsilon: f32,
    pub rope_base: f64,
    pub window: Option<SlidingWindowMask>,
    pub gated: bool,
    pub sandwich: bool,
}

impl Sources {
    pub(super) fn shape(&self, key: &str) -> Result<&[usize]> {
        self.all
            .get(key)
            .map(|p| p.logical_shape.as_slice())
            .ok_or_else(|| bad(key, "required original tensor is missing"))
    }

    pub(super) fn parameter(&mut self, key: &str, shape: &[usize]) -> Result<Parameter> {
        let binding = self
            .all
            .get(key)
            .ok_or_else(|| bad(key, "missing original tensor"))?;
        if binding.logical_shape != shape {
            return Err(bad(
                key,
                format!(
                    "logical shape {:?} does not match required {shape:?}",
                    binding.logical_shape
                ),
            ));
        }
        self.used.insert(key.into());
        Ok(Parameter::new(binding.clone()))
    }

    pub(super) fn linear(
        &mut self,
        stem: &str,
        output: usize,
        input: usize,
        biased: bool,
    ) -> Result<Linear> {
        let weight = self.parameter(&format!("{stem}.weight"), &[output, input])?;
        let bias = biased
            .then(|| self.parameter(&format!("{stem}.bias"), &[output]))
            .transpose()?;
        Linear::new(weight, bias, DataType::Float32)
    }

    pub(super) fn norm(&mut self, stem: &str, width: usize, epsilon: f32) -> Result<RmsNorm> {
        RmsNorm::new(
            self.parameter(&format!("{stem}.weight"), &[width])?,
            epsilon,
            DataType::Float32,
        )
    }

    pub(super) fn layers(
        &mut self,
        prefix: &str,
        count: usize,
        g: LayerGeometry,
    ) -> Result<Vec<Layer>> {
        let hidden = g.hidden;
        let epsilon = g.epsilon;
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let stem = format!("{prefix}.{i}");
            let conv = format!("{stem}.conv_dw.weight");
            let mixer = if self.all.contains_key(&conv) {
                let shape = self.shape(&conv)?.to_vec();
                let [width, kernel] = shape.as_slice() else {
                    return Err(bad(&conv, "requires [hidden,kernel]"));
                };
                if *width != hidden || *kernel < 2 || g.window.is_none() {
                    return Err(bad(
                        &conv,
                        format!("requires [{hidden},kernel >= 2] and causal stack semantics"),
                    ));
                }
                Mixer::ShortConv(ShortConv {
                    input: self.linear(
                        &format!("{stem}.conv_pw1"),
                        hidden
                            .checked_mul(3)
                            .ok_or_else(|| bad(&stem, "BCX projection overflow"))?,
                        hidden,
                        false,
                    )?,
                    conv: CausalDepthwiseConv::new(
                        self.parameter(&conv, &shape)?,
                        None,
                        DataType::Float32,
                        ShortConvActivation::None,
                        1,
                    )?,
                    out: self.linear(&format!("{stem}.conv_pw2"), hidden, hidden, false)?,
                })
            } else {
                let norm = format!("{stem}.attn_q_norm");
                let shape = self.shape(&format!("{norm}.weight"))?;
                let [head_width] = shape else {
                    return Err(bad(&norm, "requires a vector scale"));
                };
                let head_width = positive(*head_width, &norm)?;
                let width = |n: usize| {
                    n.checked_mul(head_width)
                        .and_then(|n| positive(n, &stem).ok())
                        .ok_or_else(|| bad(&stem, "head projection overflow"))
                };
                let q = width(g.heads)?;
                let kv = width(g.kv_heads)?;
                Mixer::Attention(Box::new(Attention {
                    qkv: Projection3::separate(
                        self.linear(&format!("{stem}.attn_q"), q, hidden, false)?,
                        self.linear(&format!("{stem}.attn_k"), kv, hidden, false)?,
                        self.linear(&format!("{stem}.attn_v"), kv, hidden, false)?,
                    )?,
                    q_norm: self.norm(&norm, head_width, epsilon)?,
                    k_norm: self.norm(&format!("{stem}.attn_k_norm"), head_width, epsilon)?,
                    rotary: Rotary::new(
                        head_width,
                        g.rope_base,
                        1.,
                        RotaryLayout::SplitHalves,
                        None,
                        1.,
                    )?,
                    gate: g
                        .gated
                        .then(|| self.linear(&format!("{stem}.attn_gate"), g.heads, hidden, false))
                        .transpose()?,
                    out: self.linear(&format!("{stem}.attn_out"), hidden, q, false)?,
                    heads: g.heads,
                    kv_heads: g.kv_heads,
                    head_width,
                    cache_dtype: DataType::Float32,
                    window: g.window.clone(),
                }))
            };
            let shape = self.shape(&format!("{stem}.ffn_up.weight"))?;
            let [ff, input] = shape else {
                return Err(bad(&stem, "requires a rank-two feed-forward projection"));
            };
            let ff = positive(*ff, &stem)?;
            if *input != hidden {
                return Err(bad(
                    &stem,
                    "feed-forward input disagrees with embedding_length",
                ));
            }
            layers.push(Layer {
                pre_mixer: self.norm(&format!("{stem}.ln1"), hidden, epsilon)?,
                pre_ffn: self.norm(&format!("{stem}.ln2"), hidden, epsilon)?,
                sandwich: g
                    .sandwich
                    .then(|| -> Result<_> {
                        Ok((
                            self.norm(&format!("{stem}.attn_post_norm"), hidden, epsilon)?,
                            self.norm(&format!("{stem}.ffn_post_norm"), hidden, epsilon)?,
                        ))
                    })
                    .transpose()?,
                mixer,
                ffn: GatedMlp::new(
                    ProjectionPair::separate(
                        self.linear(&format!("{stem}.ffn_gate"), ff, hidden, false)?,
                        self.linear(&format!("{stem}.ffn_up"), ff, hidden, false)?,
                    )?,
                    self.linear(&format!("{stem}.ffn_down"), hidden, ff, false)?,
                    Activation::Silu,
                )?,
            });
        }
        Ok(layers)
    }
}

pub(super) fn positive(value: usize, field: &str) -> Result<usize> {
    if value == 0 || i64::try_from(value).is_err() {
        Err(bad(
            field,
            format!("{value} must be a positive INT64 dimension"),
        ))
    } else {
        Ok(value)
    }
}

pub fn build_encoder(
    group: &AdmittedGgufGroup<'_>,
    semantics: EncoderSemantics,
    options: BuildOptions,
) -> Result<BuiltCausalAudio> {
    let index = &group.index().index;
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("clip"))
    ) || !matches!(
        index.metadata.get("clip.audio.projector_type"),
        Some(M::String("lfm3a"))
    ) || !matches!(
        index.metadata.get("clip.has_audio_encoder"),
        Some(M::Bool(true))
    ) {
        return Err(bad(
            "clip.audio.projector_type",
            "requires a declared lfm3a audio encoder",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "inventory",
            format!(
                "{} tensors exceed max_tensors={}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    if !semantics.rope_base.is_finite()
        || semantics.rope_base <= 0.
        || !semantics.connector_epsilon.is_finite()
        || semantics.connector_epsilon <= 0.
    {
        return Err(bad(
            "semantic configuration",
            "rope_base and connector_epsilon must be finite and positive",
        ));
    }
    let count = positive(
        scalar(index, "clip.audio.block_count")?,
        "clip.audio.block_count",
    )?;
    if count > options.max_layers {
        return Err(bad(
            "clip.audio.block_count",
            format!("{count} exceeds max_layers={}", options.max_layers),
        ));
    }
    let hidden = positive(
        scalar(index, "clip.audio.embedding_length")?,
        "clip.audio.embedding_length",
    )?;
    let projected = positive(
        scalar(index, "clip.audio.projection_dim")?,
        "clip.audio.projection_dim",
    )?;
    let heads = positive(
        scalar(index, "clip.audio.attention.head_count")?,
        "clip.audio.attention.head_count",
    )?;
    let kv_heads = positive(
        scalar(index, "clip.audio.attention.head_count_kv")?,
        "clip.audio.attention.head_count_kv",
    )?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(bad(
            "attention heads",
            format!("{heads} query heads must be a multiple of {kv_heads} KV heads"),
        ));
    }
    let epsilon = number(index, "clip.audio.attention.layer_norm_epsilon", None)? as f32;
    let window = SlidingWindowMask::new(scalar(index, "clip.audio.window_size")?)?;
    let mel_bins = positive(
        scalar(index, "clip.audio.num_mel_bins")?,
        "clip.audio.num_mel_bins",
    )?;
    let mut sources = Sources {
        all: bindings(index)
            .into_iter()
            .filter(|(k, _)| {
                (k.starts_with("a.") && !k.starts_with("a.gen.")) || k.starts_with("mm.a.")
            })
            .collect(),
        used: BTreeSet::new(),
    };
    let mut convolution_ordinals = BTreeSet::new();
    for key in sources.all.keys().filter(|k| k.starts_with("a.conv1d.")) {
        let ordinal = key
            .strip_prefix("a.conv1d.")
            .unwrap()
            .split('.')
            .next()
            .unwrap();
        convolution_ordinals.insert(
            ordinal
                .parse::<usize>()
                .map_err(|_| bad(key, "invalid convolution ordinal"))?,
        );
    }
    let mut downsample: Vec<Downsample> = Vec::new();
    let mut channels: usize = 1;
    let mut frequency = mel_bins;
    let mut strides = semantics.downsample_strides.into_iter();
    for ordinal in convolution_ordinals {
        let stem = format!("a.conv1d.{ordinal}");
        let weight = format!("{stem}.weight");
        let shape = sources.shape(&weight)?.to_vec();
        let [output, input, kh, kw] = shape.as_slice() else {
            return Err(bad(
                &weight,
                "requires actual [output,input/groups,freq,time] convolution weights",
            ));
        };
        for &n in &shape {
            positive(n, &weight)?;
        }
        let pointwise = *kh == 1 && *kw == 1;
        let stride = if pointwise {
            1
        } else {
            strides.next().ok_or_else(|| {
                bad(
                    "downsample_strides",
                    "missing stride for an original spatial convolution",
                )
            })?
        };
        if !pointwise && (stride < 2 || stride >= *kw || kh % 2 == 0) {
            return Err(bad(
                &weight,
                "spatial downsampling needs an odd frequency kernel and 2 <= stride < time kernel",
            ));
        }
        if !channels.is_multiple_of(*input) || !output.is_multiple_of(channels / input) {
            return Err(bad(
                &weight,
                format!("input channels {channels} are incompatible with source shape {shape:?}"),
            ));
        }
        let spatial = SpatialConv {
            weight: sources.parameter(&weight, &shape)?,
            bias: sources.parameter(&format!("{stem}.bias"), &[*output, 1, 1])?,
            input_channels: channels,
            channels: *output,
            frequency,
            kernel: [*kh, *kw],
            stride,
            groups: channels / input,
        };
        channels = *output;
        if pointwise {
            let stage = downsample.last_mut().ok_or_else(|| {
                bad(
                    &weight,
                    "pointwise convolution has no preceding spatial stage",
                )
            })?;
            if stage.pointwise.is_some() {
                return Err(bad(
                    &weight,
                    "multiple pointwise projections in one downsampling stage are not implemented",
                ));
            }
            stage.pointwise = Some(spatial);
        } else {
            frequency = frequency.div_ceil(stride);
            downsample.push(Downsample {
                spatial,
                pointwise: None,
            });
        }
    }
    if downsample.is_empty() || strides.next().is_some() {
        return Err(bad(
            "downsample_strides",
            "stride inventory must exactly match nonempty original spatial stage inventory",
        ));
    }
    let flattened = channels
        .checked_mul(frequency)
        .and_then(|n| positive(n, "downsample features").ok())
        .ok_or_else(|| {
            bad(
                "downsample features",
                "flattened convolution output exceeds INT64",
            )
        })?;
    let downsample_output = sources.linear("a.pre_encode.out", hidden, flattened, true)?;
    let layers = sources.layers(
        "a.blk",
        count,
        LayerGeometry {
            hidden,
            heads,
            kv_heads,
            epsilon,
            rope_base: semantics.rope_base,
            window: Some(window),
            gated: false,
            sandwich: false,
        },
    )?;
    let final_norm = sources.norm("a.post_ln", hidden, epsilon)?;
    let connector_norm = LayerNorm::new(
        sources.parameter("mm.a.mlp.0.weight", &[hidden])?,
        Some(sources.parameter("mm.a.mlp.0.bias", &[hidden])?),
        semantics.connector_epsilon,
        DataType::Float32,
    )?;
    let connector = Mlp::new(
        sources.linear("mm.a.mlp.1", projected, hidden, true)?,
        sources.linear("mm.a.mlp.3", projected, projected, true)?,
        Activation::GeluErf,
    )?;
    if let Some(key) = sources.all.keys().find(|k| !sources.used.contains(*k)) {
        return Err(bad(
            key,
            "original audio encoder tensor has no implemented semantic consumer",
        ));
    }
    CausalAudio {
        mel_bins,
        hidden,
        projected,
        downsample,
        downsample_output,
        layers,
        final_norm,
        connector_norm,
        connector,
        sources: sources.all.into_values().collect(),
    }
    .build(options.limits)
}
