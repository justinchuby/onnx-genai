//! Resolve the original LFM3-Omni audio source contract before graph construction.
use super::{
    CompanionModelConfig,
    audio_codec::CodecSemantics,
    causal_audio::EncoderSemantics,
    dense::{number, scalar},
    depthformer::DepthformerSemantics,
};
use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Decoder math from the upstream `configuration_liquid_codec.py::lfm_config`
/// recipe. Neither value is serialized in the released codec JSON or GGUF.
#[derive(Clone, Copy, Debug)]
pub struct CodecMath {
    pub rope_base: f64,
    pub epsilon: f32,
}

impl CodecMath {
    pub fn from_config(source: &CompanionModelConfig) -> Result<Self> {
        let json = Json::new(source);
        for field in json.object.keys() {
            if !matches!(field.as_str(), "rope_base" | "epsilon") {
                return Err(json.error(field, "expected only rope_base and epsilon"));
            }
        }
        Ok(Self {
            rope_base: json.floats("rope_base")?,
            epsilon: json.f32("epsilon")?,
        })
    }
}

pub struct OmniSemantics {
    pub encoder: EncoderSemantics,
    pub codec: CodecSemantics,
    pub depthformer: DepthformerSemantics,
    pub tokens: ControlTokens,
    pub generation: Generation,
    pub mel: PcmMel,
    pub synthesis: PcmSynthesis,
}

#[derive(Clone, Copy, Debug)]
pub struct ControlTokens {
    pub bos: i64,
    pub pad: i64,
    pub text_eos: i64,
    pub audio_input: i64,
    pub audio_output: i64,
    pub audio_start: i64,
    pub mixed_start: i64,
    pub text_end: i64,
    pub image: i64,
    pub video: i64,
    /// EOS in any sampled codebook ends speech; the original scheduler
    /// normalizes that frame to all EOS codes and does not send it to the codec.
    pub audio_eos: i64,
    pub text_vocabulary: usize,
}

#[derive(Clone, Debug)]
pub struct Generation {
    pub codebooks: usize,
    /// Depthformer vocabulary including the reserved audio EOS code.
    pub audio_vocabulary: usize,
    pub reveal: MaskGitReveal,
    /// Text quota in each interleaved text block.
    pub interleaved_text_tokens: usize,
    /// Speech quota in each interleaved audio block.
    pub interleaved_audio_frames: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub repetition_penalty: f32,
    /// Past frames, per codebook.
    pub repetition_history: usize,
}

#[derive(Clone, Debug)]
pub enum MaskGitReveal {
    /// Randomly permute the codebooks per frame, then partition by these pass sizes.
    RandomPermutation { pass_sizes: Vec<usize> },
}

/// Non-centered periodic Hann STFT, power, Slaney mel scale and Slaney area
/// normalization from DC to Nyquist, and right zero-padding to complete the
/// final FFT window at an integral hop, as specified by Lfm3OmniFeatureExtractor.
#[derive(Clone, Copy, Debug)]
pub struct PcmMel {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub mel_bins: usize,
    pub encoder_stride: usize,
    /// `(max(log10(energy), log_floor) + normalization_offset) / normalization_divisor`.
    pub log_floor: f32,
    pub normalization_offset: f32,
    pub normalization_divisor: f32,
}

/// Periodic Hann normalized overlap-add over backward-normalized IRFFT of
/// `[log_magnitude, phase_radians]` from the codec graph.
#[derive(Clone, Debug)]
pub struct PcmSynthesis {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub trim_start: usize,
    pub trim_end: usize,
    pub samples_per_codec_frame: usize,
    /// Shape of each raw FSQ entry; the product excludes the audio EOS code.
    pub fsq_levels: Vec<usize>,
    pub fsq_vocabulary: usize,
}

fn invalid(field: &str, why: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "Omni audio source {field}: {why}; select the matching original configurations and GGUF companion"
    ))
}

fn check(field: &str, condition: bool, why: impl std::fmt::Display) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(field, why))
    }
}

fn equal<T: std::fmt::Debug + PartialEq>(field: &str, actual: T, expected: T) -> Result<()> {
    check(
        field,
        actual == expected,
        format_args!("found {actual:?}, expected {expected:?} from the source contract"),
    )
}

#[derive(Clone, Copy)]
struct Json<'a> {
    object: &'a Map<String, Value>,
    origin: &'a str,
    path: &'a str,
}

impl<'a> Json<'a> {
    fn new(source: &'a CompanionModelConfig) -> Self {
        Self {
            object: source.object(),
            origin: source.origin(),
            path: "",
        }
    }

    fn error(self, key: &str, why: impl std::fmt::Display) -> MobiusError {
        invalid(&format!("{}:{}{key}", self.origin, self.path), why)
    }

    fn child(self, key: &'a str, path: &'a str) -> Result<Self> {
        let object = self
            .object
            .get(key)
            .and_then(Value::as_object)
            .ok_or_else(|| self.error(key, "requires an object"))?;
        Ok(Self {
            object,
            path,
            ..self
        })
    }

    fn string(self, key: &str, expected: &str) -> Result<()> {
        let actual = self.object.get(key).and_then(Value::as_str);
        if actual == Some(expected) {
            Ok(())
        } else {
            Err(self.error(key, format_args!("expected {expected:?}, found {actual:?}")))
        }
    }

    fn uint(self, key: &str) -> Result<usize> {
        self.object
            .get(key)
            .and_then(uint)
            .ok_or_else(|| self.error(key, "requires a nonnegative INT64 integer"))
    }

    fn positive(self, key: &str) -> Result<usize> {
        let n = self.uint(key)?;
        if n == 0 {
            Err(self.error(key, "must be greater than zero"))
        } else {
            Ok(n)
        }
    }

    fn floats(self, key: &str) -> Result<f64> {
        self.object
            .get(key)
            .and_then(Value::as_f64)
            .filter(|n| n.is_finite())
            .ok_or_else(|| self.error(key, "requires a finite number"))
    }

    fn f32(self, key: &str) -> Result<f32> {
        let n = self.floats(key)? as f32;
        if n.is_finite() {
            Ok(n)
        } else {
            Err(self.error(key, "must fit finite float32"))
        }
    }

    fn integers(self, key: &str) -> Result<Vec<usize>> {
        self.object
            .get(key)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .and_then(|a| a.iter().map(|n| uint(n).filter(|&n| n > 0)).collect())
            .ok_or_else(|| self.error(key, "requires a nonempty array of positive INT64 integers"))
    }
}

fn uint(value: &Value) -> Option<usize> {
    usize::try_from(value.as_i64()?).ok()
}

fn shape<'a>(index: &'a GgufIndex<'_>, key: &str) -> Result<&'a [usize]> {
    let tensor = index
        .tensors
        .get(key)
        .ok_or_else(|| invalid(key, "original tensor is missing"))?;
    Ok(tensor
        .decoded_shape
        .as_deref()
        .unwrap_or(&tensor.storage.shape))
}

fn product(field: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| i64::try_from(n).is_ok())
        .ok_or_else(|| invalid(field, "dimension product exceeds INT64 or platform width"))
}

fn rope(source: Json<'_>) -> Result<f64> {
    source.string("rope_type", "default")?;
    if source.object.contains_key("partial_rotary_factor") {
        equal(
            &format!("{}:{}partial_rotary_factor", source.origin, source.path),
            source.floats("partial_rotary_factor")?,
            1.,
        )?;
    }
    let theta = source.floats("rope_theta")?;
    if theta <= 0. {
        return Err(source.error("rope_theta", "must be positive"));
    }
    Ok(theta)
}

/// Join the original model, processor and audio tokenizer JSON snapshots to the
/// companion header. `codec_math` supplies only the recipe's unencoded scalars;
/// original dimensions are always derived from or checked against the sources.
pub fn resolve(
    model: &CompanionModelConfig,
    processor: &CompanionModelConfig,
    codec: &CompanionModelConfig,
    index: &GgufIndex<'_>,
    codec_math: Option<CodecMath>,
) -> Result<OmniSemantics> {
    for (field, expected) in [
        ("general.architecture", M::String("clip")),
        ("clip.audio.projector_type", M::String("lfm3a")),
        ("clip.gen.audio.projector_type", M::String("lfm3a_gen")),
        ("clip.has_audio_encoder", M::Bool(true)),
        ("clip.has_gen_audio_encoder", M::Bool(true)),
    ] {
        check(
            field,
            match (index.metadata.get(field), expected) {
                (Some(M::String(actual)), M::String(expected)) => *actual == expected,
                (Some(M::Bool(actual)), M::Bool(expected)) => *actual == expected,
                _ => false,
            },
            format_args!("expected {expected:?}"),
        )?;
    }
    let model = Json::new(model);
    model.string("model_type", "lfm3_omni")?;
    let text = model.child("text_config", "text_config.")?;
    let backbone = text.positive("hidden_size")?;
    let (tokens, generation) = resolve_generation(model, text, index)?;
    let mel = resolve_mel(Json::new(processor))?;
    let encoder = resolve_encoder(model, index, backbone, &mel)?;
    let depthformer = resolve_depth(model, index, backbone, &generation)?;
    let (codec, synthesis) =
        resolve_codec(Json::new(codec), index, &tokens, &generation, codec_math)?;
    Ok(OmniSemantics {
        encoder,
        codec,
        depthformer,
        tokens,
        generation,
        mel,
        synthesis,
    })
}

fn resolve_generation(
    model: Json<'_>,
    text: Json<'_>,
    index: &GgufIndex<'_>,
) -> Result<(ControlTokens, Generation)> {
    let text_vocabulary = text.positive("vocab_size")?;
    let mut used = BTreeSet::new();
    let mut token = |source: Json<'_>, key| {
        let n = source.uint(key)?;
        if n >= text_vocabulary || !used.insert(n) {
            return Err(source.error(
                key,
                format_args!(
                    "token {n} must be unique and inside text vocab_size {text_vocabulary}"
                ),
            ));
        }
        Ok(n as i64)
    };
    let tokens = ControlTokens {
        bos: token(text, "bos_token_id")?,
        pad: token(text, "pad_token_id")?,
        text_eos: token(text, "eos_token_id")?,
        audio_input: token(model, "audio_token_id")?,
        audio_output: token(model, "audio_out_token_id")?,
        audio_start: token(model, "audio_start_token_id")?,
        mixed_start: token(model, "mixed_start_token_id")?,
        text_end: token(model, "text_end_token_id")?,
        image: token(model, "image_token_id")?,
        video: token(model, "video_token_id")?,
        audio_eos: model.uint("audio_eos_code")? as i64,
        text_vocabulary,
    };
    let codebooks = model.positive("num_codebooks")?;
    let audio_vocabulary = model.positive("codebook_size")?;
    let pass_sizes = model.integers("maskgit_schedule")?;
    check(
        "maskgit_schedule",
        pass_sizes
            .iter()
            .try_fold(0usize, |n, &step| n.checked_add(step))
            == Some(codebooks),
        format_args!("positive reveal counts {pass_sizes:?} must sum to num_codebooks {codebooks}"),
    )?;
    let sampling = "clip.gen.audio.sampling";
    let temperature = number(index, &format!("{sampling}.temp"), None)? as f32;
    check(
        "clip.gen.audio.sampling.temp",
        temperature.is_finite() && temperature >= 0.,
        "requires finite nonnegative float32 (zero is greedy)",
    )?;
    let repetition_penalty = number(index, &format!("{sampling}.penalty_repeat"), None)? as f32;
    check(
        "clip.gen.audio.sampling.penalty_repeat",
        repetition_penalty.is_finite() && repetition_penalty > 0.,
        "requires finite positive float32",
    )?;
    let top_k = index
        .metadata
        .contains_key("clip.gen.audio.sampling.top_k")
        .then(|| scalar(index, "clip.gen.audio.sampling.top_k"))
        .transpose()?
        .filter(|&n| n != 0);
    Ok((
        tokens,
        Generation {
            codebooks,
            audio_vocabulary,
            reveal: MaskGitReveal::RandomPermutation { pass_sizes },
            interleaved_text_tokens: model.positive("interleaved_n_text")?,
            interleaved_audio_frames: model.positive("interleaved_n_audio")?,
            temperature,
            top_k,
            repetition_penalty,
            repetition_history: scalar(index, "clip.gen.audio.sampling.penalty_last_n")?,
        },
    ))
}

fn sample_rate(source: Json<'_>) -> Result<u32> {
    u32::try_from(source.positive("sampling_rate")?)
        .map_err(|_| source.error("sampling_rate", "must fit unsigned 32-bit Hz"))
}

fn resolve_mel(processor: Json<'_>) -> Result<PcmMel> {
    processor.string("processor_class", "Lfm3OmniProcessor")?;
    let source = processor.child("feature_extractor", "feature_extractor.")?;
    source.string("feature_extractor_type", "Lfm3OmniFeatureExtractor")?;
    source.string("padding_side", "right")?;
    let config = PcmMel {
        sample_rate: sample_rate(source)?,
        n_fft: source.positive("n_fft")?,
        hop_length: source.positive("hop_length")?,
        win_length: source.positive("win_length")?,
        mel_bins: source.positive("feature_size")?,
        encoder_stride: source.positive("encoder_stride")?,
        log_floor: source.f32("log_floor")?,
        normalization_offset: source.f32("normalization_offset")?,
        normalization_divisor: source.f32("normalization_divisor")?,
    };
    equal(
        "feature_extractor.padding_value",
        source.floats("padding_value")?,
        0.,
    )?;
    check(
        "feature_extractor n_fft/win_length/hop_length",
        config.n_fft >= 2
            && config.win_length >= 2
            && config.win_length <= config.n_fft
            && config.hop_length <= config.win_length,
        "require 2 <= win_length <= n_fft and hop_length <= win_length",
    )?;
    check(
        "feature_extractor log_floor/normalization_divisor",
        {
            let floor = 10_f32.powf(config.log_floor);
            floor.is_finite() && floor > 0. && config.normalization_divisor > 0.
        },
        "require a positive finite linear floor and positive normalization divisor",
    )?;
    Ok(config)
}

fn stack_metadata(
    index: &GgufIndex<'_>,
    source: Json<'_>,
    prefix: &str,
    hidden: usize,
    backbone: usize,
) -> Result<()> {
    for (key, value) in [
        ("embedding_length", hidden),
        ("projection_dim", backbone),
        ("block_count", source.positive("num_hidden_layers")?),
        (
            "attention.head_count",
            source.positive("num_attention_heads")?,
        ),
        (
            "attention.head_count_kv",
            source.positive("num_key_value_heads")?,
        ),
    ] {
        let key = format!("{prefix}.{key}");
        equal(&key, scalar(index, &key)?, value)?;
    }
    let key = format!("{prefix}.attention.layer_norm_epsilon");
    let epsilon = source.f32("norm_eps")?;
    check("norm_eps", epsilon > 0., "must be positive")?;
    equal(&key, number(index, &key, None)? as f32, epsilon)
}

fn resolve_encoder(
    model: Json<'_>,
    index: &GgufIndex<'_>,
    backbone: usize,
    mel: &PcmMel,
) -> Result<EncoderSemantics> {
    let audio = model.child("audio_encoder_config", "audio_encoder_config.")?;
    let encoder = audio.child("text_config", "audio_encoder_config.text_config.")?;
    audio.string("model_type", "lfm3_omni_encoder")?;
    encoder.string("model_type", "lfm2")?;
    let hidden = encoder.positive("hidden_size")?;
    equal(
        "audio_encoder_config.hidden_size",
        audio.positive("hidden_size")?,
        hidden,
    )?;
    stack_metadata(index, encoder, "clip.audio", hidden, backbone)?;
    equal(
        "clip.audio.window_size",
        scalar(index, "clip.audio.window_size")?,
        audio.positive("sliding_window")?,
    )?;
    equal(
        "clip.audio.num_mel_bins",
        scalar(index, "clip.audio.num_mel_bins")?,
        mel.mel_bins,
    )?;
    equal(
        "audio_encoder_config.num_mel_bins",
        audio.positive("num_mel_bins")?,
        mel.mel_bins,
    )?;
    let channels = audio.positive("conv_channels")?;
    let mut kernels = BTreeMap::new();
    for key in index.tensors.keys() {
        let Some(ordinal) = key
            .strip_prefix("a.conv1d.")
            .and_then(|s| s.strip_suffix(".weight"))
        else {
            continue;
        };
        let ordinal = ordinal
            .parse::<usize>()
            .map_err(|_| invalid(key, "invalid convolution ordinal"))?;
        let [output, _, kh, kw] = shape(index, key)? else {
            return Err(invalid(key, "requires rank-four convolution weights"));
        };
        equal(key, *output, channels)?;
        if *kh != 1 || *kw != 1 {
            check(
                key,
                kh % 2 == 1 && *kw > 2,
                "requires odd frequency kernel and time kernel > 2",
            )?;
            check(
                key,
                kernels.insert(ordinal, *kw).is_none(),
                "duplicate spatial convolution ordinal",
            )?;
        }
    }
    let downsample_strides = unique_strides(
        &kernels.into_values().collect::<Vec<_>>(),
        mel.encoder_stride,
    )?;
    let flattened = product(
        "a.pre_encode.out.weight",
        channels,
        mel.mel_bins.div_ceil(mel.encoder_stride),
    )?;
    equal(
        "a.pre_encode.out.weight",
        shape(index, "a.pre_encode.out.weight")?,
        &[hidden, flattened],
    )?;
    equal(
        "mm.a.mlp.1.weight",
        shape(index, "mm.a.mlp.1.weight")?,
        &[backbone, hidden],
    )?;
    equal(
        "mm.a.mlp.3.weight",
        shape(index, "mm.a.mlp.3.weight")?,
        &[backbone, backbone],
    )?;
    let layers = layer_types(encoder)?;
    let heads = encoder.positive("num_attention_heads")?;
    check(
        "audio_encoder_config.text_config.hidden_size",
        hidden.is_multiple_of(heads),
        "must be divisible by num_attention_heads for the LFM2 encoder head dimension",
    )?;
    let expected = (
        heads,
        encoder.positive("num_key_value_heads")?,
        hidden / heads,
    );
    for (i, kind) in layers.iter().enumerate() {
        let stem = format!("a.blk.{i}");
        let conv = format!("{stem}.conv_dw.weight");
        match kind.as_str() {
            Some("conv") => equal(
                &conv,
                shape(index, &conv)?,
                &[hidden, encoder.positive("conv_L_cache")?],
            )?,
            Some("full_attention") => {
                check(
                    &conv,
                    !index.tensors.contains_key(&conv),
                    "the source declares an attention layer, not a short convolution",
                )?;
                equal(&stem, attention(index, &stem, hidden, false)?, expected)?;
            }
            _ => {
                return Err(
                    encoder.error("layer_types", format_args!("unsupported layer {i}: {kind}"))
                );
            }
        }
    }
    Ok(EncoderSemantics {
        rope_base: rope(encoder.child(
            "rope_parameters",
            "audio_encoder_config.text_config.rope_parameters.",
        )?)?,
        // The source connector calls torch.nn.LayerNorm(in_features) without
        // eps; this is that operator's schema default, not the vision projector epsilon.
        connector_epsilon: 1e-5,
        downsample_strides,
    })
}

fn unique_strides(time_kernels: &[usize], total: usize) -> Result<Vec<usize>> {
    fn search(
        kernels: &[usize],
        remaining: usize,
        path: &mut Vec<usize>,
        found: &mut Option<Vec<usize>>,
        effort: &mut usize,
    ) -> Option<()> {
        let Some((&kernel, tail)) = kernels.split_first() else {
            if remaining == 1 {
                if found.is_some() {
                    return None;
                }
                *found = Some(path.clone());
            }
            return Some(());
        };
        let minimum_tail = 1usize.checked_shl(tail.len() as u32)?;
        let max = (kernel - 1).min(remaining / minimum_tail);
        let candidates = if tail.is_empty() {
            remaining..=remaining.min(max)
        } else {
            2..=max
        };
        for stride in candidates {
            *effort = effort.checked_sub(1)?;
            if stride >= 2 && remaining.is_multiple_of(stride) {
                path.push(stride);
                search(tail, remaining / stride, path, found, effort)?;
                path.pop();
            }
        }
        Some(())
    }
    let field = "feature_extractor.encoder_stride";
    check(
        field,
        !time_kernels.is_empty() && time_kernels.len() < usize::BITS as usize,
        "requires a nonempty spatial convolution inventory whose stride product fits the platform",
    )?;
    let mut found = None;
    search(time_kernels, total, &mut Vec::new(), &mut found, &mut 100_000)
        .ok_or_else(|| invalid(field, format_args!(
            "cannot uniquely resolve stride product {total} for time kernels {time_kernels:?} (ambiguous or search bound exceeded); the companion kernels and total stride must identify exactly one stage tuple"
        )))?;
    found.ok_or_else(|| invalid(field, format_args!(
        "no stage strides (2 <= stride < time kernel) multiply to {total} for time kernels {time_kernels:?}"
    )))
}

fn layer_types(source: Json<'_>) -> Result<&[Value]> {
    let layers = source
        .object
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| source.error("layer_types", "requires the original layer topology array"))?;
    if layers.len() != source.positive("num_hidden_layers")? {
        return Err(source.error("layer_types", "array length must match num_hidden_layers"));
    }
    Ok(layers)
}

fn resolve_depth(
    model: Json<'_>,
    index: &GgufIndex<'_>,
    backbone: usize,
    generation: &Generation,
) -> Result<DepthformerSemantics> {
    let depth = model.child("depth_config", "depth_config.")?;
    depth.string("model_type", "lfm3")?;
    let hidden = depth.positive("hidden_size")?;
    stack_metadata(index, depth, "clip.gen.audio", hidden, backbone)?;
    let codebooks = generation.codebooks;
    let vocabulary = generation.audio_vocabulary;
    equal(
        "a.gen.code.embd.weight",
        shape(index, "a.gen.code.embd.weight")?,
        &[codebooks, vocabulary, hidden],
    )?;
    equal(
        "a.gen.code.out_embd.weight",
        shape(index, "a.gen.code.out_embd.weight")?,
        &[
            product("num_codebooks * codebook_size", codebooks, vocabulary)?,
            backbone,
        ],
    )?;
    equal(
        "a.gen.code.proj_in.weight",
        shape(index, "a.gen.code.proj_in.weight")?,
        &[
            product(
                "num_codebooks * depth_config.hidden_size",
                codebooks,
                hidden,
            )?,
            backbone,
        ],
    )?;
    check(
        "depth_config.max_position_embeddings",
        depth.positive("max_position_embeddings")? >= codebooks,
        "must hold all codebooks in a frame",
    )?;
    let layers = layer_types(depth)?;
    let expected = (
        depth.positive("num_attention_heads")?,
        depth.positive("num_key_value_heads")?,
        depth.positive("head_dim")?,
    );
    for (i, kind) in layers.iter().enumerate() {
        equal(
            "depth_config.layer_types",
            kind.as_str(),
            Some("full_attention"),
        )?;
        let stem = format!("a.gen.code.blk.{i}");
        equal(&stem, attention(index, &stem, hidden, true)?, expected)?;
    }
    let parameters = depth.child("rope_parameters", "depth_config.rope_parameters.")?;
    Ok(DepthformerSemantics {
        rope_base: rope(parameters.child(
            "full_attention",
            "depth_config.rope_parameters.full_attention.",
        )?)?,
    })
}

fn attention(
    index: &GgufIndex<'_>,
    stem: &str,
    hidden: usize,
    gated: bool,
) -> Result<(usize, usize, usize)> {
    let q_norm = format!("{stem}.attn_q_norm.weight");
    let &[width] = shape(index, &q_norm)? else {
        return Err(invalid(
            &q_norm,
            "requires a vector with one element per head channel",
        ));
    };
    check(
        &q_norm,
        width > 0 && width.is_multiple_of(2),
        "requires positive even head width for full rotary",
    )?;
    equal(
        &format!("{stem}.attn_k_norm.weight"),
        shape(index, &format!("{stem}.attn_k_norm.weight"))?,
        &[width],
    )?;
    let projection = |suffix| -> Result<usize> {
        let key = format!("{stem}.{suffix}.weight");
        let &[out, input] = shape(index, &key)? else {
            return Err(invalid(&key, "requires rank-two original projection"));
        };
        check(
            &key,
            input == hidden && out > 0 && out.is_multiple_of(width),
            format_args!(
                "requires input width {hidden} and output divisible by head width {width}, got [{out},{input}]"
            ),
        )?;
        Ok(out)
    };
    let q = projection("attn_q")?;
    let k = projection("attn_k")?;
    let v = projection("attn_v")?;
    check(
        stem,
        q.is_multiple_of(k) && k == v,
        "query width must be divisible by the equal key and value widths",
    )?;
    let (heads, kv_heads) = (q / width, k / width);
    equal(
        &format!("{stem}.attn_out.weight"),
        shape(index, &format!("{stem}.attn_out.weight"))?,
        &[hidden, q],
    )?;
    if gated {
        equal(
            &format!("{stem}.attn_gate.weight"),
            shape(index, &format!("{stem}.attn_gate.weight"))?,
            &[heads, hidden],
        )?;
    }
    Ok((heads, kv_heads, width))
}

fn resolve_codec(
    codec: Json<'_>,
    index: &GgufIndex<'_>,
    tokens: &ControlTokens,
    generation: &Generation,
    math: Option<CodecMath>,
) -> Result<(CodecSemantics, PcmSynthesis)> {
    codec.string("model_type", "liquid_codec")?;
    let math = math.ok_or_else(|| codec.error("norm_eps / rope_theta",
        "not serialized in the original JSON or GGUF; supply CodecMath from configuration_liquid_codec.py::lfm_config"))?;
    check(
        "CodecMath.epsilon / rope_base",
        math.epsilon.is_finite()
            && math.epsilon > 0.
            && math.rope_base.is_finite()
            && math.rope_base > 0.,
        "must be finite and positive",
    )?;
    let fsq_levels = codec.integers("fsq_levels")?;
    let fsq_vocabulary = fsq_levels
        .iter()
        .try_fold(1, |n, &level| product("fsq_levels", n, level))?;
    check(
        "fsq_levels",
        fsq_levels.iter().all(|&level| level > 1),
        "each scalar needs at least two levels",
    )?;
    equal("audio_eos_code", tokens.audio_eos, fsq_vocabulary as i64)?;
    equal(
        "codebook_size",
        fsq_vocabulary.checked_add(1),
        Some(generation.audio_vocabulary),
    )?;
    equal(
        "audio_tokenizer.n_q",
        codec.positive("n_q")?,
        generation.codebooks,
    )?;
    let n_fft = codec.positive("stft_n_fft")?;
    let win_length = codec.positive("stft_win_length")?;
    let hop_length = codec.positive("stft_hop_length")?;
    let frame_stack = codec.positive("stft_frame_stack")?;
    check(
        "stft_n_fft / stft_win_length / stft_hop_length",
        n_fft == win_length
            && hop_length < win_length
            && (win_length - hop_length).is_multiple_of(2),
        "LiquidCodec inverse FFT needs n_fft == win_length and a positive even window-hop difference for symmetric trimming",
    )?;
    let trim = (win_length - hop_length) / 2;
    let samples_per_codec_frame = product(
        "stft_hop_length * stft_frame_stack",
        hop_length,
        frame_stack,
    )?;
    equal(
        "audio_tokenizer.frame_samples",
        codec.positive("frame_samples")?,
        samples_per_codec_frame,
    )?;
    let sample_rate = sample_rate(codec)?;
    if codec.object.contains_key("sample_rate") {
        equal(
            "audio_tokenizer.sample_rate",
            codec.positive("sample_rate")?,
            sample_rate as usize,
        )?;
    }
    let hidden = codec.positive("encoder_dim")?;
    let latent = codec.positive("quantizer_dim")?;
    for (key, expected) in [
        (
            "a.gen.wav.quant.first.codebook.weight",
            vec![fsq_vocabulary, fsq_levels.len()],
        ),
        (
            "a.gen.wav.quant.first.out_proj.weight",
            vec![
                latent,
                product(
                    "n_q * fsq_levels length",
                    generation.codebooks,
                    fsq_levels.len(),
                )?,
            ],
        ),
        ("a.gen.wav.tfm.in_proj.weight", vec![hidden, latent]),
        ("a.gen.wav.tfm.output_norm.weight", vec![hidden]),
        (
            "a.gen.wav.tfm.out_proj.weight",
            vec![product("polar spectrum", 2, n_fft / 2 + 1)?, hidden],
        ),
    ] {
        equal(key, shape(index, key)?, expected.as_slice())?;
    }
    let mut heads = None;
    for key in index.tensors.keys() {
        let Some(stem) = key
            .strip_suffix(".attn_q_norm.weight")
            .filter(|k| k.starts_with("a.gen.wav.tfm.blk."))
        else {
            continue;
        };
        let (q, kv, _) = attention(index, stem, hidden, true)?;
        if let Some(expected) = heads {
            equal(stem, (q, kv), expected)?;
        }
        heads = Some((q, kv));
    }
    let (attention_heads, kv_heads) = heads.ok_or_else(|| {
        invalid(
            "a.gen.wav.tfm.blk.*.attn_q_norm.weight",
            "no attention tensors from which to derive the codec query and key/value heads",
        )
    })?;
    Ok((
        CodecSemantics {
            rope_base: math.rope_base,
            epsilon: math.epsilon,
            attention_heads,
            kv_heads,
            window: codec.positive("decoder_window")?,
            frame_stack,
        },
        PcmSynthesis {
            sample_rate,
            n_fft,
            hop_length,
            win_length,
            trim_start: trim,
            trim_end: trim,
            samples_per_codec_frame,
            fsq_levels,
            fsq_vocabulary,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(value: &Value, origin: &str) -> CompanionModelConfig {
        CompanionModelConfig::parse(value.to_string().as_bytes(), origin, 4096).unwrap()
    }

    fn model_fixture() -> Value {
        serde_json::json!({
            "text_config": {"bos_token_id": 1, "pad_token_id": 0, "eos_token_id": 2, "vocab_size": 24},
            "audio_token_id": 3, "audio_out_token_id": 4, "audio_start_token_id": 5,
            "mixed_start_token_id": 6, "text_end_token_id": 7, "image_token_id": 8, "video_token_id": 9,
            "audio_eos_code": 6, "num_codebooks": 3, "codebook_size": 7,
            "maskgit_schedule": [1, 2], "interleaved_n_text": 2, "interleaved_n_audio": 4
        })
    }

    fn sampling_fixture() -> GgufIndex<'static> {
        GgufIndex {
            tensors: BTreeMap::new(),
            metadata: BTreeMap::from([
                ("clip.gen.audio.sampling.temp", M::Float32(0.7)),
                ("clip.gen.audio.sampling.penalty_repeat", M::Float32(1.1)),
                ("clip.gen.audio.sampling.penalty_last_n", M::Uint32(17)),
            ]),
        }
    }

    fn generation_fixture(
        model: &Value,
        index: &GgufIndex<'_>,
    ) -> Result<(ControlTokens, Generation)> {
        let model = config(model, "config.json");
        let json = Json::new(&model);
        resolve_generation(json, json.child("text_config", "text_config.")?, index)
    }

    #[test]
    fn rejects_missing_audio_sampling_and_invalid_reveal_or_markers() {
        let model = model_fixture();
        let mut index = sampling_fixture();
        let (_, generation) = generation_fixture(&model, &index).unwrap();
        assert_eq!(generation.repetition_history, 17);
        assert_eq!(generation.top_k, None);
        assert!(
            matches!(generation.reveal, MaskGitReveal::RandomPermutation { pass_sizes } if pass_sizes == [1, 2])
        );
        for (field, invalid_value) in [
            ("maskgit_schedule", serde_json::json!([1, 1])),
            ("mixed_start_token_id", serde_json::json!(5)),
        ] {
            let mut bad = model.clone();
            bad[field] = invalid_value;
            assert!(
                generation_fixture(&bad, &index)
                    .unwrap_err()
                    .to_string()
                    .contains(field)
            );
        }
        index
            .metadata
            .remove("clip.gen.audio.sampling.penalty_last_n");
        assert!(
            generation_fixture(&model, &index)
                .unwrap_err()
                .to_string()
                .contains("clip.gen.audio.sampling.penalty_last_n")
        );
    }

    #[test]
    fn strides_must_be_uniquely_implied_by_kernels_and_processor_stride() {
        assert_eq!(unique_strides(&[4, 3], 6).unwrap(), [3, 2]);
        let ambiguous = unique_strides(&[4, 4], 6).unwrap_err().to_string();
        assert!(ambiguous.contains("encoder_stride") && ambiguous.contains("ambiguous"));
        let incompatible = unique_strides(&[3, 3], 8).unwrap_err().to_string();
        assert!(incompatible.contains("no stage strides"));
    }

    #[test]
    fn rejects_missing_codec_math_and_eos_inside_fsq() {
        let mut model = model_fixture();
        model["audio_eos_code"] = serde_json::json!(5);
        let index = sampling_fixture();
        let (tokens, generation) = generation_fixture(&model, &index).unwrap();
        let codec = config(
            &serde_json::json!({
                "model_type": "liquid_codec", "fsq_levels": [2, 3]
            }),
            "audio_tokenizer/config.json",
        );
        let error = resolve_codec(Json::new(&codec), &index, &tokens, &generation, None)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("norm_eps / rope_theta") && error.contains("CodecMath"));
        let error = resolve_codec(
            Json::new(&codec),
            &index,
            &tokens,
            &generation,
            Some(CodecMath {
                rope_base: 100.,
                epsilon: 0.0001,
            }),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("audio_eos_code") && error.contains("expected 6"));
    }

    #[test]
    #[ignore = "requires the original three JSON snapshots and GGUF companion"]
    fn original_omni_sources_resolve() {
        use std::{fs, io::Read, path::PathBuf};
        let load = |env| {
            let path = PathBuf::from(std::env::var_os(env).expect("set original JSON path"));
            let bytes = fs::read(&path).unwrap();
            CompanionModelConfig::parse(&bytes, path.display().to_string(), 64 * 1024).unwrap()
        };
        let path = std::env::var_os("LFM3_OMNI_MMPROJ").expect("set original companion path");
        let file = fs::File::open(path).unwrap();
        let len = file.metadata().unwrap().len();
        let mut header = Vec::new();
        file.take(1024 * 1024).read_to_end(&mut header).unwrap();
        let index = onnx_runtime_loader::gguf_index(&header, len).unwrap();
        let model = load("LFM3_OMNI_CONFIG");
        let processor = load("LFM3_OMNI_PROCESSOR");
        let codec = load("LFM3_OMNI_CODEC");
        let semantics = resolve(
            &model,
            &processor,
            &codec,
            &index,
            Some(CodecMath {
                rope_base: 1e6,
                epsilon: 1e-5,
            }),
        )
        .unwrap();
        assert_eq!(semantics.encoder.downsample_strides, [2, 2, 2]);
        assert_eq!(
            (semantics.codec.attention_heads, semantics.codec.kv_heads),
            (8, 2)
        );
        assert_eq!(semantics.generation.repetition_history, 64);
        assert_eq!(semantics.synthesis.samples_per_codec_frame, 1920);
        assert_eq!(semantics.synthesis.fsq_vocabulary, 2016);
        assert_eq!(semantics.tokens.audio_eos, 2016);
    }
}
