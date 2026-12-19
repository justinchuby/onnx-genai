//! GGUF Audio (`mmproj`) frontend covering all upstream `llama.cpp` `mtmd`
//! audio encoder and projector families (Whisper, Ultravox, Qwen2A, Qwen3A,
//! Gemma3nA/4A/4UA, Voxtral, Voxtral-RT, Higgs-Audio, MeraLion, Music-Flamingo,
//! Conformer, Parakeet, Granite-Speech, Cohere-ASR-V2, LFM2A, D1-Omni-A,
//! MiMo-Audio, GLM-Audio, VibeVoice-ASR, Nemotron-Transcribe/Omni, etc.).
//!
//! Requires ZERO external JSON config files — resolves all audio frontend,
//! encoder, and projector semantics directly from the `mmproj` GGUF header and
//! tensors, and packages `pkg.gguf` model-local functions for quantized weights.
use crate::{
    MobiusError, Result,
    builder::Limits,
    component::{LinearWeights, TensorBinding},
    gguf::{clip::BuildOptions, mmproj::ProjectorRole, package_functions},
    models::{
        audio_mmproj::{
            self, AudioLayerWeights, AudioMmprojDefinition, AudioMmprojModel, AudioProjector,
            AudioStem, BuiltAudioMmproj,
        },
        clip::{AttentionWeights, FfnWeights, NormKind, NormWeights},
    },
    nn::Activation,
};
use nxrt_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

/// Typed audio frontend preprocessing family derived from the `mmproj` projector type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioPreprocessKind {
    /// Standard Whisper Slaney power log-mel + Whisper normalization.
    WhisperLogMel,
    /// HTK magnitude mel + natural log without Whisper normalization (`mimo_audio`).
    HtkNaturalLogMel,
    /// Framed raw waveform input rather than mel spectrogram (`gemma4ua`).
    RawWaveform,
}

/// Audio mel-spectrogram preprocessing contract derived directly from GGUF metadata.
#[derive(Clone, Copy, Debug)]
pub struct AudioContract {
    pub kind: AudioPreprocessKind,
    pub sample_rate: u32,
    pub n_mel: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub stack_factor: usize,
    /// Total temporal stride from mel frames to projected audio tokens (stem stride * stack_factor).
    pub total_frame_stride: usize,
}

pub struct ResolvedAudio {
    pub module: AudioMmprojModel,
    pub audio: AudioContract,
    pub projector_type: String,
}

pub struct BuiltAudio {
    pub model: BuiltAudioMmproj,
    pub audio: AudioContract,
}

/// One Qwen2A graph specialized to a preprocessed mel input.
pub struct BuiltQwen2aAudio {
    pub model: BuiltAudioMmproj,
    pub projected_frames: usize,
}

fn bad(field: &str, detail: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF audio {field}: {detail}"))
}
fn integer(v: M<'_>, field: &str) -> Result<usize> {
    let n = match v {
        M::Uint8(n) => u64::from(n),
        M::Uint16(n) => u64::from(n),
        M::Uint32(n) => u64::from(n),
        M::Uint64(n) => n,
        M::Int8(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        M::Int16(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        M::Int32(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        M::Int64(n) => u64::try_from(n).map_err(|_| bad(field, "negative integer"))?,
        _ => return Err(bad(field, "expected integer metadata")),
    };
    usize::try_from(n).map_err(|_| bad(field, "integer exceeds platform geometry"))
}
fn size(i: &GgufIndex<'_>, key: &str) -> Result<usize> {
    let v = i
        .metadata
        .get(key)
        .copied()
        .ok_or_else(|| bad(key, "required field missing"))?;
    integer(v, key)
}
fn opt_size(i: &GgufIndex<'_>, key: &str) -> Result<Option<usize>> {
    match i.metadata.get(key) {
        None => Ok(None),
        Some(v) => Ok(Some(integer(*v, key)?)),
    }
}
fn opt_number(i: &GgufIndex<'_>, key: &str) -> Result<Option<f32>> {
    let Some(v) = i.metadata.get(key).copied() else {
        return Ok(None);
    };
    let n = match v {
        M::Float32(n) => n,
        M::Float64(n) => n as f32,
        _ => return Err(bad(key, "expected floating metadata")),
    };
    if n.is_finite() {
        Ok(Some(n))
    } else {
        Err(bad(key, "non-finite float metadata"))
    }
}
fn boolean(i: &GgufIndex<'_>, key: &str, default: bool) -> Result<bool> {
    match i.metadata.get(key) {
        None => Ok(default),
        Some(M::Bool(v)) => Ok(*v),
        _ => Err(bad(key, "expected bool metadata")),
    }
}

fn opt_linear(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Option<LinearWeights> {
    let w = format!("{stem}.weight");
    if !t.contains_key(&w) {
        return None;
    }
    let b = format!("{stem}.bias");
    Some(LinearWeights {
        weight: w,
        bias: t.contains_key(&b).then_some(b),
    })
}
fn req_linear(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    opt_linear(t, stem).ok_or_else(|| bad(&format!("{stem}.weight"), "required linear missing"))
}
fn opt_norm(
    t: &BTreeMap<String, TensorBinding>,
    stem: &str,
    default_kind: NormKind,
) -> Option<NormWeights> {
    let w = format!("{stem}.weight");
    if !t.contains_key(&w) {
        return None;
    }
    let b = format!("{stem}.bias");
    let has_bias = t.contains_key(&b);
    Some(NormWeights {
        scale: w,
        bias: has_bias.then_some(b),
        kind: if has_bias {
            NormKind::LayerNorm
        } else {
            default_kind
        },
    })
}
fn req_norm(
    t: &BTreeMap<String, TensorBinding>,
    stem: &str,
    default_kind: NormKind,
) -> Result<NormWeights> {
    opt_norm(t, stem, default_kind)
        .ok_or_else(|| bad(&format!("{stem}.weight"), "required norm missing"))
}
fn tensor_shape<'a>(t: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    t.get(key)
        .map(|v| v.logical_shape.as_slice())
        .ok_or_else(|| bad(key, "required source tensor missing"))
}

fn resolve_stem(tensors: &BTreeMap<String, TensorBinding>, proj_type: &str) -> Result<AudioStem> {
    // 1. Whisper 2-layer Conv1D stem
    if tensors.contains_key("a.conv1d.0.weight") && tensors.contains_key("a.conv1d.1.weight") {
        let s0 = tensor_shape(tensors, "a.conv1d.0.weight")?;
        if s0.len() == 3 {
            let b0 = "a.conv1d.0.bias".to_string();
            let b1 = "a.conv1d.1.bias".to_string();
            return Ok(AudioStem::WhisperConv1d {
                conv1_weight: "a.conv1d.0.weight".into(),
                conv1_bias: tensors.contains_key(&b0).then_some(b0),
                conv2_weight: "a.conv1d.1.weight".into(),
                conv2_bias: tensors.contains_key(&b1).then_some(b1),
                column_bias: false,
            });
        }
    }

    // 2. Qwen3A 3-layer Conv2D stem (`a.conv2d.{0,1,2}` + `a.conv_out`)
    if tensors.contains_key("a.conv2d.0.weight") {
        let mut convs = Vec::new();
        for idx in 0..8 {
            let wk = format!("a.conv2d.{idx}.weight");
            if !tensors.contains_key(&wk) {
                break;
            }
            let s = tensor_shape(tensors, &wk)?;
            if s.len() != 4 {
                return Err(bad(&wk, "expected rank-4 Conv2D weight [out, in, kh, kw]"));
            }
            let bk = format!("a.conv2d.{idx}.bias");
            convs.push((
                wk,
                tensors.contains_key(&bk).then_some(bk),
                2usize,
                Some(Activation::GeluErf),
            ));
        }
        let out_proj = opt_linear(tensors, "a.conv_out")
            .or_else(|| opt_linear(tensors, "a.input_proj"))
            .ok_or_else(|| {
                bad(
                    "a.conv_out.weight",
                    "Conv2D audio stem missing output projection",
                )
            })?;
        let chunk_size = if proj_type == "qwen3a" {
            Some(100)
        } else {
            None
        };
        return Ok(AudioStem::Conv2dSubsample {
            convs,
            out_proj,
            chunk_size,
        });
    }

    // 3. Conformer / Parakeet / Gemma4A / LFM2A Conv2D subsampling (`a.pre_encode.conv.*`)
    if tensors.contains_key("a.pre_encode.conv.0.weight") {
        let mut convs = Vec::new();
        for idx in 0..10 {
            let wk = format!("a.pre_encode.conv.{idx}.weight");
            if !tensors.contains_key(&wk) {
                continue;
            }
            let s = tensor_shape(tensors, &wk)?;
            if s.len() != 4 {
                return Err(bad(&wk, "expected rank-4 Conv2D weight [out, in, kh, kw]"));
            }
            let bk = format!("a.pre_encode.conv.{idx}.bias");
            let stride = if s[2] == 1 && s[3] == 1 { 1 } else { 2 };
            // Depthwise Conv2D stages (e.g. Parakeet/Conformer conv.2 and conv.5) feed
            // directly into the pointwise 1x1 conv with NO ReLU in between.
            let is_depthwise = idx > 0 && s[1] == 1 && s[2] > 1;
            let act = if is_depthwise {
                None
            } else {
                Some(Activation::Relu)
            };
            convs.push((wk, tensors.contains_key(&bk).then_some(bk), stride, act));
        }
        let out_proj = opt_linear(tensors, "a.pre_encode.out")
            .or_else(|| opt_linear(tensors, "a.input_proj"))
            .ok_or_else(|| bad("a.pre_encode.out.weight", "Conformer stem missing out proj"))?;
        return Ok(AudioStem::Conv2dSubsample {
            convs,
            out_proj,
            chunk_size: None,
        });
    }

    // 4. Direct linear audio stem (`a.input_proj` / `a.embed`)
    if let Some(proj) =
        opt_linear(tensors, "a.input_proj").or_else(|| opt_linear(tensors, "a.embed"))
    {
        return Ok(AudioStem::LinearStem { proj });
    }

    Err(bad(
        "a.conv*",
        &format!("no recognized audio stem tensors found for projector_type '{proj_type}'"),
    ))
}

fn resolve_audio_projector(
    tensors: &BTreeMap<String, TensorBinding>,
    proj_type: &str,
    stack_factor: usize,
) -> Result<AudioProjector> {
    // 1. Ultravox: `mm.a.norm_pre` + `mm.a.1` + `mm.a.norm_mid` + `mm.a.2`
    if proj_type == "ultravox"
        && let (Some(pre), Some(first), Some(mid), Some(second)) = (
            opt_norm(tensors, "mm.a.norm_pre", NormKind::RmsNorm)
                .or_else(|| opt_norm(tensors, "mm.norm_pre", NormKind::RmsNorm)),
            opt_linear(tensors, "mm.a.1").or_else(|| opt_linear(tensors, "mm.1")),
            opt_norm(tensors, "mm.a.norm_mid", NormKind::RmsNorm)
                .or_else(|| opt_norm(tensors, "mm.norm_mid", NormKind::RmsNorm)),
            opt_linear(tensors, "mm.a.2").or_else(|| opt_linear(tensors, "mm.2")),
        )
    {
        return Ok(AudioProjector::Ultravox {
            stack_factor,
            pre_norm: pre,
            first,
            mid_norm: mid,
            second,
            swapped: true,
        });
    }

    // 2. MeraLion: LN + linear0(SiLU) + gate_up(GLU) + linear2
    if proj_type == "meralion"
        && let (Some(pre), Some(first), Some(gu), Some(second)) = (
            opt_norm(tensors, "mm.a.ln", NormKind::LayerNorm)
                .or_else(|| opt_norm(tensors, "mm.a.0", NormKind::LayerNorm)),
            opt_linear(tensors, "mm.a.mlp.0").or_else(|| opt_linear(tensors, "mm.a.1")),
            opt_linear(tensors, "mm.a.mlp.gate").or_else(|| opt_linear(tensors, "mm.a.2")),
            opt_linear(tensors, "mm.a.mlp.2").or_else(|| opt_linear(tensors, "mm.a.3")),
        )
    {
        return Ok(AudioProjector::MeraLion {
            stack_factor,
            pre_norm: pre,
            first,
            gate_up: gu,
            second,
        });
    }

    // 3. Two-layer MLP (Voxtral, Qwen3A, Higgs-Audio, Music-Flamingo, LFM2A, Parakeet,
    //    Granite-Speech, Cohere-ASR-V2, MiMo-Audio, GLM-Audio, VibeVoice-ASR)
    let ds_w = ["mm.a.downsample_conv.weight", "mm.downsample_conv.weight"]
        .into_iter()
        .find(|k| tensors.contains_key(*k))
        .map(String::from);
    let ds_b = ds_w.as_ref().and_then(|w| {
        let b = w.replace(".weight", ".bias");
        tensors.contains_key(&b).then_some(b)
    });
    let pre_norm = opt_norm(tensors, "mm.a.input_norm", NormKind::LayerNorm)
        .or_else(|| opt_norm(tensors, "mm.a.norm", NormKind::LayerNorm))
        .or_else(|| {
            opt_norm(tensors, "mm.a.0", NormKind::LayerNorm).filter(|n| {
                tensors
                    .get(&n.scale)
                    .is_some_and(|b| b.logical_shape.len() == 1)
            })
        });

    let mlp_pair = [
        ("mm.a.mlp.0", "mm.a.mlp.2"),
        ("mm.a.mlp.1", "mm.a.mlp.3"),
        ("mm.a.1", "mm.a.2"),
        ("mm.a.0", "mm.a.2"),
        ("mm.a.0", "mm.a.1"),
        ("mm.1", "mm.2"),
        ("mm.0", "mm.2"),
    ]
    .into_iter()
    .find_map(|(a, b)| Some((opt_linear(tensors, a)?, opt_linear(tensors, b)?)));

    if let Some((first, second)) = mlp_pair {
        let act = match proj_type {
            "higgs_audio" | "conformer" | "parakeet" | "granite_speech" => Activation::Relu,
            "qwen3a" | "voxtral" | "voxtral_rt" | "musicflamingo" => Activation::GeluErf,
            _ => Activation::GeluErf,
        };
        return Ok(AudioProjector::TwoLayerMlp {
            stack_factor,
            downsample_conv_w: ds_w,
            downsample_conv_b: ds_b,
            pre_norm,
            first,
            second,
            activation: act,
        });
    }

    // 4. Single-linear audio projector (Gemma4A, Gemma4UA, Gemma3nA)
    if let Some(proj) = [
        "mm.a.fc",
        "mm.a.proj",
        "mm.a.0",
        "mm.a.input_projection",
        "mm.fc",
        "mm.0",
    ]
    .into_iter()
    .find_map(|stem| opt_linear(tensors, stem))
    {
        return Ok(AudioProjector::SingleLinear {
            stack_factor,
            norm: pre_norm,
            projection: proj,
        });
    }

    Err(bad(
        "mm.a.*",
        &format!("no recognized audio projector weights found for '{proj_type}'"),
    ))
}

pub fn resolve(i: &GgufIndex<'_>, options: BuildOptions) -> Result<ResolvedAudio> {
    resolve_audio(i, options, None)
}

fn resolve_audio(
    i: &GgufIndex<'_>,
    options: BuildOptions,
    qwen2a_mel_frames: Option<usize>,
) -> Result<ResolvedAudio> {
    if !matches!(
        i.metadata.get("general.architecture"),
        Some(M::String("clip"))
    ) {
        return Err(bad(
            "general.architecture",
            "requires actual clip container declaration",
        ));
    }
    if !boolean(i, "clip.has_audio_encoder", false)?
        || boolean(i, "clip.has_gen_audio_encoder", false)?
        || boolean(i, "clip.has_text_encoder", false)?
    {
        return Err(bad(
            "clip encoder roles",
            "audio mmproj frontend requires clip.has_audio_encoder=true without realtime speech-generation or text roles",
        ));
    }
    let has_vision = boolean(i, "clip.has_vision_encoder", false)?;
    let proj_type = if qwen2a_mel_frames.is_some() {
        ProjectorRole::require_preprocessed_qwen2a(i)?;
        "qwen2a".to_owned()
    } else {
        ProjectorRole::Audio.require(i)?.to_owned()
    };

    let count = size(i, "clip.audio.block_count")?;
    if count == 0 || count > options.max_layers || i.tensors.len() > options.max_tensors {
        return Err(bad(
            "clip.audio.block_count",
            "stored audio blocks/tensors exceed construction bounds",
        ));
    }
    let hidden = size(i, "clip.audio.embedding_length")?;
    let heads = size(i, "clip.audio.attention.head_count")?;
    let n_mel = opt_size(i, "clip.audio.num_mel_bins")?
        .or(opt_size(i, "clip.audio.n_mel")?)
        .unwrap_or(80);
    let sample_rate = opt_size(i, "clip.audio.sample_rate")?.unwrap_or(16_000) as u32;
    let n_fft = opt_size(i, "clip.audio.n_fft")?.unwrap_or(400);
    let hop_length = opt_size(i, "clip.audio.hop_length")?.unwrap_or(160);
    let stack_factor = opt_size(i, "clip.audio.projector.stack_factor")?
        .or(opt_size(i, "clip.audio.stack_factor")?)
        .unwrap_or(match proj_type.as_str() {
            "ultravox" => 8,
            "voxtral" | "voxtral_rt" => 4,
            "meralion" => 15,
            _ => 1,
        });

    let eps = opt_number(i, "clip.audio.attention.layer_norm_epsilon")?
        .or(opt_number(
            i,
            "clip.audio.attention.layer_norm_rms_epsilon",
        )?)
        .unwrap_or(1e-5);
    let proj_eps = if proj_type == "ultravox" { 1e-6 } else { eps };

    let is_scoped_projector = |name: &str| name.starts_with("mm.a.");
    let is_unscoped_projector = |name: &str| name.starts_with("mm.") && !is_scoped_projector(name);
    if has_vision && !i.tensors.keys().any(|name| is_scoped_projector(name)) {
        return Err(bad(
            "mm.a.*",
            "a combined vision/audio companion requires audio-scoped projector weights; unscoped mm.* weights belong to vision. Use the complete scoped companion",
        ));
    }
    let mut tensors = BTreeMap::new();
    for (name, t) in &i.tensors {
        if has_vision
            && (name.starts_with("v.")
                || name.starts_with("resampler.")
                || is_unscoped_projector(name))
        {
            continue;
        }
        tensors.insert(
            name.clone(),
            TensorBinding {
                name: name.clone(),
                storage_dtype: t.storage.dtype,
                storage_shape: t.storage.shape.clone(),
                logical_shape: t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone(),
                packed_format: t.packed_format.map(String::from),
            },
        );
    }

    let default_norm = match proj_type.as_str() {
        "gemma4a" | "gemma4ua" | "voxtral_rt" => NormKind::RmsNorm,
        _ => NormKind::LayerNorm,
    };
    let (stem, projector) = if let Some(frames) = qwen2a_mel_frames {
        if stack_factor != 1 {
            return Err(bad(
                "clip.audio.projector.stack_factor",
                "Qwen2A has no frame stacking; use the original projector contract",
            ));
        }
        let positions = tensor_shape(&tensors, "a.position_embd.weight")?;
        if !matches!(positions, [capacity, width] if *width == hidden && frames >= 3 && frames.div_ceil(2) <= *capacity)
        {
            return Err(bad(
                "a.position_embd.weight",
                &format!(
                    "Qwen2A mel_frames={frames} requires at least one pooled row and {} learned position rows of width {hidden}; got {positions:?}. Select a nonempty frame count in the source capacity",
                    frames.div_ceil(2)
                ),
            ));
        }
        let steps = frames.div_ceil(2);
        const DENSE_ATTENTION_BYTES: usize = 512 * 1024 * 1024;
        // Bound raw scores, scaled scores and probabilities for one batch row.
        let scratch = steps.checked_mul(steps).and_then(|cells| {
            heads
                .checked_mul(3 * size_of::<f32>())
                .and_then(|bytes_per_cell| cells.checked_mul(bytes_per_cell))
        });
        if scratch.is_none_or(|bytes| bytes > DENSE_ATTENTION_BYTES) {
            return Err(bad(
                "Qwen2A dense attention",
                &format!(
                    "mel_frames={frames} produces {steps} attention rows with {heads} heads, requiring {} for batch-one FP32 score intermediates and exceeding the {DENSE_ATTENTION_BYTES}-byte feasibility limit; use fewer mel frames",
                    scratch.map_or_else(
                        || "more bytes than the platform can address".to_owned(),
                        |bytes| format!("{bytes} bytes")
                    ),
                ),
            ));
        }
        for (conv, channels) in [(1, n_mel), (2, hidden)] {
            let weight = format!("a.conv1d.{conv}.weight");
            let dims = tensor_shape(&tensors, &weight)?;
            if dims != [hidden, channels, 3] {
                return Err(bad(
                    &weight,
                    &format!(
                        "Qwen2A expects [{hidden}, {channels}, 3] for padding 1, got {dims:?}; use the original convolution"
                    ),
                ));
            }
            tensor_shape(&tensors, &format!("a.conv1d.{conv}.bias"))?;
        }
        let projection = req_linear(&tensors, "mm.a.fc")?;
        tensor_shape(&tensors, "mm.a.fc.bias")?;
        (
            AudioStem::WhisperConv1d {
                conv1_weight: "a.conv1d.1.weight".into(),
                conv1_bias: Some("a.conv1d.1.bias".into()),
                conv2_weight: "a.conv1d.2.weight".into(),
                conv2_bias: Some("a.conv1d.2.bias".into()),
                column_bias: true,
            },
            AudioProjector::SingleLinear {
                stack_factor,
                norm: None,
                projection,
            },
        )
    } else {
        (
            resolve_stem(&tensors, &proj_type)?,
            resolve_audio_projector(&tensors, &proj_type, stack_factor)?,
        )
    };

    let ffn_act = match proj_type.as_str() {
        "conformer"
        | "parakeet"
        | "granite_speech"
        | "cohere_asr_v2"
        | "lfm2a"
        | "d1omni_a"
        | "nemotron_transcribe" => Activation::Silu,
        _ => Activation::GeluErf,
    };

    // Leave nonreference block extensions unbound for Qwen2A. The model
    // resolver rejects any source tensor not used by the selected topology.
    let extensions = qwen2a_mel_frames.is_none().then_some(&tensors);
    let mut layers = Vec::with_capacity(count);
    for il in 0..count {
        let s = format!("a.blk.{il}");
        let norm1 = req_norm(&tensors, &format!("{s}.ln1"), default_norm)?;
        let norm2 = req_norm(&tensors, &format!("{s}.ln2"), default_norm)?;
        let attention = if let Some(qkv) = opt_linear(&tensors, &format!("{s}.attn_qkv")) {
            AttentionWeights::Fused { qkv }
        } else {
            AttentionWeights::Separate {
                query: req_linear(&tensors, &format!("{s}.attn_q"))?,
                key: req_linear(&tensors, &format!("{s}.attn_k"))?,
                value: req_linear(&tensors, &format!("{s}.attn_v"))?,
            }
        };
        let attention_output = opt_linear(&tensors, &format!("{s}.attn_out"))
            .or_else(|| opt_linear(&tensors, &format!("{s}.attn_output")))
            .ok_or_else(|| bad(&format!("{s}.attn_out.weight"), "audio attn_out missing"))?;
        let ffn = if let Some(gate) = opt_linear(&tensors, &format!("{s}.ffn_gate")) {
            FfnWeights::Gated {
                gate,
                up: req_linear(&tensors, &format!("{s}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{s}.ffn_down"))?,
                activation: Activation::Silu,
            }
        } else {
            FfnWeights::TwoLayer {
                up: req_linear(&tensors, &format!("{s}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{s}.ffn_down"))?,
                activation: ffn_act,
            }
        };
        let extra_norm = |suffix| {
            extensions.and_then(|tensors| opt_norm(tensors, &format!("{s}.{suffix}"), default_norm))
        };
        let extra_linear =
            |suffix| extensions.and_then(|tensors| opt_linear(tensors, &format!("{s}.{suffix}")));
        let macaron_ffn = extra_linear("ffn_up_1")
            .zip(extra_linear("ffn_down_1"))
            .map(|(u, dn)| FfnWeights::TwoLayer {
                up: u,
                down: dn,
                activation: ffn_act,
            });
        let extra_weight = |suffix| {
            extensions.and_then(|tensors| {
                let key = format!("{s}.{suffix}");
                tensors.contains_key(&key).then_some(key)
            })
        };

        layers.push(AudioLayerWeights {
            norm1,
            attention,
            attention_output,
            norm2,
            ffn,
            macaron_norm: extra_norm("ffn_norm_1"),
            macaron_ffn,
            conv_norm: extra_norm("conv_norm"),
            conv_pw1: extra_linear("conv_pw1"),
            conv_dw_weight: extra_weight("conv_dw.weight"),
            conv_dw_bias: extra_weight("conv_dw.bias"),
            conv_pw2: extra_linear("conv_pw2"),
            final_norm: extra_norm("norm_out"),
        });
    }

    let position_embedding = tensors
        .contains_key("a.position_embd.weight")
        .then(|| "a.position_embd.weight".to_string());
    let rope_theta = opt_number(i, "clip.audio.rope.freq_base")?.or_else(|| {
        if position_embedding.is_none()
            && matches!(
                proj_type.as_str(),
                "gemma4a" | "gemma4ua" | "voxtral_rt" | "cohere_asr_v2" | "mimo_audio"
            )
        {
            Some(10_000.0)
        } else {
            None
        }
    });

    let post_norm = opt_norm(&tensors, "a.post_ln", default_norm)
        .or_else(|| opt_norm(&tensors, "a.norm", default_norm));
    if qwen2a_mel_frames.is_some() {
        if rope_theta.is_some() {
            return Err(bad(
                "clip.audio.rope.freq_base",
                "Qwen2A uses learned positions without rotary; use the original contract",
            ));
        }
        for key in ["a.post_ln.weight", "a.post_ln.bias"] {
            tensor_shape(&tensors, key)?;
        }
        for (il, layer) in layers.iter().enumerate() {
            if !matches!(&layer.attention, AttentionWeights::Separate { query, key, value }
                if query.bias.is_some() && key.bias.is_none() && value.bias.is_some())
                || !matches!(&layer.ffn, FfnWeights::TwoLayer { up, down, .. }
                    if up.bias.is_some() && down.bias.is_some())
                || layer.norm1.bias.is_none()
                || layer.norm2.bias.is_none()
                || layer.attention_output.bias.is_none()
            {
                return Err(bad(
                    &format!("a.blk.{il}"),
                    "Qwen2A needs affine LayerNorm, separate biased Q/V and biasless K, biased attention output and a biased two-layer GELU FFN; use the original transformer block",
                ));
            }
        }
    }
    let declared_projection = opt_size(i, "clip.audio.projection_dim")?;

    let stem_stride = match &stem {
        AudioStem::WhisperConv1d { .. } => 2usize,
        AudioStem::Conv2dSubsample { convs, .. } => {
            convs.iter().fold(1usize, |acc, (_, _, st, _)| {
                acc.saturating_mul((*st).max(1))
            })
        }
        AudioStem::LinearStem { .. } => 1usize,
    };
    let proj_ds = matches!(
        &projector,
        AudioProjector::TwoLayerMlp {
            downsample_conv_w: Some(_),
            ..
        }
    );
    let total_frame_stride = stem_stride
        .saturating_mul(stack_factor.max(1))
        .saturating_mul(if proj_ds || qwen2a_mel_frames.is_some() {
            2
        } else {
            1
        })
        .max(1);

    let preprocess_kind = match proj_type.as_str() {
        "mimo_audio" => AudioPreprocessKind::HtkNaturalLogMel,
        "gemma4ua" => AudioPreprocessKind::RawWaveform,
        _ => AudioPreprocessKind::WhisperLogMel,
    };

    let def = AudioMmprojDefinition {
        n_mel,
        hidden,
        heads,
        epsilon: eps,
        projector_epsilon: proj_eps,
        stem,
        position_embedding,
        rope_theta,
        post_norm,
        layers,
        average_pool_before_post_norm: qwen2a_mel_frames.is_some(),
        projector,
        declared_projection,
        tensors,
        allowed_extra_prefixes: Vec::new(),
    };

    let resolved = audio_mmproj::resolve(def, options.max_layers, options.max_tensors).map_err(
        |error| match (qwen2a_mel_frames, error) {
            (Some(_), MobiusError::InvalidArgument(detail)) => bad(
                "Qwen2A projector",
                &format!("{detail}; use tensors from the original Qwen2A transformer contract"),
            ),
            (_, error) => error,
        },
    )?;
    Ok(ResolvedAudio {
        module: AudioMmprojModel::new(resolved),
        audio: AudioContract {
            kind: preprocess_kind,
            sample_rate,
            n_mel,
            n_fft,
            hop_length,
            stack_factor,
            total_frame_stride,
        },
        projector_type: proj_type,
    })
}

pub fn build(i: &GgufIndex<'_>, options: BuildOptions) -> Result<BuiltAudio> {
    let resolved = resolve(i, options)?;
    let mut model = resolved.module.build(Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    })?;
    package_functions::package_gguf_functions(&mut model.artifact.graph)?;
    Ok(BuiltAudio {
        model,
        audio: resolved.audio,
    })
}

/// Build only the Qwen2A projector for a fixed number of preprocessed mel frames.
///
/// The caller supplies Float32 `[1, n_mel, mel_frames]` features. This does not
/// admit encoded-audio requests or validate waveform preprocessing.
/// The dense attention feasibility limit is independent of learned position
/// capacity and graph construction limits; it is not a total memory guarantee.
pub fn build_qwen2a_for_mel_frames(
    i: &GgufIndex<'_>,
    options: BuildOptions,
    mel_frames: usize,
) -> Result<BuiltQwen2aAudio> {
    let resolved = resolve_audio(i, options, Some(mel_frames))?;
    let mut model = resolved.module.build_with_frames(
        Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        Some(mel_frames),
    )?;
    package_functions::package_gguf_functions(&mut model.artifact.graph)?;
    Ok(BuiltQwen2aAudio {
        model,
        projected_frames: mel_frames.div_ceil(2) / 2,
    })
}
