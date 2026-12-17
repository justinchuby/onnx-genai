use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};

/// Registered task frontends for an admitted multimodal projector (`mmproj`) source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MmprojFrontend {
    /// Vision encoder + projector sidecar (`clip.has_vision_encoder = true`).
    Vision,
    /// Audio encoder + projector sidecar (`clip.has_audio_encoder = true`).
    Audio,
    /// Combined Vision + Audio sidecar sharing one multimodal `mmproj` container.
    VisionAndAudio,
    /// Full-duplex realtime speech encoder + codec/generation pair (`lfm3a` + `lfm3a_gen`).
    RealtimeAudio,
}

/// All upstream `llama.cpp` `mtmd` vision projector type identifiers supported by
/// the generalized `gguf::clip` vision frontend.
pub const SUPPORTED_VISION_PROJECTORS: &[&str] = &[
    "mlp",
    "mlp_norm",
    "ldp",
    "ldpv2",
    "resampler",
    "adapter",
    "qwen2vl_merger",
    "qwen2.5vl_merger",
    "qwen3vl_merger",
    "ling3vl",
    "step3vl",
    "gemma3",
    "gemma3nv",
    "gemma4v",
    "gemma4uv",
    "phi4",
    "idefics3",
    "pixtral",
    "internvl",
    "llama4",
    "qwen2.5o",
    "lfm2",
    "lfm3vl",
    "d1omni_v",
    "kimivl",
    "paddleocr",
    "lightonocr",
    "cogvlm",
    "janus_pro",
    "dots_ocr",
    "dots3note_v",
    "deepseekocr",
    "deepseekocr2",
    "deepseek4v",
    "deepseek41v",
    "glm4v",
    "glm5v",
    "youtuvl",
    "yasa2",
    "kimik25",
    "kimik31",
    "nemotron_v2_vl",
    "nemotron_omni",
    "exaone4_5",
    "hunyuanvl",
    "hy_v4_flash",
    "minicpmv4_6",
    "minicpmv4_7",
    "minicpm_ocr_1_0",
    "mimovl",
    "magevl",
    "minimax_m3",
    "granite4_vision",
    "muse-glimmer",
    "sensenova_u1",
    "cohere2v",
    "inkling2v",
];

/// All upstream `llama.cpp` `mtmd` audio projector type identifiers supported by
/// the generalized `gguf::audio_mmproj` audio frontend.
pub const SUPPORTED_AUDIO_PROJECTORS: &[&str] = &[
    "whisper",
    "ultravox",
    "qwen2a",
    "qwen3a",
    "qwen2.5o",
    "gemma3na",
    "gemma4a",
    "gemma4ua",
    "voxtral",
    "voxtral_rt",
    "higgs_audio",
    "meralion",
    "musicflamingo",
    "glma",
    "vibevoice_asr",
    "mimo_audio",
    "lfm2a",
    "lfm3a",
    "d1omni_a",
    "dots3note_a",
    "conformer",
    "parakeet",
    "granite_speech",
    "nemotron_transcribe",
    "nemotron_omni",
    "cohere_asr_v2",
    "muse-spark-audio",
    "fish_rt_a",
];

fn resolved_vision_projector<'a>(index: &GgufIndex<'a>) -> Option<&'a str> {
    match index
        .metadata
        .get("clip.vision.projector_type")
        .or_else(|| index.metadata.get("clip.projector_type"))
    {
        Some(M::String(s)) => Some(*s),
        _ => None,
    }
}

fn resolved_audio_projector<'a>(index: &GgufIndex<'a>) -> Option<&'a str> {
    match index
        .metadata
        .get("clip.audio.projector_type")
        .or_else(|| index.metadata.get("clip.projector_type"))
    {
        Some(M::String(s)) => Some(*s),
        _ => None,
    }
}

pub fn mmproj_frontend(index: &GgufIndex<'_>) -> Result<MmprojFrontend> {
    let get = |key| index.metadata.get(key);
    if matches!(get("general.architecture"), Some(M::String("clip"))) {
        let vision = matches!(get("clip.has_vision_encoder"), Some(M::Bool(true)));
        let audio = matches!(get("clip.has_audio_encoder"), Some(M::Bool(true)));
        let speech = matches!(get("clip.has_gen_audio_encoder"), Some(M::Bool(true)));
        let text = matches!(get("clip.has_text_encoder"), Some(M::Bool(true)));
        let gen_audio_proj = get("clip.gen.audio.projector_type");

        // Realtime speech codec+encoder pair requires complete explicit speech role flags.
        if audio
            && speech
            && matches!(get("clip.audio.projector_type"), Some(M::String("lfm3a")))
            && matches!(gen_audio_proj, Some(M::String("lfm3a_gen")))
        {
            return Ok(MmprojFrontend::RealtimeAudio);
        }

        // Fail closed when a realtime speech generation projector is declared without
        // its matching `clip.has_gen_audio_encoder = true` role flag or with an unknown type.
        if gen_audio_proj.is_some() || speech {
            return Err(MobiusError::InvalidArgument(format!(
                "mmproj has no registered source frontend (architecture={:?}, vision={:?}, audio={:?}, audio generation={:?}, text={:?}, audio projector={:?}, audio generation projector={:?}); select a complete supported vision, audio, vision+audio, or realtime audio companion",
                get("general.architecture"),
                get("clip.has_vision_encoder"),
                get("clip.has_audio_encoder"),
                get("clip.has_gen_audio_encoder"),
                get("clip.has_text_encoder"),
                get("clip.audio.projector_type"),
                gen_audio_proj,
            )));
        }

        if !text {
            let vision_ok = !vision
                || resolved_vision_projector(index)
                    .is_none_or(|p| SUPPORTED_VISION_PROJECTORS.contains(&p));
            let audio_ok = !audio
                || resolved_audio_projector(index)
                    .is_none_or(|p| SUPPORTED_AUDIO_PROJECTORS.contains(&p));
            if vision && audio && vision_ok && audio_ok {
                return Ok(MmprojFrontend::VisionAndAudio);
            }
            if vision && !audio && vision_ok {
                return Ok(MmprojFrontend::Vision);
            }
            if audio && !vision && audio_ok {
                return Ok(MmprojFrontend::Audio);
            }
        }
    }
    Err(MobiusError::InvalidArgument(format!(
        "mmproj has no registered source frontend (architecture={:?}, vision={:?}, audio={:?}, audio generation={:?}, text={:?}, vision projector={:?}, audio projector={:?}, audio generation projector={:?}); select a complete supported vision, audio, vision+audio, or realtime audio companion",
        get("general.architecture"),
        get("clip.has_vision_encoder"),
        get("clip.has_audio_encoder"),
        get("clip.has_gen_audio_encoder"),
        get("clip.has_text_encoder"),
        resolved_vision_projector(index),
        resolved_audio_projector(index),
        get("clip.gen.audio.projector_type"),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn mmproj_frontend_routes_by_registered_roles_not_decoder_identity() {
        let mut index = GgufIndex {
            tensors: BTreeMap::new(),
            metadata: BTreeMap::from([
                ("general.architecture", M::String("clip")),
                ("clip.has_vision_encoder", M::Bool(true)),
            ]),
        };
        assert_eq!(mmproj_frontend(&index).unwrap(), MmprojFrontend::Vision);
        index.metadata.extend([
            ("clip.has_audio_encoder", M::Bool(true)),
            ("clip.audio.projector_type", M::String("lfm3a")),
            ("clip.gen.audio.projector_type", M::String("lfm3a_gen")),
        ]);
        let error = mmproj_frontend(&index).unwrap_err().to_string();
        assert!(error.contains("audio generation=None"), "{error}");
        index
            .metadata
            .insert("clip.has_gen_audio_encoder", M::Bool(true));
        assert_eq!(
            mmproj_frontend(&index).unwrap(),
            MmprojFrontend::RealtimeAudio
        );
        index
            .metadata
            .insert("clip.gen.audio.projector_type", M::String("unknown"));
        assert!(
            mmproj_frontend(&index)
                .unwrap_err()
                .to_string()
                .contains("unknown")
        );
    }

    #[test]
    fn mmproj_frontend_routes_audio_and_mixed_vision_audio_containers() {
        let audio_only = GgufIndex {
            tensors: BTreeMap::new(),
            metadata: BTreeMap::from([
                ("general.architecture", M::String("clip")),
                ("clip.has_audio_encoder", M::Bool(true)),
                ("clip.audio.projector_type", M::String("ultravox")),
            ]),
        };
        assert_eq!(mmproj_frontend(&audio_only).unwrap(), MmprojFrontend::Audio);

        let omni = GgufIndex {
            tensors: BTreeMap::new(),
            metadata: BTreeMap::from([
                ("general.architecture", M::String("clip")),
                ("clip.has_vision_encoder", M::Bool(true)),
                ("clip.has_audio_encoder", M::Bool(true)),
                ("clip.vision.projector_type", M::String("gemma4v")),
                ("clip.audio.projector_type", M::String("gemma4a")),
            ]),
        };
        assert_eq!(
            mmproj_frontend(&omni).unwrap(),
            MmprojFrontend::VisionAndAudio
        );
    }
}
