use crate::{MobiusError, Result};
use nxrt_loader::{GgufIndex, GgufMetadataValue as M};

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

const SUPPORTED_VISION_PROJECTORS: &[&str] = &[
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

const SUPPORTED_AUDIO_PROJECTORS: &[&str] = &[
    "whisper",
    "ultravox",
    "qwen2a",
    "qwen3a",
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

#[derive(Clone, Copy)]
pub(super) enum ProjectorRole {
    Vision,
    Audio,
}

impl ProjectorRole {
    fn key(self) -> &'static str {
        match self {
            Self::Vision => "clip.vision.projector_type",
            Self::Audio => "clip.audio.projector_type",
        }
    }

    fn resolve<'a>(self, index: &GgufIndex<'a>) -> Result<Option<&'a str>> {
        self.resolve_selector(index, false)
    }

    fn resolve_selector<'a>(
        self,
        index: &GgufIndex<'a>,
        preprocessed_qwen2a: bool,
    ) -> Result<Option<&'a str>> {
        const SHARED: &str = "clip.projector_type";
        let key = self.key();
        let selected = index
            .metadata
            .get(key)
            .map(|value| (key, value))
            .or_else(|| index.metadata.get(SHARED).map(|value| (SHARED, value)));
        let Some((field, value)) = selected else {
            return Ok(None);
        };
        let M::String(name) = value else {
            return Err(MobiusError::InvalidArgument(format!(
                "mmproj {field} must be a projector type string, got {value:?}; restore the declared selector"
            )));
        };
        let (supported, omni_role) = match self {
            Self::Vision => (SUPPORTED_VISION_PROJECTORS, "qwen2.5vl_merger"),
            Self::Audio => (SUPPORTED_AUDIO_PROJECTORS, "qwen2a"),
        };
        // Only the shared legacy selector names the combination.
        let resolved = match (*name, field) {
            ("qwen2.5o", SHARED) => omni_role,
            ("qwen2.5o", _) => {
                return Err(MobiusError::InvalidArgument(format!(
                    "mmproj {field} cannot use shared-only selector qwen2.5o; use clip.projector_type for the legacy combination or declare the actual modality projector"
                )));
            }
            (name, _) => name,
        };
        if matches!(self, Self::Audio) && resolved == "qwen2a" && !preprocessed_qwen2a {
            return Err(MobiusError::InvalidArgument(format!(
                "mmproj {field}={name:?} selects Qwen2A audio, which requires the a.conv1d.1/2 stem, stride-2 average pooling and exact feature counts; automatic companion admission does not yet bind that request geometry. Use the fixed-mel projector task or select a supported serving companion"
            )));
        }
        if !supported.contains(&resolved) {
            return Err(MobiusError::InvalidArgument(format!(
                "mmproj {field} declares unsupported projector {name:?} for {key}; select a companion with a supported projector for that role"
            )));
        }
        Ok(Some(resolved))
    }

    pub(super) fn require_preprocessed_qwen2a(index: &GgufIndex<'_>) -> Result<()> {
        let declared = Self::Audio.resolve_selector(index, true)?;
        if declared != Some("qwen2a") {
            return Err(MobiusError::InvalidArgument(format!(
                "fixed-mel Qwen2A projector requires a declared Qwen2A audio role, got {declared:?}; select the matching original companion"
            )));
        }
        Ok(())
    }

    pub(super) fn require<'a>(self, index: &GgufIndex<'a>) -> Result<&'a str> {
        self.resolve(index)?.ok_or_else(|| {
            MobiusError::InvalidArgument(format!(
                "mmproj is missing {} and clip.projector_type; restore the declared projector selector",
                self.key()
            ))
        })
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
            if vision {
                ProjectorRole::Vision.resolve(index)?;
            }
            if audio {
                ProjectorRole::Audio.resolve(index)?;
            }
            match (vision, audio) {
                (true, true) => return Ok(MmprojFrontend::VisionAndAudio),
                (true, false) => return Ok(MmprojFrontend::Vision),
                (false, true) => return Ok(MmprojFrontend::Audio),
                (false, false) => {}
            }
        }
    }
    Err(MobiusError::InvalidArgument(format!(
        "mmproj has no registered source frontend (architecture={:?}, vision={:?}, audio={:?}, audio generation={:?}, text={:?}, vision projector={:?}, audio projector={:?}, shared projector={:?}, audio generation projector={:?}); select a complete supported vision, audio, vision+audio, or realtime audio companion",
        get("general.architecture"),
        get("clip.has_vision_encoder"),
        get("clip.has_audio_encoder"),
        get("clip.has_gen_audio_encoder"),
        get("clip.has_text_encoder"),
        get("clip.vision.projector_type"),
        get("clip.audio.projector_type"),
        get("clip.projector_type"),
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

    #[test]
    fn legacy_omni_resolves_vision_but_refuses_unsupported_audio() {
        let mut index = GgufIndex {
            tensors: BTreeMap::new(),
            metadata: BTreeMap::from([
                ("general.architecture", M::String("clip")),
                ("clip.has_vision_encoder", M::Bool(true)),
                ("clip.has_audio_encoder", M::Bool(true)),
                ("clip.projector_type", M::String("qwen2.5o")),
            ]),
        };
        assert_eq!(
            ProjectorRole::Vision.require(&index).unwrap(),
            "qwen2.5vl_merger"
        );
        let error = mmproj_frontend(&index).unwrap_err().to_string();
        assert!(
            error.contains("clip.projector_type")
                && error.contains("Qwen2A")
                && error.contains("stride-2 average pooling"),
            "{error}"
        );
        index
            .metadata
            .insert("clip.audio.projector_type", M::String("qwen2a"));
        let error = ProjectorRole::Audio
            .require(&index)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("clip.audio.projector_type") && error.contains("a.conv1d.1/2"),
            "{error}"
        );

        index
            .metadata
            .insert("clip.vision.projector_type", M::String("qwen2.5o"));
        let error = mmproj_frontend(&index).unwrap_err().to_string();
        assert!(
            error.contains("clip.vision.projector_type") && error.contains("shared-only"),
            "{error}"
        );

        index
            .metadata
            .insert("clip.vision.projector_type", M::String("mlp"));
        index
            .metadata
            .insert("clip.audio.projector_type", M::String("whisper"));
        assert_eq!(
            mmproj_frontend(&index).unwrap(),
            MmprojFrontend::VisionAndAudio
        );
        assert_eq!(ProjectorRole::Vision.require(&index).unwrap(), "mlp");
        assert_eq!(ProjectorRole::Audio.require(&index).unwrap(), "whisper");
        index
            .metadata
            .insert("clip.audio.projector_type", M::Bool(true));
        let error = mmproj_frontend(&index).unwrap_err().to_string();
        assert!(
            error.contains("clip.audio.projector_type") && error.contains("string"),
            "{error}"
        );
    }
}
