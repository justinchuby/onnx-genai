use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};

/// Registered task frontends for an admitted projector source, not decoder families.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MmprojFrontend {
    Vision,
    RealtimeAudio,
}

pub fn mmproj_frontend(index: &GgufIndex<'_>) -> Result<MmprojFrontend> {
    let get = |key| index.metadata.get(key);
    if matches!(get("general.architecture"), Some(M::String("clip"))) {
        let vision = get("clip.has_vision_encoder");
        let audio = get("clip.has_audio_encoder");
        let speech = get("clip.has_gen_audio_encoder");
        let text = get("clip.has_text_encoder");
        // A registered audio encoder/decoder pair can select its own roles from
        // a multimodal container. The vision frontend requires vision-only roles.
        if matches!(audio, Some(M::Bool(true)))
            && matches!(speech, Some(M::Bool(true)))
            && matches!(get("clip.audio.projector_type"), Some(M::String("lfm3a")))
            && matches!(
                get("clip.gen.audio.projector_type"),
                Some(M::String("lfm3a_gen"))
            )
        {
            return Ok(MmprojFrontend::RealtimeAudio);
        }

        if matches!(vision, Some(M::Bool(true)))
            && [audio, speech, text]
                .into_iter()
                .all(|flag| matches!(flag, None | Some(M::Bool(false))))
        {
            return Ok(MmprojFrontend::Vision);
        }
    }
    Err(MobiusError::InvalidArgument(format!(
        "mmproj has no registered source frontend (architecture={:?}, vision={:?}, audio={:?}, audio generation={:?}, text={:?}, audio projector={:?}, audio generation projector={:?}); select a complete supported vision-only CLIP or realtime audio companion",
        get("general.architecture"),
        get("clip.has_vision_encoder"),
        get("clip.has_audio_encoder"),
        get("clip.has_gen_audio_encoder"),
        get("clip.has_text_encoder"),
        get("clip.audio.projector_type"),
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
}
