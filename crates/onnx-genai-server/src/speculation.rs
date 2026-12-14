//! Small owner-resolved wire metadata; no cloned model paths or proposer state.
use onnx_genai_engine::{
    NgramMapConfig, NgramMapKind, NgramModConfig, NgramSimpleConfig, SpeculativeMode,
};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedSpeculation {
    None,
    DraftSimple,
    PromptLookup,
    NgramSimple(NgramSimpleConfig),
    NgramMap(NgramMapConfig),
    NgramMod(NgramModConfig),
    DraftMtp,
    DraftEagle3,
}
impl ResolvedSpeculation {
    pub(crate) fn from_mode(mode: &SpeculativeMode) -> Self {
        match mode {
            SpeculativeMode::None => Self::None,
            SpeculativeMode::DraftModel => Self::DraftSimple,
            SpeculativeMode::PromptLookup { .. } => Self::PromptLookup,
            SpeculativeMode::NgramSimple(config) => Self::NgramSimple(*config),
            SpeculativeMode::NgramMap(config) => Self::NgramMap(*config),
            SpeculativeMode::NgramMod(config) => Self::NgramMod(*config),
            SpeculativeMode::Mtp(_) => Self::DraftMtp,
            SpeculativeMode::Eagle3(_) => Self::DraftEagle3,
            SpeculativeMode::GgufMtp { .. } => Self::DraftMtp,
            SpeculativeMode::GgufEagle3 { .. } => Self::DraftEagle3,
            _ => Self::None,
        }
    }
    pub(crate) fn type_name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DraftSimple => "draft-simple",
            Self::PromptLookup => "prompt-lookup",
            Self::NgramSimple(_) => "ngram-simple",
            Self::NgramMap(config) => config.kind().as_str(),
            Self::NgramMod(_) => "ngram-mod",
            Self::DraftMtp => "draft-mtp",
            Self::DraftEagle3 => "draft-eagle3",
        }
    }
    pub(crate) fn properties(self) -> Value {
        let mut value = json!({"type": self.type_name()});
        if let Self::NgramSimple(config) = self {
            value["size_n"] = json!(config.size_n());
            value["size_m"] = json!(config.size_m());
            value["min_hits"] = json!(config.min_hits());
            value["uses_min_hits"] = json!(false);
        }
        if let Self::NgramMap(config) = self {
            value["size_n"] = json!(config.key_width().get());
            value["size_m"] = json!(config.draft_width().get());
            value["min_hits"] = json!(config.min_hits().authored());
            value["effective_u16_min_hits"] = json!(config.min_hits().effective());
            value["uses_min_hits"] = json!(config.kind() == NgramMapKind::KeyFourValues);
        }
        if let Self::NgramMod(config) = self {
            value["n_match"] = json!(config.key_width().get());
            value["n_min"] = json!(config.minimum_draft().get());
            value["n_max"] = json!(config.maximum_draft().get());
            value["table_entries"] = json!(NgramModConfig::TABLE_ENTRIES);
            value["table_payload_bytes"] = json!(NgramModConfig::TABLE_PAYLOAD_BYTES);
            value["cache_scope"] = json!("native-logical-session");
        }
        if matches!(self, Self::NgramMap(_) | Self::NgramMod(_)) {
            value["verification_requirements"] = json!({"greedy":true,"per_position_logits":true,
                "logit_transforms":false,"constraints":false,"logprobs":false});
        }
        value
    }
}
