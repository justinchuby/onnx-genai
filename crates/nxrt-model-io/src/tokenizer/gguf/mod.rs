//! Vocabulary import and inference-only models declared by GGUF assets.
mod byte_bpe;
pub(super) mod vocabulary;
mod whitespace;
mod wordpiece;
pub(crate) use whitespace::Whitespace;
pub(super) use wordpiece::WordPieceEvents;
mod sentencepiece;
pub use byte_bpe::GgufByteBpe;
pub use sentencepiece::ScoredSentencePiece;
use serde::{Deserialize, Deserializer, Serialize, Serializer, ser::SerializeStruct};
use std::collections::HashMap;

pub(super) struct LoadedGgufTokenizer {
    pub(super) tokenizer: crate::Tokenizer,
    pub(super) facts: crate::Result<nxrt_metadata::TokenFacts>,
    pub(super) primary_eos_token_id: Option<u32>,
}

#[derive(Clone)]
pub enum GgufModel {
    SentencePiece(ScoredSentencePiece),
    ByteBpe(GgufByteBpe),
}
impl Serialize for GgufModel {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::ByteBpe(model) => model.serialize(serializer),
            Self::SentencePiece(model) => {
                let (tokens, scores) = model.facts();
                let mut state = serializer.serialize_struct("SentencePieceBPE", 4)?;
                state.serialize_field("type", "SentencePieceBPE")?;
                state.serialize_field("tokens", &tokens)?;
                state.serialize_field("scores", &scores)?;
                state.serialize_field("decode_policy", &model.decoding_policy())?;
                state.end()
            }
        }
    }
}
impl<'de> Deserialize<'de> for GgufModel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("type").and_then(|v| v.as_str()) == Some("GgufByteBPE") {
            return crate::GgufByteBpe::deserialize(value)
                .map(Self::ByteBpe)
                .map_err(serde::de::Error::custom);
        }
        if value.get("type").and_then(|v| v.as_str()) == Some("SentencePieceBPE") {
            #[derive(Deserialize)]
            struct Facts {
                tokens: Vec<String>,
                scores: Vec<f32>,
                #[serde(default)]
                decode_policy: Option<super::token_event_decode::TokenEventDecodePolicy>,
            }
            let facts: Facts = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            let model = ScoredSentencePiece::new(facts.tokens, facts.scores)
                .map_err(serde::de::Error::custom)?;
            let model = if let Some(policy) = facts.decode_policy {
                model
                    .with_decoding_policy(policy)
                    .map_err(serde::de::Error::custom)?
            } else {
                model
            };
            Ok(Self::SentencePiece(model))
        } else {
            Err(serde::de::Error::custom(
                "expected a declared GGUF SentencePieceBPE or GgufByteBPE model",
            ))
        }
    }
}
impl GgufModel {
    pub(crate) fn encode_into(&self, text: &str, ids: &mut Vec<u32>) -> tokenizers::Result<()> {
        match self {
            Self::SentencePiece(m) => ids.extend(m.encode_normalized(text)),
            Self::ByteBpe(m) => {
                let mut tokens = Vec::new();
                m.encoder().encode_into(
                    text,
                    &tokenizers::EncodeOptions::no_specials(),
                    &mut tokens,
                )?;
                ids.extend(tokens.into_iter().map(tokenizers::Token::id));
            }
        }
        Ok(())
    }
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::ByteBpe(m) => m.encoder().token_to_id(token),
            Self::SentencePiece(m) => m.token_to_id(token),
        }
    }
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match self {
            Self::ByteBpe(m) => m.encoder().id_to_token(id),
            Self::SentencePiece(m) => m.id_to_token(id),
        }
    }
    pub fn get_vocab(&self) -> HashMap<String, u32> {
        match self {
            Self::ByteBpe(m) => m.encoder().get_vocab(false).collect(),
            Self::SentencePiece(m) => m.get_vocab(),
        }
    }
    pub fn get_vocab_size(&self) -> usize {
        match self {
            Self::ByteBpe(m) => m.encoder().get_vocab_size(false),
            Self::SentencePiece(m) => m.len(),
        }
    }
}
