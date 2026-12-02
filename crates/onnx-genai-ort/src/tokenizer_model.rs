//! Runtime model dispatch preserves HF programs and explicit GGUF score facts.
use super::gguf_sentencepiece::ScoredSentencePiece;
use serde::{Deserialize, Deserializer, Serialize, Serializer, ser::SerializeStruct};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use tokenizers::{
    AddedToken, Model, Token, Trainer,
    models::{ModelWrapper, TrainerWrapper},
};

#[derive(Clone, Debug)]
pub enum RuntimeModel {
    HuggingFace(Box<ModelWrapper>),
    SentencePiece(ScoredSentencePiece),
    GgufByteBpe(crate::GgufByteBpe),
}
impl Serialize for RuntimeModel {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::HuggingFace(model) => model.serialize(serializer),
            Self::GgufByteBpe(model) => model.serialize(serializer),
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
impl<'de> Deserialize<'de> for RuntimeModel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("type").and_then(|v| v.as_str()) == Some("GgufByteBPE") {
            return crate::GgufByteBpe::deserialize(value)
                .map(Self::GgufByteBpe)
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
            serde_json::from_value(value)
                .map(Self::HuggingFace)
                .map_err(serde::de::Error::custom)
        }
    }
}
impl Model for RuntimeModel {
    type Trainer = RuntimeTrainer;
    fn tokenize(&self, text: &str) -> tokenizers::Result<Vec<Token>> {
        match self {
            Self::HuggingFace(m) => m.tokenize(text),
            Self::GgufByteBpe(m) => m.encoder().tokenize(text),
            Self::SentencePiece(m) => Ok(m
                .tokenize_normalized(text)
                .into_iter()
                .map(|(id, offsets)| {
                    Token::new(
                        id,
                        m.id_to_token(id)
                            .expect("constructor resolves every byte and vocabulary ID"),
                        offsets,
                    )
                })
                .collect()),
        }
    }
    fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(m) => m.token_to_id(token),
            Self::GgufByteBpe(m) => m.encoder().token_to_id(token),
            Self::SentencePiece(m) => m.token_to_id(token),
        }
    }
    fn id_to_token(&self, id: u32) -> Option<String> {
        match self {
            Self::HuggingFace(m) => m.id_to_token(id),
            Self::GgufByteBpe(m) => m.encoder().id_to_token(id),
            Self::SentencePiece(m) => m.id_to_token(id),
        }
    }
    fn get_vocab(&self) -> HashMap<String, u32> {
        match self {
            Self::HuggingFace(m) => m.get_vocab(),
            Self::GgufByteBpe(m) => m.encoder().get_vocab(),
            Self::SentencePiece(m) => m.get_vocab(),
        }
    }
    fn get_vocab_size(&self) -> usize {
        match self {
            Self::HuggingFace(m) => m.get_vocab_size(),
            Self::GgufByteBpe(m) => m.encoder().get_vocab_size(),
            Self::SentencePiece(m) => m.len(),
        }
    }
    fn save(&self, folder: &Path, prefix: Option<&str>) -> tokenizers::Result<Vec<PathBuf>> {
        match self {Self::HuggingFace(m)=>m.save(folder,prefix),Self::SentencePiece(_) | Self::GgufByteBpe(_)=>Err("declared GGUF vocabulary is inference-only; persist the declared GGUF source instead of training or exporting HF model files".into())}
    }
    fn get_trainer(&self) -> Self::Trainer {
        match self {
            Self::HuggingFace(m) => RuntimeTrainer::HuggingFace(Box::new(m.get_trainer())),
            Self::SentencePiece(_) | Self::GgufByteBpe(_) => RuntimeTrainer::InferenceOnly,
        }
    }
}
pub enum RuntimeTrainer {
    HuggingFace(Box<TrainerWrapper>),
    InferenceOnly,
}
impl Trainer for RuntimeTrainer {
    type Model = RuntimeModel;
    fn should_show_progress(&self) -> bool {
        match self {
            Self::HuggingFace(t) => t.should_show_progress(),
            Self::InferenceOnly => false,
        }
    }
    fn train(&self, model: &mut RuntimeModel) -> tokenizers::Result<Vec<AddedToken>> {
        match (self,model){(Self::HuggingFace(t),RuntimeModel::HuggingFace(m))=>t.train(m),_=>Err("declared GGUF tokenizer cannot be trained by an HF trainer; train upstream and provide a complete GGUF vocabulary".into())}
    }
    fn feed<I, S, F>(&mut self, iterator: I, process: F) -> tokenizers::Result<()>
    where
        I: Iterator<Item = S> + Send,
        S: AsRef<str> + Send,
        F: Fn(&str) -> tokenizers::Result<Vec<String>> + Sync,
    {
        match self {Self::HuggingFace(t)=>t.feed(iterator,process),Self::InferenceOnly=>Err("declared GGUF tokenizer is inference-only; provide trained score metadata rather than a training corpus".into())}
    }
}
