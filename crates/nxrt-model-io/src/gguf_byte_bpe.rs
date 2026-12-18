//! An explicitly declared GGUF byte-BPE encoder with token-event semantics.
use crate::{TokenEventDecodePolicy, TokenEventKind};
use serde::{Deserialize, Deserializer, Serialize, Serializer, ser::SerializeStruct};
use std::sync::Arc;
use tokenizers::{Model, models::ModelWrapper};

#[derive(Clone, Debug)]
pub struct GgufByteBpe {
    encoder: Box<ModelWrapper>,
    tokens: Arc<[Arc<str>]>,
    policy: Arc<TokenEventDecodePolicy>,
    byte_bounds: crate::token_event_decode::TokenEventByteBounds,
}
impl GgufByteBpe {
    fn new(
        encoder: ModelWrapper,
        tokens: Vec<String>,
        policy: TokenEventDecodePolicy,
    ) -> Result<Self, String> {
        let ModelWrapper::BPE(bpe) = &encoder else {
            return Err("declared GGUF byte-BPE requires its actual BPE encoder, not another model algorithm; restore the encoder contract".into());
        };
        if bpe.byte_fallback {
            return Err("declared GGUF byte-BPE encoder enables BYTE fallback; select the declared fallback algorithm instead".into());
        }
        if bpe.dropout.is_some_and(|value| value != 0.0)
            || bpe
                .continuing_subword_prefix
                .as_ref()
                .is_some_and(|prefix| !prefix.is_empty())
            || bpe
                .end_of_word_suffix
                .as_ref()
                .is_some_and(|suffix| !suffix.is_empty())
        {
            return Err("declared GGUF byte-BPE encoder requires deterministic merges without continuing_subword_prefix/end_of_word_suffix; use an explicit HF tokenizer for another encoding algorithm".into());
        }
        let count = tokens.len();
        if count == 0 || u32::try_from(count).is_err() || encoder.get_vocab_size() != count {
            return Err(format!(
                "declared GGUF byte-BPE encoder, lexical inventory and token-kind policy disagree on {count} rows; restore the complete dense vocabulary"
            ));
        }
        policy.validate_inventory(count)?;
        for byte in 0..=u8::MAX {
            let symbol = alphabet_symbol(byte).to_string();
            if encoder.token_to_id(&symbol).is_none() {
                return Err(format!(
                    "declared GGUF byte-BPE inventory lacks the alphabet symbol for byte {byte}; restore its complete byte alphabet"
                ));
            }
        }
        let (mut maximum, mut rendered_total, mut spelling_total) = (0usize, 0usize, 0usize);
        for (id, token) in tokens.iter().enumerate() {
            if encoder.token_to_id(token) != Some(id as u32) {
                return Err(format!(
                    "GGUF byte-BPE lexical spelling {token:?} at ID {id} differs from its actual encoder; restore matching vocabulary IDs"
                ));
            }
            let rendered = match policy.token_types[id] {
                TokenEventKind::Normal => normal_piece_len(token)?,
                TokenEventKind::Unused => 0,
                _ => token.len(),
            };
            maximum = maximum.max(rendered);
            rendered_total = rendered_total.checked_add(rendered).ok_or_else(|| {
                "byte-BPE rendered vocabulary byte count overflows; reduce vocabulary size"
                    .to_owned()
            })?;
            spelling_total = spelling_total.checked_add(token.len()).ok_or_else(|| {
                "byte-BPE spelling byte count overflows; reduce vocabulary size".to_owned()
            })?;
            if policy.token_types[id] == TokenEventKind::Byte {
                return Err(format!(
                    "GGUF byte-BPE ID {id} declares BYTE fallback; use the matching declared fallback algorithm rather than a byte-alphabet encoder"
                ));
            }
        }
        Ok(Self {
            encoder: Box::new(encoder),
            tokens: tokens.into_iter().map(Arc::from).collect(),
            policy: Arc::new(policy),
            byte_bounds: crate::token_event_decode::TokenEventByteBounds {
                maximum,
                rendered_total,
                spelling_total,
            },
        })
    }
    pub(crate) fn encoder(&self) -> &ModelWrapper {
        &self.encoder
    }
}
impl Serialize for GgufByteBpe {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("GgufByteBPE", 4)?;
        state.serialize_field("type", "GgufByteBPE")?;
        state.serialize_field("encoder", &self.encoder)?;
        state.serialize_field("tokens", &TokenSpellings(&self.tokens))?;
        state.serialize_field("decode_policy", self.policy.as_ref())?;
        state.end()
    }
}
impl<'de> Deserialize<'de> for GgufByteBpe {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            #[serde(rename = "type")]
            kind: String,
            encoder: ModelWrapper,
            tokens: Vec<String>,
            decode_policy: TokenEventDecodePolicy,
        }
        let wire = Wire::deserialize(deserializer)?;
        if wire.kind != "GgufByteBPE" {
            return Err(serde::de::Error::custom(
                "declared GGUF byte-BPE type tag is invalid; restore the explicit encoder contract",
            ));
        }
        Self::new(wire.encoder, wire.tokens, wire.decode_policy).map_err(serde::de::Error::custom)
    }
}
impl crate::token_event_decode::TokenEventLexicon for GgufByteBpe {
    fn policy(&self) -> Option<&TokenEventDecodePolicy> {
        Some(&self.policy)
    }
    fn vocabulary_len(&self) -> usize {
        self.tokens.len()
    }
    fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|v| v.as_ref())
    }
    fn byte_bounds(&self) -> crate::token_event_decode::TokenEventByteBounds {
        self.byte_bounds
    }
    fn normal_bytes(&self, token: &str) -> Result<Vec<u8>, String> {
        decode_normal(token)
    }
}

pub(crate) fn alphabet_symbol(byte: u8) -> char {
    let scalar = match byte {
        0..=32 => 256 + u32::from(byte),
        127..=160 => 162 + u32::from(byte),
        173 => 323,
        _ => u32::from(byte),
    };
    char::from_u32(scalar).expect("the byte-alphabet definition stays below Unicode scalar 324")
}
pub(crate) fn alphabet_byte(scalar: char) -> Option<u8> {
    match scalar as u32 {
        code @ (33..=126 | 161..=172 | 174..=255) => Some(code as u8),
        code @ 256..=288 => Some((code - 256) as u8),
        code @ 289..=322 => Some((code - 162) as u8),
        323 => Some(173),
        _ => None,
    }
}
const UNMAPPED_PREFIX: &[u8] = b"[UNK_BYTE_0x";

fn normal_piece_len(token: &str) -> Result<usize, String> {
    token.chars().try_fold(0usize, |sum, scalar| {
        let bytes = if alphabet_byte(scalar).is_some() {
            1
        } else {
            // Pinned llama_decode_text diagnostic: scalar UTF-8 hex followed
            // by the entire original token, not just the unmapped scalar.
            UNMAPPED_PREFIX
                .len()
                .checked_add(1)
                .and_then(|n| n.checked_add(2 * scalar.len_utf8()))
                .and_then(|n| n.checked_add(token.len()))
                .ok_or_else(|| {
                    "unmapped byte-BPE lexical expansion overflows; reduce token length".to_owned()
                })?
        };
        sum.checked_add(bytes)
            .ok_or_else(|| "byte-BPE lexical output overflows; reduce token length".to_owned())
    })
}
fn decode_normal(token: &str) -> Result<Vec<u8>, String> {
    let length = normal_piece_len(token)?;
    let mut output = Vec::new();
    output.try_reserve_exact(length).map_err(|e| format!("allocate {length} byte-BPE lexical bytes: {e}; release Host memory or reduce token length"))?;
    for scalar in token.chars() {
        if let Some(byte) = alphabet_byte(scalar) {
            output.push(byte);
            continue;
        }
        output.extend_from_slice(UNMAPPED_PREFIX);
        let mut encoded = [0; 4];
        for &byte in scalar.encode_utf8(&mut encoded).as_bytes() {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            output.push(HEX[(byte >> 4) as usize]);
            output.push(HEX[(byte & 15) as usize]);
        }
        output.extend_from_slice(token.as_bytes());
        output.push(b']');
    }
    Ok(output)
}

struct TokenSpellings<'a>(&'a [Arc<str>]);
impl Serialize for TokenSpellings<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|word| word.as_ref()))
    }
}
