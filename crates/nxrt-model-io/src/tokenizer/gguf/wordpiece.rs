//! Token events backed by the same immutable WordPiece trie as encoding.
use crate::token_event_decode::{TokenEventByteBounds, TokenEventLexicon};
use crate::{TokenEventDecodePolicy, TokenEventKind};
use std::borrow::Cow;

pub(crate) struct WordPieceEvents {
    core: tokenizers::Tokenizer,
    policy: TokenEventDecodePolicy,
    bounds: TokenEventByteBounds,
}

impl WordPieceEvents {
    pub(crate) fn admit_word(&self, bytes: usize) -> tokenizers::Result<()> {
        // tk-encode copies up to the longest piece into a candidate buffer
        // for each match. Each match consumes at least one byte. Limit one
        // uninterrupted call even when there is no request budget.
        const MAX_CANDIDATE_BYTES_PER_WORD: usize = 64 * 1024 * 1024;
        let candidates = bytes.saturating_mul(bytes.min(self.bounds.maximum));
        fancy_regex::budget::charge_external_work(candidates)?;
        if candidates > MAX_CANDIDATE_BYTES_PER_WORD {
            return Err(format!(
                "GGUF WordPiece word of {bytes} bytes with maximum piece length {} can require {candidates} candidate bytes, exceeding {MAX_CANDIDATE_BYTES_PER_WORD}; shorten the uninterrupted word or check the vocabulary for oversized pieces",
                self.bounds.maximum
            ).into());
        }
        Ok(())
    }

    pub(crate) fn validate_model(model: &serde_json::Value) -> Result<(), String> {
        if model["type"] != "WordPiece" || model["continuing_subword_prefix"] != "" {
            return Err("GGUF WordPiece requires an empty continuing_subword_prefix because only word starts carry a marker; restore the original GGUF vocabulary".into());
        }
        let unknown = model["unk_token"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("GGUF WordPiece needs a nonempty unk_token spelling from the vocabulary")?;
        if model["vocab"].get(unknown).is_none() {
            return Err(format!(
                "GGUF WordPiece unk_token {unknown:?} has no vocabulary row; restore the declared unknown token"
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_processor(
        &self,
        processor: &tokenizers::Tokenizer,
    ) -> Result<(), String> {
        let count = self.policy.token_types.len();
        let post = processor.get_post_processor();
        for (name, template) in [("single", post.single()), ("pair", post.pair())] {
            for run in [&template.prefix, &template.infix, &template.suffix] {
                for (token, _) in run.iter() {
                    if token.id() as usize >= count {
                        return Err(format!(
                            "GGUF WordPiece post_processor {name} emits ID {} outside its {count} vocabulary rows; restore the template IDs",
                            token.id()
                        ));
                    }
                }
            }
        }
        if let Some(padding) = processor.get_padding()
            && padding.pad_id as usize >= count
        {
            return Err(format!(
                "GGUF WordPiece padding.pad_id {} is outside its {count} vocabulary rows; supply a vocabulary pad ID",
                padding.pad_id
            ));
        }
        Ok(())
    }

    pub(crate) fn new(
        core: &tokenizers::Tokenizer,
        policy: TokenEventDecodePolicy,
        added: &serde_json::Value,
    ) -> Result<Self, String> {
        policy.validate_inventory(core.get_vocab_size(false))?;
        if policy.prepend_scheme != crate::TokenEventPrependScheme::Never {
            return Err("GGUF WordPiece requires prepend_scheme=never; use add_space_prefix to control initial space removal".into());
        }
        if let Some(id) = policy
            .token_types
            .iter()
            .position(|kind| *kind == TokenEventKind::Byte)
        {
            return Err(format!(
                "GGUF WordPiece token {id} declares unsupported BYTE encoding; supply a WordPiece vocabulary without byte fallback"
            ));
        }
        // The matcher and decoder must agree on which rows are special.
        let mut seen = vec![false; policy.token_types.len()];
        for row in added.as_array().ok_or(
            "GGUF WordPiece requires an added_tokens array matching its declared row kinds",
        )? {
            let id = row["id"]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&id| (id as usize) < seen.len())
                .ok_or("GGUF WordPiece added_tokens entry needs an in-range vocabulary id")?;
            for flag in ["single_word", "lstrip", "rstrip", "normalized", "special"] {
                if !row[flag].is_boolean() {
                    return Err(format!(
                        "GGUF WordPiece added_tokens row {id} needs a boolean {flag}; restore the matching flags"
                    ));
                }
            }
            let kind = policy.token_types[id as usize];
            if std::mem::replace(&mut seen[id as usize], true)
                || !(kind.is_special() || kind == TokenEventKind::UserDefined)
                || row["content"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .and_then(|s| core.token_to_id(s))
                    != Some(id)
                || row["special"].as_bool() != Some(kind.is_special())
            {
                return Err(format!(
                    "GGUF WordPiece added_tokens row {id} conflicts with its {kind:?} vocabulary entry; restore unique IDs, spellings and special flags"
                ));
            }
        }
        for (id, kind) in policy.token_types.iter().enumerate() {
            if (kind.is_special() || *kind == TokenEventKind::UserDefined) && !seen[id] {
                return Err(format!(
                    "GGUF WordPiece added_tokens is missing {kind:?} row {id}; restore the complete declared vocabulary"
                ));
            }
        }
        // Unescaping U+2581 can only shrink the UTF-8 spelling.
        let mut bounds = TokenEventByteBounds {
            maximum: 0,
            rendered_total: 0,
            spelling_total: 0,
        };
        for (token, id) in core.get_vocab(false) {
            let rendered = match policy.token_types[id as usize] {
                TokenEventKind::Normal => token.len() - 2 * token.matches('▁').count(),
                TokenEventKind::Unused => 0,
                _ => token.len(),
            };
            bounds.maximum = bounds.maximum.max(rendered.max(token.len()));
            bounds.spelling_total = bounds.spelling_total.saturating_add(token.len());
            bounds.rendered_total = bounds.rendered_total.saturating_add(rendered);
        }
        Ok(Self {
            core: core.clone(),
            policy,
            bounds,
        })
    }
}

impl TokenEventLexicon for WordPieceEvents {
    fn policy(&self) -> Option<&TokenEventDecodePolicy> {
        Some(&self.policy)
    }
    fn vocabulary_len(&self) -> usize {
        self.policy.token_types.len()
    }
    fn token(&self, id: u32) -> Option<Cow<'_, str>> {
        self.core.id_to_token(id).map(Cow::Owned)
    }
    fn normal_bytes(&self, token: &str) -> Result<Vec<u8>, String> {
        Ok(token.replace('▁', " ").into_bytes())
    }
    fn byte_bounds(&self) -> TokenEventByteBounds {
        self.bounds
    }
}
