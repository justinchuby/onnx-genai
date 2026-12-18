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
    pub(crate) fn new(
        core: &tokenizers::Tokenizer,
        policy: TokenEventDecodePolicy,
    ) -> Result<Self, String> {
        policy.validate_inventory(core.get_vocab_size(false))?;
        if let Some(id) = policy
            .token_types
            .iter()
            .position(|kind| *kind == TokenEventKind::Byte)
        {
            return Err(format!(
                "GGUF WordPiece token {id} declares unsupported BYTE encoding; supply a WordPiece vocabulary without byte fallback"
            ));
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
