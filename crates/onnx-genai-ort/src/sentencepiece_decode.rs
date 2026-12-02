//! Token-event decoding facts, distinct from byte concatenation and UTF-8 projection.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SentencePieceTokenKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}
impl SentencePieceTokenKind {
    pub fn from_gguf(code: u32) -> Result<Self, String> {
        match code {
            1 => Ok(Self::Normal),
            2 => Ok(Self::Unknown),
            3 => Ok(Self::Control),
            4 => Ok(Self::UserDefined),
            5 => Ok(Self::Unused),
            6 => Ok(Self::Byte),
            _ => Err(format!(
                "GGUF token type {code} is not a declared SentencePiece token kind; restore token attributes 1..6"
            )),
        }
    }
    pub fn is_special(self) -> bool {
        matches!(self, Self::Unknown | Self::Control)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SentencePiecePrependScheme {
    Always,
    First,
    Never,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SentencePieceDecodePolicy {
    pub token_types: Vec<SentencePieceTokenKind>,
    pub add_space_prefix: bool,
    pub prepend_scheme: SentencePiecePrependScheme,
    pub add_bos: bool,
    pub add_eos: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub clean_spaces: bool,
}
#[derive(Clone, Copy)]
pub enum SpecialTokenVisibility<'a> {
    Skip,
    Preserve,
    Selected(&'a BTreeSet<u32>),
}
impl SpecialTokenVisibility<'_> {
    pub fn keeps(self, id: u32) -> bool {
        match self {
            Self::Skip => false,
            Self::Preserve => true,
            Self::Selected(ids) => ids.contains(&id),
        }
    }
}
/// Exact three in-place cleanup passes from the pinned upstream byte contract.
pub(super) fn cleanup(bytes: &mut Vec<u8>) {
    let old = bytes.len();
    let mut total = usize::from(old > 0);
    for i in 1..old {
        let x = bytes[i];
        if bytes[i - 1] == b' ' && matches!(x, b'?' | b'!' | b'.' | b',') {
            total -= 1;
        }
        bytes[total] = x;
        total += 1;
    }
    bytes.truncate(total);
    let old = bytes.len();
    let mut total = usize::from(old > 0);
    let mut i = 1;
    while i < old {
        let x = bytes[i];
        if x == b'\'' && i + 1 < old && bytes[i - 1] == b' ' && bytes[i + 1] == b' ' {
            total -= 1;
            i += 1;
            bytes[i] = 0;
        }
        bytes[total] = x;
        total += 1;
        i += 1;
    }
    bytes.truncate(total);
    let old = bytes.len();
    let mut total = usize::from(old > 0);
    for i in 1..old {
        let x = bytes[i];
        if bytes[i - 1] == b' ' && x == b'\'' && i + 1 < old {
            let a = bytes[i + 1];
            if matches!(a, b's' | b'm')
                || (i + 2 < old && matches!((a, bytes[i + 2]), (b'r', b'e') | (b'v', b'e')))
            {
                total -= 1;
            }
        }
        bytes[total] = x;
        total += 1;
    }
    bytes.truncate(total);
}

/// A piece is either a skipped special event or a visible (possibly empty) event.
pub enum TokenEventPiece {
    SkippedSpecial,
    Visible(Vec<u8>),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TokenEventPrefixState {
    initial: bool,
    first_rendered: bool,
}
impl TokenEventPrefixState {
    pub fn observe<'a>(&mut self, piece: &'a TokenEventPiece) -> &'a [u8] {
        match piece {
            TokenEventPiece::SkippedSpecial => {
                self.initial = false;
                &[]
            }
            TokenEventPiece::Visible(bytes) => {
                let strip = (self.initial || self.first_rendered) && bytes.first() == Some(&b' ');
                self.initial = false;
                self.first_rendered = false;
                if strip { &bytes[1..] } else { bytes }
            }
        }
    }
}
/// Resolved token-event semantics, borrowed from the actual immutable model.
pub struct TokenEventDecodeContract<'a> {
    source: &'a super::gguf_sentencepiece::ScoredSentencePiece,
    policy: &'a SentencePieceDecodePolicy,
}
impl<'a> TokenEventDecodeContract<'a> {
    pub(crate) fn new(source: &'a super::gguf_sentencepiece::ScoredSentencePiece) -> Option<Self> {
        source
            .decoding_policy()
            .map(|policy| Self { source, policy })
    }
    pub fn is_special(&self, id: u32) -> Result<bool, String> {
        self.policy.token_types.get(id as usize).copied().map(SentencePieceTokenKind::is_special).ok_or_else(||format!("grammar token {id} is outside the resolved type inventory; supply vocabulary-valid IDs"))
    }
    pub fn bos_token_id(&self) -> Option<u32> {
        self.policy.bos_token_id
    }
    pub fn eos_token_id(&self) -> Option<u32> {
        self.policy.eos_token_id
    }
    pub fn vocab_size(&self) -> usize {
        self.source.len()
    }
    pub fn piece(
        &self,
        id: u32,
        visibility: SpecialTokenVisibility<'_>,
    ) -> Result<TokenEventPiece, String> {
        self.source.decode_piece(id, visibility)
    }
    pub fn prefix_state(&self) -> TokenEventPrefixState {
        TokenEventPrefixState {
            initial: self.policy.add_space_prefix,
            first_rendered: self.policy.prepend_scheme == SentencePiecePrependScheme::First,
        }
    }
    pub fn boundary_role(
        &self,
        id: u32,
        visibility: SpecialTokenVisibility<'_>,
    ) -> TokenEventBoundaryRole {
        TokenEventBoundaryRole {
            remove_first_bos: !visibility.keeps(id)
                && self.policy.add_bos
                && self.policy.bos_token_id == Some(id),
            remove_last_eos: !visibility.keeps(id)
                && self.policy.add_eos
                && self.policy.eos_token_id == Some(id),
        }
    }
    pub fn clean_spaces(&self) -> bool {
        self.policy.clean_spaces
    }
}

/// Boundary roles are independent of lexical token kinds. Only the absolute
/// first BOS and absolute last EOS are removed under the request's policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TokenEventBoundaryRole {
    pub remove_first_bos: bool,
    pub remove_last_eos: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TokenEventBoundaryState {
    first: bool,
    pending_eos: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenEventBoundaryCurrent {
    Observe,
    RemovedBos,
    DeferredEos,
}
#[derive(Clone, Copy, Debug)]
pub struct TokenEventBoundaryAction {
    pub flush_eos: bool,
    pub current: TokenEventBoundaryCurrent,
}
impl Default for TokenEventBoundaryState {
    fn default() -> Self {
        Self {
            first: true,
            pending_eos: false,
        }
    }
}
impl TokenEventBoundaryState {
    pub fn step(&mut self, role: TokenEventBoundaryRole) -> TokenEventBoundaryAction {
        let flush_eos = self.pending_eos;
        self.pending_eos = false;
        let removed_bos = self.first && role.remove_first_bos;
        self.first = false;
        if !removed_bos {
            self.pending_eos = role.remove_last_eos;
        }
        TokenEventBoundaryAction {
            flush_eos,
            current: if removed_bos {
                TokenEventBoundaryCurrent::RemovedBos
            } else if role.remove_last_eos {
                TokenEventBoundaryCurrent::DeferredEos
            } else {
                TokenEventBoundaryCurrent::Observe
            },
        }
    }
    pub fn has_pending_eos(&self) -> bool {
        self.pending_eos
    }
    /// EOF removes the pending last EOS without consuming a rendered event.
    pub fn finish(&mut self) {
        self.pending_eos = false;
    }
}
