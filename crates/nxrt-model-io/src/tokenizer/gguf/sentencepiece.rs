//! Score-driven SentencePiece BPE. Scores choose merges; position breaks ties.
use crate::token_event_decode::{
    SpecialTokenVisibility, TokenEventDecodePolicy, TokenEventKind as Kind,
};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap},
    sync::Arc,
};

#[derive(Clone, Debug)]
pub struct ScoredSentencePiece {
    inventory: Arc<Inventory>,
    decoding: Option<Arc<TokenEventDecodePolicy>>,
}
#[derive(Debug)]
struct Inventory {
    vocabulary: HashMap<Arc<str>, (u32, f32)>,
    tokens: Vec<Arc<str>>,
    bytes: [u32; 256],
    byte_bounds: crate::token_event_decode::TokenEventByteBounds,
}
#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    end: usize,
    previous: Option<usize>,
    next: Option<usize>,
    active: bool,
}
#[derive(Clone, Copy)]
struct Candidate {
    left: usize,
    right: usize,
    bytes: usize,
    score: f32,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Constructor rejects nonfinite scores. IEEE signed zero is a tie.
        if self.score == other.score {
            other.left.cmp(&self.left)
        } else {
            self.score.total_cmp(&other.score)
        }
    }
}
impl ScoredSentencePiece {
    pub fn new(tokens: Vec<String>, scores: Vec<f32>) -> Result<Self, String> {
        if tokens.len() != scores.len() || tokens.is_empty() {
            return Err("SentencePiece token/score cardinalities must match and be nonempty; restore the complete vocabulary".into());
        }
        let total_bytes = tokens
            .iter()
            .try_fold(0usize, |sum, token| sum.checked_add(token.len()))
            .ok_or_else(|| {
                "SentencePiece lexical byte inventory overflows; reduce vocabulary size".to_owned()
            })?;
        let maximum_bytes = tokens.iter().map(String::len).max().unwrap_or(0);
        let mut vocabulary = HashMap::new();
        let mut spellings = Vec::with_capacity(tokens.len());
        for (id, (token, score)) in tokens.into_iter().zip(scores).enumerate() {
            if !score.is_finite() {
                return Err(format!(
                    "SentencePiece token {id} has nonfinite score {score}; restore finite merge priorities"
                ));
            }
            let id = u32::try_from(id).map_err(
                |_| "SentencePiece vocabulary exceeds u32 token IDs; reduce the vocabulary",
            )?;
            let token: Arc<str> = token.into();
            spellings.push(token.clone());
            if vocabulary.insert(token.clone(), (id, score)).is_some() {
                return Err(format!(
                    "SentencePiece vocabulary repeats {token:?}; restore unique token spellings"
                ));
            }
        }
        let mut bytes = [0; 256];
        for (byte, id) in bytes.iter_mut().enumerate() {
            let spelling = format!("<0x{byte:02X}>");
            *id=vocabulary.get(spelling.as_str()).ok_or_else(||format!("SentencePiece vocabulary lacks byte token {spelling}; restore complete byte fallback metadata"))?.0;
        }
        Ok(Self {
            decoding: None,
            inventory: Arc::new(Inventory {
                vocabulary,
                tokens: spellings,
                bytes,
                byte_bounds: crate::token_event_decode::TokenEventByteBounds {
                    maximum: maximum_bytes,
                    rendered_total: total_bytes,
                    spelling_total: total_bytes,
                },
            }),
        })
    }
    fn offer(
        &self,
        text: &str,
        symbols: &[Symbol],
        left: Option<usize>,
        right: Option<usize>,
        queue: &mut BinaryHeap<Candidate>,
    ) {
        let (Some(left), Some(right)) = (left, right) else {
            return;
        };
        let (a, b) = (&symbols[left], &symbols[right]);
        if let Some((_, score)) = self.inventory.vocabulary.get(&text[a.start..b.end]) {
            queue.push(Candidate {
                left,
                right,
                bytes: b.end - a.start,
                score: *score,
            });
        }
    }
    pub fn decoding_policy(&self) -> Option<&TokenEventDecodePolicy> {
        self.decoding.as_deref()
    }
    pub fn with_decoding_policy(mut self, policy: TokenEventDecodePolicy) -> Result<Self, String> {
        policy.validate_inventory(self.len())?;
        for (id, kind) in policy.token_types.iter().enumerate() {
            if *kind == Kind::Byte && !self.inventory.bytes.contains(&(id as u32)) {
                return Err(format!(
                    "SentencePiece BYTE ID {id} has no canonical <0xNN> spelling; restore byte-fallback tokens"
                ));
            }
        }
        self.decoding = Some(Arc::new(policy));
        Ok(self)
    }
    pub fn decode_piece(
        &self,
        id: u32,
        visibility: SpecialTokenVisibility<'_>,
    ) -> Result<crate::token_event_decode::TokenEventPiece, String> {
        crate::token_event_decode::TokenEventDecodeContract::new(self)
            .ok_or_else(|| {
                "token-event decoding policy is absent; restore the declared vocabulary".to_owned()
            })?
            .piece(id, visibility)
    }
    pub fn decode_bytes(
        &self,
        ids: &[u32],
        visibility: SpecialTokenVisibility<'_>,
    ) -> Result<Vec<u8>, String> {
        crate::token_event_decode::TokenEventDecodeContract::new(self)
            .ok_or_else(|| {
                "token-event decoding policy is absent; restore the declared vocabulary".to_owned()
            })?
            .decode_bytes(ids, visibility)
    }
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inventory.vocabulary.get(token).map(|v| v.0)
    }
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inventory
            .tokens
            .get(id as usize)
            .map(ToString::to_string)
    }
    pub fn get_vocab(&self) -> HashMap<String, u32> {
        self.inventory
            .vocabulary
            .iter()
            .map(|(k, v)| (k.to_string(), v.0))
            .collect()
    }
    pub fn is_empty(&self) -> bool {
        self.inventory.tokens.is_empty()
    }
    pub fn len(&self) -> usize {
        self.inventory.tokens.len()
    }
    pub fn facts(&self) -> (Vec<String>, Vec<f32>) {
        self.inventory
            .tokens
            .iter()
            .map(|t| (t.to_string(), self.inventory.vocabulary[t.as_ref()].1))
            .unzip()
    }
    pub fn encode_normalized(&self, text: &str) -> Vec<u32> {
        self.tokenize_normalized(text)
            .into_iter()
            .map(|t| t.0)
            .collect()
    }
    /// Input is already whitespace-escaped and prefix policy has been applied.
    pub fn tokenize_normalized(&self, text: &str) -> Vec<(u32, (usize, usize))> {
        let mut symbols: Vec<_> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, c))| Symbol {
                start,
                end: start + c.len_utf8(),
                previous: i.checked_sub(1),
                next: None,
                active: true,
            })
            .collect();
        if symbols.is_empty() {
            return Vec::new();
        }
        for i in 0..symbols.len() - 1 {
            symbols[i].next = Some(i + 1)
        }
        let mut queue = BinaryHeap::new();
        for i in 1..symbols.len() {
            self.offer(text, &symbols, Some(i - 1), Some(i), &mut queue)
        }
        while let Some(candidate) = queue.pop() {
            let a = symbols[candidate.left];
            let b = symbols[candidate.right];
            if !a.active
                || !b.active
                || a.next != Some(candidate.right)
                || b.end - a.start != candidate.bytes
            {
                continue;
            }
            symbols[candidate.left].end = b.end;
            symbols[candidate.left].next = b.next;
            symbols[candidate.right].active = false;
            if let Some(next) = b.next {
                symbols[next].previous = Some(candidate.left)
            }
            self.offer(text, &symbols, a.previous, Some(candidate.left), &mut queue);
            self.offer(text, &symbols, Some(candidate.left), b.next, &mut queue);
        }
        let mut output = Vec::new();
        let mut next = Some(0);
        while let Some(index) = next {
            let symbol = symbols[index];
            let piece = &text[symbol.start..symbol.end];
            if let Some((id, _)) = self.inventory.vocabulary.get(piece) {
                output.push((*id, (symbol.start, symbol.end)))
            } else {
                output.extend(piece.bytes().enumerate().map(|(i, byte)| {
                    (
                        self.inventory.bytes[usize::from(byte)],
                        (symbol.start + i, symbol.start + i + 1),
                    )
                }))
            }
            next = symbol.next;
        }
        output
    }
}

impl crate::token_event_decode::TokenEventLexicon for ScoredSentencePiece {
    fn policy(&self) -> Option<&TokenEventDecodePolicy> {
        self.decoding_policy()
    }
    fn vocabulary_len(&self) -> usize {
        self.inventory.tokens.len()
    }
    fn token(&self, id: u32) -> Option<std::borrow::Cow<'_, str>> {
        self.inventory
            .tokens
            .get(id as usize)
            .map(|v| std::borrow::Cow::Borrowed(v.as_ref()))
    }
    fn normal_bytes(&self, token: &str) -> Result<Vec<u8>, String> {
        Ok(token.replace('▁', " ").into_bytes())
    }
    fn byte_bounds(&self) -> crate::token_event_decode::TokenEventByteBounds {
        self.inventory.byte_bounds
    }
    fn byte(&self, id: u32) -> Option<u8> {
        self.inventory
            .bytes
            .iter()
            .position(|&value| value == id)
            .map(|v| v as u8)
    }
}
