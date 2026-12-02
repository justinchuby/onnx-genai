//! Lossless tokenizer pieces for protocol consumers and byte-oriented tooling.
#[cfg(test)]
#[path = "byte_bpe_token_events_tests.rs"]
mod byte_bpe_token_events_tests;

use anyhow::{Context, bail, ensure};
use onnx_genai_llguidance::toktrie::TokTrie;
use onnx_genai_ort::Tokenizer;
use std::{collections::BTreeSet, sync::Arc};
use tokenizers::Decoder as _;
use tokenizers::decoders::DecoderWrapper;

#[derive(Debug, thiserror::Error)]
#[error(
    "incremental token decoding changed an already published prefix; use buffered output or repair the package tokenizer decoder"
)]
pub(crate) struct NonMonotonicText;

/// Whether protocol markers participate in incremental output text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpecialTokenHandling {
    #[default]
    Skip,
    Preserve,
}

pub(crate) const DEFAULT_STREAM_BYTE_LIMIT: usize = 4 * 1024 * 1024;

/// Request-local incremental detokenization state. Retains the decoder's
/// necessary lookbehind rather than repeatedly decoding the whole generation.
/// `try_clone` admits and forks prepared literal workspace for isolated decoding.
#[derive(Default)]
pub struct TokenTextDecoder {
    probability_budget: crate::canonical_decode_bound::TokenPrefixBudget,
    canonical_bound: Option<crate::canonical_decode_bound::CanonicalStreamBound>,
    special_tokens: SpecialTokenHandling,
    preserved_tokens: Arc<BTreeSet<u32>>,
    ids: crate::TokenIds,
    prefix: crate::Utf8Text,
    allocation_scope: Option<crate::ProcessorAllocationScope>,
    prefix_index: usize,
    byte_stream: Option<LiteralTextState>,
    contextual: Option<crate::contextual_decoder::ContextualTextState>,
    byte_stream_checked: bool,
    byte_limit: Option<usize>,
    _preparation: Option<Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
}
#[derive(Clone)]
struct LiteralTextState {
    contract: Arc<crate::byte_stream::ByteStreamContract>,
    state: crate::byte_stream::ByteStreamState,
    utf8: Vec<u8>,
    published: usize,
}
impl LiteralTextState {
    fn text(&mut self, bytes: &[u8], terminal: bool) -> anyhow::Result<String> {
        let mut joined = std::mem::take(&mut self.utf8);
        joined.extend_from_slice(bytes);
        match std::str::from_utf8(&joined) {
            Ok(text)=>Ok(text.to_owned()),
            Err(error) if error.error_len().is_none()&&!terminal=> {
                let split=error.valid_up_to();let text=std::str::from_utf8(&joined[..split])?.to_owned();self.utf8.extend_from_slice(&joined[split..]);Ok(text)
            }
            Err(error)=>Err(error).context("literal Replace byte decoder produced invalid or incomplete UTF-8; repair tokenizer bytes or finish the pending scalar before EOS"),
        }
    }
}
impl TokenTextDecoder {
    #[cfg(test)]
    pub(crate) fn retained_canonical_bytes(&self) -> u64 {
        (self.ids.retained_capacity_bytes() + self.prefix.retained_capacity_bytes()) as u64
    }
    pub(crate) fn probability_budget(&self) -> crate::canonical_decode_bound::TokenPrefixBudget {
        self.probability_budget.clone()
    }
    pub(crate) fn commit_probability_budget(
        &mut self,
        budget: crate::canonical_decode_bound::TokenPrefixBudget,
    ) {
        self.probability_budget = budget;
    }

    /// A prepared literal snapshot owns a separate admitted mutable workspace;
    /// sharing the catalogue never makes a deep state copy allocation-free.
    /// Canonical legacy state remains a separately tracked ownership boundary.
    pub fn try_clone(&self) -> anyhow::Result<Self> {
        let preparation = self
            ._preparation
            .as_ref()
            .map(|prepared| prepared.fork_snapshot())
            .transpose()?;
        Ok(Self {
            probability_budget: self.probability_budget.clone(),
            canonical_bound: self.canonical_bound.clone(),
            special_tokens: self.special_tokens,
            preserved_tokens: self.preserved_tokens.clone(),
            ids: self.ids.clone(),
            prefix: self.prefix.clone(),
            allocation_scope: self.allocation_scope.clone(),
            prefix_index: self.prefix_index,
            byte_stream: self.byte_stream.clone(),
            contextual: self
                .contextual
                .as_ref()
                .map(|state| state.try_clone())
                .transpose()?,
            byte_stream_checked: self.byte_stream_checked,
            byte_limit: self.byte_limit,
            _preparation: preparation,
        })
    }
    pub(crate) fn bind_preparation(
        &mut self,
        prepared: Arc<crate::publication_decoder::PreparedPublicationDecoder>,
    ) {
        self.allocation_scope = Some(prepared.allocation_scope().clone());
        if let Some(contract) = prepared.contract() {
            self.bind_literal_decoder(contract.clone(), prepared.limit());
        } else {
            self.byte_stream = None;
            self.contextual = None;
            self.byte_stream_checked = true;
        }
        self._preparation = Some(prepared);
    }
    fn ensure_contextual_state(&mut self) -> anyhow::Result<()> {
        if self.contextual.is_none()
            && let Some(prepared) = self
                ._preparation
                .as_ref()
                .filter(|prepared| prepared.contextual().is_some() && prepared.contract().is_none())
        {
            self.contextual = Some(prepared.contextual_state()?);
        }
        Ok(())
    }
    fn contextual_terminal_text(&self, ids: &[u32]) -> anyhow::Result<Option<String>> {
        let Some(prepared) = self
            ._preparation
            .as_ref()
            .filter(|prepared| prepared.contextual().is_some())
        else {
            return Ok(None);
        };
        let mut state = prepared.contextual_state()?;
        for &id in ids {
            state.step(id)?;
        }
        state.finish().map(Some)
    }
    pub(crate) fn publication_preparation(
        &self,
    ) -> Option<&Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self._preparation.as_ref()
    }
    pub(crate) fn bind_literal_decoder(
        &mut self,
        contract: Arc<crate::byte_stream::ByteStreamContract>,
        limit: usize,
    ) {
        self.contextual = None;
        self.byte_stream = Some(LiteralTextState {
            state: contract.new_state(),
            contract,
            utf8: Vec::new(),
            published: 0,
        });
        self.byte_stream_checked = true;
        self.byte_limit = Some(limit);
        self._preparation = None;
    }
    pub(crate) fn set_byte_limit(&mut self, limit: usize) -> anyhow::Result<()> {
        ensure!(
            self._preparation
                .as_ref()
                .is_none_or(|prepared| limit <= prepared.limit()),
            "literal publication byte limit {limit} exceeds its prepared workspace; prepare the larger decoder budget before binding it"
        );
        self.byte_limit = Some(limit);
        Ok(())
    }
    pub fn new(
        special_tokens: SpecialTokenHandling,
        scope: &crate::ProcessorAllocationScope,
    ) -> Self {
        Self {
            special_tokens,
            allocation_scope: Some(scope.clone()),
            ..Default::default()
        }
    }
    /// Preserve selected special IDs without changing the shared tokenizer.
    /// Prepare contextual matching and its mutable workspace under the caller's
    /// real finite token/byte budgets and allocation authority. All forks and
    /// terminal decoding share this immutable plan; no hidden governor is made.
    pub fn prepared(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let mut decoder = Self::with_preserved_tokens(&options.effective_preserved_tokens(), scope);
        decoder.set_byte_limit(options.max_constraint_bytes)?;
        if let Some(prepared) = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer, options, scope,
        )? {
            decoder.bind_preparation(prepared);
        }
        Ok(decoder)
    }
    pub fn with_preserved_tokens(
        preserved: &BTreeSet<u32>,
        scope: &crate::ProcessorAllocationScope,
    ) -> Self {
        Self::from_preserved_owner(Arc::new(preserved.clone()), scope)
    }
    pub(crate) fn from_preserved_owner(
        preserved: Arc<BTreeSet<u32>>,
        scope: &crate::ProcessorAllocationScope,
    ) -> Self {
        Self {
            preserved_tokens: preserved,
            allocation_scope: Some(scope.clone()),
            ..Default::default()
        }
    }
    pub(crate) fn allocation_scope(&self) -> anyhow::Result<&crate::ProcessorAllocationScope> {
        self.allocation_scope.as_ref().context("incremental canonical decoder has no request allocation authority; construct it with the actual ProcessorAllocationScope before decoding")
    }
    pub(crate) fn bind_allocation_scope(
        &mut self,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        ensure!(
            self.allocation_scope
                .as_ref()
                .is_none_or(|previous| previous.same_scope(scope)),
            "incremental canonical decoder belongs to another request allocation scope; reset its history before preparing this request"
        );
        self.allocation_scope = Some(scope.clone());
        Ok(())
    }
    pub fn step(&mut self, tokenizer: &Tokenizer, id: u32) -> anyhow::Result<String> {
        self.step_owned(tokenizer, id, None)
            .with_context(|| format!("incremental decoding of token {id} failed; repair tokenizer.decoder or its token vocabulary"))
            .map_err(crate::decoded_text_control::classify)
    }
    pub(crate) fn step_with_probability_bound(
        &mut self,
        tokenizer: &Tokenizer,
        id: u32,
        accepted: &crate::canonical_decode_bound::TokenPrefixBudget,
    ) -> anyhow::Result<String> {
        let bound = crate::canonical_decode_bound::CanonicalStreamBound::selected(
            &self.probability_budget,
            accepted,
            tokenizer,
            id,
        )?;
        self.step_owned(tokenizer, id, Some(bound))
            .with_context(|| format!("incremental decoding of selected token {id} failed under its actual prefix bound"))
            .map_err(crate::decoded_text_control::classify)
    }
    fn step_owned(
        &mut self,
        tokenizer: &Tokenizer,
        id: u32,
        bound: Option<crate::canonical_decode_bound::CanonicalStreamBound>,
    ) -> anyhow::Result<String> {
        if tokenizer.inner().token_event_decode_contract().is_none()
            && self.special_tokens == SpecialTokenHandling::Skip
            && !self.preserved_tokens.contains(&id)
            && tokenizer
                .inner()
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .get(&id)
                .is_some_and(|token| {
                    tokenizer
                        .inner()
                        .get_added_vocabulary()
                        .is_special_token(&token.content)
                })
        {
            return Ok(String::new());
        }

        self.ensure_contextual_state()?;
        if let Some(state) = &mut self.contextual {
            return state.step(id);
        }
        if crate::contextual_decoder::ContextualDecoderPlan::required(tokenizer)?
            && self._preparation.is_none()
        {
            anyhow::bail!(
                "contextual Regex decoder requires a request-owned prepared publication plan; construct the processor chain with the actual tokenizer, token/byte budgets and allocation scope before decoding"
            );
        }
        if !self.byte_stream_checked {
            if crate::byte_stream::ByteStreamContract::requests_literal_stream(tokenizer)? {
                let preserved = if self.special_tokens == SpecialTokenHandling::Preserve {
                    tokenizer
                        .inner()
                        .get_added_vocabulary()
                        .get_added_tokens_decoder()
                        .keys()
                        .copied()
                        .chain(
                            tokenizer
                                .inner()
                                .token_event_decode_contract()
                                .into_iter()
                                .flat_map(|codec| {
                                    [codec.bos_token_id(), codec.eos_token_id()]
                                        .into_iter()
                                        .flatten()
                                }),
                        )
                        .collect()
                } else {
                    self.preserved_tokens.as_ref().clone()
                };
                let contract = Arc::new(
                    crate::byte_stream::ByteStreamContract::resolve_output(tokenizer, &preserved)?
                        .context("literal Replace publication requires a resolved byte stream")?,
                );
                self.byte_stream = Some(LiteralTextState {
                    state: contract.new_state(),
                    contract,
                    utf8: Vec::new(),
                    published: 0,
                });
            }
            self.byte_stream_checked = true;
        }
        if let Some(stream) = &mut self.byte_stream {
            let mut work = self
                ._preparation
                .as_ref()
                .map(|prepared| prepared.stream_work())
                .unwrap_or_else(|| {
                    crate::byte_stream::StreamWork::new(
                        self.byte_limit
                            .unwrap_or(DEFAULT_STREAM_BYTE_LIMIT)
                            .saturating_mul(64)
                            .max(4096),
                    )
                });
            let piece = stream.contract.pieces.get(id as usize).with_context(|| {
                format!("literal Replace token {id} is absent from tokenizer vocabulary")
            })?;
            let mut next = stream.clone();
            let bytes = next
                .state
                .step_with_work(
                    piece,
                    next.contract.kinds[id as usize],
                    self.byte_limit
                        .unwrap_or(DEFAULT_STREAM_BYTE_LIMIT)
                        .saturating_sub(stream.published),
                    &mut work,
                )?
                .into_owned();
            let text = next.text(&bytes, false)?;
            next.published = next
                .published
                .checked_add(text.len())
                .context("literal publication byte count overflow")?;
            *stream = next;
            return Ok(text);
        }
        let scope = self.allocation_scope.as_ref().context(
            "incremental canonical decoder has no request allocation authority; construct it with the actual ProcessorAllocationScope before decoding",
        )?;
        // The original state remains immutable and funded until every decode,
        // prefix check and replacement owner has succeeded. A failed candidate
        // cannot append its ID, advance the read index or release the old grant.
        let mut prefix = self.prefix.clone();
        let mut prefix_index = self.prefix_index;
        if prefix.is_empty() && !self.ids.is_empty() {
            let reconstructed = crate::canonical_decode_bound::stream_state_text(
                tokenizer,
                &self.ids,
                scope,
                bound.as_ref(),
            )?;
            if !reconstructed.ends_with('�') {
                prefix = reconstructed;
                prefix_index = self.ids.len();
            }
        }
        let candidate = crate::TokenIds::copy_from_slices(
            scope.clone(),
            &self.ids,
            &[id],
            crate::ProcessorAllocationRole::Scratch,
        )?;
        let decoded = crate::canonical_decode_bound::stream_state_text(
            tokenizer,
            &candidate,
            scope,
            bound.as_ref(),
        )?;
        let (ids, next_prefix, next_index, text) =
            if decoded.len() > prefix.len() && !decoded.ends_with('�') {
                let delta = decoded
                    .strip_prefix(prefix.as_str())
                    .ok_or(NonMonotonicText)?;
                let retained = candidate.slice(prefix_index..candidate.len())?;
                let retained_prefix = crate::canonical_decode_bound::stream_state_text(
                    tokenizer,
                    &retained,
                    scope,
                    bound.as_ref(),
                )?;
                let text = delta.to_owned();
                let next_index = candidate.len() - prefix_index;
                (retained, retained_prefix, next_index, text)
            } else {
                (candidate, prefix, prefix_index, String::new())
            };
        self.canonical_bound = bound;
        self.ids = ids;
        self.prefix = next_prefix;
        self.prefix_index = next_index;
        Ok(text)
    }
    /// Emit pending bytes at the terminal boundary, including the tokenizer's
    /// replacement text for an incomplete final UTF-8 sequence.
    pub fn finish(&mut self, tokenizer: &Tokenizer) -> anyhow::Result<String> {
        self.finish_owned(tokenizer)
            .map_err(crate::decoded_text_control::classify)
    }
    fn finish_owned(&mut self, tokenizer: &Tokenizer) -> anyhow::Result<String> {
        self.ensure_contextual_state()?;
        if let Some(state) = &mut self.contextual {
            return state.finish();
        }
        if let Some(stream) = &mut self.byte_stream {
            let mut work = self
                ._preparation
                .as_ref()
                .map(|prepared| prepared.stream_work())
                .unwrap_or_else(|| {
                    crate::byte_stream::StreamWork::new(
                        self.byte_limit
                            .unwrap_or(DEFAULT_STREAM_BYTE_LIMIT)
                            .saturating_mul(64)
                            .max(4096),
                    )
                });
            let mut next = stream.clone();
            let bytes = next.state.finish_with_work(
                self.byte_limit
                    .unwrap_or(DEFAULT_STREAM_BYTE_LIMIT)
                    .saturating_sub(stream.published),
                &mut work,
            )?;
            let text = next.text(&bytes, true)?;
            next.published = next
                .published
                .checked_add(text.len())
                .context("literal EOF byte count overflow")?;
            *stream = next;
            return Ok(text);
        }
        let scope = self.allocation_scope.as_ref().context(
            "terminal canonical decoder has no request allocation authority; construct it with the actual ProcessorAllocationScope before finishing",
        )?;
        let decoded = crate::canonical_decode_bound::stream_state_text(
            tokenizer,
            &self.ids,
            scope,
            self.canonical_bound.as_ref(),
        )?;
        let tail = decoded
            .strip_prefix(self.prefix.as_str())
            .ok_or(NonMonotonicText)?
            .to_owned();
        self.prefix = decoded;
        self.prefix_index = self.ids.len();
        Ok(tail)
    }
}

/// Decode output while retaining only the requested special-token IDs.
pub fn decode_output(
    tokenizer: &Tokenizer,
    ids: &[u32],
    preserved: &BTreeSet<u32>,
) -> anyhow::Result<String> {
    onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
    if preserved.is_empty() {
        return tokenizer.decode(ids).map_err(Into::into);
    }
    tokenizer.decode_with_preserved_tokens(ids,preserved).map_err(Into::into)
    })).context("decode generated token text; repair tokenizer.decoder or its vocabulary if decoding failed")
}

/// Decode final text with request-owned indentation clipping. This replay is
/// independent of the finish label so an EOS/time override keeps the boundary.
pub(crate) fn decode_generation_output(
    tokenizer: &Tokenizer,
    ids: &[u32],
    options: &crate::GenerateOptions,
    mut decoder: TokenTextDecoder,
) -> anyhow::Result<String> {
    let preserved = options.effective_preserved_tokens();
    if options.minimum_indent == 0 {
        if let Some(text) = decoder.contextual_terminal_text(ids)? {
            return Ok(text);
        }
        return decode_output(tokenizer, ids, &preserved);
    }
    let mut projection = crate::indentation::IndentationProjection::new(options.minimum_indent);
    let mut text = String::new();
    let mut cutoff = None;
    for (index, &id) in ids.iter().enumerate() {
        text.push_str(&decoder.step(tokenizer, id)?);
        if index + 1 == ids.len() {
            text.push_str(&decoder.finish(tokenizer)?);
        }
        if let Some(boundary) = projection.observe(&text, &options.stop_sequences) {
            cutoff.get_or_insert(boundary);
        }
    }
    if let Some(cutoff) = cutoff {
        anyhow::ensure!(
            text.is_char_boundary(cutoff),
            "indentation output boundary {cutoff} is not a UTF-8 boundary; repair output observer/tokenizer consistency"
        );
        text.truncate(cutoff);
    }
    Ok(text)
}

/// Decode committed token boundaries using the same request policy as live output.
pub fn token_texts(
    tokenizer: Option<&Tokenizer>,
    ids: &[u32],
    preserved: &BTreeSet<u32>,
    mut decoder: TokenTextDecoder,
) -> anyhow::Result<Vec<String>> {
    let Some(tokenizer) = tokenizer else {
        return Ok(vec![String::new(); ids.len()]);
    };
    // Staged output knows the final text before publishing any callback. A
    // decoder may revise an earlier prefix (e.g. an invalid final byte run);
    // defer that batch's text to its last token instead of publishing a prefix
    // that the immutable final result would later have to retract.
    let final_text = match decoder.contextual_terminal_text(ids)? {
        Some(text) => text,
        None => decode_output(tokenizer, ids, preserved)?,
    };
    let mut attempt = || -> anyhow::Result<Vec<String>> {
        let mut offset = 0;
        let mut pieces = Vec::with_capacity(ids.len());
        for id in ids {
            let piece = decoder.step(tokenizer, *id)?;
            ensure!(
                final_text
                    .get(offset..)
                    .is_some_and(|rest| rest.starts_with(&piece)),
                NonMonotonicText
            );
            offset += piece.len();
            pieces.push(piece);
        }
        if let Some(last) = pieces.last_mut() {
            last.push_str(&decoder.finish(tokenizer)?);
        }
        ensure!(pieces.concat() == final_text, NonMonotonicText);
        Ok(pieces)
    };
    match attempt() {
        Ok(pieces) => Ok(pieces),
        Err(error) if error.is::<NonMonotonicText>() => {
            let mut pieces = vec![String::new(); ids.len()];
            if let Some(last) = pieces.last_mut() {
                *last = final_text;
            }
            Ok(pieces)
        }
        Err(error) => Err(error),
    }
}

pub(crate) fn has_byte_decoder(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteFallback(_) | DecoderWrapper::ByteLevel(_) => true,
        DecoderWrapper::Sequence(sequence) => sequence.get_decoders().iter().any(has_byte_decoder),
        _ => false,
    }
}

// A vocabulary piece has no first-token context. Metaspace's initial-space
// stripping belongs to full-text decoding, not byte-prefix matching.
fn context_free_decoder(decoder: &DecoderWrapper) -> Option<DecoderWrapper> {
    use tokenizers::pre_tokenizers::metaspace::PrependScheme;
    match decoder {
        DecoderWrapper::Metaspace(space) if space.get_prepend_scheme() != PrependScheme::Never => {
            let mut space = space.clone();
            space.set_prepend_scheme(PrependScheme::Never);
            Some(DecoderWrapper::Metaspace(space))
        }
        DecoderWrapper::Sequence(sequence) => {
            let mut changed = false;
            let decoders = sequence
                .get_decoders()
                .iter()
                .map(|decoder| match context_free_decoder(decoder) {
                    Some(decoder) => {
                        changed = true;
                        decoder
                    }
                    None => decoder.clone(),
                })
                .collect();
            changed.then(|| {
                DecoderWrapper::Sequence(tokenizers::decoders::sequence::Sequence::new(decoders))
            })
        }
        _ => None,
    }
}

/// Reuse the actual tokenizer type and immutable programs in the grammar
/// adapter; reconstructing JSON here would compile a second matcher authority.
pub(crate) fn grammar_byte_tokenizer(
    tokenizer: &onnx_genai_ort::TokenizerProgram,
) -> anyhow::Result<toktrie_hf_tokenizers::ByteTokenizer<onnx_genai_ort::RuntimeModel>> {
    if let Some(codec) = tokenizer.token_event_decode_contract() {
        let count = codec.vocab_size();
        let mut pieces = Vec::new();
        pieces.try_reserve_exact(count).context(
            "allocate declared grammar token rows; release Host memory or reduce the vocabulary",
        )?;
        for id in 0..count {
            let id = u32::try_from(id)?;
            let onnx_genai_ort::TokenEventPiece::Visible(mut bytes) = codec
                .piece(id, onnx_genai_ort::SpecialTokenVisibility::Preserve)
                .map_err(anyhow::Error::msg)?
            else {
                bail!(
                    "preserve-mode token-event contract suppressed grammar token {id}; reload the complete token-kind inventory"
                )
            };
            if codec.is_special(id).map_err(anyhow::Error::msg)? {
                bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            }
            pieces.push(bytes);
        }
        let mut info = onnx_genai_llguidance::toktrie::TokRxInfo::new(
            u32::try_from(count)?,
            codec
                .eos_token_id()
                .unwrap_or(onnx_genai_llguidance::toktrie::INVALID_TOKEN),
        );
        info.tok_bos = codec.bos_token_id();
        return toktrie_hf_tokenizers::ByteTokenizer::from_tokenizer_with_vocabulary(tokenizer.as_ref().clone(),toktrie_hf_tokenizers::DecodedVocabulary{token_bytes:pieces,info}).context("prepare grammar from declared token bytes and explicit roles; restore a dense vocabulary and complete tokenizer metadata");
    }
    toktrie_hf_tokenizers::ByteTokenizer::from_tokenizer(tokenizer.as_ref().clone()).context("prepare grammar byte conversion from the actual loaded tokenizer; check declared decoder/normalizer support and caller resource/cancellation capacity")
}

/// Return exact per-token byte pieces, retaining incomplete UTF-8 fragments.
///
/// Byte codecs use the same vocabulary adapter as constrained decoding. Other
/// codecs already produce Unicode pieces. The vocabulary is built once per
/// batch of requested ids, never once per token, and no shared tokenizer state
/// is changed.
pub fn token_pieces(tokenizer: &Tokenizer, ids: &[u32]) -> anyhow::Result<Vec<Vec<u8>>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(codec) = tokenizer.inner().token_event_decode_contract() {
        return ids.iter().map(|id|match codec.piece(*id,onnx_genai_ort::SpecialTokenVisibility::Preserve).map_err(anyhow::Error::msg)?{onnx_genai_ort::TokenEventPiece::Visible(bytes)=>Ok(bytes),onnx_genai_ort::TokenEventPiece::SkippedSpecial=>bail!("preserve-mode decoder suppressed token {id}; reload its declared token attributes")}).collect();
    }
    let spellings =
        ids.iter()
            .map(|id| {
                tokenizer.inner().id_to_token(*id).with_context(|| {
                    format!("token id {id} is absent from the tokenizer vocabulary")
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
    if !tokenizer
        .inner()
        .get_decoder()
        .is_some_and(has_byte_decoder)
    {
        let normalized = tokenizer
            .inner()
            .get_decoder()
            .and_then(context_free_decoder);
        let decoder = normalized
            .as_ref()
            .or_else(|| tokenizer.inner().get_decoder());
        let specials = tokenizer
            .inner()
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        return ids.iter().zip(spellings).map(|(id,spelling)| {
            if specials.get(id).is_some_and(|token|token.special) { return Ok(spelling.into_bytes()); }
            match decoder {
                Some(decoder)=>decoder.decode(vec![spelling]).map(String::into_bytes)
                    .map_err(|error|anyhow::anyhow!("token {id} byte-piece decoding failed: {error}; repair the declared tokenizer decoder")),
                None=>Ok(spelling.into_bytes()),
            }
        }).collect();
    }
    let size = tokenizer.inner().get_vocab_size(true);
    for (token, id) in tokenizer.inner().get_vocab(true) {
        ensure!(
            usize::try_from(id).is_ok_and(|id| id < size),
            "byte piece conversion requires dense vocabulary ids; token {token:?} has id {id} outside the {size} vocabulary entries; repair tokenizer.json or disable the operation that requires lossless token bytes"
        );
    }
    let vocabulary=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| grammar_byte_tokenizer(tokenizer.inner())))
        .map_err(|_| anyhow::anyhow!("byte piece conversion rejected invalid tokenizer codec data; repair tokenizer.json or disable the operation that requires lossless token bytes"))?
        .context("byte piece conversion cannot interpret the declared decoder; repair tokenizer.json or disable the operation that requires lossless token bytes")?
        .token_bytes();
    ids.iter().zip(spellings).map(|(id,spelling)| {
        let bytes=vocabulary.get(usize::try_from(*id)?).with_context(|| format!("token id {id} has no byte vocabulary entry"))?;
        // The grammar adapter frames special tokens with a marker. Strip only
        // that exact marker+spelling frame, never an ordinary 0xff byte piece.
        let bytes=if bytes.first()==Some(&TokTrie::SPECIAL_TOKEN_MARKER) && bytes.get(1..)==Some(spelling.as_bytes()) {&bytes[1..]} else {bytes.as_slice()};
        if bytes.is_empty() && !spelling.is_empty() {
            bail!("token id {id} ({spelling:?}) has no lossless byte piece for the declared decoder; repair tokenizer.json or disable the operation that requires lossless token bytes");
        }
        Ok(bytes.to_vec())
    }).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn sentencepiece_publication_and_candidate_forks_match_144_boundary_references() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../onnx-genai-ort/tests/fixtures/sentencepiece-boundary-reference.json"
        )))
        .unwrap();
        let cases = reference["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 144);
        for case in cases {
            let name = case["fixture"].as_str().unwrap();
            let bytes = std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../onnx-genai-ort/tests/fixtures")
                    .join(name),
            )
            .unwrap();
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("boundary.data");
            std::fs::write(&path, bytes).unwrap();
            let tokenizer = onnx_genai_ort::TokenizerAsset {
                path,
                format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
            }
            .load()
            .unwrap();
            drop(root);
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let options = crate::GenerateOptions {
                max_new_tokens: ids.len().max(1),
                max_constraint_bytes: 4096,
                preserved_tokens: if case["preserve"] == true {
                    // Boundary removal is independent of declared kind. Preserve
                    // includes ordinary BOS/EOS, not only added special tokens.
                    tokenizer
                        .inner()
                        .get_vocab(true)
                        .values()
                        .copied()
                        .collect()
                } else {
                    Default::default()
                },
                ..Default::default()
            };
            let required = crate::byte_stream::workspace_bytes(&tokenizer, &options)
                .unwrap()
                .unwrap();
            // One live prepared state and two simultaneous candidate/EOF forks.
            let scope =
                crate::ProcessorAllocationScope::standalone(required.checked_mul(3).unwrap());
            let mut live = TokenTextDecoder::prepared(&tokenizer, &options, &scope).unwrap();
            let mut published = String::new();
            for &id in &ids {
                let mut fork = live.try_clone().unwrap();
                let mut fork_output = published.clone();
                fork_output.push_str(&fork.step(&tokenizer, id).unwrap());
                fork_output.push_str(&fork.finish(&tokenizer).unwrap());
                published.push_str(&live.step(&tokenizer, id).unwrap());
                let mut terminal = live.try_clone().unwrap();
                let mut actual = published.clone();
                actual.push_str(&terminal.finish(&tokenizer).unwrap());
                assert_eq!(actual, fork_output, "{name}, token {id}");
            }
            published.push_str(&live.finish(&tokenizer).unwrap());
            assert_eq!(published, case["text"].as_str().unwrap(), "{name}: {case}");
            drop(live);
            assert_eq!(
                scope
                    .memory_governor()
                    .used(onnx_runtime_memory_api::Tier::Host),
                0,
                "last prepared state released {name}"
            );
        }
    }

    fn decoder_scope() -> crate::ProcessorAllocationScope {
        crate::ProcessorAllocationScope::standalone(
            crate::GenerateOptions::default().max_constraint_bytes as u64,
        )
    }

    use super::*;
    use serde_json::{Value, json};
    #[test]
    fn declared_token_kinds_drive_grammar_masks_and_lossless_piece_queries() {
        use crate::token_candidate::ConstraintMaskTestExt;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("declared.data");
        std::fs::write(
            &path,
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../onnx-genai-ort/tests/fixtures/spm-edge-true-first-false.gguf"
            )),
        )
        .unwrap();
        let base = onnx_genai_ort::TokenizerAsset {
            path,
            format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
        }
        .load()
        .unwrap();
        let mut document = serde_json::to_value(base.inner()).unwrap();
        let start = document["model"]["tokens"].as_array().unwrap().len();
        for (offset, (spelling, kind, added)) in [
            ("<foo>", "user_defined", true),
            ("<0xGG>", "normal", false),
            ("<0xabc>", "user_defined", true),
        ]
        .into_iter()
        .enumerate()
        {
            document["model"]["tokens"]
                .as_array_mut()
                .unwrap()
                .push(json!(spelling));
            document["model"]["scores"]
                .as_array_mut()
                .unwrap()
                .push(json!(0.0));
            document["model"]["decode_policy"]["token_types"]
                .as_array_mut()
                .unwrap()
                .push(json!(kind));
            if added {
                document["added_tokens"].as_array_mut().unwrap().push(json!({"id":start+offset,"content":spelling,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}));
            }
        }
        let tokenizer = Tokenizer::from_json_bytes(
            &serde_json::to_vec(&document).unwrap(),
            "declared token-kind grammar fixture",
        )
        .unwrap();
        drop(root);
        let vocabulary = grammar_byte_tokenizer(tokenizer.inner()).unwrap();
        let bytes = vocabulary.token_bytes();
        let literal = tokenizer.token_id("▁label").unwrap();
        let unused = tokenizer.token_id("[EMPTY_274]").unwrap();
        assert_eq!(bytes[literal as usize], "▁label".as_bytes());
        assert!(bytes[unused as usize].is_empty());
        for (offset, spelling) in ["<foo>", "<0xGG>", "<0xabc>"].into_iter().enumerate() {
            assert_eq!(bytes[start + offset], spelling.as_bytes());
        }
        assert_eq!(bytes[1].first(), Some(&TokTrie::SPECIAL_TOKEN_MARKER));
        assert_eq!(vocabulary.tokrx_info().tok_eos, 2);
        let selected = [
            unused,
            literal,
            start as u32,
            (start + 1) as u32,
            (start + 2) as u32,
            1,
        ];
        assert_eq!(
            token_pieces(&tokenizer, &selected).unwrap(),
            vec![
                Vec::new(),
                "▁label".as_bytes().to_vec(),
                b"<foo>".to_vec(),
                b"<0xGG>".to_vec(),
                b"<0xabc>".to_vec(),
                b"<bos>".to_vec()
            ]
        );
        let count = tokenizer.inner().get_vocab_size(true);
        let candidates: Vec<_> = (0..count)
            .map(|id| crate::TokenCandidate {
                token_id: id as u32,
                text: "",
                is_eos: id == 2,
            })
            .collect();
        let scope = crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024);
        for (pattern, id) in [
            ("<foo>", start as u32),
            ("<0xGG>", (start + 1) as u32),
            ("<0xabc>", (start + 2) as u32),
            ("▁label", literal),
        ] {
            let constraint = crate::logits::LlguidanceConstraint::from_tokenizer_program(
                crate::logits::GrammarConstraintKind::Regex,
                pattern,
                tokenizer.inner(),
                count,
                Some(2),
                &scope,
                64,
            )
            .unwrap();
            let mask = constraint
                .mask_owned_for_test(&crate::ProcessorContext::default(), &candidates)
                .unwrap();
            assert!(
                mask[id as usize],
                "declared literal token {pattern:?} was rejected"
            );
            assert!(
                !mask[unused as usize],
                "unused token must not consume a grammar event"
            );
        }
    }

    fn tokenizer(byte_level: bool) -> Tokenizer {
        let mut value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        let mut vocab = value["model"]["vocab"].as_object().unwrap().clone();
        vocab.remove("hello");
        vocab.remove("world");
        vocab.remove("tok16");
        vocab.insert(if byte_level { "Ã" } else { "<0xC3>" }.into(), json!(4));
        vocab.insert(if byte_level { "©" } else { "<0xA9>" }.into(), json!(5));
        vocab.insert(if byte_level { "ÿ" } else { "<0xFF>" }.into(), json!(16));
        value["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":!byte_level,"vocab":vocab,"merges":[]});
        value["decoder"] = if byte_level {
            json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
        } else {
            json!({"type":"ByteFallback"})
        };
        if byte_level {
            value["pre_tokenizer"] = value["decoder"].clone();
        }
        value["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        Tokenizer::from_file(path).unwrap()
    }
    #[test]
    fn selected_special_output_is_request_local_and_keeps_unicode_lookbehind() {
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level);
            let ids = [31, 4, 5, 31];
            let preserved = BTreeSet::from([31]);
            let mut decoder = TokenTextDecoder::with_preserved_tokens(&preserved, &decoder_scope());
            let mut text = String::new();
            text.push_str(&decoder.step(&tokenizer, 31).unwrap());
            assert_eq!(decoder.step(&tokenizer, 4).unwrap(), "");
            let mut fork = decoder.try_clone().unwrap();
            text.push_str(&decoder.step(&tokenizer, 5).unwrap());
            text.push_str(&decoder.step(&tokenizer, 31).unwrap());
            text.push_str(&decoder.finish(&tokenizer).unwrap());
            assert_eq!(text, "tok31étok31");
            assert_eq!(fork.step(&tokenizer, 5).unwrap(), "é");
            assert_eq!(fork.finish(&tokenizer).unwrap(), "");
            assert_eq!(decode_output(&tokenizer, &ids, &preserved).unwrap(), text);
            assert_eq!(
                token_texts(
                    Some(&tokenizer),
                    &ids,
                    &preserved,
                    TokenTextDecoder::with_preserved_tokens(&preserved, &decoder_scope())
                )
                .unwrap()
                .concat(),
                text
            );
            assert_eq!(
                decode_output(&tokenizer, &ids, &BTreeSet::new()).unwrap(),
                "é"
            );
            assert_eq!(tokenizer.decode(&ids).unwrap(), "é");
            let options = crate::GenerateOptions {
                preserved_tokens: BTreeSet::from([9999]),
                ..Default::default()
            };
            let error = options.validate_processors(&tokenizer).unwrap_err();
            assert!(
                format!("{error:#}").contains("preserved_tokens contains absent token ID 9999"),
                "{error:#}"
            );
        }
    }
    #[test]
    fn declared_regex_frame_fragments_can_preserve_explicit_model_symbols() {
        let tokenizer = tokenizer(false);
        let template = crate::response_template::ResponseTemplate::compile(&json!({
            "start_anchor":"A","preserved_tokens":["tok31"],
            "fields":{"content":{"open_pattern":"tok31tok22"}}
        }))
        .unwrap();
        let projection = crate::response_template::ResponseProjection::resolve(
            template.clone(),
            "A".into(),
            4096,
            Some(&tokenizer),
        )
        .unwrap();
        let options = crate::GenerateOptions {
            response_projection: Some(projection),
            ..Default::default()
        };
        let selected = options.effective_preserved_tokens();
        assert!(selected.contains(&31));
        let text = decode_output(&tokenizer, &[31, 22, 23], &selected).unwrap();
        let mut parser = crate::response_template::ResponseParser::new(
            template,
            "A",
            crate::response_template::PrefixOutput::Include,
            4096,
        )
        .unwrap();
        let mut output = parser.feed(&text).unwrap();
        output.content.push_str(&parser.finish().unwrap().content);
        assert_eq!(output.content, "tok23");
        assert_eq!(tokenizer.decode(&[31, 22, 23]).unwrap(), "tok22tok23");
    }
    #[test]
    fn selected_canonical_bound_rejects_foreign_token_tokenizer_and_origin_before_state_change()
    -> anyhow::Result<()> {
        let actual = tokenizer(false);
        let other = tokenizer(false);
        assert!(!std::ptr::eq(actual.inner(), other.inner()));
        let scope = decoder_scope();
        let mut live = TokenTextDecoder::new(SpecialTokenHandling::Skip, &scope);
        let original = live.probability_budget();
        let accepted = original.extended(&actual, 22, &scope)?;
        let foreign = crate::canonical_decode_bound::TokenPrefixBudget::default()
            .extended(&actual, 22, &scope)?;
        for (tokenizer, id, proof) in [
            (&actual, 23, &accepted),
            (&other, 22, &accepted),
            (&actual, 22, &foreign),
        ] {
            let used = scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host);
            let error = live
                .step_with_probability_bound(tokenizer, id, proof)
                .unwrap_err();
            assert!(
                error.is::<crate::canonical_decode_bound::CanonicalStreamBoundMismatch>(),
                "{error:#}"
            );
            assert!(live.ids.is_empty());
            assert!(live.prefix.is_empty());
            assert_eq!(live.prefix_index, 0);
            assert_eq!(
                scope
                    .memory_governor()
                    .used(onnx_runtime_memory_api::Tier::Host),
                used
            );
        }
        let text = live.step_with_probability_bound(&actual, 22, &accepted)?;
        live.commit_probability_budget(accepted);
        assert_eq!(text, actual.decode(&[22])?);
        assert_eq!(live.finish(&actual)?, "");
        drop(live);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        Ok(())
    }

    #[test]
    fn canonical_bpe_rejected_step_preserves_numeric_text_cursor_and_grants_then_retries()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version":"1.0", "added_tokens":[],
                "decoder":{"type":"BPEDecoder","suffix":"</w>"},
                "model":{"type":"BPE","vocab":{"a</w>c":0,"b":1},"merges":[]}
            }))?,
        )?;
        let oracle =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        let first = oracle
            .decode(&[0], true)
            .map_err(anyhow::Error::from_boxed)?;
        let rejected = oracle
            .decode(&[0, 1], true)
            .map_err(anyhow::Error::from_boxed)?;
        assert_eq!(first, "ac");
        assert_eq!(rejected, "a cb");
        assert!(!rejected.starts_with(&first));
        let tokenizer = Tokenizer::from_file(path)?;
        assert_eq!(tokenizer.decode(&[0])?, first);
        assert_eq!(tokenizer.decode(&[0, 1])?, rejected);
        let scope = decoder_scope();
        let mut live = TokenTextDecoder::new(SpecialTokenHandling::Skip, &scope);
        assert_eq!(live.step(&tokenizer, 0)?, first);
        let ids = live.ids.as_ptr();
        let prefix = live.prefix.as_ptr();
        let index = live.prefix_index;
        let used = scope
            .memory_governor()
            .used(onnx_runtime_memory_api::Tier::Host);
        let budget = crate::GenerateOptions::default().max_constraint_bytes as u64;
        let pressure = scope.allocate::<u8>(
            usize::try_from(budget - used - 96)?,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        let denied = live.step(&tokenizer, 1).unwrap_err();
        assert!(
            denied
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{denied:#}"
        );
        assert_eq!(live.ids.as_ptr(), ids);
        assert_eq!(live.prefix.as_ptr(), prefix);
        assert_eq!(live.prefix_index, index);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            budget - 96
        );
        drop(pressure);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            used
        );
        let error = live.step(&tokenizer, 1).unwrap_err();
        assert!(error.is::<NonMonotonicText>(), "{error:#}");
        assert_eq!(live.ids.as_slice(), &[0]);
        assert_eq!(live.ids.as_ptr(), ids);
        assert_eq!(live.prefix.as_str(), "ac");
        assert_eq!(live.prefix.as_ptr(), prefix);
        assert_eq!(live.prefix_index, index);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            used
        );
        let foreign = decoder_scope();
        assert!(live.bind_allocation_scope(&foreign).is_err());
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            used
        );
        assert_eq!(live.finish(&tokenizer)?, "");
        drop(live);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        let mut retry = TokenTextDecoder::new(SpecialTokenHandling::Skip, &scope);
        assert_eq!(retry.step(&tokenizer, 1)?, "b");
        assert_eq!(retry.finish(&tokenizer)?, "");
        drop(retry);
        assert_eq!(
            scope
                .memory_governor()
                .used(onnx_runtime_memory_api::Tier::Host),
            0
        );
        Ok(())
    }

    #[test]
    fn candidate_decoder_forks_preserve_partial_unicode_and_special_policy() {
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level).clone();
            for policy in [SpecialTokenHandling::Skip, SpecialTokenHandling::Preserve] {
                let mut live = TokenTextDecoder::new(policy, &decoder_scope());
                assert_eq!(
                    live.step(&tokenizer, 31).unwrap(),
                    if policy == SpecialTokenHandling::Preserve {
                        "tok31"
                    } else {
                        ""
                    }
                );
                assert_eq!(live.step(&tokenizer, 4).unwrap(), "");
                let mut terminal = live.try_clone().unwrap();
                assert_eq!(terminal.finish(&tokenizer).unwrap(), "�");
                let mut accepted = live.try_clone().unwrap();
                assert_eq!(accepted.step(&tokenizer, 5).unwrap(), "é");
                assert_eq!(live.step(&tokenizer, 5).unwrap(), "é");
                assert_eq!(
                    accepted.finish(&tokenizer).unwrap(),
                    live.finish(&tokenizer).unwrap()
                );
            }
        }
    }

    #[test]
    fn candidate_decoder_failure_does_not_change_live_lookbehind() {
        let tokenizer = tokenizer(false);
        let mut live = TokenTextDecoder::new(SpecialTokenHandling::Preserve, &decoder_scope());
        live.step(&tokenizer, 4).unwrap();
        assert_eq!(live.step(&tokenizer, 5).unwrap(), "é");
        let mut rejected = live.try_clone().unwrap();
        assert_eq!(rejected.step(&tokenizer, 16).unwrap(), "");
        assert!(
            rejected
                .finish(&tokenizer)
                .unwrap_err()
                .is::<NonMonotonicText>()
        );
        assert_eq!(live.step(&tokenizer, 31).unwrap(), "tok31");
        assert_eq!(live.finish(&tokenizer).unwrap(), "");
    }

    #[test]
    fn candidate_decoder_forks_keep_contextual_word_separators() {
        let tokenizer = Tokenizer::from_file(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        let mut live = TokenTextDecoder::new(SpecialTokenHandling::Preserve, &decoder_scope());
        assert_eq!(live.step(&tokenizer, 4).unwrap(), "hello");
        let mut first = live.try_clone().unwrap();
        let mut second = live.try_clone().unwrap();
        assert_eq!(first.step(&tokenizer, 5).unwrap(), " world");
        assert_eq!(second.step(&tokenizer, 6).unwrap(), " the");
        assert_eq!(live.step(&tokenizer, 5).unwrap(), " world");
        assert_eq!(live.finish(&tokenizer).unwrap(), "");
    }

    #[test]
    fn protocol_decoder_preserves_specials_and_split_unicode() {
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level);
            for ids in [vec![31, 4, 5, 31], vec![4]] {
                let mut decoder =
                    TokenTextDecoder::new(SpecialTokenHandling::Preserve, &decoder_scope());
                let mut text = String::new();
                for id in &ids {
                    text.push_str(&decoder.step(&tokenizer, *id).unwrap());
                }
                text.push_str(&decoder.finish(&tokenizer).unwrap_or_else(|error| {
                    panic!("byte_level={byte_level}, ids={ids:?}, emitted={text:?}: {error:#}")
                }));
                assert_eq!(text, tokenizer.decode_with_special_tokens(&ids).unwrap());
            }
        }
    }
    #[test]
    fn protocol_decoder_refuses_to_retract_published_unicode() {
        let tokenizer = tokenizer(false);
        let mut decoder = TokenTextDecoder::new(SpecialTokenHandling::Preserve, &decoder_scope());
        assert_eq!(decoder.step(&tokenizer, 4).unwrap(), "");
        assert_eq!(decoder.step(&tokenizer, 5).unwrap(), "é");
        assert_eq!(decoder.step(&tokenizer, 16).unwrap(), "");
        assert!(
            decoder
                .finish(&tokenizer)
                .unwrap_err()
                .is::<NonMonotonicText>()
        );
    }
    #[test]
    fn metaspace_pieces_preserve_initial_space_without_mutating_text_decoding() {
        let mut value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        vocab.remove("world");
        vocab.remove("the");
        vocab.remove("tok31");
        vocab.insert("▁world".into(), json!(5));
        vocab.insert("world".into(), json!(6));
        vocab.insert("▁SPECIAL".into(), json!(31));
        value["decoder"] =
            json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true});
        value["added_tokens"] = json!([{"id":31,"content":"▁SPECIAL","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        assert_eq!(tokenizer.decode_with_special_tokens(&[5]).unwrap(), "world");
        assert_eq!(
            token_pieces(&tokenizer, &[5, 6, 31]).unwrap(),
            vec![
                b" world".to_vec(),
                b"world".to_vec(),
                "▁SPECIAL".as_bytes().to_vec()
            ]
        );
        assert_eq!(tokenizer.decode_with_special_tokens(&[5]).unwrap(), "world");
    }

    #[test]
    fn incremental_text_preserves_unicode_boundaries_and_terminal_fragments() {
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level);
            let mut decoder = TokenTextDecoder::new(SpecialTokenHandling::Skip, &decoder_scope());
            assert_eq!(decoder.step(&tokenizer, 4).unwrap(), "");
            assert_eq!(decoder.step(&tokenizer, 5).unwrap(), "é");
            assert_eq!(decoder.finish(&tokenizer).unwrap(), "");
            if !byte_level {
                decoder.step(&tokenizer, 4).unwrap();
                let error = decoder.finish(&tokenizer).unwrap_err();
                assert!(error.is::<NonMonotonicText>());
            }
            for ids in [vec![4], vec![4, 4], vec![4, 5, 4], vec![4, 5, 16]] {
                let chunks = token_texts(
                    Some(&tokenizer),
                    &ids,
                    &Default::default(),
                    TokenTextDecoder::with_preserved_tokens(&Default::default(), &decoder_scope()),
                )
                .unwrap_or_else(|error| panic!("byte_level={byte_level} ids={ids:?}: {error:#}"));
                assert_eq!(chunks.concat(), tokenizer.decode(&ids).unwrap(), "{ids:?}");
            }
        }
        let tokenizer = Tokenizer::from_file(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        assert_eq!(
            token_texts(
                Some(&tokenizer),
                &[22, 22],
                &Default::default(),
                TokenTextDecoder::with_preserved_tokens(&Default::default(), &decoder_scope())
            )
            .unwrap(),
            vec!["tok22", " tok22"]
        );
    }
    #[test]
    fn byte_codecs_preserve_utf8_fragments_and_literal_ff_without_special_framing() {
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level);
            let ids = tokenizer
                .encode_with_options("é", Default::default())
                .unwrap();
            assert_eq!(ids, vec![4, 5]);
            assert_eq!(
                token_pieces(&tokenizer, &ids).unwrap(),
                vec![vec![195], vec![169]]
            );
            assert_eq!(
                token_pieces(&tokenizer, &[16, 31]).unwrap(),
                vec![vec![255], b"tok31".to_vec()]
            );
            assert_eq!(tokenizer.decode_with_special_tokens(&ids).unwrap(), "é");
            assert!(
                token_pieces(&tokenizer, &[999999])
                    .unwrap_err()
                    .to_string()
                    .contains("absent")
            );
        }
    }
}
