//! Model-token constraints over the shared declared response projection.
use crate::byte_grammar::{
    GrammarByteBudgetExceeded, GrammarByteCursor, GrammarCandidate, GrammarTokenVocabulary,
};
use crate::byte_stream::{ByteStreamBufferExceeded, ByteStreamContract, ByteStreamState};
use crate::json_prefix::{InvalidJsonEscape, JsonPrefix};
use crate::logits::{
    Constraint, ConstraintPrefixError, ProcessorContext, TokenCandidateSource, TokenId,
};
use crate::response_template::{
    IncompleteResponseUtf8, MissingResponseField, NonMonotonicProjection, ResponseBufferExceeded,
    projection_extension,
};
use crate::text_projection::{ProjectionKind, TextProjection, TextView};
use crate::tokenization::{NonMonotonicText, TokenTextDecoder};
use anyhow::{Context, ensure};
use onnx_genai_ort::Tokenizer;
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

#[derive(Debug, thiserror::Error)]
#[error(
    "response content candidate evaluation failed and state recovery also failed: {recovery:#}"
)]
struct ResponseConstraintRecovery {
    #[source]
    operation: anyhow::Error,
    recovery: anyhow::Error,
}

enum Codec {
    Bytes(Arc<ByteStreamContract>),
    Canonical(Box<Tokenizer>),
}

enum DecoderState {
    Bytes(ByteStreamState),
    Canonical(TokenTextDecoder),
}

impl Codec {
    fn new_state(&self, preserved: &std::collections::BTreeSet<u32>) -> DecoderState {
        match self {
            Self::Bytes(contract) => DecoderState::Bytes(contract.new_state()),
            Self::Canonical(_) => {
                DecoderState::Canonical(TokenTextDecoder::with_preserved_tokens(preserved))
            }
        }
    }
}

impl DecoderState {
    fn try_clone(&self) -> anyhow::Result<Self> {
        match self {
            Self::Bytes(state) => Ok(Self::Bytes(state.clone())),
            Self::Canonical(state) => state.try_clone().map(Self::Canonical),
        }
    }

    fn is_identity(&self) -> bool {
        matches!(self, Self::Bytes(state) if state.is_identity())
    }
}

#[derive(Clone, Copy)]
enum Normalization {
    CanonicalXml,
    Json,
    Literal,
}
impl Normalization {
    fn parse(self, text: &str) -> anyhow::Result<LogicalPrefix> {
        match self {
            Self::CanonicalXml => Ok(LogicalPrefix::CanonicalXml(text.to_owned())),
            Self::Json => JsonPrefix::parse(text).map(LogicalPrefix::Json),
            Self::Literal => Ok(LogicalPrefix::Literal(text.to_owned())),
        }
    }
}
enum LogicalPrefix {
    CanonicalXml(String),
    Json(JsonPrefix),
    Literal(String),
}
impl LogicalPrefix {
    fn canonical(&self) -> &str {
        match self {
            Self::CanonicalXml(_) => "",
            Self::Json(prefix) => &prefix.canonical,
            Self::Literal(text) => text,
        }
    }
    fn has_pending_escape(&self) -> bool {
        matches!(self, Self::Json(prefix) if prefix.has_pending_escape())
    }
    fn pending_piece_syntax_viable(&self, piece: &[u8]) -> bool {
        match self {
            Self::Json(prefix) => prefix.pending_piece_syntax_viable(piece),
            Self::CanonicalXml(_) | Self::Literal(_) => true,
        }
    }
    fn preview(
        &self,
        cursor: &mut GrammarByteCursor,
        committed: &str,
        pending: &[u8],
    ) -> anyhow::Result<GrammarCandidate> {
        match self {
            Self::CanonicalXml(text) => {
                let Some(projected) =
                    onnx_genai_metadata::tool_protocol::canonical_xml_prefix(text)
                else {
                    return Ok(GrammarCandidate::Rejected { byte_offset: 0 });
                };
                if !pending.is_empty() && !projected.permits_pending_utf8 {
                    return Ok(GrammarCandidate::Rejected { byte_offset: 0 });
                }
                for prefix in projected.alternatives {
                    let mut bytes = prefix.into_bytes();
                    bytes.extend_from_slice(pending);
                    if let GrammarCandidate::Viable { complete } = cursor.preview_root(&bytes)? {
                        return Ok(GrammarCandidate::Viable {
                            complete: complete && projected.complete && pending.is_empty(),
                        });
                    }
                }
                Ok(GrammarCandidate::Rejected { byte_offset: 0 })
            }
            Self::Json(prefix) => prefix.preview(cursor, committed, pending),
            Self::Literal(text) => {
                if let Some(suffix) = text.strip_prefix(committed) {
                    let mut bytes = suffix.as_bytes().to_vec();
                    bytes.extend_from_slice(pending);
                    cursor.preview(&bytes)
                } else {
                    let mut bytes = text.as_bytes().to_vec();
                    bytes.extend_from_slice(pending);
                    cursor.preview_root(&bytes)
                }
            }
        }
    }
}

/// Logical history is independent of retained funded capacity. Empty history
/// has no allocator until the caller supplies its real request scope.
#[derive(Default)]
struct ContentTokenHistory {
    storage: Option<crate::ProcessorArray<TokenId>>,
    length: usize,
}
impl ContentTokenHistory {
    fn capacity(&self) -> usize {
        self.storage.as_ref().map_or(0, |storage| storage.len())
    }
    fn clear(&mut self) {
        self.length = 0;
    }
    fn ensure_append(&self) -> anyhow::Result<()> {
        ensure!(
            self.length < self.capacity(),
            "response content history has no admitted capacity for token {}; prepare this context before advancing its decoder",
            self.length
        );
        Ok(())
    }
    fn push(&mut self, token: TokenId) -> anyhow::Result<()> {
        self.ensure_append()?;
        self.storage
            .as_mut()
            .context("response content history owner disappeared; prepare this request again")?
            .as_mut_slice()[self.length] = token;
        self.length += 1;
        Ok(())
    }
    fn install(
        &mut self,
        replacement: Option<crate::ProcessorArray<TokenId>>,
    ) -> anyhow::Result<()> {
        if let Some(mut replacement) = replacement {
            // An earlier current-mask consumption may already have installed
            // equal or larger capacity. Keep that live owner rather than
            // publishing a stale smaller candidate during completion.
            if replacement.len() <= self.capacity() {
                return Ok(());
            }
            ensure!(
                self.length <= replacement.len(),
                "response content history grew beyond its prepared capacity; prepare this exact context again"
            );
            replacement.as_mut_slice()[..self.length].copy_from_slice(self);
            self.storage = Some(replacement);
        }
        Ok(())
    }
}
impl std::ops::Deref for ContentTokenHistory {
    type Target = [TokenId];
    fn deref(&self) -> &Self::Target {
        self.storage
            .as_ref()
            .map_or(&[], |storage| &storage.as_slice()[..self.length])
    }
}

/// Nested lazy recognizers retain this uncommitted capacity in the outer
/// preparation. It is installed only after that outer proof is consumed.
pub(crate) struct PreparedContentCapacity {
    identity: Arc<crate::constraint_workspace::ConstraintOwnerIdentity>,
    replacement: Option<crate::ProcessorArray<TokenId>>,
}

struct State {
    projection: TextProjection,
    decoder: DecoderState,
    json: GrammarByteCursor,
    history: ContentTokenHistory,
    raw: String,
    normalized: LogicalPrefix,
    ended: bool,
}

/// Token endings, preserved specials and the prepared decoded vocabulary are
/// one resolved set of facts. Raw grammar cannot also carry decoded transforms.
pub(crate) enum ConstraintTokens {
    Raw(ByteStreamContract),
    Decoded {
        contract: Option<Arc<ByteStreamContract>>,
        endings: Vec<TokenId>,
        preserved: std::collections::BTreeSet<u32>,
    },
}
impl ConstraintTokens {
    pub(crate) fn decoded(
        endings: Vec<TokenId>,
        preserved: &std::collections::BTreeSet<u32>,
        contract: Option<Arc<ByteStreamContract>>,
    ) -> Self {
        Self::Decoded {
            contract,
            endings,
            preserved: preserved.clone(),
        }
    }
}

pub(crate) struct ContentConstraint {
    identity: Arc<crate::constraint_workspace::ConstraintOwnerIdentity>,
    normalization: Normalization,
    projection_kind: ProjectionKind,
    prefix: String,
    max_bytes: usize,
    endings: HashSet<TokenId>,
    vocabulary: HashSet<TokenId>,
    codec: Codec,
    plain_vocabulary: Option<GrammarTokenVocabulary>,
    preserved: std::collections::BTreeSet<u32>,
    state: Mutex<State>,
}

impl ContentConstraint {
    pub(crate) fn json_schema(
        tokenizer: &Tokenizer,
        schema: &serde_json::Value,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::json_schema(schema, max_bytes)?,
            Normalization::Json,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }
    pub(crate) fn raw_json_schema(
        tokenizer: &Tokenizer,
        schema: &serde_json::Value,
        max_bytes: usize,
        contract: ByteStreamContract,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::json_schema(schema, max_bytes)?,
            Normalization::Json,
            ProjectionKind::Plain,
            "",
            max_bytes,
            ConstraintTokens::Raw(contract.into_raw()),
        )
    }

    pub(crate) fn xml_tool_call(
        tokenizer: &Tokenizer,
        grammar: &str,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::lark(grammar, max_bytes)?,
            Normalization::CanonicalXml,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }

    pub(crate) fn text(
        tokenizer: &Tokenizer,
        grammar: &crate::config::TextGrammar,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        let cursor = match grammar {
            crate::config::TextGrammar::Regex(pattern) => {
                GrammarByteCursor::regex(pattern, max_bytes)?
            }
            crate::config::TextGrammar::Lark(source) => GrammarByteCursor::lark(source, max_bytes)?,
        };
        Self::new(
            tokenizer,
            cursor,
            Normalization::Literal,
            projection_kind,
            prefix,
            max_bytes,
            tokens,
        )
    }
    fn new(
        tokenizer: &Tokenizer,
        mut json: GrammarByteCursor,
        normalization: Normalization,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        let (raw, decoded, endings, preserved) = match tokens {
            ConstraintTokens::Raw(contract) => {
                (Some(contract), None, Vec::new(), Default::default())
            }
            ConstraintTokens::Decoded {
                contract,
                endings,
                preserved,
            } => (None, contract, endings, preserved),
        };
        let vocabulary = tokenizer
            .inner()
            .get_vocab(true)
            .values()
            .copied()
            .collect::<HashSet<_>>();
        let contract = match raw {
            Some(contract) => Some(Arc::new(contract)),
            None => match decoded {
                Some(contract) => Some(contract),
                None => ByteStreamContract::resolve_output(tokenizer, &preserved)?.map(Arc::new),
            },
        };
        let codec = match contract {
            Some(contract) => Codec::Bytes(contract),
            None => Codec::Canonical(Box::new(tokenizer.clone())),
        };
        let mut projection = projection_kind.create(prefix, max_bytes)?;
        let raw = projection.content(false)?;
        let normalized = (|| -> anyhow::Result<LogicalPrefix> {
            let normalized = normalization.parse(&raw)?;
            if let GrammarCandidate::Rejected { byte_offset } = normalized.preview(&mut json, "", b"")? {
                anyhow::bail!("content constraint prefix is rejected by its grammar at logical byte {byte_offset}; provide a grammar-valid partial content value or adjust the grammar");
            }
            json.commit(normalized.canonical().as_bytes())
                .context("commit normalized assistant prefill to the JSON recognizer")?;
            Ok(normalized)
        })().map_err(|source| ConstraintPrefixError { source })?;
        let plain_vocabulary = match (&projection_kind, &codec) {
            (ProjectionKind::Plain, Codec::Bytes(contract))
                if !matches!(normalization, Normalization::CanonicalXml)
                    && !contract.has_literal_replace() =>
            {
                Some(GrammarTokenVocabulary::new(&contract.pieces)?)
            }
            _ => None,
        };
        let decoder = codec.new_state(&preserved);
        Ok(Self {
            identity: Arc::new(crate::constraint_workspace::ConstraintOwnerIdentity),
            normalization,
            projection_kind,
            prefix: prefix.into(),
            max_bytes,
            endings: endings.into_iter().collect(),
            vocabulary,
            codec,
            plain_vocabulary,
            preserved: preserved.clone(),
            state: Mutex::new(State {
                projection,
                decoder,
                json,
                history: ContentTokenHistory::default(),
                raw,
                normalized,
                ended: false,
            }),
        })
    }

    pub(crate) fn prepare_capacity(
        &self,
        required: usize,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<PreparedContentCapacity> {
        let state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("response content history state is poisoned; rebuild this constraint")
        })?;
        let replacement = if required > state.history.capacity() {
            let capacity = required.checked_next_power_of_two().unwrap_or(required);
            Some(scope.allocate(capacity, crate::ProcessorAllocationRole::History).context("admit response content committed token history before decoder/parser mutation; release Host headroom or shorten generation")?)
        } else {
            None
        };
        Ok(PreparedContentCapacity {
            identity: self.identity.clone(),
            replacement,
        })
    }
    pub(crate) fn install_capacity(&self, prepared: PreparedContentCapacity) -> anyhow::Result<()> {
        ensure!(
            Arc::ptr_eq(&self.identity, &prepared.identity),
            "prepared content capacity belongs to another grammar; prepare the matching lazy recognizer before consuming its history"
        );
        let mut state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("response content history state is poisoned; rebuild this constraint")
        })?;
        state.history.install(prepared.replacement)
    }

    fn reset(&self, state: &mut State) -> anyhow::Result<()> {
        state.projection = self.projection_kind.create(&self.prefix, self.max_bytes)?;
        state.decoder = self.codec.new_state(&self.preserved);
        state.history.clear();
        state.raw = state.projection.content(false)?;
        state.normalized = self.normalization.parse(&state.raw)?;
        state.json.reset();
        state.json.commit(state.normalized.canonical().as_bytes())?;
        state.ended = false;
        Ok(())
    }

    /// Restart a raw lazy JSON value at a captured byte offset, which can fall
    /// inside a model token or an unfinished UTF-8 scalar. The caller has
    /// already proved an identity byte decoder and serializes activation.
    pub(crate) fn seed_raw_bytes(&self, bytes: &[u8]) -> anyhow::Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("lazy JSON state is poisoned; restart this completion"))?;
        self.reset(&mut state)?;
        let result = (|| {
            ensure!(
                state.decoder.is_identity()
                    && matches!(self.projection_kind, ProjectionKind::Plain),
                "lazy JSON raw replay requires a plain identity byte decoder; use a supported raw tokenizer contract"
            );
            let State {
                projection,
                json,
                raw,
                normalized,
                ..
            } = &mut *state;
            ensure!(
                Self::admit_preview(projection.with_preview(bytes, false, |view| {
                    Self::inspect_grammar(
                        view,
                        json,
                        raw,
                        normalized.canonical(),
                        false,
                        self.normalization,
                    )
                }))?,
                "lazy JSON trigger replay is not a viable JSON Schema prefix; include the captured trigger and its suffix in the schema value"
            );
            self.advance_bytes(&mut state, bytes, false)
        })();
        match result {
            Err(operation) => {
                if let Err(recovery) = self.reset(&mut state) {
                    return Err(ResponseConstraintRecovery {
                        operation,
                        recovery,
                    }
                    .into());
                }
                Err(operation)
            }
            result => result,
        }
    }

    fn inspect_grammar(
        view: TextView<'_>,
        json: &mut GrammarByteCursor,
        base_raw: &str,
        base_canonical: &str,
        terminal: bool,
        normalization: Normalization,
    ) -> anyhow::Result<bool> {
        let published = view.content(terminal);
        if projection_extension(&published, base_raw, terminal, "content")?.is_none() {
            return Ok(true);
        }
        let grammar = if terminal {
            published.clone()
        } else {
            view.grammar_content()
        };
        let normalized = normalization.parse(&grammar)?;
        let pending = view.pending_bytes()?;
        let status = normalized.preview(json, base_canonical, pending)?;
        if let GrammarCandidate::Viable { complete } = status
            && (!terminal || complete)
        {
            return Ok(true);
        }
        // End trimming can hide whitespace only after a complete value. An
        // incomplete JSON string must validate its provisional trailing data.
        if pending.is_empty() || view.pending_can_be_trimmed() {
            let trimmed = normalization.parse(&published)?;
            let status = trimmed.preview(json, base_canonical, b"")?;
            return Ok(matches!(
                status,
                GrammarCandidate::Viable { complete: true }
            ));
        }
        Ok(false)
    }

    fn inspect(&self, state: &mut State, id: TokenId) -> anyhow::Result<bool> {
        if !self.vocabulary.contains(&id) || state.ended {
            return Ok(false);
        }
        let terminal = self.endings.contains(&id);
        let mut fork = state.decoder.try_clone()?;
        let bytes = self.decode(&mut fork, id, terminal, true)?;
        let retained = match &fork {
            DecoderState::Bytes(decoder) => decoder.retained_bytes(),
            _ => 0,
        };
        if state
            .projection
            .retained_bytes()
            .checked_add(bytes.len())
            .and_then(|size| size.checked_add(retained))
            .is_none_or(|size| size > self.max_bytes)
        {
            return Err(ResponseBufferExceeded {
                limit: self.max_bytes,
            }
            .into());
        }
        if !terminal
            && let DecoderState::Bytes(decoder) = &fork
            && decoder.has_literal_replace()
            && decoder.retained_bytes() > 0
        {
            return self.literal_can_continue(state, bytes, decoder.clone());
        }
        let suffix = match &fork {
            DecoderState::Bytes(decoder) if !terminal => {
                Some((decoder.provisional_tail(self.max_bytes)?, decoder.clone()))
            }
            _ => None,
        };
        let State {
            projection,
            json,
            raw,
            normalized,
            ..
        } = state;
        if let Some((tail, decoder)) = suffix
            && !tail.is_empty()
        {
            let mut provisional = bytes.clone();
            provisional.extend(tail);
            if Self::admit_preview(projection.with_preview(&provisional, false, |view| {
                Self::inspect_grammar(
                    view,
                    json,
                    raw,
                    normalized.canonical(),
                    false,
                    self.normalization,
                )
            }))? {
                return Ok(true);
            }
            return self.suffix_can_end(state, bytes, decoder);
        }
        projection.with_preview(&bytes, terminal, |view| {
            Self::inspect_grammar(
                view,
                json,
                raw,
                normalized.canonical(),
                terminal,
                self.normalization,
            )
        })
    }

    /// Explore actual eligible token continuations of delayed literal output.
    /// A held pattern prefix is not an unconditional provisional text suffix.
    fn literal_can_continue(
        &self,
        state: &mut State,
        bytes: Vec<u8>,
        decoder: ByteStreamState,
    ) -> anyhow::Result<bool> {
        use std::collections::VecDeque;
        const MAX_STATES: usize = 4096;
        const MAX_WORK: usize = 262144;
        let memory_limit = self
            .max_bytes
            .saturating_mul(4)
            .clamp(4096, 16 * 1024 * 1024);
        let Codec::Bytes(contract) = &self.codec else {
            unreachable!("literal state owns byte codec")
        };
        let mut ids = self.vocabulary.iter().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        let mut catalogue_work = 0usize;
        for id in &ids {
            catalogue_work = catalogue_work
                .checked_add(contract.pieces[*id as usize].len())
                .and_then(|n| n.checked_add(64))
                .context("literal continuation catalogue work overflow")?;
        }
        ensure!(
            catalogue_work <= 256 * 1024 * 1024,
            "literal continuation catalogue exceeds its 256 MiB work budget; reduce tokenizer vocabulary"
        );
        let mut pieces = HashSet::new();
        ids.retain(|id| {
            pieces.insert((
                contract.kinds[*id as usize],
                contract.pieces[*id as usize].as_slice(),
                self.endings.contains(id),
            ))
        });
        let mut queue = VecDeque::from([(bytes, decoder)]);
        let mut visited = HashSet::new();
        let mut memory = 0usize;
        let mut work = 0usize;
        let mut byte_work = 0usize;
        let mut transform_work = crate::byte_stream::StreamWork::new(256 * 1024 * 1024);
        while let Some((output, decoder)) = queue.pop_front() {
            transform_work.charge(
                output.len() + decoder.storage_bytes(),
                "literal continuation EOF clone",
            )?;
            let mut terminal = output.clone();
            terminal.extend(decoder.clone().finish_with_work(
                self.max_bytes.saturating_sub(terminal.len()),
                &mut transform_work,
            )?);
            if Self::admit_preview(state.projection.with_preview(&terminal, true, |view| {
                Self::inspect_grammar(
                    view,
                    &mut state.json,
                    &state.raw,
                    state.normalized.canonical(),
                    true,
                    self.normalization,
                )
            }))? {
                return Ok(true);
            }
            let mut effects = HashSet::new();
            let mut effect_memory = 0usize;
            for &id in &ids {
                work = work
                    .checked_add(1)
                    .context("literal decoder viability work overflow")?;
                ensure!(
                    work <= MAX_WORK,
                    "literal Replace continuation viability exceeds its {MAX_WORK}-transition budget; simplify decoder stages/patterns or use a tokenizer with fewer distinct continuations"
                );
                let piece = contract
                    .pieces
                    .get(id as usize)
                    .context("literal continuation token is absent from byte vocabulary")?;
                if piece.is_empty() && !self.endings.contains(&id) {
                    continue;
                }
                byte_work = byte_work
                    .checked_add(piece.len())
                    .and_then(|n| n.checked_add(decoder.storage_bytes()))
                    .and_then(|n| n.checked_add(output.len()))
                    .context("literal decoder byte-work overflow")?;
                ensure!(
                    byte_work <= 256 * 1024 * 1024,
                    "literal Replace continuation viability exceeds its 256 MiB byte-work budget; simplify decoder state or vocabulary continuations"
                );
                let mut next = decoder.clone();
                let mut emitted = output.clone();
                emitted.extend_from_slice(&next.step_with_work(
                    piece,
                    contract.kinds[id as usize],
                    self.max_bytes.saturating_sub(emitted.len()),
                    &mut transform_work,
                )?);
                let terminal = self.endings.contains(&id);
                if terminal {
                    emitted.extend(next.finish_with_work(
                        self.max_bytes.saturating_sub(emitted.len()),
                        &mut transform_work,
                    )?);
                }
                if state
                    .projection
                    .retained_bytes()
                    .checked_add(emitted.len())
                    .and_then(|n| n.checked_add(next.retained_bytes()))
                    .is_none_or(|n| n > self.max_bytes)
                {
                    continue;
                }
                if !Self::admit_preview(state.projection.with_preview(
                    &emitted,
                    terminal,
                    |view| {
                        Self::inspect_grammar(
                            view,
                            &mut state.json,
                            &state.raw,
                            state.normalized.canonical(),
                            terminal,
                            self.normalization,
                        )
                    },
                ))? {
                    continue;
                }
                if terminal || next.retained_bytes() == 0 {
                    return Ok(true);
                }
                let effect = (emitted, next);
                if effects.contains(&effect) {
                    continue;
                }
                let effect_bytes = effect
                    .0
                    .len()
                    .checked_add(effect.1.storage_bytes())
                    .and_then(|n| n.checked_mul(4))
                    .and_then(|n| n.checked_add(128))
                    .context("literal decoder effect memory overflow")?;
                effect_memory = effect_memory
                    .checked_add(effect_bytes)
                    .context("literal effect memory overflow")?;
                ensure!(
                    memory
                        .checked_add(effect_memory)
                        .is_some_and(|n| n <= memory_limit),
                    "literal Replace continuation effects exceed {memory_limit}-byte search budget; simplify decoder composition"
                );
                effects.insert(effect.clone());
                let (emitted, next) = effect;

                if emitted == output && next == decoder {
                    continue;
                }
                let key = (emitted, next);
                if visited.contains(&key) {
                    continue;
                }
                memory = memory
                    .checked_add(
                        4usize.saturating_mul(
                            key.0.len() + key.1.storage_bytes() + size_of_val(&key),
                        ) + 128,
                    )
                    .context("literal decoder viability memory overflow")?;
                ensure!(
                    visited.len() < MAX_STATES && memory <= memory_limit,
                    "literal Replace continuation viability exceeds its {MAX_STATES}-state/{memory_limit}-byte budget; simplify decoder composition or retained patterns"
                );
                visited.insert(key.clone());
                queue.push_back(key);
            }
        }
        Ok(false)
    }

    /// When the full delayed tail is invalid, release only those prefixes which
    /// an actual continuation of this decoder can expose before ending.
    fn suffix_can_end(
        &self,
        state: &mut State,
        bytes: Vec<u8>,
        decoder: ByteStreamState,
    ) -> anyhow::Result<bool> {
        use std::collections::VecDeque;
        const MAX_STATES: usize = 4096;
        let memory_limit = self
            .max_bytes
            .saturating_mul(4)
            .clamp(4096, 16 * 1024 * 1024);
        let mut memory = 0usize;
        let mut visited = HashSet::new();
        let mut queue = VecDeque::from([(bytes, decoder)]);
        while let Some((bytes, decoder)) = queue.pop_front() {
            let mut terminal = bytes.clone();
            terminal.extend(decoder.clone().finish(self.max_bytes)?);
            if Self::admit_preview(state.projection.with_preview(&terminal, true, |view| {
                Self::inspect_grammar(
                    view,
                    &mut state.json,
                    &state.raw,
                    state.normalized.canonical(),
                    true,
                    self.normalization,
                )
            }))? {
                return Ok(true);
            }
            for continuation in decoder.suffix_continuations() {
                let mut next = decoder.clone();
                let mut output = bytes.clone();
                output.extend_from_slice(&next.step(
                    &continuation,
                    crate::byte_stream::BytePieceKind::Text,
                    self.max_bytes,
                )?);
                if state
                    .projection
                    .retained_bytes()
                    .checked_add(output.len())
                    .and_then(|size| size.checked_add(next.retained_bytes()))
                    .is_none_or(|size| size > self.max_bytes)
                {
                    continue;
                }
                if !Self::admit_preview(state.projection.with_preview(&output, false, |view| {
                    Self::inspect_grammar(
                        view,
                        &mut state.json,
                        &state.raw,
                        state.normalized.canonical(),
                        false,
                        self.normalization,
                    )
                }))? {
                    continue;
                }
                let key = (output, next);
                if visited.contains(&key) {
                    continue;
                }
                memory = memory.saturating_add(
                    4 * (key.0.len() + key.1.storage_bytes() + std::mem::size_of_val(&key)) + 128,
                );
                anyhow::ensure!(
                    visited.len() < MAX_STATES && memory <= memory_limit,
                    "tokenizer.decoder trailing Strip viability exceeded its {MAX_STATES}-state/{memory_limit}-byte search budget; reduce Strip stop counts or simplify the composed Strip stages"
                );
                visited.insert(key.clone());
                queue.push_back(key);
            }
        }
        Ok(false)
    }

    fn token_allowed(&self, state: &mut State, id: TokenId) -> anyhow::Result<bool> {
        Self::admit_preview(self.inspect(state, id))
    }

    fn admit_preview(result: anyhow::Result<bool>) -> anyhow::Result<bool> {
        match result {
            Err(error)
                if error.is::<std::str::Utf8Error>()
                    || error.is::<IncompleteResponseUtf8>()
                    || error.is::<MissingResponseField>()
                    || error.is::<ResponseBufferExceeded>()
                    || error.is::<GrammarByteBudgetExceeded>()
                    || error.is::<ByteStreamBufferExceeded>()
                    || error.is::<NonMonotonicText>()
                    || error.is::<InvalidJsonEscape>()
                    || error.is::<NonMonotonicProjection>() =>
            {
                Ok(false)
            }
            result => result,
        }
    }

    /// Test end of the logical decoded text without inventing an EOS token.
    /// Ordinary ending tokens may contain real grammar characters; checking a
    /// candidate ending is therefore different from checking existing output.
    pub(crate) fn can_finish(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<bool> {
        let mut prepared = self.prepare(context, scope)?;
        self.can_finish_prepared(context, &mut prepared)
    }

    pub(crate) fn can_finish_prepared(
        &self,
        context: &ProcessorContext,
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<bool> {
        self.allowed_next_tokens(context, TokenCandidateSource::empty(), &mut [], prepared)?;
        let mut state = self.state.lock().map_err(|_| anyhow::anyhow!("response content constraint state is poisoned; restart generation with a fresh constraint"))?;
        if state.ended {
            return Ok(true);
        }
        let mut decoder = state.decoder.try_clone()?;
        let pending = match (&self.codec, &mut decoder) {
            (Codec::Bytes(_), DecoderState::Bytes(state)) => state.finish(self.max_bytes)?,
            (Codec::Canonical(tokenizer), DecoderState::Canonical(state)) => {
                state.finish(tokenizer)?.into_bytes()
            }
            _ => anyhow::bail!(
                "logical completion decoder does not match its tokenizer contract; restart generation with a fresh constraint"
            ),
        };
        let State {
            projection,
            json,
            raw,
            normalized,
            ..
        } = &mut *state;
        Self::admit_preview(projection.with_preview(&pending, true, |view| {
            Self::inspect_grammar(
                view,
                json,
                raw,
                normalized.canonical(),
                true,
                self.normalization,
            )
        }))
    }

    fn decode(
        &self,
        decoder: &mut DecoderState,
        id: TokenId,
        terminal: bool,
        preview: bool,
    ) -> anyhow::Result<Vec<u8>> {
        match (&self.codec, decoder) {
            (Codec::Bytes(contract), DecoderState::Bytes(state)) => {
                let piece = contract
                    .pieces
                    .get(id as usize)
                    .context("content grammar token has no declared byte piece")?;
                let mut bytes = state
                    .step(piece, contract.kinds[id as usize], self.max_bytes)?
                    .into_owned();
                state.check_buffer(self.max_bytes)?;
                if terminal {
                    bytes.extend(state.finish(self.max_bytes.saturating_sub(bytes.len()))?);
                }
                Ok(bytes)
            }
            (Codec::Canonical(tokenizer), DecoderState::Canonical(state)) => {
                let mut text = state.step(tokenizer, id)?;
                if terminal {
                    text.push_str(&state.finish(tokenizer)?);
                } else if preview {
                    text.push_str(&state.try_clone()?.finish(tokenizer)?);
                }
                Ok(text.into_bytes())
            }
            _ => anyhow::bail!(
                "content grammar decoder state does not match its resolved tokenizer contract; restart generation with a fresh constraint"
            ),
        }
    }

    fn advance(&self, state: &mut State, id: TokenId) -> anyhow::Result<()> {
        state.history.ensure_append()?;
        let bytes = self.decode(&mut state.decoder, id, self.endings.contains(&id), false)?;
        self.advance_bytes(state, &bytes, self.endings.contains(&id))?;
        state.history.push(id)?;
        state.ended = self.endings.contains(&id);
        Ok(())
    }

    fn advance_bytes(&self, state: &mut State, bytes: &[u8], terminal: bool) -> anyhow::Result<()> {
        let retained = match &state.decoder {
            DecoderState::Bytes(decoder) => decoder.retained_bytes(),
            _ => 0,
        };
        if state
            .projection
            .retained_bytes()
            .checked_add(bytes.len())
            .and_then(|size| size.checked_add(retained))
            .is_none_or(|size| size > self.max_bytes)
        {
            return Err(ResponseBufferExceeded {
                limit: self.max_bytes,
            }
            .into());
        }
        state.projection.commit(bytes)?;
        let raw = if terminal {
            state.projection.content(true)?
        } else {
            state.projection.content(false)?
        };
        if projection_extension(&raw, &state.raw, terminal, "content")?.is_some() {
            let normalized = self.normalization.parse(&raw)?;
            if let Some(suffix) = normalized
                .canonical()
                .strip_prefix(state.normalized.canonical())
            {
                state.json.commit(suffix.as_bytes())?;
            } else {
                state
                    .json
                    .replace_prefix(normalized.canonical().as_bytes())?;
            }
            state.raw = raw;
            state.normalized = normalized;
        }
        Ok(())
    }
}

impl Constraint for ContentConstraint {
    fn prepare(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        // Candidate previews never append committed history. Synchronizing an
        // ordinary mask needs exactly the supplied token count.
        let capacity = self.prepare_capacity(context.generated_tokens.len(), scope)?;
        Ok(crate::PreparedConstraint::with_history(
            context,
            scope,
            self.identity.clone(),
            capacity.replacement,
        ))
    }
    fn prepare_advance(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        let required = context
            .generated_tokens
            .len()
            .checked_add(1)
            .context("response content quantum history length overflows; shorten generation")?;
        let capacity = self.prepare_capacity(required, scope)?;
        Ok(crate::PreparedConstraint::with_history(
            context,
            scope,
            self.identity.clone(),
            capacity.replacement,
        )
        .for_successor(context))
    }

    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        candidates.validate_mask(allowed)?;
        let replacement = prepared.take_history(context, &self.identity)?;
        let mut state = self.state.lock().map_err(|_|anyhow::anyhow!(
            "response content constraint state is poisoned; restart this generation with a fresh constraint"))?;
        state.history.install(replacement)?;
        if !context.generated_tokens.starts_with(&state.history) {
            self.reset(&mut state)?;
        }
        let result = (|| {
            for &id in &context.generated_tokens[state.history.len()..] {
                ensure!(
                    self.token_allowed(&mut state, id)?,
                    "response content history token {id} at generated offset {} is rejected; supply history admitted by the same tokenizer, template and grammar",
                    state.history.len()
                );
                self.advance(&mut state, id)?;
            }
            if state.ended {
                allowed.fill(false);
                return Ok(());
            }
            if candidates.is_empty() {
                return Ok(());
            }
            if let (Some(vocabulary), Codec::Bytes(contract)) =
                (&self.plain_vocabulary, &self.codec)
                && state.decoder.is_identity()
                && !state.normalized.has_pending_escape()
                // A removed whitespace suffix closes the raw JSON lexeme.
                // Extending its canonical bytes directly could admit `1 e2`.
                && !(matches!(self.normalization, Normalization::Json)
                    && state.raw.ends_with([' ', '\t', '\r', '\n'])
                    && !state.normalized.canonical().ends_with([' ', '\t', '\r', '\n']))
            {
                let mask = {
                    let current = &mut *state;
                    let pending = current.projection.plain_pending()?.context(
                        "compiled plain JSON vocabulary requires a plain text projection",
                    )?;
                    current.json.vocabulary_mask(vocabulary, pending)?
                };
                for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                    *target = {
                        let id = candidate.token_id;
                        let piece = contract.pieces.get(id as usize);
                        // The trie walks literal model bytes. Escapes and DEL
                        // can change JSON recognizer spelling, so preview those
                        // through the canonical normalization/projection path.
                        if !self.endings.contains(&id)
                            && let Some(piece) = piece.filter(|piece| {
                                !piece.is_empty()
                                    && !piece.iter().any(|&byte| matches!(byte, b'\\' | 0x7f))
                                    && !(matches!(self.normalization, Normalization::Json)
                                        && piece.last().is_some_and(|byte| {
                                            matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
                                        }))
                            })
                            && !(state.normalized.canonical().is_empty()
                                && piece.first().is_some_and(u8::is_ascii_whitespace))
                        {
                            (id as usize) < mask.len()
                                && mask.get(id as usize)
                                && state.projection.can_append_plain(piece.len())
                        } else {
                            self.token_allowed(&mut state, id)?
                        }
                    };
                }
                return Ok(());
            }
            for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                if self.plain_vocabulary.is_some()
                    && state.normalized.has_pending_escape()
                    && state.decoder.is_identity()
                    && let Codec::Bytes(contract) = &self.codec
                    && !contract
                        .pieces
                        .get(candidate.token_id as usize)
                        .is_some_and(|piece| state.normalized.pending_piece_syntax_viable(piece))
                {
                    *target = false;
                    continue;
                }
                *target = self.token_allowed(&mut state, candidate.token_id)?;
            }
            Ok(())
        })();
        match result {
            Err(operation) => {
                if let Err(recovery) = self.reset(&mut state) {
                    return Err(ResponseConstraintRecovery {
                        operation,
                        recovery,
                    }
                    .into());
                }
                Err(operation)
            }
            result => result,
        }
    }
    fn name(&self) -> &str {
        match self.normalization {
            Normalization::Json => "json_constraint",
            Normalization::Literal => "response_grammar_constraint",
            Normalization::CanonicalXml => "xml_tool_constraint",
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::logits::TokenCandidate;
    macro_rules! assert_mask_eq {($left:expr,$right:expr $(,$($rest:tt)*)?)=>{assert_eq!(core::convert::AsRef::<[bool]>::as_ref(&$left),core::convert::AsRef::<[bool]>::as_ref(&$right) $(,$($rest)*)?)};}

    use super::*;
    use crate::config::{GenerateConstraint, GenerateOptions};
    use crate::processors::build_processor_chain;
    use crate::response_template::ResponseTemplate;
    use crate::token_candidate::ConstraintMaskTestExt as _;
    use serde_json::{Value, json};

    fn tokenizer(byte_level: bool) -> Tokenizer {
        let mut value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        for (old, new, id) in [
            ("hello", if byte_level { "Ã" } else { "hello" }, 4),
            ("world", if byte_level { "©" } else { "world" }, 5),
            ("tok16", if byte_level { "ÿ" } else { "tok16" }, 16),
            ("tok22", "[/r]{\"n\":1}", 22),
            ("tok23", "[/r]{\"n\":2}", 23),
            ("tok24", "[/r]bad", 24),
            ("tok25", "thought", 25),
        ] {
            vocab.remove(old);
            vocab.insert(new.into(), json!(id));
        }
        if byte_level {
            value["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":false,
                "vocab":value["model"]["vocab"],"merges":[]});
            value["decoder"] = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        }
        value["added_tokens"] = json!([{"id":3,"content":"<eos>","single_word":false,"lstrip":false,
            "rstrip":false,"normalized":false,"special":true}]);
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        Tokenizer::from_file(path).unwrap()
    }

    fn history_constraint() -> ContentConstraint {
        ContentConstraint::text(
            &tokenizer(false),
            &crate::config::TextGrammar::Regex("hello world".into()),
            ProjectionKind::Plain,
            "",
            4096,
            ConstraintTokens::decoded(vec![3], &Default::default(), None),
        )
        .unwrap()
    }

    #[test]
    fn content_history_quota_refusal_precedes_decoder_mutation_and_retry_preserves_truncated_backing()
     {
        use onnx_runtime_memory_api::Tier;
        let scope = crate::ProcessorAllocationScope::standalone(12);
        let constraint = history_constraint();
        let source = [TokenCandidate {
            token_id: 3,
            text: "",
            is_eos: true,
        }];
        let candidates = TokenCandidateSource::from_slice(&source);
        let context = ProcessorContext {
            generated_tokens: &[4, 5],
            ..Default::default()
        };
        let blocker = scope
            .allocate::<u8>(5, crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let failure = constraint
            .prepare(&context, &scope)
            .err()
            .expect("eight-byte history must not fit beside the five-byte blocker");
        assert!(format!("{failure:#}").contains("response content committed token history"));
        {
            let state = constraint.state.lock().unwrap();
            assert!(state.history.is_empty());
            assert_eq!(state.history.capacity(), 0);
            assert!(state.raw.is_empty());
        }
        assert_eq!(scope.memory_governor().used(Tier::Host), 5);
        drop(blocker);
        let mut prepared = constraint.prepare(&context, &scope).unwrap();
        assert_eq!(
            constraint.state.lock().unwrap().history.capacity(),
            0,
            "preparation owns but does not publish replacement storage"
        );
        let mut allowed = [false];
        constraint
            .allowed_next_tokens(&context, candidates, &mut allowed, &mut prepared)
            .unwrap();
        assert_eq!(allowed, [true]);
        let pointer = constraint.state.lock().unwrap().history.as_ptr();
        assert_eq!(&*constraint.state.lock().unwrap().history, &[4, 5]);
        for (history, complete) in [(&[4][..], false), (&[4, 5][..], true)] {
            let context = ProcessorContext {
                generated_tokens: history,
                ..Default::default()
            };
            let mut prepared = constraint.prepare(&context, &scope).unwrap();
            constraint
                .allowed_next_tokens(&context, candidates, &mut allowed, &mut prepared)
                .unwrap();
            assert_eq!(allowed, [complete]);
            assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
            assert_eq!(scope.memory_governor().used(Tier::Host), 8);
        }
        drop(constraint);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }

    #[test]
    fn content_history_capacity_stages_old_plus_new_peak_and_copies_current_prefix_only_at_commit()
    {
        use onnx_runtime_memory_api::Tier;
        let scope = crate::ProcessorAllocationScope::standalone(24);
        let constraint = history_constraint();
        let context = ProcessorContext {
            generated_tokens: &[4, 5],
            ..Default::default()
        };
        let mut prepared = constraint.prepare(&context, &scope).unwrap();
        constraint
            .allowed_next_tokens(
                &context,
                TokenCandidateSource::empty(),
                &mut [],
                &mut prepared,
            )
            .unwrap();
        let pointer = constraint.state.lock().unwrap().history.as_ptr();
        let blocker = scope
            .allocate::<u8>(8, crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        assert!(constraint.prepare_capacity(4, &scope).is_err());
        assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
        assert_eq!(&*constraint.state.lock().unwrap().history, &[4, 5]);
        drop(blocker);
        let candidate = constraint.prepare_capacity(4, &scope).unwrap();
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            24,
            "old and unpublished new capacities remain funded simultaneously"
        );
        assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
        constraint.install_capacity(candidate).unwrap();
        assert_eq!(&*constraint.state.lock().unwrap().history, &[4, 5]);
        assert_ne!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
        assert_eq!(scope.memory_governor().used(Tier::Host), 16);
        let wrong = history_constraint();
        let candidate = constraint
            .prepare_capacity(8, &crate::ProcessorAllocationScope::standalone(32))
            .unwrap();
        assert!(
            wrong.install_capacity(candidate).is_err(),
            "capacity proof cannot transfer across recognizer identities"
        );
        drop(constraint);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }

    #[test]
    fn raw_json_seed_handles_partial_utf8_rejection_and_reactivation() {
        let tokenizer = tokenizer(true);
        let preserved = tokenizer
            .inner()
            .get_vocab(true)
            .values()
            .copied()
            .collect();
        let constraint = ContentConstraint::json_schema(
            &tokenizer,
            &json!({"const":"é"}),
            ProjectionKind::Plain,
            "",
            128,
            crate::response_constraint::ConstraintTokens::decoded(vec![], &preserved, None),
        )
        .unwrap();
        constraint.seed_raw_bytes(b"\"\xc3").unwrap();
        assert!(
            !constraint
                .can_finish(
                    &ProcessorContext::default(),
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap()
        );
        let candidate = TokenCandidate {
            token_id: 5,
            text: "",
            is_eos: false,
        };
        assert_mask_eq!(
            constraint
                .mask_owned_for_test(&ProcessorContext::default(), &[candidate])
                .unwrap(),
            [true]
        );
        assert!(constraint.seed_raw_bytes(b"\"wrong\"").is_err());
        constraint.seed_raw_bytes("\"é\"".as_bytes()).unwrap();
        assert!(
            constraint
                .can_finish(
                    &ProcessorContext::default(),
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap()
        );
        constraint.seed_raw_bytes(b"\"\\u00e9\"").unwrap();
        assert!(
            constraint
                .can_finish(
                    &ProcessorContext::default(),
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap()
        );
        assert!(constraint.seed_raw_bytes(&[b' '; 129]).is_err());
        constraint.seed_raw_bytes("\"é\"".as_bytes()).unwrap();
        assert!(
            constraint
                .can_finish(
                    &ProcessorContext::default(),
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap()
        );
    }

    #[test]
    fn logical_text_grammar_checks_ordinary_eos_without_special_registration() {
        let tokenizer = Tokenizer::from_file(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/onnx_genai_workflows/realtime/tokenizer.json"),
        )
        .unwrap();
        let grammar = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex("hello world <eos>".into()),
            ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
            ),
        )
        .unwrap();
        let eos = [TokenCandidate {
            token_id: 3,
            text: "<eos>",
            is_eos: true,
        }];
        for (tokens, expected) in [(vec![], false), (vec![4], false), (vec![4, 5], true)] {
            let context = ProcessorContext {
                generated_tokens: &tokens,
                ..Default::default()
            };
            assert_mask_eq!(
                grammar.mask_owned_for_test(&context, &eos).unwrap(),
                [expected]
            );
        }
        let plain = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex("hello world".into()),
            ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
            ),
        )
        .unwrap();
        let context = ProcessorContext {
            generated_tokens: &[4, 5],
            ..Default::default()
        };
        assert!(
            plain
                .can_finish(
                    &context,
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap()
        );
        assert_mask_eq!(
            plain.mask_owned_for_test(&context, &eos).unwrap(),
            [false],
            "an ordinary ending piece would add unwanted text after the completed root"
        );
    }
    #[test]
    fn projected_text_grammars_allow_reasoning_then_constrain_literal_content_and_rewinds() {
        use crate::config::TextGrammar;
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level);
            for grammar in [
                TextGrammar::Regex(r#"\{"n":1\}"#.into()),
                TextGrammar::Lark(r#"start: "{\"n\":1}""#.into()),
            ] {
                let mut options = options(&tokenizer);
                options.constraint = Some(match grammar {
                    TextGrammar::Regex(pattern) => GenerateConstraint::Regex {
                        pattern,
                        prefix: String::new(),
                    },
                    TextGrammar::Lark(grammar) => GenerateConstraint::Lark {
                        grammar,
                        prefix: String::new(),
                    },
                });
                let mut ambiguous = options.clone();
                if let Some(
                    GenerateConstraint::Regex { prefix, .. }
                    | GenerateConstraint::Lark { prefix, .. },
                ) = &mut ambiguous.constraint
                {
                    *prefix = "unowned prefix".to_owned();
                }
                assert!(
                    build_processor_chain(
                        &ambiguous,
                        Some(&tokenizer),
                        false,
                        None,
                        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024)
                    )
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("response_projection")
                );
                let chain = build_processor_chain(
                    &options,
                    Some(&tokenizer),
                    false,
                    None,
                    crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                )
                .unwrap();
                let initial = mask(&chain, &[]);
                assert!(initial[22].is_finite());
                assert!(!initial[23].is_finite());
                assert!(!initial[24].is_finite());
                assert!(initial[25].is_finite());
                assert!(!initial[3].is_finite());
                let after_thought = mask(&chain, &[25]);
                assert!(after_thought[22].is_finite());
                assert!(!after_thought[23].is_finite());
                assert!(mask(&chain, &[25, 22])[3].is_finite());
                assert_eq!(mask(&chain, &[]), initial);
            }
        }
    }

    fn project(
        options: &mut GenerateOptions,
        template: std::sync::Arc<ResponseTemplate>,
        prefix: &str,
        tokenizer: &Tokenizer,
    ) {
        options.response_projection = Some(
            crate::response_template::ResponseProjection::resolve(
                template,
                prefix.to_owned(),
                options.max_constraint_bytes,
                Some(tokenizer),
            )
            .unwrap(),
        );
    }

    fn options(tokenizer: &Tokenizer) -> GenerateOptions {
        GenerateOptions {
            max_constraint_bytes: 4096,
            eos_token_id: Some(3),
            greedy: true,
            response_projection: Some(crate::response_template::ResponseProjection::resolve(ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                    "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"close":"<eos>"}
                }}))
                .unwrap(), "A[r]old".into(), 4096, Some(tokenizer)).unwrap()),
            constraint: Some(GenerateConstraint::JsonSchema { schema: (json!({"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false})).to_string(), prefix: String::new() }),
            ..Default::default()
        }
    }

    fn byte_tokenizer(fallback: bool, overrides: &[(u32, &str)]) -> Tokenizer {
        let mut value: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        for (id, text) in overrides {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(u64::from(*id)))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            assert!(
                vocab.insert((*text).into(), json!(id)).is_none(),
                "duplicate test token piece {text:?}"
            );
        }
        value["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":fallback,
            "vocab":value["model"]["vocab"],"merges":[]});
        value["decoder"] = if fallback {
            json!({"type":"ByteFallback"})
        } else {
            json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
        };
        value["added_tokens"] = json!([{"id":3,"content":"<eos>","single_word":false,"lstrip":false,
            "rstrip":false,"normalized":false,"special":true}]);
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        Tokenizer::from_file(path).unwrap()
    }

    fn mask(chain: &crate::ProcessorChain, ids: &[u32]) -> Vec<f32> {
        let mut logits = vec![0.0; 32];
        chain
            .process(
                &mut logits,
                &ProcessorContext {
                    generated_tokens: ids,
                    ..Default::default()
                },
            )
            .unwrap();
        logits
    }

    #[test]
    fn json_vocabulary_fast_path_preserves_raw_del_normalization_and_key_ownership() {
        let tokenizer = byte_tokenizer(
            true,
            &[
                (4, "<0x7F>"),
                (5, "\""),
                (6, "{"),
                (7, "}"),
                (8, ":"),
                (9, "1"),
                (10, "2"),
                (11, "\\u007f"),
                (12, "x"),
                (13, "{\"\u{7f}\":1}"),
                (14, "<0x1F>"),
                (15, "\"\u{7f}\""),
                (16, "{\"x\":\"\u{7f}\"}"),
            ],
        );
        let candidates = (0..32)
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        for (schema, sequences) in [
            (json!({"const":"\u{7f}"}), vec![vec![5, 4, 5], vec![15]]),
            (
                json!({"type":"object","properties":{"\u{7f}":{"const":1}},"additionalProperties":{"const":2}}),
                vec![vec![6, 5, 4, 5, 8, 9, 7], vec![13]],
            ),
            (
                json!({"type":"object","additionalProperties":{"const":"\u{7f}"}}),
                vec![vec![6, 5, 12, 5, 8, 5, 4, 5, 7], vec![16]],
            ),
        ] {
            for sequence in sequences {
                let fast = ContentConstraint::json_schema(
                    &tokenizer,
                    &schema,
                    ProjectionKind::Plain,
                    "",
                    4096,
                    crate::response_constraint::ConstraintTokens::decoded(
                        vec![3],
                        &Default::default(),
                        None,
                    ),
                )
                .unwrap();
                let mut reference = ContentConstraint::json_schema(
                    &tokenizer,
                    &schema,
                    ProjectionKind::Plain,
                    "",
                    4096,
                    crate::response_constraint::ConstraintTokens::decoded(
                        vec![3],
                        &Default::default(),
                        None,
                    ),
                )
                .unwrap();
                assert!(fast.plain_vocabulary.is_some());
                reference.plain_vocabulary = None;
                for end in 0..=sequence.len() {
                    let context = ProcessorContext {
                        generated_tokens: &sequence[..end],
                        ..Default::default()
                    };
                    let actual = fast.mask_owned_for_test(&context, &candidates).unwrap();
                    assert_mask_eq!(
                        actual,
                        reference
                            .mask_owned_for_test(&context, &candidates)
                            .unwrap(),
                        "history={:?}",
                        context.generated_tokens
                    );
                    assert!(
                        actual[*sequence.get(end).unwrap_or(&3) as usize],
                        "history={:?}",
                        context.generated_tokens
                    );
                    assert!(
                        !actual[14],
                        "raw RFC control bytes cannot enter a JSON string"
                    );
                }
            }
        }
    }

    #[test]
    fn json_trailing_strip_checks_unavoidable_tail_and_actual_terminal_decoding() {
        let base = byte_tokenizer(
            true,
            &[
                (4, "\"A\""),
                (5, "<0xC3>"),
                (6, "<0xA9>"),
                (7, "é"),
                (8, "x"),
                (9, "\""),
                (10, "\"A"),
            ],
        );
        for character in ["é", "x"] {
            let mut value: Value =
                serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
            value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
                {"type":"Strip","content":character,"start":0,"stop":1}]});
            let scratch = tempfile::tempdir().unwrap();
            let path = scratch.path().join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            let tokenizer = Tokenizer::from_file(path).unwrap();
            let constraint = ContentConstraint::json_schema(
                &tokenizer,
                &json!({"const":"A"}),
                ProjectionKind::Plain,
                "",
                1024,
                crate::response_constraint::ConstraintTokens::decoded(
                    vec![3],
                    &Default::default(),
                    None,
                ),
            )
            .unwrap();
            let candidates = (0..32)
                .map(|token_id| TokenCandidate {
                    token_id,
                    text: "",
                    is_eos: token_id == 3,
                })
                .collect::<Vec<_>>();
            let allowed = |history: Vec<u32>| {
                constraint
                    .mask_owned_for_test(
                        &ProcessorContext {
                            generated_tokens: &history,
                            ..Default::default()
                        },
                        &candidates,
                    )
                    .unwrap()
            };
            if character == "é" {
                assert!(allowed(vec![4])[5]);
                let partial = allowed(vec![4, 5]);
                assert!(!partial[3]);
                assert!(partial[6]);
                let full = allowed(vec![4, 5, 6]);
                assert!(full[3]);
                assert!(!full[5]);
                assert!(!full[7]);
                assert!(!full[8]);
            } else {
                let unfinished = allowed(vec![10]);
                assert!(!unfinished[8]);
                assert!(unfinished[9]);
                let complete = allowed(vec![4]);
                assert!(complete[8]);
                assert!(allowed(vec![4, 8])[3]);
                assert!(!allowed(vec![4, 8])[8]);
                let bounded = ContentConstraint::json_schema(
                    &tokenizer,
                    &json!({"const":"A"}),
                    ProjectionKind::Plain,
                    "",
                    3,
                    crate::response_constraint::ConstraintTokens::decoded(
                        vec![3],
                        &Default::default(),
                        None,
                    ),
                )
                .unwrap();
                let mask = bounded
                    .mask_owned_for_test(
                        &ProcessorContext {
                            generated_tokens: &[4],
                            ..Default::default()
                        },
                        &candidates,
                    )
                    .unwrap();
                assert!(mask[3]);
                assert!(
                    !mask[8],
                    "retained decoder tails share the response byte budget"
                );
            }
        }
    }

    #[test]
    fn json_trailing_strip_can_release_a_partial_window_without_inventing_composed_endings() {
        let base = byte_tokenizer(true, &[(4, "0"), (8, "x"), (9, "\""), (10, "\"A")]);
        for (strips, history, allowed_id, expected) in [
            (
                json!([{ "type":"Strip","content":"x","start":0,"stop":1000}]),
                vec![10],
                8,
                false,
            ),
            (
                json!([{ "type":"Strip","content":"\"","start":0,"stop":1000}]),
                vec![10, 9],
                9,
                true,
            ),
            (
                json!([{ "type":"Strip","content":"\"","start":0,"stop":2}]),
                vec![10, 9],
                9,
                true,
            ),
            (
                json!([{ "type":"Strip","content":"x","start":0,"stop":1},{"type":"Strip","content":"\"","start":0,"stop":1}]),
                vec![10, 9],
                8,
                false,
            ),
            (
                json!([{ "type":"Strip","content":"\"","start":0,"stop":1},{"type":"Strip","content":"x","start":0,"stop":1}]),
                vec![10, 9],
                8,
                true,
            ),
        ] {
            let mut value: Value =
                serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
            let mut stages = vec![json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
            stages.extend(strips.as_array().unwrap().iter().cloned());
            value["decoder"] = json!({"type":"Sequence","decoders":stages});
            let scratch = tempfile::tempdir().unwrap();
            let path = scratch.path().join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            let tokenizer = Tokenizer::from_file(path).unwrap();
            let constraint = ContentConstraint::json_schema(
                &tokenizer,
                &json!({"const":"A"}),
                ProjectionKind::Plain,
                "",
                4096,
                crate::response_constraint::ConstraintTokens::decoded(
                    vec![3],
                    &Default::default(),
                    None,
                ),
            )
            .unwrap();
            let candidates = (0..32)
                .map(|token_id| TokenCandidate {
                    token_id,
                    text: "",
                    is_eos: token_id == 3,
                })
                .collect::<Vec<_>>();
            let actual = constraint
                .mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &history,
                        ..Default::default()
                    },
                    &candidates,
                )
                .unwrap();
            assert_eq!(actual[allowed_id], expected, "{strips}");
            if strips.as_array().unwrap().len() == 1 && strips[0]["stop"] == 2 {
                let pending = constraint
                    .mask_owned_for_test(
                        &ProcessorContext {
                            generated_tokens: &[10, 9, 9],
                            ..Default::default()
                        },
                        &candidates,
                    )
                    .unwrap();
                assert!(!pending[3]);
                assert!(pending[9]);
                let final_mask = constraint
                    .mask_owned_for_test(
                        &ProcessorContext {
                            generated_tokens: &[10, 9, 9, 9],
                            ..Default::default()
                        },
                        &candidates,
                    )
                    .unwrap();
                assert!(final_mask[3]);
                let mut decoder = TokenTextDecoder::default();
                let mut text = String::new();
                for id in [10, 9, 9, 9] {
                    text.push_str(&decoder.step(&tokenizer, id).unwrap());
                }
                text.push_str(&decoder.finish(&tokenizer).unwrap());
                assert_eq!(text, "\"A\"");
            }
        }
    }

    #[test]
    fn json_decoder_panics_report_token_and_configuration_without_unwinding() {
        let base = byte_tokenizer(true, &[(4, " ")]);
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        value["decoder"] = json!({"type":"Sequence","decoders":[
            {"type":"Strip","content":" ","start":0,"stop":100},
            {"type":"ByteFallback"}
        ]});
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let options = GenerateOptions {
            constraint: Some(GenerateConstraint::Json {
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let error = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .err()
        .unwrap();
        let message = format!("{error:#}");
        assert!(
            message.contains("vocabulary token") && message.contains("tokenizer.decoder"),
            "{message}"
        );
        let mut decoder = TokenTextDecoder::default();
        let error = decoder.step(&tokenizer, 4).unwrap_err();
        assert!(format!("{error:#}").contains("token 4"));
        let error = decoder.finish(&tokenizer).unwrap_err();
        assert!(format!("{error:#}").contains("pending terminal token text"));
    }

    #[test]
    fn plain_json_schema_preserves_composed_byte_fallback_decoder_support() {
        let base = byte_tokenizer(
            true,
            &[(4, "<0xC3>"), (5, "<0xA9>"), (22, "▁\""), (23, "\"")],
        );
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        value["decoder"] = json!({"type":"Sequence","decoders":[
            {"type":"Replace","pattern":{"String":"▁"},"content":" "},
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":" ","start":1,"stop":0}
        ]});
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let schema = json!({"const":"é"});
        let legacy = crate::logits::LlguidanceConstraint::from_hf_tokenizer(
            crate::logits::GrammarConstraintKind::JsonSchema,
            &schema.to_string(),
            tokenizer.inner(),
            32,
            Some(3),
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )
        .unwrap();
        let candidates = (0..32)
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        assert!(
            legacy
                .mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &[23],
                        ..Default::default()
                    },
                    &candidates
                )
                .unwrap()[4]
        );
        let options = GenerateOptions {
            eos_token_id: Some(3),
            constraint: Some(GenerateConstraint::JsonSchema {
                schema: schema.to_string(),
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for opening in [22u32, 23] {
            assert!(mask(&chain, &[])[opening as usize].is_finite());
            assert!(mask(&chain, &[opening])[4].is_finite());
            assert!(mask(&chain, &[opening, 4])[5].is_finite());
            assert!(mask(&chain, &[opening, 4, 5])[23].is_finite());
            assert!(mask(&chain, &[opening, 4, 5, 23])[3].is_finite());
            assert_eq!(tokenizer.decode(&[opening, 4, 5, 23, 3]).unwrap(), "\"é\"");
        }
        let declared_options = GenerateOptions {
            eos_token_id: Some(3),
            response_projection: Some(
                crate::response_template::ResponseProjection::resolve(
                    ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                        "content":{"open":"<c>","close":"<eos>"}
                    }}))
                    .unwrap(),
                    "A<c>".into(),
                    4096,
                    Some(&tokenizer),
                )
                .unwrap(),
            ),
            constraint: Some(GenerateConstraint::JsonSchema {
                schema: (schema.clone()).to_string(),
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &declared_options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for opening in [22u32, 23] {
            assert!(mask(&chain, &[])[opening as usize].is_finite());
            assert!(mask(&chain, &[opening])[4].is_finite());
            assert!(mask(&chain, &[opening, 4])[5].is_finite());
            assert!(mask(&chain, &[opening, 4, 5])[23].is_finite());
            assert!(!mask(&chain, &[opening, 4, 5])[3].is_finite());
            assert!(mask(&chain, &[opening, 4, 5, 23])[3].is_finite());
        }
    }

    #[test]
    fn plain_json_vocabulary_masks_match_semantic_projection_across_rewinds_and_escapes() {
        let tokenizer = byte_tokenizer(
            true,
            &[
                (4, "\\"),
                (5, "u"),
                (6, "0"),
                (7, "4"),
                (8, "1"),
                (9, "2"),
                (16, "\""),
                (17, "<0xFF>"),
                (18, "<0xC0>"),
                (19, "<0x80>"),
                (20, "<0xED>"),
                (21, "<0xA0>"),
                (22, "{"),
                (23, "}"),
                (24, "\"k\":"),
                (25, "123"),
                (26, " \n"),
                (27, "<0xC3>"),
                (28, "<0xA9>"),
                (29, "<0x31>"),
            ],
        );
        let fast = ContentConstraint::json_schema(
            &tokenizer,
            &json!(true),
            ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
            ),
        )
        .unwrap();
        let mut reference = ContentConstraint::json_schema(
            &tokenizer,
            &json!(true),
            ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
            ),
        )
        .unwrap();
        assert!(fast.plain_vocabulary.is_some());
        reference.plain_vocabulary = None;
        let candidates = (0..32)
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        for history in [
            vec![],
            vec![25],
            vec![25, 26],
            vec![25, 26, 26],
            vec![22],
            vec![22, 24],
            vec![22, 24, 25],
            vec![22, 24, 25, 23],
            vec![16],
            vec![16, 27],
            vec![16, 27, 28],
            vec![16, 20],
            vec![16, 4, 5, 6, 6, 7],
            vec![16, 4, 5, 6, 6, 7, 8, 16],
            vec![16],
            vec![],
        ] {
            let context = ProcessorContext {
                generated_tokens: &history,
                ..Default::default()
            };
            assert_mask_eq!(
                fast.mask_owned_for_test(&context, &candidates).unwrap(),
                reference
                    .mask_owned_for_test(&context, &candidates)
                    .unwrap(),
                "{history:?}"
            );
        }
    }

    #[test]
    fn plain_json_schema_processor_accepts_split_escapes_and_checks_ordinary_eos_text() {
        let tokenizer = byte_tokenizer(
            true,
            &[
                (4, "\\"),
                (5, "u"),
                (6, "0"),
                (7, "4"),
                (8, "1"),
                (9, "2"),
                (16, "\""),
                (22, "\"A"),
            ],
        );
        let mut options = GenerateOptions {
            eos_token_id: Some(3),
            constraint: Some(GenerateConstraint::JsonSchema {
                schema: json!({"const":"A"}).to_string(),
                prefix: "\"".into(),
            }),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        assert!(mask(&chain, &[])[4].is_finite());
        let pending = mask(&chain, &[4, 5, 6, 6, 7]);
        assert!(pending[8].is_finite() && !pending[9].is_finite() && !pending[3].is_finite());
        assert!(mask(&chain, &[4, 5, 6, 6, 7, 8])[16].is_finite());
        assert!(mask(&chain, &[4, 5, 6, 6, 7, 8, 16])[3].is_finite());
        assert_eq!(pending, mask(&chain, &[4, 5, 6, 6, 7]));

        options.eos_token_id = Some(16);
        if let Some(GenerateConstraint::JsonSchema { prefix, .. }) = &mut options.constraint {
            *prefix = "\"A".into();
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        assert!(
            mask(&chain, &[])[16].is_finite(),
            "ordinary EOS quote finishes the actual JSON text"
        );
        if let Some(GenerateConstraint::JsonSchema { prefix, .. }) = &mut options.constraint {
            *prefix = "\"A\"".into();
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        assert!(
            !mask(&chain, &[])[16].is_finite(),
            "EOS roles do not erase ordinary quote bytes"
        );
    }

    #[test]
    fn response_json_processor_checks_split_escapes_in_generation_and_existing_prefill() {
        let tokenizer = byte_tokenizer(
            true,
            &[
                (4, "\\"),
                (5, "u"),
                (6, "0"),
                (7, "4"),
                (8, "1"),
                (9, "2"),
                (16, "\""),
                (22, "[/r]\""),
                (23, "\\ud800\\u0000"),
            ],
        );
        let mut options = options(&tokenizer);
        if let Some(GenerateConstraint::JsonSchema { schema, .. }) = &mut options.constraint {
            *schema = json!({"const":"A"}).to_string();
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for history in [
            vec![22],
            vec![22, 4],
            vec![22, 4, 5],
            vec![22, 4, 5, 6],
            vec![22, 4, 5, 6, 6],
            vec![22, 4, 5, 6, 6, 7],
        ] {
            let logits = mask(&chain, &history);
            assert!(
                !logits[3].is_finite() && !logits[16].is_finite() && !logits[23].is_finite(),
                "{history:?}"
            );
        }
        let pending = mask(&chain, &[22, 4, 5, 6, 6, 7]);
        assert!(pending[8].is_finite() && !pending[9].is_finite());
        assert!(mask(&chain, &[22, 4, 5, 6, 6, 7, 8])[16].is_finite());
        assert!(mask(&chain, &[22, 4, 5, 6, 6, 7, 8, 16])[3].is_finite());
        // Replacing the generated history must recover the pending scalar domain.
        assert_eq!(pending, mask(&chain, &[22, 4, 5, 6, 6, 7]));

        let spelling = r#""\u0041""#;
        let ids = [16, 4, 5, 6, 6, 7, 8, 16];
        for split in 0..=spelling.len() {
            let template = options
                .response_projection
                .as_ref()
                .unwrap()
                .template()
                .clone();
            project(
                &mut options,
                template,
                &format!("A[r]old[/r]{}", &spelling[..split]),
                &tokenizer,
            );
            let chain = build_processor_chain(
                &options,
                Some(&tokenizer),
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            )
            .unwrap();
            let mut history = Vec::new();
            for &id in &ids[split..] {
                assert!(
                    mask(&chain, &history)[id as usize].is_finite(),
                    "split {split}, history {history:?}, next {id}"
                );
                history.push(id);
            }
            assert!(mask(&chain, &history)[3].is_finite(), "split {split}");
        }
    }

    #[test]
    fn response_json_processor_accepts_split_unicode_data_without_allowing_invalid_bytes() {
        let tokenizer = byte_tokenizer(
            false,
            &[(4, "Ã"), (5, "©"), (16, "ÿ"), (22, "[/r]\""), (23, "\"")],
        );
        let mut options = options(&tokenizer);
        if let Some(GenerateConstraint::JsonSchema { schema, .. }) = &mut options.constraint {
            *schema = json!({"const":"é"}).to_string();
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let first = mask(&chain, &[22]);
        assert!(first[4].is_finite());
        assert!(
            !first[5].is_finite()
                && !first[16].is_finite()
                && !first[3].is_finite()
                && !first[23].is_finite()
        );
        let pending = mask(&chain, &[22, 4]);
        assert!(pending[5].is_finite());
        assert!(!pending[3].is_finite() && !pending[23].is_finite());
        assert!(mask(&chain, &[22, 4, 5])[23].is_finite());
        assert!(mask(&chain, &[22, 4, 5, 23])[3].is_finite());
    }

    #[test]
    fn response_json_processor_eos_can_finish_a_split_unicode_framing_boundary() {
        let tokenizer = byte_tokenizer(
            true,
            &[
                (4, "<0xE7>"),
                (5, "<0xB5>"),
                (16, "<0x82>"),
                (22, "{\"n\":1}"),
            ],
        );
        let mut options = options(&tokenizer);
        options.eos_token_id = Some(16);
        {
            let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"close":"終"}
            }}))
            .unwrap();
            let prefix: String = "A[r]old[/r]".into();
            project(&mut options, template, &prefix, &tokenizer);
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        assert!(mask(&chain, &[22])[4].is_finite());
        assert!(!mask(&chain, &[22])[16].is_finite());
        assert!(mask(&chain, &[22, 4])[5].is_finite());
        assert!(mask(&chain, &[22, 4, 5])[16].is_finite());
    }

    #[test]
    fn response_json_processor_checks_provisional_whitespace_inside_string_constants() {
        let tokenizer = byte_tokenizer(true, &[(6, " "), (22, "[/r]\"a"), (23, "\"")]);
        for (value, space_allowed) in [("a", false), ("a ", true)] {
            let mut options = options(&tokenizer);
            if let Some(GenerateConstraint::JsonSchema { schema, .. }) = &mut options.constraint {
                *schema = json!({"const":value}).to_string();
            }
            let chain = build_processor_chain(
                &options,
                Some(&tokenizer),
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            )
            .unwrap();
            assert_eq!(mask(&chain, &[22])[6].is_finite(), space_allowed);
            if space_allowed {
                assert!(mask(&chain, &[22, 6])[23].is_finite());
                assert!(mask(&chain, &[22, 6, 23])[3].is_finite());
            }
        }
    }

    #[test]
    fn response_json_processor_resolves_overlapping_closers_before_partial_unicode() {
        let tokenizer = byte_tokenizer(false, &[(4, "Ã"), (5, "©"), (22, "{\"n\":1}"), (23, "X")]);
        for regex in [false, true] {
            let mut options = options(&tokenizer);
            {
                let field = if regex {
                    json!({"open_pattern":"<c>","close_pattern":"X終|X"})
                } else {
                    json!({"open":"<c>","close":["X","X終"]})
                };
                let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                    "content":field
                }}))
                .unwrap();
                let prefix: String = "A<c>".into();
                project(&mut options, template, &prefix, &tokenizer);
            }
            let chain = build_processor_chain(
                &options,
                Some(&tokenizer),
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            )
            .unwrap();
            // C3 cannot extend X終, so the complete X closes content before it.
            assert!(mask(&chain, &[22, 23])[4].is_finite());
            assert!(mask(&chain, &[22, 23, 4])[5].is_finite());
            assert!(mask(&chain, &[22, 23, 4, 5])[3].is_finite());
        }
    }

    #[test]
    fn response_json_processor_budget_rejections_do_not_abort_other_candidates() {
        let tokenizer = tokenizer(false);
        let mut options = options(&tokenizer);
        {
            let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"close":"<eos>"}
            },"defaults":{"content":format!("{{\"extra\":\"{}\"}}","x".repeat(200))}}))
            .unwrap();
            let schema = json!({"type":"object"}).to_string();
            let prefix = options
                .response_projection
                .as_ref()
                .unwrap()
                .prefix()
                .to_owned();
            project(&mut options, template, &prefix, &tokenizer);
            options.constraint = Some(GenerateConstraint::JsonSchema {
                schema,
                prefix: String::new(),
            });
        }
        options.max_constraint_bytes = 64;
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let initial = mask(&chain, &[]);
        assert!(
            !initial[3].is_finite(),
            "oversized default is an EOS rejection, not a backend failure"
        );
        assert!(initial[22].is_finite());
        assert!(mask(&chain, &[22])[3].is_finite());
    }

    #[test]
    fn response_json_processor_masks_projected_content_and_actual_eos() {
        for byte_level in [false, true] {
            let tokenizer = tokenizer(byte_level);
            for regex in [false, true] {
                let mut options = options(&tokenizer);
                if regex {
                    let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                        "reasoning_content":{"open_pattern":r"\[r\]","close_pattern":r"\[/r\]\s*"},
                        "content":{"close_pattern":"<eos>"}
                    }}))
                    .unwrap();
                    let prefix = options
                        .response_projection
                        .as_ref()
                        .unwrap()
                        .prefix()
                        .to_owned();
                    project(&mut options, template, &prefix, &tokenizer);
                }
                let chain = build_processor_chain(
                    &options,
                    Some(&tokenizer),
                    false,
                    None,
                    crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                )
                .unwrap();
                let mut logits = vec![0.0; 34];
                chain
                    .process(&mut logits, &ProcessorContext::default())
                    .unwrap();
                assert!(logits[22].is_finite() && logits[25].is_finite());
                assert!(
                    !logits[23].is_finite() && !logits[24].is_finite() && !logits[3].is_finite()
                );
                assert!(!logits[32].is_finite() && !logits[33].is_finite());
                let context = ProcessorContext {
                    generated_tokens: &[22],
                    ..Default::default()
                };
                let mut logits = vec![0.0; 34];
                chain.process(&mut logits, &context).unwrap();
                assert!(
                    logits[3].is_finite(),
                    "EOS must project its declared closing marker"
                );
            }
        }
    }

    #[test]
    fn response_json_processor_replays_history_replacements_and_recovers_rejections() {
        let tokenizer = tokenizer(false);
        let options = options(&tokenizer);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for ids in [vec![], vec![25], vec![22], vec![25], vec![], vec![22]] {
            let context = ProcessorContext {
                generated_tokens: &ids,
                ..Default::default()
            };
            let mut actual = vec![0.0; 32];
            let mut expected = actual.clone();
            chain.process(&mut actual, &context).unwrap();
            build_processor_chain(
                &options,
                Some(&tokenizer),
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            )
            .unwrap()
            .process(&mut expected, &context)
            .unwrap();
            assert_eq!(actual, expected);
        }
        let error = chain
            .process(
                &mut [0.0; 32],
                &ProcessorContext {
                    generated_tokens: &[23],
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("history token 23 at generated offset 0"),
            "{error:#}"
        );
        let mut logits = vec![0.0; 32];
        chain
            .process(
                &mut logits,
                &ProcessorContext {
                    generated_tokens: &[22],
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(logits[3].is_finite());
    }
    #[test]
    fn literal_frontier_deduplicates_large_equivalent_vocab_without_losing_distinct_tokens() {
        let base = byte_tokenizer(true, &[(4, "a"), (5, "b"), (6, "z")]);
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        let start = vocab.len();
        for id in start..start + 50000 {
            assert!(vocab.insert(format!("noise_{id}"), json!(id)).is_none());
        }
        value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"Regex":"noise_[0-9]+"},"content":"!"},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"7"}]});
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let constraint = ContentConstraint::json_schema(
            &tokenizer,
            &json!({"const":7}),
            ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
            ),
        )
        .unwrap();
        let candidates = [3u32, 4, 5, 6]
            .into_iter()
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        let allows = |mask: &[bool], token_id| {
            mask[candidates
                .iter()
                .position(|candidate| candidate.token_id == token_id)
                .unwrap()]
        };
        let mask = constraint
            .mask_owned_for_test(&ProcessorContext::default(), &candidates)
            .unwrap();
        assert!(allows(&mask, 4));
        assert!(!allows(&mask, 3));
        assert!(!allows(&mask, 6));
        let context = ProcessorContext {
            generated_tokens: &[4],
            ..Default::default()
        };
        let mask = constraint
            .mask_owned_for_test(&context, &candidates)
            .unwrap();
        assert!(allows(&mask, 5));
        assert!(!allows(&mask, 3));
        assert!(!allows(&mask, 4));
        assert!(!allows(&mask, 6));
        let context = ProcessorContext {
            generated_tokens: &[4, 5],
            ..Default::default()
        };
        assert!(
            constraint
                .can_finish(
                    &context,
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap()
        );
    }
    #[test]
    fn empty_replace_candidate_masks_match_exhaustive_canonical_completion_language() {
        let base = byte_tokenizer(
            true,
            &[(4, "a"), (5, "b"), (6, "c"), (7, "ab"), (8, "a_alt")],
        );
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        // Two different model IDs must remain distinct despite equal decoded
        // continuations: a token-local pre-transform maps a_alt to a.
        value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"a_alt"},"content":"a"},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"|"}]});
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let constraint = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex(r"\|a\|b\|".into()),
            ProjectionKind::Plain,
            "",
            4096,
            ConstraintTokens::decoded(vec![3], &Default::default(), None),
        )
        .unwrap();
        let ordinary = [4, 5, 6, 7, 8];
        let candidates = [3, 4, 5, 6, 7, 8].map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        });
        let mut suffixes = vec![vec![]];
        for a in ordinary {
            suffixes.push(vec![a]);
            for b in ordinary {
                suffixes.push(vec![a, b]);
            }
        }
        for history in [vec![], vec![4], vec![8], vec![7], vec![4, 5], vec![8, 5]] {
            let context = ProcessorContext {
                generated_tokens: &history,
                ..Default::default()
            };
            let mask = constraint
                .mask_owned_for_test(&context, &candidates)
                .unwrap();
            for (index, candidate) in candidates.iter().enumerate() {
                let expected = if candidate.is_eos {
                    tokenizer.decode(&history).unwrap() == "|a|b|"
                } else {
                    suffixes.iter().any(|suffix| {
                        let ids = history
                            .iter()
                            .copied()
                            .chain([candidate.token_id])
                            .chain(suffix.iter().copied())
                            .collect::<Vec<_>>();
                        tokenizer.decode(&ids).unwrap() == "|a|b|"
                    })
                };
                assert_eq!(
                    mask[index], expected,
                    "history={history:?} candidate={}",
                    candidate.token_id
                );
            }
            assert_eq!(
                constraint
                    .can_finish(
                        &context,
                        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                    )
                    .unwrap(),
                tokenizer.decode(&history).unwrap() == "|a|b|"
            );
        }
    }

    #[test]
    fn empty_replace_projected_json_checks_published_content_after_reasoning() {
        let base = byte_tokenizer(true, &[(22, "[/r]7"), (23, "[/r]8")]);
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":" "}]});
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let mut options = GenerateOptions {
            max_new_tokens: 2,
            max_constraint_bytes: 4096,
            eos_token_id: Some(3),
            constraint: Some(GenerateConstraint::JsonSchema {
                schema: json!({"const":7}).to_string(),
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{"reasoning_content":{"open":"[r]","close":" [ / r ] "},"content":{"content_args":{"strip":false}}}})).unwrap();
        project(&mut options, template, "A[r]old", &tokenizer);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let initial = mask(&chain, &[]);
        assert!(
            initial[22].is_finite(),
            "the published zero-width spaces must still permit JSON 7"
        );
        assert!(
            !initial[23].is_finite(),
            "reasoning projection must not hide invalid JSON 8"
        );
        assert!(mask(&chain, &[22])[3].is_finite());
        assert_eq!(
            mask(&chain, &[]),
            initial,
            "history rewind restores the initial insertion boundary"
        );
    }
}

#[cfg(test)]
mod canonical_xml_tests {
    use super::*;
    use serde_json::json;

    fn cursor(mut schema: serde_json::Value) -> GrammarByteCursor {
        schema["x-guidance"] = json!({"root_object_key_policy":{"min":1,"max":256}});
        GrammarByteCursor::lark(&format!(
            "start: \"<tool_call>\\n{{\\\"name\\\":\\\"lookup\\\",\\\"arguments\\\":\" arguments \"}}\\n</tool_call>\"\narguments: %json {schema}\n"
        ), 65536).unwrap()
    }
    fn admitted(cursor: &mut GrammarByteCursor, text: &str, terminal: bool) -> bool {
        matches!(LogicalPrefix::CanonicalXml(text.into()).preview(cursor, "", b"").unwrap(),
            GrammarCandidate::Viable { complete } if !terminal || complete)
    }
    fn schema(value: serde_json::Value) -> serde_json::Value {
        json!({"type":"object","properties":{"city":{"const":value}},"required":["city"],"additionalProperties":false})
    }
    const OPEN: &str = "<atem:invoke name=\"lookup\"><atem:parameter name=\"city\">";
    const CLOSE: &str = "</atem:parameter></atem:invoke>";

    #[test]
    fn canonical_xml_masks_raw_json_looking_strings_before_selection() {
        for (value, raw) in [
            (json!("1"), "1"),
            (json!("true"), "true"),
            (json!("null"), "null"),
            (json!("1x"), "1x"),
            (json!("Paris"), "Paris"),
        ] {
            let mut grammar = cursor(schema(value));
            assert!(
                !admitted(&mut grammar, &format!("{OPEN}{raw}"), false),
                "{raw}"
            );
            let good = format!("{OPEN}&quot;{raw}&quot;{CLOSE}");
            for (index, _) in good.char_indices() {
                assert!(
                    admitted(&mut grammar, &good[..index], false),
                    "{raw}: {}",
                    &good[..index]
                );
            }
            assert!(admitted(&mut grammar, &good, true), "{raw}");
        }
    }

    #[test]
    fn canonical_xml_closing_parameter_cannot_extend_a_fixed_json_number() {
        let mut grammar = cursor(schema(json!(12)));
        assert!(admitted(&mut grammar, &format!("{OPEN}1"), false));
        assert!(!admitted(&mut grammar, &format!("{OPEN}1<"), false));
        assert!(!admitted(
            &mut grammar,
            &format!("{OPEN}1</atem:param"),
            false
        ));
        assert!(admitted(&mut grammar, &format!("{OPEN}12{CLOSE}"), true));
        assert!(!admitted(
            &mut grammar,
            &format!("{OPEN}&quot;12&quot;{CLOSE}"),
            true
        ));
    }

    #[test]
    fn canonical_xml_preserves_schema_roots_order_types_and_entities() {
        let root = json!({"$defs":{"Args":{"type":"object","properties":{"z":{"const":" é<>&\"' "},"a":{"const":null}},"required":["z","a"],"additionalProperties":false}},"$ref":"#/$defs/Args"});
        let mut grammar = cursor(root);
        let fields = "<atem:parameter name=\"z\">&quot; é&lt;&gt;&amp;\\&quot;&apos; &quot;</atem:parameter><atem:parameter name=\"a\">null</atem:parameter>";
        let good = format!("<atem:invoke name=\"lookup\">{fields}</atem:invoke>");
        for (index, _) in good.char_indices() {
            assert!(
                admitted(&mut grammar, &good[..index], false),
                "{}",
                &good[..index]
            );
        }
        assert!(admitted(&mut grammar, &good, true));
        let reversed = "<atem:invoke name=\"lookup\"><atem:parameter name=\"a\">null</atem:parameter><atem:parameter name=\"z\">&quot; é&lt;&gt;&amp;\\&quot;&apos; &quot;</atem:parameter></atem:invoke>";
        assert!(!admitted(&mut grammar, reversed, true));
        assert!(matches!(
            onnx_genai_metadata::tool_protocol::ToolProtocol::AtemXmlV1.parse(reversed),
            onnx_genai_metadata::tool_protocol::ToolParseOutcome::CompleteSoFar(_)
        ));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"wrong\">",
            false
        ));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"></atem:invoke>",
            true
        ));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"><atem:parameter name=\"extra\">",
            false
        ));
    }
    #[test]
    fn canonical_xml_cannot_enter_an_unencodable_property_name_prefix() {
        let mut grammar = cursor(
            json!({"type":"object","properties":{"":{"type":"integer"}},"additionalProperties":false}),
        );
        assert!(admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"></atem:invoke>",
            true
        ));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"><atem:parameter",
            false
        ));
    }

    #[test]
    fn canonical_xml_preserves_quoted_control_and_unicode_parameter_names() {
        let key = "\"&<\0é";
        let mut grammar = cursor(
            json!({"type":"object","properties":{key:{"const":"</atem:invoke>"}},"required":[key],"additionalProperties":false}),
        );
        let good = "<atem:invoke name=\"lookup\"><atem:parameter name=\"&quot;&amp;&lt;\0é\">&quot;&lt;/atem:invoke&gt;&quot;</atem:parameter></atem:invoke>";
        for (index, _) in good.char_indices() {
            assert!(
                admitted(&mut grammar, &good[..index], false),
                "{:?}",
                &good[..index]
            );
        }
        assert!(admitted(&mut grammar, good, true));
        let mut grammar = cursor(schema(json!("é")));
        let text = format!("{OPEN}&quot;");
        assert!(matches!(
            LogicalPrefix::CanonicalXml(text)
                .preview(&mut grammar, "", &[0xc3])
                .unwrap(),
            GrammarCandidate::Viable { complete: false }
        ));
    }
    #[test]
    fn canonical_xml_rejects_dead_partial_entities_before_the_semicolon() {
        let mut grammar = cursor(schema(json!("1")));
        assert!(admitted(&mut grammar, &format!("{OPEN}&"), false));
        assert!(admitted(&mut grammar, &format!("{OPEN}&q"), false));
        assert!(!admitted(&mut grammar, &format!("{OPEN}&a"), false));
        assert!(!admitted(&mut grammar, &format!("{OPEN}&#"), false));
        assert!(!admitted(&mut grammar, "<atem:invoke name=\"&a", false));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"><atem:parameter name=\"&a",
            false
        ));
    }
    #[test]
    fn canonical_xml_named_fields_preserve_cardinality_without_dynamic_names() {
        let mut grammar = cursor(
            json!({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"],"minProperties":2,"maxProperties":2}),
        );
        let good = "<atem:invoke name=\"lookup\"><atem:parameter name=\"a\">1</atem:parameter><atem:parameter name=\"b\">2</atem:parameter></atem:invoke>";
        for (index, _) in good.char_indices() {
            assert!(
                admitted(&mut grammar, &good[..index], false),
                "{}",
                &good[..index]
            );
        }
        assert!(admitted(&mut grammar, good, true));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"></atem:invoke>",
            true
        ));
        assert!(!admitted(
            &mut grammar,
            "<atem:invoke name=\"lookup\"><atem:parameter name=\"extra\">",
            false
        ));
    }
}
