//! Request-local raw grammar activation and token-aware history replay.
use super::{MAX_ITEMS, replay::GbnfReplay, token_resolver, trigger::EcmaBytePattern};
use crate::{
    config::{GenerateOptions, GrammarActivation, GrammarTrigger},
    logits::{Constraint, ProcessorContext, TokenCandidateSource, TokenId},
};
use anyhow::{Context, Result, ensure};
use onnx_genai_model_io::{TokenizationOptions, Tokenizer};
use std::{collections::HashSet, sync::Mutex};

struct Pattern {
    request_index: usize,
    matcher: EcmaBytePattern,
}

struct Position {
    token: TokenId,
    start: usize,
    end: usize,
}
enum Compiled {
    Gbnf(GbnfReplay),
    Json(Box<crate::response_constraint::ContentConstraint>),
}
enum Cursor {
    Gbnf(GbnfReplay),
    Json { history: Vec<TokenId> },
}
struct Active {
    cursor: Cursor,
    ended: bool,
}
#[derive(Default)]
struct CursorState {
    history: Vec<TokenId>,
    bytes: Vec<u8>,
    positions: Vec<Position>,
    active: Option<Active>,
}

struct State {
    cursor: CursorState,
    // Allocated once before publishing the recognizer. The existing state
    // mutex serializes use; no extra lock or callback-time grant is needed.
    utf8_workspace: crate::ProcessorArray<u8>,
}
fn utf8_workspace_length(pieces: &crate::tokenization::TokenRows<Vec<u8>>) -> Result<usize> {
    pieces.rows().map(|(_,piece)| piece.len()).max().unwrap_or(0)
        .checked_add(super::replay::UTF8_PENDING_BYTES)
        .context("GBNF canonical raw byte-vocabulary maximum piece plus UTF-8 remainder overflows address space; repair its byte vocabulary")
}

pub(crate) struct LazyGrammarConstraint {
    allocation_scope: crate::ProcessorAllocationScope,
    initial: Compiled,
    pieces: crate::tokenization::TokenRows<Vec<u8>>,
    endings: HashSet<TokenId>,
    tokens: HashSet<TokenId>,
    patterns: Vec<Pattern>,
    max_bytes: usize,
    gate: Option<Mutex<crate::reasoning::GrammarCursor>>,
    state: Mutex<State>,
    feedback: Mutex<crate::ProcessorArray<TokenId>>,
    json_feedback: Mutex<crate::ProcessorArray<TokenId>>,
}
struct ResolvedTriggers {
    tokens: HashSet<TokenId>,
    patterns: Vec<Pattern>,
}
pub(crate) fn validate_activation(
    tokenizer: &Tokenizer,
    activation: &GrammarActivation,
    max_bytes: usize,
    preserved: &std::collections::BTreeSet<TokenId>,
) -> Result<()> {
    resolve_activation(tokenizer, activation, max_bytes, preserved).map(drop)
}
fn resolve_word(
    tokenizer: &Tokenizer,
    word: &str,
    index: usize,
    preserved: &std::collections::BTreeSet<TokenId>,
) -> Result<Option<TokenId>> {
    let ids = tokenizer
        .encode_with_options(
            word,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )
        .with_context(|| {
            format!("tokenize grammar_triggers[{index}] word against the model tokenizer")
        })?;
    if let [id] = ids.as_slice() {
        ensure!(
            preserved.contains(id),
            "grammar_triggers[{index}] word {word:?} resolves to token {id} which is absent from preserved_tokens; preserve the word token before using it as a trigger"
        );
        Ok(Some(*id))
    } else {
        Ok(None)
    }
}
pub(crate) fn validate_words(
    tokenizer: &Tokenizer,
    activation: &GrammarActivation,
    preserved: &std::collections::BTreeSet<TokenId>,
) -> Result<()> {
    for (index, trigger) in activation.triggers().iter().enumerate() {
        if let GrammarTrigger::Word(word) = trigger {
            resolve_word(tokenizer, word, index, preserved)?;
        }
    }
    Ok(())
}
fn resolve_activation(
    tokenizer: &Tokenizer,
    activation: &GrammarActivation,
    max_bytes: usize,
    preserved: &std::collections::BTreeSet<TokenId>,
) -> Result<ResolvedTriggers> {
    let mut tokens = HashSet::new();
    let mut patterns = Vec::new();
    let mut source_bytes = 0usize;
    let mut program_bytes = 0usize;
    for (index, trigger) in activation.triggers().iter().enumerate() {
        let mut token = None;
        let pattern = match trigger {
            GrammarTrigger::Token(id) => {
                token = Some(*id);
                None
            }
            GrammarTrigger::Word(word) => {
                if let Some(id) = resolve_word(tokenizer, word, index, preserved)? {
                    token = Some(id);
                    None
                } else {
                    Some(regex::escape(word))
                }
            }
            GrammarTrigger::Pattern(pattern) => Some(pattern.clone()),
            GrammarTrigger::PatternFull(pattern) => Some(if pattern.is_empty() {
                "^$".into()
            } else {
                format!(
                    "{}{}{}",
                    if pattern.starts_with('^') { "" } else { "^" },
                    pattern,
                    if pattern.ends_with('$') { "" } else { "$" }
                )
            }),
        };
        if let Some(id) = token {
            ensure!(
                tokenizer.inner().id_to_token(id).is_some(),
                "grammar_triggers[{index}] token {id} is absent from the model vocabulary; choose an existing token ID"
            );
            tokens.insert(id);
        }
        if let Some(pattern) = pattern {
            source_bytes = source_bytes.checked_add(pattern.len()).context(
                "grammar trigger source byte count overflow; use fewer or shorter patterns",
            )?;
            ensure!(
                source_bytes <= max_bytes,
                "grammar trigger patterns exceed the shared max_constraint_bytes={max_bytes} budget; shorten their combined source"
            );
            let pattern = EcmaBytePattern::compile(&pattern, max_bytes, activation.collation())
                .with_context(|| format!("compile grammar_triggers[{index}]"))?;
            program_bytes = program_bytes
                .checked_add(pattern.program_bytes())
                .context("grammar trigger compiled byte count overflow; simplify the patterns")?;
            ensure!(
                program_bytes <= 1 << 20,
                "grammar trigger patterns exceed the shared one-MiB translated program budget; combine or simplify the patterns"
            );
            patterns.push(Pattern {
                request_index: index,
                matcher: pattern,
            });
        }
    }
    Ok(ResolvedTriggers { tokens, patterns })
}

impl LazyGrammarConstraint {
    pub(crate) fn new(
        grammar: &str,
        tokenizer: &Tokenizer,
        options: &GenerateOptions,
        pieces: crate::tokenization::TokenRows<Vec<u8>>,
        endings: Vec<TokenId>,
        activation: &GrammarActivation,
        scope: crate::ProcessorAllocationScope,
    ) -> Result<Self> {
        let ResolvedTriggers { tokens, patterns } = resolve_activation(
            tokenizer,
            activation,
            options.max_constraint_bytes,
            &options.effective_preserved_tokens(),
        )?;
        for &id in &tokens {
            ensure!(
                pieces.get(id as usize).is_some(),
                "raw grammar byte vocabulary omits trigger token {id}; repair the tokenizer byte contract"
            );
        }
        let initial = Compiled::Gbnf(GbnfReplay::compile(
            grammar,
            options.max_constraint_bytes,
            token_resolver(tokenizer),
            &scope,
        )?);
        let gate = options
            .reasoning_budget
            .clone()
            .map(crate::reasoning::GrammarCursor::new)
            .transpose()?
            .map(Mutex::new);
        let feedback = scope.allocate(
            options.max_new_tokens.min(MAX_ITEMS),
            crate::ProcessorAllocationRole::History,
        )?;
        // A compiled GBNF cursor never enters the JSON child path.
        let json_feedback = scope.allocate(0, crate::ProcessorAllocationRole::History)?;
        // Replay receives only canonical pieces[token] and their trigger
        // suffixes, never static candidate.text or decoded/projection output.
        let length = utf8_workspace_length(&pieces)?;
        let utf8_workspace = scope.allocate(length, crate::ProcessorAllocationRole::Scratch)
            .with_context(|| format!("admit GBNF replay UTF-8 workspace of {length} bytes before publishing its cursor; release retained responses or increase Host/process headroom"))?;
        Ok(Self {
            allocation_scope: scope,
            initial,
            feedback: Mutex::new(feedback),
            json_feedback: Mutex::new(json_feedback),
            pieces,
            endings: endings.into_iter().collect(),
            tokens,
            patterns,
            max_bytes: options.max_constraint_bytes,
            gate,
            state: Mutex::new(State {
                cursor: CursorState::default(),
                utf8_workspace,
            }),
        })
    }

    pub(crate) fn json_schema(
        schema: &str,
        tokenizer: &Tokenizer,
        options: &GenerateOptions,
        contract: crate::byte_stream::ByteStreamContract,
        endings: Vec<TokenId>,
        activation: &GrammarActivation,
        scope: crate::ProcessorAllocationScope,
    ) -> Result<Self> {
        ensure!(
            options.max_constraint_bytes > 0 && schema.len() <= options.max_constraint_bytes,
            "lazy JSON Schema source has {} bytes with max_constraint_bytes={}; shorten the schema or configure a positive sufficient budget",
            schema.len(),
            options.max_constraint_bytes
        );
        let schema = serde_json::from_str(schema)
            .context("parse lazy JSON Schema; supply a valid JSON schema value")?;
        let pieces = contract.pieces.clone();
        let initial = crate::response_constraint::ContentConstraint::raw_json_schema(
            tokenizer,
            &schema,
            options.max_constraint_bytes,
            contract,
        )
        .context("compile lazy JSON Schema before sampling")?;
        let ResolvedTriggers { tokens, patterns } = resolve_activation(
            tokenizer,
            activation,
            options.max_constraint_bytes,
            &options.effective_preserved_tokens(),
        )?;
        let gate = options
            .reasoning_budget
            .clone()
            .map(crate::reasoning::GrammarCursor::new)
            .transpose()?
            .map(Mutex::new);
        let feedback = scope.allocate(
            options.max_new_tokens.min(MAX_ITEMS),
            crate::ProcessorAllocationRole::History,
        )?;
        let raw_limit = options.max_new_tokens.min(MAX_ITEMS);
        let visible_limit = options
            .reasoning_budget
            .as_ref()
            .map(|budget| budget.visible_history_upper_bound(raw_limit))
            .transpose()?
            .unwrap_or(raw_limit)
            .min(MAX_ITEMS);
        let json_feedback =
            scope.allocate(visible_limit, crate::ProcessorAllocationRole::History)?;
        let utf8_workspace = scope.allocate(0, crate::ProcessorAllocationRole::Scratch)?;
        Ok(Self {
            allocation_scope: scope,
            initial: Compiled::Json(Box::new(initial)),
            feedback: Mutex::new(feedback),
            json_feedback: Mutex::new(json_feedback),
            pieces,
            endings: endings.into_iter().collect(),
            tokens,
            patterns,
            max_bytes: options.max_constraint_bytes,
            gate,
            state: Mutex::new(State {
                cursor: CursorState::default(),
                utf8_workspace,
            }),
        })
    }

    fn start(&self) -> Cursor {
        match &self.initial {
            Compiled::Gbnf(initial) => Cursor::Gbnf(initial.clone()),
            Compiled::Json(_) => Cursor::Json {
                history: Vec::new(),
            },
        }
    }

    fn consume(
        &self,
        cursor: &mut Cursor,
        token: TokenId,
        piece: &[u8],
        replay: bool,
        utf8_workspace: &mut [u8],
    ) -> Result<bool> {
        match (cursor, &self.initial) {
            (Cursor::Gbnf(cursor), _) => cursor.consume(token, piece, utf8_workspace),
            (Cursor::Json { history }, Compiled::Json(initial)) => {
                if replay {
                    // All captured bytes are seeded together by activation.
                    initial.seed_raw_bytes(piece)?;
                } else {
                    let mut selected = self.json_feedback.lock().map_err(|_| {
                        anyhow::anyhow!(
                            "lazy JSON selected-history lock was poisoned; restart this request"
                        )
                    })?;
                    let length = history
                        .len()
                        .checked_add(1)
                        .context("lazy JSON history length overflows; shorten generation")?;
                    ensure!(
                        length <= selected.len(),
                        "lazy JSON history needs {length} tokens but only {} were admitted; remain within max_new_tokens",
                        selected.len()
                    );
                    selected.as_mut_slice()[..length - 1].copy_from_slice(history);
                    selected.as_mut_slice()[length - 1] = token;
                    let context = ProcessorContext {
                        generated_tokens: &selected.as_slice()[..length],
                        ..Default::default()
                    };
                    let mut prepared = initial.prepare(&context, &self.allocation_scope)?;
                    initial.allowed_next_tokens(
                        &context,
                        TokenCandidateSource::empty(),
                        &mut [],
                        &mut prepared,
                    )?;
                    history.push(token);
                }
                Ok(true)
            }
            _ => anyhow::bail!(
                "lazy grammar cursor does not match its compiled recognizer; restart this completion"
            ),
        }
    }

    fn complete(&self, cursor: &Cursor) -> Result<bool> {
        match (cursor, &self.initial) {
            (Cursor::Gbnf(cursor), _) => Ok(cursor.is_accepting()),
            (Cursor::Json { history }, Compiled::Json(initial)) => initial.can_finish(
                &ProcessorContext {
                    generated_tokens: history,
                    ..Default::default()
                },
                &self.allocation_scope,
            ),
            _ => anyhow::bail!(
                "lazy grammar cursor does not match its compiled recognizer; restart this completion"
            ),
        }
    }

    fn accept(
        &self,
        state: &mut CursorState,
        token: TokenId,
        utf8_workspace: &mut [u8],
    ) -> Result<()> {
        let piece = self.pieces.get(token as usize).with_context(|| format!("lazy grammar history token {token} is outside the model byte vocabulary; repair the generated history"))?;
        if let Some(active) = &mut state.active {
            ensure!(
                !active.ended,
                "lazy grammar history token {token} continues after an ending; discard the stale suffix or start a new completion"
            );
            if self.endings.contains(&token) {
                ensure!(
                    self.complete(&active.cursor)?,
                    "lazy grammar ending token {token} precedes root completion; discard the invalid history suffix"
                );
                active.ended = true;
            } else {
                ensure!(
                    self.consume(&mut active.cursor, token, piece, false, utf8_workspace)?,
                    "lazy grammar history token {token} rejects its supplied byte piece; replay only history admitted by the same grammar"
                );
            }
            return Ok(());
        }
        if self.tokens.contains(&token) {
            let mut cursor = self.start();
            ensure!(
                self.consume(&mut cursor, token, piece, true, utf8_workspace)?,
                "lazy grammar token trigger {token} is rejected at the root; include the triggering token itself in the grammar"
            );
            let ended = self.endings.contains(&token);
            ensure!(
                !ended || self.complete(&cursor)?,
                "lazy grammar ending trigger token {token} precedes root completion; include a complete root in the triggering token or choose another trigger"
            );
            state.active = Some(Active { cursor, ended });
            state.bytes.clear();
            state.positions.clear();
            return Ok(());
        }
        let end = state
            .bytes
            .len()
            .checked_add(piece.len())
            .context("lazy grammar trigger buffer overflow; shorten generated output")?;
        ensure!(
            end <= self.max_bytes,
            "lazy grammar awaiting-trigger buffer exceeds max_constraint_bytes={}; shorten output or increase its explicit byte budget",
            self.max_bytes
        );
        state.positions.push(Position {
            token,
            start: state.bytes.len(),
            end,
        });
        state.bytes.extend_from_slice(piece);
        for pattern in &self.patterns {
            let index = pattern.request_index;
            if let Some(start) = pattern
                .matcher
                .find(&state.bytes)
                .with_context(|| format!("search grammar_triggers[{index}]"))?
            {
                ensure!(
                    start <= state.bytes.len(),
                    "grammar_triggers[{index}] returned an invalid replay offset; restart with a freshly compiled pattern"
                );
                let mut cursor = self.start();
                if matches!(cursor, Cursor::Json { .. }) {
                    self.consume(
                        &mut cursor,
                        token,
                        &state.bytes[start..],
                        true,
                        utf8_workspace,
                    )
                    .with_context(|| {
                        format!("replay grammar_triggers[{index}] JSON suffix at byte {start}")
                    })?;
                } else {
                    for position in &state.positions {
                        if position.end <= start {
                            continue;
                        }
                        let piece = &state.bytes[position.start.max(start)..position.end];
                        ensure!(
                            self.consume(&mut cursor, position.token, piece, true, utf8_workspace)
                                .with_context(|| format!(
                                    "replay lazy grammar trigger piece for token {} at byte {}",
                                    position.token,
                                    position.start.max(start)
                                ))?,
                            "grammar_triggers[{index}] replay rejects token {} at byte {}; include the captured trigger and its suffix in the grammar",
                            position.token,
                            position.start.max(start)
                        );
                    }
                }
                let ended = self.endings.contains(&token);
                ensure!(
                    !ended || self.complete(&cursor)?,
                    "grammar_triggers[{index}] activates on ending token {token} before root completion; use a trigger whose replay completes the root before ending"
                );
                state.active = Some(Active { cursor, ended });
                state.bytes.clear();
                state.positions.clear();
                break;
            }
        }
        Ok(())
    }
}
impl Constraint for LazyGrammarConstraint {
    fn prepare(
        &self,
        context: &ProcessorContext,
        scope: &crate::ProcessorAllocationScope,
    ) -> Result<crate::PreparedConstraint> {
        ensure!(
            context.generated_tokens.len() <= MAX_ITEMS,
            "lazy grammar raw history exceeds {MAX_ITEMS} tokens; shorten the completion"
        );
        let prepared = crate::PreparedConstraint::empty(context, scope);
        if let Compiled::Json(initial) = &self.initial {
            let generated = context
                .generated_tokens
                .len()
                .checked_add(1)
                .context("lazy JSON history length overflows; shorten generation")?;
            let required = self
                .gate
                .as_ref()
                .map(|gate| {
                    gate.lock()
                        .map_err(|_| {
                            anyhow::anyhow!(
                                "lazy grammar reasoning gate is poisoned; restart this completion"
                            )
                        })?
                        .visible_history_upper_bound(generated)
                })
                .transpose()?
                .unwrap_or(generated)
                .min(MAX_ITEMS);
            Ok(prepared.with_content_capacity(initial.prepare_capacity(required, scope)?))
        } else {
            Ok(prepared)
        }
    }

    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> Result<()> {
        candidates.validate_mask(allowed)?;
        prepared.begin(context)?;
        if let Compiled::Json(initial) = &self.initial {
            initial.install_capacity(prepared.take_content_capacity()?)?;
        }

        ensure!(
            context.generated_tokens.len() <= MAX_ITEMS,
            "lazy grammar raw history exceeds {MAX_ITEMS} tokens; shorten the completion"
        );
        let mut gate = self
            .gate
            .as_ref()
            .map(|gate| {
                gate.lock().map_err(|_| {
                    anyhow::anyhow!(
                        "lazy grammar reasoning gate is poisoned; restart this completion"
                    )
                })
            })
            .transpose()?;
        let view = gate
            .as_mut()
            .map(|gate| gate.synchronize(context.generated_tokens, MAX_ITEMS))
            .transpose()?;
        let history = view
            .as_ref()
            .map_or(context.generated_tokens, |view| view.tokens);
        let apply = view.as_ref().is_none_or(|view| view.apply);
        let mut state_guard = self.state.lock().map_err(|_| {
            anyhow::anyhow!("lazy grammar state is poisoned; restart this completion")
        })?;
        let State {
            cursor: state,
            utf8_workspace,
        } = &mut *state_guard;
        if !history.starts_with(&state.history) {
            *state = CursorState::default();
        }
        let result = (|| {
            ensure!(
                history.len() <= MAX_ITEMS,
                "lazy grammar history exceeds {MAX_ITEMS} tokens; shorten the completion"
            );
            for &token in &history[state.history.len()..] {
                self.accept(state, token, utf8_workspace.as_mut_slice())?;
                state.history.push(token);
            }
            if apply
                && let Some(Active {
                    cursor: Cursor::Json { history },
                    ended,
                }) = &state.active
            {
                let Compiled::Json(initial) = &self.initial else {
                    anyhow::bail!(
                        "lazy JSON cursor has no compiled schema; restart this completion"
                    )
                };
                if *ended {
                    allowed.fill(false);
                    return Ok(());
                }
                let context = ProcessorContext {
                    generated_tokens: history,
                    ..Default::default()
                };
                let mut child = initial.prepare(&context, &self.allocation_scope)?;
                initial.allowed_next_tokens(&context, candidates, allowed, &mut child)?;
                let complete = initial.can_finish(&context, &self.allocation_scope)?;
                for (candidate, allowed) in candidates.iter().zip(allowed.iter_mut()) {
                    if self.endings.contains(&candidate.token_id) {
                        *allowed = complete;
                    }
                }
                return Ok(());
            }
            for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
                *target = (|| -> Result<bool> {
                    let Some(piece) = self.pieces.get(candidate.token_id as usize) else {
                        return Ok(false);
                    };
                    if !apply {
                        return Ok(true);
                    }
                    let Some(active) = &state.active else {
                        return Ok(true);
                    };
                    if active.ended {
                        return Ok(false);
                    }
                    if self.endings.contains(&candidate.token_id) {
                        return self.complete(&active.cursor);
                    }
                    let Cursor::Gbnf(cursor) = &active.cursor else {
                        anyhow::bail!(
                            "lazy grammar cursor has no compiled GBNF recognizer; restart this completion"
                        )
                    };
                    if piece.is_empty() || !cursor.fits_piece(piece.len()) {
                        return Ok(false);
                    }
                    cursor
                        .clone()
                        .consume(candidate.token_id, piece, utf8_workspace.as_mut_slice())
                        .with_context(|| {
                            format!(
                                "preview lazy grammar candidate token {}",
                                candidate.token_id
                            )
                        })
                })()?;
            }
            Ok(())
        })();
        if result.is_err() {
            *state = CursorState::default();
        }
        result
    }
    fn needs_selection_feedback(&self) -> bool {
        true
    }

    fn on_selected(&self, token: TokenId, context: &ProcessorContext) -> Result<()> {
        ensure!(
            context.generated_tokens.len() < MAX_ITEMS,
            "lazy grammar selected token exceeds the {MAX_ITEMS}-token history budget; shorten the completion"
        );
        let mut feedback = self.feedback.lock().map_err(|_| {
            anyhow::anyhow!(
                "lazy grammar selected-history lock was poisoned; discard this request and retry"
            )
        })?;
        let length = context.generated_tokens.len() + 1;
        ensure!(
            length <= feedback.len(),
            "lazy grammar selected history needs {length} tokens but only {} were admitted; keep sampling within max_new_tokens or rebuild its request plan",
            feedback.len()
        );
        feedback.as_mut_slice()[..length - 1].copy_from_slice(context.generated_tokens);
        feedback.as_mut_slice()[length - 1] = token;
        let history = &feedback.as_slice()[..length];
        let context = ProcessorContext {
            generated_tokens: history,
            ..Default::default()
        };
        let mut prepared = self.prepare(&context, &self.allocation_scope)?;
        self.allowed_next_tokens(
            &context,
            TokenCandidateSource::empty(),
            &mut [],
            &mut prepared,
        )
        .with_context(|| {
            format!("validate selected lazy grammar token {token} before publishing output")
        })?;
        Ok(())
    }

    fn name(&self) -> &str {
        "lazy_grammar_constraint"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logits::TokenCandidate;
    use crate::token_candidate::ConstraintMaskTestExt as _;
    use crate::{
        config::GenerateConstraint, logits::ProcessorChain, processors::build_processor_chain,
    };
    fn tokenizer() -> Tokenizer {
        tokenizer_pieces(&[
            (22, "free"),
            (23, "prefixOPENtail"),
            (24, "B"),
            (25, "OPEN"),
            (26, "tail"),
            (27, " "),
            (28, "END"),
            (29, "op"),
            (30, "en"),
            (31, "é"),
        ])
    }
    fn tokenizer_pieces(pieces: &[(u64, &str)]) -> Tokenizer {
        tokenizer_with_decoder(pieces, serde_json::json!({"type":"ByteFallback"}))
    }
    fn tokenizer_with_decoder(pieces: &[(u64, &str)], decoder: serde_json::Value) -> Tokenizer {
        let mut value: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        )))
        .unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        for &(id, text) in pieces {
            let old = vocab
                .iter()
                .find(|(_, value)| value.as_u64() == Some(id))
                .unwrap()
                .0
                .clone();
            vocab.remove(&old);
            vocab.insert(text.into(), serde_json::json!(id));
        }
        value["decoder"] = decoder;
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        Tokenizer::from_file(path).unwrap()
    }
    fn options(grammar: &str, triggers: Vec<GrammarTrigger>) -> GenerateOptions {
        GenerateOptions {
            constraint: Some(GenerateConstraint::Gbnf {
                grammar: grammar.into(),
                activation: Some(
                    GrammarActivation::new(triggers, crate::GrammarCollation::Libcxx).unwrap(),
                ),
            }),
            eos_token_id: Some(3),
            greedy: true,
            ..Default::default()
        }
    }
    fn chain(grammar: &str, triggers: Vec<GrammarTrigger>) -> ProcessorChain {
        build_processor_chain(
            &options(grammar, triggers),
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap()
    }
    fn allowed(chain: &ProcessorChain, history: &[TokenId]) -> Result<Vec<usize>> {
        let mut logits = vec![0.; 32];
        chain.process(
            &mut logits,
            &ProcessorContext {
                generated_tokens: history,
                ..Default::default()
            },
        )?;
        Ok(logits
            .iter()
            .enumerate()
            .filter_map(|(id, score)| score.is_finite().then_some(id))
            .collect())
    }
    fn json_chain(schema: &str, triggers: Vec<GrammarTrigger>) -> ProcessorChain {
        let tokenizer = tokenizer_pieces(&[
            (22, "free"),
            (23, "prefix{\"n\":"),
            (24, "1}"),
            (25, "{\"n\":"),
            (26, "2}"),
            (27, "{\"n\":2}"),
            (28, "\"A\""),
            (29, "\"\\u0041\""),
            (30, "{\"n\":1}"),
            (31, "é"),
        ]);
        let options = GenerateOptions {
            constraint: Some(GenerateConstraint::LazyJsonSchema {
                schema: schema.into(),
                activation: GrammarActivation::new(triggers, crate::GrammarCollation::Libcxx)
                    .unwrap(),
            }),
            eos_token_id: Some(3),
            greedy: true,
            ..Default::default()
        };
        build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap()
    }

    #[test]
    fn lazy_gbnf_utf8_workspace_is_admitted_once_and_reused_for_mask_feedback_and_completion_at_full_quota()
     {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor as _, ProcessMemoryLimits,
            ProcessMemoryManager,
        };
        use std::sync::Arc;
        let tokenizer = tokenizer_pieces(&[(22, "<0xC3>"), (23, "<0xA9>")]);
        let pieces = crate::byte_stream::ByteStreamContract::resolve(
            &tokenizer,
            crate::tokenization::SpecialTokenHandling::Preserve,
        )
        .unwrap()
        .unwrap()
        .pieces;
        let length = utf8_workspace_length(&pieces).unwrap();
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let scope =
            crate::ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap();
        // The replay module owns Node's private layout. Measure just this
        // independently compiled literal's real program owner, then retain the
        // original exact feedback+scratch refusal target on the same authority.
        let program =
            GbnfReplay::compile("root ::= \"é\"", 4096, |_| unreachable!(), &scope).unwrap();
        let program_bytes = usize::try_from(books.used(Tier::Host)).unwrap();
        drop(program);
        assert_eq!(manager.process_used(Tier::Host), 0);
        let total = program_bytes + 2 * std::mem::size_of::<TokenId>() + length;
        manager
            .set_process_limit(Tier::Host, u64::try_from(total).unwrap())
            .unwrap();
        let options = GenerateOptions {
            max_new_tokens: 2,
            ..Default::default()
        };
        let activation = GrammarActivation::new(
            vec![GrammarTrigger::Token(22)],
            crate::GrammarCollation::Libcxx,
        )
        .unwrap();
        let blocker = scope
            .allocate::<u8>(1, crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let failure = LazyGrammarConstraint::new(
            "root ::= \"é\"",
            &tokenizer,
            &options,
            pieces.clone(),
            vec![3],
            &activation,
            scope.clone(),
        )
        .err()
        .expect("standing scratch must be denied before the recognizer is published");
        assert!(
            format!("{failure:#}").contains("GBNF replay UTF-8 workspace"),
            "{failure:#}"
        );
        assert_eq!(
            books.used(Tier::Host),
            1,
            "failed construction refunds its earlier feedback owner"
        );
        assert_eq!(manager.process_used(Tier::Host), 1);
        drop(blocker);
        let constraint = LazyGrammarConstraint::new(
            "root ::= \"é\"",
            &tokenizer,
            &options,
            pieces,
            vec![3],
            &activation,
            scope.clone(),
        )
        .unwrap();
        let pointer = constraint
            .state
            .lock()
            .unwrap()
            .utf8_workspace
            .as_slice()
            .as_ptr();
        assert_eq!(
            constraint.state.lock().unwrap().utf8_workspace.len(),
            length
        );
        assert_eq!(
            manager.process_used(Tier::Host),
            u64::try_from(total).unwrap()
        );
        assert!(
            books.available(Tier::Host) > 0,
            "the actual shared-process limit, not merely the local ledger, is exhausted"
        );
        assert!(
            constraint
                .allocation_scope
                .allocate::<u8>(1, crate::ProcessorAllocationRole::Scratch)
                .is_err()
        );
        drop(scope);
        let candidates = [
            TokenCandidate {
                token_id: 23,
                text: "this static text is deliberately unrelated to the canonical byte piece",
                is_eos: false,
            },
            TokenCandidate {
                token_id: 3,
                text: "",
                is_eos: true,
            },
        ];
        let context = ProcessorContext {
            generated_tokens: &[22],
            step: 1,
            ..Default::default()
        };
        let mut prepared = constraint
            .prepare(&context, &constraint.allocation_scope)
            .unwrap();
        let mut allowed = [false; 2];
        constraint
            .allowed_next_tokens(
                &context,
                TokenCandidateSource::from_slice(&candidates),
                &mut allowed,
                &mut prepared,
            )
            .unwrap();
        assert_eq!(allowed, [true, false]);
        constraint.on_selected(23, &context).unwrap();
        let context = ProcessorContext {
            generated_tokens: &[22, 23],
            step: 2,
            ..Default::default()
        };
        let mut prepared = constraint
            .prepare(&context, &constraint.allocation_scope)
            .unwrap();
        constraint
            .allowed_next_tokens(
                &context,
                TokenCandidateSource::from_slice(&candidates[1..]),
                &mut allowed[..1],
                &mut prepared,
            )
            .unwrap();
        assert!(allowed[0]);
        {
            let state = constraint.state.lock().unwrap();
            assert_eq!(state.utf8_workspace.as_slice().as_ptr(), pointer);
            assert_eq!(&state.utf8_workspace.as_slice()[..2], &[0xc3, 0xa9]);
        }
        assert_eq!(
            manager.process_used(Tier::Host),
            u64::try_from(total).unwrap(),
            "mask, selected feedback and EOF use the same funded physical buffer without a new process admission"
        );
        drop(constraint);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }

    #[test]
    fn lazy_json_stages_complete_prefilled_reasoning_closer_before_zero_headroom_replay() {
        use onnx_runtime_memory_api::Tier;
        let tokenizer = tokenizer_pieces(&[(22, "{\"n\":"), (25, "\n"), (26, " "), (24, "1}")]);
        let scope = crate::ProcessorAllocationScope::standalone(128);
        let budget = crate::reasoning::ReasoningBudget::resolve(
            &tokenizer,
            crate::reasoning::ReasoningBudgetSpec {
                start_sequences: vec![vec![29]],
                initially_active: true,
                end_sequences: vec![vec![22, 25, 26, 24]],
                forced_tokens: vec![],
                prefix_tokens: vec![22, 25, 26],
                max_tokens: None,
            },
        )
        .unwrap();
        let options = GenerateOptions {
            max_new_tokens: 1,
            reasoning_budget: Some(budget),
            ..Default::default()
        };
        let activation = GrammarActivation::new(
            vec![GrammarTrigger::Token(22)],
            crate::GrammarCollation::Libcxx,
        )
        .unwrap();
        let contract = crate::byte_stream::ByteStreamContract::resolve(
            &tokenizer,
            crate::tokenization::SpecialTokenHandling::Preserve,
        )
        .unwrap()
        .unwrap();
        let constraint = LazyGrammarConstraint::json_schema(
            "{\"const\":{\"n\":1}}",
            &tokenizer,
            &options,
            contract,
            vec![3],
            &activation,
            scope.clone(),
        )
        .unwrap();
        let baseline = scope.memory_governor().used(Tier::Host);
        let previous = ProcessorContext::default();
        let mut future = constraint.prepare_advance(&previous, &scope).unwrap();
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            baseline + 16,
            "one generated token may replay the four-token closer including its three prefilled IDs"
        );
        assert!(constraint.state.lock().unwrap().cursor.active.is_none());
        let pressure = scope
            .allocate::<u8>(
                usize::try_from(scope.memory_governor().available(Tier::Host)).unwrap(),
                crate::ProcessorAllocationRole::Scratch,
            )
            .unwrap();
        let next = ProcessorContext {
            generated_tokens: &[24],
            step: 1,
            ..Default::default()
        };
        future.bind_successor(&next).unwrap();
        let ending = [TokenCandidate {
            token_id: 3,
            text: "",
            is_eos: true,
        }];
        let mut allowed = [false];
        constraint
            .allowed_next_tokens(
                &next,
                TokenCandidateSource::from_slice(&ending),
                &mut allowed,
                &mut future,
            )
            .unwrap();
        assert_eq!(allowed, [true]);
        assert_eq!(
            constraint.state.lock().unwrap().cursor.history,
            [22, 25, 26, 24]
        );
        assert_eq!(
            scope.memory_governor().available(Tier::Host),
            0,
            "all nested Content token synchronization must use the pre-admitted visible-history bound"
        );
        drop(pressure);
        drop(constraint);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }

    #[test]
    fn lazy_json_prepares_nested_history_before_outer_mutation_and_finishes_with_zero_host_headroom()
     {
        use onnx_runtime_memory_api::Tier;
        let tokenizer = tokenizer_pieces(&[(22, "{\"n\":"), (24, "1}")]);
        let scope = crate::ProcessorAllocationScope::standalone(128);
        let options = GenerateOptions {
            max_new_tokens: 4,
            ..Default::default()
        };
        let activation = GrammarActivation::new(
            vec![GrammarTrigger::Token(22)],
            crate::GrammarCollation::Libcxx,
        )
        .unwrap();
        let contract = crate::byte_stream::ByteStreamContract::resolve(
            &tokenizer,
            crate::tokenization::SpecialTokenHandling::Preserve,
        )
        .unwrap()
        .unwrap();
        let constraint = LazyGrammarConstraint::json_schema(
            "{\"const\":{\"n\":1}}",
            &tokenizer,
            &options,
            contract,
            vec![3],
            &activation,
            scope.clone(),
        )
        .unwrap();
        let baseline = scope.memory_governor().used(Tier::Host);
        let context = ProcessorContext {
            generated_tokens: &[22],
            step: 1,
            ..Default::default()
        };
        let pressure = scope
            .allocate::<u8>(
                usize::try_from(scope.memory_governor().available(Tier::Host)).unwrap(),
                crate::ProcessorAllocationRole::Scratch,
            )
            .unwrap();
        assert!(constraint.prepare(&context, &scope).is_err());
        assert!(constraint.state.lock().unwrap().cursor.history.is_empty());
        assert!(constraint.state.lock().unwrap().cursor.active.is_none());
        drop(pressure);
        let candidate = constraint.prepare(&context, &scope).unwrap();
        assert_eq!(scope.memory_governor().used(Tier::Host), baseline + 8);
        assert!(constraint.state.lock().unwrap().cursor.active.is_none());
        drop(candidate);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            baseline,
            "a later outer-stage refusal drops nested unpublished capacity"
        );
        let mut prepared = constraint.prepare(&context, &scope).unwrap();
        constraint
            .allowed_next_tokens(
                &context,
                TokenCandidateSource::empty(),
                &mut [],
                &mut prepared,
            )
            .unwrap();
        let mut future = constraint.prepare_advance(&context, &scope).unwrap();
        let pressure = scope
            .allocate::<u8>(
                usize::try_from(scope.memory_governor().available(Tier::Host)).unwrap(),
                crate::ProcessorAllocationRole::Scratch,
            )
            .unwrap();
        assert_eq!(scope.memory_governor().available(Tier::Host), 0);
        let next = ProcessorContext {
            generated_tokens: &[22, 24],
            step: 2,
            ..Default::default()
        };
        future.bind_successor(&next).unwrap();
        let ending = [TokenCandidate {
            token_id: 3,
            text: "",
            is_eos: true,
        }];
        let mut allowed = [false];
        constraint
            .allowed_next_tokens(
                &next,
                TokenCandidateSource::from_slice(&ending),
                &mut allowed,
                &mut future,
            )
            .unwrap();
        assert_eq!(
            allowed,
            [true],
            "nested JSON synchronization and completion consume only already-funded history"
        );
        assert_eq!(scope.memory_governor().available(Tier::Host), 0);
        drop(pressure);
        drop(constraint);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }

    #[test]
    fn lazy_json_uses_raw_bytes_after_trigger_despite_publication_stripping() {
        let tokenizer = tokenizer_with_decoder(
            &[(22, "\""), (23, "A"), (24, "B")],
            serde_json::json!({"type":"Sequence","decoders":[
                {"type":"ByteFallback"}, {"type":"Fuse"},
                {"type":"Strip","content":"\"","start":1,"stop":1}
            ]}),
        );
        assert_eq!(tokenizer.inner().decode(&[22, 23, 22], false).unwrap(), "A");
        let projected = crate::response_constraint::ContentConstraint::json_schema(
            &tokenizer,
            &serde_json::json!({"const":"A"}),
            crate::text_projection::ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
                16,
            ),
        )
        .unwrap();
        assert!(
            projected
                .mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &[22, 23, 22],
                        ..Default::default()
                    },
                    &[],
                )
                .is_err(),
            "published A lacks JSON quotes and must remain invalid for content constraints"
        );

        let options = GenerateOptions {
            constraint: Some(GenerateConstraint::LazyJsonSchema {
                schema: r#"{"const":"A"}"#.into(),
                activation: GrammarActivation::new(
                    vec![GrammarTrigger::Token(22)],
                    crate::GrammarCollation::Libcxx,
                )
                .unwrap(),
            }),
            eos_token_id: Some(3),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert!(allowed(&chain, &[22]).unwrap().contains(&23));
        assert!(!allowed(&chain, &[22]).unwrap().contains(&24));
        assert!(allowed(&chain, &[22, 23]).unwrap().contains(&22));
        assert_eq!(allowed(&chain, &[22, 23, 22]).unwrap(), [3]);
        assert!(allowed(&chain, &[22, 24]).is_err());
        assert!(allowed(&chain, &[22]).unwrap().contains(&23));
    }

    #[test]
    fn lazy_json_schema_replays_capture_and_resets_after_rewind_and_rejection() {
        let chain = json_chain(
            r#"{"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}"#,
            vec![GrammarTrigger::Pattern(r"prefix(\{)".into())],
        );
        assert_eq!(allowed(&chain, &[22]).unwrap().len(), 32);
        let mask = allowed(&chain, &[22, 23]).unwrap();
        assert!(mask.contains(&24), "{mask:?}");
        assert!(!mask.contains(&26) && !mask.contains(&3), "{mask:?}");
        assert_eq!(allowed(&chain, &[22, 23, 24]).unwrap(), [3]);
        assert!(allowed(&chain, &[22, 23, 26]).is_err());
        assert_eq!(allowed(&chain, &[22]).unwrap().len(), 32);
        assert!(allowed(&chain, &[23]).unwrap().contains(&24));
    }

    #[test]
    fn lazy_json_schema_preserves_equivalent_escapes_and_terminal_feedback() {
        let chain = json_chain(r#"{"const":"A"}"#, vec![GrammarTrigger::Token(29)]);
        chain.on_selected(29, &ProcessorContext::default()).unwrap();
        assert_eq!(allowed(&chain, &[29]).unwrap(), [3]);
        chain
            .on_selected(
                3,
                &ProcessorContext {
                    generated_tokens: &[29],
                    ..Default::default()
                },
            )
            .unwrap();
        let invalid = json_chain(r#"{"const":"B"}"#, vec![GrammarTrigger::Token(29)]);
        assert!(
            invalid
                .on_selected(29, &ProcessorContext::default())
                .is_err()
        );
        assert_eq!(allowed(&invalid, &[]).unwrap().len(), 32);
    }

    #[test]
    fn sparse_lazy_gbnf_replays_high_byte_tokens_and_rejects_input_only_activation() -> Result<()> {
        let tokenizer = crate::tokenization::sparse_inventory_tests::fixture(true);
        let options = options("root ::= \"é\"", vec![GrammarTrigger::Token(40)]);
        let scope = crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            scope.clone(),
            Some(crate::pipeline::token_policy::SelectionVocabulary::fixed(
                41,
            )?),
            None,
        )?;
        let mask = |history: &[TokenId]| -> Result<Vec<f32>> {
            let mut row = vec![0.0; 41];
            chain.process(
                &mut row,
                &ProcessorContext {
                    generated_tokens: history,
                    ..Default::default()
                },
            )?;
            Ok(row)
        };
        assert!(mask(&[])?[40].is_finite());
        chain.on_selected(40, &ProcessorContext::default())?;
        let after_first = mask(&[40])?;
        assert!(
            after_first[2].is_finite(),
            "sparse high C3 must retain UTF8 continuation A9"
        );
        assert!(
            !after_first[5].is_finite(),
            "hole is not an empty byte token"
        );
        chain.on_selected(
            2,
            &ProcessorContext {
                generated_tokens: &[40],
                ..Default::default()
            },
        )?;
        assert!(
            mask(&[40, 2])?[3].is_finite(),
            "actual complete raw bytes allow EOS"
        );
        assert!(
            mask(&[])?[40].is_finite(),
            "rewind restores preactivation history"
        );
        chain.on_selected(40, &ProcessorContext::default())?;
        assert!(
            mask(&[40])?[2].is_finite(),
            "same sparse trigger retries after rollback"
        );
        let failure = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            scope,
            Some(crate::pipeline::token_policy::SelectionVocabulary::fixed(
                7,
            )?),
            None,
        )
        .err()
        .context("input-only high trigger must be refused before cursor publication")?;
        assert!(
            format!("{failure:#}").contains("trigger token 40"),
            "{failure:#}"
        );
        assert_eq!(tokenizer.encode("b")?, [12], "input tokenizer is intact");
        Ok(())
    }

    #[test]
    fn lazy_chain_checks_last_selected_trigger_before_publication_and_recovers() {
        let chain = chain(r#"root ::= "OPENB""#, vec![GrammarTrigger::Token(23)]);
        let context = ProcessorContext {
            generated_tokens: &[22],
            ..Default::default()
        };
        assert_eq!(allowed(&chain, &[22]).unwrap().len(), 32);
        let error = chain.on_selected(23, &context).unwrap_err();
        assert!(
            format!("{error:#}").contains("token trigger 23"),
            "{error:#}"
        );
        assert_eq!(allowed(&chain, &[22]).unwrap().len(), 32);
        chain.on_selected(25, &context).unwrap();
        assert_eq!(allowed(&chain, &[22, 25]).unwrap().len(), 32);
    }

    #[test]
    fn lazy_chain_selected_trigger_validates_root_and_selected_eos() {
        let chain = chain(r#"root ::= "OPENB""#, vec![GrammarTrigger::Token(25)]);
        chain.on_selected(25, &ProcessorContext::default()).unwrap();
        let context = ProcessorContext {
            generated_tokens: &[25],
            ..Default::default()
        };
        assert_eq!(allowed(&chain, &[25]).unwrap(), [24]);
        let error = chain.on_selected(3, &context).unwrap_err();
        assert!(
            format!("{error:#}").contains("precedes root completion"),
            "{error:#}"
        );
        chain.on_selected(24, &context).unwrap();
        assert_eq!(allowed(&chain, &[25, 24]).unwrap(), [3]);
        chain
            .on_selected(
                3,
                &ProcessorContext {
                    generated_tokens: &[25, 24],
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(allowed(&chain, &[25, 24, 3]).is_err());
    }

    #[test]
    fn lazy_chain_token_activation_recovers_after_rollback_and_invalid_suffix() {
        let chain = chain(r#"root ::= <[25]> "B""#, vec![GrammarTrigger::Token(25)]);
        assert_eq!(allowed(&chain, &[22]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[22, 25]).unwrap(), [24]);
        assert_eq!(allowed(&chain, &[22, 25, 24]).unwrap(), [3]);
        assert!(allowed(&chain, &[22, 25, 22]).is_err());
        assert_eq!(allowed(&chain, &[22]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[22, 22, 25]).unwrap(), [24]);
        assert!(allowed(&chain, &[25, 24, 3, 24]).is_err());
        assert_eq!(allowed(&chain, &[25]).unwrap(), [24]);
    }
    #[test]
    fn lazy_chain_pattern_replays_truncated_piece_with_original_identity() {
        for grammar in [r#"root ::= <[23]> "B""#, r#"root ::= "OPENtailB""#] {
            let chain = chain(
                grammar,
                vec![GrammarTrigger::Pattern("prefix(OPEN)tail".into())],
            );
            assert_eq!(allowed(&chain, &[22, 23]).unwrap(), [24]);
            assert_eq!(allowed(&chain, &[22, 23, 24]).unwrap(), [3]);
        }
        for grammar in ["root ::= <[31]> <[24]>", r#"root ::= <[31]> "B""#] {
            let chain = chain(grammar, vec![GrammarTrigger::Pattern(r"\xA9".into())]);
            assert_eq!(allowed(&chain, &[31]).unwrap(), [24]);
            assert_eq!(allowed(&chain, &[31, 24]).unwrap(), [3]);
        }
    }
    #[test]
    fn lazy_chain_prioritizes_token_triggers_then_pattern_configuration_order() {
        let chain = chain(
            r#"root ::= "prefixOPENtailB""#,
            vec![
                GrammarTrigger::Pattern("tail".into()),
                GrammarTrigger::Token(23),
            ],
        );
        assert_eq!(allowed(&chain, &[23]).unwrap(), [24]);
        let first_tail = self::chain(
            r#"root ::= "tailB""#,
            vec![
                GrammarTrigger::Pattern("tail".into()),
                GrammarTrigger::Pattern("OPEN".into()),
            ],
        );
        assert_eq!(allowed(&first_tail, &[23]).unwrap(), [24]);
        let first_open = self::chain(
            r#"root ::= "tailB""#,
            vec![
                GrammarTrigger::Token(25),
                GrammarTrigger::Pattern("OPEN".into()),
                GrammarTrigger::Pattern("tail".into()),
            ],
        );
        let error = allowed(&first_open, &[23]).unwrap_err();
        assert!(
            format!("{error:#}").contains("grammar_triggers[1]"),
            "{error:#}"
        );
    }
    #[test]
    fn lazy_chain_full_patterns_and_word_resolution_use_actual_tokenizer() {
        let full = chain(
            r#"root ::= "OPENB""#,
            vec![GrammarTrigger::PatternFull("OPEN".into())],
        );
        assert_eq!(allowed(&full, &[22, 25]).unwrap().len(), 32);
        assert_eq!(allowed(&full, &[25]).unwrap(), [24]);
        let mut single = options(
            r#"root ::= <[25]> "B""#,
            vec![GrammarTrigger::Word("OPEN".into())],
        );
        let tokenizer = tokenizer();
        let error = build_processor_chain(
            &single,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("preserved_tokens"), "{error:#}");
        single.preserved_tokens.insert(25);
        let single = build_processor_chain(
            &single,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(allowed(&single, &[25]).unwrap(), [24]);
        let multi = chain(
            r#"root ::= "op enB""#,
            vec![GrammarTrigger::Word("op en".into())],
        );
        assert_eq!(allowed(&multi, &[22, 29, 27, 30]).unwrap(), [24]);
    }
    #[test]
    fn lazy_chain_validates_triggers_before_sampling_and_bounds_pending_history() {
        assert!(GrammarActivation::new(vec![], crate::GrammarCollation::Libcxx).is_err());
        let tokenizer = tokenizer();
        for trigger in [
            GrammarTrigger::Token(99),
            GrammarTrigger::Pattern("(?<=x)y".into()),
        ] {
            assert!(
                build_processor_chain(
                    &options(r#"root ::= "B""#, vec![trigger]),
                    Some(&tokenizer),
                    false,
                    None,
                    crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                    None,
                    None,
                )
                .is_err()
            );
        }
        let mut bounded = options(
            r#"root ::= "B""#,
            vec![GrammarTrigger::Pattern("NEVER".into())],
        );
        bounded.max_constraint_bytes = 32;
        let bounded = build_processor_chain(
            &bounded,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        let error = allowed(&bounded, &[23, 23, 23]).unwrap_err();
        assert!(format!("{error:#}").contains("awaiting-trigger buffer"));
        assert_eq!(allowed(&bounded, &[]).unwrap().len(), 32);
        assert!(allowed(&bounded, &[99]).is_err());
    }
    fn reasoning_options(
        grammar: &str,
        initially_active: bool,
        prefix_tokens: Vec<TokenId>,
        limit: Option<usize>,
        trigger: TokenId,
    ) -> GenerateOptions {
        let tokenizer = tokenizer();
        let mut options = options(grammar, vec![GrammarTrigger::Token(trigger)]);
        options.reasoning_budget = Some(
            crate::reasoning::ReasoningBudget::resolve(
                &tokenizer,
                crate::reasoning::ReasoningBudgetSpec {
                    start_sequences: vec![vec![29]],
                    initially_active,
                    end_sequences: vec![vec![30, 28], vec![28]],
                    forced_tokens: vec![30, 28],
                    prefix_tokens,
                    max_tokens: limit,
                },
            )
            .unwrap(),
        );
        options
    }
    #[test]
    fn lazy_chain_hides_triggers_inside_reasoning_then_resumes_after_closer() {
        let options = reasoning_options(r#"root ::= "OPENB""#, false, vec![], None, 25);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(allowed(&chain, &[29]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[29, 25]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[29, 25, 28]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[29, 25, 28, 25]).unwrap(), [24]);
        assert_eq!(allowed(&chain, &[29, 25, 28, 25, 24]).unwrap(), [3]);
    }
    #[test]
    fn lazy_chain_replays_complete_longest_reasoning_end_sequence() {
        let grammar = r#"root ::= <[30]> <[28]> "B""#;
        let options = reasoning_options(grammar, false, vec![], None, 30);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(allowed(&chain, &[29, 25, 30]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[29, 25, 30, 28]).unwrap(), [24]);
        let prefilled = reasoning_options(grammar, true, vec![30], None, 30);
        let chain = build_processor_chain(
            &prefilled,
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(allowed(&chain, &[]).unwrap().len(), 32);
        assert_eq!(allowed(&chain, &[28]).unwrap(), [24]);
    }
    #[test]
    fn lazy_chain_budget_forces_closer_without_grammar_conflict_and_rolls_back() {
        let options = reasoning_options(r#"root ::= <[30]> <[28]> "B""#, true, vec![], Some(1), 30);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(allowed(&chain, &[22]).unwrap(), [30]);
        assert_eq!(allowed(&chain, &[22, 30]).unwrap(), [28]);
        assert_eq!(allowed(&chain, &[22, 30, 28]).unwrap(), [24]);
        assert_eq!(allowed(&chain, &[22]).unwrap(), [30]);
        assert_eq!(allowed(&chain, &[22, 30, 28]).unwrap(), [24]);
    }
    #[test]
    fn lazy_chain_live_control_does_not_reinterpret_past_hidden_tokens() {
        let options = reasoning_options(r#"root ::= <[30]> <[28]> "B""#, true, vec![], None, 30);
        let control = options.reasoning_budget.as_ref().unwrap().control();
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(allowed(&chain, &[22, 25]).unwrap().len(), 32);
        control.request_end().unwrap();
        assert_eq!(allowed(&chain, &[22, 25]).unwrap(), [30]);
        assert_eq!(allowed(&chain, &[22, 25, 30]).unwrap(), [28]);
        assert_eq!(allowed(&chain, &[22, 25, 30, 28]).unwrap(), [24]);
        assert_eq!(allowed(&chain, &[22, 25]).unwrap(), [30]);
        assert_eq!(allowed(&chain, &[22, 25, 30, 28]).unwrap(), [24]);
    }
    #[test]
    fn lazy_chain_masks_over_budget_candidates_without_losing_legal_eos() {
        let mut options = options(r#"root ::= "OPEN" "B"*"#, vec![GrammarTrigger::Token(25)]);
        options.max_constraint_bytes = 32;
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer()),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        let mut history = vec![25];
        history.extend([24; 28]);
        assert_eq!(allowed(&chain, &history).unwrap(), [3]);
    }
}
