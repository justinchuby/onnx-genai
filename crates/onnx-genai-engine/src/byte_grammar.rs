//! Reversible byte-oriented grammar recognition for projected response text.
use anyhow::{Context, ensure};
use fancy_regex::budget::ExecutionBudget;
pub use onnx_genai_llguidance::api::GrammarRootStatus;
use onnx_genai_llguidance::api::{GrammarInit, ParserLimits, TopLevelGrammar};
use onnx_genai_llguidance::earley::{BiasComputer, ParserRecognizer};
use onnx_genai_llguidance::toktrie::{
    ApproximateTokEnv, InferenceCapabilities, SimpleVob, TokEnv, TokRxInfo, TokTrie,
};
use onnx_genai_llguidance::{ParserFactory, TokenParser};
use std::{fmt, num::NonZeroUsize, sync::Arc};

/// Recognition of a candidate after the committed logical grammar bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarCandidate {
    /// Every byte is viable; complete additionally permits grammar EOF.
    Viable { complete: bool },
    /// The first rejected byte's offset in the combined logical grammar text.
    Rejected { byte_offset: usize },
}

/// Compile one standalone schema to distinguish an admitted language from a
/// branch the backend proves unsatisfiable. This is the same schema compiler
/// and root options used by `%json`, without constructing a byte-token parser.
///
/// Only the backend's typed unsatisfiability result returns `false`. Malformed,
/// unsupported and resource-limited schemas, or compiler panics, remain errors;
/// callers must not silently discard those branches. Generation-policy
/// capability failures also remain typed errors rather than semantic `false`.
/// This is not a general
/// JSON Schema satisfiability solver.
pub fn json_schema_is_satisfiable(schema: &serde_json::Value) -> anyhow::Result<bool> {
    use onnx_genai_llguidance::{
        GrammarBuilder, JsonCompileOptions, RootObjectKeyPolicyError, UnsatisfiableSchemaError,
    };

    let compiled =
        onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
            JsonCompileOptions::default().json_to_llg_with_overrides(
                GrammarBuilder::new(None, onnx_genai_llguidance::api::ParserLimits::default()),
                schema.clone(),
            )
        }));
    match compiled {
        Ok(_) => Ok(true),
        Err(error) if error.is::<RootObjectKeyPolicyError>() => Err(error).context(
            "root generation key-encoding capability cannot represent this schema; revise declared names or choose a different generation policy",
        ),
        Err(error) if error.downcast_ref::<UnsatisfiableSchemaError>().is_some() => Ok(false),
        Err(error) => Err(error).context(
            "compile standalone JSON Schema for satisfiability; repair invalid or unsupported schema constraints",
        ),
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "grammar byte candidate would exceed the {limit}-byte response budget at committed offset {offset}; shorten the response or increase its explicit budget"
)]
pub(crate) struct GrammarByteBudgetExceeded {
    limit: usize,
    offset: usize,
}

/// The compiled language explicitly consumes model-token events, which a
/// byte-only cursor cannot substitute with vocabulary spellings.
#[derive(Debug, thiserror::Error)]
#[error(
    "projected byte grammar contains model-token references or ranges; use a token-event grammar executor or textual literals instead of token-ID directives"
)]
pub(crate) struct ModelTokenDirectives;

fn require_byte_lexemes(
    lexemes: &onnx_genai_llguidance::earley::lexerspec::LexerSpec,
) -> anyhow::Result<()> {
    if !lexemes
        .token_range_lexemes(&lexemes.lexeme_set(|_| true))
        .is_empty()
    {
        return Err(ModelTokenDirectives.into());
    }
    Ok(())
}

/// A request-local compiled grammar recognizer independent of model token IDs.
///
/// Bytes use the backend's grammar lexical language. Response-channel projection
/// and escape normalization belong before this cursor. User stops and length
/// limits do not require completeness; grammar EOF does.
pub struct GrammarByteCursor {
    matcher: ByteMatcher,
    initial: ByteMatcher,
    committed: Vec<u32>,
    max_bytes: NonZeroUsize,
    failure: Option<CursorFailure>,
    // Shared request work authority; checkpoints never snapshot/refund its state.
    budget: Option<Arc<ExecutionBudget>>,
}

/// A model vocabulary walked against the cursor's already compiled grammar.
/// Model IDs never enter the byte parser's history or its internal byte mask.
pub(crate) struct GrammarTokenVocabulary(TokTrie);

impl GrammarTokenVocabulary {
    pub(crate) fn new(pieces: &[Vec<u8>]) -> anyhow::Result<Self> {
        let mut pieces = pieces.to_vec();
        let eos =
            u32::try_from(pieces.len()).context("grammar model vocabulary exceeds token IDs")?;
        pieces.push(b"\xff<json-eos>".to_vec());
        let info = TokRxInfo {
            vocab_size: u32::try_from(pieces.len())?,
            tok_eos: eos,
            tok_bos: None,
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: None,
        };
        Ok(Self(TokTrie::from(&info, &pieces)))
    }
}

impl BiasComputer for GrammarTokenVocabulary {
    fn compute_bias(&self, recognizer: &mut ParserRecognizer<'_>, start: &[u8]) -> SimpleVob {
        let mut mask = self.0.alloc_token_set();
        self.0.add_bias(recognizer, &mut mask, start);
        mask
    }
    fn trie(&self) -> &TokTrie {
        &self.0
    }
}

/// Keeps parser access panic-fenced while permitting a bounded external trie
/// walk. The public Matcher wrapper does not expose this backend operation.
enum ByteMatcher {
    Ready(Box<TokenParser>),
    Failed(ByteMatcherFailure),
}

#[derive(Debug, Clone)]
struct ByteMatcherFailure(Arc<anyhow::Error>);
impl fmt::Display for ByteMatcherFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "grammar recognizer backend operation failed: {:#}; retry with a fresh cursor",
            self.0
        )
    }
}
impl std::error::Error for ByteMatcherFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref().as_ref())
    }
}

impl ByteMatcher {
    fn new(parser: TokenParser, budget: Option<&Arc<ExecutionBudget>>) -> anyhow::Result<Self> {
        let mut matcher = Self::Ready(Box::new(parser));
        matcher.run_budgeted(budget, |parser| {
            parser.start_without_prompt();
            Ok(())
        })?;
        Ok(matcher)
    }
    fn deep_clone(&self) -> Self {
        match self {
            Self::Ready(parser) => Self::Ready(Box::new(parser.deep_clone())),
            Self::Failed(failure) => Self::Failed(failure.clone()),
        }
    }
    fn deep_clone_budgeted(&self, budget: Option<&Arc<ExecutionBudget>>) -> anyhow::Result<Self> {
        if let Some(budget) = budget {
            let units = match self {
                Self::Ready(parser) => {
                    let stats = parser.parser_stats();
                    u64::try_from(stats.rows)?
                        .saturating_add(u64::try_from(stats.all_items)?)
                        .saturating_add(1)
                }
                Self::Failed(_) => 1,
            };
            budget.charge_work(units)?;
        }
        Ok(self.deep_clone())
    }
    fn run_budgeted<T>(
        &mut self,
        budget: Option<&Arc<ExecutionBudget>>,
        operation: impl FnOnce(&mut TokenParser) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        self.run(|parser| {
            let Some(budget) = budget else {
                return operation(parser);
            };
            budget.charge_work(1)?;
            let before = parser.parser_stats().clone();
            let result = onnx_genai_llguidance::panic_utils::catch_unwind(
                std::panic::AssertUnwindSafe(|| operation(parser)),
            );
            let delta = parser.parser_stats().delta(&before);
            // Actual reported lexer/item/trie work, not an allocator/RSS or
            // complete backend instruction accounting claim. Charges survive
            // rejected candidates, backend errors, panics and later rollback.
            let units = delta
                .lexer_cost
                .saturating_add(u64::try_from(delta.all_items)?)
                .saturating_add(u64::try_from(delta.lexer_ops)?)
                .saturating_add(u64::try_from(delta.trie_nodes_walked)?);
            match (result, budget.charge_work(units)) {
                (Ok(value), Ok(())) => Ok(value),
                (Err(error), Ok(())) => Err(error),
                (Ok(_), Err(error)) => Err(error.into()),
                (Err(operation), Err(budget)) => Err(anyhow::Error::new(budget)
                    .context(format!("grammar operation also failed: {operation:#}"))),
            }
        })
    }
    fn get_error(&mut self) -> Option<ByteMatcherFailure> {
        let _ = self.run(|parser| {
            if let Some(error) = parser.parser.get_error() {
                anyhow::bail!("{}", error.message());
            }
            Ok(())
        });
        match self {
            Self::Failed(failure) => Some(failure.clone()),
            Self::Ready(_) => None,
        }
    }
    fn is_stopped(&self) -> bool {
        match self {
            Self::Ready(parser) => parser.stopped(),
            Self::Failed(_) => true,
        }
    }
    fn run<T>(
        &mut self,
        operation: impl FnOnce(&mut TokenParser) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        let result = match self {
            Self::Failed(failure) => return Err(failure.clone().into()),
            Self::Ready(parser) => onnx_genai_llguidance::panic_utils::catch_unwind(
                std::panic::AssertUnwindSafe(|| operation(parser)),
            ),
        };
        match result {
            Ok(value) => Ok(value),
            Err(operation) => {
                let failure = ByteMatcherFailure(Arc::new(operation));
                *self = Self::Failed(failure.clone());
                Err(failure.into())
            }
        }
    }
    fn try_consume_tokens(
        &mut self,
        tokens: &[u32],
        budget: Option<&Arc<ExecutionBudget>>,
    ) -> anyhow::Result<usize> {
        for (index, &token) in tokens.iter().enumerate() {
            let accepted = self.run_budgeted(budget, |parser| {
                if !parser.validate_token(token)? { return Ok(false); }
                let backtrack = parser.consume_token(token)?;
                parser.check_stop()?;
                ensure!(backtrack == 0, "grammar byte recognizer requested {backtrack} token backtracks; use a grammar supporting append-only byte recognition");
                Ok(true)
            })?;
            if !accepted {
                return Ok(index);
            }
        }
        Ok(tokens.len())
    }
    fn rollback(
        &mut self,
        count: usize,
        budget: Option<&Arc<ExecutionBudget>>,
    ) -> anyhow::Result<()> {
        if let Some(budget) = budget {
            budget.charge_work(u64::try_from(count)?)?;
        }
        self.run_budgeted(budget, |parser| parser.rollback(count))
    }
    fn is_accepting(&mut self, budget: Option<&Arc<ExecutionBudget>>) -> anyhow::Result<bool> {
        self.run_budgeted(budget, |parser| Ok(parser.is_accepting()))
    }
    fn vocabulary_mask(
        &mut self,
        vocabulary: &GrammarTokenVocabulary,
        budget: Option<&Arc<ExecutionBudget>>,
    ) -> anyhow::Result<SimpleVob> {
        self.run_budgeted(budget, |parser| {
            if parser.stopped() { return Ok(vocabulary.trie().alloc_token_set()); }
            let forced_prefix = parser.force_bytes();
            // The backend cache keys grammar state, not vocabulary identity.
            // Neither model-ID masks nor byte-ID masks may leak across walks.
            parser.invalidate_bias_cache();
            let mask = parser.parser.compute_bias(vocabulary, &forced_prefix);
            parser.invalidate_bias_cache();
            if let Some(error) = parser.parser.get_error() {
                anyhow::bail!("grammar vocabulary recognition failed: {}; repair the grammar or increase its explicit grammar limits", error.message());
            }
            Ok(mask)
        })
    }
    #[cfg(test)]
    fn test_trigger_lexer_error(&mut self) -> anyhow::Result<()> {
        self.run(|parser| parser.parser.test_trigger_lexer_error())
    }
}

#[derive(Debug, Clone)]
struct CursorFailure(Arc<anyhow::Error>);
impl fmt::Display for CursorFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "grammar byte cursor could not restore its committed prefix: {:#}; create a fresh cursor",
            self.0
        )
    }
}
impl std::error::Error for CursorFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref().as_ref())
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "grammar candidate operation failed and committed-prefix recovery also failed: {recovery:#}"
)]
struct RecoveryFailure {
    #[source]
    operation: anyhow::Error,
    recovery: anyhow::Error,
}

struct Trial {
    tokens: Vec<u32>,
    accepted: usize,
    status: GrammarCandidate,
}

impl GrammarByteCursor {
    /// Compile one schema with an explicit bound on committed and candidate bytes.
    pub fn json_schema(schema: &serde_json::Value, max_bytes: usize) -> anyhow::Result<Self> {
        if let Some(budget) = fancy_regex::budget::current_execution_budget() {
            budget.charge_work(1)?;
        }
        Self::compile(
            GrammarInit::Serialized(TopLevelGrammar::from_json_schema(schema.clone())),
            Self::byte_limit(max_bytes)?,
            "JSON Schema",
        )
    }

    /// Compile independent parameter documents in one linked grammar. Generated
    /// ordinal selectors cannot collide with schema names or user function names.
    /// Limits are cumulative across roots; this is not full Host accounting.
    pub(crate) fn json_schema_catalog(
        schemas: &[serde_json::Value],
        max_argument_bytes: usize,
    ) -> anyhow::Result<(
        Option<Self>,
        Vec<onnx_genai_llguidance::api::GrammarRootStatus>,
    )> {
        if let Some(budget) = fancy_regex::budget::current_execution_budget() {
            budget.charge_work(u64::try_from(schemas.len())?.saturating_add(1))?;
        }
        use onnx_genai_llguidance::api::GrammarWithLexer;
        ensure!(
            !schemas.is_empty(),
            "tool parameter catalog requires at least one offered schema"
        );
        Self::byte_limit(max_argument_bytes)?;
        let alternatives = (0..schemas.len())
            .map(|index| format!("\"selector_{index}:\" @parameter_{index}"))
            .collect::<Vec<_>>()
            .join(" | ");
        let mut grammars = vec![GrammarWithLexer::from_lark(format!(
            "start: {alternatives}"
        ))];
        grammars.extend(schemas.iter().enumerate().map(|(index, schema)| {
            let mut grammar = GrammarWithLexer::from_json_schema(schema.clone());
            grammar.name = Some(format!("parameter_{index}"));
            grammar
        }));
        let selector_bytes = format!("selector_{}:", schemas.len() - 1).len();
        let max_bytes = max_argument_bytes.checked_add(selector_bytes)
            .context("tool argument limit plus internal selector exceeds addressable bytes; reduce max_constraint_bytes")?;
        let (grammar, mut statuses) =
            onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
                TopLevelGrammar { grammars, max_tokens: None }
                    .compile_with_empty_json_roots(None, ParserLimits::default())
            })).context("compile offered tool parameter catalog before generation; repair invalid schemas or increase explicit compiler limits")?;
        ensure!(
            statuses.len() == schemas.len() + 1,
            "tool parameter compiler returned inconsistent root status count"
        );
        statuses.remove(0);
        if statuses.iter().all(|status| {
            matches!(
                status,
                onnx_genai_llguidance::api::GrammarRootStatus::NoInstances
            )
        }) {
            return Ok((None, statuses));
        }
        Ok((
            Some(Self::compile(
                grammar,
                Self::byte_limit(max_bytes)?,
                "tool parameter catalog",
            )?),
            statuses,
        ))
    }

    /// Compile a wire envelope and independent parameter documents together.
    /// `wire_grammar` references generated `@parameter_N` roots instead of
    /// embedding or relocating the documents. The returned cursor exposes
    /// internal `wire:` and `selector_N:` branches of this same compiled graph.
    pub fn wire_schema_catalog(
        wire_grammar: &str,
        schemas: &[serde_json::Value],
        max_wire_bytes: usize,
        max_argument_bytes: usize,
    ) -> anyhow::Result<(Self, Vec<onnx_genai_llguidance::api::GrammarRootStatus>)> {
        if let Some(budget) = fancy_regex::budget::current_execution_budget() {
            budget.charge_work(u64::try_from(schemas.len())?.saturating_add(1))?;
        }
        use onnx_genai_llguidance::api::GrammarWithLexer;
        ensure!(
            !schemas.is_empty(),
            "wire parameter catalog requires offered parameter documents"
        );
        Self::byte_limit(max_argument_bytes)?;
        Self::byte_limit(max_wire_bytes)?;
        let alternatives = std::iter::once("\"wire:\" @wire".to_owned())
            .chain(
                (0..schemas.len()).map(|index| format!("\"selector_{index}:\" @parameter_{index}")),
            )
            .collect::<Vec<_>>()
            .join(" | ");
        let mut wire = GrammarWithLexer::from_lark(wire_grammar.to_owned());
        wire.name = Some("wire".to_owned());
        let mut grammars = vec![
            GrammarWithLexer::from_lark(format!("start: {alternatives}")),
            wire,
        ];
        grammars.extend(schemas.iter().enumerate().map(|(index, schema)| {
            let mut root = GrammarWithLexer::from_json_schema(schema.clone());
            root.name = Some(format!("parameter_{index}"));
            root
        }));
        let (grammar, statuses) = onnx_genai_llguidance::panic_utils::catch_unwind(
            std::panic::AssertUnwindSafe(|| TopLevelGrammar { grammars, max_tokens: None }
                .compile_with_empty_json_roots(None, ParserLimits::default()))
        ).context("compile wire and argument roots with one cumulative builder; repair malformed/unsupported schemas instead of dropping tools")?;
        ensure!(
            statuses.len() == schemas.len() + 2,
            "wire catalog compiler returned inconsistent root count"
        );
        let statuses = statuses.into_iter().skip(2).collect::<Vec<_>>();
        let overhead = format!("selector_{}:", schemas.len() - 1)
            .len()
            .max("wire:".len());
        let argument_capacity = max_argument_bytes
            .checked_add(overhead)
            .context("argument limit plus internal selector exceeds addressable bytes")?;
        let wire_capacity = max_wire_bytes
            .checked_add("wire:".len())
            .context("wire limit plus internal selector exceeds addressable bytes")?;
        let max_bytes = argument_capacity.max(wire_capacity);
        Ok((
            Self::compile(
                grammar,
                Self::byte_limit(max_bytes)?,
                "wire and tool parameters",
            )?,
            statuses,
        ))
    }

    /// Anchor a view at one internal branch without compiling another graph.
    /// Reset and escape-search forks retain this branch, while byte counts
    /// describe only the caller's subsequent model text.
    pub fn selected_root(&self, selector: &str, max_bytes: usize) -> anyhow::Result<Self> {
        ensure!(
            max_bytes
                .checked_add(selector.len())
                .is_some_and(|size| size <= self.max_bytes.get()),
            "selected grammar view exceeds its admitted raw/selector byte capacity"
        );
        let mut selected = self.empty_fork()?;
        selected.commit(selector.as_bytes())?;
        selected.initial = selected
            .matcher
            .deep_clone_budgeted(selected.budget.as_ref())?;
        selected.committed.clear();
        selected.max_bytes = Self::byte_limit(max_bytes)?;
        Ok(selected)
    }

    /// Compile a text regular expression independently of model vocabulary IDs.
    pub fn regex(pattern: &str, max_bytes: usize) -> anyhow::Result<Self> {
        if let Some(budget) = fancy_regex::budget::current_execution_budget() {
            budget.charge_work(1)?;
        }
        Self::compile(
            GrammarInit::Serialized(TopLevelGrammar::from_regex(pattern)),
            Self::byte_limit(max_bytes)?,
            "regular expression",
        )
    }

    /// Compile a text Lark grammar. Model-token directives cannot be evaluated
    /// as byte IDs and are rejected from the compiled grammar, including nested rules.
    pub fn lark(grammar: &str, max_bytes: usize) -> anyhow::Result<Self> {
        if let Some(budget) = fancy_regex::budget::current_execution_budget() {
            budget.charge_work(u64::try_from(grammar.len())?.saturating_add(1))?;
        }
        let max_bytes = Self::byte_limit(max_bytes)?;
        // Classify the parsed language before binding a vocabulary. A byte
        // environment cannot validate real model IDs or named special tokens.
        let (grammar, lexemes) =
            onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
                GrammarInit::Serialized(TopLevelGrammar::from_lark(grammar.to_owned()))
                    .to_internal(None, ParserLimits::default())
            }))
            .context("parse Lark grammar before binding its actual token vocabulary")?;
        require_byte_lexemes(&lexemes)?;
        Self::compile(
            GrammarInit::Internal(grammar, lexemes),
            max_bytes,
            "Lark grammar",
        )
    }

    fn byte_limit(max_bytes: usize) -> anyhow::Result<NonZeroUsize> {
        NonZeroUsize::new(max_bytes).context(
            "grammar byte cursor max_bytes must be positive; configure a nonzero response budget",
        )
    }

    fn compile(grammar: GrammarInit, max_bytes: NonZeroUsize, kind: &str) -> anyhow::Result<Self> {
        let budget = fancy_regex::budget::current_execution_budget();
        if let Some(budget) = &budget {
            budget.charge_work(1)?;
        }

        // Each real token is one byte. 0xff can never occur in valid UTF-8 and
        // is rejected before recognition; its empty cell is never consumed.
        let mut pieces = (0..u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
        pieces.push(Vec::new());
        let eos =
            u32::try_from(pieces.len()).context("grammar byte vocabulary exceeds token IDs")?;
        let mut eos_piece = vec![TokTrie::SPECIAL_TOKEN_MARKER];
        eos_piece.extend_from_slice(b"<eos>");
        pieces.push(eos_piece);
        let info = TokRxInfo {
            vocab_size: u32::try_from(pieces.len())
                .context("grammar byte vocabulary size exceeds token IDs")?,
            tok_eos: eos,
            tok_bos: None,
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: None,
        };
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &pieces)));
        let factory = ParserFactory::new(&env, InferenceCapabilities::default(), &[])
            .context("initialize byte grammar factory")?;
        let parser =
            onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(|| {
                factory.create_parser_from_init_default(grammar)
            }))
            .with_context(|| {
                format!(
                    "compile {kind} for projected response bytes; repair the grammar if unsupported"
                )
            })?;
        let compiled = parser.parser.grammar();
        let lexemes = compiled.lexer_spec();
        require_byte_lexemes(lexemes)?;
        ensure!(
            !lexemes.has_max_tokens && !lexemes.has_temperature && !lexemes.has_stop,
            "projected byte grammar contains token limits, temperature or hidden stop directives; use request-level sampling/stops and textual grammar rules"
        );
        // Rule-level budgets may not create a lexer annotation. Traverse the
        // actual reachable compiled rules rather than scanning source strings.
        let mut pending = vec![compiled.start()];
        let mut seen = std::collections::HashSet::new();
        while let Some(symbol) = pending.pop() {
            if !seen.insert(symbol) {
                continue;
            }
            if let Some(budget) = &budget {
                budget.charge_work(1)?;
            }
            let data = compiled.sym_data(symbol);
            ensure!(
                data.props.max_tokens == usize::MAX && data.props.temperature == 0.0,
                "projected byte grammar rule {:?} contains model-token limits or sampling temperature; move those controls to the generation request",
                data.name
            );
            for rule in compiled.rules_of(symbol) {
                let (rhs, _, _) = compiled.rule_rhs(*rule);
                if let Some(budget) = &budget {
                    budget.charge_work(u64::try_from(rhs.len())?.saturating_add(1))?;
                }
                pending.extend_from_slice(rhs);
            }
        }
        let matcher = ByteMatcher::new(parser, budget.as_ref())?;
        Ok(Self {
            initial: matcher.deep_clone_budgeted(budget.as_ref())?,
            matcher,
            committed: Vec::new(),
            max_bytes,
            failure: None,
            budget,
        })
    }

    /// Attach only the same actual request authority captured during preparation.
    pub(crate) fn bind_execution_budget(
        &mut self,
        budget: Arc<ExecutionBudget>,
    ) -> anyhow::Result<()> {
        ensure!(
            self.budget
                .as_ref()
                .is_none_or(|actual| Arc::ptr_eq(actual, &budget)),
            "grammar cursor belongs to another request work authority; prepare its catalog against the actual Engine request"
        );
        budget.check_cancelled()?;
        self.budget = Some(budget);
        Ok(())
    }

    fn check_input(&self, bytes: &[u8]) -> anyhow::Result<()> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone().into());
        }
        if !self
            .committed
            .len()
            .checked_add(bytes.len())
            .is_some_and(|size| size <= self.max_bytes.get())
        {
            return Err(GrammarByteBudgetExceeded {
                limit: self.max_bytes.get(),
                offset: self.committed.len(),
            }
            .into());
        }
        if let Some(budget) = &self.budget {
            budget.charge_work(u64::try_from(bytes.len())?.saturating_add(1))?;
        }
        Ok(())
    }

    fn trial(&mut self, bytes: &[u8]) -> anyhow::Result<Trial> {
        if let Some(error) = self.matcher.get_error() {
            return Err(anyhow::Error::new(error).context(format!(
                "grammar byte recognizer failed at committed offset {}; retry with a fresh cursor",
                self.committed.len()
            )));
        }
        let tokens = bytes.iter().copied().map(u32::from).collect::<Vec<_>>();
        let accepted = if self.matcher.is_stopped() {
            0
        } else {
            let valid_utf8_part = bytes
                .iter()
                .position(|byte| *byte == 0xff)
                .unwrap_or(bytes.len());
            self.matcher
                .try_consume_tokens(&tokens[..valid_utf8_part], self.budget.as_ref())
                .context("check candidate bytes against the compiled grammar")?
        };
        let status = if accepted == bytes.len() {
            GrammarCandidate::Viable {
                complete: self
                    .matcher
                    .is_accepting(self.budget.as_ref())
                    .context("check grammar grammar EOF eligibility")?,
            }
        } else {
            GrammarCandidate::Rejected {
                byte_offset: self.committed.len() + accepted,
            }
        };
        Ok(Trial {
            tokens,
            accepted,
            status,
        })
    }

    fn restore_committed(&mut self) -> anyhow::Result<()> {
        let mut fresh = self.initial.deep_clone_budgeted(self.budget.as_ref())?;
        let accepted = fresh
            .try_consume_tokens(&self.committed, self.budget.as_ref())
            .context("replay committed grammar bytes after a backend failure")?;
        ensure!(
            accepted == self.committed.len(),
            "grammar recovery accepted only {accepted} of {} committed bytes; create a fresh generation instead of reusing this cursor",
            self.committed.len()
        );
        self.matcher = fresh;
        Ok(())
    }

    fn recover(&mut self, operation: anyhow::Error) -> anyhow::Error {
        match self.restore_committed() {
            Ok(()) => operation,
            Err(recovery) => {
                let failure = CursorFailure(Arc::new(
                    RecoveryFailure {
                        operation,
                        recovery,
                    }
                    .into(),
                ));
                self.failure = Some(failure.clone());
                failure.into()
            }
        }
    }

    fn rollback(&mut self, accepted: usize) -> anyhow::Result<()> {
        self.matcher
            .rollback(accepted, self.budget.as_ref())
            .context("restore grammar grammar state after candidate inspection")
            .map_err(|error| self.recover(error))
    }

    /// Inspect a candidate without consuming any of its bytes, including on rejection.
    /// Backend failures recover the committed state and retain their causal error.
    pub fn preview(&mut self, bytes: &[u8]) -> anyhow::Result<GrammarCandidate> {
        self.check_input(bytes)?;
        let trial = self.trial(bytes).map_err(|error| self.recover(error))?;
        self.rollback(trial.accepted)?;
        Ok(trial.status)
    }

    /// Compute canonical byte-piece candidates together. Pending UTF-8 is
    /// provisional: both this walk and failures preserve the committed prefix.
    pub(crate) fn vocabulary_mask(
        &mut self,
        vocabulary: &GrammarTokenVocabulary,
        pending: &[u8],
    ) -> anyhow::Result<SimpleVob> {
        self.check_input(pending)?;
        let trial = self.trial(pending).map_err(|error| self.recover(error))?;
        if matches!(trial.status, GrammarCandidate::Rejected { .. }) {
            self.rollback(trial.accepted)?;
            anyhow::bail!(
                "committed grammar UTF-8 tail cannot continue the grammar; rebuild the projection before computing model candidates"
            );
        }
        match self
            .matcher
            .vocabulary_mask(vocabulary, self.budget.as_ref())
        {
            Ok(mask) => {
                self.rollback(trial.accepted)?;
                Ok(mask)
            }
            Err(error) => Err(self.recover(
                error.context("compute model-token mask using the compiled byte grammar"),
            )),
        }
    }

    /// Commit an entirely viable prefix atomically. Rejection leaves the prefix intact.
    pub fn commit(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        self.check_input(bytes)?;
        let trial = self.trial(bytes).map_err(|error| self.recover(error))?;
        match trial.status {
            GrammarCandidate::Viable { .. } => {
                self.committed.extend_from_slice(&trial.tokens);
                Ok(())
            }
            GrammarCandidate::Rejected { byte_offset } => {
                self.rollback(trial.accepted)?;
                anyhow::bail!(
                    "grammar rejects the content byte at offset {byte_offset}; supply a grammar-valid partial value before continuing"
                );
            }
        }
    }

    /// Discard the current prefix and begin again with the already compiled grammar.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        let fresh = self.initial.deep_clone_budgeted(self.budget.as_ref())?;
        self.matcher = fresh;
        self.committed.clear();
        self.failure = None;
        Ok(())
    }

    pub(crate) fn empty_fork(&self) -> anyhow::Result<Self> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone().into());
        }
        Ok(Self {
            matcher: self.initial.deep_clone_budgeted(self.budget.as_ref())?,
            initial: self.initial.deep_clone_budgeted(self.budget.as_ref())?,
            committed: Vec::new(),
            max_bytes: self.max_bytes,
            failure: None,
            budget: self.budget.clone(),
        })
    }

    /// Check a replacement representation against the same compiled grammar.
    pub fn preview_root(&self, bytes: &[u8]) -> anyhow::Result<GrammarCandidate> {
        self.empty_fork()?.preview(bytes)
    }

    /// Check a raw JSON spelling, including unfinished Unicode escapes, from
    /// the root of a JSON Schema cursor. The raw budget is enforced before
    /// escape/whitespace normalization, independently of canonical byte length.
    pub fn preview_json_root(&self, text: &str) -> anyhow::Result<GrammarCandidate> {
        if text.len() > self.max_bytes.get() {
            return Err(GrammarByteBudgetExceeded {
                limit: self.max_bytes.get(),
                offset: 0,
            }
            .into());
        }
        self.preview_selected_json_root("", text)
    }

    /// Preview a catalog root whose generated selector precedes the JSON
    /// document. Only argument text is normalized: selector bytes are internal
    /// grammar syntax, never model output. The cursor limit includes selector
    /// overhead; callers separately enforce the raw argument limit.
    pub(crate) fn preview_selected_json_root(
        &self,
        selector: &str,
        text: &str,
    ) -> anyhow::Result<GrammarCandidate> {
        let size = selector.len().checked_add(text.len());
        if !size.is_some_and(|size| size <= self.max_bytes.get()) {
            return Err(GrammarByteBudgetExceeded {
                limit: self.max_bytes.get(),
                offset: 0,
            }
            .into());
        }
        if let Some(budget) = &self.budget {
            budget.charge_work(u64::try_from(text.len())?.saturating_add(1))?;
        }
        let mut normalized = crate::json_prefix::JsonPrefix::parse(text)?;
        // Prefix the canonical representation rather than committing a selector
        // to a temporary cursor: unfinished escape searches fork from the root.
        normalized.canonical.insert_str(0, selector);
        normalized.preview(&mut self.empty_fork()?, "", b"")
    }

    /// Atomically replace the logical prefix after a representation change.
    pub fn replace_prefix(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        let mut fresh = self.empty_fork()?;
        fresh.commit(bytes)?;
        *self = fresh;
        Ok(())
    }

    /// Number of committed logical bytes, including any unfinished UTF-8 scalar.
    pub fn committed_bytes(&self) -> usize {
        self.committed.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_schema_satisfiability_distinguishes_proven_empty_languages() {
        for schema in [
            json!(false),
            json!({"allOf":[{"type":"object"},{"type":"string"}]}),
            json!({"type":"object","properties":{"x":false},"required":["x"]}),
            json!({"anyOf":[false,false]}),
        ] {
            assert!(!json_schema_is_satisfiable(&schema).unwrap(), "{schema}");
        }
        for schema in [
            json!(true),
            json!({"type":"object","properties":{"x":false}}),
            json!({"anyOf":[false,{"type":"object"}]}),
            json!({"$defs":{"Args":{"type":"object"}},"$ref":"#/$defs/Args"}),
            json!({"type":"object","properties":{"next":{"anyOf":[{"type":"null"},{"$ref":"#"}]}}}),
        ] {
            assert!(json_schema_is_satisfiable(&schema).unwrap(), "{schema}");
        }
    }

    #[test]
    fn json_schema_satisfiability_preserves_invalid_and_unsupported_errors() {
        for schema in [
            json!(3),
            json!({"allOf":false}),
            json!({"$ref":"#/$defs/missing"}),
            json!({"anyOf":[false,{"$ref":"#/$defs/missing"}]}),
            json!({"oneOf":[{"type":"object"},{"type":"object"}]}),
            json!({"x-guidance":{"unknown_option":true}}),
        ] {
            let error = json_schema_is_satisfiable(&schema).unwrap_err();
            assert!(
                error.to_string().contains("compile standalone JSON Schema"),
                "{schema}: {error:#}"
            );
            assert!(
                error
                    .downcast_ref::<onnx_genai_llguidance::UnsatisfiableSchemaError>()
                    .is_none(),
                "invalid/unsupported schema was classified as empty: {schema}: {error:#}"
            );
        }
    }

    #[test]
    fn json_schema_satisfiability_propagates_generation_policy_capability_errors() {
        let schema = serde_json::json!({"type":"object","properties":{"":{"type":"integer"}},"required":[""],"additionalProperties":false,"x-guidance":{"root_object_key_policy":{"min":1,"max":256}}});
        let error = json_schema_is_satisfiable(&schema).unwrap_err();
        assert!(error.is::<onnx_genai_llguidance::RootObjectKeyPolicyError>());
        assert!(!error.is::<onnx_genai_llguidance::UnsatisfiableSchemaError>());
    }

    #[test]
    fn json_schema_satisfiability_preserves_original_empty_cardinality_under_policy() {
        for mut schema in [
            serde_json::json!({"type":"object","additionalProperties":false,"minProperties":1}),
            serde_json::json!({"type":"object","properties":{"ok":false},"additionalProperties":false,"minProperties":1}),
            serde_json::json!({"type":"object","minProperties":2,"maxProperties":1}),
            serde_json::json!({"anyOf":[false,{"type":"object","additionalProperties":false,"minProperties":1}]}),
        ] {
            assert!(!json_schema_is_satisfiable(&schema).unwrap());
            schema["x-guidance"] =
                serde_json::json!({"root_object_key_policy":{"min":1,"max":256}});
            assert!(!json_schema_is_satisfiable(&schema).unwrap());
        }
    }

    #[test]
    fn json_schema_satisfiability_rejects_invalid_policy_before_false_schema() {
        let schema = serde_json::json!({"allOf":[false],"x-guidance":{"root_object_key_policy":{"min":2,"max":1}}});
        let error = json_schema_is_satisfiable(&schema).unwrap_err();
        assert!(!error.is::<onnx_genai_llguidance::UnsatisfiableSchemaError>());
        assert!(!error.is::<onnx_genai_llguidance::RootObjectKeyPolicyError>());
        assert!(error.to_string().contains("compile standalone JSON Schema"));
    }

    #[test]
    fn json_schema_satisfiability_honors_backend_root_options() {
        let schema = json!({
            "oneOf":[{"type":"object"},{"type":"object"}],
            "x-guidance":{"coerce_one_of":true}
        });
        assert!(json_schema_is_satisfiable(&schema).unwrap());
    }

    #[test]
    fn parameter_catalog_keeps_documents_local_and_empty_roots_unmatchable() {
        use onnx_genai_llguidance::api::GrammarRootStatus::{Compiled, NoInstances};
        let (cursor, statuses) = GrammarByteCursor::json_schema_catalog(&[
            json!(false),
            json!({"$id":"urn:shared","$defs":{"Args":{"const":{"x":1}}},"$ref":"#/$defs/Args"}),
            json!({"$id":"urn:shared","$defs":{"Args":{"const":{"x":2}}},"$ref":"#/$defs/Args"}),
        ], 128).unwrap();
        assert_eq!(statuses, [NoInstances, Compiled, Compiled]);
        let cursor = cursor.expect("nonempty catalog needs its one shared parser");
        for (selector, text, accepted) in [
            ("selector_0:", "{}", false),
            ("selector_0:", "null", false),
            ("selector_1:", r#"{"x":1}"#, true),
            ("selector_1:", r#"{"x":2}"#, false),
            ("selector_2:", r#"{"x":2}"#, true),
        ] {
            assert_eq!(
                matches!(
                    cursor.preview_selected_json_root(selector, text).unwrap(),
                    GrammarCandidate::Viable { complete: true }
                ),
                accepted,
                "{selector}{text}"
            );
        }
        assert_eq!(cursor.committed_bytes(), 0);
    }

    #[test]
    fn wire_and_argument_views_share_catalog_with_empty_branch_pruning() {
        use onnx_genai_llguidance::api::GrammarRootStatus::{Compiled, NoInstances};
        let (cursor, statuses) = GrammarByteCursor::wire_schema_catalog(
            r#"start: "call:" ( @parameter_0 | @parameter_1 )"#,
            &[json!(false), json!({"const":{"city":"Paris"}})],
            256,
            256,
        )
        .unwrap();
        assert_eq!(statuses, [NoInstances, Compiled]);
        let mut wire = cursor.selected_root("wire:", 256).unwrap();
        assert!(matches!(
            wire.preview_root(br#"call:{"city":"Paris"}"#).unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        wire.commit(b"call:").unwrap();
        wire.reset().unwrap();
        assert!(matches!(
            wire.preview_root(br#"call:{"city":"Paris"}"#).unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        assert!(matches!(
            cursor
                .preview_selected_json_root("selector_1:", r#"{"city":"Pa\u007"#)
                .unwrap(),
            GrammarCandidate::Viable { complete: false }
        ));
        assert!(matches!(
            cursor
                .preview_selected_json_root("selector_0:", "{}")
                .unwrap(),
            GrammarCandidate::Rejected { .. }
        ));
    }

    #[test]
    fn shared_grammar_work_budget_covers_prepare_preview_reset_and_refusal() {
        use std::sync::atomic::AtomicBool;
        let budget = ExecutionBudget::accounting(
            1_000_000,
            32 * 1024 * 1024,
            Arc::new(AtomicBool::new(false)),
        );
        let binding = budget.enter();
        let mut cursor = GrammarByteCursor::json_schema(&json!({"const":{"x":1}}), 128).unwrap();
        drop(binding);
        assert!(Arc::ptr_eq(cursor.budget.as_ref().unwrap(), &budget));
        let prepared = budget.snapshot().charged_work;
        assert!(prepared > 0);
        cursor.preview_json_root(r#"{"x":1}"#).unwrap();
        let previewed = budget.snapshot().charged_work;
        assert!(previewed > prepared);
        cursor.reset().unwrap();
        assert!(budget.snapshot().charged_work > previewed);
        let other = ExecutionBudget::accounting(
            1_000_000,
            32 * 1024 * 1024,
            Arc::new(AtomicBool::new(false)),
        );
        assert!(cursor.bind_execution_budget(other).is_err());
        budget
            .charge_work(1_000_000 - budget.snapshot().charged_work)
            .unwrap();
        let error = cursor.preview_json_root(r#"{"x":1}"#).unwrap_err();
        assert!(error.is::<fancy_regex::Error>(), "{error:#}");
        assert_eq!(cursor.committed_bytes(), 0);
    }

    #[test]
    fn grammar_preparation_and_existing_views_keep_the_original_cancel_probe() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let cancelled = Arc::new(AtomicBool::new(false));
        let budget = ExecutionBudget::accounting(1_000_000, 32 * 1024 * 1024, cancelled.clone());
        let binding = budget.enter();
        let cursor = GrammarByteCursor::json_schema(&json!(true), 128).unwrap();
        cancelled.store(true, Ordering::Release);
        let error = cursor.preview_json_root("{}").unwrap_err();
        assert!(error.is::<fancy_regex::Error>(), "{error:#}");
        assert!(GrammarByteCursor::json_schema(&json!(true), 128).is_err());
        drop(binding);
    }

    #[test]
    fn empty_argument_roots_do_not_erase_an_independent_wire_language() {
        use onnx_genai_llguidance::api::GrammarRootStatus::NoInstances;
        let (cursor, statuses) =
            GrammarByteCursor::wire_schema_catalog("start: \"ready\"", &[json!(false)], 5, 128)
                .unwrap();
        assert_eq!(statuses, [NoInstances]);
        let mut wire = cursor.selected_root("wire:", 5).unwrap();
        assert!(matches!(
            wire.preview(b"ready").unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        assert!(wire.preview(b"ready!").is_err());
    }

    #[test]
    fn all_empty_parameter_catalog_has_no_parser_or_dummy_language() {
        use onnx_genai_llguidance::api::GrammarRootStatus::NoInstances;
        let (cursor, statuses) = GrammarByteCursor::json_schema_catalog(
            &[
                json!(false),
                json!({"type":"object","properties":{"x":false},"required":["x"]}),
            ],
            128,
        )
        .unwrap();
        assert!(cursor.is_none());
        assert_eq!(statuses, [NoInstances, NoInstances]);
    }

    #[test]
    fn parameter_catalog_empty_root_does_not_hide_invalid_later_document() {
        assert!(
            GrammarByteCursor::json_schema_catalog(
                &[json!(false), json!({"$ref":"#/$defs/missing"}),],
                128
            )
            .is_err()
        );
    }

    #[test]
    fn selected_json_root_preserves_selector_during_unicode_escape_search() {
        let cursor = GrammarByteCursor::lark(
            r#"start: "selector_0:" args
args: %json {"const":{"city":"Paris"}}"#,
            256,
        )
        .unwrap();
        for text in [r#"{"c\u0069ty":"Pa\u007"#, r#"{"city":"Paris"}"#] {
            assert!(matches!(
                cursor
                    .preview_selected_json_root("selector_0:", text)
                    .unwrap(),
                GrammarCandidate::Viable { .. }
            ));
        }
        assert!(matches!(
            cursor
                .preview_selected_json_root("selector_1:", r#"{"city":"Paris"}"#)
                .unwrap(),
            GrammarCandidate::Rejected { .. }
        ));
        assert!(matches!(
            cursor
                .preview_selected_json_root("selector_0:", r#"{"city":"Rome"}"#)
                .unwrap(),
            GrammarCandidate::Rejected { .. }
        ));
        assert_eq!(cursor.committed_bytes(), 0);
    }

    #[test]
    fn json_root_preview_normalizes_partial_escapes_without_losing_raw_budget_or_state() {
        let mut cursor =
            GrammarByteCursor::json_schema(&json!({"const":{"city":"Paris"}}), 256).unwrap();
        cursor.commit(b"{").unwrap();
        assert!(matches!(
            cursor
                .preview_json_root(r#"{"c\u0069ty":"Pa\u007"#)
                .unwrap(),
            GrammarCandidate::Viable { complete: false }
        ));
        assert!(matches!(
            cursor
                .preview_json_root(r#"{"city":"Pa\u0072is"} "#)
                .unwrap(),
            GrammarCandidate::Viable { complete: true }
        ));
        assert!(matches!(
            cursor.preview_json_root(r#"{"city":"Ro"#).unwrap(),
            GrammarCandidate::Rejected { .. }
        ));
        assert!(
            cursor
                .preview_json_root(&" ".repeat(257))
                .unwrap_err()
                .is::<GrammarByteBudgetExceeded>()
        );
        assert_eq!(cursor.committed_bytes(), 1);
    }

    #[test]
    fn grammar_byte_cursor_regex_and_lark_preserve_unicode_and_literal_spelling() {
        for mut cursor in [
            GrammarByteCursor::regex("a(?:é|雪)b", 32).unwrap(),
            GrammarByteCursor::lark("start: \"a\" (\"é\" | \"雪\") \"b\"", 32).unwrap(),
        ] {
            cursor.commit(b"a\xc3").unwrap();
            assert_eq!(
                cursor.preview(b"\xa9b").unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
            assert!(matches!(
                cursor.preview(b"x").unwrap(),
                GrammarCandidate::Rejected { .. }
            ));
            assert_eq!(cursor.committed_bytes(), 2);
            cursor.commit(b"\xa9b").unwrap();
            assert_eq!(
                cursor.preview(b"").unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
            cursor.reset().unwrap();
            cursor.commit("a雪b".as_bytes()).unwrap();
            assert_eq!(
                cursor.preview(b"").unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
        }
        let mut literal = GrammarByteCursor::lark(r#"start: "<[4]>" "\\u0041""#, 64).unwrap();
        literal.commit(br"<[4]>\u0041").unwrap();
        assert_eq!(
            literal.preview(b"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
    }

    #[test]
    fn grammar_byte_cursor_lark_json_tool_envelope_and_token_directive_refusal() {
        let mut cursor = GrammarByteCursor::lark(
            r#"start: "<tool_call>\n" call "\n</tool_call>"
call: %json {"type":"object","properties":{"name":{"const":"weather"}},"required":["name"],"additionalProperties":false}
"#, 256).unwrap();
        cursor.commit(b"<tool_call>\n").unwrap();
        assert_eq!(
            cursor
                .preview(b"{\"name\":\"weather\"}\n</tool_call>")
                .unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        assert!(matches!(
            cursor.preview(b"{\"name\":\"other\"}").unwrap(),
            GrammarCandidate::Rejected { .. }
        ));
        for grammar in [
            "start: <[4]>",
            "start: <[*]>",
            "start: limited\nlimited[max_tokens=2]: /a+/",
            "start: limited\nlimited[temperature=0.7]: /a+/",
            "start: limited\nlimited[stop=\"X\"]: /a+/",
        ] {
            let error = GrammarByteCursor::lark(grammar, 256)
                .err()
                .expect("model-token semantics must not become byte semantics");
            assert!(
                format!("{error:#}").contains("projected byte grammar"),
                "{error:#}"
            );
        }
    }

    fn object_cursor(max_bytes: usize) -> GrammarByteCursor {
        GrammarByteCursor::json_schema(
            &json!({
                "type":"object", "properties":{"n":{"enum":[1,2]}},
                "required":["n"], "additionalProperties":false
            }),
            max_bytes,
        )
        .unwrap()
    }

    #[test]
    fn json_byte_cursor_model_masks_keep_vocabulary_ids_and_byte_caches_separate() {
        let mut pieces = vec![Vec::new(); 300];
        pieces[255] = b"1".to_vec();
        pieces[270] = b"2".to_vec();
        pieces[12] = b"}".to_vec();
        let first = GrammarTokenVocabulary::new(&pieces).unwrap();
        pieces.swap(255, 270);
        let second = GrammarTokenVocabulary::new(&pieces).unwrap();
        let mut cursor = GrammarByteCursor::json_schema(&json!({"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}),128).unwrap();
        cursor.commit(br#"{"n":"#).unwrap();
        for _ in 0..2 {
            let mask = cursor.vocabulary_mask(&first, b"").unwrap();
            assert!(mask.get(255) && !mask.get(270) && !mask.get(12));
            let mask = cursor.vocabulary_mask(&second, b"").unwrap();
            assert!(!mask.get(255) && mask.get(270));
            assert_eq!(
                cursor.preview(b"1}").unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
            assert!(matches!(
                cursor.preview(b"2}").unwrap(),
                GrammarCandidate::Rejected { .. }
            ));
            assert_eq!(cursor.committed_bytes(), 5);
        }
        cursor.commit(b"1").unwrap();
        assert!(cursor.vocabulary_mask(&first, b"").unwrap().get(12));
        cursor.commit(b"}").unwrap();
        assert_eq!(
            cursor.preview(b"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
    }

    #[test]
    fn json_byte_cursor_model_masks_restore_pending_utf8_and_backend_failures() {
        let vocabulary =
            GrammarTokenVocabulary::new(&[vec![0xa9, b'"'], vec![0xa9, b'A']]).unwrap();
        let mut cursor = GrammarByteCursor::json_schema(&json!({"const":"é"}), 32).unwrap();
        cursor.commit(b"\"").unwrap();
        for _ in 0..2 {
            let mask = cursor.vocabulary_mask(&vocabulary, &[0xc3]).unwrap();
            assert!(mask.get(0) && !mask.get(1));
            assert_eq!(cursor.committed_bytes(), 1);
            assert_eq!(
                cursor.preview(&[0xc3, 0xa9, b'"']).unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
        }
        let _ = cursor.matcher.test_trigger_lexer_error();
        assert!(cursor.vocabulary_mask(&vocabulary, &[0xc3]).is_err());
        assert!(cursor.vocabulary_mask(&vocabulary, &[0xc3]).unwrap().get(0));
    }

    #[test]
    fn json_byte_cursor_replacement_probes_reuse_the_schema_and_preserve_the_old_prefix() {
        let mut cursor = object_cursor(64);
        cursor.commit(br#"{"n":1"#).unwrap();
        assert_eq!(
            cursor.preview_root(br#"{"n":2}"#).unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        assert_eq!(cursor.committed_bytes(), 6);
        assert!(cursor.replace_prefix(br#"{"n":3}"#).is_err());
        assert_eq!(
            cursor.preview(b"}").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        cursor.replace_prefix(br#"{"n":2}"#).unwrap();
        assert_eq!(
            cursor.preview(b"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
    }

    #[test]
    fn json_byte_cursor_trials_restore_valid_rejected_and_complete_states() {
        let mut cursor = object_cursor(128);
        cursor.commit(br#"{"n":"#).unwrap();
        for _ in 0..3 {
            assert_eq!(
                cursor.preview(b"1}").unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
            assert_eq!(
                cursor.preview(b"3}").unwrap(),
                GrammarCandidate::Rejected { byte_offset: 5 }
            );
            assert_eq!(
                cursor.preview(b"1").unwrap(),
                GrammarCandidate::Viable { complete: false }
            );
            assert_eq!(
                cursor.preview(b"2}").unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
            assert_eq!(cursor.committed_bytes(), 5);
        }
        cursor.commit(b"1}").unwrap();
        assert_eq!(
            cursor.preview(b"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        assert!(matches!(
            cursor.preview(b"x").unwrap(),
            GrammarCandidate::Rejected { byte_offset: 7 }
        ));
        assert!(
            cursor
                .commit(b"x")
                .unwrap_err()
                .to_string()
                .contains("offset 7")
        );
        assert_eq!(cursor.committed_bytes(), 7);
        cursor.reset().unwrap();
        cursor.commit(br#"{"n":2}"#).unwrap();
        assert_eq!(
            cursor.preview(b"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
    }

    #[test]
    fn json_byte_cursor_rejected_commit_and_budget_errors_leave_prefix_intact() {
        let mut cursor = object_cursor(7);
        cursor.commit(b"{").unwrap();
        assert!(
            cursor
                .commit(br#""bad":"#)
                .unwrap_err()
                .to_string()
                .contains("offset")
        );
        assert_eq!(cursor.committed_bytes(), 1);
        assert!(
            cursor
                .preview(b"1234567")
                .unwrap_err()
                .to_string()
                .contains("7-byte")
        );
        assert_eq!(cursor.committed_bytes(), 1);
        assert_eq!(
            cursor.preview(br#""n":1}"#).unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        cursor.commit(br#""n":1}"#).unwrap();
        assert!(
            cursor
                .commit(b"x")
                .unwrap_err()
                .to_string()
                .contains("budget")
        );
        assert_eq!(
            cursor.preview(b"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        assert!(
            GrammarByteCursor::json_schema(&json!({}), 0)
                .err()
                .unwrap()
                .to_string()
                .contains("positive")
        );
        let error = GrammarByteCursor::json_schema(&json!({"type":"invalid-json-type"}), 32)
            .err()
            .expect("invalid schema type must be rejected");
        assert!(
            error.to_string().contains("compile JSON Schema"),
            "{error:#}"
        );
        assert!(error.chain().count() > 1);
    }

    #[test]
    fn json_byte_cursor_handles_split_utf8_and_rejects_invalid_byte_candidates() {
        let mut cursor = GrammarByteCursor::json_schema(&json!({"type":"string"}), 128).unwrap();
        cursor.commit(b"\"").unwrap();
        cursor.commit(&[0xe7]).unwrap();
        for _ in 0..2 {
            assert_eq!(
                cursor.preview(&[0xb5, 0x82, b'"']).unwrap(),
                GrammarCandidate::Viable { complete: true }
            );
            assert!(matches!(
                cursor.preview(&[0x20]).unwrap(),
                GrammarCandidate::Rejected { .. }
            ));
            assert_eq!(cursor.committed_bytes(), 2);
        }
        cursor.commit(&[0xb5, 0x82]).unwrap();
        assert_eq!(
            cursor.preview(b"\"").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
        assert_eq!(
            cursor.preview(&[0xff]).unwrap(),
            GrammarCandidate::Rejected { byte_offset: 4 }
        );
        cursor.commit(b"\"").unwrap();
        assert_eq!(cursor.committed_bytes(), 5);
    }

    #[test]
    fn json_byte_cursor_backend_errors_recover_without_losing_committed_bytes() {
        let mut cursor = object_cursor(128);
        cursor.commit(br#"{"n":"#).unwrap();
        let _ = cursor.matcher.test_trigger_lexer_error();
        let error = cursor.preview(b"1}").unwrap_err();
        assert!(format!("{error:#}").contains("grammar"), "{error:#}");
        assert_eq!(cursor.committed_bytes(), 5);
        assert_eq!(
            cursor.preview(b"2}").unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
    }

    #[test]
    fn json_byte_cursor_unrecoverable_state_retains_causes_until_explicit_reset() {
        let mut cursor = object_cursor(128);
        cursor.commit(b"{").unwrap();
        cursor.committed.push(u32::from(b'x'));
        let _ = cursor.matcher.test_trigger_lexer_error();
        let error = cursor.preview(b"").unwrap_err();
        assert!(format!("{error:#}").contains("recovery"), "{error:#}");
        assert!(error.chain().count() > 1);
        assert!(cursor.preview(b"").unwrap_err().is::<CursorFailure>());
        cursor.reset().unwrap();
        assert_eq!(
            cursor.preview(br#"{"n":1}"#).unwrap(),
            GrammarCandidate::Viable { complete: true }
        );
    }
}
