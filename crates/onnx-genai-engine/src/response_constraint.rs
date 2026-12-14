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
use onnx_genai_model_io::Tokenizer;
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

/// Implementation search limits are distinct from the final output language.
/// The optional workspace override is the existing decoded-text resource policy;
/// no new public request cap or unbounded search mode is introduced.
#[derive(Clone, Copy, Debug)]
enum FrontierResource {
    States,
    Transitions,
    RetainedBytes,
    ByteWork,
}
impl std::fmt::Display for FrontierResource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::States => "states",
            Self::Transitions => "transitions",
            Self::RetainedBytes => "retained bytes",
            Self::ByteWork => "byte-work units",
        })
    }
}
#[derive(Debug, thiserror::Error)]
#[error(
    "{stage} continuation search needs {requested} {resource} with an allowance of {limit} {resource}; increase GenerateOptions::max_decoder_workspace_bytes with matching Host/process headroom and retry the same grammar; no language rejection was established"
)]
pub(crate) struct FrontierResourceExceeded {
    stage: &'static str,
    resource: FrontierResource,
    requested: usize,
    limit: usize,
}
#[derive(Clone, Copy)]
struct FrontierLimits {
    states: usize,
    transitions: usize,
    retained_bytes: usize,
    byte_work: usize,
}
impl FrontierLimits {
    fn new(output_bytes: usize, workspace: Option<usize>) -> anyhow::Result<Self> {
        // Preserve the historical finite default. An explicit decoder workspace
        // changes resource allowance, never the accepted grammar or output cap.
        let default_bytes = output_bytes.saturating_mul(4).clamp(4096, 16 * 1024 * 1024);
        let retained_bytes = workspace.unwrap_or(default_bytes);
        ensure!(
            retained_bytes > 0,
            "max_decoder_workspace_bytes must be positive for decoded continuation search; omit it for the finite default or supply a nonzero workspace allowance"
        );
        // Work/state ceilings scale together with explicit retained workspace.
        // Below-default workspaces keep the old ceilings and are refused by the
        // earlier byte limit, rather than changing a language decision.
        let scale = retained_bytes.div_ceil(default_bytes).max(1);
        let scaled = |base: usize| {
            base.checked_mul(scale)
            .ok_or(fancy_regex::budget::BudgetError::SizeOverflow)
            .context("decoded continuation workspace implies an unrepresentable finite search allowance; reduce max_decoder_workspace_bytes")
        };
        Ok(Self {
            states: scaled(4096)?,
            transitions: scaled(262144)?,
            retained_bytes,
            byte_work: scaled(256 * 1024 * 1024)?,
        })
    }
    fn require(
        &self,
        resource: FrontierResource,
        requested: usize,
        stage: &'static str,
    ) -> anyhow::Result<()> {
        let limit = match resource {
            FrontierResource::States => self.states,
            FrontierResource::Transitions => self.transitions,
            FrontierResource::RetainedBytes => self.retained_bytes,
            FrontierResource::ByteWork => self.byte_work,
        };
        if requested > limit {
            return Err(FrontierResourceExceeded {
                stage,
                resource,
                requested,
                limit,
            }
            .into());
        }
        Ok(())
    }
}

// Only the arena owns each retained mutable payload. Predecessor indices
// reconstruct a real token witness without cloning full histories per state.
struct ContextualProductRow {
    remaining: usize,
    output: Vec<u8>,
    stream: ByteStreamState,
    predecessor: Option<(usize, TokenId)>,
    _payload: crate::ProcessorExternalAdmission,
}
struct ContextualEffectRow {
    terminal: bool,
    output: Vec<u8>,
    stream: ByteStreamState,
    allowed: bool,
    _payload: crate::ProcessorExternalAdmission,
}

impl crate::contextual_search::RetainedRow for ContextualProductRow {
    fn retained_payload_bytes(&self) -> u64 {
        self._payload.bytes()
    }
}
impl crate::contextual_search::RetainedRow for ContextualEffectRow {
    fn retained_payload_bytes(&self) -> u64 {
        self._payload.bytes()
    }
}

struct ContextualSearch<'a> {
    scope: &'a crate::ProcessorAllocationScope,
    budget: &'a Arc<fancy_regex::budget::ExecutionBudget>,
}

enum Codec {
    Bytes(Arc<ByteStreamContract>),
    Canonical(Box<Tokenizer>),
    Contextual(Arc<crate::publication_decoder::PreparedPublicationDecoder>),
}

/// The Box is actual mutable descriptor backing, separately admitted from its
/// immutable TokenIds/Utf8Text payload owners. Field order drops backing before
/// its permit. Arc headers and the pre-existing preservation seed are not a
/// claim of complete metadata/RSS governance.
struct OwnedCanonicalDecoder {
    decoder: Box<TokenTextDecoder>,
    _descriptor: crate::ProcessorExternalAdmission,
}
impl OwnedCanonicalDecoder {
    fn layout() -> std::alloc::Layout {
        std::alloc::Layout::new::<TokenTextDecoder>()
    }
    fn require_scope(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<()> {
        ensure!(
            self.decoder.allocation_scope()?.same_scope(scope),
            "canonical response decoder descriptor belongs to another request allocation scope; reset its history before preparing this request"
        );
        Ok(())
    }
    fn construct(
        scope: &crate::ProcessorAllocationScope,
        build: impl FnOnce() -> anyhow::Result<TokenTextDecoder>,
    ) -> anyhow::Result<Self> {
        // SAFETY: allocate_with supplies the concrete, nonzero descriptor layout;
        // this allocator returns unique global storage compatible with Box drop.
        let allocate = |layout| unsafe { std::alloc::alloc(layout) };
        unsafe { Self::allocate_with(scope, build, allocate) }
    }
    /// # Safety
    /// `allocate` returns null or unique global-allocator storage for exactly the
    /// supplied nonzero Layout, including its alignment and Box deallocation.
    unsafe fn allocate_with(
        scope: &crate::ProcessorAllocationScope,
        build: impl FnOnce() -> anyhow::Result<TokenTextDecoder>,
        allocate: impl FnOnce(std::alloc::Layout) -> *mut u8,
    ) -> anyhow::Result<Self> {
        let layout = Self::layout();
        ensure!(
            layout.size() > 0,
            "canonical decoder descriptor unexpectedly has zero layout; repair its allocation owner"
        );
        let bytes = u64::try_from(layout.size())?;
        let descriptor = scope.reserve_external(bytes, crate::ProcessorAllocationRole::Scratch)
            .context("admit the actual canonical response decoder descriptor before allocation; release retained snapshots or increase Host headroom")?;
        let state = build()?;
        let pointer = allocate(layout).cast::<TokenTextDecoder>();
        if pointer.is_null() {
            return Err(onnx_runtime_memory_api::MemoryError::AllocationFailed {
                tier: "host", requested: bytes,
                reason: "global allocator refused the canonical response decoder descriptor; release retained snapshots or increase Host/process headroom".into(),
            }.into());
        }
        // SAFETY: the allocator contract provides uniquely owned aligned storage
        // of the exact global layout. Initialize once, then transfer its sole
        // ownership to Box, which drops the state and deallocates before permit.
        let decoder = unsafe {
            pointer.write(state);
            Box::from_raw(pointer)
        };
        Ok(Self {
            decoder,
            _descriptor: descriptor,
        })
    }
    fn try_clone(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<Self> {
        // Never charge the old authority before rejecting a foreign caller.
        self.require_scope(scope)?;
        Self::construct(scope, || self.decoder.try_clone())
    }
}

struct CanonicalDecoderSlot {
    preserved: Arc<std::collections::BTreeSet<u32>>,
    live: Option<OwnedCanonicalDecoder>,
}
impl CanonicalDecoderSlot {
    fn unbound(preserved: &std::collections::BTreeSet<u32>) -> Self {
        // Same preservation metadata seed as before; no Box or descriptor grant
        // is created until a real request execution supplies its actual scope.
        Self {
            preserved: Arc::new(preserved.clone()),
            live: None,
        }
    }
    fn bind(
        &mut self,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<&mut TokenTextDecoder> {
        if let Some(live) = &self.live {
            live.require_scope(scope)?;
        }
        if self.live.is_none() {
            let preserved = self.preserved.clone();
            let live = OwnedCanonicalDecoder::construct(scope, || {
                Ok(TokenTextDecoder::from_preserved_owner(preserved, scope))
            })?;
            self.live = Some(live);
        }
        let live = self.live.as_mut().context("canonical descriptor allocation did not install its owned state; retry this request with a fresh grammar")?;
        live.decoder.bind_allocation_scope(scope)?;
        Ok(live.decoder.as_mut())
    }
    fn try_clone(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<Self> {
        let live = self
            .live
            .as_ref()
            .map(|live| live.try_clone(scope))
            .transpose()?;
        Ok(Self {
            preserved: self.preserved.clone(),
            live,
        })
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "keep funded contextual state inline instead of adding an unaccounted Box allocation or another owner"
)]
enum DecoderState {
    Bytes(ByteStreamState),
    Canonical(CanonicalDecoderSlot),
    Contextual(crate::contextual_decoder::ContextualTextState),
}

impl Codec {
    fn new_state(
        &self,
        preserved: &std::collections::BTreeSet<u32>,
    ) -> anyhow::Result<DecoderState> {
        Ok(match self {
            Self::Bytes(contract) => DecoderState::Bytes(contract.new_state()),
            Self::Canonical(_) => DecoderState::Canonical(CanonicalDecoderSlot::unbound(preserved)),
            Self::Contextual(prepared) => DecoderState::Contextual(prepared.contextual_state()?),
        })
    }
}

impl DecoderState {
    fn try_clone(&self, scope: &crate::ProcessorAllocationScope) -> anyhow::Result<Self> {
        match self {
            Self::Bytes(state) => Ok(Self::Bytes(state.clone())),
            Self::Canonical(state) => state.try_clone(scope).map(Self::Canonical),
            Self::Contextual(state) => state.try_clone().map(Self::Contextual),
        }
    }

    fn is_identity(&self) -> bool {
        matches!(self, Self::Bytes(state) if state.is_identity())
    }
}

#[derive(Clone, Copy)]
enum Normalization {
    ProtocolOnly,
    CanonicalXml,
    Json,
    Literal,
}
impl Normalization {
    fn parse(self, text: &str) -> anyhow::Result<LogicalPrefix> {
        match self {
            Self::CanonicalXml => Ok(LogicalPrefix::CanonicalXml(text.to_owned())),
            Self::Json => JsonPrefix::parse(text).map(LogicalPrefix::Json),
            Self::Literal | Self::ProtocolOnly => Ok(LogicalPrefix::Literal(text.to_owned())),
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
        replacement: Option<crate::processor_memory::PendingProcessorArray<TokenId>>,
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
            self.storage = Some(replacement.publish());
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
    replacement: Option<crate::processor_memory::PendingProcessorArray<TokenId>>,
}

#[derive(Default)]
struct ContextualWitness {
    tokens: Option<crate::ProcessorArray<TokenId>>,
}
impl std::ops::Deref for ContextualWitness {
    type Target = [TokenId];
    fn deref(&self) -> &[TokenId] {
        self.tokens.as_ref().map_or(&[], |tokens| tokens.as_slice())
    }
}
impl ContextualWitness {
    fn set(
        &mut self,
        tokens: &[TokenId],
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        // Publish a fresh real caller-owned numeric array; a hint from another
        // request may be read but its authority is never used for this growth.
        let mut next =
            scope.allocate::<TokenId>(tokens.len(), crate::ProcessorAllocationRole::History)?;
        next.as_mut_slice().copy_from_slice(tokens);
        self.tokens = Some(next);
        Ok(())
    }
}

struct State {
    projection: TextProjection,
    decoder: DecoderState,
    json: GrammarByteCursor,
    history: ContentTokenHistory,
    raw: String,
    normalized: LogicalPrefix,
    ended: bool,
    // A search ordering hint only: every reuse is fully decoded and checked
    // against this candidate, its real remaining budget and the grammar.
    contextual_witness: ContextualWitness,
}

/// Token endings, preserved specials and the prepared decoded vocabulary are
/// one resolved set of facts. Raw grammar cannot also carry decoded transforms.
pub(crate) enum ConstraintTokens {
    Raw(ByteStreamContract),
    Decoded {
        preparation: Option<Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
        max_tokens: usize,
        search_workspace: Option<usize>,
        vocabulary: Option<crate::pipeline::token_policy::SelectionVocabulary>,
        endings: Vec<TokenId>,
        preserved: std::collections::BTreeSet<u32>,
    },
}
impl ConstraintTokens {
    pub(crate) fn decoded(
        endings: Vec<TokenId>,
        preserved: &std::collections::BTreeSet<u32>,
        preparation: Option<Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
        max_tokens: usize,
    ) -> Self {
        Self::Decoded {
            preparation,
            max_tokens,
            search_workspace: None,
            vocabulary: None,
            endings,
            preserved: preserved.clone(),
        }
    }
    pub(crate) fn with_sampling_vocabulary(
        mut self,
        authority: crate::pipeline::token_policy::SelectionVocabulary,
    ) -> anyhow::Result<Self> {
        let Self::Decoded { vocabulary, .. } = &mut self else {
            anyhow::bail!(
                "raw constraint vocabulary is owned by its resolved byte catalogue; do not attach a separate decoded domain"
            );
        };
        *vocabulary = Some(authority);
        Ok(self)
    }
    pub(crate) fn with_search_workspace(
        mut self,
        workspace: Option<usize>,
    ) -> anyhow::Result<Self> {
        let Self::Decoded {
            search_workspace, ..
        } = &mut self
        else {
            anyhow::bail!(
                "raw token grammars cannot attach a decoded continuation workspace; prepare the declared decoded-token product instead"
            );
        };
        *search_workspace = workspace;
        Ok(self)
    }
}

pub(crate) struct ContentConstraint {
    identity: Arc<crate::constraint_workspace::ConstraintOwnerIdentity>,
    normalization: Normalization,
    projection_kind: ProjectionKind,
    prefix: String,
    max_bytes: usize,
    max_tokens: Option<usize>,
    frontier_limits: FrontierLimits,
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
    /// Free final text still has canonical framing and real argument schemas.
    /// Preview validates those semantics without cloning all visible text into
    /// a second grammar string for every sampled vocabulary candidate.
    pub(crate) fn channel_protocol(
        tokenizer: &Tokenizer,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        Self::new(
            tokenizer,
            GrammarByteCursor::regex("(?s:.*)", max_bytes)?,
            Normalization::ProtocolOnly,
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
    /// Consume a branch view from the actual Engine-prepared grammar catalog.
    /// This path never recompiles source or creates a second parser factory.
    pub(crate) fn prepared_catalog(
        tokenizer: &Tokenizer,
        cursor: GrammarByteCursor,
        spelling: crate::config::GrammarSpelling,
        projection_kind: ProjectionKind,
        prefix: &str,
        max_bytes: usize,
        tokens: ConstraintTokens,
    ) -> anyhow::Result<Self> {
        let normalization = match spelling {
            crate::config::GrammarSpelling::Literal => Normalization::Literal,
            crate::config::GrammarSpelling::CanonicalXml => Normalization::CanonicalXml,
        };
        Self::new(
            tokenizer,
            cursor,
            normalization,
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
        let (raw, decoded, max_tokens, search_workspace, authority, endings, preserved) =
            match tokens {
                ConstraintTokens::Raw(contract) => {
                    let authority = contract.sampled_vocabulary.map_or_else(
                        || {
                            crate::pipeline::token_policy::SelectionVocabulary::for_tokenizer(
                                tokenizer,
                            )
                        },
                        Ok,
                    )?;
                    (
                        Some(contract),
                        None,
                        None,
                        None,
                        Some(authority),
                        Vec::new(),
                        Default::default(),
                    )
                }
                ConstraintTokens::Decoded {
                    preparation,
                    max_tokens,
                    search_workspace,
                    vocabulary,
                    endings,
                    preserved,
                } => (
                    None,
                    preparation,
                    Some(max_tokens),
                    search_workspace,
                    vocabulary,
                    endings,
                    preserved,
                ),
            };
        let authority = authority.map_or_else(
            || crate::pipeline::token_policy::SelectionVocabulary::for_tokenizer(tokenizer),
            Ok,
        )?;
        authority.validate_tokenizer(tokenizer)?;
        let output_width = authority.preparation_width();
        let vocabulary = tokenizer
            .token_id_inventory()
            .ids()
            .iter()
            .copied()
            .filter(|id| (*id as usize) < output_width)
            .collect::<HashSet<_>>();
        let codec = if let Some(plan) = decoded.as_ref().and_then(|prepared| prepared.contextual())
        {
            ensure!(
                max_tokens.is_some_and(|n| n > 0 && n <= plan.limits().generation_tokens),
                "contextual grammar needs the same finite generation token budget as its publication plan; prepare the actual request before constraining it"
            );
            Codec::Contextual(
                decoded
                    .as_ref()
                    .context("contextual plan lost its preparation authority")?
                    .clone(),
            )
        } else {
            let contract = match raw {
                Some(contract) => Some(Arc::new(contract)),
                None => match decoded.as_ref().and_then(|prepared| prepared.contract()) {
                    Some(contract) => Some(contract.clone()),
                    None => ByteStreamContract::resolve_output_shared(tokenizer, &preserved)?,
                },
            };
            match contract {
                Some(contract) => Codec::Bytes(contract),
                None => Codec::Canonical(Box::new(tokenizer.clone())),
            }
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
                Some(GrammarTokenVocabulary::new(
                    &contract.pieces.dense_bytes(output_width)?,
                )?)
            }
            _ => None,
        };
        let decoder = codec.new_state(&preserved)?;
        Ok(Self {
            identity: Arc::new(crate::constraint_workspace::ConstraintOwnerIdentity),
            normalization,
            projection_kind,
            prefix: prefix.into(),
            max_bytes,
            max_tokens,
            frontier_limits: FrontierLimits::new(max_bytes, search_workspace)?,
            endings: endings
                .into_iter()
                .filter(|id| (*id as usize) < output_width)
                .collect(),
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
                contextual_witness: ContextualWitness::default(),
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
        let physical_limit = if let Codec::Contextual(prepared) = &self.codec {
            let plan = prepared
                .contextual()
                .context("contextual history preparation lost its plan")?;
            plan.require_history_capacity(required)?;
            plan.limits().history_tokens
        } else {
            usize::MAX
        };
        let replacement = if required > state.history.capacity() {
            let capacity = required
                .checked_next_power_of_two()
                .unwrap_or(required)
                .min(physical_limit);
            Some(crate::processor_memory::PendingProcessorArray::new(scope.allocate(capacity, crate::ProcessorAllocationRole::History).context("admit response content committed token history before decoder/parser mutation; release Host headroom or shorten generation")?))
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
        match &mut state.decoder {
            // Same capacity-retaining principle as ContentTokenHistory::clear:
            // replay must retain this live entity, not replace its funded IDs.
            DecoderState::Contextual(decoder) => decoder.reset(),
            _ => state.decoder = self.codec.new_state(&self.preserved)?,
        }
        state.history.clear();
        state.raw = state.projection.content(false)?;
        state.normalized = self.normalization.parse(&state.raw)?;
        state.json.reset()?;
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
        if matches!(normalization, Normalization::ProtocolOnly) {
            // TextView was created through the canonical parser preview, which
            // already checked channel order and every active argument root.
            return Ok(true);
        }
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

    fn inspect(
        &self,
        state: &mut State,
        id: TokenId,
        scope: &crate::ProcessorAllocationScope,
        budget: Option<&Arc<fancy_regex::budget::ExecutionBudget>>,
    ) -> anyhow::Result<bool> {
        if !self.vocabulary.contains(&id) || state.ended {
            return Ok(false);
        }
        if let Codec::Contextual(prepared) = &self.codec {
            return self.contextual_can_continue(
                state,
                id,
                prepared,
                scope,
                budget.context(
                    "contextual candidate preview is missing its actual mask work authority",
                )?,
            );
        }
        let terminal = self.endings.contains(&id);
        let mut fork = state.decoder.try_clone(scope)?;
        let bytes = self.decode(&mut fork, id, terminal, true, scope)?;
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
        let limits = self.frontier_limits;
        limits.require(
            FrontierResource::RetainedBytes,
            bytes
                .len()
                .saturating_add(decoder.storage_bytes())
                .saturating_add(std::mem::size_of::<(Vec<u8>, ByteStreamState)>()),
            "literal Replace initial state",
        )?;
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
        limits.require(
            FrontierResource::ByteWork,
            catalogue_work,
            "literal vocabulary catalogue",
        )?;
        let mut pieces = HashSet::new();
        ids.retain(|id| {
            pieces.insert((
                contract.kinds[*id as usize],
                contract.pieces[*id as usize].as_slice(),
                self.endings.contains(id),
            ))
        });
        let mut queue = VecDeque::from([(bytes, decoder)]);
        #[expect(
            clippy::mutable_key_type,
            reason = "ByteStreamState Eq/Hash use immutable semantic fields and stable Arc specification identity; profile OnceLock and funding are excluded and covered by the semantic-key invariant test"
        )]
        let mut visited = HashSet::new();
        let mut memory = 0usize;
        let mut work = 0usize;
        let mut byte_work = 0usize;
        let mut transform_work = crate::byte_stream::StreamWork::new(limits.byte_work);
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
            #[expect(
                clippy::mutable_key_type,
                reason = "ByteStreamState Eq/Hash use immutable semantic fields and stable Arc specification identity; profile OnceLock and funding are excluded and covered by the semantic-key invariant test"
            )]
            let mut effects = HashSet::new();
            let mut effect_memory = 0usize;
            for &id in &ids {
                work = work
                    .checked_add(1)
                    .context("literal decoder viability work overflow")?;
                limits.require(FrontierResource::Transitions, work, "literal Replace")?;
                let piece = contract
                    .pieces
                    .get(id as usize)
                    .context("literal continuation token is absent from byte vocabulary")?;
                if piece.is_empty() && !self.endings.contains(&id) && !contract.has_token_events() {
                    continue;
                }
                byte_work = byte_work
                    .checked_add(piece.len())
                    .and_then(|n| n.checked_add(decoder.storage_bytes()))
                    .and_then(|n| n.checked_add(output.len()))
                    .context("literal decoder byte-work overflow")?;
                limits.require(FrontierResource::ByteWork, byte_work, "literal Replace")?;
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
                limits.require(
                    FrontierResource::RetainedBytes,
                    memory.saturating_add(effect_memory),
                    "literal Replace effects",
                )?;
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
                limits.require(
                    FrontierResource::States,
                    visited.len().saturating_add(1),
                    "literal Replace",
                )?;
                limits.require(FrontierResource::RetainedBytes, memory, "literal Replace")?;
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
        let limits = self.frontier_limits;
        limits.require(
            FrontierResource::RetainedBytes,
            bytes
                .len()
                .saturating_add(decoder.storage_bytes())
                .saturating_add(std::mem::size_of::<(Vec<u8>, ByteStreamState)>()),
            "trailing Strip initial state",
        )?;
        let mut transform_work = crate::byte_stream::StreamWork::new(limits.byte_work);
        let mut transitions = 0usize;
        let mut memory = 0usize;
        #[expect(
            clippy::mutable_key_type,
            reason = "ByteStreamState Eq/Hash use immutable semantic fields and stable Arc specification identity; profile OnceLock and funding are excluded and covered by the semantic-key invariant test"
        )]
        let mut visited = HashSet::new();
        let mut queue = VecDeque::from([(bytes, decoder)]);
        while let Some((bytes, decoder)) = queue.pop_front() {
            let mut terminal = bytes.clone();
            terminal.extend(
                decoder
                    .clone()
                    .finish_with_work(self.max_bytes, &mut transform_work)?,
            );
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
                transitions = transitions.saturating_add(1);
                limits.require(FrontierResource::Transitions, transitions, "trailing Strip")?;
                let mut next = decoder.clone();
                let mut output = bytes.clone();
                output.extend_from_slice(&next.step_with_work(
                    &continuation,
                    crate::byte_stream::BytePieceKind::Text,
                    self.max_bytes,
                    &mut transform_work,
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
                limits.require(
                    FrontierResource::States,
                    visited.len().saturating_add(1),
                    "trailing Strip",
                )?;
                limits.require(FrontierResource::RetainedBytes, memory, "trailing Strip")?;
                visited.insert(key.clone());
                queue.push_back(key);
            }
        }
        Ok(false)
    }

    fn contextual_stream_prefix(
        contract: &ByteStreamContract,
        history: &[TokenId],
        limit: usize,
        budget: &Arc<fancy_regex::budget::ExecutionBudget>,
    ) -> anyhow::Result<(Vec<u8>, ByteStreamState)> {
        let mut stream = contract.new_state();
        let mut output = Vec::new();
        let mut work =
            crate::byte_stream::StreamWork::with_matcher_budget(256 * 1024 * 1024, budget.clone());
        for &id in history {
            let piece = contract
                .pieces
                .get(id as usize)
                .context("contextual prefix ID absent from actual vocabulary")?;
            let kind = *contract
                .kinds
                .get(id as usize)
                .context("contextual prefix has no actual byte kind")?;
            output.extend_from_slice(&stream.step_with_work(
                piece,
                kind,
                limit.saturating_sub(output.len()),
                &mut work,
            )?);
        }
        Ok((output, stream))
    }
    fn contextual_inspect_text(
        &self,
        state: &mut State,
        bytes: &[u8],
        terminal: bool,
    ) -> anyhow::Result<bool> {
        Self::admit_preview(state.projection.with_preview(bytes, terminal, |view| {
            Self::inspect_grammar(
                view,
                &mut state.json,
                &state.raw,
                state.normalized.canonical(),
                terminal,
                self.normalization,
            )
        }))
    }
    /// Product of the structurally resolved decoder state, emitted grammar
    /// prefix and the exact remaining-token clock. Spent assertion-free NFA
    /// context is canonically rebased, so equivalent vocabulary transitions
    /// coalesce without erasing anchors, capture priority or zero-width state.
    fn contextual_effect_hash(
        clock: usize,
        output: &[u8],
        stream: &ByteStreamState,
        budget: &fancy_regex::budget::ExecutionBudget,
    ) -> anyhow::Result<u64> {
        use std::hash::{Hash, Hasher};
        Self::contextual_effect_compare_work(output, stream, budget)?;
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        clock.hash(&mut hash);
        output.hash(&mut hash);
        stream.hash(&mut hash);
        Ok(hash.finish())
    }
    fn contextual_effect_compare_work(
        output: &[u8],
        stream: &ByteStreamState,
        budget: &fancy_regex::budget::ExecutionBudget,
    ) -> anyhow::Result<()> {
        let bytes = output
            .len()
            .checked_add(stream.storage_bytes())
            .and_then(|n| n.checked_add(std::mem::size_of::<usize>()))
            .context("contextual semantic-key inspection work overflows")?;
        budget.charge_work(u64::try_from(bytes)?)?;
        Ok(())
    }
    fn contextual_retained_payload(
        output: &Vec<u8>,
        stream: &ByteStreamState,
    ) -> anyhow::Result<usize> {
        output
            .capacity()
            .checked_add(stream.unique_storage_bytes()?)
            .context("contextual retained mutable payload size overflows")
    }

    fn contextual_product(
        &self,
        state: &mut State,
        id: TokenId,
        prepared: &Arc<crate::publication_decoder::PreparedPublicationDecoder>,
        contract: &ByteStreamContract,
        maximum: usize,
        search: ContextualSearch<'_>,
    ) -> anyhow::Result<bool> {
        let ContextualSearch { scope, budget } = search;
        use crate::contextual_search::OwnedIndexArena;
        let plan = prepared
            .contextual()
            .context("contextual product lost its canonical plan")?;
        let logical_maximum = maximum;
        let maximum = maximum.min(plan.limits().history_tokens);
        let base = state
            .history
            .len()
            .checked_add(1)
            .context("contextual base history size overflows")?;
        plan.require_history_capacity(base)?;
        let _workspace = plan.reserve_without_token_history(scope)?;
        let mut history =
            scope.allocate::<TokenId>(maximum, crate::ProcessorAllocationRole::History)?;
        ensure!(
            base <= maximum,
            "contextual product base exceeds actual max_new_tokens; synchronize the real generation history before masking"
        );
        history.as_mut_slice()[..state.history.len()].copy_from_slice(&state.history);
        history.as_mut_slice()[base - 1] = id;
        let witness_len = state.contextual_witness.len();
        let witness_valid = witness_len > 0 && witness_len <= maximum - base;
        let witness_terminal = witness_valid
            && (base + witness_len == logical_maximum
                || state
                    .contextual_witness
                    .last()
                    .is_some_and(|id| self.endings.contains(id)));
        if witness_valid {
            budget.charge_work(u64::try_from(
                witness_len
                    .checked_mul(size_of::<TokenId>())
                    .context("contextual witness copy work overflows")?,
            )?)?;
            history.as_mut_slice()[base..base + witness_len]
                .copy_from_slice(&state.contextual_witness);
        }
        let mut terminal_accept = |ids: &[TokenId]| -> anyhow::Result<bool> {
            Self::admit_preview(
                plan.decode(ids, budget)
                    .and_then(|text| self.contextual_inspect_text(state, text.as_bytes(), true)),
            )
        };
        if self.endings.contains(&id) || base == logical_maximum {
            return terminal_accept(&history.as_slice()[..base]);
        }
        // A retained hint is revalidated at its genuine token/EOS boundary.
        if witness_terminal && terminal_accept(&history.as_slice()[..base + witness_len])? {
            return Ok(true);
        }
        let (output, stream) = Self::contextual_stream_prefix(
            contract,
            &history.as_slice()[..base],
            self.max_bytes,
            budget,
        )?;
        if !self.contextual_inspect_text(state, &output, false)? {
            return Ok(false);
        }
        if base == maximum {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        let mut truncated = false;
        let mut arena = OwnedIndexArena::<ContextualProductRow>::new(scope, 64 * 1024 * 1024);
        let root_hash = Self::contextual_effect_hash(maximum - base, &output, &stream, budget)?;
        let root_bytes = Self::contextual_retained_payload(&output, &stream)?;
        let root_owner = scope.reserve_external(
            u64::try_from(root_bytes)?,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        arena.push_unique(
            root_hash,
            ContextualProductRow {
                remaining: maximum - base,
                output,
                stream,
                predecessor: None,
                _payload: root_owner,
            },
            budget,
        )?;
        let mut path =
            scope.allocate::<TokenId>(maximum, crate::ProcessorAllocationRole::History)?;
        let mut work =
            crate::byte_stream::StreamWork::with_matcher_budget(256 * 1024 * 1024, budget.clone());
        let mut cursor = 0usize;
        while cursor < arena.len() {
            let mut ancestor = cursor;
            let mut path_len = 0usize;
            loop {
                budget.charge_work(1)?;
                let row = arena.get(ancestor).context(
                    "contextual search predecessor row disappeared; report an internal arena error",
                )?;
                let Some((parent, token)) = row.predecessor else {
                    break;
                };
                ensure!(
                    parent < ancestor && path_len < maximum - base,
                    "contextual search predecessor does not decrease or exceeds actual token clock; report an internal arena error"
                );
                path.as_mut_slice()[path_len] = token;
                path_len += 1;
                ancestor = parent;
            }
            let active = base
                .checked_add(path_len)
                .context("contextual reconstructed history size overflows")?;
            budget.charge_work(u64::try_from(
                path_len
                    .checked_mul(size_of::<TokenId>())
                    .context("contextual reconstructed history copy work overflows")?,
            )?)?;
            for offset in 0..path_len {
                history.as_mut_slice()[base + offset] = path[path_len - offset - 1];
            }
            let row_remaining = arena
                .get(cursor)
                .context("contextual BFS row disappeared")?
                .remaining;
            ensure!(
                active < maximum && row_remaining == maximum - active,
                "contextual arena clock disagrees with its real predecessor history; report an internal search error"
            );
            for &id in self.endings.iter().chain(
                self.vocabulary
                    .iter()
                    .filter(|id| !self.endings.contains(id)),
            ) {
                if !self.vocabulary.contains(&id) {
                    continue;
                }
                budget.charge_work(1)?;
                history.as_mut_slice()[active] = id;
                let terminal = self.endings.contains(&id) || active + 1 == logical_maximum;
                let row = arena
                    .get(cursor)
                    .context("contextual BFS source disappeared")?;
                let mut next = row.stream.clone();
                let mut emitted = Vec::new();
                emitted.try_reserve_exact(row.output.len()).context(
                    "allocate contextual transition output inside admitted mutable workspace",
                )?;
                emitted.extend_from_slice(&row.output);
                let Some(piece) = contract.pieces.get(id as usize) else {
                    continue;
                };
                match next.step_with_work(
                    piece,
                    contract.kinds[id as usize],
                    self.max_bytes.saturating_sub(emitted.len()),
                    &mut work,
                ) {
                    Ok(bytes) => emitted.extend_from_slice(&bytes),
                    Err(error) => {
                        if !Self::admit_preview(Err(error))? {
                            continue;
                        }
                        unreachable!()
                    }
                }
                if terminal {
                    if Self::admit_preview(
                        plan.decode(&history.as_slice()[..active + 1], budget)
                            .and_then(|text| {
                                self.contextual_inspect_text(state, text.as_bytes(), true)
                            }),
                    )? {
                        state
                            .contextual_witness
                            .set(&history.as_slice()[base..active + 1], scope)?;
                        return Ok(true);
                    }
                    continue;
                }
                if !self.contextual_inspect_text(state, &emitted, false)? {
                    continue;
                }
                if active + 1 == maximum {
                    truncated = true;
                    continue;
                }
                let remaining = maximum - active - 1;
                let hash = Self::contextual_effect_hash(remaining, &emitted, &next, budget)?;
                if arena
                    .find(
                        hash,
                        |row| {
                            Self::contextual_effect_compare_work(&row.output, &row.stream, budget)?;
                            Ok(row.remaining == remaining
                                && row.output == emitted
                                && row.stream == next)
                        },
                        budget,
                    )?
                    .is_some()
                {
                    continue;
                }
                let bytes = Self::contextual_retained_payload(&emitted, &next)?;
                // The independent transient workspace remains alive through
                // this transfer; the row owns the retained payload thereafter.
                let owner = scope.reserve_external(
                    u64::try_from(bytes)?,
                    crate::ProcessorAllocationRole::Scratch,
                )?;
                arena.push_unique(
                    hash,
                    ContextualProductRow {
                        remaining,
                        output: emitted,
                        stream: next,
                        predecessor: Some((cursor, id)),
                        _payload: owner,
                    },
                    budget,
                )?;
            }
            cursor += 1;
        }
        if truncated {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        Ok(false)
    }

    fn contextual_product_mask(
        &self,
        state: &mut State,
        preparation: &Arc<crate::publication_decoder::PreparedPublicationDecoder>,
        contract: &ByteStreamContract,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        search: ContextualSearch<'_>,
    ) -> anyhow::Result<()> {
        let ContextualSearch { scope, budget } = search;
        use crate::contextual_search::OwnedIndexArena;
        let maximum = self
            .max_tokens
            .context("contextual mask lost its actual token limit")?;
        let plan = preparation
            .contextual()
            .context("contextual mask lost its canonical plan")?;
        plan.require_history_capacity(
            state
                .history
                .len()
                .checked_add(1)
                .context("contextual candidate history size overflows")?,
        )?;
        let _workspace = plan.reserve_without_token_history(scope)?;
        let (base, decoder) =
            Self::contextual_stream_prefix(contract, &state.history, self.max_bytes, budget)?;
        let mut work =
            crate::byte_stream::StreamWork::with_matcher_budget(256 * 1024 * 1024, budget.clone());
        let mut cache = OwnedIndexArena::<ContextualEffectRow>::new(scope, 64 * 1024 * 1024);
        for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
            let id = candidate.token_id;
            if !self.vocabulary.contains(&id) || state.history.len() >= maximum {
                *target = false;
                continue;
            }
            let Some(piece) = contract.pieces.get(id as usize) else {
                *target = false;
                continue;
            };
            let mut next = decoder.clone();
            let mut output = Vec::new();
            output
                .try_reserve_exact(base.len())
                .context("allocate contextual effect output inside admitted mutable workspace")?;
            output.extend_from_slice(&base);
            match next.step_with_work(
                piece,
                contract.kinds[id as usize],
                self.max_bytes.saturating_sub(output.len()),
                &mut work,
            ) {
                Ok(bytes) => output.extend_from_slice(&bytes),
                Err(error) => {
                    *target = Self::admit_preview(Err(error))?;
                    continue;
                }
            }
            let terminal = self.endings.contains(&id) || state.history.len() + 1 == maximum;
            if !self.contextual_inspect_text(state, &output, false)? {
                *target = false;
                continue;
            }
            let hash = Self::contextual_effect_hash(usize::from(terminal), &output, &next, budget)?;
            if let Some(index) = cache.find(
                hash,
                |row| {
                    Self::contextual_effect_compare_work(&row.output, &row.stream, budget)?;
                    Ok(row.terminal == terminal && row.output == output && row.stream == next)
                },
                budget,
            )? {
                *target = cache
                    .get(index)
                    .context("contextual effect cache row disappeared")?
                    .allowed;
                continue;
            }
            *target = self.token_allowed(state, id, scope, Some(budget))?;
            let bytes = Self::contextual_retained_payload(&output, &next)?;
            let owner = scope.reserve_external(
                u64::try_from(bytes)?,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            cache.push_unique(
                hash,
                ContextualEffectRow {
                    terminal,
                    output,
                    stream: next,
                    allowed: *target,
                    _payload: owner,
                },
                budget,
            )?;
        }
        Ok(())
    }

    /// Exact finite-budget continuation oracle for a non-sequential decoder.
    /// A provisional end is not an actual end: only a declared ending token or
    /// the real generation token limit closes this history. Iterative deepening
    /// keeps live payload linear in the actual request budget and tries short
    /// witnesses first. Hitting work/capacity limits is an error, never a mask.
    fn contextual_can_continue(
        &self,
        state: &mut State,
        id: TokenId,
        prepared: &Arc<crate::publication_decoder::PreparedPublicationDecoder>,
        scope: &crate::ProcessorAllocationScope,
        budget: &Arc<fancy_regex::budget::ExecutionBudget>,
    ) -> anyhow::Result<bool> {
        let plan = prepared
            .contextual()
            .context("contextual grammar lost its compiled plan")?;
        if !self.vocabulary.contains(&id) || state.ended {
            return Ok(false);
        }
        let maximum = self.max_tokens.context("contextual grammar has no actual remaining-token budget; prepare its request before masking")?;
        if state.history.len() >= maximum {
            return Ok(false);
        }
        if let Some(contract) = prepared.contract() {
            return self.contextual_product(
                state,
                id,
                prepared,
                contract,
                maximum,
                ContextualSearch { scope, budget },
            );
        }
        let logical_maximum = maximum;
        let maximum = maximum.min(plan.limits().history_tokens);
        plan.require_history_capacity(
            state
                .history
                .len()
                .checked_add(1)
                .context("contextual continuation history size overflows")?,
        )?;
        let _workspace = plan.reserve_without_token_history(scope)?;
        let numeric = maximum
            .checked_mul(std::mem::size_of::<TokenId>())
            .context("contextual search numeric history allocation overflows")?;
        let _history_owner = scope.reserve_external(
            u64::try_from(numeric)?,
            crate::ProcessorAllocationRole::History,
        )?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(maximum)
            .context("reserve exact admitted contextual continuation history before search")?;
        ensure!(
            history.capacity() == maximum,
            "contextual search history capacity differs from its admitted numeric backing; report allocator/source mismatch"
        );
        history.extend_from_slice(&state.history);
        history.push(id);
        let base = history.len();
        let terminal = self.endings.contains(&id);
        let witness = state.contextual_witness.to_vec();
        let mut evaluate = |history: &[TokenId], terminal: bool| -> anyhow::Result<bool> {
            budget.charge_work(history.len() as u64)?;
            let text = if terminal {
                plan.decode(history, budget)?
            } else if let Some(contract) = prepared.contract() {
                // A structural byte/fusion proof yields only immutable output.
                // Rejection of that prefix rules out every continuation; an
                // accepted prefix never establishes terminal productivity.
                let mut stream = contract.new_state();
                let mut output = Vec::new();
                let mut work = crate::byte_stream::StreamWork::with_matcher_budget(
                    usize::try_from(plan.limits().work)?,
                    budget.clone(),
                );
                for &id in history {
                    let piece = contract
                        .pieces
                        .get(id as usize)
                        .context("oracle ID absent from actual byte vocabulary")?;
                    let kind = *contract
                        .kinds
                        .get(id as usize)
                        .context("oracle ID has no actual byte kind")?;
                    let bytes = stream.step_with_work(
                        piece,
                        kind,
                        self.max_bytes.saturating_sub(output.len()),
                        &mut work,
                    )?;
                    output.extend_from_slice(&bytes);
                }
                String::from_utf8(output)?
            } else {
                return Ok(true);
            };
            let State {
                projection,
                json,
                raw,
                normalized,
                ..
            } = state;
            Self::admit_preview(projection.with_preview(text.as_bytes(), terminal, |view| {
                Self::inspect_grammar(
                    view,
                    json,
                    raw,
                    normalized.canonical(),
                    terminal,
                    self.normalization,
                )
            }))
        };
        if terminal || base == logical_maximum {
            return Self::admit_preview(evaluate(&history, true));
        }
        if !Self::admit_preview(evaluate(&history, false))? {
            return Ok(false);
        }
        if !witness.is_empty() && witness.len() <= maximum - base {
            history.extend_from_slice(&witness);
            let true_end = history.last().is_some_and(|id| self.endings.contains(id))
                || history.len() == logical_maximum;
            if true_end && Self::admit_preview(evaluate(&history, true))? {
                return Ok(true);
            }
            history.truncate(base);
        }
        let mut vocabulary = self.vocabulary.iter().copied().collect::<Vec<_>>();
        vocabulary.sort_unstable_by_key(|id| (!self.endings.contains(id), *id));
        let endings = vocabulary
            .iter()
            .copied()
            .filter(|id| self.endings.contains(id))
            .collect::<Vec<_>>();
        if base == maximum {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        let remaining = maximum - base;
        let mut truncated = false;
        for depth_limit in 1..=remaining {
            budget.check_cancelled()?;
            let mut frames = vec![0usize];
            history.truncate(base);
            while let Some(next) = frames.last_mut() {
                budget.charge_work(1)?;
                let depth = history.len() - base;
                let last = depth + 1 == depth_limit;
                // Before the true maximum, the last search edge must itself
                // declare EOS. This is a search ordering theorem, not a token
                // spelling or model identity guess.
                let choices = if last && depth_limit < remaining {
                    &endings
                } else {
                    &vocabulary
                };
                if *next == choices.len() {
                    frames.pop();
                    if !frames.is_empty() {
                        history.pop();
                    }
                    continue;
                }
                let token = choices[*next];
                *next += 1;
                history.push(token);
                let end = self.endings.contains(&token) || history.len() == logical_maximum;
                if end {
                    if Self::admit_preview(evaluate(&history, true))? {
                        state.contextual_witness.set(&history[base..], scope)?;
                        return Ok(true);
                    }
                    history.pop();
                } else if last {
                    if history.len() == maximum
                        && maximum < logical_maximum
                        && Self::admit_preview(evaluate(&history, false))?
                    {
                        truncated = true;
                    }
                    history.pop();
                } else if Self::admit_preview(evaluate(&history, false))? {
                    frames.push(0);
                } else {
                    history.pop();
                }
            }
        }
        if truncated {
            plan.require_history_capacity(maximum.saturating_add(1))?;
        }
        Ok(false)
    }

    fn token_allowed(
        &self,
        state: &mut State,
        id: TokenId,
        scope: &crate::ProcessorAllocationScope,
        budget: Option<&Arc<fancy_regex::budget::ExecutionBudget>>,
    ) -> anyhow::Result<bool> {
        Self::admit_preview(
            self.inspect(state, id, scope, budget)
                .map_err(crate::decoded_text_control::classify),
        )
    }

    fn admit_preview(result: anyhow::Result<bool>) -> anyhow::Result<bool> {
        match result {
            Err(error) if crate::decoded_text_control::decoded_text_resource_limit(&error) => Err(error),
            Err(error)
                if error.is::<crate::channel_xml::InvalidChannelArguments>()
                    || matches!(error.downcast_ref::<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlError>(), Some(onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlError::Malformed(_)))
                    || error.is::<crate::strip_domain::UndefinedStripBoundary>()
                    || error.is::<std::str::Utf8Error>()
                    || error.is::<IncompleteResponseUtf8>()
                    || error.is::<MissingResponseField>()
                    || error.is::<ResponseBufferExceeded>()
                    || error.is::<GrammarByteBudgetExceeded>()
                    || error.is::<ByteStreamBufferExceeded>()
                    || error.is::<NonMonotonicText>()
                    || error.is::<InvalidJsonEscape>()
                    || error.is::<NonMonotonicProjection>()
                    || error.is::<crate::contextual_decoder::DecoderOutputExceeded>() =>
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
        let mut decoder = state.decoder.try_clone(prepared.allocation_scope())?;
        Self::admit_preview((|| {
            let pending = match (&self.codec, &mut decoder) {
                (Codec::Bytes(_), DecoderState::Bytes(state)) => state.finish(self.max_bytes)?,
                (Codec::Contextual(_), DecoderState::Contextual(state)) => {
                    state.finish()?.into_bytes()
                }
                (Codec::Canonical(tokenizer), DecoderState::Canonical(state)) => state
                    .bind(prepared.allocation_scope())?
                    .finish(tokenizer)?
                    .into_bytes(),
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
            projection.with_preview(&pending, true, |view| {
                Self::inspect_grammar(
                    view,
                    json,
                    raw,
                    normalized.canonical(),
                    true,
                    self.normalization,
                )
            })
        })())
    }

    fn decode(
        &self,
        decoder: &mut DecoderState,
        id: TokenId,
        terminal: bool,
        preview: bool,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Vec<u8>> {
        match (&self.codec, decoder) {
            (Codec::Contextual(_), DecoderState::Contextual(state)) => {
                let mut text = state.step(id)?;
                if terminal {
                    text.push_str(&state.finish()?);
                }
                Ok(text.into_bytes())
            }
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
                let state = state.bind(scope)?;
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

    fn advance(
        &self,
        state: &mut State,
        id: TokenId,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        state.history.ensure_append()?;
        let bytes = self.decode(
            &mut state.decoder,
            id,
            self.endings.contains(&id),
            false,
            scope,
        )?;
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
        let scope = prepared.allocation_scope().clone();
        // One actual mask operation, including history synchronization and all
        // distinct semantic candidate searches, consumes one work authority.
        // A vocabulary cannot multiply the total ceiling by creating a fresh
        // budget for each rejected candidate.
        let budget = match &self.codec {
            Codec::Contextual(preparation) => Some(
                preparation
                    .contextual()
                    .context("contextual mask lost its compiled plan")?
                    .operation_budget(crate::decoded_text_control::probe()),
            ),
            _ => None,
        };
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
                    self.token_allowed(&mut state, id, &scope, budget.as_ref())?,
                    "response content history token {id} at generated offset {} is rejected; supply history admitted by the same tokenizer, template and grammar",
                    state.history.len()
                );
                self.advance(&mut state, id, &scope)?;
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
                            self.token_allowed(&mut state, id, &scope, budget.as_ref())?
                        }
                    };
                }
                return Ok(());
            }
            if let Codec::Contextual(preparation) = &self.codec
                && let Some(contract) = preparation.contract()
            {
                return self.contextual_product_mask(
                    &mut state,
                    preparation,
                    contract,
                    candidates,
                    allowed,
                    ContextualSearch {
                        scope: &scope,
                        budget: budget
                            .as_ref()
                            .context("contextual mask has no actual work authority")?,
                    },
                );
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
                *target =
                    self.token_allowed(&mut state, candidate.token_id, &scope, budget.as_ref())?;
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
            Normalization::ProtocolOnly => "channel_protocol_constraint",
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
            ConstraintTokens::decoded(vec![3], &Default::default(), None, 16),
        )
        .unwrap()
    }

    #[test]
    fn declared_boundary_ids_and_empty_control_candidates_share_terminal_grammar_state() {
        // These normal/user-defined spellings are outside upstream's automatic
        // CONTROL spelling overrides. Their ordinary bytes remain real events.
        for kind in [1, 4] {
            for scheme in ["always", "first"] {
                let name = format!("{kind}-true-{scheme}");
                let root = tempfile::tempdir().unwrap();
                let path = root.path().join("boundary.data");
                std::fs::write(
                    &path,
                    std::fs::read(
                        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                            .join("../onnx-genai-model-io/tests/fixtures")
                            .join(format!("spm-boundary-{name}.gguf")),
                    )
                    .unwrap(),
                )
                .unwrap();
                let tokenizer = onnx_genai_model_io::TokenizerAsset {
                    path,
                    format: onnx_genai_metadata::TokenizerArtifactFormat::GgufVocabulary,
                }
                .load()
                .unwrap();
                drop(root);
                let candidates = [1, 2, 260, 274].map(|token_id| TokenCandidate {
                    token_id,
                    text: "",
                    is_eos: false,
                });
                let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
                for (target, endings, history, expected, eof_before, eof_after) in [
                    (
                        "h[boundary_end]",
                        vec![],
                        vec![260, 2],
                        [false, true, false, true],
                        false,
                        true,
                    ),
                    (
                        "h",
                        vec![2],
                        vec![260],
                        [false, true, false, true],
                        true,
                        true,
                    ),
                    (
                        "h[boundary_end]",
                        vec![2],
                        vec![260],
                        [false, false, false, true],
                        false,
                        false,
                    ),
                ] {
                    let constraint = ContentConstraint::text(
                        &tokenizer,
                        &crate::config::TextGrammar::Regex(regex_syntax::escape(target)),
                        ProjectionKind::Plain,
                        "",
                        256,
                        ConstraintTokens::decoded(endings, &Default::default(), None, 8),
                    )
                    .unwrap();
                    let context = ProcessorContext {
                        generated_tokens: &history,
                        ..Default::default()
                    };
                    let mut prepared = constraint.prepare(&context, &scope).unwrap();
                    let mut actual = [false; 4];
                    constraint
                        .allowed_next_tokens(
                            &context,
                            TokenCandidateSource::from_slice(&candidates),
                            &mut actual,
                            &mut prepared,
                        )
                        .unwrap();
                    assert_eq!(
                        actual, expected,
                        "{name}, target={target}, history={history:?}"
                    );
                    assert_eq!(constraint.can_finish(&context, &scope).unwrap(), eof_before);
                    let mut after = history.clone();
                    after.push(274);
                    let after_context = ProcessorContext {
                        generated_tokens: &after,
                        ..Default::default()
                    };
                    assert_eq!(
                        constraint.can_finish(&after_context, &scope).unwrap(),
                        eof_after
                    );
                    // Candidate checks and EOF forks never consume the saved
                    // pending EOS. Repeating the exact mask must stay equal.
                    let mut repeated = constraint.prepare(&context, &scope).unwrap();
                    let mut again = [false; 4];
                    constraint
                        .allowed_next_tokens(
                            &context,
                            TokenCandidateSource::from_slice(&candidates),
                            &mut again,
                            &mut repeated,
                        )
                        .unwrap();
                    assert_eq!(again, actual);
                }
            }
        }
    }

    #[test]
    fn canonical_descriptor_is_lazy_fallible_admitted_and_refunded_with_payload_owners()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{MemoryError, Tier};
        let layout = OwnedCanonicalDecoder::layout();
        let bytes = u64::try_from(layout.size())?;
        let small = crate::ProcessorAllocationScope::standalone(bytes - 1);
        let built = std::cell::Cell::new(false);
        let allocated = std::cell::Cell::new(false);
        let allocate = |requested| {
            allocated.set(true);
            // SAFETY: production allocate_with supplies its exact nonzero Box layout.
            unsafe { std::alloc::alloc(requested) }
        };
        // SAFETY: the callback returns null or correctly aligned global storage.
        let refused = unsafe {
            OwnedCanonicalDecoder::allocate_with(
                &small,
                || {
                    built.set(true);
                    Ok(TokenTextDecoder::from_preserved_owner(
                        Arc::new(Default::default()),
                        &small,
                    ))
                },
                allocate,
            )
        }
        .err()
        .context("actual descriptor layout must not fit below its size")?;
        assert!(refused.chain().any(|cause| matches!(cause.downcast_ref::<MemoryError>(), Some(MemoryError::TierExhausted { requested, .. }) if *requested == bytes)), "{refused:#}");
        assert!(
            !built.get() && !allocated.get(),
            "descriptor admission must precede state construction and its backing allocator"
        );
        assert_eq!(small.memory_governor().used(Tier::Host), 0);

        let oom_scope = crate::ProcessorAllocationScope::standalone(bytes);
        let called = std::cell::Cell::new(None);
        let null_allocate = |requested: std::alloc::Layout| {
            assert_eq!(
                oom_scope.memory_governor().used(Tier::Host),
                bytes,
                "hold the real permit when entering the allocator"
            );
            called.set(Some((requested.size(), requested.align())));
            std::ptr::null_mut()
        };
        // SAFETY: null is an explicitly permitted fallible allocator result.
        let oom = unsafe {
            OwnedCanonicalDecoder::allocate_with(
                &oom_scope,
                || {
                    Ok(TokenTextDecoder::from_preserved_owner(
                        Arc::new(Default::default()),
                        &oom_scope,
                    ))
                },
                null_allocate,
            )
        }
        .err()
        .context("simulated backing allocator refusal must propagate")?;
        assert!(oom.chain().any(|cause| matches!(cause.downcast_ref::<MemoryError>(), Some(MemoryError::AllocationFailed { requested, .. }) if *requested == bytes)), "{oom:#}");
        assert_eq!(called.get(), Some((layout.size(), layout.align())));
        assert_eq!(oom_scope.memory_governor().used(Tier::Host), 0);

        let exact = crate::ProcessorAllocationScope::standalone(bytes);
        let mut lazy = CanonicalDecoderSlot::unbound(&Default::default());
        assert!(lazy.live.is_none());
        assert_eq!(
            exact.memory_governor().used(Tier::Host),
            0,
            "unbound seed creates no claimed descriptor backing"
        );
        let pressure = exact.allocate::<u8>(1, crate::ProcessorAllocationRole::Scratch)?;
        let error = lazy
            .bind(&exact)
            .err()
            .context("one byte of real pressure must deny exact descriptor capacity")?;
        assert!(
            error.chain().any(|cause| cause.is::<MemoryError>()),
            "{error:#}"
        );
        assert!(lazy.live.is_none());
        assert_eq!(exact.memory_governor().used(Tier::Host), 1);
        drop(pressure);
        lazy.bind(&exact)?;
        assert_eq!(exact.memory_governor().used(Tier::Host), bytes);
        drop(lazy);
        assert_eq!(exact.memory_governor().used(Tier::Host), 0);

        let budget = crate::GenerateOptions::default().max_constraint_bytes as u64;
        let scope = crate::ProcessorAllocationScope::standalone(budget);
        let tokenizer = tokenizer(false);
        let mut source = CanonicalDecoderSlot::unbound(&Default::default());
        assert_eq!(
            source.bind(&scope)?.step(&tokenizer, 4)?,
            tokenizer.decode(&[4])?
        );
        let live = source.live.as_ref().context("source descriptor")?;
        let pointer = std::ptr::from_ref(live.decoder.as_ref());
        let used = scope.memory_governor().used(Tier::Host);
        assert_eq!(used, bytes + live.decoder.retained_canonical_bytes());
        let foreign = crate::ProcessorAllocationScope::standalone(budget);
        assert!(source.try_clone(&foreign).is_err());
        assert_eq!(foreign.memory_governor().used(Tier::Host), 0);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            used,
            "foreign caller must not charge the old authority before rejection"
        );
        let pressure = scope.allocate::<u8>(
            usize::try_from(budget - used - bytes + 1)?,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        let error = source
            .try_clone(&scope)
            .err()
            .context("old plus new descriptor must require its full actual layout")?;
        assert!(
            error.chain().any(|cause| cause.is::<MemoryError>()),
            "{error:#}"
        );
        assert_eq!(
            std::ptr::from_ref(source.live.as_ref().unwrap().decoder.as_ref()),
            pointer
        );
        assert_eq!(scope.memory_governor().used(Tier::Host), budget - bytes + 1);
        drop(pressure);
        assert_eq!(scope.memory_governor().used(Tier::Host), used);
        let mut fork = source.try_clone(&scope)?;
        assert_ne!(
            std::ptr::from_ref(fork.live.as_ref().unwrap().decoder.as_ref()),
            pointer
        );
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            used + bytes,
            "two descriptors, shared immutable payload owners funded once"
        );
        drop(source);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            used,
            "the surviving descriptor retains the shared token/text backing"
        );
        assert_eq!(fork.bind(&scope)?.finish(&tokenizer)?, "");
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            bytes
                + fork
                    .live
                    .as_ref()
                    .unwrap()
                    .decoder
                    .retained_canonical_bytes()
        );
        drop(fork);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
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
        let capacity = constraint
            .prepare_capacity(context.generated_tokens.len(), &scope)
            .unwrap();
        assert_eq!(
            constraint.state.lock().unwrap().history.capacity(),
            0,
            "preparation owns but does not publish replacement storage"
        );
        constraint.install_capacity(capacity).unwrap();
        let execution = crate::ProcessorAllocationScope::standalone(
            crate::GenerateOptions::default().max_constraint_bytes as u64,
        );
        let mut prepared = constraint.prepare(&context, &execution).unwrap();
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
            let mut prepared = constraint.prepare(&context, &execution).unwrap();
            constraint
                .allowed_next_tokens(&context, candidates, &mut allowed, &mut prepared)
                .unwrap();
            assert_eq!(allowed, [complete]);
            assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
            assert_eq!(scope.memory_governor().used(Tier::Host), 8);
        }
        drop(constraint);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        assert_eq!(execution.memory_governor().used(Tier::Host), 0);
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn managed_content_capacity_candidates_retire_on_drop_error_poison_and_overshadow_without_retiring_committed_history()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            4096,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let scope = crate::ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            crate::processor_memory::tests::allocator_in_memory(memory.clone()),
        )?;
        let constraint = history_constraint();
        constraint.install_capacity(constraint.prepare_capacity(2, &scope)?)?;
        {
            let mut state = constraint.state.lock().unwrap();
            state.history.push(4)?;
            state.history.push(5)?;
        }
        let pointer = constraint.state.lock().unwrap().history.as_ptr();
        let original = manager.snapshot()?.allocations[0].identity;
        let verify = || -> anyhow::Result<()> {
            let state = constraint.state.lock().unwrap();
            assert_eq!(&*state.history, &[4, 5]);
            assert_eq!(state.history.as_ptr(), pointer);
            assert_eq!(books.used(Tier::Host), 8);
            assert_eq!(manager.process_used(Tier::Host), 8);
            assert_eq!(memory.retained_bytes(), 0);
            let snapshot = manager.snapshot()?;
            assert_eq!(snapshot.allocations.len(), 1);
            assert_eq!(snapshot.allocations[0].identity, original);
            Ok(())
        };
        drop(constraint.prepare_capacity(4, &scope)?);
        verify()?;
        let context = ProcessorContext {
            generated_tokens: &[4, 5, 6],
            ..Default::default()
        };
        drop(constraint.prepare(&context, &scope)?);
        verify()?;
        let wrong_context = ProcessorContext {
            generated_tokens: &[4, 5, 7],
            ..Default::default()
        };
        let context_error = (|| -> anyhow::Result<()> {
            let mut outer = constraint.prepare(&context, &scope)?;
            constraint.allowed_next_tokens(
                &wrong_context,
                TokenCandidateSource::empty(),
                &mut [],
                &mut outer,
            )
        })()
        .unwrap_err();
        verify()?;
        assert!(context_error.to_string().contains("different"));
        let nested_error = (|| -> anyhow::Result<()> {
            let mut outer = crate::PreparedConstraint::empty(&context, &scope)
                .with_content_capacity(constraint.prepare_capacity(4, &scope)?);
            outer.begin(&wrong_context)
        })()
        .unwrap_err();
        verify()?;
        assert!(nested_error.to_string().contains("different"));

        let late_error = (|| -> anyhow::Result<()> {
            let _candidate = constraint.prepare_capacity(4, &scope)?;
            anyhow::bail!("later recognizer preparation refused")
        })()
        .unwrap_err();
        verify()?;
        assert!(late_error.to_string().contains("later recognizer"));
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _candidate = constraint.prepare_capacity(4, &scope).unwrap();
            panic!("outer preparation unwinds")
        }));
        assert!(unwind.is_err());
        verify()?;
        let wrong = history_constraint();
        let wrong_error = wrong
            .install_capacity(constraint.prepare_capacity(4, &scope)?)
            .unwrap_err();
        verify()?;
        assert!(wrong_error.to_string().contains("another grammar"));
        let poisoned = history_constraint();
        let pending = poisoned.prepare_capacity(4, &scope)?;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _state = poisoned.state.lock().unwrap();
            panic!("test actual poisoned mutex")
        }));
        assert!(panic.is_err());
        let poison_error = poisoned.install_capacity(pending).unwrap_err();
        verify()?;
        assert!(poison_error.to_string().contains("poisoned"));
        drop(poisoned);
        let retry = constraint.prepare_capacity(4, &scope)?;
        {
            let mut state = constraint.state.lock().unwrap();
            state.history.clear();
            state.history.push(7)?;
            state.history.push(8)?;
        }
        constraint.install_capacity(retry)?;
        assert_eq!(&*constraint.state.lock().unwrap().history, &[7, 8]);
        assert_eq!(memory.retained_bytes(), 8);
        assert_eq!(books.used(Tier::Host), 24);
        assert_eq!(manager.process_used(Tier::Host), 24);
        let smaller = constraint.prepare_capacity(8, &scope)?;
        let larger = constraint.prepare_capacity(16, &scope)?;
        constraint.install_capacity(larger)?;
        let current = constraint.state.lock().unwrap().history.as_ptr();
        assert_eq!(books.used(Tier::Host), 120);
        assert_eq!(manager.process_used(Tier::Host), 120);
        assert_eq!(memory.retained_bytes(), 24);
        let retained_ids = manager
            .snapshot()?
            .allocations
            .into_iter()
            .filter(|allocation| allocation.charged_bytes != 32)
            .map(|allocation| allocation.identity)
            .collect::<Vec<_>>();
        constraint.install_capacity(smaller)?;
        assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), current);
        assert_eq!(&*constraint.state.lock().unwrap().history, &[7, 8]);
        assert_eq!(books.used(Tier::Host), 88);
        assert_eq!(manager.process_used(Tier::Host), 88);
        assert_eq!(memory.retained_bytes(), 24);
        assert_eq!(
            manager
                .snapshot()?
                .allocations
                .into_iter()
                .map(|allocation| allocation.identity)
                .collect::<Vec<_>>(),
            retained_ids,
            "discarded smaller capacity cannot change original committed allocation IDs"
        );
        assert_eq!(manager.snapshot()?.allocations.len(), 3);
        drop(wrong);
        drop(constraint);
        drop(scope);
        assert_eq!(memory.retained_bytes(), 88);
        drop(memory);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot()?.allocations.is_empty());
        Ok(())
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
        let capacity = constraint
            .prepare_capacity(context.generated_tokens.len(), &scope)
            .unwrap();
        constraint.install_capacity(capacity).unwrap();
        let execution = crate::ProcessorAllocationScope::standalone(
            crate::GenerateOptions::default().max_constraint_bytes as u64,
        );
        let mut prepared = constraint.prepare(&context, &execution).unwrap();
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
        assert_eq!(execution.memory_governor().used(Tier::Host), 0);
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
            crate::response_constraint::ConstraintTokens::decoded(vec![], &preserved, None, 16),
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
                16,
            ),
        )
        .unwrap();
        let eos = [TokenCandidate {
            token_id: 3,
            text: "<eos>",
            is_eos: true,
        }];
        let execution = crate::ProcessorAllocationScope::standalone(
            crate::GenerateOptions::default().max_constraint_bytes as u64,
        );
        let mask = |constraint: &ContentConstraint, context: &ProcessorContext| {
            let mut prepared = constraint.prepare(context, &execution).unwrap();
            let mut allowed = vec![false; eos.len()];
            constraint
                .allowed_next_tokens(
                    context,
                    TokenCandidateSource::from_slice(&eos),
                    &mut allowed,
                    &mut prepared,
                )
                .unwrap();
            allowed
        };
        for (tokens, expected) in [(vec![], false), (vec![4], false), (vec![4, 5], true)] {
            let context = ProcessorContext {
                generated_tokens: &tokens,
                ..Default::default()
            };
            assert_mask_eq!(mask(&grammar, &context), [expected]);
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
                16,
            ),
        )
        .unwrap();
        let context = ProcessorContext {
            generated_tokens: &[4, 5],
            ..Default::default()
        };
        assert!(plain.can_finish(&context, &execution).unwrap());
        assert_mask_eq!(
            mask(&plain, &context),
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
                        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                        None,
                        None,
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
                    None,
                    None,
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
                        16,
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
                        16,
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
                    16,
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
                        16,
                    ),
                )
                .unwrap();
                let context = ProcessorContext {
                    generated_tokens: &[4],
                    ..Default::default()
                };
                // A vocabulary preview may need more retained decoder storage
                // than the tiny response buffer; that is an unknown resource
                // refusal, never evidence that every other token is invalid.
                let error = bounded
                    .mask_owned_for_test(&context, &candidates)
                    .unwrap_err();
                assert!(error.is::<ByteStreamBufferExceeded>(), "{error:#}");
                assert!(crate::decoded_text_control::decoded_text_resource_limit(
                    &error
                ));
                assert!(
                    bounded
                        .mask_owned_for_test(&context, &candidates[3..4])
                        .unwrap()[0]
                );
                let error = bounded
                    .mask_owned_for_test(&context, &candidates[8..9])
                    .unwrap_err();
                assert!(error.is::<ResponseBufferExceeded>(), "{error:#}");
                assert!(crate::decoded_text_control::decoded_text_resource_limit(
                    &error
                ));
                // Neither refused preview poisoned or consumed the same cursor.
                assert!(
                    bounded
                        .mask_owned_for_test(&context, &candidates[3..4])
                        .unwrap()[0]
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
                    16,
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
                let mut decoder = TokenTextDecoder::new(
                    crate::tokenization::SpecialTokenHandling::Skip,
                    &crate::ProcessorAllocationScope::standalone(
                        GenerateOptions::default().max_constraint_bytes as u64,
                    ),
                );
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
            None,
            None,
        )
        .err()
        .unwrap();
        let message = format!("{error:#}");
        assert!(
            message.contains("vocabulary token") && message.contains("tokenizer.decoder"),
            "{message}"
        );
        let mut decoder = TokenTextDecoder::new(
            crate::tokenization::SpecialTokenHandling::Skip,
            &crate::ProcessorAllocationScope::standalone(
                GenerateOptions::default().max_constraint_bytes as u64,
            ),
        );
        let error = decoder.step(&tokenizer, 4).unwrap_err();
        assert!(format!("{error:#}").contains("token 4"));
        assert_eq!(
            decoder.finish(&tokenizer).unwrap(),
            "",
            "a failed token must not contaminate the live decoder's pending terminal state"
        );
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
        let legacy = crate::logits::LlguidanceConstraint::from_tokenizer(
            crate::logits::GrammarConstraintKind::JsonSchema,
            &schema.to_string(),
            &tokenizer,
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
            None,
            None,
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
            None,
            None,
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
                16,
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
                16,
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
            None,
            None,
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
            None,
            None,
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
            None,
            None,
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
            None,
            None,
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
                None,
                None,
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
            None,
            None,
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
            None,
            None,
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
                None,
                None,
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
                None,
                None,
            )
            .unwrap();
            // C3 cannot extend X終, so the complete X closes content before it.
            assert!(mask(&chain, &[22, 23])[4].is_finite());
            assert!(mask(&chain, &[22, 23, 4])[5].is_finite());
            assert!(mask(&chain, &[22, 23, 4, 5])[3].is_finite());
        }
    }

    #[test]
    fn response_json_processor_resource_refusal_keeps_same_chain_retryable() {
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
        // With sufficient declared response storage, ordinary grammar
        // rejection remains a mask decision rather than a resource failure.
        let healthy_chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        let healthy = mask(&healthy_chain, &[]);
        assert!(healthy[3].is_finite());
        assert!(healthy[22].is_finite());
        assert!(!healthy[24].is_finite());
        options.max_constraint_bytes = 64;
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
        let mut logits = vec![0.0; 32];
        let error = chain
            .process(&mut logits, &ProcessorContext::default())
            .expect_err(
                "an oversized projected default refuses the whole mask, not a grammar branch",
            );
        assert!(error.is::<GrammarByteBudgetExceeded>(), "{error:#}");
        assert!(crate::decoded_text_control::decoded_text_resource_limit(
            &error
        ));
        // Real content replaces the oversized default. The same processor must
        // recover and admit its healthy completion after the failed preview.
        assert!(mask(&chain, &[22])[3].is_finite());
        let again = chain
            .process(&mut logits, &ProcessorContext::default())
            .unwrap_err();
        assert!(again.is::<GrammarByteBudgetExceeded>(), "{again:#}");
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
                    None,
                    None,
                )
                .unwrap();
                let mut outside_domain = vec![0.0; 34];
                let error = chain.process(&mut outside_domain, &ProcessorContext::default())
                    .expect_err("provider row wider than admitted output domain must reject before semantic masking");
                assert!(
                    error
                        .to_string()
                        .contains("34 exceeds admitted dynamic output bound 32"),
                    "{error:#}"
                );
                let mut logits = vec![0.0; 32];
                chain
                    .process(&mut logits, &ProcessorContext::default())
                    .unwrap();
                assert!(logits[22].is_finite() && logits[25].is_finite());
                assert!(
                    !logits[23].is_finite() && !logits[24].is_finite() && !logits[3].is_finite()
                );
                let context = ProcessorContext {
                    generated_tokens: &[22],
                    ..Default::default()
                };
                let mut logits = vec![0.0; 32];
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
            None,
            None,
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
                None,
                None,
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
    fn literal_and_strip_frontier_workspace_refusal_is_resource_unknown_and_same_language_retries()
    {
        let base = byte_tokenizer(
            true,
            &[(4, "a"), (5, "b"), (8, "x"), (9, "\""), (10, "\"A")],
        );
        for strip in [false, true] {
            let mut value: Value =
                serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
            let stage = if strip {
                json!({"type":"Strip","content":"\"","start":0,"stop":1000})
            } else {
                json!({"type":"Replace","pattern":{"String":"ab"},"content":"7"})
            };
            value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},stage]});
            let scratch = tempfile::tempdir().unwrap();
            let path = scratch.path().join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            let tokenizer = Tokenizer::from_file(&path).unwrap();
            let independent = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
            if strip {
                assert_eq!(independent.decode(&[10, 9, 9], true).unwrap(), "\"A");
                let mut ending = vec![10];
                ending.extend(std::iter::repeat_n(9, 1001));
                assert_eq!(independent.decode(&ending, true).unwrap(), "\"A\"");
            } else {
                assert_eq!(independent.decode(&[4, 5], true).unwrap(), "7");
            }
            let build = |workspace| {
                ContentConstraint::json_schema(
                    &tokenizer,
                    &if strip {
                        json!({"const":"A"})
                    } else {
                        json!({"const":7})
                    },
                    ProjectionKind::Plain,
                    "",
                    4096,
                    ConstraintTokens::decoded(vec![3], &Default::default(), None, 2048)
                        .with_search_workspace(Some(workspace))
                        .unwrap(),
                )
                .unwrap()
            };
            let limited = build(1);
            let history = if strip { vec![10, 9] } else { vec![] };
            let context = ProcessorContext {
                generated_tokens: &history,
                ..Default::default()
            };
            let candidates = [TokenCandidate {
                token_id: if strip { 9 } else { 4 },
                text: "",
                is_eos: false,
            }];
            for _ in 0..2 {
                let error = limited
                    .mask_owned_for_test(&context, &candidates)
                    .unwrap_err();
                let resource=error.downcast_ref::<FrontierResourceExceeded>().unwrap_or_else(||panic!("expected typed search allowance refusal, not grammar rejection: {error:#}"));
                assert!(matches!(resource.resource, FrontierResource::RetainedBytes));
                assert_eq!(resource.limit, 1);
                assert!(
                    crate::decoded_text_resource_limit(&error),
                    "serving must retain retryable resource classification: {error:#}"
                );
                assert!(error.to_string().contains("max_decoder_workspace_bytes"));
            }
            let retry = build(1024 * 1024);
            assert_eq!(
                retry
                    .mask_owned_for_test(&context, &candidates)
                    .unwrap()
                    .as_slice(),
                [true],
                "only workspace allowance changed; tokenizer/grammar/output cap/history/candidate retain the same language"
            );
            if !strip {
                // Exercise the actual options->processor compiler seam too;
                // direct construction alone would not prove policy plumbing.
                let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
                for workspace in [1, 1024 * 1024] {
                    let options = crate::GenerateOptions {
                        max_constraint_bytes: 4096,
                        max_new_tokens: 2048,
                        admission: crate::DecoderAdmissionPolicy {
                            max_decoder_workspace_bytes: Some(workspace),
                            ..Default::default()
                        },
                        eos_token_ids: vec![3],
                        constraint: Some(crate::GenerateConstraint::JsonSchema {
                            schema: json!({"const":7}).to_string(),
                            prefix: String::new(),
                        }),
                        ..Default::default()
                    };
                    let compiled = crate::processors::build_constraint(
                        &options, &tokenizer, None, &scope, None, None,
                    )
                    .unwrap();
                    let mut prepared = compiled.constraint.prepare(&context, &scope).unwrap();
                    let mut mask = [false];
                    let result = compiled.constraint.allowed_next_tokens(
                        &context,
                        TokenCandidateSource::from_slice(&candidates),
                        &mut mask,
                        &mut prepared,
                    );
                    if workspace == 1 {
                        let error = result.unwrap_err();
                        assert!(
                            crate::decoded_text_resource_limit(&error),
                            "actual public workspace policy must reach continuation evaluation: {error:#}"
                        );
                    } else {
                        result.unwrap();
                        assert_eq!(mask, [true]);
                    }
                }
                let state = limited.state.lock().unwrap();
                assert!(state.history.is_empty() && state.raw.is_empty() && !state.ended);
                let DecoderState::Bytes(decoder) = &state.decoder else {
                    panic!("literal fixture must use the byte codec")
                };
                assert_eq!(
                    decoder.retained_bytes(),
                    0,
                    "failed candidate preview must not commit its held literal prefix"
                );
            }
        }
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
                16,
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
            ConstraintTokens::decoded(vec![3], &Default::default(), None, 16),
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
            None,
            None,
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
    #[test]
    fn retained_contextual_witness_uses_new_caller_authority_and_keeps_previous_hint_on_refusal() {
        use onnx_runtime_memory_api::Tier;
        let first = crate::ProcessorAllocationScope::standalone(64);
        let second = crate::ProcessorAllocationScope::standalone(64);
        let mut witness = ContextualWitness::default();
        witness.set(&[4; 16], &first).unwrap();
        assert_eq!(first.memory_governor().used(Tier::Host), 64);
        assert_eq!(second.memory_governor().used(Tier::Host), 0);
        assert!(witness.set(&[5; 17], &second).is_err());
        assert_eq!(&*witness, &[4; 16]);
        assert_eq!(first.memory_governor().used(Tier::Host), 64);
        assert_eq!(second.memory_governor().used(Tier::Host), 0);
        witness.set(&[5; 8], &second).unwrap();
        assert_eq!(&*witness, &[5; 8]);
        assert_eq!(first.memory_governor().used(Tier::Host), 0);
        assert_eq!(second.memory_governor().used(Tier::Host), 32);
        drop(witness);
        assert_eq!(second.memory_governor().used(Tier::Host), 0);
    }

    #[derive(Clone, Copy, Debug)]
    enum VocabDistribution {
        DistinctWords,
        SharedWordPrefix,
        SingleScalar,
    }

    fn contextual_fifty_thousand_mask_case(
        options: crate::GenerateOptions,
        pattern: &str,
        mask_bytes: u64,
        plain_fuse: bool,
        trailing_stop: usize,
        distribution: VocabDistribution,
    ) {
        let base = byte_tokenizer(
            true,
            &[
                (4, "a"),
                (5, "b"),
                (6, if plain_fuse { "<0x61>" } else { "z" }),
            ],
        );
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        let start = vocab.len();
        for id in start..start + 50000 {
            let piece = match distribution {
                VocabDistribution::DistinctWords => format!("noise_{id}"),
                VocabDistribution::SharedWordPrefix => format!("a_common_{id}"),
                VocabDistribution::SingleScalar => {
                    char::from_u32(0x20000 + u32::try_from(id - start).unwrap())
                        .unwrap()
                        .to_string()
                }
            };
            assert!(vocab.insert(piece, json!(id)).is_none());
        }
        let mut stages = Vec::new();
        if !plain_fuse {
            stages.push(json!({"type":"ByteFallback"}));
        }
        stages.extend([
            json!({"type":"Fuse"}),
            json!({"type":"Replace","pattern":{"Regex":pattern},"content":"7"}),
        ]);
        if trailing_stop > 0 {
            stages.push(json!({"type":"Strip","content":" ","start":0,"stop":trailing_stop}));
        }
        value["decoder"] = json!({"type":"Sequence","decoders":stages});
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let original = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
        if trailing_stop > 0 {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || original.decode(&[], true)
                ))
                .is_err(),
                "unmodified Strip has a real undefined empty EOS boundary"
            );
        }
        assert_eq!(
            options.max_new_tokens, 128,
            "exercise the actual default rather than a reduced search depth"
        );
        let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
        let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )
        .unwrap()
        .unwrap();
        assert!(prepared.contract().is_some());
        let constraint = ContentConstraint::json_schema(
            &tokenizer,
            &json!({"const":7}),
            ProjectionKind::Plain,
            "",
            options.max_constraint_bytes,
            ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                Some(prepared),
                options.max_new_tokens,
            ),
        )
        .unwrap();
        let candidates = [3, 4, 5, 6]
            .into_iter()
            .chain((start..start + 50000).map(|id| u32::try_from(id).unwrap()))
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        for prefix in [&[][..], &[4][..]] {
            for candidate in &candidates {
                let mut ids = prefix.to_vec();
                ids.push(candidate.token_id);
                let expected = if prefix.is_empty() {
                    matches!(candidate.token_id, 4 | 5)
                } else {
                    matches!(candidate.token_id, 3..=5)
                };
                if trailing_stop > 0 && prefix.is_empty() && candidate.is_eos {
                    continue;
                }
                assert_eq!(
                    original.decode(&ids, true).unwrap() == "7",
                    expected,
                    "independent full decoder terminal oracle: distribution={distribution:?}, prefix={prefix:?}, candidate={}",
                    candidate.token_id
                );
            }
        }
        let mask_scope = crate::ProcessorAllocationScope::standalone(mask_bytes);
        let mask_for = |context: &ProcessorContext| {
            let mut mask = mask_scope
                .allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)
                .unwrap();
            let mut prepared = constraint.prepare(context, &mask_scope).unwrap();
            constraint
                .allowed_next_tokens(
                    context,
                    TokenCandidateSource::from_slice(&candidates),
                    mask.as_mut_slice(),
                    &mut prepared,
                )
                .unwrap();
            assert_eq!(
                constraint.can_finish(context, &mask_scope).unwrap(),
                !context.generated_tokens.is_empty(),
                "terminal validity must use the real decoded unit and reject only its undefined empty ending"
            );
            mask
        };
        let mask = mask_for(&ProcessorContext::default());
        for (candidate, allowed) in candidates.iter().zip(mask.as_slice().iter().copied()) {
            assert_eq!(
                allowed,
                matches!(candidate.token_id, 4 | 5),
                "actual candidate {}",
                candidate.token_id
            );
        }
        let context = ProcessorContext {
            generated_tokens: &[4],
            ..Default::default()
        };
        let mask = mask_for(&context);
        for (candidate, allowed) in candidates.iter().zip(mask.as_slice().iter().copied()) {
            assert_eq!(
                allowed,
                matches!(candidate.token_id, 3..=5),
                "committed candidate {}",
                candidate.token_id
            );
        }
    }
    #[test]
    fn nonregular_backreference_fifty_thousand_distinct_vocab_uses_default_clock_and_response_budget()
     {
        let options = GenerateOptions::default();
        assert_eq!(options.max_new_tokens, 128);
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        let base = byte_tokenizer(true, &[(4, "aa"), (5, "b"), (6, "z")]);
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        let start = vocab.len();
        for id in start..start + 50000 {
            assert!(vocab.insert(format!("noise_{id}"), json!(id)).is_none());
        }
        value["decoder"] = json!({"type":"Sequence","decoders":[
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Replace","pattern":{"Regex":r"(a+)\1"},"content":"7"}
        ]});
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let original = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
        let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
        let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )
        .unwrap()
        .unwrap();
        assert!(publication.contract().is_some());
        let constraint = ContentConstraint::json_schema(
            &tokenizer,
            &json!({"const":7}),
            ProjectionKind::Plain,
            "",
            options.max_constraint_bytes,
            ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                Some(publication),
                options.max_new_tokens,
            ),
        )
        .unwrap();
        let candidates = [3, 4, 5, 6]
            .into_iter()
            .chain((start..start + 50000).map(|id| u32::try_from(id).unwrap()))
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        let context = ProcessorContext::default();
        let mut mask = scope
            .allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let mut prepared = constraint.prepare(&context, &scope).unwrap();
        constraint
            .allowed_next_tokens(
                &context,
                TokenCandidateSource::from_slice(&candidates),
                mask.as_mut_slice(),
                &mut prepared,
            )
            .unwrap();
        for (candidate, allowed) in candidates.iter().zip(mask.iter()) {
            let expected = candidate.token_id == 4;
            // Real EOS is a concrete canonical witness for the accepted token.
            // Every rejected non-EOS candidate has an immutable non-a prefix,
            // which the independent complete decoder keeps before the match.
            assert_eq!(
                original.decode(&[candidate.token_id, 3], true).unwrap() == "7",
                expected
            );
            assert_eq!(
                *allowed, expected,
                "actual candidate {}",
                candidate.token_id
            );
        }
        assert!(!constraint.can_finish(&context, &scope).unwrap());
        assert!(
            constraint
                .can_finish(
                    &ProcessorContext {
                        generated_tokens: &[4],
                        ..Default::default()
                    },
                    &scope
                )
                .unwrap()
        );
    }

    #[test]
    fn contextual_regular_grammar_masks_fifty_thousand_real_vocab_ids_at_default_token_budget() {
        contextual_fifty_thousand_mask_case(
            crate::GenerateOptions {
                max_constraint_bytes: 4096,
                ..Default::default()
            },
            r"(?:a|b)+",
            8 * 1024 * 1024,
            false,
            0,
            VocabDistribution::DistinctWords,
        );
    }
    #[test]
    fn contextual_regular_grammar_fifty_thousand_vocab_uses_actual_default_response_and_token_budgets()
     {
        let options = crate::GenerateOptions::default();
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        assert_eq!(options.max_new_tokens, 128);
        contextual_fifty_thousand_mask_case(
            options,
            r"(?:a|b)+",
            256 * 1024 * 1024,
            false,
            0,
            VocabDistribution::DistinctWords,
        );
    }
    #[test]
    fn contextual_word_boundary_grammar_fifty_thousand_vocab_has_positive_negative_and_eos_controls_at_defaults()
     {
        let options = crate::GenerateOptions::default();
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        assert_eq!(options.max_new_tokens, 128);
        contextual_fifty_thousand_mask_case(
            options,
            r"\b(?:a|b)+\b",
            256 * 1024 * 1024,
            false,
            0,
            VocabDistribution::DistinctWords,
        );
    }
    #[test]
    fn contextual_plain_fuse_grammar_fifty_thousand_vocab_uses_defaults_and_keeps_hex_as_text() {
        let options = crate::GenerateOptions::default();
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        assert_eq!(options.max_new_tokens, 128);
        contextual_fifty_thousand_mask_case(
            options,
            r"(?:a|b)+",
            256 * 1024 * 1024,
            true,
            0,
            VocabDistribution::DistinctWords,
        );
    }
    #[test]
    fn contextual_plain_fuse_strip_fifty_thousand_vocab_rejects_only_undefined_eos_at_defaults() {
        let options = crate::GenerateOptions::default();
        assert_eq!(options.max_new_tokens, 128);
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        contextual_fifty_thousand_mask_case(
            options,
            r"(?:a|b)+",
            256 * 1024 * 1024,
            true,
            1,
            VocabDistribution::DistinctWords,
        );
    }
    #[test]
    fn contextual_word_boundary_fifty_thousand_single_scalar_vocab_uses_default_budgets() {
        let options = crate::GenerateOptions::default();
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        assert_eq!(options.max_new_tokens, 128);
        contextual_fifty_thousand_mask_case(
            options,
            r"\b(?:a|b)+\b",
            256 * 1024 * 1024,
            false,
            0,
            VocabDistribution::SingleScalar,
        );
    }

    #[test]
    fn contextual_word_boundary_fifty_thousand_shared_prefix_vocab_uses_default_budgets() {
        let options = crate::GenerateOptions::default();
        assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
        assert_eq!(options.max_new_tokens, 128);
        contextual_fifty_thousand_mask_case(
            options,
            r"\b(?:a|b)+\b",
            256 * 1024 * 1024,
            false,
            0,
            VocabDistribution::SharedWordPrefix,
        );
    }

    #[test]
    fn contextual_masks_match_canonical_terminal_exhaustive_actual_vocab_and_clock() {
        fn sequences(
            alphabet: &[u32],
            remaining: usize,
            output: &mut Vec<Vec<u32>>,
            current: &mut Vec<u32>,
        ) {
            output.push(current.clone());
            if remaining == 0 {
                return;
            }
            for &id in alphabet {
                current.push(id);
                sequences(alphabet, remaining - 1, output, current);
                current.pop();
            }
        }
        let ordinary = [1, 2, 3, 4, 5, 6];
        let mut histories = Vec::new();
        sequences(&ordinary, 2, &mut histories, &mut Vec::new());
        for (pattern, replacement, target, strip) in [
            ("^a+", "X", "X", false),
            ("a$", "X", "X", false),
            ("(?=a)a", "X", "X", false),
            (r"(a)\1", "X", "X", false),
            ("(?<=a)b", "X", "aX", false),
            ("(?:a|b)+", "X", "X", false),
            (r"\b(?:a|é)+\b", "X", "X", false),
            (r"a\Z", "X", "X", false),
            ("(?:)", "X", "XaX", false),
            ("(?<=a+)b", "X", "aX", false),
            ("a++a", "X", "a", false),
            ("a+", "$1é", "$1é", false),
            ("a$", "X", "X", true),
        ] {
            let mut decoders = vec![
                json!({"type":"ByteFallback"}),
                json!({"type":"Fuse"}),
                json!({"type":"Replace","pattern":{"Regex":pattern},"content":replacement}),
            ];
            if strip {
                decoders.push(json!({"type":"Strip","content":"\n","start":1,"stop":0}));
            }
            let value = json!({
                "version":"1.0","truncation":null,"padding":null,
                "added_tokens":[{"id":0,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
                "normalizer":null,"pre_tokenizer":null,"post_processor":null,
                "decoder":{"type":"Sequence","decoders":decoders},
                "model":{"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":true,"ignore_merges":false,"vocab":{"<eos>":0,"<unk>":1,"a":2,"b":3,"<0xC3>":4,"<0xA9>":5,"\n":6},"merges":[]}
            });
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            let tokenizer = Tokenizer::from_file(&path).unwrap();
            let original = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
            assert_eq!(
                tokenizer.inner().get_vocab_size(true),
                7,
                "all real vocabulary ids must participate in continuation witnesses"
            );
            let options = GenerateOptions {
                max_new_tokens: 3,
                max_constraint_bytes: 256,
                // Output-language size and native regex workspace are separate
                // limits. This exhaustive semantic fixture needs room for the
                // simultaneous decoder/matcher backing on every platform.
                admission: crate::DecoderAdmissionPolicy {
                    max_decoder_workspace_bytes: Some(64 * 1024),
                    ..Default::default()
                },
                eos_token_id: Some(0),
                ..Default::default()
            };
            let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
            let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
                &tokenizer, &options, &scope, None,
            )
            .unwrap()
            .unwrap();
            let constraint = ContentConstraint::text(
                &tokenizer,
                &crate::config::TextGrammar::Regex(regex_syntax::escape(target)),
                ProjectionKind::Plain,
                "",
                options.max_constraint_bytes,
                ConstraintTokens::decoded(
                    vec![0],
                    &Default::default(),
                    Some(publication),
                    options.max_new_tokens,
                ),
            )
            .unwrap();
            let candidates = (0..7)
                .map(|token_id| TokenCandidate {
                    token_id,
                    text: "",
                    is_eos: token_id == 0,
                })
                .collect::<Vec<_>>();
            let oracle_can_finish = |prefix: &[u32]| {
                let mut suffixes = Vec::new();
                sequences(
                    &ordinary,
                    options.max_new_tokens - prefix.len(),
                    &mut suffixes,
                    &mut Vec::new(),
                );
                suffixes.into_iter().any(|suffix| {
                    let ids = prefix.iter().copied().chain(suffix).collect::<Vec<_>>();
                    original.decode(&ids, true).unwrap() == target
                })
            };
            let mut positive = 0;
            let mut negative = 0;
            let mut rejected_histories = 0;
            let mut initial_mask: Option<Vec<bool>> = None;
            for history in &histories {
                let context = ProcessorContext {
                    generated_tokens: history,
                    ..Default::default()
                };
                let mut mask = scope
                    .allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)
                    .unwrap();
                let mut prepared = constraint.prepare(&context, &scope).unwrap();
                let result = constraint.allowed_next_tokens(
                    &context,
                    TokenCandidateSource::from_slice(&candidates),
                    mask.as_mut_slice(),
                    &mut prepared,
                );
                if !oracle_can_finish(history) {
                    let error=result.expect_err("an independently impossible history must be explicitly rejected, never treated as an admitted prefix");
                    assert!(
                        format!("{error:#}").contains("response content history token"),
                        "wrong refusal for {history:?}: {error:#}"
                    );
                    rejected_histories += 1;
                    // The same constraint must recover to the independently
                    // checked initial mask after an invalid external history.
                    drop(prepared); // The rejected operation no longer owns retry scratch.
                    let empty = ProcessorContext::default();
                    let mut recovered = constraint.prepare(&empty, &scope).unwrap();
                    constraint
                        .allowed_next_tokens(
                            &empty,
                            TokenCandidateSource::from_slice(&candidates),
                            mask.as_mut_slice(),
                            &mut recovered,
                        )
                        .unwrap();
                    assert_eq!(
                        mask.as_slice(),
                        initial_mask.as_ref().unwrap().as_slice(),
                        "invalid history must not poison the next valid operation"
                    );
                    continue;
                }
                result.unwrap();
                if history.is_empty() {
                    initial_mask = Some(mask.as_slice().to_vec());
                }
                for (candidate, &actual) in candidates.iter().zip(mask.as_slice()) {
                    let expected = if candidate.is_eos {
                        original.decode(history, true).unwrap() == target
                    } else {
                        let prefix = history
                            .iter()
                            .copied()
                            .chain([candidate.token_id])
                            .collect::<Vec<_>>();
                        oracle_can_finish(&prefix)
                    };
                    if expected {
                        positive += 1;
                    } else {
                        negative += 1;
                    }
                    assert_eq!(
                        actual, expected,
                        "pattern={pattern:?} replacement={replacement:?} strip={strip} history={history:?} candidate={}",
                        candidate.token_id
                    );
                }
                assert_eq!(
                    constraint.can_finish(&context, &scope).unwrap(),
                    original.decode(history, true).unwrap() == target,
                    "real EOF, pattern={pattern:?} history={history:?}"
                );
            }
            assert!(
                rejected_histories > 0,
                "exercise independently impossible history refusal and recovery"
            );
            assert!(
                positive > 0 && negative > 0,
                "both independent positive and negative masks must be exercised for {pattern:?}"
            );
        }
    }
    fn contextual_test_tokenizer(
        decoders: Value,
        long_piece: &str,
    ) -> (tempfile::TempDir, Tokenizer, upstream_tokenizers::Tokenizer) {
        let base = byte_tokenizer(true, &[(4, "a"), (5, "X"), (6, long_piece)]);
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        value["decoder"] = json!({"type":"Sequence","decoders":decoders});
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let original = upstream_tokenizers::Tokenizer::from_file(&path).unwrap();
        (directory, tokenizer, original)
    }
    #[test]
    fn streaming_terminal_authority_preserves_long_piece_language_and_candidate_order() {
        let long = "a".repeat(256);
        let (_directory, tokenizer, original) = contextual_test_tokenizer(
            json!([{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"^a+"},"content":"7"}]),
            &long,
        );
        let options = GenerateOptions {
            max_new_tokens: 8,
            max_constraint_bytes: 128,
            eos_token_id: Some(3),
            ..Default::default()
        };
        let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
        let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )
        .unwrap()
        .unwrap();
        let plan = publication.contextual().unwrap();
        assert_eq!(
            plan.limits().stage_bytes,
            1024,
            "pin the old false materialization boundary rather than enlarging it to pass"
        );
        assert!(publication.contract().is_some());
        let history = [6, 6, 6];
        for next in [4, 6] {
            let complete = history.into_iter().chain([next, 5]).collect::<Vec<_>>();
            let expected = original.decode(&complete, true).unwrap();
            assert_eq!(expected, "7X");
            assert_eq!(
                plan.decode(
                    &complete,
                    &plan.operation_budget(crate::decoded_text_control::probe())
                )
                .unwrap(),
                expected
            );
            let mut publisher =
                crate::tokenization::TokenTextDecoder::prepared(&tokenizer, &options, &scope)
                    .unwrap();
            let mut text = String::new();
            for id in complete {
                text.push_str(&publisher.step(&tokenizer, id).unwrap());
            }
            text.push_str(&publisher.finish(&tokenizer).unwrap());
            assert_eq!(text, expected);
        }
        let constraint = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex("7X".into()),
            ProjectionKind::Plain,
            "",
            options.max_constraint_bytes,
            ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                Some(publication.clone()),
                options.max_new_tokens,
            ),
        )
        .unwrap();
        let context = ProcessorContext {
            generated_tokens: &history,
            ..Default::default()
        };
        for ids in [[4, 6], [6, 4]] {
            let candidates = ids.map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: false,
            });
            let mut prepared = constraint.prepare(&context, &scope).unwrap();
            let mut mask = [false; 2];
            constraint
                .allowed_next_tokens(
                    &context,
                    TokenCandidateSource::from_slice(&candidates),
                    &mut mask,
                    &mut prepared,
                )
                .unwrap();
            assert_eq!(
                mask,
                [true, true],
                "both original-canonical completions remain legal regardless of cache insertion order"
            );
        }
        let finished = [6, 6, 6, 6, 5];
        assert_eq!(original.decode(&finished, true).unwrap(), "7X");
        assert!(
            constraint
                .can_finish(
                    &ProcessorContext {
                        generated_tokens: &finished,
                        ..Default::default()
                    },
                    &scope
                )
                .unwrap()
        );
    }
    #[test]
    fn fallback_workspace_refusal_is_typed_unknown_and_larger_workspace_retries_same_language() {
        let long = "a".repeat(256);
        let (_directory, tokenizer, original) = contextual_test_tokenizer(
            json!([{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a+"},"content":"7"},{"type":"WordPiece","prefix":"##","cleanup":false}]),
            &long,
        );
        assert_eq!(original.decode(&[6, 3], true).unwrap(), "7");
        let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
        let options = GenerateOptions {
            max_new_tokens: 2,
            max_constraint_bytes: 128,
            admission: crate::DecoderAdmissionPolicy {
                max_decoder_workspace_bytes: Some(64),
                ..Default::default()
            },
            eos_token_id: Some(3),
            ..Default::default()
        };
        let source = [TokenCandidate {
            token_id: 6,
            text: "",
            is_eos: false,
        }];
        for capacity in [64, 512] {
            let mut options = options.clone();
            options.admission.max_decoder_workspace_bytes = Some(capacity);
            assert_eq!(
                options.max_constraint_bytes, 128,
                "workspace retry must not change final output or grammar contract"
            );
            let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
                &tokenizer, &options, &scope, None,
            )
            .unwrap()
            .unwrap();
            assert!(
                publication.contract().is_none(),
                "exercise the real non-streaming canonical chain, never substitute a stream proof"
            );
            let constraint = ContentConstraint::text(
                &tokenizer,
                &crate::config::TextGrammar::Regex("7".into()),
                ProjectionKind::Plain,
                "",
                options.max_constraint_bytes,
                ConstraintTokens::decoded(
                    vec![3],
                    &Default::default(),
                    Some(publication),
                    options.max_new_tokens,
                ),
            )
            .unwrap();
            let context = ProcessorContext::default();
            let mut prepared = constraint.prepare(&context, &scope).unwrap();
            let mut mask = [false];
            let result = constraint.allowed_next_tokens(
                &context,
                TokenCandidateSource::from_slice(&source),
                &mut mask,
                &mut prepared,
            );
            if capacity == 64 {
                let error=result.expect_err("insufficient materialization capacity must not become Ok(false) language rejection");
                assert!(
                    error.is::<crate::contextual_decoder::DecoderResourceExceeded>(),
                    "{error:#}"
                );
                assert!(format!("{error:#}").contains("max_decoder_workspace_bytes"));
                assert!(crate::decoded_text_resource_limit(&error));
                let error = crate::ProcessorConfigurationError::classify(error);
                assert!(
                    !error.is::<crate::ProcessorConfigurationError>(),
                    "valid decoder syntax does not become invalid configuration when workspace is scarce"
                );
                let mut retry = constraint.prepare(&context, &scope).unwrap();
                let error=constraint.allowed_next_tokens(&context,TokenCandidateSource::from_slice(&source),&mut mask,&mut retry).expect_err("failed preview must remain retryable with the same explicit resource refusal");
                assert!(error.is::<crate::contextual_decoder::DecoderResourceExceeded>());
            } else {
                result.unwrap();
                assert_eq!(mask, [true]);
                assert!(
                    constraint
                        .can_finish(
                            &ProcessorContext {
                                generated_tokens: &[6],
                                ..Default::default()
                            },
                            &scope
                        )
                        .unwrap()
                );
            }
        }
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
