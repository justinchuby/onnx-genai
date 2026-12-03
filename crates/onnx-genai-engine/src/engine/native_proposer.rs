//! Independently executed Native proposers and their complete private state.
//!
//! A proposal holds its actual physical executor until verification feedback
//! commits one branch or restores the pre-proposal capsule. Tokens are inputs
//! to branch execution, never a replacement for a retained fork snapshot.
use crate::native_decode::{NativeDecodeSession, NativePastSnapshot};
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
    TokenId, TokenIds,
};
use anyhow::Context;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

/// Equal dimensions alone do not prove token-ID identity. The loader supplies
/// actual ordered token-ID tables in addition to declared graph logits widths.
/// Input-only tokens may lie outside the output head: the actual graph owns
/// input validation, rather than treating output width as an input-ID bound.
#[derive(Clone)]
pub(crate) struct NativeDraftVocabulary {
    size: NonZeroUsize,
    identity: [u8; 32],
}
impl NativeDraftVocabulary {
    pub(crate) fn from_tokenizers(
        target_size: usize,
        draft_size: usize,
        target: &onnx_genai_ort::Tokenizer,
        draft: &onnx_genai_ort::Tokenizer,
    ) -> anyhow::Result<Self> {
        fn identity(tokenizer: &onnx_genai_ort::Tokenizer) -> anyhow::Result<[u8; 32]> {
            use sha2::Digest;
            let mut table = tokenizer
                .inner()
                .get_vocab(true)
                .into_iter()
                .map(|(token, id)| (id, token))
                .collect::<Vec<_>>();
            table.sort_unstable();
            let mut hash = sha2::Sha256::new();
            for (id, token) in table {
                hash.update(id.to_le_bytes());
                hash.update(u64::try_from(token.len())?.to_le_bytes());
                hash.update(token.as_bytes());
            }
            Ok(hash.finalize().into())
        }
        Self::identical(target_size, draft_size, identity(target)?, identity(draft)?)
    }
    pub(crate) fn graph_size(
        decoder: &NativeDecodeSession,
        declared: Option<usize>,
        role: &str,
    ) -> anyhow::Result<usize> {
        let output = decoder
            .inference_session()
            .outputs()
            .iter()
            .find(|output| output.name == decoder.logits_output_name())
            .with_context(|| format!("Native Draft {role} omits its declared logits output"))?;
        anyhow::ensure!(
            matches!(
                output.dtype,
                onnx_runtime_ir::DataType::Float32
                    | onnx_runtime_ir::DataType::Float16
                    | onnx_runtime_ir::DataType::BFloat16
            ),
            "Native Draft {role} logits '{}' has unsupported dtype {:?}; export a floating next-token distribution",
            output.name,
            output.dtype
        );
        let axis = output.shape.last().with_context(|| {
            format!(
                "Native Draft {role} logits '{}' has no vocabulary axis",
                output.name
            )
        })?;
        let graph = match axis {
            onnx_runtime_ir::Dim::Static(width) => Some(*width),
            _ => None,
        };
        if let (Some(actual), Some(declared)) = (graph, declared) {
            anyhow::ensure!(
                actual == declared,
                "Native Draft {role} vocabulary {declared} disagrees with logits '{}' width {actual}; repair the declared vocabulary",
                output.name
            );
        }
        let width = graph.or(declared).with_context(|| format!("Native Draft {role} logits '{}' has dynamic vocabulary width without model.vocab_size; declare its actual output width", output.name))?;
        anyhow::ensure!(
            width > 0,
            "Native Draft {role} vocabulary must be positive; export nonempty logits"
        );
        Ok(width)
    }
    fn identical(
        target_size: usize,
        draft_size: usize,
        target_identity: [u8; 32],
        draft_identity: [u8; 32],
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            target_size == draft_size && target_identity == draft_identity,
            "Native Draft requires identical declared token-ID vocabularies and actual tokenizer tables; export a matching draft tokenizer/graph, rather than treating equal vocabulary sizes as identity"
        );
        Ok(Self {
            size: NonZeroUsize::new(target_size).context(
                "Native Draft vocabulary must be positive; declare its actual token count",
            )?,
            identity: target_identity,
        })
    }
}

/// The target constructs this from its actual decoder cursor after verification.
/// There is no constructor accepting a turn version as a token position.
pub(crate) struct NativeVerifiedProposerCommit<'a> {
    history: &'a [TokenId],
    materialized: usize,
    target_origin: Arc<()>,
    target_identity: Option<[u8; 32]>,
}
impl<'a> NativeVerifiedProposerCommit<'a> {
    pub(crate) fn from_target(
        history: &'a [TokenId],
        target: &NativeDecodeSession,
    ) -> anyhow::Result<Self> {
        let materialized = target.current_len();
        anyhow::ensure!(
            materialized <= history.len() && history.len() - materialized <= 1,
            "Native verified proposer feedback has history length {} but actual target cursor {materialized}; preserve the selected token's explicit materialization lag",
            history.len()
        );
        Ok(Self {
            history,
            materialized,
            target_origin: target.physical_output_origin().clone(),
            target_identity: target.state_identity,
        })
    }
}

pub(crate) struct NativeDraftExecutor {
    physical: Mutex<DraftPhysical>,
    initial: NativeDraftState,
}
struct DraftPhysical {
    decoder: NativeDecodeSession,
    scope: ProcessorAllocationScope,
    prefix: TokenIds,
    logits: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
    vocabulary: NativeDraftVocabulary,
    poisoned: Option<String>,
    completed_decodes: u64,
    context_limit: Option<usize>,
    portable_funding: Option<Arc<DraftPortableFunding>>,
    #[cfg(test)]
    fail_after_forward: bool,
}
#[derive(Clone)]
pub(crate) struct NativeDraftState(Arc<DraftBoundary>);
struct DraftBoundary {
    origin: Arc<()>,
    artifact: Option<[u8; 32]>,
    vocabulary: [u8; 32],
    snapshot: NativePastSnapshot,
    prefix: TokenIds,
    logits: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
    // Last: backing is released before its descriptor capacity is refunded.
    descriptors: ProcessorExternalAdmission,
    portable_funding: Option<Arc<DraftPortableFunding>>,
}
impl std::fmt::Debug for NativeDraftState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeDraftState")
            .field("materialized_tokens", &self.0.snapshot.len())
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}
impl NativeDraftState {
    pub(crate) fn bytes(&self) -> anyhow::Result<u64> {
        let logits = self
            .0
            .logits
            .as_ref()
            .map(|row| {
                u64::try_from(row.len())?
                    .checked_mul(4)
                    .context("Native Draft cached logits size overflows")
            })
            .transpose()?
            .unwrap_or(0);
        self.0
            .snapshot
            .retained_bytes()?
            .checked_add(u64::try_from(self.0.prefix.retained_capacity_bytes())?)
            .and_then(|bytes| bytes.checked_add(logits))
            .and_then(|bytes| bytes.checked_add(self.0.descriptors.bytes()))
            .context("Native Draft retained-state size overflows; reduce the private prefix")
    }
    pub(crate) fn native_snapshot(&self) -> &NativePastSnapshot {
        &self.0.snapshot
    }
    pub(crate) fn cached_next_logits(&self) -> Option<&[f32]> {
        self.0.logits.as_ref().map(|row| row.as_slice())
    }
    pub(crate) fn materialized_tokens(&self) -> &[TokenId] {
        &self.0.prefix
    }
}
struct DraftPortableFunding {
    _raw_metadata: Arc<onnx_runtime_memory_governor::MemoryLease>,
}

struct DraftUndo {
    snapshot: NativePastSnapshot,
    prefix: TokenIds,
    logits: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
    _descriptors: ProcessorExternalAdmission,
    portable_funding: Option<Arc<DraftPortableFunding>>,
}
impl DraftPhysical {
    fn healthy(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.poisoned.is_none(),
            "Native Draft state is poisoned after rollback: {}; restore a complete admitted boundary or reload the proposer",
            self.poisoned.as_deref().unwrap_or("unknown failure")
        );
        Ok(())
    }
    fn capture_undo(&mut self) -> anyhow::Result<DraftUndo> {
        let descriptors = self.scope.reserve_external(
            u64::try_from(std::mem::size_of::<DraftUndo>())?,
            ProcessorAllocationRole::SemanticState,
        )?;
        let snapshot = self
            .decoder
            .snapshot_past()
            .context("capture the actual Native Draft pre-proposal state before execution")?;
        Ok(DraftUndo {
            snapshot,
            prefix: self.prefix.clone(),
            logits: self.logits.clone(),
            _descriptors: descriptors,
            portable_funding: self.portable_funding.clone(),
        })
    }
    fn restore_undo(&mut self, undo: DraftUndo) -> anyhow::Result<()> {
        self.decoder
            .restore_owned_past_snapshot(undo.snapshot)
            .context(
                "restore complete Native Draft branch state after rejected/cancelled execution",
            )?;
        self.prefix = undo.prefix;
        self.logits = undo.logits;
        self.portable_funding = undo.portable_funding;
        self.poisoned = None;
        Ok(())
    }
    fn forward(
        &mut self,
        tokens: &[TokenId],
        control: Option<&crate::GenerationControl>,
    ) -> anyhow::Result<()> {
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
        }
        let _phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Speculative);
        self.healthy()?;
        anyhow::ensure!(
            !tokens.is_empty(),
            "Native Draft forward requires at least one actual token input"
        );
        anyhow::ensure!(
            self.prefix.len() == self.decoder.current_len(),
            "Native Draft private token prefix differs from its physical cursor; restore a complete boundary before proposing"
        );
        let next_count = self.completed_decodes.checked_add(1).context("Native Draft forward diagnostic counter overflow; reload the executor before another forward")?;
        let prefix = TokenIds::copy_from_slices(
            self.scope.clone(),
            &self.prefix,
            tokens,
            ProcessorAllocationRole::SemanticState,
        )?;
        let mut row = self.scope.allocate::<f32>(self.vocabulary.size.get(), ProcessorAllocationRole::SemanticState)
            .context("admit Native Draft cached next-token distribution before forward; release retained state or increase Host headroom")?;
        let logits = self
            .decoder
            .decode(tokens, self.decoder.current_len())
            .context("execute the independent Native Draft graph")?;
        self.completed_decodes = next_count;
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::AfterDecoderForward)?;
        }
        #[cfg(test)]
        if std::mem::take(&mut self.fail_after_forward) {
            anyhow::bail!(
                "injected Native Draft failure after actual forward before private-state publication"
            );
        }
        let last = logits.last().context(
            "Native Draft graph returned no next-token distribution; export declared logits",
        )?;
        anyhow::ensure!(
            last.len() == self.vocabulary.size.get(),
            "Native Draft logits width {} differs from declared vocabulary {}; export a matching head/tokenizer",
            last.len(),
            self.vocabulary.size
        );
        row.as_mut_slice().copy_from_slice(last);
        self.prefix = prefix;
        self.logits = Some(crate::native_file_publication::NativeFileShared::completed(
            row,
        ));
        Ok(())
    }
    fn sync_context(
        &mut self,
        context: &[TokenId],
        control: Option<&crate::GenerationControl>,
    ) -> anyhow::Result<()> {
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
        }
        if !context.starts_with(&self.prefix)
            || (context.len() == self.prefix.len() && self.logits.is_none())
        {
            // Cache alignment is ordinary execution of a new request branch.
            // Reset KV only: semantic kernels retain the captured current stream.
            self.decoder.reset()?;
            self.prefix = TokenIds::empty();
            self.logits = None;
        }
        let start = self.prefix.len();
        if context.len() > start {
            self.forward(&context[start..], control)?;
        }
        anyhow::ensure!(
            self.logits.is_some(),
            "Native Draft context has no materialized distribution; provide a nonempty token prefix"
        );
        Ok(())
    }
}
impl NativeDraftExecutor {
    fn new(
        mut decoder: NativeDecodeSession,
        vocabulary: NativeDraftVocabulary,
        scope: ProcessorAllocationScope,
        context_limit: Option<usize>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            decoder.is_cpu_executor() && decoder.supports_past_snapshots(),
            "Native Draft retained ownership requires the Native CPU state capability; select the Native CPU proposer profile until explicit device participants are available"
        );
        anyhow::ensure!(
            decoder.current_len() == 0,
            "Native Draft must be admitted before its first forward; load a fresh independent decoder"
        );
        scope.ensure_matching_host_allocator(
            &decoder.inference_session().host_tensor_allocator()?,
        )?;
        let artifact = decoder.state_identity;
        NativeDraftVocabulary::graph_size(&decoder, Some(vocabulary.size.get()), "proposer")?;
        decoder.bind_semantic_payload_scope(scope.clone())
            .context("bind Native Draft's owning processor scope; construct it from a fresh independently loaded decoder")?;
        let descriptors = scope.reserve_external(
            u64::try_from(
                std::mem::size_of::<DraftBoundary>()
                    - NativePastSnapshot::descriptor_header_bytes(),
            )?,
            ProcessorAllocationRole::SemanticState,
        )?;
        let initial = NativeDraftState(Arc::new(DraftBoundary {
            origin: decoder.physical_output_origin().clone(),
            artifact,
            vocabulary: vocabulary.identity,
            snapshot: decoder.empty_past_snapshot()?,
            prefix: TokenIds::empty(),
            logits: None,
            descriptors,
            portable_funding: None,
        }));
        Ok(Self {
            initial,
            physical: Mutex::new(DraftPhysical {
                decoder,
                scope,
                prefix: TokenIds::empty(),
                logits: None,
                vocabulary,
                poisoned: None,
                completed_decodes: 0,
                context_limit,
                portable_funding: None,
                #[cfg(test)]
                fail_after_forward: false,
            }),
        })
    }
    fn lock(&self) -> anyhow::Result<MutexGuard<'_, DraftPhysical>> {
        self.physical.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => anyhow::anyhow!("Native Draft has an active proposal; commit verification feedback or abort it before another execution/snapshot"),
            TryLockError::Poisoned(_) => anyhow::anyhow!("Native Draft executor lock is poisoned; reload the proposer before continuing"),
        })
    }
    pub(crate) fn require_execution_state(&self) -> anyhow::Result<()> {
        self.lock()?.healthy()
    }
    pub(crate) fn poison_execution_state(&self, reason: String) -> anyhow::Result<()> {
        self.lock()?.poisoned = Some(reason);
        Ok(())
    }
    pub(crate) fn has_semantic_execution_state(&self) -> anyhow::Result<bool> {
        let mut physical = self.lock()?;
        physical.healthy()?;
        physical.decoder.has_semantic_node_state()
    }
    pub(crate) fn initial_state(&self) -> anyhow::Result<NativeDraftState> {
        // This immutable admission-time capsule is also the explicit recovery
        // boundary after poison. Reading it never inspects or resets the
        // damaged physical state; restore still fully validates before writes.
        let _physical = self.lock()?;
        Ok(self.initial.clone())
    }
    pub(crate) fn capture_state(&self) -> anyhow::Result<NativeDraftState> {
        let mut physical = self.lock()?;
        physical.healthy()?;
        let descriptors = physical.scope.reserve_external(
            u64::try_from(
                std::mem::size_of::<DraftBoundary>()
                    - NativePastSnapshot::descriptor_header_bytes(),
            )?,
            ProcessorAllocationRole::SemanticState,
        )?;
        let snapshot = physical.decoder.snapshot_past()?;
        Ok(NativeDraftState(Arc::new(DraftBoundary {
            origin: physical.decoder.physical_output_origin().clone(),
            artifact: physical.decoder.state_identity,
            vocabulary: physical.vocabulary.identity,
            snapshot,
            prefix: physical.prefix.clone(),
            logits: physical.logits.clone(),
            descriptors,
            portable_funding: physical.portable_funding.clone(),
        })))
    }
    fn validate_locked(
        physical: &mut DraftPhysical,
        state: &NativeDraftState,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(physical.decoder.physical_output_origin(), &state.0.origin)
                && physical.decoder.state_identity == state.0.artifact
                && physical.vocabulary.identity == state.0.vocabulary,
            "Native Draft snapshot belongs to another loaded provider/model/vocabulary; use its original executor or the validated portable import path"
        );
        anyhow::ensure!(
            state.materialized_tokens().len() == state.native_snapshot().len()
                && (state.materialized_tokens().is_empty() == state.cached_next_logits().is_none()),
            "Native Draft snapshot private prefix/logits do not match its materialized cursor; restore an intact complete capsule"
        );
        anyhow::ensure!(
            state
                .cached_next_logits()
                .is_none_or(|row| row.len() == physical.vocabulary.size.get()),
            "Native Draft snapshot cached logits differ from the declared vocabulary; restore an intact capsule"
        );
        anyhow::ensure!(
            physical
                .context_limit
                .is_none_or(|limit| state.native_snapshot().len() <= limit),
            "Native Draft private cursor {} exceeds the loaded proposer's declared context limit {:?}; restore an intact capsule for this model",
            state.native_snapshot().len(),
            physical.context_limit
        );
        physical
            .decoder
            .validate_past_snapshot(state.native_snapshot())
    }
    pub(crate) fn validate_state(&self, state: &NativeDraftState) -> anyhow::Result<()> {
        let mut physical = self.lock()?;
        Self::validate_locked(&mut physical, state)
    }
    pub(crate) fn restore_state(&self, state: &NativeDraftState) -> anyhow::Result<()> {
        let mut physical = self.lock()?;
        Self::validate_locked(&mut physical, state)?;
        if let Err(error) = physical
            .decoder
            .restore_past_snapshot(state.native_snapshot())
        {
            physical.poisoned = Some(format!("{error:#}"));
            return Err(error).context("restore complete Native Draft state; execution remains poisoned until a full restore succeeds");
        }
        physical.prefix = state.0.prefix.clone();
        physical.logits = state.0.logits.clone();
        physical.portable_funding = state.0.portable_funding.clone();
        physical.poisoned = None;
        Ok(())
    }
    pub(crate) fn proposal_width(
        &self,
        context_len: usize,
        requested: usize,
    ) -> anyhow::Result<usize> {
        let physical = self.lock()?;
        physical.healthy()?;
        let limit = physical.context_limit;
        Ok(match limit {
            Some(limit) if context_len > limit => 0,
            Some(limit) => requested.min((limit - context_len).saturating_add(1)),
            None => requested,
        })
    }
    pub(crate) fn prepare_proposal<'e, 'c>(
        &'e self,
        context: &'c [TokenId],
        width: usize,
        target: &NativeDecodeSession,
        control: Option<&'c crate::GenerationControl>,
    ) -> anyhow::Result<NativeDraftProposal<'e, 'c>> {
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::BeforeProposer)?;
        }
        let mut physical = self.lock()?;
        physical.healthy()?;
        anyhow::ensure!(
            !context.is_empty() && width > 0,
            "Native Draft proposal requires a nonempty context and positive bounded width"
        );
        anyhow::ensure!(
            target.current_len() == context.len(),
            "Native Draft proposal context length {} differs from actual target cursor {}; fold pending inputs before proposing",
            context.len(),
            target.current_len()
        );
        context.len().checked_add(width).context("Native Draft proposal context/width exceeds the token address space; shorten the request")?;
        let mut tokens = physical
            .scope
            .allocate::<TokenId>(width, ProcessorAllocationRole::Scratch)?;
        let undo = physical.capture_undo()?;
        let mut proposal = NativeDraftProposal {
            physical,
            undo: Some(undo),
            context,
            control,
            tokens: TokenIds::empty(),
            target_origin: target.physical_output_origin().clone(),
            target_identity: target.state_identity,
        };
        proposal.physical.sync_context(context, control)?;
        for index in 0..width {
            let row = proposal
                .physical
                .logits
                .as_ref()
                .context("Native Draft omitted its admitted cached logits")?;
            let token = TokenId::try_from(
                crate::speculative::argmax(row).context("Native Draft produced empty logits")?,
            )?;
            tokens.as_mut_slice()[index] = token;
            if index + 1 < width {
                proposal.physical.forward(&[token], control)?;
            }
        }
        proposal.tokens = TokenIds::from_owned_array(tokens);
        Ok(proposal)
    }
}

pub(crate) struct NativeDraftProposal<'e, 'c> {
    physical: MutexGuard<'e, DraftPhysical>,
    undo: Option<DraftUndo>,
    context: &'c [TokenId],
    control: Option<&'c crate::GenerationControl>,
    tokens: TokenIds,
    target_origin: Arc<()>,
    target_identity: Option<[u8; 32]>,
}
impl NativeDraftProposal<'_, '_> {
    pub(crate) fn tokens(&self) -> &TokenIds {
        &self.tokens
    }
    fn rollback(&mut self) -> anyhow::Result<()> {
        if let Some(undo) = self.undo.take()
            && let Err(error) = self.physical.restore_undo(undo)
        {
            self.physical.poisoned = Some(format!("{error:#}"));
            return Err(error);
        }
        Ok(())
    }
    pub(crate) fn abort(mut self) -> anyhow::Result<()> {
        self.rollback()
    }
    pub(crate) fn commit_verified(
        mut self,
        commit: NativeVerifiedProposerCommit<'_>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.target_origin, &commit.target_origin)
                && self.target_identity == commit.target_identity,
            "Native Draft verification feedback belongs to another target executor; commit only the target that verified this active proposal"
        );
        anyhow::ensure!(
            commit.history.starts_with(self.context) && commit.materialized >= self.context.len(),
            "Native Draft verification feedback does not extend the proposed context; preserve the exact committed target prefix"
        );
        let accepted = commit.materialized - self.context.len();
        anyhow::ensure!(
            accepted <= self.tokens.len()
                && commit.history[self.context.len()..commit.materialized]
                    == self.tokens[..accepted]
                && commit.history.len() - self.context.len()
                    <= self
                        .tokens
                        .len()
                        .checked_add(1)
                        .context("Native Draft proposal width overflow")?,
            "Native Draft verification feedback materialized a prefix outside this proposal; provide the actual accepted target inputs and deferred selected token"
        );
        // This is branch execution from a real capsule, never a fork recipe.
        // Recreate the same prefill/one-token invocation boundaries so RNG and
        // other semantic participants advance only along the committed branch.
        self.rollback()?;
        self.undo = Some(self.physical.capture_undo()?);
        self.physical.sync_context(self.context, self.control)?;
        for &token in &commit.history[self.context.len()..commit.materialized] {
            self.physical.forward(&[token], self.control)?;
        }
        self.undo = None;
        Ok(())
    }
}
impl Drop for NativeDraftProposal<'_, '_> {
    fn drop(&mut self) {
        let _ = self.rollback();
    }
}

mod loader;
pub(crate) use loader::NativeDraftLoadResources;

#[cfg(test)]
mod tests;

mod portable;
pub(crate) use portable::{NativeDraftPortableLayout, ValidatedNativeDraftPortableLayout};
