//! Native proposal/verification controller for authored speculative blocks.
//!
//! The default target path selects and compares real next-token logits one
//! input at a time. It never advances a rejected hypothesis into target KV,
//! recurrent state or semantic kernels. Batched verification additionally
//! requires an explicit prefix-equivalence declaration and participants that
//! can project the accepted prefix. Every path retains the final selected token
//! as an unmaterialized continuation and shares the ordinary stop policy.
//!
//! Requests with speculation disabled keep the ordinary Native decode loop.

pub(crate) mod dflash2;
pub(crate) mod dynamic_k;
pub(crate) mod eagle3;
pub(crate) mod gguf_mtp;
mod scoped_mtp;
pub(crate) use scoped_mtp::{
    NativeMtpPortableLayout, NativeMtpState, NativeScopedMtpProposer,
    ValidatedNativeMtpPortableLayout, read_mtp_portable, validate_mtp_portable,
};

use crate::config::{FinishReason, GenerateOptions, GenerateResult, GenerateTokenCallback};
use crate::decode_loop::{
    DecodeLoopState, commit_selected_token, finish_result, reached_context_limit,
};
use crate::logits::{ProcessorChain, TokenId};
use crate::native_decode::sequence_state::{MaterializedPosition, SequenceState};
use crate::native_decode::{NativeCpuVerifyTail, NativeDecodeSession, NativeReplayBoundary};
use crate::sampling::sample_greedy;
use crate::speculative::{
    MtpEmbedder, MtpLmHead, MtpProposer, NgramProposer, ProposalPrefix, SpeculativeProposal,
    SpeculativeProposer, SpeculativeProposerContext, SpeculativeStats, argmax,
};
use anyhow::Context;
use nxrt_model_io::Tokenizer;

/// The driver still owns provisional proposer mutations until Engine admits
/// the complete replacement history. This phase cannot publish output.
pub(crate) struct PendingNativeBufferedGeneration {
    output: NativeBufferedOutput,
    execution: NativeSpeculativeExecution,
    prompt_len: usize,
}
struct NativeBufferedOutput {
    result: GenerateResult,
    publications: crate::pipeline::PreparedNativePublications,
    authority: crate::engine::NativeTurnOutputAuthority,
    runtime: std::rc::Rc<crate::pipeline::WorkflowRuntime>,
}
/// All fallible map sealing completed before physical commit. Only the matching
/// successful turn can turn this candidate into persistent session state.
pub(crate) struct PreparedNativeBufferedGeneration {
    output: NativeBufferedOutput,
    map: Option<crate::speculative::ngram_checkpoint::PreparedNgramPublication>,
}
impl PendingNativeBufferedGeneration {
    pub(crate) fn result(&self) -> &GenerateResult {
        &self.output.result
    }
    pub(crate) fn result_mut(&mut self) -> &mut GenerateResult {
        &mut self.output.result
    }
    pub(crate) fn prepare_history(
        self,
        history: &crate::TokenIds,
    ) -> anyhow::Result<PreparedNativeBufferedGeneration> {
        let expected = self
            .prompt_len
            .checked_add(self.output.result.token_ids.len())
            .context("Native buffered history length overflow; reduce the prompt/output budget")?;
        anyhow::ensure!(
            history.len() == expected && history.ends_with(&self.output.result.token_ids),
            "Native buffered replacement history does not match its admitted prompt length and generated token suffix; retain the exact history prepared for this response before committing"
        );
        let (_, checkpoint) = self.execution.seal_ngram(history.clone())?;
        let map = checkpoint.map(|checkpoint| {
            crate::speculative::ngram_checkpoint::PreparedNgramPublication::new(
                checkpoint,
                self.output.authority.clone(),
            )
        });
        Ok(PreparedNativeBufferedGeneration {
            output: self.output,
            map,
        })
    }
}
impl PreparedNativeBufferedGeneration {
    pub(crate) fn complete(
        self,
        committed: crate::engine::NativeCommittedTurn,
    ) -> anyhow::Result<(
        GenerateResult,
        Option<crate::speculative::ngram_checkpoint::CommittedNgramCheckpoint>,
    )> {
        anyhow::ensure!(
            self.output.authority.matches(&committed),
            "Native buffered output belongs to another physical turn; retain its admitted Native participant until successful completion"
        );
        let map = self.map.map(|map| map.commit(&committed)).transpose()?;
        self.output.publications.publish(&self.output.runtime)?;
        Ok((self.output.result, map))
    }
}

pub(crate) fn verification_width(
    draft_width: usize,
    remaining_tokens: usize,
    remaining_context: usize,
) -> usize {
    draft_width.min(remaining_tokens).min(remaining_context)
}

/// Outer speculative token loop bound to a single [`NativeDecodeSession`].
///
/// Peer to the plain [`NativeDecodeSession::generate_with_callback`] loop; it
/// owns the token loop itself because it cannot use the single-token declared
/// loop, whose
/// backend contract is one token per step.
pub(crate) struct NativeSpeculativeDriver<'a> {
    session: &'a mut NativeDecodeSession,
    execution: NativeSpeculativeExecution,
}

/// Persistent proposer and phase counters. It owns no physical session borrow;
/// a streaming quantum borrows the session only while advancing its block.
pub(crate) struct NativeSpeculativeExecution {
    proposer: NativeProposer,
    /// Maximum draft width proposed per verify pass.
    draft_width: usize,
    /// Adaptive dynamic-`k` controller adjusting proposal width per step.
    dynamic_k: dynamic_k::DynamicDraftWidth,
    /// Cumulative per-phase timings, accumulated across blocks and reported
    /// once when `ONNX_GENAI_PROFILE_SPEC_PHASES` is set. They live on the
    /// driver rather than on one block because the figure a reader wants is
    /// the generation's, and a block does not know it is the last.
    t_base: f64,
    t_propose: f64,
    t_verify: f64,
    t_commit: f64,
    n_base: usize,
    n_verify: usize,
}

impl NativeSpeculativeExecution {
    fn from_proposer(proposer: NativeProposer, draft_width: usize, allow_cooldown: bool) -> Self {
        let draft_width = draft_width.max(1);
        Self {
            proposer,
            draft_width,
            dynamic_k: dynamic_k::DynamicDraftWidth::new(draft_width, allow_cooldown),
            t_base: 0.0,
            n_base: 0,
            t_propose: 0.0,
            t_verify: 0.0,
            n_verify: 0,
            t_commit: 0.0,
        }
    }

    pub(crate) fn gguf_mtp(
        runner: std::sync::Arc<std::sync::Mutex<gguf_mtp::GgufMtpRunner>>,
        draft_width: usize,
    ) -> Self {
        Self::from_proposer(NativeProposer::GgufMtp(runner), draft_width, true)
    }

    pub(crate) fn dflash2(
        runner: std::sync::Arc<std::sync::Mutex<dflash2::DFlash2Runner>>,
        draft_width: usize,
    ) -> Self {
        Self::from_proposer(NativeProposer::DFlash2(runner), draft_width, true)
    }

    pub(crate) fn dmtp(
        mtp: std::sync::Arc<std::sync::Mutex<gguf_mtp::GgufMtpRunner>>,
        dflash2: std::sync::Arc<std::sync::Mutex<dflash2::DFlash2Runner>>,
        draft_width: usize,
    ) -> Self {
        Self::from_proposer(NativeProposer::Dmtp { mtp, dflash2 }, draft_width, true)
    }

    pub(crate) fn gguf_eagle3(
        runner: std::sync::Arc<std::sync::Mutex<eagle3::GgufEagle3Runner>>,
        draft_width: usize,
    ) -> Self {
        Self::from_proposer(NativeProposer::GgufEagle3(runner), draft_width, false)
    }

    pub(crate) fn eagle(
        model: std::rc::Rc<crate::engine::native_eagle::NativeEagleExecutor>,
        draft_width: usize,
    ) -> Self {
        Self::from_proposer(NativeProposer::Eagle(model), draft_width, false)
    }
    pub(crate) fn draft(
        model: std::sync::Arc<crate::engine::native_proposer::NativeDraftExecutor>,
        draft_width: usize,
    ) -> Self {
        Self::from_proposer(NativeProposer::Draft(model), draft_width, false)
    }
    pub(crate) fn mtp(
        proposer: NativeScopedMtpProposer,
        target: crate::engine::ValidatedNativeMtpTarget,
        hidden_size: usize,
        draft_width: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            hidden_size > 0,
            "Native MTP proposer requires a positive declared target hidden width; correct the MTP metadata"
        );
        Ok(Self::from_proposer(
            NativeProposer::Mtp {
                proposer,
                target,
                hidden_size,
            },
            draft_width,
            false,
        ))
    }
    pub(crate) fn prompt_lookup(
        ngram: usize,
        max_tokens: usize,
        draft_width: usize,
    ) -> anyhow::Result<Self> {
        Ok(Self::from_proposer(
            NativeProposer::PromptLookup(NgramProposer::new(ngram, max_tokens)?),
            draft_width,
            true,
        ))
    }
    pub(crate) fn ngram_simple(config: crate::config::NgramSimpleConfig, width: usize) -> Self {
        Self::from_proposer(
            NativeProposer::NgramSimple(crate::speculative::NgramSimpleProposer::new(config)),
            width.min(config.size_m() + 1).max(1),
            true,
        )
    }
    pub(crate) fn ngram_map(
        config: crate::NgramMapConfig,
        width: usize,
        scope: crate::ProcessorAllocationScope,
        max_keys: usize,
        history: crate::TokenIds,
        prior: Option<&crate::speculative::ngram_checkpoint::NgramCheckpoint>,
    ) -> anyhow::Result<Self> {
        Ok(Self::from_proposer(
            NativeProposer::NgramMap(
                crate::speculative::ngram_map::proposer::NativeMapProposer::new(
                    config,
                    scope,
                    max_keys,
                    history,
                    prior.and_then(crate::speculative::ngram_checkpoint::NgramCheckpoint::as_map),
                )?,
            ),
            width.min(config.draft_width().get() + 1).max(1),
            false,
        ))
    }

    pub(crate) fn ngram_mod(
        config: crate::NgramModConfig,
        width: usize,
        scope: crate::ProcessorAllocationScope,
        history: crate::TokenIds,
        prior: Option<&crate::speculative::ngram_checkpoint::NgramCheckpoint>,
    ) -> anyhow::Result<Self> {
        Ok(Self::from_proposer(
            NativeProposer::NgramMod(
                crate::speculative::ngram_mod::proposer::NativeModProposer::new(
                    config,
                    scope,
                    history,
                    prior.and_then(crate::speculative::ngram_checkpoint::NgramCheckpoint::as_mod),
                )?,
            ),
            width.min(config.maximum_draft().get() + 1).max(1),
            false,
        ))
    }

    pub(crate) fn seal_ngram(
        self,
        history: crate::TokenIds,
    ) -> anyhow::Result<(
        Self,
        Option<crate::speculative::ngram_checkpoint::NgramCheckpoint>,
    )> {
        match self.proposer {
            NativeProposer::NgramMap(map) => {
                let (map, checkpoint) = map.seal(history)?;
                Ok((
                    Self {
                        proposer: NativeProposer::NgramMap(map),
                        ..self
                    },
                    Some(crate::speculative::ngram_checkpoint::NgramCheckpoint::Map(
                        checkpoint,
                    )),
                ))
            }
            NativeProposer::NgramMod(proposer) => {
                let (proposer, checkpoint) = proposer.seal(history)?;
                Ok((
                    Self {
                        proposer: NativeProposer::NgramMod(proposer),
                        ..self
                    },
                    Some(crate::speculative::ngram_checkpoint::NgramCheckpoint::Mod(
                        checkpoint,
                    )),
                ))
            }
            proposer => Ok((Self { proposer, ..self }, None)),
        }
    }
    pub(crate) fn event_bound(&self) -> anyhow::Result<usize> {
        self.draft_width
            .checked_add(1)
            .context("Native speculative batch width overflow; reduce the configured draft width")
    }
}

/// Existing opaque proposers keep their exact backing funded until the draft
/// is dropped. The ngram-simple path uses governed primitive storage directly.
struct OpaqueNativeProposal {
    tokens: Vec<TokenId>,
    _admission: crate::ProcessorExternalAdmission,
}
struct NativeProposal {
    storage: NativeProposalStorage,
    prefix: ProposalPrefix,
}
enum NativeProposalStorage {
    Owned(crate::TokenIds),
    Opaque(OpaqueNativeProposal),
}
impl NativeProposal {
    fn owned(tokens: crate::TokenIds, prefix: ProposalPrefix) -> Self {
        Self {
            storage: NativeProposalStorage::Owned(tokens),
            prefix,
        }
    }
}
impl std::ops::Deref for NativeProposal {
    type Target = [TokenId];
    fn deref(&self) -> &Self::Target {
        match &self.storage {
            NativeProposalStorage::Owned(tokens) => tokens,
            NativeProposalStorage::Opaque(proposal) => &proposal.tokens,
        }
    }
}
fn admit_opaque_native_proposal(
    chain: &ProcessorChain,
    width: usize,
) -> anyhow::Result<crate::ProcessorExternalAdmission> {
    let bytes = width
        .checked_mul(std::mem::size_of::<TokenId>())
        .context("Native proposal payload overflow; reduce draft width")?;
    chain.allocation_scope().reserve_external(u64::try_from(bytes)?, crate::ProcessorAllocationRole::Scratch).context("admit Native opaque proposal backing before allocation/physical commit; reduce draft width or release Host headroom")
}
fn own_opaque_native_proposal(
    proposal: SpeculativeProposal,
    mut admission: crate::ProcessorExternalAdmission,
) -> anyhow::Result<NativeProposal> {
    let SpeculativeProposal { tokens, prefix, .. } = proposal;
    let bytes = tokens
        .capacity()
        .checked_mul(std::mem::size_of::<TokenId>())
        .context("Native proposal actual capacity overflow")?;
    anyhow::ensure!(
        u64::try_from(bytes)? <= admission.bytes(),
        "Native opaque proposer capacity {} exceeded its admitted {} bytes; retain its bounded-width contract",
        bytes,
        admission.bytes()
    );
    admission.shrink_to(u64::try_from(bytes)?);
    Ok(NativeProposal {
        prefix,
        storage: NativeProposalStorage::Opaque(OpaqueNativeProposal {
            tokens,
            _admission: admission,
        }),
    })
}

enum NativeIndependentModel {
    Draft(std::sync::Arc<crate::engine::native_proposer::NativeDraftExecutor>),
    Eagle(std::rc::Rc<crate::engine::native_eagle::NativeEagleExecutor>),
}
impl NativeIndependentModel {
    fn proposal_width(&self, context: usize, width: usize) -> anyhow::Result<usize> {
        match self {
            Self::Draft(model) => model.proposal_width(context, width),
            Self::Eagle(_) => Ok(width),
        }
    }
    fn prepare<'e, 'c>(
        &'e self,
        context: &'c [TokenId],
        width: usize,
        seed: TokenId,
        target: &NativeDecodeSession,
        control: Option<&'c crate::GenerationControl>,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<NativeIndependentProposal<'e, 'c>> {
        match self {
            Self::Draft(model) => {
                let admission = scope.reserve_external(
                    u64::try_from(std::mem::size_of::<
                        crate::engine::native_proposer::NativeDraftProposal<'_, '_>,
                    >())?,
                    crate::ProcessorAllocationRole::Scratch,
                )?;
                let proposal = model.prepare_proposal(context, width, target, control)?;
                Ok(NativeIndependentProposal::Draft(
                    FundedNativeDraftProposal {
                        proposal: Box::new(proposal),
                        admission,
                    },
                ))
            }
            Self::Eagle(model) => model
                .prepare_proposal(context, width, seed, target, control)
                .map(NativeIndependentProposal::Eagle),
        }
    }
}
struct FundedNativeDraftProposal<'e, 'c> {
    proposal: Box<crate::engine::native_proposer::NativeDraftProposal<'e, 'c>>,
    admission: crate::ProcessorExternalAdmission,
}
impl FundedNativeDraftProposal<'_, '_> {
    fn tokens(&self) -> &crate::TokenIds {
        self.proposal.tokens()
    }
    fn abort(self) -> anyhow::Result<()> {
        let Self {
            proposal,
            admission,
        } = self;
        let result = abort_native_draft_box(proposal);
        drop(admission);
        result
    }
    fn commit_verified(
        self,
        history: &[TokenId],
        target: &NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let feedback = crate::engine::native_proposer::NativeVerifiedProposerCommit::from_target(
            history, target,
        )?;
        let Self {
            proposal,
            admission,
        } = self;
        let result = commit_native_draft_box(proposal, feedback);
        drop(admission);
        result
    }
}
// These call frames finish destroying the heap guard before its caller
// releases the separate descriptor admission, including on error/unwind.
fn abort_native_draft_box(
    proposal: Box<crate::engine::native_proposer::NativeDraftProposal<'_, '_>>,
) -> anyhow::Result<()> {
    (*proposal).abort()
}
fn commit_native_draft_box(
    proposal: Box<crate::engine::native_proposer::NativeDraftProposal<'_, '_>>,
    feedback: crate::engine::native_proposer::NativeVerifiedProposerCommit<'_>,
) -> anyhow::Result<()> {
    (*proposal).commit_verified(feedback)
}
enum NativeIndependentProposal<'e, 'c> {
    Mtp(scoped_mtp::NativeMtpProposal),
    Draft(FundedNativeDraftProposal<'e, 'c>),
    Eagle(crate::engine::native_eagle::NativeEagleProposal<'e, 'c>),
}

enum SpeculativeTargetUndo {
    Exact(SequenceState),
    Complete(NativeReplayBoundary),
}

impl SpeculativeTargetUndo {
    fn capture(
        target: &mut NativeDecodeSession,
        context: &crate::TokenIds,
    ) -> anyhow::Result<Option<Self>> {
        anyhow::ensure!(
            context.len() == target.current_len(),
            "Native speculative target context has {} tokens at materialized position {}; fold the pending input before opening a proposal",
            context.len(),
            target.current_len(),
        );
        if SequenceState::eligible(target)? {
            Ok(Some(Self::Exact(SequenceState::capture(
                target,
                context.clone(),
            )?)))
        } else if target.supports_past_snapshots() {
            Ok(Some(Self::Complete(target.capture_replay_boundary()?)))
        } else {
            // Device-backed owners use the enclosing turn's device-aware undo.
            Ok(None)
        }
    }

    fn restore(&self, target: &mut NativeDecodeSession) -> anyhow::Result<()> {
        match self {
            Self::Exact(state) => state.restore_unpublished_proposal(target),
            Self::Complete(state) => target.restore_replay_boundary(state),
        }
    }
}

/// Joint proof from the actual target cursor and the active proposal's exact
/// token trace. A selected-but-pending token need not match the proposal.
struct VerifiedTargetBranch<'a> {
    history: &'a [TokenId],
    base: MaterializedPosition,
    materialized: MaterializedPosition,
}

impl<'a> VerifiedTargetBranch<'a> {
    fn from_target(
        target: &NativeDecodeSession,
        context: &[TokenId],
        proposed: &[TokenId],
        history: &'a [TokenId],
    ) -> anyhow::Result<Self> {
        let materialized = MaterializedPosition(target.current_len());
        anyhow::ensure!(
            history.starts_with(context)
                && matches!(history.len().checked_sub(materialized.0), Some(0 | 1))
                && history.len() - context.len() <= proposed.len(),
            "Native verified branch does not extend its exact proposal context with at most one pending selection; discard the unpublished branch"
        );
        let inputs = history.get(context.len()..materialized.0).context(
            "Native target moved behind its materialized proposal context; restore its exact boundary",
        )?;
        anyhow::ensure!(
            proposed.starts_with(inputs),
            "Native target materialized input outside its active proposal trace; discard the unpublished target and proposer branches"
        );
        Ok(Self {
            history,
            base: MaterializedPosition(context.len()),
            materialized,
        })
    }
}

impl NativeIndependentProposal<'_, '_> {
    fn tokens(&self) -> &crate::TokenIds {
        match self {
            Self::Mtp(proposal) => proposal.tokens(),
            Self::Draft(proposal) => proposal.tokens(),
            Self::Eagle(proposal) => proposal.tokens(),
        }
    }
    fn abort(self) -> anyhow::Result<()> {
        match self {
            Self::Mtp(proposal) => proposal.abort(),
            Self::Draft(proposal) => proposal.abort(),
            Self::Eagle(proposal) => proposal.abort(),
        }
    }
    fn commit_verified(
        self,
        branch: VerifiedTargetBranch<'_>,
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let history = branch.history;
        match self {
            Self::Mtp(proposal) => proposal.commit_verified(branch, target),
            Self::Draft(proposal) => proposal.commit_verified(history, target),
            Self::Eagle(proposal) => proposal.commit_verified(history, target),
        }
    }
}

enum NativeProposer {
    Eagle(std::rc::Rc<crate::engine::native_eagle::NativeEagleExecutor>),
    Draft(std::sync::Arc<crate::engine::native_proposer::NativeDraftExecutor>),
    PromptLookup(NgramProposer),
    NgramSimple(crate::speculative::NgramSimpleProposer),
    NgramMap(crate::speculative::ngram_map::proposer::NativeMapProposer),
    NgramMod(crate::speculative::ngram_mod::proposer::NativeModProposer),
    /// Qwen4Exp GGUF Native MTP sidecar from the Engine's hot-switchable proposer pool.
    GgufMtp(std::sync::Arc<std::sync::Mutex<gguf_mtp::GgufMtpRunner>>),
    /// DFlash2 parallel block-diffusion sidecar from the Engine's proposer pool.
    DFlash2(std::sync::Arc<std::sync::Mutex<dflash2::DFlash2Runner>>),
    /// Cooperative DMTP: Qwen4 Native MTP proposes token #1, seeding DFlash2's
    /// causal parallel block `[anchor, d_1, MASK, ...]` for tokens `2..=K`.
    Dmtp {
        mtp: std::sync::Arc<std::sync::Mutex<gguf_mtp::GgufMtpRunner>>,
        dflash2: std::sync::Arc<std::sync::Mutex<dflash2::DFlash2Runner>>,
    },
    /// GGUF EAGLE-3 1-layer sidecar from the Engine's proposer pool.
    GgufEagle3(std::sync::Arc<std::sync::Mutex<eagle3::GgufEagle3Runner>>),
    /// MTP self-speculation: the generic [`MtpProposer`] (ORT MTP head +
    /// shared target embedding / LM head) proposes `guaranteed + K` tokens from
    /// the native target's last hidden state. `hidden_size` is the expected
    /// seed width (`hc_mult * hidden`) used to fail fast on a metadata/model
    /// mismatch before the proposer runs.
    Mtp {
        proposer: NativeScopedMtpProposer,
        target: crate::engine::ValidatedNativeMtpTarget,
        hidden_size: usize,
    },
}

impl<'a> NativeSpeculativeDriver<'a> {
    /// Build a prompt-lookup driver over `session`.
    pub(crate) fn new_prompt_lookup(
        session: &'a mut NativeDecodeSession,
        ngram: usize,
        max_tokens: usize,
        draft_width: usize,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            session,
            execution: NativeSpeculativeExecution::prompt_lookup(
                ngram,
                max_tokens,
                draft_width.max(1),
            )?,
        })
    }

    pub(crate) fn new_ngram_simple(
        session: &'a mut NativeDecodeSession,
        config: crate::config::NgramSimpleConfig,
        width: usize,
    ) -> Self {
        Self {
            session,
            execution: NativeSpeculativeExecution::ngram_simple(config, width),
        }
    }
    pub(crate) fn from_execution(
        session: &'a mut NativeDecodeSession,
        execution: NativeSpeculativeExecution,
    ) -> Self {
        Self { session, execution }
    }
    pub(crate) fn into_execution(self) -> NativeSpeculativeExecution {
        self.execution
    }

    /// Setup does not reset or prefill: the Engine's admitted participant owns
    /// physical prefix preparation, including rollback of setup failures.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_stream_cursor(
        &mut self,
        runtime: &crate::pipeline::WorkflowRuntime,
        publication_destination: &crate::pipeline::WorkflowRuntime,
        prompt: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        state: DecodeLoopState,
        pending: Vec<TokenId>,
        stats: &mut SpeculativeStats,
        control: &crate::GenerationControl,
    ) -> anyhow::Result<(
        crate::pipeline::WorkflowGenerationCursor,
        DecodeLoopState,
        Vec<TokenId>,
    )> {
        let mut block = NativeSpeculativeBlock {
            prompt_tokens: prompt,
            options,
            chain,
            tokenizer,
            prompt_len: prompt.len(),
            phase_profile: false,
            state,
            pending,
            stats,
            control: Some(control),
            callback: None,
        };
        let request = crate::pipeline::PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(prompt.to_vec()),
            options: options.clone(),
        });
        let mut host = NativeSpeculativeBlockHost {
            driver: self,
            block: &mut block,
            finished: None,
        };
        let mut node: Option<&mut dyn crate::pipeline::WorkflowNodeHost> = Some(&mut host);
        let cursor = crate::pipeline::WorkflowGenerationCursor::start_native_publications(
            runtime,
            request,
            crate::pipeline::generation::SPECULATIVE_BLOCK_CONTRACTS,
            &mut node,
            publication_destination,
            None,
        )?;
        anyhow::ensure!(
            host.finished.is_none() && host.block.state.generated_tokens.is_empty(),
            "ngram-simple setup must not select tokens outside an admitted block; declare proposal work in the loop body"
        );
        drop(host);
        Ok((cursor, block.state, block.pending))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_stream_cursor(
        &mut self,
        runtime: &crate::pipeline::WorkflowRuntime,
        cursor: &mut crate::pipeline::WorkflowGenerationCursor,
        prompt: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        state: DecodeLoopState,
        pending: Vec<TokenId>,
        stats: &mut SpeculativeStats,
        control: &crate::GenerationControl,
        callback: &mut GenerateTokenCallback<'_>,
    ) -> anyhow::Result<(DecodeLoopState, Vec<TokenId>, Option<FinishReason>)> {
        let mut block = NativeSpeculativeBlock {
            prompt_tokens: prompt,
            options,
            chain,
            tokenizer,
            prompt_len: prompt.len(),
            phase_profile: false,
            state,
            pending,
            stats,
            control: Some(control),
            callback: Some(callback),
        };
        let mut host = NativeSpeculativeBlockHost {
            driver: self,
            block: &mut block,
            finished: None,
        };
        let mut node: Option<&mut dyn crate::pipeline::WorkflowNodeHost> = Some(&mut host);
        let ran = cursor.advance(runtime, &mut node)?;
        let reason = host
            .finished
            .take()
            .map(|result| result.finish_reason)
            .or_else(|| (!ran).then_some(FinishReason::MaxTokens));
        drop(host);
        Ok((block.state, block.pending, reason))
    }

    /// Drive greedy speculative generation, streaming committed tokens to
    /// `callback` and accumulating verification diagnostics into `stats`.
    ///
    /// Admission selects deterministic verification. Prompt lookup uses the
    /// canonical sequential processor/reporting path when needed; other modes
    /// retain the raw-greedy proof required by their proposer/acceptance path.
    /// Drive greedy speculative generation through the package's loop
    /// re-authored as a proposal block.
    ///
    /// The iteration comes from `runtime`: the interpreter reads the bound, the
    /// liveness predicate and the emit from the authored document, and the
    /// body's node declares `onnx-genai.speculative-block`. This driver
    /// registers an executor for that contract, so the native propose-verify
    /// step is reached through the same seam the ORT draft-model path uses --
    /// the two are different *implementations* of one declared step, not two
    /// loops.
    ///
    /// Admission selects deterministic verification. Prompt lookup uses the
    /// canonical sequential processor/reporting path when needed; other modes
    /// retain the raw-greedy proof required by their proposer/acceptance path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate(
        self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: std::rc::Rc<crate::pipeline::WorkflowRuntime>,
        publication_destination: &crate::pipeline::WorkflowRuntime,
        authority: &crate::engine::NativeTurnOutputAuthority,
        stats: &mut SpeculativeStats,
        control: Option<&crate::GenerationControl>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<PendingNativeBufferedGeneration> {
        authority.ensure_native(self.session)?;
        if prompt_tokens.is_empty() {
            anyhow::bail!("native speculative generation requires at least one prompt token");
        }
        if let Some(ticket) = &options.execution_ticket {
            ticket.start()?;
        }
        self.session.reset()?;

        self.generate_prepared(
            prompt_tokens,
            crate::decode_loop::PreparedPrompt::Reused { tokens: 0 },
            options,
            chain,
            tokenizer,
            runtime,
            publication_destination,
            authority,
            stats,
            control,
            callback,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_prepared(
        mut self,
        prompt_tokens: &[TokenId],
        prefix: crate::decode_loop::PreparedPrompt,
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: std::rc::Rc<crate::pipeline::WorkflowRuntime>,
        publication_destination: &crate::pipeline::WorkflowRuntime,
        authority: &crate::engine::NativeTurnOutputAuthority,
        stats: &mut SpeculativeStats,
        control: Option<&crate::GenerationControl>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<PendingNativeBufferedGeneration> {
        authority.begin_staging(self.session)?;
        anyhow::ensure!(
            !prompt_tokens.is_empty() && prefix.tokens() < prompt_tokens.len(),
            "prepared speculative prompt requires a nonempty pending suffix; retain the Engine prefix admission proof"
        );
        anyhow::ensure!(
            self.session.current_len() >= prefix.tokens(),
            "prepared speculative physical prefix is shorter than its admitted proof; restore/reset the session before proposal execution"
        );
        if prefix.tokens() == 0 {
            self.session.reset()?;
        } else if self.session.current_len() > prefix.tokens() {
            self.session.rewind(prefix.tokens())?;
        }
        let mut state = DecodeLoopState::new(
            prefix.cached_tokens(),
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        state.clock.prepare_prompt(prefix);
        // Option-c native MTP verify capture: install the fixed-M (=k+1) padded
        // verify bindings + Verify graph slot ONCE per generation so the M=K
        // verify forward is captured and replayed instead of recaptured every
        // step (the pre-#1650 replays=0 pin). Idempotent and a no-op unless this
        // is an MTP proposer over a graph-enabled hybrid recurrent CUDA session
        // (`configure_verify_capture` self-guards on all of those). Greedy /
        // prompt-lookup / pure-attention / CPU paths are entirely unaffected.
        if matches!(self.execution.proposer, NativeProposer::Mtp { .. }) {
            self.session
                .configure_verify_capture(self.execution.draft_width)?;
        }

        // Env-gated per-phase timing to ground the base-decode-fusion analysis.
        // ONNX_GENAI_PROFILE_SPEC_PHASES=1 prints cumulative ms for the base
        // decode / propose / verify / commit phases at the end of generation.
        // Inert (no Instant calls) unless the env var is set.
        let phase_profile = std::env::var("ONNX_GENAI_PROFILE_SPEC_PHASES").is_ok();

        let mut block = NativeSpeculativeBlock {
            prompt_tokens,
            options,
            chain,
            tokenizer,
            prompt_len: prompt_tokens.len(),
            phase_profile,
            state,
            // Committed tokens not yet folded into the device KV cache. Mirrors
            // `NativeLoopAdapter::pending_tokens`: the plain loop also trails the
            // KV by one committed token.
            pending: prompt_tokens[prefix.tokens()..].to_vec(),
            stats,
            control,
            callback,
        };
        let request = crate::pipeline::PipelineGenerateRequest::new(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(prompt_tokens.to_vec()),
            options: options.clone(),
        });
        let mut host = NativeSpeculativeBlockHost {
            driver: &mut self,
            block: &mut block,
            finished: None,
        };
        let mut cursor = {
            let mut node: Option<&mut dyn crate::pipeline::WorkflowNodeHost> = Some(&mut host);
            crate::pipeline::WorkflowGenerationCursor::start_native_publications(
                &runtime,
                request,
                crate::pipeline::generation::SPECULATIVE_BLOCK_CONTRACTS,
                &mut node,
                publication_destination,
                None,
            )?
        };
        while {
            let mut node: Option<&mut dyn crate::pipeline::WorkflowNodeHost> = Some(&mut host);
            cursor.advance(&runtime, &mut node)?
        } {}
        let finished = host.finished.take();
        // Reported from the drive rather than from a block, because a block does
        // not know it is the last one: the declared loop may end on its own
        // bound, and a summary printed only by the token-budget branch would go
        // missing for exactly the runs a profiler was started for.
        if phase_profile {
            self.report_phase_profile();
        }
        crate::pipeline::generation::verify_emitted_tokens(
            &runtime,
            &cursor,
            &block.state.generated_tokens,
        )?;
        let result = match finished {
            Some(result) => Ok(result),
            None => finish_result(
                tokenizer,
                &block.state.generated_tokens,
                FinishReason::MaxTokens,
                block.state.prefix_cache_hit_len,
                block.state.logprobs.as_deref(),
                options,
                crate::publication_decoder::PublicationContext::from_chain(chain),
            ),
        };
        result.and_then(|mut result| {
            result.timings = block.state.clock.snapshot();
            let publications = cursor.finish_native_publications(&runtime)?;
            Ok(PendingNativeBufferedGeneration {
                output: NativeBufferedOutput {
                    result,
                    publications,
                    authority: authority.clone(),
                    runtime,
                },
                execution: self.execution,
                prompt_len: prompt_tokens.len(),
            })
        })
    }

    /// Cumulative per-phase timings for this generation.
    fn report_phase_profile(&self) {
        eprintln!(
            "spec_phases: base={:.1}ms/{} propose={:.1}ms verify={:.1}ms/{} commit={:.1}ms | \
             per_base={:.3}ms per_verify={:.3}ms",
            self.execution.t_base,
            self.execution.n_base,
            self.execution.t_propose,
            self.execution.t_verify,
            self.execution.n_verify,
            self.execution.t_commit,
            self.execution.t_base / self.execution.n_base.max(1) as f64,
            self.execution.t_verify / self.execution.n_verify.max(1) as f64,
        );
    }

    fn record_acceptance(
        &mut self,
        prefix: ProposalPrefix,
        matched: usize,
        stats: &mut SpeculativeStats,
    ) -> anyhow::Result<()> {
        let speculative_accepted = prefix.speculative_accepted(matched);
        if matches!(
            self.execution.proposer,
            NativeProposer::NgramMap(_) | NativeProposer::NgramMod(_)
        ) {
            let count = u16::try_from(speculative_accepted)
                .context("verified n-gram prefix exceeds uint16; retain its bounded draft width")?;
            match &mut self.execution.proposer {
                NativeProposer::NgramMap(map) => map.accept(count)?,
                NativeProposer::NgramMod(modulo) => modulo.accept(count)?,
                _ => unreachable!("the declared n-gram participant was matched"),
            }
        }
        stats.accepted_tokens += speculative_accepted;
        crate::execution_metrics::speculative_accepted(speculative_accepted);
        if speculative_accepted >= 2 {
            stats.multi_token_accepts += 1;
        }
        Ok(())
    }

    fn restore_verified_prefix(
        &mut self,
        base: usize,
        keep: usize,
        draft: &[TokenId],
        recurrent: Option<&crate::native_decode::RecurrentStateSnapshot>,
        conditioning: &crate::native_decode::NativeConditioningCheckpoint,
    ) -> anyhow::Result<()> {
        if let Some(recurrent) = recurrent {
            self.session
                .commit_recurrent_state_to_accepted(recurrent, base, &draft[..keep])?;
        } else if keep > 0 {
            // Refresh the final retained row's exact feature owner as well as
            // its KV length. This path has an explicit prefix-equivalence
            // declaration and no unprojectable semantic node participant.
            self.session.rewind(base + keep - 1)?;
            self.session
                .decode(&draft[keep - 1..keep], base + keep - 1)?;
        } else {
            self.session.rewind(base)?;
        }
        if keep == 0 {
            self.session.restore_conditioning_checkpoint(conditioning)?;
        }
        Ok(())
    }

    /// Select a prompt-lookup target from its actual canonical row. Each call
    /// commits feedback exactly once for the token that will be emitted; no
    /// processor or RNG is advanced along an unaccepted proposal suffix.
    fn select_target_token(
        &self,
        logits: &mut crate::logits_batch::LogitsRow,
        state: &mut DecodeLoopState,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
    ) -> anyhow::Result<TokenId> {
        if !matches!(&self.execution.proposer, NativeProposer::PromptLookup(_)) {
            return Ok(sample_greedy(logits));
        }
        self.select_target_token_with_host_chain(logits, state, prompt_tokens, options, chain)
    }

    /// Run the complete host `ProcessorChain` and canonical sampler on `logits`
    /// (used by canonical `PromptLookup` and when a live dynamic-passthrough
    /// control such as "End thinking" arms mid-generation).
    fn select_target_token_with_host_chain(
        &self,
        logits: &mut crate::logits_batch::LogitsRow,
        state: &mut DecodeLoopState,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
    ) -> anyhow::Result<TokenId> {
        let context = if chain.is_empty() {
            crate::ProcessorContext::default()
        } else {
            crate::ProcessorContext {
                prompt_tokens,
                generated_tokens: &state.generated_tokens,
                generated_text: &state.generated_text,
                step: state.step,
            }
        };
        let probabilities = crate::decode_loop::ProbabilitySnapshot::capture(
            options,
            logits,
            &state.allocation_scope,
            chain.defined_token_ids(),
        )?;
        // Match plain selection ordering: admit all processors and a writable
        // row before consuming the RNG/feedback or mutating any processor.
        let mut prepared = chain.prepare(logits.len(), &context)?;
        let writable = logits.try_mut()?;
        let token = crate::processors::select_next_token_prepared(
            writable,
            &context,
            options,
            chain,
            state.rng.value_for(options),
            &mut prepared,
        )?;
        if let (Some(probabilities), Some(records)) = (probabilities, state.logprobs.as_mut()) {
            records.push(probabilities.for_token(logits, token)?);
        }
        Ok(token)
    }

    /// No unselected token enters the target. After each accepted token the
    /// next real one-token forward supplies the next comparison. The final
    /// selected token stays pending, including full accept and stop/max paths.
    fn verify_sequential(
        &mut self,
        draft: NativeProposal,
        mut logits: crate::logits_batch::LogitsRow,
        block: &mut NativeSpeculativeBlock<'_, '_>,
        independent: Option<NativeIndependentProposal<'_, '_>>,
        context: &crate::TokenIds,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let NativeSpeculativeBlock {
            prompt_tokens,
            options,
            chain,
            tokenizer,
            prompt_len,
            phase_profile,
            ..
        } = *block;
        let control = block.control;
        let state = &mut block.state;
        let pending = &mut block.pending;
        let stats = &mut *block.stats;
        let callback = block.callback.as_deref_mut();
        let start_selected = state.generated_tokens.len();
        let stage_events = callback.is_some();
        let mut staged = NativeStagedTokenEvents::new(chain, stage_events, draft.len())?;
        let mut stage = |event| staged.push(event);
        // Independent heads can reject a verified branch after real target
        // forwards. Keep the materialized target boundary until both owners
        // have accepted, and do not deliver any staged output before then.
        let target_undo = if independent.is_some() {
            SpeculativeTargetUndo::capture(self.session, context)?
        } else {
            None
        };
        let mut independent = independent;
        let verified = crate::engine::native_state_boundary(
            "Native sequential verification",
            || {
                stats.verification_steps += 1;
                let mut matched = 0;
                let mut terminal = None;
                for (index, &candidate) in draft.iter().enumerate() {
                    let token = self.select_target_token(
                        &mut logits,
                        state,
                        prompt_tokens,
                        options,
                        chain,
                    )?;
                    let accepted = token == candidate;
                    if accepted {
                        matched += 1;
                    }
                    terminal = commit_selected_token(
                        crate::decode_loop::SelectionObservation::Deferred,
                        state,
                        prompt_tokens,
                        token,
                        options,
                        chain,
                        tokenizer,
                        if stage_events { Some(&mut stage) } else { None },
                        None,
                    )?;
                    if terminal.is_some() {
                        break;
                    }
                    let emitted = state.generated_tokens.len();
                    if !accepted
                        || index + 1 == draft.len()
                        || emitted >= options.max_new_tokens
                        || reached_context_limit(prompt_len + emitted, options.max_context)
                    {
                        pending.push(token);
                        break;
                    }
                    if let Some(control) = control {
                        control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
                    }
                    let past = self.session.current_len();
                    let _verification = crate::execution_metrics::verification(
                        crate::execution_metrics::ExecutedTokens(1),
                    );
                    state
                        .clock
                        .begin_forward(prompt_len, state.prefix_cache_hit_len);
                    let started = phase_profile.then(std::time::Instant::now);
                    let rows = self.session.decode(&[token], past)?;
                    anyhow::ensure!(
                        rows.len() == 1 && !rows[0].is_empty(),
                        "sequential Native verification requires one nonempty target logits row, received {}; repair the declared single-token decoder ABI",
                        rows.len()
                    );
                    logits = rows.into_iter().next().expect("one row was validated");
                    state.clock.finish_forward();
                    if let Some(started) = started {
                        self.execution.t_verify += started.elapsed().as_secs_f64() * 1e3;
                        self.execution.n_verify += 1;
                    }
                    state.clock.pause_work();
                    if let Some(control) = control {
                        control.check(crate::GenerationBoundary::AfterDecoderForward)?;
                    }
                    state.clock.resume_work();
                }
                state.clock.pause_work();
                if let Some(control) = control {
                    control.check(crate::GenerationBoundary::AfterVerifier)?;
                }
                state.clock.resume_work();
                if let Some(active) = independent.as_ref() {
                    let committed = crate::TokenIds::copy_from_slices(
                        chain.allocation_scope().clone(),
                        prompt_tokens,
                        &state.generated_tokens,
                        crate::ProcessorAllocationRole::Scratch,
                    )?;
                    if let Some(SpeculativeTargetUndo::Exact(state)) = &target_undo {
                        state.validate_unpublished_extension(
                            self.session,
                            MaterializedPosition(context.len()),
                            &committed,
                        )?;
                    }
                    let branch = VerifiedTargetBranch::from_target(
                        self.session,
                        context,
                        active.tokens(),
                        &committed,
                    )?;
                    let started = phase_profile.then(std::time::Instant::now);
                    let proposal = independent.take().expect("proposal is present");
                    proposal.commit_verified(branch, self.session).context(
                        "commit the actual independent Native proposer accepted-input branch before token delivery",
                    )?;
                    if let Some(started) = started {
                        self.execution.t_commit += started.elapsed().as_secs_f64() * 1e3;
                    }
                }
                Ok((terminal, matched))
            },
        );
        let (terminal, matched) = match verified {
            Ok(result) => result,
            Err(mut error) => {
                if let Some(proposal) = independent
                    && let Err(rollback) = crate::engine::native_state_boundary(
                        "Native independent proposer rollback",
                        || proposal.abort(),
                    )
                {
                    error = error.context(format!("proposer rollback also failed: {rollback:#}; restore the enclosing turn's retained owner before retrying"));
                }
                if let Some(undo) = target_undo
                    && let Err(rollback) = crate::engine::native_state_boundary(
                        "Native sequential target rollback",
                        || undo.restore(self.session),
                    )
                {
                    error = error.context(format!("target rollback also failed: {rollback:#}; the enclosing turn must restore or quarantine this owner before reuse"));
                }
                return Err(error);
            }
        };
        drop(target_undo);
        self.record_acceptance(draft.prefix, matched, stats)?;
        state.clock.record_speculative(*stats);
        staged.publish(state, start_selected, *stats, callback)?;
        if let Some(reason) = terminal {
            Ok(Some(finish_result(
                tokenizer,
                &state.generated_tokens,
                reason,
                state.prefix_cache_hit_len,
                state.logprobs.as_deref(),
                options,
                crate::publication_decoder::PublicationContext::from_chain(chain),
            )?))
        } else {
            Ok(None)
        }
    }

    /// Run one propose-verify-accept block against the native session.
    ///
    /// Exactly one iteration and nothing about the loop around it. `Ok(None)`
    /// means the block committed and generation may continue; `Ok(Some(result))`
    /// means this block reached a stop.
    fn advance_block(
        &mut self,
        block: &mut NativeSpeculativeBlock<'_, '_>,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let _rate = crate::execution_metrics::rate_step();
        let _rate_binding = _rate.enter();
        let NativeSpeculativeBlock {
            prompt_tokens,
            options,
            chain,
            tokenizer,
            prompt_len,
            phase_profile,
            ..
        } = *block;
        let control = block.control;
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
        }
        let state = &mut block.state;
        let pending = &mut block.pending;
        let stats = &mut *block.stats;
        let mut callback = block.callback.as_deref_mut();
        if state.generated_tokens.len() >= options.max_new_tokens {
            return Ok(Some(finish_result(
                tokenizer,
                &state.generated_tokens,
                FinishReason::MaxTokens,
                state.prefix_cache_hit_len,
                state.logprobs.as_deref(),
                options,
                crate::publication_decoder::PublicationContext::from_chain(chain),
            )?));
        }
        let context_len = prompt_len + state.generated_tokens.len();
        if reached_context_limit(context_len, options.max_context) {
            return Ok(Some(finish_result(
                tokenizer,
                &state.generated_tokens,
                FinishReason::Length,
                state.prefix_cache_hit_len,
                state.logprobs.as_deref(),
                options,
                crate::publication_decoder::PublicationContext::from_chain(chain),
            )?));
        }

        let first_forward = !state.clock.has_finished_prompt();
        // Single-forward `[anchor, d_1..d_K]` speculative loop for hybrid
        // decoders with zero-replay verify traces: eliminates the redundant
        // per-step S=1 base forward (-8.6 ms/step on Qwen4 Metal).
        if !first_forward
            && pending.len() == 1
            && self.can_use_single_forward_verify(options, chain)?
        {
            return self.advance_single_forward_block(block);
        }

        // Fold the trailing committed token(s) into the KV and read the
        // target's next-token distribution for the first uncommitted position.
        if first_forward && let Some(control) = control {
            control.report_prompt_progress(
                state
                    .clock
                    .initial_progress(prompt_len, state.prefix_cache_hit_len),
            )?;
            control.check(crate::GenerationBoundary::BeforeWorkflowNode)?;
        }
        match &mut self.execution.proposer {
            NativeProposer::NgramMap(map) => map.prepare_quantum()?,
            NativeProposer::NgramMod(modulo) => modulo.prepare_quantum()?,
            _ => {}
        }
        let past = self.session.current_len();
        state
            .clock
            .begin_forward(prompt_len, state.prefix_cache_hit_len);
        let t0 = phase_profile.then(std::time::Instant::now);
        let _base_phase = crate::execution_metrics::phase(if first_forward {
            crate::execution_metrics::ExecutionClass::Prompt
        } else {
            crate::execution_metrics::ExecutionClass::Speculative
        });
        let use_single_forward = self.can_use_single_forward_verify(options, chain)?;
        let progress_scope = first_forward.then_some(control).flatten().map(|control| {
            let initial = state
                .clock
                .initial_progress(prompt_len, state.prefix_cache_hit_len);
            crate::decode_loop::PrefillProgressScope {
                total: prompt_len,
                cache: state.prefix_cache_hit_len,
                base_processed: initial.processed,
                base_elapsed: initial.elapsed,
                started: std::time::Instant::now(),
                control: control.clone(),
            }
        });
        let mut base_logits = self
            .session
            .with_prefill_progress(progress_scope, |session| {
                if first_forward && use_single_forward {
                    session
                        .decode_next_logits(pending, past)
                        .and_then(|mut batch| {
                            batch
                                .pop()
                                .context("native speculative prefill produced no base logits")
                        })
                } else {
                    session.decode(pending, past).and_then(|mut batch| {
                        batch
                            .pop()
                            .context("native speculative decode produced no base logits")
                    })
                }
            })?;
        anyhow::ensure!(
            !base_logits.is_empty(),
            "native speculative target returned an empty logits vocabulary for its base forward; export nonempty next-token logits"
        );
        if let Some(t0) = t0 {
            self.execution.t_base += t0.elapsed().as_secs_f64() * 1e3;
            self.execution.n_base += 1;
        }
        state.clock.finish_forward();
        state.clock.pause_work();
        drop(_base_phase);
        let _speculative_phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Speculative);
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::AfterDecoderForward)?;
            if first_forward {
                control.report_prompt_progress(crate::pipeline::PromptProgress {
                    total: prompt_len,
                    cache: state.prefix_cache_hit_len,
                    processed: prompt_len,
                    elapsed: state
                        .clock
                        .snapshot()
                        .context(
                            "native speculative prompt timing is unavailable after its forward",
                        )?
                        .prompt_elapsed,
                })?;
            }
            control.check(crate::GenerationBoundary::BeforeProposer)?;
        }
        state.clock.resume_work();
        pending.clear();
        let base = self.session.current_len();
        debug_assert_eq!(base, context_len);

        // On Step 0 (prompt prefill) for a single-forward verify decoder, emit
        // the first token immediately, sync stateful sidecars (e.g. GGUF MTP
        // KV cache) on the prompt hidden rows, and hand `[t_0]` as the anchor
        // to Step 1 so every decode step runs strictly one `[anchor, d_1..d_K]`
        // forward.
        if first_forward && use_single_forward {
            match &self.execution.proposer {
                NativeProposer::GgufMtp(runner) => {
                    let (h_rows, h_data) = self.session.last_mtp_hidden_rows().context(
                        "GGUF MTP requires trunk mtp_hidden_state output; load trunk with MTP/hot-switch taps enabled",
                    )?;
                    anyhow::ensure!(
                        h_rows == prompt_tokens.len(),
                        "GGUF MTP prefill hidden rows ({h_rows}) != prompt_tokens ({})",
                        prompt_tokens.len()
                    );
                    runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                        .prefill(prompt_tokens, h_data)?;
                }
                NativeProposer::DFlash2(runner) => {
                    let (t_rows, t_data) = self.session.last_tap_features().context(
                        "DFlash2 requires trunk hidden_tap_features output; load trunk with DFlash2 taps enabled",
                    )?;
                    anyhow::ensure!(
                        t_rows == prompt_tokens.len(),
                        "DFlash2 prefill tap rows ({t_rows}) != prompt_tokens ({})",
                        prompt_tokens.len()
                    );
                    let mut guard = runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?;
                    guard.reset();
                    guard.inject(t_data, 0, t_rows)?;
                }
                NativeProposer::Dmtp { mtp, dflash2 } => {
                    let (h_rows, h_data) = self
                        .session
                        .last_mtp_hidden_rows()
                        .context("DMTP requires trunk mtp_hidden_state output")?;
                    let (t_rows, t_data) = self
                        .session
                        .last_tap_features()
                        .context("DMTP requires trunk hidden_tap_features output")?;
                    anyhow::ensure!(
                        h_rows == prompt_tokens.len() && t_rows == prompt_tokens.len(),
                        "DMTP prefill rows mismatch: mtp={h_rows}, taps={t_rows}, prompt={}",
                        prompt_tokens.len()
                    );
                    mtp.lock()
                        .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                        .prefill(prompt_tokens, h_data)?;
                    let mut df = dflash2
                        .lock()
                        .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?;
                    df.reset();
                    df.inject(t_data, 0, t_rows)?;
                }
                NativeProposer::GgufEagle3(runner) => {
                    let (t_rows, t_data) = self
                        .session
                        .last_tap_features()
                        .context("GGUF EAGLE-3 requires trunk hidden_tap_features output")?;
                    anyhow::ensure!(
                        t_rows == prompt_tokens.len(),
                        "GGUF EAGLE-3 prefill tap rows ({t_rows}) != prompt_tokens ({})",
                        prompt_tokens.len()
                    );
                    runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GGUF EAGLE-3 runner lock poisoned"))?
                        .prefill(prompt_tokens, t_data)?;
                }
                _ => {}
            }
            let token = if !chain.all_dynamic_passthrough_idle() {
                self.select_target_token_with_host_chain(
                    &mut base_logits,
                    state,
                    prompt_tokens,
                    options,
                    chain,
                )?
            } else if options.selects_greedily() {
                sample_greedy(&base_logits)
            } else {
                let params = nxrt_ort::DeviceSampleParams {
                    temperature: options.temperature,
                    top_k: options.top_k,
                    top_p: options.top_p,
                    min_p: options.min_p,
                    greedy: false,
                    rng_value: state.rng.value_for(options),
                    temperature_last: crate::processors::device_portable_temperature_last(chain)
                        .unwrap_or(false),
                };
                crate::native_decode::sample_slice_f32(&base_logits, &params)
            };
            if let Some(reason) = commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                state,
                prompt_tokens,
                token,
                options,
                chain,
                tokenizer,
                callback.as_deref_mut(),
                None,
            )? {
                return Ok(Some(finish_result(
                    tokenizer,
                    &state.generated_tokens,
                    reason,
                    state.prefix_cache_hit_len,
                    state.logprobs.as_deref(),
                    options,
                    crate::publication_decoder::PublicationContext::from_chain(chain),
                )?));
            }
            pending.push(token);
            return Ok(None);
        }

        let remaining_tokens = options.max_new_tokens - state.generated_tokens.len();
        let remaining_context = options
            .max_context
            .map(|limit| limit.saturating_sub(context_len))
            .unwrap_or(remaining_tokens);
        let width = if matches!(
            self.execution.proposer,
            NativeProposer::NgramMap(_) | NativeProposer::NgramMod(_)
        ) {
            // Upstream's id_last is already counted as emitted when its map
            // drafts. Here the guaranteed seed is still provisional. Reserve
            // both that seed and the target bonus before copying candidates:
            // seeded verify width = 1 + min(M, remaining - 2). Width one takes
            // the ordinary greedy path without invoking the map draft callback.
            verification_width(
                self.execution.draft_width,
                remaining_tokens.saturating_sub(1),
                remaining_context.saturating_sub(1),
            )
            .max(1)
        } else {
            verification_width(
                self.execution.draft_width,
                remaining_tokens,
                remaining_context,
            )
        };
        debug_assert!(width > 0);

        let context_tokens = crate::TokenIds::copy_from_slices(
            chain.allocation_scope().clone(),
            prompt_tokens,
            &state.generated_tokens,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        let tp = phase_profile.then(std::time::Instant::now);
        // The cloned immutable model handle outlives its physical proposal
        // guard, while verification may mutably borrow the target decoder.
        let independent_model = match &self.execution.proposer {
            NativeProposer::Draft(model) => Some(NativeIndependentModel::Draft(model.clone())),
            NativeProposer::Eagle(model) => Some(NativeIndependentModel::Eagle(model.clone())),
            _ => None,
        };
        let independent_width = independent_model
            .as_ref()
            .map(|model| model.proposal_width(context_tokens.len(), width))
            .transpose()?
            .unwrap_or(width);
        let mut independent = if independent_width == 0 {
            None
        } else {
            independent_model
                .as_ref()
                .map(|model| {
                    model.prepare(
                        &context_tokens,
                        independent_width,
                        sample_greedy(&base_logits),
                        self.session,
                        control,
                        chain.allocation_scope(),
                    )
                })
                .transpose()?
        };
        let draft = match &mut self.execution.proposer {
            NativeProposer::Eagle(_) => NativeProposal::owned(
                independent
                    .as_ref()
                    .map_or_else(crate::TokenIds::empty, |proposal| proposal.tokens().clone()),
                ProposalPrefix::GuaranteedSeed,
            ),
            NativeProposer::Draft(_) => NativeProposal::owned(
                independent
                    .as_ref()
                    .map_or_else(crate::TokenIds::empty, |proposal| proposal.tokens().clone()),
                ProposalPrefix::Speculative,
            ),
            NativeProposer::PromptLookup(proposer) => {
                let admission = admit_opaque_native_proposal(chain, width)?;
                let proposer_context = SpeculativeProposerContext {
                    width,
                    context_tokens: &context_tokens,
                    generated_tokens: &state.generated_tokens,
                    generated_text: &state.generated_text,
                    first_step: state.step,
                    options,
                    chain,
                    target_hidden: None,
                    target_hidden_layers: None,
                    guaranteed_token: None,
                };
                own_opaque_native_proposal(proposer.propose(&proposer_context)?, admission)?
            }
            NativeProposer::NgramSimple(proposer) => {
                let guaranteed = sample_greedy(&base_logits);
                let seeded = crate::TokenIds::copy_from_slices(
                    chain.allocation_scope().clone(),
                    &context_tokens,
                    &[guaranteed],
                    crate::ProcessorAllocationRole::Scratch,
                )?;
                let context = SpeculativeProposerContext {
                    width: width.saturating_sub(1),
                    context_tokens: &seeded,
                    generated_tokens: &state.generated_tokens,
                    generated_text: &state.generated_text,
                    first_step: state.step,
                    options,
                    chain,
                    target_hidden: None,
                    target_hidden_layers: None,
                    guaranteed_token: Some(guaranteed),
                };
                let proposal = proposer.proposal_tokens(&context);
                if proposal.is_empty() {
                    NativeProposal::owned(crate::TokenIds::empty(), ProposalPrefix::Speculative)
                } else {
                    NativeProposal::owned(
                        crate::TokenIds::copy_from_slices(
                            chain.allocation_scope().clone(),
                            &[guaranteed],
                            proposal,
                            crate::ProcessorAllocationRole::Scratch,
                        )?,
                        ProposalPrefix::GuaranteedSeed,
                    )
                }
            }
            NativeProposer::NgramMap(map) => {
                let guaranteed = sample_greedy(&base_logits);
                // No speculative capacity means no upstream draft callback or
                // feedback. The ordinary target step still emits its seed.
                if width <= 1 {
                    NativeProposal::owned(crate::TokenIds::empty(), ProposalPrefix::Speculative)
                } else {
                    let range = map.draft(&context_tokens, guaranteed)?;
                    let count = range.len().min(width - 1);
                    if count == 0 {
                        NativeProposal::owned(crate::TokenIds::empty(), ProposalPrefix::Speculative)
                    } else {
                        NativeProposal::owned(
                            crate::TokenIds::copy_from_slices(
                                chain.allocation_scope().clone(),
                                &[guaranteed],
                                &context_tokens[range.start..range.start + count],
                                crate::ProcessorAllocationRole::Scratch,
                            )?,
                            ProposalPrefix::GuaranteedSeed,
                        )
                    }
                }
            }
            NativeProposer::NgramMod(modulo) => {
                let guaranteed = sample_greedy(&base_logits);
                if width <= 1 {
                    NativeProposal::owned(crate::TokenIds::empty(), ProposalPrefix::Speculative)
                } else {
                    let proposal = modulo.draft(&context_tokens, guaranteed)?;
                    let count = proposal.tokens().len().min(width - 1);
                    if count == 0 {
                        NativeProposal::owned(crate::TokenIds::empty(), ProposalPrefix::Speculative)
                    } else {
                        NativeProposal::owned(
                            crate::TokenIds::copy_from_slices(
                                chain.allocation_scope().clone(),
                                &[guaranteed],
                                &proposal.tokens()[..count],
                                crate::ProcessorAllocationRole::Scratch,
                            )?,
                            ProposalPrefix::GuaranteedSeed,
                        )
                    }
                }
            }
            NativeProposer::GgufMtp(_) => {
                anyhow::bail!(
                    "GGUF MTP requires prefix-equivalent target verification, mtp_hidden_state, and either verify traces or a restorable host snapshot; use the matching Native target without top_logprobs or switch to plain decoding"
                );
            }
            NativeProposer::DFlash2(_) => {
                anyhow::bail!(
                    "DFlash2 sidecar requires single-forward verify with bounded verify trajectories; ensure trunk exports verify traces and hidden_tap_features"
                );
            }
            NativeProposer::Dmtp { .. } => {
                anyhow::bail!(
                    "DMTP requires single-forward verify with bounded verify trajectories, mtp_hidden_state, and hidden_tap_features"
                );
            }
            NativeProposer::GgufEagle3(_) => {
                anyhow::bail!(
                    "GGUF EAGLE-3 sidecar requires single-forward verify with bounded verify trajectories and hidden_tap_features"
                );
            }
            NativeProposer::Mtp {
                proposer,
                target,
                hidden_size,
            } => {
                target.validate(self.session)?;
                let admission = admit_opaque_native_proposal(chain, width)?;
                let mut prepared = proposer.prepare_target(self.session, &context_tokens)?;
                let target_hidden = self.session.primary_conditioning().with_context(|| {
                    "native MTP proposer requires the target decoder's declared hidden output; the target forward produced no hidden state"
                })?;
                if target_hidden.len() != *hidden_size {
                    anyhow::bail!(
                        "native target hidden output has width {}, but MTP metadata declares hc_mult * hidden = {}; fix speculative.target_hidden_size / hc_mult",
                        target_hidden.len(),
                        hidden_size
                    );
                }
                let guaranteed = TokenId::try_from(
                    argmax(&base_logits).context("native target logits were empty")?,
                )
                .context("native target token id exceeds u32 range")?;
                let proposer_context = SpeculativeProposerContext {
                    width,
                    context_tokens: &context_tokens,
                    generated_tokens: &state.generated_tokens,
                    generated_text: &state.generated_text,
                    first_step: state.step,
                    options,
                    chain,
                    target_hidden: None,
                    target_hidden_layers: None,
                    guaranteed_token: Some(guaranteed),
                };
                let proposal = prepared.propose_from_target(self.session, proposer_context)?;
                let tokens = crate::TokenIds::copy_from_slices(
                    chain.allocation_scope().clone(),
                    &proposal.tokens,
                    &[],
                    crate::ProcessorAllocationRole::Scratch,
                )?;
                prepared.set_tokens(tokens.clone());
                independent = Some(NativeIndependentProposal::Mtp(prepared));
                // The temporary opaque proposal dies before its separate
                // admission, while the verification guard owns typed tokens.
                drop(proposal);
                drop(admission);
                NativeProposal::owned(tokens, ProposalPrefix::GuaranteedSeed)
            }
        };
        anyhow::ensure!(
            draft.len() <= width,
            "Native proposal exceeds its admitted verification width; retain the declared bounded-width proposer contract"
        );
        let proposed = draft.prefix.speculative_len(draft.len())?;
        stats.proposed_tokens += proposed;
        crate::execution_metrics::speculative_proposed(proposed);
        if let Some(tp) = tp {
            self.execution.t_propose += tp.elapsed().as_secs_f64() * 1e3;
        }
        state.clock.pause_work();
        if let Some(control) = control
            && let Err(error) = control.check(crate::GenerationBoundary::AfterProposer)
        {
            if let Some(proposal) = independent
                && let Err(rollback) = proposal.abort()
            {
                return Err(error.context(format!("Native Draft proposal abort also failed: {rollback:#}; the enclosing full turn must restore its retained source before retry")));
            }
            return Err(error);
        }
        state.clock.resume_work();

        if draft.is_empty() {
            // No proposal: fall back to a single plain greedy step. Worst case
            // is "no regression", never a slowdown (design §10).
            let token =
                self.select_target_token(&mut base_logits, state, prompt_tokens, options, chain)?;
            state.clock.resume_work();
            if let Some(reason) = commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                state,
                prompt_tokens,
                token,
                options,
                chain,
                tokenizer,
                callback.as_deref_mut(),
                None,
            )? {
                return Ok(Some(finish_result(
                    tokenizer,
                    &state.generated_tokens,
                    reason,
                    state.prefix_cache_hit_len,
                    state.logprobs.as_deref(),
                    options,
                    crate::publication_decoder::PublicationContext::from_chain(chain),
                )?));
            }
            pending.push(token);
            return Ok(None);
        }

        // Independent graph state has no generic prefix projection. Keep
        // exact one-token target verification even when the target permits a
        // faster prefix-equivalent batch; existing proposers keep that path.
        let canonical_prompt_lookup =
            matches!(&self.execution.proposer, NativeProposer::PromptLookup(_))
                && (!chain.supports_raw_greedy_speculation() || options.top_logprobs.is_some());
        if independent.is_some()
            || canonical_prompt_lookup
            || !self.session.batch_verification_is_admitted()?
        {
            return self.verify_sequential(draft, base_logits, block, independent, &context_tokens);
        }
        stats.verification_steps += 1;

        let base_conditioning = self.session.capture_conditioning_checkpoint();

        // Live channel observers keep their existing eager delivery path.
        let can_defer = callback.is_none()
            || chain.channel_delivery() == crate::text_publication::ChannelDelivery::CommitOnly;
        let tv = phase_profile.then(std::time::Instant::now);
        let _verification = crate::execution_metrics::verification(
            crate::execution_metrics::ExecutedTokens(draft.len()),
        );
        let compact = if can_defer {
            self.session.stage_cpu_verify_tail(&draft, base)?
        } else {
            None
        };
        let (rows, compact_tail, recurrent_snapshot) = match compact {
            Some((rows, tail)) => (rows, Some(tail), None),
            None => {
                // Eager verification overwrites the recurrent state before
                // acceptance or stop selection is known.
                let snapshot = if self.session.has_recurrent_state() {
                    Some(self.session.snapshot_recurrent_state()?)
                } else {
                    None
                };
                (self.session.decode_verify(&draft, base)?, None, snapshot)
            }
        };
        drop(_verification);
        anyhow::ensure!(
            rows.len() == draft.len(),
            "native speculative verification returned {} logits row(s) for {} draft tokens; export per-position target logits or set num_speculative_tokens=1 for a last-token-only decoder",
            rows.len(),
            draft.len()
        );
        for (index, row) in rows.iter().enumerate() {
            anyhow::ensure!(
                row.len() == base_logits.len(),
                "native speculative verification logits row {index} has vocabulary width {}, but the base forward has {}; export consistent target logits for every draft position",
                row.len(),
                base_logits.len()
            );
        }
        if let Some(tv) = tv {
            self.execution.t_verify += tv.elapsed().as_secs_f64() * 1e3;
            self.execution.n_verify += 1;
        }
        state.clock.pause_work();
        if let Some(control) = control {
            control.check(crate::GenerationBoundary::AfterVerifier)?;
        }
        state.clock.resume_work();

        // ==== WP3 device-accept seam ====
        // Host argmax over the [K+1, vocab] rows. `target_tokens[idx]` is the
        // target's greedy token for output position `base + idx`:
        //   idx == 0 -> base_logits (committed prefix -> next token)
        //   idx  > 0 -> rows[idx - 1] (draft[idx-1] -> next token)
        // WP3 replaces this block with a single device `argmax_rows` launch
        // over the [K+1, vocab] device logits, returning these K+1 ids without
        // copying host logits. The accept / rewind / commit logic below is
        // unchanged and does not need to know which side produced the ids.
        let target_count = rows
            .len()
            .checked_add(1)
            .context("Native verify target count overflow; reduce draft width")?;
        let mut target_tokens = crate::TokenIdsBuilder::new(
            chain.allocation_scope().clone(),
            target_count,
            crate::ProcessorAllocationRole::Scratch,
        );
        target_tokens.push(sample_greedy(&base_logits))?;
        for row in &rows {
            target_tokens.push(sample_greedy(row))?;
        }

        let mut accepted = 0usize;
        while accepted < draft.len() && target_tokens[accepted] == draft[accepted] {
            accepted += 1;
        }
        // The free bonus token: the target's own pick at the first mismatch
        // (or, when every draft token is accepted, the extra token verify
        // yields at position base + K).
        let bonus = target_tokens[accepted];

        self.record_acceptance(draft.prefix, accepted, stats)?;
        state.clock.record_speculative(*stats);

        if let Some(tail) = compact_tail {
            return self.finish_compact_block(block, tail, &draft[..accepted], bonus);
        }

        // Roll the device KV back to the committed length: accepted draft
        // columns stay resident, unaccepted columns are dropped, and the bonus
        // token trails in `pending` (fed on the next step). For a hybrid
        // recurrent decoder the KV prefix-slice alone would leave the
        // destructive GDN/conv state stranded at `base + K`; commit it to
        // exactly the accepted prefix instead (snapshot restore + accepted-
        // token re-advance), which also performs the KV rewind. See #1598.
        //
        // Approach-B fast path (full accept): when EVERY draft token is
        // accepted, the eager verify forward already advanced BOTH the KV
        // (`base + K`) and the destructive GDN/conv recurrent state by exactly
        // those `K == accepted` tokens, and the committed length equals the
        // current length — so there is nothing to roll back. Skip the KV
        // rewind, the snapshot restore, AND the accepted-token re-advance
        // entirely: the verify's own post-state IS the committed state. This
        // removes the redundant re-advance target forwards on the majority of
        // steps (every multi-token accept). The snapshot is still taken before
        // the verify because acceptance is only known after it; it is simply
        // unused on this path. Only a PARTIAL accept (`accepted < draft.len()`)
        // needs the snapshot→restore→re-advance rebuild to a shorter prefix.
        let tc = phase_profile.then(std::time::Instant::now);
        if accepted == draft.len() {
            debug_assert_eq!(
                self.session.current_len(),
                base + accepted,
                "full-accept commit: verify must leave KV + state at base + accepted"
            );
        } else {
            match recurrent_snapshot.as_ref() {
                Some(snapshot) => self.session.commit_recurrent_state_to_accepted(
                    snapshot,
                    base,
                    &draft[..accepted],
                )?,
                None => self.session.rewind(base + accepted)?,
            }
        }
        if let Some(tc) = tc {
            self.execution.t_commit += tc.elapsed().as_secs_f64() * 1e3;
        }

        // Commit accepted draft tokens followed by the bonus, honoring the
        // same per-token `max_new_tokens` / context-limit / EOS / stop
        // semantics as the plain loop. A mid-run stop returns immediately and
        // never emits past the stopping token.
        let mut commit_iter = draft[..accepted]
            .iter()
            .copied()
            .chain(std::iter::once(bonus))
            .enumerate();
        let mut last_selection = None;
        for (idx, token) in commit_iter.by_ref() {
            let is_bonus = idx == accepted;
            if state.generated_tokens.len() >= options.max_new_tokens {
                // Token budget reached mid-run: stop here. The outer loop's
                // top-of-iteration check emits `MaxTokens`; `pending` is empty
                // so no zero-length decode occurs.
                break;
            }
            if is_bonus {
                // The accepted draft width was pre-capped by `remaining_context`,
                // so only the bonus can reach the context limit.
                let context_now = prompt_len + state.generated_tokens.len();
                if reached_context_limit(context_now, options.max_context) {
                    break;
                }
            }
            last_selection = Some((idx, token));
            state.clock.resume_work();
            let mut finalize_stop_prefix = |reason: Option<&FinishReason>| -> anyhow::Result<()> {
                if reason.is_some() && !is_bonus {
                    self.restore_verified_prefix(base, idx, &draft, recurrent_snapshot.as_ref(), &base_conditioning)
                        .with_context(|| format!("restore actual Native selected-token lag at stop {idx}/{accepted} before publication"))?;
                }
                Ok(())
            };
            if let Some(reason) = commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                state,
                prompt_tokens,
                token,
                options,
                chain,
                tokenizer,
                callback.as_deref_mut(),
                Some(&mut finalize_stop_prefix),
            )? {
                return Ok(Some(finish_result(
                    tokenizer,
                    &state.generated_tokens,
                    reason,
                    state.prefix_cache_hit_len,
                    state.logprobs.as_deref(),
                    options,
                    crate::publication_decoder::PublicationContext::from_chain(chain),
                )?));
            }
            if is_bonus {
                pending.push(token);
            }
        }
        if let Some((index, token)) = last_selection
            && index < accepted
        {
            self.restore_verified_prefix(base, index, &draft, recurrent_snapshot.as_ref(), &base_conditioning)
                .context("preserve the final selected-token lag after Native output/context budget truncates a verified block")?;
            pending.push(token);
        }
        Ok(None)
    }

    fn can_use_single_forward_verify(
        &mut self,
        options: &GenerateOptions,
        chain: &ProcessorChain,
    ) -> anyhow::Result<bool> {
        let sampling_ok = if options.selects_greedily() {
            chain.supports_raw_greedy_speculation_static()
        } else {
            options.temperature > 0.0 && chain.has_static_device_transforms()
        };
        let can_restore_verified_prefix =
            if matches!(self.execution.proposer, NativeProposer::GgufMtp(_)) {
                self.session.gguf_mtp_target_is_admitted()?
            } else {
                self.session.has_verify_trajectories()
                    && self.session.batch_verification_is_admitted()?
            };
        Ok(can_restore_verified_prefix
            && sampling_ok
            && options.top_logprobs.is_none()
            && matches!(
                self.execution.proposer,
                NativeProposer::NgramSimple(_)
                    | NativeProposer::PromptLookup(_)
                    | NativeProposer::GgufMtp(_)
                    | NativeProposer::DFlash2(_)
                    | NativeProposer::Dmtp { .. }
                    | NativeProposer::GgufEagle3(_)
            ))
    }

    /// Unified single-forward speculative step: proposes `[d_1..d_K]` from the
    /// already-emitted anchor token `pending[0]`, verifies `[anchor, d_1..d_K]`
    /// in ONE `S = 1 + K` target forward, commits state directly to
    /// `base + 1 + accepted` via step trajectories or snapshot and replay, and emits
    /// `[d_1..d_accepted, bonus]` with `pending = [bonus]`.
    fn advance_single_forward_block(
        &mut self,
        block: &mut NativeSpeculativeBlock<'_, '_>,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let NativeSpeculativeBlock {
            prompt_tokens,
            options,
            chain,
            tokenizer,
            prompt_len,
            phase_profile,
            ..
        } = *block;
        let control = block.control;
        let state = &mut block.state;
        let pending = &mut block.pending;
        let stats = &mut *block.stats;
        let mut callback = block.callback.as_deref_mut();

        let anchor = pending[0];
        let base = self.session.current_len();
        let context_len = prompt_len + state.generated_tokens.len();
        debug_assert_eq!(base + 1, context_len);

        let remaining_tokens = options.max_new_tokens - state.generated_tokens.len();
        let remaining_context = options
            .max_context
            .map(|limit| limit.saturating_sub(context_len))
            .unwrap_or(remaining_tokens);
        let max_verify_draft =
            (nxrt_mobius::gguf::MAX_VERIFY_TRAJECTORY_STEPS as usize).saturating_sub(1);
        let hard_cap = self
            .execution
            .draft_width
            .min(remaining_tokens.saturating_sub(1))
            .min(remaining_context.saturating_sub(1))
            .min(max_verify_draft);
        // If a live dynamic-passthrough control (e.g. "End thinking") fired
        // mid-generation, force a single host-processed step instead of
        // drafting past the closing boundary.
        let live_control_active = !chain.all_dynamic_passthrough_idle();
        let max_draft = if live_control_active {
            0
        } else {
            self.execution.dynamic_k.next_k(hard_cap)
        };

        let context_tokens = crate::TokenIds::copy_from_slices(
            chain.allocation_scope().clone(),
            prompt_tokens,
            &state.generated_tokens,
            crate::ProcessorAllocationRole::Scratch,
        )?;
        if let Some(control) = control {
            state.clock.pause_work();
            control.check(crate::GenerationBoundary::BeforeProposer)?;
            state.clock.resume_work();
        }
        let tp = phase_profile.then(std::time::Instant::now);
        let draft_tokens: Vec<TokenId> = if max_draft == 0 {
            Vec::new()
        } else {
            match &mut self.execution.proposer {
                NativeProposer::NgramSimple(proposer) => {
                    let ctx = SpeculativeProposerContext {
                        width: max_draft,
                        context_tokens: &context_tokens,
                        generated_tokens: &state.generated_tokens,
                        generated_text: &state.generated_text,
                        first_step: state.step,
                        options,
                        chain,
                        target_hidden: None,
                        target_hidden_layers: None,
                        guaranteed_token: Some(anchor),
                    };
                    proposer.proposal_tokens(&ctx).to_vec()
                }
                NativeProposer::PromptLookup(proposer) => {
                    let ctx = SpeculativeProposerContext {
                        width: max_draft,
                        context_tokens: &context_tokens,
                        generated_tokens: &state.generated_tokens,
                        generated_text: &state.generated_text,
                        first_step: state.step,
                        options,
                        chain,
                        target_hidden: None,
                        target_hidden_layers: None,
                        guaranteed_token: Some(anchor),
                    };
                    proposer.propose(&ctx)?.tokens
                }
                NativeProposer::GgufMtp(runner) => {
                    let (tokens, _) = runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                        .draft(anchor, base, max_draft)?;
                    tokens
                }
                NativeProposer::DFlash2(runner) => runner
                    .lock()
                    .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?
                    .draft(anchor, base, max_draft)?,
                NativeProposer::Dmtp { mtp, dflash2 } => {
                    // Step 1: Qwen4 Native MTP produces high-accuracy token #1
                    // in ONE fused forward (no speculative MTP rollback).
                    let (mtp_toks, _) = mtp
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                        .draft(anchor, base, 1)?;
                    let d1 = mtp_toks.first().copied();
                    // Step 2: DFlash2 fills remaining positions in parallel,
                    // conditioned on `[anchor, d_1, MASK, ...]`.
                    dflash2
                        .lock()
                        .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?
                        .draft_with_seed(anchor, d1, base, max_draft)?
                }
                NativeProposer::GgufEagle3(runner) => runner
                    .lock()
                    .map_err(|_| anyhow::anyhow!("GGUF EAGLE-3 runner lock poisoned"))?
                    .draft(anchor, base, max_draft)?,
                _ => Vec::new(),
            }
        };
        if let Some(tp) = tp {
            self.execution.t_propose += tp.elapsed().as_secs_f64() * 1e3;
        }
        if let Some(control) = control {
            state.clock.pause_work();
            control.check(crate::GenerationBoundary::AfterProposer)?;
            state.clock.resume_work();
        }
        pending.clear();

        if draft_tokens.is_empty() {
            // No draft proposed (e.g. dynamic-k cooldown, N-gram miss, live
            // reasoning control, or final token): run a single plain S=1 step
            // on `anchor` and keep stateful sidecars synchronized.
            let _spec_phase = crate::execution_metrics::phase(
                crate::execution_metrics::ExecutionClass::Speculative,
            );
            state
                .clock
                .begin_forward(prompt_len, state.prefix_cache_hit_len);
            let t0 = phase_profile.then(std::time::Instant::now);
            let token = if live_control_active {
                let mut row = self
                    .session
                    .decode_next_logits(&[anchor], base)?
                    .pop()
                    .context("native single-forward live-control fallback produced no logits")?;
                self.select_target_token_with_host_chain(
                    &mut row,
                    state,
                    prompt_tokens,
                    options,
                    chain,
                )?
            } else if options.selects_greedily() {
                crate::decode::DecodeBackend::decode_argmax(self.session, &[anchor], base)?
                    .context("native single-forward fallback produced no argmax token")?
            } else {
                let params = nxrt_ort::DeviceSampleParams {
                    temperature: options.temperature,
                    top_k: options.top_k,
                    top_p: options.top_p,
                    min_p: options.min_p,
                    greedy: false,
                    rng_value: state.rng.value_for(options),
                    temperature_last: crate::processors::device_portable_temperature_last(chain)
                        .unwrap_or(false),
                };
                self.session.decode_single_sampled(anchor, base, &params)?
            };
            if let Some(t0) = t0 {
                self.execution.t_base += t0.elapsed().as_secs_f64() * 1e3;
                self.execution.n_base += 1;
            }
            state.clock.finish_forward();
            match &self.execution.proposer {
                NativeProposer::GgufMtp(runner) => {
                    if let Some(h_row) = self.session.last_mtp_hidden() {
                        runner
                            .lock()
                            .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                            .observe_plain_step(anchor, h_row)?;
                    }
                }
                NativeProposer::DFlash2(runner) => {
                    if let Some((t_rows, t_data)) = self.session.last_tap_features()
                        && t_rows == 1
                    {
                        runner
                            .lock()
                            .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?
                            .inject(t_data, base, 1)?;
                    }
                }
                NativeProposer::Dmtp { mtp, dflash2 } => {
                    if let Some(h_row) = self.session.last_mtp_hidden() {
                        mtp.lock()
                            .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                            .observe_plain_step(anchor, h_row)?;
                    }
                    if let Some((t_rows, t_data)) = self.session.last_tap_features()
                        && t_rows == 1
                    {
                        dflash2
                            .lock()
                            .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?
                            .inject(t_data, base, 1)?;
                    }
                }
                _ => {}
            }
            if let Some(control) = control {
                state.clock.pause_work();
                control.check(crate::GenerationBoundary::AfterDecoderForward)?;
                state.clock.resume_work();
            }
            if let Some(reason) = commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                state,
                prompt_tokens,
                token,
                options,
                chain,
                tokenizer,
                callback.as_deref_mut(),
                None,
            )? {
                return Ok(Some(finish_result(
                    tokenizer,
                    &state.generated_tokens,
                    reason,
                    state.prefix_cache_hit_len,
                    state.logprobs.as_deref(),
                    options,
                    crate::publication_decoder::PublicationContext::from_chain(chain),
                )?));
            }
            pending.push(token);
            return Ok(None);
        }

        let k = draft_tokens.len();
        stats.proposed_tokens += k;
        stats.verification_steps += 1;
        crate::execution_metrics::speculative_proposed(k);

        let mut verify_batch = Vec::with_capacity(1 + k);
        verify_batch.push(anchor);
        verify_batch.extend_from_slice(&draft_tokens);

        let base_conditioning = self.session.capture_conditioning_checkpoint();
        let snapshot = if self.session.has_recurrent_state() {
            Some(self.session.snapshot_recurrent_state()?)
        } else {
            None
        };

        let _spec_phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Speculative);
        state
            .clock
            .begin_forward(prompt_len, state.prefix_cache_hit_len);
        let tv = phase_profile.then(std::time::Instant::now);
        let _verification = crate::execution_metrics::verification(
            crate::execution_metrics::ExecutedTokens(verify_batch.len()),
        );
        let rows = self.session.decode_verify(&verify_batch, base)?;
        drop(_verification);
        state.clock.finish_forward();
        if let Some(tv) = tv {
            self.execution.t_verify += tv.elapsed().as_secs_f64() * 1e3;
            self.execution.n_verify += 1;
        }
        anyhow::ensure!(
            rows.len() == verify_batch.len(),
            "native single-forward verify returned {} logits rows for {} tokens",
            rows.len(),
            verify_batch.len()
        );
        if let Some(control) = control {
            state.clock.pause_work();
            control.check(crate::GenerationBoundary::AfterVerifier)?;
            state.clock.resume_work();
        }

        // Recheck live dynamic-passthrough control (e.g. "End thinking") after
        // the GPU verify forward completes: if armed mid-forward, reject draft
        // proposals and select from row 0 through the full host ProcessorChain.
        let (accepted, bonus) = if !chain.all_dynamic_passthrough_idle() {
            let mut row0 = crate::logits_batch::LogitsRow::from_host_row(rows[0].to_vec());
            let bonus = self.select_target_token_with_host_chain(
                &mut row0,
                state,
                prompt_tokens,
                options,
                chain,
            )?;
            (0usize, bonus)
        } else if options.selects_greedily() {
            let mut accepted = 0usize;
            while accepted < k && sample_greedy(&rows[accepted]) == draft_tokens[accepted] {
                accepted += 1;
            }
            (accepted, sample_greedy(&rows[accepted]))
        } else {
            let temperature_last =
                crate::processors::device_portable_temperature_last(chain).unwrap_or(false);
            let mut params = nxrt_ort::DeviceSampleParams {
                temperature: options.temperature,
                top_k: options.top_k,
                top_p: options.top_p,
                min_p: options.min_p,
                greedy: false,
                rng_value: 0.0,
                temperature_last,
            };
            let mut accepted = 0usize;
            let mut bonus = None;
            while accepted < k {
                let accept_draw = state.rng.value_for(options);
                let resample_draw = state.rng.value_for(options);
                match crate::native_decode::verify_draft_stochastic_f32(
                    &rows[accepted],
                    draft_tokens[accepted],
                    &params,
                    accept_draw,
                    resample_draw,
                ) {
                    crate::native_decode::StochasticVerifyOutcome::Accepted => {
                        accepted += 1;
                    }
                    crate::native_decode::StochasticVerifyOutcome::Rejected { bonus: token } => {
                        bonus = Some(token);
                        break;
                    }
                }
            }
            let bonus = match bonus {
                Some(token) => token,
                None => {
                    params.rng_value = state.rng.value_for(options);
                    crate::native_decode::sample_slice_f32(&rows[k], &params)
                }
            };
            (accepted, bonus)
        };

        self.execution.dynamic_k.observe(k, accepted);
        stats.accepted_tokens += accepted;
        crate::execution_metrics::speculative_accepted(accepted);
        state.clock.record_speculative(*stats);

        // Snapshot the exact target `mtp_hidden_state` rows `[0..=accepted]`
        // directly from the verify forward before state commit/rewind so
        // stateful sidecars always receive exact target hidden states.
        let verify_mtp_hidden: Option<Vec<f32>> = if matches!(
            self.execution.proposer,
            NativeProposer::GgufMtp(_) | NativeProposer::Dmtp { .. }
        ) {
            let (h_rows, h_data) = self
                .session
                .last_mtp_hidden_rows()
                .context("GGUF MTP/DMTP verify missing trunk mtp_hidden_state rows")?;
            anyhow::ensure!(
                h_rows == verify_batch.len(),
                "GGUF MTP/DMTP verify hidden rows ({h_rows}) != verify_batch ({})",
                verify_batch.len()
            );
            let width = h_data.len() / h_rows;
            Some(h_data[..(1 + accepted) * width].to_vec())
        } else {
            None
        };
        let verify_tap_features: Option<Vec<f32>> = if matches!(
            self.execution.proposer,
            NativeProposer::DFlash2(_)
                | NativeProposer::Dmtp { .. }
                | NativeProposer::GgufEagle3(_)
        ) {
            let (t_rows, t_data) = self
                .session
                .last_tap_features()
                .context("DFlash2/DMTP/EAGLE-3 verify missing trunk hidden_tap_features rows")?;
            anyhow::ensure!(
                t_rows == verify_batch.len(),
                "DFlash2/DMTP/EAGLE-3 verify tap rows ({t_rows}) != verify_batch ({})",
                verify_batch.len()
            );
            let width = t_data.len() / t_rows;
            Some(t_data[..(1 + accepted) * width].to_vec())
        } else {
            None
        };

        let tc = phase_profile.then(std::time::Instant::now);
        if accepted == k {
            self.session.clear_verify_traces();
        } else {
            match snapshot.as_ref() {
                Some(snap) => self.session.commit_recurrent_state_to_accepted(
                    snap,
                    base,
                    &verify_batch[..1 + accepted],
                )?,
                None => self.session.rewind(base + 1 + accepted)?,
            }
        }
        match &self.execution.proposer {
            NativeProposer::GgufMtp(runner) => {
                if let Some(h_data) = verify_mtp_hidden.as_deref() {
                    runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                        .accept(base, &draft_tokens[..accepted], h_data)?;
                }
            }
            NativeProposer::DFlash2(runner) => {
                if let Some(t_data) = verify_tap_features.as_deref() {
                    runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?
                        .inject(t_data, base, 1 + accepted)?;
                }
            }
            NativeProposer::Dmtp { mtp, dflash2 } => {
                if let Some(h_data) = verify_mtp_hidden.as_deref() {
                    mtp.lock()
                        .map_err(|_| anyhow::anyhow!("GGUF MTP runner lock poisoned"))?
                        .accept(base, &draft_tokens[..accepted], h_data)?;
                }
                if let Some(t_data) = verify_tap_features.as_deref() {
                    dflash2
                        .lock()
                        .map_err(|_| anyhow::anyhow!("DFlash2 runner lock poisoned"))?
                        .inject(t_data, base, 1 + accepted)?;
                }
            }
            NativeProposer::GgufEagle3(runner) => {
                if let Some(t_data) = verify_tap_features.as_deref() {
                    runner
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GGUF EAGLE-3 runner lock poisoned"))?
                        .accept(base, &draft_tokens[..accepted], t_data)?;
                }
            }
            _ => {}
        }
        if let Some(tc) = tc {
            self.execution.t_commit += tc.elapsed().as_secs_f64() * 1e3;
        }
        tracing::debug!(
            proposed = k,
            accepted,
            zero_replay_commits = self.session.verify_trace_commits(),
            "native single-forward speculative verify step"
        );

        let mut last_selection = None;
        for (idx, token) in draft_tokens[..accepted]
            .iter()
            .copied()
            .chain(std::iter::once(bonus))
            .enumerate()
        {
            let is_bonus = idx == accepted;
            if state.generated_tokens.len() >= options.max_new_tokens {
                break;
            }
            if is_bonus {
                let context_now = prompt_len + state.generated_tokens.len();
                if reached_context_limit(context_now, options.max_context) {
                    break;
                }
            }
            last_selection = Some((idx, token));
            let mut finalize_stop_prefix = |reason: Option<&FinishReason>| -> anyhow::Result<()> {
                if reason.is_some() && !is_bonus {
                    self.restore_verified_prefix(
                        base,
                        1 + idx,
                        &verify_batch,
                        snapshot.as_ref(),
                        &base_conditioning,
                    )?;
                }
                Ok(())
            };
            if let Some(reason) = commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                state,
                prompt_tokens,
                token,
                options,
                chain,
                tokenizer,
                callback.as_deref_mut(),
                Some(&mut finalize_stop_prefix),
            )? {
                return Ok(Some(finish_result(
                    tokenizer,
                    &state.generated_tokens,
                    reason,
                    state.prefix_cache_hit_len,
                    state.logprobs.as_deref(),
                    options,
                    crate::publication_decoder::PublicationContext::from_chain(chain),
                )?));
            }
            if is_bonus {
                pending.push(token);
            }
        }
        if let Some((idx, token)) = last_selection
            && idx < accepted
        {
            self.restore_verified_prefix(
                base,
                1 + idx,
                &verify_batch,
                snapshot.as_ref(),
                &base_conditioning,
            )?;
            pending.push(token);
        }
        Ok(None)
    }

    fn finish_compact_block(
        &mut self,
        block: &mut NativeSpeculativeBlock<'_, '_>,
        tail: NativeCpuVerifyTail<'_>,
        accepted: &[TokenId],
        bonus: TokenId,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let NativeSpeculativeBlock {
            prompt_tokens,
            options,
            chain,
            tokenizer,
            prompt_len,
            phase_profile,
            ..
        } = *block;
        let state = &mut block.state;
        let callback = block.callback.as_deref_mut();
        let start = state.generated_tokens.len();
        let slots = accepted
            .len()
            .checked_add(1)
            .context("Native compact selection event count overflow; reduce draft width")?;
        let stage_events = callback.is_some();
        let mut staged = NativeStagedTokenEvents::new(chain, stage_events, slots)?;
        let mut stage = |event| staged.push(event);
        let mut terminal = None;
        for (index, token) in accepted
            .iter()
            .copied()
            .chain(std::iter::once(bonus))
            .enumerate()
        {
            let selected = state.generated_tokens.len();
            if selected >= options.max_new_tokens
                || (index == accepted.len()
                    && reached_context_limit(prompt_len + selected, options.max_context))
            {
                break;
            }
            state.clock.resume_work();
            terminal = commit_selected_token(
                crate::decode_loop::SelectionObservation::Deferred,
                state,
                prompt_tokens,
                token,
                options,
                chain,
                tokenizer,
                if stage_events { Some(&mut stage) } else { None },
                None,
            )?;
            if terminal.is_some() {
                break;
            }
        }
        // The last selected token stays unmaterialized, even if it matches
        // and stops selection before the bonus.
        let selected = state.generated_tokens.len() - start;
        let keep = accepted.len().min(selected.checked_sub(1).context(
            "Native compact verification selected no token at an admitted step; retry from the committed boundary",
        )?);
        state.clock.resume_work();
        let tc = phase_profile.then(std::time::Instant::now);
        self.session.finish_cpu_verify_tail(tail, keep)?;
        if let Some(tc) = tc {
            self.execution.t_commit += tc.elapsed().as_secs_f64() * 1e3;
        }
        if terminal.is_none() {
            block.pending.push(
                *state
                    .generated_tokens
                    .last()
                    .expect("selected token was validated"),
            );
        }
        staged.publish(state, start, *block.stats, callback)?;
        if let Some(reason) = terminal {
            return Ok(Some(finish_result(
                tokenizer,
                &state.generated_tokens,
                reason,
                state.prefix_cache_hit_len,
                state.logprobs.as_deref(),
                options,
                crate::publication_decoder::PublicationContext::from_chain(chain),
            )?));
        }
        Ok(None)
    }
}

struct NativeStagedTokenEvents {
    events: Vec<crate::GenerateToken>,
    _admission: Option<crate::processor_memory::ProcessorExternalAdmission>,
}

impl NativeStagedTokenEvents {
    fn new(chain: &ProcessorChain, enabled: bool, max: usize) -> anyhow::Result<Self> {
        let mut events = Vec::new();
        let admission = if enabled {
            let bytes = max
                .checked_mul(std::mem::size_of::<crate::GenerateToken>())
                .context(
                    "Native provisional token-event descriptor size overflow; reduce draft width",
                )?;
            let admission = chain
                .allocation_scope()
                .reserve_external(u64::try_from(bytes)?, crate::ProcessorAllocationRole::Scratch)
                .context("admit Native provisional token-event descriptors; release Host headroom or reduce draft width")?;
            events.try_reserve_exact(max).context(
                "reserve admitted Native provisional token-event slots before verification",
            )?;
            anyhow::ensure!(
                events.capacity() <= max,
                "Native provisional token-event backing exceeds its descriptor admission; retry with exact-capacity storage"
            );
            Some(admission)
        } else {
            None
        };
        Ok(Self {
            events,
            _admission: admission,
        })
    }

    fn push(&mut self, event: crate::GenerateToken) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.events.len() < self.events.capacity(),
            "Native deferred selection exceeded its admitted event slots; reduce draft width and report the selection contract"
        );
        self.events.push(event);
        Ok(())
    }

    fn publish(
        self,
        state: &mut DecodeLoopState,
        start_selected: usize,
        stats: SpeculativeStats,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<()> {
        // The last event observes the complete physical branch; earlier
        // events retain their own selection timestamps.
        state.clock.pause_work();
        let completed_timings = state.clock.snapshot();
        let last_event = self.events.len().checked_sub(1);
        if let Some(callback) = callback {
            for (index, mut event) in self.events.into_iter().enumerate() {
                crate::execution_metrics::predicted(start_selected + index == 0);
                if Some(index) == last_event {
                    event.timings = completed_timings;
                } else if let Some(timings) = event.timings.as_mut() {
                    timings.speculative = Some(stats);
                }
                callback(event)?;
            }
        } else {
            for index in start_selected..state.generated_tokens.len() {
                crate::execution_metrics::predicted(index == 0);
            }
        }
        Ok(())
    }
}

/// Everything one native proposal block needs, carried between iterations.
struct NativeSpeculativeBlock<'a, 'callback> {
    prompt_tokens: &'a [TokenId],
    options: &'a GenerateOptions,
    chain: &'a ProcessorChain,
    tokenizer: &'a Tokenizer,
    prompt_len: usize,
    phase_profile: bool,
    state: DecodeLoopState,
    pending: Vec<TokenId>,
    stats: &'a mut SpeculativeStats,
    control: Option<&'a crate::GenerationControl>,
    callback: Option<&'a mut GenerateTokenCallback<'callback>>,
}

#[cfg(all(test, unix))]
#[test]
fn compact_driver_requires_declared_prefix_equivalence() -> anyhow::Result<()> {
    let (_directory, decoder) = crate::native_decode::compact_hybrid_verify_fixture()?;
    check_compact_driver_prefix_equivalence(decoder)
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn compact_driver_negotiates_retained_caller_sized_kv() -> anyhow::Result<()> {
    let (_directory, mut decoder) = crate::native_decode::compact_retained_verify_fixture()?;
    decoder.decode(&[2, 77, 77, 2], 0)?;
    let error = decoder
        .stage_cpu_verify_tail(&[99, 77], 4)
        .err()
        .context("the retained fixture must fail its compact invocation")?;
    assert!(format!("{error:#}").contains("retained fixture failed before publication"));
    assert_eq!(decoder.current_len(), 4);
    check_compact_driver_prefix_equivalence(decoder)
}

#[cfg(all(test, unix))]
fn check_compact_driver_prefix_equivalence(mut decoder: NativeDecodeSession) -> anyhow::Result<()> {
    use nxrt_metadata::TargetVerification;

    let tokenizer = Tokenizer::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine/tokenizer.json"),
    )?;
    let prompt = [2, 77, 77, 2];
    let draft = [77, 77];

    // Qualify the exact proposal rows before exercising the package-declared
    // route. The fixture refuses this two-row proposal with full KV outputs.
    decoder.reset()?;
    decoder.decode(&prompt, 0)?;
    let (batched, tail) = decoder
        .stage_cpu_verify_tail(&draft, prompt.len())?
        .context("prefix-equivalence fixture must admit compact output bindings")?;
    drop(tail);
    decoder.reset()?;
    decoder.decode(&prompt, 0)?;
    assert_eq!(batched.len(), draft.len());
    for (index, (&token, row)) in draft.iter().zip(&batched).enumerate() {
        let sequential = decoder.decode(&[token], prompt.len() + index)?;
        assert_eq!(sequential.len(), 1);
        assert_eq!(row.len(), sequential[0].len());
        assert!(
            row.iter()
                .zip(&sequential[0])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    let options = GenerateOptions {
        max_new_tokens: 3,
        stop_on_eos: false,
        ..Default::default()
    };
    for (declaration, delivery) in [
        (None, crate::text_publication::ChannelDelivery::CommitOnly),
        (
            Some(TargetVerification::PrefixEquivalent),
            crate::text_publication::ChannelDelivery::CommitOnly,
        ),
        (
            Some(TargetVerification::PrefixEquivalent),
            crate::text_publication::ChannelDelivery::Live,
        ),
    ] {
        decoder.reset()?;
        decoder
            .declare_target_verification(declaration.unwrap_or(TargetVerification::Sequential))?;
        decoder.decode(&prompt[..3], 0)?;
        let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(1024 * 1024))
            .with_channel_delivery(delivery);
        let mut observed = Vec::new();
        let mut callback = |event: crate::GenerateToken| {
            observed.push(event.token_id);
            Ok(())
        };
        let mut stats = SpeculativeStats::default();
        let mut driver = NativeSpeculativeDriver::new_prompt_lookup(&mut decoder, 1, 2, 2)?;
        let mut block = NativeSpeculativeBlock {
            prompt_tokens: &prompt,
            options: &options,
            chain: &chain,
            tokenizer: &tokenizer,
            prompt_len: prompt.len(),
            phase_profile: true,
            state: DecodeLoopState::new(0, None, None, chain.allocation_scope().clone()),
            pending: vec![prompt[3]],
            stats: &mut stats,
            control: None,
            callback: Some(&mut callback),
        };
        let result = driver.advance_block(&mut block);
        assert_eq!(block.stats.proposed_tokens, 2);
        assert_eq!(driver.session.current_len(), prompt.len());
        if delivery == crate::text_publication::ChannelDelivery::Live {
            assert!(
                format!("{:#}", result.unwrap_err())
                    .contains("fixture forbids full-KV materialization for this draft")
            );
            assert!(observed.is_empty());
        } else {
            assert!(result?.is_none());
            assert_eq!(
                driver.execution.n_verify,
                usize::from(declaration.is_some())
            );
            assert_eq!(block.pending, [1]);
            assert_eq!(observed, [1]);
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos", feature = "staged-kv-tail-test-probe"))]
#[test]
#[ignore = "requires generated token-only ONNX fixture, external retained-tail plugin dylib, and Metal"]
fn compact_driver_checks_plugin_token_decoder_inventory() -> anyhow::Result<()> {
    use nxrt_ep_api::{
        CapacityRange, ExecutionProvider,
        abi::native_arena::NativeArenaFactory,
        resources::{ExecutionResources, ResourceClass},
    };
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    use nxrt_metadata::{
        BatchLayout, DecoderAbi, DecoderStateGroup, DecoderStateInitializer,
        DecoderStateInitializerOrigin, DecoderStatePort, KvOwnership, LiteralValue, LoopStatePair,
        ScalarValue, ShapeRecurrence, StateAliasing, StateKind, StatePortRole, StateUpdate,
        TargetVerification, TensorContract, TensorDimension,
    };
    use nxrt_session::{InferenceSession, PluginExecutionProvider};
    use std::{path::PathBuf, sync::Arc};

    let path = PathBuf::from(
        std::env::var_os("NXRT_TEST_PLUGIN_PATH")
            .or_else(|| std::env::var_os("NXRT_MLX_PLUGIN_PATH"))
            .context("set NXRT_TEST_PLUGIN_PATH (or NXRT_MLX_PLUGIN_PATH) to a plugin library")?,
    );
    let model = PathBuf::from(
        std::env::var_os("NXRT_TEST_TOKEN_DECODER_ONNX")
            .or_else(|| std::env::var_os("NXRT_MLX_TOKEN_DECODER_ONNX"))
            .context("set generated token decoder path")?,
    );
    let mode = std::env::var("NXRT_TEST_TOKEN_DECODER_EXPECT")
        .or_else(|_| std::env::var("NXRT_MLX_TOKEN_DECODER_EXPECT"))?;
    let (expect_selector, expect_driver) = match mode.as_str() {
        "audited" => (true, true),
        "unaudited" => (true, false),
        "unavailable" => (false, false),
        _ => {
            anyhow::bail!(
                "set NXRT_TEST_TOKEN_DECODER_EXPECT to audited, unaudited, or unavailable"
            )
        }
    };
    let manager = ProcessMemoryManager::new()?;
    let resources = || -> anyhow::Result<CpuMemoryResources> {
        let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64 << 20,
            0,
        )));
        let memory = CpuBufferMemory::governed(&manager, ledger)?;
        Ok(CpuMemoryResources::default().with_buffer_memory(memory)?)
    };
    let build = || -> anyhow::Result<NativeDecodeSession> {
        let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
            resources()?,
        )?);
        let domain = cpu
            .resource_domain()
            .context("missing governed CPU domain")?
            .clone();
        let funding = domain
            .funding(DeviceKey::HOST)
            .context("missing Host funding")?;
        let factory = NativeArenaFactory::load(&path)?;
        let scopes = [
            ResourceClass::Weights,
            ResourceClass::SessionWorkspace,
            ResourceClass::StepWorkspace,
        ]
        .into_iter()
        .map(|class| factory.prepare_scope(&funding, class, CapacityRange::exact(8 << 20)))
        .collect::<Result<Vec<_>, _>>()?;
        let plugin = Arc::new(PluginExecutionProvider::new(
            nxrt_session::plugin_interop::NativePluginSpec::host(
                path.clone(),
                None,
                "token_decoder_fixture",
                "plugin",
                Default::default(),
                nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
            )?,
            cpu,
        )?);
        let session = InferenceSession::builder()
            .model(&model)
            .execution_provider(plugin)
            .execution_resources(Arc::new(ExecutionResources::new(domain, scopes)?))
            .option("optimization", "none")
            .build()?;
        let port =
            |input: &str, output: &str, dtype: &str, shape: &[i64], role: Option<StatePortRole>| {
                let batch_axis = role.map(|_| 0);
                let contract = TensorContract {
                    dtype: dtype.into(),
                    shape: shape.iter().copied().map(TensorDimension::Fixed).collect(),
                    optional: false,
                    batch_layout: batch_axis.map_or(BatchLayout::Shared, |axis| {
                        BatchLayout::RequestAligned { axis }
                    }),
                    padding: vec![],
                };
                DecoderStatePort {
                    input: input.into(),
                    output: output.into(),
                    contract: contract.clone(),
                    batch_axis,
                    recurrence: ShapeRecurrence::Invariant,
                    maximum_extent: None,
                    role,
                    layer: Some(0),
                    initializer: Some(DecoderStateInitializer {
                        origin: DecoderStateInitializerOrigin::Literal,
                        contract,
                        value: LiteralValue::Scalar(if dtype == "int64" {
                            ScalarValue::Integer(0)
                        } else {
                            ScalarValue::Float(0.)
                        }),
                    }),
                }
            };
        let group = |name: &str, kind, layout: &str, ports| DecoderStateGroup {
            name: name.into(),
            kind,
            update: Some(StateUpdate::Replace),
            sequence_axis: None,
            properties: None,
            layout: layout.into(),
            aliasing: StateAliasing::Forbidden,
            reuse: Default::default(),
            capabilities: Default::default(),
            quantization: None,
            ports,
        };
        let io = DecoderAbi {
            token_input: Some("input_ids".into()),
            position_ids_input: Some("positions".into()),
            logits_output: Some("vocab_logits".into()),
            kv_ownership: Some(KvOwnership::Owned),
            kv_inputs: Some(vec!["past_k".into(), "past_v".into()]),
            kv_outputs: Some(vec!["present_k".into(), "present_v".into()]),
            state_pairs: Some(vec![LoopStatePair {
                input: "counter".into(),
                output: "next_counter".into(),
            }]),
            state_groups: vec![
                group(
                    "attention",
                    StateKind::FullAttention,
                    "bnsh",
                    vec![
                        port(
                            "past_k",
                            "present_k",
                            "float16",
                            &[1, 2, 8, 64],
                            Some(StatePortRole::Key),
                        ),
                        port(
                            "past_v",
                            "present_v",
                            "float16",
                            &[1, 2, 8, 64],
                            Some(StatePortRole::Value),
                        ),
                    ],
                ),
                group(
                    "counter",
                    StateKind::Recurrent,
                    "scalar_counter",
                    vec![port("counter", "next_counter", "int64", &[1], None)],
                ),
            ],
            ..Default::default()
        };
        NativeDecodeSession::from_session_with_io(session, &io)
    };
    let state = |decoder: &NativeDecodeSession| -> anyhow::Result<Vec<Vec<u8>>> {
        ["past_k", "past_v", "counter"]
            .into_iter()
            .map(|name| Ok(decoder.host_state_bytes_for_test(name)?.to_vec()))
            .collect()
    };
    let prompt = [62, 63, 63, 1, 62, 63];
    let draft = [63, 1];
    let mut oracle = build()?;
    for (pos, &token) in prompt.iter().enumerate() {
        oracle
            .decode(&[token], pos)
            .with_context(|| format!("dense single-token prefill at {pos}"))?;
    }
    let mut prefixes = vec![state(&oracle)?];
    let mut expected = Vec::new();
    for (i, &token) in draft.iter().enumerate() {
        expected.push(oracle.decode(&[token], prompt.len() + i)?);
        prefixes.push(state(&oracle)?);
    }
    let mut decoder = build()?;
    // The test-only declaration enables retained allocation on the decoder
    // under qualification; the driver is not exercised until the oracle agrees.
    decoder.declare_target_verification(TargetVerification::PrefixEquivalent)?;
    decoder.configure_retained_host_kv_allocator(resources)?;
    for (pos, &token) in prompt.iter().enumerate() {
        decoder
            .decode(&[token], pos)
            .with_context(|| format!("retained decoder single-token prefill at {pos}"))?;
    }
    if !expect_selector {
        assert!(
            decoder
                .stage_cpu_verify_tail(&draft, prompt.len())?
                .is_none()
        );
        assert_eq!(decoder.current_len(), prompt.len());
        assert_eq!(state(&decoder)?, prefixes[0]);
        decoder.reset()?;
    }
    for (accepted, prefix) in prefixes.iter().enumerate().filter(|_| expect_selector) {
        let (rows, stage) = decoder
            .stage_cpu_verify_tail(&draft, prompt.len())?
            .context("normal Native decoder partitioning did not admit retained compact draft")?;
        assert_eq!(rows.len(), expected.len());
        for (row, want) in rows.iter().zip(&expected) {
            assert!(
                row.iter()
                    .map(|x| x.to_bits())
                    .eq(want[0].iter().map(|x| x.to_bits()))
            );
        }
        decoder.finish_cpu_verify_tail(stage, accepted)?;
        assert_eq!(decoder.current_len(), prompt.len() + accepted);
        assert_eq!(&state(&decoder)?, prefix);
        decoder.reset()?;
        if accepted < draft.len() {
            for (pos, &token) in prompt.iter().enumerate() {
                decoder.decode(&[token], pos)?;
            }
        }
    }
    for (pos, &token) in prompt[..prompt.len() - 1].iter().enumerate() {
        decoder.decode(&[token], pos)?;
    }
    let tokenizer = Tokenizer::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine/tokenizer.json"),
    )?;
    let options = GenerateOptions {
        max_new_tokens: 3,
        stop_on_eos: false,
        ..Default::default()
    };
    let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(1024 * 1024));
    let mut stats = SpeculativeStats::default();
    let mut driver = NativeSpeculativeDriver::new_prompt_lookup(&mut decoder, 2, 2, 2)?;
    let mut block = NativeSpeculativeBlock {
        prompt_tokens: &prompt,
        options: &options,
        chain: &chain,
        tokenizer: &tokenizer,
        prompt_len: prompt.len(),
        phase_profile: true,
        state: DecodeLoopState::new(0, None, None, chain.allocation_scope().clone()),
        pending: vec![63],
        stats: &mut stats,
        control: None,
        callback: None,
    };
    let result = driver.advance_block(&mut block);
    assert_eq!(block.stats.proposed_tokens, 2);
    if expect_driver {
        assert!(result?.is_none());
        assert_eq!(block.stats.accepted_tokens, 1);
        assert_eq!(driver.execution.n_verify, 1);
        assert_eq!(block.pending, [63]);
        assert_eq!(driver.session.current_len(), prompt.len() + 1);
        assert_eq!(state(driver.session)?, prefixes[1]);
    } else {
        let error = result
            .err()
            .context("unaudited MLX plan entered verification")?;
        let reason = format!("{error:#}");
        assert!(
            reason.contains("inventory complete Native semantic participants")
                && reason.contains("Attention at opset 29 has no stateless semantic audit"),
            "{reason}"
        );
        assert_eq!(block.stats.accepted_tokens, 0);
        assert_eq!(driver.execution.n_verify, 0);
        assert_eq!(driver.session.current_len(), prompt.len());
        assert_eq!(state(driver.session)?, prefixes[0]);
    }
    Ok(())
}

#[cfg(all(test, unix))]
#[test]
fn compact_driver_selects_stop_prefix_before_committing_and_delivering() -> anyhow::Result<()> {
    let (_directory, mut decoder) = crate::native_decode::compact_hybrid_verify_fixture()?;
    let tokenizer = Tokenizer::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine/tokenizer.json"),
    )?;
    let prompt = [4, 5];
    let draft = [1, 2];
    let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(1024 * 1024))
        .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
    for (limit, eos, expected, keep, fail_callback) in [
        (3, Some(1), &[1][..], 0, false),
        (2, None, &[1, 2][..], 1, false),
        (3, None, &[1, 2, 3][..], 2, false),
        (2, None, &[1][..], 1, true),
    ] {
        decoder.reset()?;
        decoder.decode(&prompt, 0)?;
        let (_, tail) = decoder
            .stage_cpu_verify_tail(&draft, prompt.len())?
            .context("hybrid fixture must admit an actual compact verify")?;
        let options = GenerateOptions {
            max_new_tokens: limit,
            stop_on_eos: eos.is_some(),
            eos_token_id: eos,
            ..Default::default()
        };
        let mut observed = Vec::new();
        let mut callback = |event: crate::GenerateToken| {
            observed.push(event.token_id);
            if fail_callback {
                anyhow::bail!("injected observer failure");
            }
            Ok(())
        };
        let mut stats = SpeculativeStats::default();
        let mut driver = NativeSpeculativeDriver::new_prompt_lookup(&mut decoder, 1, 2, 2)?;
        let mut block = NativeSpeculativeBlock {
            prompt_tokens: &prompt,
            options: &options,
            chain: &chain,
            tokenizer: &tokenizer,
            prompt_len: prompt.len(),
            phase_profile: false,
            state: DecodeLoopState::new(0, None, None, chain.allocation_scope().clone()),
            pending: Vec::new(),
            stats: &mut stats,
            control: None,
            callback: Some(&mut callback),
        };
        let terminal = driver.finish_compact_block(&mut block, tail, &draft, 3);
        assert_eq!(driver.session.current_len(), prompt.len() + keep);
        if fail_callback {
            assert!(format!("{:#}", terminal.unwrap_err()).contains("injected observer failure"));
            assert_eq!(block.pending, [2]);
            assert_eq!(observed, expected);
            continue;
        }
        assert_eq!(terminal?.is_some(), eos.is_some());
        assert_eq!(
            block.pending,
            if eos.is_some() {
                vec![]
            } else {
                vec![*expected.last().unwrap()]
            }
        );
        assert_eq!(observed, expected);
    }
    Ok(())
}

/// The native propose-verify executor, as the interpreter reaches it.
struct NativeSpeculativeBlockHost<'driver, 'session, 'a, 'callback> {
    driver: &'driver mut NativeSpeculativeDriver<'session>,
    block: &'driver mut NativeSpeculativeBlock<'a, 'callback>,
    finished: Option<GenerateResult>,
}

impl crate::pipeline::WorkflowNodeHost for NativeSpeculativeBlockHost<'_, '_, '_, '_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        crate::pipeline::generation::SPECULATIVE_BLOCK_CONTRACTS
    }

    fn execute_contract_node(
        &mut self,
        mut request: crate::pipeline::WorkflowNodeRequest<'_>,
    ) -> anyhow::Result<bool> {
        if request.contract != nxrt_metadata::decoder_workflow::SPECULATIVE_BLOCK_CONTRACT {
            return Ok(false);
        }
        // Defensive, not load-bearing: the loop reads its predicate before the
        // body and writes the carry after it, and the liveness read is never
        // skipped while a host implements a node in this body, so a stopped
        // block is not re-entered. Publishing the stop again rather than
        // decoding past it keeps that a local property instead of a claim about
        // the interpreter.
        if self.finished.is_some() {
            return publish_block(&mut request, &[], false, 0);
        }
        let before = self.block.state.generated_tokens.len();
        let finished = self.driver.advance_block(self.block)?;
        let committed = self.block.state.generated_tokens[before..].to_vec();
        let context = self.block.prompt_len + self.block.state.generated_tokens.len();
        self.finished = finished;
        publish_block(&mut request, &committed, self.finished.is_none(), context)
    }
}

/// Define the SSA values a block node declares.
///
/// `token` carries the accepted block and `accepted_len` says how much of it is
/// real, so one iteration publishes a variable number of tokens through the
/// same emit a single-token body uses. A rejected suffix never appears: it was
/// rolled back before the commit that produced these tokens.
fn publish_block(
    request: &mut crate::pipeline::WorkflowNodeRequest<'_>,
    committed: &[TokenId],
    active: bool,
    context_len: usize,
) -> anyhow::Result<bool> {
    let width = committed.len().max(1) as i64;
    for (port, value) in request.outputs.iter() {
        let tensor = match port.as_str() {
            "token" => {
                let mut tokens = committed
                    .iter()
                    .map(|id| i64::from(*id))
                    .collect::<Vec<_>>();
                tokens.resize(width as usize, 0);
                nxrt_model_io::Value::from_slice_i64(&tokens, &[1, width])?
            }
            "active" => block_flag(active)?,
            "done" => block_flag(!active)?,
            "accepted_len" => {
                nxrt_model_io::Value::from_slice_i64(&[committed.len() as i64], &[1])?
            }
            "cache_lengths" | "lengths" => nxrt_model_io::Value::from_slice_i64(
                &[i64::try_from(context_len).context("cache length exceeds int64")?],
                &[1],
            )?,
            // State ports the block also declares are the session's buffers.
            _ => continue,
        };
        request.values.insert(value.clone(), tensor);
    }
    Ok(true)
}

fn block_flag(value: bool) -> anyhow::Result<nxrt_model_io::Value> {
    nxrt_model_io::Value::from_raw_bytes(vec![u8::from(value)], &[1], nxrt_model_io::DataType::Bool)
        .map_err(Into::into)
}
