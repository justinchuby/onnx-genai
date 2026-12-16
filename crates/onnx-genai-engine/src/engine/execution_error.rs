//! What a package cannot do, said once and typed.
//!
//! A caller asking for something the loaded package does not declare is not a
//! server fault and not a malformed request — it is a mismatch between what was
//! asked for and what this package supports. A front end has to tell those
//! apart to answer with the right status, and matching on prose to do it is a
//! guess that goes stale the first time a message is reworded.

/// Proven reason a requested Rust selection control cannot run on this profile.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RuntimeSamplingUnavailableReason {
    #[error(
        "this graph owns its sampler and declares no runtime logits/selection boundary; author an explicit onnx-genai.token-policy binding or omit the control"
    )]
    GraphOwnedSampler,
    #[error(
        "the package declares no tokenizer for grammar/reasoning history; export its tokenizer and exact byte protocol before requesting the control"
    )]
    MissingTokenizer,
    #[error("speculative sampling has no admitted actual probability distribution: {reason}")]
    SpeculativeDistribution { reason: String },
    #[error(
        "the selected graph placement exposes no Host logits boundary for Rust processors; explicitly place the selection boundary on Host or select a proven implementation, without an implicit device transfer"
    )]
    NoHostLogitsBoundary,
}

/// A request the loaded package cannot serve as asked.
///
/// Every variant is the caller and the package disagreeing, never the server
/// failing, so a front end answers all of them with a 4xx it can choose from the
/// variant rather than from the wording.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PackageExecutionError {
    #[error(
        "prompt-only prefill is unavailable: {reason}. Select a standalone runtime-owned autoregressive decoder or export an explicit prefill operation; this runtime will not skip authored workflow steps or generate a token as a substitute"
    )]
    PrefillUnavailable { reason: String },
    #[error("{field} requires a runtime-owned token-policy executor: {reason}")]
    RuntimeSamplingUnavailable {
        field: String,
        reason: RuntimeSamplingUnavailableReason,
    },
    #[error(
        "native prompt replacement would overwrite committed decoder state, but this backend cannot capture a complete atomic-turn checkpoint. Append beyond the cached prefix, reset this session explicitly, or select a backend with complete state snapshots; the request was refused before mutation"
    )]
    NativePromptReplacementUnavailable,
    /// The package publishes a token stream but declares no session-scoped
    /// state anything can carry, so a session over it would restart every turn.
    #[error(
        "this package publishes a token stream but declares no session-scoped workflow state \
         anything carries, so a session could not continue a conversation: every turn would \
         restart from its own prompt. Declare the conversation in `pipeline.workflow.state` with \
         `scope: session` — carried by the loop, held by a state service group, or with a \
         `session.continuation` naming the prompt input it rejoins — and re-validate the package. \
         Until then, use stateless generation and send the conversation in the prompt."
    )]
    NoSessionState,
    /// The conversation this turn would leave exceeds the bound the package
    /// declares for it. The caller can shorten the turn, ask for fewer tokens,
    /// or start a new session.
    #[error(
        "this turn would leave a conversation of {requested} tokens and '{cell}' declares a bound \
         of {bound}; reset or close the session to start a new one, or ask for fewer tokens"
    )]
    ConversationOverBound {
        /// The state cell whose declared bound would be exceeded.
        cell: String,
        /// Tokens the conversation would hold if this turn ran.
        requested: usize,
        /// The bound the package declares for that cell.
        bound: usize,
    },
    /// A named turn is already in flight. Its executable component, effect,
    /// output and authored cell facts form one exclusive committed boundary.
    #[error(
        "session {session} already has a turn in flight and holds the named workflow's exclusive lease; run turns one after another so component, effect, output and authored state cannot read a boundary another turn is replacing"
    )]
    ExclusiveLeaseConflict {
        /// The session whose exclusive lease is already held.
        session: String,
    },
    #[error(
        "session {session} no longer has this placement; look up its current binding before retrying"
    )]
    SessionPlacementChanged { session: String },
    /// The package declares a canonical candidate tree this runtime can
    /// validate but cannot execute transactionally.
    #[error(
        "package declares canonical candidate-tree speculation \
         (onnx-genai.speculative@{version}), but this runtime cannot execute the declared \
         candidate-tree variant: {reason}. Refusing before component/session/state/output \
         mutation rather than silently running plain, MTP, or DFlash generation. Re-export the \
         package with the exact version-1 ORT candidate-tree ABI or select a runtime that \
         implements this variant."
    )]
    CandidateTreeExecutionUnavailable {
        /// Exact canonical speculation contract version declared by the package.
        version: String,
        /// Structural or backend feature the candidate-tree driver lacks.
        reason: String,
    },
    /// Raw workflow/component execution would expose a partial proposer/target
    /// choreography without accepted-path commit authority.
    #[error(
        "{operation} cannot execute a canonical candidate-tree package directly: raw \
         pipeline/component APIs cannot preserve target-verified accepted-path state and output \
         semantics. Use Engine generation/session generation so the transaction-owned \
         candidate-tree driver runs proposer, verifier, accepted-path recomputation, atomic \
         commit, and publication."
    )]
    CandidateTreeRawWorkflowApi {
        /// Public operation that was refused before component execution.
        operation: String,
    },
    /// The package declares a DFlash ABI/backend pair this runtime has not
    /// implemented. The production driver accepts only the base v1 contract
    /// through the portable ORT component execution seam.
    #[error(
        "package declares DFlash flat-block semantic extension \
         (onnx-genai.dflash-flat-block@{version}), but this \
         runtime implements only the exact v1/base contract through the Native or ORT component backend. \
         Refusing before workflow mutation rather than silently running a different speculative \
         mode. Re-export the package as v1/base for a supported component backend or use a runtime that \
         implements this version/backend pair."
    )]
    DFlashExecutionUnavailable {
        /// Exact DFlash contract version declared by the package.
        version: String,
    },
    /// Package declares a reverse-DNS speculative proposal execution extension
    /// this runtime does not implement.
    #[error(
        "package declares speculative proposal execution extension '{identity}@{version}', \
         which this runtime does not implement; refusing before workflow execution"
    )]
    SpeculativeExtensionUnavailable { identity: String, version: String },
    /// DFlash components cannot be executed as an ordinary workflow pass:
    /// doing so would bypass verification and accepted-prefix commit.
    #[error(
        "public workflow operation '{operation}' cannot execute a DFlash package because raw \
         target/proposer execution would bypass verifier-owned acceptance and the S3 \
         accepted-prefix transaction. Use `Engine::generate`, \
         `Engine::generate_in_session`, or `Engine::generate_with_pipeline_request`; the \
         runtime-owned DFlash driver is the only execution authority."
    )]
    DFlashRawWorkflowApi {
        /// Public operation that would have bypassed the DFlash driver.
        operation: String,
    },
}

impl PackageExecutionError {
    /// Whether this is a transient conflict the same request can succeed at
    /// later, as opposed to a package that will never serve it.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::ExclusiveLeaseConflict { .. } | Self::SessionPlacementChanged { .. }
        )
    }
}

/// The package capability a failure names, if it names one.
///
/// Reads the whole chain, because the refusal is raised deep in the engine and
/// reaches a front end wrapped in whatever context the path added. Matching the
/// type is what keeps a status code from depending on the wording of a message.
pub fn package_execution_error(error: &anyhow::Error) -> Option<PackageExecutionError> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<PackageExecutionError>().cloned())
}

/// What a session already holds in front of the next turn's prompt.
///
/// `attended` contributes to context admission and usage. `reprefilled`
/// contributes to work metrics. They differ for an ORT decode core, whose
/// retained sequence is attended from KV without being recomputed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionPrefillCarry {
    /// Tokens the model holds in front of this turn's prompt.
    pub attended: usize,
    /// Of those tokens, how many this turn will prefill again.
    pub reprefilled: usize,
}
