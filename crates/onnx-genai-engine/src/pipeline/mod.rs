//! Universal metadata-declared workflow runtime.

use crate::decode::clone_value;
#[cfg(not(feature = "native-backend"))]
use crate::engine::analyze_model_memory;
use crate::engine::{
    EngineConfig, EngineResourceGovernor, Holder, MemoryStrategyPlanInput,
    admit_keyed_weight_backend, build_memory_strategy_plan, combine_graph_memory,
    component_governor, log_memory_strategy_plan, requested_decode_backend,
    resolve_memory_strategy_hot_tier_bytes, resolve_vram_limit_bytes,
};
use crate::memory_authority::{MemoryAuthorityProvider, SharedMemoryAuthorityProvider};
use crate::{EngineDecodeBackend, GeneratePrompt, GenerateRequest, MemoryStrategyPlan, TokenId};
use anyhow::Context;
use onnx_genai_metadata::decoder_workflow::IterationPolicy;
use onnx_genai_metadata::{
    ComponentImplementation, DeviceKind, LiteralValue, RuntimeInputRole, ScalarValue,
    TensorContract, TensorDimension, WorkflowEmitMode, WorkflowInputSource, WorkflowNode,
    WorkflowSpec,
};
use onnx_genai_model_io::DataType;
use onnx_genai_model_io::PipelineModelDirectory;
use onnx_genai_model_io::Tokenizer;
use onnx_genai_model_io::Value;
use onnx_genai_ort::{PipelineModels, SessionOptions};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

mod adapters;
#[cfg(feature = "native-backend")]
pub(crate) use adapters::DEFAULT_ADAPTER_CACHE_ENTRIES;
#[cfg(feature = "native-backend")]
pub(crate) use adapters::startup::{
    declaration as startup_lora_declaration, register as register_startup_lora,
};
#[cfg(feature = "native-backend")]
pub(crate) use adapters::{NativeAdapterPlan, NativeAdapterRuntime};
mod arg_reduce;
mod audio;
mod batching;
mod committed_state;
mod device_ops;
mod execution_admission;
mod execution_observation;
pub(crate) mod generation;
mod islands;
#[cfg(feature = "native-backend")]
mod native_component;
#[cfg(all(test, feature = "native-backend"))]
pub(crate) use native_component::observe_host_allocations;
#[cfg(feature = "native-backend")]
pub(crate) use native_component::value_to_native_tensor;
#[cfg(feature = "native-backend")]
pub(crate) use native_component::{NativeComponentGraph, NativeProgramSources};
mod encoder_source;
mod output;
mod row_state;
mod runtime_state;
mod session_snapshot;
mod session_state_tensor;
pub use session_state_tensor::WorkflowStateValue;
mod session_tables;
#[cfg(feature = "native-backend")]
mod state_file;
#[cfg(feature = "native-backend")]
pub use state_file::{WorkflowStateFileLimits, WorkflowStateFileSummary};
pub mod speculative;
mod stream_control;
pub(crate) mod token_policy;
mod tool_protocol;
mod turn_transaction;
mod workflow;
pub(crate) use workflow::literal_element_bytes;
pub(crate) use workflow::workflow_value_dtype;

pub use adapters::{
    AdapterActivation, AdapterLifecycleDiagnostic, AdapterSelection, select_portable_adapter_source,
};
pub use arg_reduce::{ArgReduceRewrites, WideArgReduceLowering, lower_degenerate_arg_reductions};
pub use audio::{
    AudioOutputFormat, AudioStreamFormat, CommittedPcmBatch, EncodedAudio, PcmBatchPermit,
    PcmBatchSink, StreamingResampler, encode_pcm16_wav, resample_planar,
    streaming_pcm_output_names,
};
pub use batching::{
    BatchContractError, ComposedOwnership, OwnershipLevelValues, PackedOwnership,
    PackedRequestView, PackedTensor, PackedValueView, RebasedI64Slice, batch_contract_error,
};
pub(crate) use execution_admission::WorkflowExecutionAdmission;
pub(crate) use generation::validate_generation_workflow;
pub use islands::ExecutionIslandDiagnostic;
#[cfg(feature = "native-backend")]
pub(crate) use native_component::NativeGraphExecutionState;
#[cfg(feature = "native-backend")]
pub(crate) use native_component::{
    NativeGraphPortableLayout, NativeProposerGraph, NativeProposerGraphLoad,
};
pub use onnx_genai_metadata::WorkflowOutputRole;
pub use output::{
    OutputFinality, OutputLineage, OutputRevision, OutputSequence, OutputStreamId,
    RevisionEnvelopeValidationError, RevisionEnvelopeValidator, TYPED_REVISION_PROTOCOL_VERSION,
    TypedRevisionEnvelope, TypedRevisionOperation, WorkflowOutputPublication,
};
pub use row_state::{RowPlan, RowScopedState, RowTable, check_selection, gather_rows};
pub use stream_control::{
    CommittedStreamingQuantum, CompletedStreamingResponse, StreamingControlError,
    StreamingGenerationControl, StreamingQuantum, StreamingQuantumCommit, StreamingQuantumId,
};
pub use tool_protocol::{
    GenerationStopReason, StagedOutputCheckpoint, StagedOutputObservation,
    StagedOutputObservationError, ToolCallStagedOutputObserver,
};
pub(crate) use turn_transaction::TurnTransaction;
pub use turn_transaction::{
    OutputPublicationBaseline, OutputStreamBaseline, TurnAbortReason, TurnBaselineId,
    TurnCommittedBaseline, TurnPublicationMode, TurnStateBaseline, TurnTransactionAdmissionError,
    TurnTransactionCommitError, TurnTransactionId, TurnTransactionOutcome,
    TurnTransactionResolution, TurnTransactionResolutionError,
};
pub use workflow::{
    MISSING_REQUIRED_INPUT, WorkflowExecutionPlan, WorkflowPerformanceDiagnostic,
    is_missing_required_input, workflow_carries_session_state,
};
pub(crate) use workflow::{
    PerTokenCursorIneligible, WorkflowGenerationCursor, WorkflowNodeHost, WorkflowNodeRequest,
};

pub fn has_buffered_pcm16_wav_output(workflow: &WorkflowSpec) -> bool {
    audio::has_buffered_pcm16_wav_output(workflow)
}

pub use audio::buffered_pcm16_wav_output_names;

const GENERATION_ACTIVE: u8 = 0;
const GENERATION_CANCELLED: u8 = 1;
const GENERATION_COMMITTING: u8 = 2;
const GENERATION_COMMITTED: u8 = 3;

/// Portable transaction boundaries at which a generation can observe
/// cancellation or a caller-provided execution guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationBoundary {
    BeforeWorkflowNode,
    AfterDecoderForward,
    AfterLoopSetup,
    BeforeProposer,
    AfterProposer,
    AfterVerifier,
    AfterBranch,
    BeforeAcceptedPathCommit,
    BeforeAcceptedPrefixCommit,
    BeforeSemanticCommit,
    BeforeOutputPublication,
}

impl std::fmt::Display for GenerationBoundary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::BeforeWorkflowNode => "before workflow node execution",
            Self::AfterDecoderForward => "after decoder forward execution",
            Self::AfterLoopSetup => "after loop setup",
            Self::BeforeProposer => "before proposer execution",
            Self::AfterProposer => "after proposer execution",
            Self::AfterVerifier => "after verifier execution",
            Self::AfterBranch => "after branch join",
            Self::BeforeAcceptedPathCommit => "before accepted-path commit",
            Self::BeforeAcceptedPrefixCommit => "before accepted-prefix commit",
            Self::BeforeSemanticCommit => "before semantic commit",
            Self::BeforeOutputPublication => "before output publication",
        })
    }
}

/// Cancellation before a generic workflow transaction commits. The workflow
/// resolves its provisional state and outputs through the ordinary abort path.
#[derive(Debug, thiserror::Error)]
#[error("generation cancelled {boundary}; the provisional workflow turn was aborted")]
pub struct GenerationCancelled {
    pub boundary: GenerationBoundary,
}

/// Observed prompt evaluation, independent of token/state publication.
/// `processed` includes cached tokens, matching llama.cpp. A notification may
/// precede a later transaction failure and never proves semantic commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptProgress {
    pub total: usize,
    pub cache: usize,
    pub processed: usize,
    pub elapsed: std::time::Duration,
}

/// Request-scoped cancellation and deterministic transaction checkpoints.
///
/// `cancel` races with `begin_commit` through one atomic state transition. If
/// cancellation wins, no semantic state can commit. If commit wins, later
/// cancellation is delivery or next-turn behavior and cannot roll back the
/// committed turn.
#[derive(Clone)]
pub struct GenerationControl {
    state: Arc<AtomicU8>,
    streaming: Option<stream_control::StreamingControlHandle>,
    prompt_progress:
        Option<Arc<dyn Fn(PromptProgress) -> anyhow::Result<()> + Send + Sync + 'static>>,
    cancellation_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    checkpoint:
        Option<Arc<dyn Fn(GenerationBoundary) -> anyhow::Result<()> + Send + Sync + 'static>>,
}

impl std::fmt::Debug for GenerationControl {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GenerationControl")
            .field("state", &self.state.load(Ordering::Acquire))
            .field("streaming", &self.streaming)
            .field("has_cancellation_probe", &self.cancellation_probe.is_some())
            .field("has_checkpoint", &self.checkpoint.is_some())
            .field("has_prompt_progress", &self.prompt_progress.is_some())
            .finish()
    }
}

impl Default for GenerationControl {
    fn default() -> Self {
        Self {
            state: Arc::new(AtomicU8::new(GENERATION_ACTIVE)),
            streaming: None,
            prompt_progress: None,
            cancellation_probe: None,
            checkpoint: None,
        }
    }
}

impl GenerationControl {
    pub fn new() -> Self {
        Self::default()
    }

    /// Move an exclusively owned request control into an authority supporting
    /// multiple committed streaming quanta. Convert before cloning handles:
    /// every later cancellation handle must share the streaming commit race.
    pub fn into_streaming(self) -> Result<StreamingGenerationControl, StreamingControlError> {
        StreamingGenerationControl::from_generation_control(self)
    }

    /// Observe an existing cancellation authority, such as a closed response
    /// stream, without introducing a second request lifecycle.
    pub fn from_cancellation_probe(probe: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self {
            cancellation_probe: Some(Arc::new(probe)),
            ..Self::default()
        }
    }

    /// Install a portable execution checkpoint.
    ///
    /// Returning an error aborts the admitted turn as an execution failure.
    /// This is useful for watchdogs and deterministic fault testing; it does
    /// not bypass the transaction or publication boundary.
    pub fn with_checkpoint(
        mut self,
        checkpoint: impl Fn(GenerationBoundary) -> anyhow::Result<()> + Send + Sync + 'static,
    ) -> Self {
        self.checkpoint = Some(Arc::new(checkpoint));
        self
    }

    /// Observe actual prompt-forward boundaries. This reports provisional work,
    /// not committed output. An observer failure aborts through the same decoder
    /// transaction and rollback path as any execution failure.
    pub fn with_prompt_progress(
        mut self,
        observer: impl Fn(PromptProgress) -> anyhow::Result<()> + Send + Sync + 'static,
    ) -> Self {
        self.prompt_progress = Some(Arc::new(observer));
        self
    }

    pub(crate) fn report_prompt_progress(&self, progress: PromptProgress) -> anyhow::Result<()> {
        if let Some(observer) = &self.prompt_progress {
            observer(progress)
                .context("prompt-progress observer could not accept the execution update")?;
        }
        Ok(())
    }

    /// Request cancellation. In whole-response mode, returns true only when
    /// cancellation wins the race against semantic commit. A streaming bridge
    /// instead latches the first cancellation for all subsequent quanta even
    /// when the currently committing quantum already won its own race.
    pub fn cancel(&self) -> bool {
        if let Some(streaming) = &self.streaming {
            return streaming.cancel();
        }
        self.state
            .compare_exchange(
                GENERATION_ACTIVE,
                GENERATION_CANCELLED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Poll only the existing request lifecycle. Matcher loops must not fire
    /// user checkpoints millions of times or create a second cancellation flag.
    pub(crate) fn cancellation_requested(&self) -> bool {
        if let Some(streaming) = &self.streaming {
            if let Some(cancelled) = streaming.resolved_observation() {
                return cancelled;
            }
            if self
                .cancellation_probe
                .as_ref()
                .is_some_and(|probe| probe())
            {
                streaming.cancel();
            }
            return streaming.execution_cancelled();
        }
        match self.state.load(Ordering::Acquire) {
            GENERATION_CANCELLED => return true,
            GENERATION_COMMITTING | GENERATION_COMMITTED => return false,
            _ => {}
        }
        if self
            .cancellation_probe
            .as_ref()
            .is_some_and(|probe| probe())
        {
            self.cancel();
        }
        self.state.load(Ordering::Acquire) == GENERATION_CANCELLED
    }

    pub(crate) fn observe(&self, boundary: GenerationBoundary) -> anyhow::Result<bool> {
        if let Some(streaming) = &self.streaming {
            if let Some(cancelled) = streaming.resolved_observation() {
                return Ok(cancelled);
            }
            if let Some(checkpoint) = &self.checkpoint {
                checkpoint(boundary)?;
            }
            if self
                .cancellation_probe
                .as_ref()
                .is_some_and(|probe| probe())
            {
                streaming.cancel();
            }
            return Ok(streaming.execution_cancelled());
        }
        match self.state.load(Ordering::Acquire) {
            GENERATION_CANCELLED => return Ok(true),
            GENERATION_COMMITTING | GENERATION_COMMITTED => return Ok(false),
            _ => {}
        }
        if let Some(checkpoint) = &self.checkpoint {
            checkpoint(boundary)?;
        }
        if self
            .cancellation_probe
            .as_ref()
            .is_some_and(|probe| probe())
        {
            self.cancel();
        }
        Ok(self.state.load(Ordering::Acquire) == GENERATION_CANCELLED)
    }

    pub(crate) fn check(&self, boundary: GenerationBoundary) -> anyhow::Result<()> {
        if self.observe(boundary)? {
            return Err(GenerationCancelled { boundary }.into());
        }
        Ok(())
    }

    pub(crate) fn require_commit(&self) -> anyhow::Result<()> {
        if !self.begin_commit()? {
            return Err(GenerationCancelled {
                boundary: GenerationBoundary::BeforeSemanticCommit,
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn begin_commit(&self) -> anyhow::Result<bool> {
        if self.streaming.is_some() {
            return Err(StreamingControlError::WholeResponseCommitUnavailable.into());
        }
        if self.observe(GenerationBoundary::BeforeSemanticCommit)? {
            return Ok(false);
        }
        match self.state.compare_exchange(
            GENERATION_ACTIVE,
            GENERATION_COMMITTING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(true),
            Err(GENERATION_CANCELLED) => Ok(false),
            Err(state) => anyhow::bail!(
                "generation control cannot begin a second semantic commit from state {state}"
            ),
        }
    }

    pub(crate) fn finish_commit(&self) {
        let previous = self
            .state
            .compare_exchange(
                GENERATION_COMMITTING,
                GENERATION_COMMITTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .expect("semantic commit must own the generation control");
        debug_assert_eq!(previous, GENERATION_COMMITTING);
    }

    pub(crate) fn abort_commit(&self) {
        let _ = self.state.compare_exchange(
            GENERATION_COMMITTING,
            GENERATION_CANCELLED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub(crate) fn observe_after_commit(
        &self,
        boundary: GenerationBoundary,
    ) -> anyhow::Result<bool> {
        if let Some(streaming) = &self.streaming {
            // Delivery remains observable after semantic commit. A failure here
            // cannot undo the winner, but must still stop subsequent delivery.
            if let Some(checkpoint) = &self.checkpoint {
                checkpoint(boundary)?;
            }
            let probe_cancelled = self
                .cancellation_probe
                .as_ref()
                .is_some_and(|probe| probe());
            if probe_cancelled {
                streaming.cancel();
            }
            return Ok(streaming.delivery_cancelled() || probe_cancelled);
        }
        if let Some(checkpoint) = &self.checkpoint {
            checkpoint(boundary)?;
        }
        Ok(self
            .cancellation_probe
            .as_ref()
            .is_some_and(|probe| probe()))
    }
}

pub type PipelineTensors = HashMap<String, Value>;

/// Structured workflow outputs with request-aligned rows.
///
/// Rows are positional: row `i` of a request-aligned output belongs to batch
/// row `i`. The runtime associates a batch row with a request through its own
/// private request table, so no scheduler identity is serialized here.
pub struct PipelineOutputs {
    tensors: PipelineTensors,
    rows: BTreeMap<String, Vec<String>>,
    publications: Vec<WorkflowOutputPublication>,
}

impl PipelineOutputs {
    pub fn tensors(&self) -> &PipelineTensors {
        &self.tensors
    }

    pub fn into_tensors(self) -> PipelineTensors {
        self.tensors
    }

    pub(crate) fn into_tensors_and_publications(
        self,
    ) -> (PipelineTensors, Vec<WorkflowOutputPublication>) {
        (self.tensors, self.publications)
    }

    pub fn aggregate(&self, output: &str) -> Option<&Value> {
        self.tensors.get(output)
    }

    /// Request-aligned rows of one output, in batch-row order.
    pub fn rows(&self, output: &str) -> Vec<(usize, &Value)> {
        self.rows
            .get(output)
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(row, name)| self.tensors.get(name).map(|value| (row, value)))
            .collect()
    }

    /// Every output publication in authored execution order. These envelopes
    /// are semantic records; serving adapters choose their own framing.
    pub fn publications(&self) -> &[WorkflowOutputPublication] {
        &self.publications
    }
}

impl std::ops::Deref for PipelineOutputs {
    type Target = PipelineTensors;

    fn deref(&self) -> &Self::Target {
        &self.tensors
    }
}

#[cfg(test)]
mod dflash_constructor_admission_tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash-admission")
    }

    fn assert_not_dflash_refusal(error: anyhow::Error) {
        assert!(crate::engine::package_execution_error(&error).is_none());
    }

    #[test]
    fn supported_dflash_v1_reaches_component_model_admission() {
        let root = fixture();
        let directory_error =
            PipelineModelDirectory::load(&root, &onnx_runtime_loader::OnnxLoadLimits::default())
                .expect_err("the deliberate missing_lm_head reference must fail model admission");
        let message = directory_error.to_string();
        assert!(
            message.contains("missing_lm_head") && message.contains("not an initializer"),
            "the maintained fixture must reach exact shared-weight admission: {message}"
        );

        let error = WorkflowRuntime::from_dir_with_session_options(
            &root,
            EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Ort,
                ..EngineConfig::default()
            },
            SessionOptions::default(),
        )
        .err()
        .expect("the empty ONNX loader spy must reject model construction");
        assert_not_dflash_refusal(error);
    }
}

/// Semantic cells only; complete Engine/kernel state uses the session snapshot participant.
pub struct WorkflowSessionCheckpoint {
    semantic_state: Vec<(String, WorkflowStateValue)>,
    plan: Arc<runtime_state::WorkflowPlan>,
    encoder_epoch: Option<Arc<()>>,
    _metadata: Arc<committed_state::WorkflowSnapshotFunding>,
}

use committed_state::CommittedWorkflowSessionState;
pub(crate) use session_snapshot::WorkflowSessionSnapshot;

/// A request for the universal workflow interpreter.
pub struct PipelineGenerateRequest {
    pub request: GenerateRequest,
    /// Transport-neutral policy for interpreting generated tool-call output.
    pub tool_call_policy: crate::ToolCallPolicy,
    /// Application tensors keyed by a declared package input or application source name.
    pub inputs: PipelineTensors,
    /// Identity used by session-scoped workflow state cells.
    pub session_id: Option<String>,
    /// Application-selected package components that replace overridable components.
    pub component_overrides: HashMap<String, String>,
    /// Request lifecycle and transaction checkpoints. Absence means the caller
    /// supplied no cancellation authority.
    pub generation_control: Option<GenerationControl>,
}

impl PipelineGenerateRequest {
    pub fn new(request: GenerateRequest) -> Self {
        Self {
            request,
            tool_call_policy: crate::ToolCallPolicy::Disabled,
            inputs: HashMap::new(),
            session_id: None,
            component_overrides: HashMap::new(),
            generation_control: None,
        }
    }

    pub fn with_input(mut self, name: impl Into<String>, value: Value) -> Self {
        self.inputs.insert(name.into(), value);
        self
    }

    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    pub fn with_component_override(
        mut self,
        component: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        self.component_overrides
            .insert(component.into(), replacement.into());
        self
    }

    pub fn with_generation_control(mut self, control: GenerationControl) -> Self {
        self.generation_control = Some(control);
        self
    }

    pub fn with_tool_call_policy(mut self, policy: crate::ToolCallPolicy) -> Self {
        self.tool_call_policy = policy;
        self
    }
}

impl From<GenerateRequest> for PipelineGenerateRequest {
    fn from(request: GenerateRequest) -> Self {
        Self::new(request)
    }
}

/// Engine for packages expressed exclusively with `pipeline.workflow`.
///
/// The three fields below are the state split of
/// `docs/architecture/SESSION_CONCURRENCY.md` §3, one field per category: the
/// frozen plan that could be shared by every worker, the backend handles that
/// belong to exactly one, and the mutable state that one worker accumulates
/// while executing them. Per-pass state (§3.3) is not a field at all — it is
/// [`runtime_state::WorkflowPass`], created when a pass starts and dropped when
/// it ends.
///
/// This is a `W = 1` runtime, and stays one: the runtime is constructed, used
/// and dropped on a single thread exactly as before. What the split changes is
/// that the thread affinity is now a property of the types rather than of the
/// comments.
pub(crate) struct WorkflowRuntime {
    /// §3.1 — immutable after load, and shareable because of it.
    plan: Arc<runtime_state::WorkflowPlan>,
    /// §3.2 storage under §3.3 access: everything this worker mutates.
    ///
    /// Declared before [`Self::backend`] so the values, bindings and allocators
    /// derived from a session are released before the session itself even if
    /// the explicit `Drop` below were ever removed.
    worker: runtime_state::WorkerRuntimeState,
    /// §3.2 — the ORT and native handles this worker owns.
    backend: runtime_state::WorkerBackend,
    /// Kept last so the ORT environment, its registered allocator bridge, and
    /// their plugin/provider teardown outlive every component and execution-island
    /// session that may still call back into them.
    _ort_environment: Option<Arc<onnx_genai_ort::Environment>>,
}

/// A bounded live owner slot. Prepared plans retain its allocation identity;
/// final close can delete the slot without allowing old zero-version plans to
/// reappear when the same raw workflow name is later bound again.
#[derive(Clone)]
pub(crate) struct SessionTurnVersion {
    value: u64,
    incarnation: Arc<()>,
}
impl SessionTurnVersion {
    pub(crate) fn value(&self) -> u64 {
        self.value
    }
    fn new(value: u64) -> Self {
        Self {
            value,
            incarnation: Arc::new(()),
        }
    }
    fn next_value(session_id: &str, value: u64) -> anyhow::Result<u64> {
        value.checked_add(1).with_context(|| format!(
            "named workflow session '{session_id}' cannot advance committed version {value}; close this owner and create a fresh session before another turn or reset"
        ))
    }
    fn matches(&self, other: &Self) -> bool {
        self.value == other.value && Arc::ptr_eq(&self.incarnation, &other.incarnation)
    }
}

/// The version slot and arithmetic are admitted before any named execution or
/// reset. Publication only updates an existing slot and cannot allocate.
struct PreparedSessionVersionAdvance<'a> {
    versions: &'a RefCell<HashMap<String, SessionTurnVersion>>,
    session: String,
    next: u64,
    incarnation: Arc<()>,
}
impl PreparedSessionVersionAdvance<'_> {
    fn commit(self) {
        let mut versions = self.versions.borrow_mut();
        let version = versions.get_mut(&self.session).expect(
            "pre-admitted named-session version slot must survive its active lease until commit",
        );
        assert!(
            Arc::ptr_eq(&version.incarnation, &self.incarnation),
            "named-session incarnation cannot change while its exclusive turn lease is held"
        );
        version.value = self.next;
    }
}

/// One fresh local incarnation, including its destination slot and named lease.
/// Unpublished drop removes only a placeholder this token introduced; an old
/// committed slot is never changed by preparation or by a failed replacement.
pub(crate) struct PreparedSessionVersionReplacement<'a> {
    versions: &'a RefCell<HashMap<String, SessionTurnVersion>>,
    session: String,
    pending: Option<SessionTurnVersion>,
    placeholder: Option<Arc<()>>,
    _lease: workflow::SessionLeaseGuard<'a>,
}
impl<'a> PreparedSessionVersionReplacement<'a> {
    fn prepare(
        worker: &'a runtime_state::WorkerRuntimeState,
        target: &str,
        value: u64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !worker.session_leases.borrow().contains(target),
            "cannot replace workflow session '{target}' during an active turn; wait for commit or abort"
        );
        let lease = workflow::SessionLeaseGuard::acquire(&worker.session_leases, target)?;
        let mut session = String::new();
        session
            .try_reserve_exact(target.len())
            .context("reserve replacement incarnation owner before any publication")?;
        session.push_str(target);
        let pending = SessionTurnVersion::new(value);
        let mut versions = worker.session_turn_versions.borrow_mut();
        let placeholder = if versions.contains_key(target) {
            None
        } else {
            let mut key = String::new();
            key.try_reserve_exact(target.len())
                .context("reserve replacement version slot key before any publication")?;
            key.push_str(target);
            let old = SessionTurnVersion::new(0);
            let identity = Arc::clone(&old.incarnation);
            versions
                .try_reserve(1)
                .context("reserve replacement incarnation slot before any publication")?;
            versions.insert(key, old);
            Some(identity)
        };
        drop(versions);
        Ok(Self {
            versions: &worker.session_turn_versions,
            session,
            pending: Some(pending),
            placeholder,
            _lease: lease,
        })
    }
    fn ensure_target(
        &self,
        worker: &runtime_state::WorkerRuntimeState,
        target: &str,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::ptr::eq(self.versions, &worker.session_turn_versions) && self.session == target,
            "workflow replacement token belongs to a different worker or owner than '{target}'; prepare it from the destination worker before installing state"
        );
        Ok(())
    }
    pub(crate) fn publish(mut self) {
        let stamp = self
            .pending
            .take()
            .expect("replacement token publishes its fresh incarnation exactly once");
        let mut versions = self.versions.borrow_mut();
        let slot = versions.get_mut(&self.session).expect(
            "replacement's exclusive lease retains its pre-admitted version slot until publication",
        );
        *slot = stamp;
    }
}
impl Drop for PreparedSessionVersionReplacement<'_> {
    fn drop(&mut self) {
        if self.pending.is_some()
            && let Some(identity) = self.placeholder.as_ref()
        {
            let mut versions = self.versions.borrow_mut();
            if versions
                .get(&self.session)
                .is_some_and(|stamp| stamp.value == 0 && Arc::ptr_eq(&stamp.incarnation, identity))
            {
                versions.remove(&self.session);
            }
        }
    }
}

impl WorkflowRuntime {
    pub(crate) fn take_committed_output_publications(&mut self) -> Vec<WorkflowOutputPublication> {
        std::mem::take(&mut *self.worker.last_output_publications.borrow_mut())
    }

    pub(crate) fn take_dflash_block_traces(&mut self) -> Vec<speculative::DFlashBlockTrace> {
        std::mem::take(&mut *self.worker.last_dflash_block_traces.borrow_mut())
    }
}

/// Immutable construction plan for another hosted single-decoder worker.
///
/// It contains only the frozen workflow plan and the session-free hosted model
/// directory. Calling [`Self::build`] creates fresh worker state and backend
/// holders on the calling thread.
pub(crate) struct HostedWorkflowWorkerFactory {
    plan: Arc<runtime_state::WorkflowPlan>,
    directory: PipelineModelDirectory,
    session_allocation_scope: crate::ProcessorAllocationScope,
}

impl HostedWorkflowWorkerFactory {
    pub(crate) fn build(&self) -> WorkflowRuntime {
        WorkflowRuntime {
            plan: Arc::clone(&self.plan),
            worker: runtime_state::WorkerRuntimeState::new(self.session_allocation_scope.clone()),
            backend: runtime_state::WorkerBackend::new(
                PipelineModels::hosted(self.directory.clone(), SessionOptions::default(), None),
                Vec::new(),
                #[cfg(feature = "native-backend")]
                None,
            ),
            _ort_environment: None,
        }
    }
}

/// Release ORT state that outranks its owner's field order.
///
/// Bindings and session-derived allocators now co-own their `Arc<Session>`, so
/// they can no longer outlive the session whatever order the fields drop in.
/// A `Value` cannot: it is a bare `OrtValue` handle with no back-reference to
/// the allocator whose memory it holds, so ORT still requires every value to be
/// released before that allocator. Nothing in the type system says so, which is
/// exactly why it is done here explicitly instead of left to the field list.
///
/// The state split moved where these live, not whether they are cleared:
/// §13 Phase 1 retains this `Drop` verbatim until `Value` gains an ownership
/// edge to its `Allocator`.
impl Drop for WorkflowRuntime {
    fn drop(&mut self) {
        for island in &mut self.backend.execution_islands {
            island.clear_bindings();
        }
        self.worker.release_ort_state();
    }
}

/// Validate an explicit pipeline backend request without touching model files.
///
/// The universal workflow interpreter is backend-neutral: it drives every
/// declared component through a seam that either an ORT `Session` or a native
/// `InferenceSession` fulfills (see `docs/architecture/NATIVE_WORKFLOW_BACKEND.md`).
/// `EngineDecodeBackend::Native` is therefore accepted whenever the native
/// backend is compiled in. A build without the `native-backend` feature has no
/// native sessions to run, so a native request fails closed here (Rule 4: no
/// silent ORT fallback) rather than pretending to honor it.
pub fn validate_pipeline_backend_request(
    requested: EngineDecodeBackend,
) -> anyhow::Result<EngineDecodeBackend> {
    let backend = requested_decode_backend(requested)?;
    #[cfg(not(feature = "native-backend"))]
    if backend == EngineDecodeBackend::Native {
        anyhow::bail!(
            "pipeline.workflow native execution requires the `native-backend` feature, but this \
             build was compiled without it. Rebuild with --features native-backend (or \
             --features native-cuda for the native CUDA EP), or select the ORT backend \
             (decode_backend = EngineDecodeBackend::Ort / ONNX_GENAI_BACKEND=ort)."
        );
    }
    Ok(backend)
}

fn workflow_initializer_reservation_bytes(
    source_session_bytes: u64,
    linked_session_initializer_bytes: u64,
    runtime_managed: bool,
) -> anyhow::Result<u64> {
    let maximum_residency = source_session_bytes
        .checked_add(linked_session_initializer_bytes)
        .context("workflow initializer reservation size overflow")?;
    Ok(if runtime_managed {
        0
    } else {
        maximum_residency
    })
}

#[cfg(feature = "ort-cuda")]
fn managed_cuda_bridge_device_id(
    session_options: &SessionOptions,
    authority_provider: Option<&SharedMemoryAuthorityProvider>,
    authority_domain: &crate::memory_authority::DeviceCompatibilityDomain,
) -> anyhow::Result<Option<i32>> {
    if authority_provider.is_none() || !session_options.selects_cuda() {
        return Ok(None);
    }
    let Some(session_device_id) = session_options.cuda_device_id() else {
        anyhow::bail!(
            "CUDA session options selected a non-host execution provider without a concrete device id"
        );
    };
    let crate::memory_authority::DeviceCompatibilityDomain::Cuda(shared_device_index) =
        authority_domain
    else {
        anyhow::bail!(
            "a shared CUDA allocator bridge was requested for workflow sessions, but the shared \
             authority domain is {authority_domain} rather than cuda:{session_device_id}"
        );
    };
    let shared_device_id = i32::try_from(*shared_device_index)
        .context("shared CUDA authority device id exceeded i32")?;
    anyhow::ensure!(
        shared_device_id == session_device_id,
        "shared CUDA allocator bridge targets device {shared_device_id}, but workflow session \
         options target CUDA device {session_device_id}"
    );
    Ok(Some(session_device_id))
}

#[cfg(feature = "ort-cuda")]
fn shared_cuda_allocator_config(
    session_options: &SessionOptions,
    authority_provider: Option<&SharedMemoryAuthorityProvider>,
    authority_domain: &crate::memory_authority::DeviceCompatibilityDomain,
    resource_governor: &EngineResourceGovernor,
) -> anyhow::Result<Option<onnx_genai_ort::ManagedCudaAllocatorConfig>> {
    let Some(session_device_id) =
        managed_cuda_bridge_device_id(session_options, authority_provider, authority_domain)?
    else {
        return Ok(None);
    };
    Ok(Some(onnx_genai_ort::ManagedCudaAllocatorConfig::new(
        session_device_id,
        resource_governor.process_memory_manager(),
        Arc::new(resource_governor.device_authority()),
    )?))
}

/// Original package sources remain file-backed, unlike admitted keyed imports.
#[cfg(feature = "native-backend")]
pub(crate) struct PreparedFileWorkflow {
    pub(crate) directory: PipelineModelDirectory,
    pub(crate) weights: crate::keyed_weights::GraphWeightFiles,
    tokenizer: Tokenizer,
}
#[cfg(feature = "native-backend")]
#[derive(Clone, Copy)]
pub(crate) enum HostedWorkflowSource<'a> {
    Keyed(&'a PreparedWorkflow),
    Files(&'a PreparedFileWorkflow),
}
#[cfg(feature = "native-backend")]
impl PreparedFileWorkflow {
    pub(crate) fn resolve(
        root: &Path,
        config: &EngineConfig,
        options: &SessionOptions,
        selection: &onnx_genai_ort::ModelPackageSelection,
    ) -> anyhow::Result<Option<Self>> {
        if !root.is_dir() {
            return Ok(None);
        }
        if config.decode_backend != EngineDecodeBackend::Native
            || crate::engine::resolve_native_decode_device(config.native_device.clone(), options)?
                != crate::NativeDecodeDevice::Cpu
        {
            return Ok(None);
        }
        let directory = PipelineModelDirectory::load_with_metadata_preflight_and_selection(
            root,
            selection,
            |metadata| {
                WorkflowExecutionAdmission::from_metadata(metadata, EngineDecodeBackend::Native)
                    .require_supported()
                    .map_err(
                        |error| onnx_genai_model_io::ModelIoError::BackendExecution {
                            backend: "Native",
                            operation: "admit workflow execution".into(),
                            source: Box::new(error),
                        },
                    )
            },
            &config.onnx_load_limits,
        )
        .with_context(|| {
            format!(
                "admit original Native workflow sources at '{}'",
                root.display()
            )
        })?;
        let workflow = &directory.spec.workflow;
        let classification = onnx_genai_metadata::classify_workflow(workflow);
        if classification.is_single_decoder() {
            return Ok(None);
        }
        let Some(decoder) = classification.decoder_component() else {
            return Ok(None);
        };
        if !workflow.components[decoder]
            .contract
            .as_ref()
            .is_some_and(|contract| {
                contract.id == onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT
            })
        {
            return Ok(None);
        }
        let metadata = directory
            .metadata
            .as_ref()
            .context("original hosted workflow requires its full inference metadata")?;
        // These services have their own complete interpreters; do not bypass them.
        if metadata.adapters.is_some() || metadata.speculative.is_some() {
            return Ok(None);
        }
        if !config.startup_lora.is_empty() {
            return Ok(None);
        }
        resolve_hosted_decoder(&directory, |name| directory.model_paths.contains_key(name))?;
        // Original metadata/file admission above remains fallible. A valid
        // composite program outside this serving-loop executor's coverage keeps
        // its existing interpreted route rather than becoming a new load error.
        if validate_generation_workflow(workflow).is_err() {
            return Ok(None);
        }
        validate_workflow_adapter_support(workflow)?;

        let asset = directory.tokenizer_assets.per_component.get(decoder).or(directory.tokenizer_assets.shared.as_ref())
            .with_context(||format!("hosted decoder '{decoder}' has no declared tokenizer asset; provide its original tokenizer"))?;
        let tokenizer = asset
            .load()
            .context("load original hosted decoder tokenizer")?;
        let weights = crate::keyed_weights::GraphWeightFiles::resolve(&directory.root, metadata)?;
        let product = Self {
            directory,
            weights,
            tokenizer,
        };
        HostedWorkflowSource::Files(&product).admit_hosted_decoder_io()?;
        Ok(Some(product))
    }
}
#[cfg(feature = "native-backend")]
impl HostedWorkflowSource<'_> {
    pub(crate) fn directory(&self) -> &PipelineModelDirectory {
        match self {
            Self::Keyed(product) => &product.directory,
            Self::Files(product) => &product.directory,
        }
    }
    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Keyed(product) => &product.tokenizer,
            Self::Files(product) => &product.tokenizer,
        }
    }
    pub(crate) fn hosted_decoder(&self) -> anyhow::Result<&str> {
        match self {
            Self::Keyed(product) => product.hosted_decoder(),
            Self::Files(product) => resolve_hosted_decoder(&product.directory, |name| {
                product.directory.model_paths.contains_key(name)
            }),
        }
    }
    pub(crate) fn admit_hosted_decoder_io(
        &self,
    ) -> anyhow::Result<onnx_genai_metadata::DecoderAbi> {
        match self {
            Self::Keyed(product) => product.admit_hosted_decoder_io(),
            Self::Files(product) => {
                // PipelineModelDirectory has already performed actual file graph admission.
                let workflow = &product.directory.spec.workflow;
                validate_generation_workflow(workflow)?;
                let decoder = self.hosted_decoder()?;
                onnx_genai_metadata::decoder_abi(workflow,decoder).with_context(||format!("original hosted decoder '{decoder}' has invalid sequence/logits/state roles"))
            }
        }
    }
    pub(crate) fn memory_profile(
        &self,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> anyhow::Result<(u64, crate::engine::GraphMemoryEvidence)> {
        match self {
            Self::Keyed(product) => Ok((
                product.source_bytes,
                combine_graph_memory(
                    product
                        .graphs
                        .values()
                        .map(|model| crate::engine::analyze_graph_memory(&model.graph)),
                    false,
                ),
            )),
            Self::Files(product) => {
                file_workflow_memory_profile(&product.directory, &product.weights, limits)
            }
        }
    }
}
#[cfg(feature = "native-backend")]
fn file_workflow_memory_profile(
    directory: &PipelineModelDirectory,
    weights: &crate::keyed_weights::GraphWeightFiles,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<(u64, crate::engine::GraphMemoryEvidence)> {
    let bytes = directory
        .model_paths
        .values()
        .try_fold(0u64, |total, path| {
            total
                .checked_add(onnx_genai_model_io::model_weight_bytes(path, limits)?)
                .context("workflow component weight size overflow")
        })?;
    let graph = combine_graph_memory(
        directory
            .model_paths
            .values()
            .map(|path| {
                let files = weights.for_graph(path)?;
                crate::engine::analyze_model_memory_with_keyed_weights(
                    path,
                    files.map_or(&[][..], |files| files.containers.as_slice()),
                    limits,
                )
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
        false,
    );
    Ok((bytes, graph))
}
#[cfg(feature = "native-backend")]
fn resolve_hosted_decoder(
    directory: &PipelineModelDirectory,
    has_graph: impl Fn(&str) -> bool,
) -> anyhow::Result<&str> {
    let workflow = &directory.spec.workflow;
    let name=onnx_genai_metadata::classify_workflow(workflow).decoder_component().context("hosted workflow needs exactly one role-declared autoregressive decoder; declare an unambiguous target")?;
    let declaration = &workflow.components[name];
    for (port, role) in &declaration.ports.roles {
        anyhow::ensure!(
            declaration.ports.inputs.contains_key(port)
                || declaration.ports.outputs.contains_key(port),
            "hosted decoder '{name}' role {role:?} names nonexistent port '{port}'; bind semantic roles to its actual declared graph input/output ports"
        );
    }
    anyhow::ensure!(
        workflow.components[name]
            .contract
            .as_ref()
            .is_some_and(|contract| contract.id
                == onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT),
        "hosted decoder '{name}' has no autoregressive-decode contract; declare its actual executor contract"
    );
    anyhow::ensure!(
        has_graph(name),
        "hosted decoder '{name}' has no original graph source; retain its complete source product"
    );
    anyhow::ensure!(
        workflow
            .components
            .values()
            .filter(|component| component
                .contract
                .as_ref()
                .is_some_and(|contract| contract.id
                    == onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT))
            .count()
            == 1,
        "hosted workflow declares more than one autoregressive executor; select one actual decoder"
    );
    Ok(name)
}

#[cfg(feature = "native-backend")]
pub(crate) struct PreparedWorkflow {
    pub(crate) directory: PipelineModelDirectory,
    pub(crate) graphs: BTreeMap<String, native_component::NativeComponentGraph>,
    pub(crate) tokenizer: onnx_genai_model_io::Tokenizer,
    pub(crate) mapping: Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
    /// Unique original admitted container bytes, not a per-component sum.
    pub(crate) source_bytes: u64,
}

#[cfg(feature = "native-backend")]
impl PreparedWorkflow {
    pub(crate) fn uses_hosted_decoder(&self) -> bool {
        self.directory
            .spec
            .workflow
            .components
            .values()
            .any(|component| {
                component.contract.as_ref().is_some_and(|contract| {
                    contract.id
                        == onnx_genai_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT
                })
            })
    }

    fn admit_graphs(&self) -> anyhow::Result<()> {
        let metadata=self.directory.metadata.as_ref().context("prepared workflow has no original full metadata to admit; retain its typed program and preprocessing contracts")?;
        onnx_genai_metadata::validate_metadata(metadata).map_err(|errors| {
            anyhow::anyhow!("invalid prepared hosted metadata: {}", errors.join("; "))
        })?;
        anyhow::ensure!(
            metadata
                .pipeline
                .as_ref()
                .is_some_and(|spec| spec.workflow == self.directory.spec.workflow
                    && spec.additional_workflows == self.directory.spec.additional_workflows)
                && metadata.preprocessing == self.directory.preprocessing,
            "prepared workflow disagrees with its full metadata program; retain one canonical source"
        );
        anyhow::ensure!(
            metadata.adapters.is_none(),
            "prepared workflow has a top-level adapter service but no admitted adapter-service owner; use its complete service executor instead of skipping that required extension"
        );
        let workflow = &self.directory.spec.workflow;
        validate_workflow_adapter_support(workflow)?;
        onnx_genai_model_io::validate_prepared_graph_admission(
            &self.directory.spec,
            self.graphs
                .iter()
                .map(|(name, model)| (name.as_str(), &model.graph)),
        )?;
        // Compile the exact declared image program using the same generic
        // preprocessor as execution. No encoded image is decoded at admission.
        for (name, component) in &workflow.components {
            if let ComponentImplementation::Adapter { abi, .. } = &component.implementation
                && abi == onnx_genai_metadata::extensions::IMAGE_PREPROCESS_V1.identity
            {
                let image=metadata.preprocessing.as_ref().and_then(|spec|spec.image.as_ref()).with_context(||format!("hosted image adapter '{name}' requires its original preprocessing.image program"))?;
                let pixels=image.outputs.iter().find(|output|output.content=="pixels").and_then(|output|output.contract.as_ref()).with_context(||format!("hosted image adapter '{name}' requires a declared pixels TensorContract"))?;
                let shape=pixels.shape.iter().map(|dimension|match dimension{
                    onnx_genai_metadata::TensorDimension::Fixed(n) => Ok(*n),
                    other=>anyhow::bail!("hosted prepared image adapter '{name}' requires resolved pixels geometry at admission, got {other:?}; resolve the imported component's actual image dimensions before publishing its graph"),
                }).collect::<anyhow::Result<Vec<_>>>()?;
                onnx_genai_preprocess::image::GroupedVisionPreprocessor::from_input_and_program(
                    name, &shape, image,
                )
                .with_context(|| {
                    format!("admit original preprocessing.image for hosted adapter '{name}'")
                })?;
            }
        }
        Ok(())
    }

    /// Project the selected graph's canonical ABI for the Native decoder core
    /// without editing the full admitted program or its extensions.
    pub(crate) fn admit_hosted_decoder_io(
        &self,
    ) -> anyhow::Result<onnx_genai_metadata::DecoderAbi> {
        self.admit_graphs()?;
        let workflow = &self.directory.spec.workflow;
        validate_generation_workflow(workflow)?;
        let decoder = self.hosted_decoder()?;
        anyhow::ensure!(
            matches!(
                workflow.components[decoder].implementation,
                ComponentImplementation::Graph | ComponentImplementation::Onnx { .. }
            ),
            "hosted decoder '{decoder}' is not an admitted graph implementation; a core cannot substitute for its adapter semantics"
        );
        onnx_genai_metadata::decoder_abi(workflow,decoder).with_context(||format!("hosted graph '{decoder}' has no canonical decoder ABI; declare its real sequence/logits/state roles"))
    }

    /// Resolve one hosted step, without claiming that its auxiliary graphs are a decoder.
    pub(crate) fn hosted_decoder(&self) -> anyhow::Result<&str> {
        resolve_hosted_decoder(&self.directory, |name| self.graphs.contains_key(name))
    }
}

fn validate_workflow_adapter_support(workflow: &WorkflowSpec) -> anyhow::Result<()> {
    for (component, declaration) in &workflow.components {
        if let ComponentImplementation::Adapter { abi, version, .. } = &declaration.implementation
            && !workflow::supports_workflow_adapter(abi, version)
        {
            anyhow::bail!(
                "workflow adapter '{component}' requires unsupported ABI {abi}@{version}; select its registered workflow executor"
            );
        }
    }
    Ok(())
}

impl WorkflowRuntime {
    #[cfg(feature = "native-backend")]
    pub(crate) fn hosted_prepared(
        prepared: HostedWorkflowSource<'_>,
        device: crate::NativeDecodeDevice,
        memory_plan: &MemoryStrategyPlan,
        governor: &EngineResourceGovernor,
        config: &EngineConfig,
    ) -> anyhow::Result<Self> {
        let decoder = prepared.hosted_decoder()?;
        prepared.admit_hosted_decoder_io()?;
        Self::load_prepared_components(
            prepared,
            Some(decoder),
            device,
            memory_plan,
            governor,
            config,
        )
    }

    /// The authored program invokes all keyed graphs itself; no hosted decoder
    /// core (or fabricated decoder ABI) owns any of these components.
    #[cfg(feature = "native-backend")]
    pub(crate) fn interpreted_prepared(
        product: &PreparedWorkflow,
        config: &EngineConfig,
        device: crate::NativeDecodeDevice,
        provider: Option<&SharedMemoryAuthorityProvider>,
        host_planning: crate::engine::HostPlanningDomain,
    ) -> anyhow::Result<(Self, EngineResourceGovernor)> {
        anyhow::ensure!(
            matches!(
                device,
                crate::NativeDecodeDevice::Cpu
                    | crate::NativeDecodeDevice::Plugin { .. }
                    | crate::NativeDecodeDevice::TrustedDevicePlugin(_)
            ),
            "all-component prepared GGUF workflow requires Native CPU or Plugin placement; got {device:?}"
        );
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required,
            "all-component prepared GGUF workflow has no portable state-file participant; do not require native state files for this source"
        );
        anyhow::ensure!(
            matches!(config.speculative_mode, crate::SpeculativeMode::None)
                && config.draft_model.is_none()
                && matches!(config.kv_connector.backend, crate::KvConnectorBackend::Null),
            "all-component prepared GGUF workflow has no declared draft or external KV participant; clear draft/speculation and select the null KV connector"
        );
        anyhow::ensure!(
            !product.uses_hosted_decoder(),
            "prepared workflow declares a hosted decoder; load its generation ABI rather than an all-component runtime"
        );
        let domain = crate::memory_authority::DeviceCompatibilityDomain::Host;
        crate::engine::validate_shared_authority_limit(
            provider,
            &domain,
            config.limits.vram_limit,
        )?;
        product.admit_graphs()?;
        let source = HostedWorkflowSource::Keyed(product);
        let (source_bytes, graph) = source.memory_profile(&config.onnx_load_limits)?;
        let resident_f32_cache_bytes = if device == crate::NativeDecodeDevice::Cpu {
            product.graphs.values().fold(0u64, |total, graph| {
                total.saturating_add(crate::engine::cpu_weight_cache_predicted_bytes(
                    &graph.graph,
                ))
            })
        } else {
            0
        };
        let memory_plan = build_memory_strategy_plan(MemoryStrategyPlanInput {
            config,
            resolved_vram_bytes: resolve_vram_limit_bytes(&config.limits, None)?,
            residency_ceiling_bytes: resolve_memory_strategy_hot_tier_bytes(&config.limits, None)?,
            model_weight_bytes: source_bytes,
            resident_f32_cache_bytes,
            kv_config: crate::engine::governor_no_paged_kv_config(config)?,
            minimum_useful_weight_budget_bytes: graph
                .per_layer_weight_bytes
                .iter()
                .map(|layer| layer.bytes)
                .max()
                .unwrap_or(0),
            graph,
            required_device_non_weight_bytes: 0,
            default_dynamic_device_budget_bytes: None,
            inferred_policy_enabled: false,
            managed_vmm: false,
            overrides: Default::default(),
            advisory_only: true,
            shared_memory_weight_fallback: false,
            force_managed_weight_streaming: false,
        });
        log_memory_strategy_plan(&memory_plan, "prepared keyed workflow");
        let governor = component_governor(
            config,
            None,
            source_bytes,
            0,
            None,
            provider,
            &domain,
            Some(host_planning),
        )?;
        let runtime =
            Self::load_prepared_components(source, None, device, &memory_plan, &governor, config)?;
        runtime.admit_named_programs()?;
        Ok((runtime, governor))
    }

    #[cfg(feature = "native-backend")]
    fn load_prepared_components(
        prepared: HostedWorkflowSource<'_>,
        hosted_decoder: Option<&str>,
        device: crate::NativeDecodeDevice,
        memory_plan: &MemoryStrategyPlan,
        governor: &EngineResourceGovernor,
        config: &EngineConfig,
    ) -> anyhow::Result<Self> {
        let directory = prepared.directory();
        let workflow = &directory.spec.workflow;
        let scope = crate::ProcessorAllocationScope::external_host(
            Arc::new(governor.memory().clone()),
            &governor.process_memory_manager(),
        )?;
        let mut models = PipelineModels::hosted(
            directory.clone(),
            SessionOptions::default(),
            Some(prepared.tokenizer().clone()),
        );
        models.graph_io_metadata = match prepared {
            HostedWorkflowSource::Keyed(product) => product
                .graphs
                .iter()
                .map(|(name, model)| {
                    Ok((
                        name.clone(),
                        onnx_genai_model_io::graph_io_from_ir(&model.graph)?,
                    ))
                })
                .collect::<anyhow::Result<_>>()?,
            HostedWorkflowSource::Files(_) => directory
                .model_paths
                .iter()
                .map(|(name, path)| {
                    Ok((
                        name.clone(),
                        onnx_genai_model_io::graph_io_from_model_path(
                            path,
                            &config.onnx_load_limits,
                        )?,
                    ))
                })
                .collect::<anyhow::Result<_>>()?,
        };
        let mut runtime = Self::hosted(
            directory.root.clone(),
            workflow.clone(),
            EngineDecodeBackend::Native,
            memory_plan.clone(),
            models,
            directory
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.speculative.clone()),
            scope.clone(),
        )?;
        let resources = governor.managed_cpu_memory_resources(
            onnx_runtime_ep_cpu::CpuCacheRetention::new(memory_plan.f32_weight_cache_admitted),
        )?;
        let mut components = match prepared {
            HostedWorkflowSource::Keyed(product) => {
                let auxiliary = product
                    .graphs
                    .iter()
                    .filter(|(name, _)| Some(name.as_str()) != hosted_decoder)
                    .map(|(name, model)| {
                        (
                            name.clone(),
                            native_component::NativeComponentGraph {
                                graph: model.graph.clone(),
                                weights: model.weights.clone(),
                            },
                        )
                    })
                    .collect::<BTreeMap<_, _>>();
                native_component::NativeComponentSet::load(
                    native_component::NativeComponentSources::KeyedGraphs(&auxiliary),
                    &device,
                    resources,
                    Some(Arc::clone(&product.mapping)),
                    &config.onnx_load_limits,
                )?
            }
            HostedWorkflowSource::Files(product) => {
                let auxiliary = directory
                    .model_paths
                    .iter()
                    .filter(|(name, _)| Some(name.as_str()) != hosted_decoder)
                    .map(|(name, path)| (name.clone(), path.clone()))
                    .collect();
                native_component::NativeComponentSet::load(
                    native_component::NativeComponentSources::Files {
                        models: &auxiliary,
                        weights: &product.weights,
                    },
                    &device,
                    resources,
                    Some(governor.mapping_admission()),
                    &config.onnx_load_limits,
                )?
            }
        };
        components.bind_semantic_payload_scope(scope)?;
        runtime.backend.native_components = Some(RefCell::new(components));
        // Preprocessing is part of the same actual authored workflow, not a second pipeline.
        let plan = Arc::get_mut(&mut runtime.plan)
            .context("new prepared workflow unexpectedly shares its initialization plan")?;
        plan.preprocessing = directory.preprocessing.clone();
        plan.audio_memory = Some(governor.memory_accounting());
        plan.audio_decode_limits = config.audio_decode_limits;
        #[cfg(feature = "workflow-test-support")]
        {
            plan.provider_test_observer =
                config.__test_hooks.workflow_provider_test_observer.clone();
        }
        Ok(runtime)
    }

    /// Load a workflow package.
    ///
    /// Returns the interpreter and the one resource governor built for it. The
    /// governor is handed back rather than kept because exactly one exists per
    /// engine: a runtime holding its own beside the engine's would let each
    /// believe it had the whole tier to itself, and every reservation would be
    /// counted twice.
    pub fn from_dir_with_session_options(
        pipeline_dir: &Path,
        config: EngineConfig,
        session_options: SessionOptions,
    ) -> anyhow::Result<(Self, EngineResourceGovernor)> {
        Self::build(pipeline_dir, config, session_options, None)
    }

    pub fn from_dir_with_session_options_and_memory_authority_provider(
        pipeline_dir: &Path,
        config: EngineConfig,
        session_options: SessionOptions,
        provider: Arc<dyn MemoryAuthorityProvider>,
    ) -> anyhow::Result<(Self, EngineResourceGovernor)> {
        Self::build(pipeline_dir, config, session_options, Some(provider))
    }

    /// An interpreter over a workflow whose graph components the caller runs.
    ///
    /// A single-decoder package's decoder is executed by the engine's fused
    /// decode session — the executor registered for
    /// `onnx-genai.autoregressive-decode`, which owns paged KV, the device fast
    /// paths and the CUDA graph — so this runtime builds no ORT session for it,
    /// plans no execution islands, and holds no resource governor: the decode
    /// core it belongs to already owns all three, and a second of any of them
    /// would double-count the same bytes.
    ///
    /// What it does own is the interpreter, which is the point. The loop bound,
    /// the liveness predicate, the carries, the emits and the token stream come
    /// from the workflow the package declares, executed by the same
    /// `run_workflow_node` that executes a composite pipeline. There is one
    /// execution machinery; what differs between packages is which executor
    /// implements a declared step, and that is answered by the step's contract.
    pub(crate) fn hosted(
        package_root: std::path::PathBuf,
        workflow: WorkflowSpec,
        decode_backend: EngineDecodeBackend,
        memory_strategy_plan: MemoryStrategyPlan,
        models: PipelineModels,
        speculative: Option<onnx_genai_metadata::SpeculativeContract>,
        session_allocation_scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let execution_admission = WorkflowExecutionAdmission::from_speculative(
            speculative.as_ref(),
            Some(&workflow),
            decode_backend,
        );
        execution_admission.require_supported()?;
        let compiled_workflow = onnx_genai_metadata::lowering::compile_workflow(workflow.view())
            .map_err(|error| anyhow::anyhow!("Failed to lower workflow metadata: {error}"))?;
        let row_wise_outputs = workflow::workflow_row_wise_outputs(compiled_workflow.graph());
        let movable_emit_values =
            workflow::compile_movable_emit_values(compiled_workflow.graph(), &workflow);
        let device_bridge_components =
            workflow::compile_device_bridge_components(compiled_workflow.graph(), &HashSet::new());
        let fast_index = workflow::WorkflowFastIndex::build(&workflow, &compiled_workflow);
        Ok(Self {
            plan: Arc::new(runtime_state::WorkflowPlan {
                package_root,
                #[cfg(feature = "workflow-test-support")]
                provider_test_observer: None,
                workflow,
                compiled_workflow,
                fast_index,
                row_wise_outputs,
                movable_emit_values,
                device_bridge_components,
                memory_strategy_plan,
                audio_memory: None,
                audio_decode_limits:
                    onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
                decode_backend,
                execution_admission,
                adapter_service: None,
                preprocessing: None,
                speculative,
            }),
            worker: runtime_state::WorkerRuntimeState::new(session_allocation_scope),
            backend: runtime_state::WorkerBackend::new(
                models,
                Vec::new(),
                #[cfg(feature = "native-backend")]
                None,
            ),
            _ort_environment: None,
        })
    }

    /// Capture the immutable pieces needed to construct another hosted worker.
    pub(crate) fn hosted_worker_factory(
        &self,
        directory: PipelineModelDirectory,
    ) -> HostedWorkflowWorkerFactory {
        HostedWorkflowWorkerFactory {
            plan: Arc::clone(&self.plan),
            directory,
            session_allocation_scope: self.worker.session_allocation_scope.clone(),
        }
    }

    fn build(
        pipeline_dir: &Path,
        config: EngineConfig,
        mut session_options: SessionOptions,
        authority_provider: Option<SharedMemoryAuthorityProvider>,
    ) -> anyhow::Result<(Self, EngineResourceGovernor)> {
        session_options.onnx_load_limits = config.onnx_load_limits;
        anyhow::ensure!(
            !config.gguf_import.has_source_configs(),
            "workflow package {} has no GGUF source configuration consumer; remove --hf-config/--gguf-source-config or select original GGUF sources",
            pipeline_dir.display()
        );
        anyhow::ensure!(
            config.startup_lora.is_empty(),
            "--lora/--lora-scaled startup files require an ordinary Native CPU contracted decoder and its proved low-rank targets; this composite workflow has no startup file-registration capability"
        );
        let mut decode_backend = validate_pipeline_backend_request(config.decode_backend)?;
        let mut capability_error = None;
        let mut admitted_execution = None;
        let directory = match PipelineModelDirectory::load_with_metadata_preflight_and_selection(
            pipeline_dir,
            &onnx_genai_ort::ModelPackageSelection {
                variant: config.package_variant.clone(),
                ..Default::default()
            },
            |metadata| {
                if let Some(service) = &metadata.adapters {
                    adapters::WorkflowAdapterService::check_declaration(service).map_err(
                        |error| {
                            onnx_genai_model_io::ModelIoError::InvalidArgument(format!("{error:#}"))
                        },
                    )?;
                }
                decode_backend =
                    admit_keyed_weight_backend(decode_backend, !metadata.graph_weights.is_empty())
                        .map_err(|error| {
                            onnx_genai_model_io::ModelIoError::InvalidArgument(format!("{error:#}"))
                        })?;
                let admission = WorkflowExecutionAdmission::from_metadata(metadata, decode_backend);
                admission.require_supported().map_err(|error| {
                    capability_error = Some(error.clone());
                    onnx_genai_model_io::ModelIoError::InvalidArgument(error.to_string())
                })?;
                admitted_execution = Some(admission);
                Ok(())
            },
            &config.onnx_load_limits,
        ) {
            Ok(directory) => directory,
            Err(_) if capability_error.is_some() => {
                return Err(capability_error.expect("guarded by is_some").into());
            }
            Err(error) => {
                return Err(anyhow::anyhow!(
                    "Failed to resolve workflow package: {error}"
                ));
            }
        };
        let execution_admission = if directory.metadata.is_some() {
            admitted_execution
                .expect("metadata preflight stores the typed execution admission before loading")
        } else {
            WorkflowExecutionAdmission::Admitted
        };
        let authority_domain = crate::engine::session_device_domain(&session_options)?;
        crate::engine::validate_shared_authority_limit(
            authority_provider.as_ref(),
            &authority_domain,
            config.limits.vram_limit,
        )?;
        validate_workflow_adapter_support(&directory.spec.workflow)?;

        #[cfg(feature = "native-backend")]
        let graph_weights = directory
            .metadata
            .as_ref()
            .map(|metadata| {
                crate::keyed_weights::GraphWeightFiles::resolve(&directory.root, metadata)
            })
            .transpose()?
            .unwrap_or_default();
        #[cfg(feature = "native-backend")]
        let (model_weights_bytes, graph_memory) =
            file_workflow_memory_profile(&directory, &graph_weights, &config.onnx_load_limits)?;
        #[cfg(not(feature = "native-backend"))]
        let (model_weights_bytes, graph_memory) = {
            let model_weights_bytes =
                directory
                    .model_paths
                    .values()
                    .try_fold(0_u64, |total, path| {
                        total
                            .checked_add(onnx_genai_model_io::model_weight_bytes(
                                path,
                                &config.onnx_load_limits,
                            )?)
                            .context("workflow component weight size overflow")
                    })?;
            let graph_memory = combine_graph_memory(
                directory
                    .model_paths
                    .values()
                    .map(|path| {
                        #[cfg(feature = "native-backend")]
                        {
                            let files = graph_weights.for_graph(path)?;
                            crate::engine::analyze_model_memory_with_keyed_weights(
                                path,
                                files.map_or(&[][..], |files| files.containers.as_slice()),
                                &config.onnx_load_limits,
                            )
                        }
                        #[cfg(not(feature = "native-backend"))]
                        {
                            analyze_model_memory(path, &config.onnx_load_limits)
                        }
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?,
                false,
            );
            (model_weights_bytes, graph_memory)
        };
        let minimum_useful_weight_budget_bytes = graph_memory
            .per_layer_weight_bytes
            .iter()
            .map(|layer| layer.bytes)
            .max()
            .unwrap_or(0);
        // This early graph-memory accounting precedes native-device resolution,
        // so it must not fabricate a CUDA ordinal or VRAM capacity. Native
        // component sessions are resolved later when Native is selected; until
        // then the device (VRAM) capacity stays honestly `None` (#947), is
        // reported verbatim as `resolved_device_budget`, and never borrows the
        // host tier. The residency verdict is a separate fact, sized against
        // the measured host-RAM ceiling, so a fitting model reads
        // `FullResident` instead of `Unknown` without inventing a device number.
        let resolved_vram_bytes = resolve_vram_limit_bytes(&config.limits, None)?;
        let residency_ceiling_bytes = resolve_memory_strategy_hot_tier_bytes(&config.limits, None)?;
        #[cfg(feature = "native-cuda")]
        let memory_strategy_overrides = crate::engine::memory_strategy_overrides_from_cuda_env(
            onnx_runtime_ep_api::offload::DeviceOffloadPolicy::from_env(),
        );
        #[cfg(not(feature = "native-cuda"))]
        let memory_strategy_overrides = crate::engine::MemoryStrategyOverrides::default();
        let managed_vmm = matches!(config.limits.vram_limit, crate::ResourceLimit::Bytes(_));
        #[cfg(feature = "ort-cuda")]
        let managed_cuda_device_id = managed_cuda_bridge_device_id(
            &session_options,
            authority_provider.as_ref(),
            &authority_domain,
        )?;
        #[cfg(not(feature = "ort-cuda"))]
        let managed_cuda_device_id: Option<i32> = None;
        let memory_strategy_plan = build_memory_strategy_plan(MemoryStrategyPlanInput {
            config: &config,
            resolved_vram_bytes,
            residency_ceiling_bytes,
            model_weight_bytes: model_weights_bytes,
            // #971: the resident dequantised f32 MatMulNBits cache is a native
            // CPU EP kernel behaviour. Workflow components run on ORT sessions,
            // which use their own kernels, so there is no expansion here.
            resident_f32_cache_bytes: 0,
            kv_config: crate::engine::governor_no_paged_kv_config(&config)?,
            graph: graph_memory,
            required_device_non_weight_bytes: 0,
            minimum_useful_weight_budget_bytes,
            #[cfg(feature = "native-cuda")]
            default_dynamic_device_budget_bytes: Some(
                onnx_runtime_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES,
            ),
            #[cfg(not(feature = "native-cuda"))]
            default_dynamic_device_budget_bytes: None,
            inferred_policy_enabled: managed_vmm,
            managed_vmm,
            overrides: memory_strategy_overrides,
            advisory_only: true,
            // #864: WDDM shared-memory fallback is a Windows platform property.
            shared_memory_weight_fallback: cfg!(windows),
            force_managed_weight_streaming: crate::engine::force_managed_weight_streaming_enabled(),
        });
        log_memory_strategy_plan(&memory_strategy_plan, "workflow");
        let runtime_manages_initializer_residency = managed_cuda_device_id.is_some();
        let source_initializer_reservation = workflow_initializer_reservation_bytes(
            model_weights_bytes,
            0,
            runtime_manages_initializer_residency,
        )?;
        // Reserve every component's package bytes before constructing the first
        // session. CPU and ordinary ORT-CUDA sessions both own their initializer
        // residency, so both need the fixed claim. A non-advisory managed VMM
        // charges committed initializer pages itself and must not be charged a
        // second time here.
        let resource_governor = component_governor(
            &config,
            None,
            model_weights_bytes,
            source_initializer_reservation,
            managed_cuda_device_id.and_then(|device| u32::try_from(device).ok()),
            authority_provider.as_ref(),
            &authority_domain,
            None,
        )?;
        if runtime_manages_initializer_residency {
            let available = onnx_runtime_memory_governor::MemoryGovernor::available(
                &resource_governor.device_authority(),
                onnx_runtime_memory_api::Tier::Device,
            );
            anyhow::ensure!(
                model_weights_bytes <= available,
                "workflow source initializers require {model_weights_bytes} bytes before session \
                 construction, but the shared managed CUDA authority has only {available} bytes \
                 available"
            );
        }
        // CUDA Graph capture applies to stable linked execution islands. Enabling
        // it on every source component rejects valid setup/control-flow graphs
        // before the workflow planner can determine capture eligibility.
        let mut component_session_options = session_options.clone();
        #[cfg(feature = "ort-cuda")]
        let mut session_options = session_options;
        #[cfg(feature = "ort-cuda")]
        if let Some(allocator_config) = shared_cuda_allocator_config(
            &session_options,
            authority_provider.as_ref(),
            &authority_domain,
            &resource_governor,
        )? {
            component_session_options.use_managed_cuda_allocator(allocator_config.clone());
            session_options.use_managed_cuda_allocator(allocator_config);
        }
        component_session_options.graph_capture = false;
        // Under Native, every component executes on a native `InferenceSession`
        // (see `native_component`), so building an ORT `Session` for each one is
        // redundant, pulls in the ORT runtime unnecessarily, double-loads
        // weights, and misreports the execution provider — and a native-only
        // operator would make ORT reject the graph at load. Build ORT sessions
        // only for the ORT backend; under Native, load backend-neutral graph I/O
        // only (`PipelineModels::graph_io_metadata`) so the package's I/O
        // contract stays available without an ORT session.
        #[cfg(feature = "native-backend")]
        let native_device = if decode_backend == EngineDecodeBackend::Native {
            Some(crate::engine::resolve_native_decode_device(
                config.native_device.clone(),
                &session_options,
            )?)
        } else {
            None
        };
        let models = if decode_backend == EngineDecodeBackend::Native {
            PipelineModels::load_resolved_with_ort_session_filter(
                directory.clone(),
                component_session_options,
                |_| false,
            )
        } else {
            PipelineModels::load_resolved_with_component_options(
                directory.clone(),
                component_session_options,
                session_options,
            )
        }
        .map_err(|error| anyhow::anyhow!("Failed to load workflow components: {error}"))?;

        let speculative = directory
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.speculative.clone());
        let workflow = directory.spec.workflow;
        #[cfg(feature = "native-backend")]
        if let Some(device @ crate::NativeDecodeDevice::TrustedDevicePlugin(_)) = &native_device {
            for program in
                std::iter::once(&workflow).chain(directory.spec.additional_workflows.values())
            {
                if !program.state.is_empty()
                    || program.storage_policy
                        == onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost
                {
                    device.require_retained_state_support()?;
                }
            }
            if config.native_state_files == crate::NativeStateFilePolicy::Required {
                device.require_retained_state_support()?;
            }
        }
        let mut compiled_workflow =
            onnx_genai_metadata::lowering::compile_workflow(workflow.view())
                .map_err(|error| anyhow::anyhow!("Failed to lower workflow metadata: {error}"))?;
        let row_wise_outputs = workflow::workflow_row_wise_outputs(compiled_workflow.graph());
        let movable_emit_values =
            workflow::compile_movable_emit_values(compiled_workflow.graph(), &workflow);
        let aliasable_output_values =
            workflow::compile_aliasable_output_values(compiled_workflow.graph());
        let bridge_graph = compiled_workflow.graph().clone();
        // Source sessions stay resident when fusion adds linked sessions. Dry-run
        // the same island linker before constructing any linked session and
        // reserve the exact initializer payload of every island that can reach
        // session creation. This is a topology-derived maximum: a component
        // invoked in two different islands contributes twice, while a candidate
        // the linker rejects contributes nothing.
        // Values a speculative proposal driver consumes after a pass are real
        // consumers island fusion cannot see; keep them live in both the
        // reservation dry-run and the plan so the two agree.
        let speculative_live_values =
            speculative::externally_used_values(speculative.as_ref(), &workflow);
        let maximum_island_initializer_bytes = islands::maximum_execution_island_initializer_bytes(
            compiled_workflow.graph(),
            &workflow,
            &models,
            &speculative_live_values,
        )?;
        let maximum_initializer_reservation = workflow_initializer_reservation_bytes(
            model_weights_bytes,
            maximum_island_initializer_bytes,
            runtime_manages_initializer_residency,
        )?;
        let additional_initializer_reservation = maximum_initializer_reservation
            .checked_sub(source_initializer_reservation)
            .context("workflow initializer reservation accounting underflow")?;
        let island_reservation_admitted = if runtime_manages_initializer_residency {
            let available = onnx_runtime_memory_governor::MemoryGovernor::available(
                &resource_governor.device_authority(),
                onnx_runtime_memory_api::Tier::Device,
            );
            if maximum_island_initializer_bytes <= available {
                true
            } else {
                tracing::warn!(
                    additional_initializer_reservation = maximum_island_initializer_bytes,
                    available,
                    "workflow execution-island fusion declined because duplicate initializer \
                     residency was not admitted"
                );
                false
            }
        } else {
            match resource_governor.plan().reserve(
                Holder::FixedDeviceReservation,
                additional_initializer_reservation,
            ) {
                Ok(_) => true,
                Err(error) => {
                    tracing::warn!(
                        additional_initializer_reservation,
                        %error,
                        "workflow execution-island fusion declined because duplicate initializer \
                         residency was not admitted"
                    );
                    false
                }
            }
        };
        let execution_islands =
            if island_reservation_admitted && decode_backend != EngineDecodeBackend::Native {
                // Execution islands are an ORT `IoBinding` / CUDA-graph
                // performance optimization. Native deliberately does not plan
                // them: it retains the compiled graph's individual component
                // nodes and drives each through the native seam. This is a
                // functional path without ORT fallback, not an island or
                // performance-parity claim.
                compiled_workflow
                    .rewrite_graph_preserving_state_plan(|graph| {
                        islands::plan_execution_islands(
                            graph,
                            &workflow,
                            &models,
                            &aliasable_output_values,
                            &speculative_live_values,
                        )
                    })
                    .map_err(|error| {
                        anyhow::anyhow!("Failed to plan workflow execution islands: {error}")
                    })?
            } else {
                Vec::new()
            };
        let live_island_initializer_bytes =
            islands::execution_island_initializer_bytes(&execution_islands)?;
        let live_initializer_reservation = workflow_initializer_reservation_bytes(
            model_weights_bytes,
            live_island_initializer_bytes,
            runtime_manages_initializer_residency,
        )?;
        let unused_initializer_reservation = if island_reservation_admitted {
            maximum_initializer_reservation
                .checked_sub(live_initializer_reservation)
                .context("live workflow initializer residency exceeded its admitted maximum")?
        } else {
            0
        };
        let released = resource_governor.plan().release(
            Holder::FixedDeviceReservation,
            unused_initializer_reservation,
        );
        anyhow::ensure!(
            released == unused_initializer_reservation,
            "workflow initializer reservation release mismatch: requested \
             {unused_initializer_reservation} bytes, released {released}"
        );
        let island_components = execution_islands
            .iter()
            .flat_map(|island| island.components().iter().cloned())
            .collect::<HashSet<_>>();
        let device_bridge_components =
            workflow::compile_device_bridge_components(&bridge_graph, &island_components);
        // Load a native session per component only when the native backend was
        // requested, bound to the resolved native device/EP. The ORT
        // `PipelineModels` above holds only backend-neutral graph I/O in that
        // case (no ORT sessions were built).
        let session_allocation_scope = crate::ProcessorAllocationScope::external_host(
            Arc::new(resource_governor.memory().clone()),
            &resource_governor.process_memory_manager(),
        )
        .context("bind workflow state tables to the actual Engine Host authority")?;
        #[cfg(feature = "native-backend")]
        let native_components = if decode_backend == EngineDecodeBackend::Native {
            let device = native_device
                .as_ref()
                .expect("native device is resolved when the decode backend is Native");
            let mut components = native_component::NativeComponentSet::load(
                native_component::NativeComponentSources::Files {
                    models: &directory.model_paths,
                    weights: &graph_weights,
                },
                device,
                {
                    let retention = onnx_runtime_ep_cpu::CpuCacheRetention::new(
                        memory_strategy_plan.f32_weight_cache_admitted,
                    );
                    match if workflow.storage_policy == onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost
                        || directory.spec.additional_workflows.values().any(|program| program.storage_policy == onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost)
                    { onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost } else { workflow.storage_policy } {
                        onnx_genai_metadata::WorkflowStoragePolicy::PrivateHost => resource_governor.managed_cpu_memory_resources(retention)
                            .context("bind declared private Host workflow payloads to the Engine Host/process authority")?,
                        onnx_genai_metadata::WorkflowStoragePolicy::Reusable => resource_governor.cpu_memory_resources(retention),
                    }
                },
                // Admit mapped external weight sources when the selected plugin
                // declares Host mapped-weight resources so multi-component
                // packages share one certified mmap per shard and import weights
                // persistently onto the accelerator.
                matches!(
                    device,
                    crate::native_decode::NativeDecodeDevice::Plugin {
                        plugin_host_resources: Some(_),
                        ..
                    }
                )
                .then(|| resource_governor.mapping_admission()),
                &config.onnx_load_limits,
            )?;
            components.bind_semantic_payload_scope(session_allocation_scope.clone())?;
            if config.native_state_files != crate::NativeStateFilePolicy::Disabled {
                let support = (|| -> anyhow::Result<_> {
                    state_file::require_supported_platform()?;
                    anyhow::ensure!(
                        directory.adapters.is_none()
                            && speculative.is_none()
                            && execution_islands.is_empty(),
                        "portable workflow files require complete ordinary Native CPU participants; adapter services, speculative workflows and execution islands need their own portable participants"
                    );
                    // A complete file participant includes authored map/output
                    // carriers as well as kernel codecs. Reuse the interpreter's
                    // resolved dtype classification rather than a file allowlist.
                    for (name, cell) in compiled_workflow
                        .state_plan()
                        .session_cells()
                        .filter(|(_, cell)| cell.transaction.required)
                    {
                        workflow::workflow_value_dtype(name, &cell.contract.dtype).with_context(
                            || format!("admit required workflow file cell '{name}' at load"),
                        )?;
                    }
                    for (name, output) in &workflow.outputs {
                        workflow::workflow_value_dtype(name, &output.contract.dtype).with_context(
                            || format!("admit workflow file output '{name}' at load"),
                        )?;
                    }
                    components.require_portable_provider()?;
                    components.portable_content_identity(&models, &graph_weights)
                })();
                match support {
                    Ok(identity) => components.portable_identity = Some(identity),
                    Err(error)
                        if config.native_state_files == crate::NativeStateFilePolicy::Required =>
                    {
                        return Err(error.context(
                            "admit required portable workflow state files at package construction",
                        ));
                    }
                    Err(_) => {}
                }
            }
            Some(RefCell::new(components))
        } else {
            None
        };
        #[cfg(feature = "native-backend")]
        anyhow::ensure!(
            config.native_state_files != crate::NativeStateFilePolicy::Required
                || native_components
                    .as_ref()
                    .is_some_and(|set| set.borrow().portable_identity.is_some()),
            "required workflow state files need complete Native CPU participants and package identity; select backend=native and a supported workflow"
        );
        let ort_environment = models.environment_handle();
        let worker = runtime_state::WorkerRuntimeState::new(session_allocation_scope);
        if directory.adapters.is_some() {
            let mut cache =
                adapters::AdapterCache::new(std::rc::Rc::new(resource_governor.memory().clone()));
            if let Some(max_entries) = config.adapter_cache_max_entries {
                cache = cache.with_max_entries(max_entries.get());
            }
            *worker.adapter_cache.borrow_mut() = cache;
        }
        let fast_index = workflow::WorkflowFastIndex::build(&workflow, &compiled_workflow);
        let runtime = Self {
            plan: Arc::new(runtime_state::WorkflowPlan {
                package_root: directory.root.clone(),
                #[cfg(feature = "workflow-test-support")]
                provider_test_observer: config.__test_hooks.workflow_provider_test_observer.clone(),
                workflow,
                compiled_workflow,
                fast_index,
                row_wise_outputs,
                movable_emit_values,
                device_bridge_components,
                memory_strategy_plan,
                audio_memory: Some(resource_governor.memory_accounting()),
                audio_decode_limits: config.audio_decode_limits,
                decode_backend,
                execution_admission,
                adapter_service: directory
                    .adapters
                    .map(adapters::WorkflowAdapterService::admit)
                    .transpose()?,
                preprocessing: directory.preprocessing,
                speculative,
            }),
            worker,
            backend: runtime_state::WorkerBackend::new(
                models,
                execution_islands,
                #[cfg(feature = "native-backend")]
                native_components,
            ),
            _ort_environment: ort_environment,
        };
        runtime.admit_named_programs()?;
        Ok((runtime, resource_governor))
    }

    pub fn decode_backend(&self) -> EngineDecodeBackend {
        self.plan.decode_backend
    }

    pub(crate) fn require_execution_admitted(&self) -> anyhow::Result<()> {
        self.plan.execution_admission.require_supported()?;
        Ok(())
    }

    pub(crate) fn reject_dflash_raw_execution(&self, operation: &str) -> anyhow::Result<()> {
        self.require_execution_admitted()?;
        if self.is_dflash() {
            return Err(crate::engine::PackageExecutionError::DFlashRawWorkflowApi {
                operation: operation.to_string(),
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn is_dflash(&self) -> bool {
        matches!(
            self.plan
                .speculative
                .as_ref()
                .map(|contract| &contract.proposal_execution),
            Some(onnx_genai_metadata::SpeculativeProposalExecution::DflashFlatBlock { .. })
        )
    }

    #[cfg(test)]
    pub(crate) fn set_execution_admission_for_test(
        &mut self,
        admission: WorkflowExecutionAdmission,
    ) {
        Arc::get_mut(&mut self.plan)
            .expect("a fresh test runtime has one plan owner")
            .execution_admission = admission;
    }

    #[cfg(test)]
    pub(crate) fn output_publication_state_for_test(&self) -> (usize, usize) {
        (
            self.worker.session_outputs.borrow().len(),
            self.worker.last_output_publications.borrow().len(),
        )
    }

    /// The immutable plan this runtime executes (§3.1).
    ///
    /// Handed out behind an `Arc` because that is what it is: frozen at load and
    /// therefore shareable. Nothing yet shares it — there is one worker — but a
    /// caller that could only borrow it would have to be rewritten before one
    /// could, and the point of the split is that it does not.
    #[cfg(test)]
    pub(crate) fn plan(&self) -> &Arc<runtime_state::WorkflowPlan> {
        &self.plan
    }

    /// Open one execution pass over this worker's state (§3.3).
    ///
    /// Minting the pass id here is what invalidates the previous pass's cached
    /// service state: an island or a stable binding compares the id it was
    /// written under against the id of the pass now running.
    pub(crate) fn begin_pass(&self, max_iterations_only: bool) -> runtime_state::WorkflowPass {
        self.worker.begin_pass(max_iterations_only)
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn processor_host_tensor_allocator(
        &self,
        authority: onnx_runtime_memory_governor::MemoryAuthorityId,
        manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
    ) -> anyhow::Result<Option<onnx_runtime_session::HostTensorAllocator>> {
        self.backend.native_components.as_ref()
            .context("Native workflow processor payloads require loaded Native components; reload the package with its declared Native backend")?
            .borrow().host_tensor_allocator(authority, manager)
    }

    /// Number of native component invocations performed by this engine so far,
    /// or `None` when it is not running the native backend. Lets tests prove the
    /// native sessions — not an ORT fallback — executed a workflow.
    #[cfg(feature = "native-backend")]
    #[cfg(test)]
    pub(crate) fn inspect_native_component_sessions(
        &self,
        inspect: &mut dyn FnMut(&str, &onnx_runtime_session::InferenceSession),
    ) {
        if let Some(components) = &self.backend.native_components {
            components.borrow().inspect_sessions(inspect);
        }
    }

    #[cfg(feature = "native-backend")]
    pub fn native_component_run_count(&self) -> Option<u64> {
        self.backend
            .native_components
            .as_ref()
            .map(|set| set.borrow().run_count())
    }

    /// `(device_input_bindings, device_outputs)` accumulated by the native
    /// backend, or `None` when not running the native backend. Non-zero
    /// `device_input_bindings` proves an intermediate or recurring/state tensor
    /// entered a component still device-resident (bound zero-copy, no host
    /// round-trip); both are always zero on the CPU native device. Lets a CUDA
    /// test prove end-to-end device residency rather than a host round-trip.
    #[cfg(feature = "native-backend")]
    pub fn native_device_residency_counts(&self) -> Option<(u64, u64)> {
        self.backend
            .native_components
            .as_ref()
            .map(|set| set.borrow().device_residency_counts())
    }

    /// Where a declared component will execute its tensors.
    ///
    /// Placement is configured, not discovered: the native backend is built for
    /// a resolved device, and every component it holds a session for runs
    /// there. An interpreter construct that has to *build* a tensor for a
    /// component — a speculative chain's fused proposer input — can therefore
    /// build it in the right memory the first time, instead of assembling it on
    /// the host and letting the binding upload it once per draft token.
    ///
    /// Anything else — the ORT backend, or a native CPU device — is host, which
    /// is what keeps a CPU or ORT run byte-identical to what it was. That is a
    /// statement about where a construct *builds* its own tensors, not a claim
    /// about every value it will see: an ORT session on a CUDA device can still
    /// publish device-resident outputs, and a construct meeting one adopts it
    /// explicitly rather than assuming.
    pub(crate) fn component_execution_residency(&self) -> anyhow::Result<device_ops::Residency> {
        #[cfg(feature = "native-backend")]
        if let Some(components) = self.backend.native_components.as_ref()
            && let Some(ordinal) = components.borrow().cuda_ordinal()
        {
            let device = i32::try_from(ordinal).map_err(|_| {
                anyhow::anyhow!(
                    "the native backend reports CUDA device ordinal {ordinal}, which does not fit \
                     in the i32 a CUDA device id is; select a device in 0..={} with \
                     ONNX_GENAI_CUDA_DEVICE",
                    i32::MAX
                )
            })?;
            return Ok(device_ops::Residency::Cuda(device));
        }
        Ok(device_ops::Residency::Host)
    }

    /// The workflow this runtime executes.
    pub(crate) fn workflow_spec(&self) -> &onnx_genai_metadata::WorkflowSpec {
        &self.plan.workflow
    }

    pub(crate) fn resolved_state_plan(
        &self,
    ) -> &onnx_genai_metadata::state_plan::ResolvedStatePlan {
        self.plan.compiled_workflow.state_plan()
    }

    pub(crate) fn transaction_effect_domains(&self) -> Vec<String> {
        self.plan
            .compiled_workflow
            .initial_effects()
            .keys()
            .cloned()
            .collect()
    }

    pub(crate) fn session_effect_cursor(&self, session_id: &str, effect: &str) -> Option<u64> {
        self.worker
            .session_effects
            .borrow()
            .get_cell(session_id, effect)
            .copied()
    }

    pub(crate) fn output_names(&self) -> Vec<String> {
        self.plan.workflow.outputs.keys().cloned().collect()
    }

    pub(crate) fn session_turn_version(&self, session_id: &str) -> u64 {
        self.worker
            .session_turn_versions
            .borrow()
            .get(session_id)
            .map_or(0, |stamp| stamp.value)
    }

    pub(crate) fn bind_session_turn_version(
        &self,
        session_id: &str,
    ) -> anyhow::Result<SessionTurnVersion> {
        let mut versions = self.worker.session_turn_versions.borrow_mut();
        if let Some(stamp) = versions.get(session_id) {
            return Ok(stamp.clone());
        }
        let mut key = String::new();
        key.try_reserve_exact(session_id.len())
            .context("reserve named-session incarnation identity before binding a plan")?;
        key.push_str(session_id);
        versions
            .try_reserve(1)
            .context("reserve live named-session incarnation table before binding a plan")?;
        let stamp = SessionTurnVersion::new(0);
        versions.insert(key, stamp.clone());
        Ok(stamp)
    }

    pub(crate) fn session_version_matches(
        &self,
        session_id: &str,
        expected: &SessionTurnVersion,
    ) -> bool {
        self.worker
            .session_turn_versions
            .borrow()
            .get(session_id)
            .is_some_and(|actual| actual.matches(expected))
    }

    fn prepare_session_version_advance(
        &self,
        session_id: &str,
        expected: &SessionTurnVersion,
    ) -> anyhow::Result<PreparedSessionVersionAdvance<'_>> {
        anyhow::ensure!(
            self.session_version_matches(session_id, expected),
            "prepared workflow turn for session '{session_id}' is stale: its committed version {} or incarnation changed; rebuild the plan after the earlier turn, reset or close",
            expected.value
        );
        let next = SessionTurnVersion::next_value(session_id, expected.value)?;
        let mut session = String::new();
        session
            .try_reserve_exact(session_id.len())
            .context("reserve named-session version identity before execution or reset")?;
        session.push_str(session_id);
        Ok(PreparedSessionVersionAdvance {
            versions: &self.worker.session_turn_versions,
            session,
            next,
            incarnation: Arc::clone(&expected.incarnation),
        })
    }

    pub(crate) fn prepare_session_replacement_version(
        &self,
        target: &str,
    ) -> anyhow::Result<PreparedSessionVersionReplacement<'_>> {
        self.require_session_idle(target)?;
        let value = SessionTurnVersion::next_value(target, self.session_turn_version(target))?;
        PreparedSessionVersionReplacement::prepare(&self.worker, target, value)
    }

    pub(crate) fn session_has_active_turn(&self, session_id: &str) -> bool {
        self.worker.session_leases.borrow().contains(session_id)
    }

    fn capture_committed_maps(
        &self,
        session_id: &str,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<CommittedWorkflowSessionState> {
        anyhow::ensure!(
            !self.session_has_active_turn(session_id),
            "cannot capture workflow session '{session_id}' during an active turn; wait for commit or abort"
        );
        let state_plan = self.resolved_state_plan();
        let state_map = self.worker.session_state.borrow();
        let effect_map = self.worker.session_effects.borrow();
        let output_map = self.worker.session_outputs.borrow();
        let cells = state_plan
            .session_cells()
            .filter(|(_, cell)| {
                cell.transaction.required
                    && state_map.get_cell(session_id, &cell.identity.0).is_some()
            })
            .count();
        let effects_count = effect_map
            .iter()
            .filter(|((owner, _), _)| owner == session_id)
            .count();
        let outputs_count = output_map
            .iter()
            .filter(|((owner, _, _), _)| owner == session_id)
            .count();
        let mut names = 0u64;
        let mut add_name = |name: &str| -> anyhow::Result<()> {
            names = names
                .checked_add(u64::try_from(name.len())?)
                .context("workflow capture name inventory overflows")?;
            Ok(())
        };
        for (_, cell) in state_plan
            .session_cells()
            .filter(|(_, cell)| cell.transaction.required)
        {
            if state_map.get_cell(session_id, &cell.identity.0).is_some() {
                add_name(&cell.identity.0)?;
            }
        }
        for ((owner, name), _) in effect_map.iter() {
            if owner == session_id {
                add_name(name)?;
            }
        }
        for ((owner, name, stream), _) in output_map.iter() {
            if owner == session_id {
                add_name(name)?;
                add_name(&stream.0)?;
            }
        }
        let metadata = scope.reserve_external(
            CommittedWorkflowSessionState::metadata_bytes(cells, effects_count, outputs_count, names)?,
            crate::ProcessorAllocationRole::History,
        ).context("admit complete workflow snapshot entry/name descriptors before copying; release Host headroom")?;
        let mut semantic_state = Vec::new();
        semantic_state
            .try_reserve_exact(cells)
            .context("reserve admitted workflow snapshot state slots")?;
        for (_, cell) in state_plan
            .session_cells()
            .filter(|(_, cell)| cell.transaction.required)
        {
            if let Some(value) = state_map.get_cell(session_id, &cell.identity.0) {
                semantic_state.push((
                    session_tables::owned_string(&cell.identity.0)?,
                    value.try_clone(scope).with_context(|| {
                        format!("capture governed workflow state '{}'", cell.identity.0)
                    })?,
                ));
            }
        }
        let mut effects = Vec::new();
        effects
            .try_reserve_exact(effects_count)
            .context("reserve admitted workflow snapshot effect slots")?;
        for ((owner, name), cursor) in effect_map.iter() {
            if owner == session_id {
                effects.push((session_tables::owned_string(name)?, *cursor));
            }
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(outputs_count)
            .context("reserve admitted workflow snapshot output slots")?;
        for ((owner, name, stream), state) in output_map.iter() {
            if owner != session_id {
                continue;
            }
            outputs.push((
                session_tables::owned_string(name)?,
                OutputStreamId(session_tables::owned_string(&stream.0)?),
                turn_transaction::CommittedOutputState {
                    head: state.head,
                    cursor: state.cursor,
                    lineage: state.lineage,
                    closed: state.closed,
                    legacy_event_sequence: state.legacy_event_sequence,
                    payload: state
                        .payload
                        .as_ref()
                        .map(|value| value.try_clone(scope))
                        .transpose()?,
                },
            ));
        }
        CommittedWorkflowSessionState::fund_captured(
            metadata,
            semantic_state,
            effects,
            outputs,
            self.session_turn_version(session_id),
        )
    }

    pub(crate) fn capture_session_state(
        &self,
        session_id: &str,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<WorkflowSessionSnapshot> {
        let maps = self.capture_committed_maps(session_id, scope)?;
        #[cfg(feature = "native-backend")]
        let native_components = self
            .backend
            .native_components
            .as_ref()
            .map(|set| set.borrow_mut().capture_fork_snapshot(session_id))
            .transpose()?
            .flatten();
        Ok(WorkflowSessionSnapshot {
            maps,
            #[cfg(feature = "native-backend")]
            native_components,
        })
    }

    pub(crate) fn install_session_fork(
        &self,
        session_id: &str,
        snapshot: WorkflowSessionSnapshot,
    ) -> anyhow::Result<()> {
        self.require_session_idle(session_id)?;
        anyhow::ensure!(
            !self
                .worker
                .session_state
                .borrow()
                .keys()
                .any(|(session, _)| session == session_id)
                && !self
                    .worker
                    .session_effects
                    .borrow()
                    .keys()
                    .any(|(session, _)| session == session_id)
                && !self
                    .worker
                    .session_outputs
                    .borrow()
                    .keys()
                    .any(|(session, _, _)| session == session_id),
            "workflow session '{session_id}' already owns semantic state"
        );

        let replacement = PreparedSessionVersionReplacement::prepare(
            &self.worker,
            session_id,
            snapshot.maps.turn_version,
        )?;
        #[cfg(feature = "native-backend")]
        let component_publication = if let Some(state) = snapshot.native_components {
            let set = self.backend.native_components.as_ref()
                .context("workflow fork has Native component state but destination backend has no Native components; reload the original package")?;
            let prepared = set.borrow_mut().prepare_fork_snapshot(session_id, state)?;
            Some((set, prepared))
        } else {
            None
        };
        snapshot
            .maps
            .install(&self.worker, session_id, replacement)?;
        #[cfg(feature = "native-backend")]
        if let Some((set, prepared)) = component_publication {
            set.borrow_mut().publish_fork_snapshot(prepared);
        }
        Ok(())
    }

    /// How many device→host materializations this runtime has performed.
    ///
    /// Summed over the iteration variants this runtime authored, for the same
    /// reason the counter lives on the runtime rather than at its call sites: a
    /// copy is counted without the copier having to remember to count itself.
    /// A variant is a second interpreter over the same package, so a copy it
    /// performs is a copy this package performed — and a residency ratchet that
    /// read only the parent would pass while a variant staged a tensor down.
    pub fn host_staging_count(&self) -> u64 {
        self.fold_counter(WorkflowRuntime::own_host_staging_count)
    }

    /// How many bytes this runtime has deliberately read back off a device.
    pub fn device_readback_bytes(&self) -> u64 {
        self.fold_counter(WorkflowRuntime::own_device_readback_bytes)
    }

    fn own_host_staging_count(&self) -> u64 {
        self.worker.counters.host_staging_count.get()
    }

    fn own_device_readback_bytes(&self) -> u64 {
        self.worker.counters.device_readback_bytes.get()
    }

    /// This runtime's own count plus every iteration variant's.
    ///
    /// One level deep is exhaustive: a variant's body declares one iteration
    /// step and `iteration_variant` refuses to re-author a body that has none,
    /// so a variant can never hold variants of its own.
    fn fold_counter(&self, counter: fn(&WorkflowRuntime) -> u64) -> u64 {
        counter(self)
            + self
                .worker
                .iteration_runtimes
                .borrow()
                .values()
                .map(|variant| counter(variant))
                .sum::<u64>()
    }

    /// How many nodes this runtime executed per declared contract.
    ///
    /// Aggregated across the iteration variants this runtime authored, because
    /// they are the same package's loop expressed with a different body: a
    /// caller asking what this package executed wants one answer, not one per
    /// algorithm it happened to run.
    pub fn contract_executions(&self) -> std::collections::BTreeMap<String, u64> {
        let mut executed = self.worker.counters.contract_executions.borrow().clone();
        for variant in self.worker.iteration_runtimes.borrow().values() {
            for (contract, count) in variant.contract_executions() {
                *executed.entry(contract).or_default() += count;
            }
        }
        executed
    }

    /// This package's generation loop, re-authored to declare `policy`.
    ///
    /// The selection of an iteration algorithm happens *here and only here*:
    /// the caller names the policy it is serving — a row-major batch, a
    /// speculative block — and gets an interpreter over a body whose node
    /// declares that policy's contract. Nothing downstream inspects the package
    /// to decide which executor advances the loop; the interpreter dispatches on
    /// the contract the authored node names, exactly as it does for the
    /// single-token body.
    pub(crate) fn iteration_runtime(
        &self,
        policy: IterationPolicy,
    ) -> anyhow::Result<Rc<WorkflowRuntime>> {
        if let Some(existing) = self.worker.iteration_runtimes.borrow().get(&policy) {
            return Ok(Rc::clone(existing));
        }
        let mut variant =
            onnx_genai_metadata::decoder_workflow::iteration_variant(&self.plan.workflow, policy)
                .map_err(|error| {
                anyhow::anyhow!(
                    "this package's declared generation loop cannot be re-authored as \
                         {policy:?}: {error}"
                )
            })?;
        if policy == IterationPolicy::ContinuousBatch {
            // This variant is created only behind the continuous scheduler,
            // which has already admitted and assigned every live row. Record
            // that proven batching boundary on the runtime-local component so
            // the universal pre-dispatch check does not mistake scheduler
            // capacity for an undeclared package capability.
            let component = variant
                .components
                .get_mut(onnx_genai_metadata::decoder_workflow::BATCH_STEP_COMPONENT)
                .context("continuous-batch variant has no batch_step component")?;
            component.batch_capacity = Some(onnx_genai_metadata::ComponentBatchCapacity::default());
        }
        generation::validate_generation_workflow(&variant)?;
        // A variant body invokes bindings only, so the directory it is built
        // over names no artifacts. Declaring that explicitly — rather than
        // handing it the package's model paths — is what makes "the executor
        // owns the session" a checked property: an ONNX node reaching this
        // interpreter would fail to resolve, instead of quietly loading a
        // second copy of the decoder.
        let directory = PipelineModelDirectory {
            root: self.plan.package_root.clone(),
            metadata_path: None,
            spec: onnx_genai_metadata::PipelineSpec {
                additional_workflows: Default::default(),
                workflow: variant.clone(),
            },
            adapters: None,
            metadata: None,
            preprocessing: None,
            model_paths: BTreeMap::new(),
            tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
                shared: None,
                per_component: BTreeMap::new(),
            },
        };
        let runtime = Rc::new(WorkflowRuntime::hosted(
            self.plan.package_root.clone(),
            variant,
            self.plan.decode_backend,
            self.plan.memory_strategy_plan.clone(),
            PipelineModels::hosted(directory, SessionOptions::default(), None),
            self.plan.speculative.clone(),
            self.worker.session_allocation_scope.clone(),
        )?);
        self.worker
            .iteration_runtimes
            .borrow_mut()
            .insert(policy, Rc::clone(&runtime));
        Ok(runtime)
    }

    /// Record one node executed through a declared contract.
    pub(crate) fn record_contract_execution(&self, contract: &str) {
        *self
            .worker
            .counters
            .contract_executions
            .borrow_mut()
            .entry(contract.to_string())
            .or_default() += 1;
    }

    fn require_session_idle(&self, session_id: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.session_has_active_turn(session_id),
            "cannot reset, close or replace workflow session '{session_id}' during an active named turn; wait for commit or abort"
        );
        Ok(())
    }
    fn clear_committed_session_data(&self, session_id: &str) -> anyhow::Result<()> {
        #[cfg(feature = "native-backend")]
        if let Some(components) = self.backend.native_components.as_ref() {
            components.borrow_mut().forget_semantic_owner(session_id)?;
        }
        self.worker
            .session_state
            .borrow_mut()
            .retain(|(session, _), _| session != session_id);
        self.worker
            .session_effects
            .borrow_mut()
            .retain(|(session, _), _| session != session_id);
        self.worker
            .session_outputs
            .borrow_mut()
            .retain(|(session, _, _), _| session != session_id);
        Ok(())
    }

    /// Reset data without resurrecting the previous committed incarnation.
    pub(crate) fn reset_session_state(&self, session_id: &str) -> anyhow::Result<()> {
        self.require_session_idle(session_id)?;
        let version = self.prepare_session_replacement_version(session_id)?;
        self.clear_committed_session_data(session_id)?;
        version.publish();
        Ok(())
    }

    /// Final close releases the live incarnation, including an exhausted
    /// version. Old plans retain its identity and cannot match a new slot
    /// created later under the same raw name; no worker tombstone is retained.
    pub(crate) fn forget_session(&self, session_id: &str) -> anyhow::Result<()> {
        self.require_session_idle(session_id)?;
        self.clear_committed_session_data(session_id)?;
        self.worker
            .session_turn_versions
            .borrow_mut()
            .remove(session_id);
        Ok(())
    }

    /// Length of the conversation this session has accumulated, when the
    /// package declares one.
    ///
    /// `None` means the package declares no prompt continuation, so there is no
    /// conversation length to report and the caller keeps its own count.
    pub(crate) fn session_conversation_len(&self, session_id: &str) -> Option<usize> {
        let cell = self.session_continuation_cell()?;
        Some(
            self.worker
                .session_state
                .borrow()
                .get_cell(session_id, cell)
                .map_or(0, |value| value.numel()),
        )
    }

    /// Whether this package continues a conversation by putting it in front of
    /// the next turn's prompt.
    ///
    /// True only for a canonical state-plan continuation writer. Every other
    /// carrier hands its lease back inside the graph or inside a decode core's
    /// own state, so nothing is prepended and a request must not be charged for
    /// it.
    pub(crate) fn prepends_session_conversation(&self) -> bool {
        self.session_continuation_cell().is_some()
    }

    /// Tokens this runtime will put in front of the next turn's prompt.
    ///
    /// Only a `prompt_prefix` continuation prepends anything: it is the one
    /// carrier whose mechanism *is* the prompt binding, so the tokens it holds
    /// are prefilled again on every turn and are part of what the next request
    /// costs. A loop carry or a state service group hands its lease back inside
    /// the graph — the tokens it represents live in a cache the package bounds
    /// itself, not in front of a prompt — so nothing is prepended and this is
    /// zero.
    ///
    /// Answered from the typed classification rather than from "does this
    /// session hold a conversation", because those are different questions and
    /// only this one is a length a caller's request will be charged for.
    /// Put a conversation into a session's continuation cell.
    ///
    /// Production fills this cell by completing a turn. The interpreted test
    /// fixtures cannot complete one -- their decoder wants a KV value no
    /// component produces -- so a test about what a *second* turn costs has no
    /// way to reach that state by running a first turn.
    ///
    /// It seeds through the cell the workflow declares rather than a name
    /// spelled in the test, so a fixture that declares no continuation fails
    /// loudly instead of writing an entry nothing will ever read -- which would
    /// leave a test asserting a carry against a silently absent one.
    #[cfg(all(test, feature = "native-backend"))]
    pub(crate) fn seed_session_conversation(
        &self,
        session_id: &str,
        tokens: &[i64],
    ) -> anyhow::Result<()> {
        let cell = self.session_continuation_cell().context(
            "this workflow declares no prompt continuation, so it has no conversation to seed",
        )?;
        let rows = i64::try_from(tokens.len())?;
        let byte_len = tokens
            .len()
            .checked_mul(std::mem::size_of::<i64>())
            .context("fixture continuation byte count overflows")?;
        // SAFETY: initialized i64 storage is contiguous, and the borrowed
        // bytes are consumed synchronously into separately admitted backing.
        let source = unsafe { std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), byte_len) };
        let scope = &self.worker.session_allocation_scope;
        let value = session_state_tensor::SessionStateTensor::read_from(
            &mut &source[..],
            &[1, rows],
            onnx_genai_model_io::DataType::Int64,
            scope,
        )?
        .into_state_value()?;
        let mut writes = session_tables::StagedSessionWrites::new(scope);
        writes.push(
            session_tables::PreparedSessionKey::cell(scope, session_id, cell)?,
            value,
        )?;
        self.worker
            .session_state
            .borrow_mut()
            .prepare(writes)?
            .publish();
        Ok(())
    }

    pub(crate) fn session_prepended_prompt_len(&self, session_id: &str) -> usize {
        let Some(cell) = self.session_continuation_cell() else {
            return 0;
        };
        self.worker
            .session_state
            .borrow()
            .get_cell(session_id, cell)
            .and_then(|value| value.to_vec_i64().ok())
            .map(|tokens| tokens.len())
            .unwrap_or(0)
    }

    /// The tokens a session's declared conversation holds, oldest first.
    ///
    /// This is the value the next turn's prompt input is built from, so it is
    /// also the answer to "what has this session heard" — reported from the
    /// lease itself rather than from a count kept beside it.
    pub(crate) fn session_conversation(&self, session_id: &str) -> Option<Vec<i64>> {
        let cell = self.session_continuation_cell()?;
        Some(
            self.worker
                .session_state
                .borrow()
                .get_cell(session_id, cell)
                .map(|value| value.to_vec_i64().unwrap_or_default())
                .unwrap_or_default(),
        )
    }

    fn session_continuation_cell(&self) -> Option<&str> {
        self.plan
            .compiled_workflow
            .state_plan()
            .session_cells()
            .find_map(|(cell, state)| {
                matches!(
                    state.final_writer,
                    Some(onnx_genai_metadata::state_plan::StateFinalWriter::Continuation { .. })
                )
                .then_some(cell)
            })
    }

    pub fn memory_strategy_plan(&self) -> &MemoryStrategyPlan {
        &self.plan.memory_strategy_plan
    }

    pub(crate) fn models(&self) -> &PipelineModels {
        &self.backend.models
    }

    /// Execution-provider placement reported by the loaded component sessions.
    pub fn execution_provider_status(&self) -> String {
        // Under the native backend no ORT sessions exist; report the native
        // device the components actually run on instead of an empty/"native"
        // placeholder derived from an absent ORT session set.
        #[cfg(feature = "native-backend")]
        if let Some(native) = self.backend.native_components.as_ref() {
            return native.borrow().device_label().to_string();
        }
        let mut summaries = self
            .backend
            .models
            .sessions
            .values()
            .map(|session| session.execution_provider_status().summary())
            .collect::<Vec<_>>();
        summaries.sort();
        summaries.dedup();
        if summaries.is_empty() {
            "native".to_string()
        } else {
            summaries.join("; ")
        }
    }

    pub fn adapter_lifecycle_diagnostic(&self) -> AdapterLifecycleDiagnostic {
        self.worker.adapter_cache.borrow().diagnostic()
    }

    pub fn adapter_cache_max_entries(&self) -> usize {
        self.worker.adapter_cache.borrow().max_entries()
    }

    /// Adapter contract admitted by this workflow's executor.
    pub fn adapter_service(&self) -> Option<&onnx_genai_metadata::AdapterServiceContract> {
        self.plan.adapter_service.as_deref()
    }

    pub fn run_pipeline(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        self.reject_candidate_tree_raw_execution("WorkflowRuntime::run_pipeline")?;
        self.reject_dflash_raw_execution("WorkflowRuntime::run_pipeline")?;
        self.run_workflow(request)
    }

    /// Run the workflow and keep every value the pass bound, not only the
    /// package's declared outputs.
    ///
    /// This is the seam interpreter-level constructs consume: a chained
    /// speculative proposal reads its `folded_carry_seed` from the target output
    /// the pass produced and binds the proposer's borrowed read-only KV from the
    /// same values the workflow itself bound, so the proposal chain sees exactly
    /// the tensors the package declared rather than a caller's reconstruction of
    /// them.
    pub fn run_pipeline_retained(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        self.reject_candidate_tree_raw_execution("WorkflowRuntime::run_pipeline_retained")?;
        self.reject_dflash_raw_execution("WorkflowRuntime::run_pipeline_retained")?;
        self.run_workflow_retained(request)
    }

    /// Encode text with the same tokenizer this pipeline uses for prompts.
    ///
    /// The public seam benchmarks need to report how many prompt tokens a
    /// generation actually processed, and to build prompts of an exact token
    /// length. Without it a harness has to re-open `tokenizer.json` itself and
    /// hope it picked the same component this pipeline routes prompts through.
    pub fn tokenize(&self, text: &str) -> anyhow::Result<Vec<TokenId>> {
        self.tokenizer()?.encode(text).map_err(|e| {
            anyhow::anyhow!(
                "failed to tokenize input text with the pipeline's tokenizer: {e}; \
                 verify the model directory contains a valid tokenizer.json"
            )
        })
    }

    /// The tokenizer this package ships, when it ships one.
    ///
    /// A workflow package need not: an image-generation pipeline has no text to
    /// encode, and inventing an empty tokenizer for it would turn a load-time
    /// fact into a runtime surprise.
    pub(crate) fn package_tokenizer(&self) -> Option<&Tokenizer> {
        self.backend.models.tokenizer_for("")
    }

    fn tokenizer(&self) -> anyhow::Result<&Tokenizer> {
        self.backend
            .models
            .tokenizer_for("")
            .context("no tokenizer available for this workflow package")
    }

    pub fn run_pipeline_outputs(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        self.reject_candidate_tree_raw_execution("WorkflowRuntime::run_pipeline_outputs")?;
        self.reject_dflash_raw_execution("WorkflowRuntime::run_pipeline_outputs")?;
        self.run_workflow_outputs(request)
    }

    /// Return an aggregate output for a semantic role.
    pub fn output_for_role<'a>(
        &self,
        outputs: &'a PipelineTensors,
        role: WorkflowOutputRole,
    ) -> Option<&'a Value> {
        let name = self
            .plan
            .workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == role)
            .map(|(name, _)| name)?;
        outputs.get(name)
    }

    /// Return the aggregate output or the first row-wise output for a semantic role.
    pub fn structured_output_for_role<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        role: WorkflowOutputRole,
    ) -> Option<&'a Value> {
        let name = self
            .plan
            .workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == role)
            .map(|(name, _)| name)?;
        outputs.aggregate(name).or_else(|| {
            self.output_rows_for_role(outputs, role)
                .into_iter()
                .next()
                .map(|(_, value)| value)
        })
    }

    /// Return the aggregate output or the first row-wise output for an exact
    /// output name. Unlike [`Self::structured_output_for_role`], this binds to
    /// one specific declared output so a caller that resolved a particular audio
    /// output serves exactly that output rather than the first of its role.
    pub fn structured_output_for_name<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        name: &str,
    ) -> Option<&'a Value> {
        outputs.aggregate(name).or_else(|| {
            outputs
                .rows(name)
                .into_iter()
                .next()
                .map(|(_, value)| value)
        })
    }

    /// Return request-aligned rows for a semantic role, in batch-row order.
    ///
    /// Row indices are positional. The caller maps a row onto its request
    /// through the runtime's own request table, not through any identity the
    /// package serialized.
    pub fn output_rows_for_role<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        role: WorkflowOutputRole,
    ) -> Vec<(usize, &'a Value)> {
        let Some(name) = self
            .plan
            .workflow
            .outputs
            .iter()
            .find(|(_, output)| output.role == role)
            .map(|(name, _)| name)
        else {
            return Vec::new();
        };
        outputs.rows(name)
    }

    /// Compile request bindings and reusable interpreter state for repeated execution.
    pub fn prepare_workflow_execution(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<WorkflowExecutionPlan<'_>> {
        self.reject_candidate_tree_raw_execution("WorkflowRuntime::prepare_workflow_execution")?;
        self.reject_dflash_raw_execution("WorkflowRuntime::prepare_workflow_execution")?;
        WorkflowExecutionPlan::new(self, request)
    }

    pub fn checkpoint_session(
        &self,
        session_id: &str,
    ) -> anyhow::Result<WorkflowSessionCheckpoint> {
        let encoder_epoch = (self.plan.decode_backend == crate::EngineDecodeBackend::Native
            && self.has_session_encoder_source())
            .then(|| {
                self.require_session_idle(session_id)?;
                self.worker.session_turn_versions.borrow().get(session_id)
                    .map(|stamp| Arc::clone(&stamp.incarnation))
                    .with_context(|| format!("cannot checkpoint hosted encoder session '{session_id}' before admitting a named turn"))
            })
            .transpose()?;
        let scope = &self.worker.session_allocation_scope;
        let session_state = self.worker.session_state.borrow();
        let mut cells = self
            .plan
            .workflow
            .state
            .iter()
            .filter(|(name, declaration)| {
                declaration.scope == onnx_genai_metadata::WorkflowStateScope::Session
                    && declaration.class == onnx_genai_metadata::WorkflowStateClass::Semantic
                    && session_state.get_cell(session_id, name).is_some()
            });
        let (count, names) = cells.try_fold((0usize, 0u64), |(count, names), (name, _)| {
            Ok::<_, anyhow::Error>((
                count
                    .checked_add(1)
                    .context("semantic checkpoint count overflows")?,
                names
                    .checked_add(u64::try_from(name.len())?)
                    .context("semantic checkpoint name inventory overflows")?,
            ))
        })?;
        let mut metadata = scope
            .reserve_external(
                CommittedWorkflowSessionState::metadata_bytes_for(
                    std::mem::size_of::<WorkflowSessionCheckpoint>(),
                    count,
                    0,
                    0,
                    names,
                )?,
                crate::ProcessorAllocationRole::History,
            )
            .context(
                "admit semantic checkpoint descriptors before copying; release Host headroom",
            )?;
        let mut semantic_state = Vec::new();
        semantic_state
            .try_reserve_exact(count)
            .context("reserve admitted semantic checkpoint slots")?;
        for (name, declaration) in &self.plan.workflow.state {
            if declaration.scope == onnx_genai_metadata::WorkflowStateScope::Session
                && declaration.class == onnx_genai_metadata::WorkflowStateClass::Semantic
                && let Some(value) = session_state.get_cell(session_id, name)
            {
                semantic_state.push((session_tables::owned_string(name)?, value.try_clone(scope)?));
            }
        }
        let actual_names = semantic_state.iter().try_fold(0u64, |bytes, (name, _)| {
            bytes
                .checked_add(u64::try_from(name.capacity())?)
                .context("semantic checkpoint name capacity overflows")
        })?;
        let actual = CommittedWorkflowSessionState::metadata_bytes_for(
            std::mem::size_of::<WorkflowSessionCheckpoint>(),
            semantic_state.capacity(),
            0,
            0,
            actual_names,
        )?;
        anyhow::ensure!(
            actual <= metadata.bytes(),
            "semantic checkpoint descriptor capacity exceeds its admission; use exact-capacity storage"
        );
        metadata.shrink_to(actual);
        Ok(WorkflowSessionCheckpoint {
            semantic_state,
            plan: Arc::clone(&self.plan),
            encoder_epoch,
            _metadata: committed_state::WorkflowSnapshotFunding::captured(metadata),
        })
    }

    pub fn restore_session_checkpoint(
        &mut self,
        session_id: &str,
        checkpoint: &WorkflowSessionCheckpoint,
    ) -> anyhow::Result<()> {
        self.require_session_idle(session_id)?;
        let mut encoder_version = None;
        if self.plan.decode_backend == crate::EngineDecodeBackend::Native
            && self.has_session_encoder_source()
        {
            anyhow::ensure!(
                Arc::ptr_eq(&self.plan, &checkpoint.plan),
                "hosted encoder checkpoint belongs to a different workflow plan; restore it on its original workflow"
            );
            self.validate_encoder_checkpoint(session_id, &checkpoint.semantic_state)?;
            let current = self.worker.session_turn_versions.borrow().get(session_id).cloned()
                .context("hosted encoder checkpoint owner is closed; capture a new checkpoint after admitting a turn")?;
            anyhow::ensure!(
                checkpoint
                    .encoder_epoch
                    .as_ref()
                    .is_some_and(|epoch| Arc::ptr_eq(epoch, &current.incarnation)),
                "hosted encoder checkpoint belongs to a different session or reset epoch; capture a checkpoint in the current epoch"
            );
            encoder_version = Some(self.prepare_session_version_advance(session_id, &current)?);
        }
        for (cell, _) in &checkpoint.semantic_state {
            let declaration = self.plan.workflow.state.get(cell).with_context(|| format!("semantic checkpoint cell '{cell}' is absent from this workflow; restore its original declared contract"))?;
            anyhow::ensure!(
                declaration.scope == onnx_genai_metadata::WorkflowStateScope::Session
                    && declaration.class == onnx_genai_metadata::WorkflowStateClass::Semantic,
                "checkpoint cell '{cell}' is not semantic session state in this workflow; restore its original contract"
            );
            anyhow::ensure!(
                checkpoint
                    .plan
                    .workflow
                    .state
                    .get(cell)
                    .map(|old| &old.contract)
                    == Some(&declaration.contract),
                "semantic checkpoint cell '{cell}' tensor contract differs; restore a matching workflow checkpoint"
            );
        }
        let version = encoder_version
            .is_none()
            .then(|| self.prepare_session_replacement_version(session_id))
            .transpose()?;
        let scope = &self.worker.session_allocation_scope;
        let mut staged = session_tables::StagedSessionWrites::new(scope);
        for (cell, value) in &checkpoint.semantic_state {
            staged.push(
                session_tables::PreparedSessionKey::cell(scope, session_id, cell)?,
                value.try_clone(scope)?,
            )?;
        }
        self.worker
            .session_state
            .borrow_mut()
            .prepare(staged)?
            .publish_replacing(|(owner, cell), _| {
                owner != session_id
                    || !self
                        .plan
                        .workflow
                        .state
                        .get(cell)
                        .is_some_and(|declaration| {
                            declaration.scope == onnx_genai_metadata::WorkflowStateScope::Session
                                && declaration.class
                                    == onnx_genai_metadata::WorkflowStateClass::Semantic
                        })
            });
        if let Some(version) = encoder_version {
            version.commit();
        } else if let Some(version) = version {
            version.publish();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{GenerationControl, workflow_initializer_reservation_bytes};

    #[test]
    fn fused_workflow_reserves_source_and_every_linked_initializer_copy() {
        assert_eq!(
            workflow_initializer_reservation_bytes(100, 75, false).unwrap(),
            175
        );
    }

    #[test]
    fn managed_vmm_does_not_double_charge_initializer_residency() {
        assert_eq!(
            workflow_initializer_reservation_bytes(100, 75, true).unwrap(),
            0
        );
    }

    #[test]
    fn workflow_initializer_reservation_rejects_overflow() {
        assert!(workflow_initializer_reservation_bytes(u64::MAX, 1, false).is_err());
        assert!(
            workflow_initializer_reservation_bytes(u64::MAX, 1, true).is_err(),
            "managed accounting still validates the topology-derived maximum"
        );
    }

    #[test]
    fn cancellation_and_commit_have_one_atomic_winner() {
        for _ in 0..256 {
            let control = GenerationControl::new();
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let commit_control = control.clone();
            let commit_barrier = barrier.clone();
            let commit = std::thread::spawn(move || {
                commit_barrier.wait();
                let committed = commit_control.begin_commit().unwrap();
                if committed {
                    commit_control.finish_commit();
                }
                committed
            });
            let cancel_control = control.clone();
            let cancel = std::thread::spawn(move || {
                barrier.wait();
                cancel_control.cancel()
            });
            let committed = commit.join().unwrap();
            let cancelled = cancel.join().unwrap();
            assert_ne!(
                committed, cancelled,
                "the race must linearize to either committed-new or aborted-old"
            );
        }
    }

    #[cfg(feature = "ort-cuda")]
    mod cuda_managed_bridge {
        use super::super::WorkflowRuntime;
        use crate::{
            DeviceCompatibilityDomain, DeviceMemoryAuthority, EngineConfig, GeneratePrompt,
            GenerateRequest, MemoryAuthorityProvider, ProcessMemoryManager, ResourceLimit,
        };
        use onnx_genai_model_io::DataType;
        use onnx_genai_model_io::Value;
        use onnx_genai_ort::OrtValueExt as _;
        use onnx_genai_ort::{SessionOptions, available_execution_providers, ep_selection};
        use std::fs;
        use std::path::{Path, PathBuf};
        use std::sync::{Arc, Mutex, OnceLock};
        use std::time::{Duration, Instant};

        const BATCH: usize = 4;
        const VOCAB: usize = 128;

        const DECODER: &str = r#"
ir_version: 8
graph {
  node {
    input: "scores" output: "logits" op_type: "Softmax"
    attribute { name: "axis" i: -1 type: INT }
  }
  name: "decoder"
  input { name: "scores" type { tensor_type { elem_type: 1 shape {
    dim { dim_param: "batch" } dim { dim_param: "vocabulary" }
  }}}}
  output { name: "logits" type { tensor_type { elem_type: 1 shape {
    dim { dim_param: "batch" } dim { dim_param: "vocabulary" }
  }}}}
}
opset_import { domain: "" version: 13 }
"#;

        const SAMPLER: &str = r#"
ir_version: 8
graph {
  node {
    input: "logits" output: "token" op_type: "ArgMax"
    attribute { name: "axis" i: -1 type: INT }
    attribute { name: "keepdims" i: 0 type: INT }
  }
  name: "sampler"
  input { name: "logits" type { tensor_type { elem_type: 1 shape {
    dim { dim_param: "batch" } dim { dim_param: "vocabulary" }
  }}}}
  output { name: "token" type { tensor_type { elem_type: 7 shape {
    dim { dim_param: "batch" }
  }}}}
}
opset_import { domain: "" version: 13 }
"#;

        const TERMINATION: &str = r#"
ir_version: 8
graph {
  node { input: "token" input: "eos" output: "done" op_type: "Equal" }
  name: "termination"
  input { name: "token" type { tensor_type { elem_type: 7 shape {
    dim { dim_param: "batch" }
  }}}}
  input { name: "eos" type { tensor_type { elem_type: 7 shape {
    dim { dim_value: 1 }
  }}}}
  output { name: "done" type { tensor_type { elem_type: 9 shape {
    dim { dim_param: "batch" }
  }}}}
}
opset_import { domain: "" version: 13 }
"#;

        #[derive(Debug, Clone)]
        struct FixedAuthorityProvider {
            manager: ProcessMemoryManager,
            authority: DeviceMemoryAuthority,
        }

        impl FixedAuthorityProvider {
            fn new(device_id: u32) -> Self {
                let capacity =
                    onnx_genai_model_io::interop::cuda::device_memory_info(device_id as i32)
                        .map(|memory| memory.total_bytes)
                        .unwrap_or(1 << 33);
                Self::with_capacity(device_id, capacity as u64)
            }

            fn with_capacity(device_id: u32, capacity: u64) -> Self {
                let manager = ProcessMemoryManager::new().expect("process memory manager");
                Self {
                    manager,
                    authority: DeviceMemoryAuthority::new(
                        DeviceCompatibilityDomain::Cuda(device_id),
                        capacity,
                    ),
                }
            }
        }

        impl MemoryAuthorityProvider for FixedAuthorityProvider {
            fn host_authority(
                &self,
                host_bytes: u64,
                disk_bytes: u64,
            ) -> anyhow::Result<crate::HostMemoryAuthority> {
                Ok(crate::HostMemoryAuthority::new(host_bytes, disk_bytes))
            }

            fn process_memory_manager(&self) -> ProcessMemoryManager {
                self.manager.clone()
            }

            fn validate_limit(
                &self,
                domain: &DeviceCompatibilityDomain,
                _requested: ResourceLimit,
            ) -> anyhow::Result<()> {
                anyhow::ensure!(
                    domain == self.authority.domain(),
                    "unexpected compatibility domain {domain}"
                );
                Ok(())
            }

            fn authority(
                &self,
                domain: &DeviceCompatibilityDomain,
                _resolved_limit_bytes: u64,
            ) -> anyhow::Result<DeviceMemoryAuthority> {
                anyhow::ensure!(
                    domain == self.authority.domain(),
                    "unexpected compatibility domain {domain}"
                );
                Ok(self.authority.clone())
            }
        }

        fn ort_test_lock() -> &'static Mutex<()> {
            static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
            LOCK.get_or_init(|| Mutex::new(()))
        }

        fn cuda_ready() -> bool {
            available_execution_providers()
                .ok()
                .is_some_and(|providers| {
                    providers
                        .iter()
                        .any(|provider| provider.eq_ignore_ascii_case("CUDAExecutionProvider"))
                })
                && onnx_genai_model_io::interop::cuda::device_memory_info(0).is_ok()
        }

        fn package_root(name: &str) -> anyhow::Result<PathBuf> {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/test-fixtures/pipeline-managed-cuda-bridge")
                .join(name);
            fs::create_dir_all(&root)?;
            fs::write(root.join("inference_metadata.yaml"), workflow_metadata())?;
            fs::write(root.join("decoder.onnx.textproto"), DECODER)?;
            fs::write(root.join("sampler.onnx.textproto"), SAMPLER)?;
            fs::write(root.join("termination.onnx.textproto"), TERMINATION)?;
            Ok(root)
        }

        fn workflow_metadata() -> String {
            format!(
                r#"
pipeline:
  workflow:
    manifest: {{}}
    inputs:
      logits:
        contract: {{ dtype: float32, shape: [{BATCH}, {VOCAB}] }}
        role: {{ kind: opaque }}
        source: {{ kind: application, name: logits }}
        required: true
      eos:
        contract: {{ dtype: int64, shape: [1] }}
        role: {{ kind: opaque }}
        source: {{ kind: application, name: eos }}
        required: true
    outputs:
      token:
        contract: {{ dtype: int64, shape: [{BATCH}] }}
        role: tokens
        stage: pre_adapter
      done:
        contract: {{ dtype: bool, shape: [{BATCH}] }}
        role: tensor
        stage: pre_adapter
    components:
      decoder:
        implementation: {{ kind: onnx, artifact: decoder.onnx.textproto }}
      sampler:
        implementation: {{ kind: onnx, artifact: sampler.onnx.textproto }}
      termination:
        implementation: {{ kind: onnx, artifact: termination.onnx.textproto }}
    steps:
      - kind: invoke
        component: decoder
        inputs: {{ scores: logits }}
        outputs: {{ logits: policy_logits }}
      - kind: invoke
        component: sampler
        inputs: {{ logits: policy_logits }}
        outputs: {{ token: sampled }}
      - kind: invoke
        component: termination
        inputs: {{ token: sampled, eos: eos }}
        outputs: {{ done: is_done }}
      - kind: emit
        value: sampled
        output: token
        mode: replace
      - kind: emit
        value: is_done
        output: done
        mode: replace
"#
            )
        }

        fn logits_bytes() -> Vec<u8> {
            (0..BATCH * VOCAB)
                .flat_map(|index| {
                    let value = ((index % VOCAB) as f32 * 0.0001).sin();
                    value.to_le_bytes()
                })
                .collect()
        }

        fn workflow_request() -> anyhow::Result<super::super::PipelineGenerateRequest> {
            let request = GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new()));
            Ok(super::super::PipelineGenerateRequest::new(request)
                .with_input(
                    "logits",
                    Value::from_raw_bytes(
                        logits_bytes(),
                        &[BATCH as i64, VOCAB as i64],
                        DataType::Float32,
                    )?,
                )
                .with_input("eos", Value::from_slice_i64(&[0], &[1])?))
        }

        fn wait_for_allocator_idle(
            engine: &WorkflowRuntime,
            governor: &crate::engine::EngineResourceGovernor,
            expected_live_allocations: usize,
        ) -> anyhow::Result<()> {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let snapshot = governor.process_memory_manager().snapshot()?;
                let stats = engine
                    .backend
                    .models
                    .environment()?
                    .managed_cuda_allocator_stats(0)
                    .expect("managed CUDA allocator stats");
                if snapshot.allocations.len() == expected_live_allocations
                    && stats.deferred_release_pending == 0
                {
                    return Ok(());
                }
                anyhow::ensure!(
                    Instant::now() < deadline,
                    "managed CUDA allocator never returned to {expected_live_allocations} live \
                     allocations; snapshot={} stats={stats:?}",
                    snapshot.allocations.len()
                );
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        #[test]
        fn shared_cuda_allocator_bridge_is_visible_to_component_and_island_sessions() {
            let _guard = ort_test_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !cuda_ready() {
                return;
            }

            let root = package_root("component-and-island").expect("workflow fixture");
            let provider = Arc::new(FixedAuthorityProvider::new(0));
            let options = SessionOptions::with_execution_provider(ep_selection("cuda"))
                .with_intra_op_threads(1);
            let (mut engine, engine_governor) =
                WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider(
                    &root,
                    EngineConfig::default(),
                    options,
                    provider,
                )
                .expect("pipeline engine");
            assert!(
                !engine.backend.execution_islands.is_empty(),
                "workflow should lower into an execution island"
            );
            let build_stats = engine
                .backend
                .models
                .environment()
                .expect("pipeline environment")
                .managed_cuda_allocator_stats(0)
                .expect("managed CUDA allocator stats");
            assert!(
                build_stats.total_allocations > 0 && build_stats.reserve_allocations > 0,
                "session construction did not allocate through the managed CUDA bridge: \
                 {build_stats:?}"
            );

            engine
                .run_pipeline(workflow_request().expect("workflow request"))
                .expect("workflow run");
            let island = engine
                .execution_island_diagnostics()
                .into_iter()
                .next()
                .expect("execution island diagnostics");
            assert!(island.runs > 0, "execution island never ran: {island:?}");
            let after_run = engine
                .backend
                .models
                .environment()
                .expect("pipeline environment")
                .managed_cuda_allocator_stats(0)
                .expect("managed CUDA allocator stats");
            assert!(
                after_run.deferred_release_quarantined == 0
                    && after_run.deferred_release_enqueue_failures == 0,
                "runtime frees must reclaim after device quiescence without quarantine: \
                 {after_run:?}"
            );
            wait_for_allocator_idle(
                &engine,
                &engine_governor,
                engine_governor
                    .process_memory_manager()
                    .snapshot()
                    .expect("baseline snapshot")
                    .allocations
                    .len(),
            )
            .expect("idle after run");

            let baseline_live_allocations = engine_governor
                .process_memory_manager()
                .snapshot()
                .expect("baseline snapshot")
                .allocations
                .len();
            let component_allocator = engine
                .backend
                .models
                .session("decoder")
                .expect("component session")
                .device_allocator()
                .expect("component device allocator")
                .expect("CUDA device allocator");
            let component_value = Value::empty_in(
                &[BATCH as i64, VOCAB as i64],
                DataType::Float32,
                &component_allocator,
            )
            .expect("component-managed device allocation");
            let island_allocator = engine.backend.execution_islands[0]
                .session()
                .device_allocator()
                .expect("island device allocator")
                .expect("CUDA island allocator");
            let island_value = Value::empty_in(&[BATCH as i64], DataType::Int64, &island_allocator)
                .expect("island-managed device allocation");
            let live_snapshot = engine_governor
                .process_memory_manager()
                .snapshot()
                .expect("live snapshot");
            assert!(
                live_snapshot.allocations.len() >= baseline_live_allocations + 2,
                "component and island allocations were not both published through the shared \
                 process memory manager: baseline={baseline_live_allocations} now={} ",
                live_snapshot.allocations.len()
            );

            drop(component_value);
            drop(island_value);
            wait_for_allocator_idle(&engine, &engine_governor, baseline_live_allocations)
                .expect("component and island frees must settle");
        }

        #[test]
        fn shared_cuda_allocator_bridge_survives_graph_capture() {
            let _guard = ort_test_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !cuda_ready() {
                return;
            }

            let root = package_root("graph-capture").expect("workflow fixture");
            let provider = Arc::new(FixedAuthorityProvider::new(0));
            let mut options = SessionOptions::with_execution_provider(ep_selection("cuda"))
                .with_intra_op_threads(1);
            options.graph_capture = true;
            let (mut engine, _engine_governor) =
                WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider(
                    &root,
                    EngineConfig::default(),
                    options,
                    provider,
                )
                .expect("pipeline engine");

            engine
                .run_pipeline(workflow_request().expect("workflow request"))
                .expect("capture warmup run");
            engine
                .run_pipeline(workflow_request().expect("workflow request"))
                .expect("capture replay run");
            let island = engine
                .execution_island_diagnostics()
                .into_iter()
                .next()
                .expect("execution island diagnostics");
            assert!(
                island.capture_eligible,
                "expected a capture-eligible island: {island:?}"
            );
            assert!(island.captures >= 1, "island never captured: {island:?}");
            assert!(island.replays >= 1, "island never replayed: {island:?}");
            let stats = engine
                .backend
                .models
                .environment()
                .expect("pipeline environment")
                .managed_cuda_allocator_stats(0)
                .expect("managed CUDA allocator stats");
            assert!(
                stats.deferred_release_pending == 0
                    && stats.deferred_release_quarantined == 0
                    && stats.deferred_release_enqueue_failures == 0,
                "graph-captured workflow did not settle managed CUDA allocator accounting: \
                 {stats:?}"
            );
        }

        #[test]
        fn managed_initializer_residency_is_charged_once_near_the_device_limit() {
            let _guard = ort_test_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !cuda_ready() {
                return;
            }

            let root = package_root("near-budget-single-charge").expect("workflow fixture");
            let options = SessionOptions::with_execution_provider(ep_selection("cuda"))
                .with_intra_op_threads(1);
            let calibration_provider = Arc::new(FixedAuthorityProvider::new(0));
            let (calibration, calibration_governor) =
                WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider(
                    &root,
                    EngineConfig::default(),
                    options.clone(),
                    calibration_provider,
                )
                .expect("calibration pipeline engine");
            let calibration_snapshot = calibration_governor
                .process_memory_manager()
                .snapshot()
                .expect("calibration PMM snapshot");
            let actual_initializer_charge = calibration_snapshot.charged_bytes;
            assert!(actual_initializer_charge > 0);
            let package_bytes = [
                "decoder.onnx.textproto",
                "sampler.onnx.textproto",
                "termination.onnx.textproto",
            ]
            .into_iter()
            .map(|name| {
                fs::metadata(root.join(name))
                    .expect("component metadata")
                    .len()
            })
            .sum::<u64>();
            drop(calibration);

            let limit = actual_initializer_charge
                .checked_add(package_bytes / 2)
                .expect("near-budget limit");
            let provider = Arc::new(FixedAuthorityProvider::with_capacity(0, limit));
            let mut config = EngineConfig::default();
            config.limits.vram_limit = ResourceLimit::Bytes(limit);
            let (_engine, engine_governor) =
                WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider(
                    &root, config, options, provider,
                )
                .expect("a model that fits once must not fail from a duplicate fixed reservation");
            let snapshot = engine_governor
                .process_memory_manager()
                .snapshot()
                .expect("near-budget PMM snapshot");
            assert!(
                snapshot.charged_bytes <= limit,
                "managed initializer charges exceeded the shared authority limit: {snapshot:?}"
            );
            assert!(
                engine_governor
                    .plan()
                    .breakdown()
                    .iter()
                    .all(|(name, _, bytes)| *name != "fixed device reservation" || *bytes == 0),
                "managed ORT initializer residency must not keep a second fixed reservation"
            );
            assert_eq!(
                snapshot.authority_snapshots[0].used[0],
                engine_governor.snapshot().vram.used,
                "PMM and engine snapshots must report the same canonical device charge"
            );
        }
    }
}

#[cfg(test)]
mod speculative_admission_tests {
    use super::*;
    use crate::{
        DeviceCompatibilityDomain, DeviceMemoryAuthority, ProcessMemoryManager, ResourceLimit,
    };
    use std::fs;
    use std::path::{Path, PathBuf};

    struct NeverCalledAuthorityProvider;

    impl MemoryAuthorityProvider for NeverCalledAuthorityProvider {
        fn host_authority(
            &self,
            _host_bytes: u64,
            _disk_bytes: u64,
        ) -> anyhow::Result<crate::HostMemoryAuthority> {
            panic!("candidate-tree admission must precede Host memory-authority construction")
        }

        fn process_memory_manager(&self) -> ProcessMemoryManager {
            panic!("candidate-tree admission must precede memory-authority construction")
        }

        fn validate_limit(
            &self,
            _domain: &DeviceCompatibilityDomain,
            _requested: ResourceLimit,
        ) -> anyhow::Result<()> {
            panic!("candidate-tree admission must precede memory-authority validation")
        }

        fn authority(
            &self,
            _domain: &DeviceCompatibilityDomain,
            _resolved_limit_bytes: u64,
        ) -> anyhow::Result<DeviceMemoryAuthority> {
            panic!("candidate-tree admission must precede memory-authority construction")
        }
    }

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/unsupported-candidate-tree")
    }

    fn staged_missing_component_fixture(name: &str) -> PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/candidate-tree-admission")
            .join(name);
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create candidate-tree fixture");
        let source = fs::read_to_string(fixture().join("inference_metadata.yaml"))
            .expect("read candidate-tree fixture");
        let from = "implementation: {kind: binding}";
        assert!(source.contains(from), "fixture no longer contains {from:?}");
        fs::write(
            root.join("inference_metadata.yaml"),
            source.replace(
                from,
                "implementation: {kind: onnx, artifact: must-not-load.onnx}",
            ),
        )
        .expect("write candidate-tree fixture");
        root
    }

    fn assert_candidate_tree_refusal<T>(result: anyhow::Result<T>, constructor: &str) {
        let Err(error) = result else {
            panic!("candidate-tree package must fail closed in {constructor}");
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("candidate-tree")
                && message.contains("onnx-genai.speculative@1")
                && message.contains("cannot execute the declared candidate-tree variant"),
            "{constructor} did not report the exact unsupported contract and capability: {message}"
        );
        assert!(
            !message.contains("must-not-load.onnx"),
            "{constructor} resolved or inspected a component artifact before runtime admission: \
             {message}"
        );
    }

    #[test]
    fn workflow_runtime_constructor_fails_before_component_loading() {
        let fixture = staged_missing_component_fixture("workflow-runtime");
        assert_candidate_tree_refusal(
            WorkflowRuntime::from_dir_with_session_options(
                &fixture,
                crate::fixture_engine_config(),
                SessionOptions::default(),
            ),
            "WorkflowRuntime::from_dir_with_session_options",
        );
    }

    #[test]
    fn workflow_runtime_memory_authority_constructor_fails_before_mutation() {
        let fixture = staged_missing_component_fixture("workflow-runtime-memory-authority");
        assert_candidate_tree_refusal(
            WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider(
                &fixture,
                crate::fixture_engine_config(),
                SessionOptions::default(),
                Arc::new(NeverCalledAuthorityProvider),
            ),
            "WorkflowRuntime::from_dir_with_session_options_and_memory_authority_provider",
        );
    }

    #[test]
    fn hosted_runtime_constructor_consumes_the_same_admission() {
        let metadata = onnx_genai_metadata::parser::load_metadata_from_dir(&fixture())
            .expect("candidate-tree fixture parses")
            .expect("candidate-tree fixture has metadata");
        let workflow = metadata
            .pipeline
            .as_ref()
            .expect("candidate-tree fixture has a workflow")
            .workflow
            .clone();
        let directory = PipelineModelDirectory {
            root: fixture(),
            metadata_path: None,
            spec: onnx_genai_metadata::PipelineSpec {
                additional_workflows: Default::default(),
                workflow: workflow.clone(),
            },
            adapters: None,
            metadata: Some(metadata.clone()),
            preprocessing: None,
            model_paths: BTreeMap::new(),
            tokenizer_assets: onnx_genai_model_io::PipelineTokenizerAssets {
                shared: None,
                per_component: BTreeMap::new(),
            },
        };
        assert_candidate_tree_refusal(
            WorkflowRuntime::hosted(
                fixture(),
                workflow,
                EngineDecodeBackend::Ort,
                MemoryStrategyPlan::unknown(0, None, "candidate-tree admission test"),
                PipelineModels::hosted(directory, SessionOptions::default(), None),
                metadata.speculative,
                crate::ProcessorAllocationScope::standalone(16 * 1024 * 1024),
            ),
            "WorkflowRuntime::hosted",
        );
    }
}

#[cfg(test)]
mod iteration_runtime_tests {
    use super::*;

    /// A variant interpreter's device→host copies are the package's copies.
    ///
    /// The residency ratchets read `Engine::host_staging_count()` and assert
    /// zero. Once a package can hold more than one interpreter, a counter that
    /// reported only the parent would let a copy performed by a batch or block
    /// body pass the ratchet unseen — the counter would still be honest about
    /// the runtime it names, and wrong about the question the test is asking.
    #[test]
    fn a_variant_runtimes_transfers_are_counted_as_the_packages() -> anyhow::Result<()> {
        let runtime = generation::test_decoder_runtime()?;
        let variant = runtime.iteration_runtime(IterationPolicy::ContinuousBatch)?;
        assert_eq!(runtime.host_staging_count(), 0);
        assert_eq!(runtime.device_readback_bytes(), 0);

        variant.worker.counters.host_staging_count.set(3);
        variant.worker.counters.device_readback_bytes.set(12);
        assert_eq!(
            runtime.host_staging_count(),
            3,
            "a copy a variant performed is a copy this package performed"
        );
        assert_eq!(runtime.device_readback_bytes(), 12);

        runtime.worker.counters.host_staging_count.set(1);
        assert_eq!(
            runtime.host_staging_count(),
            4,
            "the parent's own transfers are still counted beside the variants'"
        );

        // A variant holds no variants, so the fold is exhaustive one level deep.
        assert!(variant.worker.iteration_runtimes.borrow().is_empty());
        Ok(())
    }

    /// Two policies are two interpreters, and both are counted.
    #[test]
    fn every_authored_variant_is_folded_in() -> anyhow::Result<()> {
        let runtime = generation::test_decoder_runtime()?;
        for policy in [
            IterationPolicy::ContinuousBatch,
            IterationPolicy::SpeculativeBlock,
        ] {
            runtime
                .iteration_runtime(policy)?
                .worker
                .counters
                .host_staging_count
                .set(2);
        }
        assert_eq!(runtime.host_staging_count(), 4);
        Ok(())
    }
}

/// The state split of `docs/architecture/SESSION_CONCURRENCY.md` §3, held to by
/// the compiler where it can be and by a test where it cannot.
///
/// These are `W = 1` contracts. None of them claims the runtime is concurrent;
/// they claim that the state a second worker would have to own is separated
/// from the state it could share, and that the compiler now knows which is
/// which.
#[cfg(test)]
mod state_split_contracts {
    use super::runtime_state::{PassId, WorkflowPlan, assert_impl_all, assert_not_impl_all};
    use super::*;

    // §3.1: the plan is shareable because it is frozen. If a mutable cell is
    // ever added to `WorkflowPlan`, this stops compiling — which is the point.
    assert_impl_all!(Arc<WorkflowPlan>: Send, Sync);

    // §3.2/§3.3: the runtime that owns backend handles and worker state is not
    // shareable and not sendable. `Engine`'s hand-written `unsafe impl Send`
    // (`engine/model.rs`) still moves the whole engine onto the driver thread
    // exactly once, as it did before this split; what these assert is that the
    // interpreter does not offer that on its own.
    assert_not_impl_all!(WorkflowRuntime: Send);
    assert_not_impl_all!(WorkflowRuntime: Sync);

    /// The plan can be read from another thread; the runtime holding it cannot
    /// go with it.
    ///
    /// The static assertions above are the real contract. This is what makes
    /// the first half of it *useful* rather than merely true: an `Arc` of the
    /// plan really does cross a thread boundary and answer the same question on
    /// the other side, which is what §3.1's "shared by every worker behind
    /// `Arc`" will mean when there is more than one worker.
    #[test]
    fn the_immutable_plan_can_be_read_from_another_thread() -> anyhow::Result<()> {
        let runtime = generation::test_decoder_runtime()?;
        let expected = runtime.plan().workflow.outputs.len();
        let shared = Arc::clone(runtime.plan());
        let observed = std::thread::spawn(move || shared.workflow.outputs.len())
            .join()
            .map_err(|_| anyhow::anyhow!("plan reader thread panicked"))?;
        assert_eq!(
            observed, expected,
            "a frozen plan must read the same on any thread"
        );
        assert_eq!(
            Arc::strong_count(runtime.plan()),
            1,
            "the borrowed clone is released with the thread that read it"
        );
        Ok(())
    }

    /// Pass ids come from the worker that runs the pass, and start at "none".
    ///
    /// The id is what invalidates a previous pass's cached service state, so a
    /// runtime that has run nothing must not compare equal to one that has run
    /// a pass — which is what `PassId::NONE` is for.
    #[test]
    fn each_pass_gets_a_fresh_id_from_the_worker_that_runs_it() -> anyhow::Result<()> {
        let runtime = generation::test_decoder_runtime()?;
        assert_eq!(
            runtime.worker.current_pass(),
            PassId::NONE,
            "a runtime that has run nothing is in no pass"
        );
        let first = runtime.begin_pass(false);
        let second = runtime.begin_pass(false);
        assert_ne!(first.id, second.id, "two passes must not share an id");
        assert_eq!(runtime.worker.current_pass(), second.id);

        // A re-authored iteration variant is a second interpreter with its own
        // worker state, so it counts its own passes. Its ids are only ever
        // compared against its own cached state, which is what makes a
        // worker-local namespace sound.
        let variant = runtime.iteration_runtime(IterationPolicy::ContinuousBatch)?;
        assert_eq!(variant.worker.current_pass(), PassId::NONE);
        assert_eq!(variant.begin_pass(false).id, first.id);
        assert_eq!(
            runtime.worker.current_pass(),
            second.id,
            "a variant's pass must not advance its parent's"
        );
        Ok(())
    }

    /// A conversation still continues, and the cells it continues from are the
    /// worker's.
    ///
    /// The session-scoped cells moved from a field of the runtime to a field of
    /// its worker state. This reads one back through the public accessors a
    /// continuing turn uses, so the move is a change of owner and not of
    /// behaviour.
    #[cfg(feature = "native-backend")]
    #[test]
    fn a_session_continues_from_the_workers_own_cells() -> anyhow::Result<()> {
        let runtime = generation::test_conversation_decoder_runtime()?;
        let cell = runtime
            .session_continuation_cell()
            .context("the conversation fixture must declare a prompt continuation")?;
        assert!(runtime.prepends_session_conversation());

        runtime.worker.session_state.borrow_mut().seed_fixture(
            ("session-a".to_string(), cell.to_string()),
            Value::from_slice_i64(&[7, 8, 9], &[1, 3])?,
            &runtime.worker.session_allocation_scope,
        );
        runtime.worker.session_state.borrow_mut().seed_fixture(
            ("session-b".to_string(), cell.to_string()),
            Value::from_slice_i64(&[4], &[1, 1])?,
            &runtime.worker.session_allocation_scope,
        );

        assert_eq!(
            runtime.session_conversation("session-a"),
            Some(vec![7, 8, 9])
        );
        assert_eq!(runtime.session_conversation_len("session-a"), Some(3));
        assert_eq!(runtime.session_prepended_prompt_len("session-a"), 3);

        runtime.forget_session("session-a").unwrap();
        assert_eq!(
            runtime.session_conversation("session-a"),
            Some(Vec::new()),
            "closing a session must release the cells it accumulated"
        );
        assert_eq!(
            runtime.session_conversation("session-b"),
            Some(vec![4]),
            "and must release no other session's"
        );
        Ok(())
    }

    /// Dropping the runtime still releases the values it cached.
    ///
    /// A `Value` is a bare `OrtValue` handle with no back-reference to the
    /// allocator it came from (§3.4), so nothing in the type system orders their
    /// release and the clears in `Drop` are load-bearing. Moving the maps into
    /// worker state moved those clears; it did not remove them. Holding a second
    /// `Arc` to a cached output is how that is observed: if the drop path stops
    /// clearing, the count stays at two.
    // The output cache is keyed to `Arc<Value>` because that is the owner type
    // the stable-binding path uses; the refcount is never contended because the
    // whole worker is single-threaded, which is exactly what this asserts.
    #[allow(clippy::arc_with_non_send_sync)]
    #[test]
    fn dropping_the_runtime_still_releases_the_values_it_cached() -> anyhow::Result<()> {
        let runtime = generation::test_decoder_runtime()?;
        let cached = Arc::new(Value::from_slice_i64(&[11, 12], &[1, 2])?);
        runtime.worker.component_outputs.borrow_mut().insert(
            (
                "decoder".to_string(),
                "logits".to_string(),
                vec![1, 2],
                "f32".to_string(),
            ),
            Arc::clone(&cached),
        );
        assert_eq!(Arc::strong_count(&cached), 2);
        drop(runtime);
        assert_eq!(
            Arc::strong_count(&cached),
            1,
            "the drop path must release cached values, and before the allocators \
             that own their memory"
        );
        Ok(())
    }

    /// And releases them *before* the allocators, which drop order alone would
    /// not guarantee.
    ///
    /// Release order is not observable from a test: a released `Value` reports
    /// nothing, and an allocator freed too early is undefined behaviour rather
    /// than a failed assertion. So this reads the two places the ordering lives
    /// and fails if either the call or the sequence inside it is lost — which is
    /// what #2019's contract and §13 Phase 1 both say must be retained.
    #[test]
    fn the_drop_path_clears_values_before_allocators() -> anyhow::Result<()> {
        let source_of = |file: &str| -> anyhow::Result<String> {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/pipeline")
                .join(file);
            std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
        };

        let owner = source_of("mod.rs")?;
        let drop_impl = owner
            .split("impl Drop for WorkflowRuntime")
            .nth(1)
            .context("WorkflowRuntime must keep its explicit Drop")?;
        let drop_body = &drop_impl[..drop_impl.find("\n}").unwrap_or(drop_impl.len())];
        assert!(
            drop_body.contains("release_ort_state()"),
            "WorkflowRuntime::drop must still release ORT state through its worker"
        );

        let state = source_of("runtime_state.rs")?;
        let release = state
            .split("fn release_ort_state")
            .nth(1)
            .context("worker state must keep release_ort_state")?;
        let body = &release[..release.find("\n    }").unwrap_or(release.len())];
        let position = |field: &str| {
            body.find(&format!("{field}.get_mut().clear()"))
                .unwrap_or_else(|| panic!("release_ort_state must clear {field}"))
        };
        assert!(
            position("component_bindings") < position("component_outputs"),
            "bindings hold bound values, so they are released first"
        );
        assert!(
            position("component_outputs") < position("component_allocators"),
            "a Value has no back-reference to its allocator, so values go first"
        );
        Ok(())
    }

    /// One pass at a time per session, still refused by name.
    ///
    /// The lease set moved into worker state. It is the inner-layer invariant
    /// of §4.2 and stays exactly as reachable as it was — this asserts the
    /// refusal still comes back typed after the move.
    #[test]
    fn the_workers_session_lease_still_refuses_a_second_holder() -> anyhow::Result<()> {
        let runtime = generation::test_decoder_runtime()?;
        let leases = &runtime.worker.session_leases;
        assert!(leases.borrow().is_empty());

        let held = workflow::SessionLeaseGuard::acquire(leases, "session-a")?;
        let Err(refused) = workflow::SessionLeaseGuard::acquire(leases, "session-a") else {
            anyhow::bail!("a second holder of an exclusive lease must be refused");
        };
        assert!(matches!(
            refused.downcast_ref::<crate::engine::PackageExecutionError>(),
            Some(crate::engine::PackageExecutionError::ExclusiveLeaseConflict { session })
                if session == "session-a"
        ));
        // A different conversation is not blocked by this one.
        let other = workflow::SessionLeaseGuard::acquire(leases, "session-b")?;
        drop(other);
        drop(held);
        assert!(
            leases.borrow().is_empty(),
            "a lease is released when its pass ends"
        );
        Ok(())
    }
}

#[cfg(feature = "native-backend")]
pub(crate) use workflow::{
    NativePcmPublicationState, PreparedNativePcm, PreparedNativePublications,
};

#[cfg(feature = "native-backend")]
pub(crate) use workflow::workflow_literal_value_with_shape;

impl WorkflowRuntime {
    pub(crate) fn run_named_program_outputs(
        &self,
        name: &str,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        if let Some(control) = &request.generation_control {
            control.check(GenerationBoundary::BeforeWorkflowNode)?;
        }
        let cached = self.worker.named_programs.borrow().get(name).cloned();
        let runtime = match cached {
            Some(runtime) => runtime,
            None => {
                let runtime = Rc::new(self.prepare_named_program(name)?);
                self.worker
                    .named_programs
                    .borrow_mut()
                    .insert(name.to_owned(), Rc::clone(&runtime));
                runtime
            }
        };
        // No cache RefCell borrow spans provider/observer callbacks. Execution
        // state already lives in the program's private worker, as for iteration
        // runtimes; the shared Rc owns the immutable program entry.
        runtime
            .reject_candidate_tree_raw_execution("WorkflowRuntime::run_named_program_outputs")?;
        runtime.reject_dflash_raw_execution("WorkflowRuntime::run_named_program_outputs")?;
        runtime.run_workflow_outputs(request)
    }
    #[cfg(not(feature = "native-backend"))]
    fn prepare_named_program(&self, name: &str) -> anyhow::Result<Self> {
        anyhow::bail!(
            "named workflow '{name}' requires an admitted independent executor over original graph/weight owners; this build has no program-sibling capability"
        )
    }
    #[cfg(feature = "native-backend")]
    fn prepare_named_program(&self, name: &str) -> anyhow::Result<Self> {
        let mut directory = self.backend.models.directory.clone();
        let workflow = directory
            .spec
            .selected_workflow(Some(name))
            .map_err(anyhow::Error::msg)?
            .resolved_program();
        let compiled_workflow = onnx_genai_metadata::lowering::compile_workflow(workflow.view())
            .map_err(anyhow::Error::msg)?;
        let row_wise_outputs = workflow::workflow_row_wise_outputs(compiled_workflow.graph());
        let movable_emit_values =
            workflow::compile_movable_emit_values(compiled_workflow.graph(), &workflow);
        let device_bridge_components =
            workflow::compile_device_bridge_components(compiled_workflow.graph(), &HashSet::new());
        let execution_admission = WorkflowExecutionAdmission::from_speculative(
            None,
            Some(&workflow),
            self.plan.decode_backend,
        );
        execution_admission.require_supported()?;
        let mut names = std::collections::BTreeSet::new();
        collect_program_components(&workflow.steps, &mut names);
        #[cfg(feature = "native-backend")]
        let (native_components, share_ort_sessions) = {
            if let Some(source) = self.worker.hosted_program_sources.borrow().as_ref() {
                let prepared = source.subset(&names);
                for name in &names {
                    if matches!(
                        &workflow.components[name].implementation,
                        ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph
                    ) {
                        anyhow::ensure!(
                            prepared.contains(name),
                            "named workflow component '{name}' has no original loaded graph/weight owner; include it in the package's admitted component inventory before publication"
                        );
                    }
                }
                (Some(RefCell::new(prepared.build()?)), false)
            } else if let Some(source) = self.backend.native_components.as_ref() {
                let prepared = source.borrow().prepare_program_sources(&names)?;
                for name in &names {
                    if matches!(
                        &workflow.components[name].implementation,
                        ComponentImplementation::Onnx { .. } | ComponentImplementation::Graph
                    ) {
                        anyhow::ensure!(
                            prepared.contains(name),
                            "named workflow component '{name}' has no original loaded graph/weight owner; include it in the package's admitted component inventory before publication"
                        );
                    }
                }
                (Some(RefCell::new(prepared.build()?)), false)
            } else if !self.backend.models.sessions.is_empty() {
                (None, true)
            } else {
                anyhow::bail!(
                    "named workflow has no admitted loaded graph/weight source inventory; reload through the Native Engine source loader"
                );
            }
        };
        #[cfg(feature = "native-backend")]
        {
            directory.spec.workflow = workflow.clone();
            let mut models = if share_ort_sessions {
                self.backend
                    .models
                    .shared_session_sibling(directory, &names)
            } else {
                self.backend.models.session_free_sibling(directory)
            };
            if let Some(set) = &native_components {
                models
                    .graph_io_metadata
                    .extend(set.borrow().loaded_graph_io()?);
            }
            let adapter_service = models
                .directory
                .adapters
                .clone()
                .map(adapters::WorkflowAdapterService::admit)
                .transpose()?;
            let fast_index = workflow::WorkflowFastIndex::build(&workflow, &compiled_workflow);
            Ok(Self {
                plan: Arc::new(runtime_state::WorkflowPlan {
                    #[cfg(feature = "workflow-test-support")]
                    provider_test_observer: self.plan.provider_test_observer.clone(),
                    package_root: self.plan.package_root.clone(),
                    workflow,
                    compiled_workflow,
                    fast_index,
                    row_wise_outputs,
                    movable_emit_values,
                    device_bridge_components,
                    memory_strategy_plan: self.plan.memory_strategy_plan.clone(),
                    audio_decode_limits: self.plan.audio_decode_limits,
                    audio_memory: self.plan.audio_memory.clone(),
                    decode_backend: self.plan.decode_backend,
                    execution_admission,
                    adapter_service,
                    preprocessing: self.plan.preprocessing.clone(),
                    speculative: None,
                }),
                worker: runtime_state::WorkerRuntimeState::new(
                    self.worker.session_allocation_scope.clone(),
                ),
                backend: runtime_state::WorkerBackend::new(models, Vec::new(), native_components),
                _ort_environment: None,
            })
        }
    }
}
#[cfg(feature = "native-backend")]
fn collect_program_components(
    steps: &[onnx_genai_metadata::WorkflowStep],
    names: &mut std::collections::BTreeSet<String>,
) {
    use onnx_genai_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke { component, .. } => {
                names.insert(component.clone());
            }
            WorkflowStep::Sequence { steps } => collect_program_components(steps, names),
            WorkflowStep::Loop { setup, steps, .. } => {
                collect_program_components(setup, names);
                collect_program_components(steps, names);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for step in cases.values().chain(default.iter().map(AsRef::as_ref)) {
                    collect_program_components(std::slice::from_ref(step), names);
                }
            }
            WorkflowStep::Emit { .. } => {}
        }
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod named_program_tests;

impl WorkflowRuntime {
    #[cfg(all(test, feature = "native-backend"))]
    pub(crate) fn structured_decoder_shares_loaded_weights(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<bool> {
        let name = onnx_genai_metadata::classify_workflow(&self.plan.workflow)
            .decoder_component()
            .context("test workflow has no unique decoder")?;
        let sources = native.named_program_sources(name)?;
        let components = self
            .backend
            .native_components
            .as_ref()
            .context("test workflow has no structured decoder owner")?;
        Ok(sources.shares_loaded_weights(&components.borrow(), name))
    }
    /// Buffered structured requests retain their original batch-capable decoder
    /// component. Its mutable executor is independent, but the loaded immutable
    /// initializer store and real CPU load authority come from the physical core.
    #[cfg(feature = "native-backend")]
    pub(crate) fn install_structured_decoder_sibling(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let name = onnx_genai_metadata::classify_workflow(&self.plan.workflow)
            .decoder_component()
            .context("structured hosted workflow has no unique decoder")?;
        let sources = native.named_program_sources(name)?;
        let sibling = sources.build()?;
        let components = self
            .backend
            .native_components
            .as_ref()
            .context("hosted structured workflow has no Native auxiliary component owner")?;
        components.borrow_mut().include_owned(sibling)?;
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn install_hosted_program_sources(
        &self,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        if self
            .backend
            .models
            .directory
            .spec
            .additional_workflows
            .is_empty()
        {
            return Ok(());
        }
        let classification = onnx_genai_metadata::classify_workflow(&self.plan.workflow);
        let name = classification
            .decoder_component()
            .or_else(|| {
                self.plan
                    .speculative
                    .as_ref()
                    .map(|spec| spec.target.as_str())
            })
            .context("hosted named workflow has no declared original decoder component")?;
        let mut sources = native.named_program_sources(name)?;
        if let Some(auxiliary) = &self.backend.native_components {
            let names = self
                .plan
                .workflow
                .components
                .keys()
                .filter(|candidate| candidate.as_str() != name)
                .cloned()
                .collect();
            sources.include(auxiliary.borrow().prepare_program_sources(&names)?)?;
        }
        *self.worker.hosted_program_sources.borrow_mut() = Some(sources);
        Ok(())
    }
    pub(crate) fn admit_named_programs(&self) -> anyhow::Result<()> {
        // A model-authored selector is the authority, not a client request.
        // Prepare the finite declared programs cold, before publishing an Engine.
        for name in self
            .backend
            .models
            .directory
            .spec
            .additional_workflows
            .keys()
        {
            let runtime = Rc::new(self.prepare_named_program(name)?);
            self.worker
                .named_programs
                .borrow_mut()
                .insert(name.clone(), runtime);
        }
        Ok(())
    }
}

#[cfg(feature = "native-backend")]
pub(crate) use audio::StreamingPcmOutput;
