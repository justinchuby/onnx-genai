//! Independently owned Native EAGLE graph, draft KV and accepted-input replay.
//! Rc/RefCell keep the actual thread-affine Value owner and its capsules local;
//! a portable import must construct a new provider-bound owner explicitly.
use crate::generation_payload::PendingTokenIds;
use crate::native_decode::NativeDecodeSession;
use crate::pipeline::{
    GenerationBoundary, GenerationControl, NativeGraphExecutionState, NativeProposerGraph,
};
use crate::processor_memory::PendingProcessorArray;
use crate::speculative::{LinearEmbedder, TokenEmbedder};
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
    TokenId, TokenIds,
};
use anyhow::Context;
mod artifact;
mod shared_owner;
use shared_owner::EagleRc;
mod portable;
use onnx_genai_ort::{Eagle3DecodeOptions, Eagle3DecodeSession, Eagle3PastSnapshot};
use portable::EaglePortableMetadata;
pub(crate) use portable::{NativeEaglePortableLayout, ValidatedNativeEaglePortableLayout};
use std::cell::{RefCell, RefMut};
use std::rc::Rc;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct EagleTargetCursor(usize);
#[derive(Clone, Copy)]
struct EagleHeadSteps(usize);

// The map grant is inseparable from an anchor retaining that exact backing.
// Snapshot headers may share storage; each pays only its own boundary metadata.
struct EagleCacheMapOwner {
    backing: Eagle3PastSnapshot,
    _portable_metadata: Option<Rc<EaglePortableMetadata>>,
}
#[derive(Clone)]
struct OwnedEagleCache {
    snapshot: Eagle3PastSnapshot,
    owner: EagleRc<EagleCacheMapOwner>,
}
impl std::ops::Deref for OwnedEagleCache {
    type Target = Eagle3PastSnapshot;
    fn deref(&self) -> &Self::Target {
        &self.snapshot
    }
}
#[derive(Clone)]
pub(crate) struct NativeEagleState(EagleRc<EagleBoundary>);
struct EagleBoundary {
    artifact: Option<[u8; 32]>,
    origin: Arc<()>,
    graph: NativeGraphExecutionState,
    cache: OwnedEagleCache,
    history: TokenIds,
    anchor: TokenIds,
    fused: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
    recycled: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
    logits: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
    // All actual backing precedes its metadata grant.
    _portable_metadata: Option<Rc<EaglePortableMetadata>>,
}
struct PendingEagleBoundary {
    candidate: Option<NativeEagleState>,
    baseline: NativeEagleState,
}
impl PendingEagleBoundary {
    fn new(candidate: NativeEagleState, baseline: NativeEagleState) -> Self {
        Self {
            candidate: Some(candidate),
            baseline,
        }
    }
    fn state(&self) -> &NativeEagleState {
        self.candidate
            .as_ref()
            .expect("candidate boundary is unpublished")
    }
    fn publish(mut self) -> NativeEagleState {
        self.candidate
            .take()
            .expect("candidate boundary publishes once")
    }
}
impl Drop for PendingEagleBoundary {
    fn drop(&mut self) {
        if let Some(candidate) = &self.candidate {
            candidate.retire_new_payloads(&self.baseline);
        }
    }
}
impl std::fmt::Debug for NativeEagleState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeEagleState")
            .field("materialized_tokens", &self.0.history.len())
            .field("draft_kv_len", &self.0.cache.len())
            .finish_non_exhaustive()
    }
}
impl NativeEagleState {
    // This is called only for a new private boundary created by this proposal,
    // never for an independently captured/published state. Exact shared-owner
    // provenance excludes every array/token owner present in the undo boundary.
    fn retire_new_payloads(&self, baseline: &Self) {
        for tokens in [&self.0.history, &self.0.anchor] {
            if !tokens.shares_backing(&baseline.0.history)
                && !tokens.shares_backing(&baseline.0.anchor)
            {
                tokens.require_backing_release();
            }
        }
        for values in [&self.0.fused, &self.0.recycled, &self.0.logits]
            .into_iter()
            .flatten()
        {
            if ![&baseline.0.fused, &baseline.0.recycled, &baseline.0.logits]
                .into_iter()
                .flatten()
                .any(|old| values.shares_backing(old))
            {
                values.require_backing_release();
            }
        }
    }
    pub(crate) fn materialized_tokens(&self) -> &[TokenId] {
        &self.0.history
    }
    pub(crate) fn cached_logits(&self) -> Option<&[f32]> {
        self.0.logits.as_ref().map(|row| row.as_slice())
    }
    pub(crate) fn bytes(&self) -> anyhow::Result<u64> {
        let mut bytes = self
            .0
            .graph
            .bytes()?
            .checked_add(self.0.cache.payload_bytes()?)
            .context("Native EAGLE retained graph/KV byte count overflows; reduce its prefix")?;
        for count in [
            self.0.history.retained_capacity_bytes(),
            if self.0.history.as_slice().as_ptr() == self.0.anchor.as_slice().as_ptr() {
                0
            } else {
                self.0.anchor.retained_capacity_bytes()
            },
            self.0.fused.as_ref().map_or(0, |x| x.len() * 4),
            self.0.recycled.as_ref().map_or(0, |x| x.len() * 4),
            self.0.logits.as_ref().map_or(0, |x| x.len() * 4),
        ] {
            bytes = bytes
                .checked_add(u64::try_from(count)?)
                .context("Native EAGLE retained payload byte count overflows; reduce its prefix")?;
        }
        bytes
            .checked_add(self.0.cache.owner.descriptor_bytes())
            .and_then(|n| n.checked_add(self.0.descriptor_bytes()))
            .context("Native EAGLE descriptor byte count overflows; reduce its prefix")
    }
}
pub(crate) struct NativeEagleExecutor {
    physical: RefCell<EaglePhysical>,
    initial: NativeEagleState,
}
struct EaglePhysical {
    artifact: Option<[u8; 32]>,
    session: Eagle3DecodeSession<'static>,
    head: Arc<NativeProposerGraph>,
    embedder: LinearEmbedder,
    token_map: Option<crate::ProcessorArray<TokenId>>,
    scope: ProcessorAllocationScope,
    hidden_outputs: Vec<String>,
    origin: Arc<()>,
    current: NativeEagleState,
    live_cache: OwnedEagleCache,
    poisoned: Option<String>,
    completed_forwards: u64,
    // Covers the runner's current cache map descriptors, including snapshots.
    cache_descriptors: u64,
    boundary_descriptors: u64,
    pending_cache_descriptors: Option<ProcessorExternalAdmission>,
}
impl EaglePhysical {
    fn validate(&self, state: &NativeEagleState) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.origin, &state.0.origin),
            "Native EAGLE capsule belongs to another loaded head/provider; restore its original model or use a validated complete portable import"
        );
        anyhow::ensure!(
            state.0.artifact == self.artifact,
            "Native EAGLE capsule artifact differs from its actual loaded owner; restore its original complete provider boundary"
        );
        self.head.validate_execution_state(&state.0.graph)?;
        self.session.validate_past(&state.0.cache)?;
        anyhow::ensure!(
            state
                .0
                .cache
                .snapshot
                .shares_cache_storage(&state.0.cache.owner.backing),
            "Native EAGLE cache backing differs from its original descriptor owner; restore an intact funded cache capsule"
        );
        let signature = self.session.signature();
        anyhow::ensure!(
            state
                .0
                .fused
                .as_ref()
                .is_none_or(|x| x.len() == signature.fused_hidden_size)
                && state
                    .0
                    .recycled
                    .as_ref()
                    .is_none_or(|x| x.len() == signature.hidden_size)
                && state
                    .0
                    .logits
                    .as_ref()
                    .is_none_or(|x| x.len() == signature.draft_vocab_size)
                && state.0.history.starts_with(&state.0.anchor),
            "Native EAGLE anchor/recycled/logit geometry differs from its actual head; restore a complete intact boundary"
        );
        let steps = state.0.history.len() - state.0.anchor.len();
        let active = !state.0.anchor.is_empty();
        let cache_steps = match self.session.mode() {
            onnx_genai_ort::Eagle3DraftKvMode::GrowCache => steps,
            onnx_genai_ort::Eagle3DraftKvMode::HiddenThreaded => 0,
        };
        anyhow::ensure!(
            state.0.cache.len() == cache_steps
                && state.0.fused.is_some() == active
                && state.0.recycled.is_some() == active
                && state.0.logits.is_some() == (steps > 0)
                && (active || state.0.history.is_empty()),
            "Native EAGLE cache/anchor/logit materialization counters disagree; restore the intact complete boundary instead of substituting a turn version or token recipe"
        );
        Ok(())
    }
    fn restore(&mut self, state: &NativeEagleState) -> anyhow::Result<()> {
        self.validate(state)?;
        if let Err(error) = self
            .head
            .restore_execution_state(&state.0.graph)
            .and_then(|()| {
                self.session
                    .restore_past(&state.0.cache)
                    .map_err(Into::into)
            })
        {
            self.poisoned = Some(format!("{error:#}"));
            return Err(error).context("restore complete Native EAGLE graph and cache; the owner remains poisoned until a full restore succeeds");
        }
        self.current = state.clone();
        self.live_cache = state.0.cache.clone();
        self.pending_cache_descriptors.take();
        self.poisoned = None;
        Ok(())
    }
    /// Private undo retains the exact already sealed boundary, rather than
    /// replacing its owner with a fresh public capture on rollback. Every
    /// allowed mutation is sealed here: constructor -> initial graph/cache;
    /// begin_anchor -> reset cache + captured graph; forward -> completed graph
    /// and new cache/history; restore -> validated graph/cache then exact state.
    /// The independently loaded head is private to this driver; no execution
    /// handle is exposed by NativeEagleExecutor. Public capture still funds its
    /// own new boundary header and keeps its existing snapshot semantics.
    fn sealed_current_boundary(&self) -> anyhow::Result<NativeEagleState> {
        anyhow::ensure!(
            self.poisoned.is_none(),
            "Native EAGLE private undo cannot capture a poisoned owner; restore a complete admitted boundary before retrying"
        );
        self.validate(&self.current)?;
        let runner = self.session.snapshot_past();
        anyhow::ensure!(
            runner.shares_cache_storage(&self.current.0.cache.snapshot)
                && runner.len() == self.current.0.cache.len()
                && self
                    .live_cache
                    .snapshot
                    .shares_cache_storage(&self.current.0.cache.snapshot),
            "Native EAGLE runner/cache escaped its sealed current boundary; complete or roll back the active transition before starting another proposal"
        );
        Ok(self.current.clone())
    }
    fn capture(&self) -> anyhow::Result<NativeEagleState> {
        anyhow::ensure!(
            self.poisoned.is_none(),
            "Native EAGLE is poisoned after rollback: {}; restore a complete admitted boundary or reload the model",
            self.poisoned.as_deref().unwrap_or("unknown cause")
        );
        let descriptors = self.scope.reserve_external(
            self.boundary_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        let state = NativeEagleState(EagleRc::new(
            descriptors,
            EagleBoundary {
                artifact: self.artifact,
                origin: self.origin.clone(),
                graph: self.head.capture_execution_state()?,
                cache: self.live_cache.clone(),
                history: self.current.0.history.clone(),
                anchor: self.current.0.anchor.clone(),
                fused: self.current.0.fused.clone(),
                recycled: self.current.0.recycled.clone(),
                logits: self.current.0.logits.clone(),
                _portable_metadata: self.current.0._portable_metadata.clone(),
            },
        )?);
        self.validate(&state)?;
        Ok(state)
    }
    fn own_live_cache(&mut self) -> anyhow::Result<()> {
        let snapshot = self.session.snapshot_past();
        if snapshot.shares_cache_storage(&self.live_cache.snapshot) {
            self.live_cache = OwnedEagleCache {
                snapshot,
                owner: self.live_cache.owner.clone(),
            };
            self.pending_cache_descriptors.take();
        } else {
            let descriptors=self.pending_cache_descriptors.take().context("Native EAGLE new cache map lost its original pre-admitted descriptor owner; restore a complete boundary")?;
            let owner = EagleRc::new(
                descriptors,
                EagleCacheMapOwner {
                    backing: snapshot.clone(),
                    _portable_metadata: None,
                },
            )?;
            self.live_cache = OwnedEagleCache { snapshot, owner };
        }
        Ok(())
    }
    fn forward(
        &mut self,
        token: TokenId,
        position: EagleTargetCursor,
        control: Option<&GenerationControl>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.poisoned.is_none(),
            "Native EAGLE graph state is poisoned; restore a complete boundary before forwarding"
        );
        if let Some(control) = control {
            control.check(GenerationBoundary::BeforeWorkflowNode)?;
        }
        let signature = self.session.signature().clone();
        let mut embedding = PendingProcessorArray::new(
            self.scope
                .allocate::<f32>(signature.hidden_size, ProcessorAllocationRole::Scratch)?,
        );
        self.embedder.embed(token, embedding.as_mut_slice())?;
        let current = self.current.clone();
        let fused=current.0.fused.as_ref().context("Native EAGLE forward has no declared ordered feature anchor; prepare its target hidden ports first")?;
        let recycled=current.0.recycled.as_ref().context("Native EAGLE forward has no recycled hidden anchor; prepare its target hidden ports first")?;
        let history = PendingTokenIds::new(TokenIds::copy_from_slices(
            self.scope.clone(),
            &current.0.history,
            &[token],
            ProcessorAllocationRole::SemanticState,
        )?);
        let mut next_logits = PendingProcessorArray::new(self.scope.allocate::<f32>(
            signature.draft_vocab_size,
            ProcessorAllocationRole::SemanticState,
        )?);
        let mut next_hidden = PendingProcessorArray::new(self.scope.allocate::<f32>(
            signature.hidden_size,
            ProcessorAllocationRole::SemanticState,
        )?);
        let descriptors = self.scope.reserve_external(
            self.cache_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        let boundary_descriptors = self.scope.reserve_external(
            self.boundary_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        // The ORT-neutral runner owns temporary input tensors and returned host
        // rows. Admit that external storage before invoking its actual graph.
        let scratch = self.session.host_workspace_bytes()?;
        let _scratch = self
            .scope
            .reserve_external(scratch, ProcessorAllocationRole::Scratch)?;
        let count = self
            .completed_forwards
            .checked_add(1)
            .context("Native EAGLE forward counter overflows; reload its model")?;
        self.pending_cache_descriptors = Some(descriptors);
        let output = self
            .session
            .step(
                embedding.as_slice(),
                fused.as_slice(),
                recycled.as_slice(),
                i64::try_from(position.0)?,
            )
            .context("execute the actual independently loaded Native EAGLE graph")?;
        self.completed_forwards = count;
        if let Some(control) = control {
            control.check(GenerationBoundary::AfterDecoderForward)?;
        }
        anyhow::ensure!(
            output.logits.len() == next_logits.len() && output.hidden.len() == next_hidden.len(),
            "Native EAGLE returned logits/hidden widths inconsistent with its admitted signature; repair its graph outputs"
        );
        next_logits.as_mut_slice().copy_from_slice(&output.logits);
        next_hidden.as_mut_slice().copy_from_slice(&output.hidden);
        self.own_live_cache()?;
        let candidate = NativeEagleState(EagleRc::new(
            boundary_descriptors,
            EagleBoundary {
                artifact: self.artifact,
                origin: self.origin.clone(),
                graph: self.head.capture_execution_state()?,
                cache: self.live_cache.clone(),
                history: history.publish(),
                anchor: current.0.anchor.clone(),
                fused: current.0.fused.clone(),
                recycled: Some(crate::native_file_publication::NativeFileShared::completed(
                    next_hidden.publish(),
                )),
                logits: Some(crate::native_file_publication::NativeFileShared::completed(
                    next_logits.publish(),
                )),
                _portable_metadata: current.0._portable_metadata.clone(),
            },
        )?);
        let candidate = PendingEagleBoundary::new(candidate, current);
        self.validate(candidate.state())?;
        self.current = candidate.publish();
        Ok(())
    }
}
impl NativeEagleExecutor {
    pub(crate) fn require_portable_state(&self) -> anyhow::Result<()> {
        let physical = self.lock()?;
        physical.head.require_portable_execution_state()?;
        anyhow::ensure!(
            physical.artifact.is_some(),
            "Native EAGLE portable files are disabled or unsupported by the complete loaded head/embedding/map/feature contract; reload with native_state_files=Required and a portable CPU provider"
        );
        Ok(())
    }
    pub(crate) fn new(
        head: Arc<NativeProposerGraph>,
        embedder: LinearEmbedder,
        token_map: Option<&[TokenId]>,
        hidden_outputs: Vec<String>,
        options: Eagle3DecodeOptions,
        scope: ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        head.require_cpu_snapshot_outputs()?;
        head.bind_semantic_payload_scope(scope.clone())?;
        let session = Eagle3DecodeSession::from_executor(head.executor(), options)?;
        let signature = session.signature();
        anyhow::ensure!(
            !hidden_outputs.is_empty()
                && signature.hidden_size == embedder.hidden_size()
                && signature.fused_hidden_size
                    == signature
                        .hidden_size
                        .checked_mul(hidden_outputs.len())
                        .context("Native EAGLE fused anchor width overflows")?,
            "Native EAGLE configured hidden ports/embedding geometry disagree with the actual graph; export matching target and head ports"
        );
        anyhow::ensure!(
            token_map.is_some() || signature.draft_vocab_size <= embedder.vocab_size(),
            "Native EAGLE draft vocabulary exceeds its target vocabulary without a token map; export a complete mapping"
        );
        let token_map=token_map.map(|map|->anyhow::Result<_>{
            anyhow::ensure!(map.len()>=signature.draft_vocab_size&&map.iter().all(|id|(*id as usize)<embedder.vocab_size()),"Native EAGLE token map omits a draft ID or points outside the actual target embedding; provide a complete valid mapping");
            let mut copy=scope.allocate::<TokenId>(map.len(),ProcessorAllocationRole::SemanticState)?;copy.as_mut_slice().copy_from_slice(map);Ok(copy)
        }).transpose()?;
        let artifact = artifact::fixed_identity(
            &head,
            &embedder,
            token_map.as_ref().map(|values| values.as_slice()),
            &hidden_outputs,
            session.mode(),
            &scope,
        )?;
        let origin = Arc::new(());
        let cache_map_counters =
            u64::try_from(std::alloc::Layout::array::<std::sync::atomic::AtomicUsize>(2)?.size())?;
        let cache_descriptors = session
            .cache_descriptor_bytes()?
            .checked_add(EagleRc::<EagleCacheMapOwner>::allocation_bytes()?)
            .and_then(|bytes| bytes.checked_add(cache_map_counters))
            .context("Native EAGLE cache owner descriptor size overflows")?;
        let boundary_descriptors = EagleRc::<EagleBoundary>::allocation_bytes()?;
        let map_grant =
            scope.reserve_external(cache_descriptors, ProcessorAllocationRole::SemanticState)?;
        let snapshot = session.snapshot_past();
        let owner = EagleRc::new(
            map_grant,
            EagleCacheMapOwner {
                backing: snapshot.clone(),
                _portable_metadata: None,
            },
        )?;
        let live_cache = OwnedEagleCache { snapshot, owner };
        let descriptors =
            scope.reserve_external(boundary_descriptors, ProcessorAllocationRole::SemanticState)?;
        let initial = NativeEagleState(EagleRc::new(
            descriptors,
            EagleBoundary {
                artifact,
                origin: origin.clone(),
                graph: head.initial_execution_state()?,
                cache: live_cache.clone(),
                history: TokenIds::empty(),
                anchor: TokenIds::empty(),
                fused: None,
                recycled: None,
                logits: None,
                _portable_metadata: None,
            },
        )?);
        Ok(Self {
            initial: initial.clone(),
            physical: RefCell::new(EaglePhysical {
                artifact,
                session,
                head,
                embedder,
                token_map,
                scope,
                hidden_outputs,
                origin,
                current: initial,
                live_cache,
                poisoned: None,
                completed_forwards: 0,
                cache_descriptors,
                boundary_descriptors,
                pending_cache_descriptors: None,
            }),
        })
    }
    fn lock(&self) -> anyhow::Result<RefMut<'_, EaglePhysical>> {
        self.physical.try_borrow_mut().map_err(|_|anyhow::anyhow!("Native EAGLE has an active proposal; commit verification feedback or abort it before another execution/snapshot"))
    }
    pub(crate) fn initial_state(&self) -> anyhow::Result<NativeEagleState> {
        self.lock()?.validate(&self.initial)?;
        Ok(self.initial.clone())
    }
    pub(crate) fn capture_state(&self) -> anyhow::Result<NativeEagleState> {
        self.lock()?.capture()
    }
    /// Private installation retains the already funded immutable current owner.
    /// All executor/cache mutations are sealed by the same proof used by proposal
    /// undo; public capture still creates an independently funded capsule.
    pub(crate) fn retain_sealed_boundary(&self) -> anyhow::Result<NativeEagleState> {
        self.lock()?.sealed_current_boundary()
    }
    pub(crate) fn validate_state(&self, state: &NativeEagleState) -> anyhow::Result<()> {
        self.lock()?.validate(state)
    }
    pub(crate) fn restore_state(&self, state: &NativeEagleState) -> anyhow::Result<()> {
        self.lock()?.restore(state)
    }
    pub(crate) fn poison_execution_state(&self, reason: String) -> anyhow::Result<()> {
        self.lock()?.poisoned = Some(reason);
        Ok(())
    }
    pub(crate) fn require_execution_state(&self) -> anyhow::Result<()> {
        let physical = self.lock()?;
        anyhow::ensure!(
            physical.poisoned.is_none(),
            "Native EAGLE private owner is poisoned; restore a complete admitted boundary before dispatch"
        );
        physical.validate(&physical.current)
    }
    pub(crate) fn has_semantic_execution_state(&self) -> anyhow::Result<bool> {
        self.lock()?.head.has_semantic_execution_state()
    }
    pub(crate) fn prepare_proposal<'e, 'c>(
        &'e self,
        context: &[TokenId],
        width: usize,
        seed: TokenId,
        target: &NativeDecodeSession,
        control: Option<&'c GenerationControl>,
    ) -> anyhow::Result<NativeEagleProposal<'e, 'c>> {
        anyhow::ensure!(
            !context.is_empty() && width > 0 && context.len() == target.current_len(),
            "Native EAGLE requires a nonempty context matching the actual target cursor and a positive bounded width; fold pending inputs first"
        );
        let physical = self.lock()?;
        let undo = physical.sealed_current_boundary()?;
        let mut proposal = NativeEagleProposal {
            physical,
            undo: Some(undo),
            replay_start: self.initial.clone(),
            tokens: PendingTokenIds::new(TokenIds::empty()),
            target_origin: target.physical_output_origin().clone(),
            target_identity: target.state_identity,
            base: EagleTargetCursor(context.len()),
            control,
            done: false,
            anchor_recycled: None,
        };
        if !context.starts_with(proposal.physical.current.materialized_tokens()) {
            proposal.physical.restore(&self.initial)?;
        }
        proposal.replay_start = proposal.physical.sealed_current_boundary()?;
        let scope = proposal.physical.scope.clone();
        let signature = proposal.physical.session.signature().clone();
        let mut fused = PendingProcessorArray::new(scope.allocate::<f32>(
            signature.fused_hidden_size,
            ProcessorAllocationRole::SemanticState,
        )?);
        for (index, name) in proposal.physical.hidden_outputs.iter().enumerate() {
            let hidden=target.conditioning_output(name).with_context(||format!("Native EAGLE target omitted declared hidden port '{name}'; declare and execute every configured target hidden output"))?;
            anyhow::ensure!(
                hidden.len() == signature.hidden_size,
                "Native EAGLE target hidden port '{name}' width {} differs from actual head width {}; repair the exported port contract",
                hidden.len(),
                signature.hidden_size
            );
            fused.as_mut_slice()
                [index * signature.hidden_size..(index + 1) * signature.hidden_size]
                .copy_from_slice(hidden);
        }
        let primary = target
            .primary_conditioning()
            .unwrap_or(&fused.as_slice()[signature.fused_hidden_size - signature.hidden_size..]);
        anyhow::ensure!(
            primary.len() == signature.hidden_size,
            "Native EAGLE primary recycled hidden width {} differs from actual head width {}; select matching explicit target hidden ports",
            primary.len(),
            signature.hidden_size
        );
        let mut recycled = PendingProcessorArray::new(scope.allocate::<f32>(
            signature.hidden_size,
            ProcessorAllocationRole::SemanticState,
        )?);
        recycled.as_mut_slice().copy_from_slice(primary);
        let anchor = PendingTokenIds::new(TokenIds::copy_from_slices(
            scope.clone(),
            &[],
            context,
            ProcessorAllocationRole::SemanticState,
        )?);
        proposal.begin_anchor(NewEagleAnchorInputs {
            anchor,
            fused,
            recycled,
        })?;
        let mut tokens = PendingProcessorArray::new(
            scope.allocate::<TokenId>(width, ProcessorAllocationRole::Scratch)?,
        );
        tokens.as_mut_slice()[0] = seed;
        for step in 0..width - 1 {
            proposal.physical.forward(
                tokens.as_slice()[step],
                EagleTargetCursor(
                    context
                        .len()
                        .checked_add(step)
                        .context("Native EAGLE position overflows")?,
                ),
                control,
            )?;
            let logits = proposal
                .physical
                .current
                .cached_logits()
                .context("Native EAGLE forward omitted cached draft logits")?;
            let id = crate::speculative::argmax(logits)
                .context("Native EAGLE returned empty draft logits")?;
            tokens.as_mut_slice()[step+1]=match proposal.physical.token_map.as_ref() {
                Some(map)=>map.as_slice()[id],
                None=>TokenId::try_from(id).context("Native EAGLE predicted token ID exceeds u32; export a supported target vocabulary")?,
            };
        }
        proposal.tokens = PendingTokenIds::new(TokenIds::from_owned_array(tokens.publish()));
        Ok(proposal)
    }
}
pub(crate) struct NativeEagleProposal<'e, 'c> {
    physical: RefMut<'e, EaglePhysical>,
    undo: Option<NativeEagleState>,
    replay_start: NativeEagleState,
    tokens: PendingTokenIds,
    target_origin: Arc<()>,
    target_identity: Option<[u8; 32]>,
    base: EagleTargetCursor,
    control: Option<&'c GenerationControl>,
    done: bool,
    anchor_recycled: Option<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>>,
}
struct NewEagleAnchorInputs {
    anchor: PendingTokenIds,
    fused: PendingProcessorArray<f32>,
    recycled: PendingProcessorArray<f32>,
}
struct RetainedEagleAnchorInputs {
    anchor: TokenIds,
    fused: crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>,
    recycled: crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>,
}
struct EagleAnchorParts {
    anchor: TokenIds,
    fused: crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>,
    recycled: crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>,
}
// Private input types seal backing provenance without adding heap storage.
trait EagleAnchorInputs {
    const OWNERSHIP: EagleAnchorOwnership;
    fn into_parts(self) -> EagleAnchorParts;
}
impl EagleAnchorInputs for NewEagleAnchorInputs {
    const OWNERSHIP: EagleAnchorOwnership = EagleAnchorOwnership::New;
    fn into_parts(self) -> EagleAnchorParts {
        EagleAnchorParts {
            anchor: self.anchor.publish(),
            fused: crate::native_file_publication::NativeFileShared::completed(
                self.fused.publish(),
            ),
            recycled: crate::native_file_publication::NativeFileShared::completed(
                self.recycled.publish(),
            ),
        }
    }
}
impl EagleAnchorInputs for RetainedEagleAnchorInputs {
    const OWNERSHIP: EagleAnchorOwnership = EagleAnchorOwnership::Retained;
    fn into_parts(self) -> EagleAnchorParts {
        EagleAnchorParts {
            anchor: self.anchor,
            fused: self.fused,
            recycled: self.recycled,
        }
    }
}
enum EagleAnchorOwnership {
    New,
    Retained,
}
impl NativeEagleProposal<'_, '_> {
    fn begin_anchor<I: EagleAnchorInputs>(&mut self, inputs: I) -> anyhow::Result<()> {
        let descriptors = self.physical.scope.reserve_external(
            self.physical.cache_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        let boundary_descriptors = self.physical.scope.reserve_external(
            self.physical.boundary_descriptors,
            ProcessorAllocationRole::SemanticState,
        )?;
        self.physical.pending_cache_descriptors = Some(descriptors);
        self.physical.session.reset();
        self.physical.own_live_cache()?;
        let graph = self.physical.head.capture_execution_state()?;
        let EagleAnchorParts {
            anchor,
            fused,
            recycled,
        } = inputs.into_parts();
        let candidate = NativeEagleState(EagleRc::new(
            boundary_descriptors,
            EagleBoundary {
                artifact: self.physical.artifact,
                origin: self.physical.origin.clone(),
                graph,
                cache: self.physical.live_cache.clone(),
                history: anchor.clone(),
                anchor,
                fused: Some(fused),
                recycled: Some(recycled),
                logits: None,
                _portable_metadata: self.physical.current.0._portable_metadata.clone(),
            },
        )?);
        let candidate = match I::OWNERSHIP {
            EagleAnchorOwnership::New => {
                let candidate = PendingEagleBoundary::new(candidate, self.physical.current.clone());
                self.physical.validate(candidate.state())?;
                candidate.publish()
            }
            EagleAnchorOwnership::Retained => {
                // Accepted-prefix replay borrows previously created anchors;
                // it creates no array/token backing and cannot retire them as
                // fresh candidates merely because a later metadata check errs.
                self.physical.validate(&candidate)?;
                candidate
            }
        };
        self.anchor_recycled = candidate.0.recycled.clone();
        self.physical.current = candidate;
        Ok(())
    }
    pub(crate) fn tokens(&self) -> &TokenIds {
        &self.tokens
    }
    fn rollback(&mut self) -> anyhow::Result<()> {
        if let Some(undo) = self.undo.take() {
            self.physical.current.retire_new_payloads(&undo);
            self.physical.restore(&undo)?;
        }
        self.done = true;
        Ok(())
    }
    pub(crate) fn abort(mut self) -> anyhow::Result<()> {
        self.rollback()
    }
    pub(crate) fn commit_verified(
        mut self,
        history: &[TokenId],
        target: &NativeDecodeSession,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.target_origin, target.physical_output_origin())
                && self.target_identity == target.state_identity,
            "Native EAGLE verification feedback belongs to another target/provider; abort this proposal and verify against its actual target"
        );
        let cursor = target.current_len();
        anyhow::ensure!(
            cursor >= self.base.0 && cursor <= history.len() && history.len() - cursor <= 1,
            "Native EAGLE feedback cursor/history disagree; preserve the actual selected-token materialization lag"
        );
        let steps = EagleHeadSteps(cursor - self.base.0);
        anyhow::ensure!(
            steps.0 < self.tokens.len()
                && history[..self.base.0] == self.physical.current.0.anchor[..]
                && history[self.base.0..cursor] == self.tokens[..steps.0],
            "Native EAGLE feedback contains an unverified input or exceeds its admitted head steps; commit only the actual accepted target prefix"
        );
        if steps.0 < self.tokens.len() - 1 {
            let fused = self
                .physical
                .current
                .0
                .fused
                .clone()
                .context("Native EAGLE proposal lost its fused anchor")?;
            let anchor = self.physical.current.0.anchor.clone();
            let recycled = self.start_recycled()?;
            self.physical.restore(&self.replay_start)?;
            if steps.0 == 0 {
                self.undo.take();
                self.done = true;
                return Ok(());
            }
            self.begin_anchor(RetainedEagleAnchorInputs {
                anchor,
                fused,
                recycled,
            })?;
            for step in 0..steps.0 {
                let token = self.tokens[step];
                self.physical.forward(
                    token,
                    EagleTargetCursor(self.base.0 + step),
                    self.control,
                )?;
            }
        }
        self.physical.current = self.physical.capture()?;
        self.undo.take();
        self.done = true;
        Ok(())
    }
    fn start_recycled(
        &self,
    ) -> anyhow::Result<crate::native_file_publication::NativeFileShared<ProcessorArray<f32>>> {
        self.anchor_recycled.clone().context("Native EAGLE proposal lost its original target recycled anchor; abort and retry from a complete boundary")
    }
}
impl Drop for NativeEagleProposal<'_, '_> {
    fn drop(&mut self) {
        if !self.done
            && let Err(error) = self.rollback()
        {
            self.physical.poisoned = Some(format!(
                "automatic Native EAGLE proposal rollback failed: {error:#}"
            ));
        }
    }
}

mod loader;
pub(crate) use loader::NativeEagleLoadResources;
#[cfg(test)]
mod tests;
