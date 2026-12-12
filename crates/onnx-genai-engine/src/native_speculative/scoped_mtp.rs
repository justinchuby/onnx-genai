use super::*;
mod cache_owner;
mod portable;
mod state;
pub(crate) use portable::{
    NativeMtpPortableLayout, ValidatedNativeMtpPortableLayout, read as read_mtp_portable,
    validate as validate_mtp_portable,
};
pub(crate) use state::NativeMtpState;
mod fixed_cells;
mod kernel_replay;
mod managed_forward;
mod target_anchor;
mod target_replay;
mod verified_inputs;
use cache_owner::{CacheOwner, CacheState};

/// The private tensors and semantic kernels have separate declared lifetimes.
/// Every proposal closes its local tensor cache. Only an explicit retained
/// kernel stream survives a successful proposal; transaction abort still uses
/// the actual saved kernel capsule.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NativeMtpPhase {
    Quiescent,
    Prepared,
}

struct NativeMtpPhysical<E = MtpEmbedder, L = MtpLmHead> {
    inner: MtpProposer<'static, E, L>,
    head: std::sync::Arc<crate::pipeline::NativeProposerGraph>,
    initial: crate::pipeline::NativeGraphExecutionState,
    lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
    private_scope: crate::MtpCacheScope,
    cache: CacheOwner,
    cells: Option<fixed_cells::FixedCells>,
    carry: Option<std::rc::Rc<managed_forward::ManagedMtpCarry>>,
    attempt: Option<std::rc::Rc<NativeMtpAttempt>>,
    alignment: MtpAlignment,
    phase: NativeMtpPhase,
}
impl<E: crate::speculative::TokenEmbedder, L: crate::speculative::LmHead> NativeMtpPhysical<E, L> {
    pub(crate) fn new(
        mut inner: MtpProposer<'static, E, L>,
        head: std::sync::Arc<crate::pipeline::NativeProposerGraph>,
        config: &crate::config::ResolvedMtpConfig,
    ) -> anyhow::Result<Self> {
        config.require_native_state_contract()?;
        head.bind_scoped_host_inputs().context("bind the MTP head's invocation-scoped copied Host inputs before creating its persistent owner")?;
        let scope = head.semantic_allocation_scope()?;
        let cells = inner.with_native_decode(|session, _, _| {
            fixed_cells::FixedCells::new(session, config, scope.clone())
        })?;
        let lifetime = config.kernel_state_lifetime;
        let initial = head.initial_execution_state()?;
        let cache = CacheOwner::new(head.semantic_allocation_scope()?, inner.tensor_snapshot())?;
        Ok(Self {
            inner,
            head,
            initial,
            lifetime,
            private_scope: config.cache_scope(),
            cache,
            cells,
            carry: None,
            attempt: None,
            alignment: MtpAlignment::Cold,
            phase: NativeMtpPhase::Quiescent,
        })
    }
    fn forward_input(
        &mut self,
        token: TokenId,
        state: &[f32],
        position: usize,
    ) -> anyhow::Result<std::rc::Rc<managed_forward::ManagedMtpCarry>> {
        let scope = self.cache.scope().clone();
        let cache = &mut self.cache;
        let cells = self.cells.as_mut();
        let next = self
            .inner
            .with_native_decode(|session, embedder, lm_head| {
                managed_forward::forward(
                    &scope,
                    session,
                    cache,
                    cells,
                    managed_forward::MtpForwardRequest {
                        embedder,
                        lm_head,
                        token,
                        state,
                        position: managed_forward::MtpInputPosition(position),
                    },
                )
            })?;
        self.carry = Some(next.clone());
        Ok(next)
    }
    fn seed_for_input(
        &mut self,
        target_seed: &[f32],
    ) -> anyhow::Result<crate::ProcessorArray<f32>> {
        let expected = self.inner.with_native_decode(|session, _, _| {
            session
                .signature()
                .hidden_size
                .checked_mul(session.hc_mult())
                .context("Native MTP carry geometry overflows")
        })?;
        anyhow::ensure!(
            target_seed.len() == expected,
            "Native MTP actual target seed has {} values but declared carry requires {expected}",
            target_seed.len()
        );
        let scope = self.cache.scope();
        let mut seed =
            scope.allocate::<f32>(expected, crate::ProcessorAllocationRole::SemanticState)?;
        if let Some(value) = self
            .cells
            .as_ref()
            .and_then(|cells| cells.aligned_conditioning())
        {
            let _conversion = scope.reserve_external(
                u64::try_from(
                    expected
                        .checked_mul(std::mem::size_of::<f32>())
                        .context("MTP aligned conditioning conversion bytes overflow")?,
                )?,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            let aligned = value
                .to_vec_f32_lossy()
                .context("materialize the one declared aligned MTP conditioning owner")?;
            anyhow::ensure!(
                aligned.len() == expected,
                "MTP aligned conditioning cell differs from its declared carry geometry"
            );
            seed.as_mut_slice().copy_from_slice(&aligned);
        } else {
            seed.as_mut_slice().copy_from_slice(target_seed);
        }
        Ok(seed)
    }
    fn catchup_input(
        &mut self,
        token: TokenId,
        actual_target_seed: &[f32],
        position: usize,
    ) -> anyhow::Result<()> {
        let seed = self.seed_for_input(actual_target_seed)?;
        drop(self.forward_input(token, seed.as_slice(), position)?);
        Ok(())
    }
    fn propose_managed(
        &mut self,
        context: &SpeculativeProposerContext<'_>,
    ) -> anyhow::Result<SpeculativeProposal> {
        let hidden = context
            .target_hidden
            .context("Native MTP requires its declared target hidden-state seed before proposal")?;
        let seed = context
            .guaranteed_token
            .context("Native MTP requires the actual target-selected guaranteed seed")?;
        anyhow::ensure!(
            self.attempt.is_none(),
            "Native MTP previous proposal has not committed or aborted; finish its owning driver transaction before proposing again"
        );
        let scope = self.cache.scope().clone();
        let seed_state = self.seed_for_input(hidden)?;
        let mut actual_inputs = scope.allocate::<TokenId>(
            context.width.saturating_sub(1),
            crate::ProcessorAllocationRole::SemanticState,
        )?;
        let mut tokens = Vec::with_capacity(context.width.max(1));
        tokens.push(seed);
        let mut carry: Option<std::rc::Rc<managed_forward::ManagedMtpCarry>> = None;
        let mut previous = seed;
        for index in 0..context.width.saturating_sub(1) {
            let state = carry
                .as_ref()
                .map_or(seed_state.as_slice(), |value| value.state());
            let position = context
                .context_tokens
                .len()
                .checked_add(index)
                .context("Native MTP actual proposal input position overflows")?;
            actual_inputs.as_mut_slice()[index] = previous;
            let next = self.forward_input(previous, state, position)?;
            previous = next.prediction();
            tokens.push(previous);
            carry = Some(next);
        }
        self.attempt = Some(std::rc::Rc::new(NativeMtpAttempt {
            inputs: actual_inputs,
            seed: seed_state,
            start: context.context_tokens.len(),
        }));
        Ok(SpeculativeProposal::seeded(tokens))
    }
    fn capture_boundary(&self) -> anyhow::Result<NativeMtpUndo> {
        Ok(NativeMtpUndo {
            graph: self.head.capture_execution_state()?,
            cache: self.cache.capture()?,
            carry: self.carry.clone(),
            cells: self.cells.as_ref().map(|cells| cells.capture()),
            attempt: self.attempt.clone(),
            alignment: self.alignment.clone(),
        })
    }
    fn restore_boundary(&mut self, undo: NativeMtpUndo) -> anyhow::Result<()> {
        self.head.validate_execution_state(&undo.graph)?;
        self.inner.with_native_decode(|session, _, _| {
            Ok(session.validate_past(undo.cache.snapshot())?)
        })?;
        match (&self.cells, &undo.cells) {
            (Some(cells), Some(saved)) => cells.validate(saved)?,
            (None, None) => {}
            _ => anyhow::bail!(
                "Native MTP undo fixed-cell inventory differs from its actual loaded owner; reload the complete participant"
            ),
        }
        let graph = self.head.restore_execution_state(&undo.graph);
        let tensors = self.inner.restore_tensor_snapshot(undo.cache.snapshot());
        let ownership = if tensors.is_ok() {
            self.cache.restore(undo.cache)
        } else {
            Ok(())
        };
        let cells = match (&mut self.cells, undo.cells) {
            (Some(cells), Some(saved)) => cells.restore(saved),
            _ => Ok(()),
        };
        anyhow::ensure!(
            graph.is_ok() && tensors.is_ok() && ownership.is_ok() && cells.is_ok(),
            "Native MTP prepared proposal rollback failed: graph={graph:?}, tensors={tensors:?}, ownership={ownership:?}, fixed_cells={cells:?}; reload its actual owner"
        );
        self.carry = undo.carry;
        self.attempt = undo.attempt;
        self.alignment = undo.alignment;
        Ok(())
    }
    fn requires_alignment(&self) -> bool {
        self.private_scope == crate::MtpCacheScope::AcceptedPrefix
            || self.lifetime == onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix
    }
    fn close_private(&mut self, history: &[TokenId]) -> anyhow::Result<()> {
        self.inner.rewind(history)?;
        self.cache.finish_reset(self.inner.tensor_snapshot())?;
        if let Some(cells) = &mut self.cells {
            cells.reset()?;
        }
        self.carry = None;
        Ok(())
    }
    fn replay_verified(
        &mut self,
        base: NativeMtpUndo,
        feedback: &verified_inputs::VerifiedMtpInputs<'_>,
        attempt: &NativeMtpAttempt,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            attempt.start == feedback.first_position(),
            "MTP accepted replay starts at another actual input cursor; abort the owning proposal"
        );
        let finish =
            kernel_replay::ReplayKernelFinish::prepare(&self.head, self.lifetime, &self.initial)?;
        let before_kernel = base.graph.clone();
        self.restore_boundary(base)?;
        finish.begin(&self.head, &before_kernel)?;
        let mut carry: Option<std::rc::Rc<managed_forward::ManagedMtpCarry>> = None;
        for (offset, &token) in feedback.inputs().iter().enumerate() {
            let state = carry
                .as_ref()
                .map_or(attempt.seed.as_slice(), |value| value.state());
            let position = attempt
                .start
                .checked_add(offset)
                .context("MTP accepted replay input position overflows")?;
            carry = Some(self.forward_input(token, state, position)?);
        }
        finish.finish(&self.head)?;
        if self.private_scope == crate::MtpCacheScope::ProposalLocal {
            self.close_private(&[])?;
        }
        self.attempt = None;
        Ok(())
    }
    fn restore_failed_proposal(
        &mut self,
        saved: NativeMtpUndo,
        error: anyhow::Error,
    ) -> anyhow::Error {
        match self.restore_boundary(saved) {
            Ok(()) => error.context("Native MTP proposal failed; actual pre-proposal graph, KV, carry and original funding restored"),
            Err(rollback) => {
                let reason = format!("Native MTP proposal failed: {error:#}; restoring its complete actual owner failed: {rollback:#}");
                let poison = self.head.poison_execution_state(reason.clone());
                error.context(format!("{reason}; poison recording={poison:?}; reload this proposer"))
            }
        }
    }
}
impl<E: crate::speculative::TokenEmbedder, L: crate::speculative::LmHead> SpeculativeProposer
    for NativeMtpPhysical<E, L>
{
    fn propose(
        &mut self,
        context: &SpeculativeProposerContext<'_>,
    ) -> anyhow::Result<SpeculativeProposal> {
        let saved = self.capture_boundary()?;
        let local = self.lifetime == onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal;
        let mut result = (|| {
            if local {
                kernel_replay::ReplayKernelFinish::prepare(
                    &self.head,
                    self.lifetime,
                    &self.initial,
                )?
                .begin(&self.head, &saved.graph)?;
            }
            self.propose_managed(context)
        })();
        // All cleanup operations execute, even if the provider/proposal failed.
        let private_close = if self.private_scope == crate::MtpCacheScope::ProposalLocal {
            self.close_private(context.context_tokens)
        } else {
            Ok(())
        };
        let kernel_close = if local && !self.requires_alignment() {
            kernel_replay::ReplayKernelFinish::prepare(&self.head, self.lifetime, &self.initial)
                .and_then(|finish| finish.finish(&self.head))
        } else {
            Ok(())
        };
        if let Err(close) = private_close {
            result = Err(match result {
                Ok(_) => close,
                Err(error) => error.context(format!(
                    "closing MTP proposal-local tensors also failed: {close:#}"
                )),
            });
        }
        if let Err(close) = kernel_close {
            result = Err(match result {
                Ok(_) => close,
                Err(error) => error.context(format!(
                    "restoring MTP proposal-local kernels also failed: {close:#}"
                )),
            });
        }
        result.map_err(|error| self.restore_failed_proposal(saved, error))
    }
    fn accept(
        &mut self,
        _context: &crate::speculative::SpeculativeAcceptContext<'_>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.requires_alignment(),
            "Native MTP accepted alignment requires actual target history/cursor feedback through its prepared proposal guard; acceptance statistics cannot authorize a KV rewind"
        );
        self.attempt = None;
        Ok(())
    }
    fn rewind(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        self.close_private(tokens)?;
        self.attempt = None;
        if self.lifetime == onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal {
            self.head.restore_execution_state(&self.initial)?;
        }
        Ok(())
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
}

/// Engine-held physical owner. Cloning a driver handle shares this same runner
/// and its independently owned Tensor/KV backing.
#[derive(Clone)]
pub(crate) struct NativeScopedMtpProposer(std::rc::Rc<std::cell::RefCell<NativeMtpPhysical>>);
impl NativeScopedMtpProposer {
    #[cfg(test)]
    pub(crate) fn shares_physical_owner(&self, other: &Self) -> bool {
        std::rc::Rc::ptr_eq(&self.0, &other.0)
    }
    pub(crate) fn new(
        inner: MtpProposer<'static, MtpEmbedder, MtpLmHead>,
        head: std::sync::Arc<crate::pipeline::NativeProposerGraph>,
        config: &crate::config::ResolvedMtpConfig,
    ) -> anyhow::Result<Self> {
        let physical = NativeMtpPhysical::new(inner, head, config)?;
        Ok(Self(std::rc::Rc::new(std::cell::RefCell::new(physical))))
    }
}
impl SpeculativeProposer for NativeScopedMtpProposer {
    fn propose(
        &mut self,
        context: &SpeculativeProposerContext<'_>,
    ) -> anyhow::Result<SpeculativeProposal> {
        let mut physical = self.0.try_borrow_mut().context("Native MTP physical owner is already executing a proposal; finish or abort that transaction before another driver uses it")?;
        anyhow::ensure!(
            physical.phase == NativeMtpPhase::Prepared && physical.attempt.is_none(),
            "Native MTP proposal requires its prepared target/cancellation owner and no pending attempt; prepare the actual target or commit/abort the existing proposal before forwarding"
        );
        physical.propose(context)
    }
    fn accept(
        &mut self,
        context: &crate::speculative::SpeculativeAcceptContext<'_>,
    ) -> anyhow::Result<()> {
        self.0.try_borrow_mut().context("Native MTP physical owner is still borrowed during commit; finish its proposal before committing")?.accept(context)
    }
    fn rewind(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        self.0.try_borrow_mut().context("Native MTP physical owner is still borrowed during rewind; abort its proposal before restoring")?.rewind(tokens)
    }
    fn name(&self) -> &str {
        "mtp"
    }
}

#[derive(Clone)]
struct NativeMtpUndo {
    graph: crate::pipeline::NativeGraphExecutionState,
    cache: CacheState,
    cells: Option<fixed_cells::FixedCellState>,
    attempt: Option<std::rc::Rc<NativeMtpAttempt>>,
    alignment: MtpAlignment,
    carry: Option<std::rc::Rc<managed_forward::ManagedMtpCarry>>,
}
#[derive(Clone)]
enum MtpAlignment {
    Cold,
    Aligned {
        input_origin: usize,
        target: std::rc::Rc<target_anchor::MtpTargetAnchor>,
    },
}
impl MtpAlignment {
    fn target(&self) -> Option<std::rc::Rc<target_anchor::MtpTargetAnchor>> {
        match self {
            Self::Cold => None,
            Self::Aligned { target, .. } => Some(target.clone()),
        }
    }
    fn replace_target(
        &mut self,
        target: std::rc::Rc<target_anchor::MtpTargetAnchor>,
    ) -> anyhow::Result<()> {
        let Self::Aligned { input_origin, .. } = self else {
            anyhow::bail!(
                "MTP accepted alignment has no prepared input origin; abort its complete owning proposal"
            );
        };
        *self = Self::Aligned {
            input_origin: *input_origin,
            target,
        };
        Ok(())
    }
}
struct NativeMtpAttempt {
    inputs: crate::ProcessorArray<TokenId>,
    seed: crate::ProcessorArray<f32>,
    start: usize,
}
enum PreparedMtpTarget {
    Closed {
        history: target_anchor::FrozenMtpHistory,
        origin: std::sync::Arc<()>,
        identity: Option<[u8; 32]>,
    },
    Aligned(std::rc::Rc<target_anchor::MtpTargetAnchor>),
}
impl PreparedMtpTarget {
    fn history(&self) -> &target_anchor::FrozenMtpHistory {
        match self {
            Self::Closed { history, .. } => history,
            Self::Aligned(anchor) => anchor.history(),
        }
    }
    fn validate_for_target(&self, target: &mut NativeDecodeSession) -> anyhow::Result<()> {
        match self {
            Self::Closed {
                origin, identity, ..
            } => {
                anyhow::ensure!(
                    std::sync::Arc::ptr_eq(origin, target.physical_output_origin())
                        && *identity == target.state_identity,
                    "Native MTP closed proposal belongs to another actual target/provider; abort this proposal on its original owner"
                );
                Ok(())
            }
            Self::Aligned(anchor) => anchor.validate_for_target(target),
        }
    }
}
/// Owns full private undo across target verification and all early exits.
/// The target-only anchor has no back-reference into this proposer owner.
pub(super) struct NativeMtpProposal {
    inner: Box<PreparedNativeMtpTransaction>,
}
impl NativeMtpProposal {
    pub(super) fn propose_from_target<'a>(
        &mut self,
        target: &'a mut NativeDecodeSession,
        mut context: SpeculativeProposerContext<'a>,
    ) -> anyhow::Result<SpeculativeProposal> {
        self.inner.anchor.validate_for_target(target)?;
        anyhow::ensure!(
            self.inner.anchor.history().values() == context.context_tokens
                && target.current_len() == context.context_tokens.len(),
            "Native MTP seed target has left its prepared materialized context; discard the proposal before forwarding its head"
        );
        context.target_hidden = Some(target.primary_conditioning().context(
            "Native MTP seed is missing from its prepared target owner; execute the declared target hidden output before proposing",
        )?);
        self.inner.owner.propose(&context)
    }

    pub(super) fn set_tokens(&mut self, tokens: crate::TokenIds) {
        self.inner.set_tokens(tokens);
    }
    pub(super) fn tokens(&self) -> &crate::TokenIds {
        self.inner.tokens()
    }
    pub(super) fn abort(self) -> anyhow::Result<()> {
        (*self.inner).abort()
    }
    pub(super) fn commit_verified(
        self,
        cut: super::VerifiedTargetBranch<'_>,
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        (*self.inner).commit_verified(cut, target)
    }
    #[cfg(test)]
    fn commit_test_history(
        self,
        history: &[TokenId],
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let cut = super::VerifiedTargetBranch::from_target(
            target,
            self.inner.anchor.history().values(),
            self.tokens(),
            history,
        )?;
        self.commit_verified(cut, target)
    }
}
struct PreparedNativeMtpTransaction {
    tokens: crate::TokenIds,
    owner: NativeScopedMtpProposer,
    head: std::sync::Arc<crate::pipeline::NativeProposerGraph>,
    undo: Option<NativeMtpUndo>,
    replay_base: NativeMtpUndo,
    anchor: PreparedMtpTarget,
}
impl NativeScopedMtpProposer {
    pub(super) fn prepare_target(
        &self,
        target: &mut NativeDecodeSession,
        history: &[TokenId],
    ) -> anyhow::Result<NativeMtpProposal> {
        anyhow::ensure!(
            history.len() == target.current_len(),
            "Native MTP proposal history differs from the actual prepared target cursor; materialize its pending selected token first"
        );
        let (head, undo, alignment, previous_anchor) = {
            let physical = self.0.try_borrow().context("Native MTP physical owner is executing while preparing target undo; finish or abort its proposal first")?;
            anyhow::ensure!(
                physical.phase == NativeMtpPhase::Quiescent && physical.attempt.is_none(),
                "Native MTP proposal already owns a prepared transaction; commit or abort it before preparing another"
            );
            (
                physical.head.clone(),
                physical.capture_boundary()?,
                physical.requires_alignment(),
                physical.alignment.target(),
            )
        };
        let anchor = if alignment {
            PreparedMtpTarget::Aligned(target_anchor::MtpTargetAnchor::capture(target, history)?)
        } else {
            PreparedMtpTarget::Closed {
                history: target_anchor::FrozenMtpHistory::copy(
                    target.semantic_payload_scope()?,
                    history,
                )?,
                origin: target.physical_output_origin().clone(),
                identity: target.state_identity,
            }
        };
        {
            let mut physical = self.0.try_borrow_mut().context("Native MTP owner is executing while claiming its prepared transaction; finish that operation first")?;
            anyhow::ensure!(
                physical.phase == NativeMtpPhase::Quiescent,
                "Native MTP proposal preparation overlaps another transaction; commit or abort its owner first"
            );
            physical.phase = NativeMtpPhase::Prepared;
        }
        let mut prepared = PreparedNativeMtpTransaction {
            tokens: crate::TokenIds::empty(),
            owner: self.clone(),
            head,
            replay_base: undo.clone(),
            undo: Some(undo),
            anchor,
        };
        if alignment {
            let PreparedMtpTarget::Aligned(current) = &prepared.anchor else {
                anyhow::bail!(
                    "Native MTP alignment preparation lost its typed target anchor; abort the complete proposal"
                );
            };
            let current = current.clone();
            let aligned = if let Some(previous) = previous_anchor {
                let retained_history = current.history().values();
                anyhow::ensure!(
                    retained_history.len() == previous.history().values().len()
                        || previous.state().hidden_state_elements() > 0,
                    "Native MTP catch-up has no retained target conditioning at its replay anchor; restore a complete aligned proposal owner"
                );
                target_replay::replay_prefix(
                    target,
                    &previous,
                    retained_history,
                    retained_history.len(),
                    |target, position, token| {
                        let seed = target.primary_conditioning().context("historical MTP target replay omitted its declared conditioning output; restore the complete target anchor")?;
                        self.0.try_borrow_mut().context("Native MTP owner is executing during catch-up; abort the overlapping proposal")?.catchup_input(token, seed, position)
                    },
                )?
            } else {
                current
            };
            let mut physical = self.0.try_borrow_mut().context("Native MTP owner is borrowed while sealing catch-up; abort the overlapping proposal")?;
            physical.alignment = match &physical.alignment {
                MtpAlignment::Cold => MtpAlignment::Aligned {
                    input_origin: history.len(),
                    target: aligned,
                },
                MtpAlignment::Aligned { input_origin, .. } => MtpAlignment::Aligned {
                    input_origin: *input_origin,
                    target: aligned,
                },
            };
            if physical.private_scope == crate::MtpCacheScope::ProposalLocal {
                physical.close_private(history)?;
            }
            prepared.replay_base = physical.capture_boundary()?;
        }
        Ok(NativeMtpProposal {
            inner: Box::new(prepared),
        })
    }
}
impl PreparedNativeMtpTransaction {
    pub(super) fn set_tokens(&mut self, tokens: crate::TokenIds) {
        self.tokens = tokens;
    }
    pub(super) fn tokens(&self) -> &crate::TokenIds {
        &self.tokens
    }
    fn rollback(&mut self) -> anyhow::Result<()> {
        if self.undo.is_none() {
            return Ok(());
        }
        let result: anyhow::Result<()> = (|| {
            let mut physical = self.owner.0.try_borrow_mut()
                .context("Native MTP actual owner remains borrowed during proposal rollback; reload it before retrying")?;
            let undo = self
                .undo
                .take()
                .context("Native MTP pending undo disappeared during rollback")?;
            physical.restore_boundary(undo)?;
            physical.phase = NativeMtpPhase::Quiescent;
            Ok(())
        })();
        if let Err(error) = &result
            && let Err(poison) = self.head.poison_execution_state(format!(
                "Native MTP prepared proposal rollback failed: {error:#}; reload this owner"
            ))
        {
            return Err(anyhow::anyhow!(
                "Native MTP prepared rollback failed: {error:#}; recording poison also failed: {poison:#}; reload this owner"
            ));
        }
        result
    }
    pub(super) fn abort(mut self) -> anyhow::Result<()> {
        self.rollback()
    }
    pub(super) fn commit_verified(
        mut self,
        cut: super::VerifiedTargetBranch<'_>,
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let result = crate::engine::native_state_boundary("Native MTP accepted prefix", || {
            self.prepare_verified(cut, target)
        });
        if let Err(error) = result {
            return match self.rollback() {
                Ok(()) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "Native MTP rollback also failed: {rollback:#}; restore the complete owner or reload before retrying"
                ))),
            };
        }
        self.undo = None;
        Ok(())
    }

    fn prepare_verified(
        &mut self,
        cut: super::VerifiedTargetBranch<'_>,
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        self.anchor.validate_for_target(target)?;
        let base = self.anchor.history().values();
        let history = cut.history;
        let materialized = target.current_len();
        anyhow::ensure!(
            materialized == cut.materialized.0
                && cut.base.0 == base.len()
                && history.starts_with(base),
            "Native MTP verified branch does not extend its exact prepared target history/cursor; abort this proposal instead of deriving alignment from emitted token counts"
        );
        let attempt = self.owner.0.try_borrow().context("Native MTP owner is executing during accepted commit; finish its head forward first")?
            .attempt.clone().context("Native MTP successful proposal lost its exact actual input/seed trace; abort this participant")?;
        match &self.anchor {
            PreparedMtpTarget::Aligned(anchor) => {
                let feedback = verified_inputs::VerifiedMtpInputs::from_target(
                    anchor,
                    target,
                    &cut,
                    attempt.inputs.as_slice(),
                )?;
                anyhow::ensure!(
                    feedback.inputs().is_empty()
                        || (anchor.state().hidden_state_elements() > 0
                            && !attempt.seed.as_slice().is_empty()),
                    "Native MTP accepted-prefix replay has no retained target conditioning or actual proposal seed; discard the unpublished branch"
                );
                let mut physical = self.owner.0.try_borrow_mut().context("Native MTP physical owner is borrowed during accepted replay; finish its previous operation")?;
                physical.replay_verified(self.replay_base.clone(), &feedback, &attempt)?;
                drop(physical);
                let end = attempt
                    .start
                    .checked_add(feedback.inputs().len())
                    .context("MTP accepted input cursor overflows")?;
                let aligned = if end == materialized {
                    target_anchor::MtpTargetAnchor::capture(target, &history[..end])?
                } else {
                    target_replay::replay_prefix(target, anchor, history, end, |_, _, _| Ok(()))?
                };
                self.owner
                    .0
                    .try_borrow_mut()
                    .context(
                        "Native MTP owner is borrowed while sealing accepted target alignment",
                    )?
                    .alignment
                    .replace_target(aligned)?;
            }
            PreparedMtpTarget::Closed { .. } => {
                let mut physical = self.owner.0.try_borrow_mut().context("Native MTP physical owner is borrowed during closed commit; finish its previous operation")?;
                anyhow::ensure!(
                    !physical.requires_alignment(),
                    "Native MTP alignment policy changed after closed proposal preparation; abort this transaction"
                );
                physical.attempt = None;
            }
        }
        self.owner.0.try_borrow_mut().context("Native MTP owner is executing while completing its committed transaction; finish its head operation first")?.phase = NativeMtpPhase::Quiescent;
        Ok(())
    }
}
impl Drop for PreparedNativeMtpTransaction {
    fn drop(&mut self) {
        if self.undo.is_none() {
            return;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.rollback()));
        if !matches!(result, Ok(Ok(()))) {
            let _ = self.head.poison_execution_state("Native MTP prepared proposal dropped without a successful complete rollback; reload this owner".to_owned());
        }
    }
}
