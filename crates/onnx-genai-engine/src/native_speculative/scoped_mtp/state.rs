//! Complete same-executor MTP boundary. Portable import must rebuild these
//! typed values under the receiving executor, never serialize an executor handle.
use super::*;
use crate::pipeline::{NativeGraphExecutionState, NativeProposerGraph};
use std::rc::Rc;

#[derive(Clone)]
pub(crate) enum NativeMtpState {
    PrivateInitial(NativeGraphExecutionState),
    Complete(FundedRc<Boundary>),
}
pub(crate) struct Boundary {
    pub(super) state: NativeMtpUndo,
    // Complete backing drops before its admission; runner identity is proven
    // by the funded original KV origin rather than a dangling weak control block.
    pub(super) admission: Rc<crate::ProcessorExternalAdmission>,
}
pub(super) fn boundary_bytes() -> anyhow::Result<usize> {
    let header = (2 * std::mem::size_of::<usize>())
        .checked_next_multiple_of(std::mem::align_of::<Boundary>())
        .context("Native MTP boundary owner alignment overflows")?;
    let bytes = std::mem::size_of::<Boundary>()
        .checked_add(header)
        .context("Native MTP boundary envelope overflows")?;
    Ok(bytes)
}
impl NativeMtpState {
    pub(crate) fn private_initial(graph: NativeGraphExecutionState) -> Self {
        Self::PrivateInitial(graph)
    }
    pub(crate) fn graph(&self) -> &NativeGraphExecutionState {
        match self {
            Self::PrivateInitial(graph) => graph,
            Self::Complete(boundary) => &boundary.state.graph,
        }
    }
    pub(crate) fn validate(
        &self,
        head: &NativeProposerGraph,
        owner: &NativeScopedMtpProposer,
    ) -> anyhow::Result<()> {
        let physical = owner.0.try_borrow().context(
            "Native MTP retained validation overlaps an executing driver; finish or abort it first",
        )?;
        anyhow::ensure!(
            physical.phase == NativeMtpPhase::Quiescent,
            "Native MTP retained restore overlaps a prepared proposal; commit or abort its cancellation owner first"
        );
        head.validate_execution_state(self.graph())?;
        if let Self::Complete(boundary) = self {
            physical.validate_boundary(&boundary.state)?;
        }
        Ok(())
    }
    pub(crate) fn restore(
        &self,
        head: &NativeProposerGraph,
        owner: &NativeScopedMtpProposer,
    ) -> anyhow::Result<()> {
        self.validate(head, owner)?;
        let mut physical = owner.0.try_borrow_mut().context("Native MTP retained restore overlaps its executing driver; finish or abort that operation first")?;
        let state = match self {
            Self::Complete(boundary) => boundary.state.clone(),
            Self::PrivateInitial(graph) => physical.initial_boundary(graph.clone()),
        };
        physical.restore_boundary(state)
    }
    pub(crate) fn validate_history(&self, history: &[TokenId]) -> anyhow::Result<()> {
        if let Self::Complete(boundary) = self {
            if let Some(anchor) = boundary.state.alignment.target() {
                anyhow::ensure!(
                    history.starts_with(anchor.history().values()),
                    "Native MTP retained target anchor differs from logical history; restore the original complete target/proposer pair"
                );
            }
            // Published checkpoints are quiescent. A live proposal guard owns
            // rollback; serializing it would omit the caller's cancellation edge.
            anyhow::ensure!(
                boundary.state.attempt.is_none(),
                "Native MTP checkpoint overlaps an uncommitted proposal; commit or abort its driver before capturing a durable session"
            );
        }
        Ok(())
    }
    pub(crate) fn bytes(&self) -> anyhow::Result<u64> {
        let mut bytes = self.graph().bytes()?;
        if let Self::Complete(boundary) = self {
            let state = &boundary.state;
            for charge in [
                boundary.admission.bytes(),
                state.cache.retained_bytes()?,
                state
                    .carry
                    .as_ref()
                    .map_or(Ok(0), |carry| carry.retained_bytes())?,
                state
                    .cells
                    .as_ref()
                    .map_or(Ok(0), |cells| cells.retained_bytes())?,
                state
                    .alignment
                    .target()
                    .as_ref()
                    .map_or(Ok(0), |anchor| anchor.retained_bytes())?,
            ] {
                bytes = bytes
                    .checked_add(charge)
                    .context("Native MTP complete retained charge overflows")?;
            }
        }
        Ok(bytes)
    }
}
impl NativeScopedMtpProposer {
    pub(crate) fn capture_state(&self) -> anyhow::Result<NativeMtpState> {
        let physical = self.0.try_borrow().context("Native MTP checkpoint overlaps its executing driver; finish or abort that transaction first")?;
        anyhow::ensure!(
            physical.phase == NativeMtpPhase::Quiescent && physical.attempt.is_none(),
            "Native MTP checkpoint cannot publish a pending proposal; commit or abort its actual driver first"
        );
        // The exact declared initial private backing is reconstructible; the
        // current kernel capsule remains independently retained by the graph.
        if physical.cache.is_initial()
            && physical
                .cells
                .as_ref()
                .is_none_or(|cells| cells.is_initial())
            && physical.carry.is_none()
            && matches!(physical.alignment, MtpAlignment::Cold)
        {
            return Ok(NativeMtpState::PrivateInitial(
                physical.head.capture_execution_state()?,
            ));
        }
        let bytes = boundary_bytes()?;
        let admission = physical.cache.scope().reserve_external(u64::try_from(bytes)?, crate::ProcessorAllocationRole::SemanticState)
            .context("admit complete Native MTP checkpoint owner before capturing graph/KV/fixed cells/carry/alignment")?;
        let state = physical.capture_boundary()?;
        Ok(NativeMtpState::Complete({
            let owner_credit = Rc::new(admission);
            FundedRc::new(
                owner_credit.clone(),
                Boundary {
                    state,
                    admission: owner_credit,
                },
            )?
        }))
    }
}
impl<E: crate::speculative::TokenEmbedder, L: crate::speculative::LmHead> NativeMtpPhysical<E, L> {
    fn initial_boundary(&self, graph: NativeGraphExecutionState) -> NativeMtpUndo {
        NativeMtpUndo {
            graph,
            cache: self.cache.initial(),
            cells: self.cells.as_ref().map(|cells| cells.initial()),
            carry: None,
            attempt: None,
            alignment: MtpAlignment::Cold,
        }
    }
    pub(super) fn validate_boundary(&self, state: &NativeMtpUndo) -> anyhow::Result<()> {
        self.head.validate_execution_state(&state.graph)?;
        self.inner
            .with_native_decode_ref(|session| Ok(session.validate_past(state.cache.snapshot())?))?;
        match (&self.cells, &state.cells) {
            (Some(cells), Some(saved)) => cells.validate(saved)?,
            (None, None) => {}
            _ => anyhow::bail!(
                "Native MTP checkpoint fixed-cell inventory differs from its actual loaded participant; restore the complete original owner"
            ),
        }
        Ok(())
    }
}
