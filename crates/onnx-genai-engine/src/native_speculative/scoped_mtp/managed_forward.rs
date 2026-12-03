use super::cache_owner::CacheOwner;
use super::funded_owner::FundedRc;
use crate::speculative::{LmHead, TokenEmbedder, argmax};
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
    TokenId,
};
use anyhow::Context;
use onnx_genai_ort::MtpDecodeSession;
use std::{mem::size_of, rc::Rc};

pub(super) struct MtpInputPosition(pub(super) usize);
pub(super) struct MtpForwardRequest<'a, E, L> {
    pub(super) embedder: &'a E,
    pub(super) lm_head: &'a L,
    pub(super) token: TokenId,
    pub(super) state: &'a [f32],
    pub(super) position: MtpInputPosition,
}
/// Immutable copied carry/logits retain their own actual payload/header
/// admissions. They never borrow the next executor run's mutable output view.
pub(super) struct ManagedMtpCarry {
    pub(super) state: crate::native_file_publication::NativeFilePayload<ProcessorArray<f32>>,
    pub(super) logits: crate::native_file_publication::NativeFilePayload<ProcessorArray<f32>>,
    pub(super) prediction: TokenId,
    pub(super) _header: Rc<ProcessorExternalAdmission>,
}
impl ManagedMtpCarry {
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        let values = self
            .state
            .len()
            .checked_add(self.logits.len())
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .context("Native MTP carry byte count overflows")?;
        self._header
            .bytes()
            .checked_add(u64::try_from(values)?)
            .context("Native MTP carry charge overflows")
    }
    pub(super) fn state(&self) -> &[f32] {
        self.state.as_slice()
    }
    pub(super) fn prediction(&self) -> TokenId {
        // The selected token is tied to this same immutable logits owner.
        debug_assert!((self.prediction as usize) < self.logits.len());
        self.prediction
    }
}

/// Caller must retain complete target/private/kernel undo until verification
/// and accepted replay are committed. An error here does not publish a new
/// boundary; the outer transaction restores every participant or poisons it.
pub(super) fn forward<E: TokenEmbedder, L: LmHead>(
    scope: &ProcessorAllocationScope,
    session: &mut MtpDecodeSession<'_>,
    owner: &mut CacheOwner,
    mut cells: Option<&mut super::fixed_cells::FixedCells>,
    request: MtpForwardRequest<'_, E, L>,
) -> anyhow::Result<FundedRc<ManagedMtpCarry>> {
    let actual = session.snapshot_past();
    let funded = owner.capture()?;
    anyhow::ensure!(
        actual.shares_runner_origin(funded.snapshot())
            && actual.shares_cache_storage(funded.snapshot()),
        "Native MTP physical cache differs from its original funded owner before forward; restore the complete owning capsule before retrying"
    );
    anyhow::ensure!(
        scope.same_scope(owner.scope()),
        "Native MTP forward must use its actual bound cache scope; preserve the owning Engine/process authority rather than substituting a fresh grant"
    );
    if let Some(cells) = cells.as_ref() {
        anyhow::ensure!(
            cells.same_scope(scope),
            "Native MTP fixed-cell participant has another allocation scope; preserve its original Engine/process owner"
        );
    }
    let _cell_bindings = scope.reserve_external(
        cells
            .as_ref()
            .map_or(Ok(0), |cells| cells.binding_bytes())?,
        ProcessorAllocationRole::Scratch,
    )?;
    let cell_inputs = cells
        .as_ref()
        .map(|cells| cells.inputs())
        .transpose()?
        .unwrap_or_default();
    anyhow::ensure!(
        u64::try_from(
            cell_inputs
                .capacity()
                .checked_mul(size_of::<(&str, &onnx_genai_ort::Value)>())
                .context("MTP fixed-cell input binding capacity overflows")?
        )? <= _cell_bindings.bytes(),
        "MTP fixed-cell input binding capacity exceeds its actual admission"
    );
    let mut pending_cells = cells
        .as_ref()
        .map(|cells| cells.prepare_next())
        .transpose()?;
    let state_len = session
        .signature()
        .hidden_size
        .checked_mul(session.hc_mult())
        .context("Native MTP declared carry geometry overflows")?;
    anyhow::ensure!(
        request.state.len() == state_len,
        "Native MTP carry has {} elements but the actual head requires {state_len}; restore the declared complete conditioning participant",
        request.state.len()
    );
    anyhow::ensure!(
        request.embedder.hidden_size() == session.signature().hidden_size
            && request.lm_head.vocab_size() > 0,
        "Native MTP embedding/head geometry differs from its loaded declaration; reload matching immutable target initializers"
    );
    let position = i64::try_from(request.position.0).context(
        "Native MTP actual input position exceeds i64; shorten the materialized history",
    )?;
    let observation_len = request
        .position
        .0
        .checked_add(1)
        .context("Native MTP actual forward position overflows")?;
    let header_bytes = size_of::<ManagedMtpCarry>()
        .checked_add(2 * size_of::<usize>())
        .context("Native MTP carry/logits owner header overflows")?;
    let header = scope
        .reserve_external(
            u64::try_from(header_bytes)?,
            ProcessorAllocationRole::SemanticState,
        )
        .context(
            "admit fresh MTP carry/logits wrapper before head mutation; release Host headroom",
        )?;
    let next_map = owner.prepare_map()?;
    // Re-evaluate at every real forward. A single bound measured before a
    // growing proposal would under-admit later attention-mask/position work.
    let _workspace = scope
        .reserve_external(
            session.host_workspace_bytes(1)?,
            ProcessorAllocationRole::Scratch,
        )
        .context("admit actual MTP forward host workspace before executing this input")?;
    let mut embedding = scope.allocate::<f32>(
        request.embedder.hidden_size(),
        ProcessorAllocationRole::Scratch,
    )?;
    let mut state = scope.allocate::<f32>(state_len, ProcessorAllocationRole::SemanticState)?;
    let mut logits = scope.allocate::<f32>(
        request.lm_head.vocab_size(),
        ProcessorAllocationRole::SemanticState,
    )?;
    request
        .embedder
        .embed(request.token, embedding.as_mut_slice())?;
    let observation = crate::execution_metrics::ForwardObservation::new(
        crate::execution_metrics::ExecutedTokens(1),
        crate::execution_metrics::SequenceLength(observation_len),
        crate::execution_metrics::ForwardRows(1),
    );
    let result = session
        .step_with_recurrence(embedding.as_slice(), request.state, position, &cell_inputs, |name, value| {
            if let Some(pending) = &mut pending_cells {
                pending.capture_output(name, value).map_err(|error| onnx_genai_ort::OrtError::BackendExecution {
                    backend: "Native",
                    operation: format!("capture actual MTP fixed-cell output '{name}'; restore complete prepared undo on failure"),
                    source: error.into_boxed_dyn_error(),
                })?;
            }
            Ok(())
        })
        .inspect_err(|_| crate::execution_metrics::uncovered_operation());
    if result.is_ok() {
        observation.completed();
    }
    let adoption = owner.adopt(next_map, session.snapshot_past());
    let output = match (result, adoption) {
        (Ok(output), Ok(())) => output,
        (Err(primary), Ok(())) => return Err(primary).context("Native MTP actual head forward failed; restore complete prepared undo"),
        (Ok(_), Err(admission)) => return Err(admission).context("Native MTP output ownership failed after actual forward; restore complete prepared undo"),
        (Err(primary), Err(admission)) => return Err(primary).context(format!("Native MTP forward failed and retaining its actual cache owner also failed: {admission:#}; restore every prepared participant")),
    };
    request
        .lm_head
        .logits(&output.hidden, logits.as_mut_slice())?;
    let prediction = TokenId::try_from(
        argmax(logits.as_slice()).context("Native MTP LM head produced no selectable token")?,
    )
    .context("Native MTP selected ID exceeds its token-id representation")?;
    state.as_mut_slice().copy_from_slice(&output.state);
    drop(cell_inputs);
    let next_cells = pending_cells.map(|pending| pending.finish()).transpose()?;
    if let (Some(cells), Some(next)) = (cells.as_mut(), next_cells) {
        cells.install(next)?;
    }
    Ok({
        let owner_credit = Rc::new(header);
        FundedRc::new(
            owner_credit.clone(),
            ManagedMtpCarry {
                state: crate::native_file_publication::NativeFilePayload::new(state, None),
                logits: crate::native_file_publication::NativeFilePayload::new(logits, None),
                prediction,
                _header: owner_credit,
            },
        )?
    })
}
