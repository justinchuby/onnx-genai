//! Thread-local state participant for an explicitly selected plugin partition.

use std::{collections::BTreeMap, path::Path, sync::Arc};

use anyhow::{Context, ensure};
use onnx_runtime_ep_api::abi::{PluginDeviceInput, PluginDeviceTensor};
use onnx_runtime_session::{DevicePreference, InferenceSession, PluginExecutionProvider};

use crate::{
    TrustedDevicePlugin,
    pipeline::{TurnAbortReason, TurnTransaction, TurnTransactionId, TurnTransactionOutcome},
};

/// The owning worker's state for one complete, fixed-shape recurrent partition.
///
/// Every output must be declared as a successor of exactly one input. Other
/// inputs are supplied by the caller each turn. The Device owners are
/// thread-local; neither this state nor a staged turn can move to another worker.
pub struct NativeResidentPluginState {
    session: InferenceSession,
    provider: Arc<PluginExecutionProvider>,
    output_for_input: Vec<Option<usize>>,
    committed: Option<Vec<PluginDeviceTensor>>,
}

impl NativeResidentPluginState {
    /// Load a trusted partition and resolve explicit `(input, successor_output)`
    /// names. This is separate from the ordinary decoder dispatch path.
    pub fn load(
        model: &Path,
        plugin: &TrustedDevicePlugin,
        recurrent_ports: &[(&str, &str)],
    ) -> anyhow::Result<Self> {
        let cpu = Arc::new(
            onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                Default::default(),
            )?,
        );
        let provider = Arc::new(plugin.execution_provider(cpu)?);
        let session = InferenceSession::builder()
            .model(model)
            .device(DevicePreference::Cpu)
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("load trusted resident partition '{}'", model.display()))?;
        ensure!(
            !recurrent_ports.is_empty() && recurrent_ports.len() == session.outputs().len(),
            "resident partition requires exactly one declared recurrent input for every output"
        );
        let mut output_for_input = vec![None; session.inputs().len()];
        let mut claimed_outputs = vec![false; session.outputs().len()];
        for &(input, output) in recurrent_ports {
            let i = session
                .inputs()
                .iter()
                .position(|port| port.name == input)
                .with_context(|| format!("recurrent input '{input}' is not a partition input"))?;
            let o = session
                .outputs()
                .iter()
                .position(|port| port.name == output)
                .with_context(|| {
                    format!("recurrent successor '{output}' is not a partition output")
                })?;
            ensure!(
                output_for_input[i].is_none() && !claimed_outputs[o],
                "recurrent ports '{input}' and '{output}' must each be declared only once"
            );
            let (source, successor) = (&session.inputs()[i], &session.outputs()[o]);
            ensure!(
                source.dtype == successor.dtype && source.shape == successor.shape,
                "recurrent successor '{output}' must match input '{input}' in shape and dtype"
            );
            output_for_input[i] = Some(o);
            claimed_outputs[o] = true;
        }
        Ok(Self {
            session,
            provider,
            output_for_input,
            committed: None,
        })
    }

    /// Stage one fenced successor set. The first turn needs Host seeds for
    /// recurrent inputs; later turns borrow their last committed owners.
    pub fn stage(
        &mut self,
        id: TurnTransactionId,
        mut host_inputs: BTreeMap<&str, &[u8]>,
    ) -> anyhow::Result<NativeResidentPluginTurn<'_>> {
        let mut inputs = Vec::with_capacity(self.session.inputs().len());
        for (port, output) in self.session.inputs().iter().zip(&self.output_for_input) {
            let input = match (self.committed.as_ref(), *output) {
                (Some(owners), Some(output)) => PluginDeviceInput::Resident(&owners[output]),
                _ => PluginDeviceInput::Host(host_inputs.remove(port.name.as_str()).with_context(
                    || {
                        format!(
                            "supply Host bytes for resident partition input '{}'",
                            port.name
                        )
                    },
                )?),
            };
            inputs.push(input);
        }
        ensure!(
            host_inputs.is_empty(),
            "unexpected Host inputs {:?}; supply only nonresident partition inputs",
            host_inputs.keys().collect::<Vec<_>>()
        );
        let mut turn = TurnTransaction::admit_runtime_participant(id);
        let pending = match self.provider.run_resident_partition(&self.session, inputs) {
            Ok(outputs) => outputs,
            Err(error) => {
                turn.abort(TurnAbortReason::ExecutionFailure)?;
                return Err(error).context("stage resident partition successor state");
            }
        };
        Ok(NativeResidentPluginTurn {
            committed: &mut self.committed,
            pending,
            turn,
        })
    }
}

/// A provisional invocation. Dropping it discards the successors without
/// changing the committed bindings.
#[must_use]
pub struct NativeResidentPluginTurn<'a> {
    committed: &'a mut Option<Vec<PluginDeviceTensor>>,
    pending: Vec<PluginDeviceTensor>,
    turn: TurnTransaction,
}

impl NativeResidentPluginTurn<'_> {
    /// Publish all successor owners as one write set.
    pub fn commit(mut self) -> anyhow::Result<TurnTransactionOutcome> {
        let outcome = self.turn.commit_runtime_participant()?;
        *self.committed = Some(self.pending);
        Ok(outcome)
    }

    /// Discard successors and leave the previous bindings in place.
    pub fn abort(mut self, reason: TurnAbortReason) -> anyhow::Result<TurnTransactionOutcome> {
        Ok(self.turn.abort(reason)?)
    }
}
