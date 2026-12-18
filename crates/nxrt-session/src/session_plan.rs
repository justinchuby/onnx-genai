use crate::executor::{
    Executor, caller_sized_kv_tail_shapes, scoped_device_binding_error, scoped_host_graph_error,
};
use crate::hetero::HeterogeneousExecutor;
use crate::{
    DeviceBindingOutputs, DeviceGraphCaptureResult, DeviceIoBinding, HostTensorRef, Result,
    SessionError, SessionOutput, Tensor,
};

pub(crate) enum SessionPlan {
    Selected(Executor),
    Mixed {
        // The empty Host executor provides Host-side bookkeeping only.
        scaffold: Executor,
        execution: Box<HeterogeneousExecutor>,
    },
}

impl SessionPlan {
    // Shared bookkeeping only on the mixed path. Operations that would enter
    // selected execution must dispatch through the plan or check its variant.
    pub(crate) fn core(&self) -> &Executor {
        match self {
            Self::Selected(exec) | Self::Mixed { scaffold: exec, .. } => exec,
        }
    }

    pub(crate) fn core_mut(&mut self) -> &mut Executor {
        match self {
            Self::Selected(exec) | Self::Mixed { scaffold: exec, .. } => exec,
        }
    }

    pub(crate) fn is_mixed(&self) -> bool {
        matches!(self, Self::Mixed { .. })
    }

    pub(crate) fn into_selected(self, error: impl FnOnce() -> SessionError) -> Result<Executor> {
        match self {
            Self::Selected(exec) => Ok(exec),
            Self::Mixed { .. } => Err(error()),
        }
    }

    pub(crate) fn into_control_flow_child(self) -> Result<Executor> {
        self.into_selected(|| crate::executor::child_workspace_provider_error().into())
    }

    pub(crate) fn require_selected(&self, error: impl FnOnce() -> SessionError) -> Result<()> {
        if self.is_mixed() {
            Err(error())
        } else {
            Ok(())
        }
    }

    pub(crate) fn require_persistent(&self, operation: &str) -> Result<()> {
        self.require_selected(|| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "{operation} requires persistent external state or device-graph capture, which the \
                 first heterogeneous execution slice deliberately rejects before execution"
            ),
        })
    }

    pub(crate) fn graph(&self) -> &nxrt_ir::Graph {
        match self {
            Self::Selected(exec) => exec.graph(),
            Self::Mixed { execution, .. } => execution.graph(),
        }
    }

    pub(crate) fn pin_fixed_capacity_kv_capture_symbols(&mut self) -> usize {
        match self {
            Self::Selected(exec) => exec.pin_fixed_capacity_kv_capture_symbols(),
            // Mixed plans are static and deliberately do not capture.
            Self::Mixed { .. } => 0,
        }
    }

    pub(crate) fn heterogeneous_placement_report(&self) -> Option<&str> {
        match self {
            Self::Selected(_) => None,
            Self::Mixed { execution, .. } => Some(execution.placement_report()),
        }
    }

    pub(crate) fn device_id(&self) -> nxrt_ir::DeviceId {
        match self {
            Self::Selected(exec) => exec.device_id(),
            Self::Mixed { execution, .. } => execution.primary_device(),
        }
    }

    pub(crate) fn set_trace_context(&mut self, trace: nxrt_tracer::TraceContext) {
        if let Self::Mixed { execution, .. } = self {
            execution.set_trace_context(trace.clone());
        }
        self.core_mut().set_trace_context(trace);
    }

    pub(crate) fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        match self {
            Self::Selected(exec) => Ok(exec.run(inputs)?),
            Self::Mixed { execution, .. } => execution.run(inputs),
        }
    }

    pub(crate) fn run_outputs(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<SessionOutput>> {
        match self {
            Self::Selected(exec) => Ok(exec.run_outputs(inputs)?),
            Self::Mixed { execution, .. } => execution
                .run(inputs)
                .map(|outputs| outputs.into_iter().map(SessionOutput::Tensor).collect()),
        }
    }

    pub(crate) fn run_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.require_selected(|| SessionError::UnsupportedModel {
            reason: "run_host_inputs cannot lend host input views to a heterogeneous plan; use run with owned Tensor inputs or build a single-provider session".into(),
        })?;
        Ok(self.core_mut().run_host_inputs(inputs)?)
    }

    pub(crate) fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.require_selected(|| scoped_host_graph_error().into())?;
        Ok(self.core_mut().run_scoped_host_inputs(inputs)?)
    }

    pub(crate) fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.require_persistent("execution with persistent device bindings/state")?;
        Ok(self.core_mut().run_with_device_bindings(inputs, bindings)?)
    }

    pub(crate) fn require_scoped_device_bindings(&self) -> Result<()> {
        self.require_selected(|| scoped_device_binding_error().into())
    }

    pub(crate) fn run_scoped_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.require_scoped_device_bindings()?;
        Ok(self
            .core_mut()
            .run_scoped_host_inputs_with_device_bindings(inputs, bindings)?)
    }

    pub(crate) fn run_with_caller_sized_kv_tails(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
        require_retained: bool,
    ) -> Result<DeviceBindingOutputs> {
        match self {
            Self::Selected(exec) => Ok(exec.run_with_caller_sized_kv_tails(
                inputs,
                bindings,
                pairs,
                positions,
                require_retained,
            )?),
            Self::Mixed { execution, .. } => {
                caller_sized_kv_tail_shapes(
                    execution.graph(),
                    None,
                    inputs,
                    bindings,
                    pairs,
                    positions,
                    require_retained,
                )?;
                Err(scoped_device_binding_error().into())
            }
        }
    }

    pub(crate) fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.require_persistent("mixed-provider device-graph capture")?;
        Ok(self
            .core_mut()
            .try_capture_with_device_bindings(inputs, bindings)?)
    }

    pub(crate) fn replay_device_graph(&mut self, bindings: &mut [DeviceIoBinding]) -> Result<bool> {
        self.require_persistent("mixed-provider device-graph replay")?;
        Ok(self.core_mut().replay_device_graph(bindings)?)
    }

    pub(crate) fn reset_device_graph(&mut self) -> Result<bool> {
        self.require_persistent("mixed-provider device-graph reset")?;
        Ok(self.core_mut().reset_device_graph()?)
    }
}

#[cfg(test)]
impl std::ops::Deref for SessionPlan {
    type Target = Executor;

    fn deref(&self) -> &Self::Target {
        let Self::Selected(exec) = self else {
            panic!("test must inspect mixed execution through the session plan");
        };
        exec
    }
}

#[cfg(test)]
impl std::ops::DerefMut for SessionPlan {
    fn deref_mut(&mut self) -> &mut Self::Target {
        let Self::Selected(exec) = self else {
            panic!("test must inspect mixed execution through the session plan");
        };
        exec
    }
}
