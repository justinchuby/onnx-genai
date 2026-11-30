//! Separate persistent and Compute-scoped provider loans for serial kernels.

use onnx_runtime_ep_api::kernel::WorkspaceView;
use onnx_runtime_ep_api::provider::WorkspaceAllocation;
use onnx_runtime_ep_api::tensor::DevicePtrMut;
use onnx_runtime_memory_api::MemoryRole;

use crate::ep::EpHandle;

/// Registration proof for ordered workspace use. Constructed only at the unsafe
/// factory registration boundary, not inferred from a device or stream pointer.
#[derive(Clone)]
pub(crate) struct OrderedWorkspace {
    execution: crate::factory::WorkspaceExecution,
    preflight: Option<crate::factory::WorkspaceExecutionGuard>,
}

impl OrderedWorkspace {
    /// All uses, including error paths and helper streams, must be ordered before
    /// the next borrow. Replacement/release must settle work on this provider.
    pub(crate) unsafe fn new(
        execution: crate::factory::WorkspaceExecution,
        preflight: Option<crate::factory::WorkspaceExecutionGuard>,
    ) -> Self {
        Self {
            execution,
            preflight,
        }
    }
}

pub(crate) struct WorkspaceLane {
    backing: Option<WorkspaceAllocation>,
    step_backing: Option<WorkspaceAllocation>,
    step_enabled: bool,
    failure: Option<String>,
    ordering: Option<OrderedWorkspace>,
    // Must outlive allocation retirement, including error and unwind paths.
    provider: Option<EpHandle>,
}

impl WorkspaceLane {
    pub(crate) fn new(provider: Option<EpHandle>, ordering: Option<OrderedWorkspace>) -> Self {
        Self {
            backing: None,
            step_backing: None,
            step_enabled: false,
            failure: None,
            ordering,
            provider,
        }
    }

    pub(crate) fn retire(&mut self, reason: &str) {
        if self.failure.is_none() {
            self.failure = Some(reason.to_owned());
        }
    }

    pub(crate) fn begin_compute(&self) -> Result<(), String> {
        self.check_active()?;
        if let Some(guard) = self
            .ordering
            .as_ref()
            .and_then(|proof| proof.preflight.as_ref())
        {
            guard().map_err(|error| {
                format!("workspace execution domain rejected submission: {error}")
            })?;
        }
        Ok(())
    }

    pub(crate) fn check_active(&self) -> Result<(), String> {
        if let Some(error) = &self.failure {
            return Err(format!(
                "workspace lane is retired after an earlier failure: {error}; recreate the session"
            ));
        }
        Ok(())
    }

    /// The caller holds this guard until every kernel/helper has returned.
    pub(crate) fn compute_scope(&mut self, host_accessible: bool) -> ComputeWorkspace<'_> {
        self.step_enabled = host_accessible
            && self.ordering.as_ref().is_some_and(|proof| {
                proof.execution == crate::factory::WorkspaceExecution::SynchronousHost
            });
        ComputeWorkspace { lane: self }
    }

    pub(crate) fn serves_step(&self) -> bool {
        self.step_enabled
    }

    /// The caller holds this lane exclusively through the entire kernel use.
    pub(crate) fn borrow(
        &mut self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
    ) -> Result<WorkspaceView, String> {
        self.borrow_for(capacity, alignment, false)
    }

    pub(crate) fn borrow_step(
        &mut self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
    ) -> Result<WorkspaceView, String> {
        if !self.step_enabled {
            return Err("step workspace requires an active synchronous host Compute scope; register completion and host placement before borrowing".into());
        }
        self.borrow_for(capacity, alignment, true)
    }

    fn borrow_for(
        &mut self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        step_scoped: bool,
    ) -> Result<WorkspaceView, String> {
        self.check_active()?;
        let bytes = usize::try_from(capacity.minimum()).map_err(|_| {
            format!(
                "workspace minimum {} exceeds addressable capacity; reduce workspace dimensions",
                capacity.minimum()
            )
        })?;
        if capacity.is_empty() || !alignment.is_power_of_two() {
            return Err(format!(
                "invalid workspace request: {bytes} bytes, alignment {alignment}; request nonempty capacity bounds with power-of-two alignment"
            ));
        }
        if self.ordering.is_none() {
            return Err("workspace requires registered execution ordering; register synchronous completion or a single ordered execution domain covering all kernel/helper-stream uses".into());
        }
        let provider = self.provider.as_ref().ok_or_else(|| "workspace has no originating provider; compile through an EP before creating compute state".to_string())?;
        let slot = if step_scoped {
            &mut self.step_backing
        } else {
            &mut self.backing
        };
        let fits = slot
            .as_ref()
            .is_some_and(|backing| backing.len() >= bytes && backing.alignment() >= alignment);
        if !fits {
            // The provider borrows the slot for preflight and consumes its
            // owner only when retirement actually begins.
            let capacity = capacity.retaining_peak(slot.as_ref().map_or(0, |old| old.len() as u64));
            let alignment = slot
                .as_ref()
                .map_or(alignment, |old| old.alignment().max(alignment));
            let result = provider.with(|ep| {
                if step_scoped && !ep.device_id().is_host_accessible() {
                    return Err(onnx_runtime_ep_api::EpError::KernelFailed(format!("synchronous host step workspace provider '{}' runs on {:?}; correct provider placement or register ordered device execution", ep.name(), ep.device_id())));
                }
                let backing = ep.replace_workspace(slot, capacity, alignment, MemoryRole::Workspace { step_scoped })?;
                if (step_scoped && !backing.device().is_host_accessible()) || (backing.len() as u64) < capacity.minimum() || backing.alignment() < alignment || !backing.alignment().is_power_of_two()
                    || !(backing.as_ptr() as usize).is_multiple_of(alignment)
                    || backing.device() != ep.device_id()
                {
                    let detail = format!("provider '{}' returned invalid workspace: requested {bytes} bytes aligned to {alignment} on {:?}, received {} bytes aligned to {} on {:?}", ep.name(), ep.device_id(), backing.len(), backing.alignment(), backing.device());
                    let release = ep.deallocate_workspace(backing);
                    return Err(onnx_runtime_ep_api::EpError::KernelFailed(format!("{detail}; release outcome: {release:?}; fix the provider workspace allocator")));
                }
                Ok(backing)
            });
            match result {
                Ok(backing) => *slot = Some(backing),
                Err(error) => {
                    let error = format!(
                        "workspace replacement ({bytes} bytes, alignment {alignment}) failed: {error}"
                    );
                    self.failure = Some(error.clone());
                    return Err(error);
                }
            }
        }
        let backing = slot
            .as_mut()
            .expect("successful replacement installs backing");
        Ok(WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr()),
            // The exclusive loan covers the complete retained allocation.
            // Kernels may use spare capacity without another resource request.
            backing.len(),
        ))
    }
}

impl Drop for WorkspaceLane {
    fn drop(&mut self) {
        if let Some(backing) = self.backing.take() {
            // A backed lane necessarily retained its originating provider.
            let provider = self
                .provider
                .as_ref()
                .expect("workspace backing requires a provider");
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                provider.with(|ep| ep.deallocate_workspace(backing))
            }));
            match result {
                Ok(Ok(())) => {}
                Ok(Err(error)) => eprintln!(
                    "nxrt ep plugin: persistent workspace release failed: {error}; inspect provider settlement/quarantine diagnostics; no refund is assumed"
                ),
                Err(_) => eprintln!(
                    "nxrt ep plugin: persistent workspace release panicked; inspect provider ownership and quarantine diagnostics; no retry or refund is assumed"
                ),
            }
        }
    }
}

/// One Compute loan; Drop also returns step backing on early error/unwind.
pub(crate) struct ComputeWorkspace<'a> {
    lane: &'a mut WorkspaceLane,
}
impl std::ops::Deref for ComputeWorkspace<'_> {
    type Target = WorkspaceLane;
    fn deref(&self) -> &Self::Target {
        self.lane
    }
}
impl std::ops::DerefMut for ComputeWorkspace<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.lane
    }
}
impl ComputeWorkspace<'_> {
    pub(crate) fn finish(&mut self) -> Result<(), String> {
        self.lane.step_enabled = false;
        if let Some(backing) = self.lane.step_backing.take() {
            let provider = self
                .lane
                .provider
                .as_ref()
                .expect("step backing requires provider");
            let returned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                provider.with(|ep| ep.deallocate_workspace(backing))
            }));
            let error = match returned {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(error)) => format!("Compute step workspace return failed: {error}; inspect provider settlement/quarantine diagnostics; no refund is assumed"),
                Err(_) => "Compute step workspace return panicked; recreate the session and inspect provider settlement/quarantine diagnostics; no retry or refund is assumed".to_owned(),
            };
            self.lane.retire(&error);
            return Err(error);
        }
        Ok(())
    }
}
impl Drop for ComputeWorkspace<'_> {
    fn drop(&mut self) {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.finish())) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => eprintln!("nxrt ep plugin: {error}"),
            Err(_) => {
                self.lane.retire("step workspace release panicked; recreate the session and inspect provider quarantine diagnostics");
                eprintln!(
                    "nxrt ep plugin: step workspace release panicked; no retry or refund is assumed"
                );
            }
        }
    }
}
