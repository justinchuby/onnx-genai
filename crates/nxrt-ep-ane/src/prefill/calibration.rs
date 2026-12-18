//! Compare complete, synchronous projection dispatches on live rows. Each
//! row is computed exactly once. An exclusive kernel owns its workspace plan
//! from refinement through execution, so no routing change is possible mid-row.
use super::*;
use std::{cell::Cell, time::Instant};

const SAMPLES: usize = 5;

#[derive(Debug, Clone, Copy)]
pub struct ProjectionDecision {
    pub node: nxrt_ir::NodeId,
    pub host_ns: u64,
    pub device_ns: u64,
    pub device_selected: bool,
}

#[derive(Default, Copy, Clone)]
struct Trial {
    completed: usize,
    ns: [[u64; SAMPLES]; 2],
    device_selected: Option<bool>,
}
impl Trial {
    fn device(self) -> bool {
        self.device_selected
            .unwrap_or(self.completed.is_multiple_of(2))
    }

    fn observe(&mut self, ns: u64, node: nxrt_ir::NodeId) -> Option<ProjectionDecision> {
        if self.device_selected.is_some() {
            return None;
        }
        // Skip one cold call per lane. Compare medians to reject scheduling
        // spikes and prefer the host if the advantage is below five percent.
        let pair = self.completed / 2;
        if pair > 0 {
            self.ns[self.completed % 2][pair - 1] = ns;
        }
        self.completed += 1;
        if self.completed != (SAMPLES + 1) * 2 {
            return None;
        }
        let [device_ns, host_ns] = self.ns.map(|mut ns| {
            ns.sort_unstable();
            ns[SAMPLES / 2]
        });
        let device_selected = u128::from(device_ns) * 100 < u128::from(host_ns) * 95;
        self.device_selected = Some(device_selected);
        Some(ProjectionDecision {
            node,
            host_ns,
            device_ns,
            device_selected,
        })
    }
}

pub(super) struct CalibratedProjection {
    host: Box<dyn Kernel>,
    device: Box<dyn Kernel>,
    node: nxrt_ir::NodeId,
    trial: Cell<Trial>,
    started: Cell<Option<Instant>>,
    counters: Arc<Counters>,
}

impl CalibratedProjection {
    pub(super) fn new(
        host: Box<dyn Kernel>,
        device: Box<dyn Kernel>,
        node: nxrt_ir::NodeId,
        counters: Arc<Counters>,
    ) -> Self {
        Self {
            host,
            device,
            node,
            trial: Cell::default(),
            started: Cell::default(),
            counters,
        }
    }
}

impl Kernel for CalibratedProjection {
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.host.set_constant_inputs(flags);
        self.device.set_constant_inputs(flags);
    }

    fn workspace_requirement(
        &self,
        _: &[ep::TensorMetadata<'_>],
        _: &[ep::OutputMetadata<'_>],
    ) -> Result<ep::WorkspacePreparation> {
        Ok(ep::WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        meta: &[ep::TensorMetadata<'_>],
        out_meta: &[ep::OutputMetadata<'_>],
        _: Option<ep::WorkspacePreparation>,
    ) -> Result<ep::WorkspaceExecutionPreparation> {
        let trial = self.trial.get();
        self.started
            .set(trial.device_selected.is_none().then(Instant::now));
        if trial.device() {
            return Ok(ep::WorkspaceExecutionPreparation::Ready(
                ep::WorkspaceRequirement::NONE,
            ));
        }
        self.host
            .workspace_requirement_for_execution(inputs, outputs, meta, out_meta, None)
    }

    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: ep::HostWorkspaceOffer,
        attempt: ep::HostAdmissionAttempt,
    ) -> Result<ep::HostAdmissionDecision> {
        self.host
            .prepare_host_workspace_admission(inputs, offer, attempt)
    }

    fn discard_host_workspace_admission(&self) {
        self.host.discard_host_workspace_admission();
    }

    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<ep::WorkspaceView>,
    ) -> Result<ep::WorkspaceRequirement> {
        self.host
            .workspace_requirement_for_bound_execution(workspace)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            ep::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: ep::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let mut trial = self.trial.get();
        if trial.device() {
            self.device.execute_in_context(inputs, outputs, ctx)?;
        } else {
            self.host.execute_in_context(inputs, outputs, ctx)?;
            self.counters
                .host_projections
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(start) = self.started.take() {
            let ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            if let Some(decision) = trial.observe(ns, self.node) {
                self.counters
                    .decisions
                    .lock()
                    .map_err(|_| error("projection calibration poisoned; reload the decoder"))?
                    .insert(self.node, decision);
            }
            self.trial.set(trial);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_medians_exclude_cold_calls_resist_spikes_and_freeze() {
        for (device, expected) in [(70, true), (95, false), (105, false)] {
            let mut trial = Trial::default();
            let id = nxrt_ir::NodeId(17);
            let mut decision = None;
            for pair in 0..=5 {
                assert!(trial.device());
                assert!(
                    trial
                        .observe(if pair < 2 { 999 } else { device }, id)
                        .is_none()
                );
                assert!(!trial.device());
                decision = trial.observe(if pair == 0 { 1 } else { 100 }, id);
            }
            let d = decision.unwrap();
            assert_eq!((d.device_ns, d.host_ns), (device, 100));
            assert_eq!(trial.device(), expected);
            assert!(trial.observe(1, id).is_none());
            assert_eq!(trial.device(), expected);
        }
    }
}
