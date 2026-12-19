//! The caller owns Native KV and the append journal across both synchronous stages.
use super::*;
use crate::native_decode::{
    HostPlacement, HostPlacementRun,
    split_prefill::{Calibration, Output},
};
use nxrt_scheduler::fleet::PrefillRoutes;
use std::{
    num::NonZeroUsize,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

/// Which forward sizes may use a partition. Unmatched calls keep the
/// original graph and its current state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineScope {
    #[default]
    All,
    Prefill,
    Exact(NonZeroUsize),
}

impl PipelineScope {
    pub fn accepts(self, rows: usize) -> bool {
        match self {
            Self::All => true,
            Self::Prefill => rows > 1,
            Self::Exact(n) => rows == n.get(),
        }
    }
}

/// Opt into a fixed residual cut. With calibration, individual invocations may
/// run on the unpartitioned decoder using the same append-only KV.
#[derive(Clone, Debug)]
pub struct FixedPipeline {
    pub cut: NonZeroUsize,
    pub placement: Arc<dyn HostPlacement>,
    pub calibrate: bool,
    pub scope: PipelineScope,
    group: Option<Arc<Group>>,
    routes: PrefillRoutes<FixedPipeline>,
}

impl FixedPipeline {
    /// Assign calibrated prefill lengths to one alternate partition.
    /// All partitions borrow the same caller-owned KV and append journal.
    pub fn add_prefill_route(
        &mut self,
        rows: &[NonZeroUsize],
        cut: NonZeroUsize,
        placement: Arc<dyn HostPlacement>,
    ) -> Result<()> {
        ensure!(
            self.scope == PipelineScope::Prefill && !self.calibrate,
            "cannot add prefill route at cut {cut}. Use a fixed prefill-only pipeline without online calibration"
        );
        let mut route = Self::new(cut, placement, false);
        route.scope = PipelineScope::Prefill;
        self.routes.insert(rows, route)?;
        Ok(())
    }

    pub fn new(cut: NonZeroUsize, placement: Arc<dyn HostPlacement>, calibrate: bool) -> Self {
        Self {
            cut,
            placement,
            calibrate,
            scope: PipelineScope::All,
            group: None,
            routes: PrefillRoutes::default(),
        }
    }
}

#[derive(Default)]
struct Group {
    active: AtomicUsize,
    trials: Mutex<Calibration>,
}
impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineGroup")
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

pub(crate) struct OnlinePipeline {
    routes: PrefillRoutes<Box<OnlinePipeline>>,
    prefix: FixedPipelineStage,
    suffix: FixedPipelineStage,
    placement: Box<dyn HostPlacementRun>,
    // Separate prompt and token buffers, bounded even for varying input sizes.
    buffers: [Option<FixedResidual>; 2],
    group: Arc<Group>,
    calibrate: bool,
    scope: PipelineScope,
    counts: [u64; 3],
}

pub(crate) struct Invocation {
    group: Arc<Group>,
    ticket: Option<Arc<()>>,
    start: Instant,
    pub split: bool,
    eligible: bool,
}
impl Drop for Invocation {
    fn drop(&mut self) {
        self.group.active.fetch_sub(1, Ordering::Relaxed);
    }
}

impl PreparedModel {
    pub(crate) fn online_pipeline(
        &self,
        policy: &FixedPipeline,
        device: crate::NativeDecodeDevice,
        resources: nxrt_ep_cpu::CpuMemoryResources,
        scope: crate::ProcessorAllocationScope,
    ) -> Result<Box<OnlinePipeline>> {
        let mut placement = None;
        let cut = policy.cut.get();
        let prefix = self.open_fixed_stage(
            cut,
            None,
            |cpu| {
                let (provider, run) = policy.placement.attach(cpu)?;
                placement = Some(run);
                Ok(provider)
            },
            Some((resources.clone(), scope.clone())),
        )?;
        let placement = placement.context("missing pipeline placement")?;
        placement.commit(prefix.session.graph(), &scope)?;
        let routes = policy.routes.try_map(|branch| {
            ensure!(
                policy.scope == PipelineScope::Prefill && !policy.calibrate,
                "prefill policy changed after configuration. Restore the calibrated prefill routes"
            );
            self.online_pipeline(branch, device.clone(), resources.clone(), scope.clone())
        })?;
        let suffix = self.open_fixed_stage(cut, Some(device), Ok, Some((resources, scope)))?;
        ensure!(
            prefix.session.device_id() == suffix.session.device_id(),
            "pipeline requires matching Host devices"
        );
        tracing::info!(
            cut,
            calibrate = policy.calibrate,
            scope = ?policy.scope,
            "loaded fixed layer pipeline"
        );
        Ok(Box::new(OnlinePipeline {
            routes,
            prefix,
            suffix,
            placement,
            buffers: [None, None],
            group: policy.group.clone().unwrap_or_default(),
            calibrate: policy.calibrate,
            scope: policy.scope,
            counts: [0; 3],
        }))
    }
}

struct DecodeCredit<'a>(&'a AtomicUsize);
impl Drop for DecodeCredit<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl crate::NativeDecodeSession {
    /// Count prefix dispatches that combined rows from two owners.
    pub fn fixed_pipeline_pairs(&self) -> usize {
        self.fixed_pipeline
            .as_ref()
            .map_or(0, |p| p.placement.paired_dispatches())
    }

    /// Completed whole, partitioned and ineligible forwards since load.
    pub fn fixed_pipeline_counts(&self) -> Option<[u64; 3]> {
        self.fixed_pipeline.as_ref().map(|p| p.counts)
    }
}

impl OnlinePipeline {
    pub(crate) fn sibling(&self) -> FixedPipeline {
        FixedPipeline {
            cut: NonZeroUsize::new(self.prefix.cut).unwrap(),
            placement: self.placement.worker_policy(),
            calibrate: self.calibrate,
            scope: self.scope,
            group: Some(self.group.clone()),
            routes: self.routes.map(|branch| branch.sibling()),
        }
    }

    pub(crate) fn accepts_state_counts(&self, bound: usize, total: usize) -> bool {
        let aliases = self.prefix.names.len() + self.suffix.names.len();
        let separate = self.prefix.replacements.len() + self.suffix.replacements.len();
        bound == aliases && total == aliases + separate
    }

    pub(crate) fn begin(&mut self, rows: usize, last_logits: bool, eligible: bool) -> Invocation {
        self.group
            .begin(rows, last_logits, eligible, self.calibrate, self.scope)
    }
    pub(crate) fn observe(&mut self, call: Invocation) {
        self.counts[if call.eligible {
            usize::from(call.split)
        } else {
            2
        }] += 1;
        call.record();
    }
    pub(crate) fn run<B: ExternalDeviceAllocation>(
        &mut self,
        rows: usize,
        inputs: &[(&str, &Tensor)],
        states: &mut [(&str, &str, &mut Tensor)],
        outputs: &[nxrt_session::IoMeta],
        scratch: &mut [(usize, String, DataType, Vec<usize>, B)],
    ) -> Result<nxrt_session::DeviceBindingOutputs> {
        if let Some(branch) = self.routes.get_mut(rows) {
            tracing::debug!(rows, cut = branch.prefix.cut, "selected prefill route");
            let result = branch.run(rows, inputs, states, outputs, scratch)?;
            branch.counts[1] += 1;
            return Ok(result);
        }
        let slot = &mut self.buffers[usize::from(rows > 1)];
        if slot.as_ref().is_none_or(|r| r.shape[1] != rows) {
            *slot = None;
            *slot = Some(self.suffix.residual(rows)?);
        }
        let residual = slot.as_mut().context("missing activation storage")?;
        let mut result: nxrt_session::DeviceBindingOutputs = outputs.iter().map(|_| None).collect();
        // Route every borrowed output exactly once. The caller adopts all
        // scratch buffers on success, including non-aliased prefix state.
        let all_scratch_in_suffix = self.prefix.replacements.is_empty();
        let mut bound_outputs = 0;
        for stage in [&mut self.prefix, &mut self.suffix] {
            let feeds: Vec<_> = inputs
                .iter()
                .copied()
                .filter(|(name, _)| {
                    (*name == "position_ids" && stage.uses_positions)
                        || stage.replacements.iter().any(|(input, _)| input == name)
                        || if stage.tail {
                            stage.indices.as_deref() == Some(*name)
                        } else {
                            *name == "input_ids"
                        }
                })
                .collect();
            let mut aliases: Vec<_> = states
                .iter_mut()
                .filter(|(past, present, _)| {
                    stage.names.iter().any(|(a, b)| a == past && b == present)
                })
                .map(|(past, present, tensor)| {
                    ExternalTensorBinding::alias_host(past, present, tensor)
                })
                .collect();
            ensure!(
                aliases.len() == stage.names.len(),
                "missing exclusive pipeline state"
            );
            aliases.extend(
                scratch
                    .iter_mut()
                    .filter(|(_, name, ..)| {
                        if all_scratch_in_suffix {
                            stage.tail
                        } else {
                            stage
                                .session
                                .outputs()
                                .iter()
                                .any(|port| port.name == *name)
                        }
                    })
                    .map(|(_, name, dtype, shape, buf)| {
                        ExternalTensorBinding::output(name, *dtype, shape, buf)
                    }),
            );
            bound_outputs += aliases.len() - stage.names.len();
            // Only a peer still computing the prefix can join this dispatch.
            let _credit = if !stage.tail && rows == 1 {
                self.placement.active_decoders().map(|active| {
                    active.fetch_add(1, Ordering::Relaxed);
                    DecodeCredit(active)
                })
            } else {
                None
            };
            let values = FixedPipelineStage::run_bound(
                &mut stage.session,
                stage.tail,
                &feeds,
                &mut aliases,
                residual,
            )?;
            for (port, value) in stage.session.outputs().iter().zip(values) {
                if let Some(tensor) = value {
                    let slot = outputs
                        .iter()
                        .position(|p| p.name == port.name)
                        .context("unexpected unbound pipeline output")?;
                    result[slot] = Some(tensor);
                }
            }
        }
        ensure!(
            bound_outputs == scratch.len(),
            "pipeline bound {bound_outputs} of {} shared outputs. Verify the stage output contracts or use whole-graph execution",
            scratch.len()
        );
        Ok(result)
    }
}

impl Drop for OnlinePipeline {
    fn drop(&mut self) {
        let [whole, split, ineligible] = self.counts;
        tracing::info!(
            cut = self.prefix.cut,
            whole,
            split,
            ineligible,
            "fixed pipeline forwards"
        );
    }
}

impl Group {
    fn begin(
        self: &Arc<Self>,
        rows: usize,
        last_logits: bool,
        eligible: bool,
        calibrate: bool,
        scope: PipelineScope,
    ) -> Invocation {
        let busy = self.active.fetch_add(1, Ordering::Relaxed) > 0;
        let output = Output::Pipeline { busy, last_logits };
        let mut call = Invocation {
            group: self.clone(),
            ticket: None,
            start: Instant::now(),
            split: eligible && scope.accepts(rows),
            eligible,
        };
        if call.split && calibrate {
            let mut cal = self.trials.lock().unwrap_or_else(|e| e.into_inner());
            let trial = cal.trial(rows, output);
            call.split = trial.host();
            call.ticket = trial.reserve();
        }
        call
    }
}

impl Invocation {
    fn record(self) {
        if let Some(ticket) = &self.ticket {
            let ns = self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let mut cal = self.group.trials.lock().unwrap_or_else(|e| e.into_inner());
            cal.finish(ticket, ns);
        }
    }
}

#[test]
fn fixed_pipeline_interruption_releases_the_measurement_and_busy_marker() {
    let group = Arc::new(Group::default());
    let first = group.begin(1, true, true, true, PipelineScope::All);
    let second = group.begin(1, true, true, true, PipelineScope::All);
    let duplicate = group.begin(1, true, true, true, PipelineScope::All);
    assert!(first.ticket.is_some() && second.ticket.is_some() && duplicate.ticket.is_none());
    drop(second);
    group
        .begin(1, true, true, true, PipelineScope::All)
        .record();
    assert!(group.begin(1, true, true, true, PipelineScope::All).split);
    drop(duplicate);
    drop(first);
    assert_eq!(group.active.load(Ordering::Relaxed), 0);
    assert!(!group.begin(1, true, true, true, PipelineScope::All).split);
    assert!(!group.begin(1, true, false, false, PipelineScope::All).split);
}

#[test]
fn prefill_pipeline_preserves_whole_decode_without_calibration_trials() {
    let group = Arc::new(Group::default());
    let decode = group.begin(1, true, true, true, PipelineScope::Prefill);
    assert!(decode.eligible && !decode.split && decode.ticket.is_none());
    assert!(
        group
            .begin(2, true, true, false, PipelineScope::Prefill)
            .split
    );
    assert!(
        !group
            .begin(2, false, false, false, PipelineScope::Prefill)
            .split
    );
    assert!(group.begin(1, true, true, false, PipelineScope::All).split);
}

#[test]
fn fixed_pipeline_exact_rows_bypass_trials_for_unmeasured_sizes() {
    let group = Arc::new(Group::default());
    let scope = PipelineScope::Exact(NonZeroUsize::new(128).unwrap());
    for rows in [1, 127, 129] {
        let call = group.begin(rows, true, true, true, scope);
        assert!(call.eligible && !call.split && call.ticket.is_none());
    }
    assert!(group.begin(128, true, true, false, scope).split);
    assert!(!group.begin(128, true, false, false, scope).split);
}
