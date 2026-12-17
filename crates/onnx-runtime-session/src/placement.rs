//! Resource-, hardware-capability-, and dynamic-control-aware [`PlacementPlanner`].
//!
//! Combines:
//! 1. **Hardware capabilities & calibrated rates** ([`EpHardwareProfile`],
//!    [`PlacementCostModel`]) — dynamic-shape support, tensor rank/element limits,
//!    preferred quantization formats, roofline bandwidth/compute rates, and
//!    unified vs. discrete memory topology.
//! 2. **Live resource budgets** ([`MemoryGovernor`] / explicit remaining device
//!    byte budgets) — spilling lower-value-density partitions to eligible
//!    fallback EPs with explicit rationale when device memory is constrained,
//!    while crediting weights already resident in a [`SharedWeightGroup`] at
//!    zero incremental byte cost.
//! 3. **Dynamic caller control** ([`PlacementControl`]) — hard constraints
//!    (`pin_region`, `exclude_ep`, `require_exclusive`), soft preferences
//!    (`max_device_bytes`, `latency_vs_memory_bias`, `kv_placement`), and
//!    phase-specific overrides (Prefill vs. Decode cost asymmetry).
//!
//! All placement rules are strictly model-, vendor-, and EP-agnostic (`RULES.md`
//! Rule 2, Rule 4, Rule 10): driven solely by ONNX IR structure, declared
//! capabilities, calibrated rates, live budgets, and explicit caller controls.
//! Convex partitioning and transfer deduplication reuse [`crate::hetero`]
//! directly so there is one single partitioning mechanism across the runtime.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use onnx_runtime_cost_model::{
    Cost, DeviceKey, EpHardwareProfile, ExecutionPhase, HostMemoryKind, MemoryTopology,
    NodeWorkloadAnalysis, PhaseKind, PlacementCostModel, RooflineRegime, WorkloadClass,
    analyze_graph, tensor_storage_bytes,
};
use onnx_runtime_ep_api::{EpId, ExecutionProvider, SharedWeightGroup, WeightId};
use onnx_runtime_ir::{DeviceId, Graph, NodeId, ValueId};
use onnx_runtime_loader::{OnnxLoadLimits, WeightStore};
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::MemoryGovernor;

use crate::error::{Result, SessionError};
use crate::hetero::{
    HeterogeneousPlan, ProviderPlacement, executor_owns_node, legalize_for_placement,
    node_capability, plan_assigned,
};

/// One execution provider candidate participating in placement planning.
#[derive(Clone)]
pub struct EpCandidate {
    /// Runtime-local provider identifier.
    pub ep: EpId,
    /// Execution provider used for capability checks and partition execution.
    pub provider: Arc<dyn ExecutionProvider>,
    /// Hardware capabilities and calibrated rate profile for this provider.
    pub hardware_profile: EpHardwareProfile,
    /// Optional explicit remaining device byte budget (intersected with live
    /// `MemoryGovernor`, `hardware_profile.memory_capacity_bytes`, and
    /// `PlacementControl::max_device_bytes` via `min`).
    pub remaining_device_bytes: Option<u64>,
}

impl EpCandidate {
    /// Construct a candidate with an explicit [`EpHardwareProfile`].
    pub fn new(
        ep: EpId,
        provider: Arc<dyn ExecutionProvider>,
        hardware_profile: EpHardwareProfile,
    ) -> Self {
        Self {
            ep,
            provider,
            hardware_profile,
            remaining_device_bytes: None,
        }
    }

    /// Construct a candidate using the provider's self-reported
    /// [`ExecutionProvider::hardware_profile`] or an honest uncalibrated default
    /// matching its device locality.
    pub fn from_provider(ep: EpId, provider: Arc<dyn ExecutionProvider>) -> Self {
        let topology = if provider.device_id().is_host_accessible() {
            MemoryTopology::UnifiedHost
        } else {
            MemoryTopology::DiscreteDevice
        };
        let hardware_profile = provider.hardware_profile().unwrap_or_else(|| {
            EpHardwareProfile::new(provider.name()).with_memory_topology(topology)
        });
        Self::new(ep, provider, hardware_profile)
    }

    /// Set an explicit remaining device memory budget in bytes.
    #[must_use]
    pub fn with_remaining_device_bytes(mut self, bytes: u64) -> Self {
        self.remaining_device_bytes = Some(bytes);
        self
    }

    /// Sample live available bytes from `governor` (`Tier::Host` for
    /// host-accessible EPs, `Tier::Device` for discrete accelerators), clamping
    /// against any already-configured remaining byte budget.
    #[must_use]
    pub fn with_memory_governor(mut self, governor: &dyn MemoryGovernor) -> Self {
        let tier = if self.provider.device_id().is_host_accessible() {
            Tier::Host
        } else {
            Tier::Device
        };
        let avail = governor.available(tier);
        self.remaining_device_bytes = Some(
            self.remaining_device_bytes
                .map_or(avail, |prev| prev.min(avail)),
        );
        self
    }
}

/// Structural selector identifying a region of a graph for caller placement
/// constraints — never keyed by model name or vendor string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionSelector {
    /// Explicit set of graph node IDs.
    Nodes(BTreeSet<NodeId>),
    /// Producer node (if any) and direct consumer nodes of a graph [`ValueId`].
    ValueRegion(ValueId),
    /// Half-open slice `[start, end)` in topological node order.
    TopologicalSlice { start: usize, end: usize },
    /// Every node structurally classified into `WorkloadClass`.
    Workload(WorkloadClass),
}

impl RegionSelector {
    fn describe(&self) -> String {
        match self {
            Self::Nodes(ids) => format!("Nodes({} nodes)", ids.len()),
            Self::ValueRegion(v) => format!("ValueRegion(value#{})", v.0),
            Self::TopologicalSlice { start, end } => format!("TopologicalSlice({start}..{end})"),
            Self::Workload(class) => format!("Workload({class:?})"),
        }
    }

    fn validate_against_graph(&self, graph: &Graph) -> Result<()> {
        match self {
            Self::Nodes(ids) => {
                for &nid in ids {
                    if graph.try_node(nid).is_none() {
                        return Err(SessionError::Internal(format!(
                            "PlacementControl::pin_region({}) references stale or missing node#{}; select live NodeIds from the current graph revision",
                            self.describe(),
                            nid.0
                        )));
                    }
                }
            }
            Self::ValueRegion(vid) => {
                if graph.try_value(*vid).is_none() {
                    return Err(SessionError::Internal(format!(
                        "PlacementControl::pin_region({}) references stale or missing value#{}; select live ValueIds from the current graph revision",
                        self.describe(),
                        vid.0
                    )));
                }
            }
            Self::TopologicalSlice { .. } | Self::Workload(_) => {}
        }
        Ok(())
    }

    fn matches(
        &self,
        graph: &Graph,
        node_id: NodeId,
        topo_index: usize,
        workload_class: WorkloadClass,
    ) -> bool {
        match self {
            Self::Nodes(ids) => ids.contains(&node_id),
            Self::ValueRegion(vid) => {
                let Some(val) = graph.try_value(*vid) else {
                    return false;
                };
                let is_producer = val.producer() == Some(node_id);
                let is_consumer = graph
                    .node(node_id)
                    .inputs()
                    .iter()
                    .flatten()
                    .any(|&in_v| in_v == *vid);
                is_producer || is_consumer
            }
            Self::TopologicalSlice { start, end } => topo_index >= *start && topo_index < *end,
            Self::Workload(class) => *class == workload_class,
        }
    }
}

/// Caller preference for attention / KV-cache placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvPlacementPreference {
    /// Let hardware capabilities, calibrated rates, and budgets decide.
    #[default]
    Auto,
    /// Prefer host-accessible EPs for dynamic growing KV caches.
    HostDynamic,
    /// Prefer non-host accelerator EPs for fixed-capacity static KV caches.
    DeviceStatic,
}

/// Phase-specific overrides (e.g., Prefill vs. Decode cost asymmetry).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhasePlacementOverride {
    /// Override `latency_vs_memory_bias` for this phase.
    pub latency_vs_memory_bias: Option<f32>,
    /// Override `kv_placement` for this phase.
    pub kv_placement: Option<KvPlacementPreference>,
    /// Additional per-EP device byte ceilings applied during this phase.
    pub max_device_bytes: BTreeMap<EpId, u64>,
    /// Additional region pins applied during this phase (evaluated after base
    /// pins so phase-specific pins take precedence).
    pub pinned_regions: Vec<(RegionSelector, EpId)>,
    /// Additional EPs excluded during this phase.
    pub excluded_eps: BTreeSet<EpId>,
}

/// Dynamic runtime placement controls supplied by the caller.
#[derive(Clone, Debug)]
pub struct PlacementControl {
    /// Hard region-to-EP pins (fail closed if the target EP cannot host the
    /// pinned nodes or lacks budget for them).
    pub pinned_regions: Vec<(RegionSelector, EpId)>,
    /// EPs forbidden from hosting any node.
    pub excluded_eps: BTreeSet<EpId>,
    /// If set, every node must be placed on this EP (fail closed on any
    /// unsupported node or insufficient budget).
    pub require_exclusive: Option<EpId>,
    /// Soft/caller per-EP device memory ceilings (bytes), intersected with
    /// live `MemoryGovernor` availability and hardware capacity via `min`.
    pub max_device_bytes: BTreeMap<EpId, u64>,
    /// Trade-off in `[0.0, 1.0]`: `0.0` minimizes device memory footprint,
    /// `0.5` is balanced, `1.0` minimizes estimated latency aggressively.
    pub latency_vs_memory_bias: f32,
    /// KV-cache / attention placement preference (`Auto`, `HostDynamic`,
    /// `DeviceStatic`).
    pub kv_placement: KvPlacementPreference,
    /// Active execution phase used to estimate traffic, arithmetic intensity,
    /// and apply phase-specific overrides.
    pub phase: ExecutionPhase,
    /// Optional overrides keyed by [`PhaseKind`] (`Prefill`, `Decode`, `General`).
    pub phase_overrides: BTreeMap<PhaseKind, PhasePlacementOverride>,
    /// Optional [`SharedWeightGroup`] so weights already resident on an EP are
    /// credited at zero incremental device memory cost.
    pub shared_weight_group: Option<SharedWeightGroup>,
}

impl Default for PlacementControl {
    fn default() -> Self {
        Self {
            pinned_regions: Vec::new(),
            excluded_eps: BTreeSet::new(),
            require_exclusive: None,
            max_device_bytes: BTreeMap::new(),
            latency_vs_memory_bias: 0.5,
            kv_placement: KvPlacementPreference::Auto,
            phase: ExecutionPhase::General,
            phase_overrides: BTreeMap::new(),
            shared_weight_group: None,
        }
    }
}

impl PlacementControl {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn pin_region(mut self, selector: RegionSelector, ep: EpId) -> Self {
        self.pinned_regions.push((selector, ep));
        self
    }

    #[must_use]
    pub fn exclude_ep(mut self, ep: EpId) -> Self {
        self.excluded_eps.insert(ep);
        self
    }

    #[must_use]
    pub fn require_exclusive(mut self, ep: EpId) -> Self {
        self.require_exclusive = Some(ep);
        self
    }

    #[must_use]
    pub fn max_device_bytes(mut self, ep: EpId, bytes: u64) -> Self {
        self.max_device_bytes.insert(ep, bytes);
        self
    }

    #[must_use]
    pub fn latency_vs_memory_bias(mut self, bias: f32) -> Self {
        self.latency_vs_memory_bias = bias.clamp(0.0, 1.0);
        self
    }

    #[must_use]
    pub fn kv_placement(mut self, pref: KvPlacementPreference) -> Self {
        self.kv_placement = pref;
        self
    }

    #[must_use]
    pub fn phase(mut self, phase: ExecutionPhase) -> Self {
        self.phase = phase;
        self
    }

    #[must_use]
    pub fn phase_override(mut self, kind: PhaseKind, ov: PhasePlacementOverride) -> Self {
        self.phase_overrides.insert(kind, ov);
        self
    }

    #[must_use]
    pub fn with_shared_weight_group(mut self, group: SharedWeightGroup) -> Self {
        self.shared_weight_group = Some(group);
        self
    }
}

/// Explicit, human-readable reason why a partition was assigned to its EP.
#[derive(Clone, Debug, PartialEq)]
pub enum PlacementRationale {
    /// Pinned by a hard caller [`RegionSelector`] constraint.
    PinnedByCaller { selector: String },
    /// Forced by `PlacementControl::require_exclusive`.
    ExclusiveRequirement,
    /// Selected by calibrated cost model (compute + transfer + dispatch).
    BestCostModel {
        estimated_time_us: f64,
        regime: RooflineRegime,
        arithmetic_intensity: Option<f64>,
        ridge_point: Option<f64>,
    },
    /// Selected by hardware capability / quantization / structural workload fit.
    HardwareCapabilityMatch { detail: String },
    /// Selected by explicit KV placement preference (`HostDynamic` / `DeviceStatic`).
    KvPlacementPolicy { preference: KvPlacementPreference },
    /// Selected due to an active phase override.
    PhaseOverride {
        phase: ExecutionPhase,
        detail: String,
    },
    /// Preferred EP exceeded its device byte budget; spilled to fallback EP.
    BudgetFallback {
        preferred_ep: EpId,
        preferred_ep_name: String,
        required_bytes: u64,
        available_bytes: u64,
        reason: String,
    },
    /// Higher-priority / faster EP(s) declined due to operator or hardware limits.
    CapabilityFallback { rejected_eps: Vec<String> },
    /// Preferred EP was excluded by caller `PlacementControl::exclude_ep`.
    ExcludedEpFallback { excluded_ep: EpId },
    /// Placed by candidate priority order (no calibrated rates distinguished EPs).
    PriorityFallback,
}

impl fmt::Display for PlacementRationale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PinnedByCaller { selector } => write!(f, "pinned by caller ({selector})"),
            Self::ExclusiveRequirement => write!(f, "exclusive EP requirement"),
            Self::BestCostModel {
                estimated_time_us,
                regime,
                arithmetic_intensity,
                ridge_point,
            } => {
                write!(
                    f,
                    "best calibrated cost ({estimated_time_us:.2} us, {regime:?}"
                )?;
                if let Some(ai) = arithmetic_intensity {
                    write!(f, ", AI={ai:.2} FLOP/B")?;
                }
                if let Some(rp) = ridge_point {
                    write!(f, ", ridge={rp:.2} FLOP/B")?;
                }
                write!(f, ")")
            }
            Self::HardwareCapabilityMatch { detail } => {
                write!(f, "hardware capability match ({detail})")
            }
            Self::KvPlacementPolicy { preference } => {
                write!(f, "KV placement policy ({preference:?})")
            }
            Self::PhaseOverride { phase, detail } => {
                write!(f, "phase override {phase:?} ({detail})")
            }
            Self::BudgetFallback {
                preferred_ep_name,
                required_bytes,
                available_bytes,
                reason,
                ..
            } => write!(
                f,
                "budget fallback from '{preferred_ep_name}': required {required_bytes} B > available {available_bytes} B ({reason})"
            ),
            Self::CapabilityFallback { rejected_eps } => {
                write!(
                    f,
                    "capability fallback (declined: {})",
                    rejected_eps.join("; ")
                )
            }
            Self::ExcludedEpFallback { excluded_ep } => {
                write!(
                    f,
                    "fallback after EpId({}) excluded by caller",
                    excluded_ep.0
                )
            }
            Self::PriorityFallback => write!(f, "candidate priority order"),
        }
    }
}

/// Per-partition placement, cost, resource, and rationale record.
#[derive(Clone, Debug)]
pub struct PartitionPlacementRecord {
    pub partition_index: usize,
    pub ep: EpId,
    pub ep_name: String,
    pub device: DeviceId,
    pub nodes: Vec<NodeId>,
    pub workload_class: WorkloadClass,
    pub estimated_compute_cost: Option<Cost>,
    pub estimated_transfer_in_cost: Option<Cost>,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    pub shared_weight_bytes_saved: u64,
    pub arithmetic_intensity: Option<f64>,
    pub regime: RooflineRegime,
    pub rationale: PlacementRationale,
}

/// Per-EP aggregated resource usage and budget summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpResourceSummary {
    pub ep: EpId,
    pub ep_name: String,
    pub device: DeviceId,
    pub budget_bytes: Option<u64>,
    pub assigned_weight_bytes: u64,
    pub assigned_activation_bytes: u64,
    pub shared_weight_bytes_saved: u64,
    pub partition_count: usize,
    pub node_count: usize,
    pub spilled_partition_count: usize,
}

/// Explicit, inspectable result of [`PlacementPlanner::plan`].
#[derive(Clone, Debug)]
pub struct PlacementPlan {
    /// Concrete convex partitions and deduplicated cross-EP transfers ready for
    /// [`crate::hetero::execute`].
    pub heterogeneous: HeterogeneousPlan,
    /// Per-partition cost, resource, and rationale records (1:1 with
    /// `heterogeneous.partitions`).
    pub partitions: Vec<PartitionPlacementRecord>,
    /// Per-EP resource consumption and budget utilization summary.
    pub ep_summaries: Vec<EpResourceSummary>,
    /// Sum of estimated partition + transfer times when every partition had a
    /// calibrated estimate; `None` if any partition was uncalibrated.
    pub total_estimated_time: Option<Duration>,
    /// `true` if any partition or transfer estimate was an optimistic lower
    /// bound ([`Cost::is_lower_bound`]).
    pub has_lower_bound_estimates: bool,
    /// Execution phase this plan was generated for.
    pub phase: ExecutionPhase,
    /// Effective KV placement preference applied.
    pub kv_placement: KvPlacementPreference,
}

impl PlacementPlan {
    /// Human-readable multi-line diagnostic summary covering every partition,
    /// EP budget utilization, and fallback rationale.
    pub fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "PlacementPlan (phase={:?}, kv={:?}, partitions={}, transfers={})",
            self.phase,
            self.kv_placement,
            self.partitions.len(),
            self.heterogeneous.transfers.len()
        );
        for rec in &self.partitions {
            let time_str = rec
                .estimated_compute_cost
                .map(|c| {
                    let suffix = if c.is_lower_bound {
                        " (lower-bound)"
                    } else {
                        ""
                    };
                    format!("{:.2}us{suffix}", c.time.as_secs_f64() * 1.0e6)
                })
                .unwrap_or_else(|| "uncalibrated".to_string());
            let _ = writeln!(
                out,
                "  partition#{}: ep='{}' ({}:{}) nodes={} class={:?} weights={}B act={}B shared_saved={}B time={} | {}",
                rec.partition_index,
                rec.ep_name,
                rec.device.device_type.trace_name(),
                rec.device.index,
                rec.nodes.len(),
                rec.workload_class,
                rec.weight_bytes,
                rec.activation_bytes,
                rec.shared_weight_bytes_saved,
                time_str,
                rec.rationale
            );
        }
        for ep in &self.ep_summaries {
            let budget = ep
                .budget_bytes
                .map(|b| format!("{b}B"))
                .unwrap_or_else(|| "unbounded".to_string());
            let _ = writeln!(
                out,
                "  ep '{}': budget={} assigned_weights={}B assigned_act={}B shared_saved={}B partitions={} spilled={}",
                ep.ep_name,
                budget,
                ep.assigned_weight_bytes,
                ep.assigned_activation_bytes,
                ep.shared_weight_bytes_saved,
                ep.partition_count,
                ep.spilled_partition_count
            );
        }
        out
    }

    /// Extract one planned partition as a standalone, validated ONNX IR [`Graph`]
    /// using [`Graph::isolate_region`], preserving explicit boundary inputs,
    /// external initializers, lexical captures, and outputs.
    pub fn isolate_partition(&self, graph: &Graph, partition_index: usize) -> Result<Graph> {
        let source_graph = self
            .heterogeneous
            .legalized_graph
            .as_deref()
            .unwrap_or(graph);
        let part = self
            .heterogeneous
            .partitions
            .get(partition_index)
            .ok_or_else(|| {
                SessionError::Internal(format!(
                    "partition index {partition_index} is out of bounds (plan has {} partitions)",
                    self.heterogeneous.partitions.len()
                ))
            })?;
        let selected: BTreeSet<NodeId> = part.nodes.iter().copied().collect();
        let captures = source_graph.captured_inputs_by_node();
        let mut boundary: Vec<ValueId> = part.inputs.clone();
        let mut seen_boundary: BTreeSet<ValueId> = boundary.iter().copied().collect();
        for &nid in &part.nodes {
            for dep in source_graph
                .node(nid)
                .input_values()
                .chain(captures.get(&nid).into_iter().flatten().copied())
            {
                let produced_inside = source_graph
                    .value(dep)
                    .producer()
                    .is_some_and(|p| selected.contains(&p));
                if !produced_inside && seen_boundary.insert(dep) {
                    boundary.push(dep);
                }
            }
        }
        source_graph
            .isolate_region(&part.nodes, &boundary, &part.outputs)
            .map_err(|e| {
                SessionError::Internal(format!(
                    "failed to isolate partition#{partition_index} on EpId({}): {e}",
                    part.ep.0
                ))
            })
    }
}

/// Resource-, hardware-capability-, and dynamic-control-aware graph placement
/// planner.
pub struct PlacementPlanner {
    candidates: Vec<EpCandidate>,
    cost_model: PlacementCostModel,
    control: PlacementControl,
}

#[derive(Clone, Debug)]
struct NodeDecision {
    ep: EpId,
    pinned: bool,
    score: f64,
    compute_cost: Option<Cost>,
    regime: RooflineRegime,
    rationale: PlacementRationale,
    /// Eligible candidates ordered best-first for deterministic budget spilling.
    ranked_alternatives: Vec<(EpId, f64, Option<Cost>, RooflineRegime)>,
}

impl PlacementPlanner {
    /// Create a planner over an ordered set of candidate EPs (front = highest
    /// default priority when calibrated costs are absent or tied).
    ///
    /// Each candidate keeps its own [`EpHardwareProfile`] so multiple EPs on
    /// the same physical [`DeviceKey`] never clobber one another's calibration.
    pub fn new(candidates: Vec<EpCandidate>) -> Self {
        Self {
            candidates,
            cost_model: PlacementCostModel::new(),
            control: PlacementControl::default(),
        }
    }

    /// Supply a calibrated [`PlacementCostModel`] (device-wide default rates +
    /// cross-device transfer matrix). A candidate's own calibrated rates take
    /// precedence over device-wide defaults when both are present.
    #[must_use]
    pub fn with_cost_model(mut self, model: PlacementCostModel) -> Self {
        self.cost_model = model;
        self
    }

    /// Resolve the effective [`onnx_runtime_cost_model::DeviceProfile`] for one
    /// candidate EP without cross-candidate overwriting on shared physical devices.
    fn effective_device_profile<'a>(
        &'a self,
        cand: &'a EpCandidate,
    ) -> &'a onnx_runtime_cost_model::DeviceProfile {
        if cand
            .hardware_profile
            .device_profile
            .memory_bandwidth
            .is_known()
            || cand
                .hardware_profile
                .device_profile
                .compute_throughput
                .is_known()
        {
            &cand.hardware_profile.device_profile
        } else if let Some(dev_prof) = self
            .cost_model
            .device_profile(&DeviceKey::from(cand.provider.device_id()))
        {
            dev_prof
        } else {
            &cand.hardware_profile.device_profile
        }
    }

    /// Constrain every candidate EP's budget using live available bytes from
    /// `governor` (`Tier::Host` for host-accessible EPs, `Tier::Device` for
    /// discrete device EPs).
    #[must_use]
    pub fn with_memory_governor(mut self, governor: &dyn MemoryGovernor) -> Self {
        self.candidates = self
            .candidates
            .into_iter()
            .map(|c| c.with_memory_governor(governor))
            .collect();
        self
    }

    /// Attach caller-facing dynamic [`PlacementControl`].
    #[must_use]
    pub fn with_control(mut self, control: PlacementControl) -> Self {
        self.control = control;
        self
    }

    /// Compute an explicit, inspectable [`PlacementPlan`] for `graph`.
    pub fn plan(
        &self,
        graph: &Graph,
        weights: Option<&WeightStore>,
        limits: &OnnxLoadLimits,
    ) -> Result<PlacementPlan> {
        if self.candidates.is_empty() {
            return Err(SessionError::Internal(
                "PlacementPlanner requires at least one EpCandidate; supply one or more execution providers".into(),
            ));
        }

        // Resolve effective phase-specific controls.
        let phase = self.control.phase;
        let phase_ov = self.control.phase_overrides.get(&phase.kind());
        let bias = phase_ov
            .and_then(|ov| ov.latency_vs_memory_bias)
            .unwrap_or(self.control.latency_vs_memory_bias)
            .clamp(0.0, 1.0);
        let kv_pref = phase_ov
            .and_then(|ov| ov.kv_placement)
            .unwrap_or(self.control.kv_placement);

        let mut excluded: BTreeSet<EpId> = self.control.excluded_eps.clone();
        if let Some(ov) = phase_ov {
            excluded.extend(ov.excluded_eps.iter().copied());
        }

        // Validate hard constraints early with actionable error messages.
        let known_eps: BTreeSet<EpId> = self.candidates.iter().map(|c| c.ep).collect();
        if let Some(req) = self.control.require_exclusive {
            if !known_eps.contains(&req) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl::require_exclusive(EpId({})) does not match any registered candidate EP; register that EP or remove the exclusive constraint",
                    req.0
                )));
            }
            if excluded.contains(&req) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl conflict: EpId({}) is both required exclusively and excluded; remove one of the conflicting constraints",
                    req.0
                )));
            }
        }

        let mut active_pins = self.control.pinned_regions.clone();
        if let Some(ov) = phase_ov {
            active_pins.extend(ov.pinned_regions.iter().cloned());
        }
        for (selector, ep) in &active_pins {
            if !known_eps.contains(ep) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl::pin_region({}) targets unknown EpId({}); register that EP before planning",
                    selector.describe(),
                    ep.0
                )));
            }
            if excluded.contains(ep) {
                return Err(SessionError::Internal(format!(
                    "PlacementControl conflict: pin_region({}) targets excluded EpId({}); un-exclude the EP or re-target the pin",
                    selector.describe(),
                    ep.0
                )));
            }
            if let Some(req) = self.control.require_exclusive
                && req != *ep
            {
                return Err(SessionError::Internal(format!(
                    "PlacementControl conflict: pin_region({}) targets EpId({}) while require_exclusive demands EpId({}); align both constraints",
                    selector.describe(),
                    ep.0,
                    req.0
                )));
            }
        }

        // Effective per-EP byte budgets (intersect hardware capacity, live
        // governor / remaining budget, base max_device_bytes, and phase override).
        let mut effective_budgets: HashMap<EpId, Option<u64>> = HashMap::new();
        for cand in &self.candidates {
            let mut budget: Option<u64> = cand.remaining_device_bytes;
            if let Some(cap) = cand.hardware_profile.memory_capacity_bytes {
                budget = Some(budget.map_or(cap, |b| b.min(cap)));
            }
            if let Some(&caller_cap) = self.control.max_device_bytes.get(&cand.ep) {
                budget = Some(budget.map_or(caller_cap, |b| b.min(caller_cap)));
            }
            if let Some(&phase_cap) = phase_ov.and_then(|ov| ov.max_device_bytes.get(&cand.ep)) {
                budget = Some(budget.map_or(phase_cap, |b| b.min(phase_cap)));
            }
            effective_budgets.insert(cand.ep, budget);
        }

        let provider_slots: Vec<ProviderPlacement> = self
            .candidates
            .iter()
            .map(|c| ProviderPlacement {
                ep: c.ep,
                provider: Arc::clone(&c.provider),
            })
            .collect();

        // Legalize model-local function fallbacks via the shared hetero path.
        let (planned_graph, legalized) = legalize_for_placement(graph, &provider_slots, limits)?;
        for (selector, _) in &active_pins {
            selector.validate_against_graph(&planned_graph)?;
        }
        let topo_order = planned_graph.topological_order()?;

        // Precompute whole-graph structural workload analysis ONCE via shared
        // MatchSession + declarative IR patterns + AffineMatMul recognition,
        // and content WeightIds (when WeightStore + SharedWeightGroup are supplied).
        let graph_analysis = analyze_graph(&planned_graph, phase);
        let analyses = graph_analysis.nodes;
        let mut init_weight_ids: HashMap<ValueId, WeightId> = HashMap::new();
        let mut init_byte_sizes: HashMap<ValueId, u64> = HashMap::new();
        for (&vid, wref) in planned_graph.initializers() {
            let elems = wref
                .dims()
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            init_byte_sizes.insert(vid, tensor_storage_bytes(wref.dtype(), elems));
            if self.control.shared_weight_group.is_some()
                && let Some(store) = weights
                && let Some(digest) = store.content_digest(wref)
            {
                init_weight_ids.insert(vid, WeightId::from_digest(digest));
            }
        }

        // Helper: incremental weight bytes of `nid` on `cand`, crediting any
        // weights already resident in `SharedWeightGroup` for `cand`'s namespace.
        let node_incremental_bytes =
            |cand: &EpCandidate, analysis: &NodeWorkloadAnalysis| -> (u64, u64) {
                let mut raw_weight_bytes = analysis.structure.weight_bytes;
                let mut saved = 0u64;
                if let Some(group) = &self.control.shared_weight_group {
                    let ns = cand.provider.shared_weight_namespace();
                    let wids: Vec<WeightId> = analysis
                        .initializer_values
                        .iter()
                        .filter_map(|v| init_weight_ids.get(v).copied())
                        .collect();
                    if !wids.is_empty() {
                        saved = group
                            .resident_weight_bytes_for_namespace(&ns, &wids)
                            .min(raw_weight_bytes);
                        raw_weight_bytes = raw_weight_bytes.saturating_sub(saved);
                    }
                }
                (
                    raw_weight_bytes.saturating_add(analysis.structure.activation_bytes),
                    saved,
                )
            };

        // Pass 1: per-node eligibility + scoring in topological order.
        let mut decisions: HashMap<NodeId, NodeDecision> = HashMap::with_capacity(topo_order.len());
        let mut value_producer_ep: HashMap<ValueId, EpId> = HashMap::new();

        for (topo_idx, &nid) in topo_order.iter().enumerate() {
            let node = planned_graph.node(nid);
            let analysis = &analyses[&nid];

            // Resolve last matching pin (so phase-specific pins override base pins).
            let mut pinned_target: Option<(EpId, String)> = None;
            for (selector, ep) in &active_pins {
                if selector.matches(&planned_graph, nid, topo_idx, analysis.workload_class) {
                    pinned_target = Some((*ep, selector.describe()));
                }
            }

            // Evaluate eligibility across all candidates.
            let mut eligible: Vec<(&EpCandidate, usize)> = Vec::new();
            let mut rejections: Vec<(EpId, String)> = Vec::new();

            for (cand_idx, cand) in self.candidates.iter().enumerate() {
                if let Some(req) = self.control.require_exclusive
                    && cand.ep != req
                {
                    rejections.push((
                        cand.ep,
                        format!(
                            "{}: excluded by require_exclusive(EpId({}))",
                            cand.provider.name(),
                            req.0
                        ),
                    ));
                    continue;
                }
                if excluded.contains(&cand.ep) {
                    rejections.push((
                        cand.ep,
                        format!("{}: excluded by PlacementControl", cand.provider.name()),
                    ));
                    continue;
                }
                if self.candidates.len() == 1 && executor_owns_node(node) {
                    eligible.push((cand, cand_idx));
                    continue;
                }
                let cap = node_capability(&planned_graph, node, cand.provider.as_ref());
                if !cap.is_supported() {
                    rejections.push((
                        cand.ep,
                        format!(
                            "{}: {}",
                            cand.provider.name(),
                            cap.reason().unwrap_or("operator unsupported")
                        ),
                    ));
                    continue;
                }
                if analysis.has_dynamic_shapes && !cand.hardware_profile.supports_dynamic_shapes() {
                    rejections.push((
                        cand.ep,
                        format!(
                            "{}: node has dynamic/symbolic shapes but EP is FixedOnly",
                            cand.provider.name()
                        ),
                    ));
                    continue;
                }
                if let Err(limit_err) = cand
                    .hardware_profile
                    .check_tensor_limits(analysis.max_tensor_rank, analysis.max_tensor_elements)
                {
                    rejections.push((cand.ep, limit_err));
                    continue;
                }
                if let Some(qfmt) = &analysis.structure.quantization_format
                    && !cand.hardware_profile.supports_quantization(qfmt)
                {
                    rejections.push((
                        cand.ep,
                        format!(
                            "{}: quantization format {:?} unsupported by hardware profile",
                            cand.provider.name(),
                            qfmt
                        ),
                    ));
                    continue;
                }
                eligible.push((cand, cand_idx));
            }

            if eligible.is_empty() {
                let opset = planned_graph.effective_opset(node).unwrap_or(u64::MAX);
                let providers_str = self
                    .candidates
                    .iter()
                    .map(|c| c.provider.name())
                    .collect::<Vec<_>>()
                    .join(", ");
                let reason = rejections
                    .iter()
                    .map(|(_, r)| r.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(SessionError::unsupported_op(
                    node,
                    nid,
                    opset,
                    providers_str,
                    reason,
                ));
            }

            // Enforce hard pin_region.
            if let Some((pin_ep, selector_desc)) = pinned_target {
                let Some((cand, _)) = eligible.iter().find(|(c, _)| c.ep == pin_ep).copied() else {
                    let why = rejections
                        .iter()
                        .find(|(ep, _)| *ep == pin_ep)
                        .map(|(_, r)| r.as_str())
                        .unwrap_or("EP is ineligible for this node");
                    return Err(SessionError::Internal(format!(
                        "cannot satisfy PlacementControl::pin_region({selector_desc}) -> EpId({}) for node '{}' ({}, node#{}): {why}; unpin this region or enable a compatible provider",
                        pin_ep.0, node.name, node.op_type, nid.0
                    )));
                };
                let (compute_cost, _transfer_cost, regime) = self.evaluate_node_costs(
                    &planned_graph,
                    nid,
                    cand,
                    analysis,
                    &value_producer_ep,
                );
                let decision = NodeDecision {
                    ep: pin_ep,
                    pinned: true,
                    score: 0.0,
                    compute_cost,
                    regime,
                    rationale: PlacementRationale::PinnedByCaller {
                        selector: selector_desc,
                    },
                    ranked_alternatives: vec![(pin_ep, 0.0, compute_cost, regime)],
                };
                for out in node.output_values() {
                    value_producer_ep.insert(out, pin_ep);
                }
                decisions.insert(nid, decision);
                continue;
            }

            // Score every eligible candidate.
            #[derive(Clone)]
            struct ScoredCandidate<'a> {
                cand: &'a EpCandidate,
                cand_idx: usize,
                score: f64,
                compute_cost: Option<Cost>,
                regime: RooflineRegime,
                rationale: PlacementRationale,
            }
            let mut scored: Vec<ScoredCandidate<'_>> = Vec::with_capacity(eligible.len());

            // Check whether every eligible candidate has a calibrated op cost.
            let mut all_calibrated = true;
            let mut raw_evals = Vec::with_capacity(eligible.len());
            for &(cand, cand_idx) in &eligible {
                let (compute_cost, transfer_cost, regime) = self.evaluate_node_costs(
                    &planned_graph,
                    nid,
                    cand,
                    analysis,
                    &value_producer_ep,
                );
                if compute_cost.is_none() {
                    all_calibrated = false;
                }
                let ridge = analysis.structure.compute_dtype.and_then(|dt| {
                    let eff = self.effective_device_profile(cand);
                    let bw = eff
                        .memory_bandwidth
                        .at_parallelism(cand.hardware_profile.effective_parallelism())?;
                    let tp = eff.compute_throughput.get(dt)?;
                    (bw > 0.0 && tp > 0.0).then_some(tp / bw)
                });
                raw_evals.push((cand, cand_idx, compute_cost, transfer_cost, regime, ridge));
            }

            // Upstream producer locality: which EP produced most of this node's
            // non-initializer inputs?
            let primary_upstream_ep = node
                .inputs()
                .iter()
                .flatten()
                .filter_map(|v| value_producer_ep.get(v).copied())
                .next();

            for (cand, cand_idx, compute_cost, transfer_cost, regime, ridge) in raw_evals {
                let is_host = cand.provider.device_id().is_host_accessible();
                let is_discrete =
                    cand.hardware_profile.memory_topology == MemoryTopology::DiscreteDevice;
                let (inc_bytes, _) = node_incremental_bytes(cand, analysis);

                let (mut score, mut rationale) = if all_calibrated {
                    let comp_s = compute_cost.map_or(0.0, |c| c.time.as_secs_f64());
                    let xfer_s = transfer_cost.map_or(0.0, |c| c.time.as_secs_f64());
                    let switch_s = if primary_upstream_ep.is_some_and(|up| up != cand.ep) {
                        cand.hardware_profile
                            .effective_dispatch_overhead()
                            .as_secs_f64()
                    } else {
                        0.0
                    };
                    let total_s = comp_s + xfer_s + switch_s;
                    let latency_weight = 0.1 + 1.9 * (bias as f64);
                    let mut s = total_s * latency_weight;

                    // Dimensionally consistent, scale-invariant memory pressure
                    // factor for discrete devices when bias < 1.0 (zero on
                    // UnifiedHost or when weights are already shared/resident).
                    if is_discrete && inc_bytes > 0 && bias < 1.0 {
                        let budget_scale = effective_budgets
                            .get(&cand.ep)
                            .copied()
                            .flatten()
                            .unwrap_or(1024 * 1024 * 1024)
                            .max(1) as f64;
                        let mem_frac = ((inc_bytes as f64) / budget_scale).min(4.0);
                        s *= 1.0 + (1.0 - bias as f64) * mem_frac;
                    }

                    // High-vocab sparse table lookup penalty on discrete devices
                    // when table bytes vastly exceed gathered traffic.
                    if analysis.workload_class == WorkloadClass::SparseEmbeddingLookup
                        && is_discrete
                        && analysis.structure.weight_bytes > 0
                        && bias < 0.95
                    {
                        s *= 1.0 + (1.0 - bias as f64) * 2.0;
                    }

                    // Small tie-break for preferred quantization format.
                    if let Some(qfmt) = &analysis.structure.quantization_format
                        && let Some(rank) = cand.hardware_profile.quantization_preference_rank(qfmt)
                    {
                        s -= 1.0e-9 / (1.0 + rank as f64);
                    }

                    let rat = PlacementRationale::BestCostModel {
                        estimated_time_us: total_s * 1.0e6,
                        regime,
                        arithmetic_intensity: analysis.structure.arithmetic_intensity(),
                        ridge_point: ridge,
                    };
                    (s, rat)
                } else {
                    // Honest uncalibrated structural scoring: never fabricate
                    // fake durations; rank by hardware capability match,
                    // structural workload affinity, locality, and priority.
                    let mut s = (cand_idx as f64) * 1.0;
                    let mut rat = PlacementRationale::PriorityFallback;

                    if let Some(qfmt) = &analysis.structure.quantization_format
                        && let Some(rank) = cand.hardware_profile.quantization_preference_rank(qfmt)
                    {
                        s -= 5.0 / (1.0 + rank as f64);
                        rat = PlacementRationale::HardwareCapabilityMatch {
                            detail: format!("preferred quantization {qfmt:?} (rank {rank})"),
                        };
                    }

                    // Sparse embedding table prefers host / unified memory when
                    // discrete device memory is finite or bias favors memory.
                    if analysis.workload_class == WorkloadClass::SparseEmbeddingLookup {
                        if is_host || !is_discrete {
                            s -= 4.0 * (1.0 - bias as f64 + 0.25);
                            rat = PlacementRationale::HardwareCapabilityMatch {
                                detail: "sparse indexed table prefers host/unified memory".into(),
                            };
                        } else {
                            s += 4.0;
                        }
                    }

                    // Locality bonus to avoid unnecessary cross-EP ping-ponging.
                    if primary_upstream_ep == Some(cand.ep) {
                        s -= 0.25;
                    }

                    // Memory bias: when bias < 0.5 and discrete device holds
                    // large weights, favor host/UMA.
                    if bias < 0.5 && is_discrete && inc_bytes > 0 {
                        s += (0.5 - bias as f64) * 10.0;
                    }

                    (s, rat)
                };

                // KV placement policy applies to Attention nodes regardless of
                // calibration state (respecting explicit caller preference).
                if analysis.workload_class == WorkloadClass::Attention {
                    match kv_pref {
                        KvPlacementPreference::HostDynamic => {
                            if is_host {
                                score -= 1_000.0;
                                rationale = PlacementRationale::KvPlacementPolicy {
                                    preference: KvPlacementPreference::HostDynamic,
                                };
                            } else {
                                score += 1_000.0;
                            }
                        }
                        KvPlacementPreference::DeviceStatic => {
                            if !is_host {
                                score -= 1_000.0;
                                rationale = PlacementRationale::KvPlacementPolicy {
                                    preference: KvPlacementPreference::DeviceStatic,
                                };
                            } else {
                                score += 1_000.0;
                            }
                        }
                        KvPlacementPreference::Auto => {}
                    }
                }

                // Annotate explicit override / exclusion / capability fallback
                // rationales when higher-priority candidates were disqualified.
                if self.control.require_exclusive == Some(cand.ep) {
                    rationale = PlacementRationale::ExclusiveRequirement;
                } else if phase_ov.is_some()
                    && !matches!(
                        rationale,
                        PlacementRationale::KvPlacementPolicy { .. }
                            | PlacementRationale::BestCostModel { .. }
                    )
                {
                    rationale = PlacementRationale::PhaseOverride {
                        phase,
                        detail: format!("{rationale}"),
                    };
                }

                scored.push(ScoredCandidate {
                    cand,
                    cand_idx,
                    score,
                    compute_cost,
                    regime,
                    rationale,
                });
            }

            scored.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cand_idx.cmp(&b.cand_idx))
            });

            let best = scored[0].clone();
            let best_cand = best.cand;
            let best_idx = best.cand_idx;
            let best_score = best.score;
            let best_comp = best.compute_cost;
            let best_regime = best.regime;
            let mut best_rat = best.rationale;

            // If every higher-priority candidate (lower cand_idx) was rejected,
            // surface the exact reason in the rationale.
            let higher_rejected: Vec<String> = rejections
                .iter()
                .filter(|(ep, _)| {
                    self.candidates
                        .iter()
                        .position(|c| c.ep == *ep)
                        .is_some_and(|idx| idx < best_idx)
                })
                .map(|(_, r)| r.clone())
                .collect();
            if !higher_rejected.is_empty()
                && matches!(best_rat, PlacementRationale::PriorityFallback)
            {
                let excluded_higher = self.candidates[..best_idx]
                    .iter()
                    .find(|c| excluded.contains(&c.ep));
                best_rat = if let Some(ex) = excluded_higher {
                    PlacementRationale::ExcludedEpFallback { excluded_ep: ex.ep }
                } else {
                    PlacementRationale::CapabilityFallback {
                        rejected_eps: higher_rejected,
                    }
                };
            }

            let ranked_alternatives = scored
                .iter()
                .map(|s| (s.cand.ep, s.score, s.compute_cost, s.regime))
                .collect();

            for out in node.output_values() {
                value_producer_ep.insert(out, best_cand.ep);
            }
            decisions.insert(
                nid,
                NodeDecision {
                    ep: best_cand.ep,
                    pinned: self.control.require_exclusive.is_some(),
                    score: best_score,
                    compute_cost: best_comp,
                    regime: best_regime,
                    rationale: best_rat,
                    ranked_alternatives,
                },
            );
        }

        // Pass 1b: co-locate private helper nodes inside recognized declarative
        // IR regions (e.g. `DequantizeLinear -> [Transpose] -> MatMul`) onto
        // their anchor node's EP whenever eligible, so EPs receive the intact
        // standard pattern for local fusion (e.g. AffineMatMul / QNN QDQ).
        for &nid in &topo_order {
            let Some(anchor) = analyses[&nid].coplacement_anchor else {
                continue;
            };
            if decisions[&nid].pinned {
                continue;
            }
            let Some(anchor_ep) = decisions.get(&anchor).map(|d| d.ep) else {
                continue;
            };
            if decisions[&nid].ep == anchor_ep {
                continue;
            }
            if let Some(&(alt_ep, alt_score, alt_comp, alt_reg)) = decisions[&nid]
                .ranked_alternatives
                .iter()
                .find(|(ep, _, _, _)| *ep == anchor_ep)
            {
                let dec = decisions.get_mut(&nid).unwrap();
                dec.ep = alt_ep;
                dec.score = alt_score;
                dec.compute_cost = alt_comp;
                dec.regime = alt_reg;
                dec.rationale = PlacementRationale::HardwareCapabilityMatch {
                    detail: format!(
                        "co-located with recognized pattern anchor node#{} for intact EP fusion",
                        anchor.0
                    ),
                };
            }
        }

        // Pass 2: enforce per-EP resource budgets with deterministic
        // value-density spilling (lowest benefit-per-byte spills first).
        let mut spilled_nodes: HashMap<NodeId, (EpId, u64, u64)> = HashMap::new();
        let compute_ep_footprint = |ep: EpId,
                                    decisions: &HashMap<NodeId, NodeDecision>,
                                    trial_add: Option<NodeId>|
         -> (u64, u64, u64) {
            let cand = self.candidates.iter().find(|c| c.ep == ep).unwrap();
            let mut seen_inits: BTreeSet<ValueId> = BTreeSet::new();
            let mut weight_bytes = 0u64;
            let mut peak_activation_bytes = 0u64;
            let mut shared_saved = 0u64;

            let mut account_node = |nid: NodeId| {
                let analysis = &analyses[&nid];
                peak_activation_bytes =
                    peak_activation_bytes.max(analysis.structure.activation_bytes);
                for &iv in &analysis.initializer_values {
                    if seen_inits.insert(iv) {
                        weight_bytes = weight_bytes
                            .saturating_add(init_byte_sizes.get(&iv).copied().unwrap_or(0));
                    }
                }
            };

            for (&nid, dec) in decisions {
                if dec.ep == ep {
                    account_node(nid);
                }
            }
            if let Some(extra_nid) = trial_add
                && decisions.get(&extra_nid).is_none_or(|d| d.ep != ep)
            {
                account_node(extra_nid);
            }
            if let Some(group) = &self.control.shared_weight_group {
                let ns = cand.provider.shared_weight_namespace();
                let wids: Vec<WeightId> = seen_inits
                    .iter()
                    .filter_map(|v| init_weight_ids.get(v).copied())
                    .collect();
                shared_saved = group
                    .resident_weight_bytes_for_namespace(&ns, &wids)
                    .min(weight_bytes);
            }
            let net_weights = weight_bytes.saturating_sub(shared_saved);
            (
                net_weights.saturating_add(peak_activation_bytes),
                net_weights,
                shared_saved,
            )
        };

        // Iterate until every bounded EP fits within its budget.
        let max_spill_iters = topo_order.len().saturating_mul(self.candidates.len()) + 1;
        for _ in 0..max_spill_iters {
            let mut spilled_any = false;
            for cand in &self.candidates {
                let Some(budget) = effective_budgets.get(&cand.ep).copied().flatten() else {
                    continue;
                };
                let (total_used, _, _) = compute_ep_footprint(cand.ep, &decisions, None);
                if total_used <= budget {
                    continue;
                }

                // Collect spillable nodes currently assigned to `cand.ep` that
                // have an eligible fallback EP with room.
                let mut candidates_to_spill: Vec<(
                    NodeId,
                    usize,
                    EpId,
                    f64,
                    Option<Cost>,
                    RooflineRegime,
                )> = Vec::new();

                for (topo_idx, &nid) in topo_order.iter().enumerate() {
                    let dec = &decisions[&nid];
                    if dec.ep != cand.ep || dec.pinned {
                        continue;
                    }
                    let analysis = &analyses[&nid];
                    let (node_bytes, _) = node_incremental_bytes(cand, analysis);

                    // Evaluate trial-move footprint on `alt_ep` using the exact
                    // same initializer-deduplicating + peak-activation formula
                    // as final accounting so destinations already holding the
                    // weight are never spuriously rejected.
                    let best_fallback = dec.ranked_alternatives.iter().find_map(
                        |&(alt_ep, alt_score, alt_comp, alt_reg)| {
                            if alt_ep == cand.ep {
                                return None;
                            }
                            if let Some(alt_budget) =
                                effective_budgets.get(&alt_ep).copied().flatten()
                            {
                                let (trial_total, _, _) =
                                    compute_ep_footprint(alt_ep, &decisions, Some(nid));
                                if trial_total > alt_budget {
                                    return None;
                                }
                            }
                            let benefit = (alt_score - dec.score).max(0.0);
                            let density = benefit / (node_bytes.max(1) as f64);
                            Some((alt_ep, density, alt_comp, alt_reg))
                        },
                    );
                    if let Some((alt_ep, density, alt_comp, alt_reg)) = best_fallback {
                        candidates_to_spill
                            .push((nid, topo_idx, alt_ep, density, alt_comp, alt_reg));
                    }
                }

                if candidates_to_spill.is_empty() {
                    return Err(SessionError::Internal(format!(
                        "EP '{}' (EpId({})) requires {total_used} bytes which exceeds its budget of {budget} bytes, and no spillable nodes have an eligible fallback EP with available budget; raise max_device_bytes, add a fallback EP, or relax pin_region/require_exclusive constraints",
                        cand.provider.name(),
                        cand.ep.0
                    )));
                }

                // Spill the lowest benefit-per-byte node first (ties broken by
                // later topological order so earlier producer chains stay together).
                candidates_to_spill.sort_by(|a, b| {
                    a.3.partial_cmp(&b.3)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.1.cmp(&a.1))
                });
                let (spill_nid, _, target_ep, _, target_comp, target_reg) = candidates_to_spill[0];
                let target_cand = self.candidates.iter().find(|c| c.ep == target_ep).unwrap();

                let dec = decisions.get_mut(&spill_nid).unwrap();
                dec.ep = target_ep;
                dec.compute_cost = target_comp;
                dec.regime = target_reg;
                dec.rationale = PlacementRationale::BudgetFallback {
                    preferred_ep: cand.ep,
                    preferred_ep_name: cand.provider.name().to_string(),
                    required_bytes: total_used,
                    available_bytes: budget,
                    reason: format!(
                        "spilled lowest benefit-per-byte node to '{}'",
                        target_cand.provider.name()
                    ),
                };
                spilled_nodes.insert(spill_nid, (cand.ep, total_used, budget));
                spilled_any = true;
                break;
            }
            if !spilled_any {
                break;
            }
        }

        // Pass 3: assemble final convex partitions and deduplicated transfers
        // via `hetero::plan_assigned` (single partitioning mechanism).
        let node_placement: HashMap<NodeId, EpId> =
            decisions.iter().map(|(&nid, dec)| (nid, dec.ep)).collect();
        let heterogeneous =
            plan_assigned(planned_graph, legalized, &provider_slots, node_placement)?;
        let final_graph = heterogeneous.legalized_graph.as_deref().unwrap_or(graph);

        // Pass 4: build rich per-partition and per-EP summaries.
        let mut partition_records = Vec::with_capacity(heterogeneous.partitions.len());
        let mut total_time = Duration::ZERO;
        let mut all_partitions_timed = !heterogeneous.partitions.is_empty();
        let mut has_lower_bound = false;

        let mut ep_partition_counts: HashMap<EpId, usize> = HashMap::new();
        let mut ep_node_counts: HashMap<EpId, usize> = HashMap::new();
        let mut ep_spilled_counts: HashMap<EpId, usize> = HashMap::new();

        for (p_idx, part) in heterogeneous.partitions.iter().enumerate() {
            let cand = self
                .candidates
                .iter()
                .find(|c| c.ep == part.ep)
                .ok_or_else(|| {
                    SessionError::Internal(format!(
                        "missing EpCandidate for partition EpId({})",
                        part.ep.0
                    ))
                })?;

            let mut part_inits: BTreeSet<ValueId> = BTreeSet::new();
            let mut part_act_bytes = 0u64;
            let mut part_flops = 0u64;
            let mut has_flops = false;
            let mut part_traffic = 0u64;
            let mut part_comp_time = Duration::ZERO;
            let mut part_comp_bytes = 0u64;
            let mut part_comp_known = !part.nodes.is_empty();
            let mut part_comp_lb = false;
            let mut dominant_class = WorkloadClass::General;
            let mut dominant_weight = 0u64;
            let mut dominant_regime = RooflineRegime::Unknown;
            let mut partition_rationale: Option<PlacementRationale> = None;
            let mut has_spilled = false;

            for &nid in &part.nodes {
                let analysis = &analyses[&nid];
                let dec = &decisions[&nid];
                for &iv in &analysis.initializer_values {
                    part_inits.insert(iv);
                }
                part_act_bytes = part_act_bytes.max(analysis.structure.activation_bytes);
                part_traffic = part_traffic.saturating_add(analysis.structure.bytes_moved);
                if let Some(f) = analysis.structure.flops {
                    part_flops = part_flops.saturating_add(f);
                    has_flops = true;
                }
                if let Some(c) = dec.compute_cost {
                    part_comp_time += c.time;
                    part_comp_bytes = part_comp_bytes.saturating_add(c.memory_bytes);
                    part_comp_lb |= c.is_lower_bound;
                } else {
                    part_comp_known = false;
                }
                let node_importance = analysis
                    .structure
                    .weight_bytes
                    .saturating_add(analysis.structure.bytes_moved)
                    .max(1);
                if node_importance >= dominant_weight {
                    dominant_weight = node_importance;
                    dominant_class = analysis.workload_class;
                    dominant_regime = dec.regime;
                }
                if spilled_nodes.contains_key(&nid) {
                    has_spilled = true;
                    partition_rationale = Some(dec.rationale.clone());
                } else if partition_rationale.is_none() {
                    partition_rationale = Some(dec.rationale.clone());
                }
            }

            let part_weight_bytes: u64 = part_inits
                .iter()
                .map(|v| init_byte_sizes.get(v).copied().unwrap_or(0))
                .sum();
            let part_shared_saved = if let Some(group) = &self.control.shared_weight_group {
                let ns = cand.provider.shared_weight_namespace();
                let wids: Vec<WeightId> = part_inits
                    .iter()
                    .filter_map(|v| init_weight_ids.get(v).copied())
                    .collect();
                group
                    .resident_weight_bytes_for_namespace(&ns, &wids)
                    .min(part_weight_bytes)
            } else {
                0
            };

            let estimated_compute_cost = if part_comp_known {
                let cost = if part_comp_lb {
                    Cost::lower_bound(part_comp_time, part_comp_bytes)
                } else {
                    Cost::estimate(part_comp_time, part_comp_bytes)
                };
                total_time += cost.time;
                has_lower_bound |= cost.is_lower_bound;
                Some(cost)
            } else {
                all_partitions_timed = false;
                None
            };

            // Sum inbound transfer estimates for values entering this partition.
            let mut xfer_time = Duration::ZERO;
            let mut xfer_bytes = 0u64;
            let mut xfer_known = true;
            let mut xfer_lb = false;
            let mut any_xfer = false;
            for xfer in heterogeneous
                .transfers
                .iter()
                .filter(|t| t.to_ep == part.ep && part.inputs.contains(&t.value))
            {
                any_xfer = true;
                let val = final_graph.value(xfer.value);
                let elems = val
                    .shape()
                    .iter()
                    .try_fold(1u64, |acc, d| {
                        d.as_static().map(|n| acc.saturating_mul(n as u64))
                    })
                    .unwrap_or(1);
                let bytes = tensor_storage_bytes(val.dtype(), elems);
                if let Some(c) = self.estimate_transfer_between(
                    bytes,
                    xfer.from_ep,
                    xfer.from,
                    xfer.to_ep,
                    xfer.to,
                ) {
                    xfer_time += c.time;
                    xfer_bytes = xfer_bytes.saturating_add(c.memory_bytes);
                    xfer_lb |= c.is_lower_bound;
                } else {
                    xfer_known = false;
                }
            }
            let estimated_transfer_in_cost = if !any_xfer {
                Some(Cost::zero())
            } else if xfer_known {
                let cost = if xfer_lb {
                    Cost::lower_bound(xfer_time, xfer_bytes)
                } else {
                    Cost::estimate(xfer_time, xfer_bytes)
                };
                total_time += cost.time;
                has_lower_bound |= cost.is_lower_bound;
                Some(cost)
            } else {
                None
            };

            let arithmetic_intensity =
                (has_flops && part_traffic > 0).then_some(part_flops as f64 / part_traffic as f64);

            *ep_partition_counts.entry(part.ep).or_default() += 1;
            *ep_node_counts.entry(part.ep).or_default() += part.nodes.len();
            if has_spilled {
                *ep_spilled_counts.entry(part.ep).or_default() += 1;
            }

            partition_records.push(PartitionPlacementRecord {
                partition_index: p_idx,
                ep: part.ep,
                ep_name: cand.provider.name().to_string(),
                device: part.device,
                nodes: part.nodes.clone(),
                workload_class: dominant_class,
                estimated_compute_cost,
                estimated_transfer_in_cost,
                weight_bytes: part_weight_bytes,
                activation_bytes: part_act_bytes,
                shared_weight_bytes_saved: part_shared_saved,
                arithmetic_intensity,
                regime: dominant_regime,
                rationale: partition_rationale.unwrap_or(PlacementRationale::PriorityFallback),
            });
        }

        let ep_summaries = self
            .candidates
            .iter()
            .map(|cand| {
                let (total_assigned, net_weights, shared_saved) =
                    compute_ep_footprint(cand.ep, &decisions, None);
                let act = total_assigned.saturating_sub(net_weights);
                EpResourceSummary {
                    ep: cand.ep,
                    ep_name: cand.provider.name().to_string(),
                    device: cand.provider.device_id(),
                    budget_bytes: effective_budgets.get(&cand.ep).copied().flatten(),
                    assigned_weight_bytes: net_weights,
                    assigned_activation_bytes: act,
                    shared_weight_bytes_saved: shared_saved,
                    partition_count: ep_partition_counts.get(&cand.ep).copied().unwrap_or(0),
                    node_count: ep_node_counts.get(&cand.ep).copied().unwrap_or(0),
                    spilled_partition_count: ep_spilled_counts.get(&cand.ep).copied().unwrap_or(0),
                }
            })
            .collect();

        Ok(PlacementPlan {
            heterogeneous,
            partitions: partition_records,
            ep_summaries,
            total_estimated_time: all_partitions_timed.then_some(total_time),
            has_lower_bound_estimates: has_lower_bound,
            phase,
            kv_placement: kv_pref,
        })
    }

    fn evaluate_node_costs(
        &self,
        graph: &Graph,
        node_id: NodeId,
        cand: &EpCandidate,
        analysis: &NodeWorkloadAnalysis,
        value_producer_ep: &HashMap<ValueId, EpId>,
    ) -> (Option<Cost>, Option<Cost>, RooflineRegime) {
        let par = cand.hardware_profile.effective_parallelism();
        let eff_profile = self.effective_device_profile(cand);
        let detailed = PlacementCostModel::op_cost_detailed_with_profile(
            &analysis.structure,
            eff_profile,
            par,
        );
        let (compute_cost, regime) = match detailed {
            Some(est) => (Some(est.cost), est.regime),
            None => (None, RooflineRegime::Unknown),
        };

        let mut xfer_time = Duration::ZERO;
        let mut xfer_bytes = 0u64;
        let mut xfer_lb = false;
        let mut xfer_known = true;
        let mut any_xfer = false;

        for in_vid in graph.node(node_id).inputs().iter().flatten().copied() {
            let Some(&src_ep) = value_producer_ep.get(&in_vid) else {
                continue;
            };
            if src_ep == cand.ep {
                continue;
            }
            let Some(src_cand) = self.candidates.iter().find(|c| c.ep == src_ep) else {
                continue;
            };
            any_xfer = true;
            let val = graph.value(in_vid);
            let elems = val
                .shape()
                .iter()
                .try_fold(1u64, |acc, d| {
                    d.as_static().map(|n| acc.saturating_mul(n as u64))
                })
                .unwrap_or(1);
            let bytes = tensor_storage_bytes(val.dtype(), elems);
            if let Some(c) = self.estimate_transfer_between(
                bytes,
                src_ep,
                src_cand.provider.device_id(),
                cand.ep,
                cand.provider.device_id(),
            ) {
                xfer_time += c.time;
                xfer_bytes = xfer_bytes.saturating_add(c.memory_bytes);
                xfer_lb |= c.is_lower_bound;
            } else {
                xfer_known = false;
            }
        }

        let transfer_cost = if !any_xfer {
            Some(Cost::zero())
        } else if xfer_known {
            Some(if xfer_lb {
                Cost::lower_bound(xfer_time, xfer_bytes)
            } else {
                Cost::estimate(xfer_time, xfer_bytes)
            })
        } else {
            None
        };

        (compute_cost, transfer_cost, regime)
    }

    fn estimate_transfer_between(
        &self,
        bytes: u64,
        src_ep: EpId,
        src_device: DeviceId,
        dst_ep: EpId,
        dst_device: DeviceId,
    ) -> Option<Cost> {
        if src_ep == dst_ep {
            return Some(Cost::zero());
        }
        let src_topo = self
            .candidates
            .iter()
            .find(|c| c.ep == src_ep)
            .map(|c| c.hardware_profile.memory_topology);
        let dst_topo = self
            .candidates
            .iter()
            .find(|c| c.ep == dst_ep)
            .map(|c| c.hardware_profile.memory_topology);
        // Zero-copy transfer when both EPs share UnifiedHost physical RAM.
        if src_topo == Some(MemoryTopology::UnifiedHost)
            && dst_topo == Some(MemoryTopology::UnifiedHost)
        {
            return Some(Cost::zero());
        }
        self.cost_model.transfer_cost(
            bytes,
            &DeviceKey::from(src_device),
            &DeviceKey::from(dst_device),
            HostMemoryKind::Pinned,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_cost_model::{
        DeviceProfile, DynamicShapeSupport, MeasuredLinkState, MemoryBandwidth, QuantizationFormat,
        TransferProfile,
    };
    use onnx_runtime_ep_api::{
        DeviceBuffer, EpConfig, EpError, Fence, Kernel, KernelMatch, Result as EpResult,
    };
    use onnx_runtime_ir::{
        DataType, DeviceType, Dim, Node, Shape, TensorData, TensorLayout, WeightRef, static_shape,
    };
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};

    struct MockEp {
        name: String,
        device: DeviceId,
        supported_ops: BTreeSet<String>,
    }

    impl MockEp {
        fn new(name: &str, device: DeviceId, ops: &[&str]) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_string(),
                device,
                supported_ops: ops.iter().map(|s| (*s).to_string()).collect(),
            })
        }
    }

    impl ExecutionProvider for MockEp {
        fn name(&self) -> &str {
            &self.name
        }
        fn device_type(&self) -> DeviceType {
            self.device.device_type
        }
        fn device_id(&self) -> DeviceId {
            self.device
        }
        fn initialize(&mut self, _config: &EpConfig) -> EpResult<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            if self.supported_ops.contains(&op.op_type) {
                KernelMatch::Supported {
                    cost: onnx_runtime_ep_api::Cost::default(),
                    workspace_planning: onnx_runtime_ep_api::WorkspacePlanning::None,
                    required_input_layouts: None,
                    output_layouts: Vec::new(),
                }
            } else {
                KernelMatch::unsupported(format!("{} declines {}", self.name, op.op_type))
            }
        }
        fn get_kernel(
            &self,
            _op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            Err(EpError::NotInitialized)
        }
        fn allocate(&self, _size: usize, _alignment: usize) -> EpResult<DeviceBuffer> {
            Err(EpError::NotInitialized)
        }
        fn deallocate(&self, _buffer: DeviceBuffer) -> EpResult<()> {
            Ok(())
        }
        fn copy(&self, _src: &DeviceBuffer, _dst: &mut DeviceBuffer, _size: usize) -> EpResult<()> {
            Ok(())
        }
        fn copy_async(
            &self,
            _src: &DeviceBuffer,
            _dst: &mut DeviceBuffer,
            _size: usize,
        ) -> EpResult<Fence> {
            Ok(Fence::default())
        }
        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    fn zero_weight(dtype: DataType, dims: Vec<usize>) -> WeightRef {
        let elems: usize = dims.iter().product();
        let bytes = tensor_storage_bytes(dtype, elems as u64) as usize;
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            dims,
            vec![0u8; bytes],
        )))
    }

    fn make_two_matmul_graph(seq_len: usize, k: usize, n: usize) -> (Graph, NodeId, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, seq_len, k]));
        g.add_input(x);
        let w1 = g.create_named_value("w1", DataType::Float16, static_shape([k, n]));
        g.set_initializer(w1, zero_weight(DataType::Float16, vec![k, n]));
        let h = g.create_named_value("h", DataType::Float16, static_shape([1, seq_len, n]));
        let n1 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w1)],
            vec![h],
        ));
        let w2 = g.create_named_value("w2", DataType::Float16, static_shape([n, n]));
        g.set_initializer(w2, zero_weight(DataType::Float16, vec![n, n]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, seq_len, n]));
        let n2 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(h), Some(w2)],
            vec![y],
        ));
        g.add_output(y);
        (g, n1, n2)
    }

    fn calibrated_accel_and_cpu() -> (Vec<EpCandidate>, PlacementCostModel) {
        let accel_dev = DeviceId::new(DeviceType::Custom(1), 0);
        let cpu_dev = DeviceId::cpu();

        // Accelerator: high FP16 compute (10 TFLOP/s), moderate bandwidth (80 GB/s).
        // Ridge point = 10e12 / 80e9 = 125 FLOP/byte.
        let mut accel_rates = DeviceProfile::new("accel");
        accel_rates.memory_bandwidth = MemoryBandwidth::from_samples([(1, 80.0e9)]);
        accel_rates
            .compute_throughput
            .set(DataType::Float16, 10.0e12);
        accel_rates.launch_overhead = Some(Duration::from_micros(5));
        let accel_hw = EpHardwareProfile::from_device_profile(accel_rates)
            .with_dynamic_shape_support(DynamicShapeSupport::FixedOnly)
            .with_memory_topology(MemoryTopology::DiscreteDevice)
            .with_preferred_quantization([
                QuantizationFormat::Int4Block,
                QuantizationFormat::Int8Symmetric,
                QuantizationFormat::Float16,
            ])
            .with_dispatch_overhead(Duration::from_micros(10));

        // Host CPU: lower FP16 compute (0.5 TFLOP/s), higher DRAM bandwidth (160 GB/s)
        // for modeling bandwidth-vs-compute asymmetry cleanly.
        let mut cpu_rates = DeviceProfile::new("cpu");
        cpu_rates.memory_bandwidth = MemoryBandwidth::from_samples([(1, 160.0e9)]);
        cpu_rates.compute_throughput.set(DataType::Float16, 0.5e12);
        cpu_rates.launch_overhead = Some(Duration::from_micros(2));
        let cpu_hw = EpHardwareProfile::from_device_profile(cpu_rates)
            .with_dynamic_shape_support(DynamicShapeSupport::Full)
            .with_memory_topology(MemoryTopology::UnifiedHost);

        let accel_ep = MockEp::new(
            "accel_ep",
            accel_dev,
            &["MatMul", "Gather", "Attention", "Add"],
        );
        let cpu_ep = MockEp::new("cpu_ep", cpu_dev, &["MatMul", "Gather", "Attention", "Add"]);

        let mut model = PlacementCostModel::new();
        model.set_hardware_profile(DeviceKey::from(accel_dev), accel_hw.clone());
        model.set_hardware_profile(DeviceKey::from(cpu_dev), cpu_hw.clone());
        let link = TransferProfile {
            latency_base: Some(Duration::from_micros(5)),
            pinned_bandwidth: Some(32.0e9),
            pageable_bandwidth: Some(16.0e9),
            is_async_capable: true,
            measured_link_state: MeasuredLinkState::Active,
        };
        model.set_transfer_profile(
            DeviceKey::from(cpu_dev),
            DeviceKey::from(accel_dev),
            link.clone(),
        );
        model.set_transfer_profile(DeviceKey::from(accel_dev), DeviceKey::from(cpu_dev), link);

        let candidates = vec![
            EpCandidate::new(EpId(0), accel_ep, accel_hw),
            EpCandidate::new(EpId(1), cpu_ep, cpu_hw),
        ];
        (candidates, model)
    }

    #[test]
    fn arithmetic_intensity_places_prefill_on_compute_ep_and_decode_on_bandwidth_ep() {
        let (candidates, model) = calibrated_accel_and_cpu();

        // Prefill M=512: AI = 2*512^3 / (1.5 MiB) ≈ 170 FLOP/B > 125 FLOP/B ridge ->
        // genuinely compute-bound on accelerator (10 TFLOP/s vs 0.5 TFLOP/s).
        let (g_prefill, n1, n2) = make_two_matmul_graph(512, 512, 512);
        let plan_prefill = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 512 })
                    .latency_vs_memory_bias(1.0),
            )
            .plan(&g_prefill, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan_prefill.heterogeneous.node_placement[&n1], EpId(0));
        assert_eq!(plan_prefill.heterogeneous.node_placement[&n2], EpId(0));
        assert_eq!(
            plan_prefill.partitions[0].regime,
            RooflineRegime::ComputeBound
        );

        // Decode M=1: bandwidth-bound -> CPU (160 GB/s vs 80 GB/s).
        let (g_decode, d1, d2) = make_two_matmul_graph(1, 512, 512);
        let plan_decode = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Decode { batch_size: 1 })
                    .latency_vs_memory_bias(1.0),
            )
            .plan(&g_decode, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan_decode.heterogeneous.node_placement[&d1], EpId(1));
        assert_eq!(plan_decode.heterogeneous.node_placement[&d2], EpId(1));
        assert_eq!(
            plan_decode.partitions[0].regime,
            RooflineRegime::MemoryBound
        );
    }

    #[test]
    fn budget_constrained_spilling_emits_explicit_fallback_rationale() {
        let (candidates, model) = calibrated_accel_and_cpu();
        // Two FP16 [512, 512] weights = 512 KiB each + 256 KiB peak activation at M=128:
        // 1 MatMul requires 768 KiB (fits in 900 KiB); 2 MatMuls require 1280 KiB -> 1 spills!
        let (g, n1, n2) = make_two_matmul_graph(128, 512, 512);
        let gov = LedgerGovernor::new(LeaseLedger::new(900 * 1024, 16 * 1024 * 1024, 0));

        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_memory_governor(&gov)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 128 })
                    .latency_vs_memory_bias(1.0),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();

        let accel_count = [n1, n2]
            .iter()
            .filter(|n| plan.heterogeneous.node_placement[n] == EpId(0))
            .count();
        let cpu_count = [n1, n2]
            .iter()
            .filter(|n| plan.heterogeneous.node_placement[n] == EpId(1))
            .count();
        assert_eq!(
            accel_count, 1,
            "one MatMul fits within 900 KiB device budget"
        );
        assert_eq!(cpu_count, 1, "second MatMul must spill to fallback CPU EP");

        let spilled_part = plan
            .partitions
            .iter()
            .find(|p| matches!(p.rationale, PlacementRationale::BudgetFallback { .. }))
            .expect("spilled partition must carry BudgetFallback rationale");
        assert_eq!(spilled_part.ep, EpId(1));
        assert!(plan.summary().contains("budget fallback"));
    }

    #[test]
    fn dynamic_control_pin_exclude_exclusive_and_kv_placement_work() {
        let (candidates, model) = calibrated_accel_and_cpu();
        let (g, n1, n2) = make_two_matmul_graph(128, 256, 256);

        // Pin n2 explicitly to CPU while n1 stays on accelerator.
        let pinned_plan = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 128 })
                    .latency_vs_memory_bias(1.0)
                    .pin_region(RegionSelector::Nodes(BTreeSet::from([n2])), EpId(1)),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(pinned_plan.heterogeneous.node_placement[&n1], EpId(0));
        assert_eq!(pinned_plan.heterogeneous.node_placement[&n2], EpId(1));

        // Exclude EpId(0) -> everything moves to EpId(1).
        let excluded_plan = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(PlacementControl::new().exclude_ep(EpId(0)))
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(excluded_plan.heterogeneous.node_placement[&n1], EpId(1));
        assert_eq!(excluded_plan.heterogeneous.node_placement[&n2], EpId(1));

        // Dynamic shapes on FixedOnly EpId(0) with require_exclusive(EpId(0)) must fail closed!
        let mut g_dyn = Graph::new();
        g_dyn.set_opset_import("", 21);
        let sym = g_dyn.intern_symbol("seq_len");
        let dx = g_dyn.create_named_value(
            "x",
            DataType::Float16,
            vec![Dim::Static(1), Dim::Symbolic(sym), Dim::Static(64)],
        );
        g_dyn.add_input(dx);
        let dw = g_dyn.create_named_value("w", DataType::Float16, static_shape([64, 64]));
        g_dyn.set_initializer(dw, zero_weight(DataType::Float16, vec![64, 64]));
        let dy = g_dyn.create_named_value(
            "y",
            DataType::Float16,
            vec![Dim::Static(1), Dim::Symbolic(sym), Dim::Static(64)],
        );
        g_dyn.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(dx), Some(dw)],
            vec![dy],
        ));
        g_dyn.add_output(dy);

        let err = PlacementPlanner::new(candidates.clone())
            .with_cost_model(model.clone())
            .with_control(PlacementControl::new().require_exclusive(EpId(0)))
            .plan(&g_dyn, None, &OnnxLoadLimits::default())
            .expect_err("FixedOnly exclusive EP must reject dynamic shape graph");
        assert!(err.to_string().contains("FixedOnly"));

        // Without require_exclusive, dynamic shape graph cleanly falls back to CPU EpId(1).
        let dyn_plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .plan(&g_dyn, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(dyn_plan.partitions.len(), 1);
        assert_eq!(dyn_plan.partitions[0].ep, EpId(1));
    }

    #[test]
    fn shared_weight_group_credits_already_resident_weights_against_device_budget() {
        struct FakeDeviceWeight(usize);
        impl onnx_runtime_ep_api::SharedEpWeightArtifact for FakeDeviceWeight {
            fn byte_size(&self) -> usize {
                self.0
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let (candidates, model) = calibrated_accel_and_cpu();
        // Each FP16 [64, 64] weight = 8 KiB; M=512 peak activations = 128 KiB.
        // Without sharing: 2 MatMuls = 16 KiB weights + 128 KiB act = 144 KiB > 140 KiB budget.
        // With w1 (8 KiB) already shared & resident: net = 8 KiB + 128 KiB = 136 KiB <= 140 KiB!
        let (g, n1, n2) = make_two_matmul_graph(512, 64, 64);
        let store = WeightStore::new();

        // Pre-populate w1's WeightId as already resident on EpId(0) in the SharedWeightGroup.
        let group = SharedWeightGroup::new("shared-prefill-decode");
        let guard = group.attach_session("prefill");
        let w1_vid = g.node(n1).inputs()[1].unwrap();
        let w1_ref = &g.initializers()[&w1_vid];
        let w1_id = WeightId::from_digest(store.content_digest(w1_ref).unwrap());
        let ns = candidates[0].provider.shared_weight_namespace();
        group
            .get_or_compile_ep_weight::<_, EpError>(&guard, &ns, w1_id, || {
                Ok(Arc::new(FakeDeviceWeight(64 * 64 * 2)))
            })
            .unwrap();

        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 512 })
                    .latency_vs_memory_bias(1.0)
                    .max_device_bytes(EpId(0), 140 * 1024)
                    .with_shared_weight_group(group),
            )
            .plan(&g, Some(&store), &OnnxLoadLimits::default())
            .unwrap();

        assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(0));
        assert_eq!(plan.ep_summaries[0].shared_weight_bytes_saved, 64 * 64 * 2);
        assert_eq!(plan.ep_summaries[0].spilled_partition_count, 0);
    }

    #[test]
    fn qdq_region_coplaces_intact_and_isolates_via_graph_isolate_region() {
        let accel_dev = DeviceId::new(DeviceType::Custom(3), 0);
        let cpu_dev = DeviceId::cpu();

        let accel_hw = EpHardwareProfile::new("quant_accel")
            .with_memory_topology(MemoryTopology::DiscreteDevice)
            .with_preferred_quantization([QuantizationFormat::Int4Block]);
        let cpu_hw = EpHardwareProfile::new("host_cpu")
            .with_memory_topology(MemoryTopology::UnifiedHost)
            .with_preferred_quantization([QuantizationFormat::Float32]);

        let candidates = vec![
            EpCandidate::new(
                EpId(0),
                MockEp::new(
                    "accel_ep",
                    accel_dev,
                    &["DequantizeLinear", "Transpose", "MatMul"],
                ),
                accel_hw,
            ),
            EpCandidate::new(
                EpId(1),
                MockEp::new(
                    "cpu_ep",
                    cpu_dev,
                    &["DequantizeLinear", "Transpose", "MatMul", "Relu"],
                ),
                cpu_hw,
            ),
        ];

        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 32, 64]));
        g.add_input(x);
        let qw = g.create_named_value("qw", DataType::Int4, static_shape([64, 64]));
        g.set_initializer(qw, zero_weight(DataType::Int4, vec![64, 64]));
        let sc = g.create_named_value("sc", DataType::Float16, static_shape([64, 2]));
        g.set_initializer(sc, zero_weight(DataType::Float16, vec![64, 2]));
        let dq_out = g.create_named_value("dq", DataType::Float16, static_shape([64, 64]));
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(qw), Some(sc)],
            vec![dq_out],
        );
        dq.attributes
            .insert("axis".into(), onnx_runtime_ir::Attribute::Int(1));
        dq.attributes
            .insert("block_size".into(), onnx_runtime_ir::Attribute::Int(32));
        let dq_id = g.insert_node(dq);

        let wt_out = g.create_named_value("wt", DataType::Float16, static_shape([64, 64]));
        let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(dq_out)], vec![wt_out]);
        tr.attributes
            .insert("perm".into(), onnx_runtime_ir::Attribute::Ints(vec![1, 0]));
        let tr_id = g.insert_node(tr);

        let mm_out = g.create_named_value("mm", DataType::Float16, static_shape([1, 32, 64]));
        let mm_id = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(wt_out)],
            vec![mm_out],
        ));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 32, 64]));
        let relu_id = g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(mm_out)], vec![y]));
        g.add_output(y);

        let plan = PlacementPlanner::new(candidates)
            .with_control(
                PlacementControl::new().phase(ExecutionPhase::Prefill { token_count: 32 }),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();

        // Entire DequantizeLinear -> Transpose -> MatMul chain stays co-located on EpId(0);
        // Relu (unsupported on accel) falls back to EpId(1).
        assert_eq!(plan.heterogeneous.node_placement[&dq_id], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&tr_id], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&mm_id], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&relu_id], EpId(1));
        assert_eq!(plan.partitions.len(), 2);

        // Extract both partitions cleanly via Graph::isolate_region!
        let p0 = plan.isolate_partition(&g, 0).unwrap();
        let p1 = plan.isolate_partition(&g, 1).unwrap();
        assert_eq!(p0.num_nodes(), 3);
        assert_eq!(p1.num_nodes(), 1);
    }

    #[test]
    fn stale_value_region_selector_fails_closed_without_panicking() {
        let (candidates, model) = calibrated_accel_and_cpu();
        let (g, _, _) = make_two_matmul_graph(16, 64, 64);
        let err = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .pin_region(RegionSelector::ValueRegion(ValueId(9999)), EpId(0)),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .expect_err("stale ValueId selector must fail closed instead of panicking");
        assert!(err.to_string().contains("value#9999"), "{err}");
    }

    #[test]
    fn same_device_candidates_preserve_independent_calibration_profiles() {
        // Two providers on cpu:0 with distinct calibrated rates must NOT
        // overwrite each other in PlacementPlanner.
        let mut fast_dp = DeviceProfile::new("fast_cpu");
        fast_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 200.0e9)]);
        fast_dp.compute_throughput.set(DataType::Float16, 4.0e12);
        fast_dp.launch_overhead = Some(Duration::from_micros(1));

        let mut slow_dp = DeviceProfile::new("slow_cpu");
        slow_dp.memory_bandwidth = MemoryBandwidth::from_samples([(1, 20.0e9)]);
        slow_dp.compute_throughput.set(DataType::Float16, 0.1e12);
        slow_dp.launch_overhead = Some(Duration::from_micros(10));

        // Put slow first in priority order, fast second; fast must win on cost!
        let candidates = vec![
            EpCandidate::new(
                EpId(0),
                MockEp::new("slow_cpu", DeviceId::cpu(), &["MatMul"]),
                EpHardwareProfile::from_device_profile(slow_dp),
            ),
            EpCandidate::new(
                EpId(1),
                MockEp::new("fast_cpu", DeviceId::cpu(), &["MatMul"]),
                EpHardwareProfile::from_device_profile(fast_dp),
            ),
        ];
        let (g, n1, n2) = make_two_matmul_graph(64, 128, 128);
        let plan = PlacementPlanner::new(candidates)
            .with_control(PlacementControl::new().latency_vs_memory_bias(1.0))
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(1));
        assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(1));
    }

    #[test]
    fn spill_admission_reuses_shared_initializer_already_on_destination() {
        // Two MatMuls sharing the EXACT same 64 KiB weight initializer `w`:
        // n1 is pinned to EpId(1) (which has a 100 KiB budget: holds `w` 64 KiB + 16 KiB act = 80 KiB).
        // n2 initially prefers EpId(0) (which only has a 32 KiB budget -> must spill to EpId(1)).
        // Naive admission would add 80 KiB + 80 KiB = 160 KiB > 100 KiB and reject!
        // Exact trial-move accounting sees `w` is ALREADY on EpId(1) and activation peak stays 16 KiB
        // (total 80 KiB <= 100 KiB), so spilling succeeds!
        let (candidates, model) = calibrated_accel_and_cpu();
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 32, 128]));
        g.add_input(x);
        let w = g.create_named_value("shared_w", DataType::Float16, static_shape([128, 128]));
        g.set_initializer(w, zero_weight(DataType::Float16, vec![128, 128])); // 32 KiB
        let h = g.create_named_value("h", DataType::Float16, static_shape([1, 32, 128]));
        let n1 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![h],
        ));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 32, 128]));
        let n2 = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(h), Some(w)],
            vec![y],
        ));
        g.add_output(y);

        // w = 32 KiB, each MatMul act = 16 KiB -> total on EpId(1) with BOTH nodes = 48 KiB.
        // Give EpId(1) 52 KiB budget (< 2 * 48 KiB) and EpId(0) 16 KiB budget (cannot hold w).
        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model)
            .with_control(
                PlacementControl::new()
                    .phase(ExecutionPhase::Prefill { token_count: 32 })
                    .latency_vs_memory_bias(1.0)
                    .pin_region(RegionSelector::Nodes(BTreeSet::from([n1])), EpId(1))
                    .max_device_bytes(EpId(0), 16 * 1024)
                    .max_device_bytes(EpId(1), 52 * 1024),
            )
            .plan(&g, None, &OnnxLoadLimits::default())
            .unwrap();
        assert_eq!(plan.heterogeneous.node_placement[&n1], EpId(1));
        assert_eq!(plan.heterogeneous.node_placement[&n2], EpId(1));
    }
}
