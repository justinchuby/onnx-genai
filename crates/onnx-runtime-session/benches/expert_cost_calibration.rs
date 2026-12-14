//! Complete routed-expert calibration inputs, not an automatic placement policy.
//! Run release builds under the shared validation lock; compare independent arms.
use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
use onnx_runtime_ep_api::sources::ResourceMappingAdmission;
use onnx_runtime_ep_api::{
    ExecutionProvider, ExpertCachePolicy, ExpertCostEstimate, ExpertPlacementPolicy,
};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{DataType, TensorData, WeightRef};
use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    CapacityRange, HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor,
    ManagedAllocationState, MemoryAuthorityId, MemoryGovernor, MemoryLease, ProcessMemoryManager,
};

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use onnx_runtime_tracer::{TraceContext, TraceVerbosity};
use prost::Message;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{error::Error, path::PathBuf, sync::Arc, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone)]
struct Config {
    scenario: String,
    prime_rows: usize,
    qualification_only: bool,
    arm: String,
    route: String,
    owner: String,
    rows: usize,
    hidden: usize,
    intermediate: usize,
    iterations: usize,
    warmup: usize,
    arena_bytes: usize,
    cache_bytes: Option<u64>,
    eligible: Vec<usize>,
    output: PathBuf,
    trace: Option<PathBuf>,
    plugin: Option<PathBuf>,
}
fn reject(message: impl Into<String>) -> Box<dyn Error> {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.into()).into()
}
fn product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1usize, |n, &v| {
        n.checked_mul(v).ok_or_else(|| {
            reject("shape/allocation product overflows usize; reduce rows/hidden/intermediate")
        })
    })
}
impl Config {
    fn parse() -> Result<Self> {
        let mut c = Self {
            scenario: "standard".into(),
            prime_rows: 0,
            qualification_only: false,
            arm: "cpu".into(),
            route: "clustered".into(),
            owner: "same".into(),
            rows: 8,
            hidden: 48,
            intermediate: 48,
            iterations: 10,
            warmup: 3,
            arena_bytes: 64 << 20,
            cache_bytes: None,
            eligible: vec![1],
            output: PathBuf::new(),
            trace: None,
            plugin: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(key) = args.next() {
            if key == "--qualification-only" {
                c.qualification_only = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| reject(format!("{key} requires a value")))?;
            let number = || {
                value
                    .parse::<usize>()
                    .map_err(|e| reject(format!("{key}={value}: {e}")))
            };
            match key.as_str() {
                "--scenario" => c.scenario = value,
                "--prime-rows" => c.prime_rows = number()?,
                "--arm" => c.arm = value,
                "--route" => c.route = value,
                "--owner" => c.owner = value,
                "--rows" => c.rows = number()?,
                "--hidden" => c.hidden = number()?,
                "--intermediate" => c.intermediate = number()?,
                "--iterations" => c.iterations = number()?,
                "--warmup" => c.warmup = number()?,
                "--arena-mib" => c.arena_bytes = product(&[number()?, 1 << 20])?,
                "--cache-mib" => {
                    c.cache_bytes = Some(u64::try_from(product(&[number()?, 1 << 20])?)?)
                }
                "--eligible-experts" => {
                    c.eligible = value.split(',').enumerate().map(|(index, id)| {
                        id.parse::<usize>().map_err(|error| reject(format!(
                            "--eligible-experts entry {index} {id:?} is not a nonnegative expert ID: {error}; supply distinct ascending comma-separated IDs"
                        )))
                    }).collect::<Result<Vec<_>>>()?;
                }
                "--output" => c.output = value.into(),
                "--trace" => c.trace = Some(value.into()),
                "--plugin" => c.plugin = Some(value.into()),
                _ => {
                    return Err(reject(format!(
                        "unknown option {key}; expected --arm cpu|mlx --rows N --hidden N --intermediate N --iterations N --warmup N --arena-mib N --owner same|new --route clustered|sparse|dense --scenario standard|funded-window --prime-rows N --output PATH [--trace PATH] [--qualification-only] [--plugin PATH] [--cache-mib N] [--eligible-experts ID,ID,...]"
                    )));
                }
            }
        }
        if !matches!(c.arm.as_str(), "cpu" | "mlx")
            || !matches!(c.route.as_str(), "clustered" | "sparse" | "dense")
            || !matches!(c.owner.as_str(), "same" | "new")
        {
            return Err(reject(
                "invalid --arm/--route/--owner; expected cpu|mlx, clustered|sparse|dense, same|new",
            ));
        }
        if !matches!(c.scenario.as_str(), "standard" | "funded-window")
            || (c.prime_rows != 0
                && (c.scenario != "funded-window" || !c.prime_rows.is_multiple_of(4)))
            || (c.scenario == "funded-window" && c.warmup < 2)
            || (c.scenario == "standard" && c.route == "dense")
        {
            return Err(reject(
                "--scenario must be standard|funded-window; --prime-rows must be zero or a positive multiple of4 in funded-window; funded-window needs --warmup >=2 complete ABA rounds; dense route requires funded-window",
            ));
        }
        if c.rows == 0
            || !c.rows.is_multiple_of(4)
            || c.hidden == 0
            || !c.hidden.is_multiple_of(16)
            || c.intermediate == 0
            || !c.intermediate.is_multiple_of(16)
            || c.iterations == 0
            || c.warmup == 0
            || c.arena_bytes == 0
        {
            return Err(reject(
                "rows must be positive and divisible by 4; hidden/intermediate positive multiples of 16; iterations/warmup/arena-mib positive",
            ));
        }
        if c.eligible.is_empty() || c.eligible.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(reject(
                "--eligible-experts must be nonempty, distinct and ascending; supply comma-separated source expert IDs",
            ));
        }
        if c.cache_bytes == Some(0) {
            return Err(reject(
                "--cache-mib must be positive; omit it for the estimated-cost path",
            ));
        }
        if c.iterations > 100_000 || c.warmup > 100_000 {
            return Err(reject(
                "iterations/warmup exceed bounded 100000 samples; reduce the request",
            ));
        }
        // Coarse admission for the major fixture/oracle tensors, not RSS accounting.
        let estimate = product(&[c.hidden, c.intermediate, 3, 32])?
            .checked_add(product(&[
                c.rows.max(c.prime_rows),
                c.hidden.max(c.intermediate),
                64,
            ])?)
            .ok_or_else(|| reject("fixture estimate overflow"))?;
        if estimate > c.arena_bytes {
            return Err(reject(format!(
                "major fixture/oracle estimate {estimate} exceeds --arena-mib capacity {}; increase it or reduce shapes (not a process RSS limit)",
                c.arena_bytes
            )));
        }
        if c.output.as_os_str().is_empty()
            || c.output.exists()
            || c.trace
                .as_ref()
                .is_some_and(|p| p.exists() || p == &c.output)
        {
            return Err(reject(
                "--output and optional --trace must be distinct fresh paths; existing results will not be overwritten",
            ));
        }
        if c.qualification_only && c.trace.is_none() {
            return Err(reject(
                "--qualification-only requires --trace PATH for the independent Full qualification; no measurement owners will run",
            ));
        }
        if [
            "ONNXRUNTIME_EP_MLX_TRACE",
            "ONNX_GENAI_PROFILE_OPS",
            "ONNXRUNTIME_EP_MLX_EXPERIMENTAL_BLOCK16_GEMV",
            "ONNXRUNTIME_EP_MLX_NO_COMPILE",
            "ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE",
            "ONNXRUNTIME_EP_MLX_NO_EXACT_QGEMV",
        ]
        .into_iter()
        .any(|key| {
            std::env::var_os(key).is_some()
                && !(key == "ONNXRUNTIME_EP_MLX_TRACE" && c.qualification_only)
        }) {
            return Err(reject(
                "clear profiler/experimental flags; MLX native trace is permitted only with --qualification-only --trace PATH, never in the measurement process",
            ));
        }
        if c.plugin.is_none() {
            return Err(reject(
                "both CPU and MLX arms require --plugin pointing to the same production resource-enabled library; CPU selects the native branch of that same routed dispatch kernel",
            ));
        }
        Ok(c)
    }
    fn targets(&self, expert: usize) -> bool {
        self.arm == "mlx" && self.eligible.binary_search(&expert).is_ok()
    }
    fn eligible_rows(&self, populations: &std::collections::BTreeMap<usize, usize>) -> usize {
        self.eligible
            .iter()
            .map(|id| populations.get(id).copied().unwrap_or(0))
            .sum()
    }
}
struct Files(PathBuf);
impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
struct Data {
    graph: onnx_runtime_ir::Graph,
    banks: [onnx_runtime_ir::ValueId; 2],
    inputs: Vec<(String, Tensor)>,
    selected: onnx_runtime_ir::ValueId,
}
fn data(c: &Config) -> Result<Data> {
    let f = fixture_banks(c.rows, c.hidden, c.intermediate, [None, None]);
    let mut inputs = Vec::new();
    for &id in &f.graph.inputs {
        let v = f.graph.value(id);
        let name = v
            .name
            .clone()
            .ok_or_else(|| reject("fixture input has no name"))?;
        let shape = onnx_runtime_ir::as_static_shape(&v.shape)
            .ok_or_else(|| reject("fixture input shape is not static"))?;
        let count = product(&shape)?;
        let tensor = if v.dtype == DataType::Float32 {
            let values = (0..count)
                .map(|n| {
                    if name == "router" {
                        let row = n / 3;
                        let picked = if c.route == "dense" {
                            true
                        } else if c.route == "clustered" {
                            row < c.rows / 4
                        } else {
                            row % 4 == 0
                        };
                        match n % 3 {
                            0 => 4.,
                            1 => {
                                if picked {
                                    3.
                                } else {
                                    -2.
                                }
                            }
                            _ => {
                                if picked {
                                    -2.
                                } else {
                                    3.
                                }
                            }
                        }
                    } else if name.starts_with('s') {
                        (1 + n % 3 + n / (count / 3)) as f32 / 128.
                    } else {
                        (n % 11) as f32 / 64. - 0.0625
                    }
                })
                .collect::<Vec<_>>();
            Tensor::from_f32(&shape, &values)?
        } else {
            let values = (0..count)
                .map(|n| {
                    if name.starts_with('z') {
                        0x77
                    } else {
                        0x88 + (n % 2 + n / (count / 3)) as u8
                    }
                })
                .collect::<Vec<_>>();
            Tensor::from_raw(v.dtype, shape, &values)?
        };
        inputs.push((name, tensor));
    }
    let experts = inputs
        .iter()
        .find(|(name, _)| name == "w1")
        .and_then(|(_, tensor)| tensor.shape.first())
        .copied()
        .ok_or_else(|| {
            reject("fixture gate bank has no expert dimension; preserve the complete source bank")
        })?;
    if c.eligible.last().is_some_and(|&id| id >= experts) {
        return Err(reject(format!(
            "--eligible-experts {:?} exceeds source bank with {experts} experts; supply IDs below {experts}",
            c.eligible
        )));
    }
    Ok(Data {
        graph: f.graph,
        banks: f.banks,
        inputs,
        selected: f.selected,
    })
}
fn files(data: &Data, c: &Config, owner: usize) -> Result<Files> {
    let dir = std::env::temp_dir().join(format!(
        "nxrt-expert-calibration-{}-{}-{owner}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    let files = Files(dir);
    let mut graph = if c.scenario == "funded-window" {
        dynamic_routed_graph(data)?
    } else {
        data.graph.clone()
    };
    let ids = graph
        .inputs
        .iter()
        .copied()
        .filter(|id| {
            matches!(
                graph.value(*id).name.as_deref(),
                Some("w1" | "s1" | "z1" | "w2" | "s2" | "z2")
            )
        })
        .collect::<Vec<_>>();
    if ids.len() != 6 {
        return Err(reject(
            "fixture must expose exactly six immutable bank inputs",
        ));
    }
    for &id in &ids {
        let v = graph.value(id);
        let name = v.name.as_ref().ok_or_else(|| reject("unnamed bank"))?;
        let t = &data
            .inputs
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| reject("bank input missing"))?
            .1;
        let dtype = v.dtype;
        let shape = onnx_runtime_ir::as_static_shape(&v.shape)
            .ok_or_else(|| reject("bank shape unknown"))?;
        let bytes = t.as_bytes().to_vec();
        graph.initializers.insert(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
        );
    }
    graph.set_inputs(
        graph
            .inputs
            .iter()
            .copied()
            .filter(|id| !ids.contains(id))
            .collect(),
    );
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))?;
    // 64KiB alignment is a multiple of Apple 16KiB and ordinary 4KiB pages.
    // Payload tail is padded, while external_data length remains the exact view.
    const PAGE: usize = 65536;
    for t in &mut model
        .graph
        .as_mut()
        .ok_or_else(|| reject("encoded graph missing"))?
        .initializer
    {
        if !matches!(t.name.as_str(), "w1" | "s1" | "z1" | "w2" | "s2" | "z2") {
            continue;
        }
        let filename = format!("{}.bin", t.name);
        let len = t.raw_data.len();
        let padded = len
            .checked_add(PAGE - 1)
            .and_then(|v| v.checked_div(PAGE))
            .and_then(|v| v.checked_mul(PAGE))
            .and_then(|v| v.checked_add(PAGE))
            .ok_or_else(|| reject("external bank padding overflow"))?;
        if padded > c.arena_bytes {
            return Err(reject(
                "padded bank exceeds --arena-mib; increase capacity or reduce shape",
            ));
        }
        let mut bytes = vec![0; padded];
        bytes[PAGE..PAGE + len].copy_from_slice(&t.raw_data);
        std::fs::write(files.0.join(&filename), bytes)?;
        t.raw_data.clear();
        t.data_location = 1;
        t.external_data = [
            ("location", filename),
            ("offset", PAGE.to_string()),
            ("length", len.to_string()),
        ]
        .into_iter()
        .map(
            |(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto {
                key: key.into(),
                value,
            },
        )
        .collect();
    }
    std::fs::write(files.0.join("model.onnx"), model.encode_to_vec())?;
    Ok(files)
}
// Benchmark-local observation of the actual issuer; no credit is fabricated.
struct WorkspaceIssuer {
    inner: LedgerGovernor,
    records: std::sync::Mutex<Vec<Value>>,
}
impl WorkspaceIssuer {
    fn record(&self, minimum: u64, preferred: u64, granted: Option<u64>) {
        self.records.lock().expect("benchmark issuer records poisoned").push(
            json!({"minimum_bytes":minimum,"preferred_bytes":preferred,"granted_bytes":granted}),
        );
    }
}
impl MemoryGovernor for WorkspaceIssuer {
    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.inner.authority_id(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        let result = self.inner.reserve(tier, bytes, role, holder);
        if matches!(role, MemoryRole::Workspace { .. }) {
            self.record(bytes, bytes, result.as_ref().ok().map(MemoryLease::bytes));
        }
        result
    }
    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: CapacityRange,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<Option<MemoryLease>, MemoryError> {
        let result = self.inner.try_reserve_range(tier, capacity, role, holder);
        if matches!(role, MemoryRole::Workspace { .. }) {
            self.record(
                capacity.minimum(),
                capacity.preferred(),
                result
                    .as_ref()
                    .ok()
                    .and_then(|x| x.as_ref())
                    .map(MemoryLease::bytes),
            );
        }
        result
    }
    fn pressure_registry(
        &self,
        tier: Tier,
    ) -> Option<onnx_runtime_memory_governor::PressureRegistry> {
        self.inner.pressure_registry(tier)
    }
    fn reserve_mapped_allowance(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<onnx_runtime_memory_governor::MappedAllowance, MemoryError> {
        self.inner
            .reserve_mapped_allowance(tier, bytes, role, holder)
    }
    fn register_reclaimable_mapped_holder(
        &self,
        holder: &Arc<dyn onnx_runtime_memory_governor::ReclaimableMappedHolder>,
    ) -> std::result::Result<onnx_runtime_memory_governor::MappedHolderRegistration, MemoryError>
    {
        self.inner.register_reclaimable_mapped_holder(holder)
    }
    fn prepare_mapped_growth(
        &self,
        requester: &onnx_runtime_memory_governor::MappedAllowance,
        bytes: u64,
    ) -> std::result::Result<onnx_runtime_memory_governor::MappedGrowthGrant, MemoryError> {
        self.inner.prepare_mapped_growth(requester, bytes)
    }
    fn mapped_growth_metrics(&self) -> Option<onnx_runtime_memory_governor::MappedGrowthMetrics> {
        self.inner.mapped_growth_metrics()
    }
    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        // An accomplished commitment is not another reserve attempt. Preserve
        // the real ledger behavior and do not count it as a workspace request.
        self.inner.record_committed(tier, bytes, role, holder)
    }
    fn oversubscribed_bytes(&self, tier: Tier) -> u64 {
        self.inner.oversubscribed_bytes(tier)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.inner.used(tier)
    }
}
struct SessionCase {
    session: InferenceSession,
    manager: ProcessMemoryManager,
    governor: Arc<WorkspaceIssuer>,
}
impl std::ops::Deref for SessionCase {
    type Target = InferenceSession;
    fn deref(&self) -> &Self::Target {
        &self.session
    }
}
impl std::ops::DerefMut for SessionCase {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.session
    }
}
impl SessionCase {
    // Called only outside Session.run timing. These are real manager identities,
    // not addresses/requested capacities. Step returns its loan to this pool.
    fn snapshot(&self) -> Result<Value> {
        let snapshot = self.manager.snapshot()?;
        let mut pools = Vec::new();
        for allocation in snapshot
            .allocations
            .iter()
            .filter(|a| matches!(a.role, MemoryRole::Workspace { .. }))
        {
            if allocation.state != ManagedAllocationState::Live
                || allocation.physical_bytes.is_none()
                || allocation.charged_bytes == 0
            {
                return Err(reject(
                    "Host workspace manager record is not a live funded physical allocation; reject this benchmark qualification",
                ));
            }
            pools.push(json!({"allocation_identity":format!("{:?}",allocation.identity),"binding_identity":format!("{:?}",allocation.binding),"state":"Live","physical_bytes":allocation.physical_bytes,"charged_bytes":allocation.charged_bytes,"authority":format!("{:?}",allocation.authority),"role":format!("{:?}",allocation.role)}));
        }
        let records = self
            .governor
            .records
            .lock()
            .map_err(|_| reject("benchmark issuer records poisoned"))?;
        Ok(
            json!({"workspace_allocations":pools,"issuer_calls":records.len(),"issuer_requests_and_grants":*records,"scope":"actual Host pool records; no hard RSS, GPU residency or per-Run Session-private slot claim"}),
        )
    }
}
fn dynamic_routed_graph(data: &Data) -> Result<onnx_runtime_ir::Graph> {
    use onnx_runtime_ir::{Dim, Graph, Node, NodeId};
    let mut source = data.graph.clone();
    onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion
        .run(&mut source, &PassContext::new())?;
    onnx_runtime_optimizer::routed_moe::RoutedMoeFusion.run(&mut source, &PassContext::new())?;
    let nodes = source
        .nodes
        .values()
        .filter(|n| {
            n.domain == onnx_runtime_ir::RUNTIME_DOMAIN
                && n.op_type == onnx_runtime_ir::routed_moe::OP
        })
        .collect::<Vec<_>>();
    if nodes.len() != 1 {
        return Err(reject(
            "cold production fusion must produce exactly one Routed node before dynamic export",
        ));
    }
    let node = nodes[0];
    let mut graph = Graph::new();
    let axis = graph.intern_symbol("N");
    graph.opset_imports = source.opset_imports.clone();
    let mut inputs = Vec::new();
    for input in &node.inputs {
        let id = input
            .ok_or_else(|| reject("dynamic fixture Routed boundary contains an absent input"))?;
        let value = source.value(id);
        let name = value
            .name
            .as_ref()
            .ok_or_else(|| reject("dynamic fixture boundary unnamed"))?;
        let mut shape = value.shape.clone();
        if name == "x" {
            shape[1] = Dim::Symbolic(axis);
        }
        if name == "router" {
            shape[0] = Dim::Symbolic(axis);
        }
        let id = graph.create_named_value(name, value.dtype, shape);
        graph.add_input(id);
        inputs.push(Some(id));
    }
    let output_id = node.outputs.first().copied().flatten().ok_or_else(|| {
        reject("cold fused Routed node has no output value; cannot export dynamic benchmark graph")
    })?;
    let value = source.value(output_id);
    let mut shape = value.shape.clone();
    shape[1] = Dim::Symbolic(axis);
    let output = graph.create_named_value("y", value.dtype, shape);
    let mut lowered = Node::new(NodeId(0), &node.op_type, inputs, vec![output]);
    lowered.domain = node.domain.clone();
    lowered.attributes = node.attributes.clone();
    graph.insert_node(lowered);
    graph.add_output(output);
    Ok(graph)
}
struct Workload {
    rows: usize,
    route: String,
    inputs: [Vec<(String, Tensor)>; 2],
    expected: [Vec<f32>; 2],
    populations: [std::collections::BTreeMap<usize, usize>; 2],
}
fn workload(c: &Config, rows: usize, route: &str, banks: &Data) -> Result<Workload> {
    let mut local = c.clone();
    local.rows = rows;
    local.route = route.into();
    let data = data(&local)?;
    for name in ["w1", "s1", "z1", "w2", "s2", "z2"] {
        let a = &data
            .inputs
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| reject("oracle bank missing"))?
            .1;
        let b = &banks
            .inputs
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| reject("serialized bank missing"))?
            .1;
        if a.dtype != b.dtype || a.shape != b.shape || a.as_bytes() != b.as_bytes() {
            return Err(reject(
                "runtime-shape oracle changed external bank bytes or metadata",
            ));
        }
    }
    let mut graph = unfused_reference(&data.graph, data.banks);
    let selected = graph.outputs.len();
    graph.add_output(data.selected);
    let mut oracle = InferenceSession::from_graph(graph)?;
    let inputs = [
        runtime_inputs(&data, &local, 0)?,
        runtime_inputs(&data, &local, 1)?,
    ];
    let mut expected = Vec::new();
    let mut populations = Vec::new();
    for runtime in &inputs {
        let args = data
            .inputs
            .iter()
            .map(|(name, t)| {
                (
                    name.as_str(),
                    runtime
                        .iter()
                        .find(|(n, _)| n == name)
                        .map_or(t, |(_, t)| t),
                )
            })
            .collect::<Vec<_>>();
        let output = oracle.run(&args)?;
        let mut counts = std::collections::BTreeMap::new();
        for id in output[selected].to_vec_i64() {
            let expert = usize::try_from(id).map_err(|_| {
                reject("independent TopK oracle returned an invalid negative expert ID")
            })?;
            *counts.entry(expert).or_insert(0usize) += 1;
        }
        let expected_rows = if route == "dense" { rows } else { rows / 4 };
        if counts.get(&1).copied().unwrap_or(0) != expected_rows {
            return Err(reject(
                "independent standard TopK row population disagrees with requested route",
            ));
        }
        populations.push(counts);
        let reference = output[0].to_vec_f32();
        let peak = reference.iter().map(|v| v.abs()).fold(0f32, f32::max);
        if reference.is_empty()
            || reference.iter().any(|v| !v.is_finite())
            || peak <= 100. * ORACLE_ABS_TOLERANCE
        {
            return Err(reject(
                "independent standard oracle must be finite and nontrivial; zero alternative must fail",
            ));
        }
        let zero = Tensor::from_f32(&output[0].shape, &vec![0.; reference.len()])?;
        if check(&[zero], &reference).is_ok() {
            return Err(reject(
                "all-zero negative control unexpectedly passed independent oracle",
            ));
        }
        expected.push(reference);
    }
    if !expected[0]
        .iter()
        .zip(&expected[1])
        .any(|(a, b)| (a - b).abs() > ORACLE_ABS_TOLERANCE + ORACLE_REL_TOLERANCE * b.abs())
    {
        return Err(reject(
            "A/B input variants do not produce independently distinguishable outputs",
        ));
    }
    Ok(Workload {
        rows,
        route: route.into(),
        inputs,
        populations: populations
            .try_into()
            .map_err(|_| reject("oracle must produce exactly A/B route populations"))?,
        expected: expected
            .try_into()
            .map_err(|_| reject("oracle must produce exactly A/B references"))?,
    })
}

fn bank_manifest(files: &Files) -> Result<Value> {
    let bytes = std::fs::read(files.0.join("model.onnx"))?;
    let model = onnx_runtime_loader::proto::onnx::ModelProto::decode(bytes.as_slice())?;
    let mut banks = Vec::new();
    for tensor in model
        .graph
        .as_ref()
        .ok_or_else(|| reject("serialized model has no graph"))?
        .initializer
        .iter()
        .filter(|t| matches!(t.name.as_str(), "w1" | "s1" | "z1" | "w2" | "s2" | "z2"))
    {
        let properties = tensor
            .external_data
            .iter()
            .map(|p| (p.key.as_str(), p.value.as_str()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let location = properties
            .get("location")
            .ok_or_else(|| reject("external bank location missing"))?;
        let offset = properties
            .get("offset")
            .ok_or_else(|| reject("external bank offset missing"))?
            .parse::<usize>()?;
        let length = properties
            .get("length")
            .ok_or_else(|| reject("external bank length missing"))?
            .parse::<usize>()?;
        let payload = std::fs::read(files.0.join(location))?;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| reject("bank extent overflow"))?;
        let view = payload
            .get(offset..end)
            .ok_or_else(|| reject("external bank view exceeds actual file"))?;
        if tensor.data_location != 1 || !tensor.raw_data.is_empty() {
            return Err(reject("bank must remain a true external initializer"));
        }
        banks.push(json!({"name":tensor.name,"dtype":tensor.data_type,"shape":tensor.dims,"location":location,"view_offset":offset,"view_bytes":length,"file_bytes":payload.len(),"file_sha256":format!("{:x}",Sha256::digest(&payload)),"view_sha256":format!("{:x}",Sha256::digest(view))}));
    }
    if banks.len() != 6 {
        return Err(reject(
            "serialized model must preserve exactly six true external banks",
        ));
    }
    Ok(json!(banks))
}
fn session(c: &Config, files: &Files) -> Result<SessionCase> {
    let manager = ProcessMemoryManager::new()?;
    let host_limit = u64::try_from(c.arena_bytes)?
        .checked_mul(8)
        .ok_or_else(|| reject("host capacity overflow"))?;
    let governor = Arc::new(WorkspaceIssuer {
        records: std::sync::Mutex::new(Vec::new()),
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            host_limit,
            0,
        )),
    });
    let pool = HostWorkspacePool::governed(&manager, governor.clone())?;
    let host = Arc::new(CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, governor.clone())?)?
            .with_workspace_pool(pool)?,
    )?);
    let domain = host
        .resource_domain()
        .ok_or_else(|| reject("CPU host planning domain absent"))?
        .clone();
    let funding = domain.funding(DeviceKey::HOST)?;
    let path = c
        .plugin
        .as_ref()
        .ok_or_else(|| reject("both arms require --plugin"))?;
    let (provider, resources): (Arc<dyn ExecutionProvider>, Arc<ExecutionResources>) = {
        let factory = onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(path)?;
        let scopes = [
            ResourceClass::Weights,
            ResourceClass::SessionWorkspace,
            ResourceClass::StepWorkspace,
        ]
        .into_iter()
        .map(|class| {
            factory.prepare_scope(
                &funding,
                class,
                onnx_runtime_ep_api::CapacityRange::exact(c.arena_bytes as u64),
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
        let resources = Arc::new(ExecutionResources::new(domain, scopes)?);
        let plugin = Arc::new(PluginExecutionProvider::new(
            onnx_runtime_session::plugin_interop::NativePluginSpec::host(
                path.clone(),
                None,
                "mlx_expert_calibration",
                "mlx",
                Default::default(),
                onnx_runtime_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )?,
            host.clone(),
        )?);
        let (cpu, target) = if c.arm == "cpu" {
            (ExpertCostEstimate::new(0, 0), ExpertCostEstimate::new(1, 1))
        } else {
            (ExpertCostEstimate::new(1, 1), ExpertCostEstimate::new(0, 0))
        };
        let placement = if let Some(bytes) = c.cache_bytes {
            ExpertPlacementPolicy::Cached(ExpertCachePolicy::new(
                if c.arm == "cpu" { 1 } else { bytes },
                0.0,
                c.rows.max(c.prime_rows),
            )?)
        } else {
            ExpertPlacementPolicy::EstimatedCosts { cpu, target }
        };
        let provider =
            host.fork_with_expert_body_provider(plugin, c.eligible.clone(), placement)?;
        (provider, resources)
    };
    let builder = InferenceSession::builder()
        .model(files.0.join("model.onnx"))
        .execution_provider(provider)
        .external_weight_mapping_admission(Arc::new(ResourceMappingAdmission::new(funding)?))
        .option("optimization", "none");
    let mut session = builder.execution_resources(resources).build()?;
    // Explicit per-Session tracing-off contract for every timed owner.
    // The separate qualification Session replaces this with local Full.
    session.set_trace_context(TraceContext::noop());
    if !session.graph().nodes.values().any(|n| {
        n.domain == onnx_runtime_ir::RUNTIME_DOMAIN && n.op_type == onnx_runtime_ir::routed_moe::OP
    }) {
        return Err(reject(
            "loaded Session has no routed expert node; requested calibration path was not retained",
        ));
    }
    Ok(SessionCase {
        session,
        manager,
        governor,
    })
}
#[cfg(unix)]
fn process_cpu_ns() -> Result<u64> {
    // SAFETY: getrusage writes the live, correctly sized output structure.
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // SAFETY: successful getrusage initialized the structure.
    let usage = unsafe { usage.assume_init() };
    let seconds = i128::from(usage.ru_utime.tv_sec) + i128::from(usage.ru_stime.tv_sec);
    let micros = i128::from(usage.ru_utime.tv_usec) + i128::from(usage.ru_stime.tv_usec);
    Ok(u64::try_from(seconds * 1_000_000_000 + micros * 1000)?)
}
#[cfg(not(unix))]
fn process_cpu_ns() -> Result<u64> {
    Err(reject(
        "process CPU sampling currently requires Unix getrusage; this bench does not substitute wall time",
    ))
}
fn runtime_inputs(data: &Data, c: &Config, variant: usize) -> Result<Vec<(String, Tensor)>> {
    data.inputs
        .iter()
        .filter(|(n, _)| n == "x" || n == "router")
        .map(|(n, t)| {
            if n == "x" {
                let values = t
                    .to_vec_f32()
                    .into_iter()
                    .map(|v| v + variant as f32 / 64.)
                    .collect::<Vec<_>>();
                Ok((n.clone(), Tensor::from_f32(&t.shape, &values)?))
            } else if variant == 1 && c.scenario == "standard" {
                let values = (0..c.rows * 3)
                    .map(|index| {
                        let row = index / 3;
                        let picked = if c.route == "clustered" {
                            row % 4 == 0
                        } else {
                            row < c.rows / 4
                        };
                        match index % 3 {
                            0 => 4.,
                            1 => {
                                if picked {
                                    3.
                                } else {
                                    -2.
                                }
                            }
                            _ => {
                                if picked {
                                    -2.
                                } else {
                                    3.
                                }
                            }
                        }
                    })
                    .collect::<Vec<_>>();
                Ok((n.clone(), Tensor::from_f32(&t.shape, &values)?))
            } else {
                Ok((n.clone(), t.clone()))
            }
        })
        .collect()
}
fn run(session: &mut InferenceSession, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
    Ok(session.run(
        &inputs
            .iter()
            .map(|(n, t)| (n.as_str(), t))
            .collect::<Vec<_>>(),
    )?)
}
const ORACLE_ABS_TOLERANCE: f32 = 1e-8;
const ORACLE_REL_TOLERANCE: f32 = 2e-5;

fn check(actual: &[Tensor], expected: &[f32]) -> Result<()> {
    let got = actual
        .first()
        .ok_or_else(|| reject("session returned no output"))?
        .to_vec_f32();
    if got.len() != expected.len() {
        return Err(reject(
            "output length differs from independent unfused oracle",
        ));
    }
    for (index, (a, b)) in got.iter().zip(expected).enumerate() {
        if !a.is_finite()
            || !b.is_finite()
            || (a - b).abs() > ORACLE_ABS_TOLERANCE + ORACLE_REL_TOLERANCE * b.abs()
        {
            return Err(reject(format!(
                "numerical oracle mismatch at {index}: got {a}, expected {b}"
            )));
        }
    }
    Ok(())
}
fn measure(
    session: &mut InferenceSession,
    inputs: &[(String, Tensor)],
    phase: &str,
    owner: usize,
    iteration: usize,
    variant: usize,
) -> Result<(Value, Vec<Tensor>)> {
    let borrowed = inputs
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<_>>();
    let cpu = process_cpu_ns()?;
    let start = Instant::now();
    let outputs = session.run(&borrowed)?; // Host outputs: each call completes before timer stop.
    let wall = start.elapsed().as_nanos();
    let cpu = process_cpu_ns()?
        .checked_sub(cpu)
        .ok_or_else(|| reject("process CPU clock moved backwards"))?;
    Ok((
        json!({"phase":phase,"owner":owner,"iteration":iteration,"variant":variant,"wall_ns":wall.to_string(),"process_cpu_ns":cpu}),
        outputs,
    ))
}
fn execute(c: &Config) -> Result<Value> {
    let oracle_cpu = process_cpu_ns()?;
    let oracle_start = Instant::now();
    let fixture = data(c)?;
    // Each runtime geometry gets a separate unfused standard graph and oracle;
    // only bank bytes/metadata are shared. No dynamic standard-match claim.
    let current = workload(c, c.rows, &c.route, &fixture)?;
    let clustered = workload(c, c.rows, "clustered", &fixture)?;
    let prime = if c.prime_rows > 0 {
        Some(workload(c, c.prime_rows, &c.route, &fixture)?)
    } else {
        None
    };
    let oracle_setup = json!({"wall_ns":oracle_start.elapsed().as_nanos().to_string(),"process_cpu_ns":process_cpu_ns()?.checked_sub(oracle_cpu).ok_or_else(||reject("process CPU moved backwards"))?,"scope":"fixture inputs and independent standard oracles for each runtime geometry/route, outside all measured Session samples"});
    let mut sequence = vec![(&current, "first_current_session_run", 0, 0)];
    if c.scenario == "funded-window" {
        for variant in [0, 1, 0] {
            sequence.push((&clustered, "ordinary_body_warmup", 0, variant));
        }
        for variant in [0, 1, 0] {
            sequence.push((&current, "preprime_route_warmup", 0, variant));
        }
        if let Some(prime) = &prime {
            sequence.push((prime, "prime_current_session", 0, 0));
        }
        sequence.push((&current, "first_postprime_run", 0, 0));
        for iteration in 0..c.warmup {
            for variant in [0, 1, 0] {
                sequence.push((&current, "postprime_warmup_aba", iteration, variant));
            }
        }
    } else {
        for iteration in 0..c.warmup {
            sequence.push((&current, "warmup", iteration, iteration % 2));
        }
    }
    for iteration in 0..c.iterations {
        for variant in [0, 1, 0] {
            sequence.push((&current, "warm_aba", iteration, variant));
        }
    }
    let mut setup = Vec::new();
    let mut samples = Vec::new();
    let mut transitions = Vec::new();
    let mut resource_snapshots = Vec::new();
    let mut qualification_runs = Vec::new();
    for owner in 0..if c.qualification_only {
        0
    } else if c.owner == "new" {
        2
    } else {
        1
    } {
        let start = Instant::now();
        let files = files(&fixture, c, owner)?;
        let file_wall = start.elapsed().as_nanos();
        let bank_manifest = bank_manifest(&files)?;
        let model_sha256 = format!(
            "{:x}",
            Sha256::digest(std::fs::read(files.0.join("model.onnx"))?)
        );
        let cpu = process_cpu_ns()?;
        let start = Instant::now();
        let mut session = session(c, &files)?;
        setup.push(json!({"owner":owner,"file_creation_and_cold_model_export_wall_ns":file_wall.to_string(),"session_load_compile_wall_ns":start.elapsed().as_nanos().to_string(),"session_load_compile_process_cpu_ns":process_cpu_ns()?.checked_sub(cpu).ok_or_else(||reject("process CPU moved backwards"))?,"model_path":files.0.join("model.onnx"),"bank_manifest":bank_manifest,"serialized_model_sha256":model_sha256}));
        resource_snapshots.push(
            json!({"owner":owner,"phase":"after_cold_setup","resources":session.snapshot()?}),
        );
        let mut retained: Option<Value> = None;
        for &(workload, phase, iteration, variant) in &sequence {
            let (mut sample, outputs) = measure(
                &mut session,
                &workload.inputs[variant],
                phase,
                owner,
                iteration,
                variant,
            )?;
            sample["rows"] = json!(workload.rows);
            sample["route"] = json!(workload.route);
            check(&outputs, &workload.expected[variant])?;
            if phase == "warm_aba" {
                samples.push(sample);
            } else {
                transitions.push(sample);
            }
            if matches!(
                phase,
                "first_current_session_run" | "prime_current_session" | "first_postprime_run"
            ) {
                let snapshot = session.snapshot()?;
                if snapshot["workspace_allocations"]
                    .as_array()
                    .is_none_or(|a| a.len() != 1)
                {
                    return Err(reject(
                        "completed real Session Run must leave exactly one live funded Host pool workspace owner",
                    ));
                }
                if phase == "first_postprime_run" {
                    let anchor = retained
                        .as_ref()
                        .ok_or_else(|| reject("missing pre-shrink pool snapshot"))?;
                    if snapshot["issuer_calls"] != anchor["issuer_calls"]
                        || snapshot["workspace_allocations"] != anchor["workspace_allocations"]
                    {
                        return Err(reject(
                            "first shrink did not reuse the actual primed Host pool owner without a new issuer request",
                        ));
                    }
                } else {
                    // First run anchors Fresh; a real prime replaces that
                    // anchor with its actual larger pool allocation.
                    retained = Some(snapshot.clone());
                }
                resource_snapshots.push(json!({"owner":owner,"phase":phase,"resources":snapshot}));
            }
        }
        let after = session.snapshot()?;
        let retained = retained.ok_or_else(|| reject("missing postprime resource snapshot"))?;
        if after["issuer_calls"] != retained["issuer_calls"]
            || after["workspace_allocations"] != retained["workspace_allocations"]
        {
            return Err(reject(
                "warm shrink changed the actual Host pool owner or called its workspace issuer; reject retained-window qualification",
            ));
        }
        resource_snapshots
            .push(json!({"owner":owner,"phase":"after_warm_samples","resources":after}));
    }
    if let Some(path) = &c.trace {
        // Independent fresh Session; Full trace never contaminates timed owners.
        let start = Instant::now();
        let files = files(&fixture, c, 2)?;
        let file_wall = start.elapsed().as_nanos();
        let bank_manifest = bank_manifest(&files)?;
        let model_sha256 = format!(
            "{:x}",
            Sha256::digest(std::fs::read(files.0.join("model.onnx"))?)
        );
        let cpu = process_cpu_ns()?;
        let start = Instant::now();
        let mut session = session(c, &files)?;
        setup.push(json!({"owner":2,"execution_role":"qualification","file_creation_and_cold_model_export_wall_ns":file_wall.to_string(),"session_load_compile_wall_ns":start.elapsed().as_nanos().to_string(),"session_load_compile_process_cpu_ns":process_cpu_ns()?.checked_sub(cpu).ok_or_else(||reject("process CPU moved backwards"))?,"model_path":files.0.join("model.onnx"),"bank_manifest":bank_manifest,"serialized_model_sha256":model_sha256,"scope":"qualification cold setup only; not performance samples"}));
        let (trace, events) = TraceContext::in_memory();
        let trace = trace.with_verbosity(TraceVerbosity::Full);
        session.set_trace_context(trace.clone());
        for (index, &(workload, phase, iteration, variant)) in sequence.iter().enumerate() {
            let before = events.events().len();
            let marker = trace.span(
                format!("calibration.run.{index}.{phase}.variant.{variant}"),
                "calibration.control",
            );
            // Qualification durations are deliberately discarded: path/owner
            // evidence is distinct from trace-off latency samples.
            let output = run(&mut session, &workload.inputs[variant])?;
            drop(marker);
            check(&output, &workload.expected[variant])?;
            let all = events.events();
            let observed = &all[before..];
            let decisions = observed
                .iter()
                .filter(|e| e.name == "cpu.expert.selection")
                .collect::<Vec<_>>();
            let fragments = observed
                .iter()
                .filter(|e| e.name == "cpu.expert.fragment")
                .collect::<Vec<_>>();
            let populations = &workload.populations[variant];
            let expected_groups = populations.len();
            if decisions.len() != expected_groups || fragments.is_empty() {
                return Err(reject(
                    "Full qualification must contain one complete-group decision per active expert and real fragment spans; check expert-cost-calibration feature",
                ));
            }
            let mut seen = std::collections::BTreeSet::new();
            let mut histogram = std::collections::BTreeMap::<String, usize>::new();
            let mut selected_rows = 0usize;
            for decision in &decisions {
                let args = decision
                    .args
                    .as_ref()
                    .ok_or_else(|| reject("group decision missing arguments"))?;
                let expected_policy = if c.cache_bytes.is_some() {
                    "cached_miss_share"
                } else {
                    "estimated_costs"
                };
                if args["policy"] != expected_policy {
                    return Err(reject(
                        "actual complete-group placement policy differs from the requested calibration path",
                    ));
                }
                let expert = args["expert"]
                    .as_u64()
                    .ok_or_else(|| reject("group decision missing expert"))?;
                let expert = usize::try_from(expert)?;
                let expected_rows = populations.get(&expert).ok_or_else(|| {
                    reject("group decision names an expert absent from independent TopK results")
                })?;
                if !seen.insert(expert) {
                    return Err(reject("duplicate group decision in one successful Run"));
                }
                let actual = fragments
                    .iter()
                    .filter(|e| {
                        e.args
                            .as_ref()
                            .is_some_and(|a| a["expert"] == args["expert"])
                    })
                    .collect::<Vec<_>>();
                let rows = actual
                    .iter()
                    .try_fold(0u64, |sum, e| {
                        sum.checked_add(e.args.as_ref()?.get("rows")?.as_u64()?)
                    })
                    .ok_or_else(|| reject("invalid fragment rows"))?;
                if args["rows"] != json!(rows)
                    || args["fragments"] != json!(actual.len())
                    || rows != *expected_rows as u64
                {
                    return Err(reject(
                        "complete group decision rows/fragments disagree with actual synchronous fragment spans",
                    ));
                }
                if args["target"] != json!(c.targets(expert)) {
                    return Err(reject(
                        "complete-group target differs from the declared eligible set; increase the cache budget to fit active eligible experts or correct the requested placement",
                    ));
                }
                if c.eligible.binary_search(&expert).is_ok() {
                    selected_rows += usize::try_from(rows)?;
                }
            }
            if selected_rows != c.eligible_rows(populations) {
                return Err(reject(
                    "actual eligible group rows disagree with independent TopK population",
                ));
            }
            for event in &fragments {
                let args = event
                    .args
                    .as_ref()
                    .ok_or_else(|| reject("fragment missing arguments"))?;
                if args["outcome"] != "ok" {
                    return Err(reject(
                        "incomplete fragment in successful qualification Run",
                    ));
                }
                let expert = args["expert"]
                    .as_u64()
                    .ok_or_else(|| reject("fragment missing expert identity"))?;
                let expert = usize::try_from(expert)?;
                if args["target"] != json!(c.targets(expert)) {
                    return Err(reject(
                        "actual fragment target differs from explicit forcing policy; forced CPU and all ineligible experts must remain CPU",
                    ));
                }
                *histogram
                    .entry(format!(
                        "expert={};rows={};target={}",
                        args["expert"], args["rows"], args["target"]
                    ))
                    .or_default() += 1;
            }
            qualification_runs.push(json!({"run_index":index,"phase":phase,"iteration":iteration,"variant":variant,"rows":workload.rows,"route":workload.route,"eligible_rows":selected_rows,"group_decisions":decisions.iter().map(|e|e.args.as_ref()).collect::<Vec<_>>(),"fragment_histogram":histogram,"resources_after_run":session.snapshot()?}));
        }
        if events.dropped() != 0 {
            return Err(reject(
                "Full qualification dropped events; reduce iterations before measuring",
            ));
        }
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?
            .write_all(events.to_chrome_json().as_bytes())?;
    }
    if c.qualification_only && (!samples.is_empty() || !transitions.is_empty()) {
        return Err(reject(
            "qualification-only must never emit measurement or transition samples",
        ));
    }
    let environment = [
        "RAYON_NUM_THREADS",
        "ONNX_GENAI_CPU_DECODE_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
    ]
    .into_iter()
    .map(|name| (name, std::env::var(name).ok()))
    .collect::<std::collections::BTreeMap<_, _>>();
    let mut result = json!({"status":"passed","execution_role":if c.qualification_only {"qualification_only"} else {"measurement"},"scenario":c.scenario,"model_form":if c.scenario=="funded-window" {"serialized_dynamic_routed_node_from_production_fusion"} else {"serialized_standard_graph"},"arm":c.arm,"rows":c.rows,"prime_rows":c.prime_rows,"hidden":c.hidden,"intermediate":c.intermediate,"route":c.route,"owner_mode":c.owner,"eligible_rows":c.eligible_rows(&current.populations[0]),"variant_routes":[c.route.as_str(),if c.scenario=="funded-window" {c.route.as_str()} else if c.route=="clustered" {"sparse"} else {"clustered"}],"variant_changes":if c.scenario=="funded-window" {"X only; router fixed within each runtime route"} else {"X and clustered/sparse route topology"},"bank_count":6,"arena_bytes_per_class":c.arena_bytes,"host_budget_bytes":c.arena_bytes*8,"iterations":c.iterations,"warmup_rounds":c.warmup,"warmup_unit":if c.scenario=="funded-window" {"complete ABA round"} else {"single alternating run"},"oracle_setup":oracle_setup,"setup":setup,"transition_samples":transitions,"samples":samples,"resource_snapshots":resource_snapshots,"qualification_runs":qualification_runs,"qualification_trace":c.trace,"plugin":c.plugin,"pid":std::process::id(),"environment":environment,"absolute_tolerance":ORACLE_ABS_TOLERANCE,"relative_tolerance":ORACLE_REL_TOLERANCE,"policy":if c.cache_bytes.is_some() {"cached declared eligible set; CPU arm has a one-byte budget (zero complete experts), MLX arm uses declared encoded-byte budget; no fitted costs"} else {"explicit zero/nonzero forcing coefficients over declared eligible experts; not fitted costs"},"scope":"synchronous whole-Session wall and process CPU; Full qualification is separate, no GPU-time/speedup/RSS/weight-residency claim","workspace_lifecycle":"actual Step checkout returns each Run to original governed Host pool; after-run manager identities observe physical owner reuse, not a Session-private loan slot","fusion_scope":if c.scenario=="funded-window" {"production fusion is cold fixture export; loaded Session executes serialized Routed node, not a repeated standard-graph matching test"} else {"loaded standard source graph must be fused by CPU claim"},"first_run_scope":"after independent standard oracles and process setup, includes lazy work; not disk/GPU cold","control":"two pinned production implementations must use exactly common harness; independent interleaved cohorts and planned same-arm repeats are required" });
    result["eligible_experts"] = json!(c.eligible);
    result["route_populations"] = json!(current.populations);
    result["placement"] = json!(if c.cache_bytes.is_some() {
        "cached"
    } else {
        "estimated_costs"
    });
    result["declared_cache_bytes"] = json!(c.cache_bytes);
    result["effective_cache_bytes"] =
        json!(
            c.cache_bytes
                .map(|bytes| if c.arm == "cpu" { 1 } else { bytes })
        );
    result["cache_max_batch_rows"] = json!(c.cache_bytes.map(|_| c.rows.max(c.prime_rows)));
    Ok(result)
}

fn main() -> Result<()> {
    onnx_runtime_tracer::set_global_context(None);
    let c = Config::parse()?;
    let result = execute(&c)?;
    // create_new preserves prior evidence even if another run races this path.
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&c.output)?;
    file.write_all(&serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
