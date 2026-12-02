//! Same-owner provider checkout/return probe plus real Session::run totals.
//! Build AND execute through the shared host-lock wrapper. No product API changes.
#[path = "../../onnx-runtime-ep-cpu/benches/common/mod.rs"]
mod common;
#[path = "workspace_loan/qmoe_transient.rs"]
mod qmoe_transient;

use common::{FloatDType, Tensor};
use onnx_runtime_ep_api::{
    ExecutionProvider, Kernel, OutputMetadata, TensorMetadata, TensorMut, TensorView,
    WorkspaceAllocation, WorkspaceContextKey, WorkspaceContextReader, WorkspacePreparation,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ep_cpu::{
    CpuExecutionProvider, CpuMemoryResources, CpuWeightCacheLimits, DerivedWeightMemory,
};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
};
use onnx_runtime_memory_api::{AllocationIdentity, DeviceKey, MemoryError, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, LeaseAccounting, LeaseLedger, LedgerGovernor, MemoryAuthorityId,
    MemoryGovernor, MemoryLease, PressureRegistry, ProcessMemoryManager,
};
use std::{
    hint::black_box,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

#[derive(Debug)]
struct Books {
    ledger: LedgerGovernor,
    workspace: AtomicUsize,
    weights: AtomicUsize,
    other: AtomicUsize,
    releases: AtomicUsize,
}
#[derive(Clone, Debug)]
struct Governor(Arc<Books>);
impl Governor {
    fn new(limit: u64) -> Self {
        Self(Arc::new(Books {
            ledger: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, limit, 0)),
            workspace: AtomicUsize::new(0),
            weights: AtomicUsize::new(0),
            other: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
        }))
    }
    fn counts(&self) -> [usize; 4] {
        [
            &self.0.workspace,
            &self.0.weights,
            &self.0.other,
            &self.0.releases,
        ]
        .map(|v| v.load(Ordering::Relaxed))
    }
}
impl LeaseAccounting for Books {
    fn authority_id(&self) -> Option<MemoryAuthorityId> {
        Some(MemoryGovernor::authority_id(&self.ledger, Tier::Host))
    }
    fn try_claim(&self, tier: Tier, bytes: u64, role: MemoryRole) -> Result<(), MemoryError> {
        let counter = match role {
            MemoryRole::Workspace { .. } => &self.workspace,
            MemoryRole::Weights => &self.weights,
            _ => &self.other,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        self.ledger.ledger().try_claim(tier, bytes, role)
    }
    fn release(&self, tier: Tier, bytes: u64) {
        self.releases.fetch_add(1, Ordering::Relaxed);
        LeaseAccounting::release(self.ledger.ledger().as_ref(), tier, bytes);
    }
}
impl MemoryGovernor for Governor {
    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        MemoryGovernor::authority_id(&self.0.ledger, tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.0.try_claim(tier, bytes, role)?;
        Ok(MemoryLease::new(tier, bytes, role, holder, self.0.clone()))
    }
    fn available(&self, tier: Tier) -> u64 {
        self.0.ledger.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.0.ledger.used(tier)
    }
    fn pressure_registry(&self, tier: Tier) -> Option<PressureRegistry> {
        self.0.ledger.pressure_registry(tier)
    }
}

fn resources(
    limit: u64,
    dense: usize,
) -> (
    Arc<CpuExecutionProvider>,
    Governor,
    HostWorkspacePool,
    ProcessMemoryManager,
) {
    let governor = Governor::new(limit);
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, Arc::new(governor.clone())).unwrap();
    let memory = DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap();
    let resources = CpuMemoryResources::new(
        memory,
        CpuWeightCacheLimits {
            dense_bytes: dense,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    (provider, governor, pool, manager)
}
fn node(
    k: usize,
    n: usize,
    inputs: Vec<Option<onnx_runtime_ir::ValueId>>,
    outputs: Vec<onnx_runtime_ir::ValueId>,
) -> Node {
    let mut node = Node::new(NodeId(0), "MatMulNBits", inputs, outputs);
    node.domain = "com.microsoft".into();
    for (name, value) in [("K", k), ("N", n), ("block_size", 16), ("bits", 4)] {
        node.attributes
            .insert(name.into(), Attribute::Int(value as i64));
    }
    node
}
struct Bound<'a> {
    kernel: Box<dyn Kernel>,
    facts: Vec<TensorMetadata<'a>>,
    outputs: Vec<OutputMetadata<'static>>,
    cached: WorkspacePreparation,
    reader: WorkspaceContextReader,
    key: WorkspaceContextKey,
}
impl<'a> Bound<'a> {
    fn new(
        provider: &dyn ExecutionProvider,
        kernel: Box<dyn Kernel>,
        inputs: &[TensorView<'a>],
        output: &TensorMut,
    ) -> Self {
        let facts: Vec<_> = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect();
        let outputs = vec![OutputMetadata::from_view(output).into_owned()];
        let cached = kernel.workspace_requirement(&facts, &outputs).unwrap();
        let reader = provider.workspace_preparation_context();
        let key = reader.read();
        Self {
            kernel,
            facts,
            outputs,
            cached,
            reader,
            key,
        }
    }
    fn refine(&mut self, inputs: &[TensorView], output: &TensorMut) -> WorkspaceRequirement {
        let key = self.reader.read();
        if key != self.key {
            self.cached = self
                .kernel
                .workspace_requirement(&self.facts, &self.outputs)
                .unwrap();
            self.key = key;
        }
        self.kernel
            .workspace_requirement_for_execution(
                inputs,
                std::slice::from_ref(output),
                &self.facts,
                &self.outputs,
                Some(self.cached),
            )
            .unwrap()
            .require_ready()
            .unwrap()
    }
}
fn checkout(provider: &dyn ExecutionProvider, req: WorkspaceRequirement) -> WorkspaceAllocation {
    provider
        .allocate_workspace(req.capacity, req.alignment, req.role())
        .unwrap()
}
fn view(owner: &mut WorkspaceAllocation) -> WorkspaceView {
    WorkspaceView::new(
        onnx_runtime_ep_api::DevicePtrMut(owner.as_mut_ptr()),
        owner.len(),
    )
}
fn identity(provider: &dyn ExecutionProvider, req: WorkspaceRequirement) -> AllocationIdentity {
    let owner = checkout(provider, req);
    let id = owner.managed_owner().unwrap().identity();
    provider.deallocate_workspace(owner).unwrap();
    id
}
#[cfg(unix)]
fn cpu() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the complete structure on success.
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
        0
    );
    let usage = unsafe { usage.assume_init() };
    usage.ru_utime.tv_sec as f64
        + usage.ru_utime.tv_usec as f64 / 1e6
        + usage.ru_stime.tv_sec as f64
        + usage.ru_stime.tv_usec as f64 / 1e6
}
#[cfg(not(unix))]
fn cpu() -> f64 {
    f64::NAN
}
fn timed(
    label: &str,
    k: usize,
    n: usize,
    sample: usize,
    calls: usize,
    smoke: bool,
    mut run: impl FnMut(),
) {
    let before = cpu();
    let start = Instant::now();
    let mut executed = 0usize;
    loop {
        for _ in 0..calls {
            run();
        }
        executed += calls;
        // Check once per batch; clock reads are not added to every loan.
        if smoke || start.elapsed() >= std::time::Duration::from_millis(20) {
            break;
        }
    }
    let wall = start.elapsed().as_secs_f64() * 1e9 / executed as f64;
    let cpu = (cpu() - before) * 1e9 / executed as f64;
    println!("sample\t{label}\t{k}\t{n}\t{sample}\t{executed}\t{wall:.3}\t{cpu:.3}");
}
fn scalar(label: &str, k: usize, n: usize, sample: usize, smoke: bool) {
    let values = [0.25f32; 64];
    timed(
        label,
        k,
        n,
        sample,
        if smoke { 4 } else { 20000 },
        smoke,
        || {
            black_box(black_box(&values).iter().copied().sum::<f32>());
        },
    );
}

fn guard(before: [usize; 4], books: &Governor, cached: bool) {
    let after = books.counts();
    assert_eq!(
        after[0], before[0],
        "warm workspace checkout reached the issuer"
    );
    assert_eq!(
        after[2], before[2],
        "unexpected non-weight admission in warm window"
    );
    assert_eq!(after[3], before[3], "warm window released an issuer charge");
    if cached {
        assert_eq!(
            after[1], before[1],
            "retained hit attempted weight admission"
        );
    }
    println!(
        "issuer\tworkspace={}\tweights={}\tother={}\treleases={}",
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2],
        after[3] - before[3]
    );
}

fn provider_case(
    k: usize,
    n: usize,
    strided: bool,
    retained: bool,
    samples: usize,
    smoke: bool,
    rotation: usize,
) {
    let step = if strided { 2 } else { 1 };
    let a = Tensor::floats(FloatDType::F32, &[1, k], &vec![0.5; k]);
    let mut packed = vec![0xab; n * k / 2 * step];
    for value in packed.iter_mut().step_by(step) {
        *value = 0x99;
    }
    let b = Tensor::u8(&[packed.len()], &packed);
    let scales = Tensor::floats(
        if strided {
            FloatDType::F16
        } else {
            FloatDType::F32
        },
        &[n, k / 16],
        &vec![1.; n * k / 16],
    );
    let groups = Tensor::i32(
        &[k * step],
        &(0..k * step)
            .map(|i| {
                if i.is_multiple_of(step) {
                    (i / step / 16) as i32
                } else {
                    99
                }
            })
            .collect::<Vec<_>>(),
    );
    let shape = [n, k / 16, 8];
    let strides = [(k / 2 * step) as i64, (8 * step) as i64, step as i64];
    let gshape = [k];
    let gstride = [step as i64];
    let mut bv = b.view();
    bv.shape = &shape;
    bv.strides = &strides;
    let mut gv = groups.view();
    gv.shape = &gshape;
    gv.strides = &gstride;
    let inputs = [
        a.view(),
        bv,
        scales.view(),
        TensorView::absent(DataType::Uint8),
        gv,
    ];
    let mut output = Tensor::zeros(FloatDType::F32, &[1, n]);
    let dense = k * n * 4;
    // Cold calibration discovers the actual managed charge; it is not timed.
    let (probe, books, pool, manager) = resources(u64::MAX, dense);
    let mut kernel = probe
        .get_kernel(&node(k, n, vec![], vec![]), &[vec![1, k]], 1)
        .unwrap();
    kernel.set_constant_inputs(&[false, true, true, false, true]);
    let mut bound = Bound::new(probe.as_ref(), kernel, &inputs, &output.view_mut());
    let req = bound.refine(&inputs, &output.view_mut());
    let owner = checkout(probe.as_ref(), req);
    let charged = manager.process_used(Tier::Host);
    probe.deallocate_workspace(owner).unwrap();
    drop(bound);
    drop(probe);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    let (provider, books, pool, manager) =
        resources(charged + if retained { dense as u64 } else { 0 }, dense);
    let mut kernel = provider
        .get_kernel(&node(k, n, vec![], vec![]), &[vec![1, k]], 1)
        .unwrap();
    kernel.set_constant_inputs(&[false, true, true, false, true]);
    let mut bound = Bound::new(provider.as_ref(), kernel, &inputs, &output.view_mut());
    let req = bound.refine(&inputs, &output.view_mut());
    let launch = |bound: &mut Bound,
                  output: &mut Tensor,
                  loan: bool,
                  held: Option<&mut WorkspaceAllocation>| {
        let req = bound.refine(&inputs, &output.view_mut());
        if loan {
            let mut owner = checkout(provider.as_ref(), req);
            let result = bound.kernel.execute_in_context(
                &inputs,
                &mut [output.view_mut()],
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                    Some(view(&mut owner)),
                    None,
                ),
            );
            let returned = provider.deallocate_workspace(owner);
            result.unwrap();
            returned.unwrap();
        } else {
            bound
                .kernel
                .execute_in_context(
                    &inputs,
                    &mut [output.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(view(held.unwrap())),
                        None,
                    ),
                )
                .unwrap();
        }
    };
    let warm = Instant::now();
    let mut warmed = 0;
    while warmed < 2 || (!smoke && warm.elapsed() < std::time::Duration::from_millis(200)) {
        launch(&mut bound, &mut output, true, None);
        warmed += 1;
    }
    let id = identity(provider.as_ref(), req);
    let check = |output: &Tensor| {
        assert!(output.to_f32().iter().all(|&v| v == k as f32 * 0.5));
        assert_eq!(manager.process_used(Tier::Host), charged);
        assert_eq!(
            books.used(Tier::Host) - charged,
            if retained { dense as u64 } else { 0 }
        );
        assert_eq!(identity(provider.as_ref(), req), id);
    };
    check(&output);
    let calls = if smoke {
        4
    } else {
        (16_000_000usize / (k * n)).clamp(100, 10000)
    };
    let case = format!(
        "{}_{}",
        if strided { "strided" } else { "dense" },
        if retained { "cached" } else { "declined" }
    );
    println!(
        "case\t{case}\t{k}\t{n}\tworkspace={}\tcharged={charged}\tretained={}\towner={id:?}",
        req.capacity.minimum(),
        books.used(Tier::Host) - charged
    );
    for sample in 0..samples {
        scalar(&format!("{case}_scalar_control"), k, n, sample, smoke);
        // Alternate ABBA / BAAB inside each fixture, with no simultaneous owners.
        let order = if (sample + rotation).is_multiple_of(2) {
            [false, true, true, false]
        } else {
            [true, false, false, true]
        };
        for loan in order {
            let before = books.counts();
            if loan {
                timed(
                    &format!("{case}_loan_compute"),
                    k,
                    n,
                    sample,
                    calls,
                    smoke,
                    || launch(&mut bound, &mut output, true, None),
                );
            } else {
                let mut owner = checkout(provider.as_ref(), req);
                timed(
                    &format!("{case}_preborrow_compute"),
                    k,
                    n,
                    sample,
                    calls,
                    smoke,
                    || launch(&mut bound, &mut output, false, Some(&mut owner)),
                );
                provider.deallocate_workspace(owner).unwrap();
            }
            guard(before, &books, retained);
            check(&output);
        }
        let before = books.counts();
        timed(
            &format!("{case}_loan_only"),
            k,
            n,
            sample,
            if smoke { 4 } else { 20000 },
            smoke,
            || {
                let owner = checkout(provider.as_ref(), req);
                provider.deallocate_workspace(owner).unwrap();
            },
        );
        guard(before, &books, retained);
        check(&output);
        scalar(&format!("{case}_scalar_control"), k, n, sample, smoke);
    }
    drop(bound);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

fn graph(k: usize, n: usize) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([1, k]));
    graph.add_input(a);
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let v = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.initializers.insert(
            v,
            WeightRef::Inline(TensorData::from_raw(dtype, dims, bytes).into()),
        );
        v
    };
    let b = init(
        "b",
        DataType::Uint8,
        vec![n, k / 16, 8],
        vec![0x99; n * k / 2],
    );
    let scales = init(
        "scales",
        DataType::Float32,
        vec![n, k / 16],
        [1f32.to_le_bytes()].repeat(n * k / 16).concat(),
    );
    let groups = init(
        "groups",
        DataType::Int32,
        vec![k],
        (0..k as i32).flat_map(|i| (i / 16).to_le_bytes()).collect(),
    );
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, n]));
    graph.add_output(y);
    graph.insert_node(node(
        k,
        n,
        vec![Some(a), Some(b), Some(scales), None, Some(groups)],
        vec![y],
    ));
    graph
}
fn workspace_ids(manager: &ProcessMemoryManager) -> Vec<AllocationIdentity> {
    let mut ids: Vec<_> = manager
        .snapshot()
        .unwrap()
        .allocations
        .into_iter()
        .filter(|a| matches!(a.role, MemoryRole::Workspace { .. }) && a.charged_bytes > 0)
        .map(|a| a.identity)
        .collect();
    ids.sort_by_key(|id| format!("{id:?}"));
    ids
}

fn session_case(k: usize, n: usize, samples: usize, smoke: bool, policy_rotation: Option<usize>) {
    use onnx_runtime_session::{InferenceSession, Tensor as SessionTensor};
    let input = SessionTensor::from_f32(&[1, k], &vec![0.5; k]).unwrap();
    let model = graph(k, n);
    let dense = k * n * 4;
    let build = |provider: Arc<CpuExecutionProvider>| {
        InferenceSession::from_graph_with_provider(
            model.clone(),
            Arc::new(onnx_runtime_loader::WeightStore::new()),
            std::path::Path::new("."),
            provider,
            None,
        )
        .unwrap()
    };
    let (provider, books, pool, manager) = resources(u64::MAX, dense);
    let mut session = build(provider.clone());
    session.run(&[("a", &input)]).unwrap();
    let charged = manager.process_used(Tier::Host);
    assert!(charged > 0);
    assert_eq!(books.used(Tier::Host) - charged, dense as u64);
    drop(session);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    let (provider, books, pool, manager) = resources(charged + dense as u64, dense);
    let mut session = build(provider.clone());
    let warm = Instant::now();
    let mut warmed = 0;
    while warmed < 2 || (!smoke && warm.elapsed() < std::time::Duration::from_millis(200)) {
        session.run(&[("a", &input)]).unwrap();
        warmed += 1;
    }
    let ids = workspace_ids(&manager);
    assert!(!ids.is_empty());
    let case = if policy_rotation.is_some() {
        "session_lane_policy"
    } else {
        "session_run_and_output_drop"
    };
    println!("case\t{case}\t{k}\t{n}\tcharged={charged}\tretained={dense}\towners={ids:?}");
    for sample in 0..samples {
        scalar("session_scalar_control", k, n, sample, smoke);
        let modes: &[bool] = match policy_rotation {
            Some(rotation) if (sample + rotation).is_multiple_of(2) => &[true, false, false, true],
            Some(_) => &[false, true, true, false],
            None => &[false],
        };
        for &pinned in modes {
            session.set_main_exec_pin_workspace_lane(pinned);
            // Setter changes policy only. Reach the chosen steady state before timing.
            session.run(&[("a", &input)]).unwrap();
            let label = match (policy_rotation.is_some(), pinned) {
                (true, true) => "session_pinned_run_and_output_drop",
                (true, false) => "session_returned_run_and_output_drop",
                (false, _) => "session_run_and_output_drop",
            };
            let before = books.counts();
            timed(
                label,
                k,
                n,
                sample,
                if smoke { 4 } else { 1000 },
                smoke,
                || {
                    black_box(session.run(&[("a", &input)]).unwrap());
                },
            );
            guard(before, &books, true);
            let output = session.run(&[("a", &input)]).unwrap();
            assert_eq!(
                output[0].try_as_slice_f32().unwrap(),
                &vec![k as f32 * 0.5; n]
            );
            assert_eq!(manager.process_used(Tier::Host), charged);
            assert_eq!(books.used(Tier::Host) - charged, dense as u64);
            assert_eq!(workspace_ids(&manager), ids);
        }
        scalar("session_scalar_control", k, n, sample, smoke);
    }
    session.set_main_exec_pin_workspace_lane(false);
    session.run(&[("a", &input)]).unwrap();
    drop(session);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
// Constructor mechanism probe, kept separate from real provider/Session windows.
fn layout_cases(samples: usize, smoke: bool) {
    use onnx_runtime_ep_api::WorkspaceLayout;
    use std::alloc::Layout;
    let empty = Layout::from_size_align(0, 4).unwrap();
    let mut sparse = [empty; 8];
    sparse[7] = Layout::from_size_align(80, 16).unwrap();
    let nonempty =
        [1, 3, 7, 15, 31, 63, 127, 255].map(|size| Layout::from_size_align(size, 8).unwrap());
    let mixed = [
        (0, 64),
        (3, 8),
        (0, 8),
        (5, 4),
        (0, 64),
        (1, 1),
        (0, 4),
        (7, 8),
    ]
    .map(|(size, align)| Layout::from_size_align(size, align).unwrap());
    for (case, (label, regions)) in [
        ("layout_sparse", sparse),
        ("layout_all_nonempty", nonempty),
        ("layout_mixed_alignment", mixed),
    ]
    .into_iter()
    .enumerate()
    {
        let expected = regions.iter().fold(Layout::new::<()>(), |prefix, region| {
            prefix.extend(*region).unwrap().0
        });
        let actual = WorkspaceLayout::new(regions).unwrap();
        assert_eq!(
            (actual.bytes(), actual.alignment()),
            (expected.size(), expected.align())
        );
        let warm = Instant::now();
        while warm.elapsed() < std::time::Duration::from_millis(if smoke { 1 } else { 200 }) {
            black_box(WorkspaceLayout::new(black_box(regions)).unwrap());
        }
        for sample in 0..samples {
            scalar("layout_scalar_control", case, 8, sample, smoke);
            for _ in 0..2 {
                timed(
                    label,
                    case,
                    8,
                    sample,
                    if smoke { 4 } else { 20000 },
                    smoke,
                    || {
                        black_box(WorkspaceLayout::new(black_box(regions)).unwrap());
                    },
                );
            }
            scalar("layout_scalar_control", case, 8, sample, smoke);
        }
    }
}

// Synthetic input/output-only graphs isolate Session binding and collection;
// they are valid ONNX contracts, not model-throughput measurements.
fn input_presence_case(
    required: usize,
    defaults: usize,
    overrides: usize,
    permuted: bool,
    samples: usize,
    smoke: bool,
) {
    use onnx_runtime_session::{InferenceSession, Tensor as SessionTensor};
    assert!(overrides <= defaults && required + defaults > 0);
    let mut model = Graph::new();
    model.ir_version = Some(10);
    model.opset_imports.insert(String::new(), 17);
    let names = (0..required)
        .map(|i| format!("required_{i}"))
        .chain((0..defaults).map(|i| format!("default_{i}")))
        .collect::<Vec<_>>();
    for (index, name) in names.iter().enumerate() {
        let value = model.create_named_value(name, DataType::Float32, static_shape([1]));
        model.add_input(value);
        model.add_output(value);
        if index >= required {
            model.set_initializer(
                value,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    9f32.to_le_bytes().to_vec(),
                ))),
            );
        }
    }
    let (provider, books, pool, manager) = resources(u64::MAX, 0);
    let mut session = InferenceSession::from_graph_with_provider(
        model,
        Arc::new(onnx_runtime_loader::WeightStore::new()),
        std::path::Path::new("."),
        provider.clone(),
        None,
    )
    .unwrap();
    let input = SessionTensor::from_f32(&[1], &[7.]).unwrap();
    let mut inputs = names
        .iter()
        .take(required + overrides)
        .map(|name| (name.as_str(), &input))
        .collect::<Vec<_>>();
    if permuted {
        // Fixed fixture permutation, outside timing, exercises unsorted IDs.
        for index in 0..inputs.len() {
            let other = (index * 37 + 11) % inputs.len();
            inputs.swap(index, other);
        }
        assert_ne!(
            inputs[0].0,
            names[0].as_str(),
            "permuted fixture must change canonical input order"
        );
    }
    let check = |outputs: &[SessionTensor]| {
        assert_eq!(outputs.len(), required + defaults);
        for (index, output) in outputs.iter().enumerate() {
            assert_eq!(
                output.try_as_slice_f32().unwrap(),
                [if index < required + overrides { 7. } else { 9. }]
            );
        }
    };
    let warm = Instant::now();
    let mut warmed = 0;
    while warmed < 2 || (!smoke && warm.elapsed() < std::time::Duration::from_millis(200)) {
        check(&session.run(&inputs).unwrap());
        warmed += 1;
    }
    let charged = manager.process_used(Tier::Host);
    let funded = books.used(Tier::Host);
    let owners = workspace_ids(&manager);
    let case = format!(
        "presence_r{required}_d{defaults}_s{overrides}_{}",
        if permuted { "permuted" } else { "ordered" }
    );
    println!(
        "case\t{case}\t{required}\t{defaults}\tcharged={charged}\tfunded={funded}\towners={owners:?}"
    );
    for sample in 0..samples {
        scalar(
            &format!("{case}_scalar_control"),
            required,
            defaults,
            sample,
            smoke,
        );
        for _ in 0..2 {
            let before = books.counts();
            timed(
                &format!("{case}_run_and_output_drop"),
                required,
                defaults,
                sample,
                if smoke { 4 } else { 1000 },
                smoke,
                || {
                    black_box(session.run(&inputs).unwrap());
                },
            );
            guard(before, &books, true);
            check(&session.run(&inputs).unwrap());
            assert_eq!(manager.process_used(Tier::Host), charged);
            assert_eq!(books.used(Tier::Host), funded);
            assert_eq!(workspace_ids(&manager), owners);
        }
        scalar(
            &format!("{case}_scalar_control"),
            required,
            defaults,
            sample,
            smoke,
        );
    }
    drop(session);
    drop(provider);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

fn main() {
    if std::env::args().any(|a| a == "--test") {
        return;
    }
    let smoke = std::env::args().any(|a| a == "--smoke");
    let samples = if smoke { 1 } else { 5 };
    if std::env::args().any(|arg| arg == "--layout-only") {
        println!("kind\tcase\tk\tn\tsample\tcalls\twall_ns\tcpu_ns");
        layout_cases(samples, smoke);
        return;
    }
    let rotation = std::env::args()
        .find_map(|arg| {
            arg.strip_prefix("--rotation=").map(|value| {
                value
                    .parse::<usize>()
                    .expect("--rotation must be an unsigned integer")
            })
        })
        .unwrap_or(0);
    onnx_runtime_ep_cpu::kernels::matmul_nbits::set_decode_thread_budget(Some(1)).unwrap();
    println!("kind\tcase\tk\tn\tsample\tcalls\twall_ns\tcpu_ns");
    if let Some(selected) =
        std::env::args().find_map(|arg| arg.strip_prefix("--qmoe-transient=").map(str::to_owned))
    {
        qmoe_transient::run(
            selected.parse().expect("--qmoe-transient must be 1 or 4"),
            samples,
            smoke,
            std::env::args().find_map(|arg| arg.strip_prefix("--qmoe-source=").map(str::to_owned))
                .expect("QMoE benchmark requires --qmoe-source=mmap or --qmoe-source=inline; also set ONNX_GENAI_WEIGHT_OFFLOAD to 1 or 0 respectively")
                .parse().expect("invalid --qmoe-source; use mmap or inline"),
        );
        return;
    }
    if std::env::args().any(|arg| arg == "--input-presence") {
        for (required, defaults, overrides, permuted) in [
            (1, 0, 0, false),
            (8, 0, 0, false),
            (64, 0, 0, false),
            (64, 0, 0, true),
            (1, 128, 0, false),
            (1, 128, 128, false),
            (1, 128, 128, true),
        ] {
            input_presence_case(required, defaults, overrides, permuted, samples, smoke);
        }
        return;
    }
    let policy = std::env::args().any(|arg| arg == "--session-policy");
    if !policy {
        for (k, n, strided, retained) in [
            (16, 4, false, true),
            (256, 64, false, true),
            (256, 64, true, false),
        ] {
            provider_case(k, n, strided, retained, samples, smoke, rotation);
        }
    }
    for (k, n) in [(16, 4), (256, 64)] {
        session_case(k, n, samples, smoke, policy.then_some(rotation));
    }
}
