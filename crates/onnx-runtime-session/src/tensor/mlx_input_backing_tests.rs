//! Full graph claim/dispatch -> native input cache -> original CPU allocation.
//! These explicit Metal tests run in separate processes with fresh trace paths.
use super::*;
use onnx_runtime_ep_api::{abi::native_arena::NativeArenaFactory, resources::*};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use onnx_runtime_ir::{Dim, Graph, Node, NodeId};
use onnx_runtime_loader::WeightStore;
use onnx_runtime_memory_api::{AllocationIdentity, DeviceKey, MemoryError, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    HolderId, LeaseLedger, LedgerGovernor, MemoryAuthorityId, MemoryGovernor, MemoryLease,
    ProcessMemoryManager,
};
use std::sync::atomic::AtomicUsize;

struct Books {
    inner: LedgerGovernor,
    requests: AtomicUsize,
}
impl MemoryGovernor for Books {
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
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.reserve(tier, bytes, role, holder)
    }
    fn pressure_registry(
        &self,
        tier: Tier,
    ) -> Option<onnx_runtime_memory_governor::PressureRegistry> {
        self.inner.pressure_registry(tier)
    }
    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.record_committed(tier, bytes, role, holder)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.inner.used(tier)
    }
}
fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.ir_version = Some(11);
    graph.opset_imports.insert(String::new(), 29);
    let n = Dim::Symbolic(graph.intern_symbol("elements"));
    let x = graph.create_named_value("x", DataType::Float32, vec![n]);
    let y = graph.create_named_value("y", DataType::Float32, vec![n]);
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    graph
}
fn binding(
    cpu: Arc<dyn ExecutionProvider>,
    memory: &CpuBufferMemory,
    page: usize,
    registered: bool,
) -> DeviceIoBinding {
    let bytes = page * 2;
    let mut binding = DeviceIoBinding::allocate(
        cpu.clone(),
        DeviceBindingSpec {
            input_name: "x".into(),
            bind_input: true,
            output_name: None,
            dtype: DataType::Float32,
            physical_shape: vec![bytes / 4],
            logical_shape: vec![bytes / 4],
            expose_logical_input_shape: true,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
    )
    .unwrap();
    // Cold fixture control: request actual page-aligned backing from the same
    // governed CPU allocator. Never manufacture an owning alias or quota pin.
    let aligned = cpu.allocate(bytes, page).unwrap();
    let original = binding.buffer.replace(aligned).unwrap();
    cpu.deallocate(original).unwrap();
    memory.trim_idle(u64::MAX).unwrap();
    if registered {
        drop(binding.retain_input_backing().unwrap());
    }
    binding
}
fn run(session: &mut crate::InferenceSession, binding: &mut DeviceIoBinding, value: f32) {
    let count = binding.logical_shape()[0];
    let bytes: Vec<_> = std::iter::repeat_n(value.to_le_bytes(), count)
        .flatten()
        .collect();
    binding.write_bytes(0, &bytes).unwrap();
    let mut outputs = session
        .run_with_device_bindings(&[], std::slice::from_mut(binding))
        .unwrap();
    let output = outputs
        .remove(0)
        .expect("unbound graph output must be returned");
    assert_eq!(output.shape, vec![count]);
    assert!(
        output.to_vec_f32().iter().all(|&got| got == value * 2.0),
        "current mutable input must be observed on every native cache HIT"
    );
    assert_eq!(
        binding.read_bytes_range(0, bytes.len()).unwrap(),
        bytes,
        "native output must not donate or overwrite the mutable caller input"
    );
}
fn contains(manager: &ProcessMemoryManager, identity: AllocationIdentity) -> bool {
    manager
        .snapshot()
        .unwrap()
        .allocations
        .iter()
        .any(|allocation| allocation.identity == identity)
}
fn released(
    manager: &ProcessMemoryManager,
    memory: &CpuBufferMemory,
    identity: AllocationIdentity,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        memory.trim_idle(u64::MAX).unwrap();
        if !contains(manager, identity) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "original allocation {identity:?} remains retained after native cache replacement/drop"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
fn check(compiled: bool) {
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE")
        .expect("supply a fresh trace path for this exact test process");
    if !compiled {
        assert_eq!(
            std::env::var("ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE").as_deref(),
            Ok("1")
        );
    }
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    assert!(page > 0);
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 64 << 20, 0)),
        requests: AtomicUsize::new(0),
    });
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("select the resource-enabled owner consumer candidate");
    let factory = NativeArenaFactory::load(&path).unwrap();
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let scopes = [
        ResourceClass::Weights,
        ResourceClass::SessionWorkspace,
        ResourceClass::StepWorkspace,
    ]
    .into_iter()
    .map(|class| factory.prepare_scope(&funding, class, 8 << 20).unwrap())
    .collect();
    let resources = Arc::new(ExecutionResources::new(domain, scopes).unwrap());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            path.into(),
            None,
            "registered_input_fixture",
            "mlx",
            cpu.clone(),
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph(), Arc::new(WeightStore::new()))
        .execution_provider(plugin)
        .execution_resources(resources)
        .build()
        .unwrap();
    let mut input = binding(cpu.clone(), &memory, page, true);
    let identity = input.borrowed_input_backing().unwrap().identity();
    for value in [1., 2., 3., 4.] {
        run(&mut session, &mut input, value);
    }
    assert_eq!(
        Arc::strong_count(&input.retained_owner.as_ref().unwrap().0),
        2,
        "one native cold owner plus the caller, not one retain per token"
    );
    let requests = books.requests.load(Ordering::SeqCst);
    for value in 5..13 {
        run(&mut session, &mut input, value as f32);
        assert_eq!(
            Arc::strong_count(&input.retained_owner.as_ref().unwrap().0),
            2
        );
        assert_eq!(
            books.requests.load(Ordering::SeqCst),
            requests,
            "same-shape native HIT must not request quota again"
        );
    }
    // Same allocation, new exact geometry: rebuild the wrap and retrace as needed.
    input.set_logical_shape(vec![page / 4]).unwrap();
    for value in [17., 19., 23.] {
        run(&mut session, &mut input, value);
    }
    assert_eq!(
        Arc::strong_count(&input.retained_owner.as_ref().unwrap().0),
        2
    );
    drop(input);
    memory.trim_idle(u64::MAX).unwrap();
    assert!(
        contains(&manager, identity),
        "the real original allocation must outlive caller drop while native cache remains live"
    );
    // A known nxrt host with no registered input must evict the old owner and
    // must not convert this invocation-only input into a Mach-pinned cache.
    let mut plain = binding(cpu.clone(), &memory, page, false);
    let plain_identity = plain.buffer().managed_owner().unwrap().identity();
    for value in [29., 31., 37.] {
        run(&mut session, &mut plain, value);
    }
    released(&manager, &memory, identity);
    drop(plain);
    released(&manager, &memory, plain_identity);
    // Final caller still live: dropping Session/native cache first must preserve it.
    let mut final_input = binding(cpu.clone(), &memory, page, true);
    let final_identity = final_input.borrowed_input_backing().unwrap().identity();
    for value in [41., 43., 47.] {
        run(&mut session, &mut final_input, value);
    }
    drop(session);
    memory.trim_idle(u64::MAX).unwrap();
    assert!(contains(&manager, final_identity));
    assert_eq!(
        Arc::strong_count(&final_input.retained_owner.as_ref().unwrap().0),
        1,
        "native Plan and cache must retire independently of the CPU owner"
    );
    drop(final_input);
    released(&manager, &memory, final_identity);
    drop(cpu);
    drop(funding);
    drop(factory);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    for mode in ["created", "reused", "scoped"] {
        assert!(
            events
                .iter()
                .any(|e| e["cat"] == "ep.input_wrap" && e["args"]["mode"] == mode),
            "must prove actual input wrap mode {mode}"
        );
    }
    let path = if compiled { "general" } else { "eager" };
    assert!(
        events
            .iter()
            .any(|e| e["cat"] == "ep.path" && e["args"]["path"] == path),
        "must execute the actual requested MLX path, not CPU fallback"
    );
    if compiled {
        assert!(events.iter().any(|e| e["cat"] == "ep.path"
            && e["args"]["path"] == "general"
            && e["args"]["cache"] == "HIT"));
    }
}
#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_compiled_session_registered_input_retains_original_funding_and_reads_mutations() {
    check(true);
}
#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, forced eager, fresh trace and actual Metal"]
fn mlx_eager_session_registered_input_retains_original_funding_and_reads_mutations() {
    check(false);
}
