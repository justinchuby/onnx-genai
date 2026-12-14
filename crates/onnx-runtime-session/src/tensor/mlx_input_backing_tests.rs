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

#[cfg(feature = "staged-kv-tail-test-probe")]
#[path = "mlx_input_backing_tests/staged_kv_tail.rs"]
mod staged_kv_tail;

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
    .map(|class| {
        factory
            .prepare_scope(
                &funding,
                class,
                onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            )
            .unwrap()
    })
    .collect();
    let resources = Arc::new(ExecutionResources::new(domain, scopes).unwrap());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "registered_input_fixture",
                "mlx",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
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

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, forced eager, fresh trace and actual Metal"]
fn mlx_fixed_scatter_copies_only_one_aliased_row() {
    use onnx_runtime_ir::{Attribute, TensorData, WeightRef, static_shape};

    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 29);
    let data = g.create_named_value("data", DataType::Float32, static_shape([1, 2, 8, 4]));
    let index = g.create_named_value("slot", DataType::Int64, static_shape([]));
    let updates = g.create_named_value("updates", DataType::Float32, static_shape([1, 2, 1, 4]));
    let reshaped = g.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
    let expanded = g.create_value(DataType::Int64, static_shape([1, 2, 1, 4]));
    let out = g.create_named_value("present", DataType::Float32, static_shape([1, 2, 8, 4]));
    for id in [data, index, updates] {
        g.add_input(id);
    }
    g.add_output(out);
    let mut constant = |dims: &[i64]| {
        let v = g.create_value(DataType::Int64, static_shape([dims.len()]));
        g.set_initializer(
            v,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![dims.len()],
                dims.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ))),
        );
        v
    };
    let axes = constant(&[0, 1, 2, 3]);
    let shape = constant(&[1, 2, 1, 4]);
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(index), Some(axes)],
        vec![reshaped],
    ));
    g.insert_node(Node::new(
        NodeId(1),
        "Expand",
        vec![Some(reshaped), Some(shape)],
        vec![expanded],
    ));
    let mut scatter = Node::new(
        NodeId(2),
        "ScatterElements",
        vec![Some(data), Some(expanded), Some(updates)],
        vec![out],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    g.insert_node(scatter);
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 64 << 20, 0)),
        requests: AtomicUsize::new(0),
    });
    let memory = CpuBufferMemory::governed(&manager, books).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx_scatter_fixture",
                "metal",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::Exclusive,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(g, Arc::new(WeightStore::new()))
        .execution_provider(plugin)
        .build()
        .unwrap();
    let partition = session
        .graph()
        .nodes
        .values()
        .find(|node| crate::plugin_interop::plugin_shape_graph(node).is_some())
        .expect("fixture must execute through the compiled MLX partition");
    assert!(crate::plugin_interop::plugin_supports_host_alias(
        partition, "data", "present", "slot", 2, 1
    ));
    assert!(!crate::plugin_interop::plugin_supports_host_alias(
        partition, "data", "present", "slot", 2, 2
    ));
    assert!(!crate::plugin_interop::plugin_supports_host_alias(
        partition, "data", "present", "other", 2, 1
    ));
    let dims = vec![1, 2, 8, 4];
    let mut expected: Vec<f32> = (0..64).map(|v| v as f32).collect();
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut state = Tensor::from_f32(&dims, &expected).unwrap();
    let original_address = state.as_bytes().as_ptr();
    let run = |session: &mut crate::InferenceSession,
               slot: &Tensor,
               updates: &Tensor,
               state: &mut Tensor| {
        let mut binding = crate::ExternalTensorBinding::alias_host("data", "present", state);
        // SAFETY: the fixture uses owned Host tensors and synchronous MLX publication.
        unsafe {
            session.run_with_external_tensor_bindings(
                &[("slot", slot), ("updates", updates)],
                std::slice::from_mut(&mut binding),
            )
        }
        .map(|(outputs, _)| outputs)
    };
    let invalid_slot = Tensor::from_i64(&[], &[8]).unwrap();
    let updates = Tensor::from_f32(&[1, 2, 1, 4], &[99.0; 8]).unwrap();
    assert!(
        run(&mut session, &invalid_slot, &updates, &mut state).is_err(),
        "an out-of-range slot must fail before publishing a write"
    );
    assert_eq!(state.as_bytes(), bytes(&expected));
    assert_eq!(state.as_bytes().as_ptr(), original_address);

    let negative_slot = Tensor::from_i64(&[], &[-1]).unwrap();
    assert!(run(&mut session, &negative_slot, &updates, &mut state).is_err());
    assert_eq!(state.as_bytes(), bytes(&expected));
    for (row, value) in [(7_i64, 99_f32), (2, -10.0)] {
        let slot = Tensor::from_i64(&[], &[row]).unwrap();
        let updates = Tensor::from_f32(&[1, 2, 1, 4], &[value; 8]).unwrap();
        for head in 0..2 {
            let start = head * 32 + row.rem_euclid(8) as usize * 4;
            expected[start..start + 4].fill(value);
        }
        let result = run(&mut session, &slot, &updates, &mut state).unwrap();
        assert!(result[0].is_none());
        assert_eq!(state.as_bytes(), bytes(&expected));
        assert_eq!(state.as_bytes().as_ptr(), original_address);
    }
    let unbound = Tensor::from_f32(&dims, &expected).unwrap();
    let slot = Tensor::from_i64(&[], &[0]).unwrap();
    let updates = Tensor::from_f32(&[1, 2, 1, 4], &[2.0; 8]).unwrap();
    let result = session
        .run(&[("data", &unbound), ("slot", &slot), ("updates", &updates)])
        .unwrap();
    assert_eq!(unbound.as_bytes(), bytes(&expected));
    expected[..4].fill(2.0);
    expected[32..36].fill(2.0);
    assert_eq!(result[0].as_bytes(), bytes(&expected));

    // Use the same partition with a genuinely managed, page-aligned owner.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    let state = Tensor::from_f32(&dims, &expected).unwrap();
    let mut registered = HostTensorAllocator::new(cpu)
        .unwrap()
        .prepare_retained_host_cache(state, page)
        .unwrap();
    assert!(registered.retained_host_owner().is_some());
    let slot = Tensor::from_i64(&[], &[5]).unwrap();
    let run_registered = |session: &mut crate::InferenceSession, state: &mut Tensor| {
        let mut alias = crate::ExternalTensorBinding::alias_host("data", "present", state);
        // SAFETY: writes are synchronous and confined to the certified row.
        // A failed Metal read join quarantines the registered original owner.
        unsafe {
            session.run_with_external_tensor_bindings(
                &[("slot", &slot), ("updates", &updates)],
                std::slice::from_mut(&mut alias),
            )
        }
        .map(|(outputs, _)| outputs)
    };
    let result = run_registered(&mut session, &mut registered).unwrap();
    assert!(result[0].is_none());
    expected[20..24].fill(2.);
    expected[52..56].fill(2.);
    assert_eq!(registered.try_as_host_bytes().unwrap(), bytes(&expected));
    if std::env::var_os("NXRT_MLX_TEST_ALIAS_FAILED_JOIN").is_some() {
        let probe = CompletionProbe::install(
            std::path::Path::new(&std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap()),
            3,
        );
        let failed_publication = run_registered(&mut session, &mut registered);
        let was_in_flight = probe.encoded() && probe.value().is_none();
        let rejected_write = registered.unique_host_bytes_mut().err();
        let rejected_read = registered.try_as_host_bytes().err();
        let rejected_retry = run_registered(&mut session, &mut registered).err();
        probe.open();
        assert!(
            was_in_flight,
            "probe must block a real GPU read of the alias"
        );
        assert!(
            failed_publication
                .unwrap_err()
                .to_string()
                .contains("injected completion join failure")
        );
        for error in [rejected_write, rejected_read, rejected_retry] {
            assert!(error.unwrap().to_string().contains("quarantined"));
        }
    }
    drop(session);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    // This scoped alias has no registered backing. Successful runs must
    // isolate its input before evaluation, even though publication is a delta.
    let protected_input_copies: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.host_alias_copy_in" && e["args"]["input"] == "data")
        .map(|e| e["args"]["bytes"].as_u64().unwrap())
        .collect();
    assert_eq!(protected_input_copies, [256, 256]);
    let copies: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.output_copy" && e["args"]["output"] == "present")
        .map(|e| {
            (
                e["args"]["delta"].as_bool().unwrap(),
                e["args"]["bytes"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(copies, [(true, 32), (true, 32), (false, 256), (true, 32)]);
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, forced eager, fresh trace and actual Metal"]
fn mlx_linear_tensor_scatter_publishes_only_the_aliased_interval() {
    use onnx_runtime_ir::{Attribute, static_shape};

    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let data = graph.create_named_value("data", DataType::Float32, static_shape([1, 2, 8, 4]));
    let updates =
        graph.create_named_value("updates", DataType::Float32, static_shape([1, 2, 2, 4]));
    let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
    let present =
        graph.create_named_value("present", DataType::Float32, static_shape([1, 2, 8, 4]));
    for input in [data, updates, start] {
        graph.add_input(input);
    }
    graph.add_output(present);
    let mut scatter = Node::new(
        NodeId(0),
        "TensorScatter",
        vec![Some(data), Some(updates), Some(start)],
        vec![present],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(scatter);

    let cpu = Arc::new(CpuExecutionProvider::new().unwrap());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx_tensor_scatter_fixture",
                "metal",
                Default::default(),
                crate::plugin_interop::HostPluginPlacement::Exclusive,
            )
            .unwrap(),
            cpu,
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(plugin)
        .build()
        .unwrap();
    let shape = [1, 2, 8, 4];
    let mut expected: Vec<f32> = (0..64).map(|v| v as f32).collect();
    let mut state = Tensor::from_f32(&shape, &expected).unwrap();
    let updates = Tensor::from_f32(&[1, 2, 2, 4], &[100.0; 16]).unwrap();
    let run = |session: &mut crate::InferenceSession, state: &mut Tensor, start| {
        let start = Tensor::from_i64(&[1], &[start]).unwrap();
        let mut binding = crate::ExternalTensorBinding::alias_host("data", "present", state);
        // SAFETY: the state is an exclusive Host allocation, lent to one
        // synchronous execution, and TensorScatter permits an aliased output.
        unsafe {
            session.run_with_external_tensor_bindings(
                &[("updates", &updates), ("start", &start)],
                std::slice::from_mut(&mut binding),
            )
        }
    };
    assert!(run(&mut session, &mut state, 7).is_err());
    assert_eq!(
        state.as_bytes(),
        Tensor::from_f32(&shape, &expected).unwrap().as_bytes()
    );
    assert!(run(&mut session, &mut state, 3).unwrap().0[0].is_none());
    expected[12..20].fill(100.0);
    expected[44..52].fill(100.0);
    assert_eq!(
        state.as_bytes(),
        Tensor::from_f32(&shape, &expected).unwrap().as_bytes()
    );
    drop(session);

    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let output_copies: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.output_copy" && e["args"]["output"] == "present")
        .map(|e| (e["args"]["delta"].as_bool(), e["args"]["bytes"].as_u64()))
        .collect();
    assert_eq!(output_copies, [(Some(true), Some(64))]);
}

/// Explicit feature-built fixture API. Ordinary production plugins omit these
/// symbols. Keeping this loader alive also keeps every probe callback resident.
struct CompletionProbe {
    image: usize,
    raw: usize,
    encoded: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    output_donatable: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    donation_reused: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    open: unsafe extern "C" fn(*const std::ffi::c_void),
    result: unsafe extern "C" fn(*const std::ffi::c_void, *mut f32) -> i32,
    release: unsafe extern "C" fn(*const std::ffi::c_void),
}
impl CompletionProbe {
    fn install(path: &std::path::Path, mode: u32) -> Self {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: fixture symbols have the exact signatures below. The image
        // and unique owned probe handle remain live through worker completion.
        unsafe {
            let image = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            assert!(
                !image.is_null(),
                "load the explicit completion-test-probe plugin"
            );
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {{
                    let pointer = libc::dlsym(image, $name.as_ptr().cast());
                    assert!(!pointer.is_null(), "plugin omits test-only probe symbol");
                    std::mem::transmute::<*mut std::ffi::c_void, $ty>(pointer)
                }};
            }
            let storage_contract = symbol!(
                b"nxrt_mlx_completion_probe_storage_contract\0",
                unsafe extern "C" fn(*mut std::ffi::c_char, usize) -> i32
            );
            let mut error = [0 as std::ffi::c_char; 1024];
            let status = storage_contract(error.as_mut_ptr(), error.len());
            assert_eq!(
                status,
                0,
                "physical storage alias/epoch/move contract: {}",
                std::ffi::CStr::from_ptr(error.as_ptr()).to_string_lossy()
            );
            let install = symbol!(
                b"nxrt_mlx_completion_probe_install\0",
                unsafe extern "C" fn(u32, *mut *const std::ffi::c_void) -> i32
            );
            let mut raw = std::ptr::null();
            assert_eq!(install(mode, &mut raw), 0, "install Metal completion probe");
            assert!(!raw.is_null());
            Self {
                image: image as usize,
                raw: raw as usize,
                encoded: symbol!(
                    b"nxrt_mlx_completion_probe_encoded\0",
                    unsafe extern "C" fn(*const std::ffi::c_void) -> i32
                ),
                output_donatable: symbol!(
                    b"nxrt_mlx_completion_probe_output_donatable\0",
                    unsafe extern "C" fn(*const std::ffi::c_void) -> i32
                ),
                donation_reused: symbol!(
                    b"nxrt_mlx_completion_probe_donation_reused\0",
                    unsafe extern "C" fn(*const std::ffi::c_void) -> i32
                ),
                open: symbol!(
                    b"nxrt_mlx_completion_probe_open\0",
                    unsafe extern "C" fn(*const std::ffi::c_void)
                ),
                result: symbol!(
                    b"nxrt_mlx_completion_probe_result\0",
                    unsafe extern "C" fn(*const std::ffi::c_void, *mut f32) -> i32
                ),
                release: symbol!(
                    b"nxrt_mlx_completion_probe_release\0",
                    unsafe extern "C" fn(*const std::ffi::c_void)
                ),
            }
        }
    }
    fn encoded(&self) -> bool {
        // SAFETY: this fixture retains its unique live native control.
        unsafe { (self.encoded)(self.raw as *const _) != 0 }
    }
    fn output_donatable(&self) -> Option<bool> {
        // SAFETY: fixture control remains live, and its query reads an atomic.
        match unsafe { (self.output_donatable)(self.raw as *const _) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn donation_reused(&self) -> Option<bool> {
        // SAFETY: fixture control remains live and the query reads an atomic.
        match unsafe { (self.donation_reused)(self.raw as *const _) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn open(&self) {
        // SAFETY: shared-event signaling is explicitly safe from the controller.
        unsafe { (self.open)(self.raw as *const _) };
    }
    fn value(&self) -> Option<f32> {
        let mut value = 0.;
        // SAFETY: native control and output remain live for the call.
        (unsafe { (self.result)(self.raw as *const _, &mut value) } != 0).then_some(value)
    }
}
impl Drop for CompletionProbe {
    fn drop(&mut self) {
        // Always unblock GPU work, including assertion/timeout unwinding.
        self.open();
        // SAFETY: this is the one release of this owned fixture handle. Normal
        // test flow joins the run worker before releasing code or control.
        unsafe {
            (self.release)(self.raw as *const _);
            libc::dlclose(self.image as *mut _);
        }
    }
}
fn completion_gate(mode: u32, scoped: bool) {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };
    let path = std::path::PathBuf::from(
        std::env::var_os("NXRT_MLX_PLUGIN_PATH")
            .expect("select the explicit completion-test-probe plugin"),
    );
    let worker_path = path.clone();
    let (ready_tx, ready_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let (returned_tx, returned_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(Books {
            inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                64 << 20,
                0,
            )),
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
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    worker_path.clone(),
                    None,
                    "completion_gate_fixture",
                    "mlx",
                    Default::default(),
                    crate::plugin_interop::HostPluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                cpu.clone(),
            )
            .unwrap(),
        );
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph(), Arc::new(WeightStore::new()))
            .execution_provider(plugin);
        if scoped {
            let factory = NativeArenaFactory::load(&worker_path).unwrap();
            let domain = cpu.resource_domain().unwrap().clone();
            let funding = domain.funding(DeviceKey::HOST).unwrap();
            let scopes = [
                ResourceClass::Weights,
                ResourceClass::SessionWorkspace,
                ResourceClass::StepWorkspace,
            ]
            .into_iter()
            .map(|class| {
                factory
                    .prepare_scope(
                        &funding,
                        class,
                        onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                    )
                    .unwrap()
            })
            .collect();
            builder = builder
                .execution_resources(Arc::new(ExecutionResources::new(domain, scopes).unwrap()));
        }
        let mut session = builder.build().unwrap();
        let mut input = binding(cpu.clone(), &memory, page, true);
        run(&mut session, &mut input, 7.);
        let identity = input.borrowed_input_backing().unwrap().identity();
        ready_tx
            .send((
                manager.clone(),
                memory.clone(),
                books.clone(),
                identity,
                page * 2,
                Arc::downgrade(&input.retained_owner.as_ref().unwrap().0),
            ))
            .unwrap_or_else(|_| panic!("completion controller closed before the worker was ready"));
        go_rx.recv().unwrap();
        let failure = session
            .run_with_device_bindings(&[], std::slice::from_mut(&mut input))
            .expect_err("probe must fail the actual native Compute")
            .to_string();
        returned_tx.send(()).unwrap();
        let mut refusals = Vec::new();
        if mode == 3 {
            refusals.push(input.write_bytes(0, &[0]).unwrap_err().to_string());
            refusals.push(
                session
                    .run_with_device_bindings(&[], std::slice::from_mut(&mut input))
                    .expect_err("poisoned binding must refuse the next dispatch")
                    .to_string(),
            );
            // A fresh valid original allocation must not revive the failed Plan.
            let mut replacement = binding(cpu.clone(), &memory, page, true);
            refusals.push(
                session
                    .run_with_device_bindings(&[], std::slice::from_mut(&mut replacement))
                    .expect_err("failed compiled state must reject replacement inputs")
                    .to_string(),
            );
            drop(replacement);
        }
        drop(input);
        drop(session);
        drop(cpu);
        memory.trim_idle(u64::MAX).unwrap();
        // Send only after both caller and native cache were dropped: the blocked
        // GPU read must retain the actual original owner independently.
        done_tx.send((failure, refusals)).unwrap();
    });
    let (manager, memory, books, identity, bytes, original_owner) =
        ready_rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let probe = CompletionProbe::install(&path, mode);
    go_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !probe.encoded() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let encoded = probe.encoded();
    // Observe Compute itself, before any caller/session destructor could add a
    // second synchronization and conceal a missing production error barrier.
    let returned_early = returned_rx.recv_timeout(Duration::from_millis(150)).is_ok();
    let early = if mode == 3 {
        done_rx.recv_timeout(Duration::from_secs(1)).ok()
    } else {
        done_rx.try_recv().ok()
    };
    let output_donatable = probe.output_donatable();
    let donation_reused = probe.donation_reused();
    let original_owner_count = original_owner.strong_count();
    let before = manager.snapshot().unwrap();
    let original_charge = before
        .allocations
        .iter()
        .find(|a| a.identity == identity)
        .map(|a| a.charged_bytes);
    // Cleanup before assertions: even a broken barrier must not hang the host.
    probe.open();
    let done = early
        .clone()
        .or_else(|| done_rx.recv_timeout(Duration::from_secs(10)).ok());
    let joined = worker.join();
    let deadline = Instant::now() + Duration::from_secs(5);
    while probe.value().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let read_value = probe.value();
    let deadline = Instant::now() + Duration::from_secs(5);
    while original_owner.strong_count() != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let final_owner_count = original_owner.strong_count();
    drop(probe);
    assert!(
        encoded,
        "actual Metal primitive did not encode its blocked original-input read"
    );
    assert_eq!(
        original_charge,
        Some(bytes as u64),
        "GPU work must retain the exact original funded allocation"
    );
    assert!(
        joined.is_ok(),
        "native Run worker failed outside the expected error boundary"
    );
    let (failure, refusals) =
        done.expect("Compute did not return after the controller opened its gate");
    assert_eq!(
        read_value,
        Some(if mode == 5 { -7. } else { 7. }),
        "GPU must produce the final observation from the actual original input"
    );
    if !matches!(mode, 4 | 6) {
        assert_eq!(
            output_donatable,
            Some(true),
            "completion retention must preserve ordinary output donation while GPU work is pending"
        );
    }
    if mode == 5 {
        assert_eq!(
            donation_reused,
            Some(true),
            "the actual next negative primitive must reuse the first output buffer while GPU work is pending"
        );
    }
    if mode == 3 {
        assert!(
            returned_early,
            "injected failed join must return so the host can quarantine"
        );
        assert!(
            early.is_some(),
            "caller and native cache must retire while the GPU read remains blocked"
        );
        assert!(
            original_owner_count > 0,
            "native completion must retain the original owner object, not merely rely on manager quarantine"
        );
        assert_eq!(
            final_owner_count, 0,
            "actual completion must retire the last native original-owner reference"
        );
        assert!(failure.contains("join failure"), "{failure}");
        assert!(
            refusals.iter().all(|error| error.contains("quarantined")),
            "{refusals:?}"
        );
        memory.trim_idle(u64::MAX).unwrap();
        assert!(
            contains(&manager, identity),
            "failed completion must never refund its original grant"
        );
        assert!(books.used(Tier::Host) >= bytes as u64);
    } else {
        assert!(
            !returned_early,
            "Compute returned before the actual GPU input read completed"
        );
        let expected = if mode == 2 {
            "panic"
        } else if mode == 4 {
            "primitive error"
        } else if mode == 6 {
            "completion error after explicit Metal commit"
        } else {
            "completion error"
        };
        assert!(failure.contains(expected), "{failure}");
        released(&manager, &memory, identity);
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
macro_rules! completion_gate_test {
    ($name:ident, $mode:expr, $scoped:expr) => {
        #[test]
        #[ignore = "requires the explicit completion-test-probe plugin and actual Metal; run each in a fresh process"]
        fn $name() { completion_gate($mode, $scoped); }
    };
}
completion_gate_test!(mlx_error_waits_for_original_gpu_read_scoped, 1, true);
completion_gate_test!(mlx_explicit_command_joins_original_gpu_read, 6, true);
completion_gate_test!(mlx_error_waits_for_original_gpu_read_unscoped, 1, false);
completion_gate_test!(mlx_panic_waits_for_original_gpu_read_scoped, 2, true);
completion_gate_test!(mlx_panic_waits_for_original_gpu_read_unscoped, 2, false);
completion_gate_test!(
    mlx_failed_join_quarantines_original_and_compiled_state_scoped,
    3,
    true
);
completion_gate_test!(
    mlx_failed_join_quarantines_original_and_compiled_state_unscoped,
    3,
    false
);
completion_gate_test!(
    mlx_primitive_error_retains_original_gpu_read_scoped,
    4,
    true
);
completion_gate_test!(
    mlx_primitive_error_retains_original_gpu_read_unscoped,
    4,
    false
);

completion_gate_test!(
    mlx_next_primitive_reuses_pending_output_storage_scoped,
    5,
    true
);
completion_gate_test!(
    mlx_next_primitive_reuses_pending_output_storage_unscoped,
    5,
    false
);
