#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc};

use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, DeviceType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_session::{
    InferenceSession, PluginExecutionProvider, Tensor, plugin_interop::PluginDeviceEnumeration,
    plugin_interop::PluginDeviceFactory, plugin_interop::PluginDeviceGeometry,
    plugin_interop::StrictDevicePluginSpec,
};

fn cuda_plugin_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .map(PathBuf::from)
        .ok_or("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?
        .canonicalize()?)
}

fn relu_graph(extent: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([extent]));
    let output = graph.create_named_value("y", DataType::Float32, static_shape([extent]));
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    graph
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_executes_without_cpu_fallback() -> Result<(), Box<dyn std::error::Error>> {
    let library = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |library, extent| {
        // SAFETY: the runner supplies a trusted CUDA plugin whose stream work
        // completes before synchronous readback returns the staged output.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                library,
                None,
                "cuda_ep",
                DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
        }
        .expect("configure the trusted CUDA Device profile");
        let plugin = PluginExecutionProvider::new(spec, cpu.clone())
            .expect("bind trusted CUDA Device provider to CPU staging");
        InferenceSession::builder()
            .model_graph(relu_graph(extent), Default::default())
            .execution_provider(Arc::new(plugin))
            .cpu_fallback_provider(cpu.clone())
            .option("optimization", "none")
            .build()
    };

    let mut session = build(library.clone(), 4)?;
    let nodes: Vec<_> = session
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(
        nodes,
        ["NativePluginFused"],
        "Relu must execute in the CUDA plugin"
    );
    let x = Tensor::from_f32(&[4], &[-3., 2., -1., 5.])?;
    let outputs = session.run(&[("x", &x)])?;
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 5.]);
    drop(session);

    let Err(error) = build(library, 0) else {
        panic!("an empty Device boundary must fail even with a CPU fallback configured");
    };
    assert!(error.to_string().contains("empty or oversized"), "{error}");
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn governed_cuda_plugin_denies_then_runs_with_host_funding()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::GovernedDeviceMemory;
    use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseAccounting, LeaseLedger, MemoryAuthorityId, MemoryGovernor, MemoryLease,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Debug)]
    struct Observed {
        ledger: Arc<LeaseLedger>,
        largest_claim: AtomicU64,
    }
    impl LeaseAccounting for Observed {
        fn try_claim(&self, tier: Tier, bytes: u64, role: MemoryRole) -> Result<(), MemoryError> {
            LeaseAccounting::try_claim(self.ledger.as_ref(), tier, bytes, role)?;
            self.largest_claim.fetch_max(bytes, Ordering::Relaxed);
            Ok(())
        }

        fn release(&self, tier: Tier, bytes: u64) {
            LeaseAccounting::release(self.ledger.as_ref(), tier, bytes);
        }
    }
    struct Governor(Arc<Observed>);
    impl MemoryGovernor for Governor {
        fn authority_id(&self, _: Tier) -> MemoryAuthorityId {
            LeaseAccounting::authority_id(self.0.ledger.as_ref()).unwrap()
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
    }

    let path = cuda_plugin_path()?;
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 0, 0, 0);
    let observed = Arc::new(Observed {
        ledger: ledger.clone(),
        largest_claim: AtomicU64::new(0),
    });
    let memory = GovernedDeviceMemory::new(0, Arc::new(Governor(observed.clone())))?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |graph| -> Result<InferenceSession, Box<dyn std::error::Error>> {
        // SAFETY: the runner supplies a trusted image with synchronous readback.
        let spec = unsafe {
            StrictDevicePluginSpec::new(
                path.clone(),
                None,
                "cuda_ep",
                DeviceType::Cuda,
                Default::default(),
                PluginDeviceFactory::Governed(memory.clone()),
                PluginDeviceGeometry::Static,
            )
        }?;
        let plugin = PluginExecutionProvider::new(spec, cpu.clone())?;
        Ok(InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(plugin))
            .cpu_fallback_provider(cpu.clone())
            .option("optimization", "none")
            .build()?)
    };

    let input = Tensor::from_f32(&[4], &[-3., 2., -1., 5.])?;
    {
        let mut denied = build(relu_graph(4))?;
        let error = denied
            .run(&[("x", &input)])
            .expect_err("zero budget must deny staging");
        assert!(
            format!("{error:#}").contains("allocator rejected"),
            "{error:#}"
        );
        assert_eq!(ledger.used(Tier::Device), 0);
        assert_eq!(observed.largest_claim.load(Ordering::Relaxed), 0);
    }
    ledger.set_limit(Tier::Device, 64 << 20);
    let mut funded = build(relu_graph(4))?;
    let nodes: Vec<_> = funded
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(nodes, ["NativePluginFused"]);
    assert_eq!(observed.largest_claim.load(Ordering::Relaxed), 0);
    let outputs = funded.run(&[("x", &input)])?;
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 5.]);
    assert!(observed.largest_claim.load(Ordering::Relaxed) >= 16);
    drop(outputs);
    drop(funded);

    let add_graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let bias = graph.create_named_value("bias", DataType::Float32, static_shape([1]));
        let next_bias = graph.create_named_value("next_bias", DataType::Float32, static_shape([1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
        graph.add_input(x);
        graph.add_output(z);
        graph.set_initializer(
            bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                1_f32.to_le_bytes().to_vec(),
            ))),
        );
        graph.set_initializer(
            next_bias,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                3_f32.to_le_bytes().to_vec(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(bias)],
            vec![y],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(y), Some(next_bias)],
            vec![z],
        ));
        graph
    };
    ledger.set_limit(Tier::Device, 0);
    let Err(error) = build(add_graph()) else {
        panic!("an unfunded initializer must fail during Compile, before any Run");
    };
    assert!(
        format!("{error:#}").contains("governed initializer"),
        "{error:#}"
    );

    ledger.set_limit(Tier::Device, 64 << 20);
    let mut funded = build(add_graph())?;
    assert!(
        ledger.used(Tier::Device) >= 4,
        "Compile must fund the initializer before Run"
    );
    assert_eq!(
        funded
            .graph()
            .nodes()
            .values()
            .map(|n| n.op_type.as_str())
            .collect::<Vec<_>>(),
        ["NativePluginFused"]
    );
    for _ in 0..2 {
        let outputs = funded.run(&[("x", &input)])?;
        assert_eq!(outputs[0].to_vec_f32(), [1., 6., 3., 9.]);
    }
    drop(funded);
    // CUDA retires sealed allocations on its release worker, even after the
    // last session owner drops.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let remaining = ledger.used(Tier::Device);
        if remaining == 0 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{remaining} Device bytes remain funded after waiting for CUDA retirement"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}
#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_reuses_resident_input() -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        PluginDeviceInput, PluginDeviceOutput, PluginExecutionPlan, PluginLibrary,
        PluginOutputDisposition,
    };

    let path = cuda_plugin_path()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    // SAFETY: the runner supplies a trusted image whose CUDA work completes
    // on the invocation stream before Flush returns.
    let library = unsafe { PluginLibrary::open(&path)?.with_device_execution() }
        .with_empty_device_enumeration();
    let (_, kernel) = PluginExecutionPlan::compile_tensor_body(
        &relu_graph(4),
        None,
        &library,
        None,
        "cuda:0",
        cpu,
    )?;
    let seed = [-3_f32, 2., -1., 5.].map(f32::to_ne_bytes).concat();
    let invocation = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let run = |input| {
        let mut outputs = invocation.run(vec![input], None)?;
        assert_eq!(outputs.len(), 1);
        let Some(PluginDeviceOutput::Resident(output)) = outputs.pop() else {
            panic!("expected a resident output");
        };
        Ok::<_, nxrt_ep_api::EpError>(output)
    };
    let resident = run(PluginDeviceInput::Host(&seed))?;
    let first = run(PluginDeviceInput::Resident(&resident))?;
    let second = run(PluginDeviceInput::Resident(&resident))?;
    // Both independently produced outputs can also serve as resident inputs.
    for output in [&first, &second] {
        run(PluginDeviceInput::Resident(output))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a CUDA-enabled cdylib; set ONNX_GENAI_CUDA_EP_LIB"]
fn configured_cuda_factory_updates_fixed_kv_in_its_growable_backing()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        PluginDeviceAlias, PluginDeviceInput, PluginOutputDisposition,
        cuda_plugin::{CUDA_EP_LIB_ENV, CudaPluginFactoryHandle},
    };

    if std::env::var_os(CUDA_EP_LIB_ENV).is_none() {
        return Err("set ONNX_GENAI_CUDA_EP_LIB to the CUDA-enabled plugin cdylib".into());
    }

    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let capacity = 8 << 20;
    let kv_shape = [1, 1, capacity, 2];
    let past = graph.create_named_value("past", DataType::Float32, static_shape(kv_shape));
    let current =
        graph.create_named_value("current", DataType::Float32, static_shape([1, 1, 1, 2]));
    let pos = graph.create_named_value("pos", DataType::Int64, static_shape([1, 1]));
    let present = graph.create_named_value("present", DataType::Float32, static_shape(kv_shape));
    for input in [past, current, pos] {
        graph.add_input(input);
    }
    graph.add_output(present);
    graph.insert_node(
        Node::new(
            NodeId(0),
            "KvCacheCapacityAppend",
            vec![Some(past), Some(current), Some(pos)],
            vec![present],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN),
    );
    let spec =
        StrictDevicePluginSpec::from_cuda_factory(factory.clone(), PluginDeviceGeometry::Static)?;
    let provider = Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?);
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider.clone())
        .cpu_fallback_provider(cpu)
        .option("optimization", "none")
        .build()?;
    let plan = provider.prepare_resident_invocation_with_aliases(
        &session,
        &[PluginOutputDisposition::Resident],
        &[PluginDeviceAlias {
            input: 0,
            output: 0,
        }],
    )?;
    let row_bytes = 2 * size_of::<f32>();
    let seed = [0u8; 16];
    let mut allocation = factory.allocate_committed(
        capacity * row_bytes,
        256,
        std::slice::from_ref(&(0..seed.len())),
    )?;
    let address = allocation.as_ptr();
    factory.copy_from_host(&seed, &mut allocation)?;
    // SAFETY: the seed upload is complete. KvCacheCapacityAppend only writes
    // the selected row, which is mapped before each call; no graph borrows it.
    let past = unsafe { plan.bind_cuda_input(0, allocation, None)? };
    let first_data = [1_f32, 2.].map(f32::to_ne_bytes).concat();
    let mut captured = plan.capture_fixed_cuda(
        vec![
            PluginDeviceInput::InPlace(past),
            PluginDeviceInput::Host(&first_data),
            PluginDeviceInput::Host(&1_i64.to_ne_bytes()),
        ],
        None,
    )?;
    let offset = (capacity - 1) * row_bytes;
    captured.commit_aliased_backing(&[(0, offset..offset + row_bytes)])?;
    let current = [3_f32, 4.].map(f32::to_ne_bytes).concat();
    let pos = ((capacity - 1) as i64).to_ne_bytes();
    captured.replay_with_inputs(&[(1, &current), (2, &pos)])?;
    let outputs = captured.finish()?;
    let allocation = outputs[0]
        .cuda_allocation()
        .expect("replay and growth keep the original allocation owner");
    assert_eq!(allocation.as_ptr(), address);
    let mut first = [0; 16];
    factory.copy_to_host(allocation, &mut first)?;
    assert_eq!(
        first.as_slice(),
        &[0_f32, 0., 1., 2.].map(f32::to_ne_bytes).concat()
    );
    let mut tail = factory.allocate(row_bytes, 256)?;
    factory.copy_device_to_device(allocation, offset, &mut tail, 0, row_bytes)?;
    factory.sync()?;
    let mut last = [0; 8];
    factory.copy_to_host(&tail, &mut last)?;
    assert_eq!(last.as_slice(), &[3_f32, 4.].map(f32::to_ne_bytes).concat());
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and a CUDA-enabled cdylib; set ONNX_GENAI_CUDA_EP_LIB"]
fn configured_cuda_factory_shares_resident_tensors_between_plans()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition,
        cuda_plugin::{CUDA_EP_LIB_ENV, CudaPluginFactoryHandle},
    };

    if std::env::var_os(CUDA_EP_LIB_ENV).is_none() {
        return Err("set ONNX_GENAI_CUDA_EP_LIB to the CUDA-enabled plugin cdylib".into());
    }
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let graph = relu_graph(4);
    let compile = |factory: &CudaPluginFactoryHandle, output| {
        let (_, kernel) = factory.compile_device_graph(&graph, None, cpu.clone())?;
        kernel.prepare_device_invocation(&[output])
    };
    let producer = compile(&factory, PluginOutputDisposition::Resident)?;
    let spec =
        StrictDevicePluginSpec::from_cuda_factory(factory.clone(), PluginDeviceGeometry::Static)?;
    let provider = Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?);
    let mut consumer_graph = graph.clone();
    let prior = consumer_graph.outputs()[0];
    let output = consumer_graph.create_named_value("out", DataType::Float32, static_shape([4]));
    consumer_graph.insert_node(Node::new_with_output_slots(
        NodeId(1),
        "Dropout",
        vec![Some(prior), None, None],
        vec![Some(output), None],
    ));
    consumer_graph.set_outputs(vec![output]);
    let session = InferenceSession::builder()
        .model_graph(consumer_graph, Default::default())
        .execution_provider(provider.clone())
        .cpu_fallback_provider(cpu.clone())
        .option("optimization", "none")
        .build()?;
    let consumer =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
    let unrelated_factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let unrelated_consumer = compile(&unrelated_factory, PluginOutputDisposition::Host)?;
    drop((factory, unrelated_factory, session, provider));

    let input = [-3_f32, 2., -1., 5.].map(f32::to_ne_bytes).concat();
    let outputs = producer.run(vec![PluginDeviceInput::Host(&input)], None)?;
    let [PluginDeviceOutput::Resident(resident)] = outputs.as_slice() else {
        panic!("expected a single resident CUDA tensor");
    };
    let Err(error) = unrelated_consumer.run(vec![PluginDeviceInput::Resident(resident)], None)
    else {
        panic!("a separate factory on the same ordinal must not accept this allocation");
    };
    assert!(
        error.to_string().contains("same configured CUDA factory"),
        "{error}"
    );

    // The result owns the original allocator and factory independently of its plan handle.
    drop(producer);
    let outputs = consumer.run(vec![PluginDeviceInput::Resident(resident)], None)?;
    let [PluginDeviceOutput::Host(result)] = outputs.as_slice() else {
        panic!("expected one explicit Host readback from the second CUDA plan");
    };
    assert_eq!(result, &[0_f32, 2., 0., 5.].map(f32::to_ne_bytes).concat());
    Ok(())
}

#[test]
#[ignore = "requires CUDA VMM on an NVIDIA GPU and the CUDA-enabled cdylib; set ONNX_GENAI_CUDA_EP_LIB"]
fn configured_cuda_factory_grows_governed_backing_without_moving_data()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::{
        abi::{
            GovernedDeviceMemory,
            cuda_plugin::{CUDA_EP_LIB_ENV, CudaPluginFactoryHandle},
        },
        offload::DeviceOffloadPolicy,
    };
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    if std::env::var_os(CUDA_EP_LIB_ENV).is_none() {
        return Err("set ONNX_GENAI_CUDA_EP_LIB to the CUDA-enabled plugin cdylib".into());
    }
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 64 << 20, 0, 0);
    let governor = GovernedDeviceMemory::new(0, Arc::new(LedgerGovernor::new(ledger)))?;
    let factory = CudaPluginFactoryHandle::open(
        0,
        Some(DeviceOffloadPolicy {
            dynamic_kv_weight_lending: false,
            ..DeviceOffloadPolicy::default()
        }),
        Some(governor),
    )?;
    let size = 64 << 20;
    let offset = 32 << 20;
    let mut state = factory.allocate_committed(size, 256, std::slice::from_ref(&(0..4)))?;
    let base = state.as_ptr();
    let initial = factory.allocation_committed_bytes(&state)?;
    assert!(initial >= 4 && initial < size);
    factory.copy_from_host(&[1, 2, 3, 4], &mut state)?;

    assert!(
        factory
            .commit_allocation_ranges(&[(&state, offset..offset + 4), (&state, size..size + 4)])
            .is_err()
    );
    assert_eq!(factory.allocation_committed_bytes(&state)?, initial);
    factory.commit_allocation_ranges(&[(&state, offset..offset + 4)])?;
    let grown = factory.allocation_committed_bytes(&state)?;
    assert!(grown > initial && grown < size);
    assert_eq!(state.as_ptr(), base);
    factory.copy_from_host_at(&[5, 6, 7, 8], &mut state, offset)?;

    let mut first = [0; 4];
    factory.copy_to_host(&state, &mut first)?;
    assert_eq!(first, [1, 2, 3, 4]);
    let mut tail = factory.allocate(4, 256)?;
    factory.copy_device_to_device(&state, offset, &mut tail, 0, 4)?;
    factory.sync()?;
    let mut last = [0; 4];
    factory.copy_to_host(&tail, &mut last)?;
    assert_eq!(last, [5, 6, 7, 8]);
    factory.deallocate(tail)?;
    factory.deallocate(state)?;
    factory.wait_for_deferred_releases()?;
    Ok(())
}

#[test]
#[ignore = "requires an NVIDIA GPU and the CUDA-enabled cdylib; set ONNX_GENAI_CUDA_EP_LIB"]
fn configured_cuda_factory_replays_fixed_io_without_device_allocations()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::{
        PluginDeviceInput, PluginOutputDisposition,
        cuda_plugin::{CUDA_EP_LIB_ENV, CudaPluginFactoryHandle},
    };
    if std::env::var_os(CUDA_EP_LIB_ENV).is_none() {
        return Err("set ONNX_GENAI_CUDA_EP_LIB to the CUDA-enabled plugin cdylib".into());
    }
    let factory = CudaPluginFactoryHandle::open(0, None, None)?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let (_, kernel) = factory.compile_device_graph(&relu_graph(4), None, cpu)?;
    let plan = kernel.prepare_device_invocation(&[PluginOutputDisposition::Resident])?;
    let input = [-2_f32, 1., 2., -1.].map(f32::to_ne_bytes).concat();
    let mut capture = plan.capture_fixed_cuda(vec![PluginDeviceInput::Host(&input)], None)?;
    let Err(conflict) = plan.run(vec![PluginDeviceInput::Host(&input)], None) else {
        panic!("eager execution must not replace a captured plan's live state");
    };
    assert!(conflict.to_string().contains("pins this compiled plan"));
    let allocations = || {
        factory
            .device_allocation_counts()
            .expect("CUDA allocation counters")
            .0
    };
    let before = allocations();
    let next = [3_f32, -4., -5., 6.].map(f32::to_ne_bytes).concat();
    assert!(
        capture
            .replay_with_inputs(&[(0, &next), (0, &next)])
            .is_err()
    );
    capture.replay_with_inputs(&[(0, &next)])?;
    assert_eq!(
        capture.read_output(0)?,
        [3_f32, 0., 0., 6.].map(f32::to_ne_bytes).concat()
    );
    capture.replay()?;
    assert_eq!(
        allocations(),
        before,
        "replay must retain fixed device I/O and scratch"
    );
    capture.close()?;
    assert_eq!(
        plan.run(vec![PluginDeviceInput::Host(&input)], None)?.len(),
        1
    );
    Ok(())
}

#[cfg(all(feature = "cuda", any(target_os = "macos", target_os = "linux")))]
#[test]
fn default_cuda_selection_loads_a_configured_plugin_and_never_falls_back()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ep_api::abi::cuda_plugin::CUDA_EP_LIB_ENV;
    use nxrt_session::DevicePreference;
    use std::{path::Path, process::Command};

    let path = std::env::var_os(CUDA_EP_LIB_ENV).map(PathBuf::from);
    let case = path
        .as_deref()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str());
    if matches!(
        case,
        Some("configured-test-cuda.so" | "missing-test-cuda.so")
    ) {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let shape = vec![nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0))];
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, shape.clone());
        let z = graph.create_named_value("z", DataType::Float32, shape);
        graph.add_input(x);
        graph.add_output(y);
        graph.add_output(z);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(y)], vec![z]));
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(DevicePreference::Gpu { index: Some(7) })
            .option("optimization", "none")
            .build();
        if case == Some("missing-test-cuda.so") {
            let Err(error) = session else {
                panic!("a missing explicitly requested CUDA plugin must not produce a CPU session");
            };
            assert!(error.to_string().contains(CUDA_EP_LIB_ENV), "{error}");
            return Ok(());
        }
        let mut session = session?;
        assert_eq!(
            session
                .graph()
                .nodes()
                .values()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["NativePluginFused"]
        );
        let input = Tensor::from_f32(&[1], &[7.])?;
        let outputs = session.run(&[("x", &input)])?;
        assert_eq!(outputs[0].to_vec_f32(), [8.]);
        assert_eq!(outputs[1].to_vec_f32(), [7.]);
        return Ok(());
    }

    let directory = tempfile::tempdir()?;
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let library = directory.path().join("configured-test-cuda.so");
    assert!(
        Command::new("cc")
            .args(["-shared", "-fPIC", "-DFIXTURE_CONFIGURED_CUDA", "-I"])
            .arg(manifest.join("../nxrt-ort-sys/third_party/onnxruntime/include"))
            .arg(manifest.join("tests/fixtures/plugin_device_profile.c"))
            .arg("-o")
            .arg(&library)
            .status()?
            .success()
    );
    for path in [library, directory.path().join("missing-test-cuda.so")] {
        let result = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "default_cuda_selection_loads_a_configured_plugin_and_never_falls_back",
            ])
            .env(CUDA_EP_LIB_ENV, path)
            .output()?;
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
    Ok(())
}
