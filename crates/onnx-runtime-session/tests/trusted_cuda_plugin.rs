#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc};

use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{
    DataType, DeviceType, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
};
use onnx_runtime_session::{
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
    graph.opset_imports.insert(String::new(), 13);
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
        .nodes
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
    use onnx_runtime_ep_api::abi::GovernedDeviceMemory;
    use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
    use onnx_runtime_memory_governor::{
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
            .err()
            .expect("zero budget must deny staging");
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
        .nodes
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
        graph.opset_imports.insert(String::new(), 13);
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
            .nodes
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
    use onnx_runtime_ep_api::abi::{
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
        Ok::<_, onnx_runtime_ep_api::EpError>(output)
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
