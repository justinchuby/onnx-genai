#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc};

use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};

#[test]
#[ignore = "requires an NVIDIA GPU and a separately built CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn trusted_cuda_plugin_executes_without_cpu_fallback() -> Result<(), Box<dyn std::error::Error>> {
    let library = std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .map(PathBuf::from)
        .ok_or("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?
        .canonicalize()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |library, extent| {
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
        // SAFETY: the runner supplies a trusted CUDA plugin whose stream work
        // completes before synchronous readback returns the staged output.
        let plugin = unsafe {
            PluginExecutionProvider::new_trusted_device(
                library,
                None,
                "cuda_ep",
                "cuda:0",
                cpu.clone(),
                Default::default(),
                true,
            )
        }
        .expect("configure the trusted CUDA Device profile");
        InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(Arc::new(plugin))
            .fallback_execution_provider(cpu.clone())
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
fn trusted_cuda_plugin_reuses_resident_input() -> Result<(), Box<dyn std::error::Error>> {
    use onnx_runtime_ep_api::abi::{PluginDeviceInput, PluginExecutionPlan, PluginLibrary};

    let path = std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .map(PathBuf::from)
        .ok_or("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?
        .canonicalize()?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 13);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let output = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));

    // SAFETY: the runner supplies a trusted image whose CUDA work completes
    // on the invocation stream before Flush returns.
    let library = unsafe { PluginLibrary::open(&path)?.with_device_execution() }
        .with_empty_device_enumeration();
    let (_, kernel) =
        PluginExecutionPlan::compile_tensor_body(&graph, None, &library, None, "cuda:0", cpu)?;
    let seed = [-3_f32, 2., -1., 5.].map(f32::to_ne_bytes).concat();
    let resident = kernel.execute_to_device(vec![PluginDeviceInput::Host(&seed)])?;
    let first = kernel.execute_to_device(vec![PluginDeviceInput::Resident(&resident)])?;
    let second = kernel.execute_to_device(vec![PluginDeviceInput::Resident(&resident)])?;
    // Both independently produced outputs can also serve as resident inputs.
    for output in [&first, &second] {
        kernel.execute_to_device(vec![PluginDeviceInput::Resident(output)])?;
    }
    Ok(())
}
