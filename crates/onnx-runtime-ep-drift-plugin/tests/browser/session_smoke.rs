use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_loader::WeightStore;
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::{path::PathBuf, sync::Arc};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_input(y);
    graph.add_output(z);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(y)], vec![z]));
    // SAFETY: this browser module has no pthreads and this call configures the
    // process before creating any provider.
    unsafe {
        std::env::set_var(
            "NXRT_ML_DRIFT_BACKEND_LIBRARY",
            "/plugins/nxrt_drift_browser_backend.wasm",
        );
    }
    eprintln!("Session probe: loading provider");
    let provider = PluginExecutionProvider::new(
        PathBuf::from("/plugins/onnx_runtime_ep_drift_plugin.wasm"),
        Some("ml_drift:webgpu".into()),
        "webgpu",
        "webgpu",
        Arc::new(CpuExecutionProvider::new()?),
    )?
    .without_cpu_fallback();
    eprintln!("Session probe: building");
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(Arc::new(provider))
        .build()?;
    let compiled: Vec<_> = session
        .graph()
        .nodes
        .values()
        .map(|node| node.op_type.as_str())
        .collect();
    if compiled != ["NativePluginFused"] {
        return Err(format!("expected a single Drift partition, got {compiled:?}").into());
    }
    let x = Tensor::from_f32(&[4], &[1.0, 2.5, -3.0, 4.0])?;
    let y = Tensor::from_f32(&[4], &[5.0, -2.5, 7.0, 9.0])?;
    eprintln!("Session probe: running");
    let result = session.run(&[("x", &x), ("y", &y)])?;
    let values = result[0].to_vec_f32();
    if values != [6.0, 0.0, 4.0, 13.0] {
        return Err(format!("incorrect strict WebGPU output {values:?}").into());
    }
    println!("PASS strict nxrt Session WebGPU Add with one Drift partition, CPU fallback disabled");
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn nxrt_browser_session_smoke() -> i32 {
    match run() {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("Browser nxrt Session failed: {error}");
            1
        }
    }
}
