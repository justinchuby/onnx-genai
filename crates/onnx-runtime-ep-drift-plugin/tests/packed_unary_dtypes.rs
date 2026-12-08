use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::Arc,
};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};

fn provider() -> anyhow::Result<Arc<PluginExecutionProvider>> {
    let plugin = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .context("set NXRT_ML_DRIFT_TEST_PLUGIN to the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    Ok(Arc::new(
        PluginExecutionProvider::new(
            plugin,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Arc::new(CpuExecutionProvider::new()?),
        )?
        .without_cpu_fallback(),
    ))
}

fn sqrt_graph(dtype: DataType, shape: &[usize]) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
    let y = graph.create_named_value("y", dtype, static_shape(shape.iter().copied()));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(x)], vec![y]));
    graph
}

fn compare(shape: &[usize], bits: &[u16]) -> anyhow::Result<()> {
    let graph = sqrt_graph(DataType::Float16, shape);
    let mut reference = InferenceSession::builder()
        .model_graph(graph.clone(), Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()?;
    anyhow::ensure!(
        session.graph().nodes.len() == 1
            && session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
        "Sqrt must execute as one strict Drift partition"
    );
    let bytes = bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let input = Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes)?;
    let expected = reference.run(&[("x", &input)])?;
    let actual = session.run(&[("x", &input)])?;
    anyhow::ensure!(
        actual[0].dtype == DataType::Float16
            && actual[0].shape == shape
            && actual[0].as_bytes().len() == expected[0].as_bytes().len(),
        "FP16 Sqrt output metadata differs"
    );
    for (index, (got, want)) in actual[0]
        .as_bytes()
        .chunks_exact(2)
        .zip(expected[0].as_bytes().chunks_exact(2))
        .enumerate()
    {
        let got = u16::from_le_bytes([got[0], got[1]]);
        let want = u16::from_le_bytes([want[0], want[1]]);
        anyhow::ensure!(
            if half::f16::from_bits(want).is_nan() {
                half::f16::from_bits(got).is_nan()
            } else {
                got == want
            },
            "FP16 Sqrt index {index}, input {:#06x}: GPU={got:#06x}, CPU={want:#06x}",
            bits[index]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_sqrt_matches_cpu_for_all_fp16_bits() -> anyhow::Result<()> {
    let bits = (u16::MIN..=u16::MAX).collect::<Vec<_>>();
    compare(&[bits.len()], &bits)
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_sqrt_matches_cpu_for_odd_and_scalar_shapes() -> anyhow::Result<()> {
    compare(&[1, 1, 1, 1, 3], &[0x0001, 0x8000, 0x4400])?;
    compare(&[], &[0x4000])
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn sqrt_preserves_fp32_path() -> anyhow::Result<()> {
    let graph = sqrt_graph(DataType::Float32, &[3]);
    let mut reference = InferenceSession::builder()
        .model_graph(graph.clone(), Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()?;
    anyhow::ensure!(
        session.graph().nodes.len() == 1
            && session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
        "FP32 Sqrt must execute as one strict Drift partition"
    );
    let input = Tensor::from_f32(&[3], &[0.0, 4.0, 16.0])?;
    let expected = reference.run(&[("x", &input)])?;
    let actual = session.run(&[("x", &input)])?;
    anyhow::ensure!(
        actual[0].dtype == DataType::Float32
            && actual[0].shape == [3]
            && actual[0].as_bytes() == expected[0].as_bytes(),
        "FP32 Sqrt changed after enabling the packed path"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_sqrt_rejects_bf16_without_cpu_fallback() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", DataType::BFloat16, static_shape([3]));
    let bias = graph.create_named_value("bias", DataType::BFloat16, static_shape([3]));
    let sum = graph.create_named_value("sum", DataType::BFloat16, static_shape([3]));
    let y = graph.create_named_value("y", DataType::BFloat16, static_shape([3]));
    graph.add_input(x);
    graph.add_input(bias);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    graph.insert_node(Node::new(NodeId(1), "Sqrt", vec![Some(sum)], vec![y]));
    let error = match InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("BF16 Sqrt unexpectedly accepted without CPU fallback"),
    };
    anyhow::ensure!(
        error.contains("Sqrt") && error.contains("CPU fallback is disabled"),
        "unsupported BF16 Sqrt error lacks node or fallback context: {error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_sqrt_rejects_invalid_descriptors() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Drift backend")?,
    );
    // SAFETY: the configured backend is the trusted library paired with the plugin.
    let library = unsafe { libloading::Library::new(&path) }?;
    type Compile = unsafe extern "C" fn(u32, i32, *mut c_char, usize) -> *mut c_void;
    // SAFETY: the symbol has the signature declared by drift_backend.h.
    let compile = unsafe { library.get::<Compile>(b"nxrt_drift_compile_packed_unary") }?;
    for (op, count) in [(0, 1), (8, 0), (8, -1), (8, i32::MAX)] {
        let mut error = [0; 1024];
        // SAFETY: the writable error buffer remains live for the call.
        let result = unsafe { compile(op, count, error.as_mut_ptr(), error.len()) };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            result.is_null() && message.contains("supported opcode") && message.contains("count"),
            "invalid unary descriptor ({op}, {count}) returned {result:p}: {message:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a new Drift plugin and an older native backend"]
fn rejects_backend_without_packed_unary() -> anyhow::Result<()> {
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let error = match InferenceSession::builder()
        .model_graph(
            sqrt_graph(DataType::Float16, &[3]),
            Arc::new(Default::default()),
        )
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("the plugin unexpectedly accepted a stale native backend"),
    };
    anyhow::ensure!(
        error.contains(&backend.display().to_string())
            && error.contains("nxrt_drift_compile_packed_unary")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
