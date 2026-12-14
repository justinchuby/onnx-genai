use std::{path::PathBuf, sync::Arc};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider};

#[test]
#[ignore = "requires a new Drift plugin and a backend built before the private ABI change"]
fn rejects_stale_region_backend() -> anyhow::Result<()> {
    let plugin = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .context("set NXRT_ML_DRIFT_TEST_PLUGIN to the new Drift plugin")?,
    );
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let provider = PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?;
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let left = graph.create_named_value("left", DataType::Float32, static_shape([1, 1]));
    let right = graph.create_named_value("right", DataType::Float32, static_shape([1, 1]));
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([1, 1]));
    graph.add_input(left);
    graph.add_input(right);
    graph.add_output(sum);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(left), Some(right)],
        vec![sum],
    ));
    let error = match InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(Arc::new(provider))
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("the plugin unexpectedly accepted a stale Drift backend"),
    };
    anyhow::ensure!(
        error.contains(&backend.display().to_string())
            && error.contains("nxrt_drift_api_v5")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
