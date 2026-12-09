use std::{path::PathBuf, sync::Arc};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn region_add_broadcasts_without_fallback() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .context("set NXRT_ML_DRIFT_TEST_PLUGIN to the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    // SAFETY: this is the explicitly selected test plugin and remains loaded
    // while the diagnostic symbol is used.
    let diagnostics = unsafe { libloading::Library::new(&path)? };
    let region_count = unsafe {
        diagnostics.get::<unsafe extern "C" fn() -> usize>(b"nxrt_drift_compiled_regions")?
    };
    let provider = Arc::new(
        PluginExecutionProvider::new(
            path,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Arc::new(CpuExecutionProvider::new()?),
            Default::default(),
        )?
        .without_cpu_fallback(),
    );

    for (left_shape, left_data) in [
        (vec![2, 1], vec![1.0, 4.0]),
        (vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ] {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let left = graph.create_named_value(
            "left",
            DataType::Float32,
            static_shape(left_shape.iter().copied()),
        );
        let right = graph.create_named_value("right", DataType::Float32, static_shape([1, 3]));
        let sum = graph.create_named_value("sum", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 3]));
        graph.add_input(left);
        graph.add_input(right);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(left), Some(right)],
            vec![sum],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Mul",
            vec![Some(sum), Some(sum)],
            vec![output],
        ));

        // SAFETY: the diagnostic symbol is backed by the live plugin library.
        let before = unsafe { region_count() };
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        anyhow::ensure!(
            session.graph().nodes.len() == 1
                && session
                    .graph()
                    .nodes
                    .values()
                    .all(|node| node.op_type == "NativePluginFused"),
            "Add and Mul must be compiled into one strict Drift partition"
        );
        let a = Tensor::from_f32(&left_shape, &left_data)?;
        let b = Tensor::from_f32(&[1, 3], &[10.0, 20.0, 30.0])?;
        let expected = (0..6)
            .map(|index| {
                let lhs = if left_shape[1] == 1 {
                    left_data[index / 3]
                } else {
                    left_data[index]
                };
                let sum = lhs + [10.0, 20.0, 30.0][index % 3];
                sum * sum
            })
            .collect::<Vec<_>>();
        for _ in 0..3 {
            let actual = session.run(&[("left", &a), ("right", &b)])?;
            anyhow::ensure!(
                actual[0].to_vec_f32() == expected,
                "strict Drift broadcast Add differs from the CPU result"
            );
        }
        // SAFETY: the diagnostic symbol is backed by the live plugin library.
        anyhow::ensure!(
            unsafe { region_count() } == before + 1,
            "the region must compile exactly once across repeated runs"
        );
    }
    Ok(())
}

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
        plugin,
        Some(format!("ml_drift:{device}")),
        "ml_drift",
        &device,
        Arc::new(CpuExecutionProvider::new()?),
        Default::default(),
    )?
    .without_cpu_fallback();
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
            && error.contains("nxrt_drift_compile_typed_region_v2")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
