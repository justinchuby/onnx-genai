use std::{path::PathBuf, sync::Arc};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};

fn trilu_graph(shape: &[usize], dtype: DataType, upper: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 14);
    let input = graph.create_named_value("input", dtype, static_shape(shape.iter().copied()));
    let diagonal = graph.create_named_value("k", DataType::Int64, static_shape([]));
    let output = graph.create_named_value("output", dtype, static_shape(shape.iter().copied()));
    graph.add_input(input);
    graph.add_input(diagonal);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "Trilu",
        vec![Some(input), Some(diagonal)],
        vec![output],
    );
    node.attributes
        .insert("upper".into(), Attribute::Int(i64::from(upper)));
    graph.insert_node(node);
    graph
}

fn provider() -> anyhow::Result<Arc<PluginExecutionProvider>> {
    let plugin = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
            .context("set NXRT_ML_DRIFT_TEST_PLUGIN to the built Drift plugin")?,
    );
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    Ok(Arc::new(PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?))
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn trilu_preserves_fixed_width_bits_and_runtime_diagonals() -> anyhow::Result<()> {
    let provider = provider()?;
    for dtype in [
        DataType::Int8,
        DataType::Float16,
        DataType::Float32,
        DataType::Int64,
        DataType::Complex128,
    ] {
        let width = dtype.byte_size();
        for shape in [
            vec![2, 3, 5],
            vec![3, 3],
            vec![0, 5],
            vec![3, 0, 5],
            vec![2, 3, 0],
        ] {
            let elements = shape.iter().product::<usize>();
            let mut input_bytes: Vec<u8> = (0..elements * width)
                .map(|index| (index.wrapping_mul(37).wrapping_add(129)) as u8)
                .collect();
            if dtype == DataType::Float16 {
                for (bytes, bits) in input_bytes
                    .chunks_exact_mut(2)
                    .zip([0x8000_u16, 0x7e35, 0x0001, 0xfc00])
                {
                    bytes.copy_from_slice(&bits.to_le_bytes());
                }
            }
            let input = Tensor::from_raw(dtype, shape.clone(), &input_bytes)?;
            let rows = shape[shape.len() - 2];
            let columns = shape[shape.len() - 1];
            for upper in [false, true] {
                let mut session = InferenceSession::builder()
                    .model_graph(
                        trilu_graph(&shape, dtype, upper),
                        Arc::new(Default::default()),
                    )
                    .execution_provider(provider.clone())
                    .build()?;
                anyhow::ensure!(
                    session.graph().nodes().len() == 1
                        && session
                            .graph()
                            .nodes()
                            .values()
                            .all(|node| node.op_type == "NativePluginFused"),
                    "Trilu {dtype:?} must execute as one strict Drift partition"
                );
                for k in [i64::MIN, -1, 0, 1, i64::MAX] {
                    let diagonal = Tensor::from_i64(&[], &[k])?;
                    let outputs = session.run(&[("input", &input), ("k", &diagonal)])?;
                    let expected: Vec<u8> = input_bytes
                        .chunks_exact(width)
                        .enumerate()
                        .flat_map(|(index, bytes)| {
                            let row = (index / columns) % rows;
                            let column = index % columns;
                            let difference = column as i64 - row as i64;
                            let keep = if upper {
                                difference >= k
                            } else {
                                difference <= k
                            };
                            bytes.iter().map(move |byte| if keep { *byte } else { 0 })
                        })
                        .collect();
                    anyhow::ensure!(
                        outputs[0].dtype == dtype
                            && outputs[0].shape == shape
                            && outputs[0].as_bytes() == expected,
                        "strict Trilu {dtype:?}, shape {shape:?}, upper={upper}, k={k} changed element bits"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a v5 Drift plugin and a native backend from before the v5 primitive table"]
fn rejects_stale_primitive_backend() -> anyhow::Result<()> {
    let backend = PathBuf::from(std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY").context(
        "set NXRT_ML_DRIFT_BACKEND_LIBRARY to a native Drift backend without nxrt_drift_api_v5",
    )?);
    let error = match InferenceSession::builder()
        .model_graph(
            trilu_graph(&[2, 2], DataType::Float32, true),
            Arc::new(Default::default()),
        )
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!(
            "the plugin unexpectedly accepted a backend without the v5 primitive table"
        ),
    };
    anyhow::ensure!(
        error.contains(&backend.display().to_string())
            && error.contains("nxrt_drift_api_v5")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
