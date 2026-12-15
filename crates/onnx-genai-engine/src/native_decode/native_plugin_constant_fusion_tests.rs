//! Actual Root native-plugin constant-context acceptance; no ORT session.
//! Fresh-process trace checking is external: QDQ must emit both
//! mlx_qdq_integer_matmul / mlx_qdq_matmul, LUT4 mlx_lookup4_matmul.
use std::{path::PathBuf, sync::Arc};

use anyhow::Context;
use onnx_runtime_ep_api::ExecutionProvider;
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use prost::Message;

const M: usize = 3;
const K: usize = 33;
const N: usize = 39;

fn value(graph: &mut Graph, name: &str, dtype: DataType, shape: &[usize]) -> ValueId {
    graph.create_named_value(name, dtype, static_shape(shape.iter().copied()))
}
fn constant(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    shape: &[usize],
    bytes: Vec<u8>,
) -> ValueId {
    let id = value(graph, name, dtype, shape);
    graph.set_initializer(
        id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape.to_vec(), bytes))),
    );
    id
}
fn f32_constant(graph: &mut Graph, name: &str, shape: &[usize], data: &[f32]) -> ValueId {
    constant(
        graph,
        name,
        DataType::Float32,
        shape,
        data.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}
fn i64_constant(graph: &mut Graph, name: &str, data: &[i64]) -> ValueId {
    constant(
        graph,
        name,
        DataType::Int64,
        &[data.len()],
        data.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}
fn op(
    graph: &mut Graph,
    name: &str,
    inputs: &[ValueId],
    dtype: DataType,
    shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> ValueId {
    let output_name = format!("v{}", graph.nodes().len());
    let output = value(graph, &output_name, dtype, shape);
    let mut node = Node::new(
        NodeId(0),
        name,
        inputs.iter().copied().map(Some).collect(),
        vec![output],
    );
    node.attributes.extend(
        attrs
            .iter()
            .map(|(key, value)| ((*key).into(), value.clone())),
    );
    graph.insert_node(node);
    output
}
fn native_session(
    graph: Graph,
) -> anyhow::Result<(InferenceSession, crate::EngineResourceGovernor)> {
    let library = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .map(PathBuf::from)
        .context("set NXRT_MLX_PLUGIN_PATH to the production resource-enabled MLX image")?;
    anyhow::ensure!(
        library.is_file(),
        "native MLX image '{}' is missing",
        library.display()
    );
    let governor = crate::EngineResourceGovernor::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(96 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1 << 20),
            ..Default::default()
        },
        false,
        onnx_genai_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(
            governor.cpu_memory_resources(Default::default()),
        )?,
    );
    let resources = crate::native_decode_device::prepare_plugin_host_resources(
        cpu.as_ref(),
        &library,
        Some(crate::NativePluginHostResources::Arenas(
            crate::NativePluginHostArenaCapacities {
                weights: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                session_workspace: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
                step_workspace: onnx_runtime_ep_api::CapacityRange::exact(8 << 20),
            },
        )),
    )?
    .context("explicit MLX arenas must publish a resource envelope")?;
    let plugin = Arc::new(PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            library,
            None,
            "mlx",
            "mlx",
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )?,
        Arc::clone(&cpu),
    )?);
    let bytes = onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))?
        .encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .option("optimization", "none")
        .cpu_fallback_provider(cpu)
        .execution_provider(plugin)
        .execution_resources(Arc::new(resources))
        .build()?;
    anyhow::ensure!(
        !session.graph().nodes().is_empty()
            && session
                .graph()
                .nodes()
                .iter()
                .all(|(_, node)| node.op_type == "NativePluginFused"
                    && node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN),
        "the complete standard ONNX graph must be compiled by the actual plugin, without CPU fallback"
    );
    Ok((session, governor))
}
fn assert_close(actual: &[f32], expected: &[f32], exact: bool) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite()
                && if exact {
                    actual == expected
                } else {
                    (actual - expected).abs() <= 2e-4 * (1.0 + expected.abs())
                },
            "output[{index}]: actual={actual}, independent f32 reference={expected}"
        );
    }
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal and an external fresh-process trace checker"]
fn native_constant_context_selects_binary_and_general_qdq_fusions() -> anyhow::Result<()> {
    for binary in [true, false] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let x = value(&mut graph, "x", DataType::Uint8, &[M, K]);
        graph.add_input(x);
        let weights: Vec<u8> = (0..K * N)
            .map(|i| (104 + (i * 7 + i / N) % 31) as u8)
            .collect();
        let weight = constant(
            &mut graph,
            "weight",
            DataType::Uint8,
            &[K, N],
            weights.clone(),
        );
        let xs = f32_constant(&mut graph, "x_scale", &[], &[0.5]);
        let xz = constant(&mut graph, "x_zero", DataType::Uint8, &[], vec![113]);
        let mut scales = vec![0.5_f32; N];
        if !binary {
            scales[7] = 0.3;
        }
        assert!(scales.len() > 16 && weights.len() > 16);
        let ws = f32_constant(&mut graph, "weight_scale", &[N], &scales);
        let zeros: Vec<u8> = (0..N).map(|i| (116 + i % 9) as u8).collect();
        let wz = constant(
            &mut graph,
            "weight_zero",
            DataType::Uint8,
            &[N],
            zeros.clone(),
        );
        let xf = op(
            &mut graph,
            "DequantizeLinear",
            &[x, xs, xz],
            DataType::Float32,
            &[M, K],
            &[],
        );
        let wf = op(
            &mut graph,
            "DequantizeLinear",
            &[weight, ws, wz],
            DataType::Float32,
            &[K, N],
            &[("axis", Attribute::Int(1))],
        );
        let y = op(
            &mut graph,
            "MatMul",
            &[xf, wf],
            DataType::Float32,
            &[M, N],
            &[],
        );
        graph.add_output(y);
        let (mut session, _governor) = native_session(graph)?;
        for turn in 0..3 {
            let input: Vec<u8> = (0..M * K)
                .map(|i| (101 + (i * 3 + turn * 5) % 27) as u8)
                .collect();
            let mut expected = vec![0_f32; M * N];
            for row in 0..M {
                for col in 0..N {
                    for inner in 0..K {
                        let a = (f32::from(input[row * K + inner]) - 113.0) * 0.5;
                        let b = (f32::from(weights[inner * N + col]) - f32::from(zeros[col]))
                            * scales[col];
                        expected[row * N + col] += a * b;
                    }
                }
            }
            let x = Tensor::from_raw(DataType::Uint8, vec![M, K], &input)?;
            let outputs = session.run(&[("x", &x)])?;
            assert_close(&outputs[0].to_vec_f32(), &expected, binary);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires production resource-enabled MLX/Metal and an external fresh-process trace checker"]
fn native_constant_context_executes_blocked_lookup4_fusion() -> anyhow::Result<()> {
    const BLOCK: usize = 64;
    let blocks = (K * N).div_ceil(BLOCK);
    let packed: Vec<u8> = (0..blocks * BLOCK / 2)
        .map(|i| ((i * 37 + 19) % 256) as u8)
        .collect();
    let scales: Vec<f32> = (0..blocks)
        .map(|i| 0.01 + (i % 11) as f32 * 0.007)
        .collect();
    let book: Vec<f32> = (0..16)
        .map(|i| {
            let x = (i as f32 - 7.5) / 7.5;
            x * x * x
        })
        .collect();
    assert!(packed.len() > 16 && scales.len() > 16 && book.len() == 16);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let x = value(&mut graph, "x", DataType::Float32, &[M, K]);
    graph.add_input(x);
    let p = constant(
        &mut graph,
        "packed",
        DataType::Uint8,
        &[packed.len()],
        packed.clone(),
    );
    let s = f32_constant(&mut graph, "scales", &[blocks], &scales);
    let b = f32_constant(&mut graph, "book", &[16], &book);
    let sixteen = constant(
        &mut graph,
        "sixteen",
        DataType::Int64,
        &[],
        16_i64.to_le_bytes().to_vec(),
    );
    let axes = i64_constant(&mut graph, "axes", &[1]);
    let block_shape = i64_constant(&mut graph, "blocks", &[-1, BLOCK as i64]);
    let flat_shape = i64_constant(&mut graph, "flat", &[-1]);
    let start = i64_constant(&mut graph, "start", &[0]);
    let end = i64_constant(&mut graph, "end", &[(K * N) as i64]);
    let axis = i64_constant(&mut graph, "axis", &[0]);
    let matrix = i64_constant(&mut graph, "matrix", &[K as i64, N as i64]);
    let integer = op(
        &mut graph,
        "Cast",
        &[p],
        DataType::Int64,
        &[packed.len()],
        &[("to", Attribute::Int(7))],
    );
    let high = op(
        &mut graph,
        "Div",
        &[integer, sixteen],
        DataType::Int64,
        &[packed.len()],
        &[],
    );
    let low = op(
        &mut graph,
        "Mod",
        &[integer, sixteen],
        DataType::Int64,
        &[packed.len()],
        &[],
    );
    let hi = op(
        &mut graph,
        "Unsqueeze",
        &[high, axes],
        DataType::Int64,
        &[packed.len(), 1],
        &[],
    );
    let lo = op(
        &mut graph,
        "Unsqueeze",
        &[low, axes],
        DataType::Int64,
        &[packed.len(), 1],
        &[],
    );
    let pairs = op(
        &mut graph,
        "Concat",
        &[hi, lo],
        DataType::Int64,
        &[packed.len(), 2],
        &[("axis", Attribute::Int(1))],
    );
    let indices = op(
        &mut graph,
        "Reshape",
        &[pairs, block_shape],
        DataType::Int64,
        &[blocks, BLOCK],
        &[],
    );
    let decoded = op(
        &mut graph,
        "Gather",
        &[b, indices],
        DataType::Float32,
        &[blocks, BLOCK],
        &[("axis", Attribute::Int(0))],
    );
    let scale = op(
        &mut graph,
        "Unsqueeze",
        &[s, axes],
        DataType::Float32,
        &[blocks, 1],
        &[],
    );
    let scaled = op(
        &mut graph,
        "Mul",
        &[decoded, scale],
        DataType::Float32,
        &[blocks, BLOCK],
        &[],
    );
    let flat = op(
        &mut graph,
        "Reshape",
        &[scaled, flat_shape],
        DataType::Float32,
        &[blocks * BLOCK],
        &[],
    );
    let trimmed = op(
        &mut graph,
        "Slice",
        &[flat, start, end, axis],
        DataType::Float32,
        &[K * N],
        &[],
    );
    let weight = op(
        &mut graph,
        "Reshape",
        &[trimmed, matrix],
        DataType::Float32,
        &[K, N],
        &[],
    );
    let y = op(
        &mut graph,
        "MatMul",
        &[x, weight],
        DataType::Float32,
        &[M, N],
        &[],
    );
    graph.add_output(y);
    // Decode high nibble then low nibble, scale by the flattened block index,
    // trim padding, and multiply independently of the graph's reshape pipeline.
    let weights: Vec<f32> = (0..K * N)
        .map(|i| {
            let byte = packed[i / 2];
            let code = if i % 2 == 0 { byte >> 4 } else { byte & 15 };
            book[usize::from(code)] * scales[i / BLOCK]
        })
        .collect();
    let (mut session, _governor) = native_session(graph)?;
    for turn in 0..3 {
        let input: Vec<f32> = (0..M * K)
            .map(|i| ((i * 5 + turn * 7) % 23) as f32 * 0.03 - 0.3)
            .collect();
        let mut expected = vec![0_f32; M * N];
        for row in 0..M {
            for col in 0..N {
                for inner in 0..K {
                    expected[row * N + col] += input[row * K + inner] * weights[inner * N + col];
                }
            }
        }
        let x = Tensor::from_f32(&[M, K], &input)?;
        assert_close(
            &session.run(&[("x", &x)])?[0].to_vec_f32(),
            &expected,
            false,
        );
    }
    Ok(())
}
