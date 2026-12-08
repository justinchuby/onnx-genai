use std::{path::PathBuf, sync::Arc};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Dim, Graph, Node, NodeId, static_shape};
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

fn graph(dtype: DataType, shapes: [Vec<Dim>; 3]) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let [a, b, y] = ["a", "b", "y"]
        .into_iter()
        .zip(shapes)
        .map(|(name, shape)| graph.create_named_value(name, dtype, shape))
        .collect::<Vec<_>>()
        .try_into()
        .expect("three MatMul ports");
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

fn sessions(graph: Graph) -> anyhow::Result<(InferenceSession, InferenceSession)> {
    let reference = InferenceSession::builder()
        .model_graph(graph.clone(), Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    let session = InferenceSession::builder()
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
        "MatMul must execute as one strict Drift partition"
    );
    Ok((reference, session))
}

fn tensor(dtype: DataType, shape: &[usize], values: &[f32]) -> anyhow::Result<Tensor> {
    let bytes: Vec<u8> = match dtype {
        DataType::Float16 => values
            .iter()
            .flat_map(|&value| half::f16::from_f32(value).to_bits().to_le_bytes())
            .collect(),
        DataType::BFloat16 => values
            .iter()
            .flat_map(|&value| half::bf16::from_f32(value).to_bits().to_le_bytes())
            .collect(),
        DataType::Float32 => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        _ => anyhow::bail!("unsupported MatMul test dtype {dtype:?}"),
    };
    Ok(Tensor::from_raw(dtype, shape.to_vec(), &bytes)?)
}

fn compare(
    reference: &mut InferenceSession,
    session: &mut InferenceSession,
    dtype: DataType,
    left: (&[usize], &[f32]),
    right: (&[usize], &[f32]),
) -> anyhow::Result<()> {
    let a = tensor(dtype, left.0, left.1)?;
    let b = tensor(dtype, right.0, right.1)?;
    let inputs = [("a", &a), ("b", &b)];
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    anyhow::ensure!(
        actual[0].dtype == dtype
            && actual[0].shape == expected[0].shape
            && actual[0].as_bytes() == expected[0].as_bytes(),
        "{dtype:?} MatMul {:?} x {:?}: GPU shape {:?}, bytes {:02x?}; CPU shape {:?}, bytes {:02x?}",
        left.0,
        right.0,
        actual[0].shape,
        actual[0].as_bytes(),
        expected[0].shape,
        expected[0].as_bytes()
    );
    Ok(())
}

fn static_graph(dtype: DataType, shapes: [&[usize]; 3]) -> Graph {
    graph(
        dtype,
        shapes.map(|shape| static_shape(shape.iter().copied())),
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn narrow_matmul_matches_cpu_for_broadcast_batches() -> anyhow::Result<()> {
    let dtype = DataType::Float16;
    let a: Vec<_> = (0..12).map(|i| (i % 5) as f32 - 2.).collect();
    let b: Vec<_> = (0..18).map(|i| (i % 7) as f32 - 3.).collect();
    let (mut reference, mut session) = sessions(static_graph(
        dtype,
        [&[2, 1, 2, 3], &[1, 3, 3, 2], &[2, 3, 2, 2]],
    ))?;
    compare(
        &mut reference,
        &mut session,
        dtype,
        (&[2, 1, 2, 3], &a),
        (&[1, 3, 3, 2], &b),
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn narrow_matmul_handles_vectors_and_empty_shapes() -> anyhow::Result<()> {
    let dtype = DataType::Float16;
    type MatMulCase<'a> = (&'a [usize], &'a [usize], &'a [usize], &'a [f32], &'a [f32]);
    let cases: [MatMulCase<'_>; 3] = [
        (&[3], &[3], &[], &[1., 2., 3.], &[4., 5., 6.]),
        (&[2, 0], &[0, 3], &[2, 3], &[], &[]),
        (&[0, 2], &[2, 3], &[0, 3], &[], &[1., 2., 3., 4., 5., 6.]),
    ];
    for (left_shape, right_shape, output_shape, left, right) in cases {
        let (mut reference, mut session) =
            sessions(static_graph(dtype, [left_shape, right_shape, output_shape]))?;
        compare(
            &mut reference,
            &mut session,
            dtype,
            (left_shape, left),
            (right_shape, right),
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn narrow_matmul_preserves_fp16_rounding_and_special_values() -> anyhow::Result<()> {
    let dtype = DataType::Float16;
    let (mut reference, mut session) = sessions(static_graph(dtype, [&[6, 1], &[1, 2], &[6, 2]]))?;
    let values = [0x0001_u16, 0x8001, 0x7bff, 0x3c00, 0x7c00, 0x7e00]
        .map(|bits| half::f16::from_bits(bits).to_f32());
    let a = tensor(dtype, &[6, 1], &values)?;
    let b = tensor(dtype, &[1, 2], &[1., 0.5])?;
    let inputs = [("a", &a), ("b", &b)];
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    anyhow::ensure!(
        actual[0].dtype == dtype
            && actual[0].shape == [6, 2]
            && actual[0].shape == expected[0].shape
            && actual[0].as_bytes().len() == expected[0].as_bytes().len(),
        "FP16 MatMul output metadata differs from CPU reference"
    );
    for (index, (got, want)) in actual[0]
        .as_bytes()
        .chunks_exact(2)
        .zip(expected[0].as_bytes().chunks_exact(2))
        .enumerate()
    {
        let got = half::f16::from_bits(u16::from_le_bytes([got[0], got[1]]));
        let want = half::f16::from_bits(u16::from_le_bytes([want[0], want[1]]));
        anyhow::ensure!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "FP16 MatMul result {index}: GPU {got:?}, CPU {want:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn narrow_matmul_rounds_multi_term_contractions() -> anyhow::Result<()> {
    let dtype = DataType::Float16;
    let (mut reference, mut session) = sessions(static_graph(dtype, [&[3, 3], &[3, 2], &[3, 2]]))?;
    let a = tensor(
        dtype,
        &[3, 3],
        &[
            1.,
            2_f32.powi(-11),
            0.,
            1.,
            2_f32.powi(-11),
            2_f32.powi(-13),
            1.,
            2_f32.powi(-11),
            -2_f32.powi(-13),
        ],
    )?;
    let b = tensor(dtype, &[3, 2], &[1., -1., 1., -1., 1., -1.])?;
    let inputs = [("a", &a), ("b", &b)];
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    let bits = [0x3c00_u16, 0xbc00, 0x3c01, 0xbc01, 0x3c00, 0xbc00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    anyhow::ensure!(
        actual[0].dtype == dtype
            && actual[0].shape == [3, 2]
            && expected[0].as_bytes() == bits
            && actual[0].as_bytes() == bits,
        "FP16 MatMul must round accumulated ties to even: GPU {:02x?}, CPU {:02x?}",
        actual[0].as_bytes(),
        expected[0].as_bytes()
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn narrow_matmul_declines_symbolic_output() -> anyhow::Result<()> {
    let dtype = DataType::Float16;
    let mut model = graph(
        dtype,
        [
            vec![Dim::Static(2), Dim::Static(3), Dim::Static(1)],
            vec![Dim::Static(2), Dim::Static(1), Dim::Static(1)],
            vec![Dim::Static(2), Dim::Static(3), Dim::Static(1)],
        ],
    );
    let sequence = Dim::Symbolic(model.intern_symbol("sequence"));
    let ids = [model.inputs[1], model.outputs[0]];
    for id in ids {
        model.value_mut(id).shape[2] = sequence;
    }
    let error = match InferenceSession::builder()
        .model_graph(model, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("symbolic MatMul output was unexpectedly claimed"),
    };
    anyhow::ensure!(
        error.contains("GetCapability claimed no nodes"),
        "symbolic MatMul output should be declined before compilation: {error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn fp32_matmul_path_is_preserved() -> anyhow::Result<()> {
    let (mut reference, mut session) =
        sessions(static_graph(DataType::Float32, [&[2, 3], &[3, 2], &[2, 2]]))?;
    compare(
        &mut reference,
        &mut session,
        DataType::Float32,
        (&[2, 3], &[1., 2., 3., -1., 0., 2.]),
        (&[3, 2], &[1., -1., 2., 0., 3., 1.]),
    )
}
