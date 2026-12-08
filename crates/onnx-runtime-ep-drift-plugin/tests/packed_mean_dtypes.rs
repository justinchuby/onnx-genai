use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::Arc,
};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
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

fn tensor(dtype: DataType, shape: &[usize], bits: &[u16]) -> anyhow::Result<Tensor> {
    let bytes = bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Ok(Tensor::from_raw(dtype, shape.to_vec(), &bytes)?)
}

fn mean_graph(
    dtype: DataType,
    shape: &[usize],
    output: &[usize],
    axes_count: Option<usize>,
    legacy_axes: Option<&[i64]>,
    keep_dims: bool,
    noop_empty_axes: bool,
) -> Graph {
    let mut graph = Graph::new();
    graph
        .opset_imports
        .insert(String::new(), if legacy_axes.is_some() { 17 } else { 18 });
    let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
    let y = graph.create_named_value("y", dtype, static_shape(output.iter().copied()));
    graph.add_input(x);
    graph.add_output(y);
    let mut inputs = vec![Some(x)];
    if let Some(count) = axes_count {
        let axes = graph.create_named_value("axes", DataType::Int64, static_shape([count]));
        graph.add_input(axes);
        inputs.push(Some(axes));
    }
    let mut node = Node::new(NodeId(0), "ReduceMean", inputs, vec![y]);
    node.attributes
        .insert("keepdims".into(), Attribute::Int(i64::from(keep_dims)));
    if let Some(axes) = legacy_axes {
        node.attributes
            .insert("axes".into(), Attribute::Ints(axes.to_vec()));
    }
    if noop_empty_axes {
        node.attributes
            .insert("noop_with_empty_axes".into(), Attribute::Int(1));
    }
    graph.insert_node(node);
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
        "the mean must execute as one strict Drift partition"
    );
    Ok((reference, session))
}

fn compare(actual: &Tensor, expected: &Tensor) -> anyhow::Result<()> {
    anyhow::ensure!(
        actual.dtype == DataType::Float16
            && actual.shape == expected.shape
            && actual.as_bytes().len() == expected.as_bytes().len(),
        "FP16 mean output metadata differs"
    );
    for (index, (got, want)) in actual
        .as_bytes()
        .chunks_exact(2)
        .zip(expected.as_bytes().chunks_exact(2))
        .enumerate()
    {
        let got = u16::from_le_bytes([got[0], got[1]]);
        let want = u16::from_le_bytes([want[0], want[1]]);
        let actual = half::f16::from_bits(got);
        let expected = half::f16::from_bits(want);
        let ordered = |bits: u16| {
            if bits & 0x8000 != 0 {
                0x8000_i32 - i32::from(bits & 0x7fff)
            } else {
                0x8000_i32 + i32::from(bits)
            }
        };
        let matches = if expected.is_nan() {
            actual.is_nan()
        } else if !expected.is_finite() || expected == half::f16::ZERO {
            got == want
        } else {
            actual.is_finite() && (ordered(got) - ordered(want)).abs() <= 1
        };
        anyhow::ensure!(
            matches,
            "FP16 mean index {index}: GPU={actual:?} ({got:#06x}), CPU={expected:?} ({want:#06x})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_mean_matches_cpu_for_axes_and_shapes() -> anyhow::Result<()> {
    let shape = [2, 3, 5];
    let pattern = [0x0001, 0x8001, 0x3400, 0xbc00, 0x4400, 0x3800, 0x0000];
    let bits = (0..30)
        .map(|i| pattern[i % pattern.len()])
        .collect::<Vec<_>>();
    let data = tensor(DataType::Float16, &shape, &bits)?;
    for (axes, output, keep_dims, legacy) in [
        (&[-1][..], &[2, 3, 1][..], true, false),
        (&[0, -1][..], &[3][..], false, false),
        (&[1][..], &[2, 5][..], false, false),
        (&[][..], &[][..], false, false),
        (&[-1][..], &[2, 3][..], false, true),
    ] {
        let graph = mean_graph(
            DataType::Float16,
            &shape,
            output,
            (!legacy).then_some(axes.len()),
            legacy.then_some(axes),
            keep_dims,
            false,
        );
        let (mut reference, mut session) = sessions(graph)?;
        let axes_tensor = Tensor::from_i64(&[axes.len()], axes)?;
        let mut inputs = vec![("x", &data)];
        if !legacy {
            inputs.push(("axes", &axes_tensor));
        }
        let expected = reference.run(&inputs)?;
        let actual = session.run(&inputs)?;
        compare(&actual[0], &expected[0])?;
    }
    let special = tensor(
        DataType::Float16,
        &[4, 3],
        &[
            0x7c00, 0x3c00, 0x7c00, 0xfc00, 0xfc00, 0x0000, 0x7c00, 0xfc00, 0x3c00, 0x7e01, 0x3c00,
            0xbc00,
        ],
    )?;
    let graph = mean_graph(
        DataType::Float16,
        &[4, 3],
        &[4],
        Some(1),
        None,
        false,
        false,
    );
    let (mut reference, mut session) = sessions(graph)?;
    let axes = Tensor::from_i64(&[1], &[-1])?;
    let inputs = [("x", &special), ("axes", &axes)];
    compare(&session.run(&inputs)?[0], &reference.run(&inputs)?[0])?;
    for (shape, bits) in [
        (&[5][..], &[0x0001, 0x0002, 0x8001, 0x0003, 0x8002][..]),
        (&[][..], &[0x4300][..]),
    ] {
        let data = tensor(DataType::Float16, shape, bits)?;
        let graph = mean_graph(DataType::Float16, shape, &[], None, None, false, false);
        let (mut reference, mut session) = sessions(graph)?;
        let inputs = [("x", &data)];
        compare(&session.run(&inputs)?[0], &reference.run(&inputs)?[0])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_mean_preserves_noop_bits() -> anyhow::Result<()> {
    let bits = (u16::MIN..=u16::MAX).collect::<Vec<_>>();
    let data = tensor(DataType::Float16, &[bits.len()], &bits)?;
    let graph = mean_graph(
        DataType::Float16,
        &[bits.len()],
        &[bits.len()],
        Some(0),
        None,
        true,
        true,
    );
    let (_, mut session) = sessions(graph)?;
    let axes = Tensor::from_i64(&[0], &[])?;
    let actual = session.run(&[("x", &data), ("axes", &axes)])?;
    anyhow::ensure!(
        actual[0].as_bytes() == data.as_bytes(),
        "FP16 no-op mean changed input bit patterns"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_mean_replans_for_runtime_axes() -> anyhow::Result<()> {
    let shape = [2, 3, 3];
    let bits = (0..18)
        .map(|value| half::f16::from_f32(value as f32 - 7.0).to_bits())
        .collect::<Vec<_>>();
    let data = tensor(DataType::Float16, &shape, &bits)?;
    let graph = mean_graph(
        DataType::Float16,
        &shape,
        &[2, 3],
        Some(1),
        None,
        false,
        false,
    );
    let (mut reference, mut session) = sessions(graph)?;
    for axis in [1, 2, 1] {
        let axes = Tensor::from_i64(&[1], &[axis])?;
        let inputs = [("x", &data), ("axes", &axes)];
        compare(&session.run(&inputs)?[0], &reference.run(&inputs)?[0])?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_global_average_pool_matches_cpu() -> anyhow::Result<()> {
    let shape = [1, 2, 2, 3];
    let bits = (0..12)
        .map(|value| half::f16::from_f32(value as f32 - 3.0).to_bits())
        .collect::<Vec<_>>();
    let data = tensor(DataType::Float16, &shape, &bits)?;
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", DataType::Float16, static_shape(shape));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([1, 2, 1, 1]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "GlobalAveragePool",
        vec![Some(x)],
        vec![y],
    ));
    let (mut reference, mut session) = sessions(graph)?;
    let inputs = [("x", &data)];
    compare(&session.run(&inputs)?[0], &reference.run(&inputs)?[0])?;
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_mean_rejects_bf16_without_cpu_fallback() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", DataType::BFloat16, static_shape([3]));
    let bias = graph.create_named_value("bias", DataType::BFloat16, static_shape([3]));
    let sum = graph.create_named_value("sum", DataType::BFloat16, static_shape([3]));
    let y = graph.create_named_value("y", DataType::BFloat16, static_shape([]));
    graph.add_input(x);
    graph.add_input(bias);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    let mut mean = Node::new(NodeId(1), "ReduceMean", vec![Some(sum)], vec![y]);
    mean.attributes.insert("keepdims".into(), Attribute::Int(0));
    graph.insert_node(mean);
    let error = match InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("BF16 ReduceMean unexpectedly accepted without CPU fallback"),
    };
    anyhow::ensure!(
        error.contains("ReduceMean") && error.contains("CPU fallback is disabled"),
        "unsupported BF16 mean error lacks node or fallback context: {error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_mean_rejects_invalid_descriptors() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Drift backend")?,
    );
    // SAFETY: the configured backend is the trusted library paired with the plugin.
    let library = unsafe { libloading::Library::new(&path) }?;
    type Compile = unsafe extern "C" fn(*const i32, *const i32, *mut c_char, usize) -> *mut c_void;
    // SAFETY: the symbol has the signature declared by drift_backend.h.
    let compile = unsafe { library.get::<Compile>(b"nxrt_drift_compile_packed_mean") }?;
    for (input, geometry, expected) in [
        ([1, 1, 1, 0], [8, 0, 0, 0], "nonempty FP16 ReduceMean input"),
        ([1, 1, 1, 3], [16, 0, 0, 0], "axes geometry is invalid"),
        ([1, 1, 1, 3], [8, 1, 0, 0], "axes geometry is invalid"),
        ([1, 1, 1, 3], [0, 0, 1, 0], "axes geometry is invalid"),
    ] {
        let mut error = [0; 1024];
        // SAFETY: descriptors and writable error buffer remain live for the call.
        let result = unsafe {
            compile(
                input.as_ptr(),
                geometry.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            result.is_null() && message.contains(expected),
            "invalid mean descriptor returned {result:p}, error {message:?}; expected {expected:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a new Drift plugin and an older native backend"]
fn rejects_backend_without_packed_mean() -> anyhow::Result<()> {
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let graph = mean_graph(DataType::Float16, &[3], &[], None, None, false, false);
    let error = match InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("the plugin unexpectedly accepted a stale native backend"),
    };
    anyhow::ensure!(
        error.contains(&backend.display().to_string())
            && error.contains("nxrt_drift_compile_packed_mean")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
