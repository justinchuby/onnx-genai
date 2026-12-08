use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::Arc,
};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, static_shape};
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

fn graph(
    dtype: DataType,
    shapes: &[&[usize]],
    order: &[usize],
    axis: i64,
    output_shape: &[usize],
) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let inputs = shapes
        .iter()
        .enumerate()
        .map(|(index, shape)| {
            let value = graph.create_named_value(
                format!("input_{index}"),
                dtype,
                static_shape(shape.iter().copied()),
            );
            graph.add_input(value);
            value
        })
        .collect::<Vec<_>>();
    let output =
        graph.create_named_value("output", dtype, static_shape(output_shape.iter().copied()));
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "Concat",
        order.iter().map(|&index| Some(inputs[index])).collect(),
        vec![output],
    );
    node.attributes.insert("axis".into(), Attribute::Int(axis));
    graph.insert_node(node);
    graph
}

fn run_case(
    dtype: DataType,
    shapes: &[&[usize]],
    order: &[usize],
    axis: i64,
    output_shape: &[usize],
    values: &[Vec<u8>],
) -> anyhow::Result<()> {
    let graph = graph(dtype, shapes, order, axis, output_shape);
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
        "Concat must execute as one strict Drift partition"
    );
    let mut tensors = Vec::with_capacity(shapes.len());
    for (shape, bytes) in shapes.iter().zip(values) {
        tensors.push(Tensor::from_raw(dtype, shape.to_vec(), bytes)?);
    }
    let names = (0..tensors.len())
        .map(|index| format!("input_{index}"))
        .collect::<Vec<_>>();
    let inputs = names
        .iter()
        .zip(&tensors)
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<_>>();
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    anyhow::ensure!(
        actual[0].dtype == dtype
            && actual[0].shape == output_shape
            && expected[0].shape == output_shape
            && actual[0].as_bytes() == expected[0].as_bytes(),
        "{dtype:?} Concat axis {axis} shapes {shapes:?}: GPU {:02x?}, CPU {:02x?}",
        actual[0].as_bytes(),
        expected[0].as_bytes()
    );
    Ok(())
}

fn patterns(elements: usize, width: usize, seed: u8) -> Vec<u8> {
    (0..elements * width)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(37)))
        .collect()
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_concat_preserves_fp16_partial_words() -> anyhow::Result<()> {
    let values = [
        vec![0x8000_u16, 0x7d01, 0x0001, 0xfc00, 0x3555, 0x7e02],
        vec![0x3c00_u16, 0xbc00],
        vec![0x0000_u16, 0xffff, 0x7c00, 0x8001],
    ]
    .map(|values| values.into_iter().flat_map(u16::to_le_bytes).collect());
    run_case(
        DataType::Float16,
        &[&[2, 3], &[2, 1], &[2, 2]],
        &[0, 1, 2],
        -1,
        &[2, 6],
        &values,
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_concat_preserves_fixed_width_patterns() -> anyhow::Result<()> {
    for (dtype, width) in [
        (DataType::Uint8, 1),
        (DataType::BFloat16, 2),
        (DataType::Int32, 4),
        (DataType::Uint64, 8),
        (DataType::Complex128, 16),
    ] {
        run_case(
            dtype,
            &[&[2, 1, 3], &[2, 2, 3]],
            &[0, 1],
            1,
            &[2, 3, 3],
            &[patterns(6, width, 7), patterns(12, width, 101)],
        )
        .with_context(|| format!("run {dtype:?} word Concat"))?;
        run_case(
            dtype,
            &[&[1, 2, 1, 2], &[2, 2, 1, 2]],
            &[0, 1],
            0,
            &[3, 2, 1, 2],
            &[patterns(4, width, 19), patterns(8, width, 81)],
        )
        .with_context(|| format!("run {dtype:?} rank-four word Concat"))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_concat_handles_reused_and_empty_inputs() -> anyhow::Result<()> {
    let data = patterns(6, 2, 3);
    run_case(
        DataType::Float16,
        &[&[2, 3]],
        &[0, 0],
        1,
        &[2, 6],
        std::slice::from_ref(&data),
    )?;
    run_case(
        DataType::Float16,
        &[&[2, 0], &[2, 3]],
        &[0, 1],
        1,
        &[2, 3],
        &[vec![], data.clone()],
    )?;
    run_case(
        DataType::Float16,
        &[&[2, 1], &[2, 0], &[2, 2], &[2, 0]],
        &[0, 1, 2, 3],
        1,
        &[2, 3],
        &[patterns(2, 2, 5), vec![], patterns(4, 2, 17), vec![]],
    )?;
    run_case(
        DataType::Float16,
        &[&[2, 3]],
        &[0],
        1,
        &[2, 3],
        std::slice::from_ref(&data),
    )?;
    run_case(
        DataType::Float16,
        &[&[0, 2], &[0, 3]],
        &[0, 1],
        1,
        &[0, 5],
        &[vec![], vec![]],
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_concat_preserves_fp32_path() -> anyhow::Result<()> {
    let a = [1_f32, -2., 3., 4.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let b = [-1_f32, 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    run_case(
        DataType::Float32,
        &[&[2, 2], &[2, 1]],
        &[0, 1],
        1,
        &[2, 3],
        &[a, b],
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_concat_declines_symbolic_output() -> anyhow::Result<()> {
    let mut model = graph(DataType::Float16, &[&[2, 3], &[2, 1]], &[0, 1], 1, &[2, 4]);
    let output = model.outputs[0];
    let dynamic = Dim::Symbolic(model.intern_symbol("dynamic"));
    model.value_mut(output).shape[1] = dynamic;
    let error = match InferenceSession::builder()
        .model_graph(model, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("symbolic word Concat output was unexpectedly claimed"),
    };
    anyhow::ensure!(
        error.contains("GetCapability claimed no nodes"),
        "symbolic word Concat output should be declined before compilation: {error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_concat_rejects_invalid_descriptors() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Drift backend")?,
    );
    // SAFETY: the configured backend is the trusted library paired with the plugin.
    let library = unsafe { libloading::Library::new(&path) }?;
    type Compile =
        unsafe extern "C" fn(*const i32, usize, i32, i32, *mut c_char, usize) -> *mut c_void;
    // SAFETY: the symbol has the signature declared by drift_backend.h.
    let compile = unsafe { library.get::<Compile>(b"nxrt_drift_compile_word_concat") }?;
    for (shapes, count, axis, width) in [
        ([1, 1, 1, 1, 1, 1, 1, 1], 0, 0, 2),
        ([1, 1, 1, 1, 1, 1, 1, 1], 2, 4, 2),
        ([1, 1, 1, 1, 1, 1, 1, 1], 2, 0, 3),
        ([1, 0, 1, 1, 1, 0, 1, 1], 2, 1, 2),
        ([1, 2, 1, 1, 1, 3, 1, 1], 2, 0, 2),
        ([1, 1, 1, i32::MAX - 3, 1, 1, 1, 8], 2, 3, 16),
    ] {
        let mut error = [0; 1024];
        // SAFETY: every descriptor and the writable error buffer remain live for the call.
        let result = unsafe {
            compile(
                shapes.as_ptr(),
                count,
                axis,
                width,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            result.is_null() && message.contains("Concat"),
            "invalid Concat descriptor {shapes:?}, {count}, {axis}, {width} returned {result:p}: {message:?}"
        );
    }
    let mut error = [0; 1024];
    // SAFETY: null shapes are explicitly invalid and the error buffer remains live.
    let result = unsafe { compile(std::ptr::null(), 1, 0, 2, error.as_mut_ptr(), error.len()) };
    // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
    let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
    anyhow::ensure!(
        result.is_null() && message.contains("Concat"),
        "null Concat descriptor returned {result:p}: {message:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a new Drift plugin and an older native backend"]
fn rejects_backend_without_word_concat() -> anyhow::Result<()> {
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let error = match InferenceSession::builder()
        .model_graph(
            graph(DataType::Float16, &[&[2, 1], &[2, 2]], &[0, 1], 1, &[2, 3]),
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
            && error.contains("nxrt_drift_compile_word_concat")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
