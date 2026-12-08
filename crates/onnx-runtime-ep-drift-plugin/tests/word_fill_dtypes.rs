use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::Arc,
};

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, static_shape};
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

fn graph(dtype: DataType, rank: usize, value: Option<&[u8]>) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 25);
    let shape = graph.create_named_value("shape", DataType::Int64, static_shape([rank]));
    let output_shape = (0..rank)
        .map(|index| Dim::Symbolic(graph.intern_symbol(&format!("dim_{index}"))))
        .collect();
    let output = graph.create_named_value("output", dtype, output_shape);
    graph.add_input(shape);
    graph.add_output(output);
    let mut node = Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape)],
        vec![output],
    );
    if let Some(value) = value {
        node.attributes.insert(
            "value".into(),
            Attribute::Tensor(TensorData::from_raw(dtype, vec![1], value.to_vec())),
        );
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
        "ConstantOfShape must execute as one strict Drift partition"
    );
    Ok((reference, session))
}

fn compare(
    reference: &mut InferenceSession,
    session: &mut InferenceSession,
    dtype: DataType,
    value: &[u8],
    dims: &[i64],
) -> anyhow::Result<()> {
    let shape = Tensor::from_i64(&[dims.len()], dims)?;
    let inputs = [("shape", &shape)];
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    let dimensions = dims.iter().map(|&dim| dim as usize).collect::<Vec<_>>();
    let count = dimensions.iter().product::<usize>();
    let repeated = value.repeat(count);
    anyhow::ensure!(
        actual[0].dtype == dtype
            && actual[0].shape == dimensions
            && actual[0].as_bytes() == repeated
            && actual[0].as_bytes() == expected[0].as_bytes(),
        "{dtype:?} ConstantOfShape for {dims:?} changed fill bytes: GPU={:02x?}, CPU={:02x?}, expected={repeated:02x?}",
        actual[0].as_bytes(),
        expected[0].as_bytes()
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_fill_preserves_fp16_bf16_bits() -> anyhow::Result<()> {
    for (dtype, bits) in [
        (DataType::Float16, 0xf0e2_u16),
        (DataType::Float16, 0x8000),
        (DataType::Float16, 0x7d01),
        (DataType::BFloat16, 0x0001),
        (DataType::BFloat16, 0x7f81),
    ] {
        let value = bits.to_le_bytes();
        let (mut reference, mut session) = sessions(graph(dtype, 1, Some(&value)))?;
        compare(&mut reference, &mut session, dtype, &value, &[5])?;
    }
    let value = 0xf0e2_u16.to_le_bytes();
    let (mut reference, mut session) = sessions(graph(DataType::Float16, 0, Some(&value)))?;
    compare(&mut reference, &mut session, DataType::Float16, &value, &[])
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_fill_preserves_fixed_width_patterns() -> anyhow::Result<()> {
    let cases: &[(DataType, &[u8])] = &[
        (DataType::Uint8, &[0xa5]),
        (DataType::Bool, &[1]),
        (DataType::Float8E8M0, &[0x81]),
        (DataType::Int32, &[0x12, 0x34, 0x56, 0x81]),
        (DataType::Uint64, &[1, 2, 3, 4, 5, 6, 7, 0x88]),
        (DataType::Float64, &[1, 2, 3, 4, 5, 6, 0xf0, 0x7f]),
    ];
    for &(dtype, value) in cases {
        let (mut reference, mut session) = sessions(graph(dtype, 1, Some(value)))
            .with_context(|| format!("build {dtype:?} ConstantOfShape sessions"))?;
        compare(&mut reference, &mut session, dtype, value, &[3])
            .with_context(|| format!("run {dtype:?} ConstantOfShape"))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_fill_tracks_runtime_shape_and_empty() -> anyhow::Result<()> {
    let value = 0xf0e2_u16.to_le_bytes();
    let (mut reference, mut session) = sessions(graph(DataType::Float16, 2, Some(&value)))?;
    for shape in [[1, 3], [3, 1], [2, 4], [0, 2], [5, 1], [1, 3]] {
        compare(
            &mut reference,
            &mut session,
            DataType::Float16,
            &value,
            &shape,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_fill_preserves_fp32_path() -> anyhow::Result<()> {
    for value in [None, Some((-2.5_f32).to_le_bytes())] {
        let (mut reference, mut session) =
            sessions(graph(DataType::Float32, 2, value.as_ref().map(|v| &v[..])))?;
        let bytes = value.unwrap_or_else(|| 0_f32.to_le_bytes());
        compare(
            &mut reference,
            &mut session,
            DataType::Float32,
            &bytes,
            &[2, 3],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_fill_rejects_invalid_descriptors() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Drift backend")?,
    );
    // SAFETY: the configured backend is the trusted library paired with the plugin.
    let library = unsafe { libloading::Library::new(&path) }?;
    type Compile = unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void;
    // SAFETY: the symbol has the signature declared by drift_backend.h.
    let compile = unsafe { library.get::<Compile>(b"nxrt_drift_compile_word_fill") }?;
    for (words, pattern_words) in [(0, 1), (-1, 1), (i32::MAX, 1), (1, 0), (1, 3), (1, 4)] {
        let mut error = [0; 1024];
        // SAFETY: the writable error buffer remains live for the call.
        let result = unsafe { compile(words, pattern_words, error.as_mut_ptr(), error.len()) };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            result.is_null()
                && message.contains("word count")
                && message.contains("pattern")
                && message.contains("supply"),
            "invalid fill descriptor ({words}, {pattern_words}) returned {result:p}: {message:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a new Drift plugin and an older native backend"]
fn rejects_backend_without_word_fill() -> anyhow::Result<()> {
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let error = match InferenceSession::builder()
        .model_graph(
            graph(DataType::Float16, 1, Some(&0xf0e2_u16.to_le_bytes())),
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
            && error.contains("nxrt_drift_compile_word_fill")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
