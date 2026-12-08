use std::{
    ffi::{CStr, c_char, c_void},
    path::PathBuf,
    sync::Arc,
};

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

fn graph(dtype: DataType, input_shape: &[usize], target_rank: usize) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let input = graph.create_named_value("input", dtype, static_shape(input_shape.iter().copied()));
    let target = graph.create_named_value("target", DataType::Int64, static_shape([target_rank]));
    let output_shape = (0..input_shape.len().max(target_rank))
        .map(|index| Dim::Symbolic(graph.intern_symbol(&format!("dim_{index}"))))
        .collect();
    let output = graph.create_named_value("output", dtype, output_shape);
    graph.add_input(input);
    graph.add_input(target);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(input), Some(target)],
        vec![output],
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
        "Expand must execute as one strict Drift partition"
    );
    Ok((reference, session))
}

fn compare(
    reference: &mut InferenceSession,
    session: &mut InferenceSession,
    dtype: DataType,
    input_shape: &[usize],
    bytes: &[u8],
    target: &[i64],
) -> anyhow::Result<()> {
    let input = Tensor::from_raw(dtype, input_shape.to_vec(), bytes)?;
    let target_tensor = Tensor::from_i64(&[target.len()], target)?;
    let inputs = [("input", &input), ("target", &target_tensor)];
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    anyhow::ensure!(
        actual[0].dtype == dtype
            && actual[0].shape == expected[0].shape
            && actual[0].as_bytes() == expected[0].as_bytes(),
        "{dtype:?} Expand {input_shape:?} to {target:?} differs: GPU={:02x?}, CPU={:02x?}",
        actual[0].as_bytes(),
        expected[0].as_bytes()
    );
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_expand_preserves_fp16_dynamic_broadcasts() -> anyhow::Result<()> {
    let bytes = [0x8000_u16, 0x7d01, 0x0001]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let (mut reference, mut session) = sessions(graph(DataType::Float16, &[1, 3, 1], 3))?;
    for target in [[2, 3, 5], [1, 3, 1], [3, 3, 4], [2, 3, 8195], [1, 3, 1]] {
        compare(
            &mut reference,
            &mut session,
            DataType::Float16,
            &[1, 3, 1],
            &bytes,
            &target,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_expand_preserves_fixed_width_patterns() -> anyhow::Result<()> {
    type ExpandCase<'a> = (DataType, &'a [usize], &'a [u8], &'a [i64]);
    let cases: &[ExpandCase<'_>] = &[
        (DataType::BFloat16, &[], &[0x81, 0x7f], &[5]),
        (DataType::Uint8, &[1, 3], &[0xa5, 0x80, 0x7f], &[3, 3]),
        (
            DataType::Uint8,
            &[2, 1, 3, 1],
            &[1, 2, 3, 4, 5, 0x86],
            &[2, 4, 3, 5],
        ),
        (
            DataType::Int32,
            &[2, 1],
            &[1, 2, 3, 0x84, 5, 6, 7, 0x88],
            &[2, 3],
        ),
        (
            DataType::Uint64,
            &[1, 2],
            &[1, 2, 3, 4, 5, 6, 7, 0x88, 9, 10, 11, 12, 13, 14, 15, 0x90],
            &[3, 2],
        ),
        (
            DataType::Complex64,
            &[1, 2],
            &[1, 2, 3, 4, 5, 6, 7, 0x88, 9, 10, 11, 12, 13, 14, 15, 0x90],
            &[3, 2],
        ),
        (
            DataType::Complex128,
            &[2, 1],
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 0xa0,
            ],
            &[2, 3],
        ),
        (
            DataType::Float16,
            &[1, 2, 1, 1, 3],
            &[0, 0x80, 1, 0, 1, 0x7d, 2, 0, 0, 0x3c, 0, 0x7c],
            &[1, 2, 4, 1, 3],
        ),
    ];
    for &(dtype, input_shape, bytes, target) in cases {
        let (mut reference, mut session) = sessions(graph(dtype, input_shape, target.len()))
            .with_context(|| format!("build {dtype:?} Expand sessions"))?;
        compare(
            &mut reference,
            &mut session,
            dtype,
            input_shape,
            bytes,
            target,
        )
        .with_context(|| format!("run {dtype:?} Expand"))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_expand_handles_scalar_shape_and_empty_output() -> anyhow::Result<()> {
    let bytes = [0xe2, 0xf0];
    let (mut reference, mut session) = sessions(graph(DataType::Float16, &[], 0))?;
    compare(
        &mut reference,
        &mut session,
        DataType::Float16,
        &[],
        &bytes,
        &[],
    )?;
    let (mut reference, mut session) = sessions(graph(DataType::Float16, &[1, 1], 2))?;
    compare(
        &mut reference,
        &mut session,
        DataType::Float16,
        &[1, 1],
        &bytes,
        &[0, 3],
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_expand_preserves_fp32_path() -> anyhow::Result<()> {
    let bytes = [1.0_f32, -2.5, 3.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let (mut reference, mut session) = sessions(graph(DataType::Float32, &[1, 3], 2))?;
    compare(
        &mut reference,
        &mut session,
        DataType::Float32,
        &[1, 3],
        &bytes,
        &[2, 3],
    )
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn word_expand_rejects_invalid_descriptors() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Drift backend")?,
    );
    // SAFETY: the configured backend is the trusted library paired with the plugin.
    let library = unsafe { libloading::Library::new(&path) }?;
    type Compile =
        unsafe extern "C" fn(*const i32, *const i32, i32, *mut c_char, usize) -> *mut c_void;
    // SAFETY: the symbol has the signature declared by drift_backend.h.
    let compile = unsafe { library.get::<Compile>(b"nxrt_drift_compile_word_expand") }?;
    for (input, output, width) in [
        ([1, 1, 1, 1], [1, 1, 1, 1], 3),
        ([1, 0, 1, 1], [1, 1, 1, 1], 2),
        ([1, 2, 1, 1], [1, 3, 1, 1], 2),
        ([1, 1, 1, 1], [i32::MAX, 1, 1, 1], 8),
    ] {
        let mut error = [0; 1024];
        // SAFETY: both descriptors and the writable error buffer remain live for the call.
        let result = unsafe {
            compile(
                input.as_ptr(),
                output.as_ptr(),
                width,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            result.is_null() && message.contains("Expand") && message.contains("shape"),
            "invalid Expand descriptor ({input:?}, {output:?}, {width}) returned {result:p}: {message:?}"
        );
    }
    let shape = [1; 4];
    for (input, output) in [
        (std::ptr::null(), shape.as_ptr()),
        (shape.as_ptr(), std::ptr::null()),
    ] {
        let mut error = [0; 1024];
        // SAFETY: null descriptors are explicitly invalid and the error buffer remains live.
        let result = unsafe { compile(input, output, 2, error.as_mut_ptr(), error.len()) };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            result.is_null() && message.contains("Expand") && message.contains("shape"),
            "null Expand descriptor returned {result:p}: {message:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a new Drift plugin and an older native backend"]
fn rejects_backend_without_word_expand() -> anyhow::Result<()> {
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let error = match InferenceSession::builder()
        .model_graph(
            graph(DataType::Float16, &[1, 3, 1], 3),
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
            && error.contains("nxrt_drift_compile_word_expand")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
