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

fn tensor(dtype: DataType, shape: &[usize], values: &[f32]) -> anyhow::Result<Tensor> {
    let bytes = values
        .iter()
        .flat_map(|&value| match dtype {
            DataType::Float16 => half::f16::from_f32(value).to_bits().to_le_bytes().to_vec(),
            DataType::BFloat16 => half::bf16::from_f32(value).to_bits().to_le_bytes().to_vec(),
            DataType::Float32 => value.to_le_bytes().to_vec(),
            _ => unreachable!(),
        })
        .collect::<Vec<_>>();
    Ok(Tensor::from_raw(dtype, shape.to_vec(), &bytes)?)
}

fn narrow_tensor(dtype: DataType, shape: &[usize], bits: &[u16]) -> anyhow::Result<Tensor> {
    let bytes = bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Ok(Tensor::from_raw(dtype, shape.to_vec(), &bytes)?)
}

fn narrow_is_nan(dtype: DataType, bits: u16) -> bool {
    match dtype {
        DataType::Float16 => half::f16::from_bits(bits).is_nan(),
        DataType::BFloat16 => half::bf16::from_bits(bits).is_nan(),
        _ => unreachable!(),
    }
}

fn values(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        DataType::Float16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| half::f16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
            .collect(),
        DataType::BFloat16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| half::bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
            .collect(),
        DataType::Float32 => tensor.to_vec_f32(),
        _ => unreachable!(),
    }
}

fn graph(op: &str, dtype: DataType, left: &[usize], right: &[usize], output: &[usize]) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 19);
    let a = graph.create_named_value("a", dtype, static_shape(left.iter().copied()));
    let b = graph.create_named_value("b", dtype, static_shape(right.iter().copied()));
    let y = graph.create_named_value("y", dtype, static_shape(output.iter().copied()));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![y]));
    graph
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_binary_matches_cpu_for_broadcasts_and_special_values() -> anyhow::Result<()> {
    let provider = provider()?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let shapes: &[(&[usize], &[usize], &[usize])] = &[
        (&[5], &[5], &[5]),
        (&[5], &[], &[5]),
        (&[], &[2, 3, 5], &[2, 3, 5]),
        (&[2, 1, 5], &[3, 1], &[2, 3, 5]),
        (&[2, 1, 2, 1, 3], &[2, 1, 2, 1, 3], &[2, 1, 2, 1, 3]),
    ];
    let base = [-2.0, -0.0, 0.25, 1.0, 4.0, f32::INFINITY, f32::NAN];
    let other = [3.0, -3.0, 0.5, 0.0, 2.0, 1.0, -2.0];
    for dtype in [DataType::Float16, DataType::BFloat16, DataType::Float32] {
        for op in ["Add", "Sub", "Mul", "Div", "Pow"] {
            if dtype == DataType::BFloat16 && op == "Pow" {
                continue;
            }
            for &(left_shape, right_shape, output_shape) in shapes {
                let make_values = |shape: &[usize], pattern: &[f32]| {
                    (0..shape.iter().product::<usize>())
                        .map(|index| pattern[index % pattern.len()])
                        .collect::<Vec<_>>()
                };
                let left = tensor(dtype, left_shape, &make_values(left_shape, &base))?;
                let right = tensor(dtype, right_shape, &make_values(right_shape, &other))?;
                let model = graph(op, dtype, left_shape, right_shape, output_shape);
                let mut reference = InferenceSession::builder()
                    .model_graph(model.clone(), Arc::new(Default::default()))
                    .execution_provider(cpu.clone())
                    .build()?;
                let mut session = InferenceSession::builder()
                    .model_graph(model, Arc::new(Default::default()))
                    .execution_provider(provider.clone())
                    .build()?;
                anyhow::ensure!(
                    session.graph().nodes.len() == 1
                        && session
                            .graph()
                            .nodes
                            .values()
                            .all(|node| node.op_type == "NativePluginFused"),
                    "{op} {dtype:?} must execute as one strict Drift partition"
                );
                let inputs = [("a", &left), ("b", &right)];
                let expected = reference.run(&inputs)?;
                let actual = session.run(&inputs)?;
                anyhow::ensure!(
                    actual[0].dtype == dtype && actual[0].shape == output_shape,
                    "{op} {dtype:?}: output type or shape differs"
                );
                anyhow::ensure!(
                    actual[0].as_bytes().len() == expected[0].as_bytes().len(),
                    "{op} {dtype:?}: output byte length differs"
                );
                let tolerance = match dtype {
                    DataType::Float16 => 0.002,
                    DataType::BFloat16 => 0.01,
                    _ => 0.0001,
                };
                for (index, (got, want)) in values(&actual[0])
                    .into_iter()
                    .zip(values(&expected[0]))
                    .enumerate()
                {
                    let matches = if want.is_nan() {
                        got.is_nan()
                    } else if want == 0.0 || !want.is_finite() {
                        got.to_bits() == want.to_bits()
                    } else {
                        (got - want).abs() <= tolerance * want.abs().max(1.0)
                    };
                    anyhow::ensure!(
                        matches,
                        "{op} {dtype:?} {left_shape:?} and {right_shape:?}, index {index}: GPU={got:?}, CPU={want:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_binary_preserves_narrow_identity_values() -> anyhow::Result<()> {
    let provider = provider()?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let patterns = (u16::MIN..=u16::MAX).collect::<Vec<_>>();
    let shape = [patterns.len()];
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let left = narrow_tensor(dtype, &shape, &patterns)?;
        for (op, scalar) in [
            ("Add", 0.0),
            ("Sub", 0.0),
            ("Mul", 1.0),
            ("Div", 1.0),
            ("Pow", 1.0),
        ] {
            if dtype == DataType::BFloat16 && op == "Pow" {
                continue;
            }
            let right = tensor(dtype, &[], &[scalar])?;
            let model = graph(op, dtype, &shape, &[], &shape);
            let mut reference = InferenceSession::builder()
                .model_graph(model.clone(), Arc::new(Default::default()))
                .execution_provider(cpu.clone())
                .build()?;
            let mut session = InferenceSession::builder()
                .model_graph(model, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            anyhow::ensure!(
                session.graph().nodes.len() == 1
                    && session
                        .graph()
                        .nodes
                        .values()
                        .all(|node| node.op_type == "NativePluginFused"),
                "{op} {dtype:?} must execute as one strict Drift partition"
            );
            let inputs = [("a", &left), ("b", &right)];
            let expected = reference.run(&inputs)?;
            let actual = session.run(&inputs)?;
            anyhow::ensure!(
                actual[0].dtype == dtype
                    && actual[0].shape == shape
                    && actual[0].as_bytes().len() == expected[0].as_bytes().len(),
                "{op} {dtype:?}: output type, shape, or byte length differs"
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
                    got == want || narrow_is_nan(dtype, got) && narrow_is_nan(dtype, want),
                    "{op} {dtype:?} input {:#06x} at index {index}: GPU={got:#06x}, CPU={want:#06x}",
                    patterns[index]
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_binary_rounds_narrow_boundaries() -> anyhow::Result<()> {
    let provider = provider()?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let mut state = 0x7f4a_7c15u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as u16
    };
    let mut left_bits = Vec::new();
    let mut right_bits = Vec::new();
    for (left, right) in [
        (0x0000, 0x8000),
        (0x8000, 0x8000),
        (0x0001, 0x0001),
        (0x0003, 0x3f00),
        (0x007f, 0x0001),
        (0x0080, 0x8001),
        (0x0080, 0x3f00),
        (0x3f80, 0x0001),
        (0x7f7f, 0x4000),
        (0x7f80, 0x0000),
        (0xff80, 0x7f80),
        (0x7fc1, 0x3f80),
    ] {
        left_bits.push(left);
        right_bits.push(right);
    }
    for _ in 0..16384 {
        left_bits.push(next());
        right_bits.push(next());
    }
    let shape = [left_bits.len()];
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let left = narrow_tensor(dtype, &shape, &left_bits)?;
        let right = narrow_tensor(dtype, &shape, &right_bits)?;
        for op in ["Add", "Sub", "Mul", "Div"] {
            let model = graph(op, dtype, &shape, &shape, &shape);
            let mut reference = InferenceSession::builder()
                .model_graph(model.clone(), Arc::new(Default::default()))
                .execution_provider(cpu.clone())
                .build()?;
            let mut session = InferenceSession::builder()
                .model_graph(model, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            anyhow::ensure!(
                session.graph().nodes.len() == 1
                    && session
                        .graph()
                        .nodes
                        .values()
                        .all(|node| node.op_type == "NativePluginFused"),
                "{op} {dtype:?} must execute as one strict Drift partition"
            );
            let inputs = [("a", &left), ("b", &right)];
            let expected = reference.run(&inputs)?;
            let actual = session.run(&inputs)?;
            anyhow::ensure!(
                actual[0].dtype == dtype
                    && actual[0].shape == shape
                    && actual[0].as_bytes().len() == expected[0].as_bytes().len(),
                "{op} {dtype:?}: output type, shape, or byte length differs"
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
                    got == want || narrow_is_nan(dtype, got) && narrow_is_nan(dtype, want),
                    "{op} {dtype:?} inputs {:#06x}, {:#06x} at index {index}: GPU={got:#06x}, CPU={want:#06x}",
                    left_bits[index],
                    right_bits[index]
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_binary_bf16_extreme_factors() -> anyhow::Result<()> {
    let provider = provider()?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let factors = [
        0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f00, 0x3f80, 0x4000, 0x7f7f, 0x7f80, 0xff80,
        0x7fc1,
    ];
    let row_len = usize::from(u16::MAX) + 1;
    let left_shape = [factors.len(), row_len];
    let right_shape = [factors.len(), 1];
    let left_bits = (0..factors.len())
        .flat_map(|_| u16::MIN..=u16::MAX)
        .collect::<Vec<_>>();
    let left = narrow_tensor(DataType::BFloat16, &left_shape, &left_bits)?;
    let right = narrow_tensor(DataType::BFloat16, &right_shape, &factors)?;
    for op in ["Add", "Sub", "Mul", "Div"] {
        let model = graph(
            op,
            DataType::BFloat16,
            &left_shape,
            &right_shape,
            &left_shape,
        );
        let mut reference = InferenceSession::builder()
            .model_graph(model.clone(), Arc::new(Default::default()))
            .execution_provider(cpu.clone())
            .build()?;
        let mut session = InferenceSession::builder()
            .model_graph(model, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        anyhow::ensure!(
            session.graph().nodes.len() == 1
                && session
                    .graph()
                    .nodes
                    .values()
                    .all(|node| node.op_type == "NativePluginFused"),
            "{op} BFloat16 must execute as one strict Drift partition"
        );
        let inputs = [("a", &left), ("b", &right)];
        let expected = reference.run(&inputs)?;
        let actual = session.run(&inputs)?;
        anyhow::ensure!(
            actual[0].dtype == DataType::BFloat16
                && actual[0].shape == left_shape
                && actual[0].as_bytes().len() == expected[0].as_bytes().len(),
            "{op} BFloat16: output type, shape, or byte length differs"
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
                got == want
                    || narrow_is_nan(DataType::BFloat16, got)
                        && narrow_is_nan(DataType::BFloat16, want),
                "{op} BFloat16 inputs {:#06x}, {:#06x}: GPU={got:#06x}, CPU={want:#06x}",
                left_bits[index],
                factors[index / row_len]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn packed_fp16_pow_extreme_exponents() -> anyhow::Result<()> {
    let provider = provider()?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let exponents = [
        0x0000, 0x8000, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x3800, 0x4200, 0x3e00, 0xbe00, 0x7c00,
        0xfc00, 0x7e00,
    ];
    let row_len = usize::from(u16::MAX) + 1;
    let left_shape = [exponents.len(), row_len];
    let right_shape = [exponents.len(), 1];
    let left_bits = (0..exponents.len())
        .flat_map(|_| u16::MIN..=u16::MAX)
        .collect::<Vec<_>>();
    let left = narrow_tensor(DataType::Float16, &left_shape, &left_bits)?;
    let right = narrow_tensor(DataType::Float16, &right_shape, &exponents)?;
    let model = graph(
        "Pow",
        DataType::Float16,
        &left_shape,
        &right_shape,
        &left_shape,
    );
    let mut reference = InferenceSession::builder()
        .model_graph(model.clone(), Arc::new(Default::default()))
        .execution_provider(cpu)
        .build()?;
    let mut session = InferenceSession::builder()
        .model_graph(model, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    anyhow::ensure!(
        session.graph().nodes.len() == 1
            && session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused"),
        "FP16 Pow must execute as one strict Drift partition"
    );
    let inputs = [("a", &left), ("b", &right)];
    let expected = reference.run(&inputs)?;
    let actual = session.run(&inputs)?;
    anyhow::ensure!(
        actual[0].dtype == DataType::Float16
            && actual[0].shape == left_shape
            && actual[0].as_bytes().len() == expected[0].as_bytes().len(),
        "FP16 Pow: output type, shape, or byte length differs"
    );
    for (index, (got, want)) in actual[0]
        .as_bytes()
        .chunks_exact(2)
        .zip(expected[0].as_bytes().chunks_exact(2))
        .enumerate()
    {
        let got = u16::from_le_bytes([got[0], got[1]]);
        let want = u16::from_le_bytes([want[0], want[1]]);
        let want_value = half::f16::from_bits(want);
        let got_value = half::f16::from_bits(got);
        let matches = got == want
            || got_value.is_nan() && want_value.is_nan()
            || got_value.is_finite()
                && want_value.is_finite()
                && got & 0x7fff != 0
                && want & 0x7fff != 0
                && got & 0x8000 == want & 0x8000
                && got.abs_diff(want) <= 1;
        anyhow::ensure!(
            matches,
            "FP16 Pow inputs {:#06x}, {:#06x}: GPU={got:#06x}, CPU={want:#06x}",
            left_bits[index],
            exponents[index / row_len]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native backend libraries"]
fn rejects_bf16_pow_without_cpu_fallback() -> anyhow::Result<()> {
    let mut model = Graph::new();
    model.opset_imports.insert(String::new(), 19);
    let shape = static_shape([2]);
    let a = model.create_named_value("a", DataType::BFloat16, shape.clone());
    let b = model.create_named_value("b", DataType::BFloat16, shape.clone());
    let sum = model.create_named_value("sum", DataType::BFloat16, shape.clone());
    let output = model.create_named_value("y", DataType::BFloat16, shape);
    model.add_input(a);
    model.add_input(b);
    model.add_output(output);
    model.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    model.insert_node(Node::new(
        NodeId(1),
        "Pow",
        vec![Some(sum), Some(b)],
        vec![output],
    ));
    let error = match InferenceSession::builder()
        .model_graph(model, Arc::new(Default::default()))
        .execution_provider(provider()?)
        .build()
    {
        Err(error) => format!("{error:#}"),
        Ok(_) => anyhow::bail!("BF16 Pow was unexpectedly claimed without CPU fallback"),
    };
    anyhow::ensure!(
        error.contains("Pow") && error.contains("CPU fallback"),
        "strict BF16 Pow rejection must identify the operator and fallback policy: {error}"
    );
    Ok(())
}

#[test]
#[ignore = "requires a built Drift native backend"]
fn packed_binary_rejects_invalid_descriptors() -> anyhow::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Drift backend")?,
    );
    // SAFETY: the configured backend is the trusted library paired with the plugin.
    let library = unsafe { libloading::Library::new(&path) }?;
    type Compile =
        unsafe extern "C" fn(u32, *const i32, *const i32, i32, *mut c_char, usize) -> *mut c_void;
    // SAFETY: the symbol has the signature declared by drift_backend.h.
    let compile = unsafe { library.get::<Compile>(b"nxrt_drift_compile_packed_binary") }?;
    for (op, left, right, storage, expected) in [
        (
            0,
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            2,
            "nonempty packed binary left input",
        ),
        (
            0,
            [1, 1, 1, 2],
            [1, 1, 1, 3],
            1,
            "use equal or singleton dimensions",
        ),
        (
            0,
            [1, 1, 1, 536_870_912],
            [1, 1, 1, 536_870_912],
            1,
            "use smaller tensors",
        ),
        (3, [1; 4], [1; 4], 2, "use FP16/FP32 or CPU fallback"),
    ] {
        let mut error = [0; 1024];
        // SAFETY: descriptors and writable error buffer remain live for the call.
        let graph = unsafe {
            compile(
                op,
                left.as_ptr(),
                right.as_ptr(),
                storage,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        // SAFETY: the buffer was zero-initialized and the ABI writes a C string.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
        anyhow::ensure!(
            graph.is_null() && message.contains(expected),
            "invalid packed binary descriptor returned {graph:p}, error {message:?}; expected {expected:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a new Drift plugin and an older native backend"]
fn rejects_backend_without_packed_binary() -> anyhow::Result<()> {
    let backend = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .context("set NXRT_ML_DRIFT_BACKEND_LIBRARY to the old Drift backend")?,
    );
    let error = match InferenceSession::builder()
        .model_graph(
            graph("Pow", DataType::Float16, &[2], &[2], &[2]),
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
            && error.contains("nxrt_drift_compile_packed_binary")
            && error.contains("rebuild"),
        "stale backend error must name the library and explain how to rebuild it: {error}"
    );
    Ok(())
}
