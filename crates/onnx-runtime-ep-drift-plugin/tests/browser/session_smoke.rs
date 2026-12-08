use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
};
use onnx_runtime_loader::{Model, WeightStore, encode_model_proto};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use prost::Message as _;
use std::{path::PathBuf, sync::Arc};

mod decoder_smoke;

fn run_qmoe(provider: Arc<PluginExecutionProvider>) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 1]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1]));
    graph.add_input(x);
    graph.add_input(router);
    graph.add_output(y);
    let mut initializer = |name, dtype, dims: &[usize], bytes: Vec<u8>| {
        let id = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims.to_vec(), bytes))),
        );
        id
    };
    let scale_bytes = [1.0_f32; 2]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let w1 = initializer("w1", DataType::Uint8, &[2, 1, 1], vec![9, 10]);
    let w2 = initializer("w2", DataType::Uint8, &[2, 1, 1], vec![9, 10]);
    let s1 = initializer("s1", DataType::Float32, &[2, 1], scale_bytes.clone());
    let s2 = initializer("s2", DataType::Float32, &[2, 1], scale_bytes);
    let mut node = Node::new(
        NodeId(0),
        "QMoE",
        vec![
            Some(x),
            Some(router),
            Some(w1),
            Some(s1),
            None,
            Some(w2),
            Some(s2),
        ],
        vec![y],
    );
    node.domain = "com.microsoft".into();
    node.attributes
        .insert("normalize_routing_weights".into(), Attribute::Int(1));
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    if session.graph().nodes.len() != 1
        || !session
            .graph()
            .nodes
            .values()
            .any(|node| node.op_type == "NativePluginFused")
    {
        return Err("expected a single Drift QMoE partition".into());
    }
    let x = Tensor::from_f32(&[1, 1], &[2.0])?;
    for (scores, expected) in [([-0.0, 0.0], 2.0), ([0.0, 1.0], 8.0), ([-0.0, 0.0], 2.0)] {
        let route = Tensor::from_f32(&[1, 2], &scores)?;
        let actual = session.run(&[("x", &x), ("router", &route)])?[0].to_vec_f32();
        if actual != [expected] {
            return Err(
                format!("incorrect strict WebGPU QMoE output {actual:?} for {scores:?}").into(),
            );
        }
    }
    println!(
        "PASS strict nxrt Session WebGPU QMoE with immutable packed banks and a changing router"
    );
    Ok(())
}

fn run_sum_to_shape(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    graph.opset_imports.insert("pkg.onnax".into(), 1);
    let gradient = graph.create_named_value("gradient", DataType::Float32, static_shape([2, 2]));
    let target = graph.create_named_value("target", DataType::Int64, static_shape([2]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 2]));
    graph.add_input(gradient);
    graph.add_input(target);
    graph.add_output(output);
    let mut op = Node::new(
        NodeId(0),
        "SumToShape",
        vec![Some(gradient), Some(target)],
        vec![output],
    );
    op.domain = "pkg.onnax".into();
    graph.insert_node(op);
    let mut model = encode_model_proto(&Model::new(&graph))?;
    model
        .functions
        .push(onnx_runtime_ir::onnax::sum_to_shape_template(24));
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_bytes(model.encode_to_vec())
        .execution_provider(provider)
        .build()?;
    let compiled: Vec<_> = session
        .graph()
        .nodes
        .values()
        .map(|node| node.op_type.as_str())
        .collect();
    if compiled != ["NativePluginFused"] {
        return Err(
            format!("expected one retained Drift SumToShape partition, got {compiled:?}").into(),
        );
    }
    let gradient = Tensor::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0])?;
    let target = Tensor::from_i64(&[2], &[1, 2])?;
    let actual = session.run(&[("gradient", &gradient), ("target", &target)])?;
    if actual[0].shape != [1, 2] || actual[0].to_vec_f32() != [4.0, 6.0] {
        return Err(
            "incorrect strict WebGPU SumToShape output for the retained ONNX function".into(),
        );
    }
    println!("PASS strict browser Session retained canonical SumToShape model function");
    Ok(())
}

fn run_grouped_matmul(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    let dtype = DataType::Float32;
    let x = graph.create_named_value("x", dtype, static_shape([1, 2]));
    let weights = graph.create_named_value("weights", dtype, static_shape([2, 2, 1]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([1, 2]));
    let output = graph.create_named_value("output", dtype, static_shape([1, 2, 1]));
    for input in [x, weights, routes] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(weights), Some(routes)],
        vec![output],
    ));
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    let compiled: Vec<_> = session
        .graph()
        .nodes
        .values()
        .map(|node| node.op_type.as_str())
        .collect();
    if compiled != ["NativePluginFused"] {
        return Err(format!("expected one Drift GroupedMatMul partition, got {compiled:?}").into());
    }
    let x = Tensor::from_f32(&[1, 2], &[2.0, 3.0])?;
    let weights = Tensor::from_f32(&[2, 2, 1], &[4.0, 5.0, -1.0, 2.0])?;
    for (ids, expected) in [([0, 1], [23.0, 4.0]), ([1, 0], [4.0, 23.0])] {
        let routes = Tensor::from_i64(&[1, 2], &ids)?;
        let actual = session.run(&[("x", &x), ("weights", &weights), ("routes", &routes)])?;
        if actual[0].shape != [1, 2, 1] || actual[0].to_vec_f32() != expected {
            return Err(format!("incorrect strict WebGPU GroupedMatMul output for {ids:?}").into());
        }
    }
    println!("PASS strict browser GroupedMatMul with changing INT64 routes");
    Ok(())
}

fn run_onnax_attention_dv(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let q = Tensor::from_f32(&[1, 2, 2, 32], &[0.0; 128])?;
    let k = Tensor::from_f32(&[1, 1, 3, 32], &[0.0; 96])?;
    let v = Tensor::from_f32(&[1, 1, 3, 32], &[0.0; 96])?;
    let mut gradient = [0.0; 128];
    for lane in (0..gradient.len()).step_by(32) {
        gradient[lane] = 1.0;
    }
    let g = Tensor::from_f32(&[1, 2, 2, 32], &gradient)?;
    let unmasked = onnx_runtime_loader::proto::textproto_to_binary(
        include_str!("../fixtures/onnax-attention-dv-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let causal = onnx_runtime_loader::proto::textproto_to_binary(
        include_str!("../fixtures/onnax-attention-dv-causal-op25.onnx.textproto"),
        &Default::default(),
    )?;
    for (model, expected, is_causal) in [
        (unmasked.as_slice(), [4.0 / 3.0; 3], false),
        (causal.as_slice(), [3.0, 1.0, 0.0], true),
    ] {
        let mut session = InferenceSession::builder()
            .option("optimization", "basic")
            .model_bytes(model.to_vec())
            .execution_provider(provider.clone())
            .build()?;
        let outputs = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
        let dv = &outputs[1];
        if dv.shape != [1, 1, 3, 32]
            || dv
                .to_vec_f32()
                .into_iter()
                .enumerate()
                .any(|(index, value)| {
                    let expected = if index % 32 == 0 {
                        expected[index / 32]
                    } else {
                        0.0
                    };
                    !value.is_finite() || (value - expected).abs() > 1e-6
                })
        {
            return Err(format!(
                "incorrect browser output for exported ONNX attention value gradient with expected first features {expected:?}"
            ).into());
        }
        if is_causal {
            // The causal export adds -Inf after the dot product. Unlike the
            // standalone operator, a masked NaN must propagate.
            let mut blocked_key = [0.0; 96];
            blocked_key[64] = f32::NAN;
            let k = Tensor::from_f32(&[1, 1, 3, 32], &blocked_key)?;
            let outputs = session.run(&[("q", &q), ("k", &k), ("v", &v), ("g", &g)])?;
            if !outputs[1].to_vec_f32().into_iter().all(f32::is_nan) {
                return Err("browser causal attention value gradient lost masked NaNs".into());
            }
        }
    }
    let masked = onnx_runtime_loader::proto::textproto_to_binary(
        include_str!("../fixtures/onnax-attention-dv-bool-dynamic-op25.onnx.textproto"),
        &Default::default(),
    )?;
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_bytes(masked.to_vec())
        .execution_provider(provider)
        .build()?;
    for (mask_bits, expected) in [(&[][..], [0.0; 3]), (&[1, 0, 0, 1][..], [2.0, 2.0, 0.0])] {
        let mask = Tensor::from_raw(DataType::Bool, vec![2, mask_bits.len() / 2], mask_bits)?;
        let outputs = session.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("g", &g),
            ("y", &q),
            ("mask", &mask),
        ])?;
        let mut gradient = [0.0; 96];
        for (key, weight) in expected.into_iter().enumerate() {
            gradient[key * 32] = weight;
        }
        if outputs[0].shape != [1, 1, 3, 32] || outputs[0].to_vec_f32() != gradient {
            return Err(format!(
                "incorrect browser attention value gradient for BOOL mask {mask_bits:?}"
            )
            .into());
        }
    }
    println!("PASS strict browser Session for exported ONNX attention value gradients");
    Ok(())
}

fn run_packed_top_k(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let near_limit = (1u64 << 53) + 1;
    let cases = [
        (
            DataType::BFloat16,
            [0xbf80u16, 0x3f80, 0x4000, 0x4000, 0x7fc1]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
            [0x4000u16, 0x4000, 0x3f80]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        ),
        (
            DataType::Uint64,
            [0, near_limit, u64::MAX, u64::MAX, near_limit - 1]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
            [u64::MAX, u64::MAX, near_limit]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        ),
    ];
    let k = Tensor::from_i64(&[1], &[3])?;
    for (dtype, data, expected) in cases {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
        let x = graph.create_named_value("x", dtype, static_shape([5]));
        let count = graph.create_named_value("k", DataType::Int64, static_shape([1]));
        let values = graph.create_named_value("values", dtype, static_shape([3]));
        let indices = graph.create_named_value("indices", DataType::Int64, static_shape([3]));
        graph.add_input(x);
        graph.add_input(count);
        graph.add_output(values);
        graph.add_output(indices);
        graph.insert_node(Node::new(
            NodeId(0),
            "TopK",
            vec![Some(x), Some(count)],
            vec![values, indices],
        ));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(provider.clone())
            .build()?;
        let x = Tensor::from_raw(dtype, vec![5], &data)?;
        let actual = session.run(&[("x", &x), ("k", &k)])?;
        if actual[0].as_bytes() != expected || actual[1].to_vec_i64() != [2, 3, 1] {
            return Err(format!(
                "strict browser {dtype:?} TopK did not preserve values and tie order"
            )
            .into());
        }
    }
    println!("PASS strict browser Session for packed BF16 and exact UINT64 TopK");
    Ok(())
}

fn run_packed_trilu(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let shape = [3, 5];
    for dtype in [
        DataType::Int8,
        DataType::Float16,
        DataType::Float32,
        DataType::Int64,
        DataType::Complex128,
    ] {
        let width = dtype.byte_size();
        let mut bytes: Vec<u8> = (0..15 * width)
            .map(|index| (index.wrapping_mul(37).wrapping_add(129)) as u8)
            .collect();
        if dtype == DataType::Float16 {
            for (bytes, bits) in bytes
                .chunks_exact_mut(2)
                .zip([0x8000_u16, 0x7e35, 0x0001, 0xfc00])
            {
                bytes.copy_from_slice(&bits.to_le_bytes());
            }
        }
        let input = Tensor::from_raw(dtype, shape.to_vec(), &bytes)?;
        for upper in [false, true] {
            let mut graph = Graph::new();
            graph.opset_imports.insert(String::new(), 14);
            let x = graph.create_named_value("x", dtype, static_shape(shape));
            let k = graph.create_named_value("k", DataType::Int64, static_shape([]));
            let y = graph.create_named_value("y", dtype, static_shape(shape));
            graph.add_input(x);
            graph.add_input(k);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), "Trilu", vec![Some(x), Some(k)], vec![y]);
            node.attributes
                .insert("upper".into(), Attribute::Int(i64::from(upper)));
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(WeightStore::new()))
                .execution_provider(provider.clone())
                .build()?;
            if session.graph().nodes.len() != 1
                || !session
                    .graph()
                    .nodes
                    .values()
                    .all(|node| node.op_type == "NativePluginFused")
            {
                return Err(
                    format!("expected one strict browser Trilu partition for {dtype:?}").into(),
                );
            }
            for diagonal in [-1_i64, 0, 1] {
                let k = Tensor::from_i64(&[], &[diagonal])?;
                let result = session.run(&[("x", &input), ("k", &k)])?;
                let expected: Vec<u8> = bytes
                    .chunks_exact(width)
                    .enumerate()
                    .flat_map(|(index, bytes)| {
                        let difference = (index % shape[1]) as i64 - (index / shape[1]) as i64;
                        let keep = if upper {
                            difference >= diagonal
                        } else {
                            difference <= diagonal
                        };
                        bytes.iter().map(move |byte| if keep { *byte } else { 0 })
                    })
                    .collect();
                if result[0].dtype != dtype
                    || result[0].shape != shape
                    || result[0].as_bytes() != expected
                {
                    return Err(format!(
                        "strict browser Trilu changed {dtype:?} bits for upper={upper}, k={diagonal}"
                    )
                    .into());
                }
            }
        }
    }
    println!("PASS strict browser Trilu for packed and fixed-width dtypes");
    Ok(())
}

fn run_packed_binary(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cases: &[(DataType, &str, &[u16], u16, &[u16])] = &[
        (
            DataType::Float16,
            "Mul",
            &[0x0001, 0x0003, 0x0400, 0x3c00, 0x7bff],
            0x3800,
            &[0x0000, 0x0002, 0x0200, 0x3800, 0x77ff],
        ),
        (
            DataType::Float16,
            "Pow",
            &[0x0000, 0x3800, 0x3c00, 0x4000, 0xbc00],
            0x4000,
            &[0x0000, 0x3400, 0x3c00, 0x4400, 0x3c00],
        ),
        (
            DataType::BFloat16,
            "Add",
            &[0x0001, 0x007f, 0x0080, 0x3f80, 0x7f7f],
            0x0000,
            &[0x0001, 0x007f, 0x0080, 0x3f80, 0x7f7f],
        ),
        (
            DataType::BFloat16,
            "Sub",
            &[0x0001, 0x007f, 0x0080, 0x3f80, 0x7f7f],
            0x0000,
            &[0x0001, 0x007f, 0x0080, 0x3f80, 0x7f7f],
        ),
        (
            DataType::BFloat16,
            "Mul",
            &[0x0001, 0x0003, 0x0080, 0x3f80, 0x7f7f],
            0x3f00,
            &[0x0000, 0x0002, 0x0040, 0x3f00, 0x7eff],
        ),
        (
            DataType::BFloat16,
            "Div",
            &[0x0001, 0x0003, 0x0080, 0x3f80, 0x7f7f],
            0x4000,
            &[0x0000, 0x0002, 0x0040, 0x3f00, 0x7eff],
        ),
    ];
    for &(dtype, op, left, right, expected) in cases {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 19);
        let a = graph.create_named_value("a", dtype, static_shape([left.len()]));
        let b = graph.create_named_value("b", dtype, static_shape([]));
        let y = graph.create_named_value("y", dtype, static_shape([left.len()]));
        graph.add_input(a);
        graph.add_input(b);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![y]));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(provider.clone())
            .build()?;
        if session.graph().nodes.len() != 1
            || !session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused")
        {
            return Err(format!("expected one strict browser {dtype:?} {op} partition").into());
        }
        let left_bytes: Vec<_> = left.iter().flat_map(|value| value.to_le_bytes()).collect();
        let expected_bytes: Vec<_> = expected
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let a = Tensor::from_raw(dtype, vec![left.len()], &left_bytes)?;
        let b = Tensor::from_raw(dtype, vec![], &right.to_le_bytes())?;
        let output = &session.run(&[("a", &a), ("b", &b)])?[0];
        if output.dtype != dtype
            || output.shape != [left.len()]
            || output.as_bytes() != expected_bytes
        {
            return Err(
                format!("strict browser {dtype:?} {op} changed narrow boundary values").into(),
            );
        }
    }
    println!("PASS strict browser FP16/BF16 binary arithmetic and subnormal rounding");
    Ok(())
}

fn run_packed_mean(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    for (shape, output_shape, axes, bits, expected, noop) in [
        (
            &[3, 3][..],
            &[3][..],
            &[-1][..],
            &[
                0x0001_u16, 0x0002, 0x0003, 0x3c00, 0x4000, 0x4200, 0xbc00, 0x0000, 0x3c00,
            ][..],
            &[0x0002_u16, 0x4000, 0x0000][..],
            false,
        ),
        (
            &[3][..],
            &[3][..],
            &[][..],
            &[0x8000_u16, 0x7d01, 0x0001][..],
            &[0x8000_u16, 0x7d01, 0x0001][..],
            true,
        ),
    ] {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let x =
            graph.create_named_value("x", DataType::Float16, static_shape(shape.iter().copied()));
        let axis = graph.create_named_value("axes", DataType::Int64, static_shape([axes.len()]));
        let y = graph.create_named_value(
            "y",
            DataType::Float16,
            static_shape(output_shape.iter().copied()),
        );
        graph.add_input(x);
        graph.add_input(axis);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "ReduceMean", vec![Some(x), Some(axis)], vec![y]);
        node.attributes.insert("keepdims".into(), Attribute::Int(0));
        if noop {
            node.attributes
                .insert("noop_with_empty_axes".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(provider.clone())
            .build()?;
        if session.graph().nodes.len() != 1
            || !session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused")
        {
            return Err("expected one strict browser FP16 ReduceMean partition".into());
        }
        let bytes = bits
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let expected = expected
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let data = Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes)?;
        let axes_tensor = Tensor::from_i64(&[axes.len()], axes)?;
        let result = &session.run(&[("x", &data), ("axes", &axes_tensor)])?[0];
        if result.dtype != DataType::Float16
            || result.shape != output_shape
            || result.as_bytes() != expected
        {
            return Err("strict browser FP16 ReduceMean returned incorrect values".into());
        }
    }
    println!("PASS strict browser FP16 ReduceMean and bit-preserving no-op");
    Ok(())
}

fn run_packed_sqrt(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let bits = [0x0000_u16, 0x8000, 0x0001, 0x3c00, 0x4400, 0x7c00, 0xbc00];
    let expected = [0x0000_u16, 0x8000, 0x0c00, 0x3c00, 0x4000, 0x7c00];
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([bits.len()]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([bits.len()]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(x)], vec![y]));
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    if session.graph().nodes.len() != 1
        || !session
            .graph()
            .nodes
            .values()
            .all(|node| node.op_type == "NativePluginFused")
    {
        return Err("expected one strict browser FP16 Sqrt partition".into());
    }
    let bytes = bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let input = Tensor::from_raw(DataType::Float16, vec![bits.len()], &bytes)?;
    let result = &session.run(&[("x", &input)])?[0];
    let actual = result
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect::<Vec<_>>();
    if result.dtype != DataType::Float16
        || result.shape != [bits.len()]
        || actual.len() != bits.len()
        || actual[..expected.len()] != expected
        || actual[6] & 0x7c00 != 0x7c00
        || actual[6] & 0x03ff == 0
    {
        return Err("strict browser FP16 Sqrt returned incorrect values".into());
    }
    println!("PASS strict browser FP16 Sqrt and special values");
    Ok(())
}

fn run_word_fill(provider: Arc<PluginExecutionProvider>) -> Result<(), Box<dyn std::error::Error>> {
    let cases: &[(DataType, &[u8])] = &[
        (DataType::Float16, &[0xe2, 0xf0]),
        (DataType::BFloat16, &[0x01, 0x00]),
        (DataType::Uint8, &[0xa5]),
        (DataType::Uint64, &[1, 2, 3, 4, 5, 6, 7, 0x88]),
    ];
    for &(dtype, value) in cases {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 25);
        let shape = graph.create_named_value("shape", DataType::Int64, static_shape([1]));
        let output = graph.create_named_value("output", dtype, static_shape([5]));
        graph.add_input(shape);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape)],
            vec![output],
        );
        node.attributes.insert(
            "value".into(),
            Attribute::Tensor(TensorData::from_raw(dtype, vec![1], value.to_vec())),
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(provider.clone())
            .build()?;
        if session.graph().nodes.len() != 1
            || !session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused")
        {
            return Err(format!("expected one strict browser {dtype:?} fill partition").into());
        }
        let shape = Tensor::from_i64(&[1], &[5])?;
        let output = &session.run(&[("shape", &shape)])?[0];
        if output.dtype != dtype || output.shape != [5] || output.as_bytes() != value.repeat(5) {
            return Err(format!("strict browser {dtype:?} fill changed element bits").into());
        }
    }
    println!("PASS strict browser fixed-width ConstantOfShape preserves element bits");
    Ok(())
}

fn run_word_expand(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cases: &[(DataType, &[u8])] = &[
        (DataType::Float16, &[0x00, 0x80, 0x01, 0x7d]),
        (
            DataType::Complex128,
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 0xa0,
            ],
        ),
    ];
    for &(dtype, bytes) in cases {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let input = graph.create_named_value("input", dtype, static_shape([1, 2]));
        let target = graph.create_named_value("target", DataType::Int64, static_shape([2]));
        let output = graph.create_named_value("output", dtype, static_shape([3, 2]));
        graph.add_input(input);
        graph.add_input(target);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(input), Some(target)],
            vec![output],
        ));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(provider.clone())
            .build()?;
        if session.graph().nodes.len() != 1
            || !session
                .graph()
                .nodes
                .values()
                .all(|node| node.op_type == "NativePluginFused")
        {
            return Err(format!("expected one strict browser {dtype:?} Expand partition").into());
        }
        let input = Tensor::from_raw(dtype, vec![1, 2], bytes)?;
        let target = Tensor::from_i64(&[2], &[3, 2])?;
        let output = &session.run(&[("input", &input), ("target", &target)])?[0];
        if output.dtype != dtype || output.shape != [3, 2] || output.as_bytes() != bytes.repeat(3) {
            return Err(format!("strict browser {dtype:?} Expand changed element bits").into());
        }
    }
    println!("PASS strict browser fixed-width Expand preserves element bits");
    Ok(())
}

fn run_word_concat(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let dtype = DataType::Float16;
    let a = graph.create_named_value("a", dtype, static_shape([2, 3]));
    let b = graph.create_named_value("b", dtype, static_shape([2, 1]));
    let c = graph.create_named_value("c", dtype, static_shape([2, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 6]));
    for input in [a, b, c] {
        graph.add_input(input);
    }
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(a), Some(b), Some(c)],
        vec![y],
    );
    node.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    if session.graph().nodes.len() != 1
        || !session
            .graph()
            .nodes
            .values()
            .all(|node| node.op_type == "NativePluginFused")
    {
        return Err("expected one strict browser FP16 Concat partition".into());
    }
    let encode = |values: &[u16]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let a = Tensor::from_raw(
        dtype,
        vec![2, 3],
        &encode(&[0x8000, 0x7d01, 0x0001, 0xfc00, 0x3555, 0x7e02]),
    )?;
    let b = Tensor::from_raw(dtype, vec![2, 1], &encode(&[0x3c00, 0xbc00]))?;
    let c = Tensor::from_raw(dtype, vec![2, 2], &encode(&[0, 0xffff, 0x7c00, 0x8001]))?;
    let output = &session.run(&[("a", &a), ("b", &b), ("c", &c)])?[0];
    if output.dtype != dtype
        || output.shape != [2, 6]
        || output.as_bytes()
            != encode(&[
                0x8000, 0x7d01, 0x0001, 0x3c00, 0, 0xffff, 0xfc00, 0x3555, 0x7e02, 0xbc00, 0x7c00,
                0x8001,
            ])
    {
        return Err("strict browser FP16 Concat changed element bits or order".into());
    }
    println!("PASS strict browser fixed-width Concat preserves element bits");
    Ok(())
}

fn run_fp16_matmul(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let dtype = DataType::Float16;
    let a = graph.create_named_value("a", dtype, static_shape([2, 3]));
    let b = graph.create_named_value("b", dtype, static_shape([3, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 2]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    if session.graph().nodes.len() != 1
        || !session
            .graph()
            .nodes
            .values()
            .all(|node| node.op_type == "NativePluginFused")
    {
        return Err("expected one strict browser FP16 MatMul partition".into());
    }
    let encode = |values: &[u16]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let a = Tensor::from_raw(
        dtype,
        vec![2, 3],
        &encode(&[0x3c00, 0x4000, 0x4200, 0xbc00, 0, 0x4000]),
    )?;
    let b = Tensor::from_raw(
        dtype,
        vec![3, 2],
        &encode(&[0x3c00, 0xbc00, 0x4000, 0, 0x4200, 0x3c00]),
    )?;
    let output = &session.run(&[("a", &a), ("b", &b)])?[0];
    if output.dtype != dtype
        || output.shape != [2, 2]
        || output.as_bytes() != encode(&[0x4b00, 0x4000, 0x4500, 0x4200])
    {
        return Err("strict browser FP16 MatMul produced incorrect output".into());
    }
    println!("PASS strict browser FP16 MatMul");
    Ok(())
}

fn run_packed_log_softmax(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 13);
    let dtype = DataType::Float16;
    let x = graph.create_named_value("x", dtype, static_shape([2, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "LogSoftmax", vec![Some(x)], vec![y]));
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    let bytes: Vec<_> = [0u16, 0xcc40, 0xfc00, 0xfc00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let input = Tensor::from_raw(dtype, vec![2, 2], &bytes)?;
    let outputs = session.run(&[("x", &input)])?;
    let words: Vec<_> = outputs[0]
        .as_bytes()
        .chunks_exact(2)
        .map(|word| u16::from_le_bytes([word[0], word[1]]))
        .collect();
    if outputs[0].dtype != dtype
        || outputs[0].shape != [2, 2]
        || !matches!(&words[..], [0x8001, 0xcc40, left, right]
            if left & 0x7fff > 0x7c00 && right & 0x7fff > 0x7c00)
    {
        return Err(format!("strict browser FP16 LogSoftmax returned {words:#06x?}").into());
    }
    println!("PASS strict browser FP16 LogSoftmax for a tiny tail and an invalid row");
    Ok(())
}

fn run_packed_rms_normalization(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 23);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([1, 3]));
    let scale = graph.create_named_value("scale", DataType::BFloat16, static_shape([3]));
    let y = graph.create_named_value("y", DataType::BFloat16, static_shape([1, 3]));
    graph.add_input(x);
    graph.add_input(scale);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![y],
    );
    node.attributes
        .insert("epsilon".into(), Attribute::Float(0.));
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    let encode = |words: [u16; 3]| {
        words
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let x = Tensor::from_raw(
        DataType::Float16,
        vec![1, 3],
        &encode([0x3c00, 0xbc00, 0x3c00]),
    )?;
    let scale = Tensor::from_raw(
        DataType::BFloat16,
        vec![3],
        &encode([0x3f00, 0x4000, 0x4080]),
    )?;
    let outputs = session.run(&[("x", &x), ("scale", &scale)])?;
    if outputs[0].dtype != DataType::BFloat16
        || outputs[0].shape != [1, 3]
        || outputs[0].as_bytes() != encode([0x3f00, 0xc000, 0x4080])
    {
        return Err("strict browser RMSNormalization failed mixed input and scale dtypes".into());
    }
    println!("PASS strict browser RMSNormalization with FP16 input and BF16 scale");
    Ok(())
}

fn run_image_decoder(
    provider: Arc<PluginExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 20);
    let bytes = graph.intern_symbol("encoded_bytes");
    let height = graph.intern_symbol("height");
    let width = graph.intern_symbol("width");
    let input = graph.create_named_value("encoded", DataType::Uint8, vec![Dim::Symbolic(bytes)]);
    let output = graph.create_named_value(
        "pixels",
        DataType::Uint8,
        vec![Dim::Symbolic(height), Dim::Symbolic(width), 3.into()],
    );
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "ImageDecoder",
        vec![Some(input)],
        vec![output],
    ));
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider)
        .build()?;
    let fixtures: [(&[u8], [u8; 6]); 2] = [
        (
            b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00",
            [255, 0, 0, 0, 255, 0],
        ),
        (
            include_bytes!("../fixtures/color-cmyk.jp2"),
            [255, 255, 255, 0, 174, 239],
        ),
    ];
    for (image, expected) in fixtures {
        let encoded = Tensor::from_raw(DataType::Uint8, vec![image.len()], image)?;
        let output = &session.run(&[("encoded", &encoded)])?[0];
        if output.shape != [1, 2, 3] || output.as_bytes() != expected {
            return Err("incorrect browser ImageDecoder dimensions or RGB pixels".into());
        }
    }
    println!("PASS strict browser Session ImageDecoder for PPM and CMYK JPEG 2000");
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    if std::fs::exists("/run-decoder")? {
        return decoder_smoke::run();
    }
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_input(y);
    graph.add_output(z);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(y)], vec![z]));
    // SAFETY: this browser module has no pthreads and this call configures the
    // process before creating any provider.
    unsafe {
        std::env::set_var(
            "NXRT_ML_DRIFT_BACKEND_LIBRARY",
            "/plugins/nxrt_drift_browser_backend.wasm",
        );
    }
    eprintln!("Session probe: loading provider");
    let provider = PluginExecutionProvider::new(
        PathBuf::from("/plugins/onnx_runtime_ep_drift_plugin.wasm"),
        Some("ml_drift:webgpu".into()),
        "webgpu",
        "webgpu",
        Arc::new(CpuExecutionProvider::new()?),
    )?
    .without_cpu_fallback();
    let provider = Arc::new(provider);
    eprintln!("Session probe: building");
    let mut session = InferenceSession::builder()
        .option("optimization", "basic")
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(provider.clone())
        .build()?;
    let compiled: Vec<_> = session
        .graph()
        .nodes
        .values()
        .map(|node| node.op_type.as_str())
        .collect();
    if compiled != ["NativePluginFused"] {
        return Err(format!("expected a single Drift partition, got {compiled:?}").into());
    }
    let x = Tensor::from_f32(&[4], &[1.0, 2.5, -3.0, 4.0])?;
    let y = Tensor::from_f32(&[4], &[5.0, -2.5, 7.0, 9.0])?;
    eprintln!("Session probe: running");
    let result = session.run(&[("x", &x), ("y", &y)])?;
    let values = result[0].to_vec_f32();
    if values != [6.0, 0.0, 4.0, 13.0] {
        return Err(format!("incorrect strict WebGPU output {values:?}").into());
    }
    println!("PASS strict nxrt Session WebGPU Add with one Drift partition, CPU fallback disabled");
    run_qmoe(provider.clone())?;
    run_grouped_matmul(provider.clone())?;
    run_sum_to_shape(provider.clone())?;
    run_onnax_attention_dv(provider.clone())?;
    run_packed_top_k(provider.clone())?;
    run_packed_trilu(provider.clone())?;
    run_packed_binary(provider.clone())?;
    run_packed_mean(provider.clone())?;
    run_packed_sqrt(provider.clone())?;
    run_word_fill(provider.clone())?;
    run_word_expand(provider.clone())?;
    run_word_concat(provider.clone())?;
    run_fp16_matmul(provider.clone())?;
    run_packed_log_softmax(provider.clone())?;
    run_packed_rms_normalization(provider.clone())?;
    run_image_decoder(provider)
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn nxrt_browser_session_smoke() -> i32 {
    match run() {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("Browser nxrt Session failed: {error}");
            1
        }
    }
}
