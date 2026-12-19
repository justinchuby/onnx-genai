use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use nxrt_session::{InferenceSession, Tensor};

#[derive(Clone, Copy, Debug)]
enum Storage {
    Int4,
    Uint4,
    Unpack,
}

fn initializer(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    dims: &[usize],
    bytes: Vec<u8>,
) -> ValueId {
    let id = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
    graph.set_initializer(
        id,
        WeightRef::Inline(TensorData::from_raw(dtype, dims.to_vec(), bytes).into()),
    );
    id
}

fn pack(codes: &[u8]) -> Vec<u8> {
    codes
        .chunks(2)
        .map(|p| p[0] | p.get(1).copied().unwrap_or(0) << 4)
        .collect()
}

fn graph(
    storage: Storage,
    transposed: bool,
    zp: bool,
    expose_dq: bool,
    m: usize,
    k: usize,
    n: usize,
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let block = 16;
    let blocks = k.div_ceil(block);
    let (shape, scales, axis) = if transposed {
        ([n, k], [n, blocks], -1)
    } else {
        ([k, n], [blocks, n], -2)
    };
    let x = g.create_named_value("A", DataType::Float32, static_shape([m, k]));
    g.add_input(x);
    let dtype = match storage {
        Storage::Int4 => DataType::Int4,
        Storage::Uint4 => DataType::Uint4,
        Storage::Unpack => DataType::Uint8,
    };
    let q = |i| ((i * 13 + i / 7) % 16) as u8;
    let weight = if matches!(storage, Storage::Unpack) {
        let packed_shape = if transposed {
            [n, k.div_ceil(2)]
        } else {
            [k.div_ceil(2), n]
        };
        let mut bytes = vec![0; n * k.div_ceil(2)];
        for i in 0..n {
            for d in 0..k {
                let (index, code) = if transposed {
                    (i * k.div_ceil(2) + d / 2, q(i * k + d))
                } else {
                    (d / 2 * n + i, q(d * n + i))
                };
                bytes[index] |= code << (d % 2 * 4);
            }
        }
        let packed = initializer(&mut g, "packed", dtype, &packed_shape, bytes);
        let count = initializer(
            &mut g,
            "count",
            DataType::Int64,
            &[],
            (k as i64).to_le_bytes().to_vec(),
        );
        let codes = g.create_named_value("codes", dtype, static_shape(shape));
        let mut unpack = Node::new(
            NodeId(0),
            "Unpack",
            vec![Some(packed), Some(count)],
            vec![codes],
        );
        unpack
            .attributes
            .insert("axis".into(), Attribute::Int(axis));
        unpack.attributes.insert("bits".into(), Attribute::Int(4));
        g.insert_node(unpack);
        codes
    } else {
        initializer(
            &mut g,
            "weight",
            dtype,
            &shape,
            pack(&(0..n * k).map(q).collect::<Vec<_>>()),
        )
    };
    let scale_count = n * blocks;
    let scale_bytes = (0..scale_count)
        .flat_map(|i| (0.00813f32 + (i % 23) as f32 * 0.00019).to_le_bytes())
        .collect();
    let scale = initializer(&mut g, "scale", DataType::Float32, &scales, scale_bytes);
    let zero_point = zp.then(|| {
        let values = (0..scale_count).map(|i| q(i + 11)).collect::<Vec<_>>();
        let bytes = if matches!(storage, Storage::Unpack) {
            values
        } else {
            pack(&values)
        };
        initializer(&mut g, "zp", dtype, &scales, bytes)
    });
    let decoded = g.create_named_value("decoded", DataType::Float32, static_shape(shape));
    let mut dq = Node::new(
        NodeId(0),
        "DequantizeLinear",
        vec![Some(weight), Some(scale), zero_point],
        vec![decoded],
    );
    dq.attributes.insert("axis".into(), Attribute::Int(axis));
    dq.attributes
        .insert("block_size".into(), Attribute::Int(block as i64));
    g.insert_node(dq);
    let rhs = if transposed {
        let rhs = g.create_named_value("rhs", DataType::Float32, static_shape([k, n]));
        g.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(decoded)],
            vec![rhs],
        ));
        rhs
    } else {
        decoded
    };
    let y = g.create_named_value("Y", DataType::Float32, static_shape([m, n]));
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(rhs)],
        vec![y],
    ));
    g.add_output(y);
    if expose_dq {
        g.add_output(decoded);
    }
    g
}

fn assert_selection(session: &InferenceSession, fused: bool) {
    let graph = session.graph();
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "MatMulNBits")
            .count(),
        usize::from(fused)
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "DequantizeLinear")
            .count(),
        usize::from(!fused)
    );
}

fn parity(build: impl Fn(Graph) -> InferenceSession, m: usize) {
    let (k, n) = (35, 7); // Odd strides and three blocks exercise both nibble padding rules.
    let a: Vec<_> = (0..m * k)
        .map(|i| ((i * 17 % 31) as f32 - 15.0) / 7.0)
        .collect();
    let a = Tensor::from_f32(&[m, k], &a).unwrap();
    for storage in [Storage::Int4, Storage::Uint4, Storage::Unpack] {
        for transposed in [false, true] {
            for zp in [false, true] {
                let mut reference = build(graph(storage, transposed, zp, true, m, k, n));
                assert_selection(&reference, false);
                let mut fused = build(graph(storage, transposed, zp, false, m, k, n));
                assert_selection(&fused, true);
                let expected = reference.run(&[("A", &a)]).unwrap();
                let actual = fused.run(&[("A", &a)]).unwrap();
                let expected = expected[0].to_vec_f32();
                let actual = actual[0].to_vec_f32();
                assert_eq!(actual.len(), m * n);
                for (idx, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() <= 2e-6 * b.abs().max(1.0),
                        "{storage:?} transposed={transposed} zp={zp} output[{idx}]: {a} versus {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn packed_rhs_matches_native_cpu() {
    let build = |g| InferenceSession::from_graph(g).unwrap();
    parity(build, 1);
    parity(build, 3);
    gguf_parity(build, 3);
}

fn gguf_parity(build: impl Fn(Graph) -> InferenceSession, m: usize) {
    use nxrt_ir::dequantize_packed::Format;
    let make = |expose, format: Format, expose_packed| {
        let (width, bytes) = format.block();
        let k = 2 * width;
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 29);
        let a = g.create_named_value("A", DataType::Float32, static_shape([m, k]));
        g.add_input(a);
        let mut encoded = Vec::new();
        for b in 0..10 {
            encoded.extend((0..bytes).map(|i| ((i * 13 + b * 17 + 97) % 119) as u8));
        }
        let data = initializer(&mut g, "packed", DataType::Uint8, &[encoded.len()], encoded);
        let w = g.create_named_value("decoded", DataType::Float32, static_shape([5, k]));
        let rhs = g.create_named_value("rhs", DataType::Float32, static_shape([k, 5]));
        let y = g.create_named_value("Y", DataType::Float32, static_shape([m, 5]));
        let mut dq = Node::new(NodeId(0), "DequantizePacked", vec![Some(data)], vec![w]);
        dq.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        dq.attributes
            .insert("shape".into(), Attribute::Ints(vec![5, k as i64]));
        g.insert_node(dq);
        g.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(w)], vec![rhs]));
        let rhs = if format == Format::Q4K {
            let cast_rhs = g.create_value(DataType::Float32, static_shape([k, 5]));
            let mut cast = Node::new(NodeId(0), "Cast", vec![Some(rhs)], vec![cast_rhs]);
            cast.attributes.insert("to".into(), Attribute::Int(1));
            g.insert_node(cast);
            cast_rhs
        } else {
            rhs
        };
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(rhs)],
            vec![y],
        ));
        g.add_output(y);
        if expose {
            g.add_output(w);
        }
        if expose_packed {
            g.add_output(data);
        }
        g
    };
    for &format in Format::ALL {
        let k = 2 * format.block().0;
        let mut baseline = build(make(true, format, false));
        let mut fused = build(make(false, format, false));
        assert!(
            baseline
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == "DequantizePacked")
        );
        assert_eq!(fused.graph().num_nodes(), 1, "{format:?}");
        assert!(
            fused
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == "BlockQuantizedMatMul")
        );
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) / 7.0)
            .collect();
        let a = Tensor::from_f32(&[m, k], &a).unwrap();
        let actual = fused.run(&[("A", &a)]).unwrap()[0].to_vec_f32();
        let reference = baseline.run(&[("A", &a)]).unwrap()[0].to_vec_f32();
        assert_eq!(actual.len(), m * 5);
        let scale = reference
            .iter()
            .filter(|b| b.is_finite())
            .map(|b| b.abs())
            .fold(1.0f32, f32::max);
        for (a, b) in actual.into_iter().zip(reference) {
            assert!(
                a == b || a.is_nan() && b.is_nan() || (a - b).abs() <= 4e-6 * scale,
                "{format:?}: {a} vs {b}"
            );
        }
        if format == Format::Q8_0 {
            let mut unfused = build(make(false, format, true));
            assert!(
                unfused
                    .graph()
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "DequantizePacked")
            );
            assert_eq!(unfused.run(&[("A", &a)]).unwrap()[0].shape, &[m, 5]);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and NVRTC"]
fn packed_rhs_matches_native_cuda() {
    use nxrt_ep_cuda::CudaExecutionProvider;
    use std::{path::Path, sync::Arc};
    let ep = Arc::new(CudaExecutionProvider::initialized(0).expect("initialize CUDA device 0"));
    let build = |g| {
        let session = InferenceSession::from_graph_with_provider(
            g,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            ep.clone(),
            None,
        )
        .unwrap();
        assert!(
            session.execution_provider_fallback_report().is_none(),
            "{:?}",
            session.execution_provider_fallback_report()
        );
        session
    };
    parity(build, 1);
    gguf_parity(build, 1);
    let m = 3;
    let mut prefill = build(graph(Storage::Uint4, false, true, false, m, 35, 7));
    assert_selection(&prefill, false);
    assert_eq!(
        prefill
            .run(&[("A", &Tensor::from_f32(&[m, 35], &[1.0; 105]).unwrap())])
            .unwrap()[0]
            .shape,
        &[m, 7]
    );
}

#[cfg(feature = "cuda")]
fn add_symbolic_q8_projection_bias(graph: &mut Graph, activation: ValueId) -> ValueId {
    use nxrt_ir::{Dim, ModelFunctionKey, dequantize_packed::Format};
    use std::sync::Arc;

    graph.set_opset_import("pkg.gguf", 1);
    let func = nxrt_ir::gguf_functions::packed_mul_mat(Format::Q8_0, 5, 32).unwrap();
    graph.model_functions.insert(
        ModelFunctionKey::from_function(&func),
        nxrt_loader::build_model_function(&func, Some(10), Arc::from([])).unwrap(),
    );
    let weights = (1..=5)
        .flat_map(|column| [0x00, 0x3c].into_iter().chain([column; 32]))
        .collect();
    let w = initializer(graph, "w", DataType::Uint8, &[5 * 34], weights);
    let bias = initializer(
        graph,
        "b",
        DataType::Float32,
        &[5],
        (0..5)
            .flat_map(|i| (i as f32 - 2.0).to_le_bytes())
            .collect(),
    );
    let mut shape = graph.value(activation).shape().to_vec();
    *shape.last_mut().unwrap() = Dim::Static(5);
    let projection = graph.create_value(DataType::Float32, shape.clone());
    let mut mulmat = Node::new(
        NodeId(0),
        &func.name,
        vec![Some(activation), Some(w)],
        vec![projection],
    );
    mulmat.set_domain(&func.domain);
    mulmat.overload = func.overload.clone();
    graph.insert_node(mulmat);
    let y = graph.create_named_value("y", DataType::Float32, shape);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(projection), Some(bias)],
        vec![y],
    ));
    graph.add_output(y);
    y
}

#[cfg(feature = "cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device and NVRTC"
)]
#[test]
fn cuda_packed_bias_respects_selected_executor_function_legalization() {
    use nxrt_ir::{Dim, ModelFunctionKey};
    use nxrt_loader::proto::onnx;
    use std::{path::Path, sync::Arc};

    let ep = Arc::new(
        nxrt_ep_cuda::CudaExecutionProvider::initialized(0).expect("initialize CUDA device 0"),
    );
    let mut reference = Vec::new();
    for local_producer in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let rows = graph.intern_symbol("rows");
        let x_shape = vec![rows.into(), Dim::Static(32)];
        let x = graph.create_named_value("x", DataType::Float32, x_shape.clone());
        graph.add_input(x);
        let activation = if local_producer {
            let relu = graph.create_value(DataType::Float32, x_shape);
            let wrapper = onnx::FunctionProto {
                name: "LocalRelu".into(),
                domain: "test.local".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                node: vec![onnx::NodeProto {
                    op_type: "Relu".into(),
                    input: vec!["x".into()],
                    output: vec!["y".into()],
                    ..Default::default()
                }],
                opset_import: vec![onnx::OperatorSetIdProto {
                    domain: String::new(),
                    version: 29,
                }],
                ..Default::default()
            };
            graph.set_opset_import(&wrapper.domain, 1);
            let mut producer = Node::new(NodeId(0), &wrapper.name, vec![Some(x)], vec![relu]);
            producer.set_domain(&wrapper.domain);
            graph.model_functions.insert(
                ModelFunctionKey::from_function(&wrapper),
                nxrt_loader::build_model_function(&wrapper, Some(10), Arc::from([])).unwrap(),
            );
            graph.insert_node(producer);
            relu
        } else {
            x
        };
        add_symbolic_q8_projection_bias(&mut graph, activation);

        let mut session = InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            ep.clone(),
            None,
        )
        .unwrap();
        assert!(session.execution_provider_fallback_report().is_none());
        let compiled = session.graph();
        assert_eq!(
            compiled
                .nodes()
                .values()
                .any(|node| node.is_default_domain() && node.op_type == "Relu"),
            local_producer
        );
        assert!(
            !compiled
                .nodes()
                .values()
                .any(|node| node.op_type == "LocalRelu")
        );
        assert_eq!(
            compiled
                .nodes()
                .values()
                .any(|node| node.op_type == "PackedProjectionBias"),
            !local_producer
        );
        assert_eq!(
            compiled.nodes().values().any(|node| node.op_type == "Add"),
            local_producer
        );
        for (index, m) in [1, 11].into_iter().enumerate() {
            let values: Vec<_> = (0..m * 32)
                .map(|i| {
                    let v = (i % 7) as f32 - 3.0;
                    if local_producer { v } else { v.max(0.0) }
                })
                .collect();
            let input = Tensor::from_f32(&[m, 32], &values).unwrap();
            let actual = session.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
            let expected: Vec<_> = values
                .chunks_exact(32)
                .flat_map(|row| {
                    let sum: f32 = row.iter().map(|x| x.max(0.0)).sum();
                    (0..5).map(move |i| sum * (i as f32 + 1.0) + (i as f32 - 2.0))
                })
                .collect();
            assert_eq!(actual, expected);
            if local_producer {
                assert_eq!(actual, reference[index]);
            } else {
                reference.push(actual);
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device and NVRTC"
)]
#[test]
fn cuda_packed_bias_does_not_seal_a_capacity_append_producer() {
    use nxrt_ir::Dim;
    use std::{path::Path, sync::Arc};

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut input = |name, shape| {
        let value = graph.create_named_value(name, DataType::Float32, static_shape(shape));
        graph.add_input(value);
        value
    };
    let mask = input("attention_mask", [1, 1, 1, 3]);
    let past_key = input("past_key", [1, 1, 1, 2]);
    let current_key = input("current_key", [1, 1, 1, 1]);
    let query = input("query", [1, 1, 1, 1]);
    let past_value = input("past_value", [1, 1, 3, 32]);
    let current_value = input("current_value", [1, 1, 1, 32]);
    let position_ids =
        graph.create_named_value("position_ids", DataType::Int64, static_shape([1, 1]));
    graph.add_input(position_ids);
    let capacity = graph.intern_symbol("capacity");
    let rows = graph.intern_symbol("rows");
    graph.value_mut(past_value).set_shape(vec![
        Dim::Static(1),
        Dim::Static(1),
        capacity.into(),
        Dim::Static(32),
    ]);
    let present_value = graph.create_named_value(
        "present_value",
        DataType::Float32,
        vec![Dim::Static(1), Dim::Static(1), rows.into(), Dim::Static(32)],
    );
    let mut concat_v = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past_value), Some(current_value)],
        vec![present_value],
    );
    concat_v.attributes.insert("axis".into(), Attribute::Int(2));
    let concat_v = graph.insert_node(concat_v);
    graph.add_output(present_value);

    let score_shape = static_shape([1, 1, 1, 3]);
    let present_key =
        graph.create_named_value("present_key", DataType::Float32, score_shape.clone());
    let mut concat_k = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past_key), Some(current_key)],
        vec![present_key],
    );
    concat_k.attributes.insert("axis".into(), Attribute::Int(3));
    graph.insert_node(concat_k);
    graph.add_output(present_key);
    let score = graph.create_value(DataType::Float32, score_shape.clone());
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(query), Some(present_key)],
        vec![score],
    ));
    let masked = graph.create_value(DataType::Float32, score_shape.clone());
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(score), Some(mask)],
        vec![masked],
    ));
    let prob = graph.create_value(DataType::Float32, score_shape);
    let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(masked)], vec![prob]);
    softmax.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(softmax);
    let attention =
        graph.create_named_value("attention", DataType::Float32, static_shape([1, 1, 1, 32]));
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(prob), Some(present_value)],
        vec![attention],
    ));
    graph.add_output(attention);
    let projected_value = add_symbolic_q8_projection_bias(&mut graph, present_value);

    let ep = Arc::new(
        nxrt_ep_cuda::CudaExecutionProvider::initialized(0).expect("initialize CUDA device 0"),
    );
    let mut session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        ep,
        None,
    )
    .expect("select a CUDA graph with both value-cache consumers");
    assert!(session.execution_provider_fallback_report().is_none());
    let compiled = session.graph();
    let append = compiled.node(concat_v);
    assert_eq!(append.op_type, "KvCacheCapacityAppend");
    assert_eq!(append.outputs(), [Some(present_value)]);
    assert!(
        compiled
            .consumers(present_value)
            .iter()
            .any(|&id| compiled.node(id).op_type == "MatMul")
    );
    let separate_add = compiled.node(compiled.value(projected_value).producer().unwrap());
    assert_eq!(separate_add.op_type, "Add");
    let projection = separate_add.inputs()[0].unwrap();
    let producer = compiled.node(compiled.value(projection).producer().unwrap());
    assert_eq!(producer.inputs()[0], Some(present_value));
    assert!(
        !compiled
            .nodes()
            .values()
            .any(|node| node.op_type == "PackedProjectionBias")
    );

    let backing_shape = vec![1, 1, 3, 32];
    let mut backing = session
        .allocate_device_binding(
            "past_value",
            Some("present_value"),
            DataType::Float32,
            backing_shape.clone(),
            backing_shape,
        )
        .unwrap();
    let initial: Vec<_> = [1.0f32, 2.0, -99.0]
        .into_iter()
        .flat_map(|x| [x; 32].into_iter().flat_map(f32::to_le_bytes))
        .collect();
    backing.write_bytes(0, &initial).unwrap();
    let mut bindings = [backing];
    let outputs = session
        .run_with_device_bindings(
            &[
                (
                    "attention_mask",
                    &Tensor::from_f32(&[1, 1, 1, 3], &[0., f32::NEG_INFINITY, f32::NEG_INFINITY])
                        .unwrap(),
                ),
                (
                    "past_key",
                    &Tensor::from_f32(&[1, 1, 1, 2], &[0.; 2]).unwrap(),
                ),
                (
                    "current_key",
                    &Tensor::from_f32(&[1, 1, 1, 1], &[0.]).unwrap(),
                ),
                ("query", &Tensor::from_f32(&[1, 1, 1, 1], &[1.]).unwrap()),
                (
                    "current_value",
                    &Tensor::from_f32(&[1, 1, 1, 32], &[3.; 32]).unwrap(),
                ),
                ("position_ids", &Tensor::from_i64(&[1, 1], &[2]).unwrap()),
            ],
            &mut bindings,
        )
        .expect("execute both consumers of the in-place CUDA cache append");
    assert!(outputs[0].is_none());
    let attention = outputs[2].as_ref().unwrap().to_vec_f32();
    assert_eq!(attention.len(), 32);
    assert_eq!(attention, [1.0; 32]);
    let expected_cache: Vec<_> = [1.0f32, 2.0, 3.0]
        .into_iter()
        .flat_map(|x| [x; 32].into_iter().flat_map(f32::to_le_bytes))
        .collect();
    assert_eq!(bindings[0].read_bytes().unwrap(), expected_cache);
    let expected: Vec<_> = (1..=3)
        .flat_map(|row| (1..=5).map(move |col| (32 * row * col + col - 3) as f32))
        .collect();
    assert_eq!(outputs[3].as_ref().unwrap().to_vec_f32(), expected);
}
