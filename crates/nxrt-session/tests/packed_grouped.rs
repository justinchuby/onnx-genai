use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, dequantize_packed::Format,
    static_shape,
};
use nxrt_session::{InferenceSession, Tensor};

#[derive(Clone, Copy)]
struct Dims {
    groups: usize,
    n: usize,
    k_blocks: usize,
    m: usize,
    selections: usize,
    index_dtype: DataType,
}

const SMALL: Dims = Dims {
    groups: 3,
    n: 2,
    k_blocks: 2,
    m: 2,
    selections: 2,
    index_dtype: DataType::Int64,
};

fn graph(format: Format, expose_decoded: bool) -> Graph {
    graph_with(format, expose_decoded, SMALL)
}

fn graph_with(format: Format, expose_decoded: bool, dims: Dims) -> Graph {
    let (width, bytes) = format.block();
    let Dims {
        groups,
        n,
        k_blocks,
        m,
        selections,
        index_dtype,
    } = dims;
    let k = k_blocks * width;
    let blocks = groups * n * k / width;
    let mut encoded = Vec::with_capacity(blocks * bytes);
    for block in 0..blocks {
        encoded.extend((0..bytes).map(|i| ((i * 13 + block * 17 + 97) % 119) as u8));
    }

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let activation = graph.create_named_value("A", DataType::Float32, static_shape([m, k]));
    let indices = graph.create_named_value("I", index_dtype, static_shape([m, selections]));
    graph.add_input(activation);
    graph.add_input(indices);
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([encoded.len()]));
    graph.set_initializer(
        packed,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Uint8, vec![encoded.len()], encoded).into(),
        ),
    );
    let decoded =
        graph.create_named_value("decoded", DataType::Float32, static_shape([groups, n, k]));
    let mut dequantize = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(packed)],
        vec![decoded],
    );
    dequantize.attributes.insert(
        "format".into(),
        Attribute::String(format.name().as_bytes().to_vec()),
    );
    dequantize.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![groups as i64, n as i64, k as i64]),
    );
    graph.insert_node(dequantize);
    let output = graph.create_named_value("Y", DataType::Float32, static_shape([m, selections, n]));
    let mut grouped = Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(activation), Some(decoded), Some(indices)],
        vec![output],
    );
    grouped
        .attributes
        .insert("transB".into(), Attribute::Int(1));
    graph.insert_node(grouped);
    graph.add_output(output);
    if expose_decoded {
        graph.add_output(decoded);
    }
    graph
}

fn compare(build: impl Fn(Graph) -> InferenceSession) {
    for &format in Format::ALL {
        let k = 2 * format.block().0;
        let activation: Vec<_> = (0..2 * k)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) / 7.0)
            .collect();
        let activation = Tensor::from_f32(&[2, k], &activation).unwrap();
        let indices = Tensor::from_i64(&[2, 2], &[1, 0, 0, 1]).unwrap();
        let mut reference = build(graph(format, true));
        let mut fused = build(graph(format, false));
        assert!(
            fused
                .graph()
                .nodes()
                .values()
                .any(|node| node.op_type == "PackedGroupedMatMul"),
            "{format:?}"
        );
        assert!(
            !fused
                .graph()
                .nodes()
                .values()
                .any(|node| matches!(node.op_type.as_str(), "DequantizePacked" | "GroupedMatMul")),
            "{format:?}"
        );
        let expected = reference
            .run(&[("A", &activation), ("I", &indices)])
            .unwrap()[0]
            .to_vec_f32();
        let actual = fused.run(&[("A", &activation), ("I", &indices)]).unwrap()[0].to_vec_f32();
        let scale = expected
            .iter()
            .filter(|value| value.is_finite())
            .map(|value| value.abs())
            .fold(1.0f32, f32::max);
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                actual == expected
                    || actual.is_nan() && expected.is_nan()
                    || (actual - expected).abs() <= 4e-6 * scale,
                "{format:?}: {actual} versus {expected}"
            );
        }
    }
}

#[test]
fn packed_grouped_cpu_parity_all_formats() {
    compare(|graph| InferenceSession::from_graph(graph).unwrap());
}

#[test]
fn packed_grouped_keeps_shared_decode_as_fallback() {
    let session = InferenceSession::from_graph(graph(Format::Q8_0, true)).unwrap();
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == "DequantizePacked")
    );
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == "GroupedMatMul")
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and NVRTC"]
fn packed_grouped_cuda_parity_all_formats() {
    use nxrt_ep_cuda::CudaExecutionProvider;
    use std::{path::Path, sync::Arc};

    let provider =
        Arc::new(CudaExecutionProvider::initialized(0).expect("initialize CUDA device 0"));
    compare(|graph| {
        let session = InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            provider.clone(),
            None,
        )
        .unwrap();
        assert!(
            session.execution_provider_fallback_report().is_none(),
            "{:?}",
            session.execution_provider_fallback_report()
        );
        session
    });
}

#[cfg(feature = "cuda")]
fn cuda_session(graph: Graph) -> InferenceSession {
    use std::{path::Path, sync::Arc};
    let provider = Arc::new(
        nxrt_ep_cuda::CudaExecutionProvider::initialized(0).expect("initialize CUDA device 0"),
    );
    InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        provider,
        None,
    )
    .unwrap()
}

#[cfg(feature = "cuda")]
fn index_tensor(dtype: DataType, shape: &[usize], values: &[i64]) -> Tensor {
    if dtype == DataType::Int32 {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| (v as i32).to_ne_bytes())
            .collect();
        Tensor::from_raw(DataType::Int32, shape.to_vec(), &bytes).unwrap()
    } else {
        Tensor::from_i64(shape, values).unwrap()
    }
}

/// Decode-scale routed projection: several CTAs and warps per route, a
/// partial last column tile, multiple routes per token, and both index
/// dtypes, checked against the dequantize + GroupedMatMul reference.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and NVRTC"]
fn packed_grouped_cuda_routed_decode_shapes_match_reference() {
    for format in [Format::Q4K, Format::Q6K, Format::Q8_0, Format::Q4_0] {
        for index_dtype in [DataType::Int32, DataType::Int64] {
            for (m, n) in [(1usize, 37usize), (3, 129)] {
                let dims = Dims {
                    groups: 5,
                    n,
                    k_blocks: 3,
                    m,
                    selections: 2,
                    index_dtype,
                };
                let k = dims.k_blocks * format.block().0;
                let activation: Vec<_> = (0..m * k)
                    .map(|i| ((i * 7 % 13) as f32 - 6.0) / 7.0)
                    .collect();
                let activation = Tensor::from_f32(&[m, k], &activation).unwrap();
                let ids: Vec<i64> = (0..m * 2).map(|i| ((i * 3 + 1) % 5) as i64).collect();
                let indices = index_tensor(index_dtype, &[m, 2], &ids);
                let mut reference = cuda_session(graph_with(format, true, dims));
                let mut fused = cuda_session(graph_with(format, false, dims));
                assert!(
                    fused
                        .graph()
                        .nodes()
                        .values()
                        .any(|node| node.op_type == "PackedGroupedMatMul")
                );
                let expected = reference
                    .run(&[("A", &activation), ("I", &indices)])
                    .unwrap()[0]
                    .to_vec_f32();
                let actual =
                    fused.run(&[("A", &activation), ("I", &indices)]).unwrap()[0].to_vec_f32();
                assert_eq!(actual.len(), m * 2 * n);
                let scale = expected
                    .iter()
                    .filter(|value| value.is_finite())
                    .map(|value| value.abs())
                    .fold(1.0f32, f32::max);
                for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                    assert!(
                        actual == expected
                            || actual.is_nan() && expected.is_nan()
                            || (actual - expected).abs() <= 1e-5 * scale,
                        "{format:?} {index_dtype:?} m={m} n={n} [{i}]: {actual} versus {expected}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and NVRTC"]
fn packed_grouped_cuda_rejects_out_of_range_expert_ids() {
    let dims = Dims {
        groups: 3,
        n: 33,
        k_blocks: 1,
        m: 1,
        selections: 2,
        index_dtype: DataType::Int32,
    };
    let k = Format::Q4K.block().0;
    let activation = Tensor::from_f32(&[1, k], &vec![0.5; k]).unwrap();
    let mut fused = cuda_session(graph_with(Format::Q4K, false, dims));
    for bad in [3i64, -1] {
        let indices = index_tensor(DataType::Int32, &[1, 2], &[0, bad]);
        let error = fused
            .run(&[("A", &activation), ("I", &indices)])
            .err()
            .unwrap_or_else(|| panic!("expert id {bad} must be rejected"))
            .to_string();
        // Eager runs report the range synchronously; sync-deferred runs surface
        // this kernel's device latch bit (PACKED_GROUPED_CAPTURE_ERROR_ROUTE).
        assert!(
            error.contains("outside [0, 3)")
                || error.contains("device validation failed (flags=0x8000)"),
            "{error}"
        );
    }
}
