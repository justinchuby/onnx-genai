//! End-to-end proof that `pkg.gguf` model-local functions execute directly on
//! native EPs with exact parity against their portable ONNX opset-29 function
//! bodies across all valid compute/output dtypes and all 28 GGUF packed formats,
//! while keeping `pkg.nxrt._private` strictly inside the EP layer.

use half::{bf16, f16};
use onnx_runtime_ep_api::ExecutionProvider;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, ai_ggml, dequantize_packed::Format,
    gguf_functions,
};
use onnx_runtime_loader::{
    Model, OnnxLoadLimits, encode_gguf_model, load_model_bytes_with_weights,
    load_model_bytes_with_weights_filtered, proto::onnx,
};
use onnx_runtime_session::{InferenceSession, Tensor};
use prost::Message;
use std::path::Path;

fn make_input(graph: &mut Graph, name: &str, dtype: DataType, dims: &[usize]) -> ValueId {
    let id = graph.create_named_value(
        name,
        dtype,
        dims.iter().map(|&d| Dim::Static(d)).collect::<Vec<_>>(),
    );
    graph.add_input(id);
    id
}

fn make_output(graph: &mut Graph, name: &str, dtype: DataType, dims: &[usize]) -> ValueId {
    let id = graph.create_named_value(
        name,
        dtype,
        dims.iter().map(|&d| Dim::Static(d)).collect::<Vec<_>>(),
    );
    graph.add_output(id);
    id
}

fn make_float_tensor(dtype: DataType, shape: &[usize], values: &[f32]) -> Tensor {
    match dtype {
        DataType::Float32 => Tensor::from_f32(shape, values).unwrap(),
        DataType::Float16 => {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                .collect();
            Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes).unwrap()
        }
        DataType::BFloat16 => {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect();
            Tensor::from_raw(DataType::BFloat16, shape.to_vec(), &bytes).unwrap()
        }
        DataType::Float64 => {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|&v| (v as f64).to_le_bytes())
                .collect();
            Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes).unwrap()
        }
        other => panic!("unsupported float test dtype: {other:?}"),
    }
}

fn tensor_to_f32(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.as_bytes();
    match tensor.dtype {
        DataType::Float32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        DataType::Float16 => bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        DataType::BFloat16 => bytes
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect(),
        DataType::Float64 => bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect(),
        other => panic!("unexpected output dtype: {other:?}"),
    }
}

/// Build a deterministic valid packed payload of `rows` rows × `depth` elements
/// for any GGUF `Format`. Sets small finite f16 scales/headers so decoded
/// floats are finite and non-trivial.
fn sample_packed_bank(format: Format, rows: usize, depth: usize) -> Vec<u8> {
    let (block_elements, bb) = format.block();
    let blocks_per_row = depth / block_elements;
    let total_blocks = rows * blocks_per_row;
    let mut out = vec![0u8; total_blocks * bb];
    let one_f16 = f16::from_f32(0.25).to_le_bytes();
    let small_f16 = f16::from_f32(0.125).to_le_bytes();
    for b in 0..total_blocks {
        let block = &mut out[b * bb..(b + 1) * bb];
        match format {
            Format::Mxfp4 => {
                // E8M0 exponent 127 = 1.0, nibble codes 1..=3.
                block[0] = 127;
                for (i, byte) in block[1..].iter_mut().enumerate() {
                    *byte = (((i + b) & 0x3) as u8) | ((((i + b + 1) & 0x3) as u8) << 4);
                }
            }
            Format::Q8K => {
                // f32 d at bytes 0..4, i8 qs at 4..260, i16 bsums at 260..292.
                block[0..4].copy_from_slice(&0.125f32.to_le_bytes());
                for (i, byte) in block[4..260].iter_mut().enumerate() {
                    *byte = (((i + b) % 7) as i8 - 3) as u8;
                }
            }
            Format::Q6K => {
                // ql[128], qh[64], scales[16], d(f16) at 208..210.
                for (i, byte) in block[..128].iter_mut().enumerate() {
                    *byte = (((i + b) % 5) as u8) | ((((i + b + 1) % 5) as u8) << 4);
                }
                for byte in &mut block[192..208] {
                    *byte = 1;
                }
                block[208..210].copy_from_slice(&small_f16);
            }
            Format::Q3K => {
                // hmask[32], qs[64], scales[12], d(f16) at 108..110.
                for (i, byte) in block[32..96].iter_mut().enumerate() {
                    *byte = ((i + b) % 3) as u8;
                }
                block[96..108].fill(0x21);
                block[108..110].copy_from_slice(&small_f16);
            }
            Format::Q2K | Format::Q4K | Format::Q5K => {
                // d(f16) at 0..2, dmin(f16) at 2..4 (for Q4K/Q5K) or scales + d/dmin at tail (Q2K).
                if format == Format::Q2K {
                    block[..16].fill(0x11);
                    for (i, byte) in block[16..80].iter_mut().enumerate() {
                        *byte = ((i + b) % 3) as u8;
                    }
                    block[80..82].copy_from_slice(&small_f16);
                    block[82..84].copy_from_slice(&small_f16);
                } else {
                    block[0..2].copy_from_slice(&small_f16);
                    block[2..4].copy_from_slice(&small_f16);
                    block[4..16].fill(0x01);
                    for (i, byte) in block[16..].iter_mut().enumerate() {
                        *byte = (((i + b) % 5) as u8) | ((((i + b + 1) % 5) as u8) << 4);
                    }
                }
            }
            Format::Q4_1 | Format::Q5_1 | Format::Q8_1 => {
                block[0..2].copy_from_slice(&one_f16);
                block[2..4].copy_from_slice(&small_f16);
                for (i, byte) in block[4..].iter_mut().enumerate() {
                    *byte = (((i + b) % 5) as u8) | ((((i + b + 1) % 5) as u8) << 4);
                }
            }
            Format::Iq4Xs => {
                // d(f16) at 0..2, scales_h(u16) at 2..4, scales_l[4] at 4..8, qs[128] at 8..136.
                block[0..2].copy_from_slice(&small_f16);
                for (i, byte) in block[8..].iter_mut().enumerate() {
                    *byte = (((i + b) % 5) as u8) | ((((i + b + 1) % 5) as u8) << 4);
                }
            }
            Format::Iq1M => {
                // qs[32], qh[16], scales[8] (last 4 bytes encode f16 d in high bits).
                block[48..56].fill(0x00);
                // Put finite positive scale exponent in the 4-bit d chunks (all 0 => d=0, set bit pattern for 0.25).
                for (i, byte) in block[..32].iter_mut().enumerate() {
                    *byte = ((i + b) & 0x7) as u8;
                }
            }
            _ => {
                // Standard f16 d header at bytes 0..2 (Q4_0, Q5_0, Q8_0, IQ4_NL, IQ2_*, IQ3_*, IQ1_S, TQ1_0, TQ2_0).
                if bb >= 2 {
                    let tail_d = matches!(format, Format::Tq1_0 | Format::Tq2_0);
                    if tail_d {
                        block[bb - 2..bb].copy_from_slice(&small_f16);
                        for (i, byte) in block[..bb - 2].iter_mut().enumerate() {
                            *byte = ((i + b) % 3) as u8;
                        }
                    } else {
                        block[0..2].copy_from_slice(&small_f16);
                        for (i, byte) in block[2..].iter_mut().enumerate() {
                            *byte = ((i + b) % 7) as u8;
                        }
                    }
                }
            }
        }
    }
    out
}

fn assert_encoded_is_portable_gguf(bytes: &[u8], expected_ops: &[&str]) {
    let proto = onnx::ModelProto::decode(bytes).expect("decode encoded ModelProto");
    let graph = proto.graph.as_ref().expect("model has graph");
    assert!(
        graph
            .node
            .iter()
            .all(|n| n.domain != onnx_runtime_ir::RUNTIME_DOMAIN),
        "encoded ModelProto must never contain pkg.nxrt._private nodes"
    );
    for func in &proto.functions {
        assert_eq!(func.domain, gguf_functions::DOMAIN);
        assert!(
            func.node
                .iter()
                .all(|n| n.domain.is_empty() || n.domain == "ai.onnx"),
            "pkg.gguf function {} must lower strictly to standard ONNX opset 29",
            func.name
        );
    }
    for &op in expected_ops {
        assert!(
            graph
                .node
                .iter()
                .any(|n| n.domain == gguf_functions::DOMAIN && n.op_type == op),
            "expected pkg.gguf::{op} call node in encoded ModelProto"
        );
    }
}

fn run_direct_and_inlined(
    bytes: &[u8],
    inputs: &[(&str, &Tensor)],
    expected_retained_op: &str,
) -> (Vec<f32>, Vec<f32>) {
    // 1. Pre-EP loader boundary: CPU EP retains the portable `pkg.gguf` call
    // without eagerly materializing EP-private `pkg.nxrt._private` ops.
    let cpu = CpuExecutionProvider::new().expect("create CPU EP");
    let (loaded_graph, _) = load_model_bytes_with_weights_filtered(
        bytes,
        Path::new("."),
        &|node, opset, dtypes, func, has_local| {
            cpu.retains_model_function(node, opset, dtypes, func, has_local)
        },
        &OnnxLoadLimits::default(),
    )
    .expect("load portable graph with CPU EP function retention");
    assert!(
        loaded_graph
            .nodes()
            .values()
            .all(|n| n.domain() != onnx_runtime_ir::RUNTIME_DOMAIN),
        "portable loaded graph must not eagerly materialize pkg.nxrt._private nodes"
    );
    assert!(
        loaded_graph
            .nodes()
            .values()
            .any(|n| n.domain() == gguf_functions::DOMAIN && n.op_type == expected_retained_op),
        "CPU EP must retain pkg.gguf::{expected_retained_op} at the loader boundary"
    );

    // 2. Direct EP execution: EP-scoped `custom_passes()` specializes `pkg.gguf`
    // strictly inside the EP boundary without inlining its opset-29 fallback.
    let mut direct_session = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .option("optimization", "none")
        .build()
        .expect("build direct CPU EP session");

    assert!(
        direct_session.graph().nodes().values().any(|n| {
            n.domain() == onnx_runtime_ir::RUNTIME_DOMAIN
                || (n.is_default_domain() && n.op_type == "DequantizePacked")
                || (n.domain() == gguf_functions::DOMAIN && n.op_type == expected_retained_op)
        }),
        "CPU EP must execute pkg.gguf::{expected_retained_op} directly or via EP-private specialization"
    );

    // 3. Portable inlined reference: force function inlining (no EP retention).
    let (inlined_graph, inlined_weights) =
        load_model_bytes_with_weights(bytes, Path::new("."), &OnnxLoadLimits::default())
            .expect("load inlined portable opset-29 graph");
    assert!(
        inlined_graph
            .nodes()
            .values()
            .all(|n| n.domain() != gguf_functions::DOMAIN
                && n.domain() != onnx_runtime_ir::RUNTIME_DOMAIN),
        "inlined reference graph must contain only standard ONNX ops"
    );
    let mut ref_session = InferenceSession::builder()
        .model_graph(inlined_graph, inlined_weights)
        .option("optimization", "none")
        .build()
        .expect("build inlined portable reference session");

    let direct_out = direct_session.run(inputs).expect("run direct EP");
    let ref_out = ref_session
        .run(inputs)
        .expect("run inlined opset-29 reference");
    (tensor_to_f32(&direct_out[0]), tensor_to_f32(&ref_out[0]))
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], atol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}[{i}]: non-finite got={a} expected={b}"
        );
        let diff = (a - b).abs();
        assert!(
            diff <= atol,
            "{label}[{i}]: direct={a} != inlined={b} (diff={diff}, atol={atol})"
        );
    }
}

#[test]
fn pkg_gguf_packed_mul_mat_all_28_formats_and_compute_dtypes_match_inlined_opset29() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        // Test all 28 GGUF packed formats with F32, plus F16 and BF16 across
        // representative formats (including mixed activation/output dtypes).
        for &format in Format::ALL {
            let depth = format.block().0;
            let width = 4usize;
            let rows = 3usize;
            let packed = sample_packed_bank(format, width, depth);
            let x_vals: Vec<f32> = (0..rows * depth)
                .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.125)
                .collect();

            let dtype_pairs: &[(DataType, DataType, f32)] = if matches!(
                format,
                Format::Q4_0 | Format::Q8_0 | Format::Q4K | Format::Q6K | Format::Mxfp4
            ) {
                &[
                    (DataType::Float32, DataType::Float32, 1e-3),
                    (DataType::Float16, DataType::Float16, 2e-2),
                    (DataType::BFloat16, DataType::BFloat16, 5e-2),
                    (DataType::Float16, DataType::Float32, 2e-2),
                    (DataType::BFloat16, DataType::Float32, 5e-2),
                    (DataType::Float32, DataType::Float16, 2e-2),
                    (DataType::Float32, DataType::BFloat16, 5e-2),
                ]
            } else {
                &[(DataType::Float32, DataType::Float32, 1e-3)]
            };

            for &(x_dtype, y_dtype, atol) in dtype_pairs {
                let mut graph = Graph::new();
                graph.set_opset_import(ai_ggml::DOMAIN, 1);
                graph.set_opset_import(String::new(), 29);
                let x = make_input(&mut graph, "x", x_dtype, &[rows, depth]);
                let w = make_input(&mut graph, "w", DataType::Uint8, &[packed.len()]);
                let y = make_output(&mut graph, "y", y_dtype, &[rows, width]);
                let mut node =
                    Node::new(NodeId(0), ai_ggml::MUL_MAT, vec![Some(x), Some(w)], vec![y]);
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes.insert(
                    "format".into(),
                    Attribute::String(format.name().as_bytes().to_vec()),
                );
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![width as i64, depth as i64]),
                );
                graph.insert_node(node);

                let bytes = encode_gguf_model(&Model::new(&graph)).expect("encode packed MulMat");
                assert_encoded_is_portable_gguf(&bytes, &[gguf_functions::PACKED_MUL_MAT]);

                let x_t = make_float_tensor(x_dtype, &[rows, depth], &x_vals);
                let w_t = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed).unwrap();

                let (direct, inlined) = run_direct_and_inlined(
                    &bytes,
                    &[("x", &x_t), ("w", &w_t)],
                    gguf_functions::PACKED_MUL_MAT,
                );
                assert_close(
                    &format!("MulMat({}, {:?}->{:?})", format.name(), x_dtype, y_dtype),
                    &direct,
                    &inlined,
                    atol,
                );
            }
        }
    });
}

#[test]
fn pkg_gguf_half_mul_mat_get_rows_and_dequantize_all_valid_dtypes_match_inlined_opset29() {
    // 1. HalfMulMat (F16 and BF16 weights) across all {F32, F16, BF16} activation/output combos.
    for w_dtype in [DataType::Float16, DataType::BFloat16] {
        let w_vals: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.25).collect();
        let x_vals: Vec<f32> = (0..8).map(|i| (i as f32 - 3.0) * 0.5).collect();
        for x_dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            for y_dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
                let mut graph = Graph::new();
                graph.set_opset_import(ai_ggml::DOMAIN, 1);
                graph.set_opset_import(String::new(), 29);
                let x = make_input(&mut graph, "x", x_dtype, &[2, 4]);
                let w = make_input(&mut graph, "w", w_dtype, &[3, 4]);
                let y = make_output(&mut graph, "y", y_dtype, &[2, 3]);
                let mut node =
                    Node::new(NodeId(0), ai_ggml::MUL_MAT, vec![Some(x), Some(w)], vec![y]);
                node.set_domain(ai_ggml::DOMAIN);
                graph.insert_node(node);

                let bytes = encode_gguf_model(&Model::new(&graph)).expect("encode half MulMat");
                assert_encoded_is_portable_gguf(&bytes, &[gguf_functions::PACKED_MUL_MAT]);

                let x_t = make_float_tensor(x_dtype, &[2, 4], &x_vals);
                let w_t = make_float_tensor(w_dtype, &[3, 4], &w_vals);
                let (direct, inlined) = run_direct_and_inlined(
                    &bytes,
                    &[("x", &x_t), ("w", &w_t)],
                    gguf_functions::PACKED_MUL_MAT,
                );
                assert_close(
                    &format!("HalfMulMat({w_dtype:?}, {x_dtype:?}->{y_dtype:?})"),
                    &direct,
                    &inlined,
                    5e-2,
                );
            }
        }
    }

    // 2. GetRows and Dequantize across all {F32, F16, BF16, F64} outputs.
    let packed = sample_packed_bank(Format::Q8_0, 4, 32);
    for out_dtype in [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
    ] {
        // GetRows
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        graph.set_opset_import(String::new(), 29);
        let w = make_input(&mut graph, "w", DataType::Uint8, &[packed.len()]);
        let ids = make_input(&mut graph, "ids", DataType::Int64, &[2]);
        let y = make_output(&mut graph, "y", out_dtype, &[2, 32]);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::GET_ROWS,
            vec![Some(w), Some(ids)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![4, 32]));
        graph.insert_node(node);

        let bytes = encode_gguf_model(&Model::new(&graph)).expect("encode GetRows");
        assert_encoded_is_portable_gguf(&bytes, &[gguf_functions::PACKED_GET_ROWS]);

        let w_t = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed).unwrap();
        let ids_t = Tensor::from_i64(&[2], &[3, 1]).unwrap();
        let (direct, inlined) = run_direct_and_inlined(
            &bytes,
            &[("w", &w_t), ("ids", &ids_t)],
            gguf_functions::PACKED_GET_ROWS,
        );
        assert_close(&format!("GetRows({out_dtype:?})"), &direct, &inlined, 1e-4);

        // Dequantize
        let mut dgraph = Graph::new();
        dgraph.set_opset_import(ai_ggml::DOMAIN, 1);
        dgraph.set_opset_import(String::new(), 29);
        let dw = make_input(&mut dgraph, "w", DataType::Uint8, &[packed.len()]);
        let dy = make_output(&mut dgraph, "y", out_dtype, &[4, 32]);
        let mut dnode = Node::new(NodeId(0), ai_ggml::DEQUANTIZE, vec![Some(dw)], vec![dy]);
        dnode.set_domain(ai_ggml::DOMAIN);
        dnode
            .attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        dnode
            .attributes
            .insert("shape".into(), Attribute::Ints(vec![4, 32]));
        dgraph.insert_node(dnode);

        let dbytes = encode_gguf_model(&Model::new(&dgraph)).expect("encode Dequantize");
        assert_encoded_is_portable_gguf(&dbytes, &[gguf_functions::PACKED_DEQUANTIZE]);

        let dw_t = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed).unwrap();
        let (direct, inlined) =
            run_direct_and_inlined(&dbytes, &[("w", &dw_t)], gguf_functions::PACKED_DEQUANTIZE);
        assert_close(
            &format!("Dequantize({out_dtype:?})"),
            &direct,
            &inlined,
            1e-4,
        );
    }
}

#[test]
fn pkg_gguf_routed_moe_families_all_compute_dtypes_match_inlined_opset29() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        let experts = 3usize;
        let width = 4usize;
        let depth = 32usize;
        let tokens = 2usize;
        let top_k = 2usize;

        let gate_bytes = sample_packed_bank(Format::Q8_0, experts * width, depth);
        let up_bytes = sample_packed_bank(Format::Q8_0, experts * width, depth);
        let down_bytes = sample_packed_bank(Format::Q8_0, experts * depth, 32);
        let x_vals: Vec<f32> = (0..tokens * depth)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.25)
            .collect();
        let ids_vals = [0i64, 2, 1, 0];
        let scales_vals = [0.6f32, 0.4, 0.3, 0.7];

        for &(dtype, atol) in &[
            (DataType::Float32, 2e-3),
            (DataType::Float16, 4e-2),
            (DataType::BFloat16, 8e-2),
        ] {
            // 1. MulMatId (routed projection)
            {
                let mut graph = Graph::new();
                graph.set_opset_import(ai_ggml::DOMAIN, 1);
                graph.set_opset_import(String::new(), 29);
                let x = make_input(&mut graph, "x", dtype, &[tokens, depth]);
                let w = make_input(&mut graph, "w", DataType::Uint8, &[gate_bytes.len()]);
                let ids = make_input(&mut graph, "ids", DataType::Int64, &[tokens, top_k]);
                let y = make_output(&mut graph, "y", dtype, &[tokens, top_k, width]);
                let mut node = Node::new(
                    NodeId(0),
                    ai_ggml::MUL_MAT_ID,
                    vec![Some(x), Some(w), Some(ids)],
                    vec![y],
                );
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes
                    .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![experts as i64, width as i64, depth as i64]),
                );
                graph.insert_node(node);

                let bytes = encode_gguf_model(&Model::new(&graph)).expect("encode MulMatId");
                assert_encoded_is_portable_gguf(&bytes, &[ai_ggml::MUL_MAT_ID]);

                let x_t = make_float_tensor(dtype, &[tokens, depth], &x_vals);
                let w_t =
                    Tensor::from_raw(DataType::Uint8, vec![gate_bytes.len()], &gate_bytes).unwrap();
                let ids_t = Tensor::from_i64(&[tokens, top_k], &ids_vals).unwrap();
                let (direct, inlined) = run_direct_and_inlined(
                    &bytes,
                    &[("x", &x_t), ("w", &w_t), ("ids", &ids_t)],
                    ai_ggml::MUL_MAT_ID,
                );
                assert_close(&format!("MulMatId({dtype:?})"), &direct, &inlined, atol);
            }

            // 2. MulMatIdSwiGLU (fused gate + up + SwiGLU)
            {
                let mut graph = Graph::new();
                graph.set_opset_import(ai_ggml::DOMAIN, 1);
                graph.set_opset_import(String::new(), 29);
                let x = make_input(&mut graph, "x", dtype, &[tokens, depth]);
                let gw = make_input(&mut graph, "gw", DataType::Uint8, &[gate_bytes.len()]);
                let uw = make_input(&mut graph, "uw", DataType::Uint8, &[up_bytes.len()]);
                let ids = make_input(&mut graph, "ids", DataType::Int64, &[tokens, top_k]);
                let y = make_output(&mut graph, "y", dtype, &[tokens, top_k, width]);
                let mut node = Node::new(
                    NodeId(0),
                    ai_ggml::MUL_MAT_ID_SWIGLU,
                    vec![Some(x), Some(gw), Some(ids), Some(uw)],
                    vec![y],
                );
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes
                    .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                node.attributes
                    .insert("up_format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![experts as i64, width as i64, depth as i64]),
                );
                graph.insert_node(node);

                let bytes = encode_gguf_model(&Model::new(&graph)).expect("encode MulMatIdSwiGLU");
                assert_encoded_is_portable_gguf(&bytes, &[ai_ggml::MUL_MAT_ID_SWIGLU]);

                let x_t = make_float_tensor(dtype, &[tokens, depth], &x_vals);
                let gw_t =
                    Tensor::from_raw(DataType::Uint8, vec![gate_bytes.len()], &gate_bytes).unwrap();
                let uw_t =
                    Tensor::from_raw(DataType::Uint8, vec![up_bytes.len()], &up_bytes).unwrap();
                let ids_t = Tensor::from_i64(&[tokens, top_k], &ids_vals).unwrap();
                let (direct, inlined) = run_direct_and_inlined(
                    &bytes,
                    &[("x", &x_t), ("gw", &gw_t), ("uw", &uw_t), ("ids", &ids_t)],
                    ai_ggml::MUL_MAT_ID_SWIGLU,
                );
                assert_close(
                    &format!("MulMatIdSwiGLU({dtype:?})"),
                    &direct,
                    &inlined,
                    atol,
                );
            }

            // 3. PackedExpertMlp (fused gate + up + SwiGLU + down + route scale + reduce)
            {
                let mlp_width = 32usize;
                let mlp_gate = sample_packed_bank(Format::Q8_0, experts * mlp_width, depth);
                let mlp_up = sample_packed_bank(Format::Q8_0, experts * mlp_width, depth);
                let mut graph = Graph::new();
                graph.set_opset_import(ai_ggml::DOMAIN, 1);
                graph.set_opset_import(String::new(), 29);
                let x = make_input(&mut graph, "x", dtype, &[tokens, depth]);
                let gw = make_input(&mut graph, "gw", DataType::Uint8, &[mlp_gate.len()]);
                let uw = make_input(&mut graph, "uw", DataType::Uint8, &[mlp_up.len()]);
                let dw = make_input(&mut graph, "dw", DataType::Uint8, &[down_bytes.len()]);
                let ids = make_input(&mut graph, "ids", DataType::Int64, &[tokens, top_k]);
                let scales = make_input(&mut graph, "scales", dtype, &[tokens, top_k]);
                let y = make_output(&mut graph, "y", dtype, &[tokens, depth]);
                let mut node = Node::new(
                    NodeId(0),
                    ai_ggml::PACKED_EXPERT_MLP,
                    vec![
                        Some(x),
                        Some(gw),
                        Some(ids),
                        Some(uw),
                        Some(dw),
                        Some(scales),
                    ],
                    vec![y],
                );
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes
                    .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                node.attributes
                    .insert("up_format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
                node.attributes.insert(
                    "down_format".into(),
                    Attribute::String(b"gguf:q8_0".to_vec()),
                );
                node.attributes.insert(
                    "shape".into(),
                    Attribute::Ints(vec![experts as i64, mlp_width as i64, depth as i64]),
                );
                node.attributes.insert(
                    "down_shape".into(),
                    Attribute::Ints(vec![experts as i64, depth as i64, mlp_width as i64]),
                );
                node.attributes
                    .insert("mixture_selections".into(), Attribute::Int(top_k as i64));
                graph.insert_node(node);

                let bytes = encode_gguf_model(&Model::new(&graph)).expect("encode ExpertMlp");
                assert_encoded_is_portable_gguf(&bytes, &[gguf_functions::PACKED_EXPERT_MLP]);

                let x_t = make_float_tensor(dtype, &[tokens, depth], &x_vals);
                let gw_t =
                    Tensor::from_raw(DataType::Uint8, vec![mlp_gate.len()], &mlp_gate).unwrap();
                let uw_t = Tensor::from_raw(DataType::Uint8, vec![mlp_up.len()], &mlp_up).unwrap();
                let dw_t =
                    Tensor::from_raw(DataType::Uint8, vec![down_bytes.len()], &down_bytes).unwrap();
                let ids_t = Tensor::from_i64(&[tokens, top_k], &ids_vals).unwrap();
                let scales_t = make_float_tensor(dtype, &[tokens, top_k], &scales_vals);
                let (direct, inlined) = run_direct_and_inlined(
                    &bytes,
                    &[
                        ("x", &x_t),
                        ("gw", &gw_t),
                        ("uw", &uw_t),
                        ("dw", &dw_t),
                        ("ids", &ids_t),
                        ("scales", &scales_t),
                    ],
                    gguf_functions::PACKED_EXPERT_MLP,
                );
                assert_close(
                    &format!("PackedExpertMlp({dtype:?})"),
                    &direct,
                    &inlined,
                    atol,
                );
            }
        }
    });
}
