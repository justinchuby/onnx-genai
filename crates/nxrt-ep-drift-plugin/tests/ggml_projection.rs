//! Compare a routed packed projection with the equivalent standard ONNX graph.
#![allow(clippy::result_large_err)]

use std::{path::PathBuf, sync::Arc, time::Instant};

use anyhow::Context as _;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, ai_ggml, static_shape,
};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};

fn graph(
    bytes: Vec<u8>,
    direct: bool,
    shape: [usize; 3],
    selections: usize,
    format: &str,
) -> Graph {
    let [_, width, depth] = shape;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, depth]));
    let ids = graph.create_named_value("ids", DataType::Int32, static_shape([1, selections]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, selections, width]));
    graph.add_input(x);
    graph.add_input(ids);
    graph.add_output(y);
    add_projection(&mut graph, bytes, direct, shape, format, [x, ids, y]);
    graph
}

fn add_projection(
    graph: &mut Graph,
    bytes: Vec<u8>,
    direct: bool,
    shape: [usize; 3],
    format: &str,
    [x, ids, y]: [ValueId; 3],
) {
    let [experts, width, depth] = shape;
    let bank = graph.create_value(DataType::Uint8, static_shape([bytes.len()]));
    graph.set_initializer(
        bank,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![bytes.len()],
            bytes,
        ))),
    );
    let packed_attributes = [
        (
            "format".into(),
            Attribute::String(format.as_bytes().to_vec()),
        ),
        (
            "shape".into(),
            Attribute::Ints(shape.map(|dim| dim as i64).to_vec()),
        ),
    ];
    if direct {
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::MUL_MAT_ID,
            vec![Some(x), Some(bank), Some(ids)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes.extend(packed_attributes);
        graph.insert_node(node);
    } else {
        let decoded = graph.create_value(DataType::Float32, static_shape([experts, width, depth]));
        let mut dq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(bank)],
            vec![decoded],
        );
        dq.attributes.extend(packed_attributes);
        graph.insert_node(dq);
        let mut matmul = Node::new(
            NodeId(0),
            "GroupedMatMul",
            vec![Some(x), Some(decoded), Some(ids)],
            vec![y],
        );
        matmul.attributes.insert("transB".into(), Attribute::Int(1));
        graph.insert_node(matmul);
    }
}

#[test]
fn ggml_projection_cpu() -> anyhow::Result<()> {
    let mut weights = Vec::new();
    for code in [1, 2, 3, 4] {
        weights.extend_from_slice(&[0, 60]); // fp16 1.0
        weights.extend_from_slice(&[code; 32]);
    }
    let mut session = InferenceSession::builder()
        .model_graph(
            graph(weights, true, [2, 2, 32], 2, "gguf:q8_0"),
            Arc::new(Default::default()),
        )
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    let x = Tensor::from_f32(&[1, 32], &[1.; 32])?;
    let ids = Tensor::from_raw(DataType::Int32, vec![1, 2], &[1, 0, 0, 0, 0, 0, 0, 0])?;
    assert_eq!(
        session.run(&[("x", &x), ("ids", &ids)])?[0].to_vec_f32(),
        [96., 128., 32., 64.]
    );
    Ok(())
}

fn expert_mlp(directory: &std::path::Path, direct: bool) -> anyhow::Result<Graph> {
    let mut graph = graph(
        std::fs::read(directory.join("bank.q4k"))?,
        direct,
        [256, 512, 2048],
        8,
        "gguf:q4_k",
    );
    let [x, ids] = graph.inputs().try_into()?;
    let gate = graph.outputs()[0];
    let up = graph.create_value(DataType::Float32, static_shape([1, 8, 512]));
    add_projection(
        &mut graph,
        std::fs::read(directory.join("up.q4k"))?,
        direct,
        [256, 512, 2048],
        "gguf:q4_k",
        [x, ids, up],
    );
    let activated = graph.create_value(DataType::Float32, static_shape([1, 8, 512]));
    let intermediate = graph.create_value(DataType::Float32, static_shape([1, 8, 512]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Swish",
        vec![Some(gate)],
        vec![activated],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(activated), Some(up)],
        vec![intermediate],
    ));
    let mut reshape = |input, dtype, width| {
        let shape = graph.create_value(DataType::Int64, static_shape([2]));
        let bytes = [-1_i64, width as i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        graph.set_initializer(
            shape,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![2],
                bytes,
            ))),
        );
        let result = graph.create_value(dtype, static_shape([8, width]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(input), Some(shape)],
            vec![result],
        ));
        result
    };
    let hidden = reshape(intermediate, DataType::Float32, 512);
    let down_ids = reshape(ids, DataType::Int32, 1);
    let result = graph.create_named_value(
        "expert_output",
        DataType::Float32,
        static_shape([8, 1, 2048]),
    );
    add_projection(
        &mut graph,
        std::fs::read(directory.join("down.q4k"))?,
        direct,
        [256, 2048, 512],
        "gguf:q4_k",
        [hidden, down_ids, result],
    );
    graph.set_outputs(vec![result]);
    Ok(graph)
}

#[test]
#[ignore = "requires Qwen4 Q4_K bank, ggml reference output, and a Drift Metal plugin"]
fn ggml_projection_metal() -> anyhow::Result<()> {
    compare_metal(false)
}

#[test]
#[ignore = "requires three Qwen4 Q4_K banks, ggml reference, and a Drift Metal plugin"]
fn ggml_expert_mlp_metal() -> anyhow::Result<()> {
    compare_metal(true)
}

fn compare_metal(mlp: bool) -> anyhow::Result<()> {
    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the experiment inputs")?,
    );
    let activation = std::fs::read(directory.join("activation.f32"))?;
    let routes = std::fs::read(directory.join("routes.i32"))?;
    let reference = std::fs::read(directory.join(if mlp { "ggml_mlp.f32" } else { "ggml.f32" }))?;
    let reference = reference
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    let x = Tensor::from_raw(DataType::Float32, vec![1, 2048], &activation)?;
    let ids = Tensor::from_raw(DataType::Int32, vec![1, 8], &routes)?;

    let mut previous = None;
    for (name, direct, metal) in [
        ("cpu", true, false),
        ("onnx-control", false, true),
        ("ai.ggml", true, true),
    ] {
        eprintln!("projection arm={name}");
        let cpu = Arc::new(CpuExecutionProvider::new()?);
        let provider: Arc<dyn nxrt_ep_api::ExecutionProvider> =
            if metal { strict_metal(cpu)? } else { cpu };
        let graph = if mlp {
            expert_mlp(&directory, direct)?
        } else {
            graph(
                std::fs::read(directory.join("bank.q4k"))?,
                direct,
                [256, 512, 2048],
                8,
                "gguf:q4_k",
            )
        };
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider)
            .build()?;
        let mut ms = Vec::new();
        for step in 0..21 {
            let start = Instant::now();
            let actual = session.run(&[("x", &x), ("ids", &ids)])?[0].to_vec_f32();
            if step != 0 {
                ms.push(start.elapsed().as_secs_f64() * 1000.);
                continue;
            }
            assert_eq!(actual.len(), reference.len());
            let max_error = actual
                .iter()
                .zip(&reference)
                .map(|(&actual, &expected)| {
                    assert!(actual.is_finite() && expected.is_finite());
                    (actual - expected).abs() / (1. + expected.abs())
                })
                .fold(0f32, f32::max);
            eprintln!("{name} ggml max normalized error={max_error}");
            assert!(
                max_error <= 2e-4,
                "{name}: normalized error {max_error} exceeded tolerance"
            );
            if mlp && direct && metal {
                let mut masked = routes.clone();
                for slot in [1, 6] {
                    masked[4 * slot..4 * slot + 4].copy_from_slice(&(-1i32).to_le_bytes());
                }
                let masked = Tensor::from_raw(DataType::Int32, vec![1, 8], &masked)?;
                let skipped = session.run(&[("x", &x), ("ids", &masked)])?[0].to_vec_f32();
                let width = actual.len() / 8;
                for (slot, (out, base)) in skipped
                    .chunks_exact(width)
                    .zip(actual.chunks_exact(width))
                    .enumerate()
                {
                    if [1, 6].contains(&slot) {
                        assert!(
                            out.iter().all(|&v| v == 0.0),
                            "skipped expert slot {slot} must be zero"
                        );
                    } else {
                        assert!(out == base, "active expert slot {slot} changed");
                    }
                }
            }
            if metal {
                if let Some(control) = previous.take() {
                    assert!(
                        actual == control,
                        "different outputs from direct and standard ONNX Metal routes"
                    );
                } else {
                    previous = Some(actual);
                }
            }
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "{name} warm Session wall median_ms={:.6}",
            (ms[9] + ms[10]) / 2.
        );
    }
    Ok(())
}

fn strict_metal(
    cpu: Arc<CpuExecutionProvider>,
) -> anyhow::Result<Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    let plugin = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("set NXRT_ML_DRIFT_TEST_PLUGIN")?,
    );
    Ok(Arc::new(PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        cpu,
    )?))
}

#[test]
fn ggml_mul_mat_cpu() -> anyhow::Result<()> {
    check_batched_mul_mat(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_mul_mat_metal() -> anyhow::Result<()> {
    check_batched_mul_mat(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_batched_mul_mat(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 1, 2, 32]));
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([68]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let bytes = [1, 3]
        .into_iter()
        .flat_map(|code| [0, 60].into_iter().chain([code; 32]))
        .collect();
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![68],
            bytes,
        ))),
    );
    let mut node = Node::new(NodeId(0), ai_ggml::MUL_MAT, vec![Some(x), Some(w)], vec![y]);
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![2, 32]));
    node.attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    let wrong = graph.create_value(DataType::Float32, static_shape([2, 2, 1, 2]));
    let mut invalid = node.clone();
    invalid.set_output(0, Some(wrong));
    let error = ai_ggml::lower(&mut graph, &invalid).expect_err("reject swapped leading axes");
    assert!(error.contains("X/Y axis 1"), "{error}");
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let x = Tensor::from_f32(
        &[2, 1, 2, 32],
        &[[1.; 32], [2.; 32], [-1.; 32], [0.5; 32]].concat(),
    )?;
    let result = session.run(&[("x", &x)])?;
    assert_eq!(result[0].shape, [2, 1, 2, 2]);
    assert_eq!(
        result[0].to_vec_f32(),
        [32., 96., 64., 192., -32., -96., 16., 48.]
    );
    Ok(())
}

fn set_rows_graph(capacity: usize, width: usize, direct: bool) -> Graph {
    let mut graph = Graph::new();
    let domain = if direct { ai_ggml::DOMAIN } else { "" };
    graph.set_opset_import(domain, if direct { 1 } else { 18 });
    let cache =
        graph.create_named_value("cache", DataType::Float32, static_shape([capacity, width]));
    let ids = graph.create_named_value("rows", DataType::Int64, static_shape([1, 1]));
    let row = graph.create_named_value("update", DataType::Float32, static_shape([1, width]));
    let present = graph.create_named_value(
        "present",
        DataType::Float32,
        static_shape([capacity, width]),
    );
    for id in [cache, ids, row] {
        graph.add_input(id);
    }
    graph.add_output(present);
    let mut node = Node::new(
        NodeId(0),
        if direct {
            ai_ggml::SET_ROWS
        } else {
            "ScatterND"
        },
        vec![Some(cache), Some(ids), Some(row)],
        vec![present],
    );
    node.set_domain(domain);
    graph.insert_node(node);
    graph
}

#[test]
fn ggml_set_rows_cpu() -> anyhow::Result<()> {
    let provider = Arc::new(CpuExecutionProvider::new()?);
    let mut session = InferenceSession::builder()
        .model_graph(set_rows_graph(3, 2, true), Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let cache = Tensor::from_f32(&[3, 2], &[1., 2., 3., 4., 5., 6.])?;
    let update = Tensor::from_f32(&[1, 2], &[7., 8.])?;
    let run = |session: &mut InferenceSession, index| {
        let ids = Tensor::from_i64(&[1, 1], &[index])?;
        session.run(&[("cache", &cache), ("rows", &ids), ("update", &update)])
    };
    assert_eq!(
        run(&mut session, 1)?[0].to_vec_f32(),
        [1., 2., 7., 8., 5., 6.]
    );
    assert!(run(&mut session, 3).is_err());
    assert_eq!(
        run(&mut session, 2)?[0].to_vec_f32(),
        [1., 2., 3., 4., 7., 8.]
    );
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_set_rows_metal() -> anyhow::Result<()> {
    const WIDTH: usize = 256;
    for capacity in [256, 2048] {
        let initial = (0..capacity * WIDTH)
            .map(|i| (i % 251) as f32)
            .collect::<Vec<_>>();
        let mut expected = initial.clone();
        expected[(capacity / 2) * WIDTH..(capacity / 2 + 1) * WIDTH].fill(-1.);
        let cache = Tensor::from_f32(&[capacity, WIDTH], &initial)?;
        let rows = Tensor::from_i64(&[1, 1], &[(capacity / 2) as i64])?;
        let update = Tensor::from_f32(&[1, WIDTH], &[-1.; WIDTH])?;
        for direct in [false, true] {
            eprintln!("set_rows capacity={capacity} direct={direct}");
            let provider = strict_metal(Arc::new(CpuExecutionProvider::new()?))?;
            let mut session = InferenceSession::builder()
                .model_graph(
                    set_rows_graph(capacity, WIDTH, direct),
                    Arc::new(Default::default()),
                )
                .execution_provider(provider)
                .build()?;
            let outputs =
                session.run(&[("cache", &cache), ("rows", &rows), ("update", &update)])?;
            assert_eq!(outputs[0].to_vec_f32(), expected);
            assert_eq!(cache.to_vec_f32(), initial);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_stateful_attention_metal() -> anyhow::Result<()> {
    for direct in [false, true] {
        let mut graph = set_rows_graph(4, 2, direct);
        graph.ensure_opset_import(String::new(), 24);
        let domain = if direct { ai_ggml::DOMAIN } else { "" };
        let updated = graph.outputs()[0];
        let shape = graph.create_value(DataType::Int64, static_shape([4]));
        let shape_bytes = [1i64, 1, 4, 2]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        graph.set_initializer(
            shape,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![4],
                shape_bytes,
            ))),
        );
        let kv = graph.create_value(DataType::Float32, static_shape([1, 1, 4, 2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(updated), Some(shape)],
            vec![kv],
        ));
        let q = graph.create_named_value("query", DataType::Float32, static_shape([1, 1, 1, 2]));
        let mask = graph.create_named_value("mask", DataType::Float32, static_shape([1, 1, 1, 4]));
        let y = graph.create_named_value("output", DataType::Float32, static_shape([1, 1, 1, 2]));
        graph.add_input(q);
        graph.add_input(mask);
        graph.add_output(y);
        let mut attention = Node::new(
            NodeId(0),
            if direct {
                ai_ggml::FLASH_ATTN_EXT
            } else {
                "Attention"
            },
            vec![Some(q), Some(kv), Some(kv), Some(mask)],
            vec![y],
        );
        attention.set_domain(domain);
        attention.version = Some(if direct { 1 } else { 24 });
        attention
            .attributes
            .insert("scale".into(), Attribute::Float(1.));
        graph.insert_node(attention);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
            .build()?;
        let cache = Tensor::from_f32(&[4, 2], &[2., 4., 6., 8., 50., 50., 60., 60.])?;
        let row = Tensor::from_i64(&[1, 1], &[0])?;
        let update = Tensor::from_f32(&[1, 2], &[10., 12.])?;
        let query = Tensor::from_f32(&[1, 1, 1, 2], &[0., 0.])?;
        let mask = Tensor::from_f32(
            &[1, 1, 1, 4],
            &[0., 0., f32::NEG_INFINITY, f32::NEG_INFINITY],
        )?;
        eprintln!("SetRows plus attention direct={direct}");
        let outputs = session.run(&[
            ("cache", &cache),
            ("rows", &row),
            ("update", &update),
            ("query", &query),
            ("mask", &mask),
        ])?;
        assert_eq!(
            outputs[0].to_vec_f32(),
            [10., 12., 6., 8., 50., 50., 60., 60.]
        );
        assert_eq!(outputs[1].to_vec_f32(), [8., 10.]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_gated_delta_net_metal() -> anyhow::Result<()> {
    for direct in [false, true] {
        let mut graph = Graph::new();
        let domain = if direct { ai_ggml::DOMAIN } else { "" };
        graph.set_opset_import(domain, if direct { 1 } else { 29 });
        let (inputs, outputs) = {
            let mut port = |name, shape: &[usize]| {
                graph.create_named_value(
                    name,
                    DataType::Float32,
                    static_shape(shape.iter().copied()),
                )
            };
            (
                [
                    port("q", &[1, 1, 2]),
                    port("k", &[1, 1, 2]),
                    port("v", &[1, 1, 2]),
                    port("prior", &[1, 1, 2, 2]),
                    port("decay", &[1, 1, 1]),
                    port("beta", &[1, 1, 1]),
                ],
                [port("y", &[1, 1, 2]), port("present", &[1, 1, 2, 2])],
            )
        };
        for input in inputs {
            graph.add_input(input);
        }
        for output in outputs {
            graph.add_output(output);
        }
        let mut node = Node::new(
            NodeId(0),
            if direct {
                ai_ggml::GATED_DELTA_NET
            } else {
                "LinearAttention"
            },
            inputs.into_iter().map(Some).collect(),
            outputs.to_vec(),
        );
        node.set_domain(domain);
        node.attributes.insert("scale".into(), Attribute::Float(1.));
        if direct {
            node.attributes
                .insert("num_heads".into(), Attribute::Int(1));
        } else {
            for name in ["q_num_heads", "kv_num_heads", "v_num_heads"] {
                node.attributes.insert(name.into(), Attribute::Int(1));
            }
            node.attributes.insert(
                "update_rule".into(),
                Attribute::String(b"gated_delta".to_vec()),
            );
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
            .build()?;
        let qk = Tensor::from_f32(&[1, 1, 2], &[1., 0.])?;
        let v = Tensor::from_f32(&[1, 1, 2], &[2., 4.])?;
        let decay = Tensor::from_f32(&[1, 1, 1], &[0.5_f32.ln()])?;
        let beta = Tensor::from_f32(&[1, 1, 1], &[0.5])?;
        let mut prior = Tensor::from_f32(&[1, 1, 2, 2], &[0.; 4])?;
        eprintln!("GatedDeltaNet direct={direct}");
        for expected in [[1., 2.], [1.25, 2.5]] {
            let result = session.run(&[
                ("q", &qk),
                ("k", &qk),
                ("v", &v),
                ("prior", &prior),
                ("decay", &decay),
                ("beta", &beta),
            ])?;
            let [y, state]: [Tensor; 2] = result
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected output and present state"))?;
            for (actual, expected) in y.to_vec_f32().into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-6);
            }
            for (actual, expected) in
                state
                    .to_vec_f32()
                    .into_iter()
                    .zip([expected[0], expected[1], 0., 0.])
            {
                assert!((actual - expected).abs() < 1e-6);
            }
            prior = state;
        }
    }
    Ok(())
}

#[test]
fn ggml_quantized_formats_cpu() -> anyhow::Result<()> {
    check_quantized_formats(None, false)
}

#[test]
fn gguf_local_quantized_formats_cpu() -> anyhow::Result<()> {
    check_quantized_formats(None, true)
}

#[test]
#[ignore = "requires decoded reference blocks from the pinned ggml fixture generator"]
fn ggml_quantized_reference_cpu() -> anyhow::Result<()> {
    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml quantized reference directory")?,
    );
    check_quantized_formats(Some(&directory), false)
}

fn check_quantized_formats(
    reference: Option<&std::path::Path>,
    local_function: bool,
) -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;

    let indices = Tensor::from_i64(&[3], &[1, 0, 1])?;
    let provider = Arc::new(CpuExecutionProvider::new()?);
    for &format in Format::ALL {
        let (width, bytes) = format.block();
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let bank = graph.create_named_value("bank", DataType::Uint8, static_shape([2 * bytes]));
        let ids = graph.create_named_value("ids", DataType::Int64, static_shape([3]));
        let full = graph.create_named_value("full", DataType::Float32, static_shape([2, width]));
        let selected =
            graph.create_named_value("selected", DataType::Float32, static_shape([3, width]));
        graph.add_input(bank);
        graph.add_input(ids);
        let activation = graph.create_named_value("x", DataType::Float32, static_shape([2, width]));
        let projection =
            graph.create_named_value("projected", DataType::Float32, static_shape([2, 2]));
        graph.add_input(activation);
        graph.add_output(full);
        graph.add_output(selected);
        graph.add_output(projection);
        for (op, inputs, output) in [
            (ai_ggml::DEQUANTIZE, vec![Some(bank)], full),
            (ai_ggml::GET_ROWS, vec![Some(bank), Some(ids)], selected),
            (
                ai_ggml::MUL_MAT,
                vec![Some(activation), Some(bank)],
                projection,
            ),
        ] {
            let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, width as i64]));
            node.attributes.insert(
                "format".into(),
                Attribute::String(format.name().as_bytes().to_vec()),
            );
            graph.insert_node(node);
        }
        let builder = InferenceSession::builder().execution_provider(provider.clone());
        let builder = if local_function {
            builder.model_bytes(encode_checked_gguf(&graph)?.0)
        } else {
            builder.model_graph(graph, Arc::new(Default::default()))
        };
        let mut session = builder
            .build()
            .with_context(|| format!("compile {}", format.name()))?;
        // The byte patterns are deterministic and finite for the formats
        // whose blocks carry binary16/32 scales, while differing by row.
        let packed: Vec<u8> = (0..2 * bytes)
            .map(|i| 0x20 + ((17 * i + i / bytes) % 31) as u8)
            .collect();
        let bank = Tensor::from_raw(DataType::Uint8, vec![2 * bytes], &packed)?;
        let input: Vec<f32> = (0..2 * width).map(|i| ((i % 9) as f32 - 4.) / 8.).collect();
        let activation = Tensor::from_f32(&[2, width], &input)?;
        let outputs = session
            .run(&[("bank", &bank), ("ids", &indices), ("x", &activation)])
            .with_context(|| format!("execute {}", format.name()))?;
        let full = outputs[0].to_vec_f32();
        if let Some(directory) = reference {
            let path = directory.join(format!("ggml-quant-{}.f32", format as u8));
            let bytes = std::fs::read(&path)
                .with_context(|| format!("read ggml decoder reference {}", path.display()))?;
            assert_eq!(bytes.len(), full.len() * size_of::<f32>());
            for (lane, (actual, raw)) in full.iter().zip(bytes.chunks_exact(4)).enumerate() {
                let expected = f32::from_le_bytes(raw.try_into()?);
                assert!(
                    (actual - expected).abs() <= 2e-6 * expected.abs().max(1e-30),
                    "{} lane {lane} decoded to {actual}, ggml decoded to {expected}",
                    format.name()
                );
            }
        }
        let projected = outputs[2].to_vec_f32();
        let products = input.chunks_exact(width).flat_map(|x| {
            full.chunks_exact(width)
                .map(move |w| x.iter().zip(w).map(|(&x, &w)| x * w))
        });
        for (actual, terms) in projected.iter().copied().zip(products) {
            let expected: f32 = terms.clone().sum();
            if local_function {
                // Standard MatMul may sum products in a different order.
                let mass: f32 = terms.map(f32::abs).sum();
                let limit = 2. * width as f32 * f32::EPSILON * mass;
                assert!(
                    (actual - expected).abs() <= limit,
                    "{}: {actual} != {expected}",
                    format.name()
                );
            } else {
                assert_eq!(actual, expected, "packed projection for {}", format.name());
            }
        }
        let selected = outputs[1].to_vec_f32();
        assert_eq!(selected.len(), 3 * width);
        let expected = full[width..]
            .iter()
            .chain(&full[..width])
            .chain(&full[width..]);
        assert!(
            selected
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "GetRows differs from the decoded bank for {}",
            format.name(),
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires three original Qwen4 Q4_K banks and a Drift Metal plugin"]
fn ggml_explicit_fused_experts_metal() -> anyhow::Result<()> {
    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR").context("set NXRT_GGML_PROJECTION_DIR")?,
    );
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2048]));
    let ids = graph.create_named_value("ids", DataType::Int32, static_shape([1, 8]));
    let coefficients =
        graph.create_named_value("coefficients", DataType::Float32, static_shape([1, 8]));
    let gate_up = graph.create_named_value("gate_up", DataType::Float32, static_shape([1, 8, 512]));
    let down_out =
        graph.create_named_value("down_out", DataType::Float32, static_shape([8, 1, 2048]));
    let mixture = graph.create_named_value("mixture", DataType::Float32, static_shape([1, 2048]));
    for id in [x, ids, coefficients] {
        graph.add_input(id);
    }
    for id in [gate_up, down_out, mixture] {
        graph.add_output(id);
    }
    let mut bank = |name| -> anyhow::Result<ValueId> {
        let bytes = std::fs::read(directory.join(name))?;
        let id = graph.create_value(DataType::Uint8, static_shape([bytes.len()]));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![bytes.len()],
                bytes,
            ))),
        );
        Ok(id)
    };
    let (gate, up, down) = (bank("bank.q4k")?, bank("up.q4k")?, bank("down.q4k")?);
    for (op, output) in [
        (ai_ggml::MUL_MAT_ID_SWIGLU, gate_up),
        (ai_ggml::PACKED_EXPERT_MLP, down_out),
        (ai_ggml::PACKED_EXPERT_MLP, mixture),
    ] {
        let mut inputs = vec![Some(x), Some(gate), Some(ids), Some(up)];
        if output != gate_up {
            inputs.push(Some(down));
        }
        if output == mixture {
            inputs.push(Some(coefficients));
        }
        let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![256, 512, 2048]));
        for name in ["format", "up_format"] {
            node.attributes
                .insert(name.into(), Attribute::String(b"gguf:q4_k".to_vec()));
        }
        if output != gate_up {
            node.attributes
                .insert("down_shape".into(), Attribute::Ints(vec![256, 2048, 512]));
            node.attributes.insert(
                "down_format".into(),
                Attribute::String(b"gguf:q4_k".to_vec()),
            );
        }
        if output == mixture {
            node.attributes
                .insert("mixture_selections".into(), Attribute::Int(8));
        }
        graph.insert_node(node);
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
        .build()?;
    let x = Tensor::from_raw(
        DataType::Float32,
        vec![1, 2048],
        &std::fs::read(directory.join("activation.f32"))?,
    )?;
    let ids = Tensor::from_raw(
        DataType::Int32,
        vec![1, 8],
        &std::fs::read(directory.join("routes.i32"))?,
    )?;
    let weights = [0., 0.125, 0.25, 0., 0.0625, 0.375, 0.125, 0.0625];
    let coefficients = Tensor::from_f32(&[1, 8], &weights)?;
    let outputs = session.run(&[("x", &x), ("ids", &ids), ("coefficients", &coefficients)])?;
    let reference = |name| -> anyhow::Result<Vec<f32>> {
        let bytes = std::fs::read(directory.join(name))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect())
    };
    let gate_up = reference("ggml_swiglu.f32")?;
    let down_out = reference("ggml_mlp.f32")?;
    let mixture = (0..2048)
        .map(|column| {
            weights
                .iter()
                .enumerate()
                .map(|(expert, weight)| down_out[expert * 2048 + column] * weight)
                .sum::<f32>()
        })
        .collect::<Vec<_>>();
    for (actual, expected) in outputs.iter().zip([gate_up, down_out, mixture]) {
        let actual = actual.to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        let error = actual
            .iter()
            .zip(expected)
            .map(|(&a, b)| {
                assert!(a.is_finite() && b.is_finite());
                (a - b).abs() / (1. + b.abs())
            })
            .fold(0.0f32, f32::max);
        eprintln!("explicit fused output max normalized error={error}");
        assert!(error < 2e-4);
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_parallel_mul_mat_metal() -> anyhow::Result<()> {
    check_parallel_mul_mat(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

#[test]
fn gguf_local_parallel_mul_mat_cpu() -> anyhow::Result<()> {
    check_parallel_mul_mat(Arc::new(CpuExecutionProvider::new()?), true)
}

fn check_parallel_mul_mat(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    use half::f16;
    let swish = |x: f32| x / (1. + (-x).exp());
    let x = Tensor::from_f32(&[1, 32], &[1.; 32])?;
    for (stage, codes, banks, expected) in [
        (None, vec![1, 2], 2, vec![1., 2.]),
        (
            Some(("swiglu", vec![0, 1, 32])),
            vec![1, 2, 3],
            2,
            vec![swish(1.) * 6.],
        ),
        (
            Some(("slice_swish", vec![0, 32, 32, 2])),
            vec![2, 3],
            1,
            vec![2., swish(1.) * 3.],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
        graph.add_input(input);
        let mut inputs = vec![Some(input)];
        for code in codes {
            let bank = graph.create_value(DataType::Uint8, static_shape([32 * 34]));
            let mut bytes = Vec::with_capacity(32 * 34);
            for _ in 0..32 {
                bytes.extend_from_slice(&f16::from_f32(1. / 32.).to_le_bytes());
                bytes.extend_from_slice(&[code; 32]);
            }
            graph.set_initializer(
                bank,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![bytes.len()],
                    bytes,
                ))),
            );
            inputs.push(Some(bank));
        }
        let outputs = (0..expected.len())
            .map(|i| {
                let id = graph.create_named_value(
                    format!("out{i}"),
                    DataType::Float32,
                    static_shape([1, 32]),
                );
                graph.add_output(id);
                id
            })
            .collect::<Vec<_>>();
        let mut node = Node::new(NodeId(0), ai_ggml::PARALLEL_MUL_MAT, inputs, outputs);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes.insert("depth".into(), Attribute::Int(32));
        node.attributes
            .insert("widths".into(), Attribute::Ints(vec![32; banks]));
        node.attributes.insert(
            "weight_dtypes".into(),
            Attribute::Ints(vec![DataType::Uint8 as i64; banks]),
        );
        if let Some((key, values)) = stage {
            node.attributes.insert(key.into(), Attribute::Ints(values));
            if key == "slice_swish" {
                node.attributes
                    .insert("divisor".into(), Attribute::Float(2.));
            }
        }
        graph.insert_node(node);
        let builder = InferenceSession::builder().execution_provider(provider.clone());
        let mut session = if local_function {
            use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
            use prost::Message;

            let bytes = encode_gguf_model(&Model::new(&graph))?;
            let proto = ModelProto::decode(bytes.as_slice())?;
            assert_eq!(proto.functions.len(), 1);
            assert_eq!(proto.functions[0].domain, "pkg.gguf");
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let outputs = session.run(&[("x", &x)])?;
        assert_eq!(outputs.len(), expected.len());
        for (actual, expected) in outputs.iter().zip(expected) {
            let values = actual.to_vec_f32();
            assert_eq!(values.len(), 32);
            assert!(
                values
                    .into_iter()
                    .all(|value| (value - expected).abs() < 1e-5)
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_split_glu_cpu() -> anyhow::Result<()> {
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let gate_product = |at_one: f32| [2. * at_one, -3. * (at_one - 1.)];
    for (op, expected) in [
        (ai_ggml::SWIGLU, gate_product(0.7310586)),
        (ai_ggml::GEGLU, gate_product(0.841192)),
        (ai_ggml::GEGLU_ERF, gate_product(0.841_344_8)),
        (ai_ggml::GEGLU_QUICK, gate_product(0.8457958)),
        (ai_ggml::REGLU, [2., 0.]),
        (ai_ggml::SWIGLU_CLAMP, [0.15561484, 0.13447072]),
        (ai_ggml::SWIGLU_OAI, [0.5255827, -0.07710212]),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let gate = graph.create_named_value("gate", DataType::Float32, static_shape([2]));
        let up = graph.create_named_value("up", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.add_input(gate);
        graph.add_input(up);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(gate), Some(up)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        if matches!(op, ai_ggml::SWIGLU_OAI | ai_ggml::SWIGLU_CLAMP) {
            let err = ai_ggml::lower(&mut graph, &node).unwrap_err();
            assert!(err.contains("limit"));
            node.attributes
                .insert("limit".into(), Attribute::Float(0.5));
        }
        if op == ai_ggml::SWIGLU_OAI {
            node.attributes
                .insert("alpha".into(), Attribute::Float(1.702));
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(cpu.clone())
            .build()
            .with_context(|| format!("compile {op}"))?;
        let gate = Tensor::from_f32(&[2], &[1., -1.])?;
        let up = Tensor::from_f32(&[2], &[2., -3.])?;
        let actual = session.run(&[("gate", &gate), ("up", &up)])?[0].to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "{op}: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_split_glu_low_precision_cpu() -> anyhow::Result<()> {
    check_split_glu_low_precision(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_split_glu_low_precision_metal() -> anyhow::Result<()> {
    check_split_glu_low_precision(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_split_glu_low_precision(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    // ggml_projection --split-glu-low-precision.
    let expected: [[[u16; 6]; 7]; 2] = [
        [
            [0x0000, 0x0000, 0x0000, 0x3c10, 0xc390, 0x3cb0],
            [0x999f, 0x2c36, 0x35e5, 0x39f7, 0xc2ec, 0x3cb0],
            [0xb2cb, 0x33c6, 0x369a, 0x394b, 0xc209, 0x3c94],
            [0x9ab9, 0x2c35, 0x35e5, 0x39f7, 0xc2ec, 0x3cb0],
            [0xa5be, 0x2d15, 0x35c8, 0x3a0a, 0xc2e6, 0x3cae],
            [0xa4ec, 0xa96c, 0xab67, 0x3834, 0x319b, 0x375c],
            [0xabc4, 0x3025, 0x2c3a, 0x30fb, 0xb0fb, 0x2e39],
        ],
        [
            [0x0000, 0x0000, 0x0000, 0x3f82, 0xc072, 0x3f96],
            [0xbb34, 0x3d87, 0x3ebd, 0x3f3f, 0xc05d, 0x3f96],
            [0xbe59, 0x3e79, 0x3ed3, 0x3f29, 0xc041, 0x3f93],
            [0xbb57, 0x3d87, 0x3ebd, 0x3f3f, 0xc05e, 0x3f96],
            [0xbcb8, 0x3da3, 0x3eb9, 0x3f41, 0xc05d, 0x3f96],
            [0xbc9e, 0xbd2d, 0xbd6d, 0x3f07, 0x3e33, 0x3eeb],
            [0xbd78, 0x3e05, 0x3d87, 0x3e1f, 0xbe1f, 0x3dc7],
        ],
    ];
    let ops = [
        ai_ggml::REGLU,
        ai_ggml::GEGLU,
        ai_ggml::SWIGLU,
        ai_ggml::GEGLU_ERF,
        ai_ggml::GEGLU_QUICK,
        ai_ggml::SWIGLU_OAI,
        ai_ggml::SWIGLU_CLAMP,
    ];
    for (dtype, expected) in [DataType::Float16, DataType::BFloat16]
        .into_iter()
        .zip(expected)
    {
        let input = |values: [f32; 6]| {
            let bytes = values
                .into_iter()
                .flat_map(|value| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(value).to_le_bytes()
                    } else {
                        half::bf16::from_f32(value).to_le_bytes()
                    }
                })
                .collect::<Vec<_>>();
            Tensor::from_raw(dtype, vec![2, 3], &bytes)
        };
        let gate = input([-3.25, -1.75, -0.3125, 0.625, 1.375, 3.75])?;
        let up = input([1.75, -0.9375, -3.125, 1.625, -2.75, 0.3125])?;
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let a = graph.create_named_value("gate", dtype, static_shape([2, 3]));
        let b = graph.create_named_value("up", dtype, static_shape([2, 3]));
        graph.add_input(a);
        graph.add_input(b);
        for op in ops {
            let output = graph.create_named_value(op, dtype, static_shape([2, 3]));
            graph.add_output(output);
            let mut node = Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![output]);
            node.set_domain(ai_ggml::DOMAIN);
            if matches!(op, ai_ggml::SWIGLU_OAI | ai_ggml::SWIGLU_CLAMP) {
                node.attributes
                    .insert("limit".into(), Attribute::Float(0.5));
            }
            if op == ai_ggml::SWIGLU_OAI {
                node.attributes
                    .insert("alpha".into(), Attribute::Float(1.702));
            }
            graph.insert_node(node);
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let results = session.run(&[("gate", &gate), ("up", &up)])?;
        assert_eq!(results.len(), expected.len());
        for ((result, expected), op) in results.iter().zip(expected).zip(ops) {
            let bits = result
                .as_bytes()
                .chunks_exact(2)
                .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
                .collect::<Vec<_>>();
            assert_eq!(bits, expected, "{op} {dtype:?}");
        }
    }
    Ok(())
}

#[test]
fn ggml_scaled_projection_cpu() -> anyhow::Result<()> {
    let weights: Vec<u8> = [1, 2, 3, 4]
        .into_iter()
        .flat_map(|code| [0, 60].into_iter().chain([code; 32]))
        .collect();
    let provider = Arc::new(CpuExecutionProvider::new()?);
    for (shape, scale, expected) in [
        (&[][..], &[0.5][..], [48., 64., 16., 32., 48., 64.]),
        (&[1][..], &[0.5][..], [48., 64., 16., 32., 48., 64.]),
        (&[2][..], &[2., 0.5][..], [48., 64., 64., 128., 48., 64.]),
        (
            &[2, 2][..],
            &[2., -1., 0.5, 3.][..],
            [48., 384., 64., -64., 48., 384.],
        ),
    ] {
        let mut graph = graph(weights.clone(), true, [2, 2, 32], 3, "gguf:q8_0");
        let shape_ir = static_shape(shape.iter().copied());
        let scale_id = graph.create_named_value("scale", DataType::Float32, shape_ir);
        graph.add_input(scale_id);
        let id = graph.nodes().keys().next().unwrap();
        let mut node = graph.node(id).clone();
        node.op_type = ai_ggml::MUL_MAT_ID_EXT.into();
        assert!(
            ai_ggml::lower(&mut graph, &node)
                .unwrap_err()
                .contains("weight scale")
        );
        node.push_input(Some(scale_id));
        graph.replace_node(id, node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile MulMatIdExt with scale shape {shape:?}"))?;
        let x = Tensor::from_f32(&[1, 32], &[1.; 32])?;
        let ids = Tensor::from_raw(
            DataType::Int32,
            vec![1, 3],
            &[1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        )?;
        let scale = Tensor::from_f32(shape, scale)?;
        let actual = session.run(&[("x", &x), ("ids", &ids), ("scale", &scale)])?;
        assert_eq!(actual[0].to_vec_f32(), expected, "scale shape {shape:?}");
    }
    Ok(())
}

#[test]
fn ggml_per_route_projection_cpu() -> anyhow::Result<()> {
    check_per_route_projection(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_per_route_projection_metal() -> anyhow::Result<()> {
    check_per_route_projection(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_per_route_projection(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    let weights: Vec<u8> = [1, 2, 3, 4]
        .into_iter()
        .flat_map(|code| [0, 60].into_iter().chain([code; 32]))
        .collect();
    for (tokens, slots, selections) in [(1, 2, 4), (2, 12, 24)] {
        // The larger case crosses the modulo wrap within an eight-route Metal batch.
        let activation: Vec<f32> = (1..=tokens * slots)
            .flat_map(|value| [value as f32; 32])
            .collect();
        let x = Tensor::from_f32(&[tokens, slots, 32], &activation)?;
        let routes: Vec<i32> = (0..tokens * selections)
            .map(|route| [1, 0, 0, 1][route % 4])
            .collect();
        let ids = Tensor::from_raw(
            DataType::Int32,
            vec![tokens, selections],
            &routes
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let scale = Tensor::from_f32(&[2], &[2., 0.5])?;
        for scaled in [false, true] {
            let mut graph = graph(weights.clone(), true, [2, 2, 32], selections, "gguf:q8_0");
            let id = graph.nodes().keys().next().unwrap();
            let mut node = graph.node(id).clone();
            let x_id = node.inputs()[0].unwrap();
            graph
                .value_mut(node.inputs()[2].unwrap())
                .set_shape(static_shape([tokens, selections]));
            graph
                .value_mut(node.outputs()[0].unwrap())
                .set_shape(static_shape([tokens, selections, 2]));
            graph
                .value_mut(x_id)
                .set_shape(static_shape([tokens, slots + 1, 32]));
            assert!(
                ai_ggml::lower(&mut graph, &node)
                    .unwrap_err()
                    .contains("divide the route count")
            );
            graph
                .value_mut(x_id)
                .set_shape(static_shape([tokens, slots, 32]));
            if scaled {
                let scale_id =
                    graph.create_named_value("scale", DataType::Float32, static_shape([2]));
                graph.add_input(scale_id);
                node.op_type = ai_ggml::MUL_MAT_ID_EXT.into();
                node.push_input(Some(scale_id));
                graph.replace_node(id, node);
            }
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let mut inputs = vec![("x", &x), ("ids", &ids)];
            if scaled {
                inputs.push(("scale", &scale));
            }
            let expected: Vec<f32> = routes
                .iter()
                .enumerate()
                .flat_map(|(route, &expert)| {
                    let row = route / selections * slots + route % selections % slots;
                    let factor = if scaled {
                        [2., 0.5][expert as usize]
                    } else {
                        1.
                    };
                    [2 * expert + 1, 2 * expert + 2]
                        .map(|weight| 32. * (row + 1) as f32 * weight as f32 * factor)
                })
                .collect();
            assert_eq!(session.run(&inputs)?[0].to_vec_f32(), expected);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin and ggml codec reference files"]
fn ggml_get_rows_metal() -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml quantized reference directory")?,
    );
    let provider = strict_metal(Arc::new(CpuExecutionProvider::new()?))?;
    let ids = Tensor::from_i64(&[3], &[-1, 0, 1])?;
    let bad = Tensor::from_i64(&[3], &[-3, 0, 1])?;
    for &format in Format::ALL {
        let (width, bytes) = format.block();
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let bank = graph.create_named_value("bank", DataType::Uint8, static_shape([2 * bytes]));
        let indices = graph.create_named_value("ids", DataType::Int64, static_shape([3]));
        let output =
            graph.create_named_value("output", DataType::Float32, static_shape([3, width]));
        graph.add_input(bank);
        graph.add_input(indices);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::GET_ROWS,
            vec![Some(bank), Some(indices)],
            vec![output],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![2, width as i64]));
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile packed GetRows {}", format.name()))?;
        let packed: Vec<u8> = (0..2 * bytes)
            .map(|i| 0x20 + ((17 * i + i / bytes) % 31) as u8)
            .collect();
        let bank = Tensor::from_raw(DataType::Uint8, vec![2 * bytes], &packed)?;
        let result = session
            .run(&[("bank", &bank), ("ids", &ids)])
            .with_context(|| format!("execute packed GetRows {}", format.name()))?;
        let actual = result[0].to_vec_f32();
        let reference = std::fs::read(directory.join(format!("ggml-quant-{}.f32", format as u8)))?;
        assert_eq!(reference.len(), 2 * width * size_of::<f32>());
        assert_eq!(actual.len(), 3 * width);
        for (slot, row) in [1, 0, 1].into_iter().enumerate() {
            for lane in 0..width {
                let offset = (row * width + lane) * size_of::<f32>();
                let expected = f32::from_le_bytes(reference[offset..offset + 4].try_into()?);
                let value = actual[slot * width + lane];
                assert!(
                    (value - expected).abs() <= 2e-6 * expected.abs().max(1e-30),
                    "{} slot {slot} lane {lane}: got {value}, expected {expected}",
                    format.name(),
                );
            }
        }
        let error = session.run(&[("bank", &bank), ("ids", &bad)]).unwrap_err();
        assert!(error.to_string().contains("outside"));
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin and ggml codec reference files"]
fn ggml_codec_mul_mat_metal() -> anyhow::Result<()> {
    use nxrt_ir::{Dim, dequantize_packed::Format};

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml quantized reference directory")?,
    );
    let provider = strict_metal(Arc::new(CpuExecutionProvider::new()?))?;
    for &format in Format::ALL {
        let (width, bytes) = format.block();
        let depth = 2 * width;
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let rows = Dim::Symbolic(graph.intern_symbol("rows"));
        let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(depth)]);
        let bank = graph.create_named_value("bank", DataType::Uint8, static_shape([4 * bytes]));
        let output =
            graph.create_named_value("output", DataType::Float32, vec![rows, Dim::Static(2)]);
        graph.add_input(x);
        graph.add_input(bank);
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::MUL_MAT,
            vec![Some(x), Some(bank)],
            vec![output],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![2, depth as i64]));
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile codec MulMat {}", format.name()))?;
        let blocks: Vec<u8> = (0..2 * bytes)
            .map(|i| 0x20 + ((17 * i + i / bytes) % 31) as u8)
            .collect();
        let packed: Vec<u8> = blocks
            .chunks_exact(bytes)
            .flat_map(|block| block.iter().chain(block))
            .copied()
            .collect();
        let bank = Tensor::from_raw(DataType::Uint8, vec![4 * bytes], &packed)?;
        let activation: Vec<f32> = (0..2 * depth)
            .map(|i| ((i % 17) as f32 - 8.) / 16.)
            .collect();
        let reference = std::fs::read(directory.join(format!("ggml-quant-{}.f32", format as u8)))?;
        assert_eq!(reference.len(), 2 * width * size_of::<f32>());
        for rows in [2, 1] {
            let activation = &activation[..rows * depth];
            let x = Tensor::from_f32(&[rows, depth], activation)?;
            let result = session
                .run(&[("bank", &bank), ("x", &x)])
                .with_context(|| format!("execute codec MulMat {}", format.name()))?;
            let actual = result[0].to_vec_f32();
            assert_eq!(actual.len(), rows * 2);
            for (row, x) in activation.chunks_exact(depth).enumerate() {
                for column in 0..2 {
                    let (expected, magnitude) = x
                        .iter()
                        .enumerate()
                        .map(|(i, &value)| {
                            let offset = (column * width + i % width) * size_of::<f32>();
                            let weight = f32::from_le_bytes(
                                reference[offset..offset + 4].try_into().unwrap(),
                            );
                            f64::from(value) * f64::from(weight)
                        })
                        .fold((0.0f64, 0.0f64), |(sum, abs_sum), product| {
                            (sum + product, abs_sum + product.abs())
                        });
                    let value = f64::from(actual[row * 2 + column]);
                    assert!(
                        (value - expected).abs() <= 2e-5 * magnitude.max(1e-30),
                        "{} row {row} col {column}: got {value}, expected {expected}",
                        format.name()
                    );
                }
            }
        }
    }
    Ok(())
}

fn codec_reference_bank(
    directory: &std::path::Path,
    format: nxrt_ir::dequantize_packed::Format,
    rows: usize,
    depth: usize,
) -> anyhow::Result<(Vec<u8>, Vec<Vec<f32>>)> {
    let (width, bytes) = format.block();
    let reference = std::fs::read(directory.join(format!("ggml-quant-{}.f32", format as u8)))?;
    anyhow::ensure!(
        reference.len() == 2 * width * size_of::<f32>(),
        "invalid ggml reference extent"
    );
    let mut packed = Vec::new();
    let mut decoded = Vec::new();
    for expert in 0..2 {
        let block: Vec<u8> = (expert * bytes..(expert + 1) * bytes)
            .map(|i| 0x20 + ((17 * i + expert) % 31) as u8)
            .collect();
        for _ in 0..rows * (depth / width) {
            packed.extend_from_slice(&block);
        }
        let row = reference[expert * width * 4..(expert + 1) * width * 4]
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .cycle()
            .take(depth)
            .collect();
        decoded.push(row);
    }
    Ok((packed, decoded))
}

#[test]
#[ignore = "requires the Drift Metal plugin and ggml codec reference files"]
fn ggml_codec_grouped_metal() -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml quantized reference directory")?,
    );
    let provider = strict_metal(Arc::new(CpuExecutionProvider::new()?))?;
    let ids = Tensor::from_i64(&[1, 3], &[1, 0, 1])?;
    for &format in Format::ALL {
        let depth = format.block().0;
        let (packed, weights) = codec_reference_bank(&directory, format, 1, depth)?;
        let mut graph = graph(packed, true, [2, 1, depth], 3, format.name());
        let node = graph.nodes().values().next().unwrap();
        graph
            .value_mut(node.inputs()[2].unwrap())
            .set_dtype(DataType::Int64);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile routed {}", format.name()))?;
        let activation: Vec<f32> = (0..depth).map(|i| ((i % 17) as f32 - 8.) / 16.).collect();
        let x = Tensor::from_f32(&[1, depth], &activation)?;
        let actual = session.run(&[("x", &x), ("ids", &ids)])?[0].to_vec_f32();
        assert_eq!(actual.len(), 3);
        for (&actual, expert) in actual.iter().zip([1, 0, 1]) {
            let (expected, magnitude) = weights[expert]
                .iter()
                .zip(&activation)
                .map(|(w, x)| w * x)
                .fold((0.0f32, 0.0f32), |(sum, abs_sum), product| {
                    (sum + product, abs_sum + product.abs())
                });
            assert!(
                (actual - expected).abs() <= 2e-5 * magnitude.max(1e-30),
                "{}: got {actual}, expected {expected}",
                format.name()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin and ggml codec reference files"]
fn ggml_mixed_codec_expert_metal() -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml quantized reference directory")?,
    );
    for (hidden, formats, per_route) in [
        (32, [Format::Q4_0, Format::Q4K, Format::Q5_0], false),
        (256, [Format::Iq2Xs, Format::Q4K, Format::Iq3S], true),
    ] {
        check_mixed_codec_expert_metal(&directory, hidden, formats, per_route)?;
    }
    Ok(())
}

fn check_mixed_codec_expert_metal(
    directory: &std::path::Path,
    hidden: usize,
    [gate_format, up_format, down_format]: [nxrt_ir::dequantize_packed::Format; 3],
    per_route: bool,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    let x_shape = if per_route {
        vec![2, 2, 256]
    } else {
        vec![2, 256]
    };
    let x = graph.create_named_value(
        "x",
        DataType::Float32,
        static_shape(x_shape.iter().copied()),
    );
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([2, 4]));
    let coefficients =
        graph.create_named_value("coefficients", DataType::Float32, static_shape([2, 4]));
    let fused = graph.create_named_value("fused", DataType::Float32, static_shape([2, 4, hidden]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([8, 1, 1]));
    let mixture = graph.create_named_value("mixture", DataType::Float32, static_shape([2, 1]));
    for value in [x, ids, coefficients] {
        graph.add_input(value);
    }
    for value in [fused, output, mixture] {
        graph.add_output(value);
    }
    let mut bank = |format, rows, depth| -> anyhow::Result<_> {
        let (packed, decoded) = codec_reference_bank(directory, format, rows, depth)?;
        let id = graph.create_value(DataType::Uint8, static_shape([packed.len()]));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![packed.len()],
                packed,
            ))),
        );
        Ok((id, decoded))
    };
    let (gate, gate_ref) = bank(gate_format, hidden, 256)?;
    let (up, up_ref) = bank(up_format, hidden, 256)?;
    let (down, down_ref) = bank(down_format, 1, hidden)?;
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::PACKED_EXPERT_MLP,
        vec![Some(x), Some(gate), Some(ids), Some(up), Some(down)],
        vec![output],
    );
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![2, hidden as i64, 256]));
    node.attributes.insert(
        "down_shape".into(),
        Attribute::Ints(vec![2, 1, hidden as i64]),
    );
    for (key, format) in [
        ("format", gate_format),
        ("up_format", up_format),
        ("down_format", down_format),
    ] {
        node.attributes.insert(
            key.into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
    }
    let mut combined = node.clone();
    combined.push_input(Some(coefficients));
    combined.set_outputs(vec![Some(mixture)]);
    combined
        .attributes
        .insert("mixture_selections".into(), Attribute::Int(4));
    let mut gate_up = node.clone();
    gate_up.op_type = ai_ggml::MUL_MAT_ID_SWIGLU.into();
    let gate_up_inputs = gate_up.inputs()[..4].to_vec();
    gate_up.set_inputs(gate_up_inputs);
    gate_up.set_outputs(vec![Some(fused)]);
    gate_up.attributes.remove("down_shape");
    gate_up.attributes.remove("down_format");
    for node in [gate_up, node, combined] {
        graph.insert_node(node);
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
        .build()?;
    let activation: Vec<f32> = (0..x_shape.iter().product::<usize>())
        .map(|i| ((i % 17) as f32 - 8.) / 2048.)
        .collect();
    let x = Tensor::from_f32(&x_shape, &activation)?;
    let routes = [1, -1, 0, 0, 0, 0, 1, -1];
    let ids = Tensor::from_i64(&[2, 4], &routes)?;
    let weights = [0.125, 0.5, -0.25, 0.625, 0.75, 0.125, 0., 0.125];
    let coefficients = Tensor::from_f32(&[2, 4], &weights)?;
    let outputs = session.run(&[("x", &x), ("ids", &ids), ("coefficients", &coefficients)])?;
    let fused = outputs[0].to_vec_f32();
    let actual = outputs[1].to_vec_f32();
    let mixture = outputs[2].to_vec_f32();
    assert_eq!(fused.len(), 8 * hidden);
    assert_eq!(actual.len(), 8);
    assert_eq!(mixture.len(), 2);
    let mut combined = [0.0f32; 2];
    for (route, &expert) in routes.iter().enumerate() {
        if expert == -1 {
            assert_eq!(actual[route].to_bits(), 0);
            assert!(
                fused[route * hidden..(route + 1) * hidden]
                    .iter()
                    .all(|value| value.to_bits() == 0)
            );
            continue;
        }
        let expert = expert as usize;
        let token = route / 4;
        let row = if per_route {
            token * 2 + route % 2
        } else {
            token
        };
        let x = &activation[row * 256..(row + 1) * 256];
        let dot = |weights: &[f32]| -> f32 { weights.iter().zip(x).map(|(w, a)| w * a).sum() };
        let gate = dot(&gate_ref[expert]);
        let up = dot(&up_ref[expert]);
        let swiglu = gate / (1. + (-gate).exp()) * up;
        assert!(
            fused[route * hidden..(route + 1) * hidden]
                .iter()
                .all(|&value| (value - swiglu).abs() <= 2e-5 * swiglu.abs().max(1.))
        );
        let expected: f32 = down_ref[expert].iter().map(|w| w * swiglu).sum();
        assert!(
            (actual[route] - expected).abs() <= 2e-5 * expected.abs().max(1.),
            "expert {expert} route {route}: got {}, expected {expected}",
            actual[route]
        );
        combined[token] += expected * weights[route];
    }
    for (value, expected) in mixture.into_iter().zip(combined) {
        assert!(
            (value - expected).abs() <= 2e-5 * expected.abs().max(1.),
            "mixture got {value}, expected {expected}"
        );
    }
    let skipped = Tensor::from_i64(&[2, 4], &[-1; 8])?;
    let outputs = session.run(&[
        ("x", &x),
        ("ids", &skipped),
        ("coefficients", &coefficients),
    ])?;
    for output in outputs {
        assert!(output.to_vec_f32().iter().all(|value| value.to_bits() == 0));
    }

    let invalid = Tensor::from_i64(&[2, 4], &[-2, 1, 0, 0, 0, 0, 1, 1])?;
    let error = session
        .run(&[
            ("x", &x),
            ("ids", &invalid),
            ("coefficients", &coefficients),
        ])
        .expect_err("reject a negative ID other than -1");
    assert!(error.to_string().contains("-2"), "{error}");
    Ok(())
}

#[test]
fn ggml_indexed_attention_cpu() -> anyhow::Result<()> {
    check_indexed_attention(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_indexed_attention_cpu() -> anyhow::Result<()> {
    check_indexed_attention(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_indexed_attention_metal() -> anyhow::Result<()> {
    check_indexed_attention(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_indexed_attention(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    let q = graph.create_named_value("q", DataType::Float32, static_shape([2, 2, 2, 1]));
    let k = graph.create_named_value("k", DataType::Float32, static_shape([1, 1, 3, 1]));
    let v = graph.create_named_value("v", DataType::Float32, static_shape([1, 1, 3, 2]));
    let mask = graph.create_named_value("mask", DataType::Float32, static_shape([2, 1, 2, 4]));
    let rows = graph.create_named_value("rows", DataType::Int32, static_shape([2, 4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 2, 2]));
    for id in [q, k, v, mask, rows] {
        graph.add_input(id);
    }
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::FLASH_ATTN_EXT_ROWS,
        vec![Some(q), Some(k), Some(v), Some(mask), Some(rows)],
        vec![y],
    );
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("scale".into(), Attribute::Float(0.5));
    graph.insert_node(node);
    let builder = InferenceSession::builder().execution_provider(provider);
    let builder = if local_function {
        builder.model_bytes(encode_checked_gguf(&graph)?.0)
    } else {
        builder.model_graph(graph, Arc::new(Default::default()))
    };
    let mut session = builder.build()?;
    let queries = [1., -1., 0.5, -0.5, 1., 2., -2., 0.];
    let keys = [-1., 0., 2.];
    let values = [[2., -1.], [3., 2.], [5., 4.]];
    let mask_values = [
        0., 0.25, 9., -0.5, 0., 1., 0., -0.75, 0.25, 2., 0., -0.25, 1., 0., -0.25, 0.5,
    ];
    let selected = [2i32, 0, -1, 2, 1, -3, 0, 1];
    let q = Tensor::from_f32(&[2, 2, 2, 1], &queries)?;
    let k = Tensor::from_f32(&[1, 1, 3, 1], &keys)?;
    let v = Tensor::from_f32(&[1, 1, 3, 2], values.as_flattened())?;
    let mask = Tensor::from_f32(&[2, 1, 2, 4], &mask_values)?;
    let rows = Tensor::from_raw(
        DataType::Int32,
        vec![2, 4],
        &selected
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let actual = session.run(&[
        ("q", &q),
        ("k", &k),
        ("v", &v),
        ("mask", &mask),
        ("rows", &rows),
    ])?[0]
        .to_vec_f32();
    assert_eq!(actual.len(), 16);
    for (i, &query) in queries.iter().enumerate() {
        let batch = i / 4;
        let query_row = i % 2;
        let mut total = 0.;
        let mut expected = [0.; 2];
        for (slot, &row) in selected[batch * 4..batch * 4 + 4].iter().enumerate() {
            if let Ok(row) = usize::try_from(row) {
                let weight = (0.5f32 * query * keys[row]
                    + mask_values[(batch * 2 + query_row) * 4 + slot])
                    .exp();
                total += weight;
                for (sum, value) in expected.iter_mut().zip(values[row]) {
                    *sum += weight * value;
                }
            }
        }
        for (lane, sum) in expected.into_iter().enumerate() {
            assert!((actual[i * 2 + lane] - sum / total).abs() < 2e-5);
        }
    }
    Ok(())
}

#[test]
fn ggml_indexed_bias_cpu() -> anyhow::Result<()> {
    check_indexed_bias(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_indexed_bias_cpu() -> anyhow::Result<()> {
    check_indexed_bias(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_indexed_bias_metal() -> anyhow::Result<()> {
    check_indexed_bias(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_indexed_bias(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    let queries = [1., -1., 0.5, -0.5, 1., 2., -2., 0.];
    let keys = [-1., 0., 2.];
    let values = [[2., -1.], [3., 2.], [5., 4.]];
    let selected = [2i32, 0, -1, 1, 2, 0];
    let bins = [3i32, 0, 1, 2, 3, 2, 0, 0, 2, 1, 2, 3];
    let table: Vec<f32> = (0..32).map(|i| ((i * 7 % 19) as f32 - 9.) / 8.).collect();
    let mask_values = [0., 0.25, 1., -0.5, 0., 1., 0., -0.75, 0.25, 2., 0., -0.25];
    let int_tensor = |shape, values: &[i32]| {
        Tensor::from_raw(
            DataType::Int32,
            shape,
            &values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let q = Tensor::from_f32(&[2, 2, 2, 1], &queries)?;
    let mask = Tensor::from_f32(&[2, 1, 2, 3], &mask_values)?;
    let bias = Tensor::from_f32(&[2, 2, 2, 4], &table)?;
    let ids = int_tensor(vec![2, 2, 3], &bins)?;
    let rows = int_tensor(vec![2, 3], &selected)?;
    let sink_values = [0.75f32, -0.5];
    let sinks = Tensor::from_f32(&[2], &sink_values)?;
    for (indexed, with_bias, with_sink) in [
        (false, true, false),
        (true, true, false),
        (false, false, true),
        (true, false, true),
        (false, true, true),
        (true, true, true),
    ] {
        let batches = if indexed { 1 } else { 2 };
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
        let q_id = graph.create_named_value("q", DataType::Float32, static_shape([2, 2, 2, 1]));
        let k_id =
            graph.create_named_value("k", DataType::Float32, static_shape([batches, 1, 3, 1]));
        let v_id =
            graph.create_named_value("v", DataType::Float32, static_shape([batches, 1, 3, 2]));
        let m_id = graph.create_named_value("mask", DataType::Float32, static_shape([2, 1, 2, 3]));
        let b_id = graph.create_named_value("bias", DataType::Float32, static_shape([2, 2, 2, 4]));
        let i_id = graph.create_named_value("ids", DataType::Int32, static_shape([2, 2, 3]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 2, 2]));
        for id in [q_id, k_id, v_id, m_id] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut operands = vec![Some(q_id), Some(k_id), Some(v_id), Some(m_id)];
        let op = if indexed {
            let r_id = graph.create_named_value("rows", DataType::Int32, static_shape([2, 3]));
            graph.add_input(r_id);
            operands.push(Some(r_id));
            ai_ggml::FLASH_ATTN_EXT_ROWS
        } else {
            ai_ggml::FLASH_ATTN_EXT
        };
        if with_bias {
            graph.add_input(b_id);
            graph.add_input(i_id);
            operands.extend([Some(b_id), Some(i_id)]);
        }
        if with_sink {
            let sink = graph.create_named_value("sinks", DataType::Float32, static_shape([2]));
            graph.add_input(sink);
            operands.push(Some(sink));
        }
        let mut node = Node::new(NodeId(0), op, operands, vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("scale".into(), Attribute::Float(0.5));
        node.attributes
            .insert("softcap".into(), Attribute::Float(0.75));
        graph.insert_node(node);
        let builder = InferenceSession::builder().execution_provider(provider.clone());
        let builder = if local_function {
            builder.model_bytes(encode_checked_gguf(&graph)?.0)
        } else {
            builder.model_graph(graph, Arc::new(Default::default()))
        };
        let mut session = builder
            .build()
            .with_context(|| format!("compile {op} with indexed bias"))?;
        let k = Tensor::from_f32(&[batches, 1, 3, 1], &keys.repeat(batches))?;
        let v = Tensor::from_f32(&[batches, 1, 3, 2], &values.as_flattened().repeat(batches))?;
        let mut inputs = vec![("q", &q), ("k", &k), ("v", &v), ("mask", &mask)];
        if with_bias {
            inputs.extend([("bias", &bias), ("ids", &ids)]);
        }
        if with_sink {
            inputs.push(("sinks", &sinks));
        }
        if indexed {
            inputs.push(("rows", &rows));
        }
        let actual = session
            .run(&inputs)
            .with_context(|| format!("run {op} with indexed bias"))?[0]
            .to_vec_f32();
        assert_eq!(actual.len(), 16);
        for (i, &query) in queries.iter().enumerate() {
            let batch = i / 4;
            let query_row = i % 2;
            let mut total = if with_sink {
                sink_values[i / 2 % 2].exp()
            } else {
                0.
            };
            let mut expected = [0.; 2];
            for slot in 0..3 {
                let row = if indexed {
                    selected[batch * 3 + slot]
                } else {
                    slot as i32
                };
                if let Ok(row) = usize::try_from(row) {
                    let position = (batch * 2 + query_row) * 3 + slot;
                    let score = 0.75 * (0.5f32 * query * keys[row] / 0.75).tanh();
                    let bias = if with_bias {
                        table[4 * i + bins[position] as usize]
                    } else {
                        0.
                    };
                    let weight = (score + mask_values[position] + bias).exp();
                    total += weight;
                    for (sum, value) in expected.iter_mut().zip(values[row]) {
                        *sum += weight * value;
                    }
                }
            }
            for (lane, sum) in expected.into_iter().enumerate() {
                assert!(
                    (actual[i * 2 + lane] - sum / total).abs() < 3e-5,
                    "{op} lane {i}/{lane}: got {}, expected {}",
                    actual[i * 2 + lane],
                    sum / total
                );
            }
        }
        if with_bias {
            let mut invalid = bins;
            invalid[0] = -1;
            let invalid = int_tensor(vec![2, 2, 3], &invalid)?;
            inputs
                .iter_mut()
                .find(|(name, _)| *name == "ids")
                .unwrap()
                .1 = &invalid;
            let error = session.run(&inputs).unwrap_err().to_string();
            assert!(error.contains("GatherND"), "{error}");
        }
    }
    Ok(())
}

#[test]
fn ggml_gated_delta_replay_cpu() -> anyhow::Result<()> {
    check_gated_delta_replay(false, false)
}

#[test]
fn gguf_local_gated_delta_replay_cpu() -> anyhow::Result<()> {
    check_gated_delta_replay(false, true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_gated_delta_replay_metal() -> anyhow::Result<()> {
    check_gated_delta_replay(true, false)
}

fn check_gated_delta_replay(metal: bool, local_function: bool) -> anyhow::Result<()> {
    for (keep, vector) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let factors = [0.5_f32.ln(), 0.25_f32.ln()];
        let current_gate = factors.repeat(2);
        let pending_gate = factors.repeat(4);
        let ports: [(&str, &[usize], &[f32]); 10] = [
            (
                "q",
                &[2, 1, 2],
                if vector {
                    &[1., 1., 1., 1.]
                } else {
                    &[1., 0., 1., 0.]
                },
            ),
            ("k", &[2, 1, 2], &[1., 0., 1., 0.]),
            ("v", &[2, 1, 2], &[2., 4., 2., 4.]),
            (
                "prior",
                &[2, 1, 2, 2],
                if vector {
                    &[4., 8., 4., 8., 8., 12., 4., 8.]
                } else {
                    &[4., 8., 0., 0., 8., 12., 0., 0.]
                },
            ),
            (
                "log_decay",
                if vector { &[2, 1, 1, 2] } else { &[2, 1, 1] },
                if vector {
                    &current_gate
                } else {
                    &[0.5_f32.ln(); 2]
                },
            ),
            ("beta", &[2, 1, 1], &[0.5; 2]),
            (
                "pending_k",
                &[2, 2, 2],
                &[f32::NAN, f32::NAN, f32::NAN, f32::NAN, 1., 0., 1., 0.],
            ),
            (
                "pending_v",
                &[2, 2, 2],
                &[100., 200., 300., 400., 2., 4., 6., 8.],
            ),
            (
                "pending_log_decay",
                if vector { &[2, 2, 1, 2] } else { &[2, 2, 1] },
                if vector {
                    &pending_gate
                } else {
                    &[0.5_f32.ln(); 4]
                },
            ),
            ("pending_beta", &[2, 2, 1], &[0.5; 4]),
        ];
        let mut inputs = Vec::new();
        let mut tensors = Vec::new();
        for (name, shape, values) in ports {
            let value = graph.create_named_value(
                name,
                DataType::Float32,
                static_shape(shape.iter().copied()),
            );
            graph.add_input(value);
            inputs.push(Some(value));
            tensors.push((name, Tensor::from_f32(shape, values)?));
        }
        let counts = graph.create_named_value("counts", DataType::Int32, static_shape([2]));
        graph.add_input(counts);
        inputs.push(Some(counts));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 2]));
        let state =
            graph.create_named_value("state", DataType::Float32, static_shape([2, 1, 2, 2]));
        graph.add_output(y);
        graph.add_output(state);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::GATED_DELTA_NET_REPLAY,
            inputs,
            vec![y, state],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("num_heads".into(), Attribute::Int(1));
        node.attributes.insert("scale".into(), Attribute::Float(1.));
        node.attributes
            .insert("keep".into(), Attribute::Int(i64::from(keep)));
        graph.insert_node(node);
        let build = || -> anyhow::Result<InferenceSession> {
            let cpu = Arc::new(CpuExecutionProvider::new()?);
            let builder = if local_function {
                InferenceSession::builder().model_bytes(encode_checked_gguf(&graph)?.0)
            } else {
                InferenceSession::builder().model_graph(graph.clone(), Arc::new(Default::default()))
            };
            if metal {
                Ok(builder.execution_provider(strict_metal(cpu)?).build()?)
            } else {
                Ok(builder.execution_provider(cpu).build()?)
            }
        };
        let inputs: Vec<_> = tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect();
        let replay_counts = |counts: [i32; 2]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![2],
                &counts
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
        };
        for counts in [[-1, 2], [0, 3]] {
            let counts = replay_counts(counts)?;
            let mut feeds = inputs.clone();
            feeds.push(("counts", &counts));
            let result = build()?.run(&feeds);
            let Err(error) = result else {
                panic!("invalid count accepted, metal={metal}, keep={keep}");
            };
            let diagnostic = error.to_string().to_lowercase();
            assert!(
                diagnostic.contains("index") && diagnostic.contains("range"),
                "{error}"
            );
        }
        let counts = replay_counts([0, 2])?;
        let mut feeds = inputs;
        feeds.push(("counts", &counts));
        let result = build()?.run(&feeds)?;
        let expected_y = if vector {
            [3., 6., 2., 3.4375]
        } else {
            [2., 4., 1.9375, 3.3125]
        };
        let expected_state = match (keep, vector) {
            (true, false) => [4., 8., 0., 0., 3.75, 5.25, 0., 0.],
            (false, false) => [2., 4., 0., 0., 1.9375, 3.3125, 0., 0.],
            (true, true) => [4., 8., 4., 8., 3.75, 5.25, 0.25, 0.5],
            (false, true) => [2., 4., 1., 2., 1.9375, 3.3125, 0.0625, 0.125],
        };
        for (actual, expected) in result
            .iter()
            .zip([expected_y.as_slice(), expected_state.as_slice()])
        {
            let actual = actual.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "actual={actual} expected={expected} metal={metal} keep={keep}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_ssm_conv_cpu() -> anyhow::Result<()> {
    check_ssm_conv(false)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_ssm_conv_metal() -> anyhow::Result<()> {
    check_ssm_conv(true)
}

fn ssm_conv_fixture(channels: usize) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("history", DataType::Float32, static_shape([2, 2, 4]));
    let w = graph.create_named_value("weights", DataType::Float32, static_shape([channels, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 2]));
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::SSM_CONV,
        vec![Some(x), Some(w)],
        vec![y],
    );
    node.set_domain(ai_ggml::DOMAIN);
    graph.insert_node(node);
    graph
}

fn check_ssm_conv(metal: bool) -> anyhow::Result<()> {
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let (bytes, model) = encode_checked_gguf(&ssm_conv_fixture(2))?;
    assert!(
        model.functions[0]
            .node
            .iter()
            .any(|node| node.op_type == "CausalConvWithState")
    );
    let builder = InferenceSession::builder().model_bytes(bytes);
    let mut session = if metal {
        builder.execution_provider(strict_metal(cpu)?).build()?
    } else {
        builder.execution_provider(cpu).build()?
    };
    let x = Tensor::from_f32(
        &[2, 2, 4],
        &[
            1., 2., 4., 8., -1., 0., 2., 3., 3., 1., 0., 5., 3., 4., 0., -1.,
        ],
    )?;
    let weights = Tensor::from_f32(&[2, 3], &[1., -2., 3., -4., 0., 2.])?;
    let result = session.run(&[("history", &x), ("weights", &weights)])?;
    assert_eq!(
        result[0].to_vec_f32(),
        [9., 8., 18., 6., 1., -12., 16., -18.]
    );
    Ok(())
}

#[test]
fn ggml_ssm_conv_rejects_mismatched_channels() -> anyhow::Result<()> {
    let result = InferenceSession::builder()
        .model_graph(ssm_conv_fixture(3), Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build();
    let Err(error) = result else {
        panic!("expected SsmConv to reject mismatched channel counts");
    };
    assert!(
        error
            .to_string()
            .contains("SsmConv X and weights channel counts must match, got 2 and 3"),
        "{error}"
    );
    Ok(())
}

fn encode_gguf_scan(graph: &Graph) -> anyhow::Result<Vec<u8>> {
    use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
    use prost::Message;
    let bytes = encode_gguf_model(&Model::new(graph))?;
    let model = ModelProto::decode(bytes.as_slice())?;
    let [function] = model.functions.as_slice() else {
        anyhow::bail!("expected one pkg.gguf function for the Scan wire operator");
    };
    assert_eq!(function.domain, "pkg.gguf");
    assert!(function.node.iter().any(|node| {
        node.op_type == "Scan"
            && node
                .attribute
                .iter()
                .any(|attr| attr.name == "body" && attr.g.is_some())
    }));
    Ok(bytes)
}

#[test]
fn ggml_ssm_scan_cpu() -> anyhow::Result<()> {
    check_ssm_scan(false, false)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_ssm_scan_metal() -> anyhow::Result<()> {
    check_ssm_scan(true, false)
}

#[test]
fn gguf_local_ssm_scan_cpu() -> anyhow::Result<()> {
    check_ssm_scan(false, true)
}

fn check_ssm_scan(metal: bool, local_function: bool) -> anyhow::Result<()> {
    const TOKENS: usize = 3;
    const HEADS: usize = 4;
    const GROUPS: usize = 2;
    const BATCH: usize = 2;
    const WIDTH: usize = 2;
    let cases = [(2, 1, false), (1, 2, false), (1, 4, false), (1, 4, true)];
    for (decay_width, snapshots, symbolic) in cases {
        if metal && symbolic {
            continue;
        }
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let kept = snapshots.min(TOKENS);
        let tokens = nxrt_ir::Dim::Symbolic(graph.intern_symbol("tokens"));
        let bank: Vec<_> = (1..=BATCH * HEADS * WIDTH)
            .map(|i| i as f32 * 0.1)
            .collect();
        let x: Vec<_> = (1..=BATCH * TOKENS * HEADS)
            .map(|i| i as f32 * 0.05)
            .collect();
        let dt: Vec<_> = x.iter().map(|x| x - 0.5).collect();
        let a: Vec<_> = (1..=HEADS * decay_width)
            .map(|i| -0.125 * i as f32)
            .collect();
        let b: Vec<_> = (1..=BATCH * TOKENS * GROUPS * WIDTH)
            .map(|i| i as f32 * 0.025)
            .collect();
        let c: Vec<_> = b.iter().map(|x| 1. - x).collect();
        let mut ids = Vec::new();
        let mut tensors = Vec::new();
        for (name, shape, values) in [
            ("bank", vec![BATCH, HEADS, 1, WIDTH], &bank),
            ("x", vec![BATCH, TOKENS, HEADS, 1], &x),
            ("dt", vec![BATCH, TOKENS, HEADS], &dt),
            ("a", vec![HEADS, decay_width], &a),
            ("b", vec![BATCH, TOKENS, GROUPS, WIDTH], &b),
            ("c", vec![BATCH, TOKENS, GROUPS, WIDTH], &c),
        ] {
            let mut dims = static_shape(shape.iter().copied());
            if symbolic && matches!(name, "x" | "dt" | "b" | "c") {
                dims[1] = tokens;
            }
            let id = graph.create_named_value(name, DataType::Float32, dims);
            graph.add_input(id);
            ids.push(Some(id));
            tensors.push((name, Tensor::from_f32(&shape, values)?));
        }
        let slots = graph.create_named_value("slots", DataType::Int32, static_shape([BATCH]));
        graph.add_input(slots);
        ids.push(Some(slots));
        let mut y_shape = static_shape([BATCH, TOKENS, HEADS, 1]);
        let mut state_shape = static_shape([kept, BATCH, HEADS, 1, WIDTH]);
        if symbolic {
            y_shape[1] = tokens;
            state_shape[0] = nxrt_ir::Dim::Symbolic(graph.intern_symbol("kept_snapshots"));
        }
        let y = graph.create_named_value("y", DataType::Float32, y_shape);
        let state = graph.create_named_value("states", DataType::Float32, state_shape);
        graph.add_output(y);
        graph.add_output(state);
        let mut scan = Node::new(NodeId(0), ai_ggml::SSM_SCAN, ids, vec![y, state]);
        scan.set_domain(ai_ggml::DOMAIN);
        scan.attributes
            .insert("snapshot_count".into(), Attribute::Int(snapshots as i64));
        graph.insert_node(scan);
        let build = || -> anyhow::Result<InferenceSession> {
            let cpu = Arc::new(CpuExecutionProvider::new()?);
            let builder = if local_function {
                InferenceSession::builder().model_bytes(encode_gguf_scan(&graph)?)
            } else {
                InferenceSession::builder().model_graph(graph.clone(), Arc::new(Default::default()))
            };
            if metal {
                Ok(builder.execution_provider(strict_metal(cpu)?).build()?)
            } else {
                Ok(builder.execution_provider(cpu).build()?)
            }
        };
        let slots = |indices: [i32; BATCH]| {
            Tensor::from_raw(
                DataType::Int32,
                vec![BATCH],
                &indices
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
        };
        let mut feeds: Vec<_> = tensors.iter().map(|(name, value)| (*name, value)).collect();
        if snapshots == 1 {
            let invalid = slots([-1, 0])?;
            let mut invalid_feeds = feeds.clone();
            invalid_feeds.push(("slots", &invalid));
            let Err(error) = build()?.run(&invalid_feeds) else {
                panic!("accepted a negative SsmScan state slot");
            };
            assert!(
                error.to_string().to_lowercase().contains("index"),
                "{error}"
            );
        }
        let reverse_slots = slots([1, 0])?;
        feeds.push(("slots", &reverse_slots));
        let result = build()?.run(&feeds)?;
        let mut expected_y = [0.; BATCH * TOKENS * HEADS];
        let mut expected_s = vec![0.; kept * BATCH * HEADS * WIDTH];
        for batch in 0..BATCH {
            for head in 0..HEADS {
                for w in 0..WIDTH {
                    let mut state = bank[((1 - batch) * HEADS + head) * WIDTH + w];
                    for token in 0..TOKENS {
                        let xi = (batch * TOKENS + token) * HEADS + head;
                        let gi = ((batch * TOKENS + token) * GROUPS + head / (HEADS / GROUPS))
                            * WIDTH
                            + w;
                        let step = dt[xi].exp().ln_1p();
                        state = state * (step * a[head * decay_width + w % decay_width]).exp()
                            + b[gi] * x[xi] * step;
                        expected_y[xi] += state * c[gi];
                        let age = TOKENS - 1 - token;
                        if age < kept {
                            expected_s[((age * BATCH + batch) * HEADS + head) * WIDTH + w] = state;
                        }
                    }
                }
            }
        }
        for (output, expected) in result.iter().zip([expected_y.as_slice(), &expected_s]) {
            let actual = output.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2e-6,
                    "actual {actual}, expected {expected}, snapshots {snapshots}, Metal {metal}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_rwkv_and_gated_linear_cpu() -> anyhow::Result<()> {
    check_rwkv_and_gated_linear(false, false)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_rwkv_and_gated_linear_metal() -> anyhow::Result<()> {
    check_rwkv_and_gated_linear(true, false)
}

#[test]
fn gguf_local_rwkv_and_gated_linear_cpu() -> anyhow::Result<()> {
    check_rwkv_and_gated_linear(false, true)
}

fn check_rwkv_and_gated_linear(metal: bool, local_function: bool) -> anyhow::Result<()> {
    const B: usize = 2;
    const T: usize = 2;
    const H: usize = 2;
    const D: usize = 16;
    const N: usize = B * T * H * D;
    const S: usize = B * H * D * D;
    let fixture = |i: usize, seed: usize| (((i * 3 + seed) % 13) as f32 - 6.) * 0.125;
    for op in [
        ai_ggml::RWKV_WKV6,
        ai_ggml::RWKV_WKV7,
        ai_ggml::GATED_LINEAR_ATTN,
    ] {
        let v6 = op == ai_ggml::RWKV_WKV6;
        let v7 = op == ai_ggml::RWKV_WKV7;
        let width = [B, T, H, D];
        let state_shape = [B, H, D, D];
        let seq = |seed| (0..N).map(|i| fixture(i, seed)).collect::<Vec<_>>();
        let (k, v, q, a, b) = (seq(1), seq(2), seq(3), seq(5), seq(6));
        let decay: Vec<_> = (0..N).map(|i| 0.75 + fixture(i, 4) * 0.25).collect();
        let bonus: Vec<_> = (0..H * D).map(|i| fixture(i, 7)).collect();
        let state: Vec<_> = (0..S).map(|i| fixture(i, 8)).collect();

        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let mut tensors = Vec::new();
        let mut ids = Vec::new();
        let order: &[(&str, &[usize], &[f32])] = if v6 {
            &[
                ("k", &width, &k),
                ("v", &width, &v),
                ("r", &width, &q),
                ("bonus", &[H, D], &bonus),
                ("decay", &width, &decay),
                ("state", &state_shape, &state),
            ]
        } else if v7 {
            &[
                ("r", &width, &q),
                ("decay", &width, &decay),
                ("k", &width, &k),
                ("v", &width, &v),
                ("a", &width, &a),
                ("b", &width, &b),
                ("state", &state_shape, &state),
            ]
        } else {
            &[
                ("k", &width, &k),
                ("v", &width, &v),
                ("q", &width, &q),
                ("decay", &width, &decay),
                ("state", &state_shape, &state),
            ]
        };
        for &(name, shape, values) in order {
            let id = graph.create_named_value(
                name,
                DataType::Float32,
                static_shape(shape.iter().copied()),
            );
            graph.add_input(id);
            ids.push(Some(id));
            tensors.push((name, Tensor::from_f32(shape, values)?));
        }
        let y = graph.create_named_value("y", DataType::Float32, static_shape(width));
        let present =
            graph.create_named_value("present", DataType::Float32, static_shape(state_shape));
        graph.add_output(y);
        graph.add_output(present);
        let mut node = Node::new(NodeId(0), op, ids, vec![y, present]);
        node.set_domain(ai_ggml::DOMAIN);
        if !v6 && !v7 {
            node.attributes
                .insert("scale".into(), Attribute::Float(0.5));
        }
        let id = graph.insert_node(node);
        if !metal && op == ai_ggml::GATED_LINEAR_ATTN {
            let mut invalid = graph.clone();
            invalid.node_mut(id).attributes_mut().remove("scale");
            let loaded = InferenceSession::builder()
                .model_graph(invalid, Arc::new(Default::default()))
                .execution_provider(Arc::new(CpuExecutionProvider::new()?))
                .build();
            let Err(error) = loaded else {
                panic!("GatedLinearAttn accepted a missing scale");
            };
            assert!(
                error
                    .to_string()
                    .contains("finite FLOAT GatedLinearAttn scale"),
                "{error}"
            );
        }
        let cpu = Arc::new(CpuExecutionProvider::new()?);
        let builder = if local_function {
            InferenceSession::builder().model_bytes(encode_gguf_scan(&graph)?)
        } else {
            InferenceSession::builder().model_graph(graph, Arc::new(Default::default()))
        };
        let mut session = if metal {
            builder.execution_provider(strict_metal(cpu)?).build()?
        } else {
            builder.execution_provider(cpu).build()?
        };
        let feeds: Vec<_> = tensors.iter().map(|(n, t)| (*n, t)).collect();
        let result = session.run(&feeds)?;
        let mut want_y = [0.; N];
        let mut want_s = state;
        for batch in 0..B {
            for token in 0..T {
                for head in 0..H {
                    let start = ((batch * T + token) * H + head) * D;
                    let base = (batch * H + head) * D * D;
                    for j in 0..D {
                        let correction: f32 = if v7 {
                            (0..D)
                                .map(|i| want_s[base + i * D + j] * a[start + i])
                                .sum()
                        } else {
                            0.
                        };
                        for i in 0..D {
                            let at = base + i * D + j;
                            let old = want_s[at];
                            let kv = k[start + i] * v[start + j];
                            let mut next = old * decay[start + i] + kv;
                            let read = if v6 {
                                old + kv * bonus[head * D + i]
                            } else if v7 {
                                next += correction * b[start + i];
                                next
                            } else {
                                next * 0.5
                            };
                            want_s[at] = next;
                            want_y[start + j] += read * q[start + i];
                        }
                    }
                }
            }
        }
        for (output, expected) in result.iter().zip([want_y.as_slice(), &want_s]) {
            let values = output.to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (actual, expected) in values.into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2e-6,
                    "{op}: got {actual}, expected {expected}, Metal {metal}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_attention_max_bias_cpu() -> anyhow::Result<()> {
    check_attention_max_bias(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_attention_max_bias_metal() -> anyhow::Result<()> {
    check_attention_max_bias(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_attention_max_bias(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    for (indexed, bias) in [(false, false), (false, true), (true, true)] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let mut ports = Vec::new();
        let mut input = |name, dtype, dims: &[usize], value| {
            let id = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
            graph.add_input(id);
            ports.push((name, value));
            Some(id)
        };
        let q = input(
            "q",
            DataType::Float32,
            &[1, 3, 1, 4],
            Tensor::from_f32(&[1, 3, 1, 4], &[0.; 12])?,
        );
        let k = input(
            "k",
            DataType::Float32,
            &[1, 1, 3, 4],
            Tensor::from_f32(&[1, 1, 3, 4], &[0.; 12])?,
        );
        let v = input(
            "v",
            DataType::Float32,
            &[1, 1, 3, 4],
            Tensor::from_f32(
                &[1, 1, 3, 4],
                &[2., 0., 0., 0., 8., 0., 0., 0., 99., 0., 0., 0.],
            )?,
        );
        let last = if indexed { 10. } else { f32::NEG_INFINITY };
        let mask = input(
            "mask",
            DataType::Float32,
            &[1, 1, 1, 3],
            Tensor::from_f32(&[1, 1, 1, 3], &[0., if bias { 1. } else { 2. }, last])?,
        );
        let mut inputs = vec![q, k, v, mask];
        let int_tensor = |shape: &[usize], values: [i32; 3]| {
            Tensor::from_raw(
                DataType::Int32,
                shape.to_vec(),
                &values
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
        };
        if indexed {
            inputs.push(input(
                "rows",
                DataType::Int32,
                &[1, 3],
                int_tensor(&[1, 3], [0, 1, -1])?,
            ));
        }
        if bias {
            inputs.push(input(
                "bias",
                DataType::Float32,
                &[1, 3, 1, 2],
                Tensor::from_f32(&[1, 3, 1, 2], &[0., 1., 0., 1., 0., 1.])?,
            ));
            inputs.push(input(
                "bins",
                DataType::Int32,
                &[1, 1, 3],
                int_tensor(&[1, 1, 3], [0, 1, 0])?,
            ));
        }
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 3, 1, 4]));
        graph.add_output(y);
        let mut attention = Node::new(
            NodeId(0),
            if indexed {
                ai_ggml::FLASH_ATTN_EXT_ROWS
            } else {
                ai_ggml::FLASH_ATTN_EXT
            },
            inputs,
            vec![y],
        );
        attention.set_domain(ai_ggml::DOMAIN);
        attention
            .attributes
            .insert("scale".into(), Attribute::Float(1.));
        attention
            .attributes
            .insert("max_bias".into(), Attribute::Float(-1.));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &attention)
                .unwrap_err()
                .contains("finite nonnegative FLOAT")
        );
        attention
            .attributes
            .insert("max_bias".into(), Attribute::Float(4.));
        graph.insert_node(attention);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let feed: Vec<_> = ports.iter().map(|(n, t)| (*n, t)).collect();
        let result = session.run(&feed)?[0].to_vec_f32();
        assert_eq!(result.len(), 12);
        for (head, slope) in [0.25f32, 0.0625, 0.5].into_iter().enumerate() {
            let weight = (2. * slope).exp();
            let expected = (2. + 8. * weight) / (1. + weight);
            assert!(
                (result[4 * head] - expected).abs() < 2e-5,
                "head {head}: got {}, expected {expected}",
                result[4 * head]
            );
            assert_eq!(&result[4 * head + 1..4 * head + 4], &[0.; 3]);
        }
    }
    Ok(())
}

#[test]
fn ggml_skipped_expert_cpu() -> anyhow::Result<()> {
    check_skipped_experts(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_skipped_expert_cpu() -> anyhow::Result<()> {
    check_skipped_experts(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_skipped_expert_metal() -> anyhow::Result<()> {
    check_skipped_experts(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_skipped_experts(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    for (dtype, scaled) in [
        (DataType::Int32, false),
        (DataType::Int64, false),
        (DataType::Int32, true),
        (DataType::Int64, true),
    ] {
        let bank: Vec<u8> = [1, 2, 3, 4]
            .into_iter()
            .flat_map(|code| [0, 60].into_iter().chain([code; 32]))
            .collect();
        let mut graph = graph(bank, true, [2, 2, 32], 4, "gguf:q8_0");
        let [x, ids] = graph.inputs() else {
            anyhow::bail!("expected activation and route inputs");
        };
        let (x, ids) = (*x, *ids);
        graph.value_mut(ids).set_dtype(dtype);
        graph.value_mut(x).set_shape(static_shape([1, 2, 32]));
        if local_function && dtype == DataType::Int64 {
            let slots = nxrt_ir::Dim::Symbolic(graph.intern_symbol("slots"));
            let selections = nxrt_ir::Dim::Symbolic(graph.intern_symbol("selections"));
            graph.value_mut(x).set_dim(1, slots);
            graph.value_mut(ids).set_dim(1, selections);
        }
        if scaled {
            let scale =
                graph.create_named_value("weight_scale", DataType::Float32, static_shape([]));
            graph.add_input(scale);
            let node = graph.nodes().keys().next().unwrap();
            let mut projection = graph.node(node).clone();
            projection.op_type = ai_ggml::MUL_MAT_ID_EXT.into();
            projection.push_input(Some(scale));
            graph.replace_node(node, projection);
        }
        let compile = || -> anyhow::Result<_> {
            let builder = InferenceSession::builder().execution_provider(provider.clone());
            if local_function {
                use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
                use prost::Message;

                let bytes = encode_gguf_model(&Model::new(&graph))?;
                let proto = ModelProto::decode(bytes.as_slice())?;
                assert_eq!(proto.functions.len(), 1);
                assert_eq!(proto.functions[0].domain, "pkg.gguf");
                Ok(builder.model_bytes(bytes).build()?)
            } else {
                Ok(builder
                    .model_graph(graph.clone(), Arc::new(Default::default()))
                    .build()?)
            }
        };
        let x = Tensor::from_f32(
            &[1, 2, 32],
            &[2.; 32]
                .into_iter()
                .chain([f32::NAN; 32])
                .collect::<Vec<_>>(),
        )?;
        let route = |ids: [i32; 4]| -> anyhow::Result<Tensor> {
            Ok(if dtype == DataType::Int32 {
                Tensor::from_raw(
                    dtype,
                    vec![1, 4],
                    &ids.into_iter()
                        .flat_map(i32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )?
            } else {
                Tensor::from_i64(&[1, 4], &ids.map(i64::from))?
            })
        };
        let finite = Tensor::from_f32(&[], &[1.])?;
        let nan = Tensor::from_f32(&[], &[f32::NAN])?;
        let run = |session: &mut InferenceSession, ids: &Tensor, scale: &Tensor| {
            let mut feeds = vec![("x", &x), ("ids", ids)];
            if scaled {
                feeds.push(("weight_scale", scale));
            }
            session.run(&feeds)
        };
        let mut session = compile()?;
        for (routes, expected, scale) in [
            (
                [1, -1, 0, -1],
                [192., 256., 0., 0., 64., 128., 0., 0.],
                &finite,
            ),
            ([-1; 4], [0.; 8], &nan),
        ] {
            let ids = route(routes)?;
            let result = run(&mut session, &ids, scale)?;
            assert_eq!(
                result[0].to_vec_f32(),
                expected,
                "routes {routes:?}, {dtype:?}, scaled {scaled}"
            );
        }
        for invalid in [-2, 2] {
            let ids = route([invalid, -1, 0, -1])?;
            let Err(error) = run(&mut compile()?, &ids, &finite) else {
                panic!("accepted invalid route {invalid} with {dtype:?}");
            };
            assert!(
                error.to_string().contains("select a group in [0, 2)"),
                "{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_gated_delta_broadcast_cpu() -> anyhow::Result<()> {
    check_delta_broadcast(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_gated_delta_broadcast_metal() -> anyhow::Result<()> {
    check_delta_broadcast(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_delta_broadcast(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    for replay in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let mut ports = Vec::new();
        let mut inputs = Vec::new();
        let mut input = |name, dtype, shape: &[usize], value| {
            let id = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
            graph.add_input(id);
            inputs.push(Some(id));
            ports.push((name, value));
        };
        let q = [1., 2., 1., 3., 2., 2., 2., 3.];
        let v: Vec<_> = (1..=32).map(|i| i as f32 / 8.).collect();
        let pk = [0., 1., 1., 0.].repeat(4);
        let pv = [2., 4.].repeat(16);
        for (name, shape, values) in [
            ("q", &[2, 1, 4][..], &q[..]),
            ("k", &[1, 1, 4], &[1., 0., 0., 1.]),
            ("v", &[4, 1, 8], &v),
            ("state", &[4, 4, 2, 2], &[0.; 64]),
            ("decay", &[4, 1, 4], &[0.; 16]),
            ("beta", &[4, 1, 4], &[1.; 16]),
        ] {
            input(
                name,
                DataType::Float32,
                shape,
                Tensor::from_f32(shape, values)?,
            );
        }
        if replay {
            for (name, shape, values) in [
                ("pk", &[4, 1, 4][..], pk.as_slice()),
                ("pv", &[4, 1, 8], pv.as_slice()),
                ("pg", &[4, 1, 4], &[0.; 16]),
                ("pb", &[4, 1, 4], &[1.; 16]),
            ] {
                input(
                    name,
                    DataType::Float32,
                    shape,
                    Tensor::from_f32(shape, values)?,
                );
            }
            let counts: Vec<_> = [0i32, 1, 0, 1]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect();
            input(
                "counts",
                DataType::Int32,
                &[4],
                Tensor::from_raw(DataType::Int32, vec![4], &counts)?,
            );
        }
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4, 1, 8]));
        let state =
            graph.create_named_value("present", DataType::Float32, static_shape([4, 4, 2, 2]));
        graph.add_output(y);
        graph.add_output(state);
        let op = if replay {
            ai_ggml::GATED_DELTA_NET_REPLAY
        } else {
            ai_ggml::GATED_DELTA_NET
        };
        let mut node = Node::new(NodeId(0), op, inputs, vec![y, state]);
        node.set_domain(ai_ggml::DOMAIN);
        for (name, size) in [("num_heads", 4), ("q_num_heads", 2), ("k_num_heads", 2)] {
            node.attributes.insert(name.into(), Attribute::Int(size));
        }
        node.attributes.insert("scale".into(), Attribute::Float(1.));
        let mut invalid = node.clone();
        invalid
            .attributes
            .insert("k_num_heads".into(), Attribute::Int(3));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &invalid)
                .unwrap_err()
                .contains("positive divisor")
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let feeds: Vec<_> = ports.iter().map(|(name, tensor)| (*name, tensor)).collect();
        let result = session.run(&feeds)?;
        let mut expected_state = [0.; 64];
        let mut expected_y = [0.; 32];
        for batch in 0..4 {
            for head in 0..4 {
                let key = head % 2;
                let query = &q[(batch / 2 * 2 + head % 2) * 2..][..2];
                let y = (batch * 4 + head) * 2;
                let s = y * 2;
                for channel in 0..2 {
                    expected_state[s + key * 2 + channel] = v[y + channel];
                    expected_y[y + channel] = query[key] * v[y + channel];
                    if replay && batch % 2 == 1 {
                        expected_state[s + (1 - key) * 2 + channel] = pv[y + channel];
                        expected_y[y + channel] += query[1 - key] * pv[y + channel];
                    }
                }
            }
        }
        assert_eq!(result[0].to_vec_f32(), expected_y, "replay={replay}");
        assert_eq!(result[1].to_vec_f32(), expected_state, "replay={replay}");
    }
    Ok(())
}

#[test]
fn gguf_local_delta_attention_cpu() -> anyhow::Result<()> {
    check_delta_attention(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn gguf_local_delta_attention_metal() -> anyhow::Result<()> {
    check_delta_attention(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_delta_attention(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    for (vector, snapshots) in [
        (true, None),
        (true, Some(1)),
        (true, Some(2)),
        (false, Some(4)),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let q = [1., 0.5, 0., 1., 2., -1.];
        let k = [0.5, 1., 1., -0.5, 0.5, 0.5];
        let v = [1., 2., 3., -1., 0., 2.];
        let prior = [1., -1., 3., 2.];
        let beta = [0.5, 1., 0.25];
        let factors = if vector {
            vec![0.5, 0.25, 0.25, 0.5, 1., 0.5]
        } else {
            vec![0.5, 0.25, 1.]
        };
        let gates: Vec<_> = factors.iter().map(|x: &f32| x.ln()).collect();
        let gate_shape = if vector {
            vec![1, 3, 1, 2]
        } else {
            vec![1, 3, 1]
        };
        let mut feeds = Vec::new();
        let mut inputs = Vec::new();
        for (name, shape, values) in [
            ("q", &[1, 3, 2][..], &q[..]),
            ("k", &[1, 3, 2], &k),
            ("v", &[1, 3, 2], &v),
            ("prior", &[1, 1, 2, 2], &prior),
            ("gate", gate_shape.as_slice(), gates.as_slice()),
            ("beta", &[1, 3, 1], &beta),
        ] {
            let port = graph.create_named_value(
                name,
                DataType::Float32,
                static_shape(shape.iter().copied()),
            );
            graph.add_input(port);
            inputs.push(Some(port));
            feeds.push((name, Tensor::from_f32(shape, values)?));
        }
        let count = snapshots.unwrap_or(1).min(3);
        let state_shape = if snapshots.is_some() {
            vec![count, 1, 1, 2, 2]
        } else {
            vec![1, 1, 2, 2]
        };
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 3, 2]));
        let s = graph.create_named_value(
            "states",
            DataType::Float32,
            static_shape(state_shape.iter().copied()),
        );
        graph.add_output(y);
        graph.add_output(s);
        let mut node = Node::new(NodeId(0), ai_ggml::GATED_DELTA_NET, inputs, vec![y, s]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("scale".into(), Attribute::Float(0.5));
        if let Some(count) = snapshots {
            node.attributes
                .insert("snapshot_count".into(), Attribute::Int(count as i64));
        }
        let mut bad = node.clone();
        bad.attributes
            .insert("snapshot_count".into(), Attribute::Int(0));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &bad)
                .unwrap_err()
                .contains("positive INT32-sized integer")
        );
        graph.insert_node(node);
        let (bytes, model) = encode_checked_gguf(&graph)?;
        assert!(
            model.functions[0]
                .node
                .iter()
                .any(|node| node.op_type == "LinearAttention")
        );
        assert!(
            model.functions[0]
                .node
                .iter()
                .all(|node| node.op_type != "Scan")
        );
        let mut session = InferenceSession::builder()
            .model_bytes(bytes)
            .execution_provider(provider.clone())
            .build()?;
        let feeds: Vec<_> = feeds.iter().map(|(name, t)| (*name, t)).collect();
        let got = session.run(&feeds)?;
        assert_eq!(got[1].shape, state_shape);
        let mut expected_y = vec![0.; 6];
        let mut trajectory = Vec::new();
        let mut state = prior;
        for t in 0..3 {
            for j in 0..2 {
                let mut prediction = 0.;
                for i in 0..2 {
                    state[2 * i + j] *= factors[if vector { 2 * t + i } else { t }];
                    prediction += state[2 * i + j] * k[2 * t + i];
                }
                let error = beta[t] * (v[2 * t + j] - prediction);
                for i in 0..2 {
                    state[2 * i + j] += k[2 * t + i] * error;
                    expected_y[2 * t + j] += 0.5 * q[2 * t + i] * state[2 * i + j];
                }
            }
            trajectory.push(state);
        }
        let expected_s: Vec<_> = trajectory.into_iter().rev().take(count).flatten().collect();
        for (actual, expected) in got.iter().zip([expected_y, expected_s]) {
            let actual = actual.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "actual {a}, expected {b}, vector {vector}, snapshots {snapshots:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_f8_e4m3_all_codes_cpu() -> anyhow::Result<()> {
    check_f8_e4m3_codes(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_f8_e4m3_get_rows_cpu() -> anyhow::Result<()> {
    check_f8_e4m3_codes(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_f8_e4m3_all_codes_metal() -> anyhow::Result<()> {
    check_f8_e4m3_codes(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_f8_e4m3_codes(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_functions: bool,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let bank = graph.create_named_value("bank", DataType::Uint8, static_shape([256]));
    let indices = graph.create_named_value("ids", DataType::Int64, static_shape([3]));
    let decoded = graph.create_named_value("decoded", DataType::Float32, static_shape([2, 128]));
    let rows = graph.create_named_value("rows", DataType::Float32, static_shape([3, 128]));
    graph.add_input(bank);
    graph.add_input(indices);
    for (op, inputs, output) in [
        (ai_ggml::DEQUANTIZE, vec![Some(bank)], decoded),
        (ai_ggml::GET_ROWS, vec![Some(bank), Some(indices)], rows),
    ] {
        let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("format".into(), Attribute::String(b"gguf:f8_e4m3".to_vec()));
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![2, 128]));
        graph.insert_node(node);
        graph.add_output(output);
    }
    let builder = InferenceSession::builder().execution_provider(provider);
    let mut session = if local_functions {
        use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
        use prost::Message;

        let bytes = encode_gguf_model(&Model::new(&graph))?;
        let model = ModelProto::decode(bytes.as_slice())?;
        assert_eq!(model.functions.len(), 2);
        assert!(
            model
                .functions
                .iter()
                .all(|function| function.domain == "pkg.gguf")
        );
        builder.model_bytes(bytes).build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let bytes = (0..=u8::MAX).collect::<Vec<_>>();
    let data = Tensor::from_raw(DataType::Uint8, vec![256], &bytes)?;
    let ids = Tensor::from_i64(&[3], &[1, 0, 1])?;
    let result = session.run(&[("bank", &data), ("ids", &ids)])?;
    let selections = [
        bytes.clone(),
        [1, 0, 1]
            .into_iter()
            .flat_map(|row| bytes[128 * row..128 * (row + 1)].iter().copied())
            .collect(),
    ];
    for (output, codes) in result.iter().zip(selections) {
        let values = output.to_vec_f32();
        assert_eq!(values.len(), codes.len());
        for (value, code) in values.into_iter().zip(codes) {
            let magnitude = code & 127;
            if magnitude == 127 {
                assert!(value.is_nan(), "code {code:#04x} got {value}");
                continue;
            }
            let exponent = i32::from(magnitude / 8);
            let mantissa = f32::from(magnitude % 8);
            let magnitude = if exponent == 0 {
                mantissa / 512.0
            } else {
                (1.0 + mantissa / 8.0) * 2.0_f32.powi(exponent - 7)
            };
            let expected = if code & 128 == 0 {
                magnitude
            } else {
                -magnitude
            };
            assert_eq!(value.to_bits(), expected.to_bits(), "code {code:#04x}");
        }
    }
    Ok(())
}

#[test]
fn ggml_hyper_connections_cpu() -> anyhow::Result<()> {
    check_hyper_connections(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_hyper_connections_cpu() -> anyhow::Result<()> {
    check_hyper_connections(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_hyper_connections_metal() -> anyhow::Result<()> {
    check_hyper_connections(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_hyper_connections(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    const T: usize = 2;
    const D: usize = 2;
    const EPS: f32 = 0.0625;
    for (lanes, count) in [(2, 1), (4, 3)] {
        let packed = lanes * (lanes + 2);
        let v: Vec<_> = (0..T * lanes * D).map(|i| i as f32 / 8. - 1.).collect();
        let x: Vec<_> = (0..T * D).map(|i| i as f32 / 4. - 0.5).collect();
        let mix: Vec<_> = (0..T * packed)
            .map(|i| ((i * 3 % 13) as f32 - 6.) * 0.125)
            .collect();
        let base: Vec<_> = (0..packed)
            .map(|i| ((i * 7 % 11) as f32 - 5.) * 0.0625)
            .collect();
        let weights: Vec<_> = (0..T * lanes).map(|i| (i + 1) as f32 / 16.).collect();
        let gates: Vec<_> = (0..T * lanes * D)
            .map(|i| ((i * 3 % 11) as f32 - 5.) * 0.25)
            .collect();
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let mut feeds = Vec::new();
        let mut input = |name, shape: &[usize], values: &[f32]| -> anyhow::Result<ValueId> {
            let id = graph.create_named_value(
                name,
                DataType::Float32,
                static_shape(shape.iter().copied()),
            );
            graph.add_input(id);
            feeds.push((name, Tensor::from_f32(shape, values)?));
            Ok(id)
        };
        let vx = input("residual", &[T, lanes, D], &v)?;
        let xx = input("x", &[T, D], &x)?;
        let mx = input("mix", &[T, packed], &mix)?;
        let bx = input("base", &[packed], &base)?;
        let sx = input("scale", &[3], &[8., 4., 0.5])?;
        let wx = input("weights", &[T, lanes], &weights)?;
        let gx = input("gates", &[T, lanes, D], &gates)?;
        let mut add =
            |op, name, inputs: &[ValueId], shape: &[usize], attrs: &[(&str, Attribute)]| {
                let id = graph.create_named_value(
                    name,
                    DataType::Float32,
                    static_shape(shape.iter().copied()),
                );
                let mut node = Node::new(
                    NodeId(0),
                    op,
                    inputs.iter().copied().map(Some).collect(),
                    vec![id],
                );
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes.extend(
                    attrs
                        .iter()
                        .map(|(name, value)| ((*name).into(), value.clone())),
                );
                graph.insert_node(node);
                graph.add_output(id);
                id
            };
        let comb = add(
            ai_ggml::DSV4_HC_COMB,
            "comb",
            &[mx, sx, bx],
            &[T, lanes, lanes],
            &[
                ("epsilon", Attribute::Float(EPS)),
                ("iterations", Attribute::Int(count)),
            ],
        );
        add(ai_ggml::DSV4_HC_PRE, "pre", &[vx, wx], &[T, D], &[]);
        add(
            ai_ggml::DSV4_HC_PRE_GATED,
            "gated",
            &[vx, gx],
            &[T, D],
            &[("scale", Attribute::Float(0.5))],
        );
        add(
            ai_ggml::DSV4_HC_POST,
            "post",
            &[xx, vx, wx, comb],
            &[T, lanes, D],
            &[],
        );
        add(
            ai_ggml::DSV4_HC_POST,
            "identity",
            &[xx, vx, wx],
            &[T, lanes, D],
            &[],
        );
        let builder = InferenceSession::builder().execution_provider(provider.clone());
        let mut session = if local_function {
            let (bytes, model) = encode_checked_gguf(&graph)?;
            if count > 1 {
                assert!(
                    model
                        .functions
                        .iter()
                        .any(|function| function.node.iter().any(|node| node.op_type == "Loop"))
                );
            }
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let feeds: Vec<_> = feeds.iter().map(|(name, t)| (*name, t)).collect();
        let output = session.run(&feeds)?;
        let mut want_comb = vec![0.; T * lanes * lanes];
        let mut want_pre = vec![0.; T * D];
        let mut want_gated = vec![0.; T * D];
        let mut want_post = vec![0.; T * lanes * D];
        let mut want_identity = vec![0.; T * lanes * D];
        for t in 0..T {
            let m = &mut want_comb[t * lanes * lanes..(t + 1) * lanes * lanes];
            for (i, y) in m.iter_mut().enumerate() {
                *y = (0.5 * mix[t * packed + 2 * lanes + i] + base[2 * lanes + i]).exp();
            }
            for row in m.chunks_exact_mut(lanes) {
                let total: f32 = row.iter().sum();
                for lane in row {
                    *lane = *lane / total + EPS;
                }
            }
            for iteration in 0..count {
                if iteration != 0 {
                    for row in m.chunks_exact_mut(lanes) {
                        let total = EPS + row.iter().sum::<f32>();
                        for lane in row {
                            *lane /= total;
                        }
                    }
                }
                for dst in 0..lanes {
                    let total = EPS + (0..lanes).map(|src| m[src * lanes + dst]).sum::<f32>();
                    for src in 0..lanes {
                        m[src * lanes + dst] /= total;
                    }
                }
            }
            for i in 0..D {
                for dst in 0..lanes {
                    let index = (t * lanes + dst) * D + i;
                    let weighted = x[t * D + i] * weights[t * lanes + dst];
                    want_pre[t * D + i] += v[index] * weights[t * lanes + dst];
                    want_gated[t * D + i] += 0.5 * v[index] / (1. + (-gates[index]).exp());
                    want_identity[index] = weighted + v[index];
                    want_post[index] = weighted
                        + (0..lanes)
                            .map(|src| v[(t * lanes + src) * D + i] * m[src * lanes + dst])
                            .sum::<f32>();
                }
            }
        }
        for (actual, expected) in
            output
                .iter()
                .zip([want_comb, want_pre, want_gated, want_post, want_identity])
        {
            let actual = actual.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.into_iter().zip(expected) {
                assert!(
                    (a - b).abs() < 2e-6,
                    "got {a}, expected {b}, streams {lanes}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_hyper_connection_bfloat16_cpu() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let dtype = DataType::BFloat16;
    let x = graph.create_named_value("x", dtype, static_shape([1, 2, 2]));
    let w = graph.create_named_value("w", dtype, static_shape([1, 2]));
    let y = graph.create_named_value("y", dtype, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::DSV4_HC_PRE,
        vec![Some(x), Some(w)],
        vec![y],
    );
    node.set_domain(ai_ggml::DOMAIN);
    let mut invalid = graph.clone();
    invalid.value_mut(w).set_shape(static_shape([1, 3]));
    assert!(
        ai_ggml::lower(&mut invalid, &node)
            .unwrap_err()
            .contains("match X token and stream axes")
    );
    graph.insert_node(node);
    let encode = |values: &[f32]| {
        values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    let x = Tensor::from_raw(dtype, vec![1, 2, 2], &encode(&[1., 2., 3., 4.]))?;
    let w = Tensor::from_raw(dtype, vec![1, 2], &encode(&[0.5, 0.25]))?;
    let got = session.run(&[("x", &x), ("w", &w)])?;
    assert_eq!(got[0].dtype, dtype);
    assert_eq!(got[0].as_bytes(), encode(&[1.25, 2.]));
    Ok(())
}

#[test]
fn ggml_sparse_attention_cpu() -> anyhow::Result<()> {
    check_sparse_attention(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_sparse_attention_metal() -> anyhow::Result<()> {
    check_sparse_attention(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_sparse_attention(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    for packed in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let q = graph.create_named_value("q", DataType::Float32, static_shape([4, 1, 2, 32]));
        let k = if packed {
            graph.create_named_value("k", DataType::Uint8, static_shape([8 * 34]))
        } else {
            graph.create_named_value("k", DataType::Float32, static_shape([4, 2, 32]))
        };
        let w = graph.create_named_value("w", DataType::Float32, static_shape([4, 1, 2]));
        let m = graph.create_named_value("m", DataType::Float16, static_shape([2, 1, 2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4, 1, 2]));
        for port in [q, k, w, m] {
            graph.add_input(port);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::LIGHTNING_INDEXER,
            vec![Some(q), Some(k), Some(w), Some(m)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        if packed {
            node.attributes
                .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![4, 2, 32]));
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let q = Tensor::from_f32(
            &[4, 1, 2, 32],
            &[1.; 32]
                .into_iter()
                .chain([-1.; 32])
                .cycle()
                .take(256)
                .collect::<Vec<_>>(),
        )?;
        let codes = [1i8, -1, 2, -2, 3, -3, 4, -4];
        let k = if packed {
            let data: Vec<_> = codes
                .into_iter()
                .flat_map(|code| [0u8, 60].into_iter().chain([code as u8; 32]))
                .collect();
            Tensor::from_raw(DataType::Uint8, vec![data.len()], &data)?
        } else {
            Tensor::from_f32(
                &[4, 2, 32],
                &codes
                    .into_iter()
                    .flat_map(|code| [code as f32; 32])
                    .collect::<Vec<_>>(),
            )?
        };
        let w = Tensor::from_f32(&[4, 1, 2], &[0.5, 0.25].repeat(4))?;
        let m: Vec<_> = [0xbc00u16, 0xfc00, 0x4000, 0xc000]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let m = Tensor::from_raw(DataType::Float16, vec![2, 1, 2], &m)?;
        let result = session.run(&[("q", &q), ("k", &k), ("w", &w), ("m", &m)])?;
        assert_eq!(
            result[0].to_vec_f32(),
            [
                15.,
                f32::NEG_INFINITY,
                34.,
                14.,
                47.,
                f32::NEG_INFINITY,
                66.,
                30.
            ]
        );
    }

    for (with_blocks, with_scores, with_extra) in [
        (false, false, false),
        (false, true, true),
        (true, true, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let mut inputs = Vec::new();
        let mut feeds = Vec::new();
        let mut bind = |name, dtype, shape: &[usize], tensor| {
            let port = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
            graph.add_input(port);
            inputs.push(Some(port));
            feeds.push((name, tensor));
        };
        let ids = |shape: &[usize], values: &[i32]| {
            Tensor::from_raw(
                DataType::Int32,
                shape.to_vec(),
                &values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        let mask = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9.];
        let half = [
            0x0000u16, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4880,
        ];
        let dtype = if with_blocks {
            DataType::Float16
        } else {
            DataType::Float32
        };
        let mask_tensor = if with_blocks {
            let data: Vec<_> = half.into_iter().flat_map(u16::to_le_bytes).collect();
            Tensor::from_raw(dtype, vec![1, 1, 2, 5], &data)?
        } else {
            Tensor::from_f32(&[1, 1, 2, 5], &mask)?
        };
        bind("mask", dtype, &[1, 1, 2, 5], mask_tensor);
        let picks = [0, 1, 1, 8, -1, 2, 0, 1, 2, 3, -1, 7, 4, 1, 0, 2];
        bind(
            "picks",
            DataType::Int32,
            &[1, 1, 4, 4],
            ids(&[1, 1, 4, 4], &picks)?,
        );
        let scores = [
            1.,
            f32::NEG_INFINITY,
            0.,
            1.,
            0.,
            f32::NAN,
            1.,
            2.,
            3.,
            f32::NAN,
            1.,
            0.,
        ];
        if with_scores {
            bind(
                "scores",
                DataType::Float32,
                &[1, 1, 4, 3],
                Tensor::from_f32(&[1, 1, 4, 3], &scores)?,
            );
        }
        let blocks = [0, 2, 1, 5, 3, -1];
        if with_blocks {
            bind("blocks", DataType::Int32, &[3, 2], ids(&[3, 2], &blocks)?);
        }
        let extra = [4, -1, 4, 6, 1, 1, -1, 4];
        if with_extra {
            bind(
                "extra",
                DataType::Int32,
                &[1, 1, 4, 2],
                ids(&[1, 1, 4, 2], &extra)?,
            );
        }
        if with_extra && !with_blocks {
            inputs.insert(3, None);
        }
        let y = graph.create_named_value("y", dtype, static_shape([1, 1, 4, 5]));
        graph.add_output(y);
        let pick_width = if with_blocks { 8 } else { 4 };
        let capacity = pick_width + if with_extra { 2 } else { 0 } + 1;
        for (op, name, dtype) in [
            (ai_ggml::TOP_K_ROWS, "rows", DataType::Int32),
            (ai_ggml::TOP_K_ROWS_MASK, "visibility", dtype),
        ] {
            let out = graph.create_named_value(name, dtype, static_shape([1, 1, 4, capacity]));
            let mut node = Node::new(NodeId(0), op, inputs[1..].to_vec(), vec![out]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .insert("num_cells".into(), Attribute::Int(5));
            node.attributes
                .insert("capacity".into(), Attribute::Int(capacity as i64));
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("capacity".into(), Attribute::Int(1));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("must be at least")
            );
            graph.insert_node(node);
            graph.add_output(out);
        }
        let mut node = Node::new(NodeId(0), ai_ggml::TOP_K_MASK, inputs, vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        let mask_id = node.inputs()[0].unwrap();
        let mut invalid = graph.clone();
        invalid
            .value_mut(mask_id)
            .set_shape(static_shape([1, 1, 3, 5]));
        assert!(
            ai_ggml::lower(&mut invalid, &node)
                .unwrap_err()
                .contains("row extents must divide")
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let feeds: Vec<_> = feeds.iter().map(|(n, t)| (*n, t)).collect();
        let output = session.run(&feeds)?;
        let mut expected = [f32::NEG_INFINITY; 20];
        for row in 0..4 {
            let mut keep = |cell: i32| {
                if (0..5).contains(&cell) {
                    expected[row * 5 + cell as usize] = mask[(row % 2) * 5 + cell as usize];
                }
            };
            for &pick in &picks[4 * row..4 * (row + 1)] {
                if !(0..if with_scores { 3 } else { 5 }).contains(&pick)
                    || (with_scores
                        && scores[row * 3 + pick as usize].partial_cmp(&f32::NEG_INFINITY)
                            != Some(std::cmp::Ordering::Greater))
                {
                    continue;
                }
                if with_blocks {
                    for &cell in &blocks[2 * pick as usize..2 * (pick as usize + 1)] {
                        keep(cell);
                    }
                } else {
                    keep(pick);
                }
            }
            if with_extra {
                for &cell in &extra[2 * row..2 * (row + 1)] {
                    keep(cell);
                }
            }
        }
        let mut expected_rows = vec![-1; 4 * capacity];
        for row in 0..4 {
            let mut sorted = picks[4 * row..4 * (row + 1)].to_vec();
            sorted.sort_unstable();
            let block_width = if with_blocks { 2 } else { 1 };
            for (slot, pick) in sorted.into_iter().enumerate() {
                if !(0..if with_scores { 3 } else { 5 }).contains(&pick)
                    || (with_scores
                        && scores[row * 3 + pick as usize].partial_cmp(&f32::NEG_INFINITY)
                            != Some(std::cmp::Ordering::Greater))
                {
                    continue;
                }
                for offset in 0..block_width {
                    let cell = if with_blocks {
                        blocks[2 * pick as usize + offset]
                    } else {
                        pick
                    };
                    if (0..5).contains(&cell) {
                        expected_rows[row * capacity + slot * block_width + offset] = cell;
                    }
                }
            }
            if with_extra {
                for slot in 0..2 {
                    let cell = extra[2 * row + slot];
                    if (0..5).contains(&cell) {
                        expected_rows[row * capacity + pick_width + slot] = cell;
                    }
                }
            }
        }
        let expected_rows_bytes: Vec<_> = expected_rows
            .iter()
            .flat_map(|&v: &i32| v.to_le_bytes())
            .collect();
        assert_eq!(output[1].as_bytes(), expected_rows_bytes);
        if with_blocks {
            let bits: Vec<_> = expected_rows
                .iter()
                .flat_map(|&cell| (if cell < 0 { 0xfc00u16 } else { 0 }).to_le_bytes())
                .collect();
            assert_eq!(output[2].as_bytes(), bits);
        } else {
            let mask: Vec<_> = expected_rows
                .iter()
                .map(|&cell| if cell < 0 { f32::NEG_INFINITY } else { 0. })
                .collect();
            assert_eq!(output[2].to_vec_f32(), mask);
        }
        if with_blocks {
            let bytes: Vec<_> = expected
                .into_iter()
                .flat_map(|x| {
                    (if x.is_infinite() {
                        0xfc00
                    } else {
                        half[x as usize]
                    })
                    .to_le_bytes()
                })
                .collect();
            assert_eq!(output[0].as_bytes(), bytes);
        } else {
            assert_eq!(
                output[0].to_vec_f32(),
                expected,
                "blocks={with_blocks}, scores={with_scores}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_grouped_topk_rows_cpu() -> anyhow::Result<()> {
    check_grouped_topk_rows(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_grouped_topk_rows_cpu() -> anyhow::Result<()> {
    check_grouped_topk_rows(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_grouped_topk_rows_metal() -> anyhow::Result<()> {
    check_grouped_topk_rows(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_grouped_topk_rows(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let mut ports = Vec::new();
    let mut input = |name, dtype, shape: &[usize], tensor| {
        let value = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
        graph.add_input(value);
        ports.push((name, tensor));
        Some(value)
    };
    let int = |shape: &[usize], values: &[i32]| {
        let data: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Int32, shape.to_vec(), &data)
    };
    let picks = input(
        "picks",
        DataType::Int32,
        &[1, 1, 3, 3],
        int(&[1, 1, 3, 3], &[2, 0, 2, 3, 1, -1, 3, 2, 0])?,
    );
    let scores = input(
        "scores",
        DataType::Float32,
        &[1, 1, 3, 4],
        Tensor::from_f32(
            &[1, 1, 3, 4],
            &[
                1.,
                0.,
                1.,
                1.,
                0.,
                1.,
                0.,
                f32::NEG_INFINITY,
                f32::NAN,
                1.,
                f32::NEG_INFINITY,
                1.,
            ],
        )?,
    );
    let blocks = input(
        "blocks",
        DataType::Int32,
        &[4, 2],
        int(&[4, 2], &[5, 1, 2, -1, 1, 4, 0, 9])?,
    );
    let extra = input(
        "extra",
        DataType::Int32,
        &[1, 1, 3, 2],
        int(&[1, 1, 3, 2], &[6, 7, 8, -1, 7, 3])?,
    );
    let q = input(
        "q",
        DataType::Float32,
        &[1, 2, 3, 1],
        Tensor::from_f32(&[1, 2, 3, 1], &[0.; 6])?,
    );
    let k = input(
        "k",
        DataType::Float32,
        &[1, 2, 8, 1],
        Tensor::from_f32(&[1, 2, 8, 1], &[0.; 16])?,
    );
    let v_values: Vec<_> = (0..2)
        .flat_map(|h| (0..8).map(move |row| (10 * h + row) as f32))
        .collect();
    let v = input(
        "v",
        DataType::Float32,
        &[1, 2, 8, 1],
        Tensor::from_f32(&[1, 2, 8, 1], &v_values)?,
    );
    let table = input(
        "table",
        DataType::Float32,
        &[1, 2, 4, 2],
        Tensor::from_f32(&[1, 2, 4, 2], &[0., 0.5].repeat(8))?,
    );
    let bins = input(
        "bins",
        DataType::Int32,
        &[1, 4, 12],
        int(&[1, 4, 12], &[1; 48])?,
    );
    let sinks = input(
        "sinks",
        DataType::Float32,
        &[2],
        Tensor::from_f32(&[2], &[0.; 2])?,
    );
    let mut row_maps = Vec::new();
    for (op, name, dtype, rows) in [
        (ai_ggml::TOP_K_ROWS, "rows", DataType::Int32, 2),
        (ai_ggml::TOP_K_ROWS_MASK, "mask", DataType::Float32, 4),
        (ai_ggml::TOP_K_ROWS_MASK, "mask_half", DataType::Float16, 4),
    ] {
        let out = graph.create_named_value(name, dtype, static_shape([1, 1, rows, 12]));
        let mut node = Node::new(NodeId(0), op, vec![picks, scores, blocks, extra], vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        for (name, value) in [("num_cells", 8), ("group_size", 2), ("capacity", 12)] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        let mut invalid = node.clone();
        invalid
            .attributes
            .insert("capacity".into(), Attribute::Int(11));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &invalid)
                .unwrap_err()
                .contains("capacity must be at least 12")
        );
        graph.insert_node(node);
        graph.add_output(out);
        row_maps.push(Some(out));
    }
    let result =
        graph.create_named_value("attention", DataType::Float32, static_shape([1, 2, 3, 1]));
    graph.add_output(result);
    let mut attention = Node::new(
        NodeId(0),
        ai_ggml::FLASH_ATTN_EXT_GROUPED_ROWS,
        vec![q, k, v, row_maps[2], row_maps[0]],
        vec![result],
    );
    attention.set_domain(ai_ggml::DOMAIN);
    attention
        .attributes
        .insert("scale".into(), Attribute::Float(1.));
    attention
        .attributes
        .insert("group_size".into(), Attribute::Int(2));
    let mut invalid = attention.clone();
    invalid
        .attributes
        .insert("group_size".into(), Attribute::Int(1));
    assert!(
        ai_ggml::lower(&mut graph.clone(), &invalid)
            .unwrap_err()
            .contains("ceil(T/group_size)")
    );
    let biased = graph.create_named_value("biased", DataType::Float32, static_shape([1, 2, 3, 1]));
    graph.add_output(biased);
    let mut with_bias = attention.clone();
    with_bias.set_outputs(vec![Some(biased)]);
    with_bias.extend_inputs([table, bins, sinks]);
    with_bias
        .attributes
        .insert("max_bias".into(), Attribute::Float(2.));
    graph.insert_node(attention);
    graph.insert_node(with_bias);
    let builder = InferenceSession::builder().execution_provider(provider);
    let builder = if local_function {
        builder.model_bytes(encode_checked_gguf(&graph)?.0)
    } else {
        builder.model_graph(graph, Arc::new(Default::default()))
    };
    let mut session = builder.build()?;
    let feed: Vec<_> = ports.iter().map(|(n, t)| (*n, t)).collect();
    let actual = session.run(&feed)?;
    let expected = [
        5i32, 1, 2, -1, 1, 4, 6, 7, -1, -1, -1, -1, 0, -1, 7, 3, -1, -1, -1, -1, -1, -1, -1, -1,
    ];
    let bytes: Vec<_> = expected.into_iter().flat_map(i32::to_le_bytes).collect();
    assert_eq!(actual[0].as_bytes(), bytes);
    let visible: [&[usize]; 4] = [&[0, 1, 4, 5, 6, 7], &[2], &[0, 2, 3], &[]];
    let bits: Vec<_> = visible
        .iter()
        .flat_map(|row| (0..12).map(move |slot| if row.contains(&slot) { 0u16 } else { 0xfc00 }))
        .collect();
    let mask: Vec<_> = bits
        .iter()
        .map(|&b| if b == 0 { 0. } else { f32::NEG_INFINITY })
        .collect();
    assert_eq!(actual[1].to_vec_f32(), mask);
    assert_eq!(
        actual[2].as_bytes(),
        bits.into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let expected_attention = [4., 2., 10. / 3., 14., 12., 40. / 3.];
    assert_eq!(actual[3].shape, [1, 2, 3, 1]);
    for (a, b) in actual[3].to_vec_f32().into_iter().zip(expected_attention) {
        assert!(
            (a - b).abs() < 2e-6,
            "grouped attention produced {a}, expected {b}"
        );
    }
    for (index, output) in actual[4].to_vec_f32().into_iter().enumerate() {
        let count = [6., 1., 3.][index % 3];
        let bias = [0.25_f32, 0.125][index / 3].exp();
        let wanted = expected_attention[index] * (count * bias) / (1. + count * bias);
        assert!(
            (output - wanted).abs() < 2e-6,
            "grouped attention with bias and sinks got {output}, expected {wanted}"
        );
    }
    Ok(())
}

#[test]
fn ggml_solve_tri_cpu() -> anyhow::Result<()> {
    check_solve_tri(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_solve_tri_metal() -> anyhow::Result<()> {
    check_solve_tri(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_solve_tri(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2, 2, 3, 3]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([2, 2, 3, 2]));
    let out = graph.create_named_value("x", DataType::Float32, static_shape([2, 2, 3, 2]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(out);
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::SOLVE_TRI,
        vec![Some(a), Some(b)],
        vec![out],
    );
    node.set_domain(ai_ggml::DOMAIN);
    let mut invalid = node.clone();
    invalid.attributes.insert("left".into(), Attribute::Int(0));
    assert!(
        ai_ggml::lower(&mut graph.clone(), &invalid)
            .unwrap_err()
            .contains("use left=1")
    );
    graph.insert_node(node);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Arc::new(Default::default()))
            .execution_provider(provider.clone())
    };
    let mut session = builder().build()?;
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut expected = Vec::new();
    for batch in 0..4 {
        let j = batch as f32;
        a.extend([2., f32::NAN, f32::NAN, j + 1., -3., f32::NAN, -1., 2., 4.]);
        let x = [j + 1., 1. - j, -2., 3., 4., j - 1.];
        expected.extend(x);
        for row in 0..3 {
            for col in 0..2 {
                b.push(
                    (0..=row)
                        .map(|i| a[9 * batch + 3 * row + i] * x[2 * i + col])
                        .sum(),
                );
            }
        }
    }
    let inputs = |a: &[f32], b: &[f32]| -> anyhow::Result<_> {
        Ok((
            Tensor::from_f32(&[2, 2, 3, 3], a)?,
            Tensor::from_f32(&[2, 2, 3, 2], b)?,
        ))
    };
    let (matrix, rhs) = inputs(&a, &b)?;
    let result = session.run(&[("a", &matrix), ("b", &rhs)])?;
    assert_eq!(result[0].shape, [2, 2, 3, 2]);
    assert_eq!(result[0].to_vec_f32(), expected);
    a[9 + 4] = -0.0;
    let (matrix, rhs) = inputs(&a, &b)?;
    let Err(error) = builder().build()?.run(&[("a", &matrix), ("b", &rhs)]) else {
        panic!("SolveTri accepted a zero on the diagonal");
    };
    let error = error.to_string();
    assert!(
        error.contains("diagonal") || error.contains("index"),
        "{error}"
    );
    Ok(())
}

#[test]
fn ggml_im2col_cpu() -> anyhow::Result<()> {
    check_im2col(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_im2col_metal() -> anyhow::Result<()> {
    check_im2col(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_im2col(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::f16;

    for (shape, output, kernel, strides, pads, dilations, expected) in [
        (
            vec![1, 2, 5],
            vec![1, 3, 4],
            vec![2],
            vec![2],
            vec![1],
            vec![2],
            vec![0., 2., 0., 7., 2., 4., 7., 9., 4., 0., 9., 0.],
        ),
        (
            vec![1, 1, 2, 3],
            vec![1, 1, 4, 4],
            vec![2, 2],
            vec![1, 1],
            vec![0, 1],
            vec![1, 1],
            vec![
                0., 1., 0., 4., 1., 2., 4., 5., 2., 3., 5., 6., 3., 0., 6., 0.,
            ],
        ),
    ] {
        let input: Vec<_> = (1..=shape.iter().product::<usize>())
            .map(|v| v as f32)
            .collect();
        let half_bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
        };
        for (from, to) in [
            (DataType::Float32, DataType::Float32),
            (DataType::Float32, DataType::Float16),
            (DataType::Float16, DataType::Float16),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let x = graph.create_named_value("x", from, static_shape(shape.iter().copied()));
            let y = graph.create_named_value("y", to, static_shape(output.iter().copied()));
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), ai_ggml::IM2COL, vec![Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            for (key, value) in [
                ("kernel_shape", &kernel),
                ("strides", &strides),
                ("pads", &pads),
                ("dilations", &dilations),
            ] {
                node.attributes
                    .insert(key.into(), Attribute::Ints(value.clone()));
            }
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("strides".into(), Attribute::Ints(vec![0; kernel.len()]));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("strides")
            );
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let tensor = if from == DataType::Float32 {
                Tensor::from_f32(&shape, &input)?
            } else {
                Tensor::from_raw(from, shape.clone(), &half_bytes(&input))?
            };
            let actual = session.run(&[("x", &tensor)])?;
            assert_eq!(actual[0].shape, output);
            if to == DataType::Float32 {
                assert_eq!(actual[0].to_vec_f32(), expected);
            } else {
                assert_eq!(actual[0].as_bytes(), half_bytes(&expected));
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_out_prod_cpu() -> anyhow::Result<()> {
    check_out_prod(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_out_prod_metal() -> anyhow::Result<()> {
    check_out_prod(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_out_prod(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::f16;

    let run =
        |a: Tensor, b: Tensor, out_shape: &[usize], packed: bool| -> anyhow::Result<Vec<f32>> {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let a_type = if packed { DataType::Uint8 } else { a.dtype };
            let lhs = graph.create_named_value("a", a_type, static_shape(a.shape.iter().copied()));
            let rhs = graph.create_named_value(
                "b",
                DataType::Float32,
                static_shape(b.shape.iter().copied()),
            );
            let out = graph.create_named_value(
                "y",
                DataType::Float32,
                static_shape(out_shape.iter().copied()),
            );
            graph.add_input(lhs);
            graph.add_input(rhs);
            graph.add_output(out);
            let mut node = Node::new(
                NodeId(0),
                ai_ggml::OUT_PROD,
                vec![Some(lhs), Some(rhs)],
                vec![out],
            );
            node.set_domain(ai_ggml::DOMAIN);
            if packed {
                node.attributes
                    .insert("format".into(), Attribute::String("gguf:q4_0".into()));
                node.attributes
                    .insert("shape".into(), Attribute::Ints(vec![2, 32]));
                let mut invalid = node.clone();
                invalid
                    .attributes
                    .insert("shape".into(), Attribute::Ints(vec![1, 32]));
                assert!(
                    ai_ggml::lower(&mut graph.clone(), &invalid)
                        .unwrap_err()
                        .contains("18 bytes")
                );
            }
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let outputs = session.run(&[("a", &a), ("b", &b)])?;
            assert_eq!(outputs[0].shape, out_shape);
            Ok(outputs[0].to_vec_f32())
        };
    let banks = [1., 2., 3., 4., 5., 6., 7., 8.];
    let rhs: Vec<_> = (1..=16).map(|x| x as f32).collect();
    let expected: Vec<_> = rhs
        .chunks_exact(2)
        .enumerate()
        .flat_map(|(i, b)| {
            let a = &banks[((i % 4) / 2) * 4..];
            [b[0] * a[0] + b[1] * a[2], b[0] * a[1] + b[1] * a[3]]
        })
        .collect();
    assert_eq!(
        run(
            Tensor::from_f32(&[1, 2, 2, 2], &banks)?,
            Tensor::from_f32(&[2, 4, 2, 1], &rhs)?,
            &[2, 4, 1, 2],
            false,
        )?,
        expected
    );

    let rhs = || Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.]);
    let mut packed = Vec::new();
    for nibbles in [0x99, 0xaa] {
        packed.extend(f16::ONE.to_bits().to_le_bytes());
        packed.extend([nibbles; 16]);
    }
    assert_eq!(
        run(
            Tensor::from_raw(DataType::Uint8, vec![36], &packed)?,
            rhs()?,
            &[2, 32],
            true
        )?,
        [[7.; 32], [10.; 32]].concat()
    );
    let half: Vec<_> = [1., 2.]
        .into_iter()
        .flat_map(|v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    assert_eq!(
        run(
            Tensor::from_raw(DataType::Float16, vec![2, 1], &half)?,
            rhs()?,
            &[2, 1],
            false
        )?,
        [7., 10.]
    );
    Ok(())
}

#[test]
fn ggml_conv2d_cpu() -> anyhow::Result<()> {
    check_ggml_conv2d(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_conv2d_metal() -> anyhow::Result<()> {
    check_ggml_conv2d(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_conv2d(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::{bf16, f16};

    let coefficients = [1., -1., 2., 1.];
    for (op, input_shape, weight_shape, output_shape, strides, pads, dilations, expected) in [
        (
            ai_ggml::CONV_2D,
            [1, 2, 2, 3],
            [1, 2, 1, 2],
            [1, 1, 2, 2],
            [1, 2],
            [0, 1],
            [1, 1],
            [6., 24., 6., 33.],
        ),
        (
            ai_ggml::CONV_2D_DW,
            [1, 2, 3, 4],
            [2, 1, 1, 2],
            [1, 2, 1, 2],
            [1, 1],
            [-1, 0],
            [1, 2],
            [-2., -2., 53., 56.],
        ),
    ] {
        let types = [DataType::Float32, DataType::Float16, DataType::BFloat16];
        let count = if op == ai_ggml::CONV_2D_DW { 3 } else { 2 };
        for &dtype in &types[..count] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let w = graph.create_named_value("w", dtype, static_shape(weight_shape));
            let x = graph.create_named_value("x", DataType::Float32, static_shape(input_shape));
            let y = graph.create_named_value("y", DataType::Float32, static_shape(output_shape));
            graph.add_input(w);
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(w), Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            for (name, values) in [
                ("strides", strides),
                ("pads", pads),
                ("dilations", dilations),
            ] {
                node.attributes
                    .insert(name.into(), Attribute::Ints(values.to_vec()));
            }
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("dilations".into(), Attribute::Ints(vec![1, 0]));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("dilations")
            );
            graph.insert_node(node);

            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let weights = if dtype == DataType::Float32 {
                Tensor::from_f32(&weight_shape, &coefficients)?
            } else {
                let bytes: Vec<_> = coefficients
                    .into_iter()
                    .flat_map(|value| {
                        let bits = if dtype == DataType::Float16 {
                            f16::from_f32(value).to_bits()
                        } else {
                            bf16::from_f32(value).to_bits()
                        };
                        bits.to_le_bytes()
                    })
                    .collect();
                Tensor::from_raw(dtype, weight_shape.to_vec(), &bytes)?
            };
            let input_data: Vec<_> = (1..=input_shape.iter().product::<usize>())
                .map(|i| i as f32)
                .collect();
            let input = Tensor::from_f32(&input_shape, &input_data)?;
            let actual = session.run(&[("w", &weights), ("x", &input)])?;
            assert_eq!(actual[0].shape, output_shape);
            assert_eq!(actual[0].to_vec_f32(), expected, "{op} {dtype:?}");
        }
    }
    Ok(())
}

#[test]
fn ggml_conv_transpose_cpu() -> anyhow::Result<()> {
    check_ggml_conv_transpose(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_conv_transpose_metal() -> anyhow::Result<()> {
    check_ggml_conv_transpose(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_conv_transpose(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    use half::f16;

    for (op, xshape, wshape, yshape, stride, weights, expected) in [
        (
            ai_ggml::CONV_TRANSPOSE_1D,
            vec![2, 2],
            vec![2, 2, 2],
            vec![2, 3],
            1,
            vec![1., 2., 3., 4., -1., 1., 2., -2.],
            vec![-2., 3., 8., 9., 12., 0.],
        ),
        (
            ai_ggml::CONV_TRANSPOSE_2D,
            vec![1, 1, 2, 2],
            vec![1, 2, 1, 2],
            vec![1, 2, 3, 4],
            2,
            vec![1., -1., 2., 1.],
            vec![
                1., -1., 2., -2., 0., 0., 0., 0., 3., -3., 4., -4., 2., 1., 4., 2., 0., 0., 0., 0.,
                6., 3., 8., 4.,
            ],
        ),
    ] {
        for dtype in [DataType::Float32, DataType::Float16] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let w = graph.create_named_value("w", dtype, static_shape(wshape.iter().copied()));
            let x = graph.create_named_value(
                "x",
                DataType::Float32,
                static_shape(xshape.iter().copied()),
            );
            let y = graph.create_named_value(
                "y",
                DataType::Float32,
                static_shape(yshape.iter().copied()),
            );
            graph.add_input(w);
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(w), Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .insert("stride".into(), Attribute::Int(stride));
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("pads".into(), Attribute::Ints(vec![1]));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("zero padding")
            );
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let w = if dtype == DataType::Float32 {
                Tensor::from_f32(&wshape, &weights)?
            } else {
                let bytes: Vec<_> = weights
                    .iter()
                    .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                    .collect();
                Tensor::from_raw(dtype, wshape.clone(), &bytes)?
            };
            let x = Tensor::from_f32(&xshape, &[1., 2., 3., 4.])?;
            let actual = session.run(&[("w", &w), ("x", &x)])?;
            assert_eq!(actual[0].shape, yshape, "{op} {dtype:?}");
            assert_eq!(actual[0].to_vec_f32(), expected, "{op} {dtype:?}");
        }
    }
    Ok(())
}

#[test]
fn ggml_col2im_cpu() -> anyhow::Result<()> {
    check_col2im(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_col2im_metal() -> anyhow::Result<()> {
    check_col2im(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_col2im(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::{bf16, f16};

    for (input, output, stride, padding, expected) in [
        (
            [3, 6],
            [2, 5],
            2,
            1,
            vec![2., 10., 8., 22., 14., 5., 16., 11., 28., 17.],
        ),
        ([2, 2], [1, 6], 4, 0, vec![1., 2., 0., 0., 3., 4.]),
    ] {
        let encode = |dtype, data: &[f32]| -> Vec<u8> {
            data.iter()
                .flat_map(|&v| {
                    let bits = if dtype == DataType::Float16 {
                        f16::from_f32(v).to_bits()
                    } else {
                        bf16::from_f32(v).to_bits()
                    };
                    bits.to_le_bytes()
                })
                .collect()
        };
        let values: Vec<_> = (1..=input.iter().product::<usize>())
            .map(|v| v as f32)
            .collect();
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let x = graph.create_named_value("x", dtype, static_shape(input));
            let y = graph.create_named_value("y", dtype, static_shape(output));
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), ai_ggml::COL2IM_1D, vec![Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            for (name, value) in [
                ("stride", stride),
                ("channels", output[0] as i64),
                ("padding", padding),
            ] {
                node.attributes.insert(name.into(), Attribute::Int(value));
            }
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("channels".into(), Attribute::Int(7));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("multiple of channels")
            );
            graph.insert_node(node);

            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let columns = if dtype == DataType::Float32 {
                Tensor::from_f32(&input, &values)?
            } else {
                Tensor::from_raw(dtype, input.to_vec(), &encode(dtype, &values))?
            };
            let actual = session.run(&[("x", &columns)])?;
            assert_eq!(actual[0].shape, output);
            if dtype == DataType::Float32 {
                assert_eq!(actual[0].to_vec_f32(), expected);
            } else {
                assert_eq!(actual[0].as_bytes(), encode(dtype, &expected));
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_pool_cpu() -> anyhow::Result<()> {
    check_ggml_pool(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_pool_metal() -> anyhow::Result<()> {
    check_ggml_pool(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_pool(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::f16;

    for (op, mode, input_shape, output_shape, kernel, pads, data, expected) in [
        (
            ai_ggml::POOL_1D,
            "average",
            vec![3],
            vec![6],
            vec![2],
            vec![2],
            vec![2., 4., 6.],
            vec![0., 2., 3., 5., 6., 0.],
        ),
        (
            ai_ggml::POOL_1D,
            "max",
            vec![2],
            vec![4],
            vec![1],
            vec![1],
            vec![f32::NEG_INFINITY, -2.],
            vec![-f32::MAX, -f32::MAX, -2., -f32::MAX],
        ),
        (
            ai_ggml::POOL_2D,
            "average",
            vec![1, 1, 2, 2],
            vec![1, 1, 3, 3],
            vec![2, 2],
            vec![1, 1],
            vec![1., 2., 3., 4.],
            vec![0.25, 0.75, 0.5, 1., 2.5, 1.5, 0.75, 1.75, 1.],
        ),
        (
            ai_ggml::POOL_2D,
            "max",
            vec![1, 1, 2, 2],
            vec![1, 1, 3, 3],
            vec![2, 2],
            vec![1, 1],
            vec![-1., -2., -3., -4.],
            vec![-1., -1., -2., -1., -1., -2., -3., -3., -4.],
        ),
    ] {
        for dtype in [DataType::Float32, DataType::Float16] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let x = graph.create_named_value("x", dtype, static_shape(input_shape.iter().copied()));
            let y = graph.create_named_value(
                "y",
                DataType::Float32,
                static_shape(output_shape.iter().copied()),
            );
            graph.add_input(x);
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .insert("mode".into(), Attribute::String(mode.into()));
            node.attributes
                .insert("kernel_shape".into(), Attribute::Ints(kernel.clone()));
            node.attributes
                .insert("pads".into(), Attribute::Ints(pads.clone()));
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("mode".into(), Attribute::String("count".into()));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("mode")
            );
            graph.insert_node(node);

            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let input = if dtype == DataType::Float32 {
                Tensor::from_f32(&input_shape, &data)?
            } else {
                let bytes: Vec<_> = data
                    .iter()
                    .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                    .collect();
                Tensor::from_raw(dtype, input_shape.clone(), &bytes)?
            };
            let actual = session.run(&[("x", &input)])?;
            assert_eq!(actual[0].shape, output_shape);
            assert_eq!(actual[0].to_vec_f32(), expected, "{op} {mode} {dtype:?}");
        }
    }
    Ok(())
}

#[test]
fn ggml_layout_cpu() -> anyhow::Result<()> {
    check_ggml_layout(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_layout_metal() -> anyhow::Result<()> {
    check_ggml_layout(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_layout(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    for (op, key, attributes, invalid, output, expected) in [
        (
            ai_ggml::PAD_REFLECT_1D,
            "pads",
            [2, 1],
            [4, 1],
            [2, 7],
            vec![3., 2., 1., 2., 3., 4., 3., 7., 6., 5., 6., 7., 8., 7.],
        ),
        (
            ai_ggml::ROLL,
            "shifts",
            [-1, 1],
            [-2, 1],
            [2, 4],
            vec![8., 5., 6., 7., 4., 1., 2., 3.],
        ),
        (
            ai_ggml::ROLL,
            "shifts",
            [0, 0],
            [0, 4],
            [2, 4],
            vec![1., 2., 3., 4., 5., 6., 7., 8.],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(output));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert(key.into(), Attribute::Ints(attributes.to_vec()));
        let mut bad = node.clone();
        bad.attributes
            .insert(key.into(), Attribute::Ints(invalid.to_vec()));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &bad)
                .unwrap_err()
                .contains(key.strip_suffix('s').unwrap_or(key))
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let input = Tensor::from_f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.])?;
        let actual = session.run(&[("x", &input)])?;
        assert_eq!(actual[0].shape, output);
        assert_eq!(actual[0].to_vec_f32(), expected, "{op} {attributes:?}");
    }
    Ok(())
}

#[test]
fn ggml_signal_cpu() -> anyhow::Result<()> {
    check_ggml_signal(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_signal_metal() -> anyhow::Result<()> {
    check_ggml_signal(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_signal(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::{bf16, f16};

    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    graph.add_input(x);
    for dim in [5, 4, 1] {
        let y = graph.create_named_value(
            format!("embed{dim}"),
            DataType::Float32,
            static_shape([3, dim]),
        );
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::TIMESTEP_EMBEDDING,
            vec![Some(x)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("dim".into(), Attribute::Int(dim as i64));
        node.attributes
            .insert("max_period".into(), Attribute::Int(4));
        graph.insert_node(node);
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider.clone())
        .build()?;
    let times = [0f32, 1., -2.];
    let input = Tensor::from_f32(&[3], &times)?;
    let actual = session.run(&[("x", &input)])?;
    for (result, dim) in actual.iter().zip([5, 4, 1]) {
        assert_eq!(result.shape, [3, dim]);
        for (row, time) in result.to_vec_f32().chunks_exact(dim).zip(times) {
            let values = [
                time.cos(),
                (time * 0.5).cos(),
                time.sin(),
                (time * 0.5).sin(),
                0.,
            ];
            let expected = if dim == 1 {
                &values[4..]
            } else {
                &values[..dim]
            };
            for (&value, &reference) in row.iter().zip(expected) {
                assert!(
                    (value - reference).abs() < 2e-6,
                    "embedding dim {dim}: got {value}, expected {reference}"
                );
            }
        }
    }

    let data = [1., -0., 3., 4., -5., 6., 7., f32::INFINITY];
    let encode = |dtype, values: &[f32]| -> Vec<u8> {
        if dtype == DataType::Float32 {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        } else {
            values
                .iter()
                .flat_map(|&value| {
                    let bits = if dtype == DataType::Float16 {
                        f16::from_f32(value).to_bits()
                    } else {
                        bf16::from_f32(value).to_bits()
                    };
                    bits.to_le_bytes()
                })
                .collect()
        }
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", dtype, static_shape([2, 2, 2]));
        graph.add_input(x);
        let modes = [
            ("upper_diagonal", [true, true, false, true]),
            ("upper", [false, true, false, false]),
            ("lower_diagonal", [true, false, true, true]),
            ("lower", [false, false, true, false]),
        ];
        for (mode, _) in modes {
            let y = graph.create_named_value(mode, dtype, static_shape([2, 2, 2]));
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), ai_ggml::TRI, vec![Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .insert("mode".into(), Attribute::String(mode.into()));
            graph.insert_node(node);
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let input = Tensor::from_raw(dtype, vec![2, 2, 2], &encode(dtype, &data))?;
        let results = session.run(&[("x", &input)])?;
        for (result, (mode, mask)) in results.iter().zip(modes) {
            let expected: Vec<_> = data
                .iter()
                .zip(mask.into_iter().cycle())
                .map(|(&v, keep)| if keep { v } else { 0. })
                .collect();
            assert_eq!(
                result.as_bytes(),
                encode(dtype, &expected),
                "Tri {mode} {dtype:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_add_id_cpu() -> anyhow::Result<()> {
    check_ggml_add_id(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_add_id_metal() -> anyhow::Result<()> {
    check_ggml_add_id(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_add_id(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let nan = f32::from_bits(0x7fc0_0180);
    let input = [
        -0., nan, 3., 4., 5., 6., 7., 8., -0., nan, 11., 12., 13., 14., 15., 16.,
    ];
    let expected = [
        -0., nan, 13., 24., 6., 8., 17., 28., -0., nan, 21., 32., 14., 16., 25., 36.,
    ];
    let expected_bytes: Vec<_> = expected.into_iter().flat_map(f32::to_le_bytes).collect();
    for shape in [vec![2, 2, 2], vec![2, 2, 2, 2]] {
        let dtype = DataType::Int32;
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x =
            graph.create_named_value("x", DataType::Float32, static_shape(shape.iter().copied()));
        let bank = graph.create_named_value("bias", DataType::Float32, static_shape([2, 2]));
        let ids = graph.create_named_value("ids", dtype, static_shape([2, 2]));
        let y =
            graph.create_named_value("y", DataType::Float32, static_shape(shape.iter().copied()));
        for id in [x, bank, ids] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::ADD_ID,
            vec![Some(x), Some(bank), Some(ids)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        graph.insert_node(node);
        let build = || {
            InferenceSession::builder()
                .model_graph(graph.clone(), Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()
        };
        let mut session = build()?;
        let count = shape.iter().product::<usize>();
        let x = Tensor::from_f32(&shape, &input[..count])?;
        let bank = Tensor::from_f32(&[2, 2], &[1., 2., 10., 20.])?;
        let route = |first: i32| {
            let ids = [first, 1, 0, 1];
            let bytes: Vec<_> = ids.into_iter().flat_map(i32::to_le_bytes).collect();
            Tensor::from_raw(dtype, vec![2, 2], &bytes)
        };
        let ids = route(-1)?;
        let results = session.run(&[("x", &x), ("bias", &bank), ("ids", &ids)])?;
        assert_eq!(results[0].shape, shape);
        assert_eq!(results[0].as_bytes(), &expected_bytes[..4 * count]);
        for invalid in [-2, 2] {
            // A failed fused plugin execution can retire this session's lane.
            let mut session = build()?;
            let ids = route(invalid)?;
            let error = session
                .run(&[("x", &x), ("bias", &bank), ("ids", &ids)])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("index") || error.contains("route IDs"),
                "unexpected AddId error for {invalid}: {error}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_strided_update_cpu() -> anyhow::Result<()> {
    check_strided_update(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_strided_update_metal() -> anyhow::Result<()> {
    check_strided_update(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_strided_update(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    for (op, dtype) in [
        (ai_ggml::ACC, DataType::Float32),
        (ai_ggml::SET, DataType::Float32),
        (ai_ggml::SET, DataType::Int32),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let base = graph.create_named_value("base", dtype, static_shape([4, 4]));
        let patch = graph.create_named_value("patch", dtype, static_shape([2, 2, 2]));
        let y = graph.create_named_value("y", dtype, static_shape([4, 4]));
        graph.add_input(base);
        graph.add_input(patch);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(base), Some(patch)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes.insert("offset".into(), Attribute::Int(1));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 6]));
        let mut bad = node.clone();
        bad.attributes
            .insert("strides".into(), Attribute::Ints(vec![1, 6]));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &bad)
                .unwrap_err()
                .contains("overlap")
        );
        bad.attributes.insert("offset".into(), Attribute::Int(12));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &bad)
                .unwrap_err()
                .contains("exceed")
        );
        graph.insert_node(node);

        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let addresses = [1, 2, 7, 8, 3, 4, 9, 10];
        if dtype == DataType::Float32 {
            let input: Vec<_> = (0..16).map(|n| n as f32).collect();
            let updates: Vec<_> = (0..8).map(|n| (100 + n) as f32).collect();
            let mut expected = input.clone();
            for (slot, index) in addresses.into_iter().enumerate() {
                expected[index] = if op == ai_ggml::ACC {
                    expected[index] + updates[slot]
                } else {
                    updates[slot]
                };
            }
            let base = Tensor::from_f32(&[4, 4], &input)?;
            let patch = Tensor::from_f32(&[2, 2, 2], &updates)?;
            let result = session.run(&[("base", &base), ("patch", &patch)])?;
            assert_eq!(result[0].shape, [4, 4]);
            assert_eq!(result[0].to_vec_f32(), expected);
            assert_eq!(base.to_vec_f32(), input);
        } else {
            let bytes = |nums: &[i32]| {
                nums.iter()
                    .flat_map(|n| n.to_le_bytes())
                    .collect::<Vec<_>>()
            };
            let input: Vec<i32> = (0..16).collect();
            let updates: Vec<_> = (0..8).map(|n| (1 << 26) + n).collect();
            let mut expected = input.clone();
            for (slot, index) in addresses.into_iter().enumerate() {
                expected[index] = updates[slot];
            }
            let base = Tensor::from_raw(dtype, vec![4, 4], &bytes(&input))?;
            let patch = Tensor::from_raw(dtype, vec![2, 2, 2], &bytes(&updates))?;
            let result = session.run(&[("base", &base), ("patch", &patch)])?;
            assert_eq!(result[0].shape, [4, 4]);
            assert_eq!(result[0].as_bytes(), bytes(&expected));
            assert_eq!(base.as_bytes(), bytes(&input));
        }
    }
    Ok(())
}

#[test]
fn ggml_volume_cpu() -> anyhow::Result<()> {
    check_ggml_volume(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_volume_metal() -> anyhow::Result<()> {
    check_ggml_volume(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_volume(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::f16;

    let columns = [
        0., 1., 0., 5., 0., 2., 0., 6., 3., 0., 7., 0., 4., 0., 8., 0., 0., 9., 0., 13., 0., 10.,
        0., 14., 11., 0., 15., 0., 12., 0., 16., 0.,
    ];
    let convolved = [
        22., 28., 24., 28., -4., -4., 4., 4., 70., 76., 56., 60., -4., -4., 4., 4.,
    ];
    let weights = [1., 2., 3., 4., -1., 1., 1., -1.];
    let half_bytes = |data: &[f32]| {
        data.iter()
            .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect::<Vec<_>>()
    };
    let x_shape = [2, 2, 2, 1, 2];
    let w_shape = [2, 2, 2, 1, 1];
    let x_data: Vec<_> = (1..=16).map(|v| v as f32).collect();
    let x_tensor = Tensor::from_f32(&x_shape, &x_data)?;
    for (op, dtype) in [
        (ai_ggml::IM2COL_3D, DataType::Float32),
        (ai_ggml::IM2COL_3D, DataType::Float16),
        (ai_ggml::CONV_3D, DataType::Float32),
        (ai_ggml::CONV_3D, DataType::Float16),
    ] {
        let conv = op == ai_ggml::CONV_3D;
        let out_type = if conv { DataType::Float32 } else { dtype };
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(x_shape));
        graph.add_input(x);
        let mut inputs = vec![Some(x)];
        let mut bindings = vec![("x", &x_tensor)];
        let weights = if dtype == DataType::Float32 {
            Tensor::from_f32(&w_shape, &weights)?
        } else {
            Tensor::from_raw(dtype, w_shape.to_vec(), &half_bytes(&weights))?
        };
        let output_shape = if conv {
            let w = graph.create_named_value("w", dtype, static_shape(w_shape));
            graph.add_input(w);
            inputs.insert(0, Some(w));
            bindings.push(("w", &weights));
            [4, 2, 1, 2]
        } else {
            [4, 1, 2, 4]
        };
        let y = graph.create_named_value("y", out_type, static_shape(output_shape));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, inputs, vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 0, 0]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 1, 1]));
        if !conv {
            node.attributes
                .insert("kernel_shape".into(), Attribute::Ints(vec![2, 1, 1]));
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let actual = session.run(&bindings)?;
        assert_eq!(actual[0].shape, output_shape);
        if conv {
            assert_eq!(actual[0].to_vec_f32(), convolved);
        } else if dtype == DataType::Float32 {
            assert_eq!(actual[0].to_vec_f32(), columns);
        } else {
            assert_eq!(actual[0].as_bytes(), half_bytes(&columns));
        }
    }
    Ok(())
}

#[test]
fn ggml_windows_cpu() -> anyhow::Result<()> {
    check_ggml_windows(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_windows_metal() -> anyhow::Result<()> {
    check_ggml_windows(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_windows(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    for (h, w) in [(3usize, 5usize), (2, 4)] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("image", DataType::Float32, static_shape([h, w, 2]));
        let window_shape = [h.div_ceil(2) * w.div_ceil(2), 2, 2, 2];
        let windows =
            graph.create_named_value("windows", DataType::Float32, static_shape(window_shape));
        let y = graph.create_named_value("restored", DataType::Float32, static_shape([h, w, 2]));
        graph.add_input(x);
        graph.add_output(windows);
        graph.add_output(y);
        let mut part = Node::new(NodeId(0), ai_ggml::WIN_PART, vec![Some(x)], vec![windows]);
        part.set_domain(ai_ggml::DOMAIN);
        part.attributes
            .insert("window_size".into(), Attribute::Int(2));
        graph.insert_node(part);
        let mut unpart = Node::new(NodeId(0), ai_ggml::WIN_UNPART, vec![Some(windows)], vec![y]);
        unpart.set_domain(ai_ggml::DOMAIN);
        for (key, value) in [
            ("window_size", 2),
            ("height", h as i64),
            ("width", w as i64),
        ] {
            unpart.attributes.insert(key.into(), Attribute::Int(value));
        }
        let mut invalid = unpart.clone();
        invalid
            .attributes
            .insert("width".into(), Attribute::Int((w + 2) as i64));
        assert!(
            ai_ggml::lower(&mut graph.clone(), &invalid)
                .unwrap_err()
                .contains("window shape")
        );
        graph.insert_node(unpart);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let data: Vec<_> = (1..=h * w * 2).map(|i| i as f32).collect();
        let image = Tensor::from_f32(&[h, w, 2], &data)?;
        let mut expected = vec![0.0; window_shape.iter().product()];
        for row in 0..h {
            for column in 0..w {
                let tile = row / 2 * w.div_ceil(2) + column / 2;
                let offset = tile * 8 + (row % 2) * 4 + (column % 2) * 2;
                let source = (row * w + column) * 2;
                expected[offset..offset + 2].copy_from_slice(&data[source..source + 2]);
            }
        }
        let results = session.run(&[("image", &image)])?;
        assert_eq!(results[0].shape, window_shape);
        assert_eq!(results[0].to_vec_f32(), expected);
        assert_eq!(results[1].shape, [h, w, 2]);
        assert_eq!(results[1].to_vec_f32(), data);
    }
    Ok(())
}

#[test]
fn ggml_relative_position_cpu() -> anyhow::Result<()> {
    check_relative_position(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_relative_position_metal() -> anyhow::Result<()> {
    check_relative_position(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_relative_position(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    graph.set_opset_import(String::new(), 13);
    let table = graph.create_named_value("table", DataType::Float16, static_shape([5, 3]));
    let lookup = graph.create_named_value("lookup", DataType::Float16, static_shape([3, 3, 3]));
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([2, 2, 4]));
    let width = graph.create_named_value("width", DataType::Float32, static_shape([2, 1, 2, 2]));
    let height = graph.create_named_value("height", DataType::Float32, static_shape([2, 1, 2, 2]));
    let biased = graph.create_named_value("biased", DataType::Float32, static_shape([2, 2, 4]));
    for id in [table, scores, width, height] {
        graph.add_input(id);
    }
    graph.add_output(lookup);
    graph.add_output(biased);
    for (op, inputs, y) in [
        (ai_ggml::GET_REL_POS, vec![Some(table)], lookup),
        (
            ai_ggml::ADD_REL_POS,
            vec![Some(scores), Some(width), Some(height)],
            biased,
        ),
    ] {
        let mut node = Node::new(NodeId(0), op, inputs, vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        graph.insert_node(node);
    }
    let bytes = graph.create_named_value("bytes", DataType::Uint8, static_shape([3, 3, 1]));
    let indices = graph.create_named_value("indices", DataType::Int64, static_shape([3]));
    let copied = graph.create_named_value("copied", DataType::Uint8, static_shape([3, 3, 1]));
    graph.add_input(bytes);
    graph.add_input(indices);
    graph.add_output(copied);
    let mut gather = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(bytes), Some(indices)],
        vec![copied],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(gather);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let bits = [
        0x8000u16, 0x7c00, 0x7d15, 0x0001, 0x7fff, 0xfc00, 0x3c00, 0xfe07, 0x4000, 0x4200, 0x4400,
        0x4500, 0x4600, 0x4700, 0x4800,
    ];
    let expected: Vec<_> = [2, 1, 0, 3, 2, 1, 4, 3, 2]
        .into_iter()
        .flat_map(|row| {
            bits[row * 3..row * 3 + 3]
                .iter()
                .flat_map(|v| v.to_le_bytes())
        })
        .collect();
    let raw: Vec<_> = bits.into_iter().flat_map(u16::to_le_bytes).collect();
    let table = Tensor::from_raw(DataType::Float16, vec![5, 3], &raw)?;
    let bytes = Tensor::from_raw(
        DataType::Uint8,
        vec![3, 3, 1],
        &[1, 255, 3, 4, 5, 6, 7, 128, 9],
    )?;
    let raw_indices: Vec<_> = [-1i64, 0, 1]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let indices = Tensor::from_raw(DataType::Int64, vec![3], &raw_indices)?;
    let large = 16_777_216.0f32;
    let scores = Tensor::from_f32(&[2, 2, 4], &[large; 16])?;
    let width = Tensor::from_f32(&[2, 1, 2, 2], &[-large, 1., 2., 4., 6., 8., 10., 12.])?;
    let height = Tensor::from_f32(&[2, 1, 2, 2], &[1., 1., 6., 8., 10., 12., 14., 16.])?;
    let outputs = session.run(&[
        ("table", &table),
        ("scores", &scores),
        ("width", &width),
        ("height", &height),
        ("bytes", &bytes),
        ("indices", &indices),
    ])?;
    assert_eq!(outputs[0].shape, [3, 3, 3]);
    assert_eq!(outputs[0].as_bytes(), expected);
    assert_eq!(outputs[2].as_bytes(), [3, 1, 255, 6, 4, 5, 9, 7, 128]);
    assert_eq!(outputs[1].shape, [2, 2, 4]);
    assert_eq!(
        outputs[1].to_vec_f32(),
        [
            0.,
            large,
            1.,
            large,
            large + 8.,
            large + 10.,
            large + 10.,
            large + 12.,
            large + 16.,
            large + 18.,
            large + 18.,
            large + 20.,
            large + 24.,
            large + 26.,
            large + 26.,
            large + 28.,
        ]
    );
    Ok(())
}

#[test]
fn ggml_softmax_cpu() -> anyhow::Result<()> {
    check_ggml_softmax(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_softmax_metal() -> anyhow::Result<()> {
    check_ggml_softmax(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_softmax(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::f16;

    let x_shape = [2, 6, 2, 3];
    let mask_shape = [1, 2, 3, 3];
    let mask_data = [
        -1.,
        0.,
        f32::NEG_INFINITY,
        0.,
        -2.,
        0.,
        10.,
        20.,
        30.,
        -2.,
        0.,
        -1.,
        f32::NEG_INFINITY,
        -1.,
        -2.,
        60.,
        50.,
        40.,
    ];
    let sinks = [0., 0.25, 0.5, 1., 1.5, 2.];
    let input_data: Vec<_> = [0., 2., 4.].repeat(24);
    for dtype in [DataType::Float32, DataType::Float16] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(x_shape));
        let mask = graph.create_named_value("mask", dtype, static_shape(mask_shape));
        let sink = graph.create_named_value("sinks", DataType::Float32, static_shape([6]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(x_shape));
        for id in [x, mask, sink] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::SOFT_MAX,
            vec![Some(x), Some(mask), Some(sink)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("scale".into(), Attribute::Float(0.5));
        node.attributes
            .insert("max_bias".into(), Attribute::Float(4.));
        let mut invalid = node.clone();
        invalid.set_input(1, None);
        assert!(
            ai_ggml::lower(&mut graph.clone(), &invalid)
                .unwrap_err()
                .contains("mask")
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let x = Tensor::from_f32(&x_shape, &input_data)?;
        let mask = if dtype == DataType::Float32 {
            Tensor::from_f32(&mask_shape, &mask_data)?
        } else {
            let bytes: Vec<_> = mask_data
                .iter()
                .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            Tensor::from_raw(dtype, mask_shape.to_vec(), &bytes)?
        };
        let sink = Tensor::from_f32(&[6], &sinks)?;
        let outputs = session.run(&[("x", &x), ("mask", &mask), ("sinks", &sink)])?;
        let values = outputs[0].to_vec_f32();
        assert_eq!(outputs[0].shape, x_shape);
        for (row, probabilities) in values.chunks_exact(3).enumerate() {
            let head = row / 2 % 6;
            let query = row % 2;
            let slope = if head < 4 {
                0.5f32.powi(head as i32 + 1)
            } else {
                0.5f32.sqrt().powi(2 * (head as i32 - 4) + 1)
            };
            let offset = (head % 2 * 3 + query) * 3;
            let weights = [0, 1, 2].map(|key| (key as f32 + slope * mask_data[offset + key]).exp());
            let sum = sinks[head].exp() + weights.iter().sum::<f32>();
            for (&actual, weight) in probabilities.iter().zip(weights) {
                assert!(
                    (actual - weight / sum).abs() < 2e-6,
                    "SoftMax {dtype:?}, row {row}: {actual} vs {}",
                    weight / sum
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_rope_cpu() -> anyhow::Result<()> {
    check_ggml_rope(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_rope_metal() -> anyhow::Result<()> {
    check_ggml_rope(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_ggml_rope(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::{bf16, f16};

    let input: Vec<_> = (1..=12).map(|v| v as f32).collect();
    let expected = [
        [
            1.,
            2.,
            6.233488,
            -0.45400453,
            7.911232,
            5.720568,
            7.,
            8.,
            -11.672894,
            12.106033,
            7.3003907,
            18.99386,
        ],
        [
            1., 2., 4.4083123, 7.6983905, -6.427419, 5.7998977, 7., 8., -13.984301, 3.923_7,
            -12.858293, 20.507044,
        ],
    ];
    let encode = |dtype, data: &[f32]| {
        data.iter()
            .flat_map(|&v| {
                let bits = if dtype == DataType::Float16 {
                    f16::from_f32(v).to_bits()
                } else {
                    bf16::from_f32(v).to_bits()
                };
                bits.to_le_bytes()
            })
            .collect::<Vec<_>>()
    };
    for (layout, mode) in ["normal", "neox"].into_iter().enumerate() {
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let x = graph.create_named_value("x", dtype, static_shape([2, 1, 6]));
            let pos = graph.create_named_value("positions", DataType::Int32, static_shape([2]));
            let factors = graph.create_named_value("factors", DataType::Float32, static_shape([3]));
            let y = graph.create_named_value("y", dtype, static_shape([2, 1, 6]));
            for id in [x, pos, factors] {
                graph.add_input(id);
            }
            graph.add_output(y);
            let mut node = Node::new(
                NodeId(0),
                ai_ggml::ROPE,
                vec![Some(x), Some(pos), Some(factors)],
                vec![y],
            );
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .insert("mode".into(), Attribute::String(mode.into()));
            for (key, v) in [
                ("rotary_dim", 4),
                ("offset", 2),
                ("n_ctx_orig", 16),
                ("truncate", 0),
            ] {
                node.attributes.insert(key.into(), Attribute::Int(v));
            }
            for (key, v) in [
                ("freq_base", 4.),
                ("freq_scale", 0.5),
                ("ext_factor", layout as f32),
                ("attn_factor", 1.25),
                ("beta_fast", 2.),
                ("beta_slow", 1.),
            ] {
                node.attributes.insert(key.into(), Attribute::Float(v));
            }
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()?;
            let x = if dtype == DataType::Float32 {
                Tensor::from_f32(&[2, 1, 6], &input)?
            } else {
                Tensor::from_raw(dtype, vec![2, 1, 6], &encode(dtype, &input))?
            };
            let positions: Vec<_> = [-2i32, 3].into_iter().flat_map(i32::to_le_bytes).collect();
            let positions = Tensor::from_raw(DataType::Int32, vec![2], &positions)?;
            let factors = Tensor::from_f32(&[3], &[1., 2., 3.])?;
            let outputs =
                session.run(&[("x", &x), ("positions", &positions), ("factors", &factors)])?;
            assert_eq!(outputs[0].shape, [2, 1, 6]);
            if dtype == DataType::Float32 {
                for (a, b) in outputs[0].to_vec_f32().into_iter().zip(expected[layout]) {
                    assert!((a - b).abs() < 8e-6, "Rope {mode}: {a} vs {b}");
                }
            } else {
                assert_eq!(
                    outputs[0].as_bytes(),
                    encode(dtype, &expected[layout]),
                    "{mode} {dtype:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_multistream_rope_cpu() -> anyhow::Result<()> {
    check_multistream_rope(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_multistream_rope_metal() -> anyhow::Result<()> {
    check_multistream_rope(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_multistream_rope(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let expected = [
        [
            -3.667_052_3,
            -2.377_332_2,
            -6.7702527,
            -8.628_109,
            3.542_982_3,
            5.860_741_6,
            3.487_646,
            2.357_06,
            -15.566_188,
            -12.269_287,
            -18.217_075,
            -19.913_614,
            2.773_768,
            12.060_872,
            3.760_071_3,
            1.856_865_9,
        ],
        [
            -3.667_052_3,
            -6.159_771,
            -6.592_736,
            0.982_724_9,
            3.542_982_3,
            -1.434_301_9,
            -3.812_588_7,
            8.890_120_5,
            -15.566_188,
            -13.826_635,
            -13.006_721,
            -1.271_253_8,
            2.773_768,
            -10.238_365,
            -13.2975645,
            19.959_557,
        ],
        [
            -3.667_052_3,
            -2.826_705,
            -4.269_39,
            -5.088_93,
            3.542_982_3,
            -5.657_715,
            6.306_529,
            -7.355_46,
            -15.566_188,
            4.058_799,
            -18.217_077,
            4.265_116_7,
            2.773_768,
            -16.719_036,
            3.760_068_7,
            -19.539_928,
        ],
        [
            4.747_657,
            5.418_310_6,
            7.194_677,
            7.062_513_4,
            1.860_040_4,
            3.262_193_7,
            -2.497_323_8,
            -5.488_251,
            8.075_545,
            15.388_161,
            9.061_848,
            7.358_403,
            -13.593585,
            -7.694_447_5,
            -16.244_473,
            -18.597_149,
        ],
    ];
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 1, 8]));
    let pos = graph.create_named_value("positions", DataType::Int32, static_shape([4, 2]));
    graph.add_input(x);
    graph.add_input(pos);
    for (mode, op, dim, sections) in [
        ("mrope", ai_ggml::ROPE, 8, [2, 1, 1, 0]),
        ("imrope", ai_ggml::ROPE, 8, [2, 1, 1, 0]),
        ("vision", ai_ggml::ROPE, 4, [1, 1, 0, 0]),
        ("mrope", ai_ggml::ROPE_BACK, 8, [2, 1, 1, 0]),
    ] {
        let y = graph.create_named_value(
            format!("{op}_{mode}"),
            DataType::Float32,
            static_shape([1, 2, 1, 8]),
        );
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x), Some(pos)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("mode".into(), Attribute::String(mode.into()));
        node.attributes
            .insert("rotary_dim".into(), Attribute::Int(dim));
        node.attributes
            .insert("freq_base".into(), Attribute::Float(4.));
        node.attributes
            .insert("sections".into(), Attribute::Ints(sections.to_vec()));
        graph.insert_node(node);
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let data: Vec<_> = (1..=16).map(|i| i as f32).collect();
    let x = Tensor::from_f32(&[1, 2, 1, 8], &data)?;
    let positions: Vec<_> = (1i32..=8).flat_map(i32::to_le_bytes).collect();
    let positions = Tensor::from_raw(DataType::Int32, vec![4, 2], &positions)?;
    let outputs = session.run(&[("x", &x), ("positions", &positions)])?;
    for (i, (result, want)) in outputs.iter().zip(expected).enumerate() {
        assert_eq!(result.shape, [1, 2, 1, 8]);
        for (actual, reference) in result.to_vec_f32().into_iter().zip(want) {
            assert!(
                (actual - reference).abs() < 2e-5,
                "RoPE case {i}: {actual} vs {reference}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 Q4_K expert banks and the independent biased expert reference"]
fn ggml_serialized_biased_expert_metal() -> anyhow::Result<()> {
    use nxrt_loader::{Model, encode_model, load_model_ir_bytes};
    use std::io::Read;

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the reference fixture directory")?,
    );
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2048]));
    let ids = graph.create_named_value("ids", DataType::Int32, static_shape([1, 4]));
    graph.add_input(x);
    graph.add_input(ids);

    let projection_and_bias =
        |g: &mut Graph, input, file, width, depth, salt, name| -> anyhow::Result<ValueId> {
            let mut bytes = vec![0; 3 * width * (depth / 256) * 144];
            std::fs::File::open(directory.join(file))?.read_exact(&mut bytes)?;
            let raw = g.create_value(DataType::Float32, static_shape([1, 4, width]));
            add_projection(
                g,
                bytes,
                true,
                [3, width, depth],
                "gguf:q4_k",
                [input, ids, raw],
            );
            let bias = g.create_value(DataType::Float32, static_shape([3, width]));
            let bias_data = (0..3)
                .flat_map(|expert| {
                    (0..width).flat_map(move |channel| {
                        let value = (((17 * expert + 5 * channel + salt) % 23) as f32 - 11.) / 128.;
                        value.to_le_bytes()
                    })
                })
                .collect();
            g.set_initializer(
                bias,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![3, width],
                    bias_data,
                ))),
            );
            let biased = g.create_named_value(name, DataType::Float32, static_shape([1, 4, width]));
            let mut add = Node::new(
                NodeId(0),
                ai_ggml::ADD_ID,
                vec![Some(raw), Some(bias), Some(ids)],
                vec![biased],
            );
            add.set_domain(ai_ggml::DOMAIN);
            g.insert_node(add);
            Ok(biased)
        };
    let gate = projection_and_bias(&mut graph, x, "bank.q4k", 512, 2048, 1, "biased_gate")?;
    let up = projection_and_bias(&mut graph, x, "up.q4k", 512, 2048, 7, "biased_up")?;
    let hidden = graph.create_named_value("hidden", DataType::Float32, static_shape([1, 4, 512]));
    let mut glu = Node::new(
        NodeId(0),
        ai_ggml::SWIGLU,
        vec![Some(gate), Some(up)],
        vec![hidden],
    );
    glu.set_domain(ai_ggml::DOMAIN);
    graph.insert_node(glu);
    let final_output = projection_and_bias(
        &mut graph,
        hidden,
        "down.q4k",
        2048,
        512,
        13,
        "biased_output",
    )?;
    graph.add_output(hidden);
    graph.add_output(final_output);

    let bytes = encode_model(&Model::new(&graph))?;
    let source = load_model_ir_bytes(&bytes, &Default::default())?;
    for (op, count) in [
        (ai_ggml::MUL_MAT_ID, 3),
        (ai_ggml::ADD_ID, 3),
        (ai_ggml::SWIGLU, 1),
    ] {
        assert_eq!(
            source
                .nodes()
                .iter()
                .filter(|(_, node)| node.domain() == ai_ggml::DOMAIN && node.op_type == op)
                .count(),
            count
        );
    }
    let reference = |name| -> anyhow::Result<Vec<f32>> {
        Ok(std::fs::read(directory.join(name))?
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
            .collect())
    };
    let expected = [
        reference("ggml_biased_hidden.f32")?,
        reference("ggml_biased_output.f32")?,
    ];
    let x = Tensor::from_raw(
        DataType::Float32,
        vec![1, 2048],
        &std::fs::read(directory.join("activation.f32"))?,
    )?;
    let routes: Vec<_> = [2i32, -1, 0, 2]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let ids = Tensor::from_raw(DataType::Int32, vec![1, 4], &routes)?;
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    for (name, provider) in [
        (
            "Native CPU",
            cpu.clone() as Arc<dyn nxrt_ep_api::ExecutionProvider>,
        ),
        ("strict Metal", strict_metal(cpu)?),
    ] {
        let mut session = InferenceSession::builder()
            .model_bytes(bytes.clone())
            .execution_provider(provider)
            .build()?;
        let outputs = session.run(&[("x", &x), ("ids", &ids)])?;
        for (output, reference) in outputs.iter().zip(&expected) {
            let actual = output.to_vec_f32();
            assert_eq!(actual.len(), reference.len());
            let max = actual
                .iter()
                .zip(reference)
                .map(|(&a, &b)| {
                    assert!(a.is_finite() && b.is_finite());
                    (a - b).abs() / (1. + b.abs())
                })
                .fold(0.0f32, f32::max);
            eprintln!("{name} serialized biased expert MLP normalized error={max:.8}");
            assert!(
                max <= 2e-4,
                "{name} normalized error {max} exceeded tolerance"
            );
            let width = actual.len() / 4;
            assert!(actual[width..2 * width].iter().all(|&value| value == 0.));
            assert_eq!(actual[..width], actual[3 * width..]);
        }
    }
    Ok(())
}

#[test]
fn ggml_periodic_broadcast_cpu() -> anyhow::Result<()> {
    check_periodic_broadcast(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_periodic_broadcast_metal() -> anyhow::Result<()> {
    check_periodic_broadcast(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_periodic_broadcast(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([4, 6]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([2, 3]));
    let raw = graph.create_named_value("raw", DataType::Float16, static_shape([3]));
    for id in [a, b, raw] {
        graph.add_input(id);
    }
    for op in [ai_ggml::ADD, ai_ggml::SUB, ai_ggml::MUL, ai_ggml::DIV] {
        let y = graph.create_named_value(op, DataType::Float32, static_shape([4, 6]));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        graph.insert_node(node);
    }
    let y = graph.create_named_value("repeated", DataType::Float16, static_shape([3, 3]));
    let mut node = Node::new(NodeId(0), ai_ggml::REPEAT, vec![Some(raw)], vec![y]);
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![3, 3]));
    let mut invalid = node.clone();
    invalid
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![3, 4]));
    assert!(
        ai_ggml::lower(&mut graph.clone(), &invalid)
            .unwrap_err()
            .contains("shape")
    );
    graph.insert_node(node);
    graph.add_output(y);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let left: Vec<_> = (1..=24).map(|v| 8. * v as f32).collect();
    let right = [1., 2., 4., 8., 1., 2.];
    let bits: Vec<_> = [0x8000u16, 0x7d21, 0x0001]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let a = Tensor::from_f32(&[4, 6], &left)?;
    let b = Tensor::from_f32(&[2, 3], &right)?;
    let raw = Tensor::from_raw(DataType::Float16, vec![3], &bits)?;
    let outputs = session.run(&[("a", &a), ("b", &b), ("raw", &raw)])?;
    for (op, output) in outputs[..4].iter().enumerate() {
        assert_eq!(output.shape, [4, 6]);
        let expected: Vec<_> = left
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let b = right[(i / 6 % 2) * 3 + i % 3];
                match op {
                    0 => a + b,
                    1 => a - b,
                    2 => a * b,
                    _ => a / b,
                }
            })
            .collect();
        assert_eq!(output.to_vec_f32(), expected);
    }
    assert_eq!(outputs[4].shape, [3, 3]);
    assert_eq!(outputs[4].as_bytes(), bits.repeat(3));
    Ok(())
}

#[test]
fn ggml_mixed_arithmetic_cpu() -> anyhow::Result<()> {
    check_mixed_arithmetic(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_mixed_arithmetic_metal() -> anyhow::Result<()> {
    check_mixed_arithmetic(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_mixed_arithmetic(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Float16, static_shape([2, 32]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([2, 32]));
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([36]));
    for id in [a, b, packed] {
        graph.add_input(id);
    }
    for (name, op, lhs, dtype) in [
        ("narrow", ai_ggml::ADD, a, DataType::Float16),
        ("wide", ai_ggml::ADD_CAST, a, DataType::Float32),
        ("packed_sum", ai_ggml::ADD_CAST, packed, DataType::Float32),
    ] {
        let out = graph.create_named_value(name, dtype, static_shape([2, 32]));
        graph.add_output(out);
        let mut node = Node::new(NodeId(0), op, vec![Some(lhs), Some(b)], vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        if lhs == packed {
            node.attributes
                .insert("format".into(), Attribute::String("gguf:q4_0".into()));
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![2, 32]));
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("shape".into(), Attribute::Ints(vec![1, 32]));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("18 bytes")
            );
        }
        graph.insert_node(node);
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let one = half::f16::ONE.to_bits().to_le_bytes();
    let packed: Vec<_> = [0x99, 0xaa]
        .into_iter()
        .flat_map(|byte| one.into_iter().chain([byte; 16]))
        .collect();
    let out = session.run(&[
        (
            "a",
            &Tensor::from_raw(DataType::Float16, vec![2, 32], &one.repeat(64))?,
        ),
        ("b", &Tensor::from_f32(&[2, 32], &[1. / 2048.; 64])?),
        (
            "packed",
            &Tensor::from_raw(DataType::Uint8, vec![36], &packed)?,
        ),
    ])?;
    assert_eq!(out[0].dtype, DataType::Float16);
    assert_eq!(out[0].as_bytes(), one.repeat(64));
    assert_eq!(out[1].to_vec_f32(), [1. + 1. / 2048.; 64]);
    assert_eq!(
        out[2].to_vec_f32(),
        [[1. + 1. / 2048.; 32], [2. + 1. / 2048.; 32]].concat()
    );
    Ok(())
}

#[test]
fn ggml_packed_add_cpu() -> anyhow::Result<()> {
    check_packed_add_function(false)
}

#[test]
fn gguf_local_packed_add_cpu() -> anyhow::Result<()> {
    check_packed_add_function(true)
}

fn check_packed_add_function(local_function: bool) -> anyhow::Result<()> {
    for (format, input, values, expected_first, expected_second) in [
        (
            "gguf:q4_0",
            [vec![0, 0x3c], vec![0x99; 16]].concat(),
            [-8., 8., 0.5, -0.5],
            [vec![0, 0x3c, 0x80, 0x8f, 0x89], vec![0x88; 13]].concat(),
            [vec![0, 0x80], vec![0x88; 16]].concat(),
        ),
        (
            "gguf:q4_1",
            [vec![0, 0x3c, 0, 0x3c], vec![0; 16]].concat(),
            [-3., 12., -2.5, 0.5],
            [
                vec![0, 0x3c, 0, 0xc2, 0x30, 0x3f, 0x31, 0x34],
                vec![0x33; 12],
            ]
            .concat(),
            vec![0; 20],
        ),
        (
            "gguf:q5_0",
            [vec![0, 0x3c], vec![0xff; 4], vec![0x11; 16]].concat(),
            [-16., 16., 0.5, -0.5],
            [
                vec![0, 0x3c, 0xfe, 0xff, 0xff, 0xff, 0, 0x0f, 1],
                vec![0; 13],
            ]
            .concat(),
            [vec![0, 0x80], vec![0xff; 4], vec![0; 16]].concat(),
        ),
        (
            "gguf:q5_1",
            [vec![0, 0x3c, 0, 0x3c], vec![0; 20]].concat(),
            [-3., 28., -2.5, 0.5],
            [
                vec![0, 0x3c, 0, 0xc2, 2, 0, 0, 0, 0x30, 0x3f, 0x31, 0x34],
                vec![0x33; 12],
            ]
            .concat(),
            vec![0; 24],
        ),
        (
            "gguf:q8_0",
            [vec![0, 0x3c], vec![1; 32]].concat(),
            [-127., 127., 0.75, -0.75],
            [vec![0, 0x3c, 129, 127, 1, 255], vec![0; 28]].concat(),
            vec![0; 34],
        ),
    ] {
        let block_bytes = input.len();
        let mut session = packed_add_session(format, 2 * block_bytes, &[2, 32], local_function)?;
        let a = Tensor::from_raw(DataType::Uint8, vec![2 * block_bytes], &input.repeat(2))?;
        let mut b = [-1.0; 64];
        b[..4].copy_from_slice(&values.map(|value| value - 1.0));
        let out = session.run(&[("a", &a), ("b", &Tensor::from_f32(&[2, 32], &b)?)])?;
        assert_eq!(out[0].dtype, DataType::Uint8);
        assert_eq!(out[0].shape, [2 * block_bytes]);
        assert_eq!(
            out[0].as_bytes(),
            [expected_first, expected_second].concat(),
            "{format}"
        );
        b[32] = f32::NAN;
        let error = session
            .run(&[("a", &a), ("b", &Tensor::from_f32(&[2, 32], &b)?)])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains(if local_function {
                "out of range"
            } else {
                "cannot encode block 1"
            }),
            "{error:#}"
        );
    }
    Ok(())
}

fn packed_add_session(
    format: &str,
    block_bytes: usize,
    shape: &[usize],
    local_function: bool,
) -> anyhow::Result<InferenceSession> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Uint8, static_shape([block_bytes]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape(shape.iter().copied()));
    let y = graph.create_named_value("y", DataType::Uint8, static_shape([block_bytes]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), ai_ggml::ADD, vec![Some(a), Some(b)], vec![y]);
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("format".into(), Attribute::String(format.into()));
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(shape.iter().map(|&n| n as i64).collect()),
    );
    let mut invalid = node.clone();
    invalid
        .attributes
        .insert("format".into(), Attribute::String("gguf:iq2_s".into()));
    let mut invalid_graph = graph.clone();
    invalid_graph.value_mut(a).set_shape(static_shape([82]));
    invalid
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![256]));
    assert!(
        ai_ggml::lower(&mut invalid_graph, &invalid)
            .unwrap_err()
            .contains("use AddCast")
    );
    graph.insert_node(node);

    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    if local_function {
        Ok(builder
            .model_bytes(encode_checked_gguf(&graph)?.0)
            .build()?)
    } else {
        Ok(builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?)
    }
}

#[test]
fn ggml_low_bit_packed_add_cpu() -> anyhow::Result<()> {
    check_low_bit_packed_add_function(false)
}

#[test]
fn gguf_local_low_bit_packed_add_cpu() -> anyhow::Result<()> {
    check_low_bit_packed_add_function(true)
}

fn check_low_bit_packed_add_function(local_function: bool) -> anyhow::Result<()> {
    for (format, width, expected) in [
        (
            "gguf:q1_0",
            128,
            [vec![0, 0x24, 0xfe], vec![0xff; 15]].concat(),
        ),
        (
            "gguf:q2_0",
            64,
            [vec![0, 0x3c, 0x54], vec![0x55; 14], vec![0x95]].concat(),
        ),
        (
            "gguf:tq1_0",
            256,
            [vec![43], vec![128; 47], vec![127; 3], vec![130, 0, 0x3c]].concat(),
        ),
        (
            "gguf:tq2_0",
            256,
            [vec![0x54], vec![0x55; 62], vec![0x95, 0, 0x3c]].concat(),
        ),
    ] {
        let mut session = packed_add_session(format, expected.len(), &[width], local_function)?;
        let a = Tensor::from_raw(
            DataType::Uint8,
            vec![expected.len()],
            &vec![0; expected.len()],
        )?;
        let mut b = vec![0.0; width];
        b[0] = -1.0;
        b[width - 1] = 1.0;
        let b = Tensor::from_f32(&[width], &b)?;
        let out = session.run(&[("a", &a), ("b", &b)])?;
        assert_eq!(out[0].as_bytes(), expected, "{format}");
    }
    Ok(())
}

#[test]
fn ggml_fp4_packed_add_cpu() -> anyhow::Result<()> {
    check_fp4_packed_add_function(false)
}

#[test]
fn gguf_local_fp4_packed_add_cpu() -> anyhow::Result<()> {
    check_fp4_packed_add_function(true)
}

fn check_fp4_packed_add_function(local_function: bool) -> anyhow::Result<()> {
    let mut mx = [0.0; 32];
    mx[0] = 6.0;
    mx[1] = 0.75;
    mx[16] = -6.0;
    let mut nv = [0.0; 64];
    nv[0] = 6.0;
    nv[8] = -6.0;
    nv[16] = 3.0;
    nv[32] = 6.0 / 1024.0;
    nv[48] = 1920.0;
    let mut mx_bytes = vec![0; 17];
    mx_bytes[..3].copy_from_slice(&[127, 0xf7, 1]);
    let mut nv_bytes = vec![0; 36];
    nv_bytes[..5].copy_from_slice(&[0x38, 0x30, 1, 0x7e, 0xf7]);
    nv_bytes[12] = 7;
    nv_bytes[20] = 5;
    nv_bytes[28] = 6;
    for (format, values, expected) in [
        ("gguf:mxfp4", mx.as_slice(), mx_bytes),
        ("gguf:nvfp4", nv.as_slice(), nv_bytes),
    ] {
        let mut session =
            packed_add_session(format, expected.len(), &[values.len()], local_function)?;
        let a = Tensor::from_raw(
            DataType::Uint8,
            vec![expected.len()],
            &vec![0; expected.len()],
        )?;
        let b = Tensor::from_f32(&[values.len()], values)?;
        let out = session.run(&[("a", &a), ("b", &b)])?;
        assert_eq!(out[0].as_bytes(), expected, "{format}");
    }
    Ok(())
}

#[test]
fn ggml_k_packed_add_cpu() -> anyhow::Result<()> {
    check_k_packed_add_function(false)
}

#[test]
fn gguf_local_k_packed_add_cpu() -> anyhow::Result<()> {
    check_k_packed_add_function(true)
}

fn check_k_packed_add_function(local_function: bool) -> anyhow::Result<()> {
    let mut rhs = [0.0; 768];
    for lane in 0..256 {
        let value = ((lane as i32 * 17 % 43) - 21) as f32 * (1 + lane / 16) as f32;
        rhs[lane] = 32.0 + value * 0.125;
        rhs[512 + lane] = value / 1073741824.0;
    }
    let b = Tensor::from_f32(&[3, 256], &rhs)?;
    for (format, block_bytes, scale_offset, expected) in [
        ("gguf:q2_k", 84, 80, 0x9b49_3743_6a2e_4cdf_u64),
        ("gguf:q3_k", 110, 108, 0x5ebd_cd62_2bf2_8961_u64),
        ("gguf:q4_k", 144, 0, 0x21f2_4b3e_a955_5a8c_u64),
        ("gguf:q5_k", 176, 0, 0xf9f2_4451_d387_0fbd_u64),
        ("gguf:q6_k", 210, 208, 0x3664_974c_5953_5a41_u64),
    ] {
        let total = block_bytes * 3;
        let mut session = packed_add_session(format, total, &[3, 256], local_function)?;
        let mut packed = vec![0; total];
        if block_bytes == 210 {
            packed[192..208].fill(1);
            packed[209] = 0x3c;
        } else if block_bytes == 110 {
            packed[109] = 0xb4;
        } else if block_bytes == 84 {
            packed[..16].fill(0x80);
            packed[83] = 0x44;
        } else {
            packed[8..12].fill(0xa0);
            packed[3] = 0x3c;
        }
        let a = Tensor::from_raw(DataType::Uint8, vec![total], &packed)?;
        let out = session.run(&[("a", &a), ("b", &b)])?;
        let bytes = out[0].as_bytes();
        assert_eq!(bytes.len(), total);
        assert_eq!(&bytes[block_bytes..2 * block_bytes], vec![0; block_bytes]);
        let scale = 2 * block_bytes + scale_offset;
        assert_eq!(bytes[scale] | (bytes[scale + 1] & 0x7f), 0);
        let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
        assert_eq!(hash, expected, "{format}");
    }
    Ok(())
}

#[test]
fn ggml_iq4_packed_add_cpu() -> anyhow::Result<()> {
    check_iq4_packed_add_function(false)
}

#[test]
fn gguf_local_iq4_packed_add_cpu() -> anyhow::Result<()> {
    check_iq4_packed_add_function(true)
}

fn check_iq4_packed_add_function(local_function: bool) -> anyhow::Result<()> {
    for (format, width, block_bytes, count, expected) in [
        ("gguf:iq4_nl", 32, 18, 20, 0xf0dc_7ffb_77d4_e00e_u64),
        ("gguf:iq4_xs", 256, 136, 272, 0x6e0a_6454_7bc6_1ab5_u64),
    ] {
        let total = block_bytes * 2;
        let shape = [2, width];
        let mut session = packed_add_session(format, total, &shape, local_function)?;
        let mut packed = vec![0; total];
        packed[1] = 0x3c;
        if width == 32 {
            packed[2..18].fill(0x88);
        } else {
            packed[2..4].fill(0xaa);
            packed[4..8].fill(0x11);
            packed[8..136].fill(0x88);
        }
        let mut rhs = vec![0.0; 2 * width];
        for (lane, value) in rhs[..width].iter_mut().enumerate() {
            let sample = ((lane as i32 * 17 % 43) - 21) as f32 * (1 + lane / 16) as f32;
            *value = sample * 0.125 - 1.0;
        }
        let a = Tensor::from_raw(DataType::Uint8, vec![total], &packed)?;
        let b = Tensor::from_f32(&shape, &rhs)?;
        let out = session.run(&[("a", &a), ("b", &b)])?;
        let bytes = out[0].as_bytes();
        assert_eq!(bytes.len(), total);
        let hash = bytes[..count]
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            });
        assert_eq!(hash, expected, "{format}");
        if width == 32 {
            assert_eq!(&bytes[block_bytes..], &[0; 18]);
        }
    }
    Ok(())
}

#[test]
fn ggml_fp8_packed_add_cpu() -> anyhow::Result<()> {
    check_fp8_packed_add_function(false)
}

#[test]
fn gguf_local_fp8_packed_add_cpu() -> anyhow::Result<()> {
    check_fp8_packed_add_function(true)
}

fn check_fp8_packed_add_function(local_function: bool) -> anyhow::Result<()> {
    let a = [0x38, 0x38, 0, 0, 0x80, 0, 0, 0x7f, 0, 0, 0, 0];
    let b = [
        1. / 16.,
        3. / 16.,
        0.5 / 512.,
        7.5 / 512.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.,
        f32::NAN,
        432.,
        464.,
        -1. / 1024.,
    ];
    let expected = [
        0x38, 0x3a, 0, 8, 0x80, 0x7e, 0xfe, 0x7f, 0x7f, 0x7e, 0x7e, 0x80,
    ];
    let mut session = packed_add_session("gguf:f8_e4m3", a.len(), &[a.len()], local_function)?;
    let a = Tensor::from_raw(DataType::Uint8, vec![a.len()], &a)?;
    let b = Tensor::from_f32(&[b.len()], &b)?;
    let out = session.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(out[0].as_bytes(), expected);
    Ok(())
}

#[test]
fn ggml_scalar_arithmetic_cpu() -> anyhow::Result<()> {
    check_scalar_arithmetic(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_scalar_arithmetic_metal() -> anyhow::Result<()> {
    check_scalar_arithmetic(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_scalar_arithmetic(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    use half::{bf16, f16};

    let values = [
        0.,
        -0.,
        1.,
        -2.,
        2.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let encode = |value: f32| match dtype {
            DataType::Float32 => value.to_le_bytes().to_vec(),
            DataType::Float16 => f16::from_f32(value).to_le_bytes().to_vec(),
            _ => bf16::from_f32(value).to_le_bytes().to_vec(),
        };
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", dtype, static_shape([values.len()]));
        graph.add_input(x);
        for (name, op, attrs) in [
            ("scaled", ai_ggml::SCALE, [("scale", 2.), ("bias", 0.5)]),
            ("clamped", ai_ggml::CLAMP, [("min", -0.), ("max", 1.)]),
            ("inverted", ai_ggml::CLAMP, [("min", 2.), ("max", 1.)]),
        ] {
            let out = graph.create_named_value(name, dtype, static_shape([values.len()]));
            graph.add_output(out);
            let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![out]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes
                .extend(attrs.map(|(key, value)| (key.into(), Attribute::Float(value))));
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("unexpected".into(), Attribute::Int(0));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("requires FLOAT")
            );
            graph.insert_node(node);
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let raw: Vec<_> = values.into_iter().flat_map(encode).collect();
        let input = Tensor::from_raw(dtype, vec![values.len()], &raw)?;
        let output = session.run(&[("x", &input)])?;
        for (out, expected) in output.iter().zip([
            [
                0.5,
                0.5,
                2.5,
                -3.5,
                4.5,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            [-0., -0., 1., -0., 1., 1., 1., -0.],
            [2.; 8],
        ]) {
            assert_eq!(out.dtype, dtype);
            for (actual, value) in out.as_bytes().chunks_exact(dtype.byte_size()).zip(expected) {
                if value.is_nan() {
                    let nan = match dtype {
                        DataType::Float32 => f32::from_le_bytes(actual.try_into()?).is_nan(),
                        DataType::Float16 => f16::from_le_bytes(actual.try_into()?).is_nan(),
                        _ => bf16::from_le_bytes(actual.try_into()?).is_nan(),
                    };
                    assert!(nan);
                } else {
                    assert_eq!(actual, encode(value), "{dtype:?}, value {value:?}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_elementwise_math_cpu() -> anyhow::Result<()> {
    check_elementwise_math(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_elementwise_math_metal() -> anyhow::Result<()> {
    check_elementwise_math(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_elementwise_math(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use half::{bf16, f16};
    let x = [
        -2.,
        -0.,
        0.,
        1.,
        4.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    type UnaryReference = (&'static str, fn(f32) -> f32);
    let operators: [UnaryReference; 6] = [
        (ai_ggml::SQR, |x| x * x),
        (ai_ggml::SQRT, f32::sqrt),
        (ai_ggml::LOG, f32::ln),
        (ai_ggml::SIN, f32::sin),
        (ai_ggml::COS, f32::cos),
        (ai_ggml::LEAKY_RELU, |x| {
            (if x > 0. { x } else { 0. }) + 0.25 * (if x < 0. { x } else { 0. })
        }),
    ];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let input = graph.create_named_value("x", dtype, static_shape([x.len()]));
        graph.add_input(input);
        for (op, _) in operators {
            let y = graph.create_named_value(op, dtype, static_shape([x.len()]));
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            if op == ai_ggml::LEAKY_RELU {
                node.attributes
                    .insert("negative_slope".into(), Attribute::Float(0.25));
            }
            graph.insert_node(node);
        }
        let bytes: Vec<_> = x
            .into_iter()
            .flat_map(|x| match dtype {
                DataType::Float32 => x.to_le_bytes().to_vec(),
                DataType::Float16 => f16::from_f32(x).to_le_bytes().to_vec(),
                _ => bf16::from_f32(x).to_le_bytes().to_vec(),
            })
            .collect();
        let input = Tensor::from_raw(dtype, vec![x.len()], &bytes)?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let out = session.run(&[("x", &input)])?;
        for (tensor, (op, reference)) in out.iter().zip(operators) {
            assert_eq!(tensor.dtype, dtype);
            for (bytes, input) in tensor.as_bytes().chunks_exact(dtype.byte_size()).zip(x) {
                let actual = match dtype {
                    DataType::Float32 => f32::from_le_bytes(bytes.try_into()?),
                    DataType::Float16 => f16::from_le_bytes(bytes.try_into()?).to_f32(),
                    _ => bf16::from_le_bytes(bytes.try_into()?).to_f32(),
                };
                let want = reference(input);
                let want = match dtype {
                    DataType::Float32 => want,
                    DataType::Float16 => f16::from_f32(want).to_f32(),
                    _ => bf16::from_f32(want).to_f32(),
                };
                let agrees = if want.is_nan() {
                    actual.is_nan()
                } else if !want.is_finite() || want == 0.0 {
                    actual.to_bits() == want.to_bits()
                } else {
                    (actual - want).abs() <= 2e-6
                };
                assert!(
                    agrees,
                    "{op} {dtype:?} on {input:?}: got {actual:?}, expected {want:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_reductions_cpu() -> anyhow::Result<()> {
    check_reductions_function(false)
}

#[test]
fn gguf_local_reductions_cpu() -> anyhow::Result<()> {
    check_reductions_function(true)
}

fn check_reductions_function(local_function: bool) -> anyhow::Result<()> {
    use ai_ggml::reduction::Reduction::*;
    use half::{bf16, f16};

    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 4]));
    let a = graph.create_named_value("a", DataType::Int32, static_shape([2, 4]));
    let b = graph.create_named_value("b", DataType::Int32, static_shape([2, 4]));
    let h = graph.create_named_value("h", DataType::Float16, static_shape([1, 4]));
    let bf = graph.create_named_value("bf", DataType::BFloat16, static_shape([1, 4]));
    let m = graph.create_named_value("m", DataType::Float32, static_shape([2, 4]));
    for id in [x, a, b, h, bf, m] {
        graph.add_input(id);
    }
    for (name, op, inputs, dtype, shape) in [
        ("sum", Sum, vec![Some(x)], DataType::Float32, vec![1]),
        (
            "rows",
            SumRows,
            vec![Some(x)],
            DataType::Float32,
            vec![3, 1],
        ),
        ("mean", Mean, vec![Some(x)], DataType::Float32, vec![3, 1]),
        (
            "cumulative",
            CumSum,
            vec![Some(x)],
            DataType::Float32,
            vec![3, 4],
        ),
        ("argmax", ArgMax, vec![Some(m)], DataType::Int32, vec![2]),
        (
            "count",
            CountEqual,
            vec![Some(a), Some(b)],
            DataType::Int64,
            vec![1],
        ),
        ("half_sum", Sum, vec![Some(h)], DataType::Float16, vec![1]),
        ("bf_sum", Sum, vec![Some(bf)], DataType::BFloat16, vec![1]),
    ] {
        let out = graph.create_named_value(name, dtype, static_shape(shape));
        graph.add_output(out);
        let mut node = Node::new(NodeId(0), op.name(), inputs, vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        graph.insert_node(node);
    }

    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    let mut session = if local_function {
        use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
        use prost::Message;
        let bytes = encode_gguf_model(&Model::new(&graph))?;
        let model = ModelProto::decode(bytes.as_slice())?;
        assert_eq!(model.functions.len(), graph.num_nodes());
        builder.model_bytes(bytes).build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let int = |values: [i32; 8]| {
        Tensor::from_raw(
            DataType::Int32,
            vec![2, 4],
            &values
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
    };
    let x = Tensor::from_f32(
        &[3, 4],
        &[
            16777216., 1., -16777216., 0., -0., -0., -0., -0., 2., 2., 1., 2.,
        ],
    )?;
    let m = Tensor::from_f32(
        &[2, 4],
        &[100., f32::NAN, 2., 2., 4., 3., f32::NAN, f32::NAN],
    )?;
    let a = int([1, 2, 3, 4, 5, 6, 7, 8])?;
    let b = int([1, 0, 3, 0, 5, 6, 0, 8])?;
    let h: Vec<_> = [2048., 1., -2048., 0.]
        .into_iter()
        .flat_map(|x| f16::from_f32(x).to_le_bytes())
        .collect();
    let h = Tensor::from_raw(DataType::Float16, vec![1, 4], &h)?;
    let bf: Vec<_> = [16777216., 1., -16777216., 0.]
        .into_iter()
        .flat_map(|x| bf16::from_f32(x).to_le_bytes())
        .collect();
    let bf = Tensor::from_raw(DataType::BFloat16, vec![1, 4], &bf)?;
    let out = session.run(&[
        ("x", &x),
        ("a", &a),
        ("b", &b),
        ("h", &h),
        ("bf", &bf),
        ("m", &m),
    ])?;
    assert_eq!(out[0].to_vec_f32(), [8.]);
    assert_eq!(out[1].to_vec_f32(), [1., 0., 7.]);
    assert_eq!(out[2].to_vec_f32(), [0.25, 0., 1.75]);
    assert_eq!(
        out[3]
            .to_vec_f32()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        [
            16777216_f32,
            16777216.,
            0.,
            0.,
            -0.,
            -0.,
            -0.,
            -0.,
            2.,
            4.,
            5.,
            7.
        ]
        .map(f32::to_bits)
    );
    assert_eq!(
        out[4].as_bytes(),
        [3_i32.to_le_bytes(), 0_i32.to_le_bytes()].concat()
    );
    assert_eq!(out[5].to_vec_i64(), [5]);
    assert_eq!(out[6].as_bytes(), f16::ONE.to_le_bytes());
    assert_eq!(out[7].as_bytes(), bf16::ZERO.to_le_bytes());
    Ok(())
}

fn encode_checked_gguf(
    graph: &Graph,
) -> anyhow::Result<(Vec<u8>, nxrt_loader::proto::onnx::ModelProto)> {
    use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
    use prost::Message;
    let bytes = encode_gguf_model(&Model::new(graph))?;
    let model = ModelProto::decode(bytes.as_slice())?;
    let graph_proto = model.graph.as_ref().context("exported graph")?;
    assert!(
        !model.functions.is_empty(),
        "expected at least one GGUF model function"
    );
    let leftover: Vec<_> = graph_proto
        .node
        .iter()
        .filter(|node| node.domain == ai_ggml::DOMAIN)
        .map(|node| node.op_type.as_str())
        .collect();
    assert!(
        leftover.is_empty(),
        "unconverted wire operators: {leftover:?}"
    );
    Ok((bytes, model))
}

#[test]
fn ggml_row_selection_cpu() -> anyhow::Result<()> {
    check_row_selection_function(false)
}

#[test]
fn gguf_local_row_selection_cpu() -> anyhow::Result<()> {
    check_row_selection_function(true)
}

fn check_row_selection_function(local_function: bool) -> anyhow::Result<()> {
    use ai_ggml::selection::{ARG_SORT, TOP_K};
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 5]));
    graph.add_input(x);
    for (name, op, attribute, value, width) in [
        ("ascending", ARG_SORT, "order", 0, 5),
        ("descending", ARG_SORT, "order", 1, 5),
        ("top", TOP_K, "k", 2, 2),
        ("empty", TOP_K, "k", 0, 0),
    ] {
        let output = graph.create_named_value(name, DataType::Int32, static_shape([3, width]));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![output]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert(attribute.into(), Attribute::Int(value));
        if name == "top" {
            let mut invalid = node.clone();
            invalid.attributes.insert("k".into(), Attribute::Int(6));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("exceeds row width")
            );
        }
        graph.insert_node(node);
    }
    let x = Tensor::from_f32(
        &[3, 5],
        &[
            4.,
            1.,
            7.,
            -3.,
            2.,
            2.,
            2.,
            1.,
            2.,
            0.,
            f32::NAN,
            -0.,
            0.,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    )?;
    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    let mut session = if local_function {
        builder
            .model_bytes(encode_checked_gguf(&graph)?.0)
            .build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let outputs = session.run(&[("x", &x)])?;
    for (out, (shape, expected)) in outputs.iter().zip([
        ([3, 5], &[3, 1, 4, 0, 2, 4, 2, 0, 1, 3, 4, 1, 2, 3, 0][..]),
        ([3, 5], &[2, 0, 4, 1, 3, 0, 1, 3, 2, 4, 3, 1, 2, 4, 0][..]),
        ([3, 2], &[2, 0, 0, 1, 3, 1][..]),
        ([3, 0], &[][..]),
    ]) {
        assert_eq!(out.dtype, DataType::Int32);
        assert_eq!(out.shape, shape);
        assert_eq!(
            out.as_bytes(),
            expected
                .iter()
                .flat_map(|&i: &i32| i.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn ggml_geometry_cpu() -> anyhow::Result<()> {
    check_geometry(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_geometry_metal() -> anyhow::Result<()> {
    check_geometry(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_geometry(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3]));
    let h = graph.create_named_value("h", DataType::Float16, static_shape([2, 1, 3]));
    graph.add_input(x);
    graph.add_input(h);
    for (name, op, input, dtype, shape, attrs) in [
        (
            "diag",
            ai_ggml::DIAG,
            vec![Some(x)],
            DataType::Float32,
            vec![3, 3],
            vec![],
        ),
        (
            "half_diag",
            ai_ggml::DIAG,
            vec![Some(h)],
            DataType::Float16,
            vec![2, 3, 3],
            vec![],
        ),
        (
            "fill",
            ai_ggml::FILL,
            vec![Some(h)],
            DataType::Float16,
            vec![2, 1, 3],
            vec![("value", -0.0)],
        ),
        (
            "range",
            ai_ggml::ARANGE,
            vec![],
            DataType::Float32,
            vec![5],
            vec![("start", -1.25), ("stop", 0.5), ("step", 0.375)],
        ),
    ] {
        let out = graph.create_named_value(name, dtype, static_shape(shape));
        graph.add_output(out);
        let mut node = Node::new(NodeId(0), op, input, vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes.extend(
            attrs
                .into_iter()
                .map(|(key, value)| (key.into(), Attribute::Float(value))),
        );
        if op == ai_ggml::ARANGE {
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("step".into(), Attribute::Float(0.));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("positive step")
            );
        }
        graph.insert_node(node);
    }
    let x_bits = [0x8000_0000_u32, 0x7fc0_0123, 0x4000_0000];
    let half_bits = [0x8000_u16, 0x7d21, 1, 0x3c00, 0xfc00, 0x7e04];
    let x = Tensor::from_raw(
        DataType::Float32,
        vec![3],
        &x_bits.map(u32::to_le_bytes).concat(),
    )?;
    let h = Tensor::from_raw(
        DataType::Float16,
        vec![2, 1, 3],
        &half_bits.map(u16::to_le_bytes).concat(),
    )?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let result = session.run(&[("x", &x), ("h", &h)])?;
    let mut expect = [0_u32; 9];
    for (i, value) in x_bits.into_iter().enumerate() {
        expect[i * 4] = value;
    }
    assert_eq!(result[0].as_bytes(), expect.map(u32::to_le_bytes).concat());
    let mut expect = [0_u16; 18];
    for (i, value) in half_bits.into_iter().enumerate() {
        expect[(i / 3) * 9 + (i % 3) * 4] = value;
    }
    assert_eq!(result[1].as_bytes(), expect.map(u16::to_le_bytes).concat());
    assert_eq!(
        result[2].as_bytes(),
        [0x8000_u16; 6].map(u16::to_le_bytes).concat()
    );
    assert_eq!(result[3].to_vec_f32(), [-1.25, -0.875, -0.5, -0.125, 0.25]);
    Ok(())
}

#[test]
fn ggml_pad_upscale_cpu() -> anyhow::Result<()> {
    check_pad_upscale(Arc::new(CpuExecutionProvider::new()?), true, false)
}

#[test]
fn gguf_local_pad_upscale_cpu() -> anyhow::Result<()> {
    check_pad_upscale(Arc::new(CpuExecutionProvider::new()?), true, true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_pad_upscale_metal() -> anyhow::Result<()> {
    check_pad_upscale(
        strict_metal(Arc::new(CpuExecutionProvider::new()?))?,
        false,
        false,
    )
}

fn check_pad_upscale(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    weighted: bool,
    local_function: bool,
) -> anyhow::Result<()> {
    use ai_ggml::geometry::{PAD, UPSCALE};
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    graph.add_input(x);
    let cases = [
        (
            "padded",
            [3, 4],
            &[0., 0., 0., 0., 2., 3., 0., 0., 5., 6., 0., 0.][..],
        ),
        (
            "wrapped",
            [3, 6],
            &[
                4., 5., 6., 4., 5., 6., 1., 2., 3., 1., 2., 3., 4., 5., 6., 4., 5., 6.,
            ][..],
        ),
        (
            "nearest",
            [3, 5],
            &[1., 1., 2., 2., 3., 1., 1., 2., 2., 3., 4., 4., 5., 5., 6.][..],
        ),
        (
            "aligned",
            [3, 6],
            &[
                1., 1., 1., 2., 2., 3., 1., 1., 1., 2., 2., 3., 4., 4., 4., 5., 5., 6.,
            ][..],
        ),
        (
            "bilinear",
            [3, 5],
            &[
                1., 1.4, 2., 2.6, 3., 2.5, 2.9, 3.5, 4.1, 4.5, 4., 4.4, 5., 5.6, 6.,
            ][..],
        ),
        (
            "bicubic",
            [3, 5],
            &[
                1., 1.40625, 2., 2.59375, 3., 2.5, 2.90625, 3.5, 4.09375, 4.5, 4., 4.40625, 5.,
                5.59375, 6.,
            ][..],
        ),
        ("antialias", [1, 2], &[2.875, 4.125][..]),
    ];
    let cases = &cases[..if weighted { cases.len() } else { 4 }];
    for &(name, shape, _) in cases {
        let out = graph.create_named_value(name, DataType::Float32, static_shape(shape));
        graph.add_output(out);
        let op = if matches!(name, "padded" | "wrapped") {
            PAD
        } else {
            UPSCALE
        };
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        if op == PAD {
            let pads = if name == "padded" {
                vec![1, -1, 0, 2]
            } else {
                vec![1, 3, 0, 0]
            };
            node.attributes.insert("pads".into(), Attribute::Ints(pads));
            if name == "wrapped" {
                node.attributes.insert("circular".into(), Attribute::Int(1));
            }
        } else {
            let mode = match name {
                "bilinear" | "antialias" => "bilinear",
                "bicubic" => "bicubic",
                _ => "nearest",
            };
            node.attributes
                .insert("mode".into(), Attribute::String(mode.into()));
            node.attributes.insert(
                "sizes".into(),
                Attribute::Ints(shape.map(|x| x as i64).to_vec()),
            );
            if matches!(name, "aligned" | "bicubic") {
                node.attributes
                    .insert("align_corners".into(), Attribute::Int(1));
            }
            if name == "antialias" {
                node.attributes
                    .insert("antialias".into(), Attribute::Int(1));
            }
        }
        graph.insert_node(node);
    }
    let builder = InferenceSession::builder().execution_provider(provider);
    let mut session = if local_function {
        builder
            .model_bytes(encode_checked_gguf(&graph)?.0)
            .build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let x = Tensor::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.])?;
    for (out, &(name, shape, expected)) in session.run(&[("x", &x)])?.iter().zip(cases) {
        assert_eq!(out.shape, shape, "{name}");
        for (actual, &expected) in out.to_vec_f32().into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 2e-6,
                "{name}: got {actual}, want {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_normalization_cpu() -> anyhow::Result<()> {
    check_normalization_function(false)
}

#[test]
fn gguf_local_normalization_cpu() -> anyhow::Result<()> {
    check_normalization_function(true)
}

fn check_normalization_function(local_function: bool) -> anyhow::Result<()> {
    use ai_ggml::normalization::Kind::*;
    use half::bf16;

    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let shape = [1, 3, 4, 2];
    let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2]));
    let bf = graph.create_named_value("bf", DataType::BFloat16, static_shape([2, 2]));
    for input in [x, w, bf] {
        graph.add_input(input);
    }
    for (name, op, inputs, dtype, size, epsilon) in [
        (
            "norm",
            Norm,
            vec![Some(x)],
            DataType::Float32,
            shape.to_vec(),
            0.25,
        ),
        (
            "rms",
            RmsNorm,
            vec![Some(x)],
            DataType::Float32,
            shape.to_vec(),
            0.25,
        ),
        (
            "weighted",
            RmsNormMul,
            vec![Some(x), Some(w)],
            DataType::Float32,
            shape.to_vec(),
            0.25,
        ),
        (
            "group",
            GroupNorm,
            vec![Some(x)],
            DataType::Float32,
            shape.to_vec(),
            0.25,
        ),
        (
            "l2",
            L2Norm,
            vec![Some(x)],
            DataType::Float32,
            shape.to_vec(),
            5.,
        ),
        (
            "bf_rms",
            RmsNorm,
            vec![Some(bf)],
            DataType::BFloat16,
            vec![2, 2],
            0.25,
        ),
    ] {
        let output = graph.create_named_value(name, dtype, static_shape(size));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op.name(), inputs, vec![output]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        if op == GroupNorm {
            node.attributes.insert("groups".into(), Attribute::Int(2));
        }
        if op == RmsNormMul {
            let mut invalid = node.clone();
            invalid.set_input(1, Some(bf));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("W must be FLOAT")
            );
        }
        graph.insert_node(node);
    }
    let input: Vec<_> = (0..24).map(|i| i as f32).collect();
    let weights = [2., -1., 0.5, 3.];
    let bf_input = [1., 2., 3., 4.];
    let bf_bytes: Vec<_> = bf_input
        .into_iter()
        .flat_map(|x| bf16::from_f32(x).to_le_bytes())
        .collect();
    let x = Tensor::from_f32(&shape, &input)?;
    let w = Tensor::from_f32(&[2, 2], &weights)?;
    let bf = Tensor::from_raw(DataType::BFloat16, vec![2, 2], &bf_bytes)?;
    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    let mut session = if local_function {
        use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
        use prost::Message;
        let bytes = encode_gguf_model(&Model::new(&graph))?;
        let model = ModelProto::decode(bytes.as_slice())?;
        assert_eq!(model.functions.len(), graph.num_nodes());
        builder.model_bytes(bytes).build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let out = session.run(&[("x", &x), ("w", &w), ("bf", &bf)])?;
    let float: Vec<_> = out[..5].iter().map(Tensor::to_vec_f32).collect();
    for (i, &x) in input.iter().enumerate() {
        let row = i / 2 * 2;
        let energy = input[row] * input[row] + input[row + 1] * input[row + 1];
        let rms = x / (energy / 2. + 0.25).sqrt();
        let group = if i < 16 { (7.5, 21.25) } else { (19.5, 5.25) };
        let expected = [
            (x - (row as f32 + 0.5)) / 0.5_f32.sqrt(),
            rms,
            rms * weights[i % 4],
            (x - group.0) / (group.1 + 0.25_f32).sqrt(),
            x / energy.sqrt().max(5.),
        ];
        for (op, want) in expected.into_iter().enumerate() {
            assert!((float[op][i] - want).abs() <= 2e-6, "op {op}, lane {i}");
        }
    }
    let bf_expected: Vec<_> = bf_input
        .iter()
        .enumerate()
        .flat_map(|(i, &x)| {
            let row = i / 2 * 2;
            let energy = bf_input[row] * bf_input[row] + bf_input[row + 1] * bf_input[row + 1];
            bf16::from_f32(x * (energy / 2. + 0.25).sqrt().recip()).to_le_bytes()
        })
        .collect();
    assert_eq!(out[5].as_bytes(), bf_expected);
    Ok(())
}

#[test]
fn ggml_movement_cpu() -> anyhow::Result<()> {
    check_movement(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_movement_metal() -> anyhow::Result<()> {
    check_movement(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_movement(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    concat: bool,
) -> anyhow::Result<()> {
    use ai_ggml::movement::*;
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([2, 3, 2]));
    let perm = graph.create_named_value("perm", DataType::Float16, static_shape([2, 2, 3]));
    let a = graph.create_named_value("a", DataType::Uint8, static_shape([36]));
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([72]));
    // 1,831 Q4_0 blocks cross the host copy cutoff and leave a partial GPU word.
    let blocks = 1831;
    let long = graph.create_named_value("long", DataType::Uint8, static_shape([blocks * 18]));
    for input in [x, a, b, long] {
        graph.add_input(input);
    }
    graph.add_output(perm);
    let mut node = Node::new(NodeId(0), PERMUTE, vec![Some(x)], vec![perm]);
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![1, 2, 0]));
    let mut invalid = node.clone();
    invalid
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![1, 1, 0]));
    assert!(
        ai_ggml::lower(&mut graph.clone(), &invalid)
            .unwrap_err()
            .contains("once")
    );
    graph.insert_node(node);

    for (name, op, inputs, dtype, dims, attrs) in [
        (
            "dup",
            DUP,
            vec![Some(perm)],
            DataType::Float16,
            vec![2, 2, 3],
            vec![],
        ),
        (
            "cont",
            CONT,
            vec![Some(perm)],
            DataType::Float16,
            vec![4, 3],
            vec![("shape", Attribute::Ints(vec![4, 3]))],
        ),
        (
            "reshape",
            RESHAPE,
            vec![Some(x)],
            DataType::Float16,
            vec![3, 4],
            vec![("shape", Attribute::Ints(vec![3, 4]))],
        ),
        (
            "transpose",
            TRANSPOSE,
            vec![Some(x)],
            DataType::Float16,
            vec![2, 2, 3],
            vec![],
        ),
        (
            "concat",
            CONCAT,
            vec![Some(x), Some(x)],
            DataType::Float16,
            vec![2, 6, 2],
            vec![("axis", Attribute::Int(1))],
        ),
        (
            "packed_reshape",
            RESHAPE,
            vec![Some(a)],
            DataType::Uint8,
            vec![36],
            vec![
                ("format", Attribute::String("gguf:q4_0".into())),
                ("shape", Attribute::Ints(vec![2, 32])),
                ("target_shape", Attribute::Ints(vec![1, 64])),
            ],
        ),
        (
            "packed_concat",
            CONCAT,
            vec![Some(a), Some(b)],
            DataType::Uint8,
            vec![108],
            vec![
                ("format", Attribute::String("gguf:q4_0".into())),
                ("shape", Attribute::Ints(vec![2, 32])),
                ("b_shape", Attribute::Ints(vec![2, 64])),
                ("axis", Attribute::Int(1)),
            ],
        ),
    ] {
        if !concat && op == CONCAT {
            continue;
        }
        let out = graph.create_named_value(name, dtype, static_shape(dims));
        graph.add_output(out);
        let mut node = Node::new(NodeId(0), op, inputs, vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .extend(attrs.into_iter().map(|(key, value)| (key.into(), value)));
        graph.insert_node(node);
    }
    let long_out =
        graph.create_named_value("long_out", DataType::Uint8, static_shape([blocks * 18]));
    graph.add_output(long_out);
    let mut long_dup = Node::new(NodeId(0), DUP, vec![Some(long)], vec![long_out]);
    long_dup.set_domain(ai_ggml::DOMAIN);
    long_dup
        .attributes
        .insert("format".into(), Attribute::String("gguf:q4_0".into()));
    long_dup
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![(blocks * 32) as i64]));
    graph.insert_node(long_dup);

    let bits = [
        0x8000_u16, 0x7d21, 1, 0x3c00, 0x3c01, 0xfc00, 0x7e04, 0x7bff, 0x4500, 0x0500, 0x7700,
        0x4800,
    ];
    let x = Tensor::from_raw(
        DataType::Float16,
        vec![2, 3, 2],
        &bits.map(u16::to_le_bytes).concat(),
    )?;
    let aa: Vec<u8> = (0..36).collect();
    let bb: Vec<u8> = (100..172).collect();
    let a = Tensor::from_raw(DataType::Uint8, vec![36], &aa)?;
    let b = Tensor::from_raw(DataType::Uint8, vec![72], &bb)?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let data: Vec<_> = (0..blocks * 18).map(|i| i as u8).collect();
    let long = Tensor::from_raw(DataType::Uint8, vec![data.len()], &data)?;
    let out = session.run(&[("x", &x), ("a", &a), ("b", &b), ("long", &long)])?;
    assert_eq!(out.last().unwrap().as_bytes(), data);
    let perm_expected = [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
        .map(|i| bits[i])
        .map(u16::to_le_bytes)
        .concat();
    for (value, dims) in out[..3].iter().zip([&[2, 2, 3][..], &[2, 2, 3], &[4, 3]]) {
        assert_eq!(value.shape, dims);
        assert_eq!(value.as_bytes(), perm_expected);
    }
    assert_eq!(out[3].as_bytes(), bits.map(u16::to_le_bytes).concat());
    let transposed = [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11]
        .map(|i| bits[i])
        .map(u16::to_le_bytes)
        .concat();
    assert_eq!(out[4].as_bytes(), transposed);
    let mut position = 5;
    if concat {
        assert_eq!(
            out[position].as_bytes(),
            [&bits[..6], &bits[..6], &bits[6..], &bits[6..]]
                .concat()
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        );
        position += 1;
    }
    assert_eq!(out[position].as_bytes(), aa);
    if concat {
        assert_eq!(
            out[position + 1].as_bytes(),
            [&aa[..18], &bb[..36], &aa[18..], &bb[36..]].concat()
        );
    }
    Ok(())
}

#[test]
fn ggml_view_copy_cpu() -> anyhow::Result<()> {
    check_view_copy(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_view_copy_metal() -> anyhow::Result<()> {
    check_view_copy(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_view_copy(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    use ai_ggml::movement::{CPY, VIEW};
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float16, static_shape([4]));
    let dest = graph.create_named_value("dest", DataType::Float32, static_shape([2, 2]));
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([72]));
    let packed_dest = graph.create_named_value("packed_dest", DataType::Uint8, static_shape([72]));
    let unpacked_dest =
        graph.create_named_value("unpacked_dest", DataType::Float32, static_shape([4, 32]));
    for id in [x, dest, packed, packed_dest, unpacked_dest] {
        graph.add_input(id);
    }
    let format = || Attribute::String("gguf:q4_0".into());
    let ints = |dims: &[i64]| Attribute::Ints(dims.to_vec());
    for (name, kind, inputs, dtype, dims, attrs) in [
        (
            "view",
            VIEW,
            vec![Some(x)],
            DataType::Float16,
            vec![2, 2],
            vec![
                ("shape", ints(&[2, 2])),
                ("strides", ints(&[1, 1])),
                ("offset", Attribute::Int(1)),
            ],
        ),
        (
            "copy",
            CPY,
            vec![Some(x), Some(dest)],
            DataType::Float32,
            vec![2, 2],
            vec![],
        ),
        (
            "packed_view",
            VIEW,
            vec![Some(packed)],
            DataType::Uint8,
            vec![36],
            vec![
                ("format", format()),
                ("shape", ints(&[4, 32])),
                ("target_shape", ints(&[2, 32])),
                ("strides", ints(&[2, 1])),
                ("offset", Attribute::Int(1)),
            ],
        ),
        (
            "packed_copy",
            CPY,
            vec![Some(packed), Some(packed_dest)],
            DataType::Uint8,
            vec![72],
            vec![
                ("format", format()),
                ("shape", ints(&[4, 32])),
                ("b_shape", ints(&[2, 64])),
            ],
        ),
        (
            "unpacked_copy",
            CPY,
            vec![Some(packed), Some(unpacked_dest)],
            DataType::Float32,
            vec![4, 32],
            vec![("format", format()), ("shape", ints(&[4, 32]))],
        ),
    ] {
        let y = graph.create_named_value(name, dtype, static_shape(dims));
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), kind, inputs, vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .extend(attrs.into_iter().map(|(n, v)| (n.into(), v)));
        if kind == VIEW {
            let mut invalid = node.clone();
            invalid
                .attributes
                .insert("offset".into(), Attribute::Int(100));
            assert!(
                ai_ggml::lower(&mut graph.clone(), &invalid)
                    .unwrap_err()
                    .contains("exceeds backing storage")
            );
        }
        graph.insert_node(node);
    }

    let half = [0x8000_u16, 1, 0x3c00, 0xc000];
    let x = Tensor::from_raw(
        DataType::Float16,
        vec![4],
        &half.map(u16::to_le_bytes).concat(),
    )?;
    let storage: Vec<_> = [0x99, 0xaa, 0xbb, 0xcc]
        .into_iter()
        .flat_map(|byte| [0, 0x3c].into_iter().chain([byte; 16]))
        .collect();
    let packed = Tensor::from_raw(DataType::Uint8, vec![72], &storage)?;
    let dest = Tensor::from_f32(&[2, 2], &[42.; 4])?;
    let packed_dest = Tensor::from_raw(DataType::Uint8, vec![72], &[42; 72])?;
    let unpacked_dest = Tensor::from_f32(&[4, 32], &[42.; 128])?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let out = session.run(&[
        ("x", &x),
        ("dest", &dest),
        ("packed", &packed),
        ("packed_dest", &packed_dest),
        ("unpacked_dest", &unpacked_dest),
    ])?;
    assert_eq!(
        out[0].as_bytes(),
        [1_u16, 0x3c00, 0x3c00, 0xc000]
            .map(u16::to_le_bytes)
            .concat()
    );
    assert_eq!(
        out[1].as_bytes(),
        [-0., 1. / 16777216., 1., -2.]
            .map(f32::to_le_bytes)
            .concat()
    );
    assert_eq!(
        out[2].as_bytes(),
        [&storage[18..36], &storage[54..72]].concat()
    );
    assert_eq!(out[3].as_bytes(), storage);
    assert_eq!(
        out[4].to_vec_f32(),
        [[1.; 32], [2.; 32], [3.; 32], [4.; 32]].concat()
    );
    assert_eq!(dest.to_vec_f32(), [42.; 4]);
    Ok(())
}

#[test]
fn ggml_quantizing_copy_cpu() -> anyhow::Result<()> {
    check_quantizing_copy_function(false)
}

#[test]
fn gguf_local_quantizing_copy_cpu() -> anyhow::Result<()> {
    check_quantizing_copy_function(true)
}

fn check_quantizing_copy_function(local_function: bool) -> anyhow::Result<()> {
    use ai_ggml::movement::CPY;
    use half::{bf16, f16};

    let mut input = [0.; 64];
    input[..4].copy_from_slice(&[-8., 8., 0.5, -0.5]);
    let expected = [
        vec![0, 0x3c, 0x80, 0x8f, 0x89],
        vec![0x88; 13],
        vec![0, 0x80],
        vec![0x88; 16],
    ]
    .concat();
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", dtype, static_shape([2, 32]));
        let b = graph.create_named_value("b", DataType::Uint8, static_shape([36]));
        let y = graph.create_named_value("y", DataType::Uint8, static_shape([36]));
        graph.add_input(x);
        graph.add_input(b);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), CPY, vec![Some(x), Some(b)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("format".into(), Attribute::String("gguf:q4_0".into()));
        node.attributes
            .insert("b_shape".into(), Attribute::Ints(vec![1, 64]));
        let mut invalid = graph.clone();
        invalid.value_mut(x).set_shape(static_shape([4, 16]));
        assert!(
            ai_ggml::lower(&mut invalid, &node)
                .unwrap_err()
                .contains("whole blocks per row")
        );
        graph.insert_node(node);
        let builder =
            InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
        let mut session = if local_function {
            builder
                .model_bytes(encode_checked_gguf(&graph)?.0)
                .build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let data: Vec<_> = input
            .into_iter()
            .flat_map(|value: f32| match dtype {
                DataType::Float32 => value.to_le_bytes().to_vec(),
                DataType::Float16 => f16::from_f32(value).to_le_bytes().to_vec(),
                _ => bf16::from_f32(value).to_le_bytes().to_vec(),
            })
            .collect();
        let x = Tensor::from_raw(dtype, vec![2, 32], &data)?;
        let b = Tensor::from_raw(DataType::Uint8, vec![36], &[42; 36])?;
        let out = session.run(&[("x", &x), ("b", &b)])?;
        assert_eq!(out[0].as_bytes(), expected, "{dtype:?}");
        assert_eq!(b.as_bytes(), [42; 36]);
    }
    Ok(())
}

#[test]
fn ggml_unary_family_cpu() -> anyhow::Result<()> {
    check_unary_family(Arc::new(CpuExecutionProvider::new()?), false, false)
}

#[test]
fn gguf_local_unary_family_cpu() -> anyhow::Result<()> {
    check_unary_family(Arc::new(CpuExecutionProvider::new()?), false, true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_unary_family_metal() -> anyhow::Result<()> {
    check_unary_family(
        strict_metal(Arc::new(CpuExecutionProvider::new()?))?,
        true,
        false,
    )
}

fn check_unary_family(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    direct_only: bool,
    local_function: bool,
) -> anyhow::Result<()> {
    use ai_ggml::unary::Kind;
    use half::{bf16, f16};
    // FLOAT, FLOAT16 and BFLOAT16 reference from ggml_projection --unary-family.
    let expected = [
        [
            [
                0x40800000, 0x3f000000, 0x00000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0xbf800000, 0xbf800000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
            ],
            [
                0x40800000, 0x3f000000, 0x00000000, 0xbf000000, 0xc0200000, 0xc1b00000,
            ],
            [
                0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
            ],
            [
                0xbf7fd40c, 0xbeec9a9f, 0x80000000, 0x3eec9a9f, 0x3f7c92c1, 0x3f800000,
            ],
            [
                0xbf7b4fab, 0xbec974d0, 0x80000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0x00000000, 0x00000000, 0x00000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0x3c9357d1, 0x3ec14d03, 0x3f000000, 0x3f1f597f, 0x3f6c948f, 0x3f800000,
            ],
            [
                0xb8934000, 0xbe1e0000, 0x80000000, 0x3eb10000, 0x401f0000, 0x41b00000,
            ],
            [
                0xbb90a964, 0xbe1933c7, 0x80000000, 0x3eb3661e, 0x401dc2ca, 0x41b00000,
            ],
            [
                0xbd9357d2, 0xbe414d03, 0x80000000, 0x3e9f597f, 0x4013dcd9, 0x41b00000,
            ],
            [
                0x80000000, 0xbe555555, 0x80000000, 0x3e955555, 0x4012aaab, 0x41b00000,
            ],
            [
                0x00000000, 0x3ed55555, 0x3f000000, 0x3f155555, 0x3f6aaaab, 0x3f800000,
            ],
            [
                0x3c960aae, 0x3f1b4598, 0x3f800000, 0x3fd3094c, 0x4142eb7f, 0x4f55ad6e,
            ],
            [
                0xbf7b4fab, 0xbec974d0, 0x00000000, 0x3f261298, 0x4132eb7f, 0x4f55ad6e,
            ],
            [
                0x3c94af29, 0x3ef2ba38, 0x3f317218, 0x3f795d1c, 0x40250c88, 0x41b00000,
            ],
            [
                0xb904e000, 0xbe1df8a2, 0x80000000, 0x3eb103af, 0x401f01a7, 0x41b00000,
            ],
            [
                0x3f70a88a, 0xbe15bd90, 0xbc1ecc26, 0x3ee9b862, 0x40cd3018, 0x43cd609a,
            ],
            [
                0xc0800000, 0xbf800000, 0x80000000, 0x00000000, 0x40000000, 0x41b00000,
            ],
            [
                0xc0800000, 0x80000000, 0x80000000, 0x3f800000, 0x40400000, 0x41b00000,
            ],
            [
                0xc0800000, 0xbf800000, 0x80000000, 0x3f800000, 0x40400000, 0x41b00000,
            ],
            [
                0xc0800000, 0x80000000, 0x80000000, 0x00000000, 0x40000000, 0x41b00000,
            ],
        ],
        [
            [
                0x40800000, 0x3f000000, 0x00000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0xbf800000, 0xbf800000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
            ],
            [
                0x40800000, 0x3f000000, 0x00000000, 0xbf000000, 0xc0200000, 0xc1b00000,
            ],
            [
                0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
            ],
            [
                0xbf7fe000, 0xbeeca000, 0x80000000, 0x3eeca000, 0x3f7ca000, 0x3f800000,
            ],
            [
                0xbf7b4000, 0xbec98000, 0x80000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0x00000000, 0x00000000, 0x00000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0x3c936000, 0x3ec14000, 0x3f000000, 0x3f1f6000, 0x3f6ca000, 0x3f800000,
            ],
            [
                0xb8934000, 0xbe1e0000, 0x80000000, 0x3eb10000, 0x401f0000, 0x41b00000,
            ],
            [
                0xbb90a000, 0xbe194000, 0x80000000, 0x3eb36000, 0x401dc000, 0x41b00000,
            ],
            [
                0xbd936000, 0xbe414000, 0x80000000, 0x3e9f6000, 0x4013e000, 0x41b00000,
            ],
            [
                0x80000000, 0xbe556000, 0x80000000, 0x3e956000, 0x4012a000, 0x41b00000,
            ],
            [
                0x00000000, 0x3ed56000, 0x3f000000, 0x3f156000, 0x3f6aa000, 0x3f800000,
            ],
            [
                0x3c960000, 0x3f1b4000, 0x3f800000, 0x3fd30000, 0x4142e000, 0x7f800000,
            ],
            [
                0xbf7b4000, 0xbec98000, 0x00000000, 0x3f262000, 0x4132e000, 0x7f800000,
            ],
            [
                0x3c94a000, 0x3ef2c000, 0x3f318000, 0x3f796000, 0x40250000, 0x41b00000,
            ],
            [
                0xb904e000, 0xbe1e0000, 0x80000000, 0x3eb10000, 0x401f0000, 0x41b00000,
            ],
            [
                0x3f70a000, 0xbe15c000, 0xbc1ec000, 0x3ee9c000, 0x40cd4000, 0x43cd6000,
            ],
            [
                0xc0800000, 0xbf800000, 0x80000000, 0x00000000, 0x40000000, 0x41b00000,
            ],
            [
                0xc0800000, 0x80000000, 0x80000000, 0x3f800000, 0x40400000, 0x41b00000,
            ],
            [
                0xc0800000, 0xbf800000, 0x80000000, 0x3f800000, 0x40400000, 0x41b00000,
            ],
            [
                0xc0800000, 0x80000000, 0x80000000, 0x00000000, 0x40000000, 0x41b00000,
            ],
        ],
        [
            [
                0x40800000, 0x3f000000, 0x00000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0xbf800000, 0xbf800000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
            ],
            [
                0x40800000, 0x3f000000, 0x00000000, 0xbf000000, 0xc0200000, 0xc1b00000,
            ],
            [
                0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x3f800000, 0x3f800000,
            ],
            [
                0xbf800000, 0xbeed0000, 0x80000000, 0x3eed0000, 0x3f7d0000, 0x3f800000,
            ],
            [
                0xbf7b0000, 0xbec90000, 0x80000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0x00000000, 0x00000000, 0x00000000, 0x3f000000, 0x40200000, 0x41b00000,
            ],
            [
                0x3c930000, 0x3ec10000, 0x3f000000, 0x3f1f0000, 0x3f6d0000, 0x3f800000,
            ],
            [
                0xb8930000, 0xbe1e0000, 0x80000000, 0x3eb10000, 0x401f0000, 0x41b00000,
            ],
            [
                0xbb910000, 0xbe190000, 0x80000000, 0x3eb30000, 0x401e0000, 0x41b00000,
            ],
            [
                0xbd930000, 0xbe410000, 0x80000000, 0x3e9f0000, 0x40140000, 0x41b00000,
            ],
            [
                0x80000000, 0xbe550000, 0x80000000, 0x3e950000, 0x40130000, 0x41b00000,
            ],
            [
                0x00000000, 0x3ed50000, 0x3f000000, 0x3f150000, 0x3f6b0000, 0x3f800000,
            ],
            [
                0x3c960000, 0x3f1b0000, 0x3f800000, 0x3fd30000, 0x41430000, 0x4f560000,
            ],
            [
                0xbf7b0000, 0xbec90000, 0x00000000, 0x3f260000, 0x41330000, 0x4f560000,
            ],
            [
                0x3c950000, 0x3ef30000, 0x3f310000, 0x3f790000, 0x40250000, 0x41b00000,
            ],
            [
                0xb9050000, 0xbe1e0000, 0x80000000, 0x3eb10000, 0x401f0000, 0x41b00000,
            ],
            [
                0x3f710000, 0xbe160000, 0xbc1f0000, 0x3eea0000, 0x40cd0000, 0x43cd0000,
            ],
            [
                0xc0800000, 0xbf800000, 0x80000000, 0x00000000, 0x40000000, 0x41b00000,
            ],
            [
                0xc0800000, 0x80000000, 0x80000000, 0x3f800000, 0x40400000, 0x41b00000,
            ],
            [
                0xc0800000, 0xbf800000, 0x80000000, 0x3f800000, 0x40400000, 0x41b00000,
            ],
            [
                0xc0800000, 0x80000000, 0x80000000, 0x00000000, 0x40000000, 0x41b00000,
            ],
        ],
    ];
    let input = [-4., -0.5, -0., 0.5, 2.5, 22.];
    for (dtype, expected) in [DataType::Float32, DataType::Float16, DataType::BFloat16]
        .into_iter()
        .zip(expected)
    {
        let kinds: Vec<_> = Kind::ALL
            .iter()
            .copied()
            .zip(expected)
            .filter(|(kind, _)| !direct_only || kind.direct())
            .collect();
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", dtype, static_shape([6]));
        graph.add_input(x);
        for &(kind, _) in &kinds {
            let y = graph.create_named_value(kind.name(), dtype, static_shape([6]));
            graph.add_output(y);
            let mut node = Node::new(NodeId(0), kind.name(), vec![Some(x)], vec![y]);
            node.set_domain(ai_ggml::DOMAIN);
            if kind == Kind::Xielu {
                node.attributes.extend(
                    [
                        ("alpha_n", -0.5),
                        ("alpha_p", 0.25),
                        ("beta", 0.5),
                        ("epsilon", -0.01),
                    ]
                    .map(|(key, value)| (key.into(), Attribute::Float(value))),
                );
            }
            graph.insert_node(node);
        }
        let bytes: Vec<_> = input
            .into_iter()
            .flat_map(|x: f32| match dtype {
                DataType::Float32 => x.to_le_bytes().to_vec(),
                DataType::Float16 => f16::from_f32(x).to_le_bytes().to_vec(),
                _ => bf16::from_f32(x).to_le_bytes().to_vec(),
            })
            .collect();
        let input = Tensor::from_raw(dtype, vec![6], &bytes)?;
        let builder = InferenceSession::builder().execution_provider(provider.clone());
        let mut session = if local_function {
            use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
            use prost::Message;
            let bytes = encode_gguf_model(&Model::new(&graph))?;
            let proto = ModelProto::decode(bytes.as_slice())?;
            assert_eq!(proto.functions.len(), kinds.len());
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let outputs = session.run(&[("x", &input)])?;
        for (out, &(kind, bits)) in outputs.iter().zip(&kinds) {
            assert_eq!(out.dtype, dtype);
            for (lane, (raw, want)) in out
                .as_bytes()
                .chunks_exact(dtype.byte_size())
                .zip(bits)
                .enumerate()
            {
                let expected = f32::from_bits(want);
                let actual = match dtype {
                    DataType::Float32 => f32::from_le_bytes(raw.try_into()?),
                    DataType::Float16 => f16::from_le_bytes(raw.try_into()?).to_f32(),
                    _ => bf16::from_le_bytes(raw.try_into()?).to_f32(),
                };
                let matches = if expected == 0. || !expected.is_finite() {
                    actual.to_bits() == expected.to_bits()
                } else {
                    (actual - expected).abs() <= 2e-6 * expected.abs().max(1.0)
                };
                assert!(
                    matches,
                    "{} {dtype:?} lane {lane}: got {actual:?}, expected {expected:?}",
                    kind.name()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_activation_back_cpu() -> anyhow::Result<()> {
    check_activation_back(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_activation_back_metal() -> anyhow::Result<()> {
    check_activation_back(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_activation_back(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    // ggml_projection --activation-back, ordered by dtype, then operation.
    let expected = [
        [
            [-0.10532922, -0.78011644, 0.25, -0.1849903, 1.6491016, -2.0],
            [
                0.03532541,
                -0.70501107,
                0.125,
                -0.058750927,
                0.105155565,
                -0.0,
            ],
        ],
        [
            [-0.10534668, -0.78027344, 0.25, -0.18493652, 1.6494141, -2.0],
            [
                0.035339355,
                -0.7050781,
                0.125,
                -0.058746338,
                0.105163574,
                -0.0,
            ],
        ],
    ];
    for (dtype, expected) in [DataType::Float32, DataType::Float16]
        .into_iter()
        .zip(expected)
    {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let dy = graph.create_named_value("dy", dtype, static_shape([2, 3]));
        let x = graph.create_named_value("x", dtype, static_shape([2, 3]));
        graph.add_input(dy);
        graph.add_input(x);
        for op in [ai_ggml::SILU_BACK, ai_ggml::SIGMOID_BACK] {
            let dx = graph.create_named_value(op, dtype, static_shape([2, 3]));
            graph.add_output(dx);
            let mut node = Node::new(NodeId(0), op, vec![Some(dy), Some(x)], vec![dx]);
            node.set_domain(ai_ggml::DOMAIN);
            let mut invalid_graph = graph.clone();
            let wrong_dy = invalid_graph.create_value(dtype, static_shape([3, 2]));
            let mut invalid = node.clone();
            invalid.set_input(0, Some(wrong_dy));
            let error =
                ai_ggml::lower(&mut invalid_graph, &invalid).expect_err("reject mismatched DY");
            assert!(error.contains("DY and X with identical shape"), "{error}");
            graph.insert_node(node);
        }
        let tensor = |values: [f32; 6]| {
            let bytes: Vec<_> = values
                .into_iter()
                .flat_map(|v| {
                    if dtype == DataType::Float16 {
                        half::f16::from_f32(v).to_le_bytes().to_vec()
                    } else {
                        v.to_le_bytes().to_vec()
                    }
                })
                .collect();
            Tensor::from_raw(dtype, vec![2, 3], &bytes)
        };
        let x = tensor([-4.0, -0.5, 0.0, 0.5, 2.5, 22.0])?;
        let dy = tensor([2.0, -3.0, 0.5, -0.25, 1.5, -2.0])?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let outputs = session.run(&[("dy", &dy), ("x", &x)])?;
        assert_eq!(outputs.len(), 2);
        for (output, expected) in outputs.iter().zip(expected) {
            assert_eq!(output.dtype, dtype);
            assert_eq!(output.as_bytes().len(), expected.len() * dtype.byte_size());
            for (raw, expected) in output
                .as_bytes()
                .chunks_exact(dtype.byte_size())
                .zip(expected)
            {
                let actual = if dtype == DataType::Float16 {
                    half::f16::from_le_bytes(raw.try_into()?).to_f32()
                } else {
                    f32::from_le_bytes(raw.try_into()?)
                };
                assert!(
                    (actual - expected).abs() <= 2e-6,
                    "{dtype:?}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_repeat_back_cpu() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4, 6]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), ai_ggml::REPEAT_BACK, vec![Some(x)], vec![y]);
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![2, 4]));
    let error = ai_ggml::lower(&mut graph, &node).expect_err("reject fractional repeat factors");
    assert!(error.contains("whole multiples"), "{error}");
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![2, 3]));
    graph.insert_node(node);

    let mut samples: Vec<_> = (0..48).map(|i| i as f32 - 20.0).collect();
    samples[0] = 1e20;
    samples[3] = 1.0;
    samples[12] = -1e20;
    samples[15] = 3.0;
    let x = Tensor::from_f32(&[2, 4, 6], &samples)?;
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(Arc::new(CpuExecutionProvider::new()?))
        .build()?;
    let output = session.run(&[("x", &x)])?;
    // ggml_projection --repeat-back, with cancellation sensitive to sum order.
    let expected = Tensor::from_f32(&[2, 3], &[49., 4., 12., 44., 52., 60.])?;
    assert_eq!(output[0].as_bytes(), expected.as_bytes());
    Ok(())
}

#[test]
fn ggml_softmax_back_cpu() -> anyhow::Result<()> {
    check_softmax_back(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_softmax_back_metal() -> anyhow::Result<()> {
    check_softmax_back(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_softmax_back(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let dy = graph.create_named_value("dy", DataType::Float32, static_shape([2, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3]));
    let dx = graph.create_named_value("dx", DataType::Float32, static_shape([2, 3]));
    graph.add_input(dy);
    graph.add_input(y);
    graph.add_output(dx);
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::SOFT_MAX_BACK,
        vec![Some(dy), Some(y)],
        vec![dx],
    );
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("scale".into(), Attribute::Float(0.625));
    node.attributes
        .insert("max_bias".into(), Attribute::Float(1.0));
    let error = ai_ggml::lower(&mut graph, &node).expect_err("reject nonzero max_bias");
    assert!(error.contains("max_bias to FLOAT zero"), "{error}");
    node.attributes
        .insert("max_bias".into(), Attribute::Float(0.0));
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let dy = Tensor::from_f32(&[2, 3], &[2., -4., 6., -1., 3., 7.])?;
    let y = Tensor::from_f32(&[2, 3], &[0.25, 0.5, 0.25, 0.125, 0.125, 0.75])?;
    let outputs = session.run(&[("dy", &dy), ("y", &y)])?;
    // ggml_projection --softmax-back.
    let expected = Tensor::from_f32(
        &[2, 3],
        &[0.3125, -1.25, 0.9375, -0.5078125, -0.1953125, 0.703125],
    )?;
    assert_eq!(outputs[0].as_bytes(), expected.as_bytes());
    Ok(())
}

#[test]
#[ignore = "requires packed OutProd references from the pinned ggml fixture generator"]
fn ggml_packed_out_prod_reference_cpu() -> anyhow::Result<()> {
    check_packed_out_prod_reference(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires packed OutProd references and the Drift Metal backend"]
fn ggml_packed_out_prod_reference_metal() -> anyhow::Result<()> {
    check_packed_out_prod_reference(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_packed_out_prod_reference(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml reference directory")?,
    );
    let rhs: Vec<_> = (0..24).map(|i| ((i % 11) as f32 - 5.0) / 8.0).collect();
    let b = Tensor::from_f32(&[2, 2, 3, 2], &rhs)?;
    let mut covered = 0;
    for &format in Format::ALL {
        let (block_width, block_bytes) = format.block();
        let width = 2 * block_width;
        let bytes = 2 * 2 * 3 * 2 * block_bytes;
        let out_shape = [2, 2, 2, width];
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let lhs = graph.create_named_value("a", DataType::Uint8, static_shape([bytes]));
        let rhs = graph.create_named_value("b", DataType::Float32, static_shape([2, 2, 3, 2]));
        let out = graph.create_named_value("y", DataType::Float32, static_shape(out_shape));
        graph.add_input(lhs);
        graph.add_input(rhs);
        graph.add_output(out);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::OUT_PROD,
            vec![Some(lhs), Some(rhs)],
            vec![out],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![2, 2, 3, width as i64]));
        if matches!(format, Format::Q8_1 | Format::Q8K) {
            let error = ai_ggml::lower(&mut graph, &node).expect_err("reject dot-only encoding");
            assert!(error.contains(format.name()), "{error}");
            continue;
        }
        graph.insert_node(node);
        let packed: Vec<_> = (0..bytes)
            .map(|i| 0x20 + ((17 * i + i / block_bytes) % 31) as u8)
            .collect();
        let a = Tensor::from_raw(DataType::Uint8, vec![bytes], &packed)?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile packed OutProd for {}", format.name()))?;
        let outputs = session
            .run(&[("a", &a), ("b", &b)])
            .with_context(|| format!("run packed OutProd for {}", format.name()))?;
        assert_eq!(outputs[0].shape, out_shape);

        let path = directory.join(format!("ggml-out-prod-{}.f32", format as u8));
        let reference = std::fs::read(&path)
            .with_context(|| format!("read packed OutProd reference {}", path.display()))?;
        let actual = outputs[0].to_vec_f32();
        assert_eq!(reference.len(), actual.len() * size_of::<f32>());
        let expected: Vec<_> = reference
            .chunks_exact(4)
            .map(|lane| lane.try_into().map(f32::from_le_bytes))
            .collect::<Result<_, _>>()?;
        for (row, (actual, expected)) in actual
            .chunks_exact(width)
            .zip(expected.chunks_exact(width))
            .enumerate()
        {
            let scale = expected.iter().fold(0_f32, |max, &x| max.max(x.abs()));
            for (lane, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 3e-6 * scale.max(1e-30),
                    "{} row {row}, lane {lane}: got {actual}, ggml returned {expected}",
                    format.name()
                );
            }
        }
        covered += 1;
    }
    assert_eq!(covered, 26);
    Ok(())
}

#[test]
fn ggml_rms_norm_back_cpu() -> anyhow::Result<()> {
    check_rms_norm_back_function(false)
}

#[test]
fn gguf_local_rms_norm_back_cpu() -> anyhow::Result<()> {
    check_rms_norm_back_function(true)
}

fn check_rms_norm_back_function(local_function: bool) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let dy = graph.create_named_value("dy", DataType::Float32, static_shape([2, 4]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    let dx = graph.create_named_value("dx", DataType::Float32, static_shape([2, 4]));
    graph.add_input(dy);
    graph.add_input(x);
    graph.add_output(dx);
    let mut node = Node::new(
        NodeId(0),
        ai_ggml::normalization::Kind::RmsNormBack.name(),
        vec![Some(dy), Some(x)],
        vec![dx],
    );
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes
        .insert("epsilon".into(), Attribute::Float(0.25));
    let mut wrong = graph.clone();
    node.set_input(
        1,
        Some(wrong.create_value(DataType::Float32, static_shape([4, 2]))),
    );
    let error = ai_ggml::lower(&mut wrong, &node).expect_err("reject mismatched X");
    assert!(error.contains("matching DY shape"), "{error}");
    node.set_input(1, Some(x));
    graph.insert_node(node);
    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    let mut session = if local_function {
        use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
        use prost::Message;
        let bytes = encode_gguf_model(&Model::new(&graph))?;
        let model = ModelProto::decode(bytes.as_slice())?;
        assert_eq!(model.functions.len(), graph.num_nodes());
        builder.model_bytes(bytes).build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let dy = Tensor::from_f32(&[2, 4], &[1e8, 1., -1e8, 3., 2., -1., 0.5, 5.])?;
    let x = Tensor::from_f32(&[2, 4], &[1., 1., 1., 1., 0., 0., 0., 0.])?;
    let output = session.run(&[("dy", &dy), ("x", &x)])?;
    // ggml_projection --rms-norm-back. FLOAT-only accumulation loses 1
    // in the first dot product, changing both small gradients materially.
    let expected = [
        89_442_720.,
        0.17888543,
        -89_442_720.,
        1.9677398,
        4.,
        -2.,
        1.,
        10.,
    ];
    assert_eq!(output[0].shape, [2, 4]);
    for (actual, expected) in output[0].to_vec_f32().into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 2e-7 * expected.abs(),
            "{actual} != {expected}"
        );
    }
    Ok(())
}

#[test]
fn ggml_get_rows_back_cpu() -> anyhow::Result<()> {
    check_get_rows_back_function(false)
}

#[test]
fn gguf_local_get_rows_back_cpu() -> anyhow::Result<()> {
    check_get_rows_back_function(true)
}

fn check_get_rows_back_function(local_function: bool) -> anyhow::Result<()> {
    let ids = |values: [i32; 4]| {
        let bytes: Vec<_> = values.into_iter().flat_map(i32::to_le_bytes).collect();
        Tensor::from_raw(DataType::Int32, vec![4], &bytes)
    };
    let valid = ids([2, 2, 2, 0])?;
    let negative = ids([2, 2, -1, 0])?;
    let overflow = ids([2, 2, 3, 0])?;
    for (dtype, large, lane) in [
        (DataType::Float32, 1e8_f32, 0.0),
        (DataType::Float16, 32768.0, 1.0),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let dy = graph.create_named_value("dy", dtype, static_shape([4, 2]));
        let rows = graph.create_named_value("ids", DataType::Int32, static_shape([4]));
        let dx = graph.create_named_value("dx", DataType::Float32, static_shape([3, 2]));
        graph.add_input(dy);
        graph.add_input(rows);
        graph.add_output(dx);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::GET_ROWS_BACK,
            vec![Some(dy), Some(rows)],
            vec![dx],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes.insert("rows".into(), Attribute::Int(3));
        graph.insert_node(node);
        let builder =
            InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
        let mut session = if local_function {
            use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
            use prost::Message;
            let bytes = encode_gguf_model(&Model::new(&graph))?;
            let model = ModelProto::decode(bytes.as_slice())?;
            assert_eq!(model.functions.len(), graph.num_nodes());
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let values = [large, 2., 1., 3., -large, -1., -2., 4.];
        let dy = if dtype == DataType::Float32 {
            Tensor::from_f32(&[4, 2], &values)?
        } else {
            let bytes: Vec<_> = values
                .into_iter()
                .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                .collect();
            Tensor::from_raw(dtype, vec![4, 2], &bytes)?
        };
        for (invalid, message) in [(&negative, "IDs[2] is -1"), (&overflow, "IDs[2] is 3")] {
            let error = session
                .run(&[("dy", &dy), ("ids", invalid)])
                .expect_err("reject invalid row");
            let expected_error = if local_function {
                "out of range"
            } else {
                message
            };
            assert!(error.to_string().contains(expected_error), "{error}");
        }
        let outputs = session.run(&[("dy", &dy), ("ids", &valid)])?;
        // ggml_projection --get-rows-back.
        let expected = Tensor::from_f32(&[3, 2], &[-2., 4., 0., 0., lane, 4.])?;
        assert_eq!(outputs[0].dtype, DataType::Float32);
        assert_eq!(outputs[0].shape, [3, 2]);
        assert_eq!(outputs[0].as_bytes(), expected.as_bytes());
    }
    Ok(())
}

#[test]
fn ggml_cross_entropy_cpu() -> anyhow::Result<()> {
    check_cross_entropy(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_cross_entropy_metal() -> anyhow::Result<()> {
    check_cross_entropy(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_cross_entropy(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2, 3]));
    let labels = graph.create_named_value("labels", DataType::Float32, static_shape([2, 2, 3]));
    let dy = graph.create_named_value("dy", DataType::Float32, static_shape([1]));
    let loss = graph.create_named_value("loss", DataType::Float32, static_shape([1]));
    let dx = graph.create_named_value("dx", DataType::Float32, static_shape([2, 2, 3]));
    for id in [x, labels, dy] {
        graph.add_input(id);
    }
    for (op, inputs, out) in [
        (
            ai_ggml::CROSS_ENTROPY_LOSS,
            vec![Some(x), Some(labels)],
            loss,
        ),
        (
            ai_ggml::CROSS_ENTROPY_LOSS_BACK,
            vec![Some(dy), Some(x), Some(labels)],
            dx,
        ),
    ] {
        graph.add_output(out);
        let mut node = Node::new(NodeId(0), op, inputs, vec![out]);
        node.set_domain(ai_ggml::DOMAIN);
        if op == ai_ggml::CROSS_ENTROPY_LOSS_BACK {
            let mut invalid = graph.clone();
            let mut wrong_grad = node.clone();
            wrong_grad.set_input(
                0,
                Some(invalid.create_value(DataType::Float32, static_shape([2]))),
            );
            let error = ai_ggml::lower(&mut invalid, &wrong_grad).expect_err("reject nonscalar DY");
            assert!(error.contains("DY with scalar or [1] shape"), "{error}");
        }
        graph.insert_node(node);
    }
    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;
    let shape = [2, 2, 3];
    let logits = Tensor::from_f32(
        &shape,
        &[
            1000., 1001., 1003., 0., 0., 0., -4., -2., 3., -1000., -1001., -1002.,
        ],
    )?;
    let labels = Tensor::from_f32(
        &shape,
        &[0.125, 0.375, 0.5, 1., 0., 0., 0., 0.75, 0.25, 0.5, 0., 0.5],
    )?;
    let dy = Tensor::from_f32(&[1], &[-1.5])?;
    let out = session.run(&[("x", &logits), ("labels", &labels), ("dy", &dy)])?;
    assert_eq!(out[0].shape, [1]);
    assert_eq!(out[1].shape, shape);
    // ggml_projection --cross-entropy.
    let expected_loss = 1.8896713;
    let expected_dx = [
        0.031121224,
        0.097801805,
        -0.12892303,
        0.24999999,
        -0.125,
        -0.125,
        -0.0003393597,
        0.27874243,
        -0.2784031,
        -0.061965354,
        -0.09177318,
        0.15373853,
    ];
    let loss = out[0].to_vec_f32()[0];
    assert!(
        (loss - expected_loss).abs() <= 2e-6,
        "{loss} != {expected_loss}"
    );
    for (actual, expected) in out[1].to_vec_f32().into_iter().zip(expected_dx) {
        assert!((actual - expected).abs() <= 2e-6, "{actual} != {expected}");
    }
    Ok(())
}

#[test]
fn ggml_pool_2d_back_cpu() -> anyhow::Result<()> {
    check_pool_2d_back_function(false)
}

#[test]
fn gguf_local_pool_2d_back_cpu() -> anyhow::Result<()> {
    check_pool_2d_back_function(true)
}

fn check_pool_2d_back_function(local_function: bool) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let dy = graph.create_named_value("dy", DataType::Float32, static_shape([2, 1, 4]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2, 3]));
    graph.add_input(dy);
    graph.add_input(x);
    for mode in ["max", "average"] {
        let dx = graph.create_named_value(mode, DataType::Float32, static_shape([2, 2, 3]));
        graph.add_output(dx);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::POOL_2D_BACK,
            vec![Some(dy), Some(x)],
            vec![dx],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
        node.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![2, 2]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0]));
        let error = ai_ggml::lower(&mut graph, &node).expect_err("reject DY with wrong width");
        assert!(error.contains("expected [2, 1, 2]"), "{error}");
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 1]));
        graph.insert_node(node);
    }
    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    let mut session = if local_function {
        builder
            .model_bytes(encode_checked_gguf(&graph)?.0)
            .build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let dy = Tensor::from_f32(&[2, 1, 4], &[4., 8., 12., 16., -4., -8., -12., -16.])?;
    let x = Tensor::from_f32(
        &[2, 2, 3],
        &[3., 3., 0., 3., 2., 1., -1., -1., -3., -2., -1., -3.],
    )?;
    let outputs = session.run(&[("dy", &dy), ("x", &x)])?;
    // ggml_projection --pool-2d-back.
    let expected = [
        [12., 12., 0., 0., 0., 16., -12., -12., -16., 0., 0., 0.],
        [3., 5., 7., 3., 5., 7., -3., -5., -7., -3., -5., -7.],
    ];
    assert_eq!(outputs.len(), expected.len());
    for (output, expected) in outputs.iter().zip(expected) {
        assert_eq!(output.shape, [2, 2, 3]);
        assert_eq!(output.to_vec_f32(), expected);
    }
    Ok(())
}

#[test]
fn ggml_im2col_back_cpu() -> anyhow::Result<()> {
    check_im2col_back_function(false)
}

#[test]
fn gguf_local_im2col_back_cpu() -> anyhow::Result<()> {
    check_im2col_back_function(true)
}

fn check_im2col_back_function(local_function: bool) -> anyhow::Result<()> {
    // ggml_projection --im2col-back.
    let expected_1d = [
        0, -11, 0, -3, 0, 1, 0, -7, 0, 1, 0, 3, 0, 13, 0, -13, 0, -4, 0, 0, 0, -9, 0, -2,
    ];
    let expected_2d = [
        0, -7, 0, 1, 0, -12, 0, 3, 0, -5, 0, 2, 0, 1, 0, 5, 0, 4, 0, 11, 0, 3, 0, 6, 0, 6, 0, -1,
        0, -3, 0, -1, 0, -9, 0, 0, 0, -3, 0, 3, 0, -4, 0, 7, 0, -1, 0, 4,
    ];
    for (target, patches, expected) in [
        (&[2, 2, 6][..], &[2, 3, 4][..], &expected_1d[..]),
        (&[2, 2, 3, 4][..], &[2, 2, 2, 8][..], &expected_2d[..]),
    ] {
        let two_dimensional = target.len() == 4;
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let dy = graph.create_named_value(
            "dy",
            DataType::Float32,
            static_shape(patches.iter().copied()),
        );
        let dx = graph.create_named_value(
            "dx",
            DataType::Float32,
            static_shape(target.iter().copied()),
        );
        graph.add_input(dy);
        graph.add_output(dx);
        let mut node = Node::new(NodeId(0), ai_ggml::IM2COL_BACK, vec![Some(dy)], vec![dx]);
        node.set_domain(ai_ggml::DOMAIN);
        let spatial = |h, w| Attribute::Ints(if two_dimensional { vec![h, w] } else { vec![w] });
        node.attributes.extend([
            (
                "shape".into(),
                Attribute::Ints(target.iter().map(|&n| n as i64).collect()),
            ),
            ("kernel_shape".into(), spatial(2, 2)),
            ("strides".into(), spatial(1, 2)),
            ("pads".into(), spatial(0, 1)),
            ("dilations".into(), spatial(1, 1)),
        ]);
        let error =
            ai_ggml::lower(&mut graph, &node).expect_err("reject DY with wrong window extent");
        assert!(
            error.contains("bind FLOAT Im2ColBack DY with shape"),
            "{error}"
        );
        node.attributes.insert("dilations".into(), spatial(1, 2));
        graph.insert_node(node);
        let samples: Vec<_> = (0..patches.iter().product::<usize>())
            .map(|i| (i % 17) as f32 - 8.0)
            .collect();
        let dy = Tensor::from_f32(patches, &samples)?;
        let builder =
            InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
        let mut session = if local_function {
            let (bytes, model) = encode_checked_gguf(&graph)?;
            assert!(
                model.functions[0]
                    .node
                    .iter()
                    .any(|node| node.op_type == "Col2Im")
            );
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let outputs = session.run(&[("dy", &dy)])?;
        assert_eq!(outputs[0].shape, target);
        assert_eq!(
            outputs[0].to_vec_f32(),
            expected.iter().map(|&n| n as f32).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn ggml_optimizer_steps_cpu() -> anyhow::Result<()> {
    check_optimizer_steps(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_optimizer_steps_metal() -> anyhow::Result<()> {
    check_optimizer_steps(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_optimizer_steps(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    // ggml_projection --optimizer-step. AdamW records W, M and V at each step.
    let sgd = [
        [1.8125, -0.71875, -0.0625, 2.90625],
        [1.8779297, -0.72314453, -0.18652344, 2.9233398],
    ];
    let adamw = [
        [
            [1.8451923, -0.8415278, -0.11764706, 2.831608],
            [0.75, -1.125, 0.25, 0.375],
            [1., 1.1875, 0.0625, 0.375],
        ],
        [
            [1.8340837, -0.8035857, -0.17521434, 2.810345],
            [-0.375, -0.4375, 1.125, -0.3125],
            [1.3125, 0.90625, 1.046875, 0.53125],
        ],
    ];
    for op in [ai_ggml::OPT_STEP_SGD, ai_ggml::OPT_STEP_ADAMW] {
        let is_adamw = op == ai_ggml::OPT_STEP_ADAMW;
        let param_count = if is_adamw { 7 } else { 2 };
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let mut inputs = Vec::new();
        let mut input_names = vec!["w", "g"];
        if is_adamw {
            input_names.extend(["m", "v"]);
        }
        for name in input_names {
            let id = graph.create_named_value(name, DataType::Float32, static_shape([2, 2]));
            graph.add_input(id);
            inputs.push(Some(id));
        }
        let params = graph.create_named_value("p", DataType::Float32, static_shape([param_count]));
        graph.add_input(params);
        inputs.push(Some(params));
        let output_names = if is_adamw {
            &["w_next", "m_next", "v_next"][..]
        } else {
            &["w_next"][..]
        };
        let mut outputs = Vec::new();
        for &name in output_names {
            let id = graph.create_named_value(name, DataType::Float32, static_shape([2, 2]));
            graph.add_output(id);
            outputs.push(id);
        }
        let mut node = Node::new(NodeId(0), op, inputs, outputs);
        node.set_domain(ai_ggml::DOMAIN);
        if is_adamw {
            let mut invalid = node.clone();
            invalid.pop_output();
            let error =
                ai_ggml::lower(&mut graph, &invalid).expect_err("require both moment outputs");
            assert!(error.contains("M_next, V_next"), "{error}");
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("build {op}"))?;
        let shape = [2, 2];
        let mut state = vec![Tensor::from_f32(&shape, &[2., -1., 0., 3.])?];
        if is_adamw {
            state.push(Tensor::from_f32(&shape, &[0.5, -0.25, 0., 0.75])?);
            state.push(Tensor::from_f32(&shape, &[1., 0.25, 0., 0.5])?);
        }
        for (step, grad) in [[1., -2., 0.5, 0.], [-1.5, 0.25, 2., -1.]]
            .into_iter()
            .enumerate()
        {
            let grad = Tensor::from_f32(&shape, &grad)?;
            let alpha = [0.125, 0.0625][step];
            let params = if is_adamw {
                Tensor::from_f32(
                    &[7],
                    &[
                        alpha,
                        0.5,
                        0.75,
                        0.03125,
                        0.25,
                        [2., 4. / 3.][step],
                        [4., 16. / 7.][step],
                    ],
                )?
            } else {
                Tensor::from_f32(&[2], &[alpha, 0.25])?
            };
            let mut inputs = vec![("w", &state[0]), ("g", &grad), ("p", &params)];
            if is_adamw {
                inputs.extend([("m", &state[1]), ("v", &state[2])]);
            }
            let expected = if is_adamw {
                &adamw[step][..]
            } else {
                std::slice::from_ref(&sgd[step])
            };
            let actual = session
                .run(&inputs)
                .with_context(|| format!("run {op} step {step}"))?;
            assert_eq!(actual.len(), expected.len());
            for (slot, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(actual.shape, shape);
                for (actual, &expected) in actual.to_vec_f32().into_iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= 2e-6,
                        "{op} step {step} state {slot}: {actual} != {expected}"
                    );
                }
            }
            state = actual;
        }
    }
    Ok(())
}

#[test]
fn ggml_dense_get_rows_cpu() -> anyhow::Result<()> {
    check_dense_get_rows(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_dense_get_rows_metal() -> anyhow::Result<()> {
    check_dense_get_rows(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_dense_get_rows(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let floats = [
        -0.875_f32, -0.75, -1.375, -1.25, -0.375, -0.25, -0.375, -0.25, 0.125, 0.25, 0.625, 0.75,
        1.375, 1.5, 1.125, 1.25,
    ];
    let int_offsets = [4, 5, 0, 1, 8, 9, 8, 9, 12, 13, 16, 17, 22, 23, 20, 21];
    for rank in 2..=4 {
        let bank_shape = &[2, 2, 3, 2][4 - rank..];
        let output_shape = &[2, 2, 2, 2][4 - rank..];
        let ids_shape = &output_shape[..rank - 1];
        let selection_count = ids_shape.iter().product::<usize>();
        let index_bytes: Vec<_> = [2_i32, 0, 1, 1, 0, 2, 2, 1][..selection_count]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let ids = Tensor::from_raw(DataType::Int32, ids_shape.to_vec(), &index_bytes)?;
        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int32,
        ] {
            let out_type = if dtype == DataType::Int32 {
                dtype
            } else {
                DataType::Float32
            };
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let bank =
                graph.create_named_value("w", dtype, static_shape(bank_shape.iter().copied()));
            let rows = graph.create_named_value(
                "ids",
                DataType::Int32,
                static_shape(ids_shape.iter().copied()),
            );
            let out =
                graph.create_named_value("y", out_type, static_shape(output_shape.iter().copied()));
            graph.add_input(bank);
            graph.add_input(rows);
            graph.add_output(out);
            let mut node = Node::new(
                NodeId(0),
                ai_ggml::GET_ROWS,
                vec![Some(bank), Some(rows)],
                vec![out],
            );
            node.set_domain(ai_ggml::DOMAIN);
            if rank == 4 {
                let wrong = graph.create_value(DataType::Int32, static_shape([1, 2, 2]));
                node.set_input(1, Some(wrong));
                let error =
                    ai_ggml::lower(&mut graph, &node).expect_err("reject mismatched batch axes");
                assert!(error.contains("followed by a selection axis"), "{error}");
                node.set_input(1, Some(rows));
            }
            graph.insert_node(node);
            let elements = bank_shape.iter().product::<usize>();
            let bytes: Vec<_> = (0..elements)
                .flat_map(|i| {
                    let x = (i as f32 - 11.0) * 0.125;
                    match dtype {
                        DataType::Float16 => half::f16::from_f32(x).to_le_bytes().to_vec(),
                        DataType::BFloat16 => half::bf16::from_f32(x).to_le_bytes().to_vec(),
                        DataType::Int32 => (16_777_216 + i as i32).to_le_bytes().to_vec(),
                        _ => x.to_le_bytes().to_vec(),
                    }
                })
                .collect();
            let w = Tensor::from_raw(dtype, bank_shape.to_vec(), &bytes)?;
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(provider.clone())
                .build()
                .with_context(|| format!("compile rank-{rank} dense GetRows with {dtype:?} W"))?;
            let outputs = session
                .run(&[("w", &w), ("ids", &ids)])
                .with_context(|| format!("execute rank-{rank} dense GetRows with {dtype:?} W"))?;
            assert_eq!(outputs[0].shape, output_shape);
            assert_eq!(outputs[0].dtype, out_type);
            // ggml_projection --dense-get-rows, truncated to the active batches.
            let count = 2 * selection_count;
            if dtype == DataType::Int32 {
                let expected: Vec<_> = int_offsets[..count]
                    .iter()
                    .flat_map(|&offset| (16_777_216_i32 + offset).to_le_bytes())
                    .collect();
                assert_eq!(outputs[0].as_bytes(), expected);
            } else {
                assert_eq!(outputs[0].to_vec_f32(), floats[..count]);
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_batched_packed_get_rows_cpu() -> anyhow::Result<()> {
    check_batched_packed_get_rows(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
fn gguf_local_batched_packed_get_rows_cpu() -> anyhow::Result<()> {
    check_batched_packed_get_rows(Arc::new(CpuExecutionProvider::new()?), true)
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_batched_packed_get_rows_metal() -> anyhow::Result<()> {
    check_batched_packed_get_rows(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, false)
}

fn check_batched_packed_get_rows(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    local_function: bool,
) -> anyhow::Result<()> {
    // The positive equivalents of these indices are in ggml_projection --packed-get-rows.
    let indices = [-1_i64, 0, 1, 1, 0, -1, 2, 1];
    let expected = [-5_f32, -7., -3., -3., -1., 1., 4., 3.];
    for rank in 3..=4 {
        let bank = &[2, 2, 3, 32][4 - rank..];
        let output = &[2, 2, 2, 32][4 - rank..];
        let ids_shape = &output[..rank - 1];
        let selections = ids_shape.iter().product::<usize>();
        let bytes: Vec<_> = (0..selections / 2 * 3)
            .flat_map(|row| [0, 60].into_iter().chain([(row as u8 + 1) * 17; 16]))
            .collect();
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let w = graph.create_named_value("w", DataType::Uint8, static_shape([bytes.len()]));
        let ids = graph.create_named_value(
            "ids",
            DataType::Int64,
            static_shape(ids_shape.iter().copied()),
        );
        let y =
            graph.create_named_value("y", DataType::Float32, static_shape(output.iter().copied()));
        graph.add_input(w);
        graph.add_input(ids);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::GET_ROWS,
            vec![Some(w), Some(ids)],
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        node.attributes.insert(
            "shape".into(),
            Attribute::Ints(bank.iter().map(|&n| n as i64).collect()),
        );
        graph.insert_node(node);
        let builder = InferenceSession::builder().execution_provider(provider.clone());
        let mut session = if local_function {
            use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
            use prost::Message;

            let bytes = encode_gguf_model(&Model::new(&graph))?;
            let model = ModelProto::decode(bytes.as_slice())?;
            assert_eq!(model.functions.len(), 1);
            assert!(
                model.functions[0]
                    .node
                    .iter()
                    .any(|node| node.op_type == "GatherND")
            );
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let w = Tensor::from_raw(DataType::Uint8, vec![bytes.len()], &bytes)?;
        let ids = Tensor::from_i64(ids_shape, &indices[..selections])?;
        let outputs = session.run(&[("w", &w), ("ids", &ids)])?;
        assert_eq!(outputs[0].shape, output);
        let expected: Vec<_> = expected[..selections]
            .iter()
            .flat_map(|&v| [v; 32])
            .collect();
        assert_eq!(outputs[0].to_vec_f32(), expected);
        let mut invalid = indices;
        invalid[0] = 3;
        let invalid = Tensor::from_i64(ids_shape, &invalid[..selections])?;
        let error = session
            .run(&[("w", &w), ("ids", &invalid)])
            .expect_err("reject rows past the local batch");
        assert!(error.to_string().contains("index 3"), "{error}");
    }
    Ok(())
}

#[test]
#[ignore = "requires batched row references from the pinned ggml fixture generator"]
fn ggml_batched_packed_get_rows_reference_cpu() -> anyhow::Result<()> {
    check_batched_packed_get_rows_reference(
        Arc::new(CpuExecutionProvider::new()?),
        &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
        ],
    )
}

#[test]
#[ignore = "requires batched row references and the Drift Metal backend"]
fn ggml_batched_packed_get_rows_reference_metal() -> anyhow::Result<()> {
    check_batched_packed_get_rows_reference(
        strict_metal(Arc::new(CpuExecutionProvider::new()?))?,
        &[DataType::Float32, DataType::Float16, DataType::BFloat16],
    )
}

fn check_batched_packed_get_rows_reference(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    dtypes: &[DataType],
) -> anyhow::Result<()> {
    use nxrt_ir::dequantize_packed::Format;

    let directory = PathBuf::from(
        std::env::var_os("NXRT_GGML_PROJECTION_DIR")
            .context("set NXRT_GGML_PROJECTION_DIR to the ggml reference directory")?,
    );
    let selected = [-1_i32, 0, 2, 1, 1, 0, 0, -1, 0, 2, 1, 2];
    let mut verified = 0;
    for &format in Format::ALL {
        let path = directory.join(format!("ggml-batched-get-rows-{}.f32", format as u8));
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read batched packed GetRows reference {}", path.display()))?;
        let (block_width, block_bytes) = format.block();
        let width = 2 * block_width;
        assert_eq!(
            bytes.len(),
            selected.len() * width * size_of::<f32>(),
            "{}",
            format.name()
        );
        let decoded: Vec<_> = bytes
            .chunks_exact(4)
            .map(|lane| lane.try_into().map(f32::from_le_bytes))
            .collect::<Result<_, _>>()?;
        for rank in 3..=4 {
            let bank_shape = &[2, 2, 3, width][4 - rank..];
            let output_shape = &[2, 2, 3, width][4 - rank..];
            let ids_shape = &output_shape[..rank - 1];
            let count = ids_shape.iter().product::<usize>();
            let packed: Vec<_> = (0..count * 2 * block_bytes)
                .map(|i| 0x20 + ((17 * i + i / block_bytes) % 31) as u8)
                .collect();
            let w = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed)?;
            let ids = if rank == 3 {
                let raw: Vec<_> = selected[..count]
                    .iter()
                    .flat_map(|&id| id.to_le_bytes())
                    .collect();
                Tensor::from_raw(DataType::Int32, ids_shape.to_vec(), &raw)?
            } else {
                let values: Vec<_> = selected[..count].iter().map(|&id| i64::from(id)).collect();
                Tensor::from_i64(ids_shape, &values)?
            };
            for &dtype in dtypes {
                let mut graph = Graph::new();
                graph.set_opset_import(ai_ggml::DOMAIN, 1);
                let bank = graph.create_named_value("w", w.dtype, static_shape([packed.len()]));
                let rows = graph.create_named_value(
                    "ids",
                    ids.dtype,
                    static_shape(ids_shape.iter().copied()),
                );
                let out = graph.create_named_value(
                    "y",
                    dtype,
                    static_shape(output_shape.iter().copied()),
                );
                graph.add_input(bank);
                graph.add_input(rows);
                graph.add_output(out);
                let mut node = Node::new(
                    NodeId(0),
                    ai_ggml::GET_ROWS,
                    vec![Some(bank), Some(rows)],
                    vec![out],
                );
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes.extend([
                    (
                        "format".into(),
                        Attribute::String(format.name().as_bytes().to_vec()),
                    ),
                    (
                        "shape".into(),
                        Attribute::Ints(bank_shape.iter().map(|&n| n as i64).collect()),
                    ),
                    (
                        "output_dtype".into(),
                        Attribute::Int(i64::from(dtype.to_onnx())),
                    ),
                ]);
                graph.insert_node(node);
                let case = || format!("{} rank-{rank} packed GetRows to {dtype:?}", format.name());
                let mut session = InferenceSession::builder()
                    .model_graph(graph, Arc::new(Default::default()))
                    .execution_provider(provider.clone())
                    .build()
                    .with_context(case)?;
                let outputs = session
                    .run(&[("w", &w), ("ids", &ids)])
                    .with_context(case)?;
                assert_eq!(outputs[0].shape, output_shape);
                assert_eq!(outputs[0].dtype, dtype);
                assert_eq!(
                    outputs[0].as_bytes().len(),
                    count * width * dtype.byte_size()
                );
                for (lane, (actual, &expected)) in outputs[0]
                    .as_bytes()
                    .chunks_exact(dtype.byte_size())
                    .zip(&decoded[..count * width])
                    .enumerate()
                {
                    let matches = match dtype {
                        DataType::Float16 => actual == half::f16::from_f32(expected).to_le_bytes(),
                        DataType::BFloat16 => {
                            actual == half::bf16::from_f32(expected).to_le_bytes()
                        }
                        DataType::Float64 => {
                            let actual = f64::from_le_bytes(actual.try_into()?);
                            let expected = f64::from(expected);
                            (actual - expected).abs() <= 2e-6 * expected.abs().max(1e-30)
                        }
                        _ => {
                            let actual = f32::from_le_bytes(actual.try_into()?);
                            (actual - expected).abs() <= 2e-6 * expected.abs().max(1e-30)
                        }
                    };
                    assert!(
                        matches,
                        "{} lane {lane}: got {actual:02x?}, ggml FLOAT reference {expected}",
                        case()
                    );
                }
                verified += 1;
            }
        }
    }
    assert_eq!(verified, 56 * dtypes.len());
    Ok(())
}

#[test]
fn ggml_dense_mul_mat_cpu() -> anyhow::Result<()> {
    check_dense_mul_mat(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_dense_mul_mat_metal() -> anyhow::Result<()> {
    check_dense_mul_mat(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_dense_mul_mat(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let x_shape = [4, 2, 1, 3];
    let w_shape = [2, 1, 2, 3];
    let y_shape = [4, 2, 1, 2];
    let weights = [1., 2., -1., -3., 1., 0.5, 2., 0., 1., 0.5, -2., 3.];
    let input: Vec<_> = (0..24).map(|i| (i as f32 - 10.) * 0.137).collect();
    let activation = Tensor::from_f32(&x_shape, &input)?;
    // ggml_projection --dense-mul-mat. All weight values are exactly
    // representable in the three storage types, so the BF16 difference
    // isolates rounding of the activation before the dot product.
    let expected_float = [
        -2.74, 2.329, -1.918, 1.7125, -1.096, 1.096, -0.274, 0.4795, 1.096, 0.959, 2.329, 1.5755,
        3.562, 2.192, 4.795, 2.8085,
    ];
    let expected_bf16 = [
        -2.7421875,
        2.3203125,
        -1.917_968_8,
        1.720_703_1,
        -1.09375,
        1.09375,
        -0.2734375,
        0.478_515_63,
        1.09375,
        0.95703125,
        2.328125,
        1.583_984_4,
        3.5546875,
        2.1796875,
        4.796875,
        2.816_406_3,
    ];
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape(x_shape));
        let w = graph.create_named_value("w", dtype, static_shape(w_shape));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(y_shape));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), ai_ggml::MUL_MAT, vec![Some(x), Some(w)], vec![y]);
        node.set_domain(ai_ggml::DOMAIN);
        let mut invalid = graph.clone();
        invalid
            .value_mut(w)
            .set_tensor_facts(dtype, static_shape([3, 1, 2, 3]));
        let error =
            ai_ggml::lower(&mut invalid, &node).expect_err("reject fractional group broadcast");
        assert!(error.contains("multiple of W axis"), "{error}");
        graph.insert_node(node);

        let bytes: Vec<_> = weights
            .into_iter()
            .flat_map(|value: f32| match dtype {
                DataType::Float16 => half::f16::from_f32(value).to_le_bytes().to_vec(),
                DataType::BFloat16 => half::bf16::from_f32(value).to_le_bytes().to_vec(),
                _ => value.to_le_bytes().to_vec(),
            })
            .collect();
        let weights = Tensor::from_raw(dtype, w_shape.to_vec(), &bytes)?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile dense MulMat with {dtype:?} weights"))?;
        let outputs = session
            .run(&[("x", &activation), ("w", &weights)])
            .with_context(|| format!("run dense MulMat with {dtype:?} weights"))?;
        assert_eq!(outputs[0].shape, y_shape);
        let expected = if dtype == DataType::BFloat16 {
            expected_bf16
        } else {
            expected_float
        };
        for (actual, expected) in outputs[0].to_vec_f32().into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 2e-6,
                "{dtype:?}: {actual} != {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_dense_mul_mat_id_cpu() -> anyhow::Result<()> {
    check_dense_mul_mat_id(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal backend"]
fn ggml_dense_mul_mat_id_metal() -> anyhow::Result<()> {
    check_dense_mul_mat_id(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_dense_mul_mat_id(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    let x_shape = [2, 2, 3];
    let y_shape = [2, 4, 2];
    let weights = [1., 2., -1., -3., 1., 0.5, 2., 0., 1., 0.5, -2., 3.];
    let activation = (0..12).map(|i| (i as f32 - 5.) * 0.137).collect::<Vec<_>>();
    let x = Tensor::from_f32(&x_shape, &activation)?;
    let ids = |values: [i32; 8]| {
        let bytes: Vec<_> = values.into_iter().flat_map(i32::to_le_bytes).collect();
        Tensor::from_raw(DataType::Int32, vec![2, 4], &bytes)
    };
    let routes = ids([1, 0, -1, 1, 0, -1, 1, 0])?;
    let invalid = ids([1, 0, -2, 1, 0, -1, 1, 0])?;
    // ggml_projection --dense-mul-mat-id.
    let expected_float = [
        -1.781, -0.4795, -0.548, 0.685, 0., 0., -0.548, 0.137, 0.274, 0.0685, 0., 0., 0.685,
        0.7535, 1.096, -0.548,
    ];
    let expected_bf16 = [
        -1.777_343_8,
        -0.478_515_63,
        -0.546875,
        0.68359375,
        0.,
        0.,
        -0.546875,
        0.13671875,
        0.2734375,
        0.068359375,
        0.,
        0.,
        0.68359375,
        0.751_953_1,
        1.09375,
        -0.546875,
    ];
    let scale = Tensor::from_f32(&[2, 2], &[2., -3., 4., 0.5])?;
    let cases = [false, true].into_iter().flat_map(|extended| {
        [DataType::Float32, DataType::Float16, DataType::BFloat16].map(|dtype| (extended, dtype))
    });
    for (extended, dtype) in cases {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let a = graph.create_named_value("x", DataType::Float32, static_shape(x_shape));
        let w = graph.create_named_value("w", dtype, static_shape([2, 2, 3]));
        let ids = graph.create_named_value("ids", DataType::Int32, static_shape([2, 4]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape(y_shape));
        for input in [a, w, ids] {
            graph.add_input(input);
        }
        graph.add_output(y);
        let mut inputs = vec![Some(a), Some(w), Some(ids)];
        if extended {
            let scale = graph.create_named_value("scale", DataType::Float32, static_shape([2, 2]));
            graph.add_input(scale);
            inputs.push(Some(scale));
        }
        let mut node = Node::new(
            NodeId(0),
            if extended {
                ai_ggml::MUL_MAT_ID_EXT
            } else {
                ai_ggml::MUL_MAT_ID
            },
            inputs,
            vec![y],
        );
        node.set_domain(ai_ggml::DOMAIN);
        graph.insert_node(node);
        let bytes: Vec<_> = weights
            .into_iter()
            .flat_map(|x: f32| match dtype {
                DataType::Float16 => half::f16::from_f32(x).to_le_bytes().to_vec(),
                DataType::BFloat16 => half::bf16::from_f32(x).to_le_bytes().to_vec(),
                _ => x.to_le_bytes().to_vec(),
            })
            .collect();
        let w = Tensor::from_raw(dtype, vec![2, 2, 3], &bytes)?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()
            .with_context(|| format!("compile dense MulMatId {dtype:?}"))?;
        let run_inputs = |ids| {
            let mut inputs = vec![("x", &x), ("w", &w), ("ids", ids)];
            if extended {
                inputs.push(("scale", &scale));
            }
            inputs
        };
        let result = session
            .run(&run_inputs(&routes))
            .with_context(|| format!("execute dense MulMatId {dtype:?}"))?;
        let expected = if dtype == DataType::BFloat16 {
            expected_bf16
        } else {
            expected_float
        };
        let expected = if extended {
            let factors = [
                4., 0.5, 2., -3., 1., 1., 4., 0.5, 2., -3., 1., 1., 4., 0.5, 2., -3.,
            ];
            std::array::from_fn(|i| expected[i] * factors[i])
        } else {
            expected
        };
        assert_eq!(result[0].shape, y_shape);
        for (actual, expected) in result[0].to_vec_f32().into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 2e-6,
                "{dtype:?}: {actual} != {expected}"
            );
        }
        let error = session
            .run(&run_inputs(&invalid))
            .expect_err("reject a negative ID other than -1");
        assert!(error.to_string().contains("-2"), "{error}");
    }
    Ok(())
}

#[test]
fn ggml_flash_attn_back_cpu() -> anyhow::Result<()> {
    check_flash_attn_back(Arc::new(CpuExecutionProvider::new()?))
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn ggml_flash_attn_back_metal() -> anyhow::Result<()> {
    check_flash_attn_back(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
}

fn check_flash_attn_back(provider: Arc<dyn nxrt_ep_api::ExecutionProvider>) -> anyhow::Result<()> {
    // ggml_projection --flash-attn-back. Each block packs DQ, DK, then DV.
    let expected: [[f32; 72]; 2] = [
        [
            -3.393_221e-2,
            1.959_979_3e-2,
            4.728_483e-3,
            -3.868_119_8e-2,
            2.158_334_1e-2,
            2.025_775_1e-3,
            -9.738_778e-3,
            2.437_711_1e-2,
            1.044_746_9e-2,
            -9.581_57e-3,
            3.176_105e-2,
            1.799_637_3e-2,
            1.677_754_3e-2,
            -2.318_252_8e-3,
            4.096_586_3e-3,
            9.710_887e-3,
            -2.868_102_2e-4,
            2.960_065_4e-3,
            1.633_545_8e-3,
            -4.061_605e-3,
            -1.642_572_7e-3,
            -2.172_205_1e-3,
            7.093_878_5e-3,
            3.828_779_3e-3,
            -1.957_410_4e-2,
            8.383_257e-3,
            9.435_093e-3,
            -9.403_513e-3,
            9.219_298e-4,
            4.832_534e-3,
            -3.367_591_9e-3,
            -9.180_438e-3,
            -7.687_115_6e-4,
            3.234_521e-2,
            -1.247_518_8e-4,
            -1.349_891_6e-2,
            4.467_03e-3,
            -2.537_202_6e-3,
            1.969_174e-3,
            -7.821_208e-4,
            -1.489_241_1e-4,
            -3.900_635_8e-3,
            -1.042_295_2e-2,
            5.519_455e-3,
            -6.958_878_6e-3,
            6.738_041_5e-3,
            -2.833_327_3e-3,
            8.890_34e-3,
            3.240_639e-2,
            6.774_763e-2,
            3.962_098e-2,
            1.102_249_9e-1,
            -1.524_590_1e-1,
            -1.498_520_1e-1,
            -1.538_288_7e-1,
            -1.688_601_2e-1,
            2.365_816_1e-1,
            2.017_007_9e-1,
            2.226_605_6e-1,
            2.140_570_7e-1,
            -5.765_696e-2,
            -5.935_542e-2,
            -5.751_756e-2,
            -7.547_013_5e-2,
            -2.699_724_4e-1,
            -2.740_626_6e-1,
            -3.111_295_4e-1,
            -2.698_353_2e-1,
            9.072_322e-2,
            8.615_821_6e-2,
            1.097_325_2e-1,
            8.838_605e-2,
        ],
        [
            0.000000000e+00,
            0.000000000e+00,
            0.000000000e+00,
            -3.868_119_8e-2,
            2.158_334_1e-2,
            2.025_775_1e-3,
            -8.681_023_5e-3,
            2.123_271_7e-2,
            -6.485_203_7e-3,
            -9.581_57e-3,
            3.176_105e-2,
            1.799_637_3e-2,
            8.224_164e-3,
            8.224_164e-3,
            7.617_398e-3,
            9.710_887e-3,
            -2.868_102_2e-4,
            2.960_065_4e-3,
            1.456_549_2e-3,
            -3.533_439_2e-3,
            1.067_336_3e-3,
            -2.172_205_1e-3,
            7.093_878_5e-3,
            3.828_779_3e-3,
            -1.096_388_1e-2,
            1.657_731_6e-2,
            1.371_616_6e-2,
            5.972_568e-4,
            2.661_668e-3,
            5.332_845e-3,
            1.141_901_4e-2,
            -1.024_972_7e-2,
            -2.122_883_2e-3,
            -1.052_389_3e-3,
            -8.989_259e-3,
            -1.692_612_8e-2,
            1.019_452_05e-2,
            -6.583_638e-3,
            -2.446_501_2e-4,
            2.275_684_8e-3,
            -2.305_025_7e-3,
            -5.079_13e-3,
            -8.692_257e-3,
            4.305_319e-3,
            -7.620_859e-3,
            -3.777_948_4e-3,
            4.583_345e-3,
            1.294_463_8e-2,
            5.851_794_8e-2,
            1.089_694_05e-1,
            6.865_856e-2,
            1.385_404_9e-2,
            -1.790_912_9e-1,
            -1.786_717e-1,
            -1.790_011_2e-1,
            -8.823_588_5e-2,
            2.837_088_4e-1,
            2.397_331_4e-1,
            2.628_466_5e-1,
            8.871_138e-2,
            -6.358_476e-2,
            -6.429_641e-2,
            -6.469_007e-2,
            -5.742_882e-2,
            -3.014_226e-1,
            -3.015_916_6e-1,
            -3.531_915e-1,
            -1.687_942_3e-1,
            1.072_211_4e-1,
            1.005_033_1e-1,
            1.315_047_1e-1,
            3.577_085_6e-2,
        ],
    ];
    let shapes = [[1, 4, 2, 3], [1, 2, 4, 3], [1, 2, 3, 4], [1, 4, 2, 3]];
    let names = ["q", "k", "v", "dy"];
    let inputs = shapes
        .iter()
        .enumerate()
        .map(|(input, shape)| {
            let data = (0..24)
                .map(|i| (((i * (input + 3) + input) % 19) as i32 - 9) as f32 / 16.)
                .collect::<Vec<_>>();
            Tensor::from_f32(shape, &data)
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (masked, expected) in expected.into_iter().enumerate() {
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let inputs_wire = names
            .iter()
            .zip(shapes)
            .map(|(&name, shape)| {
                let id = graph.create_named_value(name, DataType::Float32, static_shape(shape));
                graph.add_input(id);
                Some(id)
            })
            .collect();
        let outputs_wire = ["dq", "dk", "dv"]
            .into_iter()
            .zip(shapes)
            .map(|(name, shape)| {
                let id = graph.create_named_value(name, DataType::Float32, static_shape(shape));
                graph.add_output(id);
                id
            })
            .collect();
        let mut node = Node::new(
            NodeId(0),
            ai_ggml::FLASH_ATTN_BACK,
            inputs_wire,
            outputs_wire,
        );
        node.set_domain(ai_ggml::DOMAIN);
        node.attributes
            .insert("masked".into(), Attribute::Int(masked as i64));
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(provider.clone())
            .build()?;
        let bindings = names.into_iter().zip(&inputs).collect::<Vec<_>>();
        let outputs = session.run(&bindings)?;
        assert_eq!(outputs.len(), 3);
        for (port, ((actual, shape), expected)) in outputs
            .iter()
            .zip(shapes)
            .zip(expected.chunks_exact(24))
            .enumerate()
        {
            assert_eq!(actual.shape, shape);
            for (lane, (&actual, &expected)) in actual.to_vec_f32().iter().zip(expected).enumerate()
            {
                assert!(
                    (actual - expected).abs() < 2e-6,
                    "masked={masked}, output={port}, lane={lane}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ggml_mul_mat_q8_activation_cpu() -> anyhow::Result<()> {
    // ggml_projection --q8-activation-matmul.
    let references = [
        (
            "gguf:q4_0",
            18,
            [
                -5.528152,
                4.508796,
                0.95678806,
                -4.0191317,
                -2.4615335,
                6.455016,
                -7.009969,
                -0.67736864,
            ],
        ),
        (
            "gguf:q8_0",
            34,
            [
                -107.918_85,
                -150.44269,
                172.415,
                106.97256,
                -73.82346,
                41.503307,
                -57.419724,
                -137.12149,
            ],
        ),
    ];
    let activation = (0..256)
        .map(|i| ((i * 7 + i / 32 * 3) % 31 - 15) as f32 / 19.)
        .collect::<Vec<_>>();
    for (format, block_bytes, expected) in references {
        let packed = (0..4)
            .flat_map(|block| {
                [0, 52 + block].into_iter().chain(
                    (0..block_bytes - 2)
                        .map(move |j| (j * 19 + usize::from(block) * 37 + 11) as u8),
                )
            })
            .collect::<Vec<_>>();
        for (x_shape, y_shape) in [
            (vec![4, 64], vec![4, 2]),
            (vec![1, 2, 2, 64], vec![1, 2, 2, 2]),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import(ai_ggml::DOMAIN, 1);
            let x = graph.create_named_value(
                "x",
                DataType::Float32,
                static_shape(x_shape.iter().copied()),
            );
            let w = graph.create_named_value("w", DataType::Uint8, static_shape([packed.len()]));
            let q8 = graph.create_named_value(
                "q8",
                DataType::Float32,
                static_shape(y_shape.iter().copied()),
            );
            let f32 = graph.create_named_value(
                "float",
                DataType::Float32,
                static_shape(y_shape.iter().copied()),
            );
            for value in [x, w] {
                graph.add_input(value);
            }
            for (output, arithmetic) in [(q8, "q8_0"), (f32, "float32")] {
                graph.add_output(output);
                let mut node = Node::new(
                    NodeId(0),
                    ai_ggml::MUL_MAT,
                    vec![Some(x), Some(w)],
                    vec![output],
                );
                node.set_domain(ai_ggml::DOMAIN);
                node.attributes.extend([
                    ("format".into(), Attribute::String(format.into())),
                    ("shape".into(), Attribute::Ints(vec![2, 64])),
                    (
                        "activation_arithmetic".into(),
                        Attribute::String(arithmetic.into()),
                    ),
                ]);
                graph.insert_node(node);
            }
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(Default::default()))
                .execution_provider(Arc::new(CpuExecutionProvider::new()?))
                .build()?;
            let x = Tensor::from_f32(&x_shape, &activation)?;
            let w = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed)?;
            let outputs = session.run(&[("x", &x), ("w", &w)])?;
            assert_eq!(outputs[0].shape, y_shape);
            for (actual, expected) in outputs[0].to_vec_f32().into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 2e-6 * expected.abs().max(1.),
                    "{format}: {actual} != {expected}"
                );
            }
            assert!(
                outputs[0]
                    .to_vec_f32()
                    .into_iter()
                    .zip(outputs[1].to_vec_f32())
                    .any(|(q8, float)| (q8 - float).abs() > 0.001)
            );
        }
    }
    Ok(())
}

#[test]
fn ggml_q8_activation_checkpoint_boundary_cpu() -> anyhow::Result<()> {
    check_ggml_q8_activation_checkpoint_boundary_cpu(false)
}

#[test]
fn gguf_local_q8_activation_checkpoint_boundary_cpu() -> anyhow::Result<()> {
    check_ggml_q8_activation_checkpoint_boundary_cpu(true)
}

fn check_ggml_q8_activation_checkpoint_boundary_cpu(local_function: bool) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 32]));
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([34]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1]));
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), ai_ggml::MUL_MAT, vec![Some(x), Some(w)], vec![y]);
    node.set_domain(ai_ggml::DOMAIN);
    node.attributes.extend([
        ("format".into(), Attribute::String(b"gguf:q8_0".to_vec())),
        ("shape".into(), Attribute::Ints(vec![1, 32])),
        (
            "activation_arithmetic".into(),
            Attribute::String(b"q8_0".to_vec()),
        ),
    ]);
    graph.insert_node(node);

    // Retain the maximum and the only differing quantized lane from
    // activation block 28 of the SmolLM2 Q8_0 blk.2.ffn_down projection.
    let mut activation = [0.; 64];
    activation[12] = f32::from_bits(0x3dd5_802f);
    activation[15] = f32::from_bits(0x3e78_c1f3);
    activation[32 + 12] = f32::from_bits(0x3dd5_8026);
    activation[32 + 15] = f32::from_bits(0x3e78_c1f2);
    let mut packed = [0; 34];
    packed[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    packed[2 + 12] = 1;
    let x = Tensor::from_f32(&[2, 32], &activation)?;
    let w = Tensor::from_raw(DataType::Uint8, vec![34], &packed)?;
    let builder =
        InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
    let mut session = if local_function {
        use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
        use prost::Message;

        let bytes = encode_gguf_model(&Model::new(&graph))?;
        let proto = ModelProto::decode(bytes.as_slice())?;
        assert_eq!(proto.functions.len(), graph.num_nodes());
        assert!(
            proto
                .functions
                .iter()
                .all(|function| function.domain == "pkg.gguf")
        );
        builder.model_bytes(bytes).build()?
    } else {
        builder
            .model_graph(graph, Arc::new(Default::default()))
            .build()?
    };
    let outputs = session.run(&[("x", &x), ("w", &w)])?;
    // ggml quantize_row_q8_0_ref emits the same scale and distinct codes.
    let scale = half::f16::from_bits(0x17d6).to_f32();
    assert_eq!(outputs[0].to_vec_f32(), [55. * scale, 54. * scale]);
    Ok(())
}

#[test]
fn ggml_mul_mat_id_q8_activation_cpu() -> anyhow::Result<()> {
    check_ggml_mul_mat_id_q8_activation_cpu(false)
}

#[test]
fn gguf_local_mul_mat_id_q8_activation_cpu() -> anyhow::Result<()> {
    check_ggml_mul_mat_id_q8_activation_cpu(true)
}

fn check_ggml_mul_mat_id_q8_activation_cpu(local_function: bool) -> anyhow::Result<()> {
    // ggml_projection --q8-activation-mul-mat-id.
    let cases = [
        (
            "gguf:q4_0",
            18,
            [
                -14.990716,
                9.271_75,
                0.956_788_06,
                -4.019_131_7,
                -14.990716,
                9.271_75,
                0.956_788_06,
                -4.019_131_7,
                -2.461_533_5,
                6.455_016,
                -0.157_780_65,
                -10.382_433,
                0.081_610_68,
                15.443_072,
                -7.009_968_8,
                -0.677_368_64,
            ],
        ),
        (
            "gguf:q8_0",
            34,
            [
                -113.58342,
                -163.692_37,
                172.414_98,
                106.972_55,
                -113.58342,
                -163.692_37,
                172.414_98,
                106.972_55,
                -73.823_46,
                41.503_304,
                -211.811_58,
                -188.481_81,
                249.972_73,
                196.359_95,
                -57.419_72,
                -137.12149,
            ],
        ),
    ];
    let activation = (0..256)
        .map(|i| ((i * 7 + i / 32 * 3) % 31 - 15) as f32 / 19.)
        .collect::<Vec<_>>();
    let x = Tensor::from_f32(&[2, 2, 64], &activation)?;
    let routes = [1, 0, -1, 0, 0, 1, -1, 0];
    let ids = Tensor::from_i64(&[2, 4], &routes)?;
    let scale = Tensor::from_f32(&[2], &[1., -2.])?;
    for (format, block_bytes, expected) in cases {
        let packed = (0..8)
            .flat_map(|block| {
                [0, 52 + block].into_iter().chain(
                    (0..block_bytes - 2)
                        .map(move |j| (j * 19 + usize::from(block) * 37 + 11) as u8),
                )
            })
            .collect::<Vec<_>>();
        let w = Tensor::from_raw(DataType::Uint8, vec![packed.len()], &packed)?;
        let mut graph = Graph::new();
        graph.set_opset_import(ai_ggml::DOMAIN, 1);
        let x_id = graph.create_named_value("x", DataType::Float32, static_shape([2, 2, 64]));
        let w_id = graph.create_named_value("w", DataType::Uint8, static_shape([packed.len()]));
        let ids_id = graph.create_named_value("ids", DataType::Int64, static_shape([2, 4]));
        if local_function {
            let slots = nxrt_ir::Dim::Symbolic(graph.intern_symbol("slots"));
            let selections = nxrt_ir::Dim::Symbolic(graph.intern_symbol("selections"));
            graph.value_mut(x_id).set_dim(1, slots);
            graph.value_mut(ids_id).set_dim(1, selections);
        }
        let scale_id = graph.create_named_value("scale", DataType::Float32, static_shape([2]));
        for id in [x_id, w_id, ids_id, scale_id] {
            graph.add_input(id);
        }
        for (op, name) in [
            (ai_ggml::MUL_MAT_ID, "y"),
            (ai_ggml::MUL_MAT_ID_EXT, "scaled"),
        ] {
            let output = graph.create_named_value(name, DataType::Float32, static_shape([2, 4, 2]));
            graph.add_output(output);
            let mut inputs = vec![Some(x_id), Some(w_id), Some(ids_id)];
            if op == ai_ggml::MUL_MAT_ID_EXT {
                inputs.push(Some(scale_id));
            }
            let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
            node.set_domain(ai_ggml::DOMAIN);
            node.attributes.extend([
                ("format".into(), Attribute::String(format.into())),
                ("shape".into(), Attribute::Ints(vec![2, 2, 64])),
                (
                    "activation_arithmetic".into(),
                    Attribute::String(b"q8_0".to_vec()),
                ),
            ]);
            graph.insert_node(node);
        }
        let builder =
            InferenceSession::builder().execution_provider(Arc::new(CpuExecutionProvider::new()?));
        let mut session = if local_function {
            use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
            use prost::Message;

            let bytes = encode_gguf_model(&Model::new(&graph))?;
            let proto = ModelProto::decode(bytes.as_slice())?;
            assert_eq!(proto.functions.len(), graph.num_nodes());
            assert!(
                proto
                    .functions
                    .iter()
                    .all(|function| function.domain == "pkg.gguf")
            );
            builder.model_bytes(bytes).build()?
        } else {
            builder
                .model_graph(graph, Arc::new(Default::default()))
                .build()?
        };
        let outputs = session.run(&[("x", &x), ("w", &w), ("ids", &ids), ("scale", &scale)])?;
        for (index, output) in outputs.iter().enumerate() {
            assert_eq!(output.shape, [2, 4, 2]);
            for (lane, (actual, expected)) in
                output.to_vec_f32().into_iter().zip(expected).enumerate()
            {
                let expert = routes[lane / 2];
                if expert == -1 {
                    assert_eq!(actual.to_bits(), 0);
                } else {
                    let expected = if index == 1 && expert == 1 {
                        -2. * expected
                    } else {
                        expected
                    };
                    assert!(
                        (actual - expected).abs() < 3e-6 * expected.abs().max(1.),
                        "{format} output {index}, lane {lane}: {actual} != {expected}"
                    );
                }
            }
        }
        let invalid = Tensor::from_i64(&[2, 4], &[1, 0, -2, 0, 0, 1, -1, 0])?;
        let error = session
            .run(&[("x", &x), ("w", &w), ("ids", &invalid), ("scale", &scale)])
            .expect_err("reject invalid negative route");
        let expected_error = if local_function { "out of range" } else { "-2" };
        assert!(error.to_string().contains(expected_error), "{error}");
    }
    Ok(())
}

#[test]
fn gguf_local_scale_cpu() -> anyhow::Result<()> {
    use nxrt_ir::gguf_functions;
    use nxrt_loader::{Model, encode_gguf_model, proto::onnx::ModelProto};
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut call = Node::new(NodeId(0), ai_ggml::SCALE, vec![Some(x)], vec![y]);
    call.set_domain(ai_ggml::DOMAIN);
    call.attributes
        .insert("scale".into(), Attribute::Float(2.0));
    graph.insert_node(call);

    let bytes = encode_gguf_model(&Model::new(&graph))?;
    let proto = ModelProto::decode(bytes.as_slice())?;
    let [function] = proto.functions.as_slice() else {
        anyhow::bail!("expected a model-local Scale function")
    };
    assert_eq!(function.domain, gguf_functions::DOMAIN);
    assert_eq!(function.name, ai_ggml::SCALE);
    assert!(function.node.iter().all(|node| node.domain.is_empty()));
    assert!(function.node.iter().any(|node| node.op_type == "Constant"));

    let mut session = InferenceSession::builder()
        .model_bytes(bytes)
        .option("optimization", "none")
        .build()?;
    let input = Tensor::from_f32(&[2], &[1.5, -2.0])?;
    let outputs = session.run(&[("x", &input)])?;
    let actual: Vec<f32> = outputs[0]
        .as_bytes()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(actual, [3.0, -4.0]);
    Ok(())
}

#[test]
fn gguf_local_mul_mat_cpu() -> anyhow::Result<()> {
    check_gguf_local_mul_mat(Arc::new(CpuExecutionProvider::new()?), false, false)
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn gguf_local_mul_mat_metal() -> anyhow::Result<()> {
    check_gguf_local_mul_mat(
        strict_metal(Arc::new(CpuExecutionProvider::new()?))?,
        true,
        false,
    )
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn gguf_local_mul_mat_declined_metal() -> anyhow::Result<()> {
    let plugin = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").context("set NXRT_ML_DRIFT_TEST_PLUGIN")?,
    );
    let provider = PluginExecutionProvider::new(
        nxrt_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            nxrt_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?;
    check_gguf_local_mul_mat(Arc::new(provider), false, true)
}

fn check_gguf_local_mul_mat(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    direct: bool,
    dynamic_depth: bool,
) -> anyhow::Result<()> {
    use nxrt_ir::gguf_functions;
    use nxrt_loader::{Model, encode_gguf_model};

    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    graph.set_opset_import(String::new(), 29);
    let depth = if dynamic_depth {
        nxrt_ir::Dim::Symbolic(graph.intern_symbol("depth"))
    } else {
        nxrt_ir::Dim::Static(32)
    };
    let x = graph.create_named_value("x", DataType::Float32, vec![nxrt_ir::Dim::Static(1), depth]);
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([34]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1]));
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(y);
    let mut call = Node::new(NodeId(0), ai_ggml::MUL_MAT, vec![Some(x), Some(w)], vec![y]);
    call.set_domain(ai_ggml::DOMAIN);
    call.attributes
        .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
    call.attributes
        .insert("shape".into(), Attribute::Ints(vec![1, 32]));
    graph.insert_node(call);
    let mut session = InferenceSession::builder()
        .model_bytes(encode_gguf_model(&Model::new(&graph))?)
        .execution_provider(provider)
        .option("optimization", "none")
        .build()?;
    let claimed_call = session
        .graph()
        .nodes()
        .values()
        .filter_map(nxrt_session::plugin_interop::plugin_shape_graph)
        .flat_map(|body| body.nodes().values())
        .any(|node| {
            node.domain() == gguf_functions::DOMAIN
                && node.op_type == gguf_functions::PACKED_MUL_MAT
        });
    assert_eq!(claimed_call, direct);
    if !direct {
        assert!(
            session
                .graph()
                .nodes()
                .values()
                .all(|node| node.domain() != gguf_functions::DOMAIN)
        );
    }
    let x = Tensor::from_f32(&[1, 32], &[1.; 32])?;
    let mut bytes = [2; 34];
    bytes[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    let w = Tensor::from_raw(DataType::Uint8, vec![34], &bytes)?;
    assert_eq!(session.run(&[("x", &x), ("w", &w)])?[0].to_vec_f32(), [64.]);
    Ok(())
}

#[test]
fn gguf_local_expert_mlp_cpu() -> anyhow::Result<()> {
    check_gguf_local_expert_mlp(Arc::new(CpuExecutionProvider::new()?), false, false)
}

#[test]
fn gguf_local_expert_mlp_slotwise_cpu() -> anyhow::Result<()> {
    check_gguf_local_expert_mlp(Arc::new(CpuExecutionProvider::new()?), false, true)
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn gguf_local_expert_mlp_metal() -> anyhow::Result<()> {
    check_gguf_local_expert_mlp(
        strict_metal(Arc::new(CpuExecutionProvider::new()?))?,
        true,
        false,
    )
}

fn check_gguf_local_expert_mlp(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    direct: bool,
    slotwise: bool,
) -> anyhow::Result<()> {
    use nxrt_loader::{Model, encode_gguf_model};
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    graph.set_opset_import(String::new(), 29);
    let shape: &[usize] = if slotwise { &[1, 2, 32] } else { &[1, 32] };
    let x = graph.create_named_value("x", DataType::Float32, static_shape(shape.iter().copied()));
    let gate = graph.create_named_value("gate", DataType::Uint8, static_shape([2176]));
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([1, 2]));
    let up = graph.create_named_value("up", DataType::Uint8, static_shape([2176]));
    let down = graph.create_named_value("down", DataType::Uint8, static_shape([68]));
    let mix = graph.create_named_value("mix", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1]));
    let inputs = [x, gate, ids, up, down, mix];
    for id in inputs {
        graph.add_input(id);
    }
    graph.add_output(y);
    let mut call = Node::new(
        NodeId(0),
        ai_ggml::PACKED_EXPERT_MLP,
        inputs.into_iter().map(Some).collect(),
        vec![y],
    );
    call.set_domain(ai_ggml::DOMAIN);
    for key in ["format", "up_format", "down_format"] {
        call.attributes
            .insert(key.into(), Attribute::String(b"gguf:q8_0".to_vec()));
    }
    call.attributes.extend([
        ("shape".into(), Attribute::Ints(vec![2, 32, 32])),
        ("down_shape".into(), Attribute::Ints(vec![2, 1, 32])),
        ("mixture_selections".into(), Attribute::Int(2)),
    ]);
    if slotwise {
        for (op, name, shape, ports) in [
            (ai_ggml::MUL_MAT_ID_SWIGLU, "activated", [1, 2, 32], 4),
            (ai_ggml::PACKED_EXPERT_MLP, "unweighted", [2, 1, 1], 5),
        ] {
            let value = graph.create_named_value(name, DataType::Float32, static_shape(shape));
            graph.add_output(value);
            let mut projection = call.clone();
            projection.op_type = op.into();
            let proj_inputs = projection.inputs()[..ports].to_vec();
            projection.set_inputs(proj_inputs);
            projection.set_outputs(vec![Some(value)]);
            projection.attributes.remove("mixture_selections");
            if ports == 4 {
                projection.attributes.remove("down_format");
                projection.attributes.remove("down_shape");
            }
            graph.insert_node(projection);
        }
    }
    graph.insert_node(call);
    let model = encode_gguf_model(&Model::new(&graph))?;
    {
        use nxrt_loader::proto::onnx::ModelProto;
        use prost::Message;
        let decoded = ModelProto::decode(model.as_slice())?;
        assert_eq!(decoded.functions.len(), graph.num_nodes());
    }
    let mut session = InferenceSession::builder()
        .model_bytes(model)
        .execution_provider(provider)
        .option("optimization", "none")
        .build()?;
    let claimed = session
        .graph()
        .nodes()
        .values()
        .filter_map(nxrt_session::plugin_interop::plugin_shape_graph)
        .flat_map(|body| body.nodes().values())
        .any(|node| {
            node.domain() == nxrt_ir::gguf_functions::DOMAIN
                && node.op_type == nxrt_ir::gguf_functions::PACKED_EXPERT_MLP
        });
    assert_eq!(claimed, direct);
    let mut block = [1; 34];
    block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    let bank = Tensor::from_raw(DataType::Uint8, vec![2176], &block.repeat(64))?;
    let down = Tensor::from_raw(DataType::Uint8, vec![68], &block.repeat(2))?;
    let x = Tensor::from_f32(shape, &vec![1. / 32.; shape.iter().product()])?;
    let ids = Tensor::from_i64(&[1, 2], &[0, -1])?;
    let mix = Tensor::from_f32(&[1, 2], &[0.75, 0.25])?;
    let y = session.run(&[
        ("x", &x),
        ("gate", &bank),
        ("ids", &ids),
        ("up", &bank),
        ("down", &down),
        ("mix", &mix),
    ])?;
    let silu = 1. / (1. + (-1.0_f32).exp());
    assert!((y[0].to_vec_f32()[0] - 24. * silu).abs() < 1e-5);
    if slotwise {
        assert!(
            y[1].to_vec_f32()[..32]
                .iter()
                .all(|x| (x - silu).abs() < 1e-6)
        );
        assert!(y[1].to_vec_f32()[32..].iter().all(|&x| x == 0.));
        assert!((y[2].to_vec_f32()[0] - 32. * silu).abs() < 1e-5);
        assert_eq!(y[2].to_vec_f32()[1], 0.);
    }
    Ok(())
}

#[test]
fn gguf_local_grouped_projection_cpu() -> anyhow::Result<()> {
    check_gguf_local_grouped_projection(Arc::new(CpuExecutionProvider::new()?), false)
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn gguf_local_grouped_projection_metal() -> anyhow::Result<()> {
    check_gguf_local_grouped_projection(strict_metal(Arc::new(CpuExecutionProvider::new()?))?, true)
}

fn retained_grouped_projection_graph(tokens: usize, selections: usize) -> anyhow::Result<Graph> {
    let bank = [1, 2]
        .into_iter()
        .flat_map(|code| [0, 60].into_iter().chain([code; 32]))
        .collect();
    let mut graph = graph(bank, false, [2, 1, 32], selections, "gguf:q8_0");
    let ids = graph.inputs()[1];
    graph.value_mut(ids).set_dtype(DataType::Int64);
    for port in [graph.inputs()[0], ids, graph.outputs()[0]] {
        graph
            .value_mut(port)
            .set_dim(0, nxrt_ir::Dim::Static(tokens));
    }
    let mut decode = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "DequantizePacked")
        .context("find the grouped projection's packed decode")?
        .clone();
    graph.set_opset_import(ai_ggml::DOMAIN, ai_ggml::VERSION);
    decode.set_domain(ai_ggml::DOMAIN);
    decode.op_type = ai_ggml::DEQUANTIZE.into();
    graph.replace_node(decode.id(), decode);
    Ok(graph)
}

fn retained_projection_metal(graph: &Graph) -> anyhow::Result<InferenceSession> {
    use nxrt_ir::gguf_functions;
    use nxrt_session::plugin_interop::is_plugin_fused_node;

    let (bytes, model) = encode_checked_gguf(graph)?;
    assert!(
        model
            .functions
            .iter()
            .any(gguf_functions::verifies_packed_dequantize)
    );
    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .execution_provider(strict_metal(Arc::new(CpuExecutionProvider::new()?))?)
        .option("optimization", "none")
        .build()?;
    assert!(session.graph().nodes().values().all(is_plugin_fused_node));
    assert!(
        claimed_gguf_call(&session, gguf_functions::PACKED_DEQUANTIZE),
        "Drift must claim the retained call, not its expanded body"
    );
    Ok(session)
}

fn claimed_gguf_call(session: &InferenceSession, op: &str) -> bool {
    session
        .graph()
        .nodes()
        .values()
        .filter_map(nxrt_session::plugin_interop::plugin_shape_graph)
        .flat_map(|source| source.nodes().values())
        .any(|node| node.domain() == nxrt_ir::gguf_functions::DOMAIN && node.op_type == op)
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn retained_dequantize_with_nonlast_topk_metal() -> anyhow::Result<()> {
    use nxrt_ir::Dim;

    let mut graph = retained_grouped_projection_graph(1, 2)?;
    let x = Tensor::from_f32(&[1, 32], &[1.; 32])?;
    let ids = Tensor::from_i64(&[1, 2], &[1, 0])?;
    let direct = retained_projection_metal(&graph)?.run(&[("x", &x), ("ids", &ids)])?;
    assert_eq!(direct[0].to_vec_f32(), [64., 32.]);

    let width = Dim::Symbolic(graph.intern_symbol("score_width"));
    let scores = graph.create_named_value("scores", DataType::Float32, vec![Dim::Static(2), width]);
    let values =
        graph.create_named_value("top_values", DataType::Float32, vec![Dim::Static(1), width]);
    let indices =
        graph.create_named_value("top_indices", DataType::Int64, vec![Dim::Static(1), width]);
    let k = graph.create_named_value("k", DataType::Int64, static_shape([1]));
    graph.set_initializer(
        k,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            1_i64.to_le_bytes().to_vec(),
        ))),
    );
    graph.add_input(scores);
    graph.add_output(values);
    graph.add_output(indices);
    let mut topk = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(scores), Some(k)],
        vec![values, indices],
    );
    topk.attributes.insert("axis".into(), Attribute::Int(-2));
    graph.insert_node(topk);

    let mut session = retained_projection_metal(&graph)?;
    let scores = Tensor::from_f32(&[2, 3], &[1., 5., 3., 6., 2., 4.])?;
    let outputs = session.run(&[("x", &x), ("ids", &ids), ("scores", &scores)])?;
    assert_eq!(outputs[0].to_vec_f32(), direct[0].to_vec_f32());
    assert_eq!(outputs[1].shape, [1, 3]);
    assert_eq!(outputs[1].to_vec_f32(), [6., 5., 4.]);
    assert_eq!(outputs[2].to_vec_i64(), [1, 0, 1]);
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn retained_dequantize_empty_routes_with_live_pad_metal() -> anyhow::Result<()> {
    use nxrt_ir::Dim;

    let mut activation = [0.; 64];
    activation[0] = 2.;
    activation[32] = 3.;
    let x = Tensor::from_f32(&[2, 32], &activation)?;
    let mut graph = retained_grouped_projection_graph(2, 0)?;
    pad_retained_projection(&mut graph, 1, static_shape([2, 1, 1]));
    let ids = Tensor::from_i64(&[2, 0], &[])?;
    let output = retained_projection_metal(&graph)?.run(&[("x", &x), ("ids", &ids)])?;
    assert_eq!(output[0].shape, [2, 1, 1]);
    assert_eq!(output[0].to_vec_f32(), [7., 7.]);

    let mut graph = retained_grouped_projection_graph(1, 1)?;
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    for port in [graph.inputs()[0], graph.inputs()[1], graph.outputs()[0]] {
        graph.value_mut(port).set_dim(0, rows);
    }
    let padded = Dim::Symbolic(graph.intern_symbol("padded_rows"));
    pad_retained_projection(&mut graph, 0, vec![padded, Dim::Static(1), Dim::Static(1)]);
    let mut session = retained_projection_metal(&graph)?;
    for (rows, routes, expected) in [(0, &[][..], &[7.][..]), (2, &[1, 0][..], &[4., 3., 7.][..])] {
        let x = Tensor::from_f32(&[rows, 32], &activation[..rows * 32])?;
        let ids = Tensor::from_i64(&[rows, 1], routes)?;
        let outputs = session.run(&[("x", &x), ("ids", &ids)])?;
        assert_eq!(outputs[0].shape, [rows + 1, 1, 1]);
        assert_eq!(outputs[0].to_vec_f32(), expected);
    }
    Ok(())
}

fn pad_retained_projection(graph: &mut Graph, axis: usize, shape: nxrt_ir::Shape) {
    let projection = graph.outputs()[0];
    let pads = graph.create_named_value("pads", DataType::Int64, static_shape([6]));
    let fill_port = graph.create_named_value("fill", DataType::Float32, static_shape([]));
    let mut pad_extents = [0_i64; 6];
    pad_extents[3 + axis] = 1;
    graph.set_initializer(
        pads,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![6],
            pad_extents.into_iter().flat_map(i64::to_le_bytes).collect(),
        ))),
    );
    graph.set_initializer(
        fill_port,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            7_f32.to_le_bytes().to_vec(),
        ))),
    );
    let output = graph.create_named_value("padded", DataType::Float32, shape);
    graph.set_outputs(vec![output]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Pad",
        vec![Some(projection), Some(pads), Some(fill_port)],
        vec![output],
    ));
}

#[test]
#[ignore = "requires the Drift Metal plugin"]
fn retained_dequantize_with_skipped_expert_neighbor_metal() -> anyhow::Result<()> {
    let mut graph = retained_grouped_projection_graph(1, 2)?;
    let x = graph.inputs()[0];
    let skipped_ids =
        graph.create_named_value("skipped_ids", DataType::Int64, static_shape([1, 2]));
    let skipped_y =
        graph.create_named_value("skipped_y", DataType::Float32, static_shape([1, 2, 1]));
    graph.add_input(skipped_ids);
    graph.add_output(skipped_y);
    let bank = [3, 4]
        .into_iter()
        .flat_map(|code| [0, 60].into_iter().chain([code; 32]))
        .collect();
    add_projection(
        &mut graph,
        bank,
        true,
        [2, 1, 32],
        "gguf:q8_0",
        [x, skipped_ids, skipped_y],
    );

    let mut session = retained_projection_metal(&graph)?;
    assert!(claimed_gguf_call(&session, ai_ggml::MUL_MAT_ID));
    let x = Tensor::from_f32(&[1, 32], &[1.; 32])?;
    let ids = Tensor::from_i64(&[1, 2], &[1, 0])?;
    let skipped_ids = Tensor::from_i64(&[1, 2], &[-1, 1])?;
    let outputs = session.run(&[("x", &x), ("ids", &ids), ("skipped_ids", &skipped_ids)])?;
    assert_eq!(outputs[0].to_vec_f32(), [64., 32.]);
    assert_eq!(outputs[1].to_vec_f32(), [0., 128.]);
    Ok(())
}

fn check_gguf_local_grouped_projection(
    provider: Arc<dyn nxrt_ep_api::ExecutionProvider>,
    direct: bool,
) -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
    let gate = graph.create_named_value("gate", DataType::Uint8, static_shape([68]));
    let ids = graph.create_named_value("ids", DataType::Int32, static_shape([1, 2]));
    let up = graph.create_named_value("up", DataType::Uint8, static_shape([68]));
    for value in [x, gate, ids, up] {
        graph.add_input(value);
    }
    for (op, has_up) in [
        (ai_ggml::MUL_MAT_ID, false),
        (ai_ggml::MUL_MAT_ID_SWIGLU, true),
    ] {
        let value = graph.create_named_value(op, DataType::Float32, static_shape([1, 2, 1]));
        graph.add_output(value);
        let mut inputs = vec![Some(x), Some(gate), Some(ids)];
        if has_up {
            inputs.push(Some(up));
        }
        let mut projection = Node::new(NodeId(0), op, inputs, vec![value]);
        projection.set_domain(ai_ggml::DOMAIN);
        projection.attributes.extend([
            ("format".into(), Attribute::String(b"gguf:q8_0".to_vec())),
            ("shape".into(), Attribute::Ints(vec![2, 1, 32])),
        ]);
        if has_up {
            projection
                .attributes
                .insert("up_format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        }
        graph.insert_node(projection);
    }
    let (bytes, model) = encode_checked_gguf(&graph)?;
    assert!(
        model
            .functions
            .iter()
            .all(nxrt_ir::gguf_functions::verifies_packed_routed)
    );
    let mut session = InferenceSession::builder()
        .model_bytes(bytes)
        .execution_provider(provider)
        .option("optimization", "none")
        .build()?;
    let claimed = session
        .graph()
        .nodes()
        .values()
        .filter_map(nxrt_session::plugin_interop::plugin_shape_graph)
        .flat_map(|body| body.nodes().values())
        .filter(|node| node.domain() == "pkg.gguf")
        .count();
    assert_eq!(claimed, if direct { 2 } else { 0 });
    let block = |code| [0, 60].into_iter().chain([code; 32]).collect::<Vec<_>>();
    let gate = Tensor::from_raw(DataType::Uint8, vec![68], &[block(1), block(2)].concat())?;
    let up = Tensor::from_raw(DataType::Uint8, vec![68], &[block(2), block(3)].concat())?;
    let x = Tensor::from_f32(&[1, 32], &[1. / 32.; 32])?;
    let ids = Tensor::from_raw(
        DataType::Int32,
        vec![1, 2],
        &[0, -1].map(i32::to_le_bytes).concat(),
    )?;
    let outputs = session.run(&[("x", &x), ("gate", &gate), ("ids", &ids), ("up", &up)])?;
    assert_eq!(outputs[0].to_vec_f32(), [1., 0.]);
    let result = outputs[1].to_vec_f32();
    assert!((result[0] - 2. / (1. + (-1.0_f32).exp())).abs() < 1e-6);
    assert_eq!(result[1].to_bits(), 0);
    Ok(())
}

#[test]
fn gguf_local_set_rows_cpu() -> anyhow::Result<()> {
    let mut graph = Graph::new();
    graph.set_opset_import(ai_ggml::DOMAIN, 1);
    let cache = graph.create_named_value("cache", DataType::Float32, static_shape([3, 2]));
    let ids = graph.create_named_value("ids", DataType::Int64, static_shape([2, 1]));
    let update = graph.create_named_value("update", DataType::Float32, static_shape([2, 2]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([3, 2]));
    for value in [cache, ids, update] {
        graph.add_input(value);
    }
    graph.add_output(out);
    let mut call = Node::new(
        NodeId(0),
        ai_ggml::SET_ROWS,
        vec![Some(cache), Some(ids), Some(update)],
        vec![out],
    );
    call.set_domain(ai_ggml::DOMAIN);
    graph.insert_node(call);
    let (bytes, model) = encode_checked_gguf(&graph)?;
    assert!(
        model.functions[0]
            .node
            .iter()
            .any(|node| node.op_type == "ScatterND")
    );
    let mut session = InferenceSession::builder().model_bytes(bytes).build()?;
    let cache = Tensor::from_f32(&[3, 2], &[1., 2., 3., 4., 5., 6.])?;
    let ids = Tensor::from_i64(&[2, 1], &[2, 0])?;
    let update = Tensor::from_f32(&[2, 2], &[7., 8., 9., 10.])?;
    let result = session.run(&[("cache", &cache), ("ids", &ids), ("update", &update)])?;
    assert_eq!(result[0].to_vec_f32(), [9., 10., 3., 4., 7., 8.]);
    assert_eq!(cache.to_vec_f32(), [1., 2., 3., 4., 5., 6.]);
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin and backend"]
fn q4_0_projection_partial_blocks_and_columns() -> anyhow::Result<()> {
    use nxrt_ir::Dim;
    let provider = strict_metal(Arc::new(CpuExecutionProvider::new()?))?;
    // Nine blocks require a second SIMD iteration. Six columns give
    // word-aligned total storage with half-aligned odd columns.
    let depth = 9 * 32;
    let width = 6;
    let mut bytes = Vec::new();
    let mut reference = Vec::new();
    for b in 0..width * depth / 32 {
        let scale = ((b % 13) as f32 - 6.) / 32.;
        bytes.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        let code = |i: usize| ((11 * b + 7 * i + i / 16 * 3) % 16) as u8;
        bytes.extend((0..16).map(|i| code(i) | (code(i + 16) << 4)));
        reference.extend((0..32).map(|i| scale * (code(i) as f32 - 8.)));
    }
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let rows = Dim::Symbolic(graph.intern_symbol("projection_rows"));
    let x = graph.create_named_value("x", DataType::Float32, vec![rows, Dim::Static(depth)]);
    let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([bytes.len()]));
    let decoded = graph.create_value(DataType::Float32, static_shape([width, depth]));
    let rhs = graph.create_value(DataType::Float32, static_shape([depth, width]));
    let y = graph.create_named_value("y", DataType::Float32, vec![rows, Dim::Static(width)]);
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(
        packed,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![bytes.len()],
            bytes,
        ))),
    );
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(packed)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![width as i64, depth as i64]),
    );
    graph.insert_node(decode);
    graph.insert_node(Node::new(
        NodeId(0),
        "Transpose",
        vec![Some(decoded)],
        vec![rhs],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(rhs)],
        vec![y],
    ));

    let mut session = InferenceSession::builder()
        .model_graph(graph, Arc::new(Default::default()))
        .execution_provider(provider)
        .build()?;

    for rows in [1, 3, 17] {
        let data = (0..rows * depth)
            .map(|i| ((i * 3 % 31) as f32 - 15.) / 16.)
            .collect::<Vec<_>>();
        let x = Tensor::from_f32(&[rows, depth], &data)?;
        let y = session.run(&[("x", &x)])?;
        let expected = data
            .chunks_exact(depth)
            .flat_map(|row| {
                reference
                    .chunks_exact(depth)
                    .map(move |col| row.iter().zip(col).map(|(x, w)| x * w).sum::<f32>())
            })
            .collect::<Vec<_>>();
        assert_eq!(y[0].to_vec_f32(), expected);
    }
    Ok(())
}
