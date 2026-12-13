//! End-to-end parity tests for Drift Metal world-model operators:
//! 1D Conv, 3D Conv (NCDHW), 1D ConvTranspose (Oobleck strides), and
//! unmasked bidirectional GQA Attention (FlashAttention).

use std::{path::PathBuf, sync::Arc};

use onnx_runtime_ep_api::provider::ExecutionProvider;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};

fn drift_plugin_provider() -> Option<Arc<dyn ExecutionProvider>> {
    let plugin = PathBuf::from(std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")?);
    let device = std::env::var("NXRT_ML_DRIFT_TEST_DEVICE").unwrap_or_else(|_| "metal".into());
    let provider = PluginExecutionProvider::new(
        onnx_runtime_session::NativePluginSpec::host(
            plugin,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Default::default(),
            onnx_runtime_session::HostPluginPlacement::Exclusive,
        )
        .ok()?,
        Arc::new(CpuExecutionProvider::new().ok()?),
    )
    .ok()?;
    Some(Arc::new(provider))
}

fn conv3d_graph() -> Graph {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 24);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 4, 3, 4, 5]));
    let w = g.create_named_value("w", DataType::Float32, static_shape([6, 4, 3, 3, 3]));
    let b = g.create_named_value("b", DataType::Float32, static_shape([6]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 6, 3, 4, 5]));
    for id in [x, w, b] {
        g.add_input(id);
    }
    g.add_output(y);
    let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![2, 1, 1, 0, 1, 1]));
    g.insert_node(node);
    g
}

fn conv_transpose_1d_graph() -> Graph {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 24);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 8, 6]));
    let w = g.create_named_value("w", DataType::Float32, static_shape([8, 4, 10]));
    let b = g.create_named_value("b", DataType::Float32, static_shape([4]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 4, 30]));
    for id in [x, w, b] {
        g.add_input(id);
    }
    g.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "ConvTranspose",
        vec![Some(x), Some(w), Some(b)],
        vec![y],
    );
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![5]));
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![3, 3]));
    node.attributes
        .insert("output_padding".into(), Attribute::Ints(vec![1]));
    g.insert_node(node);
    g
}

fn bidirectional_gqa_attention_graph() -> Graph {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 24);
    // Non-multiple-of-4 total_keys (13) with GQA 8 query heads / 2 KV heads, unmasked bidirectional.
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 8, 9, 16]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 13, 16]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 13, 16]));
    let y = g.create_named_value("y", DataType::Float32, static_shape([1, 8, 9, 16]));
    for id in [q, k, v] {
        g.add_input(id);
    }
    g.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y],
    );
    node.attributes.insert("is_causal".into(), Attribute::Int(0));
    g.insert_node(node);
    g
}

#[test]
fn cpu_reference_executes_world_model_conv3d_conv_transpose1d_and_bidirectional_gqa()
-> anyhow::Result<()> {
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(CpuExecutionProvider::new()?);

    // 3D Conv
    let mut s = InferenceSession::builder()
        .model_graph(conv3d_graph(), Arc::new(Default::default()))
        .execution_provider(Arc::clone(&cpu))
        .build()?;
    let x = Tensor::from_f32(&[1, 4, 3, 4, 5], &vec![0.25; 4 * 3 * 4 * 5])?;
    let w = Tensor::from_f32(&[6, 4, 3, 3, 3], &vec![0.1; 6 * 4 * 27])?;
    let b = Tensor::from_f32(&[6], &[0.5; 6])?;
    let out = s.run(&[("x", &x), ("w", &w), ("b", &b)])?;
    assert_eq!(out[0].shape, vec![1, 6, 3, 4, 5]);

    // 1D ConvTranspose
    let mut s = InferenceSession::builder()
        .model_graph(conv_transpose_1d_graph(), Arc::new(Default::default()))
        .execution_provider(Arc::clone(&cpu))
        .build()?;
    let x = Tensor::from_f32(&[1, 8, 6], &vec![0.3; 8 * 6])?;
    let w = Tensor::from_f32(&[8, 4, 10], &vec![0.05; 8 * 4 * 10])?;
    let b = Tensor::from_f32(&[4], &[0.1; 4])?;
    let out = s.run(&[("x", &x), ("w", &w), ("b", &b)])?;
    assert_eq!(out[0].shape, vec![1, 4, 30]);

    // Unmasked bidirectional GQA Attention
    let mut s = InferenceSession::builder()
        .model_graph(bidirectional_gqa_attention_graph(), Arc::new(Default::default()))
        .execution_provider(cpu)
        .build()?;
    let q = Tensor::from_f32(&[1, 8, 9, 16], &vec![0.1; 8 * 9 * 16])?;
    let k = Tensor::from_f32(&[1, 2, 13, 16], &vec![0.2; 2 * 13 * 16])?;
    let v = Tensor::from_f32(&[1, 2, 13, 16], &vec![0.3; 2 * 13 * 16])?;
    let out = s.run(&[("q", &q), ("k", &k), ("v", &v)])?;
    assert_eq!(out[0].shape, vec![1, 8, 9, 16]);
    Ok(())
}

#[test]
#[ignore = "requires NXRT_ML_DRIFT_TEST_PLUGIN pointing to the compiled Drift Metal plugin"]
fn drift_metal_matches_cpu_for_conv3d_conv_transpose1d_and_bidirectional_flash_attention()
-> anyhow::Result<()> {
    let Some(drift) = drift_plugin_provider() else {
        anyhow::bail!("set NXRT_ML_DRIFT_TEST_PLUGIN to run live Drift Metal parity");
    };
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(CpuExecutionProvider::new()?);

    for (name, graph, inputs) in [
        (
            "Conv3d",
            conv3d_graph(),
            vec![
                (
                    "x",
                    Tensor::from_f32(
                        &[1, 4, 3, 4, 5],
                        &(0..4 * 3 * 4 * 5)
                            .map(|i| ((i * 17) % 23) as f32 * 0.05 - 0.5)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "w",
                    Tensor::from_f32(
                        &[6, 4, 3, 3, 3],
                        &(0..6 * 4 * 27)
                            .map(|i| ((i * 13) % 19) as f32 * 0.04 - 0.3)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                ("b", Tensor::from_f32(&[6], &[0.1, -0.2, 0.3, -0.4, 0.5, -0.1])?),
            ],
        ),
        (
            "ConvTranspose1d",
            conv_transpose_1d_graph(),
            vec![
                (
                    "x",
                    Tensor::from_f32(
                        &[1, 8, 6],
                        &(0..48)
                            .map(|i| ((i * 11) % 17) as f32 * 0.07 - 0.5)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "w",
                    Tensor::from_f32(
                        &[8, 4, 10],
                        &(0..320)
                            .map(|i| ((i * 7) % 13) as f32 * 0.05 - 0.3)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                ("b", Tensor::from_f32(&[4], &[0.1, -0.1, 0.2, -0.2])?),
            ],
        ),
        (
            "BidirectionalGqaAttention",
            bidirectional_gqa_attention_graph(),
            vec![
                (
                    "q",
                    Tensor::from_f32(
                        &[1, 8, 9, 16],
                        &(0..8 * 9 * 16)
                            .map(|i| ((i * 19) % 29) as f32 * 0.05 - 0.7)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "k",
                    Tensor::from_f32(
                        &[1, 2, 13, 16],
                        &(0..2 * 13 * 16)
                            .map(|i| ((i * 23) % 31) as f32 * 0.04 - 0.6)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "v",
                    Tensor::from_f32(
                        &[1, 2, 13, 16],
                        &(0..2 * 13 * 16)
                            .map(|i| ((i * 29) % 37) as f32 * 0.03 - 0.5)
                            .collect::<Vec<_>>(),
                    )?,
                ),
            ],
        ),
    ] {
        let refs: Vec<(&str, &Tensor)> = inputs.iter().map(|(n, t)| (*n, t)).collect();
        let mut cpu_sess = InferenceSession::builder()
            .model_graph(graph.clone(), Arc::new(Default::default()))
            .execution_provider(Arc::clone(&cpu))
            .build()?;
        let mut drift_sess = InferenceSession::builder()
            .model_graph(graph, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let cpu_out = cpu_sess.run(&refs)?;
        let drift_out = drift_sess.run(&refs)?;
        let a = drift_out[0].to_vec_f32();
        let e = cpu_out[0].to_vec_f32();
        assert_eq!(a.len(), e.len(), "{name} length mismatch");
        for (idx, (&av, ev)) in a.iter().zip(e).enumerate() {
            assert!(
                (av - ev).abs() < 1e-3,
                "{name} mismatch at {idx}: drift={av}, cpu={ev}"
            );
        }
    }
    Ok(())
}
