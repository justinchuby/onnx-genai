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
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some(format!("ml_drift:{device}")),
            "ml_drift",
            &device,
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )
        .ok()?,
        Arc::new(CpuExecutionProvider::new().ok()?),
    )
    .ok()?;
    Some(Arc::new(provider))
}

fn conv3d_graph() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 24);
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
    g.set_opset_import(String::new(), 24);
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
    g.set_opset_import(String::new(), 24);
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
    node.attributes
        .insert("is_causal".into(), Attribute::Int(0));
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
    let x = Tensor::from_f32(&[1, 8, 6], &[0.3; 8 * 6])?;
    let w = Tensor::from_f32(&[8, 4, 10], &vec![0.05; 8 * 4 * 10])?;
    let b = Tensor::from_f32(&[4], &[0.1; 4])?;
    let out = s.run(&[("x", &x), ("w", &w), ("b", &b)])?;
    assert_eq!(out[0].shape, vec![1, 4, 30]);

    // Unmasked bidirectional GQA Attention
    let mut s = InferenceSession::builder()
        .model_graph(
            bidirectional_gqa_attention_graph(),
            Arc::new(Default::default()),
        )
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
                (
                    "b",
                    Tensor::from_f32(&[6], &[0.1, -0.2, 0.3, -0.4, 0.5, -0.1])?,
                ),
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
        // Metal 4 Neural Accelerator dense FP32 FlashAttention-2 with non-multiple-of-32 keys (37) and queries (19)
        (
            "BidirectionalGqaAttentionM4DenseF32",
            {
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let q = g.create_named_value("q", DataType::Float32, static_shape([1, 8, 19, 64]));
                let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 37, 64]));
                let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 37, 64]));
                let y = g.create_named_value("y", DataType::Float32, static_shape([1, 8, 19, 64]));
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
                node.attributes
                    .insert("is_causal".into(), Attribute::Int(0));
                g.insert_node(node);
                g
            },
            vec![
                (
                    "q",
                    Tensor::from_f32(
                        &[1, 8, 19, 64],
                        &(0..8 * 19 * 64)
                            .map(|i| ((i * 19) % 29) as f32 * 0.03 - 0.4)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "k",
                    Tensor::from_f32(
                        &[1, 2, 37, 64],
                        &(0..2 * 37 * 64)
                            .map(|i| ((i * 23) % 31) as f32 * 0.03 - 0.4)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "v",
                    Tensor::from_f32(
                        &[1, 2, 37, 64],
                        &(0..2 * 37 * 64)
                            .map(|i| ((i * 29) % 37) as f32 * 0.02 - 0.3)
                            .collect::<Vec<_>>(),
                    )?,
                ),
            ],
        ),
        // Pointwise 1x1x1 3D Conv (GEMM fast path)
        (
            "Conv3dPointwise1x1x1",
            {
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let x = g.create_named_value("x", DataType::Float32, static_shape([1, 8, 3, 4, 5]));
                let w =
                    g.create_named_value("w", DataType::Float32, static_shape([12, 8, 1, 1, 1]));
                let b = g.create_named_value("b", DataType::Float32, static_shape([12]));
                let y =
                    g.create_named_value("y", DataType::Float32, static_shape([1, 12, 3, 4, 5]));
                for id in [x, w, b] {
                    g.add_input(id);
                }
                g.add_output(y);
                g.insert_node(Node::new(
                    NodeId(0),
                    "Conv",
                    vec![Some(x), Some(w), Some(b)],
                    vec![y],
                ));
                g
            },
            vec![
                (
                    "x",
                    Tensor::from_f32(
                        &[1, 8, 3, 4, 5],
                        &(0..8 * 60)
                            .map(|i| ((i * 11) % 19) as f32 * 0.05 - 0.4)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "w",
                    Tensor::from_f32(
                        &[12, 8, 1, 1, 1],
                        &(0..96)
                            .map(|i| ((i * 7) % 13) as f32 * 0.06 - 0.3)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "b",
                    Tensor::from_f32(
                        &[12],
                        &(0..12).map(|i| i as f32 * 0.05 - 0.25).collect::<Vec<_>>(),
                    )?,
                ),
            ],
        ),
        // 1D k=7 Conv with unaligned width (13) exercising slice-cached tail masking
        (
            "Conv1dK7Unaligned",
            {
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let x = g.create_named_value("x", DataType::Float32, static_shape([1, 6, 13]));
                let w = g.create_named_value("w", DataType::Float32, static_shape([8, 6, 7]));
                let b = g.create_named_value("b", DataType::Float32, static_shape([8]));
                let y = g.create_named_value("y", DataType::Float32, static_shape([1, 8, 13]));
                for id in [x, w, b] {
                    g.add_input(id);
                }
                g.add_output(y);
                let mut node =
                    Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
                node.attributes
                    .insert("pads".into(), Attribute::Ints(vec![3, 3]));
                g.insert_node(node);
                g
            },
            vec![
                (
                    "x",
                    Tensor::from_f32(
                        &[1, 6, 13],
                        &(0..78)
                            .map(|i| ((i * 13) % 17) as f32 * 0.06 - 0.4)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "w",
                    Tensor::from_f32(
                        &[8, 6, 7],
                        &(0..336)
                            .map(|i| ((i * 5) % 11) as f32 * 0.05 - 0.25)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "b",
                    Tensor::from_f32(&[8], &[0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 0.05, -0.05])?,
                ),
            ],
        ),
        // 5D whole-graph Pad + BF16 Cast->Conv3d (pair_rows 16x16) + ReduceL2 + Div + Clip
        (
            "WholeGraph5dPadHalfConv3dReduceL2Clip",
            {
                use onnx_runtime_ir::{TensorData, WeightRef};
                let inline = |dt, dims, bytes| {
                    WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes)))
                };
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let x =
                    g.create_named_value("x", DataType::Float32, static_shape([1, 8, 3, 10, 16]));
                g.add_input(x);
                let pads_id = g.create_named_value("pads", DataType::Int64, static_shape([10]));
                let pads_bytes: Vec<u8> = [0i64, 0, 2, 1, 1, 0, 0, 0, 1, 1]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(pads_id, inline(DataType::Int64, vec![10], pads_bytes));
                let padded = g.create_named_value(
                    "padded",
                    DataType::Float32,
                    static_shape([1, 8, 5, 12, 18]),
                );
                g.insert_node(Node::new(
                    NodeId(0),
                    "Pad",
                    vec![Some(x), Some(pads_id)],
                    vec![padded],
                ));

                let w_bf16 = g.create_named_value(
                    "w_bf16",
                    DataType::BFloat16,
                    static_shape([16, 8, 3, 3, 3]),
                );
                let w_bytes: Vec<u8> = (0..16 * 8 * 27)
                    .map(|i| {
                        let f = ((i * 7) % 19) as f32 * 0.02 - 0.18;
                        (f.to_bits() >> 16) as u16
                    })
                    .flat_map(|u| u.to_le_bytes())
                    .collect();
                g.set_initializer(
                    w_bf16,
                    inline(DataType::BFloat16, vec![16, 8, 3, 3, 3], w_bytes),
                );
                let w_f32 = g.create_named_value(
                    "w_f32",
                    DataType::Float32,
                    static_shape([16, 8, 3, 3, 3]),
                );
                let mut cw = Node::new(NodeId(1), "Cast", vec![Some(w_bf16)], vec![w_f32]);
                cw.attributes.insert("to".into(), Attribute::Int(1));
                g.insert_node(cw);

                let b_bf16 = g.create_named_value("b_bf16", DataType::BFloat16, static_shape([16]));
                let b_bytes: Vec<u8> = (0..16)
                    .map(|i| {
                        let f = i as f32 * 0.03 - 0.2;
                        (f.to_bits() >> 16) as u16
                    })
                    .flat_map(|u| u.to_le_bytes())
                    .collect();
                g.set_initializer(b_bf16, inline(DataType::BFloat16, vec![16], b_bytes));
                let b_f32 = g.create_named_value("b_f32", DataType::Float32, static_shape([16]));
                let mut cb = Node::new(NodeId(2), "Cast", vec![Some(b_bf16)], vec![b_f32]);
                cb.attributes.insert("to".into(), Attribute::Int(1));
                g.insert_node(cb);

                let conv_y = g.create_named_value(
                    "conv_y",
                    DataType::Float32,
                    static_shape([1, 16, 3, 10, 16]),
                );
                g.insert_node(Node::new(
                    NodeId(3),
                    "Conv",
                    vec![Some(padded), Some(w_f32), Some(b_f32)],
                    vec![conv_y],
                ));

                let axes_id = g.create_named_value("axes", DataType::Int64, static_shape([1]));
                g.set_initializer(
                    axes_id,
                    inline(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec()),
                );
                let norm = g.create_named_value(
                    "norm",
                    DataType::Float32,
                    static_shape([1, 1, 3, 10, 16]),
                );
                let mut rl2 = Node::new(
                    NodeId(4),
                    "ReduceL2",
                    vec![Some(conv_y), Some(axes_id)],
                    vec![norm],
                );
                rl2.attributes.insert("keepdims".into(), Attribute::Int(1));
                g.insert_node(rl2);

                let eps_id = g.create_named_value("eps", DataType::Float32, static_shape([]));
                g.set_initializer(
                    eps_id,
                    inline(DataType::Float32, vec![], 1e-6f32.to_le_bytes().to_vec()),
                );
                let norm_safe = g.create_named_value(
                    "norm_safe",
                    DataType::Float32,
                    static_shape([1, 1, 3, 10, 16]),
                );
                g.insert_node(Node::new(
                    NodeId(5),
                    "Max",
                    vec![Some(norm), Some(eps_id)],
                    vec![norm_safe],
                ));

                let normed = g.create_named_value(
                    "normed",
                    DataType::Float32,
                    static_shape([1, 16, 3, 10, 16]),
                );
                g.insert_node(Node::new(
                    NodeId(6),
                    "Div",
                    vec![Some(conv_y), Some(norm_safe)],
                    vec![normed],
                ));

                let lo_id = g.create_named_value("lo", DataType::Float32, static_shape([]));
                g.set_initializer(
                    lo_id,
                    inline(DataType::Float32, vec![], (-0.5f32).to_le_bytes().to_vec()),
                );
                let hi_id = g.create_named_value("hi", DataType::Float32, static_shape([]));
                g.set_initializer(
                    hi_id,
                    inline(DataType::Float32, vec![], (0.5f32).to_le_bytes().to_vec()),
                );
                let y =
                    g.create_named_value("y", DataType::Float32, static_shape([1, 16, 3, 10, 16]));
                g.insert_node(Node::new(
                    NodeId(7),
                    "Clip",
                    vec![Some(normed), Some(lo_id), Some(hi_id)],
                    vec![y],
                ));
                g.add_output(y);
                g
            },
            vec![(
                "x",
                Tensor::from_f32(
                    &[1, 8, 3, 10, 16],
                    &(0..8 * 3 * 10 * 16)
                        .map(|i| ((i * 13) % 23) as f32 * 0.05 - 0.5)
                        .collect::<Vec<_>>(),
                )?,
            )],
        ),
        // 4D Resize(nearest, asymmetric, floor) + Conv2d(3x3, pad=1) + Split
        (
            "WholeGraphResizeConv2dSplit",
            {
                use onnx_runtime_ir::{TensorData, WeightRef};
                let inline = |dt, dims, bytes| {
                    WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes)))
                };
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let x = g.create_named_value("x", DataType::Float32, static_shape([2, 6, 4, 6]));
                g.add_input(x);
                let scales = g.create_named_value("scales", DataType::Float32, static_shape([4]));
                let s_bytes: Vec<u8> = [1.0f32, 1.0, 2.0, 2.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(scales, inline(DataType::Float32, vec![4], s_bytes));
                let up = g.create_named_value("up", DataType::Float32, static_shape([2, 6, 8, 12]));
                let mut rsz = Node::new(
                    NodeId(0),
                    "Resize",
                    vec![Some(x), None, Some(scales)],
                    vec![up],
                );
                rsz.attributes
                    .insert("mode".into(), Attribute::String(b"nearest".to_vec()));
                rsz.attributes.insert(
                    "coordinate_transformation_mode".into(),
                    Attribute::String(b"asymmetric".to_vec()),
                );
                rsz.attributes
                    .insert("nearest_mode".into(), Attribute::String(b"floor".to_vec()));
                g.insert_node(rsz);

                let w = g.create_named_value("w", DataType::Float32, static_shape([6, 6, 3, 3]));
                let w_bytes: Vec<u8> = (0..6 * 6 * 9)
                    .map(|i| ((i * 5) % 13) as f32 * 0.04 - 0.2)
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(w, inline(DataType::Float32, vec![6, 6, 3, 3], w_bytes));
                let conv =
                    g.create_named_value("conv", DataType::Float32, static_shape([2, 6, 8, 12]));
                let mut cn = Node::new(NodeId(1), "Conv", vec![Some(up), Some(w)], vec![conv]);
                cn.attributes
                    .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
                g.insert_node(cn);

                let s0 = g.create_named_value("s0", DataType::Float32, static_shape([2, 6, 8, 4]));
                let s1 = g.create_named_value("s1", DataType::Float32, static_shape([2, 6, 8, 4]));
                let s2 = g.create_named_value("s2", DataType::Float32, static_shape([2, 6, 8, 4]));
                let mut sp = Node::new(NodeId(2), "Split", vec![Some(conv)], vec![s0, s1, s2]);
                sp.attributes.insert("axis".into(), Attribute::Int(-1));
                sp.attributes
                    .insert("num_outputs".into(), Attribute::Int(3));
                g.insert_node(sp);

                let y = g.create_named_value("y", DataType::Float32, static_shape([2, 6, 8, 4]));
                g.insert_node(Node::new(
                    NodeId(3),
                    "Add",
                    vec![Some(s0), Some(s2)],
                    vec![y],
                ));
                g.add_output(y);
                g
            },
            vec![(
                "x",
                Tensor::from_f32(
                    &[2, 6, 4, 6],
                    &(0..2 * 6 * 4 * 6)
                        .map(|i| ((i * 11) % 17) as f32 * 0.05 - 0.4)
                        .collect::<Vec<_>>(),
                )?,
            )],
        ),
        // High-rank 6D Tile + 8D Transpose DepthToSpace (VAE avg_shortcut) + Conv3d
        (
            "WholeGraphHighRankTileTranspose3d",
            {
                use onnx_runtime_ir::{TensorData, WeightRef};
                let inline = |dt, dims, bytes| {
                    WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes)))
                };
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let x = g.create_named_value("x", DataType::Float32, static_shape([1, 4, 2, 3, 4]));
                g.add_input(x);
                let unsq_axes =
                    g.create_named_value("unsq_axes", DataType::Int64, static_shape([1]));
                g.set_initializer(
                    unsq_axes,
                    inline(DataType::Int64, vec![1], 2i64.to_le_bytes().to_vec()),
                );
                let u =
                    g.create_named_value("u", DataType::Float32, static_shape([1, 4, 1, 2, 3, 4]));
                g.insert_node(Node::new(
                    NodeId(0),
                    "Unsqueeze",
                    vec![Some(x), Some(unsq_axes)],
                    vec![u],
                ));

                let reps = g.create_named_value("reps", DataType::Int64, static_shape([6]));
                let r_bytes: Vec<u8> = [1i64, 1, 8, 1, 1, 1]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(reps, inline(DataType::Int64, vec![6], r_bytes));
                let t =
                    g.create_named_value("t", DataType::Float32, static_shape([1, 4, 8, 2, 3, 4]));
                g.insert_node(Node::new(
                    NodeId(1),
                    "Tile",
                    vec![Some(u), Some(reps)],
                    vec![t],
                ));

                let sh8 = g.create_named_value("sh8", DataType::Int64, static_shape([8]));
                let sh8_bytes: Vec<u8> = [1i64, 4, 2, 2, 2, 2, 3, 4]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(sh8, inline(DataType::Int64, vec![8], sh8_bytes));
                let r8 = g.create_named_value(
                    "r8",
                    DataType::Float32,
                    static_shape([1, 4, 2, 2, 2, 2, 3, 4]),
                );
                g.insert_node(Node::new(
                    NodeId(2),
                    "Reshape",
                    vec![Some(t), Some(sh8)],
                    vec![r8],
                ));

                let tr = g.create_named_value(
                    "tr",
                    DataType::Float32,
                    static_shape([1, 4, 2, 2, 3, 2, 4, 2]),
                );
                let mut tn = Node::new(NodeId(3), "Transpose", vec![Some(r8)], vec![tr]);
                tn.attributes
                    .insert("perm".into(), Attribute::Ints(vec![0, 1, 5, 2, 6, 3, 7, 4]));
                g.insert_node(tn);

                let sh5 = g.create_named_value("sh5", DataType::Int64, static_shape([5]));
                let sh5_bytes: Vec<u8> = [1i64, 4, 4, 6, 8]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(sh5, inline(DataType::Int64, vec![5], sh5_bytes));
                let up =
                    g.create_named_value("up", DataType::Float32, static_shape([1, 4, 4, 6, 8]));
                g.insert_node(Node::new(
                    NodeId(4),
                    "Reshape",
                    vec![Some(tr), Some(sh5)],
                    vec![up],
                ));

                let w = g.create_named_value("w", DataType::Float32, static_shape([4, 4, 1, 1, 1]));
                let w_bytes: Vec<u8> = (0..16)
                    .map(|i| ((i * 3) % 7) as f32 * 0.1 - 0.3)
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                g.set_initializer(w, inline(DataType::Float32, vec![4, 4, 1, 1, 1], w_bytes));
                let y = g.create_named_value("y", DataType::Float32, static_shape([1, 4, 4, 6, 8]));
                g.insert_node(Node::new(
                    NodeId(5),
                    "Conv",
                    vec![Some(up), Some(w)],
                    vec![y],
                ));
                g.add_output(y);
                g
            },
            vec![(
                "x",
                Tensor::from_f32(
                    &[1, 4, 2, 3, 4],
                    &(0..4 * 2 * 3 * 4)
                        .map(|i| (i as f32) * 0.03 - 1.0)
                        .collect::<Vec<_>>(),
                )?,
            )],
        ),
        // Large ow=64 (!pair_rows, use_native_half_mma) BF16 HalfConv3d + residual Add
        (
            "WholeGraphHalfConv3dOw64WithResidualAdd",
            {
                use onnx_runtime_ir::{TensorData, WeightRef};
                let inline = |dt, dims, bytes| {
                    WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims, bytes)))
                };
                let mut g = Graph::new();
                g.set_opset_import(String::new(), 24);
                let x =
                    g.create_named_value("x", DataType::Float32, static_shape([1, 8, 2, 4, 66]));
                let r =
                    g.create_named_value("r", DataType::Float32, static_shape([1, 8, 2, 4, 64]));
                g.add_input(x);
                g.add_input(r);
                let w_bf16 = g.create_named_value(
                    "w_bf16",
                    DataType::BFloat16,
                    static_shape([8, 8, 1, 1, 3]),
                );
                let w_bytes: Vec<u8> = (0..8 * 8 * 3)
                    .map(|i| ((((i * 7) % 19) as f32 * 0.02 - 0.18).to_bits() >> 16) as u16)
                    .flat_map(|u| u.to_le_bytes())
                    .collect();
                g.set_initializer(
                    w_bf16,
                    inline(DataType::BFloat16, vec![8, 8, 1, 1, 3], w_bytes),
                );
                let w_f32 =
                    g.create_named_value("w_f32", DataType::Float32, static_shape([8, 8, 1, 1, 3]));
                let mut cw = Node::new(NodeId(0), "Cast", vec![Some(w_bf16)], vec![w_f32]);
                cw.attributes.insert("to".into(), Attribute::Int(1));
                g.insert_node(cw);
                let conv_y = g.create_named_value(
                    "conv_y",
                    DataType::Float32,
                    static_shape([1, 8, 2, 4, 64]),
                );
                g.insert_node(Node::new(
                    NodeId(1),
                    "Conv",
                    vec![Some(x), Some(w_f32)],
                    vec![conv_y],
                ));
                let y =
                    g.create_named_value("y", DataType::Float32, static_shape([1, 8, 2, 4, 64]));
                g.insert_node(Node::new(
                    NodeId(2),
                    "Add",
                    vec![Some(conv_y), Some(r)],
                    vec![y],
                ));
                g.add_output(y);
                g
            },
            vec![
                (
                    "x",
                    Tensor::from_f32(
                        &[1, 8, 2, 4, 66],
                        &(0..8 * 2 * 4 * 66)
                            .map(|i| ((i * 11) % 23) as f32 * 0.04 - 0.4)
                            .collect::<Vec<_>>(),
                    )?,
                ),
                (
                    "r",
                    Tensor::from_f32(
                        &[1, 8, 2, 4, 64],
                        &(0..8 * 2 * 4 * 64)
                            .map(|i| ((i * 17) % 29) as f32 * 0.03 - 0.3)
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

    // Regression: padded horizontal tap with +Inf weight must be masked out and yield 6.0 (not NaN).
    {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 1, 1]));
        let w = g.create_named_value("w", DataType::Float32, static_shape([1, 1, 2]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 1, 1]));
        g.add_input(x);
        g.add_input(w);
        g.add_output(y);
        let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 0]));
        g.insert_node(node);
        let mut drift_sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let xt = Tensor::from_f32(&[1, 1, 1], &[2.0])?;
        let wt = Tensor::from_f32(&[1, 1, 2], &[f32::INFINITY, 3.0])?;
        let out = drift_sess.run(&[("x", &xt), ("w", &wt)])?;
        assert_eq!(out[0].to_vec_f32(), vec![6.0]);
    }
    Ok(())
}

fn make_f32_initializer(
    graph: &mut Graph,
    name: &str,
    dims: &[usize],
    values: &[f32],
) -> onnx_runtime_ir::ValueId {
    let id = graph.create_named_value(name, DataType::Float32, static_shape(dims.iter().copied()));
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    graph.set_initializer(
        id,
        onnx_runtime_ir::WeightRef::Inline(Arc::new(onnx_runtime_ir::TensorData {
            name: Some(name.to_string()),
            dtype: DataType::Float32,
            dims: dims.to_vec(),
            data: bytes.into(),
            strings: Vec::new().into(),
        })),
    );
    id
}

#[test]
#[ignore = "requires NXRT_ML_DRIFT_TEST_PLUGIN pointing to the compiled Drift Metal plugin"]
fn bench_world_model_ops_metal() -> anyhow::Result<()> {
    use std::time::Instant;
    let Some(drift) = drift_plugin_provider() else {
        anyhow::bail!("set NXRT_ML_DRIFT_TEST_PLUGIN to run live Drift Metal benchmark");
    };
    let pattern = |n: usize, mul: usize, modu: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * mul) % modu) as f32 / (modu as f32)) * 0.4 - 0.2)
            .collect()
    };

    // 1. Cosmos3-Nano Bidirectional MoT Attention: [1, 32, 1024, 128] x [1, 8, 1024, 128]
    {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 32, 1024, 128]));
        let k = g.create_named_value("k", DataType::Float32, static_shape([1, 8, 1024, 128]));
        let v = g.create_named_value("v", DataType::Float32, static_shape([1, 8, 1024, 128]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 32, 1024, 128]));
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
        node.attributes
            .insert("is_causal".into(), Attribute::Int(0));
        g.insert_node(node);

        let qt = Tensor::from_f32(&[1, 32, 1024, 128], &pattern(32 * 1024 * 128, 17, 29))?;
        let kt = Tensor::from_f32(&[1, 8, 1024, 128], &pattern(8 * 1024 * 128, 13, 23))?;
        let vt = Tensor::from_f32(&[1, 8, 1024, 128], &pattern(8 * 1024 * 128, 11, 19))?;
        let mut sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let refs = [("q", &qt), ("k", &kt), ("v", &vt)];
        let _ = sess.run(&refs)?; // warmup + compile
        let mut times = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = sess.run(&refs)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH Attention_32x1024x128_bidir_GQA: median={:.2}ms runs={times:.2?}",
            times[2]
        );
    }

    // 2. Wan 2.2 3D Causal Conv (3x3x3, constant weights): [1, 128, 5, 32, 32]
    {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 128, 5, 32, 32]));
        let w = make_f32_initializer(
            &mut g,
            "w",
            &[128, 128, 3, 3, 3],
            &pattern(128 * 128 * 27, 7, 17),
        );
        let b = make_f32_initializer(&mut g, "b", &[128], &pattern(128, 5, 13));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 128, 5, 32, 32]));
        g.add_input(x);
        g.add_output(y);
        let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![2, 1, 1, 0, 1, 1]));
        g.insert_node(node);

        let xt = Tensor::from_f32(&[1, 128, 5, 32, 32], &pattern(128 * 5 * 32 * 32, 19, 31))?;
        let mut sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let refs = [("x", &xt)];
        let _ = sess.run(&refs)?;
        let mut times = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = sess.run(&refs)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH Conv3d_3x3x3_128ch_5x32x32: median={:.2}ms runs={times:.2?}",
            times[2]
        );
    }

    // 3. Wan 2.2 Pointwise 3D Conv (1x1x1, constant weights): [1, 256, 5, 32, 32]
    {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 256, 5, 32, 32]));
        let w = make_f32_initializer(
            &mut g,
            "w",
            &[256, 256, 1, 1, 1],
            &pattern(256 * 256, 7, 17),
        );
        let b = make_f32_initializer(&mut g, "b", &[256], &pattern(256, 5, 13));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 256, 5, 32, 32]));
        g.add_input(x);
        g.add_output(y);
        let node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
        g.insert_node(node);

        let xt = Tensor::from_f32(&[1, 256, 5, 32, 32], &pattern(256 * 5 * 32 * 32, 19, 31))?;
        let mut sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let refs = [("x", &xt)];
        let _ = sess.run(&refs)?;
        let mut times = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = sess.run(&refs)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH Conv3d_1x1x1_256ch_5x32x32: median={:.2}ms runs={times:.2?}",
            times[2]
        );
    }

    // 4. Cosmos3 Audio VAE 1D Conv (k=7, constant weights): [1, 320, 4096]
    {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 320, 4096]));
        let w = make_f32_initializer(&mut g, "w", &[320, 320, 7], &pattern(320 * 320 * 7, 7, 17));
        let b = make_f32_initializer(&mut g, "b", &[320], &pattern(320, 5, 13));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 320, 4096]));
        g.add_input(x);
        g.add_output(y);
        let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![3, 3]));
        g.insert_node(node);

        let xt = Tensor::from_f32(&[1, 320, 4096], &pattern(320 * 4096, 19, 31))?;
        let mut sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let refs = [("x", &xt)];
        let _ = sess.run(&refs)?;
        let mut times = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = sess.run(&refs)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH Conv1d_k7_320ch_4096: median={:.2}ms runs={times:.2?}",
            times[2]
        );
    }

    // 5. Cosmos3 Audio VAE 1D ConvTranspose (k=10, s=5, constant weights): [1, 320, 1024] -> [1, 160, 5120]
    {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 320, 1024]));
        let w = make_f32_initializer(
            &mut g,
            "w",
            &[320, 160, 10],
            &pattern(320 * 160 * 10, 7, 17),
        );
        let b = make_f32_initializer(&mut g, "b", &[160], &pattern(160, 5, 13));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 160, 5120]));
        g.add_input(x);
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

        let xt = Tensor::from_f32(&[1, 320, 1024], &pattern(320 * 1024, 19, 31))?;
        let mut sess = InferenceSession::builder()
            .model_graph(g, Arc::new(Default::default()))
            .execution_provider(Arc::clone(&drift))
            .build()?;
        let refs = [("x", &xt)];
        let _ = sess.run(&refs)?;
        let mut times = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = sess.run(&refs)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH ConvTranspose1d_k10s5_320to160_1024: median={:.2}ms runs={times:.2?}",
            times[2]
        );
    }
    Ok(())
}
