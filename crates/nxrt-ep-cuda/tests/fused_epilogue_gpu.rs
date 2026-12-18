#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::unusual_byte_groupings,
    clippy::doc_lazy_continuation,
    clippy::uninlined_format_args,
    clippy::cloned_ref_to_slice_refs,
    clippy::type_complexity,
    clippy::drop_non_drop,
    clippy::manual_repeat_n,
    clippy::manual_is_multiple_of,
    clippy::err_expect,
    clippy::clone_on_copy
)]
//! GPU numeric parity tests for cuBLASLt bias/activation GEMM epilogues.

use nxrt_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, KernelMatch, TensorMetadata, TensorMut, TensorView,
    WorkspaceView,
};
use nxrt_ep_cuda::CudaExecutionProvider;
use nxrt_ep_cuda::runtime::cuptr;
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, SymbolId, TensorLayout, as_static_shape,
    compute_contiguous_strides, static_shape,
};
use nxrt_loader::Model;

fn build_model(
    op_type: &str,
    a_shape: &[usize],
    b_shape: &[usize],
    bias_shape: &[usize],
    out_shape: &[usize],
    attributes: &[(&str, Attribute)],
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let a = graph.create_named_value(
        "A",
        DataType::Float32,
        static_shape(a_shape.iter().copied()),
    );
    let b = graph.create_named_value(
        "B",
        DataType::Float32,
        static_shape(b_shape.iter().copied()),
    );
    let bias = graph.create_named_value(
        "bias",
        DataType::Float32,
        static_shape(bias_shape.iter().copied()),
    );
    for value in [a, b, bias] {
        graph.add_input(value);
    }
    let y = graph.create_named_value(
        "Y",
        DataType::Float32,
        static_shape(out_shape.iter().copied()),
    );
    let mut node = Node::new(
        NodeId(0),
        op_type,
        vec![Some(a), Some(b), Some(bias)],
        vec![y],
    );
    node.set_domain("com.microsoft");
    for (name, value) in attributes {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node_id = graph.insert_node(node);
    graph.add_output(y);
    (graph, node_id)
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 is plain data and the byte slice retains the input lifetime.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn run_model(
    ep: &CudaExecutionProvider,
    model: &Model<'_>,
    node_id: NodeId,
    a: &[f32],
    b: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let graph = model.graph;
    let node = graph.node(node_id);
    let ids = [
        node.inputs()[0].unwrap(),
        node.inputs()[1].unwrap(),
        node.inputs()[2].unwrap(),
    ];
    let shapes: Vec<Vec<usize>> = ids
        .iter()
        .map(|&id| as_static_shape(graph.value(id).shape()).unwrap())
        .collect();
    let out_shape = as_static_shape(graph.value(node.outputs()[0].unwrap()).shape()).unwrap();
    let host_inputs = [a, b, bias];
    let mut buffers = Vec::new();
    for values in host_inputs {
        let buffer = ep.allocate(std::mem::size_of_val(values), 256).unwrap();
        // SAFETY: the allocation is exactly the size of the copied slice.
        unsafe {
            ep.runtime()
                .htod(f32_bytes(values), cuptr(buffer.as_ptr()))
                .unwrap();
        }
        buffers.push(buffer);
    }
    let mut out_buffer = ep
        .allocate(out_shape.iter().product::<usize>() * 4, 256)
        .unwrap();
    let strides: Vec<Vec<i64>> = shapes
        .iter()
        .map(|shape| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect();
    let out_strides = compute_contiguous_strides(&out_shape)
        .expect("fixture shape has representable contiguous strides");
    let device = ep.device_id();
    let inputs = [
        TensorView::new(
            DevicePtr(buffers[0].as_ptr()),
            DataType::Float32,
            &shapes[0],
            &strides[0],
            device,
        ),
        TensorView::new(
            DevicePtr(buffers[1].as_ptr()),
            DataType::Float32,
            &shapes[1],
            &strides[1],
            device,
        ),
        TensorView::new(
            DevicePtr(buffers[2].as_ptr()),
            DataType::Float32,
            &shapes[2],
            &strides[2],
            device,
        ),
    ];
    let output = TensorMut::new(
        DevicePtrMut(out_buffer.as_mut_ptr()),
        DataType::Float32,
        &out_shape,
        &out_strides,
        device,
    );
    let kernel = ep.get_kernel(node, &shapes, 1).unwrap();
    let metadata = inputs
        .iter()
        .map(|input| TensorMetadata::new(input.dtype, input.shape, true))
        .collect::<Vec<_>>();
    let requirement = kernel
        .workspace_requirement(&metadata, &[])
        .unwrap()
        .require_ready()
        .unwrap();
    let mut workspace = (requirement.capacity.minimum() != 0).then(|| {
        ep.allocate(
            requirement.capacity.minimum() as usize,
            requirement.alignment,
        )
        .unwrap()
    });
    let workspace_view = workspace
        .as_mut()
        .map(|buffer| WorkspaceView::new(DevicePtrMut(buffer.as_mut_ptr()), buffer.len()));
    kernel
        .execute_in_context(
            &inputs,
            &mut [output],
            nxrt_ep_api::resources::KernelExecutionContext::new(workspace_view, None),
        )
        .unwrap();
    let mut bytes = vec![0; out_shape.iter().product::<usize>() * 4];
    // SAFETY: the destination exactly matches the output allocation.
    unsafe {
        ep.runtime()
            .dtoh(&mut bytes, cuptr(out_buffer.as_ptr()))
            .unwrap();
    }
    for buffer in buffers {
        ep.deallocate(buffer).unwrap();
    }
    if let Some(workspace) = workspace {
        ep.deallocate(workspace).unwrap();
    }
    ep.deallocate(out_buffer).unwrap();
    bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn reference_gemm(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    a_shape: [usize; 2],
    b_shape: [usize; 2],
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
) -> Vec<f32> {
    let (m, k) = if trans_a {
        (a_shape[1], a_shape[0])
    } else {
        (a_shape[0], a_shape[1])
    };
    let n = if trans_b { b_shape[0] } else { b_shape[1] };
    let mut out = vec![0.0; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0;
            for inner in 0..k {
                let ai = if trans_a {
                    inner * a_shape[1] + row
                } else {
                    row * a_shape[1] + inner
                };
                let bi = if trans_b {
                    col * b_shape[1] + inner
                } else {
                    inner * b_shape[1] + col
                };
                sum += a[ai] * b[bi];
            }
            out[row * n + col] = alpha * sum + bias[col];
        }
    }
    out
}

fn max_abs(got: &[f32], expected: &[f32]) -> f32 {
    got.iter()
        .zip(expected)
        .map(|(got, expected)| (got - expected).abs())
        .fold(0.0, f32::max)
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], tolerance: f32) {
    let error = max_abs(got, expected);
    println!("{label} max_abs_error={error:.9e}");
    assert!(error <= tolerance, "{label}: {got:?} vs {expected:?}");
}

fn require_cuda() -> CudaExecutionProvider {
    match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => panic!(
            "CUDA test requires CUDA device/runtime; CPU-only runs must leave this test ignored: {error}"
        ),
        Err(_) => panic!(
            "CUDA test requires CUDA runtime libraries; CPU-only runs must leave this test ignored"
        ),
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn fused_matmul_bias_matches_matmul_then_bias() {
    let ep = require_cuda();
    let a = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75];
    let b = [1.0, 0.5, -2.0, -1.0, 3.0, 0.25, 2.0, -0.5, 1.25];
    let bias = [0.25, -1.5, 2.0];
    let (graph, node) = build_model("FusedMatMulBias", &[2, 3], &[3, 3], &[3], &[2, 3], &[]);
    let model = Model::new(&graph);
    let got = run_model(&ep, &model, node, &a, &b, &bias);
    let expected = reference_gemm(&a, &b, &bias, [2, 3], [3, 3], false, false, 1.0);
    assert_close("FusedMatMulBias", &got, &expected, 1e-5);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn private_gemm_epilogues_match_contrib_dispatch_bit_for_bit() {
    const ENABLE: &str = "ONNX_GENAI_CUDA_ENABLE_FUSED_GEMM_FUSION";
    if std::env::var(ENABLE).ok().as_deref() != Some("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "private_gemm_epilogues_match_contrib_dispatch_bit_for_bit",
            ])
            .env(ENABLE, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let ep = require_cuda();
    let a = [0.5, -1.0, 2.0, 1.5, 0.25, -0.75];
    let b = [1.0, 0.5, -2.0, -1.0, 3.0, 0.25, 2.0, -0.5, 1.25];
    let bias = [0.25, -1.5, 2.0];
    for op in ["FusedMatMulBias", "FusedGemm"] {
        let (contrib, node_id) = build_model(op, &[2, 3], &[3, 3], &[3], &[2, 3], &[]);
        let expected = run_model(&ep, &Model::new(&contrib), node_id, &a, &b, &bias);
        assert!(expected.iter().all(|v| v.is_finite()));
        assert!(expected.iter().any(|&v| v != 0.0));

        let mut node = contrib.node(node_id).clone();
        node.set_domain("pkg.nxrt._private.cuda");
        assert!(
            !ep.supports_op(
                &node,
                1,
                &[
                    static_shape([2, 3]),
                    static_shape([3, 3]),
                    static_shape([3])
                ],
                &[DataType::Float32; 3],
                &[],
            )
            .is_supported()
        );
        assert!(
            ep.get_kernel(&node, &[vec![2, 3], vec![3, 3], vec![3]], 1)
                .is_err()
        );

        let mut private = contrib.clone();
        private.set_opset_import("", 20);
        let y = private.outputs()[0];
        let [a_id, b_id, bias_id] = private.node(node_id).inputs() else {
            panic!("expected inputs A, B and bias");
        };
        let (a_id, b_id, bias_id) = (*a_id, *b_id, *bias_id);
        private.remove_node(node_id);
        let mm = private.create_value(DataType::Float32, static_shape([2, 3]));
        private.insert_node(Node::new(NodeId(0), "MatMul", vec![a_id, b_id], vec![mm]));
        let sum = if op == "FusedGemm" {
            private.create_value(DataType::Float32, static_shape([2, 3]))
        } else {
            y
        };
        private.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(mm), bias_id],
            vec![sum],
        ));
        if sum != y {
            private.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
        }
        let pass = ep
            .custom_passes()
            .into_iter()
            .find(|pass| pass.name() == "CudaFusedGemmFusion")
            .unwrap();
        pass.run(&mut private, &nxrt_ir::graph_rewrite::PassContext::new())
            .unwrap();
        assert_eq!(private.num_nodes(), 1);
        let private_id = private.value(y).producer().unwrap();
        assert_eq!(
            (
                private.node(private_id).domain(),
                private.node(private_id).op_type.as_str()
            ),
            ("pkg.nxrt._private.cuda", op),
        );
        let inputs = private.node(private_id).input_values();
        let shapes: Vec<_> = inputs
            .map(|id| private.value(id).shape().to_vec())
            .collect();
        let dtypes = [DataType::Float32; 3];
        let layouts = vec![TensorLayout::contiguous(); shapes.len()];
        assert!(matches!(
            ep.supports_op(private.node(private_id), 1, &shapes, &dtypes, &layouts),
            KernelMatch::Supported { .. }
        ));
        let rewritten = private.node(private_id);
        let concrete_shapes = [vec![2, 3], vec![3, 3], vec![3]];
        let mut reconfigured = rewritten.clone();
        reconfigured
            .attributes
            .insert("activation".into(), Attribute::String("Gelu".into()));
        let mut rebound = rewritten.clone();
        rebound.set_input(2, Some(y));
        for changed in [reconfigured, rebound] {
            assert!(
                !ep.supports_op(&changed, 1, &shapes, &dtypes, &layouts)
                    .is_supported()
            );
            assert!(ep.get_kernel(&changed, &concrete_shapes, 1).is_err());
        }
        assert!(
            !ep.supports_op(rewritten, 1, &shapes, &[DataType::Float16; 3], &layouts)
                .is_supported()
        );
        let actual = run_model(&ep, &Model::new(&private), private_id, &a, &b, &bias);
        assert_eq!(
            actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            expected.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            "{op} changed arithmetic across dispatch domains",
        );

        let y = private.outputs()[0];
        private
            .value_mut(y)
            .set_shape(vec![Dim::Symbolic(SymbolId(0)), Dim::Static(3)]);
        assert_eq!(ep.claim_graph(&private).unwrap(), [private_id]);
        let kernel = ep
            .get_kernel(
                private.node(private_id),
                &[vec![2, 3], vec![3, 3], vec![3]],
                1,
            )
            .unwrap();
        assert_eq!(
            kernel
                .resolve_output_shapes(&[
                    TensorMetadata::new(DataType::Float32, &[2, 3], true),
                    TensorMetadata::new(DataType::Float32, &[3, 3], true),
                    TensorMetadata::new(DataType::Float32, &[3], true),
                ])
                .unwrap(),
            Some(vec![vec![2, 3]])
        );
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn fused_gemm_relu_bias_matches_reference_with_transpose_and_alpha() {
    let ep = require_cuda();
    let a = [0.5, -1.0, 2.0, 1.5, -0.25, 0.75];
    let b = [
        1.0, -2.0, 0.5, -1.0, 0.25, 2.0, 0.75, -0.5, 1.5, -2.0, 1.0, 0.25,
    ];
    let bias = [-0.5, 0.25, -1.0, 1.5];
    let attrs = [
        ("activation", Attribute::String(b"Relu".to_vec())),
        ("alpha", Attribute::Float(0.75)),
        ("transA", Attribute::Int(1)),
        ("transB", Attribute::Int(1)),
    ];
    let (graph, node) = build_model("FusedGemm", &[3, 2], &[4, 3], &[4], &[2, 4], &attrs);
    let model = Model::new(&graph);
    let got = run_model(&ep, &model, node, &a, &b, &bias);
    let mut expected = reference_gemm(&a, &b, &bias, [3, 2], [4, 3], true, true, 0.75);
    expected
        .iter_mut()
        .for_each(|value| *value = value.max(0.0));
    assert_close("FusedGemm RELU_BIAS", &got, &expected, 1e-5);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn fused_gemm_gelu_bias_matches_tanh_reference() {
    let ep = require_cuda();
    let a = [0.5, -1.0, 2.0, -0.75, 1.25, 0.25];
    let b = [1.0, -0.5, 0.25, -1.5, 0.75, 2.0];
    let bias = [-0.25, 0.5];
    let attrs = [("activation", Attribute::String(b"Gelu".to_vec()))];
    let (graph, node) = build_model("FusedGemm", &[2, 3], &[3, 2], &[2], &[2, 2], &attrs);
    let model = Model::new(&graph);
    let got = run_model(&ep, &model, node, &a, &b, &bias);
    let mut expected = reference_gemm(&a, &b, &bias, [2, 3], [3, 2], false, false, 1.0);
    expected.iter_mut().for_each(|value| {
        let x = *value as f64;
        *value = (0.5
            * x
            * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh()))
            as f32;
    });
    assert_close("FusedGemm GELU_BIAS (tanh)", &got, &expected, 2e-6);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn placement_declines_broadcast_bias_and_batched_matmul() {
    let ep = require_cuda();

    for op_type in ["FusedMatMulBias", "FusedGemm"] {
        for (a_shape, b_shape, bias_shape, out_shape, expected) in [
            (&[2, 3][..], &[3, 4][..], &[4][..], &[2, 4][..], true),
            (&[2, 3][..], &[3, 4][..], &[][..], &[2, 4][..], false),
            (&[2, 3][..], &[3, 4][..], &[1, 4][..], &[2, 4][..], false),
            (&[2, 3][..], &[3, 4][..], &[2, 4][..], &[2, 4][..], false),
            (&[2, 2, 3][..], &[3, 4][..], &[4][..], &[2, 2, 4][..], false),
        ] {
            let (graph, node_id) =
                build_model(op_type, a_shape, b_shape, bias_shape, out_shape, &[]);
            let node = graph.node(node_id);
            let shapes: Vec<_> = node
                .input_values()
                .map(|value| graph.value(value).shape().to_vec())
                .collect();
            let layouts = vec![TensorLayout::contiguous(); shapes.len()];
            assert_eq!(
                matches!(
                    ep.supports_op(node, 1, &shapes, &[], &layouts),
                    KernelMatch::Supported { .. }
                ),
                expected,
                "unexpected {op_type} placement for A={a_shape:?}, B={b_shape:?}, bias={bias_shape:?}"
            );
        }
    }
}
