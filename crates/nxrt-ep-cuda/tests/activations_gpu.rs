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
//! GPU-vs-CPU checks for the CUDA Wave-4 activation kernels.

mod common;

use common::{
    assert_close as assert_typed_close, decode_floats, float_input, require_cuda, run_cuda,
};
use nxrt_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, GraphKernelRequest, GraphKernelScope,
    TensorMetadata, TensorMut, TensorView,
};
use nxrt_ep_cuda::CudaExecutionProvider;
use nxrt_ep_cuda::kernels::build_cuda_registry_descriptors;
use nxrt_ep_cuda::runtime::cuptr;
use nxrt_ir::{
    Attribute, DataType, DeviceId, Dim, Node, NodeId, SymbolId, compute_contiguous_strides,
};

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 is plain data and the byte slice retains the source lifetime.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|x| f32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
        .collect()
}

fn run(
    ep: &CudaExecutionProvider,
    node: &Node,
    x: &[f32],
    bounds: Option<(Option<f32>, Option<f32>)>,
) -> Vec<f32> {
    let rt = ep.runtime();
    let dev: DeviceId = ep.device_id();
    let shape = [x.len()];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let x_buf = ep.allocate(std::mem::size_of_val(x), 256).unwrap();
    let mut y_buf = ep.allocate(std::mem::size_of_val(x), 256).unwrap();
    // SAFETY: x_buf was allocated for exactly this byte slice.
    unsafe { rt.htod(f32_bytes(x), cuptr(x_buf.as_ptr())).unwrap() };

    let x_view = TensorView::new(
        DevicePtr(x_buf.as_ptr()),
        DataType::Float32,
        &shape,
        &strides,
        dev,
    );
    let y_view = TensorMut::new(
        DevicePtrMut(y_buf.as_mut_ptr()),
        DataType::Float32,
        &shape,
        &strides,
        dev,
    );
    let mut inputs = vec![x_view];
    let mut bound_buffers = Vec::new();
    let scalar_shape: [usize; 0] = [];
    let scalar_strides: [i64; 0] = [];
    if let Some((min, max)) = bounds {
        for bound in [min, max] {
            if let Some(value) = bound {
                let buf = ep.allocate(4, 256).unwrap();
                // SAFETY: buf is a four-byte allocation for one f32.
                unsafe { rt.htod(f32_bytes(&[value]), cuptr(buf.as_ptr())).unwrap() };
                inputs.push(TensorView::new(
                    DevicePtr(buf.as_ptr()),
                    DataType::Float32,
                    &scalar_shape,
                    &scalar_strides,
                    dev,
                ));
                bound_buffers.push(buf);
            } else if max.is_some() {
                inputs.push(TensorView::absent(DataType::Float32));
            }
        }
    }

    let kernel = ep.get_kernel(node, &[], 17).unwrap();
    kernel.execute(&inputs, &mut [y_view]).unwrap();
    let mut bytes = vec![0u8; std::mem::size_of_val(x)];
    // SAFETY: y_buf contains x.len() f32 values.
    unsafe { rt.dtoh(&mut bytes, cuptr(y_buf.as_ptr())).unwrap() };

    ep.deallocate(x_buf).unwrap();
    ep.deallocate(y_buf).unwrap();
    for buf in bound_buffers {
        ep.deallocate(buf).unwrap();
    }
    bytes_to_f32(&bytes)
}

fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
        if want.is_nan() {
            assert!(got.is_nan(), "index {index}: got {got}, want NaN");
        } else {
            assert!(
                (got - want).abs() <= 2e-6,
                "index {index}: got {got}, want {want}"
            );
        }
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn wave4_activations_match_cpu_references() {
    let ep = match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }

        Err(_) => {
            eprintln!("skip: CUDA runtime library loading panicked (library unavailable)");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
    };
    let x = [-3.0, -1.0, -0.0, 0.0, 0.5, 2.0, f32::NAN];
    let node = |op| Node::new(NodeId(0), op, vec![], vec![]);

    assert_close(
        &run(&ep, &node("LeakyRelu"), &x, None),
        &x.map(|v| if v >= 0.0 { v } else { 0.01 * v }),
    );
    assert_close(
        &run(&ep, &node("Elu"), &x, None),
        &x.map(|v| if v >= 0.0 { v } else { v.exp_m1() }),
    );
    assert_close(
        &run(&ep, &node("HardSigmoid"), &x, None),
        &x.map(|v| (0.2 * v + 0.5).clamp(0.0, 1.0)),
    );
    assert_close(
        &run(&ep, &node("Clip"), &x, Some((Some(-1.0), Some(1.0)))),
        &x.map(|v| v.clamp(-1.0, 1.0)),
    );
    assert_close(
        &run(&ep, &node("Softsign"), &x, None),
        &x.map(|v| v / (1.0 + v.abs())),
    );
    assert_close(
        &run(&ep, &node("Selu"), &x, None),
        &x.map(|v| 1.0507 * if v >= 0.0 { v } else { 1.67326 * v.exp_m1() }),
    );

    let mut silu = node("Silu");
    silu.set_domain("com.microsoft");
    assert_close(
        &run(&ep, &silu, &x, None),
        &x.map(|v| {
            if v >= 0.0 {
                v / (1.0 + (-v).exp())
            } else {
                let exp = v.exp();
                v * exp / (1.0 + exp)
            }
        }),
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn private_decomposed_silu_dispatch_matches_unfused_narrow_kernels() {
    let ep = require_cuda();
    const DOMAIN: &str = "pkg.nxrt._private.cuda";
    const OP: &str = "DecomposedSilu";
    let descriptors = build_cuda_registry_descriptors(ep.registry());
    assert!(descriptors.iter().all(|entry| entry.domain != DOMAIN));
    assert!(descriptors.iter().any(|entry| {
        entry.domain == "com.microsoft" && entry.op_type == "Silu" && entry.since_version == 1
    }));

    let values = [-9.0, -1.5, -0.25, -0.0, 0.0, 0.125, 1.0, 3.0, 9.0];
    let shape = [1, values.len()];
    for (dtype, distinguishing_index, expected, contrib_expected) in [
        (DataType::Float16, 1, 0xb460, 0xb461),
        (DataType::BFloat16, 0, 0xba91, 0xba92),
    ] {
        let output = [(dtype, shape.to_vec())];
        let x = float_input(dtype, &shape, &values);
        let authored = Node::new(NodeId(0), OP, vec![], vec![]).with_domain(DOMAIN);
        assert!(
            !ep.supports_op(&authored, 1, &[nxrt_ir::static_shape(shape)], &[dtype], &[])
                .is_supported()
        );
        assert!(ep.get_kernel(&authored, &[shape.to_vec()], 1).is_err());
        let (mut graph, sig_id) =
            common::build_graph("Sigmoid", "", 22, std::slice::from_ref(&x), &output, &[]);
        let input = graph.inputs()[0];
        let sigmoid_value = graph.node(sig_id).outputs()[0].unwrap();
        let y = graph.create_named_value("y", dtype, nxrt_ir::static_shape(shape));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(input), Some(sigmoid_value)],
            vec![y],
        ));
        graph.set_outputs(vec![y]);
        let pass = ep
            .custom_passes()
            .into_iter()
            .find(|pass| pass.name() == "CudaSiluFusion")
            .unwrap();
        pass.run(&mut graph, &nxrt_ir::graph_rewrite::PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 1);
        let node = graph.node(graph.value(y).producer().unwrap());
        assert_eq!((node.domain(), node.op_type.as_str()), (DOMAIN, OP));
        let shapes = [shape.to_vec()];
        let mut rebound = node.clone();
        rebound.set_inputs(vec![Some(y)]);
        assert!(ep.get_kernel(&rebound, &shapes, 1).is_err());
        let mut reconfigured = node.clone();
        reconfigured
            .attributes
            .insert("alpha".into(), Attribute::Float(2.0));
        assert!(ep.get_kernel(&reconfigured, &shapes, 1).is_err());
        assert!(ep.get_kernel(node, &shapes, 2).is_err());
        let compile =
            |source: &nxrt_ir::Graph, node: &Node, inputs: &[Option<nxrt_ir::ValueId>]| {
                ep.get_graph_kernel(
                    GraphKernelRequest {
                        initializer_resolver: None,
                        execution_resources: None,
                        scope: GraphKernelScope::Unscoped,
                        graph: source,
                        node,
                        inputs,
                    },
                    &shapes,
                    1,
                )
            };
        let sibling = graph.clone();
        let sibling_node = sibling.node(node.id());
        assert!(compile(&sibling, sibling_node, sibling_node.inputs()).is_ok());
        assert!(compile(&graph, sibling_node, sibling_node.inputs()).is_err());
        assert!(compile(&graph, node, &[Some(y)]).is_err());
        let (mut foreign, sig_id) =
            common::build_graph("Sigmoid", "", 22, std::slice::from_ref(&x), &output, &[]);
        let foreign_y = foreign.create_named_value("y", dtype, nxrt_ir::static_shape(shape));
        foreign.set_outputs(vec![foreign_y]);
        foreign.remove_node(sig_id);
        foreign.ensure_opset_import(DOMAIN, 1);
        let foreign_id = foreign.insert_node(node.clone());
        let foreign_node = foreign.node(foreign_id);
        assert_eq!(foreign_node.inputs(), node.inputs());
        assert_eq!(foreign_node.outputs(), node.outputs());
        assert!(ep.get_kernel(foreign_node, &shapes, 1).is_err());
        assert!(compile(&foreign, foreign_node, foreign_node.inputs()).is_err());
        let mut sigmoid = x.clone();
        sigmoid.bytes = run_cuda(
            &ep,
            "Sigmoid",
            "",
            22,
            std::slice::from_ref(&x),
            &output,
            &[],
        )
        .pop()
        .unwrap();
        let unfused = run_cuda(&ep, "Mul", "", 22, &[x.clone(), sigmoid], &output, &[]);
        let private =
            common::try_run_cuda_node(&ep, node, 1, std::slice::from_ref(&x), &output, 0).unwrap();
        assert_eq!(private, unfused, "{dtype:?} must round at both ONNX stores");
        let contrib = run_cuda(
            &ep,
            "Silu",
            "com.microsoft",
            1,
            std::slice::from_ref(&x),
            &output,
            &[],
        );
        let bits = |bytes: &[u8]| {
            u16::from_ne_bytes(
                bytes[2 * distinguishing_index..2 * distinguishing_index + 2]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!(bits(&private[0]), expected);
        assert_eq!(bits(&contrib[0]), contrib_expected);

        let up = float_input(
            dtype,
            &shape,
            &[1.0, -0.5, 3.0, 2.0, 0.25, -4.0, 1.5, -1.0, 2.0],
        );
        let mut activated = x.clone();
        activated.bytes.clone_from(&private[0]);
        let unfused = run_cuda(&ep, "Mul", "", 22, &[activated, up.clone()], &output, &[]);
        let fused = run_cuda(
            &ep,
            "Mul",
            "",
            22,
            &[x, up],
            &output,
            &[
                ("_cuda_silu_mul", Attribute::Int(1)),
                ("_cuda_decomposed_silu", Attribute::Int(1)),
            ],
        );
        assert_eq!(
            fused, unfused,
            "{dtype:?} SwiGLU must retain the SiLU store"
        );

        let kernel = ep.get_kernel(node, &[shape.to_vec()], 1).unwrap();
        assert!(kernel.supports_metadata_output_shapes());
        assert_eq!(
            kernel
                .resolve_output_shapes(&[TensorMetadata::new(dtype, &shape, true)])
                .unwrap(),
            Some(vec![shape.to_vec()])
        );
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn private_cuda_skip_rmsnorm_matches_contrib_dispatch() {
    const ENABLE: &str = "ONNX_GENAI_CUDA_ENABLE_SKIP_RMSNORM_FUSION";
    if std::env::var(ENABLE).as_deref() != Ok("1") {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "private_cuda_skip_rmsnorm_matches_contrib_dispatch",
            ])
            .env(ENABLE, "1")
            .output()
            .expect("start isolated CUDA fusion test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let ep = require_cuda();
    let dtype = DataType::BFloat16;
    let shape = [2, 8];
    let mut graph = nxrt_ir::Graph::new();
    graph.set_opset_import("", 23);
    let a = graph.create_named_value("a", dtype, nxrt_ir::static_shape(shape));
    let b = graph.create_named_value("b", dtype, nxrt_ir::static_shape(shape));
    let scale = graph.create_named_value("scale", dtype, nxrt_ir::static_shape([8]));
    let residual = graph.create_value(dtype, nxrt_ir::static_shape(shape));
    let normalized = graph.create_value(dtype, nxrt_ir::static_shape(shape));
    let normalized_out =
        graph.create_named_value("normalized", dtype, nxrt_ir::static_shape(shape));
    let consumed = graph.create_named_value("consumed", dtype, nxrt_ir::static_shape(shape));
    graph.set_inputs(vec![a, b, scale]);
    graph.set_outputs(vec![normalized_out, consumed]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![residual],
    ));
    let mut norm = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(residual), Some(scale)],
        vec![normalized],
    );
    let epsilon = Attribute::Float(1e-3);
    norm.attributes.insert("epsilon".into(), epsilon.clone());
    graph.insert_node(norm);
    for (input, output) in [(normalized, normalized_out), (residual, consumed)] {
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![output],
        ));
    }
    ep.custom_passes()
        .into_iter()
        .find(|pass| pass.name() == "CudaSkipRmsNormFusion")
        .expect("native CUDA registers residual RMSNorm fusion")
        .run(&mut graph, &nxrt_ir::graph_rewrite::PassContext::new())
        .unwrap();
    graph.validate().unwrap();
    let node = graph.node(graph.value(normalized).producer().unwrap());
    assert_eq!(node.domain(), "pkg.nxrt._private.cuda");
    assert_eq!(node.op_type, "SkipSimplifiedLayerNormalization");
    assert!(node.requires_runtime_artifact());
    assert_eq!(node.outputs()[0], Some(normalized));
    assert_eq!(node.outputs()[3], Some(residual));
    assert!(
        build_cuda_registry_descriptors(ep.registry())
            .iter()
            .all(|descriptor| {
                descriptor.domain != node.domain() || descriptor.op_type != node.op_type
            })
    );

    let values = [
        -0.5, 0.125, 0.75, -0.25, 1.0, 0.375, -0.125, 0.5, 0.5, 0.75, -0.125, 0.375, -0.25, 0.125,
        1.0, -0.5,
    ];
    let inputs = [
        float_input(dtype, &shape, &values),
        float_input(dtype, &shape, &[0.2; 16]),
        float_input(dtype, &[8], &[1.0, 0.75, 0.5, 1.25, 1.0, 1.25, 0.5, 0.75]),
    ];
    let outputs = [
        (dtype, shape.to_vec()),
        (DataType::Float32, vec![2]),
        (DataType::Float32, vec![2]),
        (dtype, shape.to_vec()),
    ];
    let expected = run_cuda(
        &ep,
        &node.op_type,
        "com.microsoft",
        1,
        &inputs,
        &outputs,
        &[("epsilon", epsilon)],
    );
    let actual = common::try_run_cuda_node(&ep, node, 1, &inputs, &outputs, 0).unwrap();
    assert_eq!(actual[0], expected[0], "normalized output");
    assert_eq!(actual[3], expected[3], "rounded residual sum");
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn private_bias_gelu_epilogues_match_unfused_onnx_arithmetic() {
    let ep = require_cuda();
    const DOMAIN: &str = "pkg.nxrt._private.cuda";
    let dtype = DataType::Float32;
    let x_shape = [2, 4];
    let bias_shape = [4];
    let inputs = [
        float_input(
            dtype,
            &x_shape,
            &[f32::NEG_INFINITY, -0.7, 0.0, 0.5, 1.2, 2.5, -1.5, 3.0],
        ),
        float_input(dtype, &bias_shape, &[0.1, -0.2, 0.3, -0.4]),
    ];
    let outputs = [(dtype, x_shape.to_vec())];
    let descriptors = build_cuda_registry_descriptors(ep.registry());
    for (op, approximation) in [("BiasGelu", "none"), ("FastGelu", "tanh")] {
        assert!(descriptors.iter().any(|entry| {
            entry.domain == "com.microsoft" && entry.op_type == op && entry.since_version == 1
        }));
        assert!(
            !descriptors
                .iter()
                .any(|entry| entry.domain == DOMAIN && entry.op_type == op)
        );
        let public = run_cuda(&ep, op, "com.microsoft", 1, &inputs, &outputs, &[]);
        assert_eq!(&public[0][..4], &0.0f32.to_ne_bytes());

        let attrs = [("approximate", Attribute::String(approximation.into()))];
        let mut sum = inputs[0].clone();
        sum.bytes = run_cuda(&ep, "Add", "", 20, &inputs, &outputs, &[])
            .pop()
            .unwrap();
        let expected = run_cuda(&ep, "Gelu", "", 20, &[sum], &outputs, &attrs);

        let (authored, authored_id) = common::build_graph(op, DOMAIN, 1, &inputs, &outputs, &[]);
        assert!(
            !ep.supports_op(
                authored.node(authored_id),
                1,
                &[
                    nxrt_ir::static_shape(x_shape),
                    nxrt_ir::static_shape(bias_shape)
                ],
                &[dtype, dtype],
                &[],
            )
            .is_supported()
        );
        assert!(
            ep.get_kernel(
                authored.node(authored_id),
                &[x_shape.to_vec(), bias_shape.to_vec()],
                1
            )
            .is_err()
        );

        let (mut graph, add_id) = common::build_graph("Add", "", 20, &inputs, &outputs, &[]);
        let x = graph.inputs()[0];
        let bias = graph.inputs()[1];
        let sum = graph.node(add_id).outputs()[0].unwrap();
        let width = Dim::Symbolic(SymbolId(1));
        let symbolic = vec![Dim::Symbolic(SymbolId(0)), width];
        let y = graph.create_named_value("y", dtype, symbolic.clone());
        graph.value_mut(x).set_shape(symbolic.clone());
        graph.value_mut(sum).set_shape(symbolic);
        graph.value_mut(bias).set_shape(vec![width]);
        let mut gelu = Node::new(NodeId(0), "Gelu", vec![Some(sum)], vec![y]);
        gelu.attributes
            .extend(attrs.map(|(key, value)| (key.into(), value)));
        graph.insert_node(gelu);
        graph.set_outputs(vec![y]);
        let pass = ep
            .custom_passes()
            .into_iter()
            .find(|pass| pass.name() == "CudaBiasGeluFusion")
            .unwrap();
        pass.run(&mut graph, &nxrt_ir::graph_rewrite::PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 1);
        let node_id = graph.value(y).producer().unwrap();
        let node = graph.node(node_id);
        assert_eq!((node.domain(), node.op_type.as_str()), (DOMAIN, op));
        let actual = common::try_run_cuda_node(&ep, node, 1, &inputs, &outputs, 0).unwrap();
        assert!(bytes_to_f32(&actual[0])[0].is_nan());
        assert!(bytes_to_f32(&expected[0])[0].is_nan());
        assert_eq!(
            actual[0][4..],
            expected[0][4..],
            "{op} changed the arithmetic of Add + Gelu"
        );

        assert_eq!(ep.claim_graph(&graph).unwrap(), [node_id]);
        let kernel = ep
            .get_graph_kernel(
                GraphKernelRequest {
                    initializer_resolver: None,
                    execution_resources: None,
                    scope: GraphKernelScope::Unscoped,
                    graph: &graph,
                    node,
                    inputs: node.inputs(),
                },
                &[x_shape.to_vec(), bias_shape.to_vec()],
                1,
            )
            .unwrap();
        assert_eq!(
            kernel
                .resolve_output_shapes(&[
                    TensorMetadata::new(dtype, &x_shape, true),
                    TensorMetadata::new(dtype, &bias_shape, true),
                ])
                .unwrap(),
            Some(vec![x_shape.to_vec()])
        );
        let wrong_rank = [1, 4];
        let mismatch = kernel.resolve_output_shapes(&[
            TensorMetadata::new(dtype, &x_shape, true),
            TensorMetadata::new(dtype, &wrong_rank, true),
        ]);
        assert!(
            mismatch
                .unwrap_err()
                .to_string()
                .contains("must be a vector")
        );
        let mut wrong_inputs = inputs.clone();
        wrong_inputs[1].shape = wrong_rank.to_vec();
        let mismatch = common::try_run_cuda_node(&ep, node, 1, &wrong_inputs, &outputs, 0);
        assert!(
            mismatch
                .unwrap_err()
                .to_string()
                .contains("must be a vector")
        );
    }
}

#[test]
#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
fn private_fp32_residual_rms_matches_original_order_and_outputs() {
    const ENABLE: &str = "ONNX_GENAI_CUDA_ENABLE_F32_RESIDUAL_RMS_FUSION";
    if std::env::var(ENABLE).as_deref() != Ok("1") {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "private_fp32_residual_rms_matches_original_order_and_outputs",
            ])
            .env(ENABLE, "1")
            .output()
            .unwrap();
        assert!(
            out.status.success()
                && String::from_utf8_lossy(&out.stdout).contains("1 passed; 0 failed"),
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    let ep = require_cuda();
    let dtype = DataType::Float32;
    let pass = ep
        .custom_passes()
        .into_iter()
        .find(|pass| pass.name() == "CudaFp32ResidualRmsFusion")
        .unwrap();
    for (rows, width, offset) in [(1, 896, 0), (3, 37, 0), (2, 32, 4), (1, 1025, 0)] {
        let shape = [rows, width];
        let scale = (0..width)
            .map(|i| 0.75 + (i % 5) as f32 * 0.13)
            .collect::<Vec<_>>();
        let mut graph = nxrt_ir::Graph::new();
        graph.set_opset_import("", 29);
        let symbolic = [Dim::from(graph.intern_symbol("rows")), Dim::Static(width)].to_vec();
        let [a, b, sum, y, audit_y, audit_sum] = ["a", "b", "sum", "y", "audit_y", "audit_sum"]
            .map(|name| graph.create_named_value(name, dtype, symbolic.clone()));
        let gamma = graph.create_named_value("gamma", dtype, vec![Dim::Static(width)]);
        graph.set_initializer(
            gamma,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(dtype, vec![width], f32_bytes(&scale).to_vec())
                    .into(),
            ),
        );
        graph.set_inputs(vec![a, b]);
        graph.set_outputs(vec![audit_y, audit_sum]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![sum],
        ));
        let mut rms = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(sum), Some(gamma)],
            vec![y],
        );
        let epsilon = Attribute::Float(1e-6);
        rms.attributes.insert("epsilon".into(), epsilon.clone());
        let reference_rms = rms.clone();
        let id = graph.insert_node(rms);
        for (src, dst) in [(y, audit_y), (sum, audit_sum)] {
            graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(src)], vec![dst]));
        }
        let ctx = nxrt_ir::graph_rewrite::PassContext::new();
        let mut terminal = graph.clone();
        terminal.add_output(y);
        pass.run(&mut terminal, &ctx).unwrap();
        assert_eq!(terminal.node(id).op_type, "RMSNormalization");
        let mut bad_axis = graph.clone();
        bad_axis
            .node_mut(id)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));
        pass.run(&mut bad_axis, &ctx).unwrap();
        assert_eq!(bad_axis.node(id).op_type, "RMSNormalization");
        let mut dependent_scale = graph.clone();
        dependent_scale.remove_initializer(gamma).unwrap();
        let axes = dependent_scale.create_value(DataType::Int64, nxrt_ir::static_shape([1]));
        dependent_scale.set_initializer(
            axes,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    0i64.to_le_bytes().to_vec(),
                )
                .into(),
            ),
        );
        let mut reduce = Node::new(
            NodeId(0),
            "ReduceMean",
            vec![Some(sum), Some(axes)],
            vec![gamma],
        );
        reduce
            .attributes
            .insert("keepdims".into(), Attribute::Int(0));
        dependent_scale.insert_node(reduce);
        dependent_scale.validate().unwrap();
        pass.run(&mut dependent_scale, &ctx).unwrap();
        assert_eq!(dependent_scale.node(id).op_type, "RMSNormalization");
        dependent_scale.validate().unwrap();
        pass.run(&mut graph, &ctx).unwrap();
        graph.validate().unwrap();
        let node = graph.node(id);
        assert_eq!(
            (node.domain(), node.op_type.as_str()),
            ("pkg.nxrt._private.cuda", "ResidualRMSNormalizationF32")
        );
        assert_eq!(node.outputs(), &[Some(y), Some(sum)]);
        assert_eq!(ep.claim_graph(&graph).unwrap(), [id]);
        let request = |inputs| GraphKernelRequest {
            graph: &graph,
            node,
            inputs,
            initializer_resolver: None,
            execution_resources: None,
            scope: GraphKernelScope::Unscoped,
        };
        let shapes = [shape.to_vec(), shape.to_vec(), vec![width]];
        let wrong = [Some(b), Some(a), Some(gamma)];
        assert!(ep.get_graph_kernel(request(&wrong), &shapes, 1).is_err());
        let kernel = ep
            .get_graph_kernel(request(node.inputs()), &shapes, 1)
            .unwrap();
        assert_eq!(
            kernel
                .resolve_output_shapes(
                    &shapes
                        .each_ref()
                        .map(|shape| TensorMetadata::new(dtype, shape, true))
                )
                .unwrap(),
            Some(vec![shape.to_vec(), shape.to_vec()])
        );
        let mut authored = Node::new(
            NodeId(0),
            &node.op_type,
            node.inputs().to_vec(),
            vec![y, sum],
        );
        authored.set_domain(node.domain());
        assert!(ep.get_kernel(&authored, &shapes, 1).is_err());

        let mut a = (0..rows * width)
            .map(|i| (i as f32 * 0.173).sin())
            .collect::<Vec<_>>();
        let mut b = (0..rows * width)
            .map(|i| (i as f32 * 0.11).cos())
            .collect::<Vec<_>>();
        a[width - 1] = -0.0;
        b[width - 1] = -0.0;
        if width == 37 {
            b[0] = f32::INFINITY;
            b[width] = f32::NEG_INFINITY;
            b[2 * width] = f32::NAN;
        }
        let data = [&a, &b, &scale];
        let inputs = [
            float_input(dtype, &shape, &a),
            float_input(dtype, &shape, &b),
        ];
        let expected_sum = run_cuda(&ep, "Add", "", 29, &inputs, &[(dtype, shape.to_vec())], &[]);

        let size = rows * width * 4;
        let in_buf = data.map(|data| {
            let buf = ep.allocate(data.len() * 4, 256).unwrap();
            unsafe {
                ep.runtime()
                    .htod(f32_bytes(data), cuptr(buf.as_ptr()))
                    .unwrap();
            }
            buf
        });
        let mut y_buf = ep.allocate(size + offset, 256).unwrap();
        let mut sum_buf = ep.allocate(size + offset, 256).unwrap();
        let y_ptr = y_buf.as_mut_ptr().cast::<u8>().wrapping_add(offset).cast();
        let sum_ptr = sum_buf
            .as_mut_ptr()
            .cast::<u8>()
            .wrapping_add(offset)
            .cast();
        let strides = shapes
            .each_ref()
            .map(|shape| compute_contiguous_strides(shape).unwrap());
        let views = std::array::from_fn::<_, 3, _>(|i| {
            TensorView::new(
                DevicePtr(in_buf[i].as_ptr()),
                dtype,
                &shapes[i],
                &strides[i],
                ep.device_id(),
            )
        });
        let output = |ptr| {
            TensorMut::new(
                DevicePtrMut(ptr),
                dtype,
                &shape,
                &strides[0],
                ep.device_id(),
            )
        };
        let mut outputs = [output(y_ptr), output(sum_ptr)];
        assert!(
            kernel
                .execute(&views, &mut [output(sum_ptr), output(sum_ptr)])
                .is_err()
        );
        assert!(
            kernel
                .execute(
                    &views,
                    &mut [output(y_ptr), output(in_buf[0].as_ptr().cast_mut())]
                )
                .is_err()
        );
        unsafe {
            ep.runtime().htod(&vec![0xff; size], cuptr(y_ptr)).unwrap();
            ep.runtime()
                .htod(&vec![0xff; size], cuptr(sum_ptr))
                .unwrap();
        }
        let get = |ptr: *mut std::ffi::c_void| {
            let mut bytes = vec![0; size];
            unsafe {
                ep.runtime()
                    .dtoh(&mut bytes, cuptr(ptr.cast_const()))
                    .unwrap();
            }
            bytes
        };
        kernel.execute(&views, &mut outputs).unwrap();
        let got = [y_ptr, sum_ptr].map(get);
        // Use the very same sum and Y addresses for the unfused reference, so
        // offset=4 proves the scalar fallback even for a vec4-sized row.
        unsafe {
            ep.runtime().htod(&expected_sum[0], cuptr(sum_ptr)).unwrap();
            ep.runtime().htod(&vec![0xff; size], cuptr(y_ptr)).unwrap();
        }
        let reference_kernel = ep
            .get_kernel(&reference_rms, &[shape.to_vec(), vec![width]], 29)
            .unwrap();
        reference_kernel
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(sum_ptr),
                        dtype,
                        &shape,
                        &strides[0],
                        ep.device_id(),
                    ),
                    views[2].clone(),
                ],
                &mut [output(y_ptr)],
            )
            .unwrap();
        // NaN payload/sign is not part of the ONNX result contract. All other
        // lanes, including signed zeros and infinities, match by bits.
        for (actual, expected) in got.iter().zip([get(y_ptr), expected_sum[0].clone()]) {
            for (lane, (actual, expected)) in bytes_to_f32(actual)
                .into_iter()
                .zip(bytes_to_f32(&expected))
                .enumerate()
            {
                if expected.is_nan() {
                    assert!(actual.is_nan(), "width {width}, lane {lane}");
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "width {width}, lane {lane}"
                    );
                }
            }
        }
        for buf in in_buf {
            ep.deallocate(buf).unwrap();
        }
        ep.deallocate(y_buf).unwrap();
        ep.deallocate(sum_buf).unwrap();
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn opset_22_activations_match_independent_bf16_goldens() {
    let ep = require_cuda();
    let dtype = DataType::BFloat16;
    let values: [f32; 5] = [-2.0, -0.5, 0.0, 0.5, 2.0];
    let cases = [
        (
            "Elu",
            vec![("alpha", Attribute::Float(1.0))],
            values
                .map(|x| if x >= 0.0 { x } else { x.exp_m1() })
                .to_vec(),
        ),
        (
            "HardSigmoid",
            vec![
                ("alpha", Attribute::Float(0.2)),
                ("beta", Attribute::Float(0.5)),
            ],
            values.map(|x| (0.2 * x + 0.5).clamp(0.0, 1.0)).to_vec(),
        ),
        (
            "Selu",
            vec![],
            values
                .map(|x| 1.050701 * if x >= 0.0 { x } else { 1.6732632 * x.exp_m1() })
                .to_vec(),
        ),
        (
            "Softplus",
            vec![],
            values.map(|x| (1.0 + x.exp()).ln()).to_vec(),
        ),
        (
            "Softsign",
            vec![],
            values.map(|x| x / (1.0 + x.abs())).to_vec(),
        ),
    ];

    for (op, attrs, expected) in cases {
        let inputs = [float_input(dtype, &[values.len()], &values)];
        let outputs = [(dtype, vec![values.len()])];
        let actual = run_cuda(&ep, op, "", 22, &inputs, &outputs, &attrs);
        assert_typed_close(
            op,
            dtype,
            &decode_floats(&actual[0], dtype),
            &expected,
            0.02,
        );
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn silu_matches_cpu_operation_order_exactly() {
    let ep = match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
        Err(_) => {
            eprintln!("skip: CUDA runtime library loading panicked (library unavailable)");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
    };
    let x: [f32; 6] = [
        -0.18738078,
        -0.19820021,
        0.52342105,
        -0.29911944,
        0.2953185,
        1.0913864,
    ];
    let expected = x.map(|value| {
        if value >= 0.0 {
            value / (1.0 + (-value).exp())
        } else {
            let exp = value.exp();
            value * exp / (1.0 + exp)
        }
    });
    let mut silu = Node::new(NodeId(0), "Silu", vec![], vec![]);
    silu.set_domain("com.microsoft");

    assert_eq!(run(&ep, &silu, &x, None), expected);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn clip_optional_bounds_match_cpu_reference() {
    let ep = match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
        Err(_) => {
            eprintln!("skip: CUDA runtime library loading panicked (library unavailable)");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
    };
    let x = [
        f32::NEG_INFINITY,
        -3.0,
        -1.0,
        0.5,
        2.0,
        f32::INFINITY,
        f32::NAN,
    ];
    let clip = Node::new(NodeId(0), "Clip", vec![], vec![]);
    let cases = [
        (Some((Some(-1.0), Some(1.0))), -1.0, 1.0),
        (Some((Some(-1.0), None)), -1.0, f32::MAX),
        (Some((None, Some(1.0))), f32::MIN, 1.0),
        (None, f32::MIN, f32::MAX),
    ];

    for (bounds, min, max) in cases {
        assert_close(
            &run(&ep, &clip, &x, bounds),
            &x.map(|value| value.clamp(min, max)),
        );
    }
}

/// `Mish(x) = x · tanh(softplus(x))`, opset 22.
///
/// The values deliberately include large positives. Written the obvious way as
/// `log1pf(expf(x))`, softplus overflows to `inf` around x ≈ 89 and Mish then
/// returns NaN, where the correct answer converges to x. The CPU kernel uses the
/// overflow-stable form and the CUDA one must agree — a test that only probed
/// small inputs would pass against the broken spelling.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn mish_matches_cpu_including_the_saturating_tail() {
    let ep = match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
        Err(_) => {
            eprintln!("skip: CUDA runtime library loading panicked (library unavailable)");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
    };
    let x = [
        -20.0f32, -3.0, -1.0, -0.0, 0.0, 0.5, 2.0, 20.0, 100.0, 200.0,
    ];
    let node = Node::new(NodeId(0), "Mish", vec![], vec![]);
    let got = run(&ep, &node, &x, None);

    let expected: Vec<f32> = x
        .iter()
        .map(|&v| {
            // Same stable spelling as the CPU kernel.
            let softplus = v.max(0.0) + (-v.abs()).exp().ln_1p();
            v * softplus.tanh()
        })
        .collect();
    assert_close(&got, &expected);

    // The property the tail is really about: for large x, Mish(x) -> x. If
    // softplus overflowed, these would be NaN rather than close to the input.
    for (input, output) in x.iter().zip(got.iter()).filter(|(v, _)| **v >= 20.0) {
        assert!(
            (output - input).abs() < 1e-3,
            "Mish({input}) = {output}; expected it to converge to the input"
        );
    }
}

/// `Celu(x) = max(0,x) + min(0, alpha*(exp(x/alpha)−1))`, opset 12.
///
/// Two critical properties are verified:
///
/// 1. **NaN propagation**: the CPU scalar uses an explicit `is_nan` guard
///    because Rust's `f32::max`/`f32::min` (IEEE maxNum) return the non-NaN
///    operand, so both terms would collapse to zero; CUDA's `fmaxf`/`fminf`
///    have the same behaviour, so the kernel must guard too. A naive
///    implementation without the guard would return 0 for NaN input.
///
/// 2. **Non-default `alpha`**: a test using only `alpha = 1.0` would pass
///    against a kernel that ignored the attribute entirely (because Celu(x,1)
///    and Elu(x,1) are numerically close for small |x|). We therefore run
///    `alpha = 2.0` and `alpha = 0.5` as well.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn celu_matches_cpu_including_nan_and_alpha_variants() {
    let ep = match std::panic::catch_unwind(CudaExecutionProvider::new_default) {
        Ok(Ok(ep)) => ep,
        Ok(Err(error)) => {
            eprintln!("skip: no CUDA GPU/runtime available ({error})");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
        Err(_) => {
            eprintln!("skip: CUDA runtime library loading panicked (library unavailable)");
            panic!(
                "CUDA test path did not run; this must be reported as a failed GPU test, not a pass"
            );
        }
    };

    // Inputs: negative, zero, positive, large positive (exp(x/alpha) overflows
    // → result is max(0,x)+0 = x), NaN.  The large-positive case specifically
    // distinguishes a correct kernel from one that computes
    // min(0, alpha*(Inf-1)) = -Inf and adds it to x (giving -Inf where the
    // correct answer is x itself).
    let x = [
        f32::NEG_INFINITY,
        -3.0f32,
        -1.0,
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.0,
        100.0,
        f32::NAN,
    ];

    fn cpu_celu(v: f32, alpha: f32) -> f32 {
        if v.is_nan() {
            return v;
        }
        v.max(0.0) + (alpha * ((v / alpha).exp() - 1.0)).min(0.0)
    }

    for alpha in [1.0f32, 2.0, 0.5] {
        let mut celu_node = Node::new(NodeId(0), "Celu", vec![], vec![]);
        celu_node
            .attributes
            .insert("alpha".into(), Attribute::Float(alpha));

        let got = run(&ep, &celu_node, &x, None);
        let expected: Vec<f32> = x.iter().map(|&v| cpu_celu(v, alpha)).collect();
        assert_close(&got, &expected);

        // Large-positive sanity check: exp(100/alpha) overflows to Inf, so
        // min(0, alpha*(Inf-1)) = min(0, Inf) = 0, and Celu(100) = 100+0 = 100.
        // A broken kernel returning -Inf here fails this assertion.
        let large_idx = x.iter().position(|&v| v == 100.0).unwrap();
        assert_eq!(
            got[large_idx], 100.0,
            "Celu(100, alpha={alpha}) must be 100 (not -Inf)"
        );
    }
}
