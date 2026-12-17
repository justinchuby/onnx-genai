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
//! CUDA conformance tests for router/mask indexing and scan operators.

mod common;

use half::{bf16, f16};
use onnx_runtime_ep_api::{
    DeviceBuffer, DeviceId, DevicePtr, DevicePtrMut, ExecutionProvider, KernelMatch, TensorMut,
    TensorView,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ep_cuda::runtime::cuptr;
use onnx_runtime_ep_cuda::{CudaExecutionProvider, SCATTER_CAPTURE_ERROR_INDEX};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, compute_contiguous_strides, static_shape,
};
use onnx_runtime_loader::Model;

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn one_hot_opset28_cuda_bf16_exact_reference() {
    let ep = common::require_cuda();
    const OFF: u16 = 0x8000;
    const ON: u16 = 0x7fc5;
    let inputs = [
        common::input(DataType::Int64, &[2, 3], &[-3_i64, -1, 3, -4, 1, 0]),
        common::input(DataType::Int64, &[], &[3_i64]),
        common::input(DataType::BFloat16, &[2], &[OFF, ON]),
    ];
    let outputs = [(DataType::BFloat16, vec![2, 3, 3])];
    let attrs = [("axis", Attribute::Int(-2))];

    for opset in [9, 11, 27] {
        let (graph, node) = common::build_graph("OneHot", "", opset, &inputs, &outputs, &attrs);
        let claim = ep.supports_op(
            graph.node(node),
            opset,
            &[static_shape([2, 3]), static_shape([]), static_shape([2])],
            &[DataType::Int64, DataType::Int64, DataType::BFloat16],
            &[],
        );
        assert!(!claim.is_supported(), "opset {opset} must decline BF16");
        let reason = claim.reason().expect("OneHot claim must explain rejection");
        assert!(reason.contains("'values'"), "{reason}");
        assert!(reason.contains("BFloat16"), "{reason}");
        assert!(reason.contains("OneHot-28"), "{reason}");
    }

    let got = common::run_cuda(&ep, "OneHot", "", 28, &inputs, &outputs, &attrs);
    let expected = [
        ON, OFF, OFF, OFF, OFF, OFF, OFF, ON, OFF, // first indices row
        OFF, OFF, ON, OFF, ON, OFF, OFF, OFF, OFF, // second indices row
    ];
    assert_eq!(got, [common::raw(&expected)]);
}

struct Tensor {
    dtype: DataType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn raw<T: Copy>(values: &[T]) -> Vec<u8> {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)).to_vec()
    }
}

fn tensor<T: Copy>(dtype: DataType, shape: &[usize], values: &[T]) -> Tensor {
    Tensor {
        dtype,
        shape: shape.to_vec(),
        bytes: raw(values),
    }
}

fn graph(
    op: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), opset);
    let input_values = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| {
            let value = graph.create_named_value(
                format!("input_{i}"),
                input.dtype,
                static_shape(input.shape.iter().copied()),
            );
            graph.add_input(value);
            value
        })
        .collect::<Vec<_>>();
    let output_values = outputs
        .iter()
        .enumerate()
        .map(|(i, (dtype, shape))| {
            graph.create_named_value(
                format!("output_{i}"),
                *dtype,
                static_shape(shape.iter().copied()),
            )
        })
        .collect::<Vec<_>>();
    let mut node = Node::new(
        NodeId(0),
        op,
        input_values.into_iter().map(Some).collect(),
        output_values.clone(),
    );
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node_id = graph.insert_node(node);
    for output in output_values {
        graph.add_output(output);
    }
    (graph, node_id)
}

fn run(
    op: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> Vec<Vec<u8>> {
    let ep = CudaExecutionProvider::new_default().expect("CUDA runtime must be available");
    let (graph, node_id) = graph(op, opset, inputs, outputs, attrs);
    let model = Model::new(&graph);
    let concrete_shapes = inputs
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &concrete_shapes, opset)
        .unwrap();

    let input_buffers = inputs
        .iter()
        .map(|input| {
            let buffer = ep.allocate(input.bytes.len().max(1), 256).unwrap();
            if !input.bytes.is_empty() {
                unsafe {
                    ep.runtime()
                        .htod(&input.bytes, cuptr(buffer.as_ptr()))
                        .unwrap()
                };
            }
            buffer
        })
        .collect::<Vec<_>>();
    let input_strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let input_views = inputs
        .iter()
        .zip(&input_buffers)
        .zip(&input_strides)
        .map(|((input, buffer), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                input.dtype,
                &input.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let mut output_buffers = outputs
        .iter()
        .map(|(dtype, shape)| {
            ep.allocate(dtype.storage_bytes(shape.iter().product()).max(1), 256)
                .unwrap()
        })
        .collect::<Vec<DeviceBuffer>>();
    let output_strides = outputs
        .iter()
        .map(|(_, shape)| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let mut output_views = outputs
        .iter()
        .zip(output_buffers.iter_mut())
        .zip(&output_strides)
        .map(|(((dtype, shape), buffer), strides)| {
            TensorMut::new(
                DevicePtrMut(buffer.as_mut_ptr()),
                *dtype,
                shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let mut workspace = None;
    common::execute_kernel(
        &ep,
        kernel.as_ref(),
        &input_views,
        &mut output_views,
        &mut workspace,
    )
    .unwrap();

    let result = outputs
        .iter()
        .zip(&output_buffers)
        .map(|((dtype, shape), buffer)| {
            let mut bytes = vec![0; dtype.storage_bytes(shape.iter().product())];
            if !bytes.is_empty() {
                unsafe {
                    ep.runtime()
                        .dtoh(&mut bytes, cuptr(buffer.as_ptr()))
                        .unwrap()
                };
            }
            bytes
        })
        .collect();
    if let Some(workspace) = workspace {
        ep.deallocate_workspace(workspace).unwrap();
    }
    for buffer in input_buffers {
        ep.deallocate(buffer).unwrap();
    }
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
    result
}

fn run_warmed_capture(
    op: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    with_warmed_capture(op, opset, inputs, outputs, attrs, 1, |_| {})
}

fn with_warmed_capture(
    op: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
    nodes_per_graph: usize,
    inspect: impl FnOnce(&CudaExecutionProvider),
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let ep = CudaExecutionProvider::new_default().expect("CUDA runtime must be available");
    let (graph, node_id) = graph(op, opset, inputs, outputs, attrs);
    let model = Model::new(&graph);
    let shapes = inputs
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &shapes, opset)
        .unwrap();
    let mut input_buffers = inputs
        .iter()
        .map(|input| {
            let mut buffer = ep.allocate(input.bytes.len().max(1), 256).unwrap();
            if !input.bytes.is_empty() {
                unsafe {
                    ep.runtime()
                        .htod(&input.bytes, cuptr(buffer.as_mut_ptr()))
                        .unwrap();
                }
            }
            buffer
        })
        .collect::<Vec<_>>();
    let input_strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let input_views = inputs
        .iter()
        .zip(&input_buffers)
        .zip(&input_strides)
        .map(|((input, buffer), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                input.dtype,
                &input.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let mut output_buffers = outputs
        .iter()
        .map(|(dtype, shape)| {
            ep.allocate(dtype.storage_bytes(shape.iter().product()).max(1), 256)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let output_strides = outputs
        .iter()
        .map(|(_, shape)| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let workspace = std::cell::RefCell::new(None);
    let execute =
        |buffers: &mut [DeviceBuffer],
         override_view: Option<Option<onnx_runtime_ep_api::WorkspaceView>>| {
            let mut output_views = outputs
                .iter()
                .zip(buffers.iter_mut())
                .zip(&output_strides)
                .map(|(((dtype, shape), buffer), strides)| {
                    TensorMut::new(
                        DevicePtrMut(buffer.as_mut_ptr()),
                        *dtype,
                        shape,
                        strides,
                        ep.device_id(),
                    )
                })
                .collect::<Vec<_>>();
            match override_view {
                Some(view) => kernel.execute_in_context(
                    &input_views,
                    &mut output_views,
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(view, None),
                ),
                None => common::execute_kernel(
                    &ep,
                    kernel.as_ref(),
                    &input_views,
                    &mut output_views,
                    &mut workspace.borrow_mut(),
                ),
            }
        };
    let download = |buffers: &[DeviceBuffer]| {
        outputs
            .iter()
            .zip(buffers)
            .map(|((dtype, shape), buffer)| {
                let mut bytes = vec![0; dtype.storage_bytes(shape.iter().product())];
                if !bytes.is_empty() {
                    unsafe {
                        ep.runtime()
                            .dtoh(&mut bytes, cuptr(buffer.as_ptr()))
                            .unwrap();
                    }
                }
                bytes
            })
            .collect::<Vec<_>>()
    };

    execute(&mut output_buffers, None).unwrap();
    let eager = download(&output_buffers);
    assert!(
        kernel.cuda_graph_compatible(),
        "{op} must advertise capture support after warmup"
    );
    if let Some(view) = workspace.borrow_mut().as_mut().map(
        |owner: &mut onnx_runtime_ep_api::WorkspaceAllocation| {
            onnx_runtime_ep_api::WorkspaceView::new(DevicePtrMut(owner.as_mut_ptr()), owner.len())
        },
    ) {
        let metadata = input_views
            .iter()
            .map(|v| onnx_runtime_ep_api::TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        let out_metadata = outputs
            .iter()
            .map(|(dtype, shape)| onnx_runtime_ep_api::OutputMetadata::tensor(*dtype, shape))
            .collect::<Vec<_>>();
        let requirement = kernel
            .workspace_requirement(&metadata, &out_metadata)
            .unwrap()
            .require_ready()
            .unwrap();
        let missing = execute(&mut output_buffers, Some(None))
            .unwrap_err()
            .to_string();
        assert!(missing.contains("workspace needs"), "{missing}");
        assert!(!kernel.cuda_graph_compatible());
        // Overrides never borrow the cell; rewarm after releasing this borrow.
        let short = onnx_runtime_ep_api::WorkspaceView::new(
            view.ptr(),
            requirement.capacity.minimum() as usize - 1,
        );
        assert!(
            execute(&mut output_buffers, Some(Some(short)))
                .unwrap_err()
                .to_string()
                .contains("workspace needs")
        );
    }
    execute(&mut output_buffers, None).unwrap();
    if workspace.borrow().is_some() {
        ep.runtime()
            .begin_graph_capture(&[kernel.as_ref()])
            .unwrap();
        let missing_pin = execute(&mut output_buffers, None).unwrap_err().to_string();
        ep.runtime().abort_graph_capture().unwrap();
        assert!(
            missing_pin.contains("real workspace owner"),
            "{missing_pin}"
        );
        assert!(!kernel.cuda_graph_compatible());
        execute(&mut output_buffers, None).unwrap();
    }
    let allocation_counts = ep.runtime().allocation_counts();
    let pins = workspace
        .borrow()
        .as_ref()
        .map(|owner| {
            owner
                .device_graph_resource()
                .unwrap()
                .expect("caller workspace must carry its real owner")
        })
        .into_iter()
        .collect();
    ep.runtime()
        .begin_graph_capture_with_resources(&[kernel.as_ref()], pins)
        .unwrap();
    for _ in 0..nodes_per_graph {
        execute(&mut output_buffers, None).unwrap();
    }
    ep.runtime().end_graph_capture().unwrap();
    assert_eq!(ep.runtime().allocation_counts(), allocation_counts);
    let mut replay = Vec::new();
    for _ in 0..3 {
        if let Some(owner) = workspace.borrow_mut().as_mut() {
            unsafe {
                ep.runtime()
                    .htod(
                        &vec![0xff; owner.len()],
                        cuptr(owner.as_mut_ptr().cast_const()),
                    )
                    .unwrap();
            }
        }
        ep.runtime().replay_graph().unwrap();
        replay = download(&output_buffers);
        assert_eq!(
            replay, eager,
            "{op} must initialize shared scratch before each replay"
        );
    }
    assert_eq!(ep.runtime().allocation_counts(), allocation_counts);
    inspect(&ep);
    assert!(ep.runtime().reset_graph().unwrap());

    if let Some(workspace) = workspace.into_inner() {
        ep.deallocate_workspace(workspace).unwrap();
    }
    drop(input_views);
    drop(kernel);
    for buffer in input_buffers.drain(..) {
        ep.deallocate(buffer).unwrap();
    }
    for buffer in output_buffers {
        ep.deallocate(buffer).unwrap();
    }
    (eager, replay)
}

fn run_cpu(
    op: &str,
    opset: u64,
    inputs: &[Tensor],
    outputs: &[(DataType, Vec<usize>)],
    attrs: &[(&str, Attribute)],
) -> Vec<Vec<u8>> {
    let ep = CpuExecutionProvider::new().unwrap();
    let (graph, node_id) = graph(op, opset, inputs, outputs, attrs);
    let model = Model::new(&graph);
    let concrete_shapes = inputs
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &concrete_shapes, opset)
        .unwrap();
    let input_strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let input_views = inputs
        .iter()
        .zip(&input_strides)
        .map(|(input, strides)| {
            TensorView::new(
                DevicePtr(input.bytes.as_ptr().cast()),
                input.dtype,
                &input.shape,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let output_strides = outputs
        .iter()
        .map(|(_, shape)| {
            compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let mut output_bytes = outputs
        .iter()
        .map(|(dtype, shape)| vec![0_u8; dtype.storage_bytes(shape.iter().product())])
        .collect::<Vec<_>>();
    let mut output_views = outputs
        .iter()
        .zip(&output_strides)
        .zip(output_bytes.iter_mut())
        .map(|(((dtype, shape), strides), bytes)| {
            TensorMut::new(
                DevicePtrMut(bytes.as_mut_ptr().cast()),
                *dtype,
                shape,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    kernel.execute(&input_views, &mut output_views).unwrap();
    drop(output_views);
    output_bytes
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
        .collect()
}

fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|v| i64::from_ne_bytes(v.try_into().unwrap()))
        .collect()
}

fn f16s(bytes: &[u8]) -> Vec<f16> {
    bytes
        .chunks_exact(2)
        .map(|v| f16::from_bits(u16::from_ne_bytes(v.try_into().unwrap())))
        .collect()
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_non_final_axes_match_cpu_layout_and_are_deterministic() {
    let axis_zero = || {
        run(
            "TopK",
            10,
            &[
                tensor(
                    DataType::Float32,
                    &[3, 4],
                    &[5_f32, 1., 7., 2., 5., 4., 6., 9., 3., 4., 8., 9.],
                ),
                tensor(DataType::Int64, &[1], &[2_i64]),
            ],
            &[
                (DataType::Float32, vec![2, 4]),
                (DataType::Int64, vec![2, 4]),
            ],
            &[("axis", Attribute::Int(0))],
        )
    };
    let out = axis_zero();
    assert_eq!(f32s(&out[0]), vec![5., 4., 8., 9., 5., 4., 7., 9.]);
    assert_eq!(i64s(&out[1]), vec![0, 1, 2, 1, 1, 2, 0, 2]);
    assert_eq!(out, axis_zero());

    let middle_axis = || {
        run(
            "TopK",
            10,
            &[
                tensor(
                    DataType::Float32,
                    &[2, 3, 2],
                    &[1_f32, 9., 5., 9., 5., 2., 7., 4., 6., 8., 7., 8.],
                ),
                tensor(DataType::Int64, &[1], &[2_i64]),
            ],
            &[
                (DataType::Float32, vec![2, 2, 2]),
                (DataType::Int64, vec![2, 2, 2]),
            ],
            &[("axis", Attribute::Int(1))],
        )
    };
    let out = middle_axis();
    assert_eq!(f32s(&out[0]), vec![5., 9., 5., 9., 7., 8., 7., 8.]);
    assert_eq!(i64s(&out[1]), vec![1, 0, 2, 1, 0, 1, 2, 2]);
    assert_eq!(out, middle_axis());
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_largest_ties_k_input() {
    let out = run(
        "TopK",
        10,
        &[
            tensor(DataType::Float32, &[4], &[4_f32, 5., 5., 2.]),
            tensor(DataType::Int64, &[1], &[2_i64]),
        ],
        &[(DataType::Float32, vec![2]), (DataType::Int64, vec![2])],
        &[],
    );
    assert_eq!(f32s(&out[0]), vec![5., 5.]);
    assert_eq!(i64s(&out[1]), vec![1, 2]);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_deepseek_router_k6_of_64_is_deterministic() {
    let values = (0..64)
        .map(|expert| (expert % 11) as f32)
        .collect::<Vec<_>>();
    let out = run(
        "TopK",
        10,
        &[
            tensor(DataType::Float32, &[1, 64], &values),
            tensor(DataType::Int64, &[1], &[6_i64]),
        ],
        &[
            (DataType::Float32, vec![1, 6]),
            (DataType::Int64, vec![1, 6]),
        ],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(f32s(&out[0]), vec![10., 10., 10., 10., 10., 9.]);
    assert_eq!(i64s(&out[1]), vec![10, 21, 32, 43, 54, 9]);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_fp16_router_values_match_cpu_order() {
    let input = [4.0_f32, 7.0, 7.0, -2.0, 6.0];
    let expected_indices = vec![1, 2, 4];

    let fp16_input = input.map(f16::from_f32);
    let fp16_inputs = [
        tensor(DataType::Float16, &[1, 5], &fp16_input),
        tensor(DataType::Int64, &[1], &[3_i64]),
    ];
    let fp16_outputs = [
        (DataType::Float16, vec![1, 3]),
        (DataType::Int64, vec![1, 3]),
    ];
    let attrs = [("axis", Attribute::Int(-1))];
    let fp16_out = run("TopK", 10, &fp16_inputs, &fp16_outputs, &attrs);
    assert_eq!(
        fp16_out,
        run_cpu("TopK", 10, &fp16_inputs, &fp16_outputs, &attrs)
    );
    assert_eq!(
        f16s(&fp16_out[0]),
        vec![f16::from_f32(7.0), f16::from_f32(7.0), f16::from_f32(6.0)]
    );
    assert_eq!(i64s(&fp16_out[1]), expected_indices);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_24_bfloat16_values_and_indices() {
    let ep = common::require_cuda();
    let inputs = [
        common::float_input(
            DataType::BFloat16,
            &[6],
            &[4.5, 4.5, 0.25, -2.5, -2.5, -2.5],
        ),
        common::input(DataType::Int64, &[1], &[2_i64]),
    ];
    let outputs = [(DataType::BFloat16, vec![2]), (DataType::Int64, vec![2])];
    for (largest, expected_values, expected_indices) in
        [(1, [4.5, 4.5], [0, 1]), (0, [-2.5, -2.5], [3, 4])]
    {
        let out = common::run_cuda(
            &ep,
            "TopK",
            "",
            24,
            &inputs,
            &outputs,
            &[("largest", Attribute::Int(largest))],
        );
        assert_eq!(
            out[0],
            common::encode_floats(&expected_values, DataType::BFloat16),
            "largest={largest}"
        );
        assert_eq!(i64s(&out[1]), expected_indices, "largest={largest}");
    }
}

/// Router-scale fp16 parity: the Qwen3.6-35B-A3B (`dense_fallback` MoE) gate is a
/// 256-expert / top-8 `TopK` in fp16. Prove the CUDA kernel is byte-identical to
/// the CPU EP oracle at that exact shape (large last-dim, k=8, many ties) and that
/// the fp16 path handles a non-final axis identically to the proven f32 kernel.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_fp16_router_scale_and_non_final_axis_match_cpu() {
    // 256-expert / top-8 router on the final axis (two token rows). The `% 37`
    // pattern repeats every 37 experts, so each row has many ties, forcing the
    // ascending-index tie-break the upcast-for-compare path must reproduce.
    let (rows, width) = (2_usize, 256_usize);
    let data = (0..rows * width)
        .map(|n| f16::from_f32((n % 37) as f32 - 18.0))
        .collect::<Vec<_>>();
    let inputs = [
        tensor(DataType::Float16, &[rows, width], &data),
        tensor(DataType::Int64, &[1], &[8_i64]),
    ];
    let outputs = [
        (DataType::Float16, vec![rows, 8]),
        (DataType::Int64, vec![rows, 8]),
    ];
    let attrs = [("axis", Attribute::Int(-1))];
    let router = run("TopK", 10, &inputs, &outputs, &attrs);
    assert_eq!(
        router,
        run_cpu("TopK", 10, &inputs, &outputs, &attrs),
        "256-expert fp16 router GPU/CPU byte parity"
    );
    // Each token's 8 selected experts must be distinct and in range.
    let indices = i64s(&router[1]);
    assert_eq!(indices.len(), rows * 8);
    for row in indices.chunks(8) {
        for (a, &idx) in row.iter().enumerate() {
            assert!((0..256).contains(&idx), "index {idx} out of range");
            for &other in &row[a + 1..] {
                assert_ne!(idx, other, "router selected a duplicate expert");
            }
        }
    }

    // Non-final axis (axis 0): oracle the fp16 kernel against the proven f32 GPU
    // path on identical, exactly-representable integer inputs. (The CPU EP writes
    // non-final-axis TopK in push order while the CUDA kernel and ONNX use the
    // k-major layout asserted by `topk_non_final_axes_*`; that divergence is
    // pre-existing and independent of dtype, so f32 GPU is the layout oracle here.)
    let axis0 = [("axis", Attribute::Int(0))];
    let f32_data = (0..20).map(|n| (n % 37) as f32 - 18.0).collect::<Vec<_>>();
    let f16_data = f32_data
        .iter()
        .map(|&v| f16::from_f32(v))
        .collect::<Vec<_>>();
    let f32_out = run(
        "TopK",
        10,
        &[
            tensor(DataType::Float32, &[5, 4], &f32_data),
            tensor(DataType::Int64, &[1], &[2_i64]),
        ],
        &[
            (DataType::Float32, vec![2, 4]),
            (DataType::Int64, vec![2, 4]),
        ],
        &axis0,
    );
    let f16_out = run(
        "TopK",
        10,
        &[
            tensor(DataType::Float16, &[5, 4], &f16_data),
            tensor(DataType::Int64, &[1], &[2_i64]),
        ],
        &[
            (DataType::Float16, vec![2, 4]),
            (DataType::Int64, vec![2, 4]),
        ],
        &axis0,
    );
    assert_eq!(
        i64s(&f16_out[1]),
        i64s(&f32_out[1]),
        "fp16 non-final-axis indices match the f32 kernel"
    );
    assert_eq!(
        f16s(&f16_out[0])
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<_>>(),
        f32s(&f32_out[0]),
        "fp16 non-final-axis values match the f32 kernel"
    );
}

/// Regression guard for the block-per-slice decode `TopK` path. At decode a MoE
/// router `TopK` has `slices == 1` (one token row), which the one-thread-per-slice
/// kernel runs entirely on a single thread. The launcher now dispatches those
/// under-saturated shapes to the block-parallel `topk_block_*` kernel. That path
/// must stay byte-identical to the CPU oracle — top-k selection is exact and the
/// tree reduction preserves the same `before` total order with a lower-index
/// tie-break. This locks a tie-dense f32/fp16/bf16 router shape so a future
/// reduction-order or dispatch change cannot silently flip a selected expert.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_block_decode_path_is_byte_identical_to_cpu_oracle() {
    // A single 320-expert row (slices == 1 -> the block path) with a `% 13`
    // repeat so every retained value is a many-way tie: the winners are forced
    // to be the lowest-index members of each tied group, exactly as the serial
    // kernel and the CPU oracle resolve them.
    let width = 320_usize;
    let k = 8_i64;
    let f32_data = (0..width)
        .map(|n| (n % 13) as f32 - 6.0)
        .collect::<Vec<_>>();
    let attrs = [("axis", Attribute::Int(-1))];
    let f32_inputs = [
        tensor(DataType::Float32, &[1, width], &f32_data),
        tensor(DataType::Int64, &[1], &[k]),
    ];
    let f32_outputs = [
        (DataType::Float32, vec![1, k as usize]),
        (DataType::Int64, vec![1, k as usize]),
    ];
    let gpu = run("TopK", 10, &f32_inputs, &f32_outputs, &attrs);
    assert_eq!(
        gpu,
        run_cpu("TopK", 10, &f32_inputs, &f32_outputs, &attrs),
        "f32 block-path decode TopK must be byte-identical to the CPU oracle"
    );
    // The eight winners are the lowest indices carrying the max value (6).
    assert_eq!(i64s(&gpu[1]), vec![12, 25, 38, 51, 64, 77, 90, 103]);
    assert_eq!(f32s(&gpu[0]), vec![6.0; k as usize]);

    // Same shape in fp16 and bf16: the upcast-for-compare block path stays
    // byte-identical to the CPU oracle at the decode shape as well.
    let f16_data = f32_data
        .iter()
        .map(|&v| f16::from_f32(v))
        .collect::<Vec<_>>();
    let f16_inputs = [
        tensor(DataType::Float16, &[1, width], &f16_data),
        tensor(DataType::Int64, &[1], &[k]),
    ];
    let f16_outputs = [
        (DataType::Float16, vec![1, k as usize]),
        (DataType::Int64, vec![1, k as usize]),
    ];
    assert_eq!(
        run("TopK", 10, &f16_inputs, &f16_outputs, &attrs),
        run_cpu("TopK", 10, &f16_inputs, &f16_outputs, &attrs),
        "fp16 block-path decode TopK must be byte-identical to the CPU oracle"
    );

    let bf16_data = f32_data
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect::<Vec<_>>();
    let bf16_inputs = [
        tensor(DataType::BFloat16, &[1, width], &bf16_data),
        tensor(DataType::Int64, &[1], &[k]),
    ];
    let bf16_outputs = [
        (DataType::BFloat16, vec![1, k as usize]),
        (DataType::Int64, vec![1, k as usize]),
    ];
    assert_eq!(
        run("TopK", 24, &bf16_inputs, &bf16_outputs, &attrs),
        run_cpu("TopK", 24, &bf16_inputs, &bf16_outputs, &attrs),
        "bf16 block-path decode TopK must be byte-identical to the CPU oracle"
    );
}

/// Regression guard for the Qwen3.6-35B-A3B unblock: the model's 40 MoE router
/// gates are fp16 `TopK`. Before fp16 support the CUDA claim gate rejected them
/// with `input 0 ('X') dtype Float16 unsupported; expected Float32`, forcing a
/// whole-session CPU fallback. The EP must now CLAIM fp16 TopK (and still claim
/// f32, so no dtype is regressed).
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn native_topk_admission_and_cuda_claims() {
    let ep = CudaExecutionProvider::new_default().expect("CUDA runtime must be available");
    let admit = |opset, dtype: DataType| {
        let (graph, node_id) = graph(
            "TopK",
            opset,
            &[
                Tensor {
                    dtype,
                    shape: vec![1, 256],
                    bytes: vec![0; dtype.storage_bytes(256)],
                },
                tensor(DataType::Int64, &[1], &[8_i64]),
            ],
            &[(dtype, vec![1, 8]), (DataType::Int64, vec![1, 8])],
            &[("axis", Attribute::Int(-1))],
        );
        onnx_runtime_loader::validate_model(&graph)?;
        let shapes = [static_shape([1_usize, 256]), static_shape([1_usize])];
        let claim = ep.supports_op(
            graph.node(node_id),
            opset,
            &shapes,
            &[dtype, DataType::Int64],
            &[],
        );
        assert!(
            claim.is_supported(),
            "opset={opset}, {dtype:?}: {:?}",
            claim.reason()
        );
        Ok::<(), onnx_runtime_loader::LoaderError>(())
    };
    for opset in [10, 23] {
        let reason = admit(opset, DataType::BFloat16).unwrap_err().to_string();
        assert!(
            reason.contains("BFloat16") && reason.contains("opset 24"),
            "{reason}"
        );
        for dtype in [DataType::Float16, DataType::Float32] {
            admit(opset, dtype).unwrap();
        }
    }
    admit(24, DataType::BFloat16).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn warmed_moe_routing_ops_capture_without_allocations() {
    let router = (0..64)
        .map(|expert| (expert % 11) as f32)
        .collect::<Vec<_>>();
    let (eager, replay) = run_warmed_capture(
        "TopK",
        10,
        &[
            tensor(DataType::Float32, &[1, 64], &router),
            tensor(DataType::Int64, &[1], &[6_i64]),
        ],
        &[
            (DataType::Float32, vec![1, 6]),
            (DataType::Int64, vec![1, 6]),
        ],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(replay, eager);

    let (eager, replay) = run_warmed_capture(
        "GatherElements",
        13,
        &[
            tensor(DataType::Float32, &[1, 64], &router),
            tensor(DataType::Int64, &[1, 6], &[63_i64, 0, 17, 31, 42, -1]),
        ],
        &[(DataType::Float32, vec![1, 6])],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(replay, eager);

    let (eager, replay) = run_warmed_capture(
        "Softmax",
        13,
        &[tensor(DataType::Float32, &[1, 64], &router)],
        &[(DataType::Float32, vec![1, 64])],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(replay, eager);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_smallest_and_sorted_false_match_cpu_order() {
    let out = run(
        "TopK",
        11,
        &[
            tensor(DataType::Float32, &[5], &[3_f32, 1., 1., 4., 2.]),
            tensor(DataType::Int64, &[1], &[3_i64]),
        ],
        &[(DataType::Float32, vec![3]), (DataType::Int64, vec![3])],
        &[
            ("largest", Attribute::Int(0)),
            ("sorted", Attribute::Int(0)),
        ],
    );
    assert_eq!(f32s(&out[0]), vec![1., 1., 2.]);
    assert_eq!(i64s(&out[1]), vec![1, 2, 4]);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn topk_float64_and_integer_dtypes_match_cpu_serial_and_block_paths() {
    fn check<T: Copy>(dtype: DataType, serial: &[T], block: &[T]) {
        let k_s = 3_i64;
        let k_b = 8_i64;
        for largest in [1_i64, 0_i64] {
            let attrs = [
                ("axis", Attribute::Int(-1)),
                ("largest", Attribute::Int(largest)),
            ];
            let cols = serial.len() / 2;
            let serial_rows = 256usize;
            let tiled: Vec<T> = (0..serial_rows)
                .flat_map(|r| {
                    let row = if r % 2 == 0 {
                        &serial[..cols]
                    } else {
                        &serial[cols..]
                    };
                    row.iter().copied()
                })
                .collect();
            let s_in = [
                tensor(dtype, &[serial_rows, cols], &tiled),
                tensor(DataType::Int64, &[1], &[k_s]),
            ];
            let s_out = [
                (dtype, vec![serial_rows, k_s as usize]),
                (DataType::Int64, vec![serial_rows, k_s as usize]),
            ];
            assert_eq!(
                run("TopK", 24, &s_in, &s_out, &attrs),
                run_cpu("TopK", 24, &s_in, &s_out, &attrs),
                "serial TopK {dtype:?} largest={largest}"
            );
            let b_in = [
                tensor(dtype, &[1, block.len()], block),
                tensor(DataType::Int64, &[1], &[k_b]),
            ];
            let b_out = [
                (dtype, vec![1, k_b as usize]),
                (DataType::Int64, vec![1, k_b as usize]),
            ];
            assert_eq!(
                run("TopK", 24, &b_in, &b_out, &attrs),
                run_cpu("TopK", 24, &b_in, &b_out, &attrs),
                "block TopK {dtype:?} largest={largest}"
            );
        }
    }
    // Signed zero tie-break: -0.0 == +0.0, so lower index (0) must win for both largest=1 and 0
    // on both Float64 and Float32, and negative NaN must order identically to CPU.
    for largest in [0i64, 1] {
        let attrs = [
            ("axis", Attribute::Int(-1)),
            ("largest", Attribute::Int(largest)),
        ];
        let z_in = [
            tensor(DataType::Float64, &[1, 2], &[-0.0_f64, 0.0_f64]),
            tensor(DataType::Int64, &[1], &[1i64]),
        ];
        let z_out = [
            (DataType::Float64, vec![1, 1]),
            (DataType::Int64, vec![1, 1]),
        ];
        let out = run("TopK", 24, &z_in, &z_out, &attrs);
        let idx = i64::from_ne_bytes(out[1][..8].try_into().unwrap());
        assert_eq!(
            idx, 0,
            "signed zero tie-break must pick lower index 0 for f64 (largest={largest})"
        );
        assert_eq!(out, run_cpu("TopK", 24, &z_in, &z_out, &attrs));

        let z_f32_in = [
            tensor(DataType::Float32, &[1, 3], &[-0.0_f32, 0.0_f32, -f32::NAN]),
            tensor(DataType::Int64, &[1], &[2i64]),
        ];
        let z_f32_out = [
            (DataType::Float32, vec![1, 2]),
            (DataType::Int64, vec![1, 2]),
        ];
        let out_f32 = run("TopK", 24, &z_f32_in, &z_f32_out, &attrs);
        let expected_f32 = run_cpu("TopK", 24, &z_f32_in, &z_f32_out, &attrs);
        assert_eq!(
            out_f32[1], expected_f32[1],
            "f32 signed zero / -NaN indices must match CPU (largest={largest})"
        );
    }
    let f64_s = [
        1.5_f64,
        -0.0,
        0.0,
        f64::NAN,
        1.5,
        -2.5,
        4.0,
        -4.0,
        0.5,
        4.0,
        -0.0,
        2.0,
    ];
    let f64_b: Vec<f64> = (0..300)
        .map(|i| {
            if i == 77 {
                f64::NAN
            } else {
                ((i % 19) as f64) - 9.0
            }
        })
        .collect();
    check(DataType::Float64, &f64_s, &f64_b);

    let i8_s: Vec<i8> = vec![-128, 127, 5, 5, -1, 0, 127, -128, 3, 3, 1, -2];
    let i8_b: Vec<i8> = (0..300).map(|i| ((i % 23) as i8) - 11).collect();
    check(DataType::Int8, &i8_s, &i8_b);

    let i16_s: Vec<i16> = vec![-32000, 32000, 7, 7, -1, 0, 500, -500, 500, 2, -2, 1];
    let i16_b: Vec<i16> = (0..300).map(|i| ((i % 29) as i16) * 100 - 1400).collect();
    check(DataType::Int16, &i16_s, &i16_b);

    let i32_s: Vec<i32> = vec![i32::MIN, i32::MAX, 9, 9, -5, 0, 100, -100, 100, 3, 3, 1];
    let i32_b: Vec<i32> = (0..300).map(|i| (i % 17) * 1000 - 8000).collect();
    check(DataType::Int32, &i32_s, &i32_b);

    let i64_s: Vec<i64> = vec![i64::MIN, i64::MAX, 11, 11, -7, 0, 42, -42, 42, 8, 8, 1];
    let i64_b: Vec<i64> = (0..300)
        .map(|i| ((i % 13) as i64) * 100_000 - 600_000)
        .collect();
    check(DataType::Int64, &i64_s, &i64_b);

    let u8_s: Vec<u8> = vec![0, 255, 5, 5, 1, 200, 255, 0, 3, 3, 10, 2];
    let u8_b: Vec<u8> = (0..300).map(|i| (i % 31) as u8 * 7).collect();
    check(DataType::Uint8, &u8_s, &u8_b);

    let u16_s: Vec<u16> = vec![0, u16::MAX, 7, 7, 1, 500, 500, 0, 9, 9, 3, 2];
    let u16_b: Vec<u16> = (0..300).map(|i| (i % 23) as u16 * 1000).collect();
    check(DataType::Uint16, &u16_s, &u16_b);

    let u32_s: Vec<u32> = vec![0, u32::MAX, 9, 9, 1, 500, 500, 0, 9, 9, 3, 2];
    let u32_b: Vec<u32> = (0..300).map(|i| (i % 19) as u32 * 10_000).collect();
    check(DataType::Uint32, &u32_s, &u32_b);

    let u64_s: Vec<u64> = vec![0, u64::MAX, 11, 11, 1, 500, 500, 0, 11, 11, 3, 2];
    let u64_b: Vec<u64> = (0..300).map(|i| (i % 17) as u64 * 1_000_000).collect();
    check(DataType::Uint64, &u64_s, &u64_b);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn gather_elements_negative_axis_and_indices() {
    let out = run(
        "GatherElements",
        11,
        &[
            tensor(DataType::Float32, &[2, 3], &[1_f32, 2., 3., 4., 5., 6.]),
            tensor(DataType::Int64, &[2, 2], &[2_i64, 0, -1, 1]),
        ],
        &[(DataType::Float32, vec![2, 2])],
        &[("axis", Attribute::Int(-1))],
    );
    assert_eq!(f32s(&out[0]), vec![3., 1., 6., 5.]);
}

fn legacy_scatter_elements_opset(reduction: &str) -> u64 {
    match reduction {
        "none" => 11,
        "max" | "min" => 18,
        _ => 16,
    }
}

fn scatter(reduction: &str) -> Vec<f32> {
    let attrs = if reduction == "none" {
        vec![("axis", Attribute::Int(-1))]
    } else {
        vec![
            ("axis", Attribute::Int(-1)),
            ("reduction", Attribute::String(reduction.into())),
        ]
    };
    let out = run(
        "ScatterElements",
        legacy_scatter_elements_opset(reduction),
        &[
            tensor(DataType::Float32, &[3], &[10_f32, 20., 30.]),
            tensor(DataType::Int64, &[3], &[1_i64, 1, -3]),
            tensor(DataType::Float32, &[3], &[2_f32, 3., 4.]),
        ],
        &[(DataType::Float32, vec![3])],
        &attrs,
    );
    f32s(&out[0])
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn scatter_elements_all_reductions_are_ordered_and_deterministic() {
    assert_eq!(scatter("none"), vec![4., 3., 30.]);
    assert_eq!(scatter("add"), vec![14., 25., 30.]);
    assert_eq!(scatter("mul"), vec![40., 120., 30.]);
    assert_eq!(scatter("max"), vec![10., 20., 30.]);
    assert_eq!(scatter("min"), vec![4., 2., 30.]);
}

#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
#[test]
fn scatter_opset29_mean_includes_original_and_preserves_untouched_values() {
    let attrs = [("reduction", Attribute::String(b"mean".to_vec()))];
    let outputs = [(DataType::Float32, vec![2, 2])];
    let inputs = [
        tensor(DataType::Float32, &[2, 2], &[1_f32, 2., -0., 4.]),
        tensor(DataType::Int32, &[2, 1], &[0_i32, -2]),
        tensor(DataType::Float32, &[2, 2], &[3_f32, 4., 5., 6.]),
    ];
    let expected = vec![raw(&[3_f32, 4., -0., 4.])];
    let (eager, replay) = run_warmed_capture("ScatterND", 29, &inputs, &outputs, &attrs);
    assert_eq!(eager, expected);
    assert_eq!(replay, expected);
    assert_eq!(
        run_cpu("ScatterND", 29, &inputs, &outputs, &attrs),
        expected
    );

    let inputs = [
        tensor(DataType::Float32, &[1, 4], &[1_f32, 2., 3., 4.]),
        tensor(DataType::Int32, &[1, 6], &[0_i32, 1, 0, 1, -2, 1]),
        tensor(DataType::Float32, &[1, 6], &[1_f32, 2., 3., 4., 5., 6.]),
    ];
    let outputs = [(DataType::Float32, vec![1, 4])];
    let attrs = [
        ("axis", Attribute::Int(-1)),
        ("reduction", Attribute::String(b"mean".to_vec())),
    ];
    let expected = vec![raw(&[5_f32 / 3., 3.5, 4., 4.])];
    let (eager, replay) = run_warmed_capture("ScatterElements", 29, &inputs, &outputs, &attrs);
    assert_eq!(eager, expected);
    assert_eq!(replay, expected);
    assert_eq!(
        run_cpu("ScatterElements", 29, &inputs, &outputs, &attrs),
        expected
    );
}

#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
#[test]
fn scatter_opset29_integer_mean_is_exact_and_truncates_toward_zero() {
    let attrs = [("reduction", Attribute::String(b"mean".to_vec()))];
    let outputs = [(DataType::Int64, vec![4])];
    let data = [-2_i64, i64::MAX, i64::MIN, 8];
    let updates = [
        -3_i64,
        -3,
        i64::MAX,
        i64::MAX - 2,
        i64::MIN,
        i64::MIN + 2,
        i64::MIN,
        i64::MAX,
    ];
    let expected = vec![raw(&[-2_i64, i64::MAX - 1, i64::MIN + 1, 2])];
    for (op, shape) in [("ScatterElements", &[8][..]), ("ScatterND", &[8, 1][..])] {
        let inputs = [
            tensor(DataType::Int64, &[4], &data),
            tensor(DataType::Int64, shape, &[0_i64, -4, 1, 1, 2, 2, 3, 3]),
            tensor(DataType::Int64, &[8], &updates),
        ];
        assert_eq!(run(op, 29, &inputs, &outputs, &attrs), expected);
        assert_eq!(run_cpu(op, 29, &inputs, &outputs, &attrs), expected);
    }
}

#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
#[test]
fn scatter_opset29_int32_nd_add_and_empty_tuple_mean() {
    let outputs = [(DataType::Float32, vec![2, 2])];
    let inputs = [
        tensor(DataType::Float32, &[2, 2], &[1_f32, 2., 3., 4.]),
        tensor(DataType::Int32, &[2, 1], &[0_i32, -2]),
        tensor(DataType::Float32, &[2, 2], &[3_f32, 4., 5., 6.]),
    ];
    let add = [("reduction", Attribute::String(b"add".to_vec()))];
    let expected = vec![raw(&[9_f32, 12., 3., 4.])];
    assert_eq!(run("ScatterND", 29, &inputs, &outputs, &add), expected);
    let mean = [("reduction", Attribute::String(b"mean".to_vec()))];
    let inputs = [
        tensor(DataType::Float32, &[2, 2], &[1_f32, 2., 3., 4.]),
        tensor::<i32>(DataType::Int32, &[2, 0], &[]),
        tensor(
            DataType::Float32,
            &[2, 2, 2],
            &[3_f32, 4., 5., 6., 5., 6., 7., 8.],
        ),
    ];
    let expected = vec![raw(&[3_f32, 4., 5., 6.])];
    assert_eq!(run("ScatterND", 29, &inputs, &outputs, &mean), expected);
    assert_eq!(run_cpu("ScatterND", 29, &inputs, &outputs, &mean), expected);
    let (eager, replay) = run_warmed_capture("ScatterND", 29, &inputs, &outputs, &mean);
    assert_eq!(eager, expected);
    assert_eq!(replay, expected);

    let empty_slice = [
        tensor::<f32>(DataType::Float32, &[2, 0], &[]),
        tensor(DataType::Int32, &[1, 1], &[-1_i32]),
        tensor::<f32>(DataType::Float32, &[1, 0], &[]),
    ];
    let (eager, replay) = run_warmed_capture(
        "ScatterND",
        29,
        &empty_slice,
        &[(DataType::Float32, vec![2, 0])],
        &mean,
    );
    assert_eq!(eager, vec![Vec::<u8>::new()]);
    assert_eq!(replay, eager);
}

#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
#[test]
fn scatter_mean_zero_workspace_preserves_copy_and_invalid_empty_slice_checks() {
    let attrs = [("reduction", Attribute::String(b"mean".to_vec()))];
    let original = [0x7fc01234_u32, 0x80000000, 0x3f800000];
    let inputs = [
        tensor(DataType::Float32, &[3], &original),
        tensor::<i32>(DataType::Int32, &[0], &[]),
        tensor::<f32>(DataType::Float32, &[0], &[]),
    ];
    let (eager, replay) = run_warmed_capture(
        "ScatterElements",
        29,
        &inputs,
        &[(DataType::Float32, vec![3])],
        &attrs,
    );
    assert_eq!(
        eager,
        vec![raw(&original)],
        "empty updates must preserve original bits, including NaN and signed zero"
    );
    assert_eq!(replay, eager);
    let ep = CudaExecutionProvider::new_default().expect("CUDA runtime must be available");
    let invalid_empty_slice = [
        common::input::<f32>(DataType::Float32, &[2, 0], &[]),
        common::input(DataType::Int32, &[1, 1], &[-3_i32]),
        common::input::<f32>(DataType::Float32, &[1, 0], &[]),
    ];
    let error = common::try_run_cuda(
        &ep,
        "ScatterND",
        "",
        29,
        &invalid_empty_slice,
        &[(DataType::Float32, vec![2, 0])],
        &attrs,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("index -3 out of range"), "{error}");
}

#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
#[test]
fn scatter_opset29_half_mean_rounds_directly() {
    let inputs = [
        tensor(DataType::Float16, &[1], &[f16::from_f32(228.125)]),
        tensor(DataType::Int32, &[2], &[0_i32, -1]),
        tensor(
            DataType::Float16,
            &[2],
            &[f16::from_f32(847.), f16::from_bits(0x8234)],
        ),
    ];
    let attrs = [("reduction", Attribute::String(b"mean".to_vec()))];
    let outputs = [(DataType::Float16, vec![1])];
    let expected = vec![raw(&[0x5d99_u16])];
    assert_eq!(
        run("ScatterElements", 29, &inputs, &outputs, &attrs),
        expected
    );
    assert_eq!(
        run_cpu("ScatterElements", 29, &inputs, &outputs, &attrs),
        expected
    );
}

#[cfg_attr(not(feature = "gpu-tests"), ignore = "requires a CUDA device")]
#[test]
fn scatter_opset29_claims_admit_mean_and_new_nd_index_type_only_since_29() {
    let cpu = CpuExecutionProvider::new().unwrap();
    let cuda = CudaExecutionProvider::new_default().unwrap();
    for op in ["ScatterND", "ScatterElements", "GatherND"] {
        let is_gather = op == "GatherND";
        let data = || tensor(DataType::Float32, &[2, 2], &[1_f32, 2., 3., 4.]);
        let indices = if op == "ScatterElements" {
            tensor(DataType::Int32, &[2, 2], &[0_i32, 0, 1, 1])
        } else {
            tensor(DataType::Int32, &[2, 1], &[0_i32, -1])
        };
        let mut inputs = vec![data(), indices];
        let mut attrs = Vec::new();
        if !is_gather {
            inputs.push(data());
            attrs.push(("reduction", Attribute::String(b"mean".to_vec())));
        }
        let outputs = [(DataType::Float32, vec![2, 2])];
        let (graph, id) = graph(op, 29, &inputs, &outputs, &attrs);
        let shapes = inputs
            .iter()
            .map(|t| static_shape(t.shape.iter().copied()))
            .collect::<Vec<_>>();
        let dtypes = inputs.iter().map(|t| t.dtype).collect::<Vec<_>>();
        for ep in [&cpu as &dyn ExecutionProvider, &cuda] {
            let node = graph.node(id);
            assert!(matches!(
                ep.supports_op(node, 29, &shapes, &dtypes, &[]),
                KernelMatch::Supported { .. }
            ));
            let decline = ep.supports_op(node, 28, &shapes, &dtypes, &[]);
            assert!(
                matches!(decline, KernelMatch::Unsupported { reason } if reason.contains("opset 29"))
            );
        }
    }
}

#[test]
#[ignore = "CUDA event probe; run on an idle device under the benchmark lock"]
fn scatter_opset29_mean_gpu_timing() {
    use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;

    for (op, rows, width) in [
        ("ScatterND", 16, 64),
        ("ScatterND", 16_384, 64),
        ("ScatterElements", 16, 64),
        ("ScatterElements", 16_384, 64),
        ("ScatterND", 16, 64),
    ] {
        // Two updates to each destination in the first half, leaving the
        // second half untouched. Both operators run the same amount of work.
        let n = rows * width;
        let shape = [rows, width];
        let (index_shape, index_values) = if op == "ScatterND" {
            (
                vec![rows, 1],
                (0..rows).map(|i| (i / 2) as i32).collect::<Vec<_>>(),
            )
        } else {
            (
                shape.to_vec(),
                (0..n).map(|i| ((i % width) / 2) as i32).collect(),
            )
        };
        let inputs = [
            tensor(DataType::Float32, &shape, &vec![1_f32; n]),
            tensor(DataType::Int32, &index_shape, &index_values),
            tensor(DataType::Float32, &shape, &vec![4_f32; n]),
        ];
        let mut attrs = vec![("reduction", Attribute::String(b"mean".to_vec()))];
        if op == "ScatterElements" {
            attrs.push(("axis", Attribute::Int(-1)));
        }
        let outputs = [(DataType::Float32, shape.to_vec())];
        const NODES: usize = 32;
        let (_, actual) = with_warmed_capture(op, 29, &inputs, &outputs, &attrs, NODES, |ep| {
            let runtime = ep.runtime();
            let stream = runtime.stream();
            let start = stream.context().new_event(Some(CU_EVENT_DEFAULT)).unwrap();
            let end = stream.context().new_event(Some(CU_EVENT_DEFAULT)).unwrap();
            // Batch graph replays between device events; no upload, download,
            // JIT, allocation or CPU index validation in the measured interval.
            const REPLAYS: usize = 32;
            let time = || {
                start.record(stream).unwrap();
                for _ in 0..REPLAYS {
                    runtime.replay_graph().unwrap();
                }
                end.record(stream).unwrap();
                f64::from(start.elapsed_ms(&end).unwrap()) * 1_000.0 / (NODES * REPLAYS) as f64
            };
            let ramp = std::time::Instant::now();
            while ramp.elapsed().as_secs() < 8 {
                std::hint::black_box(time());
            }
            let mut samples = (0..7).map(|_| time()).collect::<Vec<_>>();
            samples.sort_by(f64::total_cmp);
            println!("{op} {rows}x{width} f32 mean graph us: {samples:.3?}");
        });
        let want = (0..n)
            .map(|i| {
                let touched = if op == "ScatterND" {
                    i / width < rows / 2
                } else {
                    i % width < width / 2
                };
                if touched { 3_f32 } else { 1_f32 }
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, vec![raw(&want)]);
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn scatter_elements_fp16_data_matches_cpu_oracle() {
    let data = [
        f16::from_f32(10.0),
        f16::from_f32(20.0),
        f16::from_f32(30.0),
    ];
    let updates = [f16::from_f32(2.0), f16::from_f32(3.0), f16::from_f32(4.0)];
    for reduction in ["none", "add", "mul", "max", "min"] {
        let attrs = if reduction == "none" {
            vec![("axis", Attribute::Int(-1))]
        } else {
            vec![
                ("axis", Attribute::Int(-1)),
                ("reduction", Attribute::String(reduction.into())),
            ]
        };
        let opset = legacy_scatter_elements_opset(reduction);
        let gpu = run(
            "ScatterElements",
            opset,
            &[
                tensor(DataType::Float16, &[3], &data),
                tensor(DataType::Int64, &[3], &[1_i64, 1, -3]),
                tensor(DataType::Float16, &[3], &updates),
            ],
            &[(DataType::Float16, vec![3])],
            &attrs,
        );
        let cpu = run_cpu(
            "ScatterElements",
            opset,
            &[
                tensor(DataType::Float16, &[3], &data),
                tensor(DataType::Int64, &[3], &[1_i64, 1, -3]),
                tensor(DataType::Float16, &[3], &updates),
            ],
            &[(DataType::Float16, vec![3])],
            &attrs,
        );
        assert_eq!(gpu, cpu, "fp16 reduction={reduction}");
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn scatter_elements_int32_indices_match_cpu_oracle() {
    for reduction in ["none", "add", "mul", "max", "min"] {
        let attrs = if reduction == "none" {
            vec![("axis", Attribute::Int(-1))]
        } else {
            vec![
                ("axis", Attribute::Int(-1)),
                ("reduction", Attribute::String(reduction.into())),
            ]
        };
        let opset = legacy_scatter_elements_opset(reduction);
        let gpu = run(
            "ScatterElements",
            opset,
            &[
                tensor(DataType::Float32, &[3], &[10_f32, 20.0, 30.0]),
                tensor(DataType::Int32, &[3], &[1_i32, 1, -3]),
                tensor(DataType::Float32, &[3], &[2_f32, 3.0, 4.0]),
            ],
            &[(DataType::Float32, vec![3])],
            &attrs,
        );
        let cpu = run_cpu(
            "ScatterElements",
            opset,
            &[
                tensor(DataType::Float32, &[3], &[10_f32, 20.0, 30.0]),
                tensor(DataType::Int64, &[3], &[1_i64, 1, -3]),
                tensor(DataType::Float32, &[3], &[2_f32, 3.0, 4.0]),
            ],
            &[(DataType::Float32, vec![3])],
            &attrs,
        );
        assert_eq!(gpu, cpu, "int32 indices reduction={reduction}");
    }
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn scatter_elements_bf16_data_and_int32_indices_match_cpu_oracle() {
    let data = [
        bf16::from_f32(10.0),
        bf16::from_f32(20.0),
        bf16::from_f32(30.0),
    ];
    let updates = [
        bf16::from_f32(2.0),
        bf16::from_f32(3.0),
        bf16::from_f32(4.0),
    ];
    let attrs = [
        ("axis", Attribute::Int(-1)),
        ("reduction", Attribute::String(b"add".to_vec())),
    ];
    let gpu = run(
        "ScatterElements",
        16,
        &[
            tensor(DataType::BFloat16, &[3], &data),
            tensor(DataType::Int32, &[3], &[1_i32, 1, -3]),
            tensor(DataType::BFloat16, &[3], &updates),
        ],
        &[(DataType::BFloat16, vec![3])],
        &attrs,
    );
    let cpu = run_cpu(
        "ScatterElements",
        16,
        &[
            tensor(DataType::BFloat16, &[3], &data),
            tensor(DataType::Int64, &[3], &[1_i64, 1, -3]),
            tensor(DataType::BFloat16, &[3], &updates),
        ],
        &[(DataType::BFloat16, vec![3])],
        &attrs,
    );
    assert_eq!(gpu, cpu);
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn scatter_elements_warmed_fp16_int32_path_is_capture_safe() {
    let ep = CudaExecutionProvider::new_default().expect("CUDA runtime must be available");
    let data = [
        f16::from_f32(10.0),
        f16::from_f32(20.0),
        f16::from_f32(30.0),
    ];
    let indices = [1_i32, 1, -3];
    let updates = [f16::from_f32(2.0), f16::from_f32(3.0), f16::from_f32(4.0)];
    let inputs = [
        tensor(DataType::Float16, &[3], &data),
        tensor(DataType::Int32, &[3], &indices),
        tensor(DataType::Float16, &[3], &updates),
    ];
    let outputs = [(DataType::Float16, vec![3])];
    let attrs = [
        ("axis", Attribute::Int(-1)),
        ("reduction", Attribute::String(b"add".to_vec())),
    ];
    let (graph, node_id) = graph("ScatterElements", 16, &inputs, &outputs, &attrs);
    let model = Model::new(&graph);
    let shapes = inputs
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let kernel = ep
        .get_kernel(model.graph.node(node_id), &shapes, 16)
        .unwrap();
    let mut input_buffers = inputs
        .iter()
        .map(|input| {
            let buffer = ep.allocate(input.bytes.len(), 256).unwrap();
            unsafe {
                ep.runtime()
                    .htod(&input.bytes, cuptr(buffer.as_ptr()))
                    .unwrap()
            };
            buffer
        })
        .collect::<Vec<_>>();
    let input_strides = inputs
        .iter()
        .map(|input| {
            compute_contiguous_strides(&input.shape)
                .expect("fixture shape has representable contiguous strides")
        })
        .collect::<Vec<_>>();
    let input_views = inputs
        .iter()
        .zip(&input_buffers)
        .zip(&input_strides)
        .map(|((input, buffer), strides)| {
            TensorView::new(
                DevicePtr(buffer.as_ptr()),
                input.dtype,
                &input.shape,
                strides,
                ep.device_id(),
            )
        })
        .collect::<Vec<_>>();
    let mut output = ep.allocate(3 * std::mem::size_of::<f16>(), 256).unwrap();
    let output_strides = compute_contiguous_strides(&[3])
        .expect("fixture shape has representable contiguous strides");
    let execute = |output: &mut DeviceBuffer| {
        let output_view = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr()),
            DataType::Float16,
            &[3],
            &output_strides,
            ep.device_id(),
        );
        kernel.execute(&input_views, &mut [output_view]).unwrap();
    };

    execute(&mut output);
    let mut eager = vec![0_u8; 3 * std::mem::size_of::<f16>()];
    unsafe {
        ep.runtime()
            .dtoh(&mut eager, cuptr(output.as_ptr()))
            .unwrap()
    };
    assert!(kernel.cuda_graph_compatible());
    let allocation_counts = ep.runtime().allocation_counts();

    ep.runtime()
        .begin_graph_capture(&[kernel.as_ref()])
        .unwrap();
    execute(&mut output);
    ep.runtime().end_graph_capture().unwrap();
    ep.runtime().replay_graph().unwrap();
    let mut replay = vec![0_u8; eager.len()];
    unsafe {
        ep.runtime()
            .dtoh(&mut replay, cuptr(output.as_ptr()))
            .unwrap()
    };
    assert_eq!(replay, eager);
    assert_eq!(ep.runtime().allocation_counts(), allocation_counts);

    let invalid = [-4_i32, 1, -3];
    unsafe {
        ep.runtime()
            .htod(
                raw(&invalid).as_slice(),
                cuptr(input_buffers[1].as_mut_ptr()),
            )
            .unwrap()
    };
    ep.runtime().replay_graph().unwrap();
    assert_ne!(
        ep.runtime().check_capture_error().unwrap() & SCATTER_CAPTURE_ERROR_INDEX,
        0
    );
    assert!(ep.runtime().reset_graph().unwrap());

    drop(input_views);
    drop(kernel);
    for buffer in input_buffers {
        ep.deallocate(buffer).unwrap();
    }
    ep.deallocate(output).unwrap();
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn cumsum_exclusive_reverse_matrix_with_negative_axis() {
    let expected = [
        ((0, 0), vec![1., 3., 6., 4., 9., 15.]),
        ((1, 0), vec![0., 1., 3., 0., 4., 9.]),
        ((0, 1), vec![6., 5., 3., 15., 11., 6.]),
        ((1, 1), vec![5., 3., 0., 11., 6., 0.]),
    ];
    for ((exclusive, reverse), expected) in expected {
        let out = run(
            "CumSum",
            11,
            &[
                tensor(DataType::Float32, &[2, 3], &[1_f32, 2., 3., 4., 5., 6.]),
                tensor(DataType::Int64, &[], &[-1_i64]),
            ],
            &[(DataType::Float32, vec![2, 3])],
            &[
                ("exclusive", Attribute::Int(exclusive)),
                ("reverse", Attribute::Int(reverse)),
            ],
        );
        assert_eq!(f32s(&out[0]), expected);
    }
}

// Locks the int64 block-per-lane cumsum path (used at decode when `lanes` is too
// few to saturate the device, e.g. a batch-1 `position_ids` cumsum) against a
// serial reference. Width 1000 > BLOCK(256) forces the multi-tile cooperative
// scan with a running per-block base; lanes == 1 forces the block path. All
// four (exclusive, reverse) combinations must be byte-identical to the serial
// walk — integer addition is associative, so the parallel scan cannot diverge.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn cumsum_i64_block_path_matches_serial_reference() {
    let width = 1000_usize;
    let input: Vec<i64> = (0..width as i64).map(|n| (n % 7) - 3).collect();
    for exclusive in [0_i64, 1] {
        for reverse in [0_i64, 1] {
            let mut expected = vec![0_i64; width];
            let mut total = 0_i64;
            for n in 0..width {
                let d = if reverse == 1 { width - 1 - n } else { n };
                if exclusive == 1 {
                    expected[d] = total;
                    total = total.wrapping_add(input[d]);
                } else {
                    total = total.wrapping_add(input[d]);
                    expected[d] = total;
                }
            }
            let out = run(
                "CumSum",
                11,
                &[
                    tensor(DataType::Int64, &[1, width], &input),
                    tensor(DataType::Int64, &[], &[1_i64]),
                ],
                &[(DataType::Int64, vec![1, width])],
                &[
                    ("exclusive", Attribute::Int(exclusive)),
                    ("reverse", Attribute::Int(reverse)),
                ],
            );
            assert_eq!(
                i64s(&out[0]),
                expected,
                "block cumsum mismatch (exclusive={exclusive}, reverse={reverse})"
            );
        }
    }
}
